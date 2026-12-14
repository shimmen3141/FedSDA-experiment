"""確率の記録から、Fixed Share の重みを、より単純な規則（直近の窓で最良の1モデルを選ぶ・一様な平均）と比べる
（研究ツール、再実験なし）。

問い: 「エキスパート統合（Fixed Share）を使わなくても、直近の窓で平均の誤りが最小のモデルを選べば十分ではないか」。

入力は、確率を記録した変種（`probability_trace.py`）の run。clientごとの重みの制御への呼出しの列を読み、
予測ごとに次の予測を作る（どれも同じ標本・同じ同期の版のモデル別の確率。版の混合は含めない）:

- `fs-mix:<規則>`: 規則の Fixed Share の重みで混ぜた予測。記録した変種は記録した重みを使い、ほかの規則は
  `replay.py` と同じく制御へ呼出しの列を渡して重みを計算し直す。
- `fs-max:<規則>`: 同じ重みが最大の1モデル（同率なら最小の ID。製品は割り当て中のモデルを優先するが、記録に無い）。
- `uniform`: 保有モデルの一様な平均。
- `window-best-<W>`: 直近の W 行の損失（制御が受け取る 1 − p_y の列）の平均が最小のモデル。同率は同率のモデルの一様な平均、
  窓に損失の無いモデルは候補から外し、どのモデルにも損失が無ければ一様な平均。`all` は窓を限らない（最後に消えてからの全部）。
  損失の列は制御と同じ情報だけを使う: 損失での更新で1行足し、再生（集約の後の再生を含む）で再生の列へ置き換え、集約の後の消去で空にする。
  制御と違い、モデルの集合が変わっても列を消さない（窓の規則に有利な扱い）。
  窓に使う列は、予測の始まりの後の最初の観測前の重みの呼出しの時点の写し（記録では、その標本の損失での更新が予測より
  前に並ぶので、`predict` の時点の列を使うと今の標本の損失を先に見てしまう。2026-12-14の初回の集計はこの誤りがあり捨てた）。

確かめること（出力の冒頭）: 記録した変種の `fs-mix` と計算し直した規則の `fs-mix` が、実際の run の
`sample_prediction.fixed_share_weighted_prediction_is_correct` と全標本で同じか。記録した変種の `fs-max` と実際の
`maximum_weight_model_prediction_is_correct` の違う標本の数（同率の扱いだけが違うはず）。

使い方: `python -m tools.research_prediction_weight_rules.simple_selection_baselines <出力先> --recorded-variant <変種>
[--rules …] [--windows 10 30 100 all] [--workers n]`
"""

import argparse
import math
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPOSITORY_ROOT / "src"))

import torch  # noqa: E402

from federated_learning_experiments.learning.prediction.class_probability_calculations import (  # noqa: E402
    combine_model_prediction_probabilities,
    normalize_model_prediction_weights,
    predict_class_labels_from_prediction_scores,
)
from federated_learning_experiments.methods.fedsda.prediction_combination.fixed_share_weights import (  # noqa: E402
    FixedShareWeightController,
)
from federated_learning_experiments.methods.fedsda.prediction_combination.synchronized_and_local_prediction_mixture import (  # noqa: E402
    true_class_loss_of_prediction_probabilities,
)
from tools.research_prediction_weight_rules.probability_trace import iterate_probability_traces  # noqa: E402
from tools.research_prediction_weight_rules.replay import (  # noqa: E402
    REPLAYABLE_RULES,
    _class_count,
    _condition,
    _load_table,
    _read_tables,
)
from tools.research_prediction_weight_rules.run import install_weight_rule, restore_weight_rules  # noqa: E402
from tools.research_prediction_weight_rules.selection_versus_mixture import PERIOD_NAMES, _period_index  # noqa: E402

_FIXED_SHARE_CORRECT = "sample_prediction.fixed_share_weighted_prediction_is_correct"
_MAXIMUM_WEIGHT_CORRECT = "sample_prediction.maximum_weight_model_prediction_is_correct"
_HELD_COUNT = "sample_prediction.held_model_count_at_prediction"
_LOG_LOSS_FLOOR = 1e-12


def _evaluate(model_ids, probabilities, weights, label):
    """重み（ID → 重み、和1）で混ぜた予測の (正誤, log loss)。製品と同じ関数で計算する。"""
    class_count = _class_count(probabilities)
    combined = combine_model_prediction_probabilities(
        prediction_probabilities_by_model_id={
            model_id: torch.from_numpy(probabilities[position]) for position, model_id in enumerate(model_ids)
        },
        prediction_weights_by_model_id={model_id: weights.get(model_id, 0.0) for model_id in model_ids},
        class_count=class_count,
        prediction_probabilities_are_validated=True,
    )
    predicted = predict_class_labels_from_prediction_scores(
        prediction_scores=combined, class_count=class_count, prediction_scores_are_validated=True
    )
    true_class_probability = 1.0 - true_class_loss_of_prediction_probabilities(
        prediction_probabilities=combined, observed_class_id=label, class_count=class_count
    )
    return bool(predicted.view(-1)[0].item() == label), -math.log(max(true_class_probability, _LOG_LOSS_FLOOR))


def _uniform(model_ids):
    return {model_id: 1.0 / len(model_ids) for model_id in model_ids}


def _maximum_weight(weights):
    largest = max(weights.values())
    chosen = min(model_id for model_id, weight in weights.items() if weight == largest)
    return {chosen: 1.0}


def _window_best(model_ids, history, window):
    rows = history if window is None else history[-window:]
    scores = {}
    for model_id in model_ids:
        losses = [row[model_id] for row in rows if model_id in row]
        if losses:
            scores[model_id] = sum(losses) / len(losses)
    if not scores:
        return _uniform(model_ids)
    best = min(scores.values())
    chosen = [model_id for model_id, score in scores.items() if score == best]
    return {model_id: 1.0 / len(chosen) for model_id in chosen}


def _simple_predictions(events, windows):
    """制御を使わない規則（一様・窓）の、予測ごとの {規則: (正誤, log loss)}。"""
    # 記録では、標本の予測の呼出しの中で、その標本の損失での更新が `predict` より前に並ぶ。予測に使ってよい列は、
    # 予測の始まりの後の最初の `weights`（観測前の重み）の時点の列なので、そこで写しを取る（Fixed Share の重みと同じ時点）。
    history = []
    outputs = []
    snapshot = None
    in_prediction = False
    for event in events:
        kind = event[0]
        if kind == "predict_begin":
            in_prediction = True
            snapshot = None
        elif kind == "weights":
            if in_prediction and snapshot is None:
                snapshot = list(history)
        elif kind == "update":
            history.append(dict(event[1]))
        elif kind in ("replay", "replay_after_aggregation"):
            if event[1]:
                history = [dict(row) for row in event[1]]
        elif kind == "reset_after_aggregation":
            history = []
        elif kind == "predict":
            _, sample_index, label, model_ids, probabilities, recorded_weights = event
            if snapshot is None:
                raise RuntimeError(f"予測の前の損失の列がありません（標本 {sample_index}）")
            results = {"uniform": _evaluate(model_ids, probabilities, _uniform(model_ids), label)}
            for window in windows:
                name = f"window-best-{'all' if window is None else window}"
                results[name] = _evaluate(model_ids, probabilities, _window_best(model_ids, snapshot, window), label)
            recorded = dict(zip(model_ids, recorded_weights, strict=True))
            results["recorded-mix"] = _evaluate(model_ids, probabilities, recorded, label)
            results["recorded-max"] = _evaluate(model_ids, probabilities, _maximum_weight(recorded), label)
            outputs.append((sample_index, results))
            in_prediction = False
            snapshot = None
    return outputs


def _fixed_share_predictions(events, settings, rule):
    """規則 `rule` の制御で重みを計算し直し、予測ごとの {fs-mix, fs-max: (正誤, log loss)}（`replay.py` と同じ手順）。"""
    install_weight_rule(rule, {"alarms": 0, "share_boosts": 0})
    try:
        controller = FixedShareWeightController(prediction_combination_settings=settings)
        outputs = []
        pending_weights = None
        in_prediction = False
        for event in events:
            kind = event[0]
            if kind == "weights":
                weights = controller.get_weights_before_label_observation(model_ids=event[1])
                if in_prediction and pending_weights is None:
                    pending_weights = normalize_model_prediction_weights(prediction_weights_by_model_id=weights)
            elif kind == "update":
                losses = dict(event[1])
                prediction_weights = normalize_model_prediction_weights(
                    prediction_weights_by_model_id=controller.get_weights_before_label_observation(model_ids=tuple(losses))
                )
                controller.update_weights_after_loss_observation(
                    observed_losses_by_model_id=losses, prediction_weights_by_model_id=prediction_weights
                )
            elif kind == "replay":
                controller.replay_observed_losses(observed_loss_sequence=[dict(row) for row in event[1]])
            elif kind == "replay_after_aggregation":
                controller.replay_observed_losses_after_aggregation(observed_loss_sequence=[dict(row) for row in event[1]])
            elif kind == "reset_after_aggregation":
                controller.reset_weights_after_aggregation()
            elif kind == "predict_begin":
                in_prediction = True
                pending_weights = None
            elif kind == "predict":
                _, sample_index, label, model_ids, probabilities, _ = event
                if pending_weights is None or tuple(sorted(pending_weights)) != model_ids:
                    raise RuntimeError(f"予測の重みが計算し直せません（標本 {sample_index}）")
                outputs.append(
                    (
                        sample_index,
                        {
                            f"fs-mix:{rule}": _evaluate(model_ids, probabilities, pending_weights, label),
                            f"fs-max:{rule}": _evaluate(model_ids, probabilities, _maximum_weight(pending_weights), label),
                        },
                    )
                )
                in_prediction = False
                pending_weights = None
            else:
                raise RuntimeError(f"知らない記録です: {kind}")
        return outputs
    finally:
        restore_weight_rules()


def _run(arguments):
    run_identifier, payload, recorded_variant, rules, windows, actual_sources = arguments
    collected = defaultdict(dict)
    for client_id, events in payload["clients"].items():
        for sample_index, results in _simple_predictions(events, windows):
            for name, value in results.items():
                collected[name][(client_id, sample_index)] = value
        for rule in rules:
            for sample_index, results in _fixed_share_predictions(events, payload["settings"], rule):
                for name, value in results.items():
                    collected[name][(client_id, sample_index)] = value
    # 記録した変種の重みは記録そのものなので、名前を規則の名前にそろえる。
    collected[f"fs-mix:{recorded_variant}"] = collected.pop("recorded-mix")
    collected[f"fs-max:{recorded_variant}"] = collected.pop("recorded-max")
    table = _load_table(*actual_sources[recorded_variant])
    shape = table[_FIXED_SHARE_CORRECT].shape
    period = _period_index(table)
    multiple = table[_HELD_COUNT] >= 2
    arrays = {}
    for name, values in collected.items():
        correct = np.zeros(shape, dtype=bool)
        log_loss = np.zeros(shape, dtype=float)
        covered = np.zeros(shape, dtype=bool)
        for (client_id, sample_index), (is_correct, loss) in values.items():
            correct[client_id, sample_index] = is_correct
            log_loss[client_id, sample_index] = loss
            covered[client_id, sample_index] = True
        arrays[name] = (correct, log_loss, covered)
    checks = {}
    for rule in [recorded_variant, *rules]:
        correct, _, covered = arrays[f"fs-mix:{rule}"]
        if rule in actual_sources:
            actual = _load_table(*actual_sources[rule])[_FIXED_SHARE_CORRECT].astype(bool)
            checks[f"fs-mix:{rule}"] = int(np.sum((actual != correct) & covered))
    correct, _, covered = arrays[f"fs-max:{recorded_variant}"]
    checks[f"fs-max:{recorded_variant}"] = int(np.sum((table[_MAXIMUM_WEIGHT_CORRECT].astype(bool) != correct) & covered))
    summary = {}
    for name, (correct, log_loss, covered) in arrays.items():
        cells = {}
        for subset, subset_mask in (("全標本", np.ones_like(multiple)), ("保有2以上", multiple)):
            for index, period_name in enumerate(PERIOD_NAMES):
                mask = covered & subset_mask & (period == index)
                cells[(subset, period_name)] = 100.0 * correct[mask].mean() if mask.any() else None
            mask = covered & subset_mask
            cells[(subset, "全体")] = 100.0 * correct[mask].mean() if mask.any() else None
        summary[name] = dict(
            cells=cells,
            log_loss=float(log_loss[covered].mean()),
            covered=int(covered.sum()),
            uncovered=int((~covered).sum()),
        )
    return run_identifier, summary, checks


def _mean_or_none(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def _report(output, recorded_variant, reference, names, summaries, checks):
    by_condition = defaultdict(list)
    for run_identifier in summaries:
        by_condition[_condition(run_identifier)].append(run_identifier)
    lines = [
        f"# Fixed Share の重みと、単純な規則（直近の窓で最良の1モデル・一様な平均）の比較（記録した変種 {recorded_variant}、再実験なし）",
        "",
        f"- 入力: `{output}`。run {len(summaries)}、条件 {len(by_condition)}。精度は同期の版のモデル別の確率から作った予測の正解率で、",
        "  版の混合を含む実際の予測の精度ではない。条件ごとに seed で平均し、条件の等重みで平均する。差は pp。",
        f"- 基準は `{reference}`。窓の規則は制御と同じ損失（1 − p_y）の列だけを使い、モデルの集合が変わっても列を消さない。",
        "- 学習・割り当て・通信・計算量は記録した run のまま（予測の規則だけを事後に変えるので、通信は同じ。MAC と経過時間は測っていない）。",
        "",
        "## 確かめたこと",
        "",
        "| 予測 | 予測の数 | 記録の無い標本 | 実際の run と正誤が違う標本 |",
        "|---|---|---|---|",
    ]
    for name in names:
        covered = sum(summary[name]["covered"] for summary in summaries.values())
        uncovered = sum(summary[name]["uncovered"] for summary in summaries.values())
        values = [check[name] for check in checks.values() if name in check]
        text = f"{sum(values)}（run {len(values)}）" if values else "—"
        lines.append(f"| {name} | {covered} | {uncovered} | {text} |")
    for subset in ("全標本", "保有2以上"):
        columns = ("全体", *PERIOD_NAMES)
        lines += [
            "",
            f"## {subset}: 正解率（%、条件の等重みの平均）と log loss",
            "",
            "| 予測 | " + " | ".join(columns) + " | log loss |",
            "|---|" + "---|" * (len(columns) + 1),
        ]
        for name in names:
            values = []
            for column in columns:
                condition_means = [
                    _mean_or_none(summaries[run][name]["cells"][(subset, column)] for run in runs)
                    for runs in by_condition.values()
                ]
                mean = _mean_or_none(condition_means)
                values.append("—" if mean is None else f"{mean:.3f}")
            log_loss = statistics.mean(
                statistics.mean(summaries[run][name]["log_loss"] for run in runs) for runs in by_condition.values()
            )
            lines.append(f"| {name} | " + " | ".join(values) + f" | {log_loss:.4f} |")
        lines += [
            "",
            f"### {subset}: `{reference}` との差（pp、予測 − 基準）と、基準が上回った条件・run の数",
            "",
            "| 予測 | " + " | ".join(columns) + " | 全体で基準が上の条件 | 全体で基準が上の run |",
            "|---|" + "---|" * (len(columns) + 2),
        ]
        for name in names:
            if name == reference:
                continue
            values = []
            for column in columns:
                condition_means = []
                for runs in by_condition.values():
                    differences = [
                        summaries[run][name]["cells"][(subset, column)] - summaries[run][reference]["cells"][(subset, column)]
                        for run in runs
                        if summaries[run][reference]["cells"][(subset, column)] is not None
                    ]
                    if differences:
                        condition_means.append(statistics.mean(differences))
                mean = _mean_or_none(condition_means)
                values.append("—" if mean is None else f"{mean:+.3f}")
            condition_wins = 0
            run_wins = 0
            run_total = 0
            for runs in by_condition.values():
                differences = []
                for run in runs:
                    left = summaries[run][name]["cells"][(subset, "全体")]
                    right = summaries[run][reference]["cells"][(subset, "全体")]
                    if left is None or right is None:
                        continue
                    differences.append(left - right)
                    run_total += 1
                    run_wins += right > left
                if differences and statistics.mean(differences) < 0:
                    condition_wins += 1
            lines.append(
                f"| {name} | " + " | ".join(values) + f" | {condition_wins}/{len(by_condition)} | {run_wins}/{run_total} |"
            )
    lines += ["", "## 条件別の全体の正解率（%、全標本）", "", "| 条件 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for condition in sorted(by_condition):
        runs = by_condition[condition]
        lines.append(
            f"| {condition} | "
            + " | ".join(f"{statistics.mean(summaries[run][name]['cells'][('全標本', '全体')] for run in runs):.3f}" for name in names)
            + " |"
        )
    return lines


def main(command_arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recorded-variant", required=True, choices=REPLAYABLE_RULES)
    parser.add_argument("--rules", nargs="*", choices=REPLAYABLE_RULES, default=[], help="重みを計算し直す規則")
    parser.add_argument("--reference", default=None, help="差の基準の予測の名前（既定は記録した変種の fs-mix）")
    parser.add_argument("--windows", nargs="+", default=["10", "30", "100", "all"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="最初の n run だけ（試しに流すとき）")
    arguments = parser.parse_args(command_arguments)
    output = arguments.output.resolve()
    rules = [rule for rule in arguments.rules if rule != arguments.recorded_variant]
    windows = [None if value == "all" else int(value) for value in arguments.windows]
    names = (
        [f"fs-mix:{arguments.recorded_variant}", f"fs-max:{arguments.recorded_variant}"]
        + [name for rule in rules for name in (f"fs-mix:{rule}", f"fs-max:{rule}")]
        + ["uniform"]
        + [f"window-best-{value}" for value in arguments.windows]
    )
    reference = arguments.reference or f"fs-mix:{arguments.recorded_variant}"
    if reference not in names:
        raise SystemExit(f"基準の予測がありません: {reference}")
    variant_tables = {}
    for variant in REPLAYABLE_RULES:
        archive, tables = _read_tables(output / variant)
        if tables:
            variant_tables[variant] = (archive, tables)
    if arguments.recorded_variant not in variant_tables:
        raise SystemExit(f"記録した変種の run の成果物がありません: {output / arguments.recorded_variant}")
    jobs = []
    for run_identifier, payload in iterate_probability_traces(output / arguments.recorded_variant):
        actual_sources = {
            variant: (archive, tables[run_identifier])
            for variant, (archive, tables) in variant_tables.items()
            if run_identifier in tables
        }
        jobs.append((run_identifier, payload, arguments.recorded_variant, rules, windows, actual_sources))
        if arguments.limit is not None and len(jobs) >= arguments.limit:
            break
    if not jobs:
        raise SystemExit("確率の記録がありません")
    if arguments.workers > 1:
        with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
            results = list(executor.map(_run, jobs))
    else:
        results = list(map(_run, jobs))
    summaries = {run_identifier: summary for run_identifier, summary, _ in results}
    checks = {run_identifier: check for run_identifier, _, check in results}
    lines = _report(output, arguments.recorded_variant, reference, names, summaries, checks)
    suffix = "" if arguments.limit is None else f"_limit{arguments.limit}"
    path = output / f"analysis_simple_selection_baselines_{arguments.recorded_variant}{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
