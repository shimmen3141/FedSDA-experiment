"""FedHASP の確率の記録で、再配分を Variable Share（Herbster と Warmuth 1998 の6節）の形に替えた重みを計算し直す
（研究ツール、再実験なし）。

問い（2026-12-15）: 安定した期間では、Fixed Share は再配分の下限の分だけ悪いモデルに重みを残す。良いモデルが
外さずに予測している間は重みを手放さない Variable Share にすると、安定した期間の予測は良くなるか。変化の直後や
前のコンセプトへの戻りなど、安定した期間以外は悪くならないか。

重みの更新（記録した変種 `tempered-log-loss-weights-0.5` と同じ: 対数損失・学習率 η の掛け算）の後の再配分だけを替える。
- `fixed`: FedHASP の形 w_j ← (1-α')w'_j + α'/M（製品と同じ。実際の run と全標本で一致することを確かめる）。
- `variable`: 各モデルが渡す割合を、その標本の誤り e_j = 1-p_j(y) ∈ [0,1] に応じて s_j = 1-(1-α')^{e_j} とし、
  集めた重み Σ_i s_i w'_i を全モデルに均等に配る: w_j ← (1-s_j)w'_j + (Σ_i s_i w'_i)/M。
  e_j=1（完全に外した）なら Fixed Share と同じ割合、e_j=0（確率1で当てた）なら手放さない。
  HW98 の Variable Share は他の M-1 個へ配る形で、ここでは FedHASP の再配分（全モデルへ均等）に合わせた。
α'=1/T は記録の設定、または `--time-scale` で差し替える。重みのリセット・集約の後の計算し直しは製品の制御のまま。

使い方: `python -m tools.research_window_versus_fixed_share.variable_share_replay <結果の根> --recorded-variant tempered-log-loss-weights-0.5
[--modes fixed variable] [--time-scale 120] [--learning-rate 1.0 --check-variant log-loss-weights] [--workers 12]`
出力: `<結果の根>/analysis_variable_share_<変種>_T<T>.md`（学習率を差し替えたら `_lr<学習率>` を足す）

学習率の差し替え（2026-12-21追加）: `--learning-rate` で重みの更新の学習率を記録した変種と別の値にする。重みの規則は学習に
影響しない（変種どうしで学習・割り当てが同じことを `analysis_prediction_weight_rules.md` で確かめている）ので、記録したモデル別の
確率はそのまま使える。`--check-variant` に、その学習率で実際に流した変種（例: 学習率1なら `log-loss-weights`）を与えると、
`fixed` で計算し直した混ぜた予測を、その変種の run の正誤（同期の時点のモデルだけを同じ重みで混ぜた予測）と全標本で照合する。
"""

import argparse
import dataclasses
import math
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPOSITORY_ROOT / "src"))

from federated_learning_experiments.learning.prediction.class_probability_calculations import (  # noqa: E402
    normalize_model_prediction_weights,
)
from federated_learning_experiments.methods.fedsda.prediction_combination.fixed_share_weights import (  # noqa: E402
    FixedShareWeightController,
)
from tools.research_prediction_weight_rules.probability_trace import iterate_probability_traces  # noqa: E402
from tools.research_prediction_weight_rules.replay import _condition, _load_table, _read_tables  # noqa: E402
from tools.research_prediction_weight_rules.run import (  # noqa: E402
    LOG_LOSS_PROBABILITY_FLOOR,
    TEMPERED_LOG_LOSS_LEARNING_RATES,
)
from tools.research_prediction_weight_rules.selection_versus_mixture import PERIOD_NAMES, _period_index  # noqa: E402
from tools.research_prediction_weight_rules.simple_selection_baselines import _evaluate, _maximum_weight  # noqa: E402
from tools.research_window_versus_fixed_share.fedhasp_breakdown import VISITS, visit_index  # noqa: E402

_FIXED_SHARE_CORRECT = "sample_prediction.fixed_share_weighted_prediction_is_correct"
_CONCEPT = "sample_prediction.observed_concept_id"
_FIELD = "fixed_share_weight_redistribution_time_scale_samples"
_original_update = FixedShareWeightController.update_weights_after_loss_observation


def _make_update(mode, learning_rate):
    """`run._make_update` の対数損失の枝と同じ検査・順序で、再配分だけを `mode` にする。"""

    def update_weights_after_loss_observation(self, *, observed_losses_by_model_id, prediction_weights_by_model_id):
        observed_losses_by_model_id = self._validated_observed_losses(observed_losses_by_model_id=observed_losses_by_model_id)
        prediction_weights_by_model_id = self._validated_prediction_weights(
            prediction_weights_by_model_id=prediction_weights_by_model_id
        )
        if set(observed_losses_by_model_id) != set(prediction_weights_by_model_id):
            raise ValueError("observed_losses_by_model_idとprediction_weights_by_model_idは同じID集合にしてください。")
        model_ids = tuple(observed_losses_by_model_id)
        self._synchronize_model_pool(validated_model_ids=model_ids)
        bounded = {m: min(1.0, max(0.0, observed_losses_by_model_id[m])) for m in model_ids}
        if len(model_ids) == 1:
            return
        previous_leader = self.select_maximum_weight_model_id(prediction_weights_by_model_id=prediction_weights_by_model_id)
        expected = sum(prediction_weights_by_model_id[m] * bounded[m] for m in model_ids)
        self._cumulative_observed_loss_variance += sum(
            prediction_weights_by_model_id[m] * (bounded[m] - expected) ** 2 for m in model_ids
        )
        log_terms = {
            m: math.log(max(prediction_weights_by_model_id[m], 1e-300))
            - learning_rate * -math.log(max(1.0 - bounded[m], LOG_LOSS_PROBABILITY_FLOOR))
            for m in model_ids
        }
        top = max(log_terms.values())
        unnormalized = {m: math.exp(v - top) for m, v in log_terms.items()}
        total = sum(unnormalized.values())
        updated = {m: unnormalized[m] / total for m in model_ids}
        alpha = 1.0 / self._prediction_combination_settings.fixed_share_weight_redistribution_time_scale_samples
        size = len(model_ids)
        if mode == "fixed":
            self._weights_by_model_id = {m: (1.0 - alpha) * updated[m] + alpha / size for m in model_ids}
        else:
            share = {m: 1.0 - (1.0 - alpha) ** bounded[m] for m in model_ids}
            pool = sum(share[m] * updated[m] for m in model_ids)
            self._weights_by_model_id = {m: (1.0 - share[m]) * updated[m] + pool / size for m in model_ids}
        if self.select_maximum_weight_model_id(prediction_weights_by_model_id=self._weights_by_model_id) != previous_leader:
            self._leader_switch_count += 1

    return update_weights_after_loss_observation


def _predictions(events, settings, mode, learning_rate):
    """`simple_selection_baselines._fixed_share_predictions` と同じ手順で、更新だけを差し替える。"""
    FixedShareWeightController.update_weights_after_loss_observation = _make_update(mode, learning_rate)
    try:
        controller = FixedShareWeightController(prediction_combination_settings=settings)
        outputs = []
        pending = None
        in_prediction = False
        for event in events:
            kind = event[0]
            if kind == "weights":
                weights = controller.get_weights_before_label_observation(model_ids=event[1])
                if in_prediction and pending is None:
                    pending = normalize_model_prediction_weights(prediction_weights_by_model_id=weights)
            elif kind == "update":
                losses = dict(event[1])
                weights = normalize_model_prediction_weights(
                    prediction_weights_by_model_id=controller.get_weights_before_label_observation(model_ids=tuple(losses))
                )
                controller.update_weights_after_loss_observation(
                    observed_losses_by_model_id=losses, prediction_weights_by_model_id=weights
                )
            elif kind == "replay":
                controller.replay_observed_losses(observed_loss_sequence=[dict(r) for r in event[1]])
            elif kind == "replay_after_aggregation":
                controller.replay_observed_losses_after_aggregation(observed_loss_sequence=[dict(r) for r in event[1]])
            elif kind == "reset_after_aggregation":
                controller.reset_weights_after_aggregation()
            elif kind == "predict_begin":
                in_prediction = True
                pending = None
            elif kind == "predict":
                _, sample_index, label, model_ids, probabilities, _ = event
                if pending is None or tuple(sorted(pending)) != model_ids:
                    raise RuntimeError(f"予測の重みが計算し直せません（標本 {sample_index}）")
                outputs.append((sample_index, _evaluate(model_ids, probabilities, pending, label)[0],
                                _evaluate(model_ids, probabilities, _maximum_weight(pending), label)[0]))
                in_prediction = False
                pending = None
            else:
                raise RuntimeError(f"知らない記録です: {kind}")
        return outputs
    finally:
        FixedShareWeightController.update_weights_after_loss_observation = _original_update


def _run(arguments):
    run_identifier, payload, modes, time_scale, learning_rate, archive, table_name, check_source = arguments
    table = _load_table(archive, table_name)
    reference = table if check_source is None else _load_table(*check_source)
    shape = table[_FIXED_SHARE_CORRECT].shape
    settings = payload["settings"] if time_scale is None else dataclasses.replace(payload["settings"], **{_FIELD: time_scale})
    period = _period_index(table)
    visit = visit_index(table[_CONCEPT])
    cells = {}
    mismatch = None
    for mode in modes:
        mix = np.zeros(shape, dtype=bool)
        mx = np.zeros(shape, dtype=bool)
        covered = np.zeros(shape, dtype=bool)
        for client_id, events in payload["clients"].items():
            for sample_index, ok_mix, ok_max in _predictions(events, settings, mode, learning_rate):
                mix[client_id, sample_index] = ok_mix
                mx[client_id, sample_index] = ok_max
                covered[client_id, sample_index] = True
        if mode == "fixed" and time_scale is None:
            mismatch = int(np.sum((reference[_FIXED_SHARE_CORRECT].astype(bool) != mix) & covered))
        for name, values in (("mix", mix), ("max", mx)):
            masks = {"全体": covered}
            for i, p in enumerate(PERIOD_NAMES):
                masks[p] = covered & (period == i)
            for i, v in enumerate(VISITS):
                masks["訪問:" + v] = covered & (visit == i)
                masks["訪問:" + v + "/0-50"] = covered & (visit == i) & (period == PERIOD_NAMES.index("0-50"))
            for key, m in masks.items():
                cells[(mode, name, key)] = (int(values[m].sum()), int(m.sum()))
    return run_identifier, cells, mismatch


def main(command_arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recorded-variant", required=True)
    parser.add_argument("--modes", nargs="+", default=["fixed", "variable"], choices=["fixed", "variable"])
    parser.add_argument("--time-scale", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--check-variant", default=None)
    arguments = parser.parse_args(command_arguments)
    root = arguments.root.resolve()
    recorded_learning_rate = TEMPERED_LOG_LOSS_LEARNING_RATES.get(arguments.recorded_variant, 1.0)
    learning_rate = recorded_learning_rate if arguments.learning_rate is None else arguments.learning_rate
    if learning_rate != recorded_learning_rate and arguments.check_variant is None:
        raise SystemExit("学習率を差し替えるときは、照合する変種を --check-variant で与えてください。")
    archive, tables = _read_tables(root / arguments.recorded_variant)
    check_archive, check_tables = (None, None) if arguments.check_variant is None else _read_tables(root / arguments.check_variant)
    jobs = []
    for run_identifier, payload in iterate_probability_traces(root / arguments.recorded_variant):
        if check_tables is not None and run_identifier not in check_tables:
            raise SystemExit(f"照合する変種 {arguments.check_variant} に run {run_identifier} がありません。")
        check_source = None if check_archive is None else (check_archive, check_tables[run_identifier])
        jobs.append((run_identifier, payload, arguments.modes, arguments.time_scale, learning_rate, archive, tables[run_identifier], check_source))
        if arguments.limit is not None and len(jobs) >= arguments.limit:
            break
    if arguments.workers > 1:
        with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
            results = list(executor.map(_run, jobs))
    else:
        results = list(map(_run, jobs))
    by_condition = defaultdict(list)
    for run_identifier, cells, _ in results:
        by_condition[_condition(run_identifier)].append(cells)

    def acc(key):
        values = []
        for runs in by_condition.values():
            c = sum(cells[key][0] for cells in runs)
            n = sum(cells[key][1] for cells in runs)
            if n:
                values.append(100.0 * c / n)
        return statistics.mean(values) if values else None

    def wins(column):
        """条件ごとに Variable Share の混ぜた予測が Fixed Share より高い条件の数。"""
        better = worse = 0
        for runs in by_condition.values():
            a = [sum(c[(m, "mix", column)][0] for c in runs) / max(1, sum(c[(m, "mix", column)][1] for c in runs))
                 for m in ("variable", "fixed")]
            better += a[0] > a[1]
            worse += a[0] < a[1]
        return f"{better}/{worse}"

    mismatches = [m for _, _, m in results if m is not None]
    columns = ["全体", *PERIOD_NAMES] + [f"訪問:{v}" for v in VISITS] + [f"訪問:{v}/0-50" for v in VISITS[1:]]
    tlabel = "記録の値" if arguments.time_scale is None else str(arguments.time_scale)
    lines = [f"# 再配分を Variable Share に替えた重み（記録した変種 {arguments.recorded_variant}、T={tlabel}、学習率 {learning_rate:g}、再実験なし）", "",
             f"- 入力: `{root}`。run {len(results)}、条件 {len(by_condition)}。正解率は同期の版のモデル別の確率から作った予測（版の混合を含まない）。",
             "  区分ごとに、条件の中で run の標本を足して正解率を出し、条件の等重みで平均する。差は pp。",
             "- 確かめたこと: `fixed`（製品と同じ再配分）で計算し直した混ぜた予測と実際の run（"
             + (arguments.recorded_variant if arguments.check_variant is None else arguments.check_variant)
             + "）の正誤が違う標本: "
             + (
                 f"{sum(mismatches)}（run {len(mismatches)}）。"
                 if mismatches
                 else ("T を差し替えたので確かめていない。" if arguments.time_scale is not None
                       else "--modes に fixed が無いので確かめていない。")
             ),
             "- 学習・割り当て・通信は記録した run のまま。MAC と経過時間は測っていない（重みの計算の追加は、モデルごとに冪1回）。", "",
             "| 区分 | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for mode in arguments.modes:
        for name, label in (("mix", "混ぜた予測"), ("max", "重みが最大の1モデル")):
            lines.append(f"| {mode} {label} | " + " | ".join(f"{acc((mode, name, c)):.3f}" for c in columns) + " |")
    if set(arguments.modes) == {"fixed", "variable"}:
        lines.append("| 差（variable − fixed、混ぜた予測） | "
                     + " | ".join(f"{acc(('variable', 'mix', c)) - acc(('fixed', 'mix', c)):+.3f}" for c in columns) + " |")
        lines.append("| Variable が上／下の条件の数（混ぜた予測） | " + " | ".join(wins(c) for c in columns) + " |")
    suffix = ("" if learning_rate == recorded_learning_rate else f"_lr{learning_rate:g}") + (
        "" if arguments.limit is None else f"_limit{arguments.limit}"
    )
    path = root / f"analysis_variable_share_{arguments.recorded_variant}_T{tlabel if arguments.time_scale else 'recorded'}{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
