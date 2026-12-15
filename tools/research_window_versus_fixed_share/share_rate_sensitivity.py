"""FedHASP の確率の記録で、Fixed Share の再配分の率 α'=1/T を変えると正解率がどれだけ変わるかを計算し直す（研究ツール、再実験なし）。

問い（2026-12-15）: 自作の例では最良の α' が条件で 1/10〜1/1000 と大きく変わった。FedHASP の記録でも正解率は α' に敏感か。
敏感なら、学習率の混合と同じ形で α' の候補を混ぜる方式を考える価値がある。

予測は `simple_selection_baselines._fixed_share_predictions` と同じ手順（制御へ記録の呼出しの列を渡して重みを計算し直す）で、
記録の設定の `fixed_share_weight_redistribution_time_scale_samples`（T）だけを差し替える。学習・割り当て・モデルの確率は記録のまま
（重みは予測にだけ使われ、学習へ戻らない前提。記録した変種は対数損失の方式なので、FedHASP の学習には影響しない）。
記録した T（120）で計算し直した予測が実際の run と全標本で一致することを確かめる。

使い方: `python -m tools.research_window_versus_fixed_share.share_rate_sensitivity <結果の根> --recorded-variant <変種>
[--rule <規則>] [--time-scales 30 120 480] [--workers n]`
出力: `<結果の根>/analysis_share_rate_sensitivity_<規則>.md`
"""

import argparse
import dataclasses
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPOSITORY_ROOT / "src"))

from tools.research_prediction_weight_rules.probability_trace import iterate_probability_traces  # noqa: E402
from tools.research_prediction_weight_rules.replay import _condition, _load_table, _read_tables  # noqa: E402
from tools.research_prediction_weight_rules.selection_versus_mixture import PERIOD_NAMES, _period_index  # noqa: E402
from tools.research_prediction_weight_rules.simple_selection_baselines import _fixed_share_predictions  # noqa: E402

_FIXED_SHARE_CORRECT = "sample_prediction.fixed_share_weighted_prediction_is_correct"
_FIELD = "fixed_share_weight_redistribution_time_scale_samples"


def _run(arguments):
    run_identifier, payload, rule, time_scales, archive, table_name, recorded_variant = arguments
    table = _load_table(archive, table_name)
    shape = table[_FIXED_SHARE_CORRECT].shape
    period = _period_index(table)
    recorded_time_scale = getattr(payload["settings"], _FIELD)
    cells = {}
    mismatch = None
    for time_scale in time_scales:
        settings = dataclasses.replace(payload["settings"], **{_FIELD: time_scale})
        correct = np.zeros(shape, dtype=bool)
        maximum = np.zeros(shape, dtype=bool)
        covered = np.zeros(shape, dtype=bool)
        for client_id, events in payload["clients"].items():
            for sample_index, results in _fixed_share_predictions(events, settings, rule):
                correct[client_id, sample_index] = results[f"fs-mix:{rule}"][0]
                maximum[client_id, sample_index] = results[f"fs-max:{rule}"][0]
                covered[client_id, sample_index] = True
        if time_scale == recorded_time_scale and rule == recorded_variant:
            mismatch = int(np.sum((table[_FIXED_SHARE_CORRECT].astype(bool) != correct) & covered))
        for name, values in (("mix", correct), ("max", maximum)):
            cells[(time_scale, name, "全体")] = (int(values[covered].sum()), int(covered.sum()))
            for index, period_name in enumerate(PERIOD_NAMES):
                m = covered & (period == index)
                cells[(time_scale, name, period_name)] = (int(values[m].sum()), int(m.sum()))
    return run_identifier, cells, mismatch, recorded_time_scale


def _report(root, variant, rule, time_scales, results):
    by_condition = defaultdict(list)
    for run_identifier, cells, _, _ in results:
        by_condition[_condition(run_identifier)].append(cells)

    def accuracy(key):
        values = []
        for runs in by_condition.values():
            c = sum(cells[key][0] for cells in runs)
            n = sum(cells[key][1] for cells in runs)
            if n:
                values.append(100.0 * c / n)
        return statistics.mean(values) if values else None

    def best_count(column):
        """条件ごとに正解率が最も高い T の数（混ぜた予測）。"""
        counts = defaultdict(int)
        for runs in by_condition.values():
            acc = {}
            for T in time_scales:
                c = sum(cells[(T, "mix", column)][0] for cells in runs)
                n = sum(cells[(T, "mix", column)][1] for cells in runs)
                acc[T] = c / n if n else -1
            counts[max(acc, key=acc.get)] += 1
        return counts

    mismatches = [m for _, _, m, _ in results if m is not None]
    recorded = sorted({T for _, _, _, T in results})
    columns = ("全体", *PERIOD_NAMES)
    lines = [f"# Fixed Share の再配分の率 α'=1/T の感度（規則 {rule}、記録した変種 {variant}、再実験なし）", "",
             f"- 入力: `{root}`。run {len(results)}、条件 {len(by_condition)}。正解率は同期の版のモデル別の確率から作った予測（版の混合を含まない）。",
             "  区分ごとに、条件の中で run の標本を足して正解率を出し、条件の等重みで平均する。",
             f"- 記録した T: {recorded}。" + (f"記録した T で計算し直した混ぜた予測と実際の run の正誤が違う標本: {sum(mismatches)}（run {len(mismatches)}）。"
                                              if mismatches else "規則が記録した変種と違うので、実際の run との一致は確かめられない（記録した変種で別に確かめる）。"),
             "- 学習・割り当て・通信は記録した run のまま（予測の重みだけを事後に変える）。MAC と経過時間は測っていない。", "",
             "| T（α'=1/T） | 予測 | " + " | ".join(columns) + " |", "|---|---|" + "---|" * len(columns)]
    for T in time_scales:
        for name, label in (("mix", "混ぜた予測"), ("max", "重みが最大の1モデル")):
            lines.append(f"| {T} | {label} | " + " | ".join(f"{accuracy((T, name, c)):.3f}" for c in columns) + " |")
    lines += ["", "## 条件ごとに混ぜた予測の正解率が最も高い T の数", "", "| 区分 | " + " | ".join(f"T={T}" for T in time_scales) + " |",
              "|---|" + "---|" * len(time_scales)]
    for column in ("全体", "0-50", "500以上"):
        counts = best_count(column)
        lines.append(f"| {column} | " + " | ".join(str(counts.get(T, 0)) for T in time_scales) + " |")
    return lines


def main(command_arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recorded-variant", required=True)
    parser.add_argument("--rule", default=None, help="重みを計算し直す規則（既定は記録した変種）")
    parser.add_argument("--time-scales", nargs="+", type=int, default=[30, 120, 480])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    arguments = parser.parse_args(command_arguments)
    root = arguments.root.resolve()
    rule = arguments.rule or arguments.recorded_variant
    archive, tables = _read_tables(root / arguments.recorded_variant)
    jobs = []
    for run_identifier, payload in iterate_probability_traces(root / arguments.recorded_variant):
        jobs.append((run_identifier, payload, rule, arguments.time_scales, archive, tables[run_identifier],
                     arguments.recorded_variant))
        if arguments.limit is not None and len(jobs) >= arguments.limit:
            break
    if arguments.workers > 1:
        with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
            results = list(executor.map(_run, jobs))
    else:
        results = list(map(_run, jobs))
    lines = _report(root, arguments.recorded_variant, rule, arguments.time_scales, results)
    suffix = "" if arguments.limit is None else f"_limit{arguments.limit}"
    path = root / f"analysis_share_rate_sensitivity_{rule}{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
