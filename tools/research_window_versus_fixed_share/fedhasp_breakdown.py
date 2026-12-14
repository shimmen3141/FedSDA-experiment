"""FedHASP の確率の記録で、Fixed Share が窓の規則に勝つ標本を区分ごとに数える（E4、研究ツール、再実験なし）。

問い（2026-12-15）: 自作の単純な例では、幅を合わせた窓の規則が Fixed Share に勝つことがあるのに、FedHASP の実験では
どの窓の幅も Fixed Share に届かなかった。どの標本で差が出ているか。

予測は `simple_selection_baselines.py` と同じ手順で作る（同じ関数 `_simple_predictions` を使う）:
- `fs-mix`: 記録した重みで混ぜた予測（記録した変種の Fixed Share）。
- `fs-max`: 同じ重みが最大の1モデル（重みで「選ぶ」だけの規則。窓の規則と同じく1モデルを選ぶ）。
- `window-best-W`: 直近 W 行の損失の平均が最小のモデル。

区分（標本ごと）:
- コンセプトの訪問: `初回`（クライアントの最初のコンセプトの区間）、`初めて`（変化の後、そのクライアントが初めて見るコンセプト）、
  `戻り`（変化の後、そのクライアントが前に見たコンセプト）。コンセプトは `sample_prediction.observed_concept_id`。
- 変化からの期間: `selection_versus_mixture.PERIOD_NAMES`（初期・0-50・50-100・100-200・200-500・500以上）。
- 予測の時点の保有モデル数: 1・2・3・4以上。

使い方: `python -m tools.research_window_versus_fixed_share.fedhasp_breakdown <結果の根> --recorded-variant <変種> [--windows 5 30 100] [--workers n]`
出力: `<結果の根>/analysis_window_versus_fixed_share_breakdown_<変種>.md`
"""

import argparse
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
from tools.research_prediction_weight_rules.simple_selection_baselines import _simple_predictions  # noqa: E402

_CONCEPT = "sample_prediction.observed_concept_id"
_HELD_COUNT = "sample_prediction.held_model_count_at_prediction"
_FIXED_SHARE_CORRECT = "sample_prediction.fixed_share_weighted_prediction_is_correct"
VISITS = ("初回", "初めて", "戻り")
HELD = ("1", "2", "3", "4以上")


def visit_index(concepts):
    """(client, sample) のコンセプトから、訪問の区分の番号（0 初回・1 初めて・2 戻り）。"""
    out = np.zeros(concepts.shape, dtype=int)
    for c in range(concepts.shape[0]):
        seen = set()
        current = None
        state = 0
        for i, concept in enumerate(concepts[c]):
            if concept != current:
                if current is None:
                    state = 0
                else:
                    state = 2 if concept in seen else 1
                seen.add(concept)
                current = concept
            out[c, i] = state
    return out


def _run(arguments):
    run_identifier, payload, windows, archive, table_name = arguments
    table = _load_table(archive, table_name)
    shape = table[_FIXED_SHARE_CORRECT].shape
    names = ["fs-mix", "fs-max"] + [f"window-best-{w}" for w in windows]
    correct = {name: np.zeros(shape, dtype=bool) for name in names}
    covered = np.zeros(shape, dtype=bool)
    for client_id, events in payload["clients"].items():
        for sample_index, results in _simple_predictions(events, windows):
            covered[client_id, sample_index] = True
            correct["fs-mix"][client_id, sample_index] = results["recorded-mix"][0]
            correct["fs-max"][client_id, sample_index] = results["recorded-max"][0]
            for w in windows:
                correct[f"window-best-{w}"][client_id, sample_index] = results[f"window-best-{w}"][0]
    mismatch = int(np.sum((table[_FIXED_SHARE_CORRECT].astype(bool) != correct["fs-mix"]) & covered))
    period = _period_index(table)
    visit = visit_index(table[_CONCEPT])
    held = np.minimum(table[_HELD_COUNT], 4) - 1
    cells = {}
    for name in names:
        for key, mask in _masks(period, visit, held).items():
            m = mask & covered
            cells[(name, key)] = (int(correct[name][m].sum()), int(m.sum()))
    return run_identifier, cells, mismatch


def _masks(period, visit, held):
    masks = {("全体",): np.ones(period.shape, dtype=bool)}
    for i, v in enumerate(VISITS):
        masks[("訪問", v)] = visit == i
    for i, p in enumerate(PERIOD_NAMES):
        masks[("期間", p)] = period == i
    for i, h in enumerate(HELD):
        masks[("保有", h)] = held == i
    for i, v in enumerate(VISITS):
        for j, p in enumerate(PERIOD_NAMES):
            masks[("訪問×期間", v, p)] = (visit == i) & (period == j)
    return masks


def _report(root, variant, windows, results):
    by_condition = defaultdict(list)
    for run_identifier, cells, _ in results:
        by_condition[_condition(run_identifier)].append(cells)
    names = ["fs-mix", "fs-max"] + [f"window-best-{w}" for w in windows]
    keys = list(results[0][1].keys())
    keys = list(dict.fromkeys(k for _, k in keys))

    def accuracy(name, key):
        """条件ごとに run の標本を足して正解率を出し、条件の等重みで平均する（標本の無い条件は除く）。"""
        values = []
        for runs in by_condition.values():
            c = sum(cells[(name, key)][0] for cells in runs)
            n = sum(cells[(name, key)][1] for cells in runs)
            if n:
                values.append(100.0 * c / n)
        return (statistics.mean(values) if values else None), len(values)

    def samples(key):
        return sum(cells[("fs-mix", key)][1] for runs in by_condition.values() for cells in runs)

    mismatches = sum(m for _, _, m in results)
    lines = [f"# FedHASP の記録で、Fixed Share が窓の規則に勝つ標本の区分（記録した変種 {variant}、再実験なし）", "",
             f"- 入力: `{root}`。run {len(results)}、条件 {len(by_condition)}。正解率は同期の版のモデル別の確率から作った予測（版の混合を含まない）。",
             "  区分ごとに、条件の中で run の標本を足して正解率を出し、標本のある条件の等重みで平均する。差は pp。",
             f"- 確かめたこと: 記録の重みで作った `fs-mix` と、実際の run の Fixed Share の正誤が違う標本 {mismatches}。",
             "- 区分: 訪問（初回＝クライアントの最初のコンセプト、初めて＝変化の後に初めて見るコンセプト、戻り＝前に見たコンセプト）、"
             "変化からの期間、予測の時点の保有モデル数。", "",
             "| 区分 | 標本の数 | 条件の数 | fs-mix | fs-max | " + " | ".join(f"W={w}" for w in windows)
             + " | " + " | ".join(f"W={w}−fs-max" for w in windows) + " | " + " | ".join(f"W={w}−fs-mix" for w in windows) + " |",
             "|---|" + "---|" * (4 + 3 * len(windows))]
    for key in keys:
        mix, count = accuracy("fs-mix", key)
        if mix is None:
            continue
        mx, _ = accuracy("fs-max", key)
        ws = [accuracy(f"window-best-{w}", key)[0] for w in windows]
        lines.append("| " + " / ".join(key) + f" | {samples(key)} | {count} | {mix:.3f} | {mx:.3f} | "
                     + " | ".join(f"{v:.3f}" for v in ws) + " | "
                     + " | ".join(f"{v - mx:+.3f}" for v in ws) + " | " + " | ".join(f"{v - mix:+.3f}" for v in ws) + " |")
    return lines


def main(command_arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recorded-variant", required=True)
    parser.add_argument("--windows", nargs="+", type=int, default=[5, 30, 100])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    arguments = parser.parse_args(command_arguments)
    root = arguments.root.resolve()
    archive, tables = _read_tables(root / arguments.recorded_variant)
    jobs = []
    for run_identifier, payload in iterate_probability_traces(root / arguments.recorded_variant):
        jobs.append((run_identifier, payload, arguments.windows, archive, tables[run_identifier]))
        if arguments.limit is not None and len(jobs) >= arguments.limit:
            break
    if arguments.workers > 1:
        with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
            results = list(executor.map(_run, jobs))
    else:
        results = list(map(_run, jobs))
    lines = _report(root, arguments.recorded_variant, arguments.windows, results)
    suffix = "" if arguments.limit is None else f"_limit{arguments.limit}"
    path = root / f"analysis_window_versus_fixed_share_breakdown_{arguments.recorded_variant}{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
