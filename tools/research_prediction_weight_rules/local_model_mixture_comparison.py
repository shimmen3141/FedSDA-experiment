"""最小形で、ローカルモデルだけ・配布時のモデルだけ・2つの状態を混ぜた予測を比べる（研究ツール、再実験なし）。

問い: 理論の文書の主張4（2つの状態を混ぜる）で、ローカルモデルだけを混ぜる構成（`--base minimal-local-model-mixture`）は、
2つの状態を混ぜた予測（`--base minimal-soft-prediction`）と、同じ重みで配布時のモデルだけを混ぜた予測に対してどれだけ違うか。

対: データ・間隔・seed が同じ run。学習が同じこと（予測・重みの診断を除く要約の全列）と、真の概念の列・変化の記録の一致を確かめる。
正誤の列: 「2つの状態」「ローカルだけ」は各構成の `combined_prediction_is_correct`、「配布時だけ」は2つの状態の構成の
`fixed_share_weighted_prediction_is_correct`。
平均: run ごとの正解率、条件（データ×間隔）の中で seed を平均、条件を等しい重みで平均。

使い方: `python -m tools.research_prediction_weight_rules.local_model_mixture_comparison <2つの状態の根> <ローカルだけの根>`
出力: `<ローカルだけの根>/analysis_local_model_mixture_comparison.md`
"""

import argparse
import io
import statistics
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.research_prediction_weight_rules.analyze import (
    _RESOURCE_COLUMNS,
    _non_prediction_columns,
    _read_summary,
    _sweep_wall_times,
)
from tools.research_prediction_weight_rules.base_form_claims import (
    ACTUAL,
    CHANGE_KEYS,
    CONCEPT,
    SYNCHRONIZED,
    _condition,
    _key,
)
from tools.research_prediction_weight_rules.selection_versus_mixture import PERIOD_NAMES, _period_index

VARIANTS = ("log-loss-weights", "learning-rate-mixture-log-loss-weights", "product-default")
QUANTITIES = ("2つの状態", "ローカルだけ", "配布時だけ")
PERIODS = ("全体", *PERIOD_NAMES)


def _members(archive):
    with zipfile.ZipFile(archive) as packed:
        return {_key(Path(name).stem): name for name in packed.namelist() if name.endswith(".npz")}


def _compare_chunk(both_archive, local_archive, pairs):
    rows = []
    with zipfile.ZipFile(both_archive) as both_zip, zipfile.ZipFile(local_archive) as local_zip:
        for key, both_name, local_name in pairs:
            both = np.load(io.BytesIO(both_zip.read(both_name)))
            local = np.load(io.BytesIO(local_zip.read(local_name)))
            same_stream = all(np.array_equal(both[k], local[k]) for k in (CONCEPT, *CHANGE_KEYS))
            period = _period_index(both)
            arrays = (both[ACTUAL].astype(bool), local[ACTUAL].astype(bool), both[SYNCHRONIZED].astype(bool))
            values = {}
            for name in PERIODS:
                mask = np.ones(period.shape, bool) if name == "全体" else period == PERIOD_NAMES.index(name)
                if mask.any():
                    values[name] = [100.0 * float(a[mask].mean()) for a in arrays]
            rows.append((key, same_stream, values))
    return rows


def _by_key(directory):
    return {_key(identifier): row for identifier, row in _read_summary(directory).items()}


def _condition_means(rows, period, a, b, interval):
    grouped = defaultdict(list)
    for key, _, values in rows:
        condition = _condition(key)
        if period in values and (interval is None or condition.endswith(f"_interval{interval}")):
            grouped[condition].append(values[period][a] - (values[period][b] if b is not None else 0.0))
    return {condition: statistics.mean(v) for condition, v in sorted(grouped.items())}


def compare(both_root, local_root, workers):
    futures = {}
    learning = {}
    with ProcessPoolExecutor(workers) as pool:
        for variant in VARIANTS:
            both_archive, local_archive = (
                root / variant / "fedsda" / "runs.zip" for root in (both_root, local_root)
            )
            both_members, local_members = _members(both_archive), _members(local_archive)
            if set(both_members) != set(local_members):
                raise ValueError(f"{variant}: run の組が一致しない")
            pairs = [(k, both_members[k], local_members[k]) for k in sorted(both_members)]
            futures[variant] = [
                pool.submit(_compare_chunk, both_archive, local_archive, pairs[i::4]) for i in range(4)
            ]
            both_rows, local_rows = _by_key(both_root / variant), _by_key(local_root / variant)
            different = defaultdict(int)
            for key, row in both_rows.items():
                left, right = _non_prediction_columns(row), _non_prediction_columns(local_rows[key])
                for column in left.keys() | right.keys():
                    if column != "run_identifier" and left.get(column) != right.get(column):
                        different[column] += 1
            learning[variant] = (len(pairs), dict(different), both_rows, local_rows)
        results = {v: sorted(row for f in fs for row in f.result()) for v, fs in futures.items()}

    lines = [
        "# 最小形：2つの状態を混ぜた予測・ローカルモデルだけ・配布時のモデルだけの比較（再実験なし）",
        "",
        f"- 2つの状態・配布時だけ: `{both_root}`、ローカルだけ: `{local_root}`。",
        "- 正解率は%、差は pp。run ごと→条件の中で seed を平均→条件を等しい重みで平均。",
        "- 「配布時だけ」は、2つの状態の構成の run の重みで配布時のモデルを混ぜた予測の正誤（別の run ではない）。",
        "",
        "## 照合と標準指標",
        "",
    ]
    for variant in VARIANTS:
        count, different, both_rows, local_rows = learning[variant]
        streams = sum(not same for _, same, _ in results[variant])
        lines.append(f"- {variant}: 対 {count}、真の概念の列・変化の記録の不一致 {streams}、要約で違う列（run の数）{different or 'なし'}")
        for label, root, rows in (("2つの状態", both_root, both_rows), ("ローカルだけ", local_root, local_rows)):
            resources = "、".join(
                f"{name} {statistics.mean(sum(float(r[c]) for c in columns) for r in rows.values()):.6g}"
                for name, columns in _RESOURCE_COLUMNS.items()
            )
            minutes = "、".join(f"{m:.1f}分" for _, _, m in _sweep_wall_times(root / variant)) or "記録なし"
            lines.append(f"  - {label}: run の平均 {resources}。掃引の時間 {minutes}（run ごとの時間は記録なし）")
    lines += [
        "",
        "## 正解率と差",
        "",
        "| 重みの方式 | 間隔 | 期間 | 2つの状態 | ローカルだけ | 配布時だけ | 2つの状態 − ローカルだけ（正の条件） | ローカルだけ − 配布時だけ（正の条件） |",
        "|" + "---|" * 8,
    ]
    for variant in VARIANTS:
        for interval in (None, 50, 500):
            for period in PERIODS:
                cells = [
                    f"{statistics.mean(_condition_means(results[variant], period, q, None, interval).values()):.3f}"
                    for q in range(3)
                ]
                for a, b in ((0, 1), (1, 2)):
                    d = list(_condition_means(results[variant], period, a, b, interval).values())
                    cells.append(f"{statistics.mean(d):+.3f}（{sum(x > 0 for x in d)}/{len(d)}）")
                lines.append(f"| {variant} | {interval or '全体'} | {period} | " + " | ".join(cells) + " |")
    lines += ["", "## 条件ごとの全体の差", "", "| 重みの方式 | 条件 | 2つの状態 − ローカルだけ | ローカルだけ − 配布時だけ |", "|" + "---|" * 4]
    for variant in VARIANTS:
        first = _condition_means(results[variant], "全体", 0, 1, None)
        second = _condition_means(results[variant], "全体", 1, 2, None)
        lines += [f"| {variant} | {c} | {first[c]:+.3f} | {second[c]:+.3f} |" for c in first]
    path = local_root / "analysis_local_model_mixture_comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(command_arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("both_root", type=Path)
    parser.add_argument("local_root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args(command_arguments)
    print(compare(arguments.both_root.resolve(), arguments.local_root.resolve(), arguments.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
