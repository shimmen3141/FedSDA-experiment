"""理論の文書の主張2・4の神経網の比較を、重みの更新の方式ごとに、記録から並べて出す（研究ツール、再実験なし）。

問い（2026-12-21）: 理論の文書の基本形（最小形・対数損失・学習率1、変種 `log-loss-weights`）、改善（学習率の混合、
`learning-rate-mixture-log-loss-weights`）、比較（論文の今の既定＝誤りの方式、`product-default`）で、
- 主張2: 混ぜた予測（実際の予測）と、今のモデル1つで予測する固い予測（最小形の `minimal-hard-prediction`）、
  同じ重みで最大の1モデルの差。
- 主張4: 同期の時点と局所の2つの状態を混ぜた予測（実際の予測）と、同じ重みで同期の時点のモデルだけを混ぜた予測の差
  （集約の間隔ごと）。局所の状態だけの予測は記録に無いので出さない。
- 主張3: クライアントにとって初めてのコンセプトの区間を、他のクライアントがその前に経験していたか（標本の番号は全クライアントで
  同じ時刻とみなす）で分け、前に見たコンセプトへの戻りと並べて、実際の予測と固い予測の差を出す。
を、同じ定義・同じ平均の仕方で並べる。

正誤の列（run の `runs.zip` の NPZ）:
- 実際の予測: `sample_prediction.combined_prediction_is_correct`
- 同期の時点だけ: `sample_prediction.fixed_share_weighted_prediction_is_correct`（同じ重みで同期の時点のモデルの確率を混ぜる）
- 重みが最大の1モデル: `sample_prediction.maximum_weight_model_prediction_is_correct`
- 固い予測: 固い予測の run の `sample_prediction.combined_prediction_is_correct`
平均: run ごとに正解率を出し、条件（データ×間隔）の中で種を平均し、条件を等しい重みで平均する。期間は
`selection_versus_mixture` と同じ（真の概念の変化からの経過）。固い予測の run とは、データ・間隔・種で対にし、
真の概念の列と変化の記録が一致することを確かめる。

使い方: `python -m tools.research_prediction_weight_rules.base_form_claims <重みの変種の結果の根> <固い予測の構成のディレクトリ>`
出力: `<重みの変種の結果の根>/analysis_base_form_claims.md`
"""

import argparse
import io
import re
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPOSITORY_ROOT))

from tools.research_prediction_weight_rules.selection_versus_mixture import PERIOD_NAMES, _period_index  # noqa: E402

VARIANTS = (
    ("log-loss-weights", "基本形（対数損失・学習率1）"),
    ("learning-rate-mixture-log-loss-weights", "改善（学習率の混合）"),
    ("product-default", "比較（誤りの方式）"),
)
ACTUAL = "sample_prediction.combined_prediction_is_correct"
SYNCHRONIZED = "sample_prediction.fixed_share_weighted_prediction_is_correct"
MAXIMUM = "sample_prediction.maximum_weight_model_prediction_is_correct"
CONCEPT = "sample_prediction.observed_concept_id"
CHANGE_KEYS = ("concept_change.client_id", "concept_change.first_new_concept_sample_index")
PERIODS = ("全体", "0-50", "500以上")
VISIT_GROUPS = ("初めて・他が経験済み", "初めて・全体で初めて", "戻り")


def _visit_groups(concepts):
    """(client, sample) ごとの区分の番号（-1 最初のコンセプト、0 初めて・他が経験済み、1 初めて・全体で初めて、2 戻り）。"""
    clients, samples = concepts.shape
    first_seen = {}
    for c in range(clients):
        for concept in np.unique(concepts[c]):
            first_seen.setdefault(int(concept), {})[c] = int(np.argmax(concepts[c] == concept))
    out = np.full(concepts.shape, -1, dtype=int)
    for c in range(clients):
        seen = set()
        current = None
        state = -1
        for i in range(samples):
            concept = int(concepts[c, i])
            if concept != current:
                if current is not None:
                    if concept in seen:
                        state = 2
                    else:
                        others = [t for other, t in first_seen[concept].items() if other != c]
                        state = 0 if others and min(others) < i else 1
                seen.add(concept)
                current = concept
            out[c, i] = state
    return out


def _key(run_identifier):
    """`<データ>_interval<I>_seed<s>_<hash>` から hash を除く（構成ごとに hash が違う）。"""
    return re.sub(r"_[0-9a-f]+$", "", run_identifier)


def _condition(key):
    return re.sub(r"_seed\d+$", "", key)


def _tables(archive):
    with zipfile.ZipFile(archive) as packed:
        for name in sorted(packed.namelist()):
            if name.endswith(".npz"):
                yield _key(Path(name).stem), dict(np.load(io.BytesIO(packed.read(name))))


def _accuracy(values, mask):
    count = int(mask.sum())
    return None if count == 0 else 100.0 * float(values[mask].sum()) / count


def collect(root, hard_directory):
    hard = {}
    for key, table in _tables(Path(hard_directory) / "fedsda" / "runs.zip"):
        hard[key] = table
    # results[variant][condition][quantity][period] = [run ごとの値]
    results = {}
    checks = {}
    for variant, _ in VARIANTS:
        per_condition = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        paired = mismatched = 0
        for key, table in _tables(Path(root) / variant / "fedsda" / "runs.zip"):
            hard_table = hard[key]
            if not np.array_equal(table[CONCEPT], hard_table[CONCEPT]) or any(
                not np.array_equal(table[k], hard_table[k]) for k in CHANGE_KEYS
            ):
                mismatched += 1
                continue
            paired += 1
            period = _period_index(table)
            masks = {"全体": np.ones(period.shape, dtype=bool)}
            for name in PERIODS[1:]:
                masks[name] = period == PERIOD_NAMES.index(name)
            visits = _visit_groups(table[CONCEPT])
            for index, name in enumerate(VISIT_GROUPS):
                masks["訪問:" + name] = visits == index
                masks["訪問:" + name + "/0-50"] = (visits == index) & (period == PERIOD_NAMES.index("0-50"))
            arrays = {
                "実際": table[ACTUAL].astype(bool),
                "同期だけ": table[SYNCHRONIZED].astype(bool),
                "最大重み": table[MAXIMUM].astype(bool),
                "固い予測": hard_table[ACTUAL].astype(bool),
            }
            for name, mask in masks.items():
                per_condition[_condition(key)]["標本数:" + name]["n"].append(int(mask.sum()))
                values = {q: _accuracy(a, mask) for q, a in arrays.items()}
                if any(v is None for v in values.values()):
                    continue
                for q, v in values.items():
                    per_condition[_condition(key)][q][name].append(v)
        results[variant] = per_condition
        checks[variant] = (paired, mismatched)
    return results, checks


def _mean_over_conditions(per_condition, quantity, period, interval=None, minus=None):
    values = []
    for condition, quantities in per_condition.items():
        if interval is not None and not condition.endswith(f"_interval{interval}"):
            continue
        a = quantities[quantity][period]
        if not a:
            continue
        if minus is None:
            values.append(statistics.mean(a))
        else:
            values.append(statistics.mean(x - y for x, y in zip(a, quantities[minus][period], strict=True)))
    return statistics.mean(values) if values else float("nan")


def _share(per_condition, key):
    return statistics.mean(
        statistics.mean(quantities["標本数:" + key]["n"]) / statistics.mean(quantities["標本数:全体"]["n"]) * 100.0
        for quantities in per_condition.values()
    )


def report(root, hard_directory, results, checks):
    lines = [
        "# 主張2・4の神経網の比較を、重みの更新の方式ごとに並べる（記録から、再実験なし）",
        "",
        f"- 入力: `{root}` の各変種の `fedsda/runs.zip`、固い予測は `{hard_directory}`。",
        "- 平均: run ごとの正解率（%）、条件の中で種を平均、条件を等しい重みで平均。差は pp（同じ run の対の差）。",
        "- 同期だけ: 同じ重みで同期の時点のモデルだけを混ぜた予測（2つの状態を混ぜない）。局所の状態だけの予測は記録に無い。",
        "- 学習・割り当て・通信・計算量は3つの変種で同じ（`analysis_prediction_weight_rules.md` の照合）。経過時間は run ごとに未保存。",
        "",
        "## 照合",
        "",
    ]
    for variant, label in VARIANTS:
        paired, mismatched = checks[variant]
        lines.append(f"- {label}: 固い予測の run と対にできた run {paired}、真の概念の列・変化の記録が合わない run {mismatched}。")
    lines += ["", "## 正解率と差（全体・変化の直後0〜50標本・変化から500標本以降）", ""]
    header = "| 方式 | 間隔 | 期間 | 実際の予測 | 実際 − 固い予測 | 実際 − 同期だけ | 同期だけ − 最大重み |"
    lines += [header, "|---|---|---|---|---|---|---|"]
    for variant, label in VARIANTS:
        per_condition = results[variant]
        for interval in (None, 50, 500):
            for period in PERIODS:
                row = [
                    label,
                    "全体" if interval is None else str(interval),
                    period,
                    f"{_mean_over_conditions(per_condition, '実際', period, interval):.3f}",
                    f"{_mean_over_conditions(per_condition, '実際', period, interval, '固い予測'):+.3f}",
                    f"{_mean_over_conditions(per_condition, '実際', period, interval, '同期だけ'):+.3f}",
                    f"{_mean_over_conditions(per_condition, '同期だけ', period, interval, '最大重み'):+.3f}",
                ]
                lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## 訪問の区分ごとの実際 − 固い予測（主張3。区分に標本の無い run は除く）", "",
              "| 方式 | " + " | ".join(f"{v} | {v}/0-50" for v in VISIT_GROUPS) + " |",
              "|---|" + "---|" * (2 * len(VISIT_GROUPS))]
    for variant, label in VARIANTS:
        per_condition = results[variant]
        cells = []
        for v in VISIT_GROUPS:
            for key in ("訪問:" + v, "訪問:" + v + "/0-50"):
                cells.append(f"{_mean_over_conditions(per_condition, '実際', key, None, '固い予測'):+.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "標本の割合（基本形、条件の等重みの平均）: "
              + "、".join(f"{v} {_share(results[VARIANTS[0][0]], '訪問:' + v):.1f}%" for v in VISIT_GROUPS)]
    path = Path(root) / "analysis_base_form_claims.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(command_arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("hard_directory", type=Path)
    arguments = parser.parse_args(command_arguments)
    root = arguments.root.resolve()
    hard_directory = arguments.hard_directory.resolve()
    results, checks = collect(root, hard_directory)
    print(report(root, hard_directory, results, checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
