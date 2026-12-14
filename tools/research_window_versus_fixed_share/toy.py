"""窓の規則（直近 W 標本で平均の誤りが最小のモデルを1つ選ぶ）と Fixed Share を、自作の小さな例で比べる（研究ツール）。

問い（2026-12-15）: 単純な2モデルの例では、幅を合わせた窓の規則が Fixed Share より余分な誤りが少なかった。
一方、FedHASP の実験では、どの窓の幅も、変化の直後と安定した期間の両方で Fixed Share に届かなかった。
(E1) 比べ方を公平にしても（Fixed Share にも再配分の率と学習率を後から選ばせる、誤りと対数損失の両方で測る）同じか。
(E3) FedHASP に近づける要因（予測の確信の強さ、モデルの数、モデルどうしで共通の難しさ、新しいモデルが学習で良くなる）
     を1つずつ足すと、どれで Fixed Share が勝つようになるか。

例の作り方（2値分類。各モデルが正解のラベルに置く確率 p だけを作る）:
- `uniform`: 2026-12-15 のスライドの例。良いモデルは U(0.2+g, 0.8+g)、悪いモデルは U(0.2, 0.8)。
- `logit`: p = sigmoid(κ(μ + ρc_t + sqrt(1-ρ²)e_m,t))。c_t はモデルに共通の標本の難しさ、e は独立、どちらも N(0,1)。
  良いモデルの μ=1、悪いモデルの μ=0。`improve` > 0 なら、初めて良くなったモデルの μ は区間の始めから 1-exp(-s/improve)
  で 0 から 1 へ上がる（2回目以降はすでに学習済みで 1）。
- 良いモデルは S 回、等間隔に入れ替わる。M 個のモデルを順に回る（M=2 なら交互。どのモデルにも何度か戻る）。

測るもの: 良いモデルを常に使った場合に対する余分な誤り（Σ(1-p)の差）と余分な対数損失（Σ-ln p の差）。変化の直後
（入れ替わりから near 標本）と安定した期間に分ける。窓の規則は選んだ1モデルの p、Fixed Share は重みで混ぜた p を使う。
Fixed Share は対数損失で重みを更新し、FedHASP と同じく再配分は w=(1-α')w'+α'/M。

使い方: `python -m tools.research_window_versus_fixed_share.toy <出力先.md> [--runs 50]`
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

WINDOWS = (1, 2, 5, 10, 20, 50, 100, 200, 500)
ETAS = (0.25, 0.5, 1.0, 2.0)
ALPHAS = (1 / 1000, 1 / 300, 1 / 120, 1 / 40, 1 / 10)
DEFAULT = (1.0, 1 / 120)   # FedHASP の対数損失の方式に近い設定（学習率1、α'=1/T、T=120）
FLOOR = 1e-12


def make_probabilities(rng, runs, n, S, M, kind, g=0.2, kappa=1.0, rho=0.0, improve=0.0):
    """(runs, n, M) の p と、各時刻の良いモデルの番号 (n,)、変化の直後かどうか (n,) を返す。"""
    seglen = n // (S + 1)
    seg = np.minimum(np.arange(n) // seglen, S)
    good = seg % M
    since = np.arange(n) - seg * seglen
    if kind == "uniform":
        p = rng.uniform(0.2, 0.8, size=(runs, n, M))
        p[:, np.arange(n), good] = rng.uniform(0.2 + g, 0.8 + g, size=(runs, n))
    else:
        mu = np.zeros((n, M))
        first_visit = seg < M          # そのモデルが初めて良くなった区間
        if improve > 0:
            ramp = 1 - np.exp(-since / improve)
            mu[np.arange(n), good] = np.where(first_visit, ramp, 1.0)
        else:
            mu[np.arange(n), good] = 1.0
        c = rng.normal(size=(runs, n, 1))
        e = rng.normal(size=(runs, n, M))
        z = kappa * (mu[None] + rho * c + math.sqrt(1 - rho * rho) * e)
        p = 1 / (1 + np.exp(-z))
    p = np.clip(p, FLOOR, 1 - 1e-9)
    near = (since < 50) & (seg > 0)
    return p, good, near


def window_choice(p, W):
    """直前の W 標本（今の標本は含まない）の平均の誤りが最小のモデルの p。同率は平均。最初の標本は一様な平均。"""
    runs, n, M = p.shape
    loss = 1 - p
    cs = np.concatenate([np.zeros((runs, 1, M)), np.cumsum(loss, axis=1)], axis=1)
    lo = np.maximum(np.arange(n) - W, 0)
    s = cs[:, np.arange(n)] - cs[:, lo]
    best = s.min(axis=2, keepdims=True)
    tie = np.isclose(s, best)
    return (p * tie).sum(axis=2) / tie.sum(axis=2)


def fixed_share_mix(p, eta, alpha):
    runs, n, M = p.shape
    w = np.full((runs, M), 1 / M)
    out = np.empty((runs, n))
    lam = -np.log(p)
    for t in range(n):
        out[:, t] = (w * p[:, t]).sum(axis=1)
        w = w * np.exp(-eta * (lam[:, t] - lam[:, t].min(axis=1, keepdims=True)))
        w /= w.sum(axis=1, keepdims=True)
        w = (1 - alpha) * w + alpha / M
    return out


def excess(chosen, p, good, near):
    best = p[:, np.arange(p.shape[1]), good]
    err = (1 - chosen) - (1 - best)
    log = -np.log(np.clip(chosen, FLOOR, 1)) + np.log(best)

    def mistakes(q):   # 2値分類で、確率が最大のクラスが外れた数（0.5 ちょうどは半分）
        return (q < 0.5) + 0.5 * (q == 0.5)

    acc = mistakes(chosen) - mistakes(best)
    out = {}
    for key, value in (("err", err), ("log", log), ("acc", acc)):
        out[key + "_near"] = float(value[:, near].sum(axis=1).mean())
        out[key + "_stable"] = float(value[:, ~near].sum(axis=1).mean())
    return out


def make_sequence(rng, runs, cfg):
    """`parts` があれば、部分ごとに作って時間の方向につなぐ（2つの状況が混ざる系列）。"""
    if "parts" not in cfg:
        return make_probabilities(rng, runs, **cfg)
    ps, goods, nears = [], [], []
    for part in cfg["parts"]:
        p, good, near = make_probabilities(rng, runs, **part)
        if goods and good[0] != goods[-1][-1]:
            near = near.copy()
            near[:50] = True
        ps.append(p)
        goods.append(good)
        nears.append(near)
    return np.concatenate(ps, axis=1), np.concatenate(goods), np.concatenate(nears)


def evaluate(cfg, runs, seed):
    rng = np.random.default_rng(seed)
    p, good, near = make_sequence(rng, runs, cfg)
    res = {"windows": {}, "fixed_share": {}}
    for W in WINDOWS:
        res["windows"][W] = excess(window_choice(p, W), p, good, near)
    for eta, alpha in itertools.product(ETAS, ALPHAS):
        res["fixed_share"][(eta, alpha)] = excess(fixed_share_mix(p, eta, alpha), p, good, near)
    # 良いモデルと他のモデル（平均）の、1標本あたりの誤りの差と対数損失の差
    best = p[:, np.arange(p.shape[1]), good]
    mask = np.ones(p.shape, dtype=bool)
    mask[:, np.arange(p.shape[1]), good] = False
    other_p = p[mask].reshape(p.shape[0], p.shape[1], p.shape[2] - 1)
    res["error_gap"] = float((best[..., None] - other_p).mean())
    res["log_gap"] = float((np.log(best[..., None]) - np.log(other_p)).mean())
    # 損失の差（悪いモデル − 良いモデル）の標準偏差（窓の規則の選び間違いの起きやすさを決める）
    res["error_gap_sd"] = float((best[..., None] - other_p).std())
    res["M"] = p.shape[2]
    return res


def total(r, metric):
    return r[metric + "_near"] + r[metric + "_stable"]


CONFIGS = {
    # E1: 2026-12-15 のスライドの3条件（uniform）
    "E1 uniform S=10 g=0.20": dict(n=5000, S=10, M=2, kind="uniform", g=0.2),
    "E1 uniform S=2 g=0.05": dict(n=5000, S=2, M=2, kind="uniform", g=0.05),
    "E1 uniform S=50 g=0.20": dict(n=5000, S=50, M=2, kind="uniform", g=0.2),
    # E3: logit の基準（uniform の S=10 g=0.2 に近い差）から、要因を1つずつ足す
    "E3 base (M=2, kappa=1)": dict(n=5000, S=10, M=2, kind="logit"),
    "E3 confident (kappa=4)": dict(n=5000, S=10, M=2, kind="logit", kappa=4.0),
    "E3 many models (M=6)": dict(n=5000, S=10, M=6, kind="logit"),
    "E3 shared difficulty (rho=0.8)": dict(n=5000, S=10, M=2, kind="logit", rho=0.8),
    "E3 improving (M=6, 200)": dict(n=5000, S=10, M=6, kind="logit", improve=200.0),
    "E3 all four": dict(n=5000, S=10, M=6, kind="logit", kappa=4.0, rho=0.8, improve=200.0),
    # T2: 2つの状況が混ざる系列。前半は変化が多く損失の差のばらつきが小さい（短い窓が良い）、
    # 後半は差が小さく長く安定（長い窓が良い）
    "T2 mixed (S=25 rho=0.8 | S=2 g=0.05)": dict(parts=[dict(n=2500, S=25, M=2, kind="logit", rho=0.8),
                                                        dict(n=2500, S=2, M=2, kind="uniform", g=0.05)]),
}


def report(results, runs):
    lines = ["# 窓の規則と Fixed Share の自作の例（E1・E3）", "",
             "`python -m tools.research_window_versus_fixed_share.toy` の出力。各条件 %d 回の平均。n=5000、変化の直後は入れ替わりから50標本。" % runs,
             "余分な誤り・余分な対数損失は、良いモデルを常に使った場合との差の和（小さいほど良い）。",
             "Fixed Share（既定）は学習率1・α'=1/120。Fixed Share（最良）は学習率 %s × α' %s の格子から後から最良を選んだもの（誤りと対数損失で別々に選ぶ）。"
             % (list(ETAS), ["1/%d" % round(1 / a) for a in ALPHAS]),
             "窓の規則（最良）は W %s から後から最良を選んだもの。" % list(WINDOWS), ""]
    for metric, name in (("acc", "余分な間違いの数（正解率で測る。FedHASP の実験と同じ）"), ("err", "余分な期待の誤り（1−p）"), ("log", "余分な対数損失")):
        lines += ["## %s" % name, "",
                  "| 条件 | 誤りの差 g | 対数損失の差 | 窓（最良 W） | 窓の直後/安定 | FS 既定 | FS 既定の直後/安定 | FS 最良（学習率, α'） | FS 最良の直後/安定 | 最良どうしで勝つ方 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name_, r in results.items():
            wb = min(r["windows"], key=lambda W: total(r["windows"][W], metric))
            fb = min(r["fixed_share"], key=lambda k: total(r["fixed_share"][k], metric))
            wr, fd, fr = r["windows"][wb], r["fixed_share"][DEFAULT], r["fixed_share"][fb]
            win = "窓" if total(wr, metric) < total(fr, metric) else "Fixed Share"
            lines.append("| %s | %.3f | %.3f | %.1f（%d） | %.1f / %.1f | %.1f | %.1f / %.1f | %.1f（%g, 1/%d） | %.1f / %.1f | %s |" % (
                name_, r["error_gap"], r["log_gap"], total(wr, metric), wb, wr[metric + "_near"], wr[metric + "_stable"],
                total(fd, metric), fd[metric + "_near"], fd[metric + "_stable"],
                total(fr, metric), fb[0], round(1 / fb[1]), fr[metric + "_near"], fr[metric + "_stable"], win))
        lines.append("")
    lines += ["## 理論の目安との照合（正解率）", "",
              "Fixed Share（既定）の変化の後の遅れの目安 ln(M/α')/(η·対数損失の差)、窓の規則の最良の幅の半分（窓の遅れの目安）、"
              "損失の差のばらつき（標準偏差/平均。小さいほど短い窓で選び間違えにくい）と、正解率での勝ち負け。", "",
              "| 条件 | 対数損失の差 | FS 既定の遅れの目安 | 窓の最良の W/2 | 誤りの差の標準偏差/平均 | 既定の FS と最良の窓で少ない方 | 直後の間違い 窓 / FS 既定 |",
              "|---|---|---|---|---|---|---|"]
    for name_, r in results.items():
        wb = min(r["windows"], key=lambda W: total(r["windows"][W], "acc"))
        fd = r["fixed_share"][DEFAULT]
        delay = math.log(r["M"] / DEFAULT[1]) / (DEFAULT[0] * r["log_gap"])
        win = "窓" if total(r["windows"][wb], "acc") < total(fd, "acc") else "Fixed Share"
        lines.append("| %s | %.3f | %.1f | %.1f | %.2f | %s | %.1f / %.1f |" % (
            name_, r["log_gap"], delay, wb / 2, r["error_gap_sd"] / r["error_gap"], win,
            r["windows"][wb]["acc_near"], fd["acc_near"]))
    lines.append("")
    for metric, name in (("acc", "余分な間違いの数"), ("err", "余分な期待の誤り")):
        lines += ["## 窓の幅ごとの%s（Fixed Share 既定・最良と並べる）" % name, "",
                  "| 条件 | " + " | ".join("W=%d" % W for W in WINDOWS) + " | FS 既定 | FS 最良 |",
                  "|---|" + "---|" * (len(WINDOWS) + 2)]
        for name_, r in results.items():
            fb = min(r["fixed_share"], key=lambda k: total(r["fixed_share"][k], metric))
            lines.append("| %s | " % name_ + " | ".join("%.1f" % total(r["windows"][W], metric) for W in WINDOWS)
                         + " | %.1f | %.1f |" % (total(r["fixed_share"][DEFAULT], metric), total(r["fixed_share"][fb], metric)))
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--runs", type=int, default=50)
    args = ap.parse_args()
    results = {}
    for i, (name, cfg) in enumerate(CONFIGS.items()):
        results[name] = evaluate(cfg, args.runs, seed=100 + i)
        print("done", name, flush=True)
    out = Path(args.output)
    out.write_text(report(results, args.runs), encoding="utf-8")
    raw = {name: {"error_gap": r["error_gap"], "log_gap": r["log_gap"],
                  "windows": {str(W): v for W, v in r["windows"].items()},
                  "fixed_share": {"%g,%g" % k: v for k, v in r["fixed_share"].items()}} for name, r in results.items()}
    out.with_suffix(".json").write_text(json.dumps({"runs": args.runs, "configs": CONFIGS, "results": raw}, ensure_ascii=False),
                                        encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
