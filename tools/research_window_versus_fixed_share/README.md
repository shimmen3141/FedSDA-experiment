# 窓の規則と Fixed Share の比較（研究ツール）

直近 W 標本で平均の誤りが最小のモデルを1つ選ぶ規則（窓の規則）と、FedHASP の重み（Fixed Share）を比べる。製品は変えない。記録は[2026-12-15の検証](../../docs/research/fedhasp-window-versus-fixed-share-verification-20261215.md)。

- `toy.py`：自作の小さな2値分類の例（E1・E3）。比べ方を公平にし（Fixed Share にも学習率と再配分の率を後から選ばせる）、正解率・期待の誤り（1−p）・対数損失の3つで測る。FedHASP に近づける要因（予測の確信、モデルの数、共通の難しさ、新しいモデルが学習で良くなる）を1つずつ足す。
  `python -m tools.research_window_versus_fixed_share.toy <出力.md> [--runs 50]`（手元で約40秒）
- `variable_share_replay.py`：FedHASP の確率の記録で、再配分を Variable Share（外さないモデルは重みを手放さない）に替えた重みを計算し直す（再実験なし）。`python -m tools.research_window_versus_fixed_share.variable_share_replay <結果の根> --recorded-variant <変種> [--time-scale 30] [--workers 12]`
- `share_rate_sensitivity.py`：FedHASP の確率の記録で、再配分の率 α'=1/T を変えて重みを計算し直し、正解率の感度を見る（再実験なし）。`python -m tools.research_window_versus_fixed_share.share_rate_sensitivity <結果の根> --recorded-variant <変種> [--rule <規則>] [--time-scales 30 120 480] [--workers 12]`
- `fedhasp_breakdown.py`：FedHASP の確率の記録（`research_prediction_weight_rules` の `probability_trace.py`）から、記録の重みの混合・最大の1モデル・窓の規則の正解率を、コンセプトの訪問（初回・初めて・戻り）、変化からの期間、保有モデル数に分けて数える（E4、再実験なし）。
  `python -m tools.research_window_versus_fixed_share.fedhasp_breakdown <結果の根> --recorded-variant <変種> [--windows 5 30 100] [--workers 12]`（手元12並列で数分）
