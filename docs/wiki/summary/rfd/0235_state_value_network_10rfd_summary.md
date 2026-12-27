---
title: 実際の報酬から学ぶ、Q から独立した状態価値 V を DefaultDQNAgent に足す
page_kind: サマリ
material: "[[docs/memo/0235_state_value_network_10rfd.md|0235_state_value_network_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
updated: 2026-12-27
---
# 実際の報酬から学ぶ、Q から独立した状態価値 V を DefaultDQNAgent に足す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0235　実際の報酬から学ぶ、Q から独立した状態価値 V を DefaultDQNAgent に足す](../../../../docs/memo/0235_state_value_network_10rfd.md) blob:2ff06e11d4a246e8085fa8fb35c0621670533a4f

## 要点

- 課題 51b760 の設計。行動の選択と Q の TD 学習の作りを変えずに、実際の報酬の割引収益から状態価値 V を学び、推論で名前で取り出せるようにする。
- V は、Q の Network の公開した特徴を受け取る別の小さな Network で出す。target の複製は持たず、専用の optimizer と学習率で更新する。
- 教師は、環境の報酬に V 専用の定数を掛けた割引収益だけである。分からない行と、上位エピソード記憶の行は損失に入れない。
- V の無い重みから、V だけを初期値で始められる。Q の学習率を 0 にすれば V だけを学べる。
- 従来の診断の `state_value`（合法手の最大の Q、Munchausen 有効時は soft 価値）は `q_state_value` に改名し、Trace の見出しを `V_q` にした。
- 2026-12-26 に実装済み。既定では無効。[実装記録](../../../memo/0235_state_value_network_20impl.md#完了報告)に検証した範囲を記載している。

## 内容

### 1. 問題とゴール

- 合法手の最大の Q は、状態どうしを比べるには数値の精度が足りないことがある。導入前に使えた状態価値は、最大の Q と、Q を合成する部品の Dueling の `v` だけだった。
- 含めないもの: V を行動・TD 目標・優先度に使うこと、分布の出力や TD の教師、RainbowAgent・PPO・MuZero への追加、個別の利用側への組み込みと性能の実験。
- V の損失を特徴へ流すと Q の学習が良くなるか悪くなるかは、anet では測っていない。前提が欠けたまま、止める・流すの両方を選べるようにした。

### 3. 確定事項

- 特徴への勾配は `learner.state_value.feature_gradient` の `stop`（既定）と `merge` で選ぶ。skip や内的報酬の勾配を分ける構成の `merge` は、Q 側（外的側）に入れる。
- 打ち切りのエピソードは `truncation_mode` の `exclude`（既定）と `terminal` で選ぶ。
- どちらの扱いにも不利益がある。`exclude` は早く終わったエピソードの価値に寄り、`terminal` は打ち切りに近い行で低くずれる。
- 損失は、標本の重みを掛けた 2 乗誤差を、教師のある行の数で割る。割引率は外的報酬の `learner.gamma` で、途中で変わる設定では V を有効にできない。
- Replay へは、報酬の成分のあとに環境の報酬の列を足して渡し、割引収益の欄を名前つきで複数持つ。
- FP16 の AMP、τ に依る入力、V の Network の Noisy の層は、構築時にエラーにする。

### 4. 利用者向けの仕様

- `state_value.enabled = true` だけで動く。V の Network の既定は、`main_feature` を幅 128 の層 2 つに通し、1 値を出す形である。
- 推論キーは `state-value-net.forward`、出力キーは `state_value`。HeatMap の画面、画像メトリクス、評価の Trace（列を足したときだけ）で使える。評価の Actor が重みの写しで動く場合、Trace の V は同じ時点で写した online の Q と V で計算する。写しを持たない場合は step ごとに学習中の重みを読む。
- V は、探索を含む学習の Actor の価値で、評価の Greedy の価値ではない。教師はエピソードの終わりに近い状態ほど多く、Replay に残る長さより前の状態には付かない。
- メトリクスは `metrics.scalar.@state_value` の 6 本（損失、教師のある行の割合、予測と教師の平均、説明分散、勾配のノルム）で、既定の連鎖には入れない。
- V を持つ重みを V 無効の設定で読むと、エラーになる。
- 手元の設定に `$agent_step state_value` の列が残っていると、V 有効時は V の予測に変わり、既定の無効時は空欄になる。従来の値は `q_state_value` で読む。Head 別の旧キー `extrinsic_state_value` と `intrinsic_state_value` は、評価の Trace 画面で最初に値を読むときに停止する。

### 5〜6. 実装契約と受入

- V 有効（`stop`）と無効で、同じ seed と同じ遷移から更新した Q の重みと優先度が一致することを、skip・内的報酬・スペクトル正規化を含む構成で確かめる。`merge` では、特徴の重みの勾配が Q だけの勾配に `loss_weight` 倍した V の損失の勾配を足した値になることを確かめる。
- 教師の値、打ち切り、上書き、記憶の行の除外、checkpoint の 4 通り、改名の検索などを、全部で 25 項で受け入れる。V 無効で 6 構成の短い Run を実装前後で比較し、実時間と資源を除く全 scalar のタグ・ステップ・値が一致することを確かめる。
- 設定のエラー文を検査する道具（RFD0194）は、今のコードでも期待の一覧と 66 組ずれている。受入は、実装の前と後で差が変わらないこととし、ずれの直しは課題 cfa28e で扱う。

### 8. 範囲外の候補

- 勾配を分けて返す形、打ち切りから遠い行だけを使う形、FP16 の AMP、Q の計算を省くモード、skip との共通化、損失を束の大きさで割る形、教師のある行が終わりから何 step 前かのメトリクス。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
