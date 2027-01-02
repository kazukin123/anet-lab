---
title: 外的と内的の価値の分解
page_kind: サマリ
material: "[[docs/design/214_value_decomposition.jp.md|214_value_decomposition.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/methods/intrinsic_novelty.md|内的報酬による探索の比較]]"
  - "[[docs/wiki/concepts/methods/reward_scale_discount.md|報酬尺度と割引率]]"
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-27
---
# 外的と内的の価値の分解

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[外的と内的の価値の分解](../../../design/214_value_decomposition.jp.md) blob:eafef49729d1546dd06ceb8ad48d0ceb81a5ab75

## 要点

- DefaultDQN は外的と内的の価値を別々に学び、行動選択に使う値を β で結合できる。
- ReplayBuffer は成分ごとの報酬・割引率・収益を保持し、外的・内的の意味や β を扱うのは DQN 側である。
- 外的報酬と RND 由来の内的報酬は、それぞれのスケーラと終端の扱いを通す。
- 目標値・損失・優先度をどう構成するかは、分離した Head、最適化の方法と対応する。
- 診断は Head 別の値、結合値と行動への影響を区別する。選択した構成で成立しない値は NaN になる。
- 上位エピソード記憶から引いた行では内的 Head の損失は 0。下限損失と margin 損失の勾配は外的 Head に流す。

## 内容

### 2. 構成と報酬の流れ

- 外的報酬は、既存の外的報酬スケーラを通す。内的報酬は、RNDの倍率から1を引き、`intrinsic.use_done_mask`によるdoneの扱いを適用したあと、内的報酬スケーラを通す。
- 分解時は Body を共有し、TD・QR・IQN の外的・内的 Head に別のパラメータを持たせる。Replay には β を掛ける前の両成分を保存する。行動時に使う値は実空間の `Q_ext + β Q_int` で、価値変換を使う場合は各 Head の値を逆変換してから足す。

### 3. 学習

- Munchausen項とエントロピー項は外的Headだけに置く。内的Headは次状態の内的Qの期待値だけを使う。
- 通常の更新は成分ごとの n-step 収益と割引率を使い、内的 Head の次の行動を結合 Q から1つ選ぶ。外的 Head は設定に応じて結合 Q または外的 Q から選ぶ。Munchausen の更新はそれぞれの方策による期待値を使う。損失と PER 優先度には別々の重みを適用する。
- `non_episodic` でも n-step の和は終端で閉じ、終端のあとのエピソードの報酬は `R_int` に入らない（§3.1）。

### 4. 設定

- `intrinsic.value_mode` の既定は `combined`。`decomposed` を選ぶには内的報酬が有効で、skip が無効である必要がある。

### 5. 診断

- `$agent_step` の `extrinsic_q_state_value` と `intrinsic_q_state_value` は各 Head の Q から求めた状態価値 V_q、`q_state_value` は結合した値を示す。外的 V_q は合法手から選んだ行動の外的 Q で、Munchausen 有効時は方策に基づく soft 価値になる。TBO 有効時は変換後の値を記録する。
- Actor は各 Head の実空間の Q とその Actor が自分の step で評価した行動用の β で行動選択への寄与を比較する。分布型は各分位点を逆変換してから平均する。比べるのは外的 Q と結合 Q の1位の不一致、行動を変えたときの外的 Q の差、外的 Q と β を掛けた内的 Q それぞれの1位と2位の差である。
- Actor は強制行動を反映したあとで、外的 Q_sa・外的 V_q・Munchausen 項・内的 Q_sa・内的 V_q の 5 列を 1 回の推論から作る。`combined` では先頭 2 列が結合後の値になり、末尾 2 列は 0 になる。

### 6. 保存と復元

- Networkの保存には両Headを含む。splitは二つのAdam状態を保存する。保存側と読込み側のvalue_modeが異なる場合、または分解時のfeature_gradientが異なる場合は拒否する。報酬スケーラは外的・内的とも、種類と動的な統計、return_stdのlane別Rを保存する。

### 7. テストと拡張時の確認事項

- `testdata/rfd0121` には価値分解の受入手順と再実行の入口がある。

### その後の変更

- 設定の表の列を「動作と条件」に改め、各モードの値ごとに何が起きるかを書いた。
- Body が計算した V と A を Head で直接合成する場合の説明を足した（§2.1）。通常の DQN と QR-DQN が対象で、`intrinsic.value.head.input_mode=dedicated` を選び、内的は `intrinsic_dueling_value`・`intrinsic_dueling_advantage` を公開する。外的だけ・内的だけの直接合成もできる。
- `shared` では内的専用の完成値を拒否し、接頭辞なしの組は両側の Dueling が無効のときだけ許す。
- 直接合成する Head の勾配ノルムは 0 になり、最終 Linear の勾配は Body の側に入る。`split` では、外的損失から勾配が付かない内的専用の Branch に重み減衰がかからない場合がある。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [内的報酬による探索の比較](../../concepts/methods/intrinsic_novelty.md)
- [報酬尺度と割引率](../../concepts/methods/reward_scale_discount.md)
- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
