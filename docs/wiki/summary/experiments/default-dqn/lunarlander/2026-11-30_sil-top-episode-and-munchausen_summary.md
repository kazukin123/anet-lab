---
title: 上位エピソード記憶のモードとMunchausenの組み合わせ
page_kind: サマリ
material: "[[docs/experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md|default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen]]"
material_kind: 実験記録
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/methods/munchausen.md|Munchausen RL]]"
  - "[[docs/wiki/concepts/subjects/lunarlander.md|LunarLander]]"
  - "[[docs/wiki/concepts/methods/reward_scale_discount.md|報酬尺度と割引率]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
updated: 2026-11-30
---
# 上位エピソード記憶のモードとMunchausenの組み合わせ

[anet-lab](../../../../../../README.md) › [wiki の目録](../../../../index.md) › [サマリの一覧](../../../README.md#実験記録)

## 元の材料

[上位エピソード記憶のモードとMunchausenの組み合わせ](../../../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md) blob:0bf6adf7878b741add129b3a20530f64e1f70162

## 要点

- RFD0201の上位エピソード記憶を、padへの接触で着陸とする編集したLunarLanderで、7群×3 seed×2Mで比べた（モード4種、Munchausenの有無、報酬のスケールの固定）。
- 上位エピソード記憶を使う4群は12本すべてが1.05MまでにUQE fullのEMA 180に届き、使わない群（1.33〜1.75M）より早かった。最も早いのは`lower_bound_td`。
- 2Mの水準で使わない群と範囲が離れたのは、主指標で`lower_bound_td`、Greedyで`td`だけだった。
- Munchausenありで上位エピソード記憶を使わない2群には1,000 stepの打ち切りの局が残り、Munchausenなし（Double DQN有効）の群を下回った。2つはまとめて変わる。
- Munchausenありでも`td`なら、Munchausenなしの`td`と同じ帯に入った。
- 報酬のスケールの固定の影響は見えなかった。
- 上位エピソード記憶は0.05〜0.15Mで16本が埋まり、2Mでは収益のそろった短い局で占められた。上位の行にTD損失を掛ける3群は勾配のノルムが大きい。
- この課題では既定の構成が打ち切りの局から抜けにくく、Env編集前の基準より低かった。

## 内容

### 条件と判定方法

IQN、TempoRL分離×合算（J=4）、256 env、batch 256、replay ratio 8、n_step 5、γ 0.99。上位エピソード記憶は既定値（16本、1回の更新で32行）。Envは起伏0.25・`contact_mode=pad`・`landing_detection_mode=contact`。実行体はRelease（2026-11-30 00:17）。主指標はUQE full、差は3 seedの範囲が離れたときだけ。MunchausenのprofileはDouble DQNも切る。下限の2モードはMunchausenと組めないので、Munchausenありの群は`none`と`td`だけ。

### 報酬と立ち上がり

1.5〜2MのUQE fullは、A 127.2〜150.0、B 127.0〜171.7、C 205.7〜211.5、D 182.9〜206.4、E 197.2〜204.3、F 208.4〜213.2、G 205.9〜207.1。EMA 180に届いたのはF 0.60〜0.71M、E 0.85〜0.94M、G 0.80〜1.05M、C 0.93〜0.98M、D 1.33〜1.75Mで、A・Bは6本中4本が2Mまでに届かなかった。

### 局の長さと打ち切り

UQE fullの1,000 stepの局は1.5〜2Mの78点のうち、A 26〜46、B 15〜47、D 2〜10、C・F・Gは0〜1。

### 学習側の指標と上位エピソード記憶

`17_q_gap`はMunchausenありで0.28〜0.55、なしで0.042〜0.066。勾配のノルムはC・F・Gで1.09〜1.40、E 0.65〜0.78、D 0.40〜0.78、A・B 0.19〜0.34。上位エピソード記憶は2Mまでに168〜241回入れ替わり、1.5〜2Mの収益の最小と最大は3.585〜3.716。下限が効いた行の割合はE 0.40〜0.49、F 0.57〜0.61。

### 前夜の同じ設定の2本

別の実行体のA群・E群と同じ設定のseed 1は、UQE fullの1.5〜2Mが112.7と193.4で、この記録のs1（127.2と202.3）と同じ向きだった。

### 解釈の限界と残る問い

3 seed、2Mまで、編集したEnvの1課題だけ。MunchausenとDouble DQNは分けていない。上位エピソード記憶は既定値だけで、報酬が密なこの課題は、まれな高収益の局を狙う使い方と条件が違う。

## 主要な概念

- [自己模倣による価値学習](../../../../concepts/methods/self_imitation.md)
- [Munchausen RL](../../../../concepts/methods/munchausen.md)
- [LunarLander](../../../../concepts/subjects/lunarlander.md)
- [報酬尺度と割引率](../../../../concepts/methods/reward_scale_discount.md)
- [評価と比較の条件](../../../../concepts/measurement/evaluation.md)
