---
title: RNDとTempoRLの2×2
page_kind: サマリ
material: "[[docs/experiments/default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2.md|default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2]]"
material_kind: 実験記録
concepts:
  - "[[docs/wiki/concepts/methods/intrinsic_novelty.md|内的報酬による探索の比較]]"
  - "[[docs/wiki/concepts/methods/temporal_abstraction.md|行動の時間尺度]]"
  - "[[docs/wiki/concepts/subjects/lunarlander.md|LunarLander]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
updated: 2026-12-07
---
# RNDとTempoRLの2×2

[anet-lab](../../../../../../README.md) › [wiki の目録](../../../../index.md) › [サマリの一覧](../../../README.md#実験記録)

## 元の材料

[RNDとTempoRLの2×2](../../../../../experiments/default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2.md) blob:bd22afdaf63d2af96910ee7463cadaa69eac57da

## 要点

- 2026-12-05の記録のD（TempoRLあり・RNDなし）に、TempoRLなし（N）、TempoRLなし＋RND（NR）、TempoRLあり＋RND（DR）の3群×3 seed×2Mを足した2×2。Munchausenなし・Double DQN有効、報酬のスケールは固定0.015、padへの接触で着陸とする編集したEnv。比較規則は12/05の記録と同じ。
- RNDなしでは、TempoRLの有無は同じ帯だった（Run全体のUQE fullはNが86.0〜134.0、Dの6本が81.6〜128.2）。
- TempoRLなしでRNDを足すと0.5〜1Mに崩れ、Run全体がNと25.9離れた。1.5〜2MはNと範囲が離れたが、離れ方は物差しより小さかった。
- TempoRLありでRNDを足すと終盤まで戻らず、1.5〜2MのUQE fullがDの6本と15.5、NRと46.1離れた。終盤に時間切れの局が多かった。
- RNDのbonusは2Mまで消えず、1〜2Mのshareは2026-11-08の記録（0.0003〜0.0004）より大きかった（NR 0.0006〜0.0138、DR 0.0215〜0.0282）。
- 0.25M以降でshareが最も大きい窓では、6本ともQの最大の平均が前の窓より上がり、5本でその窓に−705〜−3,006の局があった。因果は確かめていない。
- DRはTD誤差のばらつき（`04_td_std`）と勾配のノルムが大きかった。
- 2026-11-08の記録とはRNDの設定の値が同じで、MunchausenとDouble DQN、報酬のスケール、Envが違う。どの違いが効いたかは分けていない。

## 内容

### 条件と判定方法

IQN、256 env、batch 256、replay ratio 8、n_step 5、γ 0.99、上位エピソード記憶と全行のSAIL項は無効。TempoRLありは分離×合算。RNDは`run.@rnd`（β 0.1、観測は`next_state`、誤差の統計は`whiten`、output_dim 128、採点の0.25倍を32件ずつ学習、学習率1e-4、`value_mode=combined`）。主指標はUQE full。Dは2026-11-30の3本を含めた6本で比べた。TempoRLなしの群のUQE fullは、スキップの判断が無い評価である。

### 報酬と立ち上がり

Run全体のUQE fullは、Nが86.0〜134.0、NRが38.4〜60.1、DRが61.0〜88.6、Dの6本が81.6〜128.2。0.5〜1MはNRが−133.4／24.6／−106.1、Nが103.1／79.0／99.5。1.5〜2MはNが205.0〜210.0、NRが178.9〜200.0、DRが107.8〜132.8、Dの6本が148.3〜206.4。EMAが180に届いたのは、Nが1.09〜1.40M、NRが1.45〜1.63Mで、DRは3本とも届かず、150には1.85〜1.95Mで届いた。

### 局の長さ

1.5〜2MのUQE fullの78点のうち1,000 stepの局は、DRが23／43／47、Dの6本が1〜37、Nが0〜3、NRが2〜7だった。

### RNDのbonus

1〜2Mの`03_bonus_share`の平均はNRが0.0006／0.0138／0.0029、DRが0.0215／0.0282／0.0282、正の割合はNRが1.0〜7.6%、DRが8.8〜10.5%（11/08は0.7〜0.8%）。`02_bonus_max`の1〜2Mの最大は、NR s1・s3を除く4本で上限の0.400だった。0〜25k exp stepのshareも0.039〜0.060で、11/08（0.012〜0.022）より大きかった。shareが最も大きい0.25M窓では、`11_q_max_mean`が前の窓の0.71〜1.50から2.05〜4.04になった。

### 学習側の指標

1.5〜2Mの`04_td_std`は、DRが0.471〜0.651、Dの3本が0.226〜0.234、NRが0.163〜0.327、Nが0.165〜0.197。`21_grad_norm`は、DRが0.739〜1.009、Dの3本が0.276〜0.656だった。

### 2026-11-08の記録との条件の差

11/08はMunchausen有効・Double DQN無効、報酬のスケールは動的、Envは起伏0.7・`contact_mode=ground`・`landing_detection_mode=not_awake`、Greedyの間隔は1,009 learn step。RNDの設定の値は同じで、キーの名前だけが変わった。

### 解釈の限界と残る問い

3 seed、2Mまで、編集したEnvの1課題だけ。RNDはβ 0.1だけで、倍率の上限も振っていない。11/08との違いを分けておらず、11/08でbonusが早く消え、今回消えなかった理由は分かっていない。Dの3本中2本は別の実行体で走った。

## 主要な概念

- [内的報酬による探索の比較](../../../../concepts/methods/intrinsic_novelty.md)
- [行動の時間尺度](../../../../concepts/methods/temporal_abstraction.md)
- [LunarLander](../../../../concepts/subjects/lunarlander.md)
- [評価と比較の条件](../../../../concepts/measurement/evaluation.md)
