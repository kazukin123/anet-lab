---
title: DefaultDQNAgent / LunarLander 実験記録
page_kind: サマリ
material: "[[docs/experiments/default-dqn/lunarlander/README.md|default-dqn/lunarlander/README]]"
material_kind: 実験記録
concepts:
  - "[[docs/wiki/concepts/subjects/lunarlander.md|LunarLander]]"
  - "[[docs/wiki/concepts/subjects/dropmerge.md|DropMerge]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
updated: 2026-11-30
---
# DefaultDQNAgent / LunarLander 実験記録

[anet-lab](../../../../../../README.md) › [wiki の目録](../../../../index.md) › [サマリの一覧](../../../README.md#実験記録)

## 元の材料

[DefaultDQNAgent / LunarLander 実験記録](../../../../../experiments/default-dqn/lunarlander/README.md) blob:f5dd63f1c715cdfdb9c5d1d23e13ff81193dcfb7

## 要点

- LunarLander は DropMerge より一回の実験コストが低く、IQN・UQE・Replay・quantile 本数の動作確認と回帰確認に使う。
- 候補条件の絞り込みと仮説生成を LunarLander で行い、DropMerge への採否は DropMerge の Run で確かめる。
- IQN と QR、NoisyNet の比較は環境別の campaign に分かれている。
- TempoRL は学習中の繰り返し、評価時の full/single、勾配を遮断した対照を別々に比べる。
- RND の有無による影響と predictor の周期リセットの検証も、この索引から引ける。
- 上位エピソード記憶（RFD0201）のモードと Munchausen の組み合わせは、pad への接触で着陸とする編集した Env の campaign にある。

## 主要な概念

- [LunarLander](../../../../concepts/subjects/lunarlander.md)
- [DropMerge](../../../../concepts/subjects/dropmerge.md)
- [評価と比較の条件](../../../../concepts/measurement/evaluation.md)
