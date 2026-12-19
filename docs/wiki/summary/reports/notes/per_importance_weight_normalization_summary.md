---
title: "作業ノート: PERの重要度重みを何で割るか"
page_kind: サマリ
material: "[[reports/notes/per_importance_weight_normalization.md|per_importance_weight_normalization]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/methods/prioritized_replay.md|優先度付き経験再生（PER）]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-19
---
# 作業ノート: PERの重要度重みを何で割るか

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[PERの重要度重みを何で割るか](../../../../../reports/notes/per_importance_weight_normalization.md) blob:4a035235e9b04f1fabe1d2700771c60520d6d7b8

## 要点

- PER 原論文は個々の重みを 1 以下に抑えるため最大重みで割る。
- Dopamine の JAX Rainbow は抽選したバッチの最大重みを使う。
- PFRL はバッチ内と記憶全体から最大重みの基準を選べる。
- PFRL は正規化を外しても抽選確率に応じた補正を残せる。
- LaBER-mean が平均するのは再抽選前の勾配ノルムの近似値である。MinAtar の比較から、抽選後の重みを平均で割る効果は分からない。

- 同じ更新幅でも重みが大きくなると相対的な変化は小さくなる。全体の比は差分と更新前の重みの二乗和をそれぞれ集計して求める。

## 主要な概念

- [優先度付き経験再生（PER）](../../../concepts/methods/prioritized_replay.md)
- [318 強化学習 共通基盤](../../../concepts/framework/318_rl_core.md)
- [324 Agent個別実装 DQN系列](../../../concepts/framework/324_dqn.md)
