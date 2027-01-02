---
title: "作業ノート: 状態価値を行動価値と別に学ぶとき、どの Network に置くかの事例"
page_kind: サマリ
material: "[[reports/notes/value_network_placement.md|value_network_placement]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-26
---
# 作業ノート: 状態価値を行動価値と別に学ぶとき、どの Network に置くかの事例

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[状態価値を行動価値と別に学ぶとき、どの Network に置くかの事例](../../../../../reports/notes/value_network_placement.md) blob:7409d620eb1f509410706e8f682e876f7d569bd4

## 要点

- IQL の著者の公開実装は、状態価値 V を Q と別の Network・別の Adam で学び、重みを共有しない。
- target の複製は Q だけが持ち、V は持たない。Q の目標には、更新した直後の V を使う。
- V の教師は実際の収益ではなく、target の 2 つの Q の小さいほうへの非対称な二乗誤差（expectile 回帰）である。
- 読んだのは `learner.py`・`value_net.py`・`critic.py` と論文の抄録だけで、ほかのファイルと論文の本文は読んでいない。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../../concepts/framework/324_dqn.md)
