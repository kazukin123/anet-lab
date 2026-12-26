---
title: 状態価値は、target を持たない 2 つ目の補助 Network で出す
page_kind: サマリ
material: "[[docs/adr/0113-state-value-is-second-auxiliary-network-without-target.md|0113-state-value-is-second-auxiliary-network-without-target]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-26
---
# 状態価値は、target を持たない 2 つ目の補助 Network で出す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0113](../../../../docs/adr/0113-state-value-is-second-auxiliary-network-without-target.md) blob:fa97a3d26cd2bc241d7c65173eaa6370f35035d3

## 要点

- Q と別に実際の報酬から学ぶ状態価値を、skip と同じく、Q の Network の公開した特徴を受け取る補助の Network に置く。
- Q の Head にすると、足す前の重みを読めず、勾配のクリップを Q と分け合って Q の更新を変えてしまう。
- 専用の optimizer で更新する。bootstrap にも行動にも使わず、target の重みを読む相手がいないので、target の複製は持たない。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
