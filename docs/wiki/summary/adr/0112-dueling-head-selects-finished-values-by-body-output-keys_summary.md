---
title: Dueling Head は Body の出力名から V・A の直接入力を決める
page_kind: サマリ
material: "[[docs/adr/0112-dueling-head-selects-finished-values-by-body-output-keys.md|0112-dueling-head-selects-finished-values-by-body-output-keys]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-20
---
# Dueling Head は Body の出力名から V・A の直接入力を決める

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[Dueling Head は Body の出力名から V・A の直接入力を決める](../../../adr/0112-dueling-head-selects-finished-values-by-body-output-keys.md) blob:92fca3e64d74341c3420b2b1b1609a8f0acba172

## 要点

- 特徴量と完成値が同じ形になることがあるので、V と A の直接入力は Body の出力名の組で区別する。
- Agent の既存設定と同じ選択を重ねて指定する設定は増やさない。共通の特徴量を一緒に出せるようにして、同じ Body で Dueling を切り替えられるようにする。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
