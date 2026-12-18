---
title: Atari の RAM メトリクスに、step を単位に数える畳み方、別の番地を見る条件、ゲームの終わりの値なしを足す
page_kind: サマリ
material: "[[docs/adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md|0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
updated: 2026-12-09
---
# Atari の RAM メトリクスに、step を単位に数える畳み方、別の番地を見る条件、ゲームの終わりの値なしを足す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0104](../../../adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md) blob:e4cdeb01e48c4e53de9bfb20446e89ea4a4cee8c

## 要点

- Montezuma の止まり方（部屋ごとにいた長さ、命を失った部屋、初めて入った時点）は ADR 0046 の形では書けない（RFD0220）。
- 今ある畳み方の意味と毎フレーム読む決まりは変えずに、step を単位にする語（`stay_steps:N`・`first_seen_steps:N`）を足す。
- 数える語に、別の番地の値の条件（`when`）を付けられるようにする。
- 一度も起きなかった時点は、ゲームの終わりで値なし（NaN）を返す。0 や −1 は平均の集約に混ざるためである。
- 回数の語を step の終わりだけ見る形に変える案、滞在をフレームで数える案、値ごとの数を 1 定義で返す案、Montezuma 専用のコードは却下。
- `ram_metric.[n]` は実ゲームの終わりでも NaN を返しうる。「実ゲームの終わりは確定値」は値が決まる語についての決まりになる。

## 主要な概念

- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
- [Env 個別実装](../../concepts/framework/322_env_individual.md)
