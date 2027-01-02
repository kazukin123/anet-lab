---
title: 合法手のない行をどこで検出するか
page_kind: サマリ
material: "[[docs/adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md|0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
updated: 2026-12-16
---
# 合法手のない行をどこで検出するか

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[合法手のない行をどこで検出するか](../../../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md) blob:81102776112d9595eef135f29ec15d24eac09522

## 要点

- 方策と行動ごとの値を集約する処理は同じ Perception から action_mask を取る。
- 複数行を重ねていても最新行だけを見る。
- 行動選択時に合法手がなければ処理を止める。
- 打ち切り時の Reset 前の観測は Actor に届かないので、経験を受け取るときに検査する。
- 真の終端では合法手がないことがある。学習時にはその行の値を 0 にする。
- 全行動を許す代替処理は誤った選択を見逃すため採らない。
- 有効な行のフラグが偽の行は、合法手の無い行の検査から外し、方策に渡すマスクを全部真に差し替える（2026-12-13 の注記、ADR 0109）。その行の行動は実行しない。真の行では、全行動を許す代替を採らない判断が有効である。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
