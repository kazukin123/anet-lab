---
title: 強制行動は `MakeAction` の入力とし、Actor の出力を実行された行動にする
page_kind: サマリ
material: "[[docs/adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md|0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/methods/temporal_abstraction.md|行動の時間尺度]]"
updated: 2026-12-16
---
# 強制行動は `MakeAction` の入力とし、Actor の出力を実行された行動にする

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0083](../../../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) blob:1e6bdde80bc135078f3882d1ede1f3c2a7fada8d

## 要点

- 強制行動は Runner の後処理から、lane ごとの MakeAction 入力へ移す。
- Actor が方策を評価した後で強制指定を反映する。
- Actor の出力が環境で実行する行動になる。
- 優先度ヒント、skip の判断、直前行動は同じ最終行動から求める。
- 行動を書き換えるたびに aux と派生値を作り直す専用経路を不要にする。
- 有効な行のフラグが偽の行では、Actor の出力を実行せず呼び出し側が捨てる（2026-12-13 の注記、ADR 0109）。真の行とフラグの無い構成では、出力をそのまま実行する判断が有効である。

## 主要な概念

- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [行動の時間尺度](../../concepts/methods/temporal_abstraction.md)
