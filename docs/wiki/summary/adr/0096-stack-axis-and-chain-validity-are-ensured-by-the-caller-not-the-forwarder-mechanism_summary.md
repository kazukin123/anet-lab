---
title: stack 軸の確保と、並びが成り立つことの確かめは、Forwarder の仕組みではなく使う側が受け持つ
page_kind: サマリ
material: "[[docs/adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md|0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
updated: 2026-12-12
---
# stack 軸の確保と、並びが成り立つことの確かめは、Forwarder の仕組みではなく使う側が受け持つ

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0096](../../../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md) blob:511f07c3b4b35d93c0c850ff2d01a41f8c41f936

## 要点

- 並びは設定に書かれた順で Forwarder を組み立てる。
- FrameStack の位置や数と Normalize の個数を共通機構では制限しない。
- 重ねる対象に長さ1の軸が必要な場合は DefaultDQN が補う。
- 行動選択・Sample・可視化の出力 spec が一致することも DefaultDQN が確かめる。
- RL 側が必要とする不変条件を利用側に置き、汎用の変換の並べ方を縛らない。
- 2026-12-11 の注記（ADR 0107）: 重ねる対象のキーに長さ 1 の軸を足す処理は、使う側から無くなった（置き場から範囲で取った列は、長さが 1 でも stack 軸を持つ）。並びが決まりを持たないことと、出力の spec の確かめを使う側が行うことは変わらない。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
