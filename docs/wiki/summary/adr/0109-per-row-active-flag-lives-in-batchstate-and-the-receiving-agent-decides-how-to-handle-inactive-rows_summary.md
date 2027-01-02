---
title: 行ごとの「有効な行」のフラグは BatchState に置き、偽の行の扱いは受け取った Agent に任せる
page_kind: サマリ
material: "[[docs/adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md|0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-16
---
# 行ごとの「有効な行」のフラグは BatchState に置き、偽の行の扱いは受け取った Agent に任せる

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[行ごとの「有効な行」のフラグは BatchState に置き、偽の行の扱いは受け取った Agent に任せる](../../../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md) blob:114ff8b87d116a734fafa6587e5de1df36c53472

## 要点

- 席ごとに別の Agent を束ねる構成では、同じ呼び出しの中に、ある Agent が扱う行と扱わない行が混ざる。
- 行ごとの bool の欄 `BatchState::active` を足し、未定義なら全行を有効とする。偽の行の扱いは、受け取った Agent が決める。
- フラグは行動選択と経験の両方で要る行の性質である。`MakeActionOptions` は Learner に渡らないので、要求の欄にはしない。
- 観測の鍵にする形は、値が子ごとに違い、重ねる処理と Replay が観測として扱うので採らない。
- 束ねる側が行を抜き出して lane の番号を添える形は、lane ごとの状態を番号で引く直しが子に残るので採らない。
- 行動の info の `decision` に載せる形は、スキップの印と意味が違うので採らない。
- 基底の口が検査してから実装を呼ぶ形は、全部の Agent が通る口の形を変えるので採らず、受け取る側が共通の検査を呼ぶ。

## 主要な概念

- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
