---
title: 出来事ごとの報酬の名前と単位
page_kind: サマリ
material: "[[docs/adr/0106-env-event-rewards-live-under-a-reward-scope-named-by-event.md|0106-env-event-rewards-live-under-a-reward-scope-named-by-event]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
  - "[[docs/wiki/concepts/framework/316_config.md|316 設定管理]]"
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
updated: 2026-12-13
---
# 出来事ごとの報酬の名前と単位

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[出来事ごとの報酬の名前と単位](../../../adr/0106-env-event-rewards-live-under-a-reward-scope-named-by-event.md) blob:ef1590e08fc36e776393ad8f1ea1b24f6bc3d15a

## 要点

- Env が出来事に応じて返す値は reward の下に出来事の名前で置く。
- ゲーム自体の得点を決める値は対象から外す。
- 名前で罰と加点を区別せず、設定した符号のまま使う。
- 単位が変わる場合は reward.mode とモード別の設定を持つ。
- ほかの設定で出来事が起きない場合もキーの位置を変えない。
- DropMerge・GridMaze の既存 8 キーと Atari の reward_clip も一緒に移す。

## 主要な概念

- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
- [316 設定管理](../../concepts/framework/316_config.md)
- [320 Env 共通基盤](../../concepts/framework/320_env_core.md)
