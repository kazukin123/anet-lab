---
title: LaneTimeTensorStore
page_kind: サマリ
material: "[[docs/design/155_lane_time_tensor_store.jp.md|155_lane_time_tensor_store.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-20
---
# LaneTimeTensorStore

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[LaneTimeTensorStore](../../../design/155_lane_time_tensor_store.jp.md) blob:d0d37d63e6ca73121534bf9b1e5415d2639b1c3a

## 要点

- lane ごとの観測や行動を時間順に保存する。列と開始の印は持ち主が決める。
- Gather は指定位置、GetAll は全 lane がそろって上書きのない範囲のビューを返す。
- Take は基準点からの相対範囲で列を読み、長さ 1 でも系列の軸を残す。
- 開始より前を先頭の値か定数で埋める。開始を見つける前に未記入・上書き済みの位置に達したら失敗する。
- MakeSeriesSpecs は束の仕様を、MakeStartSeries は単一観測から開始直後の束を作る。
- テストは上書き、lane 別の差し替え、列の追加、開始時の束の一致を確かめる。

- `AppendRows` は指定順に各 lane の次の時刻へ 1 行ずつ書く。番号の重複・範囲外や列の仕様違反は書く前に拒否し、空なら時刻も仕様も変えない。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
