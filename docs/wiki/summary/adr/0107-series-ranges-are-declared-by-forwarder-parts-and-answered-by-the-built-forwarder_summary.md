---
title: 要る系列の範囲は並びの部品の設定に書き、出来た Forwarder が答えて、置き場の持ち主がそれに合わせる
page_kind: サマリ
material: "[[docs/adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md|0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
updated: 2026-12-12
---
# 要る系列の範囲は並びの部品の設定に書き、出来た Forwarder が答えて、置き場の持ち主がそれに合わせる

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0107](../../../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md) blob:7c24ce14481aa5bea1583fc3eb201b2856dd8bbb

## 要点

- RFD0142 の決定で、ADR 0095 を改め、ADR 0094 と ADR 0096 の一部を改める。
- 実装の公開 API と部品の組み立て方は [Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md) と [LaneTimeTensorStore](../../../design/155_lane_time_tensor_store.jp.md) を参照。
- 直近の系列は、並びの外の置き場（`LaneTimeTensorStore` の実体。Actor ごとと、ReplayBuffer の保存）が持つ。
- 要る範囲は、並びの部品の設定に書き、1 行ぶんの spec から作った Forwarder が、範囲と束の spec を答える。
- 置き場の持ち主（Actor と、Learner が作る ReplayBuffer）が、その範囲で置き場を作って束を切り出し、Forwarder に渡す。
- 範囲を書く所が 1 か所になり、系列を読む部品を足すときに Agent を直さずに済む。
- 却下した案: Agent が範囲を作って配る、使う側が Builder に範囲を聞く、仮の spec で作り直す、部品が置き場を直接読む、直前の行動を Frame のキーとして保存する。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
