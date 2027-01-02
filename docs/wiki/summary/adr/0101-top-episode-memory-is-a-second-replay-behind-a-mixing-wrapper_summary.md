---
title: 上位エピソード記憶と Replay の混合
page_kind: サマリ
material: "[[docs/adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md|0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
updated: 2026-12-02
---
# 上位エピソード記憶と Replay の混合

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0101](../../../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md) blob:437e2466d152d9e25f96098a8aa8f157af232ff5

## 要点

- 上位エピソードは通常の Replay と同じ部品で作った別の Replay に保存する。
- 親の Replay が子ごとの指定件数を引き、一つの束にして返す。Learner は従来と同じ入口を使う。
- 先読みは親の外側で一回行う。Push・採用分のコピー・次の束の構築を同じキューで順に処理する。
- 子の間でキーの範囲が重なるため、抽選元を識別して優先度を元の子へ返す。
- この構成には抽選後に束をつなぐコピーが必要になる。

## 内容

通常の Replay に専用区画を設けると、抽選や診断、上書きの統計まで区画を分ける必要がある。Learner 自身が二つの Replay を引く案では、先読みと束の結合が Learner 側に増える。独自の保存形式も束の組み立てを重複させるため採用しなかった。

## 主要な概念

- [強化学習共通基盤](../../concepts/framework/318_rl_core.md)
- [DQN 系](../../concepts/framework/324_dqn.md)
- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
