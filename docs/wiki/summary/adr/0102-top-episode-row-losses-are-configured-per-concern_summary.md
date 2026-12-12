---
title: 上位エピソードの学習設定を関心ごとに分ける
page_kind: サマリ
material: "[[docs/adr/0102-top-episode-row-losses-are-configured-per-concern.md|0102-top-episode-row-losses-are-configured-per-concern]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-02
---
# 上位エピソードの学習設定を関心ごとに分ける

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0102](../../../adr/0102-top-episode-row-losses-are-configured-per-concern.md) blob:b6636e93f80873fc085e16925aa9ac79cdd3a3e3

## 要点

- 記憶を持つか、通常の損失と目標をどう選ぶか、下限・margin の損失を掛けるかを別々に選ぶ。
- SAIL項と margin 損失も組み合わせられる。旧 mode に値を増やす方式では、試したい組ごとに名前と実装が要る。
- 記憶を有効にしてすべての損失を外した場合は構築時に止める。

## 内容

旧 mode を残し、一部の損失だけ別のキーへ移す案では、下限と margin の選び方が別々になる。採用した方式に合わせ、現用の設定、番号付きの bat、設計文書とテストを移す。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [DQN 系](../../concepts/framework/324_dqn.md)
