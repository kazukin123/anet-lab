---
title: Replay の割引収益の欄は名前を付けて複数持ち、割引収益だけに使う報酬の列から作れる
page_kind: サマリ
material: "[[docs/adr/0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards.md|0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-26
---
# Replay の割引収益の欄は名前を付けて複数持ち、割引収益だけに使う報酬の列から作れる

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0114](../../../../docs/adr/0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards.md) blob:125ab83ec03279d5b9578bffcd561e5a2f934475

## 要点

- Push の報酬の成分のあとに、割引収益の計算だけに使う列を足せる。
- 割引収益の欄は、標本に載せる鍵・読む列・割引率の成分・打ち切りの扱いを 1 つずつ持ち、複数を同時に使える。
- 成分を増やす形は、n-step の収益と初期優先度まで成分ごとに作られ、skip の窓の抽選と一緒に使えなくなるので採らない。
- 遷移の型や Push の引数に環境の報酬を足す形は、DQN の都合がすべての Agent の口へ広がるので採らない。

## 主要な概念

- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
