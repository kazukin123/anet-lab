---
title: バッチを作る手順を束ねる役
page_kind: サマリ
material: "[[reports/notes/batch_assembly_ownership.md|batch_assembly_ownership]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-13
---
# バッチを作る手順を束ねる役

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[バッチを作る手順を束ねる役](../../../../../reports/notes/batch_assembly_ownership.md) blob:9f79ddc9db2b16b130482fc94b5ca72eae5ffc27

## 要点

- Replay の Sample と Learner の分担を考えるための比較。
- PyTorch の DataLoader は保存先・抽選・まとめ方を別々に受け取る。
- 利用者は反復子を通してまとまったバッチを得る。
- ワーカーの数は num_workers で指定する。
- Keras のガイドは取得できず、設計書籍の記憶は原典で確かめていない。

## 内容

### 抽選から受け渡しまで

ワーカーを使っても番号を選ぶのはメインプロセスである。取り出し・変換・まとめをワーカーが担う。CUDA の tensor をワーカーから直接返す方法には注意があり、文書は pinned memory の利用を案内する。反復子の呼び出し回数からは、内部で差し替えられる部品の数は分からない。

### 調査の範囲

公式文書で確認した責務と、手元の資料の例とを分ける。Acme、Sample Factory、CleanRL はこの調査では比較していない。

## 主要な概念

- [318 強化学習 共通基盤](../../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../../concepts/framework/324_dqn.md)
