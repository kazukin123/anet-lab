---
title: 行動選択の履歴と Replay の保存
page_kind: サマリ
material: "[[reports/notes/recent_history_and_replay_storage.md|recent_history_and_replay_storage]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-13
---
# 行動選択の履歴と Replay の保存

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[行動選択の履歴と Replay の保存](../../../../../reports/notes/recent_history_and_replay_storage.md) blob:1ec1473871396723777f0ff14024f4244fffcad5

## 要点

- RLlib はエピソードを両経路で受け渡す。
- Reverb は列ごとに違う長さの履歴を取り出せる。
- MuZero の擬似コードは行動選択と学習で入力を作る関数を共用する。
- rlpyt は直前の行動と報酬を Agent に渡し、最新の Frame を Replay に入れる。
- Stable-Baselines3 や Tianshou では行動選択側と学習側で履歴を持つ場所が異なる。

## 内容

### エピソードを渡す方式

RLlib の新しい API は SingleAgentEpisode で観測・行動・報酬を運ぶ。分割の境界より前を lookback buffer に残し、行動選択と学習に同じ FrameStacking を用いる。再帰状態を渡す部品もある。

### 列を切り出す方式

Reverb の TrajectoryWriter は追加した step を列ごとに参照し、同じ終点から長さの異なる系列を作れる。MuZero の公開擬似コードは入力の作り方を共通にする例で、物理的な保存を一つにする根拠にはならない。

### 保存と組み立てを分ける方式

rlpyt は Agent の引数に直前の行動と報酬を持つ。Stable-Baselines3 は積層の履歴と Replay を別のクラスに置く。Tianshou は学習の抽出時に重ね、行動選択側は環境の wrapper に任せる。この比較から各方式の実時間の順位は決められない。

## 主要な概念

- [314 テンソル処理](../../../concepts/framework/314_tensor.md)
- [318 強化学習 共通基盤](../../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../../concepts/framework/324_dqn.md)
