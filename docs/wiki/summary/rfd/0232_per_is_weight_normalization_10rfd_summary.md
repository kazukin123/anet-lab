---
title: PER の重要度重みの正規化を選び、Q ネットの更新幅を測る
page_kind: サマリ
material: "[[docs/memo/0232_per_is_weight_normalization_10rfd.md|0232_per_is_weight_normalization_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/methods/prioritized_replay.md|優先度付き経験再生（PER）]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-20
---
# PER の重要度重みの正規化を選び、Q ネットの更新幅を測る

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0232　PER の重要度重みの正規化を選び、Q ネットの更新幅を測る](../../../memo/0232_per_is_weight_normalization_10rfd.md) blob:2c3a8c79cff149812e807d14827e23fbc59506df

## 要点

- 課題 8e8678 の設計。バッチ最大重みの変動が Q ネットの実更新と成績にどう効くかは、まだ実測していない。
- 従来の max を既定にし、バッチ平均で割る mean と、β による補正を保って割らない none を追加する。抽選不足を補う行も分母の計算に含め、別記憶の行は重み 1 で後から合流する。
- 設定を learner.per.* へ、公開 C++ の指定を ReplayBufferConfig.per へ一括移行する。内的価値と skip の誤差の寄与は各機能の設定に残す。
- metrics.scalar.@q_update を選ぶと Q ネットの全更新前後で幅と比を測る。skip 専用ネットを除き、共有部は最終的な差を使う。学習休止中は欠測とし、学習を試みて更新を見送ったときの更新幅 0 と区別する。
- 実装の受入では短い Run で 3 方式の記録を確認する。既存の学習実験では max を維持する。DropMerge の 4 群を同じ 3 seed で比べる設計は参考として残し、今回は効果比較を行わない。

## 主要な概念

- [優先度付き経験再生（PER）](../../concepts/methods/prioritized_replay.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
