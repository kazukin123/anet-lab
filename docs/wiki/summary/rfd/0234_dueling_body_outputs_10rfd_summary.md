---
title: Dueling Head で Body が出力した V・A を直接合成する
page_kind: サマリ
material: "[[docs/memo/0234_dueling_body_outputs_10rfd.md|0234_dueling_body_outputs_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-20
---
# Dueling Head で Body が出力した V・A を直接合成する

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0234　Dueling Head で Body が出力した V・A を直接合成する](../../../memo/0234_dueling_body_outputs_10rfd.md) blob:aa79fe379c8caa9ff86aa77d1652d5acd390629f

## 要点

- 課題 6925e7 の設計。通常の DQN と QR-DQN で Body が完成した V と A を公開すると、Dueling Head は射影を足さず行動平均を引いて合成する。
- Agent の既存設定と出力名の組で自動決定する。features も公開すれば同じ Body で Dueling を切り替えられる。IQN は既存の入力のまま。
- 価値を分解して直接合成を使う場合は内的専用入力を要求する。split 時に内的専用の Body の重みに減衰がかからない条件は [課題 46610e](../../../management/issues/issue-20261220-46610e.md) に分けた。
- 固定値、勾配、余分な射影の有無、保存と再読込、従来の特徴入力を検査する。Slice の追加には依存しない。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
