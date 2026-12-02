---
title: 連続行動の受け渡しと LunarLander の PPO
page_kind: サマリ
material: "[[docs/memo/0213_continuous_actions_and_ppo_10rfd.md|0213_continuous_actions_and_ppo_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
  - "[[docs/wiki/concepts/framework/326_ppo.md|326 Agent個別実装 PPO系列]]"
  - "[[docs/wiki/concepts/subjects/lunarlander.md|LunarLander]]"
updated: 2026-12-02
---
# 連続行動の受け渡しと LunarLander の PPO

## 元の材料

[RFD0213](../../../memo/0213_continuous_actions_and_ppo_10rfd.md) blob:e3521dd8b1fc75b3738414c78898f5a36ba95219

## 要点

- 連続行動は各 lane に次元数ぶんの浮動小数を渡す。離散は従来の整数 1 個。
- 単体 Env を並べる方式と直接バッチを計算する方式の両方が対象。
- PPO の暫定の既定は clip。tanh を選んだ場合は縮めた分布の log 密度を使う。
- 学習用の元標本と、Env の各次元の範囲に写した実行値を別々に保持する。
- 離散の回帰、先行する監査 4 件、3 seed の連続 LunarLander を順に検証する。

## 内容

単体 Env は行動の型ごとに Step を定め、物理、リセット、結果の格納を共有する案。直接バッチは同じ行動仕様を使う。tanh で縮める場合は変換前の値で安定に採点し、現在の方策からの標本で entropy を推定する。画面と Trace には実際に Env が受けた値を出す。方策 Head では次元別の探索幅を学習し、その初期値には分散と逆分散を float32 の正の有限値で表せる範囲を使う。

離散の同一 seed 比較を先に通してから、rollout 末尾の重複 Forward を取り除き、最後に確率 0 の離散 entropy 勾配を修正する。連続モデルの成績は同一設定の seed 1〜3 で、Greedy 評価の最後の 5 セッションの平均報酬を seed 別に見る。

## 主要な概念

[Env 共通基盤](../../concepts/framework/320_env_core.md)・[PPO 系列](../../concepts/framework/326_ppo.md)・[LunarLander](../../concepts/subjects/lunarlander.md)
