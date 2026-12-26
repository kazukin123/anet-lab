---
title: 同じ重みを複数の枝で使うときの登録と更新
page_kind: サマリ
material: "[[reports/notes/shared_weights.md|shared_weights]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-20
---
# 同じ重みを複数の枝で使うときの登録と更新

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[重みの共有と数え方の事例](../../../../../reports/notes/shared_weights.md) blob:5d4827e542ad60db3a5875c4b018cd10c95ee229

## 要点

- Keras は同じ層の実体を複数の入力に対して呼ぶ。Python の PyTorch は既定でパラメータの列挙時に重複を除く。
- libtorch 2.11.0+cu130 の CPU 測定では、同じ重みを 2 か所に登録すると一覧に 2 回現れた。1 か所だけ登録して参照を共有した場合と勾配の合計は同じだった。
- 上限 1 で勾配をクリップした後のノルムは二重登録で 0.0833、登録 1 回で 1 だった。
- 初期値 1、学習率 0.1 の AdamW は 1 回の更新でそれぞれ 0.8 と 0.9 になった。混合率 0.25 の補間結果も 0.4375 と 0.25 に分かれた。
- 警告はなく、保存と読み込みや精度変換の後にも両方で共有が保たれた。TorchSharp では重複して返す不具合を修正した。

## 主要な概念

- [315 ニューラルネットワーク](../../../concepts/framework/315_nn.md)
