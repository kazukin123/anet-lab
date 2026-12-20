---
title: NN の Branch でテンソルの連続範囲を切り出す
page_kind: サマリ
material: "[[docs/memo/0233_nn_slice_block_10rfd.md|0233_nn_slice_block_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-20
---
# NN の Branch でテンソルの連続範囲を切り出す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0233　NN の Branch でテンソルの連続範囲を切り出す](../../../memo/0233_nn_slice_block_10rfd.md) blob:7ea7110d2f65d0f33112a9ae236e0a51473c1d53

## 要点

- 課題 11a089 の設計。同じエンコード結果の全体と連続した一部を別々の Branch で使う。重みの共有は対象外。
- Slice は軸、開始位置、長さを個別に指定し、軸を残す。負の軸も数え直し、バッチ軸は拒否する。末尾から長さ 0 の範囲も取れる。
- token のマスクを使うときは軸 1 が token。先頭追加と切り出しは順番どおりに適用し、後続 Block の差し替えにも反映する。
- 構築時の拒否、形状、分岐の元の値、勾配、マスクの並びを検査する。Dueling Head の変更と独立に使える。

## 主要な概念

- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
