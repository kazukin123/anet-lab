---
title: ImageClsAgent 実験記録
page_kind: サマリ
material: "[[docs/experiments/image-cls/README.md|image-cls/README]]"
material_kind: 実験記録
concepts:
  - "[[docs/wiki/concepts/subjects/imagecls.md|ImageCls]]"
updated: 2026-11-30
---
# ImageClsAgent 実験記録

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#実験記録)

## 元の材料

[ImageClsAgent 実験記録](../../../../experiments/image-cls/README.md) blob:53ddf468f8995bd1bc436022d63012486d05d1c0

## 要点

- ImageClsAgent の設定を軸に実験を引く索引である。
- 対象は Food-101 のスクラッチ学習である。
- Body は ResNet・ConvNeXt・Hybrid・ViT の比較を含む。
- 過学習に対してデータ拡張・GAP、Mixup / CutMix を検討した記録へ進める。
- ConvNeXt の stem・batch、cosine による学習率制御、BF16 の記録は環境別索引を経由して引く。

## 主要な概念

- [ImageCls](../../../concepts/subjects/imagecls.md)
