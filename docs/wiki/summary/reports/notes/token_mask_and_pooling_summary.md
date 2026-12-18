---
title: "作業ノート: 系列の空きを表すマスクの運び方と、まとめ方の事例"
page_kind: サマリ
material: "[[reports/notes/token_mask_and_pooling.md|token_mask_and_pooling]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-15
---
# 作業ノート: 系列の空きを表すマスクの運び方と、まとめ方の事例

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[作業ノート: 系列の空きを表すマスクの運び方と、まとめ方の事例](../../../../../reports/notes/token_mask_and_pooling.md) blob:cb88c491bd8f91c52e8be9a5e032d75f75cba92f

## 要点

- Keras は、マスクを Tensor に付けて運び、次の層へ渡すマスクを層に答えさせる。扱えない層では、止めずに警告してマスクを捨てる。
- OpenAI の隠れんぼの環境の方策は、マスクを注意とまとめの関数の引数で渡し、入口で形が違えば止める。
- sentence-transformers は、まとめ方を複数選べ、結果を特徴の軸でつなぐ。
- 全部が空きの行の平均は、後ろの 2 つでは 0 のベクトルになり、Keras では 0 を 0 で割る（どれもコードからの読み）。

## 内容

### マスクの運び方

Keras では、`compute_mask` を上書きした層だけが、既定で「マスクを扱える」層になる。`Flatten` にはマスクを扱う記述が無く、空きの位置の値もそのまま並べる。隠れんぼの方策では、全部が空きの行の注意の重みは、分母に足した小さな値により、すべて 0 になる。

### まとめ方

Keras の `GlobalAveragePooling1D` は、有効な位置だけの平均を取り、まとめたあとへマスクを渡さない。隠れんぼの方策には平均と最大値がある。平均の分母に 1e-5 を足すので、有効な数が 1 以上の行でも値がわずかに小さくなる。sentence-transformers には、先頭の token・最大値・平均・長さの平方根で割る平均・重み付き平均・最後の token の 6 つがある。

## 主要な概念

- [315 ニューラルネットワーク](../../../concepts/framework/315_nn.md)
