---
title: CPU から CUDA へ非同期転送した入力の再利用
page_kind: サマリ
material: "[[reports/notes/cuda_transfer_completion.md|cuda_transfer_completion]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
updated: 2026-12-28
---
# CPU から CUDA へ非同期転送した入力の再利用

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[CPU から CUDA へ非同期転送した入力の再利用](../../../../../reports/notes/cuda_transfer_completion.md) blob:b1c946ddb15a306f4955cdd0e7808752749c8e2a

## 要点

- PyTorch の例では複数のテンソルを続けて転送し、最後にまとめて待つ。
- ページ固定した CPU の領域は、転送中に書き換えると GPU に届く値が変わり得る。
- 入力転送の直後に CUDA イベントを記録すれば、それ以降の推論を待たずに入力の転送完了を確かめられる。
- 結果を非同期に CPU へ戻す場合は、そのコピーが終わってから読む。
- 非同期の呼び出しでも CPU が待つ場合がある。anet-lab での効果は未測定。

## 主要な概念

- [314 テンソル処理](../../../concepts/framework/314_tensor.md)
