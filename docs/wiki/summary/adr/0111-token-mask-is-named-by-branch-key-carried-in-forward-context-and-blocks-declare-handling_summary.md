---
title: token のマスクは、branch が鍵で指し、forward の呼び出し情報で運び、block が扱いを宣言する
page_kind: サマリ
material: "[[docs/adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md|0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-15
---
# token のマスクは、branch が鍵で指し、forward の呼び出し情報で運び、block が扱いを宣言する

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[token のマスクは、branch が鍵で指し、forward の呼び出し情報で運び、block が扱いを宣言する](../../../adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md) blob:20fc91a7bed54a8229c8fb6aa3574dd3e66fa869

## 要点

- 要素の数が変わる観測を token の並びにする構成で、空きの token を注意とまとめから外すための判断である。
- 空きを示す鍵は branch の設定で指し、block ごとに差し替えられる。
- branch を実行する側がマスクを作り、forward の呼び出し情報で block へ渡す。block の forward の形は変えない。
- block は、マスクの扱い（読まない・使う・先頭に足す・まとめる）を宣言する。宣言の無い block は、止めずに WARN で知らせる。
- 退けた形は、block が Tensor とマスクの組を受けて返す形、block の設定だけで鍵を指す形、既定の鍵を決めておく形、block が次のマスクも作って返す形、宣言の無い block で止める形とマスクを捨てる形である。

## 主要な概念

- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
