---
title: 補助データの要素のラベルは、Env の仕様で宣言する
page_kind: サマリ
material: "[[docs/adr/0105-aux-data-element-labels-are-declared-in-envspec.md|0105-aux-data-element-labels-are-declared-in-envspec]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
updated: 2026-12-09
---
# 補助データの要素のラベルは、Env の仕様で宣言する

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0105](../../../adr/0105-aux-data-element-labels-are-declared-in-envspec.md) blob:ec910c651f0626fd831f7ff038f7f22c884a6864

## 要点

- Atari の RAM メトリクスの定義が 135 本になり、ラベルごとの tensor を補助データに載せる形では tensor の数が定義の数に比例する（RFD0220）。
- 値は鍵 1 つの tensor にまとめて補助データに載せ、鍵の形と要素のラベルは `EnvSpec` の `aux_spec` で宣言する。
- ラベルは Run のあいだ変わらず、観測の仕様の `TensorSpec` の `labels` と同じ形を当てれば、画面は Env の設定キーの書式を知らずに済む。
- ラベルを毎 step 運ぶ案は見送り。仕様の `info` に入れる案、画面が設定から読む案、値と印を 2 本の tensor に分ける案は却下。
- `aux_spec` の宣言は任意で、基盤は step ごとに検査しない。仕様どうしの比較にも入らない。
- 何も起きていない要素を省く判定は Env が持ち、省く要素は NaN で渡す。読む側は定義の種類を知らない。

## 主要な概念

- [Env 共通基盤](../../concepts/framework/320_env_core.md)
- [Env 個別実装](../../concepts/framework/322_env_individual.md)
