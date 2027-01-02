---
title: モードで使う設定キーが変わるときは、関心ごとのスコープに mode を置き、設定キーはモードの名前空間に持つ
page_kind: サマリ
material: "[[docs/adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md|0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/316_config.md|316 設定管理]]"
updated: 2026-12-13
---
# モードで使う設定キーが変わるときは、関心ごとのスコープに mode を置き、設定キーはモードの名前空間に持つ

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0092](../../../adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md) blob:e1ab83b5a5243a0d5ad9301696bb20a75ddfe230

## 要点

- ADR 0106 の出来事別報酬は、別の設定で出来事が起きなくても reward の下に置き、使わない値も読む。
- モードで使うキーや意味が変わる設定には関心ごとのスコープを設ける。
- 選択はスコープの mode で表し、個別の設定はモード名の下に置く。
- 同名でも単位や適した値が異なればモード別に分ける。
- どのモードでも同じに使う部品の設定は共有できる。
- 該当する既存設定を変更するときにまとめて移す。値だけ選ぶ単純なモードまで同じ構造に変えない。

## 主要な概念

- [316 設定管理](../../concepts/framework/316_config.md)
