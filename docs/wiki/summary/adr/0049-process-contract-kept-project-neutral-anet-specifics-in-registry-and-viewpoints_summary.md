---
title: プロセス契約とレビューエージェントの定義は、プロジェクトに依存しない文面に保ち、anet 固有のことはレジストリと観点に置く
page_kind: サマリ
material: "[[docs/adr/0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints.md|0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/311_dev_tools.md|開発プロセス・開発ツール・テスト基盤（311）]]"
updated: 2026-11-28
---
# プロセス契約とレビューエージェントの定義は、プロジェクトに依存しない文面に保ち、anet 固有のことはレジストリと観点に置く

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0049](../../../adr/0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints.md) blob:750b34c405a200a10ced78e6ec566dfffe6c8de7

## 要点

- 工程とレビューエージェントの定義は、複数プロジェクトで改善を持ち寄れる共有の文面にする。
- anet 固有の対象や用語への対応はレジストリとレビュー観点で示す。
- anet 専用に書き換える案では他のプロジェクトとの差分を追いにくい。
- ローカルでの変更を一切禁じる案では、使用時に見つけた改善を反映しにくい。
- 後の決定で共有コアにおける skill・エージェント・アダプタの anet- 接頭辞を認めた。

## 主要な概念

- [開発プロセス・開発ツール・テスト基盤（311）](../../concepts/framework/311_dev_tools.md)
