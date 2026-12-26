---
title: DropKeys で外すキーは保存する Frame からも外し、DefaultDQN は受入れの出力のキーで観測を絞る
page_kind: サマリ
material: "[[docs/adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md|0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-15
---
# DropKeys で外すキーは保存する Frame からも外し、DefaultDQN は受入れの出力のキーで観測を絞る

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[DropKeys で外すキーは保存する Frame からも外し、DefaultDQN は受入れの出力のキーで観測を絞る](../../../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md) blob:77fc4f537247c7da575d6be5039bb1708b59e553

## 要点

- `DropKeys` は経験の受入れでもキーを落とし、Frame は Env の観測のキーの一部になる。
- Actor・可視化・行ごとのフラグがある経験では、DefaultDQN が、作った受入れの Forwarder の出力のキーで観測を絞る。
- 受入れはキーを落とすだけで値を変えない、という決まりの上で、部品と公開ヘッダを変えずに済む。
- RND と評価 Runner は、今までどおり Env の観測を読む。
- 統計を更新せずに Frame を作る依頼の種類を足す形は、受入れで値を変える部品が要るようになるまで採らない。
- 保存するとき用の逆方向の口は作らない。キーを落とすだけなら、受入れの出力がそのまま保存する形になる。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
