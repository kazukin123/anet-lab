---
title: Forwarder と Perception
page_kind: サマリ
material: "[[docs/design/135_forwarder_and_perception.jp.md|135_forwarder_and_perception.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-30
---
# Forwarder と Perception

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md) blob:1d0cc25b29c3283d9e61e17f72cfaa7415c52aad

## 要点

- Forwarder は保存用の Frame と Network に渡す Perception を用途別に作る。
- 部品が必要な列と相対範囲を宣言し、組み立てた Forwarder が全体の要求を答える。
- Actor と ReplayBuffer は別の履歴から同じ形式の束を切り出す。
- 直前行動は離散値のまま渡し、開始前には −1 を入れる。
- 可視化では 1 枚の観測からエピソード開始直後の入力を再現する。
- Frame は、Env の観測のうち Agent が残すキーに、Agent が足した情報を合わせた 1 行分である。`DropKeys` は経験の受入れで指定キーをデータと spec から除き、Replay にも保存しない。

## 内容

### 1〜2　観測と系列

TensorSpec は batch 軸を除く形と値の属性を持つ。行動選択と Sample で同じキーの意味や系列軸が違うと、Network に渡す時点で食い違う。DefaultDQN では可視化用の出力を基準に両方を照合する。Rainbow はこの Perception 用 Forwarder を渡さない。

### 3〜5　部品と構築

ForwarderBuilder は観測 1 行と要求時だけ読む列の spec を受け取る。PerceptionFromSeries では GetRequiredSeries で各部品に範囲を聞く。FrameStack は観測、PrevAction は基準点より前の行動を要求する。Series は列と範囲を指定する。実際に履歴を保持するのはこれらの部品を呼ぶ側である。

### 6　処理の流れ

経験の取り込みでは現在と次の観測を FrameWithStatsUpdate に渡し、必要な統計を更新する。ReplayBuffer には Frame・行動・info・開始の印を保存する。この経路では系列を要求しない。

行動選択では Actor の履歴から、学習では Sample から要求された範囲を得る。可視化では MakeStartSeries を使う。開始の印より前に別のエピソードの行動を混ぜない。

### 7〜9　設定と確認

Normalize は値を変換し、DropKeys は経験の受入れで指定キーを除く（Perception では、入力に残っている指定キーだけを除く）。`Normalize` より前に `DropKeys` を置けば、外すキーの統計を作らない。SetSpec は属性を検査・変更し、適用する ForwardKind を絞れる。部品の追加時には構築時の仕様と実際に届く束を照合する。Run の dot には構造と詳細を分けて記録する。

### その後の変更

- 受入れの出力には 1 つ以上のキーが要り、Env に無いキーや、形・dtype の変更は認めない。Frame の spec は残るキーの Env の宣言で、受入れの `SetSpec` の変更は引き継がない。除外したときはキー名と 1 行あたりのバイト数を INFO に出す（§6.1）。
- Sample 用・可視化用の Forwarder と ReplayBuffer は Frame の spec で作る。DefaultDQN の Actor は初回に、届いた観測を Env の spec と照合する。必須キーの欠落は名前を示して拒み、`NeedsObservation` が不要と答えたキーは省ける。毎回 Frame のキーだけを device へ送る（§6.1・§6.2・§6.5）。
- `active` がある経験では、有効な行だけで統計を更新し、Replay へ渡す全行の現在と次の観測も Frame のキーに絞る（§6.3）。
- 受入れの構築は未知のキーの指定を拒み、全キーの除外はどの依頼でも拒む。外したキーを Perception の `Series`・`FrameStack` の明示指定・`SetSpec` が参照すると構築で止まる（§7.3）。
- 受入れの部品は、値を読むキーを `ReadsInput(key)`、入力による状態更新の有無を `UpdatesStateFromInput()` で示す。既定はともに `true` で、素通し・`SetSpec`・`DropKeys` は読まず更新もしない。正規化してから落とすキーは、正規化の対象なら省けない。
- DefaultDQN の評価関数は、呼び出し中だけ入力を借りる。戻った直後（回復可能な例外のあとも含む）から CPU 入力を使い回せる。出力を CPU で読む側の待ちは別に要る。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
