---
title: DropKeys で外す観測キーを、経験の受入れで Frame から外し、Replay に積まない
page_kind: サマリ
material: "[[docs/memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md|0226_dropkeys_drops_keys_from_frame_at_intake_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-16
---
# DropKeys で外す観測キーを、経験の受入れで Frame から外し、Replay に積まない

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0226　DropKeys で外す観測キーを、経験の受入れで Frame から外し、Replay に積まない RFD](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md) blob:abcda25a881aa2d6329c43b71a95e532cdeaa516

## 要点

- 2026-12-15 に課題 bd43a1 を題材に設計し、[実装と検証の記録](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_20impl.md)を作成した。
- `DropKeys` は経験の受入れ（`FrameWithStatsUpdate`）でも指定したキーを落とす。Frame は Env の観測のキーの一部になり、外したキーは Replay（上位エピソードの Replay を含む）に積まない。
- Frame の spec は、Env の観測の spec のうち、受入れの出力に残るキーの行にする。受入れの出力の spec そのものは使わない（`SetSpec` が受入れで `scale` を変えうるため）。
- Env の観測から Frame を作るのは、DefaultDQN が、作った受入れの Forwarder の出力のキーで観測を絞ることで行う。依頼の種類は足さず、公開ヘッダは変えない。受入れはキーを落とすだけで値を変えない、という決まりに頼る。
- Actor と可視化は、Frame のキーで絞ってから device へ送る。Actor の最初の frame の照合は、絞る前の観測を Env の観測の spec と照らす。
- RND・合法手の検査・評価 Runner は、今までどおり Env の観測を読む。Rainbow は変えない。
- 受入れの出力に Env の観測の全キーが残る構成（組み込みの部品で組むなら `DropKeys` を書かない構成。出荷の設定はどれもこれ）は、変更の前後で同じ結果になる（出荷の 4 環境の全レコードの一致で確かめる）。`DropKeys` のほかの部品が受入れでキーを落とす構成は、変更前は構築で止まっていた。変更後は出力が空でなく、すべての出力キーが Env にあり、形と dtype が Env と同じなら許す。
- 外すキーを Perception の側で読む部品の設定（`Series` の `input_key` など）は、Perception の構築で止める。外すキーの履歴だけを残す構成は書けなくなる。
- 実装は 2026-12-15 のコミットで入った。4 環境の変更前後の全レコードの一致を確かめ、メモリと速さは測っていない。

## 内容

### 目的と問題

Env がほかの Agent 用の大きな観測キーを出すと、`DropKeys` で Perception から外しても、Replay はそのキーを積み、Actor は丸ごと device へ運ぶ。1 行 8,192 バイトのキーを 262,144 件積むと、そのキーだけで約 2.1 GB になる（計算）。DefaultDQN は、Frame が Env の観測と同じ spec であることを前提に組み、受入れでキーを落とす部品は構築で止まる。

### 現状

`DropKeys` は受入れではキーを通し、Perception を作る依頼でだけ落とす。Replay、上位エピソードの Replay、3 つの Perception、Actor の履歴は、Env の観測の spec で作る。行ごとのフラグがある経験では、受入れを有効な行に通して統計だけを更新し、Replay には元の経験を渡す。`DropKeys` を書いた設定は、apps・data・docs/experiments に無い。

### 決定

- `DropKeys` の検査: 知らないキーは受入れの Forwarder を作るときに止める。全部を落とす指定は、どの依頼でも止める。Perception を作る依頼では、入力にあるキーだけを落とし、無いキーには何もしない。
- 構築のとき、受入れの出力のキーが 1 つ以上あり、Env の観測のキーの一部で、形と dtype が同じかを確かめる。外すキーがあれば INFO を 1 行出す（`DefaultDQN: Frame excludes observation keys=[…] bytes_per_row=…`）。
- 行ごとのフラグがある経験でも、Replay に渡す観測を Frame のキーで絞る。統計は有効な行だけで更新する。
- 正規化は並べたとおりに働く。`DropKeys` より前の `Normalize` は外すキーの統計を持ち、後ろの `Normalize` は持たない。
- 受入れが値を変えないことは、構築で spec を、組み込みの 6 つの種類の値をテストで確かめ、毎 step には確かめない。
- RFD0161 の「`DropKeys` は Frame に残す」を、前提が変わった（ほかの Agent 用の大きなキー）として開き直した。保存するとき用の逆方向の口（ADR 0084 の先送り）は、キーを落とすだけなら要らないので作らない。判断は ADR 0110 に記録した。

### 選ばなかった形

統計を更新せずに Frame を作る依頼の種類を足す形（受入れで値を変える部品が要るようになったら見直す）、`DropKeys` に Frame に残すモードを足す形（外すキーの履歴だけを残す構成が要るようになったら見直す）、外すキーを読む部品が無いキーを黙って飛ばす形、Frame の spec を受入れの出力の spec にする形、Actor の照合を絞ったあとに当てる形、逆方向の口、lane を振り分ける側や Replay が自動でキーを外す形、Env の側でキーを出さない形。

### 成功の測り方と受入

`DropKeys` の部品、受入れが値を変えないこと、DefaultDQN の構築と INFO、Replay が外したキーを持たないこと、Actor と可視化が外したキーを device へ送らないこと（中身の無い meta の Tensor を渡して確かめる）、mask を外す構成の動きを、テストで確かめる。`DropKeys` を書かない出荷の 4 環境で、変更の前後の scalar と trace の全レコードの一致を確かめる。メモリと速さは測らない。

### 未決

未決は無い。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
