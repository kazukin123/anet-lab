---
title: 整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめの案
page_kind: サマリ
material: "[[docs/memo/0227_embedding_lookup_and_token_mask_10rfd.md|0227_embedding_lookup_and_token_mask_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-15
---
# 整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめの案

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0227　整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめを足す RFD](../../../memo/0227_embedding_lookup_and_token_mask_10rfd.md) blob:0412310ae69eced91b82873ed9b8b1d98e1ec835

## 要点

- 暫定の起票で、確定した決定は無い。§5〜§7 は §4 の未決表（U1〜U24）の暫定の既定を前提にした試案である。
- 起点は、長さ N の離散の Vector の鍵（カテゴリの番号、空きは −1）を要素ごとに埋め込み、TransformerEncoder に通して、空きを除いて 1 つのベクトルにまとめる構成を作りたいという、2026-12-15 の開発者の指示である。課題は 3 件（e10f31・e658dc・18de18）。
- 埋め込みの block の暫定の既定は、type `Embedding`。`(raw)` で整数の鍵を受け、表の大きさは `emb.num_classes`・`emb.dim` で書き、値の範囲を forward ごとに確かめる。−1 は学習しない 0 のベクトルで、同じ重みなら今の one-hot と bias 無し Linear の組と同じ値になる。
- マスクの暫定の既定は、branch の設定キー `token_mask` で鍵を指し、forward の呼び出し情報（公開ヘッダの `NetworkForwardContext`）で branch の block へ運ぶ形。block は token の軸への効き目を答え、扱えない block があれば構築で止める。
- TransformerEncoder は、SDPA の経路に `attn_mask`、MultiheadAttention の経路に `key_padding_mask` を渡す。全部が空きの行は注意の出力を 0 にし、NaN を出さない。ClsAppend はマスクの先頭に真を 1 つ足す。
- まとめは、GAP1D がマスクのあるときだけ有効な token の平均を取り、ClsExtract の出力は変えない。平均と先頭の token の両方をつなぐ形は、グリルで決める。
- attention エントロピーの診断は、マスクがあれば有効な token だけで計算し、ln（有効な数）で割る。
- マスクを使わない構成（出荷のすべての設定）は、変更の前後で同じ結果になる（出荷の 4 環境の全レコードの一致で確かめる）。位置の符号化と、項目ごとに点をつける head は範囲の外。
- 欠けた前提は、成績への効き目、one-hot の組のメモリと時間の実測、SDPA にマスクを渡したときの backend と決定性、表引きの backward の CUDA での決定性である。

## 内容

### 問題とゴール

NN の入口は離散の鍵を one-hot の float に広げ、B = 1,024、N = 36、C = 983 では途中の int64 と float32 が合わせて約 435 MB になる（計算）。TransformerEncoder の 2 つの経路はどちらもマスクを渡さず、block の口は Tensor 1 本で、呼び出し情報にもマスクの欄が無い。GAP1D は全部の位置の平均を取る。ゴールは、表引きで埋め込めること、空きの token を注意とまとめから外せること、全部が空きの行でも NaN を出さないこと、マスクを使わない構成を変えないことである。

### 現状

`(raw)` で整数のまま block へ届けられるが、表を引く block は無い。block は作るときに入力の spec を知らない（`ModuleContext` は乱数源だけ）。ClsAppend・ClsExtract・GAP1D は空きを知らない。attention エントロピーは全 token を数え、ln（token の数）で割る。出荷の設定で TransformerEncoder などを使う所は、どれもマスクを持たない。

### 未決表に置いた既定

表の大きさは設定に書く（spec を block へ渡す形は別案）。−1 は学習しない 0 のベクトル（学習する専用の行は別案で、RFD0142 が退けた未行動専用のクラスと同じ向き）。checkpoint は、組み方を替えた Run では読めず、変換の道具は作らない。マスクの運び方は呼び出し情報で、block の口を変える形、Tensor にマスクを混ぜる形、0 のベクトルを空きとみなす形は退けた。block の効き目の既定は「扱えない」。実装の分け目の案は、埋め込みの block を先のステージにし、マスクとまとめをあとのステージにする形である。

### 条件付きの仕様と受入

受入は 14 項。埋め込みと one-hot の組の出力と勾配の一致、値の範囲と設定の検査、初期化、空きの中身を変えても有効な位置の出力が変わらないこと（2 つの経路）、全部が空きの行、ClsAppend と先頭の token、GAP1D の平均、構築と forward の検査、attention エントロピー、出荷の 4 環境の等価性、CUDA での決定性、メモリと時間の測定、文書の追随である。

## 主要な概念

- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
