---
title: 整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめを足す
page_kind: サマリ
material: "[[docs/memo/0227_embedding_lookup_and_token_mask_10rfd.md|0227_embedding_lookup_and_token_mask_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
updated: 2026-12-16
---
# 整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめを足す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0227　整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめを足す RFD](../../../memo/0227_embedding_lookup_and_token_mask_10rfd.md) blob:950c375695abb68bcc6c7f914e160e5556f199bb

## 要点

- 2026-12-15 に課題 3 件（e10f31・e658dc・18de18）を題材に設計した。仕組みを作るところまでを範囲とし、成績への効き目と、速さ・メモリの比較は扱わない。
- 埋め込みの block `Embedding` は、`(raw)` で受けた整数の鍵の番号で表の行を引く。−1 の要素は、学習しない 0 のベクトルである。同じ重みなら、今の one-hot と bias 無し Linear の組と同じ値になる。
- 表の行の数は、`embed.num_classes` を書けばその数、書かなければ鍵の宣言のクラス数にする。宣言より小さい数と、宣言から決められない所での書き忘れは、構築で止める。
- 番号の範囲は、CPU では forward ごとに確かめ、CUDA では Debug と RelWithDebInfo のビルドだけで確かめる。
- 空きを示す鍵は、branch の設定キー `token_mask_key` に書く。block の `token_mask_key` で、その block に渡すマスクだけを差し替えられる。どちらも書かなければマスク無しで、既定の鍵は置かない。
- branch を実行する側がマスクを作り、forward の呼び出し情報（`NetworkForwardContext`）で block へ運ぶ。block は、マスクの扱いを「宣言しない・読まない・使う・先頭に足す・まとめる」のどれかで答え、「宣言しない」block は、止めずに WARN で知らせる。
- TransformerEncoder は、SDPA と MultiheadAttention のどちらの経路でも、空きの token を key から外す。全部が空きの行は、注意の項を 0 にし、NaN を出さない。
- まとめは、GAP1D が有効な token だけの平均、Flatten が空きの 0 埋め、ClsExtract が先頭の取り出し（先頭が空きの行は 0 のベクトル）である。
- attention エントロピーは、マスクがあれば有効な token だけで計算し、ln（有効な token の数）で割る。
- マスクを使わない構成（今あるすべての設定）は、変更の前後で同じ結果になる。判断は [ADR 0111](../../../adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md) に記録した。

## 内容

### 目的と問題

観測に、長さ N の離散の Vector の鍵（カテゴリの番号。空きは −1）を持たせ、要素ごとに埋め込んで TransformerEncoder に通し、空きを除いて 1 つのベクトルにまとめる構成を作る。今の部品では、入口が離散の鍵を one-hot の float に広げる（B = 1,024、N = 36、C = 983 で、途中の int64 と float32 が合わせて約 435 MB。計算）。注意にマスクを渡す口と、block へマスクを運ぶ口が無く、GAP1D は全部の位置の平均を取る。

### 現状と試作

libtorch だけの試作（CPU と CUDA）で、次を確かめた。行の key を全部外すと、SDPA の出力は 0 で、MultiheadAttention の出力は NaN になる。bool のマスクは、SDPA では真が注意に加わり、MultiheadAttention の `key_padding_mask` では真が外れる。MultiheadAttention の経路のマスクは、bf16 では例外になる。決定性のモードで、表引きの backward と、マスクを渡した注意の forward・backward は、繰り返しても一致する。速さは測っていない。

### 決定

- `Embedding` の初期化は、`Linear` と同じ設定・同じ乱数での重みの転置と同じ値にする。パラメータは `weight`（［行の数, `embed.dim`］）だけである。one-hot の組から替えた Run は、前の checkpoint を読めない。
- マスクの鍵は、入力なら one-hot に広げる前の値を読む。整数は −1 でない要素、bool は真の要素を有効とする。実数と、[B, N] でない形は止める。
- `token_mask_key` の指定は構築で確かめる。未知の鍵と、マスクを読まない block への指定は止め、下限の宣言が −1 より大きい整数の鍵と、受け取る block の無い指定は WARN を出す。
- マスクと入力の形が違えば、forward で止める。ClsAppend を通ると、マスクの先頭に真を 1 つ足す。
- マスクが生きたまま終わる branch は、伸ばしたマスクを鍵「branch 名/token_mask」で出す。後ろの branch・block と body の出力から指せるので、平均と先頭の token の両方を組める。このとき、平均は先頭の token を含む。
- 空きの中身が結果に入らないことは、宣言した block だけで組み、途中でマスクを差し替えない構成で保証する。差し替えた構成での範囲は、§5.3 に定める。
- MultiheadAttention の経路は、マスクがあるとき、AMP の下でも float32 で計算する。
- 設計文書 130・030・200 と nn.txt の注記を直す。実装はステージに分けず、1 回で行う。

### 選ばなかった形

表の大きさを宣言だけで決める形と、設定に必ず書く形。−1 に学習する専用の行を置く形。block の口を Tensor とマスクの組にする形、Tensor にマスクを混ぜる形、0 のベクトルを空きとみなす形、block の設定だけに鍵を書く形、既定の鍵を置く形。宣言の無い block で止める形と、マスクを捨てる形、block が次のマスクも作って返す形。全部が空きの行だけ全部の key を見る形。空きを除く平均の別の block を足す形。埋め込みの block を先のステージにする形。

### 範囲の外

位置の符号化（9e3ba1）、項目ごとに点をつける head（550c5a）、学習するまとめと先頭の token を除いた平均（bcc177）、成績の比較（6da261）は、それぞれ課題に記録した。NN の入口の整形へのモードの追加と、今ある one-hot の設定の置き換えは、しない。

### 受入

17 項。埋め込みと one-hot の組の一致、行の数、番号の検査、初期化、空きの中身を変えても出力とまとめた値が変わらないこと（2 つの経路）、全部が空きの行、まとめの値、指定と形の検査、差し替えと外へ出すマスク、attention エントロピー、CUDA での決定性、鍵を集める所と記録、文書の追随を確かめる。マスクを使わない出荷の 4 環境では、変更の前後の scalar と trace の全レコードの一致を確かめる。

### 未決

題材の構成での速さとメモリ（U25）。Run で問題になったら、`Embedding` と one-hot の組、マスクの有無の時間とメモリを測る。

### その後の変更

- 2026-12-16 のコミットで実装した。出荷の 4 環境で、変更前後の全レコード（226,564 点）が一致した。速さは測っていない（[実装の記録](../../../memo/0227_embedding_lookup_and_token_mask_20impl.md)、「変更後の実行と照合」「完了報告」）。
- 出荷設定の検証は、未使用のカタログの `Embedding` にだけ仮の入力の宣言を渡し、宣言から行数を決める設定も全キーを読んだかを確かめる。

## 主要な概念

- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
