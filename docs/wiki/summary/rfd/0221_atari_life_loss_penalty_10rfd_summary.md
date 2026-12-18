---
title: Env の出来事ごとの報酬の設定を reward にそろえ、Atari で Life を失った step に報酬を足す
page_kind: サマリ
material: "[[docs/memo/0221_atari_life_loss_penalty_10rfd.md|0221_atari_life_loss_penalty_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
  - "[[docs/wiki/concepts/subjects/atari.md|Atari横断]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
updated: 2026-12-13
---
# Env の出来事ごとの報酬の設定を reward にそろえ、Atari で Life を失った step に報酬を足す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0221　Env の出来事ごとの報酬の設定を `reward` にそろえ、Atari で Life を失った step に報酬を足す RFD](../../../memo/0221_atari_life_loss_penalty_10rfd.md) blob:2ac124b6619b6b73accfec40b51bc433bd7c37ed

## 要点

- 2026-12-11 にグリルを行い、暫定の印を外した。2026-12-11 に実装済み。
- AtariEnv が、Life を失った step の返す報酬に、設定した値を足す。既定は 0 で、足さない。エピソードの区切り、観測、生スコアは変わらない。
- 報酬の切り方をモード `AtariEnv.reward.mode`（`raw`・`clip`）にし、足す値はモードごとの設定キー（`reward.raw.life_loss`・`reward.clip.life_loss`）に持つ。`reward_clip` は消す。
- 出来事に結び付けた報酬の設定を、どの Env でも `<Env>.reward.<出来事の名前>` にそろえる。DropMerge の 4 つ（`*_penalty`）と GridMaze の 4 つ（`reward_*`）も移し、値は変えない。別名は置かない。
- 評価用の Env にも同じ報酬を入れる。1 ゲームで Life を失った回数 `life_loss_count` を、記録・ログ行・グラフに出す。Evaluation Trace では個別に列を指定できる。
- 学習の序盤が縮むかは、この RFD では確かめない。効果の測定は Atari の枠の仕事にした。

## 内容

### 目的と問題

AtariEnv は、Life を失ったことに対して報酬を足さず、知らせる手段が無い。足す値の単位は、報酬を切るかどうかで変わる（切らない構成は生の点を返し、学習での倍率は Run ごとに決める。Montezuma の土台は 0.001 倍である。切る構成は −1・0・1 を倍率 1.0 で学ぶ）。出来事に結び付けた報酬の設定の型は、DropMerge の `<出来事>_penalty` と GridMaze の `reward_<出来事>` の 2 つがあり、値はどちらも報酬そのもので、符号の検査は無い。

### 現状

AtariEnv は、frame skip の窓の終わりに ALE の残機を 1 回比べ、`episodic_life = true` の終端にだけ使う。生スコアは、返す報酬を作る前の生報酬から数える。
Montezuma の最後の Life は、game over の step に残機 1 から 0 への減りとして見える。ALE 0.12.0 のゲームのヘッダ 104 本のうち、game over で残機が 0 になる形は 63 本、常に 0 は 15 本だった。
63 本のうち、Space Invaders・Haunted House・Pitfall II は、残機が残っていても終わる条件を持つ。終わりの step に残機が 2 以上から 0 になり、Life を失っていなくても減りとして見える。
読まれない設定キーは、評価の定義の下に書いたものは Run の組み立てで ERROR になるが、Env の既定の側（bat の引数を含む）に書いたものは WARN `Unread config keys` に名前が出るだけで、Run は読む設定キーの既定の値で進む。
DropMerge の今の Run で効く報酬は、既定の連鎖（`DropMergeEnv.@baseline` と `E1`）で決まり、game over −10、NoDropTimeout −10、NOOP 0、DROP でない step 0 である。4 つとも、コードの既定と違う。
数の設定値の NaN と無限大は、設定の読み取りが ERROR で止める。
Montezuma の部屋 1 の 100 回の死で、避けられた最後の行動から残機が減るまでは、中央値 11 手、最大 30 手だった（乱数の列 60 通りで調べた値）。
土台の序盤の上位 2 行動の Q の差は 0.001〜0.005 で、−10 点は学習で −0.01、鍵は 0.1 である。
土台の 5 本は、0〜3M に終わったゲームの 0.3〜1.2% しか鍵を取らず、扉に届くゲームが半分を超えるのは 5.0〜6.5M の窓だった。
評価の報酬は、メトリクスとログにしか使われない。報酬を学習用と評価用で変える設定は、設定ファイルに 1 行も無い。

### 決定

- 知らせる形: AtariEnv が `Step` の返す報酬に足す。Agent が残機を読む形は採らない。
- `clip` のモードでは、切った報酬に値を足したあと、−1〜1 に収める。
- Life を失ったとみなすのは、窓の終わりの残機が前の step より小さい step で、最後の Life も含む。game over の step（窓の終わりに ALE がゲームの終わりを報告した step。補助の NOOP より前の時点で見る）では、前の残機が 1 のときだけとみなす（前の残機が 2 以上のまま終わる step を除く）。1 つの step で 2 つ以上減っても 1 回。
- 値の検査: 足すのは、`reward.mode` の語と、`clip` 側の −1〜1 の 2 つ。符号は検査しない。選んでいないモードの設定キーも値域は検査する。NaN と無限大は、今ある設定の読み取りが止めるので、`raw` 側にも、DropMerge と GridMaze の 8 つの設定キーにも、検査は足さない。
- DropMerge の NoDropTimeout の報酬は `reward.no_drop_timeout` に置き、フラグ `use_no_drop_timeout_gameover` は変えない。ほかの関心のモードや有効フラグで出来事が起きないときに使われない設定キーも `reward` に置くことを、名前の付け方の規約に足す（ADR 0106）。ゲームの点を決める値（DropMerge の `fruit_scores`）は、この規約の対象にしない。
- 読まれない設定キーの扱いは変えない。旧い名前を Env の既定の側に書いた Run は、止まらずに WARN を出して、新しい設定キーの既定で走る。止める仕組みは足さない。
- 上位エピソード記憶の順位は変えない。足した報酬を含む和で並べる。
- 過去の記録、固定の比較資材 `rfd0072` の期待値、受入の Run の設定の写しは直さない。bat の 3 本は直す。
- 実装は段階に分けない。設定キーを移すので、変更を機械に入れる前に、その機械で古い exe の並びが走っていないことを確かめる。

### 選ばなかった形

1 つの設定キーで切ったあとに足す形（単位を名前から読めない）、切る前に足す形（切る構成で値の大きさが消える）、今は `raw` にだけ足せるようにする形、評価側を設定で 0 に戻す行を常設する形、Env が学習用のときだけ足す形、メトリクスを足さない形、game over の step でも前の残機によらず数える形、DropMerge の NoDropTimeout のまとまりごとモードの形へ移す形、読まれない設定キーを ERROR で止める仕組みを足す形。

### 効き目を損ねうること

動かずに立ち止まる方策が得になること、部屋 22 を渡る試しを控えること、上位エピソード記憶の順位が変わること（和が正のものだけを採る）、SAIL項が価値を下げる向きに重なること、切る構成の評価の報酬の和が「点が入った回数」そのものではなくなること（Life を失った回数を使う式で戻せる。足したあとに −1〜1 へ収めた step があると、その分だけずれる）。

### 成功の測り方と受入

値だけが違う 2 つの Env の比較（`raw` でも `clip` でも、報酬の差は残機の減った step だけ、ほかは等しい）、`clip` の収め方、Life を失ったかの判定の組、DropMerge・GridMaze の今あるテストが期待値を変えずに通ること、8 つの設定キーの NaN と無限大が新しい名前でも止まること、設定の解決結果の差が名前だけであること、旧い 9 つの名前が直す範囲に残らないこと。

### 未決

なし。欠けた前提（足した報酬で序盤が縮むか、序盤の部屋 1 の死が落下によるものか）は、前提なしで決めた。

## 主要な概念

- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
- [Atari横断](../../concepts/subjects/atari.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
