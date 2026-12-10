---
title: Atari で Life を失った step に負の報酬を足す（エピソードは続ける、暫定）
page_kind: サマリ
material: "[[docs/memo/0221_atari_life_loss_penalty_10rfd.md|0221_atari_life_loss_penalty_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
  - "[[docs/wiki/concepts/subjects/atari.md|Atari横断]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
updated: 2026-12-11
---
# Atari で Life を失った step に負の報酬を足す（エピソードは続ける、暫定）

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0221　Atari で Life を失った step に負の報酬を足す（エピソードは続ける）RFD](../../../memo/0221_atari_life_loss_penalty_10rfd.md) blob:3c8d48e30fe8fffa09d81a16f5ea31f6c4fe272a

## 要点

- 暫定の起票で、決まったことは無い。形・値・比べ方は、すべて未決表の暫定の既定である。
- 狙いは、Montezuma の序盤（開始の部屋で Life を失い続ける数 M step）を縮めて、1 本の総 step を減らし、seed の本数を稼ぐこと。どちらの道に入るかと最終成績は狙わない。
- 土台の 5 本は、0〜3M に終わったゲームの 0.3〜1.2% しか鍵を取らず、扉に届くゲームが半分を超えるのは 5.0〜6.5M の窓だった。
- 暫定の既定は、学習側の AtariEnv が、残機の減った step の返す報酬に、0 以下の値 `AtariEnv.life_loss_penalty`（既定 0）を足す形。生スコア・エピソードの区切り・評価の条件は変えない。
- 効くかと、適した値は分かっていない。序盤が半分になっても、減るのは 30M の 8〜11% である。

## 内容

### 目的と問題

Life を失っても報酬は 0 で、エピソードも続く。最後でない Life を失う損は、その先で取れたはずの点が減ることでしか価値に出ない。点をほぼ取れていない序盤は、死ぬ行動と死なない行動の外的の価値に差が付かない。

### 現状

AtariEnv は、frame skip の窓の終わりに ALE の残機を 1 回比べ、`episodic_life = true` の終端にだけ使う。生スコアは、返す報酬を作る前の生報酬から数える。
Montezuma の最後の Life は、game over の step に残機 1 から 0 への減りとして見える。ALE 0.12.0 のゲームのヘッダ 104 本のうち、game over で残機が 0 になる形は 63 本、常に 0 は 15 本だった。
Montezuma の部屋 1 の 100 回の死で、避けられた最後の行動から残機が減るまでは、中央値 11 手、最大 30 手だった（乱数の列 60 通りで調べた値）。
土台の序盤の上位 2 行動の Q の差は 0.001〜0.005 で、−10 点は学習で −0.01、鍵は 0.1 である。
DropMerge は、負の値のままの `*_penalty` を step の報酬に足し、生スコアを変えない。
学習側だけを `episodic_life` にした Run は、序盤が早くならなかった。

### 候補と暫定の既定

Agent が残機を読んで足す形と、`episodic_life` で終端にする形を、Env が足す形と比べた。
足す位置は `reward_clip` のあと。Life を失ったとみなすのは、窓の終わりの残機が前の step より小さい step で、減った数によらず 1 回、最後の Life も含む。
評価側は、`episodic_life` と同じく、評価ごとの設定の行で 0 に戻す。この行は、キーを知らない古い exe を止めるので、古い exe の並びが無いときに入れる。
正の値、有限でない値、数として読めない値は、構築時に止める。メトリクスは足さない。
最初に試す値は −10。序盤のあとに 0 へ下げる予定は、実験の結果が要るので先送りする。

### 効き目を損ねうること

動かずに立ち止まる方策が得になること、部屋 22 を渡る試しを控えること、上位エピソード記憶の順位が変わること（和が正のものだけを採る）、SAIL項が価値を下げる向きに重なること。

### 成功の測り方と受入

土台に 1 キーだけ足した 10M の Run を seed 1〜3 で流し、扉に届くゲームが半分を超える窓を、土台の 5.0〜6.5M と比べる。3 本とも 5.0M より早ければ 30M の Run に進み、ぶれと区別できなければ −50 で 1 回だけ試す。
受入は、値だけが違う 2 つの Env の比較（報酬の差は残機の減った step だけ、ほかは等しい）と、評価側の実効設定が 0 であること。

### 未決

未決表の 14 行のすべて。欠けた前提は、負の報酬で序盤が縮むか、序盤の部屋 1 の死が落下によるものか、の 2 つ。

## 主要な概念

- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
- [Atari横断](../../concepts/subjects/atari.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
