---
title: "Survey: RNN 系（再帰型のネットワーク）の歴代と最新の動向、深層強化学習での使い方"
page_kind: サマリ
material: "[[reports/survey/rnn_family_rl_survey_2026-12-02.md|rnn_family_rl_survey_2026-12-02]]"
material_kind: サーベイ
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
updated: 2026-12-09
---
# Survey: RNN 系（再帰型のネットワーク）の歴代と最新の動向、深層強化学習での使い方

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#サーベイ)

## 元の材料

[RNN 系のサーベイ](../../../../../reports/survey/rnn_family_rl_survey_2026-12-02.md) blob:53abb3f49106ad47ad10855bc3f851453fb65c6c

## 要点

- 歴代の RNN は、Elman・Jordan の再帰から、勾配の消失の解析、LSTM の重み 1 の自己結合とゲート、忘却ゲート、GRU の簡素化へと続き、大規模比較では標準の LSTM が残った。
- 線形の再帰と状態空間モデル（SSM）は、学習時に系列方向へ並列に計算し、推論は 1 step 定数の再帰で回す。Mamba 以降は遷移を入力の関数にした。
- RL での SSM の評価は割れている。POPGym（2023、PPO）では S4D が最下位で GRU が最良、境で初期化できる scan を作ったあとの個別の論文では有利な報告がある（多くは提案者自身の比較）。
- DRQN は 1 フレーム＋LSTM が frame stack の代わりになるが系統的な利点は無いとし、R2D2 は replay に固定長の系列と行動時の隠れ状態を保存して burn-in で状態の古さを抑え、Atari で LSTM なしの版を大きく上回った。
- frame stack と再帰の比較は出典ごとに比べ方が違い、値どうしは比べられない。差は学習器・予算・系列の扱いの違いを含み、再帰の有無だけに帰せない。
- 公開実装は、on-policy で rollout の先頭の状態だけを保存する型、境で系列を切って 0 詰めと mask をかける型、replay に重なり付きの系列と先頭の状態を保存して burn-in する型の 3 つに分かれる。
- 懸念として、計算の重さ、zero start state と隠れ状態の古さ、encoder の共有での失敗、勾配の不安定、記憶を持つことで下がる課題、Transformer の記憶も万能でないことが挙がる。
- R2D2 は査読中の版の数値だけを確かめており、最終版と違う可能性がある。公開実装は何も実行していない。

## 内容

### 1. 対象の問いと結論

4 つの問い（歴代の RNN、線形の再帰と SSM、深層 RL での使い方、実装の要点）に答える。論文は PDF を文字に起こして読み、一部は要旨か要約ツール経由である。公開実装は commit を固定して読み、実行していない。

### 2. 歴代の主要な RNN

Elman（1990）は隠れ層の写しを次の時刻へ入れ、Jordan（1986）は出力からの再帰で系列順序を扱った。Hochreiter（1991）と Bengio ら（1994）が勾配の消失を示し、LSTM（1997）は自己結合と乗算ゲートで長い遅れを解いた。忘却ゲート・peephole・全勾配の改良、GRU の簡素化を経て、変種の大規模比較では標準の LSTM が残った。逐次の計算という弱点は、Transformer と線形の再帰の出発点になった。

### 3. 線形の再帰と状態空間モデル

再帰を線形（多くは対角）にして、学習は畳み込みか parallel scan、推論は定数メモリの再帰で回す形が共通する。online の RL の記憶としては、POPGym で S4D と線形注意が下位、GRU が最良だった。エピソードの境で状態を初期化できる scan にした S5 以降は有利な報告もあるが、比較相手の調整や実装がそろっていない。world model とオフラインの RL でも評価がある。

### 4. 深層 RL での使い方と比べられ方

DRQN（Atari 9 本で系統的な差なし、フリッカーのある Pong では上）、A3C と IMPALA、R2D2（固定長の系列、stored state、burn-in）、その後続（Agent57・MEME は系列を 160 に伸ばし、MEME は burn-in を 0、積むフレームを 1 にした）、recurrent PPO、Recurrent Model-Free RL の知見、Transformer の記憶との比較、部分観測の比較基盤を並べる。frame stack との比べ方を出典ごとに表にし、比べ方が違うので値どうしは比べられないとする。再帰が効くかは課題の部分観測の強さで分かれる。

### 5. 実装の要点と公開実装

3 つの型に共通するのは、環境ごとの状態、境の印での初期化、系列の先頭の状態の保存である。違いは、境で系列を切って詰めるか（SB3 contrib・RLlib）、切らずにネットワークの中で reset するか（CleanRL・SEED RL・IMPALA）、burn-in を置くか（R2D2 系だけ）、truncation を区別するか（SB3 contrib は区別、CleanRL はしない）である。

### 6. 批判と懸念

RNN 一般と SSM への批判に加え、深層 RL では、frame stack に対する系統的な利点の無さ、計算の重さ、zero start state の害と隠れ状態の古さ、actor と critic の encoder の共有での失敗、勾配の不安定、記憶による成績の低下、Transformer の記憶の限界が報告されている。公開実装の既知の問題も挙げる。

### 7. 総合評価と 8. 調査の限界

論点 (1) は原典で流れを確かめた。論点 (2) は系統の変化は一致し、RL での評価は割れる。論点 (3) は部分観測の強さで効き方が分かれる。論点 (4) は on-policy と replay で作りが分かれる。R2D2 の最終版、要旨だけの論文、確かめていない値、被引用数の欠け、実行していない公開実装を限界として挙げる。

## 主要な概念

- [テンソル処理](../../../concepts/framework/314_tensor.md)
- [強化学習 共通基盤](../../../concepts/framework/318_rl_core.md)
