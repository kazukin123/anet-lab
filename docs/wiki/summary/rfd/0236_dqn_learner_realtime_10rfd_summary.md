---
title: DQN の観測転送・行対応表と Learner ごとの経験作成
page_kind: サマリ
material: "[[docs/memo/0236_dqn_learner_realtime_10rfd.md|0236_dqn_learner_realtime_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
updated: 2026-12-28
---
# DQN の観測転送・行対応表と Learner ごとの経験作成

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0236　DQN の観測転送・行対応表と Learner ごとの経験作成](../../../memo/0236_dqn_learner_realtime_10rfd.md) blob:80a345a0c7729cf48679decb05365e4ac215a2f8

## 要点

- DQN の評価用推論と Munchausen のターゲット評価を優先する。子ごとの経験作成は独立して扱う。
- 評価に使うキーを選んだ後、CPU と転送先 CUDA だけで構成される入力のうち、CPU の値を同じストリームで非同期転送する。
- 関数内で転送完了をまとめて待ち、呼び出し側が戻った直後から CPU 入力を再利用できるようにする。
- Munchausen 有効かつ target 方式では、使用前に置き換わる TempoRL の中間表を作らない。
- 最終表は転送先、元の行数、反復が一致すれば再利用する。学習と Replay 診断で各 1 枚まで保持する。
- 複数の Agent を束ねる側には、更新結果を使うかを伝えて経験が要るかを聞く口と、行動決定や更新に要る観測キーを聞く口を用意する。どちらも既定では必要と答える。
- 実装時には機能の同等性を確かめる。専用の性能測定や改善率の達成は求めない。

## 内容

### 評価用推論の入力（§3.1、§5.1）

同じ CUDA ストリームで後続処理を順に実行しても、CPU はページ固定した入力を書き換えられる。そこで転送末尾を記録し、通常復帰でも途中の失敗でも、開始した転送が入力を使い終えたことを確認する。出力を CPU で読む側の同期は別に必要である。転送不要な経路に待ちを加えず、共通の転送の既定値を維持する。

### 同じ遷移に属する行（§3.2、§5.2）

現在と次の観測は元の行を 2 回、TempoRL の学習では窓終端も含めて 3 回繰り返す。窓終端を使わない診断は 2 回である。検査済みの行対応だけを共有し、評価値やノイズは毎回従来どおり求める。ノイズの共有は同じ評価内で行対応表が結ぶ行に限る。PER で学習バッチ自体も診断すると、直前の群の評価と行数が違えば診断用の表だけを作り直す。行番号を受ける汎用の検査は維持する。

### 経験を配る前の問い合わせ（§3.3、§5.3、§9）

複数の Agent を束ねる側は、子専用の経験の作成を省くかを配布ごとに一度、作成前に `NeedsExperience(uses_results)` で聞く。必ず更新する子には聞かなくてよい。DefaultDQN は学習停止中で、呼び手が結果を捨て、経験から更新するものもないときに限り、子専用の経験作成と更新をともに省ける。親の通知や他の子の経験を保つ。有効行のある次の更新まで、保存内容のうち学習率と weight decay の予定値だけは差が出てもよい。直近の内的報酬の β を使う評価値や診断値が毎回必要なら更新を呼ぶ。

### 観測キーの省略（§3.4、§5.3）

構築時の観測仕様を保ち、`NeedsObservation(key)` が不要と答えたキーを行動決定と更新の入力から外せる。DefaultDQN は受入れで落とすキーでも、その前の正規化や稼働中の内的報酬の処理で読めば必要と答える。必須キーの欠落は初回の行動で名前を示し、更新では既存の検出を保つ。単体の Runner、診断、可視化の入力は変えない。

## 主要な概念

- [DQN](../../concepts/framework/324_dqn.md)
- [テンソル処理](../../concepts/framework/314_tensor.md)
- [ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [Agent 共通基盤](../../concepts/framework/321_agent_core.md)
