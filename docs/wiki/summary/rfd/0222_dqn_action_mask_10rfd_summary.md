---
title: DQN の行動選択と学習で、観測の action_mask が許さない行動を使わない
page_kind: サマリ
material: "[[docs/memo/0222_dqn_action_mask_10rfd.md|0222_dqn_action_mask_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
updated: 2026-12-13
---
# DQN の行動選択と学習で、観測の action_mask が許さない行動を使わない

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0222　DQN の行動選択と学習で、観測の action_mask が許さない行動を使わない RFD](../../../memo/0222_dqn_action_mask_10rfd.md) blob:c3ab727b9d66fb0e44039259703670be621f5312

## 要点

- 2026-12-12 に課題を題材にグリルを行い、起こした。2026-12-13 に実装済み。
- DefaultDQN と Rainbow が、mask を使う構成（Agent が使う入力に `action_mask` が残る構成。`DropKeys` で外した構成は含まない）で、行動選択（Greedy・ε・UQE・Thompson・skip の継続・強制行動）で合法でない行動を出さない。
- 学習の目標・損失・PER の初期優先度・診断の指標で行動ごとの値を畳むとき、次の局面でも今の局面でも、合法でない行動の値を使わない。Munchausen の方策は合法な行動だけで正規化する。
- mask は、方策と畳む関数が Perception から読み、重なっていれば最新の行だけを使う。切る設定キーは置かず、`DropKeys` で外す。
- 合法な行動が無い行は、Actor では止め、学習の側では値を 0 にする（ADR 0108）。
- 合法でない強制行動は、範囲外と同じく 2 段で扱う。画面が先に調べて status bar に出し、評価の Runner が Reset のあと Actor・Env の前に止める。
- 別モデル（Fable）の検討を受けて、読む口を Env の形 [B, A] だけにし、評価の Runner に Reset を済ませる口を足し、打ち切りの観測の mask も経験を受け取るときに調べるようにした。
- レビューを受けて、Perception の mask の出どころを組むときに確かめ、読む口が浮動小数の mask と範囲外の lane・action で止め、同点でも合法な行動を選ぶ形を足した。
- Env の観測にも Perception にも mask が無い構成では、学習の系列を変えない（Perception にだけある構成は組むときに止める）。

## 内容

### 目的と問題

`action_mask` は合法手を表す標準の観測キーだが、DQN 系の Agent は読まない。行動選択と ε で合法でない行動を選び、学習の目標と Munchausen の項に、学習されない行動の値が入る。観測に出しても黙って効かない。

### 現状

`src` で `action_mask` を読む処理は、外すだけの 2 行とテストだけで、これを出す Env も無い。出荷の構成（FrameStack 4 枚）では、mask は [B, 4, A] で方策に届く。Rainbow は [B, A]。方策の口は Perception の束を受け取るが、値だけを受け取る関数（Munchausen の項、価値の分解の外的の選択）には観測が届かない。目標の終端の遮断は掛け算で、−∞ を残すと NaN になる。強制行動は、画面が範囲を先に調べ、評価の Runner が Reset・Actor・Env の前に止める 2 段で扱う。Actor は Env の名前を受け取らない。外の事例（Tianshou・TorchRL・SB3-contrib・OpenSpiel・Pgx・PettingZoo）で、合法な行動が無い行を行動選択で調べるものは、読んだ範囲では見つからなかった。

### 決定

- 読む場所: Perception の最新の行。Forwarder と `SelectAction` の引数は変えない。
- 合法な行動が無い行: Actor で止める（文は `No legal action in action_mask.` に lane を添える）。学習の側では値を 0 にし、検査しない。
- 強制行動: 画面が `EvalRunner::IsActionLegal` で先に聞き、合法でなければ `Action <n> is not legal now.` を出して step しない。評価の Runner は `ForcedActions::ValidateLegal` で止める。mask が無ければ調べない。
- 公開の口: `rl.hpp` に `ReadActionMask`（Env が出す [B, A] だけを読む）、`ForcedActions` に `ValidateLegal`、`trainer.hpp` の `EvalRunner` に `IsActionLegal` と `EnsureEnvReset`。重なった Perception の最新の行は DQN の側が `has_stack_axis` を見て取り出す。
- Agent の中で合法な行動の印として読むのは、Perception から読んだ mask と、それを載せた行動の aux の `action_mask` だけである。`DropKeys` で外せば印としてはどこでも使わないが、評価の Runner の強制行動の検査は Env の観測で行い、切れない。RND の Network は Perception の前の観測で組むので、`DropKeys` は RND の入力に効かない。
- mask を使う構成では、Agent を組むときに、Perception の `action_mask` の最後の行が Env の今の局面の mask であることを確かめ、過去の行だけの束や別の列から作った `action_mask` は止める。
- 打ち切り（done でない truncated）の観測は Actor に届かないので、経験を受け取るときに mask が全部偽なら止める。Actor と経験受入れの検査は CPU の観測で行い、同期を増やさない。
- どの Run のどの Env の誤りかは、Runner が、行動選択と経験の受け渡しの例外に Runner の名前・Env の名前・`actor_key` を添えて示す。Actor の作成の失敗で今している形と同じで、mask に限らず全 Agent の行動選択の誤りに効く。
- 選ぶ score は合法でない行動を dtype の最小値で埋めて argmax する。合法な行動の score が最小値と同点でも、合法な行動を選ぶ。値は選んだ行動の実の値で作り、埋めた値を目標・損失・優先度・指標に入れない。
- ε は合法な行動の中から一様。skip の継続中に合法でなくなった行動は新しい判断にする（長さの選択には mask をかけない）。
- mask の dtype は bool か整数（0 でない値を合法）、Env の spec の形は [A]。外れれば Agent を組むときに止める。読む口も、浮動小数や形の違いで止める。
- 指標は合法な行動だけで取り、要る数の合法な行動が無い行は集計から外す。行が無ければ NaN。
- Network の「bind されない入力」の WARN を `action_mask` に出さない（Network を組む DQN と RND の側で行い、nn の層は変えない）。

### 選ばなかった形

次元の数で重なりを見分ける読む口、`IsActionLegal` が Reset する形、打ち切りの観測を調べない形、FrameStack に mask を重ねさせない形、別の引数で渡す形、合法な行動が無い行で mask を外す形（Pgx）、行動選択では調べない形（Tianshou master）、学習の側でも止める形、強制行動を評価の Runner でだけ止める形、−∞ で埋める形、今の mask を丸ごと返す口、新しいヘッダ、Perception の mask の出どころを調べない形、浮動小数の mask を読み替える形。

### 成功の測り方と受入

テストの中の mask を出す Env と値を固定した方策で、合法でない行動が選ばれないこと、合法でない行動の値を変えても目標・損失・Q ヒント・指標の値が変わらないこと、強制行動が止まること（PPO の評価も含む）を確かめる。mask の無い出荷の 4 環境で、変更の前後の全レコードの一致を確かめる。画面の操作そのものは人が確かめる項で、mask を出す Env が無いあいだは未実施として持ち越す。学習が速くなるかは、mask を出す Env が無いので測らない。

### 未決

未決は無い。範囲外の候補の PPO 系の分布の mask（X1）は [issue-20261212-e86edb](../../../management/issues/issue-20261212-e86edb.md)、Q の表示の印（X2）は [issue-20261212-6f14c1](../../../management/issues/issue-20261212-6f14c1.md) に記録した。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
