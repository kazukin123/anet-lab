---
title: 直近の系列の置き場を 1 つにし、直前の行動を Perception に足す
page_kind: サマリ
material: "[[docs/memo/0142_agent_prev_action_obs_10rfd.md|0142_agent_prev_action_obs_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
updated: 2026-12-12
---
# 直近の系列の置き場を 1 つにし、直前の行動を Perception に足す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0142　直近の系列の置き場を 1 つにし、直前の行動を Perception に足す](../../../memo/0142_agent_prev_action_obs_10rfd.md) blob:10b3ed4a64d9e73b619e46466993a6bd0fb7cf0d

## 要点

- 2026-12-11 の再グリルで全面に書き直し、12-12 に、別モデルの検討で開発者に聞いた 3 問の答えを反映した。実装と検証の経過は [実装計画](../../../memo/0142_agent_prev_action_obs_20impl.md#検証記録) を参照。
- 直近の系列（観測と行動）の置き場を `LaneTimeTensorStore` を広げた 1 つのクラスにし、Actor ごとの実体（LB）と ReplayBuffer の保存が、同じ口で書いて取る。
- 要る系列の範囲は、並びの部品の設定に書き、出来た Forwarder が範囲と束の spec を答える。置き場の持ち主（Actor と Learner）が、それを聞いて置き場を作る。RFD0200 の D10・D13・D14・D15 と ADR 0095 を決め直した（ADR 0107）。
- 範囲の指定は、置き場の列、束での名前、基準点からの相対位置の最初と最後、開始より前の埋め方を持つ。束のキーは束での名前で、同じ列を、違う名前で、別々の範囲で取れる。
- ReplayBuffer の、行動に付く info も、同じ置き場に、あとから足す列として載せる。ReplayBuffer の履歴の余白には、範囲の届く長さを使う。
- Forward の種類は、経験の受入れと「束から Perception」の 2 つになる。開始の印は、置き場に書くときに渡す。
- 直前の行動は、Frame に保存せず、置き場の行動の列から取る。専用の部品 `PrevAction` と汎用の部品 `Series` が、キー `prev_action` で、行動の番号のまま出す。one-hot は Network の入口が作り、未行動（−1）は全ゼロになる。
- LunarLander の既定の設定を新しい部品へ移し、env の `obs_include_action` を消す。DropMerge の env の側の入れ方は残す。
- 受入は、4 環境・同じ seed の全レコードの一致（載せ替え）、LunarLander の移す前後の一致（ReplayBuffer が一周するまで。一周したあとは、抽出できる位置が lane ごとに 1 つ減り、開発者が受け入れた）、行動選択と Sample の束の一致、実時間の比べである。実験での効果は測らない。
- 2026-12-12 に、残る未決 2 件を決めた。LunarLander で RND を使う Run プロファイルは書き換えない（RND は Env の観測を読むので、`prev_action` が届かず、RND の入力は観測だけの 8 次元になる。D47）。実時間の受入は、128 lane の Atari で、変更の前の exe と、変更のあとの exe（既定の構成と、直前の行動の部品を足した構成）を交互に 3 巡以上流し、中央が 97% 以上であることを見る（D48）。
- 残る未決は、置き場で足す処理の実時間で、測らずに進めて、受入で測る。範囲の外にした、クラス構成の指針を置く先は、課題 [issue-20261212-371793](../../../management/issues/issue-20261212-371793.md) に記録した。キーを連結する汎用の部品は、作らない。

## 内容

### 問題

直前の行動を観測に足す共通の仕組みが無く、env ごとに書いている（LunarLander、DropMerge）。画像だけの観測には入れられない。
直近の系列を、行動選択では `FrameStack` の部品の中、Sample では ReplayBuffer の保存と、別の場所・別の形で持つ。
DQN の Perception の組み立ての決まり（作る・補う・照合する）が、Agent・Actor・Learner に分かれている。

### ゴールと非ゴール

G1 置き場を 1 つのクラスにする。G2 フレーム積層と ReplayBuffer の保存を載せ替える（挙動は変えない）。G3 DefaultDQN で、Env を問わず、直前の行動を設定で Network の入力に足せる。G4 題材の課題 4 件が片付く。
非ゴールは、実験での効果の確かめ、連続行動、Rainbow・MuZero・PPO・ImageCls への展開、LSTM そのもの。
守る線: LSTM に対応するとき、置き場のクラスと取り方を作り直さない。PPO の rollout と RND の補助学習は、今の使い方のまま動く。

### 確定事項

置き場と取り方（D1〜D12）: 口は LB と ReplayBuffer で共有し、基準点を決めるのは持ち主である。範囲は、基準点からの相対位置の最初と最後と、開始より前の埋め方（開始の行を繰り返す、決まった値）で書く。行動は、その step の位置に置く。LB の持ち主は Actor で、書くのは観測と行動まで。`Sample` は 1 回の呼び出しのまま、3 つの基準点で同じ範囲の束を返す。
置き場の足し（D44〜D46）: ReplayBuffer の履歴の余白と LB の持てる時間の数は、範囲の届く長さから決める。どの列が観測の Frame のキーかは、持ち主が持つ。info は、あとから足す列（`AddKey`。すでにある行は全 lane でゼロ、行を書くときに省ける）として載り、位置で読む口で、列を選んで読む。
Forwarder の口（D13〜D23）: 範囲を答える口は `SpecForwarder` に足す。どの依頼の Forwarder も、1 行ぶんの spec から作る。範囲を答える部品（`FrameStack`・`PrevAction`・`Series`）は、束の道では通すだけで、並びの中の位置は効かなくなる。`frame_stack.*` は、部品の設定へ移す。経験の受入れの依頼では、どの部品も範囲を答えない。
直前の行動の部品（D24〜D35）: 並びに書いた Run だけ有効で、`bind` に書かないと使われない。離散行動だけ。`bind = vector, prev_action` を最後の軸で連結できるのは、持つ行動の数が、重ねる枚数と同じか、1 のときである。Sample の次の観測の `prev_action` は、基準点の行で決まる。エピソードの途中の行と終端の行では、1 つ前までの行動で、真の終端のあとの開始の行では −1 になる（真の終端で終わる経験の next_obs は、今の重ねた観測と同じく、学習の契約が保証しない値である）。
LunarLander（D36〜D40・D47）と、組み立ての決まり（D41〜D43）: LunarLander の移す前後の一致は、ReplayBuffer が一周するまでである。照合は、置き場のヘッダの関数 1 つにまとめる。

### 退けた案と、変えるときの条件

退けた形: Frame のキーとして保存する（2026-10-03 の版）、直前の行動だけ保存せずに届ける、範囲を Agent 全体の設定から Agent が作る、部品が one-hot を作る、Sample と Forward を包む口を今から足す、Learner が抽選と取り出しを分けて呼ぶ、範囲を置き場の列ごとに 1 つに限る、行動に付く info を ReplayBuffer の中に残す、行動を観測と同じ行に置く。
足す条件: 包む口は、共有の Replay の 2 つ目の使い手が出たとき。読む側の基底は、置き場の実装が 2 つ目になったとき。LB の報酬は、RFD0173 が使うとき。別の名前で取った列に、もとの列の正規化の統計を当てる仕組みは、統計つきの正規化の構成で、浮動小数の観測を別の名前で取る使い手が出たとき。

### 実装契約と受入

実装は 2 つのステージに分ける（載せ替えが先、直前の行動があと）。新しい機能グループは立てず、`stacker` は消す。設計文書 155 を新設する。
エラーにするもの 17 件（置き場に無い列、基準点より先の範囲、行動の列の基準点、同じ束での名前を違う中身で求めること、束の spec の食い違い、info のキーと置き場の列の名前の重なり、重ねるキーの指定の不正、列の dtype で表せない埋める値など）を決めている。置き場は、開始の印の付き方を調べず、開始の印に当たる前に、たまっていない位置に届く取り出しを ERROR にする。開始の印を位置で読む口を持ち、エピソードの書き出しが使う。割引収益の計算は、ReplayBuffer の保存の、物理スロットで読む口を通して使う。
同じ箇所を触る RFD0171・0173・0212・0191・0209・0217 との順序を書いている。

### グリルの材料

2026-11-24・12-04・12-06 の材料と、再グリル（2026-12-06〜12-12）の問いごとの答え、公開ヘッダの草案、別モデルの検討の記録（論点 20 件と扱い）が残っている。決定ではない。

## 主要な概念

- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
