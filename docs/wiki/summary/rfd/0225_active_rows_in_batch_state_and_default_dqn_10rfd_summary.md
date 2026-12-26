---
title: BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる
page_kind: サマリ
material: "[[docs/memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md|0225_active_rows_in_batch_state_and_default_dqn_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
updated: 2026-12-16
---
# BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0225　BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる RFD](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) blob:d316139ba99722b3a14c03abbc670c6cad4e88a9

## 要点

- 2026-12-13 に課題 2 件（edb222・0ae4e3）を題材に設計し、同じ日に実装した（[実装の記録](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_20impl.md)）。
- `BatchState` に行ごとの bool の欄 `active` を足した。行動選択の state では「その Agent が手を決める行」、経験の state では「その Agent から見た遷移がそろった行」を表す。未定義なら全行が有効で、Env と Runner は立てない。
- 無効な行は「その Agent にとって無かった step」として扱う。統計・集計・件数・lane ごとの状態は、有効な行だけで進める。
- DefaultDQN は無効な行を受け取れる。過去の行を読む Perception、スキップ、NoisyNet のエピソードごとの保持の 3 つの構成だけは、状態を変える前に止まる。
- PPO・MuZero・ImageCls・Rainbow と DQN 系の step 診断は、無効な行を受け取ると入口で止まる。
- 報酬スケーラ、内的報酬、観測の正規化、上位エピソード記憶は対応させた。AI の推奨は 4 つとも止める形だったが、開発者が、学習の部品が無効な行で値を歪めないことを選んだ。
- フラグを立てない構成の結果は変わらない。出荷の 4 環境で、変更前後の全レコード（226,564 件）が一致した。
- 束ねる Agent そのものと、2 人対戦・手番の仕組みは範囲の外で、束ねる側が守る前提だけを定めた。判断は [ADR 0109](../../../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md) に記録した。

## 内容

### 目的と問題

2 人が交代で打つゲームの Env で、席ごとに別の Agent が打つと、どちらの番かは lane ごとに違う。同じ呼び出しの中に、ある Agent が手を決める lane と決めない lane が混ざる。`BatchState` には行を区別する欄が無く、DQN の Actor は合法な行動の無い行で止まり、`Push` は全 lane の行を積み、Learner は呼び出しごとに決まった量で更新の回数を数えていた。

### フラグと検査

- `ReadActiveRows` は、bool の 1 次元で行数が done と同じかを検査し、CPU の値を返す。未定義なら空の値を返すので、Tensor の演算は増えない。
- `RequireAllRowsActive` は、呼び手の名前と最初の無効な lane を入れた文で止める。未定義か全部真なら何もしない。基盤の外で書く Actor・Learner も、無効な行を扱うか、入口でこの検査を呼ぶ。
- next_state のフラグは読まない。未定義と全部真は同じ意味として扱う。
- 共有の DQN の Actor が無効な行を受け付けるかは、組む関数の引数で決め、既定は受け付けない側である。設定キーは足さない。

### DefaultDQN の行動選択

- 無効な行だけ、合法手マスクを全部真に差し替え、合法な行動の無い行の検査から外す。全 lane を forward し、探索の乱数も今の順に引く。返る行動は呼び出し側が捨てる。
- 無効な行を指す強制行動は止める。束ねる側の振り分けの誤りだからである。
- 止まる構成は、観測の加工がさかのぼる行を 1 以上求めるもの（FrameStack 2 枚以上、直前の行動）、`skip.enabled=true`、`noisy.mode=sample` と `noisy.hold=episode` の組である。出荷の設定は観測を 4 枚重ねるので、子にする DefaultDQN は 1 枚の設定が要る。

### 経験の受け取り

- `Push` は無効な行を飛ばし、継ぎ目の検査（ADR 0044）を有効な行の並びにそのまま当てる。
- 報酬スケーラの `Scale` に、省略できる有効な行の引数を足した。lane ごとの割引和を持つ方式では、無効な lane の和に割引率も報酬も掛けない。
- 内的報酬の採点と観測の取り込みは、有効な行だけを抜き出して通し、結果を元の位置へ戻す。
- 補助学習の `intake` は、たまる量を有効な行の数に比例させる。有効な行が 1 回の件数に満たなければ持ち越し、初めてのときだけ Agent ごとに WARN を出す。`rollout` は件数で区切り、越えた行を次の 1 回分の先頭へ回す。
- Learner が呼び出しごとに足す量には「有効な行の数 ÷ lane の数」を掛ける。積んだ遷移 1 件あたりの更新の回数が、フラグの有無で変わらない。
- 全行が無効な呼び出しは正常な入力で、何も進めない。

### 束ねる側の前提

無効な行は空（観測と報酬は 0、各フラグとマスクは偽）にして、行数を lane の数のまま渡す。子の次の番か終端まで報酬を足し、そろった lane だけを有効にする。渡す step の数は束ねる側が決める。打ち切りで終わる有効な行の次の観測には、その Agent に合法な行動を 1 つ以上残す。渡した経験の Tensor は書き換えない（先読みが浅く写してあとで積む）。

### 選ばなかった形

- Agent が「受け取れる」と答える口を持ち、組むときに確かめる形（確かめる側が範囲の外にある）。
- 基底の口が検査してから実装を呼ぶ形（継ぐ 12 クラスの関数名が変わる）。
- 統計の値からだけ外し、更新の回数や区切りは全行で進める形。
- 束ねる側がマスクを全部真で渡す形と、全部偽のまま検査だけ外す形。
- Rainbow を受け取れる側に入れる形。

### 範囲の外

過去の行を読む構成・スキップ・NoisyNet の保持の対応（d3b054）、Actor の指標と step 診断から無効な行を除くこと（a79831）は課題に記録した。PPO・MuZero・ImageCls・Rainbow の対応は、子にする需要が出たときに扱う。

### 検証の残り

Agent の中の上位エピソード記憶から遷移を直接は抽出できないので、統計が一致したまま個別の遷移だけが違う場合は、Agent 単位の試験では見つけられない。開発者はこの制約を了承した。速さは測っておらず、GPU 上のフラグを読む転送の費用は概算だけがある。

## 主要な概念

- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [314 テンソル処理](../../concepts/framework/314_tensor.md)
