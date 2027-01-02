# DQN の行動選択と学習で、観測の action_mask が許さない行動を使わない RFD

> 2026-12-12 起票。題材の課題を渡されてグリルを行い、起こした。D1〜D4 は 1 問ずつ聞いた決定、D5〜D11 は規約と決定から導いて一覧で示した決定、D12〜D18 は細部の一覧（推奨の既定で埋める、と開発者が答えた）、D19〜D21 は別モデル（Fable）の検討の論点を 1 問ずつ聞いた決定、D22〜D26 はその検討の論点を規約と決定から導いた決定、D27 は自己点検のあとに残った未決を 1 問で聞いた決定、D28〜D30 はレビューの指摘を規約と決定から導いた決定である。コードの行番号は、2026-12-12 の作業ツリー（RFD0142 の実装を含む）で確かめた。あわせて ADR 0108 を起こし、ADR 0035 の先頭に注記を足した。
> 起点: 2026-12-12 に開発者が、DQN が観測の `action_mask` を使っていないことを課題に起こすよう指示し、同じ日に、その課題を題材に RFD を起こすよう指示した（§13）。
> 課題: [issue-20261212-eb08e5](../management/issues/issue-20261212-eb08e5.md)
> 関連: [設計 120 環境](../design/120_environments.jp.md)、[設計 200 DQN 系 Agent](../design/200_dqn_agents.jp.md)、[設計 135 Forwarder と Perception](../design/135_forwarder_and_perception.jp.md)、[設計 110 Agent と学習](../design/110_agents_and_learning.jp.md)、[設計 160 アプリケーションと道具](../design/160_applications_and_tools.jp.md)、[ADR 0035](../adr/0035-munchausen-target-learner-local-real-space.md)、[ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)、[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)、[ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md)、[作業ノート: 合法でない行動を外す事例](../../reports/notes/invalid_action_masking.md)。

## 1. 目的と問題

`action_mask` は標準の観測キーで、合法手を表すメタデータである（[設計 120](../design/120_environments.jp.md#L34) の 34 行）。DQN 系の Agent（DefaultDQN と Rainbow）は、この鍵を読まない。行動の多くが局面ごとに合法でない Env を DQN で学ぶと、次のことが起きる。

- Q の大きい行動を選ぶときと、ε でランダムに選ぶときに、合法でない行動を選ぶ。Env がそれをどう扱うか（無視・罰・打ち切り）しだいで、探索の多くが無駄になる。
- 学習の目標で次の局面の値を作るとき、合法でない行動の値が入る。学習されない行動の値が目標に入るので、価値を過大に見積もりうる。Munchausen を使う構成では、方策の softmax と log 方策の項にも入る。
- 観測に `action_mask` を出しても黙って効かないので、Env を作る側が気づきにくい。

この RFD は、DQN 系の Agent が `action_mask` を守る仕組みと、合法でない強制行動の扱いを決める。

## 2. 現状

### 2.1 action_mask の今の扱い

- 鍵は `ObsKeys::kActionMask`（`"action_mask"`、[rl.hpp](../../src/core/base/include/anet/rl.hpp#L205) の 205 行）である。用語集は「合法手マスク。学習入力には含めない」と書く（[CONTEXT.md](../../CONTEXT.md#L668) の 668 行）。
- `src` を `action_mask` と `kActionMask` で引くと（2026-12-12、出力を切らずに）、当たりは 5 行である。`rl.hpp` の 205 行、`ToUnifiedObservation` の 2 行（[rl.cpp](../../src/core/base/src/rl.cpp#L443) の 443・459 行。どちらも外すだけ）、Replay のテストの 2 行（`replay_buffer_test.cpp` の 161・3060 行）。DQN・PPO・MuZero に読む処理は無い。`src/env` での当たりは 0 件で、この鍵を出す Env は無い。
- dtype・形・値の意味の決まりは、文書にもコードにも無い。Replay のテストは、float32 の [2] で作る（`replay_buffer_test.cpp` の 293〜298 行）。
- Replay は観測を TensorDict のまま持ち、Sample の今の観測と次の観測にも `action_mask` が入る（`replay_buffer_test.cpp` の 3060 行と 5358〜5376 行）。
- `TensorSpec` の `scale` の既定は `Scaled` である（[common.hpp](../../src/core/base/include/anet/common.hpp#L129) の 129 行）。`Unscaled` は整数 dtype と離散のキーには指定できず、Forwarder の `Normalize` が加工するのは `Unscaled` の浮動小数の値だけである（[設計 135](../design/135_forwarder_and_perception.jp.md#L44) の 44・86 行）。

### 2.2 方策に届く観測

- DefaultDQN の Actor は、要る系列の範囲を Perception の Forwarder に聞き（[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp#L1559) の 1559〜1561 行）、系列の置き場から取った束を Forwarder で加工して、方策へ渡す。
- 出荷の構成は `stack > norm`・FrameStack 4 枚で、FrameStack の `keys.mode` は `all` である（[agent.txt](../../apps/runner/config/agent.txt#L184) の 184〜186・204 行。既定も `all`、[forwarder.cpp](../../src/core/base/src/forwarder.cpp#L597) の 597 行）。このため `action_mask` は [B, 4, A] で届く。並びは古い順で、今の局面は最後の行（4 枚なら 3 番）である。エピソードの開始より前の行は、開始の行で埋まる。
- 重ねる範囲は、部品の並びの位置によらず、1 枚分の spec から決まる（[forwarder.cpp](../../src/core/base/src/forwarder.cpp#L486) の 486 行、ADR 0107）。
- Rainbow は Actor に Perception を渡さず、観測は [B, A] のまま届く（[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp#L123) の 123〜124 行）。
- `DropKeys` 部品は、経験受入れ以外の用途の Perception から、指定したキーを除く（[設計 135](../design/135_forwarder_and_perception.jp.md#L87) の 87 行）。指定したキーが入力の spec に無ければ止まり、統計の更新を伴う取り込み（`FrameWithStatsUpdate`）の用途では除かない（[forwarder.cpp](../../src/core/base/src/forwarder.cpp#L1122) の 1122〜1130 行）。
- 重ねたキーの spec は、形の先頭に stack 軸を持つことを `has_stack_axis` で示す（[common.hpp](../../src/core/base/include/anet/common.hpp#L131) の 131〜132 行）。
- 束ねる部品は、元の列・出す名前・始まり・終わりの範囲で行を集める。`FrameStack` は、終わりを今の行にした範囲を作る（[forwarder.cpp](../../src/core/base/src/forwarder.cpp#L617) の 617〜648 行）。`Series` は、観測の列を過去の行だけで終わる範囲（終わりが負）でも束ねられる（同 736〜760 行）。出す名前を元の列と同じにすれば元の鍵を置き換え、観測にすでにある鍵の名前を別の列の出力に付けることはできない（[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L326) の 326〜345 行）。Forwarder は、束ねる範囲を `GetRequiredSeries` で答える（[forwarder.hpp](../../src/core/base/include/anet/forwarder.hpp#L58) の 58 行）。
- RND の Network は、Perception の前の Env の観測の spec で組み（`default_dqn_agent.cpp` の 218〜220 行、[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp#L733) の 733〜751 行）、採点と補助学習も Perception を通す前の観測を使う（`default_dqn_agent.cpp` の 1107〜1124 行）。
- 可視化・Actor・Network は、同じ Perception の spec を使う（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L556) の 556・578・917 行）。方策だけが読むものを別に運ぶ通り道は無い。
- Network の Body は bind に書いたキーだけを読む。bind されない入力キーには、構築時に WARN を 1 度出す（[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp#L1824) の 1824〜1838 行）。nn の層は rl のヘッダを読まない（`nn_impl.cpp` の include は 3〜26 行で、`anet/rl.hpp` は無い）。DQN の側には、Network の設定の bind を見て検査する前例がある（skip の Network が `action` を bind するか、[dqn_network_model.cpp](../../src/algo/dqn/src/dqn_network_model.cpp#L111) の 111〜118 行）。

### 2.3 行動を選ぶ箇所

| 箇所 | 位置 | 今の選び方 |
|---|---|---|
| Greedy・ε-greedy の Greedy | `dqn_actor.cpp` の 1108・1501 行 | Q の argmax |
| ε のランダム（全体の ε と lane ごとの ε） | `dqn_actor.cpp` の 974・997 行 | 全行動から一様 |
| UQE・Thompson、分位の平均の score | `dqn_actor.cpp` の 1372・1525 行 | score の argmax |
| skip の継続 | `dqn_actor.cpp` の 1823〜1827 行 | 継続中の lane は、前に選んだ行動で上書きする |
| 強制行動 | `dqn_actor.cpp` の 1854〜1859 行 | 方策の抽選のあとに反映し、長さ 1 の新しい判断として扱う |

skip の長さ j は、skip の方策が、長さごとの値から選ぶ（`dqn_actor.cpp` の 1849〜1853 行）。長さは Env の行動ではない。長さの選択と、価値の分解の外的の行動の選択（`dqn_learner.cpp` の 2975 行）は、同じ `SelectFromValues` を通る。

### 2.4 行動ごとの値を畳む箇所

`src/algo/dqn/src` のテストでないファイルを、`argmax(`・`.max(1`・`.max(-1`・`logsumexp`・`softmax`・`randint(`・`topk` で引いた（2026-12-12、出力を切らずに）。行動の軸を畳む箇所は次のとおりである。分位の軸を畳む箇所（分位を並べる `sort`、選んだ行動の分位の幅を取る `dqn_actor.cpp` の 275 行）は除く。

| 区分 | 箇所 | 位置 |
|---|---|---|
| 次の局面 | 目標の行動の選択（Double DQN なら online、そうでなければ target の方策で `SelectAction` を呼ぶ） | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2395) の 2395〜2405 行。呼び出しは 2816・2869・2969 行 |
| 次の局面 | 価値の分解の外的の行動の選択（値だけを受け取る `SelectFromValues`） | `dqn_learner.cpp` の 2975 行 |
| 次の局面 | Munchausen の soft 価値（次の局面の方策） | [dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L153) の 153〜193 行。呼び出しは `dqn_learner.cpp` の 2526・2862・2950・2954 行 |
| 今の局面 | Munchausen の log 方策の項 | `dqn_math.cpp` の 145〜151・170〜172 行 |
| 今の局面 | SAIL の V（全行の SAIL の基準、上位エピソードの SAIL） | `dqn_learner.cpp` の 2265〜2266・2296〜2297 行（全行の SAIL）、`dqn_math.cpp` の 69 行（上位エピソード記憶の SAIL） |
| 今の局面 | 上位エピソードの margin 損失 | `dqn_math.cpp` の 49〜58 行。選んだ行動のほかに行動が無ければ差は +∞ で、損失は 0 |
| 今の局面 | Actor の Q ヒント（PER の初期優先度の状態の値、Munchausen の soft 価値、価値の分解） | `dqn_actor.cpp` の 139〜195 行。強制のあとに作り直す箇所は [dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp#L143) の 143・146 行 |
| 診断（Actor） | `max_q`、行動選択の指標（外的・内的の gap、argmax の不一致、regret）、UQE の勝率、エピソード開始の行動の margin、UQE の margin 比、full Q の行動ごとの margin（`action_full_q_margin.[i]`）、低い側の risk との不一致 | `dqn_actor.cpp` の 305・439〜447・471・714・1010・1279・1294・1297 行 |
| 診断（Learner） | `max_q`・`q_gap`・`q_gap_rel`、policy churn、Noisy probe、soft gap | `dqn_learner.cpp` の 835〜848・2543〜2563・3203〜3212 行、`dqn_math.cpp` の 115・128・188 行 |

- 方策の口 `SelectAction` は Perception の束（TensorDict）を受け取る（[dqn_actor.hpp](../../src/algo/dqn/src/dqn_actor.hpp#L148) の 148 行）。`SelectFromValues`（同 158 行）と `MakeMunchausenTargetTerms`（[dqn_math.hpp](../../src/algo/dqn/src/dqn_math.hpp#L211) の 211 行）は Tensor だけを受け取り、観測が届かない。
- 目標の終端の遮断は、`(1 − 終端の印) × 次の局面の値` の掛け算である（`dqn_learner.cpp` の 2218・2233 行）。次の局面の値に −∞ が残ると、0 × −∞ で NaN になる。
- 強制のあとに Q ヒントを作り直す箇所は、経験の行動と、行動の aux の `q_values` だけを受け取り、Perception を持たない（[dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp#L131) の 131〜146 行）。
- `CategoricalDistribution` のエントロピーは `xlogy` を使い、確率 0 の項を 0 にして、合法手のマスクで −∞ の logits があっても NaN にしない（[distribution.cpp](../../src/core/base/src/distribution.cpp#L47) の 47〜51 行）。

### 2.5 終端の観測

Env は、終端の lane を、その Step の中で自動で Reset する。`next_state` は Reset 前の観測、`continue_state` は次の行動に使う観測で、継続の lane では同じ観測、終端の lane では Reset 後の観測である（[設計 120](../design/120_environments.jp.md#L41) の 41〜42 行）。Actor は終端の観測で行動を選ばず、終端の観測は学習の側の次の局面にだけ現れる。

打ち切り（truncated で、done でない）で終わった遷移は、終端の印が 0 のまま、打ち切った観測から値を続けて推定する（[replay_experience.cpp](../../src/core/base/src/replay_experience.cpp#L101) の 101〜109 行）。done の遷移の次の観測は、学習の契約の保証の外である（[設計 150](../design/150_replay_buffer.jp.md#L68) の 68 行）。内的の値を `learner.intrinsic.terminal_mode = non_episodic` で続ける構成では、done だけの遷移でも内的の値は終端後の最初の観測から続ける（[設計 214](../design/214_value_decomposition.jp.md#L61) の 61 行、`dqn_learner.cpp` の 2988〜2990 行）。打ち切った観測も、Env が同じ Step の中で Reset するので、Actor は受け取らない（[設計 120](../design/120_environments.jp.md#L41) の 41〜43 行。次の行動用の状態は、done か truncated の lane で Reset 後の観測になる）。

### 2.6 強制行動

- 強制行動を作るのは Runner の画面の 2 か所で、どちらも評価の Runner の lane 0 を指す。EvalPanel のキー操作（[EvalPanel.cpp](../../src/apps/runner/src/EvalPanel.cpp#L284) の 284〜296 行）と、QValuePanel の行のクリック（[QValuePanel.cpp](../../src/apps/runner/src/QValuePanel.cpp#L978) の 978〜990 行。画面の受け手があれば渡し、無ければ評価の Runner を直接進める）である。
- 範囲外の強制は 2 段で扱う。画面が先に、保持した ActionSpec で調べ、status bar に `Action %lld is unavailable; valid range: 0-%d.` を出して step しない（`EvalPanel.cpp` の 286〜291 行。Live への復帰とモデルの同期もしない）。評価の Runner は、Reset・Actor・Env より前に `ForcedActions::Validate` で止める（[trainer.cpp](../../src/core/base/src/trainer.cpp#L258) の 258〜259 行）。文は `Invalid forced action. lane=… action=… expected action=[0, …] action_count=….` である（[rl.cpp](../../src/core/base/src/rl.cpp#L52) の 52〜54 行）。
- `ForcedActions` の宣言は [rl.hpp](../../src/core/base/include/anet/rl.hpp#L375) の 375〜398 行にある。強制行動は `MakeAction` の入力で、Actor が方策の選択のあとに反映し、Actor の出力を実行する（ADR 0083）。
- 評価の Runner は観測を CPU で持つ（`trainer.cpp` の 283〜290 行）。公開ヘッダには、今の観測を外へ答える口が無い（[trainer.hpp](../../src/core/base/include/anet/trainer.hpp#L123) の 123〜162 行）。
- 評価の Runner は、Env の Reset を最初の `Advance` の中で行う（`trainer.cpp` の 261〜267 行）。画面の操作の中で出た例外は捕まえられず（`EvalPanel.cpp` の 284〜298 行）、Runner の実行体は致命的なエラーとして終わる（[RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp#L938) の 938〜943 行）。
- Runner の画面のテストには、キーのイベントで強制行動を送り、status bar の 0 番の欄と評価の Runner の `exp_step` を確かめる足場がある（`EvalTracePanel_test.cpp` の 1404 行の `[rfd0105_ui_keys]`、1490〜1523 行）。

### 2.7 Actor が知っている名前

Actor が受け取る `ActorRequest` は、`batch_env_spec`・`env_spec`・`device`・`seed`・`actor_key` を持ち、Env の名前を持たない（[rl.hpp](../../src/core/base/include/anet/rl.hpp#L785) の 785〜791 行）。評価の Runner は、`MakeAction` の例外に Env の名前を足さない（`trainer.cpp` の 274〜275 行）。一方、Runner は Actor の作成の例外を、Runner の名前と `actor_key` を添えて投げ直し（同 34〜40 行）、Env の名前を `env_->GetName()` で持つ（同 75 行）。

### 2.8 外の事例

[作業ノート](../../reports/notes/invalid_action_masking.md)の要点である（原典は作業ノートに並べた）。

| 事例 | 行動選択 | 目標 | 合法な行動が無い行 | mask の型 |
|---|---|---|---|---|
| Tianshou（§1） | 合法でない Q を最小値に置き換えて argmax。ε は合法な中から一様 | 次の局面の mask で選ぶ | master は目標でだけ値を 0。行動選択には検査が無い | 0 でない値を合法とする（型の記載なし） |
| TorchRL（§2） | `torch.where(mask, 値, finfo.min)` で埋めて選ぶ。ε も mask の鍵を読む | 記載なし | 読んだ範囲には検査が無い（行動を選ぶ関数の本文は読めていない）。鍵が無ければ KeyError | 記載なし |
| SB3-contrib（§3） | MaskablePPO は −1e8 で埋める。マスク付きの DQN は無い | — | 検査が無い | 記載なし |
| OpenSpiel（§4） | 最小値で埋めてから選ぶ | 最小値で埋めてから max を取り、終端は「終端でない」の印を掛ける | 検査が無い。終端では行動を選ばない | — |
| Pgx（§5） | — | — | Env が、終端（terminated）の局面の mask を全部合法にする。理由は確率の正規化で 0 で割るのを避けるため | 全部を True にする（真偽の値） |
| PettingZoo（§6） | — | — | 手番でない agent の mask は全部 0 | int8 の 0/1 |

## 3. ゴールと非ゴール

ゴール:

1. DefaultDQN と Rainbow が、mask を使う構成（Agent が使う入力に `action_mask` が残る構成。D24。`DropKeys` で外した構成は含まない）で、Actor が出す行動（Greedy、ε のランダム、UQE、Thompson、skip の継続、強制行動）に、合法でない行動が入らない。
2. mask を使う構成で、学習の目標・損失・PER の初期優先度・診断の指標で行動ごとの値を畳むとき（次の局面でも今の局面でも）、合法でない行動の値を使わない。
3. Env の観測にも Perception にも `action_mask` が無い構成では、学習の系列を変えない（Perception にだけ `action_mask` がある構成は、組むときに止める。D28）。
4. 題材の課題（§10 の対応表）が片付く。

範囲（グリルで合意した。各行のゴールへの寄与と決定）:

| 記号 | 中身 | 扱い |
|---|---|---|
| S1 | 行動選択（Greedy・ε・UQE・Thompson。Rainbow を含む） | ゴール 1。D1・D6〜D8・D10・D19・D22・D26・D30 |
| S2 | 次の局面の行動を畳む箇所（hard・Double DQN・QR・IQN・Munchausen の soft 価値・価値の分解・TempoRL の窓の終わり） | ゴール 2。D1・D2・D6・D7・D9・D25 |
| S3 | 今の局面の行動を畳む箇所（Munchausen の log 方策、SAIL の V、margin 損失、Actor の Q ヒント） | ゴール 2。D6・D9・D22・D25 |
| S4 | 診断の指標 | ゴール 2。D16 |
| S5 | 合法でない強制行動 | ゴール 1。D3・D4・D18・D20・D23 |
| S6 | skip の継続中に合法でなくなった行動 | ゴール 1。D11 |
| S7 | 合法な行動が 1 つも無い局面 | ゴール 1・2。D2・D17・D21・D27 |
| S8 | `action_mask` の dtype・形と構築時の検査 | ゴール 1・2（誤った mask を走らせる前に止める）。D12・D13・D24・D28・D29 |
| S9 | Network の「bind されない入力」の WARN | ゴール 1・2 に付随する（mask を出す Env の通常の構成で、不要な WARN を出さない）。D14 |
| S10 | Q の表示で合法でない行動に印を付ける | 範囲外（非ゴール） |
| S11 | マスクを切る設定キー | 置かない（D1・D22〜D24） |

非ゴール:

- PPO 系のマスク。消える案は「PPO の行動の分布に mask をかける」である。方策の分布の部品の関心で、[RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md) が分布の部品にあとで入る見込みとして合法手のマスクを挙げている（P36）。別の関心なので先送りし、課題に記録した（[issue-20261212-e86edb](../management/issues/issue-20261212-e86edb.md)）。作る条件は、PPO で action_mask を出す Env を学ぶ需要が出たときである。本当の制約ではない。なお、強制行動の検査（D3）は Agent によらず評価の Runner で行うので、PPO の評価にも効く。
- MuZero のマスク。消える案は「MuZero の探索で合法でない行動を外す」である。MuZero は試作の Agent で、探索の作りが別である。別の関心で、本当の制約ではない。作る条件は、MuZero を共有の部品に載せてちゃんと作るときに、mask を出す Env を学ぶ需要があることである。
- `action_mask` を Network の入力の特徴にすること。消える案は「既定で bind する」である。bind に書けば今も入るので（P4）、変えない。本当の制約ではない。
- anet-lab に `action_mask` を出す Env を足すこと。消える案は「mask を出す Env を足し、Run で確かめる」である。確かめはテストの中の Env で行う（§10）。Env の関心で、本当の制約ではない。
- Q の表示（QValuePanel・Evaluation Trace）で合法でない行動に印を付けること（S10）。消える案は「表示に印を付け、そのために今の mask を答える口を足す」である。別の関心（表示）で、課題に記録した（[issue-20261212-6f14c1](../management/issues/issue-20261212-6f14c1.md)）。作る条件は、mask を出す Env を画面で読む需要が出たときである。本当の制約ではない。
- マスクを使うかを切る設定キー（S11）。消える案は「Agent の設定に、マスクを使うかのモードを置く」である。切りたい構成は `DropKeys` で Perception から外せる（D1）。Agent の中の読み手は、どれも Agent が Perception から読んだ mask を使うので、外せば、合法な行動の印としては Agent の中のどこでも使わない（D22。Network の入力に bind する使い方は別で、Env の観測から組む RND の入力には `DropKeys` が効かない）。本当の制約ではない。

## 4. 前提

確かめの列は、グリル（2026-12-12）の結果である。P1〜P15 は goal anchor で共通の前提として示し、説明が要る番号は挙がらなかった。P16〜P27 は 1 つの問いに添えた前提、P28〜P37 は起草で足した前提、P38〜P44 は別モデル（Fable）の検討で足した前提、P45 は U1（D27）の問いに添えた前提、P46〜P49 はレビューの指摘で足した前提である。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実（文書・コード） | `action_mask` は標準の観測キーで、合法手を表すメタデータとして、通常の Network 入力と分けて扱う。dtype・形・値の決まりは無い | [設計 120](../design/120_environments.jp.md#L34) の 34 行、[rl.hpp](../../src/core/base/include/anet/rl.hpp#L205) の 205 行、§2.1 | 済み |
| P2 | 事実（検索） | DQN・PPO・MuZero に `action_mask` を読む処理は無く、これを出す Env も無い | §2.1 | 済み |
| P3 | 既存部品の働き | Actor は束を Forwarder で加工した観測を方策に渡す。出荷の構成（FrameStack 4 枚、`keys.mode = all`）では mask が [B, 4, A] で届く。Rainbow は [B, A] | §2.2 | 済み |
| P4 | 既存部品の働き | Network の Body は bind に書いたキーだけを読み、bind されない入力キーには WARN を 1 度出すだけで通る | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp#L1824) の 1824〜1838 行 | 済み |
| P5 | 既存部品の働き | Replay は全キーを保存し、Sample の今の観測と次の観測にも mask が入る | §2.1 | 済み |
| P6 | 事実（コード） | 行動を選ぶ箇所は、Greedy・ε-greedy の argmax、全行動から一様の ε、UQE・Thompson の argmax、skip の継続、範囲だけを調べる強制行動である | §2.3 | 済み |
| P7 | 事実（コード） | 目標の次の行動は、行動選択と同じ方策の `SelectAction` を次の局面の観測で呼んで選ぶ。値だけを受け取る関数（Munchausen の項、価値の分解の外的の選択）には観測が届かない | §2.4 | 済み |
| P8 | 事実（コード） | 今の局面の行動を畳む箇所もある（Munchausen の log 方策、SAIL の V、margin 損失、Actor の Q ヒント） | §2.4 | 済み |
| P9 | 事実（コード） | 終端の遮断は掛け算で、−∞ を残すと NaN になる | §2.4 | 済み |
| P10 | 過去の判断 | Munchausen の soft 価値に合法でない行動が入りうることを、既知の未対応事項とした | [ADR 0035](../adr/0035-munchausen-target-learner-local-real-space.md) の Consequences | 済み |
| P11 | 過去の判断 | 強制行動は `MakeAction` の入力で、Actor が方策の選択のあとに反映し、Actor の出力を実行する | [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) | 済み |
| P12 | 事例 | Tianshou は Greedy で合法でない Q を最小値に置き換え、ε は合法な中から一様に引き、目標は次の局面の mask で選ぶ。TorchRL も Q の選択と ε に mask の鍵を渡す。SB3-contrib にマスク付きの DQN は無い | §2.8 | 済み |
| P13 | 守る線 | mask の無い構成では学習の系列を変えない。出荷の 4 環境で、決定的なモードの scalar と trace の全レコードの一致で確かめてきた | [wiki 324](../wiki/concepts/framework/324_dqn.md#L315) の 315 行 | 済み |
| P14 | 事実（作業ツリー） | RFD0142 の実装が作業ツリーに入っていて、Actor・Learner・Replay・Forwarder の同じファイルを触っている | `git status`（2026-12-12 に確認）、[RFD0142 の実装計画](0142_agent_prev_action_obs_20impl.md) | 済み |
| P15 | 既存部品の働き | Rainbow は方策のクラスと Learner を DefaultDQN と共有し、Actor の方策は ε-greedy だけである | [rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp#L69) の 69〜73・121〜124 行、[rainbow_agent.hpp](../../src/algo/dqn/src/rainbow_agent.hpp#L118) の 118〜120 行、[wiki 324](../wiki/concepts/framework/324_dqn.md#L311) の 311 行 | 済み |
| P16 | 既存部品の働き | 方策の口 `SelectAction` は Perception の束を受け取る。値だけを受け取る関数は Tensor だけを受け取る | §2.4 | 対象外 |
| P17 | 既存部品の働き | Network・方策・可視化は同じ Perception を受け取り、方策だけが読むものを別に運ぶ通り道は無い | §2.2 | 対象外 |
| P18 | 既存部品の働き | 重ねる範囲は部品の並びの位置によらず 1 枚分の spec から決まる。`DropKeys` は経験受入れ以外の Perception から指定したキーを除く | §2.2 | 対象外 |
| P19 | 事例 | Tianshou は方策が受け取る観測の中の mask を読み、TorchRL の ε のモジュールは同じ TensorDict の mask の鍵を読む | §2.8 | 対象外 |
| P20 | 既存部品の働き | Env は終端の lane をその Step の中で Reset する。Actor が終端の観測で行動を選ぶことは無く、終端の観測は学習の側の次の局面にだけ現れる。継続の lane では、次の局面の観測と次の行動に使う観測が同じである | §2.5 | 対象外 |
| P21 | 事例 | Tianshou master は目標の計算でだけ、合法な行動が無い行の次の局面の値を 0 にし、行動選択には検査が無い | §2.8 | 対象外 |
| P22 | 事例 | OpenSpiel は、目標で最小値を埋めてから max を取り、終端では印を掛けて値を消す。合法な行動が無い行を調べる処理は無い | §2.8 | 対象外 |
| P23 | 事例 | Pgx は Env の側で、終端（terminated）の局面の mask を全部合法にする。打ち切りは含まない | §2.8 | 対象外 |
| P24 | 事例 | SB3-contrib の MaskablePPO は、全部が合法でない行を調べない。TorchRL の QValueModule は、読んだ範囲では調べない（行動を選ぶ関数の本文は読めていない） | §2.8 | 対象外 |
| P25 | 既存部品の働き | 強制行動を作るのは Runner の画面の 2 か所で、どちらも評価の Runner の lane 0 を指す | §2.6 | 対象外 |
| P26 | 既存部品の働き | 範囲外の強制行動は 2 段で扱う。画面が先に調べて status bar に出し step しない。評価の Runner が Reset・Actor・Env の前に止める | §2.6 | 対象外 |
| P27 | 既存部品の働き | 評価の Runner は今の観測を CPU で持つ。公開ヘッダには、今の観測を外へ答える口が無い | §2.6 | 対象外 |
| P28 | 既存部品の働き | nn の層は rl のヘッダを読まない。DQN の側には、Network の設定の bind を見て検査する前例がある | §2.2 | 対象外 |
| P29 | 事実（コード） | Actor は Env の名前を受け取らず、評価の Runner は `MakeAction` の例外に Env の名前を足さない | §2.7 | 対象外 |
| P30 | 事実（コード） | 範囲外の強制行動の文言は、画面が `Action %lld is unavailable; valid range: 0-%d.`、Runner が `Invalid forced action. lane=… action=… expected action=[0, …] action_count=….` である | §2.6 | 対象外 |
| P31 | 既存部品の働き | Runner の画面のテストには、キーのイベントで強制行動を送り、status bar と `exp_step` を確かめる足場がある | §2.6 | 対象外 |
| P32 | 既存部品の働き | `TensorSpec` の `scale` の既定は `Scaled` で、`Unscaled` は整数 dtype に指定できない。`Normalize` が加工するのは `Unscaled` の浮動小数だけである | §2.1 | 対象外 |
| P33 | 既存部品の働き | margin 損失は、選んだ行動のほかに行動が無い行で差を +∞ にし、損失を 0 にする | §2.4 | 対象外 |
| P34 | 既存部品の働き | skip の長さ j は、skip の方策が長さごとの値から選び、Env の行動ではない | §2.3 | 対象外 |
| P35 | 既存部品の働き | 分布のエントロピーは、確率 0 の項を 0 にして、−∞ の logits があっても NaN にしない | §2.4 | 対象外 |
| P36 | 過去の判断 | RFD0209 は `rl.hpp` を契約のヘッダとし、計算の部品（行動の分布）を置かなかった。合法手のマスクは、分布の部品にあとで入る見込みとした | [RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md#L429) の 429 行 | 対象外 |
| P37 | 既存部品の働き | Replay の判断の窓（DECISION）は、次の判断の直前・終端・上限のいずれかまでを最大長とする | [設計 150](../design/150_replay_buffer.jp.md#L217) の 217 行 | 対象外 |
| P38 | 既存部品の働き | 打ち切り（truncated で、done でない）で終わった遷移は、終端の印が 0 のまま、打ち切った観測から値を続けて推定する。打ち切った観測を Actor は受け取らない | §2.5 | 対象外 |
| P39 | 既存部品の働き | `DropKeys` は、指定したキーが入力の spec に無ければ止まり、`FrameWithStatsUpdate` の用途では除かない | §2.2 | 対象外 |
| P40 | 既存部品の働き | 強制のあとの Q ヒントの作り直しは、経験の行動と aux の `q_values` だけを受け取り、Perception を持たない | §2.4 | 対象外 |
| P41 | 既存部品の働き | `SelectFromValues` は、価値の分解の外的の行動の選択と、skip の長さの選択の両方に使う | §2.3 | 対象外 |
| P42 | 既存部品の働き | 評価の Runner は Env の Reset を最初の `Advance` の中で行う。画面の操作の中で出た例外は、Runner の実行体を致命的なエラーとして終わらせる | §2.6 | 対象外 |
| P43 | 既存部品の働き | `TensorSpec` は、形の先頭に stack 軸を持つかを `has_stack_axis` で持つ | §2.2 | 対象外 |
| P44 | 事実（課題） | 再帰（LSTM など）のネットワークで学ぶ課題が、未着手で残っている | [issue-20261211-a698e1](../management/issues/issue-20261211-a698e1.md) | 対象外 |
| P45 | 既存部品の働き | Runner は Actor の作成の例外を、Runner の名前と `actor_key` を添えて投げ直す。Runner は Env の名前を持つ | §2.7 | 対象外 |
| P46 | 既存部品の働き | `Series` は観測の列を過去の行だけで終わる範囲でも束ね、元の鍵を置き換えられる。`FrameStack` の範囲の終わりは今の行である。Forwarder は束ねる範囲を `GetRequiredSeries` で答える | §2.2 | 対象外 |
| P47 | 既存部品の働き | RND の Network と採点・補助学習は、Perception の前の Env の観測を使う | §2.2 | 対象外 |
| P48 | 既存部品の働き | done の遷移の次の観測は保証の外である。`non_episodic` の内的の値は、終端後の最初の観測から続ける | §2.5 | 対象外 |
| P49 | 既存部品の働き | 全行の SAIL の基準行動は、1 Head と外的の bootstrap では外的 Q が最大の行動、合成の bootstrap では外的 Q ＋ β × 内的 Q が最大の行動で、その行動の外的 Q を V にする。上位エピソード記憶の SAIL（`td.mode = sail`）は、構成によらず外的 Q の最大を V にする | [設計 200](../design/200_dqn_agents.jp.md#L580) の 580〜586 行、`dqn_learner.cpp` の 2265〜2266・2296〜2297 行、[設計 216](../design/216_top_episode_memory.jp.md#L41) の 41〜43 行、`dqn_learner.cpp` の 2310 行と `dqn_math.cpp` の 69 行 | 対象外 |

## 5. 確定事項

グリル（2026-12-12）で決めた。選ばなかった形は §12 に書いた。

| 番号 | 決定 | 理由と依存 |
|---|---|---|
| D1 | 方策と、行動ごとの値を畳む関数は、Forwarder を通したあとの観測（Perception）から `action_mask` を読む。重なっていれば最新の行（今の局面）だけを使い、過去の行は読まない。Forwarder と `SelectAction` の引数は変えない。マスクを使うかを切る設定キーは置かず、切るときは `DropKeys` で Perception から外す | 方策だけが読むものを別に運ぶ通り道が無く（P17）、方策の口は Perception を受け取る（P16）。重ねる範囲は部品の並びによらず決まり、外す部品は今ある（P18）。外の事例も、方策が受け取る観測の中の mask を読む（P19）。開発者の選択（§13） |
| D2 | 合法な行動が 1 つも無い行は、Actor の行動選択で当たれば止める（文は D17）。学習の側（次の局面と今の局面の畳み）では、その行の値を 0 にし、検査しない（打ち切りの観測は、経験を受け取るときに調べる。D21） | Actor は終端の観測で行動を選ばないので、Actor で当たるのは Env の誤りである（P20）。終端の観測は学習の側にだけ現れ、外的の値は終端の印で消える（P9・P20）。done の遷移の次の観測は保証の外で、`non_episodic` の内的の値は終端後の最初の観測から続くが（P48）、どの観測で畳んでも、全部偽の行を 0 にすれば目標は有限に保てる。継続の lane の次の局面の観測は、次の step で Actor が受け取る観測と同じなので、終端でない局面の誤りは Actor が止める（P20）。打ち切りの観測は Actor に届かず、終端の印も 0 なので（P38）、D21 で経験の受入れに検査を置く。外の事例に、合法な行動が無い行を調べるものは無く、Tianshou は目標で値を 0 にする（P21〜P24）。開発者の選択（§13） |
| D3 | 合法でない強制行動は、範囲外と同じ 2 段で扱う。(1) 画面（EvalPanel のキー、QValuePanel の行のクリック）が、強制する前に評価の Runner に合法かを聞き（聞く前に Env の Reset を済ませる。D20）、合法でなければ status bar に出して step しない（Live への復帰とモデルの同期もしない）。答えが「分からない」なら通す。(2) 評価の Runner は、Env を Reset したあと、Actor・Env の前に、今の観測の mask で調べて止める。観測に `action_mask` が無ければ、どちらも調べない。Agent によらない | 範囲外の強制行動は、今この 2 段で扱っている（P26）。強制行動は Actor の出力として実行されるので（P11）、合法でないまま Env へ渡さない。画面が先に調べれば、利用者の操作の誤りで Run が止まらない。開発者の選択（§13） |
| D4 | 公開の口は、§13 の草案のとおりにする。`anet/rl.hpp` の `ObsKeys` の隣に `ReadActionMask`、`ForcedActions` に `ValidateLegal`、`anet/trainer.hpp` の `EvalRunner` に `IsActionLegal` を足す（別モデルの検討のあと、`ReadActionMask` が読む形を D19 で改め、`EvalRunner` に `EnsureEnvReset` を D20 で足した） | `action_mask` は `rl.hpp` の標準の観測キーで（P1）、値の読み方は鍵の契約であって、計算の部品ではない（P36 の線引きの内側）。強制行動の検査は `ForcedActions` と評価の Runner にある（P26）。画面は今の観測を受け取らずに合法かを聞ける（P27）。機能の公開ヘッダを 1 本に保つ。開発者の選択（§13） |
| D5 | Env の観測にも Perception にも `action_mask` が無い構成では、今の演算と乱数の消費をそのまま通す（Perception にだけある構成は D28） | ゴール 3 と守る線（P13） |
| D6 | 合法でない行動を埋める値は、行動を選ぶ score にだけ使い、目標・損失・優先度・指標の値に入れない。max は、マスクした score で行動を選び、選んだ行動の実の値を取り出して作る。基準の行動を今の式で選ぶ箇所（SAIL の合成の bootstrap など。P49）は、その式の値で合法な行動の中から選び、選んだ行動の今の値を使う | 埋めた値が目標に入ると、終端の掛け算で NaN や大きな負の値になる（P9）。D2 の「値を 0」は、選んだ値ではなく畳んだ結果の値に当てる |
| D7 | 各方策の score（Greedy・ε-greedy は Q、UQE・Thompson は risk score、QR・IQN は分位の平均）に mask をかけてから argmax する。目標の次の行動も同じ方策を通るので、Double DQN の online 側の選択も同じになる。価値の分解の外的の選択も、同じ score に mask をかける | 選ぶ箇所は方策の score の argmax で（P6）、目標の次の行動は同じ方策で選ぶ（P7）。D1 |
| D8 | ε のランダムは、合法な行動の中から一様に選ぶ（全体の ε も lane ごとの ε も） | ゴール 1。外の事例も同じ（P12） |
| D9 | Munchausen の方策と log 方策は、合法な行動だけで正規化する。合法でない行動の確率は 0 とし、確率 0 の項（0 × log 0）は 0 とする | ゴール 2。ADR 0035 の既知の未対応事項（P10）。確率 0 の項を 0 にする前例（P35） |
| D10 | 評価の Actor と Rainbow も、同じ扱いにする | 同じ方策と Learner を通る（P15）。D1・D7 |
| D11 | skip を続ける間に、続けている行動が今の局面で合法でなくなった lane は、その step を新しい判断にする。行動は方策の提案（mask 済み）、長さ j は skip の方策が選ぶ。skip の長さの選択には mask をかけない | ゴール 1。今の新しい判断は、エピソードの開始と残り 0 で起き（P6）、Replay の判断の窓は次の判断の直前で閉じるので（P37）、判断が増えても窓の作りは変わらない。長さは Env の行動ではない（P34） |
| D12 | `action_mask` の dtype は、bool か整数を受け、0 でない値を合法とする。Env の spec の dtype が浮動小数なら、DQN の Agent を組むときに止める（当てる構成は D24） | 浮動小数で `Unscaled` を宣言すると、`Normalize` が値を変える（P32）。bool と整数なら起きない。PettingZoo は int8 の 0/1 を使う（§2.8） |
| D13 | Env の spec の `action_mask` の形が [A]（A は離散の行動の数）でないか、`num_classes` が 0 でなければ、DQN の Agent を組むときに止める（当てる構成は D24） | D4 の読み方の形の決まりを、走らせる前に確かめる。`num_classes` は離散の値を one-hot にする印で、合法の印の列には当たらない |
| D14 | Network の「bind されない入力」の WARN を、`action_mask` には出さない。対象は、DQN の Agent が組む Network のうち、入力の spec に `action_mask` があるもの（Perception の spec で組む Q の Network と skip の Network、Env の観測の spec で組む RND の Network。P47）である。bind した構成では、今までどおり入力になる。nn の層に鍵の名前を持ち込まず、Network を組む側（DQN と RND）で行う | `action_mask` は通常の Network 入力と分けて扱うメタデータで（P1）、bind しないのが通常の構成である。nn の層は rl を知らない（P28） |
| D15 | 行動を選ぶ score は、合法でない行動を score の dtype の最小値で埋める（−∞ は使わない）。Munchausen の softmax では、合法でない行動の確率を 0 として扱い、値に −∞ や NaN を残さない | 外の事例は最小値で埋める（P12・P24）。D6・D9 |
| D16 | 診断の指標は、その行の mask で合法な行動だけで取る。指標が要る数の合法な行動が無い行（1 位と 2 位の差を取る指標で、合法な行動が 1 つの行など）は集計から外し、集計する行が 1 つも無ければ NaN にする。指定した行動とほかの最良の行動を比べる指標（UQE の行動ごとの勝率と margin、エピソード開始の行動の margin、`action_full_q_margin.[i]`）は、指定した行動が合法でない行と、合法な行動が指定した行動だけの行を外す。全要素で平均する指標（policy churn と Noisy probe の Q の差）は、合法な (行, 行動) の要素だけで平均し、行動ごとに平均する指標は、その行動が合法な行だけで平均する | ゴール 2。判断が無い step の skip の指標を NaN にする前例がある（[設計 140](../design/140_observability.jp.md#L414) の 414 行）。margin 損失は指標ではなく、合法な行動が 1 つの行は今の 1 行動の行と同じく損失 0 になる（P33） |
| D17 | D2 の Actor のエラーの文は `No legal action in action_mask.` に lane を添える。どの Run のどの Env の誤りかは、Runner が添える（D27） | 細部の一覧では Env の名前を添えるとしたが、Actor は Env の名前を受け取らない（P29）。Env の名前を持つ Runner が添える（D27） |
| D18 | D3 の文言は、評価の Runner のエラーを `Invalid forced action. lane=<lane> action=<action> is not legal in action_mask.`、status bar を `Action <n> is not legal now.` とする | 範囲外の今の文言にそろえる（P30） |
| D19 | `ReadActionMask` は、Env が出す形 [B, A] だけを読み、[B, A] でない形は止める。重なった Perception から最新の行を取り出すのは DQN の側で、Perception の出力 spec の `has_stack_axis` が真なら最後の行を取り出して [B, A] にしてから読む。Rainbow と評価の Runner は観測をそのまま読む | 共通の口を Env の契約の形だけに保ち、重なり方の知識を、Perception を組んだ Agent に残す（P43）。時間の軸を持つ束（再帰のネットワーク、P44）が来たとき、次元の数で見分ける形は重なりと取り違えて黙って読み違えるが、この形なら止まる。別モデルの検討で、D4 の最初の草案（次元の数で見分ける）への反対が出て、開発者が選んだ（§13） |
| D20 | `EvalRunner` に、Env をまだ Reset していなければ Reset する口 `EnsureEnvReset` を足す（済んでいれば何もしない。`DoStep` と同じスレッドから呼ぶ）。画面は、範囲外の検査のあと、合法かを聞く前に呼ぶ | Reset は最初の `Advance` まで遅れ、画面の操作の中の例外は実行体を終わらせる（P42）。このままでは、最初の 1 手が合法でない強制行動のとき、D3 の理由（操作の誤りで Run を止めない）が成り立たない。Reset は今と同じ 1 回で、時点が早まるだけである。`IsActionLegal` は問い合わせのまま保つ。開発者の選択（§13） |
| D21 | Agent が経験を受け取るとき、打ち切り（truncated で、done でない）の lane の次の観測で、Agent が使う mask が全部偽なら、Replay に入れる前に止める（文は D17 に、打ち切りの観測であることを添える。Runner が D27 の前置きを足す）。done の lane と、mask を使わない構成では調べない | 打ち切りの観測は Actor に届かず、終端の印が 0 なので値を続けて推定する（P38・P20）。合法な行動が無い局面は本来終端なので、done でない観測で全部偽なのは Env の誤りであり、D2 の「Actor で止める」と同じ扱いにする。開発者の選択（§13） |
| D22 | Agent の中で、合法な行動の印として読む箇所（方策、Learner の畳み、Q ヒントと強制のあとの作り直し、指標）は、どれも Agent が Perception から読んだ mask（Perception を持たない Rainbow では観測から読んだ mask）を使う。Actor は読んだ [B, A] の mask を、行動の aux の鍵 `action_mask` に載せ、強制のあとの作り直しと Actor の指標はそれを読む | D1 の「切るときは `DropKeys` で外す」が Agent の中で一貫して効くために要る。作り直しは Perception を持たない（P40）。Network の入力に bind する使い方は合法な行動の印の読み手ではなく、RND は Perception の前の観測から bind できるので（P47）、`DropKeys` は RND の入力に効かない |
| D23 | 評価の Runner の強制行動の検査（D3・D20）は、Env の観測を読み、Agent の `DropKeys` では切れない | D3 の「Agent によらない」から導く |
| D24 | D12・D13 の検査は、Agent が使う mask（Perception の出力 spec に残る mask。Perception を持たない Rainbow では Env の spec の mask）にだけ当てる。`DropKeys` で切った構成では検査しない | D12 の理由（`Normalize` が値を変える）は、mask が Perception に残るときだけ成り立つ（P32）。切った構成で Agent は mask を読まない（D22）。評価の Runner は、読むときに形を確かめる（D19） |
| D25 | 値だけを受け取る関数（`SelectFromValues`、`MakeActorQHint`、`MakeMunchausenTargetTerms`、margin と SAIL の関数など）は、省略できる mask の引数を受ける。省略すれば今の演算のまま。skip の長さの選択には渡さない | 呼ぶ側が埋めてから値を渡すと、埋めた値が値に混ざりうる（D6）。省略したとき今の演算を通すのは D5、長さに mask をかけないのは D11。同じ関数が外的の選択と長さの選択に使われる（P41） |
| D26 | Actor の、合法な行動が無い lane の検査（D2）と、経験受入れの検査（D21）は、device へ移す前の CPU の観測の mask で行う。D24 と同じく、Agent が mask を使う構成でだけ調べる | 観測は CPU で Actor と Agent に届き（`trainer.cpp` の 283〜289 行で CPU を確かめ、305 行で同じ観測から経験を作る。Actor は `dqn_actor.cpp` の 1662 行で device へ移す）、device の値を調べると step ごとに同期が増える（§7.10）。CPU の観測の mask は、Perception の最新の行と同じ値である（FrameStack の最後の行は今の観測で、`Normalize` は bool と整数を変えない。P3・P32） |
| D27 | 評価と学習の Runner は、行動選択（`MakeAction`）と経験の受け渡し（`UpdateFromBatch`。非同期の学習では、次の step と `Shutdown` で結果を受け取るところ）で出た例外を、Runner の名前・Env の名前・`actor_key` を添えて投げ直す。元の文は前置きのあとにそのまま残す。Runner 自身の検査（範囲外と合法でない強制行動）の文には足さない。Actor と Agent の文は、lane（と打ち切りの印）までにする | Actor と Agent は Env の名前を持たないが（P29）、Runner は持ち、Actor の作成の例外を同じ形で投げ直している（P45）。Runner の 1 か所で、mask の誤りに限らず全 Agent（PPO を含む）の行動選択の誤りに効く。開発者の選択（§13） |
| D28 | Agent が mask を使う構成（D24）では、組むときに、Perception の `action_mask` の最後の行が Env の `action_mask` の今の局面であることを確かめる。Perception の Forwarder（Actor と Learner の両方）が答える束ねる範囲（`GetRequiredSeries`）のうち、出す名前が `action_mask` の範囲は、元の列が `action_mask` で、終わりが今の行でなければ止める。Env の観測に `action_mask` が無いのに Perception に `action_mask` があれば止める | D1 が読むのは今の局面の mask で（§13 の Q1 の確かめ）、`Series` は過去の行だけで終わる束も、別の列に `action_mask` の名前を付けることもできる（P46）。そのとき方策は過去の、または別の列を合法の印として読み、D26 の CPU の検査とも食い違う。`action_mask` は用語集で合法手マスクを指す観測キーで、別の意味の列を黙って読まない（[AGENTS.md](../../AGENTS.md) の Fail-Fast）。束ねる範囲は出来た Forwarder が答え（[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)）、並びが成り立つことの確かめは使う側が受け持つ（[ADR 0096](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)）。鍵の名前を付けるのは束ねる部品だけで、値を変える `Normalize` は浮動小数だけを加工するので（P32）、bool・整数の mask（D12）の値は変わらない |
| D29 | `ReadActionMask` は、`action_count` が 1 以上でなければ（鍵の有無より先に）止め、鍵があれば、mask の dtype が bool か整数で、形が [B, A]（B は 1 以上、A は `action_count`）でなければ止める。`IsActionLegal` は、lane が [0, B) の外か action が [0, A) の外なら止める。そのうえで、Env をまだ Reset していないか、観測に `action_mask` が無ければ「分からない」を返し、あれば `ReadActionMask` で読む | §7.1 の dtype の決まりは Env の契約で（D12）、浮動小数の mask を読み替えずに止める（Fail-Fast、黙った代替をしない）。D12 の構築時の検査は Agent が mask を使う構成にしか当たらないので（D24）、評価の Runner が読むところでも確かめる。範囲外は今の `Validate` と同じく呼ぶ側の誤りで、画面は先に範囲を調べるので当たらない（§7.7） |
| D30 | 選ぶ行動は、合法な行動の中で score が最大の行動である。合法な行動の score が埋める値（D15）と等しくても、合法でない行動を選ばない（同点なら、番号の小さい合法な行動） | ゴール 1。D15 の最小値で埋めると、合法な行動の score が最小値のとき同点になり、全体の argmax は合法でない行動を選びうる |

## 6. 未決表

未決は無い。自己点検のあとに残った U1（エラーに、どこの誤りかを示すために何を添えるか）は、1 問で聞いて D27 にした。

範囲外の候補（工程の終わりに起票の候補として示し、2026-12-12 に開発者が両方の記録を選んだ）:

| 番号 | 事項 | 理由 | 行き先 |
|---|---|---|---|
| X1 | PPO 系の行動の分布に `action_mask` をかける | 非ゴール（別の関心。分布の部品） | [issue-20261212-e86edb](../management/issues/issue-20261212-e86edb.md) |
| X2 | Q の表示（QValuePanel・Evaluation Trace）で、合法でない行動に印を付ける | 非ゴール（別の関心。表示） | [issue-20261212-6f14c1](../management/issues/issue-20261212-6f14c1.md) |

## 7. 仕様

### 7.1 action_mask の決まり

- 形は、Env の spec で [A]（A は離散の行動の数）、`num_classes` は 0 である（D13）。観測では lane ごとに [B, A]、重ねた Perception では [B, S, A] になる。
- dtype は bool か整数で、0 でない値を合法とする（D12）。
- done でない観測は、合法な行動を 1 つ以上持つ。合法な行動が 1 つも無い局面は終端（done）として返す。Actor（今の観測）と経験の受入れ（打ち切りの観測）が確かめる（D2・D21）。
- 決まりは Env の側の契約として設計 120 に書く。DQN の Agent は、mask を使う構成（Perception の出力 spec に `action_mask` が残る構成）では、構築時に Env の spec で確かめ、外れれば ERROR で止める（D12・D13・D24）。あわせて、Perception の `action_mask` の最後の行が Env の `action_mask` の今の局面であることを、Forwarder が答える束ねる範囲で確かめ、外れれば止める（D28）。文には、設定キーではなく、鍵の名前、spec の dtype・形・`num_classes`、期待する値を入れる。
- Env の観測にも Perception にも `action_mask` が無い構成は、今のまま動く（D5）。

### 7.2 読み方

- `ReadActionMask(obs, action_count)` は、`action_count` が 1 以上でなければ止める。鍵が無ければ「無い」を返す。dtype が bool でも整数でもないか、形が [B, A]（B は 1 以上、A は `action_count`）でなければ止める。そうでなければ、0 でない値を合法とした bool の [B, A] で返す（D4・D19・D29）。この順に調べる。
- DQN の側は、Perception の出力 spec の `has_stack_axis` が真なら、mask の最後の行（今の局面）を取り出して [B, A] にしてから `ReadActionMask` で読む。過去の行は読まない（D1・D19）。Rainbow と評価の Runner は観測をそのまま読む。
- Actor は、読んだ [B, A] の mask を、行動の aux の鍵 `action_mask` に載せる。強制のあとの Q ヒントの作り直しと Actor の指標は、これを読む。Learner は、Sample の束を Perception に通したものから読む。Agent の中の読み手は、どれもこの 2 つのどちらかから読む（D22）。
- 値だけを受け取る関数は、省略できる mask の引数を受ける。省略すれば今の演算のまま（D25）。

### 7.3 行動選択

- 方策は、受け取った Perception から mask を読み、score に mask をかけてから argmax する（D7・D15）。選ぶのは合法な行動の中で score が最大の行動で、合法な行動の score が埋める値と等しくても合法でない行動を選ばない（同点は番号の小さい合法な行動。D30）。
- ε のランダムは、lane ごとに合法な行動の中から一様に選ぶ（D8）。
- Actor は、方策に渡す前に、合法な行動が 1 つも無い lane があれば ERROR で止める（D2・D17）。調べるのは、device へ移す前の CPU の観測の mask である（D26）。止まった step では、Env を進めない。Runner は、この例外に Runner の名前・Env の名前・`actor_key` を添えて投げ直す（D27）。
- 評価の Actor と Rainbow も同じである（D10）。

### 7.4 学習の目標（次の局面）

- 目標の次の行動は、今までどおり目標の方策の `SelectAction` を次の局面の Perception で Greedy だけで呼んで選ぶので（`dqn_learner.cpp` の 2403 行）、その方策の score（D7）に mask がかかる。Double DQN も、QR・IQN の分位の目標も、同じである。
- 価値の分解の外的の選択と、TempoRL の窓の終わりの局面の選択も、その局面の mask をかける（D7）。
- Munchausen の soft 価値は、次の局面の合法な行動だけで正規化した方策で作る（D9・D15）。
- Agent が経験を受け取るとき、打ち切り（truncated で、done でない）の lane の次の観測で mask が全部偽なら、Replay に入れる前に ERROR で止める。文は D17 の文に、打ち切りの観測であることを添える。調べるのは CPU の観測の mask で、打ち切りの lane があった step だけ調べる（D21・D26）。学習の Runner は、この例外に D27 の前置きを添える（非同期の学習では、結果を受け取るところで添える）。
- 合法な行動が 1 つも無い行は、次の局面の値を 0 にし、検査しない（D2）。終端の行の外的の値（と `episodic` の内的の値）は、今までどおり終端の印で消える。`non_episodic` の内的の値は、今までどおり終端後の最初の観測から続け、その観測の mask で畳む（D1・D7。P48）。done の遷移の次の観測の mask は、保証の外の観測のものである。
- 埋める値は、目標の値に入れない（D6）。

### 7.5 今の局面の畳み

- Munchausen の log 方策の項は、今の局面の合法な行動だけで正規化する（D9）。
- 全行の SAIL の V は、今の式の基準の行動（1 Head と外的の bootstrap では外的 Q が最大、合成の bootstrap では外的 Q ＋ β × 内的 Q が最大。P49）を合法な行動の中から選び、その行動の外的 Q で作る（D6）。
- 上位エピソード記憶の SAIL の V は、今の式のとおり構成によらず外的 Q の最大で、合法な行動の中の外的 Q の最大にする（D6。P49）。
- margin 損失は、選んだ行動と、合法なほかの行動の中の最大との差で作る。合法なほかの行動が無い行は、損失 0 になる（P33）。
- Actor の Q ヒント（状態の値、Munchausen の soft 価値、価値の分解の 2 つの値）は、その lane の mask で作る。強制のあとに作り直す箇所も同じである（D6・D9）。
- 合法な行動が 1 つも無い行は、値を 0 にする（D2）。今の局面で当たるのは、Replay の行と上位エピソード記憶の行だけである（Actor の行は §7.3 で止まる）。

### 7.6 診断の指標

§2.4 の表の診断の行の指標は、その行の mask で合法な行動だけで取る（D16）。

- 最大を取る指標（`max_q` など）は、合法な行動の中の最大である。
- 1 位と 2 位の差を取る指標（`q_gap`・`q_gap_rel`・外的と内的の gap・UQE の margin 比など）は、合法な行動が 2 つ未満の行を集計から外す。
- argmax の一致を取る指標（policy churn の行動の割合と目標との不一致、Noisy probe の行動の変化と行動の頻度、argmax の不一致など）は、両方の argmax を合法な行動の中で取る。
- 指定した行動とほかの最良の行動を比べる指標（UQE の行動ごとの勝率と margin、エピソード開始の行動の margin、`action_full_q_margin.[i]`）は、ほかの最良を合法な行動の中で取り、指定した行動が合法でない行と、合法な行動が指定した行動だけの行を外す。
- 全要素で平均する指標（policy churn と Noisy probe の Q の差の平均）は、合法な (行, 行動) の要素だけで平均する。行ごとの平均をさらに平均する形にはしない。行動ごとに平均する指標（policy churn の Q の差の符号つきの最大・最小）は、その行動が合法な行だけで平均し、合法な行が無い行動を外す（D16）。
- 集計する行が 1 つも無ければ、その指標は NaN にする。NaN の扱い（出力しないか、記録するか）は、今のその指標の NaN の扱いに従う。
- 新しい指標は足さない。

### 7.7 強制行動

- 画面（EvalPanel のキー、QValuePanel の行のクリック。画面の受け手が無いときに評価の Runner を直接進める経路も含む）は、範囲外の検査（今までどおり先に行う）のあと、`EnsureEnvReset()` を呼んでから `IsActionLegal(0, action)` を聞く（D20）。偽なら、status bar の 0 番の欄に `Action <n> is not legal now.` を出して戻り、Live への復帰・モデルの同期・step をしない。「分からない」なら通す（D3・D18）。画面が聞く時点で Env は Reset 済みなので、「分からない」は観測に `action_mask` が無いときだけになる。
- `IsActionLegal` は、lane か action が範囲外なら止める（D29）。そのうえで、観測に `action_mask` が無いとき、または Env をまだ Reset していないとき「分からない」を返し、Env の状態を変えない（Reset も Step もしない）。`EnsureEnvReset` は、Env をまだ Reset していなければ Reset し、済んでいれば何もしない。Reset は最初の `Advance` で行うのと同じ 1 回で、`Advance` はそのあと Reset を飛ばす（D20）。
- 評価の Runner は、範囲外の検査（今の `Validate`）のあと、Env をまだ Reset していなければ Reset し、Actor と Env の前に、今の観測の mask を `ReadActionMask` で読み、`ForcedActions::ValidateLegal` で調べる。合法でなければ `Invalid forced action. lane=<lane> action=<action> is not legal in action_mask.` で止める（D3・D18）。画面を通らない呼び出し（テストなど）では、この段だけが働く。
- 評価の Runner の検査は Env の観測を読み、Agent の `DropKeys` では切れない（D23）。
- 学習の Runner は強制行動を受けないので、変えない。

### 7.8 skip の継続

skip を続ける lane のうち、続けている行動が今の局面の mask で合法でない lane は、その step を新しい判断にする。行動は方策の提案（mask 済み）を使い、長さ j は skip の方策が選ぶ（D11）。長さの選択には mask をかけない。強制行動の扱い（長さ 1 の新しい判断）は変えない。

### 7.9 Network の WARN

DQN の Agent が組む Network（Perception の spec で組む Q の Network と skip の Network、Env の観測の spec で組む RND の Network）で、入力の spec にある `action_mask` が bind されていなければ、「bind されない入力」の WARN を出さない（D14）。ほかの bind されない入力キーには、今までどおり出す。

### 7.10 性能

Env の観測にも Perception にも `action_mask` が無ければ、読む口が鍵を 1 回引いて「無い」を返すだけで、演算は変わらない（D5）。ある構成では、行動を選ぶ・畳む箇所ごとに [B, A] の要素ごとの置き換えが 1 回増え、Actor の検査（毎 step）と経験受入れの検査（打ち切りの lane があった step だけ）が CPU の [B, A] の上で 1 回ずつ増える。どちらの検査も CPU の観測で行うので、device との同期は増えない（D26）。Runner の前置き（D27）は、例外が出たときだけ働く。読む口の dtype と形の検査（D29）は、Tensor の値を読まないので device との同期を起こさない。Perception の出どころの検査（D28）は、Agent を組むときに 1 回だけ働く。A は離散の行動の数（Atari で 18 以下）で、Network の forward に比べて無視できる。ホットパスの順番と回数を変えないので、性能の受入は持たない。

## 8. 成功の測り方

この RFD の成功は、mask を使う構成（D24）で合法でない行動を出さず、学習の値に合法でない行動の値が入らず、Env の観測にも Perception にも mask が無い構成で何も変わらないことである。`DropKeys` で外した構成は mask を使わず、受入 16 で確かめる。全体は §10 の受入で確かめる（24 は人が確かめる項で、ほかはテストと比べる道具による）。

- 行動選択と強制行動: テストの中の mask を出す Env と、値を固定した方策で、合法でない行動が選ばれず、合法でない強制行動が実行体を落とさずに退けられる（受入 3〜6・12〜14・20）。画面の操作そのものは人が確かめるが（受入 24）、mask を出す Env が無いあいだは行えず、持ち越す。
- 学習の値: 合法でない行動に大きな値を置いても、目標・損失・Q ヒント・指標の値が変わらない（受入 7〜11）。Env の誤り（done でない観測で合法な行動が無い）は止まる（受入 6・21）。
- mask の無い構成: 出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する（受入 17）。
- 組み立ての誤り: 今の局面の mask でない束を `action_mask` として読む構成は、組むときに止まる（受入 23）。浮動小数の mask は、mask を使う構成では組むときに止まり（受入 2）、`DropKeys` で外した構成では、評価の Runner が強制行動のために読むときに止まる（受入 1・16(e)）。

mask を出す Env で学習が速くなるかは測らない。anet-lab に mask を出す Env が無く（P2）、測るには Env が要る（別の関心）。作る条件は、そういう Env を足すときである。

## 9. 実装契約

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| `anet::rl::ReadActionMask` | 新規 | 観測の `action_mask`（[B, A]）を、lane ごとの合法な行動の印として読み、dtype・形・`action_count` が外れれば止める（D1・D4・D12・D19・D29） | `rl`（`anet/rl.hpp`・`src/core/base/src/rl.cpp`） |
| `anet::rl::ForcedActions` | 変更 | `ValidateLegal` を足し、強制する各行動が合法かを確かめる（D3・D4・D18） | 同上 |
| `anet::rl::EvalRunner` | 変更 | `IsActionLegal` と `EnsureEnvReset` を足す（どちらも `DoStep` と同じスレッドから呼ぶ）。Reset のあと、Actor・Env の前に、強制行動が合法かを確かめる。`IsActionLegal` は範囲外の lane・action で止める（D3・D4・D20・D23・D29） | `trainer`（`anet/trainer.hpp`・`src/core/base/src/trainer.cpp`） |
| `SerialTrainRunner`・`PipelineTrainRunner`（と `EvalRunner`） | 変更 | 行動選択と経験の受け渡しの例外に、Runner の名前・Env の名前・`actor_key` を添えて投げ直す（D27） | `trainer`（`anet/trainer.hpp`・`src/core/base/src/trainer.cpp`） |
| `ActionPolicy`・`EpsilonGreedyActionPolicy`・`UQEActionPolicy`・`ThompsonSamplingActionPolicy` | 変更 | score に mask をかけて選び、ε を合法な行動から引く（D7・D8・D15） | `dqn_actor`（`src/algo/dqn/src/`） |
| `Actor`（DQN） | 変更 | 重なった Perception から最新の行の mask を取り出して読み、行動の aux に載せる。合法な行動の無い lane で止める（CPU の観測で）。skip の継続を合法でない行動で切る。Q ヒントと Actor の指標を合法な行動で作る（D2・D6・D11・D16・D17・D19・D22・D26） | 同上 |
| `DQNActionInfo` | 変更 | aux の鍵 `action_mask` を足す（D22） | `dqn_actor` |
| `MakeActorQHint`・`DqnComponentAssembler` | 変更 | Q ヒントと、強制のあとの作り直しを、aux の mask を使って合法な行動で作る（D6・D9・D22・D25） | `dqn_actor`・`dqn_assembler` |
| `Learner`・`QuantileLearnerBase`・`TDLearner`・`QRLearner`・`IQNLearner` | 変更 | 次と今の局面の畳みと指標を合法な行動で行い、合法な行動の無い行の値を 0 にする（D2・D6・D7・D9・D16） | `dqn_learner` |
| `MakeScaledLogPolicy`・`MakeMunchausenTargetTerms`・`ComputeTopEpisodeMargin`・`ComputeTopEpisodeSailBonus`・`ComputeReplaySailBonus`・`MeasureNoisyQProbe` | 変更 | 省略できる mask の引数を受け、合法な行動だけで畳む（D6・D9・D15・D16・D25・D30） | `dqn_math` |
| `DefaultDQNAgent`・`RainbowAgent` | 変更 | mask を使う構成で、構築時に Env の spec の `action_mask` と、Perception の `action_mask` の出どころ（Perception を持つ DefaultDQN で、Forwarder が答える束ねる範囲）を確かめる。経験を受け取るとき（`UpdateFromBatch`）、打ち切りの lane の次の観測の mask を確かめる（D12・D13・D21・D24・D26・D28） | `default_dqn_agent`・`rainbow_agent` |
| `NetworkModel`（DQN）、RND の Network を組む箇所 | 変更 | bind されない `action_mask` に WARN を出さない（D14） | `dqn_network_model`・`intrinsic_rnd` |
| `EvalPanel`・`QValuePanel` | 変更 | 強制する前に `EnsureEnvReset` を呼んで合法かを聞き、合法でなければ status bar に出して戻る（D3・D18・D20） | Runner（`src/apps/runner/src/`） |

守ること:

- nn の層（`anet/nn.hpp` と nn の実装）に `action_mask` の名前を書かない（D14、P28）。
- Env の観測にも Perception にも `action_mask` が無い構成で、演算・乱数の消費・WARN・ログを変えない（D5）。ただし、行動選択と経験の受け渡しで例外が出たときの文には、mask の有無によらず Runner の前置きが付く（D27）。
- Forwarder と `SelectAction` の引数を変えない（D1）。
- 埋める値を、目標・損失・優先度・指標の値に入れない（D6）。
- 選ぶ行動は合法な行動の中から選び、同点でも合法でない行動を選ばない（D30）。
- 学習の側（Learner の畳み）で、合法な行動の無い行を検査しない（D2）。Agent が経験を受け取るときの打ち切りの観測の検査（D21）は、Replay に入れる前の検査で、学習の側ではない。
- skip の長さの選択に mask をかけない（D11）。
- 値だけを受け取る関数の mask の引数は省略でき、省略すれば今の演算のまま（D25）。
- Agent の中で合法な行動の印として mask を読む箇所は、Agent が Perception から読んだ mask（Rainbow では観測から読んだ mask）だけを使い、Forwarder の前の観測の mask を別に読まない（D22。Network の入力に bind する使い方は別で、RND は Env の観測で組む）。ただし、Actor と経験受入れの検査は、同じ値を持つ CPU の観測の mask を読む（D26）。
- 評価の Runner の強制行動の検査は、Env の観測で行い、Agent の設定によらない（D23）。
- `IsActionLegal` は Env の状態を変えない（Reset も Step もしない。D20）。
- Runner の前置き（D27）は元の文を残し、Runner 自身の検査の文には足さない。

### 9.1 移行対象

| 種類 | 対象 | 直すこと |
|---|---|---|
| コード | `rl.hpp`・`rl.cpp`・`trainer.hpp`・`trainer.cpp` | §13 の草案の 4 つの口、評価の Runner の検査（§7.2・§7.7）、Runner の例外の前置き（行動選択は評価の 275 行と学習の 570・727 行、経験の受け渡しは 609 行と、非同期の学習の結果を受け取る 664・702 行。D27） |
| コード | `dqn_actor.hpp`・`dqn_actor.cpp`・`dqn_assembler.cpp`・`dqn_learner.hpp`・`dqn_learner.cpp`・`dqn_math.hpp`・`dqn_math.cpp` | §2.4 の表の各箇所と、§2.3 の表の行動選択・skip の継続（§7.3〜§7.8） |
| コード | `default_dqn_agent.cpp`・`rainbow_agent.cpp`・`dqn_network_model.cpp`・`intrinsic_rnd.cpp` | 構築時の検査、経験受入れの検査、WARN（§7.1・§7.4・§7.9） |
| コード | `EvalPanel.cpp`・`QValuePanel.cpp` | `EnsureEnvReset` の呼び出しと画面の検査（§7.7） |
| テスト | rl・trainer・DQN・Runner の画面のテスト | §10 の受入のテストを足す。今のテストで断定が変わるのは、次の行の 1 件だけである（§2.1 の検索で、DQN と Runner のテストに `action_mask` の当たりは無い。`src` のテストを `THROWS` で引き、Runner・`DoStep`・`Shutdown`・`Update`・`MakeAction` を含む行を、出力を切らずに見た。`trainer_test.cpp` の 1014・1016・2002・2012 行は Runner 自身の検査で D27 の前置きが付かない。1907 行は次の行。ほかは評価と学習の Runner を通らない。`what()` の文を比べるテストも、同じく Runner を通らない） |
| テスト | `trainer_test.cpp` の 1907 行（`PipelineTrainRunner::Shutdown` が最後の学習の例外を届けることを、文の全文の一致で見る） | D27 の前置きが付くので、前置き（Runner の名前・Env の名前・`actor_key`）と元の文 `last learner failure` を含むことを見る断定に直す |
| 設計文書 | [設計 120](../design/120_environments.jp.md) の 34 行 | `action_mask` の形・dtype・値の意味と、done でない観測が合法な行動を持つ契約（§7.1） |
| 設計文書 | [設計 110](../design/110_agents_and_learning.jp.md) の 32 行（Actor の作成）・43 行（強制行動）・167 行（skip の継続） | Runner が行動選択と経験の受け渡しの例外に前置きを添えること（D27）、合法の検査と、合法でなくなった継続の切り方（§7.7・§7.8） |
| 設計文書 | [設計 160](../design/160_applications_and_tools.jp.md) の 91 行 | 画面の合法の検査（§7.7） |
| 設計文書 | [設計 200](../design/200_dqn_agents.jp.md) の行動選択・Q ヒント（271・275 行の節）・Munchausen・SAIL・指標の節 | §7.3〜§7.6 |
| 設計文書 | [設計 216](../design/216_top_episode_memory.jp.md) の 41〜45 行（上位エピソード記憶の SAIL 項と margin 損失） | SAIL の V と margin 損失を合法な行動で作る（§7.5） |
| 設計文書 | [設計 214](../design/214_value_decomposition.jp.md) の 133 行 | 価値の分解の Actor の値を合法な行動で作る（§7.5） |
| 設計文書 | [設計 140](../design/140_observability.jp.md) の 336・414 行の付近 | 指標を合法な行動だけで取ること（§7.6） |
| 設計文書 | [設計 020](../design/020_user_guide_run.jp.md) の 503 行 | 合法でない強制行動の status bar の文言（§7.7） |
| wiki | [324 DQN 系列](../wiki/concepts/framework/324_dqn.md)・[318 RL コア](../wiki/concepts/framework/318_rl_core.md)・[110 Runner アプリ](../wiki/concepts/apps/110_runner_app.md) | 実装のあとに、実装した事実へ直す（RFD を書いた時点の書き戻しは、未実装の決定として書く） |

英訳（`*.en.md`）は、人が道具を起動して作り直す（今の運用のまま）。

### 9.2 ほかの RFD との順序

| RFD | 触る箇所 | 順序の扱い |
|---|---|---|
| [RFD0142](0142_agent_prev_action_obs_10rfd.md)（直前の行動の観測。実装が作業ツリーにある） | Actor・Learner・Replay・Forwarder の同じファイル | あちらが先に入る。本書の行番号は、あちらの実装を含む作業ツリーで確かめた |
| [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（挙動を変えない整理。対応中の課題が残る） | `ActionPolicy` の UQE の問い合わせと探索、行動側の診断の読み出し | どちらが先でもよい。本書が先なら、あちらは mask の経路を含めて整理する。あちらが先なら、本書は整理後の関数に mask を入れる |
| [RFD0183](0183_temporl_skip_followups_10rfd.md)（TempoRL の後続。暫定） | skip の継続（閉ループの割り込み） | どちらが先でもよい。本書が先なら、あちらのグリルで、合法でなくなった行動（D11）を割り込みの原因の 1 つとして扱う |
| [RFD0160](0160_input_target_train_forced_action_10rfd.md)（Train 側の強制行動。暫定） | 強制行動の経路 | どちらが先でもよい。あちらが入るとき、学習の Runner の強制行動にも `ValidateLegal` を当てる |
| [RFD0159](0159_input_mapping_joystick_10rfd.md)・[RFD0176](0176_qvaluepanel_manual_action_state_alignment_10rfd.md)（操作入力・QValuePanel。暫定） | EvalPanel と QValuePanel の強制行動の入口 | どちらが先でもよい。後から入る側が、新しい入口にも画面の合法の検査（D3）を置く |
| [RFD0174](0174_llm_actor_10rfd.md)（LLM Actor。暫定） | DQN と組む Actor の行動選択 | どちらが先でもよい。あちらのグリルで、合法でない行動の扱いを決める材料にする |
| [RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md)（PPO 系） | 評価の Runner の強制行動 | どちらが先でもよい。本書の評価の Runner の検査は、PPO の評価にも効く。PPO の分布の mask は X1 |
| [RFD0107](0107_noisy_gain_lane_ladder_10rfd.md)・[RFD0164](0164_nn_forward_amp_consolidation_10rfd.md) | `ActionPolicyConfig` | 重なる振る舞いは無く、どちらが先でもよい |

## 10. 受入

題材と課題の対応:

| 課題 | 題 | area | 現在のコードの根拠 | 直す決定 | 確かめる受入 |
|---|---|---|---|---|---|
| [issue-20261212-eb08e5](../management/issues/issue-20261212-eb08e5.md) | DQN が観測の action_mask を使っておらず、合法でない行動を選び、学習の目標にも入れる | 324_dqn・318_rl_core | `dqn_actor.cpp` の 974・1108 行、`dqn_learner.cpp` の 2395〜2405 行、`dqn_math.cpp` の 153〜193 行（§2.3・§2.4） | D1〜D30 | 1〜24（24 は、mask を出す Env が無いまま実装を終えるときは未実施として持ち越す。受入 24 の扱い） |

テストの中で mask を出す Env は、テスト用に作る（P2）。値を固定した方策は、今の DQN のテストの足場（Q を与えて方策を通すもの）で作る。

| 番号 | 確かめること | よる決定 |
|---|---|---|
| 1 | `ReadActionMask` が、(a) 鍵が無い観測で「無い」を返す。(b) bool の [2, 3] をそのまま返す。(c) int8 の [1, 4]（値 0・1・2・−1）を、0 の要素だけ偽にして返す。(d) A が `action_count` と違う [2, 5]（`action_count` = 4）と、[4]、重なった形 [2, 3, 4]、[1, 2, 3, 4]、B が 0 の [0, 4] で止め、文に鍵の名前・形・`action_count` が入る。(e) float32 の [2, 4] で止め、文に鍵の名前と dtype が入る。(f) `action_count` = 0 なら、鍵が無い観測でも止まる | D4・D12・D19・D29 |
| 2 | DefaultDQN と Rainbow の Agent を、Env の spec の `action_mask` が (a) float32 の [A]、(b) bool の [A + 1]、(c) int64 の [A] で `num_classes` = 2 のときに組むと、どれも ERROR で止まり、文に鍵の名前と、外れた欄の値と期待する値が入る。(d) bool・uint8・int8・int64 の [A]（`num_classes` = 0）では組める | D12・D13 |
| 3 | A = 5、lane 0 の合法な行動が {1, 3}、lane 1 が全部合法の mask で、両 lane の Q を [1, 2, 0, 3, 9] にする（行動 4 が全体で最大、lane 0 の合法な行動の中では行動 3 が最大）。探索を止めるため、ε = 0 にし、分位はどの行動も全分位を Q と同じ値にする（UQE の risk score と Thompson の抽選の値が Q と同じ順になる）。Greedy は lane 0 で 3、lane 1 で 4 を選ぶ。DefaultDQN の ε-greedy・UQE・Thompson（score は Q・risk score・分位の平均）と、Rainbow の ε-greedy で同じ。あわせて、lane 0 の合法な行動が {1} だけで、行動 1 の score が score の dtype の最小値、行動 0 の score も同じ値のとき、どの方策も行動 1 を選ぶ | D1・D7・D10・D30 |
| 4 | 3 の mask で ε = 1 にして 10,000 回選ぶと、lane 0 の行動は {1, 3} だけで、それぞれの割合が 0.45 以上 0.55 以下、lane 1 は 5 つの行動がどれも 1 回以上出る。lane ごとの ε（ラダー）の構成でも、ε = 1 の lane で同じ | D8 |
| 5 | FrameStack 4 枚の構成で、古い 3 行が行動 2 を合法・最新の行が合法でないとき、行動 2 の値を最大にしても行動 2 を選ばない。逆に、古い 3 行が合法でなく最新の行が合法なとき、行動 2 を選ぶ。行動の aux の `action_mask` は、最新の行と同じ [B, A] である | D1・D19・D22 |
| 6 | 学習用と評価用の Actor（DefaultDQN と Rainbow）で、lane 1 の mask が全部偽の観測を渡すと、ERROR で止まり、例外の文が `No legal action in action_mask.` と `lane=1` を含む（例外の文の頭に付く `System error: ` などの前置きは問わない）。止まった step で Env の Step は呼ばれない | D2・D17 |
| 7 | 次の局面の mask で合法でない行動の値が最大の Sample で、hard の目標が「報酬 + γ^n × 合法な行動の中の最大の値」に等しい（相対 1e-5 以内）。Double DQN では、online の値で合法な中から選んだ行動の target の値を使う。QR・IQN では、目標の方策（Learner が次の行動を Greedy だけで選ぶ方策。Rainbow は Greedy）の score で合法な中から選んだ行動の分位を使う。目標の方策を Greedy（score は分位の平均）にした構成と UQE（score は risk score）にした構成の 2 つで確かめる。価値の分解の外的の選択と、TempoRL の窓の終わりの局面の選択でも、合法な行動の中から選ぶ | D6・D7 |
| 8 | Munchausen の構成で、次の局面の合法な行動が {0, 2}（A = 4）のとき、soft 価値と bonus が、合法な 2 つだけで方策を作った式の値と相対 1e-5 以内で等しい。合法でない行動の値を 1e6 にしても −1e6 にしても、値は変わらず有限である。今の局面の合法な行動が {0, 1} のとき、bonus の log 方策も合法な 2 つだけで作る | D9・D15 |
| 9 | Learner に Sample を直接渡し、次の局面の mask が全部偽の行で、終端の印が 0 でも 1 でも、次の局面の値が 0 で、目標が有限で、止まらない。Munchausen の構成でも同じ | D2 |
| 10 | 今の局面の mask で合法でない行動の値が最大の行で、全行の SAIL の V が、合法な行動の中から今の式で選んだ基準の行動の外的 Q になる。1 Head では合法な中の外的 Q の最大になる。2 Head の合成の bootstrap では、合法な 2 行動の外的 Q が [10, 5]、β × 内的 Q が [0, 10]、合法でない行動の外的 Q が 100 のとき、V は 5 になる。同じ値の行で、上位エピソード記憶の SAIL の V は 10（合法な中の外的 Q の最大）になる。margin 損失は合法なほかの行動の中の最大との差で作り、合法な行動が選んだ行動だけの行では損失が 0 になる。Actor の Q ヒント（状態の値、Munchausen の soft 価値、価値の分解の 2 つの値）と、強制のあとの作り直しが、合法な行動で作られる | D6・D9 |
| 11 | 合法でない行動の値が最大の観測で、`max_q` が合法な中の最大になる。lane 0 の合法な行動が 1 つで lane 1 が 2 つのとき、`q_gap` は lane 1 だけで取る。全部の行で合法な行動が 1 つなら `q_gap` は NaN（NaN であれば合格）。policy churn の行動の割合、Noisy probe の行動の変化、UQE の勝率、行動選択の 4 指標、エピソード開始の行動の margin、UQE の margin 比、`action_full_q_margin.[i]`、低い側の risk との不一致、UQE と full Q の argmax の不一致、soft gap も、合法でない行動の値を変えても値が変わらない。UQE の行動ごとの勝率と margin、エピソード開始の行動の margin、`action_full_q_margin.[i]` は、指定した行動が合法でない lane と、合法な行動が指定した行動だけの lane を外して取る。合法な 3 行動の値が [10, 7, 2] で指定した行動が 2 番目なら、エピソード開始の行動の margin は −3 である。policy churn の Q の差の平均は、probe の行 0 の合法な行動が 1 つ・行 1 が 3 つのとき、合法な 4 要素の平均になる。比べる構成は、比べる指標が NaN でない値を出す構成にする（UQE の指標は full Q を持つ構成、Noisy probe は NoisyNet の構成）。前後とも NaN の値は一致とみなさない（`q_gap` の NaN を確かめる項を除く） | D16・D22 |
| 12 | 評価の Runner に、lane 0 の合法な行動が {0, 1} の観測を返すテスト用の Env を渡す。(a) 最初の `DoStep` に行動 2 の強制を渡すと、Reset のあとに `Invalid forced action. lane=0 action=2 is not legal in action_mask.` で止まり、Env の Step の回数と `exp_step` が増えない。(b) 続けて行動 1 の強制を渡すと進み、`forced` が 1 になる。(c) `IsActionLegal(0, 2)` が偽、`IsActionLegal(0, 1)` が真で、Reset の前は「分からない」。(d) mask を出さない Env では、範囲内のどの行動の強制も進み、`IsActionLegal` は「分からない」。(e) `EnsureEnvReset` を 2 回呼んでも Env の Reset は 1 回で、そのあとの `DoStep` でも Reset しない。呼んだあとの `IsActionLegal(0, 2)` は偽である。(f) `IsActionLegal` を何回呼んでも、Env の Reset と Step の回数が変わらない。(g) 範囲外の lane（B）と範囲外の action（A と −1）を渡すと、Reset の前でも後でも止まり、文に lane・action・範囲が入る。(a)〜(c) を DefaultDQN と PPO の Agent で確かめる | D3・D4・D18・D20・D23・D29 |
| 13 | `[rfd0105_ui_keys]` と同じ足場で、Env を 12 のテスト用の Env に替え、Runner の実行体に登録する。評価の Runner を公開の口 `DoStep` で 1 step 進めたあと（状態を作る準備。足場と同じ進め方で、利用者の操作を模す部分ではない）、合法でない行動に当たるキーのイベントを送ると、status bar の 0 番の欄が `Action 2 is not legal now.` になり、`exp_step` が増えない。QValuePanel の合法でない行の、クリックのイベントでも同じ。合法な行動のキーでは、今までどおり `Forced action:` で始まる文が出て進む | D3・D18・D20 |
| 14 | skip の構成で、lane 0 が行動 2 を残り 3 で続けている間に、次の局面の mask が行動 2 を合法でなくすと、その step は lane 0 の新しい判断になり、実行する行動は合法で、長さは skip の方策が選んだ値になる。Replay の判断の窓は、その step の直前で閉じる | D11 |
| 15 | `action_mask` を bind しない DefaultDQN の Agent を、mask を出す Env で組むと、WARN に `input key 'action_mask'` を含む行が出ない。同じ構成で、ほかの bind されない入力キーには、今までどおり出る。bind した構成では、Network の入力になる | D14 |
| 16 | 3 の構成で、`DropKeys` で `action_mask` を Perception から外すと、(a) Greedy が lane 0 で行動 4 を選び（mask が効かない）、行動の aux に `action_mask` が無く、強制のあとの Q ヒントの状態の値と、Actor の指標の `max_q` が全行動の最大になる。(b) lane 1 の mask が全部偽の観測でも Actor は止まらず、打ち切りの lane の mask が全部偽の経験でも止まらない。(c) Env の spec の mask が float32 でも Agent を組める。(d) bool の mask の Env と同じ Agent の評価の Runner で、合法でない行動の強制は 12(a) と同じく止まる。(e) float32 の mask の Env で、評価の Runner に強制を渡すと、mask の dtype の誤りで止まる | D1・D22〜D24・D29 |
| 17 | mask の無い出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 805〜815 行）にそのまま従う。環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）、起動時の `backend.$=backend.@deterministic` と、`backend.deterministic_algorithms`・`backend.cudnn_deterministic` の実効値が true であることの確かめ（実効値は Run の `config/config_data.txt` で見る。[設計 020](../design/020_user_guide_run.jp.md#L378) の 378 行）、learn の step 1,000 までの長さと、件数の条件（`old.counts` の `scalar:37_agent_qtd/01_td_mean` と `scalar:20_eps/10_train_reward` が 1 以上）を満たさないときに step 10,000 まで伸ばして取り直す規則、`src/core/base/testdata/rfd0097/compare_metrics.py` の `exact_match`、付けないオプション（`--allow-lives-values`・`--allow-migrated-edges`）を含む。除くのは `90_perf/`・`91_resource/`・`92_resource/` で始まる tag だけで、どれも実時間と資源の計測で Run ごとに変わる。seed は各環境の出荷の設定の値で、各環境 1 本ずつ比べる。変更の前の exe は、本書の実装を始める時点のコミットから作る | D5・D25 |
| 18 | §9.1 の設計文書と wiki に、§7 の決まりが書かれている。`docs/design` と `docs/wiki` を `action_mask` で引いた当たりのうち、DQN の行動選択か学習を書く行に、mask を使わない、と読める文が残らない | D1〜D30 |
| 19 | bool と int8 の mask を出すテスト用の Env で、FrameStack 4 枚の DefaultDQN を 1 エピソード以上進めると、Actor の履歴から取った束と、Replay の Sample の今の観測と、done でない遷移の次の観測（打ち切りの遷移では、打ち切った観測）の `action_mask` が、Env が出した値と dtype のまま（重なった形 [B, 4, A]）で届く。done の遷移の次の観測は、保証の外なので比べない（P48） | D12 |
| 20 | 13 と同じ足場で、評価の Runner を 1 step も進めずに、合法でない行動に当たるキーのイベントを送ると、status bar の 0 番の欄が `Action 2 is not legal now.` になり、実行体が致命的なエラーにならず、`exp_step` が 0 のままである。続けて合法な行動のキーを送ると進み、Env の Reset の回数は 1 である | D20 |
| 21 | DefaultDQN と Rainbow の Agent の `UpdateFromBatch` に、(a) lane 1 が打ち切り（truncated = 1、done = 0）で次の観測の mask が全部偽の経験を渡すと、Replay に入れる前に ERROR で止まり、例外の文が `No legal action in action_mask.`・`lane=1`・打ち切りの観測であることを含む（6 と同じく前置きは問わない）。Replay の件数は増えない。(b) 同じ観測で done = 1 なら止まらず、次の局面の外的の値は終端の印で消える。(c) 打ち切りの lane の mask に合法な行動があれば止まらない | D21・D26 |
| 22 | (a) 評価の Runner に、lane 1 の done でない観測の mask が全部偽になるテスト用の Env と DefaultDQN の Agent を渡して `DoStep` を呼ぶと、例外の文が、Runner の名前、Env の名前、`actor_key`、`No legal action in action_mask.`、`lane=1` を含む。(b) `SerialTrainRunner` と `PipelineTrainRunner` で、lane 1 が打ち切りで次の観測の mask が全部偽の Env を進めると、例外の文が、Runner の名前、Env の名前、`actor_key`、`No legal action in action_mask.`、`lane=1`、打ち切りの観測であることを含む。(c) `MakeAction` が `probe failure` を投げるテスト用の Actor でも、評価と学習の Runner の例外の文が、同じ前置きと `probe failure` を含む。(d) 12(a) の合法でない強制行動の文には、前置きが付かない。(e) `PipelineTrainRunner` で学習が `last learner failure` を投げると、`Shutdown` の例外の文が同じ前置きと `last learner failure` を含む | D27 |
| 23 | mask を出すテスト用の Env で DefaultDQN の Agent を組むとき、(a) `FrameStack` 4 枚の構成は組める。(b) `Series` で `action_mask` を元の列にし、出す名前を `action_mask`、範囲を −2〜−1（過去の行だけ）にした構成は、組むときに止まり、文に `action_mask` と範囲が入る。(c) mask を出さない Env で、`Series` で別の列から `action_mask` の名前を出した構成は、組むときに止まる。(d) (b) の構成でも、`DropKeys` で `action_mask` を Perception から外せば組める | D28 |
| 24 | 人が確かめる（13 の操作そのもの）。mask を出す Env を Runner で動かし、画面の操作で評価を進めて、lane 0 に合法な行動と合法でない行動が 1 つ以上ずつある局面で止める（どの行動が合法かは、その Env の規則か Evaluation Trace の観測で見る）。そこで合法でない行動のキーを押すと、status bar に `Action <n> is not legal now.` が出て step せず、合法な行動のキーでは進む。QValuePanel の合法でない行のクリックでも同じ。数える場面は、mask を出す Env を Runner で動かせるようになったときである。anet-lab に mask を出す Env が無く（P2）、足すことは §3 の非ゴールなので、その場面が来ないまま実装を終えるときは、24 を未実施として実装の完了の判定から外し、ほかの受入で完了を判定する。未実施の 24 は、実装記録の未決に残し、実装の工程の終わりに起票の候補に出す（mask を出す Env を足す課題がすでにあれば、そこへの追記にする） | D3・D18・D20 |

性能の受入は持たない（§7.10）。D26 の、検査を CPU の観測で行うことは、受入では確かめない（同期の回数は性能の関心で、性能の受入を持たないため）。

## 11. 用語

| 語 | この RFD での意味 |
|---|---|
| 合法な行動 | その局面の `action_mask` が 0 でない値を持つ行動 |
| 合法でない行動 | その局面の `action_mask` が 0 の行動 |
| 次の局面の行動を畳む | 目標を作るとき、次の局面の行動ごとの値から 1 つの値を作ること（max、argmax した行動の値、soft 価値の和） |
| 今の局面の行動を畳む | 損失・優先度・指標のために、今の局面の行動ごとの値から 1 つの値を作ること |
| 最新の行 | 重ねた Perception の行のうち、今の局面のもの（並びの最後） |
| 打ち切りの観測 | truncated で done でない lane の、打ち切った時点の観測（Reset 前の観測）。Actor は受け取らない |

新しい名前（`ReadActionMask`・`ValidateLegal`・`IsActionLegal`・`EnsureEnvReset`、aux の鍵 `action_mask`、文言の `legal`）を語に分けて、用語集で引いた（2026-12-12。大文字と小文字を区別しない語の一致と、カタカナの表記）。

| 語 | 用語集での現れ方 | この RFD での使い方との関係 |
|---|---|---|
| `action`・`mask` | 項目「観測キー」の `action_mask`（合法手マスク） | 観測では同じ鍵である。行動の aux の鍵 `action_mask`（D22）も同じ意味（合法手マスク）で、今の局面の [B, A] だけを持つ |
| `legal` | 項目「NoLegal candidate」（DropMerge の、合法な DROP が無い盤面） | 同じ「合法」の意味で、DropMerge の語とは別の名前である |
| `read`・`validate`・`is`・`ensure` | 現れない | 今ある口（`Validate` など）と同じ使い方である |
| `env`・`reset` | `env` は項目「Env name」「Actor Env contract」などの語、`reset` は項目の説明文（Env の Reset、Reset Layout など）に現れる | `env` は同じ意味（環境）、`reset` は Env の Reset の意味で、画面の Reset Layout とは別である |

避ける語（`_Avoid_`）に当たる名前は無い。用語集に新しい語は足さない。「合法な行動」は、用語集の「合法手」と同じ意味で、行動の語にそろえた言い方である。

## 12. 選ばなかった形（材料）

### 12.1 方策が mask を読む場所（D1）

| | A Perception から読む（採った） | B FrameStack が mask を重ねない | C Forwarder の前から別の引数で渡す |
|---|---|---|---|
| 正常 | 方策は [B, 4, A] を受け取り、最新の行を使う | 方策は [B, A] を受け取る | 方策は観測と mask を別に受け取る |
| 境界 | Rainbow（Perception 無し）は [B, A]。重なった Perception は、DQN が最新の行を取り出してから読む（D19） | FrameStack の設定に鍵の名前を書く。Rainbow と読み方が分かれる | 目標の次の局面を選ぶ経路にも引数が要る |
| 失敗時 | 形が違えば読む口で止まる | 設定を書き忘れると [B, 4, A] が届く | 渡し忘れると黙って効かない |
| 性能 | 変わらない | 変わらない | 変わらない |
| 保守性 | 口が変わらない | 設定と鍵が結び付く | 口が増える |
| 事例 | Tianshou・TorchRL（§2.8） | 見つかっていない | 見つかっていない |

### 12.2 合法な行動が 1 つも無い行（D2）

| 案 | 中身 | 選ばなかった理由 |
|---|---|---|
| 案1（採った） | Actor で止め、学習の側は値 0 | — |
| 案2 | mask を外す（全部合法とみなす。Pgx が Env の側で終端に行う形） | 合法でない行動を黙って選ぶ |
| 案3 | 行動選択では調べず、学習の側は値 0（Tianshou master の形。全部を最小値で埋めた argmax なので、番号 0 の行動を選ぶと読める。原文に書かれていない、コードからの推論） | 合法でない行動を黙って実行する |
| 案4 | Actor と学習の側の両方で止める | 終端の観測の mask が全部 0 の Env（盤のゲームの終局など）で学習が止まる |

### 12.3 合法でない強制行動（D3）

| 案 | 中身 | 選ばなかった理由 |
|---|---|---|
| 案1 | 評価の Runner でだけ止める | 利用者の操作の誤りで Run が止まる |
| 案2（採った） | 画面でも先に調べる 2 段 | — |
| 案3 | そのまま実行する | 合法でない行動が Env へ渡る |
| 案4 | 強制を捨て、方策の行動を実行する | 利用者の操作が黙って無視される |

### 12.4 公開の口（D4）

| 形 | 選ばなかった理由 |
|---|---|
| 評価の Runner が今の mask を丸ごと返す `GetActionMask()` | 表示の印（X2）には使えるが、今は使い手がいない |
| 新しいヘッダ `anet/action_mask.hpp` | 観測キーは `rl.hpp` にあり、機能の公開ヘッダを 1 本に保つ |
| `ReadActionMask` が次元の数で重なりを見分ける形（D4 の最初の草案） | 時間の軸を持つ束（P44）を重なりと取り違え、黙って読み違える（D19） |
| `ReadActionMask` が「重なっているか」を引数で受ける形 | 共通の口が Perception の重なり方を知ることになる（D19） |

### 12.5 細部で選ばなかった形

| 決定 | 選ばなかった形 | 理由 |
|---|---|---|
| D12 | 浮動小数も受ける | `Unscaled` を宣言すると `Normalize` が値を変える（P32） |
| D14 | WARN を残す | 通常の構成で、mask を出す Env では必ず WARN が出る |
| D14 | nn の層で鍵の名前を見て外す | nn の層が rl の鍵を知ることになる（P28） |
| D15 | −∞ で埋める | 選んだ値が畳んだ値に混ざると NaN になる（P9） |

### 12.6 別モデルの検討のあとで選ばなかった形

| 決定 | 選ばなかった形 | 理由 |
|---|---|---|
| D20 | `IsActionLegal` が、Reset の前なら Reset してから答える | 問い合わせが Env の状態を変える |
| D20 | 最初の 1 手だけは Runner で止まることを許す | 画面の操作の誤りで実行体が落ちる（P42） |
| D21 | 打ち切りの観測を調べず、学習の側で値 0 のまま通す | Env の誤りが学習の値に黙って入る |
| D21 | 止めずに WARN を 1 度出す | WARN を見落とすと、誤りが学習の値に入る |
| D27 | Actor が自分の `actor_key` を文に添える | Env の名前を出せず、経験の受入れの検査（Agent）は `actor_key` を持たない。Agent ごとに添える処理が要る |
| D27 | lane だけで、何も添えない | 評価の Runner が複数あると、どれの誤りか分からない |
| D22 | 強制のあとの作り直しが、Forwarder の前の観測から mask を読む | `DropKeys` で切っても、作り直しだけ mask を使い、Agent の中で食い違う（D1） |

### 12.7 レビューのあとで選ばなかった形

| 決定 | 選ばなかった形 | 理由 |
|---|---|---|
| D28 | Perception の `action_mask` の出どころを調べない | 過去の行だけの束や別の列を、合法の印として黙って読む（P46） |
| D28 | 束ねる範囲の終わりが今の行なら、元の列を問わない | 別の列に `action_mask` の名前を付けた束を、合法の印として読む |
| D29 | 浮動小数の mask を 0 でない値で読み替える | Env の契約（§7.1）の誤りを黙って通す |
| D30 | 最小値で埋めたまま全体の argmax を取る | 合法な行動の score が最小値のとき、合法でない行動を選びうる |

## 13. グリルの材料

決定ではない。決定は §5 にある。

開発者の発言:

- 2026-12-12: DQN が観測の action_mask を使っていないことを、課題に起こす（題・事象・影響・対応方針の案を添えた）。
- 2026-12-12: その課題を題材に、RFD を起こす。
- 2026-12-12（グリル）: ゴールと非ゴール、範囲 S1〜S11 は、示した案でよい。
- 2026-12-12（グリル）: Q1 は A でよいと思う。「方策は [B, 4, 5] を受け取り、最新の行 [:, 3] を使う」は、過去の分の mask も Perception には入るが、今の行動選択には最新の mask しか使わないので、[:, 3] で取り出す、という意味か（そうだと答えた）。A でよい。
- 2026-12-12（グリル）: Q2 は、事例をもう少し調べてから決める。調べた結果を見て、案1 にする。
- 2026-12-12（グリル）: Q3 は案2 にする。
- 2026-12-12（グリル）: Q5 は草案どおりにする。細部の一覧は推奨で埋める。
- 2026-12-12（起草のあと）: 別モデルの検討を、Fable で入れる。
- 2026-12-12（別モデルの検討のあと）: Q6（`ReadActionMask` が重なった mask を見分ける方法）は C（rl.hpp の口は [B, A] だけを読み、最新の行は DQN が取り出す）にする。
- 2026-12-12（別モデルの検討のあと）: Q7（Reset の前に合法でない強制行動が来たとき）は (a)（評価の Runner に Reset を済ませる口を足す）にする。
- 2026-12-12（別モデルの検討のあと）: Q8（打ち切りの観測の mask が全部偽のとき）は (a)（経験を受け取るときに調べて止める）にする。
- 2026-12-12（自己点検のあと）: U1（エラーに添えるもの）は B（Runner が、行動選択と経験の受け渡しの例外に、Runner の名前・Env の名前・`actor_key` を添えて投げ直す）にする。
- 2026-12-12（レビューのあと）: 起票の候補 X1・X2 を、両方とも課題に記録する。

AI の案と見立て:

- 細部の一覧の D17 では、エラーに Env の名前を添えるとした。起草で、Actor が Env の名前を受け取らないことが分かった（P29）。U1 で聞き直し、D27 にした。
- Q2 の事例調査（作業ノート §4・§5）で、合法な行動が無い行を調べる実装は見つからなかった。Pgx が Env の側で終端の mask を全部合法にするのは、確率の正規化で 0 で割るのを避けるためで、DQN の目標の値を 0 にする形と目的が同じである。
- Q4（skip の継続中に合法でなくなった行動）は、新しい判断にする形が規約と決定から一意に導けるとして、聞かずに D11 にした。
- 別モデル（Fable）の検討で、論点が 9 件出た。結論への反対は 2 件（`DropKeys` で切っても Agent の中の読み手の全部には効かないこと、`ReadActionMask` が次元の数で重なりを見分けること）。選択に当たる 3 件を Q6〜Q8 として聞き（D19〜D21）、5 件を規約と決定から導いた（D22〜D26）。分位の幅（`dqn_actor.cpp` の 275 行）は行動の軸を畳まないので §2.4 から外し、受入 11 に低い側の risk との不一致を足し、bool と int8 の mask を Replay まで通す受入 19 を足した。前提 P38〜P44 を足した。
- U1 の問いの前に、Runner が Actor の作成の例外を Runner の名前と `actor_key` を添えて投げ直していること（P45）を見つけ、細部の一覧で決めた「Env の名前を添える」を Runner の側で実現する案（B）を推奨にした。
- Fable の見立て: 非ゴールや「変えない」を外しても、もっと単純な案は出ない。D11 は Replay の判断の窓の作りに収まる。
- 最初のレビュー（Claude と Codex）の指摘から、D28〜D30 を規約と決定から導いて足した（開発者には聞いていない）。D28 は D1 の「今の局面の mask を読む」と Fail-Fast、D29 は §7.1 の dtype の決まりと Fail-Fast、D30 はゴール 1 による。

公開ヘッダの草案（D4。開発者が草案どおりと答えた。そのあと、`ReadActionMask` のコメントを D19・D29 で改め、`EnsureEnvReset` を D20 で足し、`IsActionLegal` のコメントを D29 で改めた）:

```cpp
// anet/rl.hpp（namespace anet::rl）ObsKeys の隣
/// 観測の action_mask を、lane ごとの合法な行動の印として読む。
/// 戻り値は [B, A] の bool で、0 でない値を合法とする。鍵が無ければ nullopt。
/// 読むのは Env が出す形 [B, A]（B >= 1、A == action_count >= 1）の bool か整数だけで、
/// action_count が 1 未満、dtype が浮動小数、形が違うときは止める。
/// 重なった Perception の mask は、呼ぶ側が最新の行を取り出してから渡す。
std::optional<torch::Tensor> ReadActionMask(const anet::TensorDict& obs, int64_t action_count);

class ForcedActions {
    // ...
    /// 強制する各行動が action_mask（ReadActionMask の戻り値）で合法かを確かめ、
    /// 合法でなければ lane と行動を添えて止める。
    void ValidateLegal(const torch::Tensor& action_mask) const;
    // ...
};

// anet/trainer.hpp（namespace anet::rl）
class EvalRunner {
    // ...
    /// 今の局面で、lane の action が合法か。lane か action が範囲外なら止める。
    /// 観測に action_mask が無い、または Env をまだ Reset していなければ nullopt（分からない）。
    /// Env の状態を変えない（Reset も Step もしない）。DoStep と同じスレッドから呼ぶ。
    std::optional<bool> IsActionLegal(int64_t lane, int64_t action) const;
    /// Env をまだ Reset していなければ Reset する。済んでいれば何もしない。
    /// DoStep と同じスレッドから呼ぶ。
    void EnsureEnvReset();
    // ...
};
```

使い方: DQN の方策と Learner は、重なった Perception なら最新の行を取り出して `ReadActionMask(latest, A)`、Rainbow は `ReadActionMask(obs, A)`。評価の Runner は Reset のあとに `ReadActionMask(state_.obs, A)` を読んで `forced->ValidateLegal(mask)`。画面は `EnsureEnvReset()` のあと `IsActionLegal(0, action)` を聞き、偽なら status bar に出して戻り、「分からない」なら通す。
