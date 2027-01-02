# 直近の系列の置き場の統一と、直前の行動を Perception に足す部品

> 2026-12-11 改訂（再グリル。2026-12-06〜12-11）。本文を全面に書き直した。直近の系列（観測と行動）の置き場を 1 つのクラスにして、フレーム積層と ReplayBuffer の保存をそこへ載せ替え、直前の行動は、Frame のキーとして保存せずに、置き場の行動の列から取る形にした。2026-10-03 の版の決定 1〜14 の行き先は §5.7 にある。課題 [issue-20261128-29cd97](../management/issues/issue-20261128-29cd97.md)・[issue-20261122-4c0af5](../management/issues/issue-20261122-4c0af5.md)・[issue-20261125-d1dfc6](../management/issues/issue-20261125-d1dfc6.md) を題材に入れた。[RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の D10・D13・D14・D15 と [ADR 0095](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md) を決め直した（§5.2）。同日、別モデルの検討（Opus）で挙がった事実の誤りと契約の抜けを直した（§10.6）。2026-12-12 に、その検討で開発者に聞いた 3 問の答えを反映した（§10.4）。範囲の指定に束での名前を足し（D21・D31）、行動に付く info を置き場に載せ（D9・D46）、LunarLander の、ReplayBuffer が一周したあとの差を受け入れる（D38）。同日、残る未決 2 件（LunarLander で RND を使う Run プロファイルの扱いと、実時間の受入の比べ方）を、推奨の既定で確定事項に移した（D47・D48）。同日、レビューの指摘への対応で、次を足した。公開ヘッダの草案（§10.5）の、開始の印を位置で読む口（`IsHistoryStart`）と、開始の印を渡す口の入力の条件（印の数と、`ReplaceLane` の行の数。§6.2・§6.8）。重ねるキーの指定と、埋める値のエラー（E15〜E17）。置き場が、開始の印の付き方を調べないこと（§6.2）。経験の受入れの依頼では、部品が範囲を答えないこと（§6.4）。次の観測の基準点ごとの、直前の行動の値（D27、§6.5）。ReplayBuffer の保存の、物理スロットで開始の印を読む口の扱いと、保存の中身をログに出す処理が出す行（§6.5）。受入 23 と、受入 16・17 で使う Atari の構成（§7）。同日、範囲外の候補のうち、クラス構成の指針を置く先（U6）を、課題 [issue-20261212-371793](../management/issues/issue-20261212-371793.md) に記録した（§9）。
> 起点: Montezuma の Greedy の止まり方を Evaluation Trace で見た会話（2026-12-03〜04）、本書と関係する課題の範囲を整理した会話（2026-12-06）、再グリル（2026-12-06〜12-12）。
> 基準コード: 2026-12-11 の main（`1e9eab7d`）。本文の行番号はこの時点のもので、実装の入口では、近くのシンボル名で引き直す。
> 関連: [ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)（本書で書いた）、ADR 0095（改める）、[ADR 0094](../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md)・[ADR 0096](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)（一部を改める）。
> 2026-12-06 グリルの材料を足した（末尾の「グリルの材料（2026-12-06）」。Forwarder の部品が共有して見るバッファを本書の対象に加える決定と、そのバッファの作り方についての開発者の案）。本文の仕様は変えていない。
> 2026-12-04 グリルの材料を足した（末尾の「グリルの材料（2026-12-04）」。画像だけの観測に行動を入れる案と、範囲についての開発者の発言）。本文の仕様は変えていない。
> 2026-11-24 再グリルの材料を足した（末尾の「再グリルの材料（2026-11-24）」）。本文の仕様は変えていない。
> 2026-11-17 番号を 921 から 142 へ振り直した（PRD131）。
> 本書は self-contained。実装時は行番号ではなく、近傍のシンボル名で再検索する。
> 改訂: 2026-10-03。配置を Agent 内部に確定し、観測パイプラインのフレーム段として全面的に書き直した。BatchEnv デコレータ案（旧 案 B）と
> その wrap 点（旧 FLAG1）、ActionContext 前提の記述を削除した。NN 統合は現行の `bind` 記法と `bind_concat_dim` に合わせた。

## 1. 問題

### 1.1 直前の行動を観測に足す共通の仕組みが無い

風のように観測に出ない外乱がある環境では、直前の行動が分かると、速度の変化から自分の操作の分を引いて外乱を見積もれる。画面に直前の操作が映らないゲームでも同じである（Montezuma で、押し続けた FIRE では跳び直せないが、画面には直前に FIRE を押していたかが映らない。§10.2）。

今は env ごとに書いている。LunarLander は観測 `vector` の末尾に行動の one-hot を足し（`E1.obs_include_action`）、DropMerge は直前の命令を 3 つの値にして足す（`E1.obs_include_prev_action`）。Env を問わずに使える仕組みは無く、画像だけの観測（Atari の `grid`）には入れられない。

### 1.2 直近の系列を、2 つの場所で、別の形で持つ

観測を重ねるための直近の系列を、行動選択では `FrameStack` の部品が作る Forwarder の中に、Sample では ReplayBuffer の保存に持つ。重ね方の実装も 2 つある（`DictFrameStacker` と、ReplayBuffer の `FindStackStart`・`RingSliceDict`）。エピソードの先頭の埋め方は、2 つの実装がそれぞれ書いている（P28）。直前の行動を足すと、同じ系列の持ち方がもう 1 つ増える。RND の補助学習と PPO の rollout が使う置き場（`LaneTimeTensorStore`）は、さらに別にある（P31）。

### 1.3 Perception の組み立ての決まりが 3 ファイルに分かれている

DQN の Perception を作る Forwarder は、Agent・Actor・Learner が、それぞれ「作る → 補う → 照合する」を書く（課題 d1dfc6）。開始の印を入力に足して除く処理、重ねるキーに軸を補う処理、Learner が Perception の作り手と重ね方を別々の引数で受ける形、依頼の種類の文字列を見て緩める照合がある（P109）。どれも、系列を並びの中と外の 2 か所で持つことから出ている。

### 1.4 2026-10-03 の版が、今のコードに無い部品を前提にしている

2026-10-03 の版は、`ObservationPipeline` のフレーム段として書かれていた。その後、[RFD0161](0161_observation_pipeline_10rfd.md) と RFD0200 が実装され、公開の口は「依頼ごとに Forwarder を作る」形になった（§10.1）。本書は、今の口の上で書き直す。

## 2. ゴールと非ゴール

開発者と合意した（2026-12-06。2026-12-08 に書き直しに合意。G3 の後半と G4 の d1dfc6 は 2026-12-11 に足した）。

### 2.1 ゴール

- **G1**: 直近の系列の置き場を 1 つのクラス（`LaneTimeTensorStore` を広げたもの）にする。Actor の側と ReplayBuffer の保存が、その実体を 1 つずつ持つ。行動選択と Sample で、同じ取り方で束を取り、Forwarder の部品は同じ形の束を受ける。
- **G2**: フレーム積層と ReplayBuffer の保存を、その置き場に載せ替える。挙動は変えない（4 環境・同じ seed の全レコードの一致）。性能は受入で測る（P15）。
- **G3**: DefaultDQN で、離散行動の Env なら Env を問わず、直前の行動を設定で Network の入力に足せる。既定は無効で、無効なら今と同じ挙動である。画像だけの観測でも使える。汎用の部品で、置き場にある列（観測のキーと行動）の過去の範囲も、設定で Perception に足せる。
- **G4**: 題材の課題 4 件（9bd71e・29cd97・4c0af5・d1dfc6。§6.12）が片付く。

### 2.2 非ゴール

| # | 入れないもの | 理由と、本当の制約か |
|---|---|---|
| NG2 | 実験での効果の確かめ（Montezuma で止まりが減るか、成績が上がるか） | 開発者の発言（2026-12-04。P14）。本書の範囲は、実装と機能の確かめまでである。制約ではなく、範囲の選択 |
| NG3 | 連続行動 | 今ある需要が離散行動だけである（P20）。制約ではない。連続行動で使うと、構築のとき ERROR にする（D33） |
| NG4 | Rainbow・MuZero・PPO・ImageCls への展開 | 並びを設定で持つのは DefaultDQN だけである（P1）。Rainbow は同じ ReplayBuffer と Learner を使うので、載せ替えは通るが、直前の行動の設定は持たない。MuZero の Replay は試作で、共有の ReplayBuffer に載せるのは別の仕事である（P58）。制約ではない |
| NG5 | RNN 系の長い系列（[RFD0173](0173_intrinsic_reward_novelty_10rfd.md)）と、LSTM そのもの | 別の関心である。制約ではない。置き場と取り方が塞がないことだけを確かめる（§2.3） |

NG1（置き場の実装の共通化）と NG6（DQN の Perception の組み立ての決まりの集約）は、再グリルの途中で範囲に入れたので外した（D1・D41）。番号は詰めていない。

### 2.3 守る線

- LSTM に対応するとき、置き場のクラスと取り方を作り直さず、列と基準の時刻を足すだけで済む形にする（P42・P48）。
- PPO の rollout と RND の補助学習は、今の使い方のまま動く。

## 3. 範囲

| 入れる仕組み | 効くゴール |
|---|---|
| 置き場のクラスを広げる（上書き、lane ごとの書き込み、開始の印、列への書き込み、あとから足す列、範囲つきの取り出し） | G1・G2 |
| Actor ごとの置き場（以下 LB。観測と行動を持つ）と、行動選択の流れの組み直し | G1・G2 |
| ReplayBuffer の保存の、系列の列（観測・行動）と、行動に付く info の列の載せ替え | G1・G2・G4（4c0af5） |
| Forwarder が、要る系列の範囲を答える口。Forward の種類を 2 つにする | G1・G4（29cd97・d1dfc6） |
| 重ねる設定を、並びの部品の設定へ移す | G1・G4（d1dfc6） |
| 直前の行動の部品（専用）と、系列を取る部品（汎用） | G3・G4（9bd71e） |
| Network の入口で、未行動（−1）を全ゼロの one-hot にする | G3 |
| LunarLander の設定を新しい部品へ移し、env のフラグを消す | G3・G4（9bd71e） |
| 束の spec の照合を 1 つの関数にまとめる | G4（d1dfc6） |

実装は 2 つのステージに分ける（開発者の決定。2026-12-06。P13）。

| ステージ | 変えるもの | 分ける理由 |
|---|---|---|
| 1 | コード（置き場、LB、ReplayBuffer の保存、Forwarder の口、照合）、設定（`frame_stack.*` を部品の設定へ）、文書 | 挙動を変えない載せ替えを、直前の行動を足す前に、4 環境の等価で確かめる |
| 2 | コード（直前の行動の部品、汎用の部品、Network の入口、LunarLander の env）、設定（LunarLander.txt）、文書 | 新しい入力を足す変更を、載せ替えと分けて確かめる |

## 4. 前提

再グリルで示した前提である。P1〜P15 は共通の前提、P16〜P110 は問いに添えた前提、P111〜P115 は起草で、P116〜P127 は別モデルの検討（2026-12-11）で、P128 は残る未決を決めたとき（2026-12-12）に、P129〜P136 はレビューの指摘への対応（2026-12-12）で足した。番号の続きにある括弧は、その前提を添えた問いの名前である。

| # | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | Forwarder の並びを使う本体のコードは DQN 系だけである（`BuildForwarder` の呼び出しは 4 か所） | [default_dqn_agent.cpp:127](../../src/algo/dqn/src/default_dqn_agent.cpp#L127)・600・602 行、[dqn_learner.cpp:1198](../../src/algo/dqn/src/dqn_learner.cpp#L1198) | 済み |
| P2 | 既存部品の働き | 行動選択の履歴は、`FrameStack` の部品が作る Forwarder が Actor ごとに持ち、重ねるキーの観測だけをためる。Actor は、開始の印を鍵として足して渡す | [forwarder.cpp:583](../../src/core/base/src/forwarder.cpp#L583)、[dqn_actor.cpp:1647](../../src/algo/dqn/src/dqn_actor.cpp#L1647) | 済み |
| P3 | 既存部品の働き | Sample の側は、ReplayBuffer が保存から重ね直し、束の spec を自分で答える | [設計文書 150](../design/150_replay_buffer.jp.md) §2.3、[rl.hpp:1042](../../src/core/base/include/anet/rl.hpp#L1042) | 済み |
| P4 | 事実 | ReplayBuffer は、行動の列と step の報酬を既に持つ。Sample が返す行動は標本の 1 つだけで、過去の行動の列は返していない | [replay_buffer_impl.hpp:174](../../src/core/base/src/replay_buffer_impl.hpp#L174)〜176・215 行 | 済み |
| P5 | 事実 | Sample の経路には、先読みと混合（上位エピソード記憶）がかぶさり、Rainbow も同じ ReplayBuffer を使う | [dqn_learner.cpp:1186](../../src/algo/dqn/src/dqn_learner.cpp#L1186)〜1193 行、[rainbow_agent.cpp:75](../../src/algo/dqn/src/rainbow_agent.cpp#L75) | 済み |
| P6 | 過去の判断 | RFD0200 は、開始の印を入力の鍵にし、`FrameStack` を並びの部品のままにし、「重ねるのを並びの外へ出す形」を退けた。本書の置き場は、退けた形を行動まで広げたものに当たる。開き直す理由は、開発者が求めたことと、直前の行動という 2 つ目の使い手が出たことである | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) §5.6、§10.3 | 済み |
| P7 | 過去の判断 | 「部品が、求める入力の spec を申告する形」は RFD0200 が退けた。開発者の案（各 Forwarder に要件を聞く）は、これに近い | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) §5.6（W1） | 済み |
| P8 | 過去の判断 | Perception に何の情報が入るかはアルゴリズムの設定が決め、並びは、どういう形で入るかだけを組む | [RFD0161](0161_observation_pipeline_10rfd.md) の D3 | 済み |
| P9 | 過去の判断 | 重ねる枚数とキーは Agent 全体の 1 か所に書き、束の spec は ReplayBuffer が答える | [ADR 0095](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md) | 済み |
| P10 | 過去の判断 | Actor の出力が、実行された行動である（強制行動を含む） | [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) | 済み |
| P11 | 守る線 | 観測の加工を変えるときは、4 環境・同じ seed・決定的なバックエンドの Run で、全レコードの一致を確かめる。行動選択・Sample・可視化の Perception の出力の spec を同じに保つ | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) §7 の受入 15、[ADR 0096](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md) | 済み |
| P12 | 事実 | env ごとの先行実装（LunarLander、DropMerge）は現用である | [LunarLander.txt:204](../../apps/runner/config/LunarLander.txt#L204)、[DropMerge.txt:166](../../apps/runner/config/DropMerge.txt#L166) | 済み |
| P13 | 過去の判断 | 開発者の決定（2026-12-06）: 29cd97 を本書に入れる。実装は、置き場と載せ替えが先、直前の行動があと。4c0af5 は本書のあとにする（4c0af5 の扱いは、P52 で改まった） | 開発者の発言（2026-12-06）。§10.3 | 済み |
| P14 | 守る線 | 開発者の発言（2026-12-04）: 本書の範囲は、実装と機能の確かめまでである | 開発者の発言（2026-12-04）。§10.2 | 済み |
| P15 | 事実 | 置き場で足す処理の実時間（Sample で行動の列を取り出す分と、行動選択の 1 step の分） | 欠け。分かれ方で決めた（2026-12-06。§9 の U4） | 済み |
| P16 | 事実 | （P15 の扱い）Sample の取り出しは、標本ごとに 1 行ずつ、観測を重ねる範囲を調べて切り出している。行動の列は、同じ範囲をそのまま使える。行動は 1 step あたり整数 1 つである | [replay_buffer_impl.cpp:1238](../../src/core/base/src/replay_buffer_impl.cpp#L1238)・1322〜1376 行 | 対象外 |
| P17 | 事実 | （S1）行動選択の側で要る履歴は、観測の重ねる枚数ぶんと、直前の行動 1 つである。可視化は 1 枚、経験の受入れはためない | [設計文書 135](../design/135_forwarder_and_perception.jp.md) §4.1・§6 | 対象外 |
| P18 | 過去の判断 | （S1）今の口は、Agent が足す情報を Frame のキーとして保存する形を想定して作ってある | [RFD0161](0161_observation_pipeline_10rfd.md) の D2・D39、[RFD0200](0200_forwarder_public_interface_rework_10rfd.md) §10.4 | 対象外 |
| P19 | 事実 | （S1）TorchRL の LastAction は、action を、`"next"` の `last_action` のキーに書き、reset のときは既定値で埋める。そのキーを Replay に保存する構成は、この資料では確かめていない。Acme の OAR と R2D2 系は記憶によるもので、未確認 | [torchrl_survey_2026-11-20.md](../../reports/survey/torchrl_survey_2026-11-20.md) §11.3（605 行）と 227 行 | 対象外 |
| P20 | 事実 | （S1）今ある需要で、観測のほかの系列を使うものは、どれも「直前の 1 つ」である（直前の行動。RFD0173 の案の直前の外的報酬・内的報酬） | [RFD0173](0173_intrinsic_reward_novelty_10rfd.md) の 231 行、本書 §10.2 | 対象外 |
| P21 | 守る線 | 開発者の発言（2026-12-06）: 共有するバッファの案は、具体の要請というより、単純で柔軟な構造の確保が第一の目標である。NGU・LSTM への対応など、今後の拡張を見据える | 開発者の発言（2026-12-06）。§10.4 | 対象外 |
| P22 | 既存部品の働き | `FrameStack` は、4 つの依頼で 4 通りに動く（受入れは通す、行動選択は履歴を使う、可視化は同じ Frame を繰り返す、Sample は通して軸を補う） | [設計文書 135](../design/135_forwarder_and_perception.jp.md) §4.1・§6 | 対象外 |
| P23 | 事実 | 行動選択に渡る状態（`BatchState`）は、観測・終端・打ち切り・開始の印で、報酬を持たない。RND の内的報酬は、経験の受入れで計算する | [rl.hpp:476](../../src/core/base/include/anet/rl.hpp#L476)〜480 行、[設計文書 135](../design/135_forwarder_and_perception.jp.md) §6.3 | 対象外 |
| P24 | 過去の判断 | RFD0200 が「重ねるのを、並びの外へ出す」形を退けた理由は、重ねる位置を設定で書けることを残すためである | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) §5.6（R4） | 対象外 |
| P25 | 事実 | R2D2 は固定長 80 の系列を Replay に入れ、行動時の隠れ状態を保存し、4 フレームの重ねと LSTM を併用する。NGU は 1 フレームと LSTM で、フレームの重ねをやめている | [rnn_family_rl_survey_2026-12-02.md](../../reports/survey/rnn_family_rl_survey_2026-12-02.md) §4.3・§4.9 | 対象外 |
| P26 | 過去の判断 | 開発者の発言（2026-12-06）: 行動選択と Sample の違いは、履歴の元が直近の系列か、ReplayBuffer の標本を基準にした系列かだけ、と考えれば統一できる。標本の時系列で切り出すのは ReplayBuffer の役割に残す | 開発者の発言（2026-12-06）。§10.4 | 対象外 |
| P27 | 事実 | ReplayBuffer の抽出は、obs（時刻 t）、n-step 先の next_obs、TempoRL の skip の終点の 3 か所で、同じ `FindStackStart` と `RingSliceDict` を呼ぶ | [replay_buffer_impl.cpp:715](../../src/core/base/src/replay_buffer_impl.cpp#L715)・753・1335〜1376 行 | 対象外 |
| P28 | 事実 | `DictFrameStacker` は履歴開始の印を持たず、開始の lane の全スロットを今の Frame で塗る。ReplayBuffer は、Push のときの開始の印を履歴開始として保存し、読むときに後ろ向きに探して、開始の Frame の写しで埋める | [stacker.cpp:86](../../src/core/base/src/stacker.cpp#L86)〜93 行、[設計文書 150](../design/150_replay_buffer.jp.md) §2.3 | 対象外 |
| P29 | 事実 | 先読みは、抽選した時点の値を確保し、保存が上書きされても読み直さない | [設計文書 150](../design/150_replay_buffer.jp.md) §2（64 行）、[replay_buffer_impl.cpp:1311](../../src/core/base/src/replay_buffer_impl.cpp#L1311) | 対象外 |
| P30 | 事実 | ReplayBuffer の抽出は標本ごとのループで、まとめて読む形への書き換えは注記にあるだけである。`DictFrameStacker` は lane をまとめて処理する | [replay_buffer_impl.cpp:1300](../../src/core/base/src/replay_buffer_impl.cpp#L1300)・1306 行、[stacker.cpp](../../src/core/base/src/stacker.cpp) | 対象外 |
| P31 | 事実 | `LaneTimeTensorStore` は、lane と時刻の位置の列を渡して読む口（`Gather`）を持ち、古いものからの上書きは持たない。使い手は RND の補助学習と PPO の rollout である | [tensor_store.hpp:15](../../src/core/base/include/anet/tensor_store.hpp#L15)〜35 行、[default_dqn_agent.cpp:220](../../src/algo/dqn/src/default_dqn_agent.cpp#L220)〜221 行、[ppo_learner.hpp:138](../../src/algo/ppo/src/ppo_learner.hpp#L138)〜139 行 | 対象外 |
| P32 | 過去の判断 | 開発者の発言（2026-12-06）: 自分の整理をロバストネス図の記法で描いた（LB と ReplayBuffer が問い合わせを作り、バッファの口にまとめて、Forwarder の入力の生成が読む）。頭の整理用である | 開発者の発言（2026-12-06）。§10.4 | 対象外 |
| P33 | 事実 | `Actor::MakeAction` は毎 step、観測に開始の印を足して Forwarder に渡す。経験の受入れは、現在と次の観測を Frame にして ReplayBuffer に渡す。重ねる枚数とキーは、Agent が設定から決めて、ReplayBuffer と各 Forwarder の依頼に渡す | [設計文書 135](../design/135_forwarder_and_perception.jp.md)（191・218・220 行）、[設計文書 150](../design/150_replay_buffer.jp.md) §2.3（76 行） | 対象外 |
| P34 | 過去の判断 | 開発者の発言（2026-12-07）: 仮の線引き（持ち主が束を作るまで、Forwarder は束から先）で、図を描き進めてよい | 開発者の発言（2026-12-07）。§10.4 | 対象外 |
| P35 | 事実 | 基準の設定の並びは、`FrameStack` が先、`Normalize` があとである。RFD0200 の D13 は、並べ方の自由を「移せない制約ではなく、並べ方の自由を選んだ」と書き、重ねるのを並びの外へ出せば Forward の種類は 2 つで済むとも書く | [agent.txt:194](../../apps/runner/config/agent.txt#L194)〜197・343 行、[RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の 164・213 行 | 対象外 |
| P36 | 過去の判断 | 開発者の発言（2026-12-07）: 3 枚の図（§6.9）は、現状の想定の図としてよい。置き場が 2 種（ReplayBuffer と LB）、それぞれに入れる側と出す側、Forwarder は共通で 1 つ、という整理は最小か | 開発者の発言（2026-12-07）。§10.4 | 対象外 |
| P37 | 事実 | Trainer は、観測と開始の印を `Actor::MakeAction` に渡し、env を進めたあと、同じ状態・Actor が返した行動の情報・報酬・次の状態を経験に組んで、Learner に渡す。`Actor` の口に、step の結果を受ける口は無い | [trainer.cpp:570](../../src/core/base/src/trainer.cpp#L570)・603〜609 行、[rl.hpp:796](../../src/core/base/include/anet/rl.hpp#L796)〜810 行 | 対象外 |
| P38 | 過去の判断 | 開発者の発言（2026-12-07）: 入れる道を 1 本にする形は、材料として RFD に残し、先へ進む | 開発者の発言（2026-12-07）。§10.4 | 対象外 |
| P39 | 過去の判断 | 開発者の決定（2026-12-07）: 合意した図のとおり作る（S1 は A） | 開発者の発言（2026-12-07）。§10.4 | 対象外 |
| P40 | 事実 | （S2）TorchRL の CatFrames は、1 つのクラスが 2 通りの作りを持つ（環境側は step ごとにずらすバッファ、Replay 側は切り出した遷移から重ね直す）。両側の定義をそろえるのは利用者である。Dopamine は記憶によるもので、未確認 | [torchrl_survey_2026-11-20.md](../../reports/survey/torchrl_survey_2026-11-20.md) §3.3 | 対象外 |
| P41 | 事実 | （S2）取り方の今の実装は 2 つで、どちらも置き場所は 1 か所である。`DictFrameStacker` を使うのは forwarder.cpp 631 行だけ（検索語は表の下の K1、範囲 src/、25 件・5 ファイル。残りは定義、テスト、前方宣言）。`FindStackStart` と `RingSliceDict(` は replay_buffer_impl.cpp だけにある（同じ範囲で 9 件）。抽出（`ExtractSamples`）は 1 つで、MuZero の unroll も同じループで扱う | [forwarder.cpp:631](../../src/core/base/src/forwarder.cpp#L631)、[replay_buffer_impl.cpp:753](../../src/core/base/src/replay_buffer_impl.cpp#L753)〜771・1238・1285・1322 行 | 対象外 |
| P42 | 守る線 | 開発者の発言（2026-12-08）: 近く LSTM に対応する。本書で作る仕組みは、そこでそのまま通用する形にする | 開発者の発言（2026-12-08）。§10.4 | 対象外 |
| P43 | 事実 | 評価の Runner は、行動選択と env の step だけを行い、Learner を呼ばない。評価の Actor は ReplayBuffer を持たない | [trainer.cpp:275](../../src/core/base/src/trainer.cpp#L275)〜306 行 | 対象外 |
| P44 | 事実 | ReplayBuffer の受け口（`Push`）は、現在の状態・行動・報酬・次の状態がそろった遷移を 1 回で受ける。Pipeline の Train では、時刻 t の行動選択の時点で ReplayBuffer にあるのは 2 つ前の行までで、Serial の Train は 1 つ前の行までである。先読みが動いている間は、Push が遅れる | [rl.hpp:668](../../src/core/base/include/anet/rl.hpp#L668)〜672 行、[replay_buffer_impl.cpp:1484](../../src/core/base/src/replay_buffer_impl.cpp#L1484)〜1547・2533〜2549 行、[trainer.cpp:570](../../src/core/base/src/trainer.cpp#L570)・609・727・737〜739 行 | 対象外 |
| P45 | 事実 | ReplayBuffer の Push は排他のロック、Sample は共有のロックを取る。保存の device は、Actor と別に指定する | [replay_buffer_impl.cpp:1488](../../src/core/base/src/replay_buffer_impl.cpp#L1488)・1906 行、[replay_buffer.hpp:117](../../src/core/base/include/anet/replay_buffer.hpp#L117) | 対象外 |
| P46 | 事実 | ReplayBuffer の保存（`ReplayExperienceStorage`）の列は、系列の列（キーごとの観測、行動に付く info、行動、履歴開始の印）と、学習だけが使う列（n-step の収益、終端、実際の n、step ごとの報酬と印）に分かれる | [replay_buffer_impl.hpp:207](../../src/core/base/src/replay_buffer_impl.hpp#L207)〜220 行、[replay_buffer_impl.cpp:461](../../src/core/base/src/replay_buffer_impl.cpp#L461)〜543 行 | 対象外 |
| P47 | 事実 | 公開実装はどれも、lane ごとに隠れ状態を 1 行ずつ持ち、エピソードの境で 0 に戻す。R2D2 は、長さ 80・重なり 40 の系列を Replay に入れ、エピソードの境はまたがない。recurrent PPO は、rollout の先頭の状態を保存して、順に計算し直す | [rnn_family_rl_survey_2026-12-02.md](../../reports/survey/rnn_family_rl_survey_2026-12-02.md) §4.3・§4.5・§5.1・§5.2 | 対象外 |
| P48 | 守る線 | 開発者の発言（2026-12-08）: LSTM に対応するときに、バッファの構造を考え直して実装を大きく直すことは避ける。延長線上で対応できるようにしておく | 開発者の発言（2026-12-08）。§10.4 | 対象外 |
| P49 | 守る線 | 開発者の発言（2026-12-08）: 実装を共有して、実体で使い分けたい。設定に応じて中の構成が変わっても、構築は Builder が、振る舞いは口が吸収する | 開発者の発言（2026-12-08）。§10.4 | 対象外 |
| P50 | 過去の判断 | `LaneTimeTensorStore` は、キーごとの列を最初の書き込みで確保し、全 lane に 1 行ずつ足し、位置の列でまとめて読む。上限を超えると ERROR で、上書き、lane ごとの書き込み、履歴開始の印は持たない。[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md) §8.5 は、上書きを「載せ替えのときに、作るときに選ぶ形で足す」とし、ReplayBuffer の保存の載せ替えで足す操作と、外に残るもの（ダミーの slot、世代つきの key、抽出できる範囲の管理、PER、積層と n-step の範囲）を表にしている | [RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md) §8.5、[tensor_store.cpp:15](../../src/core/base/src/tensor_store.cpp#L15)〜96 行 | 対象外 |
| P51 | 事実 | ReplayBuffer の保存の系列の列を読む口（`GetObs()`・`GetInfo()`・`GetActions()`・`IsHistoryStart(`）の呼び出しは、replay_buffer_impl.cpp に 15 行ある（範囲 src/ のテスト以外。定義の 1 行を除く）。保存は、lane ごとに書き込み位置を持つ（終端の行を lane 1 つにだけ足すため） | [replay_buffer_impl.cpp:499](../../src/core/base/src/replay_buffer_impl.cpp#L499)〜543・616〜622 行、[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md) §5.6 | 対象外 |
| P52 | 過去の判断 | 開発者の決定（2026-12-08）: ReplayBuffer の保存が持つ系列の列を、本書で、LB と同じ置き場のクラスの実体に置き換える（S2 は W）。課題 4c0af5 が題材に入る | 開発者の発言（2026-12-08）。§10.4 | 対象外 |
| P53 | 事実 | 同じ構造を、行動選択と学習の両側で同じ読み方で読む作りは、RLlib の新しい API と、MuZero の公開擬似コードにある。Stable-Baselines3、Tianshou、TorchRL の CatFrames は、両側が別々に持つ。lane × 時間の tensor の置き場を両側で共有する事例は、見つけていない | [recent_history_and_replay_storage.md](../../reports/notes/recent_history_and_replay_storage.md)（2026-12-08 に web で確認。RLlib のソースは未確認） | 対象外 |
| P54 | 過去の判断 | 開発者の発言（2026-12-08）: ゴールと非ゴールの書き直しはよい。2 つの実体のどちらを渡すかで使い分ける、という理解でよいか | 開発者の発言（2026-12-08）。§10.4 | 対象外 |
| P55 | 事実 | Forwarder の口は、TensorDict を受けて TensorDict を返す。Sample では、Learner が、今の観測と n-step 先の観測を、同じ並びに 1 回ずつ渡す。TempoRL の skip の終点の観測も、同じ並びに渡す | [forwarder.hpp:49](../../src/core/base/include/anet/forwarder.hpp#L49)、[dqn_learner.cpp:1209](../../src/algo/dqn/src/dqn_learner.cpp#L1209)〜1219・2808 行 | 対象外 |
| P56 | 過去の判断 | 開発者の発言（2026-12-08）: 範囲の指定は、枚数とずらしより、前後の step 数のほうが分かりやすい。Perception を作るための口（基準点から、その前後の範囲で、特定のデータを取る）は、LB と ReplayBuffer で共有にする。口が別なら、統合とは言えない | 開発者の発言（2026-12-08）。§10.4 | 対象外 |
| P57 | 事実 | 先読みのワーカーは、中の ReplayBuffer の `Sample` を呼び、続けて device への転送を行う。基底の `Sample` を呼ぶのは 4 行である（検索語 `->Sample(` と `.Sample(`、範囲 src/ のテスト以外、当たった 12 行のうち）。MuZero は自前の Replay を持つ | [replay_buffer_impl.cpp:2429](../../src/core/base/src/replay_buffer_impl.cpp#L2429)〜2436・2689・2787 行、[dqn_learner.cpp:1993](../../src/algo/dqn/src/dqn_learner.cpp#L1993)、[muzero_rb.hpp:128](../../src/algo/muzero/src/muzero_rb.hpp#L128) | 対象外 |
| P58 | 守る線 | 開発者の発言（2026-12-09）: MuZero の独自の Replay は試作ゆえで、ちゃんと実装するときは、共有の ReplayBuffer を使えるようにする。帰結: 共有の ReplayBuffer の口は、MuZero を使い手として外さずに見る | 開発者の発言（2026-12-09）。§10.4 | 対象外 |
| P59 | 過去の判断 | 開発者の発言（2026-12-09）: 学習用のバッチを作る手順の受け持ち（T1）に答える前に、保守性の良いクラス構成の組み方を整理したい。一般論を含めて分析し、フレームワーク全体の設計指針に上げたい | 開発者の発言（2026-12-09）。§10.4 | 対象外 |
| P60 | 事実 | Sample 用の Forwarder の構築は 1 か所、呼び出しは 4 行である（検索語 `sample_perception_`、範囲 dqn_learner.cpp、当たった 10 行のうち）。標準の部品は、どれも学習するパラメータを持たない。`running` の正規化の統計は、経験の受入れが書き、学習・probe・可視化・Actor が読む | [dqn_learner.cpp:1196](../../src/algo/dqn/src/dqn_learner.cpp#L1196)〜1200・1215・1216・1229・2808 行、[設計文書 135](../design/135_forwarder_and_perception.jp.md) §4.1・§7.2 | 対象外 |
| P61 | 過去の判断 | [ADR 0101](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md) は、上位エピソード記憶を、混ぜる包みにした。[ADR 0084](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md) は、ReplayBuffer には加工前の Frame を入れて、読む側が同じ並びを当てるとした | [ADR 0101](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md)、[ADR 0084](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md) | 対象外 |
| P62 | 事実 | PyTorch の DataLoader は、データの置き場・番号の引き方・まとめ方を別々の部品として受け取り、反復子の後ろで順に呼ぶ。TorchRL の ReplayBuffer に付けた Transform は sample で働く | [batch_assembly_ownership.md](../../reports/notes/batch_assembly_ownership.md)（PyTorch は 2026-12-09 に web で確認。Keras と設計の一般論は未確認） | 対象外 |
| P63 | 過去の判断 | 開発者の発言（2026-12-09）: 保守性・拡張性・可読性を保つクラス設計の考え方のサーベイを、キューに入れる | 開発者の発言（2026-12-09）。§10.4 | 対象外 |
| P64 | 過去の判断 | 開発者の発言（2026-12-10）: サーベイをした。結果を吟味して、改めて案を出してほしい | 開発者の発言（2026-12-10）。§10.4 | 対象外 |
| P65 | 事実 | サーベイの要点: 「同じロック・スレッド・時機・device」は、口をまとめる範囲の基準にならない。使う側の判断は、構築のときに選べば足りるものと、呼ぶたびの判断に分ける。原則は判断の目安として書かれており、実証研究は指針の文言を直接には裏付けない | [class_design_principles_survey_2026-12-09.md](../../reports/survey/class_design_principles_survey_2026-12-09.md) の 10・11 章（サーベイを回した側の整理） | 対象外 |
| P66 | 事実 | Replay の `Sample` は、保存の共有ロックを取ったまま、抽選から取り出しまでを行う。共有の Replay の `Sample` を呼ぶ Learner は 1 クラスで、Sample 用の Forwarder を持つのも同じクラスだけである（検索語は表の下の K2、範囲 src/、29 行・7 ファイル）。組み立ては Learner の構築の中にある | [replay_buffer_impl.cpp:1900](../../src/core/base/src/replay_buffer_impl.cpp#L1900)〜1912 行、[dqn_learner.cpp:1186](../../src/algo/dqn/src/dqn_learner.cpp#L1186)〜1200・1993 行 | 対象外 |
| P67 | 事実 | 抽選の方式やまとめ方の差し替えは、構築時の引数で行い、学習の側は 1 つの口を呼ぶ形が多い（PyTorch の DataLoader、TorchRL、Stable-Baselines3）。device への転送の置き場所は、ライブラリで割れる | [class_design_principles_survey_2026-12-09.md](../../reports/survey/class_design_principles_survey_2026-12-09.md) の 6.2 節・11.3.2 節 | 対象外 |
| P68 | 事実 | サーベイが挙げる規則: ロックは、守るデータと一緒に定義する。ロックを持ったまま、差し込まれたコードを呼ばない。使う側が並べた複数の呼び出しは、部品の中のロックでは守られない | [class_design_principles_survey_2026-12-09.md](../../reports/survey/class_design_principles_survey_2026-12-09.md) の 4.4 節・4.10 節（Java Concurrency in Practice は二次資料による、とサーベイにある） | 対象外 |
| P69 | 事実 | （T2）重ねる設定を書く所は 2 か所である。枚数とキーは `frame_stack.*`、重ねる位置は `perception.structure` の中の `stack`。Agent の `ResolveReplayFrameStack` が設定を解き、Actor 向けの依頼、可視化の依頼、Learner へ配る | [agent.txt:194](../../apps/runner/config/agent.txt#L194)〜197 行、[default_dqn_agent.cpp:86](../../src/algo/dqn/src/default_dqn_agent.cpp#L86)〜118・125・603・741 行 | 対象外 |
| P70 | 事実 | （T2）部品の口（`ForwarderModule`）は、種類の検査と `CreateForwarder` だけで、要る入力を答える口は無い。Forwarder は、実際に入れるものの spec を渡して作る | [forwarder.hpp:88](../../src/core/base/include/anet/forwarder.hpp#L88)〜89・101〜107 行 | 対象外 |
| P71 | 過去の判断 | （T2）RFD0200 の D15 は、重ねる枚数とキーを Agent 全体の 1 か所に書くとした。退けた形 W1（部品が、求める入力の spec を申告する）の理由は、実際に入れるものの spec を渡すほうが筋で、申告の仕組みが増えることである | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の 166・210 行 | 対象外 |
| P72 | 事実 | （T2。AI の整理）範囲の指定には、Perception の部品が使う分と、学習則が決める分（LSTM の学習の系列など。範囲外）がある。n-step 先と skip の終点は、基準点の側で、今と同じく Replay と Learner の設定が決める | §6.4 | 対象外 |
| P73 | 事実 | （T2）`frame_stack.count`・`frame_stack.keys` を書いているのは、apps の 7 ファイル・20 行である（設定ファイル 4 本で 13 行、並びの bat 3 本で 7 行。検索語は表の下の K3、範囲 apps と data の追跡されているファイル） | 検索（2026-12-10） | 対象外 |
| P74 | 過去の判断 | （T2）ADR 0095 が、重ねる設定を Agent 全体に置いた理由は 2 つである。重ね方は、行動選択と ReplayBuffer の両方が使う情報で、1 つの部品の性質ではないこと。束を作るのは ReplayBuffer なのに、並びが重ね方を答えると、重ね方だけがデータと逆の向きに流れること | [ADR 0095](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md) | 対象外 |
| P75 | 事実 | （T2）Agent は、Builder を作り、1 フレームの spec から取り込み用と可視化用の Forwarder を作り、行動選択用を試しに作って出力の spec を比べ、Learner を作る。Learner の構築の中で ReplayBuffer を作り、ReplayBuffer が答えた束の spec で、Sample 用の Forwarder を作る | [default_dqn_agent.cpp:596](../../src/algo/dqn/src/default_dqn_agent.cpp#L596)〜609・736・961 行、[dqn_learner.cpp:1131](../../src/algo/dqn/src/dqn_learner.cpp#L1131)〜1133・1195 行 | 対象外 |
| P76 | 事実 | （T2。AI の整理）今は、`FrameStack` の部品と ReplayBuffer の 2 つが重ね、Agent は、枚数とキーをこの 2 つへ配る。載せ替えのあとは、LB と ReplayBuffer の置き場が重ねる。Rainbow は、Learner に重ねる設定を渡していない | [rainbow_agent.cpp:75](../../src/algo/dqn/src/rainbow_agent.cpp#L75)〜77 行、[dqn_assembler.hpp:63](../../src/algo/dqn/src/dqn_assembler.hpp#L63) | 対象外 |
| P77 | 過去の判断 | （T2）RFD0200 の作り直しの動機は、RL に依らない層に RL の概念が入っていたこと、どの依頼の spec かが口から読めなかったこと、重ね方がデータと逆の向きに流れていたことである。当時の開発者の発言: 実際に入る形に従った spec を入れるべき（D10）。ReplayBuffer が主で Forwarder は従（D14）。重ねる数は Actor と Learner の両方で共有する情報なので、Agent 全体の設定が正本（D15）。出来た製品の側に聞くほうがよい（D22） | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) §1.2・§1.4・§1.5・§5.6・§10.1 | 対象外 |
| P78 | 事実 | （T2）`FrameStack` の部品は、Sample 用では、既に重ねた軸を持って届いたキーをそのまま通す。行動選択用では、自分の履歴で重ねる | [forwarder.cpp:583](../../src/core/base/src/forwarder.cpp#L583)〜639・654〜668 行 | 対象外 |
| P79 | 事実 | （T2）Agent から Learner へ重ねる設定を渡す引数は、Learner の構築 5 か所にある。`frame_stack` を含む行は、DQN の 6 ファイルで 40 行である（検索語 `frame_stack`） | [dqn_learner.cpp:251](../../src/algo/dqn/src/dqn_learner.cpp#L251)・2504・2749・3313・3343 行 | 対象外 |
| P80 | 事実 | （T2）記憶による事例（手元の資料には無い。検索語は表の下の K4、範囲 reports と docs/wiki、0 件）: RLlib の旧い API は、モデルと方策の実体が、要る列とずらす幅を答え、経験を集める側が合わせる | 欠け。前提なしで決めた（記憶による事例で、確かめていない） | 対象外 |
| P81 | 過去の判断 | 開発者の発言（2026-12-10）: 設定の書き方の最初からのイメージは、部品の設定に書く形である。実際に動く実体に仕様を聞く、という形が直感に合う | 開発者の発言（2026-12-10）。§10.4 | 対象外 |
| P82 | 過去の判断 | 開発者の発言（2026-12-11）: Agent が EnvSpec を上流の情報として初期化を行うのと同じく、ReplayBuffer にとっての上流は Forwarder なので、Forwarder から定義を聞いて動くのがよい。Forwarder は、今後も広げていく。この形で一旦進めたい | 開発者の発言（2026-12-11）。§10.4 | 対象外 |
| P83 | 事実 | （T3）報酬は、env を進めたあと、経験に組んで Learner に渡すだけで、Actor には渡らない | [trainer.cpp:570](../../src/core/base/src/trainer.cpp#L570)・603〜609 行、[rl.hpp:668](../../src/core/base/include/anet/rl.hpp#L668)〜672・801 行 | 対象外 |
| P84 | 事実 | （T3）RFD0173（暫定）の基準案は、Q への条件付けに、観測の特徴、方策の番号の one-hot、直前の行動、直前の外的報酬・内的報酬を使う | [RFD0173](0173_intrinsic_reward_novelty_10rfd.md) の 231 行 | 対象外 |
| P85 | 事実 | （T3。AI の整理）置き場と範囲の型は、キーを選ばない。部品が、置き場に無いキーを求めると、置き場を作るときに ERROR になる | §5.1 の D6、§5.2 の D21 | 対象外 |
| P86 | 事実 | （T6）今の公開ヘッダは、`Forwarder`（`Forward` だけ）と、それを広げた `SpecForwarder`（入力と出力の spec を答える）の 2 つで、`BuildForwarder` は `SpecForwarder` を返す。依頼の種類は 4 つ | [forwarder.hpp:47](../../src/core/base/include/anet/forwarder.hpp#L47)〜59・87〜88・139〜142 行 | 対象外 |
| P87 | 過去の判断 | 開発者の発言（2026-11-22）: 共通の口は、名前のとおりの最小の口にし、追加の能力は、広げた別の型に分ける | [RFD0161](0161_observation_pipeline_10rfd.md) の 889 行 | 対象外 |
| P88 | 事実 | エピソードの先頭では、今は、開始の 1 枚を繰り返して重ねる。可視化は、1 枚を枚数ぶん並べる。2 つは同じ形（開始直後の束）である | [stacker.cpp:78](../../src/core/base/src/stacker.cpp#L78)・90〜92 行、[forwarder.cpp:694](../../src/core/base/src/forwarder.cpp#L694)〜703 行 | 対象外 |
| P89 | 事実 | `MakeAction` に渡る `BatchState` は、obs・done・truncated・episode_start を持つ | [rl.hpp:476](../../src/core/base/include/anet/rl.hpp#L476)〜480 行 | 対象外 |
| P90 | 事実 | 置き場の今の口は `Append`・`Gather`・`GetAll`・`Clear` である。重ねるキーの「すべて」は、観測の Frame の spec のキーを指す | [tensor_store.hpp:15](../../src/core/base/include/anet/tensor_store.hpp#L15)〜35 行、[default_dqn_agent.cpp:94](../../src/algo/dqn/src/default_dqn_agent.cpp#L94)〜97 行 | 対象外 |
| P91 | 事実 | （T6）`SpecForwarder` を実装するクラスは 4 つ、`Forwarder` だけを実装するのは `Network` である。載せ替えたあとは、経験の受入れが 1 件、束から作る依頼が 3 件になり、範囲を答える必要があるのは、並びをまとめるクラス 1 つである（検索の範囲は src の .cpp と .hpp、テストを除く。2026-12-11） | [forwarder.cpp:274](../../src/core/base/src/forwarder.cpp#L274)・292・554 行、[dqn_learner.cpp:72](../../src/algo/dqn/src/dqn_learner.cpp#L72)、[nn.hpp:204](../../src/core/base/include/anet/nn.hpp#L204) | 対象外 |
| P92 | 事実 | （T7）Network の入口は、離散の spec を持つ入力を one-hot にする。番号は 0 以上を前提にしている（`torch::one_hot` は負の番号を受けない。記憶による） | [nn_impl.cpp:1201](../../src/core/base/src/nn_impl.cpp#L1201)〜1204 行 | 対象外 |
| P93 | 事実 | （T7）Network の `bind` は、複数の入力を `bind_concat_dim` の軸で連結する。Atari の Network の設定は、素材の連鎖で入れ替えていて、Run プロファイルの側から書いても素材の適用で戻る | [設計文書 130](../design/130_neural_networks.jp.md) の 97〜104 行、[Atari.txt:760](../../apps/runner/config/Atari.txt#L760) のコメント | 対象外 |
| P94 | 事実 | （T7）env の側の先行実装は 2 つである。LunarLander は `vector` に行動の one-hot を連結する。DropMerge は、3 つの値を `vector` の末尾に足す | [LunarLander.txt:204](../../apps/runner/config/LunarLander.txt#L204)、[DropMerge.txt:166](../../apps/runner/config/DropMerge.txt#L166)、[DropMergeEnv.cpp:1302](../../src/env/dropmerge/src/DropMergeEnv.cpp#L1302)〜1310 行 | 対象外 |
| P95 | 過去の判断 | （T7）2026-10-03 の版の決定 2 は、別の観測キーに one-hot（float32）を足し、`vector` へ連結しない。開発者の発言（2026-11-24）: 行動も入力に入れておき、連結する部品を並びに入れると、Perception に混ぜられる | §5.7、§10.1 | 対象外 |
| P96 | 事実 | （T7）TorchRL の LastAction は、行動を別のキーにそのまま写し、reset のときは既定値で埋める。one-hot にはしない。Agent57 は、直前の外的・内的報酬と行動を入力に含める（Network のどこに入れるかは、この資料では確かめていない） | [torchrl_survey_2026-11-20.md](../../reports/survey/torchrl_survey_2026-11-20.md) の 227・603〜605 行、[rnn_family_rl_survey_2026-12-02.md](../../reports/survey/rnn_family_rl_survey_2026-12-02.md) §4.4 | 対象外 |
| P97 | 事実 | （T7）spec が離散かどうかは、クラス数が 1 以上かで決まる。今、離散の spec を持つ観測は、DropMerge の盤面である（検索語 `num_classes\s*=`、範囲 src/env のテストを除く .cpp と .hpp、8 件） | [common.hpp:136](../../src/core/base/include/anet/common.hpp#L136)、[DropMergeEnv.cpp:269](../../src/env/dropmerge/src/DropMergeEnv.cpp#L269)〜274 行 | 対象外 |
| P98 | 事実 | （T7）LunarLander の env は、reset 直後の未行動を −1 で持ち、one-hot の欄は全ゼロになる。DropMerge の env も、未行動を −1 で持つ | [LunarLanderEnv.cpp:649](../../src/env/lunarlander/src/LunarLanderEnv.cpp#L649)・822〜825 行、[DropMergeEnv.cpp:429](../../src/env/dropmerge/src/DropMergeEnv.cpp#L429) | 対象外 |
| P99 | 事実 | （T7。2026-12-11 に直した）今の正規化の部品は、入力の spec のうち、スケールをそろえていない（Unscaled）、浮動小数の、離散でないキーを対象にする。観測の Frame のキーかどうかでは選ばない。`running` の統計は、経験の受入れで見たキーにしか無く、統計の無いキーが届くと、構築のとき ERROR にする | [forwarder.cpp:536](../../src/core/base/src/forwarder.cpp#L536)〜549・804〜810 行 | 対象外 |
| P100 | 用語 | 用語集は、Perception を「Agent が、Observation と自分の持つ関連情報（直前の行動など）から作る、Network へ渡す入力」と定めている。Network の入口は、spec を見て、離散の値を one-hot に、8 bit の整数を 255 で割った float に変えている | [CONTEXT.md](../../CONTEXT.md) の「Perception」、[nn_impl.cpp:1201](../../src/core/base/src/nn_impl.cpp#L1201)〜1204・1238〜1243 行 | 対象外 |
| P101 | 事実 | （T8）今の設定は、`perception.structure ?= stack > norm`、`perception.block.[stack].type ?= FrameStack`、`frame_stack.count ?= 4`、`frame_stack.keys.mode ?= all` と、`perception.block.[norm].*` である。部品の型は 4 つ | [agent.txt:194](../../apps/runner/config/agent.txt#L194)〜197・343 行、[forwarder.cpp:87](../../src/core/base/src/forwarder.cpp#L87)〜90 行 | 対象外 |
| P102 | 事実 | Network は、入力の spec にあって、どの branch の `bind` にも書かれないキーを、WARN を 1 回出して使わない | [nn_impl.cpp:1808](../../src/core/base/src/nn_impl.cpp#L1808)〜1821 行 | 対象外 |
| P103 | 事実 | Network の `bind` の連結は、次元の数が少ない入力だけ、間の軸を足して広げる。次元の数が同じで、間の軸の長さが違う入力は、そろえない（読んだ結果で、動かしていない） | [nn_impl.cpp:1345](../../src/core/base/src/nn_impl.cpp#L1345)〜1386 行 | 対象外 |
| P104 | 事実 | LunarLander の今の入れ方: env が、直前の行動の one-hot 4 つを、観測 `vector`（8 次元）の末尾に足す。既定の設定で有効。重ねる枚数は 4、Network は `bind = vector`。LunarLander.txt に正規化の設定は無く、既定は `mode = none`。RND のプロファイルは `bind = vector` | [LunarLanderEnv.cpp:59](../../src/env/lunarlander/src/LunarLanderEnv.cpp#L59)・67〜71・822〜825 行、[LunarLander.txt:50](../../apps/runner/config/LunarLander.txt#L50)・204・280・374 行、[agent.txt:344](../../apps/runner/config/agent.txt#L344) | 対象外 |
| P105 | 事実 | DropMerge の今の入れ方: env が、直前の命令を、有効か・NOOP か・DROP の列の位置の 3 つの値にして `vector` の末尾に足し、盤面の上の行に印を付ける | [DropMerge.txt:166](../../apps/runner/config/DropMerge.txt#L166)〜167 行、[DropMergeEnv.cpp:1302](../../src/env/dropmerge/src/DropMergeEnv.cpp#L1302)〜1310 行 | 対象外 |
| P106 | 事実 | `obs_include_action` で src・apps・docs/design・docs/wiki を検索した結果（exe と pdb を除く）は、env の 3 ファイル、LunarLander.txt、利用者ガイド 2 ファイル、テスト用のデータ 5 ファイル、wiki 6 ファイルである。docs/memo と docs/experiments は検索していない | 検索（2026-12-11） | 対象外 |
| P107 | 過去の判断 | 2026-10-03 の版の決定 13（env の側のフラグと併用しない。エラーにはしない）と、確認したい点 4・5（等価の確かめを合否に含めるか。LunarLander を移して env のフラグを消すか） | §5.7 | 対象外 |
| P108 | 事実 | LunarLander の Env を使う設定ファイルは、LunarLander.txt と LunarLander_cpu.txt の 2 つである。`obs_include_action` を含むテスト用のデータ 5 ファイルのうち、rfd0072 の 2 つは、決まった commit の設定を解いた結果を固めた基準、rfd0092 の 3 つは、過去の Run の設定の控えである。rfd0072 の 2 つ（`lunarlander-default.json`・`lunarlander-repro.json`）は、`frame_stack.` の行も持つ（各 6 行。`obs_include_action` は各 4 行）。rfd0092 の 3 つは、`frame_stack.` の行を持たない | [config_baseline_test.cpp:171](../../src/core/base/src/config_baseline_test.cpp#L171)〜189 行、検索（2026-12-11。`frame_stack.` の行は 2026-12-12） | 対象外 |
| P109 | 事実 | d1dfc6 の事象の今の位置: 開始の印を足す・名前の衝突を調べる（default_dqn_agent.cpp 112〜128 行）、印を渡して残りを調べる（dqn_actor.cpp 1647〜1655 行）、印を除いて軸を補う（dqn_learner.cpp 72〜122 行）、照合の関数（dqn_learner.cpp 124〜145 行。132 行で依頼の種類を見て緩め、140 行で JSON にして比べる）、Learner の 2 つの任意の引数（1131〜1134・1194〜1201 行）、Agent の構築での作成と照合（default_dqn_agent.cpp 595〜609 行） | [default_dqn_agent.cpp:112](../../src/algo/dqn/src/default_dqn_agent.cpp#L112)、[dqn_actor.cpp:1647](../../src/algo/dqn/src/dqn_actor.cpp#L1647)、[dqn_learner.cpp:72](../../src/algo/dqn/src/dqn_learner.cpp#L72)（ほかの行番号は、左の欄。2026-12-11 に確認） | 対象外 |
| P110 | 事実 | 今ある並びの部品の設定キーの語は、`keys`・`scale`・`mode`・`forward_kinds.mode`・`forward_kinds.listed.names`・`labels.set.names` である。上位エピソード記憶の検査は、重ねる枚数を使う。`TensorSpec` に等値の比較は無い | [forwarder.cpp](../../src/core/base/src/forwarder.cpp)（`GetFullKey("…")` で検索）、[dqn_config.cpp:76](../../src/algo/dqn/src/dqn_config.cpp#L76)〜88 行、[dqn_learner.cpp:270](../../src/algo/dqn/src/dqn_learner.cpp#L270) | 対象外 |
| P111 | 事実 | `Actor::MakeAction` は、const の口である | [rl.hpp:801](../../src/core/base/include/anet/rl.hpp#L801) | 対象外 |
| P112 | 事実 | RND は、Env の観測（経験）を受け取り、Perception を受け取らない。Q の側の並びと RND の観測の加工は、別に書かれている（課題 [issue-20261122-ba42c9](../management/issues/issue-20261122-ba42c9.md)。RFD0200 の NG3） | [default_dqn_agent.cpp:582](../../src/algo/dqn/src/default_dqn_agent.cpp#L582)〜583・1154・1158 行、[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp) | 対象外 |
| P113 | 事実 | 設定の基準（rfd0072）は、固定の commit の入力を解いた結果である。RFD0161 と RFD0200 は、移したキーの項目だけを入れ替えた。`frame_stack.` を持つ基準は 17 ファイルある（検索語 `frame_stack\.`、範囲 src/core/base/testdata/rfd0072/baseline） | [rfd0072/README.md](../../src/core/base/testdata/rfd0072/README.md) の「golden の更新方針」 | 対象外 |
| P114 | 事実 | （2026-12-11 に直した）統一観測（`ToUnifiedObservation`）は、`vector` 扱いのキーを辞書順に連結する。呼ぶのは 2 か所で、どちらも、Env の観測か、ReplayBuffer に保存した観測（Frame）を渡す。Perception は渡らない。`prev_action` は Frame のキーにならないので、統一観測には入らない。ReplayBuffer の観測を読む所（可視化の accessor、エピソードの取り出しと差し替え）は、観測の保存の辞書の全キーを回す | [rl.cpp:429](../../src/core/base/src/rl.cpp#L429)〜470・144 行、[replay_buffer_impl.cpp:784](../../src/core/base/src/replay_buffer_impl.cpp#L784)・1646・1690〜1694・2316 行 | 対象外 |
| P115 | 事実 | `stacker.hpp` を読み込むのは、forwarder.cpp と、DQN の 3 ファイル（default_dqn_agent.cpp・dqn_math.hpp・dqn_network_model.hpp）である（検索語 `stacker\.hpp`、範囲 src/ の .cpp と .hpp、テストを除く） | 検索（2026-12-11） | 対象外 |
| P116 | 事実 | ReplayBuffer は、履歴の余白に「重ねる枚数 − 1」を 4 か所で使う。一周したあとの抽出できる範囲の先頭、エピソードを差し替えたときの先頭、lane あたりの容量の下限、上位エピソード記憶の検査である。`Size()`・PER・可視化の accessor は、同じ抽出できる範囲を使う | [replay_buffer_impl.hpp:93](../../src/core/base/src/replay_buffer_impl.hpp#L93)、[replay_buffer_impl.cpp:1765](../../src/core/base/src/replay_buffer_impl.cpp#L1765)・3167 行、[dqn_config.cpp:86](../../src/algo/dqn/src/dqn_config.cpp#L86)、[設計文書 150](../design/150_replay_buffer.jp.md) の 45・56 行 | 対象外 |
| P117 | 事実 | Network の入口は、離散の Vector の入力を one-hot にしたあと、長さ 1 の軸を落とす（[B, 1] は [B, クラス数] になる）。`bind` の連結は、次元の数が少ない入力を、間の軸へ広げてから連結する | [nn_impl.cpp:1231](../../src/core/base/src/nn_impl.cpp#L1231)〜1237・1378〜1384 行 | 対象外 |
| P118 | 事実 | 並びの部品の設定は、部品に読まれないキーがあると、構築のとき ERROR にする（Agent の直下の設定キーは、読まれなくても WARN だけである）。今の `FrameStack` の部品は、設定のキーを読まない | [forwarder.cpp:436](../../src/core/base/src/forwarder.cpp#L436)〜440・707〜714 行 | 対象外 |
| P119 | 事実 | 今のフレーム積層は、新しい 1 枚だけを Actor の計算 device へ送り、その device の上に履歴を持つ。重ねないキーも、同じ device へ写す | [stacker.cpp:62](../../src/core/base/src/stacker.cpp#L62)・69 行 | 対象外 |
| P120 | 事実 | LunarLander の既定は、256 lane、Replay の容量 512,000（lane あたり 2,000 行）、n-step 5 である。Sample の次の観測の基準点は、標本の時刻に、実際の n を足した行である | [LunarLander.txt:17](../../apps/runner/config/LunarLander.txt#L17)・153・225 行、[replay_buffer_impl.cpp:1341](../../src/core/base/src/replay_buffer_impl.cpp#L1341) | 対象外 |
| P121 | 事実 | ReplayBuffer の保存は、lane ごとに書き込み位置を持ち、値を [lane, 時刻] の並びで持つ。上位エピソード記憶の差し替え（`ReplaceEpisode`）は、lane を 1 つ、行 0 から書き直し、書き込み位置を戻す。今の置き場は、全 lane 共通の時刻の数を持ち、値を [時刻, lane] の並びで持ち、足す行に、最初と同じ数のキーを求める | [replay_buffer_impl.cpp:1669](../../src/core/base/src/replay_buffer_impl.cpp#L1669)〜1742 行、[tensor_store.cpp:17](../../src/core/base/src/tensor_store.cpp#L17)・30〜31・52〜58 行 | 対象外 |
| P122 | 事実 | 数の設定キーに、数として読めない値（整数のキーに小数や文字、空の値）を書くと、設定の読み取りが ERROR にする | [config.cpp:445](../../src/core/base/src/config.cpp#L445)（`ParseNumericConfigValue`） | 対象外 |
| P123 | 事実 | （別モデルの検討の問い 2）行動に付く info（行動の決め方の印など）は、`Sample` で、標本の時刻から先の向きに、unroll の長さだけ切り出して、学習用のバッチの `info` に入る。束には入らない。並びの部品が取れる列は、観測のキーと行動で（D30）、info を取る部品は無い | [replay_buffer_impl.cpp:1329](../../src/core/base/src/replay_buffer_impl.cpp#L1329)〜1332・1399〜1404 行 | 対象外 |
| P124 | 事実 | （同）info の列は、info が最初に届いた `Push` で作る。上位エピソード記憶の差し替えは、あとから新しい info の列を足し、全 lane をゼロで作る。差し替えた lane では、そのエピソードに無い info の列をゼロにする | [replay_buffer_impl.cpp:522](../../src/core/base/src/replay_buffer_impl.cpp#L522)〜527・1707〜1725 行 | 対象外 |
| P125 | 事実 | （同）終端の行（`PushTerminalDummy`）は、info を渡さずに書くので、その行の info は、前に書いた値のまま残る。終端の行は、抽出の基準点にならない | [replay_buffer_impl.cpp:616](../../src/core/base/src/replay_buffer_impl.cpp#L616)〜621・1596 行 | 対象外 |
| P126 | 事実 | （同）行動の info にキーを足す呼び出し（`GetInfo().Set(`）は、1 件で、DQN の Actor が、skip の判断の印（`decision`）を足す。上位エピソード記憶の差し替えが足す info は、エピソードの割引収益と、その値があるかの印の 2 つである | [dqn_actor.cpp:1838](../../src/algo/dqn/src/dqn_actor.cpp#L1838)（検索語 `GetInfo().Set(`、範囲 src/ のテスト以外、1 件）、[replay_buffer_impl.cpp:3023](../../src/core/base/src/replay_buffer_impl.cpp#L3023)〜3024 行 | 対象外 |
| P127 | 事実 | （同）今の置き場は、位置で読む口（`Gather`）が、全部の列を返す。lane の数は、最初の全 lane の書き込みで決まる | [tensor_store.cpp:26](../../src/core/base/src/tensor_store.cpp#L26)・80 行 | 対象外 |
| P128 | 事実 | LunarLander.txt の `run.@rnd` は、内的報酬の設定（`DefaultDQNAgent.intrinsic.*`）、メトリクス、Evaluation Trace の列を書く。Q の側の並び（`perception.*`）と Network の `bind` は書かない。RND の Network の入力は、`net.branch.@RndMlp` の `bind = vector` である | [LunarLander.txt:48](../../apps/runner/config/LunarLander.txt#L48)〜71 行 | 対象外 |
| P129 | 事実 | ReplayBuffer の `Push` は、lane ごとに、渡された開始の印が、期待（最初の行と、終端か打ち切りの次の行は開始、ほかは開始でない）と合うかを調べ、合わなければ ERROR にする。この検査は、保存（`ReplayExperienceStorage`）ではなく、ReplayBuffer が持つ | [replay_buffer_impl.cpp:1499](../../src/core/base/src/replay_buffer_impl.cpp#L1499)〜1502・1471・1612 行、[replay_buffer_impl.hpp:504](../../src/core/base/src/replay_buffer_impl.hpp#L504) | 対象外 |
| P130 | 事実 | Atari の既定の Network の配線（`net.@iqn`）は、`main_feature`（`bind = grid`）と `tau_embedding` を掛けた `iqn_fusion` を、`value_stream` と `adv_stream` の branch が読む。平らにする block（`Flatten`）は、共有の設定にある | [Atari.txt:1329](../../apps/runner/config/Atari.txt#L1329)〜1336・1305 行、[agent.txt:145](../../apps/runner/config/agent.txt#L145)、[nn.txt:68](../../apps/runner/config/nn.txt#L68) | 対象外 |
| P131 | 事実 | Run の記録には、解決後の実効設定（`config/config_data.txt`）と、Network の構成の図（`dot/net.structure.dot`。入力は `input: <キー>` の節で出る）がある。1 秒あたりの exp step は、tag `90_perf/12_exp_step_per_sec`（横軸は exp step）に出る。`learner.update_warmup_steps` の単位は exp step である | [設計文書 020](../design/020_user_guide_run.jp.md) の 621・629 行、[metrics_scalar.txt:200](../../apps/runner/config/metrics_scalar.txt#L200)、[agent.txt:296](../../apps/runner/config/agent.txt#L296)、Run の記録の `dot/net.structure.dot`（2026-12-12 に、手元の Atari の Run の記録で確認） | 対象外 |
| P132 | 事実 | ReplayBuffer の `Push` は、打ち切りのときだけ、終端の観測を持つ終端の行を足す。真の終端（打ち切りでない終了）では足さず、次に書く行は、次のエピソードの開始の行になる。差し替えは、真の終端でも、最後の観測の写しを持つ終端の行を足す。抽出できる範囲の未来側は、2 つの条件の両方で決まる。1 つは、未来側の余白で、設定の n-step と、`window_rule`（`Sample` で、可変長の区間を抽出する規則）の上限の、大きいほうである（`window_rule` が無い構成では、設定の n-step）。標本の時刻に、未来側の余白を足した行が、書かれていることを求める。もう 1 つは、unroll の長さ（`unroll_steps`。既定は 0）で、標本の時刻に、unroll の長さを足した行まで、n-step の計算が済んでいることを求める。上位エピソード記憶は、本体の ReplayBuffer の設定を写すので、同じ `window_rule` と、同じ unroll の長さを使う。上位エピソード記憶を持つ DQN は、unroll の長さを設定しない（0 のまま）。`Push` で書いた lane では、経験が抽出できるのは、この 2 つを満たしたあとである。差し替えた lane では、差し替えのときに、抽出の側の書き込みの位置を、長さに、未来側の余白を足した値に置き、n-step の計算が済んだ位置を、長さに置く。抽出できる時刻の上限は、長さ − 1 − unroll の長さになり、unroll の長さが 0 なら、最後の実遷移（時刻は、長さ − 1）までが抽出できる（長さ 5、n-step 2、`window_rule` なしなら、unroll の長さ 0 で時刻 4 まで、1 で時刻 3 まで）。保存の側が書く行は、時刻 0 から、長さの位置の終端の行までなので、標本の時刻に、未来側の余白や、設定の n-step を足した行は、無いことがある（長さ 5、n-step 2、`window_rule` の上限 4 なら、抽出の側の位置は 9、終端の行の時刻は 5 である）。どちらの lane でも、標本の時刻に、実際の n を足した行は、書かれている。実際の n は、設定の n-step 以下で、エピソードの終わりまでに短くなるからである。真の終端の next_obs の値は、学習の契約が保証しない値で、同じ履歴開始の決まりから決まる。Actor が、エピソードの終わりの次に受ける状態は、開始の印が付いた、次のエピソードの最初の観測である | [replay_buffer_impl.cpp:1585](../../src/core/base/src/replay_buffer_impl.cpp#L1585)・1612・1732・253・1622・1742・1468・1765 行、[replay_buffer_impl.hpp:86](../../src/core/base/src/replay_buffer_impl.hpp#L86)、[replay_buffer.hpp:106](../../src/core/base/include/anet/replay_buffer.hpp#L106)、[replay_buffer_test.cpp:1849](../../src/core/base/src/replay_buffer_test.cpp#L1849)、[dqn_learner.cpp:1146](../../src/algo/dqn/src/dqn_learner.cpp#L1146)〜1148 行、[設計文書 150](../design/150_replay_buffer.jp.md) §2.3（74 行）・§6.1.1（222 行）、[trainer.cpp:315](../../src/core/base/src/trainer.cpp#L315)、[設計文書 120](../design/120_environments.jp.md) の 43 行 | 対象外 |
| P133 | 事実 | 保存の、開始の印を読む口（`IsHistoryStart(`）の呼び出しは、replay_buffer_impl.cpp に 5 行、テストに 1 行ある（検索語 `IsHistoryStart(`、範囲 src/、8 行。残りは定義と宣言）。エピソードの割引収益の計算、保存の中身をログに出す処理、重ねる範囲の先頭を探す処理、エピソードの書き出し（2 行）である。書き出しは、切り出した先頭の行に、印が付いていたかを `starts_at_episode_start` に持たせ、差し替えは、その値を、最初の行の印に書く。保存の `IsHistoryStart` は、物理スロットを受け、まだ書いていないスロットと、終端の行のスロットでは、偽を返す（テストが、書く前の全スロットで、偽を確かめる）。保存の中身をログに出す処理は、容量ぶんのスロットを順に読む。割引収益の計算は、最後の行から古いほうへ、開始の印の行まで、多くても容量の行だけ進む | [replay_buffer_impl.cpp:573](../../src/core/base/src/replay_buffer_impl.cpp#L573)・654・768・1641・1655・1740・545・650・568 行、[replay_buffer_test.cpp:2717](../../src/core/base/src/replay_buffer_test.cpp#L2717)、[設計文書 150](../design/150_replay_buffer.jp.md) の 106 行 | 対象外 |
| P134 | 事実 | 等価性を比べる道具（`compare_metrics.py`）は、`metrics.jsonl` のうち、種類が `scalar` と `trace` のレコードを比べ、`90_perf/`・`91_resource/`・`92_resource/` で始まる tag を除く。1 秒あたりの exp step の値は、平均が始まる前は NaN である | [compare_metrics.py:9](../../src/core/base/testdata/rfd0097/compare_metrics.py#L9)・29 行、[trainer.cpp:468](../../src/core/base/src/trainer.cpp#L468)〜472 行 | 対象外 |
| P135 | 事実 | LunarLander の打ち切りは、エピソードの step が `limit_step` に届き、終了でないときに起きる。`limit_step` の既定は 1,000 で、Train の Env の既定（`LunarLanderEnv.@trunk > E1`）は、これを書き換えない（検索語 `limit_step`、範囲 LunarLander.txt、4 行。ほかの 3 行は、評価の Env の設定）。ReplayBuffer は、終端の行を足すときも、lane の書き込みの位置を 1 つ進める | [LunarLanderEnv.cpp:932](../../src/env/lunarlander/src/LunarLanderEnv.cpp#L932)、[LunarLander.txt:538](../../apps/runner/config/LunarLander.txt#L538)・492 行、[replay_buffer_impl.cpp:1597](../../src/core/base/src/replay_buffer_impl.cpp#L1597) | 対象外 |
| P136 | 事実 | 設計文書 010 の §4.3 の拡張点の表は、Forwarder の部品の拡張点として、`ForwarderModule`・`ForwarderModuleFactory` と、`anet/forwarder.hpp` の `SpecForwarder` を挙げる。設計文書 110 の §2.2 は、DefaultDQN が、依頼ごとの入力の spec を渡して Forwarder を作り、Sample の入力の spec は ReplayBuffer が返す、と書く | [設計文書 010](../design/010_framework_overview.jp.md) の 166 行、[設計文書 110](../design/110_agents_and_learning.jp.md) の 47 行 | 対象外 |

前提の表で引いた検索語:

```
K1  DictFrameStacker|FrameStacker
K2  PerceptionFromStack|MakeSamplePerception|sample_perception_
K3  frame_stack\.(count|keys)
K4  ViewRequirement|view_requirements|make_tensordict_primer|trajectory view
```

## 5. 確定事項

### 5.1 置き場と取り方

| # | 決定 | 理由 | 依存 |
|---|---|---|---|
| D1 | 直近の系列の置き場は、`LaneTimeTensorStore` を広げた 1 つのクラスにする。Actor の側（LB）と ReplayBuffer の保存が、その実体を 1 つずつ持つ | 開発者の決定（2026-12-07・12-08）。実体は 2 つ要る（直近の履歴と Replay の保存は別のデータで、書き手も別）が、実装は 1 つにできる。LSTM のときに作り直さない | P21・P39・P44・P48・P49・P52 |
| D2 | 系列を入れる口と取る口は、LB と ReplayBuffer で同じクラスの同じ口にする。基準点を決めるのは持ち主である（Actor は最新の行、ReplayBuffer は抽選した行、n-step 先、skip の終点） | 口が別なら、統合と言えない。基準点の決め方は、抽選と学習則の仕事で、Perception の口ではない | P26・P56、D1 |
| D3 | 取る範囲は、範囲の指定（列のキー、束での名前（D21）、基準点からの相対位置の最初と最後、開始より前の埋め方）で渡す。相対位置は、0 が基準点、−1 が 1 つ前である | 枚数とずらしの組と等価で、直前の行動（−1 から −1）を特例なしで書ける | P56 |
| D4 | エピソードの開始より前の位置は、範囲の指定の埋め方で埋める。埋め方は 2 つで、開始の行を繰り返す（観測）か、決まった値（行動は −1）である | 観測は、今の 2 つの実装と同じ値になる。行動は、開始の行にまだ値が無いので、決まった値で埋める | P28・P88、D5 |
| D5 | 行動の列は、その step で実行した行動を、その step の位置に置く。記録するのは Actor の出力（強制行動を含む）である | 行動選択の時点では、基準点の行動はまだ無く、1 つ前までがある。Sample でも、同じ位置の決まりで読める | P10・P37 |
| D6 | LB の 1 step に書くのは、観測と、その step で実行した行動までにする。報酬は、RFD0173 が使うときに足す。置き場に無い列を求める部品を並びに書くと、構築のとき ERROR にする | 本書のゴールに、報酬の使い手が無い。置き場と範囲の型はキーを選ばないので、あとで足しても書き換えにならない | P20・P83・P84・P85 |
| D7 | LB の持ち主は Actor にする（Actor ごとに 1 つ）。`MakeAction` の中で、観測を書き、束を取り、Forward し、選んだ行動を書く | 行動選択に要る履歴は Actor ごとで、評価の Actor は ReplayBuffer を持たない。step の結果を受ける口を Actor に足さずに済む | P37・P43・P111、D1 |
| D8 | 束の形: 束のキーは、範囲の指定の、束での名前である（D21）。範囲で求めた値は、長さが 1 でも stack 軸を持つ。どの範囲の指定の名前にもなっていない観測のキーは、そのキーのまま、基準点の 1 行で、stack 軸を持たない。行動は、求めたときだけ、求めた名前で束に入る。この決まりは、置き場のヘッダの関数 1 つに置き、置き場と Forwarder が同じ関数を使う | 軸を補う処理（d1dfc6 の事象）が要らなくなる。決まりが 1 か所にあれば、置き場の答えと Forwarder の答えがずれない | P109、D15 |
| D9 | ReplayBuffer の保存のうち、系列の列（キーごとの観測、行動、行動に付く info、履歴開始の印）を、置き場の実体に載せ替える。info は、観測・行動と同じ実体に、あとから足す列として載せる（D46）。学習だけが使う列と、ダミーの slot・世代つきの key・抽出できる範囲の管理・PER・n-step は、ReplayBuffer に残す | RFD0191 §8.5 の対応表を出発点にした。その表と違うのは、重ねる範囲の切り出しを、置き場の外に残さず、置き場の取る口に入れたことである（D3・D4）。系列の取り方は 1 つになり、抽選と学習則の仕事は動かさない。info を載せるのは、開発者の決定である（2026-12-12。別モデルの検討の問い 2）。step ごとに書く列の保存が、1 か所に寄る。代わりに、置き場に、使い手が ReplayBuffer だけの口が 2 つ増える（D46） | P46・P50・P51・P52・P123・P124 |
| D10 | ReplayBuffer の `Sample` は、1 回の呼び出しのままにする。抽選・取り出し・device への転送までを Replay が受け持ち、束を、obs・n-step 先の next_obs・skip の終点のどの基準点でも、同じ範囲で返す。Forward は Learner が呼ぶ。範囲を求める部品が無い構成（Rainbow など）は、今と同じ 1 行を返す | 開発者の決定（2026-12-10）。抽選と取り出しは、分けて呼ぶと、あいだの Push で壊れる。Forward をまとめても、使い手が 1 クラスのあいだは、口が単純にならない | P5・P29・P57・P58・P66 |
| D11 | 置き場を読む側の仮想の基底は、置かない。持ち主が、具体のクラスをメンバで持つ。Forwarder の部品には、置き場を渡さない（持ち主が束を切り出して渡す） | 実装が 1 つのあいだは、基底が渡すだけの層になる。部品が置き場を読むと、ロックと基準点が部品に漏れる | P34・P45、D2 |
| D12 | 置き場に足す口は、今ある口（全 lane に 1 行足す、位置の列で読む、全体を読む、空にする）の挙動を変えない。上書きは、作るときに選ぶ | 守る線（PPO の rollout と RND の補助学習）。RFD0191 §8.5 の決まり | P31・P50、§2.3 |
| D44 | 範囲の届く長さ（範囲の指定のうち、最も過去まで届く相対位置の大きさ。観測 4 枚なら 3、直前の行動 4 つなら 4。範囲の指定が 1 つも無い構成では 0 で、余白なしで作る。今の、重ねる枚数 1 と同じである）を、ReplayBuffer の履歴の余白として使う。使う所は、一周したあとの抽出できる範囲の先頭、エピソードを差し替えたときの先頭、lane あたりの容量の下限、上位エピソード記憶の検査（D43）で、`Size()`・PER・可視化も同じ範囲を使う。LB の持てる時間の数は、届く長さ + 1 にする | 今は、どこも「重ねる枚数 − 1」を使う（P116）。行動の列は、同じ数でも、観測より 1 行古い行まで読む（D5）。枚数のままだと、一周したあとの最も古い基準点と、途中から切り出したエピソードで、消えた行を読みに行って止まる | P116、D3・D5 |
| D45 | 置き場の列のうち、どれが観測の Frame のキーかは、持ち主が持つ。束に 1 行で入れるキーと、ReplayBuffer の観測を読む口（可視化の accessor、エピソードの取り出しと差し替え、ログ）は、その集合で選ぶ | 置き場は、キーに意味を持たせない（§6.2）。置き場が、行動の列と info の列も持つので（D46）、全キーを回す今の読み方のままだと、行動や info が観測に混ざる | P114 |
| D46 | info の列の載せ方: 置き場に、列をあとから足す口を 1 つ足す（`AddKey`）。足した列は、すでにある行を全 lane でゼロにして作り、行を書くときに省ける（省いた行はゼロになる）。最初の行の書き込みで決まる列は、今と同じく、どの書き込みでも求める。info は、位置で読む口（`Gather`）に、列を選ぶ呼び方を足して、標本の時刻から先の向きに読む | info の列は、観測より遅れて届き、差し替えであとから増え、終端の行と、一部のエピソードには無い（P124・P125）。省ける列にすると、ゼロで埋める仕事が、置き場の 1 か所になり、今ある使い手の「列がそろわない書き込みは ERROR」は変わらない（D12）。info は束にならず、埋め方も要らないので、取る口（`Take`）でなく、位置で読む口で読む（P123）。位置で読む口は全部の列を返すので、列を選べないと、`Sample` のたびに観測の列も写す（P127） | P123・P124・P125・P127、D9・D12 |
| D48 | 実時間の受入は、128 lane の Atari で、1 秒あたりの exp step を比べる。変更の前の exe（A）、変更のあとの exe の既定の構成（B）、直前の行動の部品を足した構成（C。ステージ 2 の終わりだけ）を、交互に 3 巡以上流し、B と C の、Run ごとの値の中央値が、A の Run ごとの値の中央値の 97% 以上であることを見る（§7 の 17 と「実時間の比べ方」） | 開発者の決定（2026-12-12。残る未決を、推奨の既定で埋める）。[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の受入 15 と同じ形である。C は、Sample で行動の列を取り出す分（P15）を測るために置く。§9 の U4 の 2 つ目の分かれ方は、この構成の結果で決まる | P15・P16、§9 の U4 |

### 5.2 Forwarder の口

| # | 決定 | 理由 | 依存 |
|---|---|---|---|
| D13 | 要る系列の範囲は、並びの部品の設定に書く。1 行ぶんの spec から作った Forwarder が、要る範囲と、束の spec を答える | 開発者の決定（2026-12-11）。ReplayBuffer にとっての上流は Forwarder である。書く所が 1 か所になり、食い違う設定が書けない。系列を読む部品を足すときに、Agent を直さない | P81・P82 |
| D14 | 範囲を答える口は、今の `SpecForwarder` に足す（既定は空を返す）。作る口は `BuildForwarder` の 1 つのままにする | 開発者の決定（2026-12-11）。型を分けても、使い分けは、経験の受入れの 1 か所と束から作る 3 か所の違いだけで、広げた型を実装するのは 1 クラスである | P86・P87・P91、D13 |
| D15 | どの依頼の Forwarder も、1 行ぶんの spec（観測の Frame の spec と、求めたときだけ届く列の spec）から作る。範囲が空でない Forwarder の入力の spec は、その範囲で切り出した束の spec である。持ち主は、置き場が答えた束の spec と、Forwarder が答えた入力の spec を照合し、違えば ERROR にする | 入力の spec を、作る前に持ち主が組み立てなくて済む。束の形の決まりは 1 つの関数にある | D8・D13 |
| D16 | 置き場の持ち主が、自分の相手の Forwarder に範囲を聞いて、置き場を作る。Learner は、Sample 用の Forwarder を先に作り、その範囲を渡して ReplayBuffer を作る。Agent から Learner へ重ねる設定を渡す引数は、無くす | 範囲の出どころが 1 つになり、Agent が配る配線（d1dfc6 の事象）が要らなくなる | P75・P79・P109、D13 |
| D17 | Forward の種類は 2 つにする。経験の受入れ（`FrameWithStatsUpdate`。変えない）と、束から Perception を作るもの（`PerceptionFromSeries`）である。開始の印は、置き場に書き込むときに渡し、Forwarder の入力の鍵にしない | 行動選択・Sample・可視化が、どれも「束を受けて Perception を返す」同じ形になる | P22・P35・P78、D7・D8 |
| D18 | 可視化は、Agent が、1 行から「開始直後の束」を作って渡す。束は、置き場の取り方と同じ埋め方で作る | 今の可視化（1 枚を枚数ぶん並べる）と、エピソードの先頭の行動選択は、同じ形である | P88、D4 |
| D19 | `FrameStack` の部品は、型の名前を保ち、束の道では入力を通すだけにして、範囲を答える役にする。並びの中の位置は、動作に効かなくなる（`norm > stack` と `stack > norm` が同じ動きになる） | 重ねるのは置き場になる。RFD0200 の D13 が残した「重ねる位置を設定で書けること」は、開発者が、統一を選んだことで手放した（P39） | P24・P35・P39・P78 |
| D20 | 重ねる設定は、`FrameStack` の部品の設定へ移す（`frame_stack.count` は `perception.block.[<部品の名前>].count`、`frame_stack.keys.*` は `perception.block.[<部品の名前>].keys.*`）。別名と、旧いキーの読みは残さない | D13 の帰結。重ねる枚数は、範囲を答える部品の性質になる | P69・P73・P101、D13 |
| D21 | 並びは、部品に範囲を聞いて集めてから、部品を作る。範囲の指定は、置き場の列と、束での名前を持ち、束のキーは、束での名前にする。同じ列を、違う名前で、別々の範囲で求めてよい。同じ名前を、2 つの部品が求めたときは、中身（列・範囲・埋め方）が同じなら 1 つにまとめ、違えば、構築のとき ERROR にする | 開発者の決定（2026-12-12。別モデルの検討の指摘 3 を受けた）。既定の `FrameStack` は、観測の全キーを求める（P90）。範囲を列ごとに 1 つに限ると、汎用の部品が、観測のキーを別の範囲で取れず、G3 の後半が成り立たない。名前を束が持てば、部品が名前を付け替えなくて済む（D31） | P70・P90、D13 |
| D22 | 範囲と束の spec の照合は、Agent の構築のうちに、行動選択用の Forwarder を試しに作って確かめる | 設定の誤りを、Run の最初の step ではなく、構築で見つける（今の、出力の spec の照合と同じ時機） | P75 |
| D23 | 学習用のバッチを作る手順は、束までを Replay、Forward を Learner が受け持つ（D10）。Sample と Forward を包む口は、足さない | 開発者の決定（2026-12-10）。足す条件は §5.6 に書く | P59・P60・P65・P66 |

D13〜D16・D19・D20 は、次の決定を決め直す（改める先の文書は書き換えず、本書と ADR 0107 に記録する）。

| 決め直す決定 | 前の内容 | 本書の内容 |
|---|---|---|
| RFD0200 の D10 | Forwarder は、実際に入れるものの spec を渡して作る | 1 行ぶんの spec を渡し、束の spec は Forwarder が答える（D15） |
| RFD0200 の D13 | `FrameStack` は並びの部品で、重ねる位置を設定で書ける | 部品は残るが、重ねるのは置き場で、位置は効かない（D19） |
| RFD0200 の D14、ADR 0095 | ReplayBuffer が束の spec を答え、Sample 用の Forwarder はそれを受けて作る | Forwarder が範囲を答え、ReplayBuffer はそれを受けて作る。置き場の答えと照合する（D15・D16） |
| RFD0200 の D15、ADR 0095 | 重ねる枚数とキーは、Agent 全体の 1 か所（`frame_stack.*`） | 部品の設定（D20） |
| RFD0200 の退けた形 W1・R4 | 部品が求める入力を申告する形、重ねるのを並びの外へ出す形を退けた | どちらも採る（D13・D1） |
| RFD0161 の D3（D25 を含む） | 並びは、どういう形で入るかだけを組む | 並びの部品が、置き場から切り出す範囲も答える（D13） |
| ADR 0094 のうち、開始の印 | 行ごとの履歴を使う変換は、依頼で作った Forwarder が受け、開始の印は入力の鍵にする | 履歴は置き場が持ち、開始の印は置き場に書くときに渡す（D17）。依頼ごとに作ることと、作る側が Forwarder を兼ねないことは保つ |
| ADR 0096 のうち、軸を足す処理 | 重ねる対象のキーに長さ 1 の軸を足すのは、使う側（DefaultDQN） | 束の形の決まりが、範囲で求めた列に軸を持たせる（D8）。並びが決まりを持たないことと、出力の spec の確かめを使う側が行うことは保つ |

保つ判断: [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)（履歴開始と、開始の Frame の写しで埋める決まり。D4 の「開始の行を繰り返す」が同じ決まりである）、ADR 0083（P10）、ADR 0084 のうち ReplayBuffer に加工前の Frame を入れること（P61）、ADR 0101（混ぜる包み。P61）。

### 5.3 直前の行動の部品

| # | 決定 | 理由 | 依存 |
|---|---|---|---|
| D24 | 部品の型を 2 つ足す。専用の `PrevAction`（直前の行動を足す）と、汎用の `Series`（置き場の列を、範囲で取って、名前を付けて出す）である。専用は、汎用に決まった設定を与えたもので、実装は共有する | 開発者の決定（2026-12-11）。直前の行動を足すだけなら専用で 2〜3 行、範囲や名前を変えたいときは汎用を使う | P20、D13 |
| D25 | 専用の部品は、行動の列を、束での名前 `prev_action` で求める。`prev_action` は、行動の番号のまま、離散の spec（クラス数は行動の数、下限は −1）と stack 軸を持って、Perception に出る。観測のキーは変えない。one-hot は、Network の入口が作る | 開発者の決定（2026-12-11）。番号は値そのもので、one-hot は Network が計算するための数値表現である。Network の入口は、spec を見て値を数値表現に変える役を、すでに持っている | P92・P95・P96・P100 |
| D26 | 未行動（エピソードの開始直後と、可視化）は、番号 −1 で表す。Network の入口を 1 か所広げ、spec の下限が −1 の離散の入力に限って、−1 を全ゼロの one-hot にする。ほかの離散の入力の経路は変えない | 開発者の決定（2026-12-11）。−1 は、LunarLander と DropMerge の env がすでに使っている表し方で、全ゼロは 2026-10-03 の版の決定 3 と同じ値である。今ある Run の等価と速さを変えない | P92・P97・P98、D4 |
| D27 | 意味は「その観測に至らせた行動」のままにする。obs の基準点には 1 つ前までの行動が入り、next_obs の基準点（標本の時刻に、実際の n を足した行）には、同じ取り方で、その行の 1 つ前までの行動が入る。基準点が、エピソードの途中の行か、終端の行（終端の観測を持つ行）のときは、n が 1 なら、その経験の行動である（終端で短くなった n でも、同じ取り方である）。基準点が、次のエピソードの開始の行のとき（`Push` で書いた lane の、真の終端で終わる経験。終端の観測を保存しないので、こうなる）は、埋める値の −1 になる。真の終端で終わる経験の next_obs は、今の重ねた観測と同じく、学習の契約が保証しない値である（§6.5 の表） | D5 の位置の決まりと、D10 の「どの基準点でも同じ範囲」から、特例なしで出る。真の終端の扱いは、今の重ねた観測の決まりと同じである | P120・P132、D5・D10 |
| D28 | 有効にするのは、並びに部品を書いた Run だけにする。有効フラグは持たない。並びに入れて `bind` に書かないと、WARN が 1 回出て、Network は使わない | 今の並びの部品と同じ書き方である。`bind` の書き忘れは、今ある WARN で気づける | P101・P102 |
| D29 | 専用の部品の設定は、持つ行動の数 `count` だけにする（既定は 1）。汎用の部品の設定は、`input_key`・`first`・`last`・`output_key`・`fill.mode`・`fill.constant.value` にし、既定の設定（agent.txt）には置かず、使う Run の設定に書く | 今ある需要は「直前の 1 つ」である。部品の `keys` と語をそろえ、モードで変わる値は、モードの名前空間に置く | P20・P110 |
| D30 | 汎用の部品が取れる列は、観測のキーと行動である。構築のとき ERROR にするもの: 置き場に無い列（今回は報酬）、基準点より先に届く範囲、行動の列で基準点を含む範囲、行動の列で「開始の行を繰り返す」埋め方。離散の列を −1 で埋める範囲の指定では、束の spec の下限が −1 になる（束の spec を作る関数が付ける。D8） | 行動選択の時点で値が無い位置は、取れない（D5）。−1 を持つ列は、Network の入口が全ゼロにできる spec で出す（D26） | D4・D5・D6・D26 |
| D31 | 範囲を答える部品（`FrameStack`・`PrevAction`・`Series`）は、束の道では、入力を通すだけにする。汎用の部品の `output_key` は、束での名前になる（D21）。観測の Frame のキーと同じ名前は、そのキー自身の列を取るときだけ使える（ほかの列に付けると、構築のとき ERROR）。統計つきの正規化（`running`）の対象になる列（浮動小数の観測。P99）を、別の名前で取ると、その名前の統計が無いので、今ある検査が、構築のとき ERROR にする | 名前を付け替える処理が部品から消え、範囲を答える部品は、並びのどこに書いても同じ動きになる。行動の列は、求めた名前でだけ束に入るので、`action` の名前のまま Network に届かない。正規化の制限を外すには、統計を列の名前で引く仕組みが要り、使い手が出てから足す（§5.6） | P99、D19・D21・D24 |
| D32 | `prev_action` と、汎用の部品が行動の列から出したキーは、正規化の対象にしない | 番号は、スケールをそろえる値ではない。離散の spec を持つキーは、今の正規化の部品の対象にならないので（P99）、部品を直さずに満たす | P99 |
| D33 | 離散行動だけを対象にする。連続行動の Env で、行動の列を求める部品を並びに書くと、構築のとき ERROR にする。設定を持つのは DefaultDQN である | NG3・NG4 | P1 |
| D34 | 帰結: `bind = vector, prev_action` を最後の軸で連結できるのは、持つ行動の数が、重ねる枚数と同じか、1 のときである。1 のときは、Network の入口が長さ 1 の軸を落とし（今ある動き。§6.7）、連結が、重ねた各フレームへ同じ行動を広げて付ける。2 以上で、枚数と違うときは、行動を別の branch で平らにしてから合流する | 連結は、次元の数が少ない入力だけを広げ、次元の数が同じで、間の軸の長さが違う入力はそろえない（P103・P117。読んだ結果で、動かしていない） | P93・P103・P117、D25 |
| D35 | RND の入力の作り方は変えない。RND は Env の観測を読むので、`prev_action` は RND に届かない。LunarLander では、env のフラグを消すので（D37）、RND を使う Run プロファイルの RND の入力から、直前の行動が抜ける（扱いは D47） | RND を Q の側の並びに載せるのは、別の課題（ba42c9）である | P112、D37 |

### 5.4 LunarLander の移行と、env の側の入れ方

| # | 決定 | 理由 | 依存 |
|---|---|---|---|
| D36 | LunarLander.txt の既定を、新しい部品へ移す（`E1.obs_include_action = true` と、そのコメントを消し、並びに専用の部品を `count = 4` で足し、`bind` に `prev_action` を足して、最後の軸で連結する） | 開発者の決定（2026-12-11）。新しい部品を、実際の Run で使う既定の設定ができる。仕組みが 2 つ残らない | P104・P107、D24・D34 |
| D37 | LunarLander の env の `obs_include_action` は、フラグ・処理・テストごと消す。別名・旧いキーの読み・案内は残さない。旧い設定に残ったキーは、読まれない設定キーの WARN が出るだけである | 開発者の決定（2026-12-11）。クリーンブレーク | P106 |
| D38 | 移す前と後で、LunarLander の既定の Run プロファイルの Run が、同じ seed で一致することを受入にする（§7 の 14）。一致するのは、ReplayBuffer が一周するまでである。一周したあとは、抽出できる位置が、lane ごとに 1 つ減る（D44。既定では、lane あたり 2,000 行のうちの 1 行。P120）。この差は、受け入れる（開発者の決定。2026-12-12）。受入 14 は、一周する前の区間で一致を見る。受入の区間で一致しなければ原因を調べ、直せなければ、移さずに止めて開発者に聞く | LunarLander は基準の設定である。開発者が承知した弱み（一致しなかったときの手戻り）の扱い | P11・P104・P120、D26・D36・D44 |
| D39 | DropMerge の入れ方（`obs_include_prev_action`）は残す。新しい部品と両方を有効にしても、エラーにしない | 表現が違う（DROP の列の位置を連続の値で持ち、盤面に印を付ける）。意味の判断は、使う側が行う | P105・P107 |
| D40 | `obs_include_action` を含むテスト用のデータ 5 ファイルの、`obs_include_action` の項目は、書き換えない。rfd0092 の 3 つは、ファイルごと書き換えない。rfd0072 の 2 つ（`lunarlander-default.json`・`lunarlander-repro.json`）は、`frame_stack.*` の項目も持つので、その項目だけを、ほかの基準と同じ手順で入れ替える（§6.10） | 固定の commit の入力を解いた基準と、過去の Run の設定の控えである。基準の `frame_stack.*` は、移したキーの項目を入れ替える今の手順（P113）に従う | P108・P113 |
| D47 | LunarLander の、RND を使う Run プロファイル（`run.@rnd`）は、書き換えない。env のフラグを消すので（D37）、このプロファイルの RND の入力は、12 次元（観測 8 と、直前の行動の one-hot 4）から、8 次元（観測だけ）になる。Q の側には、既定の並びの部品で、直前の行動が入る（D36） | 開発者の決定（2026-12-12。残る未決を、推奨の既定で埋める）。RND は Env の観測を読むので、`prev_action` は RND に届かない（D35）。このプロファイルは、Q の側の並びを書かない（P128）。RND に直前の行動を渡す仕事は、課題 ba42c9 の範囲である。既定の Run プロファイルではなく、等価の確かめの対象にしない | P104・P112・P128、D35・D36・D37 |

### 5.5 Perception の組み立ての決まり（課題 d1dfc6）

| # | 決定 | 理由 | 依存 |
|---|---|---|---|
| D41 | 課題 d1dfc6 を、本書の実装で片付ける | 開発者の決定（2026-12-11）。事象の多くは、D8・D16・D17 で無くなる。分けると、同じ箇所をもう 1 回書き換え、等価の確かめも、もう 1 回回す | P109 |
| D42 | 束の spec の照合は、置き場のヘッダの関数 1 つにまとめ、Agent・Actor・Learner は、それを呼ぶだけにする。関数は、依頼の種類の文字列を見ない。比べる範囲（形と dtype だけか、spec の全部か）は、呼ぶ側が引数で選ぶ。spec は、JSON の文字列にせず、そのまま比べる | d1dfc6 の事象の残り（照合が、依頼の種類を見て緩め、文字列にして比べる）。補う処理が無くなるので、まとめる中身は照合だけになり、クラスは要らない | P109・P110、D15 |
| D43 | 上位エピソード記憶の検査は、重ねる枚数の代わりに、Sample 用の Forwarder が答えた範囲の、届く長さ + 1 を使う（D44。観測だけを重ねる構成では、重ねる枚数と同じ値になる）。検査は、Learner の構築で行う | 重ねる枚数が、部品の設定へ移る。行動の範囲のほうが長い構成でも、記憶に要る行が足りる | P110、D16・D20・D44 |

### 5.6 変えるときの条件

| 足す・変えるもの | 条件 |
|---|---|
| Sample と Forward を包む「学習用のバッチの口」 | 共有の Replay の `Sample` を呼び、Sample 用の Forwarder の構築と呼び出しを書く、2 つ目の使い手が出たとき（MuZero を共有の ReplayBuffer に載せるときなど。P58） |
| 置き場を読む側の仮想の基底 | 置き場の実装が 2 つ目になったとき |
| 別の名前で取った列に、もとの列の正規化の統計を当てる仕組み | 統計つきの正規化（`running`）の構成で、浮動小数の観測を、別の名前の範囲で取る使い手が出たとき（D31） |
| 束に、有効かどうかの列を添える | LSTM で、系列がエピソードの終わりをまたぐとき（P47） |
| LB に報酬を書く道 | RFD0173 が、直前の報酬を条件付けに使うとき（`MakeAction` に渡る状態に項目を足す。P89） |
| 取り出しを、まとめて読む形に直す。直前の行動を Frame に保存する形へ戻す | §9 の U4 の分かれ方 |

### 5.7 2026-10-03 の版の決定の行き先

| 2026-10-03 の決定 | 行き先 |
|---|---|
| 1 配置は観測パイプラインのフレーム段（Frame へキーを足して保存する） | 変えた。Frame には足さず、置き場の行動の列から取る（D1・D5・D13） |
| 2 表現は別の観測キー `prev_action`、one-hot の float32 | キーは保ち、値は番号と離散の spec に変えた（D25） |
| 3 意味は「その観測に至らせた行動」。開始は全ゼロ、次の観測はその経験の行動 | 保つ（D27）。未行動は −1 で運び、Network の入口で全ゼロになる（D26）。「次の観測はその経験の行動」は、n が 1 で、次の観測の基準点が、エピソードの途中の行か、終端の行のときである。`Push` で書いた lane の、真の終端で終わる経験は、基準点が、次のエピソードの開始の行になり、−1（入口で全ゼロ）になる（§6.5 の表） |
| 4 記録するのは Actor の出力 | 保つ（D5） |
| 5 行動選択の側と受入れの側が、同じクラスを 1 つずつ持つ | 変えた。置き場のクラスの実体を、Actor と ReplayBuffer が持つ（D1・D2） |
| 6 spec は、フレームの spec に 1 項目足すだけ | 変えた。Frame の spec は変えず、束の spec と部品の出力に現れる（D8・D25） |
| 7 足したキーは正規化しない | 保つ（D32） |
| 8 重ねる既定は全キー（行動も重ねる） | 変えた。持つ行動の数は、部品の `count` で書く（D29） |
| 9 離散行動だけ | 保つ（D33） |
| 10 既定は無効 | 保つ。有効フラグは持たず、並びに書いた Run だけ有効（D28） |
| 11 interface の階層を作らない | 変えた。専用と汎用の 2 つの型を足し、実装は共有する（D24） |
| 12 可視化は未行動で埋める | 保つ（D18） |
| 13 env の側のフラグと併用しない。エラーにはしない | LunarLander は移して、env のフラグを消す（D36・D37）。DropMerge は残し、エラーにしない（D39） |
| 14 対象は DefaultDQN | 保つ（D33） |
| 仕様「viewer 互換」（統一観測で `vector` を先頭に保つ） | 要らなくなった。`prev_action` は Frame のキーにならず、統一観測に入らない（P114） |
| 確認したい点 1〜5 | 1 は D28・D29、2・3 は D7・D16、4 は D38、5 は D36・D37・D39 |

### 5.8 退けた案

| 退けた形 | 理由 | 本当の制約か |
|---|---|---|
| 直前の行動だけ、保存せずに届ける（Actor が前の行動を持ち、ReplayBuffer が行動の列から返す。フレーム積層は触らない） | 系列の持ち主が、観測は `FrameStack`、行動は Actor に分かれたままになる（29cd97 の事象が残る） | 制約ではない。需要だけなら足りる（P20）。開発者が、構造の統一を選んだ（P21・P39） |
| Frame のキーとして保存する（2026-10-03 の版の形） | ReplayBuffer が行動を二重に持ち、次の入力も、Frame のキーを足す形を重ねる | 制約ではない。変更は最小である。TorchRL の LastAction は、行動を、観測の側の別のキーに書く（P19。そのキーを Replay に保存する構成までは、確かめていない） |
| LB と ReplayBuffer の保存を、別の実装のまま、取る決まりだけをそろえる | LSTM のときに、2 つの実装を両方直す | 制約ではない。開発者が、実装の共有を選んだ（P48・P49） |
| 入れる道を 1 本にする形（経験の受入れが、LB と ReplayBuffer の両方へ書く） | 持ち主をまたぐ道が増える。開発者は、材料として残すとした（P38） | 制約ではない。§10.4 に残す |
| Learner が、抽選・取り出し・転送・Forward を順に呼ぶ | 抽選と取り出しのあいだの Push で、抽選した位置が上書きされうる。先読みが、取り出しを肩代わりできない | 抽選と取り出しを分けないことは、正しさの制約である（P66） |
| Sample と Forward を包む口を、今から足す | 使い手が 1 クラスで、渡すだけの層に近い | 制約ではない。条件は §5.6 |
| 範囲を、Agent 全体の設定から Agent が作る（AI の推奨だった） | 口を足さず、過去の判断を保てるが、書く所が部品の設定と 2 か所のままになる | 制約ではない。開発者が、Forwarder に聞く形を選んだ（P82） |
| 範囲を、作る前に Builder に聞く | 出来たものに聞く、という決まりに合わない（P77 の D22） | 制約ではない |
| 仮の spec で作って聞き、作り直す | 作る回数が増え、仮の spec の意味が口から読めない | 制約ではない |
| LB に、外的報酬も書く | 使い手が無い（P20・P84） | 制約ではない。条件は §5.6 |
| `SpecForwarder` を広げた型を足し、作る口も足す（AI の最初の推奨だった） | 依頼の種類と作る口の、合わない組が生まれる | 制約ではない（P87 の決まりには、こちらが近い） |
| 部品が、float32 の one-hot を作る（2026-10-03 の版の形） | 同じ離散の値に、one-hot にする場所が 2 つできる。あとの部品から、連続のベクトルに見える | 制約ではない。Network の入口に決まりを足さずに済む利点はある |
| 未行動のクラスを 1 つ足す | one-hot の次元が 1 つ増え、LunarLander の今の入れ方と値が合わなくなる | 制約ではない |
| 未行動を 0 で埋める | 本物の行動と区別できない | 正しさの制約である |
| 範囲を、置き場の列ごとに 1 つに限り、汎用の部品が、取った列の名前を付け替える（2026-12-11 の草案） | 既定の `FrameStack` が観測の全キーを求めるので、汎用の部品が、観測のキーを別の範囲で取れない（G3 の後半）。同じ列を読む部品が 2 つあると、先の部品が名前を替え、並べ方で結果が変わる | 制約ではない |
| 束での名前は足し、汎用の部品の対象を、行動の列だけに狭める | 狭める理由が、正規化の統計の制限だけで、その制限は、構築の ERROR で分かる。G3 の後半を書き直すことになる | 制約ではない |
| 入口の切り替えの印に、spec の専用の欄を足す（別モデルの検討の案） | 欄が増え、spec の JSON と照合に入る。下限は値の範囲の宣言で、範囲が −1 を含むなら入口が −1 を扱う、で意味が通る | 制約ではない |
| 離散の入力のすべてで、−1 を全ゼロにする（同） | 今ある離散の入力（DropMerge の盤面）に、毎回の比べが 1 つ増える。−1 より小さい値を見つけるには、値の検査が要る | 制約ではない |
| 行動を「その観測に至らせた行動」として、観測と同じ行に置く（同。D5 を変える） | 余白は観測と同じになり、LunarLander は一周したあとも一致するが、ReplayBuffer が、行動を 2 つの意味（その step で実行した行動と、その観測に至らせた行動）で持つ。開発者は、一周したあとの差を受け入れるほうを選んだ（2026-12-12。D38） | 制約ではない |
| 専用の部品だけを作る（AI の推奨だった） | 開発者が、両方を作ると決めた（2026-12-11） | 制約ではない |
| 行動に付く info を、置き場に載せずに、ReplayBuffer の中に残す（別モデルの案。AI も、問いでは、こちらを推した） | 開発者が、置き場に載せると決めた（2026-12-12）。残す形は、置き場に入る列が、束になる列だけになり、置き場に足す口が 2 つ少ない | 制約ではない |
| LunarLander を移すが、env のフラグは残す。移さない | 仕組みが 2 つ残る。新しい部品を、実際の Run で使う既定の設定が無い | 制約ではない |
| DropMerge の `obs_include_prev_action` も、新しい部品へ移す | 表現が違う（DROP の列の位置を連続の値で持ち、盤面に印を付ける。P105）。行動の番号を足す部品では、同じ入力にならない（D39） | 制約ではない。同じ表現を出す部品を足せば移せるが、その需要が無い |
| d1dfc6 を本書に入れない。組み立てをまとめるクラスを足す | 同じ箇所を、あとでもう 1 回書き換える。補う処理が無くなるので、クラスにまとめる中身が残らない | 制約ではない |

### 5.9 用語

| 語 | 意味 |
|---|---|
| 置き場 | lane × 時間で値をためるクラス（`LaneTimeTensorStore`）と、その実体 |
| 系列 | 1 つの列の、時刻の範囲の値。範囲の指定（`SeriesRange`）は、系列を 1 つ決める。束は系列の組で、Forward の種類 `PerceptionFromSeries` は束を受け、部品の型 `Series` は、系列を 1 つ足す |
| 届く長さ | 範囲の指定のうち、最も過去まで届く相対位置の大きさ（D44） |
| LB | Actor ごとの置き場の実体。直近の観測と行動を持つ（クラスの名前ではなく、本書での呼び名） |
| 基準点 | 系列を取るときの、lane と時刻の組。行動選択では最新の行、Sample では抽選した行など |
| 範囲の指定 | 1 つの列について、束での名前、基準点からの相対位置の最初と最後、開始より前の埋め方を書いたもの |
| 束での名前 | 範囲の指定が、取った値に付ける、束のキー。置き場の列の名前と違ってよい（行動の列 `action` を、`prev_action` の名前で取る） |
| 束 | 基準点と範囲の指定で、置き場から切り出した値の組。キーは、束での名前である。Forwarder の入力になる |
| 開始直後の束 | エピソードの最初の行を基準点にした束。開始より前は、埋め方の値で埋まる |

## 6. 実装契約

### 6.1 クラス一覧

直前に決まったこと: 新しい機能グループは立てない。足すものは、今ある `tensor_store` と `forwarder`（どちらも、機能カテゴリは 314 テンソル処理）の中に置く。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| `LaneTimeTensorStore` | 変更 | 上書き、lane ごとの書き込み、開始の印、列への書き込み、あとから足す列、範囲つきの取り出し、列を選ぶ位置での読み出しを足す | `tensor_store` |
| `SeriesRange` | 新規 | 範囲の指定（列のキー、束での名前、最初と最後の相対位置、埋め方） | `tensor_store` |
| `MakeSeriesSpecs`（関数） | 新規 | 1 行ぶんの spec と範囲から、束の spec を作る | `tensor_store` |
| `MakeStartSeries`（関数） | 新規 | 1 行から、開始直後の束を作る | `tensor_store` |
| `RequireSameSpecs`（関数） | 新規 | 2 つの spec の組を照合し、違えば ERROR にする（比べる範囲は引数） | `tensor_store` |
| `SpecForwarder` | 変更 | 要る系列の範囲を答える口を足す | `forwarder` |
| `ForwarderBuilder` | 変更 | 求めたときだけ届く列の spec を受ける。部品に範囲を聞いて集めてから、部品を作る | `forwarder` |
| `ForwarderModule` | 変更 | 部品が読む系列の範囲を答える口を足す | `forwarder` |
| `FrameStackModule` | 変更 | 枚数とキーの設定を持ち（不正な値は ERROR にする。§6.8）、範囲を答える。束の道では通すだけ | `forwarder` |
| `SeriesModule` | 新規 | 汎用の部品。置き場の列を、範囲と束での名前を付けて求める。束の道では通すだけ | `forwarder` |
| `PrevActionModule` | 新規 | 専用の部品。`SeriesModule` に決まった設定を与える | `forwarder` |
| `SequenceStackForwarder` | 削除 | 行動選択用の、履歴を持つ Forwarder | `forwarder` |
| `FrameStacker`・`DictFrameStacker` | 削除 | lane ごとにフレームを重ねるクラス | `stacker`（機能グループごと消す。§6.10） |
| Forward の種類の名前と、依頼を作る関数（`anet::rl`） | 変更 | 種類を 2 つにし、枚数とキーの引数を無くす | `forwarder` |
| `ReplayExperienceStorage` | 変更 | 系列の列を、置き場の実体で持つ | `replay_buffer` |
| ReplayBuffer の抽出（`ExtractSamples`、`FindStackStart`、`RingSliceDict`） | 変更・削除 | 3 つの基準点で、置き場から束を取る。重ね直しの関数は消す | `replay_buffer` |
| `ReplayBufferConfig` | 変更 | 重ねる枚数とキーの代わりに、範囲の指定を持つ | `replay_buffer` |
| 抽出できる範囲の管理（`ValidIndexManager`）と、容量の下限の検査 | 変更 | 履歴の余白を、届く長さで受ける（D44） | `replay_buffer` |
| `dqn::Actor` | 変更 | LB を持ち、`MakeAction` の中で書いて取る | `dqn_actor` |
| `dqn::Learner` | 変更 | Sample 用の Forwarder を先に作り、範囲を ReplayBuffer へ渡す。重ねる設定の引数を無くす | `dqn_learner` |
| `CompletedPerception`・`CompletePerception` | 削除 | 開始の印を除き、軸を補う包み | `dqn_learner` |
| `RequirePerceptionSpecs` | 削除 | 依頼の種類を見る照合（`RequireSameSpecs` に置き換える） | `dqn_learner` |
| `DefaultDQNAgent` | 変更 | `ResolveReplayFrameStack` と、開始の印の検査を消す。可視化は、開始直後の束を渡す | `default_dqn_agent` |
| `LearnerConfig::ValidateTopEpisodeLearning` | 変更 | 重ねる枚数の代わりに、届く長さを受ける | `dqn_config` |
| Network の入口（入力を数値表現に変える処理） | 変更 | 下限が −1 の離散の入力で、−1 を全ゼロにする | `nn` |
| `LunarLanderEnv` | 変更 | `obs_include_action` のフラグと処理を消す | `lunarlander` |

名前は、実装計画で、今あるコードの名前の付け方に合わせて直してよい。直したときは、本書の表と §10.5 の草案を合わせて直す。

### 6.2 置き場の公開の口

公開ヘッダは `anet/tensor_store.hpp` の 1 本である。宣言の草案は §10.5 にある。

| 口 | 意味 |
|---|---|
| 構築 | lane ごとの持てる時間の数と、上書きするかを受ける。上書きしない実体は、今と同じく、上限を超えると ERROR にする。lane の数も受けられる。受けないときは、今と同じく、最初の全 lane の書き込みで決まる（P127） |
| `Append`（全 lane） | 全 lane に 1 行ずつ足す。開始の印を渡せる（渡さない呼び方は、今のまま残す。その行は、開始でない行になる） |
| `AppendLane` | lane を 1 つ選んで、1 行足す（ReplayBuffer が、終端の行を lane 1 つにだけ足すため） |
| `ReplaceLane` | lane を 1 つ空にして、渡した行の並びを、時刻 0 から書く（上位エピソード記憶が、lane をエピソード 1 本で差し替えるため。P121） |
| `Write` | 位置の列を渡して、1 つの列に値を書く（Actor が、選んだ行動を最新の行に書く） |
| `AddKey` | 列を 1 つ、あとから足す。すでにある行は、全 lane でゼロになる。足した列は、行を書く口で省け、省いた行はゼロになる（ReplayBuffer が、info の列を足すため。D46） |
| `Take` | 基準点の列、観測の Frame のキー、範囲の指定の列を受けて、束を返す。範囲の指定ごとに、その列の値を、束での名前をキーにして、[基準点の数, 範囲の長さ, …] の形で返す。観測の Frame のキーのうち、どの範囲の指定の名前にもなっていないものは、そのキーのまま、基準点の 1 行で返す |
| `GetLatestTime` | lane の、最新の行の時刻を返す |
| `Gather` | 今の呼び方（全部の列を返す）は変えない。列を選ぶ呼び方を足す（ReplayBuffer が、info の列だけを、先の向きの位置で読むため。D46） |
| `IsHistoryStart` | 位置を 1 つ受けて、その行に、開始の印が付いているかを返す（ReplayBuffer が、エピソードの先頭の行を探すため。P133）。位置は、ほかの口と同じく、lane と時刻である。たまっていない位置と、上書きで消えた位置は、ERROR にする。物理スロットで読む口は、ReplayBuffer の保存に残す（§6.5） |
| `Clear` | 変えない |
| `GetAll`・`GetTimeCount` | 全 lane の行の数がそろっていて、上書きで消えた行が無いときは、今と同じ。そうでない実体で呼ぶと ERROR にする（今の使い手は、全 lane に足す口だけを使うので、変わらない） |

- 時刻は、lane ごとの、書いた順の通し番号である（0 から）。全 lane に足す口は、全 lane の番号を 1 つ進め、lane ごとに足す口は、その lane だけを進める。上書きする実体では、最新の行から数えて、持てる時間の数より古い番号は読めない。番号から、中の位置への変換は、置き場の中に閉じる。
- 列のキーと形は、最初の行の書き込みで決まる（今と同じ）。この列は、どの書き込みでも求め、欠けると ERROR にする（今と同じ）。あとから足せるのは、`AddKey` の列だけで、この列は、行を書くときに省ける。最初の行の書き込みより前に足した列も、省ける列である。すでにある列と同じキーを足す、lane の数が決まる前に足す、足したときと違う形・型・device の値を書くと、ERROR にする。
- lane ごとの口（`AppendLane`・`ReplaceLane`）か `AddKey` を、全 lane の書き込みより先に使う実体は、構築で lane の数を渡す（記憶の ReplayBuffer は、最初の書き込みが、lane 1 つの差し替えになる）。渡さずに使うと、ERROR にする。
- あとから値が決まる列（LB の行動）は、決まるまでの値（未行動の −1）を書いておき、`Write` で書く。
- 同じ列を、違う名前の範囲の指定で、いくつ求めてもよい（D21）。置き場は、渡された範囲の指定を、1 つずつ取る。
- `Take` は、基準点から古いほうへ、範囲の最初の位置まで見て、開始の印が付いた行のうち、基準点にいちばん近い行を探す。範囲のうち、その行より前の位置を、埋め方で埋める。「開始の行を繰り返す」は、その行の値を使う。開始の印が付いた行が見つからなければ、埋めずに、書いてある値を返す。
- 開始の印が付いた行が見つかる前に、たまっていない位置（時刻 0 より前）か、上書きで消えた行に届く範囲は、ERROR にする。開始の印が付いた行より前の位置は、埋めるので読まない。持ち主が、届かない基準点を選ばないようにする（LB は、届く長さ + 1 を、持てる時間の数にする。ReplayBuffer は、「抽出できる範囲の管理」の余白を、届く長さにする。D44）。
- 置き場は、開始の印の付き方（lane の最初の行に付いているか、など）を調べない。開始の印を渡さない `Append` で書いた行と、`ReplaceLane` で開始の印を付けずに書いた行（上位エピソード記憶の、途中から切り出したエピソードの最初の行）は、開始でない行として持つ。開始の印を 1 つも受けていない実体（PPO の rollout と RND の補助学習。どちらも `Take` を使わない。P31）で `Take` を呼ぶと、たまっている範囲は、書いてある値を返し、時刻 0 より前に届く範囲は、ERROR になる。ReplayBuffer の `Push` が、渡された開始の印を調べる今の検査（P129）は、ReplayBuffer に残す。
- 開始の印を渡す口は、印の数を調べる。全 lane の `Append` は、lane の数と同じ数を、`ReplaceLane` は、行の数と同じ数を求め、違えば ERROR にする。`ReplaceLane` に渡す行の数は、1 以上で、持てる時間の数以下にする（外れると ERROR）。
- 置き場は、device と型を、書いたときのまま持つ（今と同じ）。特定の Agent・Env・学習則に依らない。
- 列のキー `action` は、持ち主（Actor と ReplayBuffer）が書くときの名前である。置き場は、キーに意味を持たせない。どの列が観測の Frame のキーかは、持ち主が持つ（D45）。
- 置き場の中の値の並び（時刻が先か、lane が先か）は、実装計画で決め、受入 17 で測る。今の置き場は時刻が先、今の ReplayBuffer の保存は lane が先である（P121）。

### 6.3 Forwarder の公開の口

公開ヘッダは `anet/forwarder.hpp` の 1 本である。

| 口 | 意味 |
|---|---|
| `SpecForwarder::GetRequiredSeries` | この Forwarder の入力を、置き場から切り出す範囲を返す。系列を読まない Forwarder は、空を返す（既定）。空でないとき、`GetInputSpecs` は、この範囲で切り出した束の spec を返す |
| `ForwarderBuilder::BuildForwarder` | 依頼、1 行ぶんの spec（観測の Frame の spec）、求めたときだけ届く列の spec（行動。渡さなければ空）を受ける |
| `ForwarderModule::GetRequiredSeries` | この部品が読む系列の範囲を返す。読まない部品は、空を返す（既定）。依頼も受け、`FrameWithStatsUpdate` の依頼では、どの部品も空を返す（§6.4）。受ける spec は、1 行ぶんの spec と、求めたときだけ届く列の spec で、並びの中の位置によらない |
| `ForwarderModule::CreateForwarder` | 変えない。受ける spec は、実際に届く spec（束から作る依頼では、束の spec） |

Forward の種類（`anet::rl`）:

| 種類 | 入力 | 出力 | 使い手 |
|---|---|---|---|
| `FrameWithStatsUpdate`（変えない） | 観測の 1 行 | Frame。正規化の統計を更新する | Agent（経験の受入れ） |
| `PerceptionFromSeries`（新しい） | 束 | Perception | Actor（行動選択）、Learner（Sample）、Agent（可視化） |

`PerceptionFromStack`・`PerceptionFromFrame`・`PerceptionFromSequence` は消す。依頼を作る関数は、枚数とキーの引数を持たない。

### 6.4 部品の動き

| 部品 | `FrameWithStatsUpdate` | `PerceptionFromSeries` | 答える範囲 |
|---|---|---|---|
| `FrameStack` | 通す | 通す（重ねた値は、束に入って届く） | 対象のキーごとに、−(`count` − 1) から 0。埋め方は「開始の行を繰り返す」。`keys.mode = all` の対象は、観測の Frame の全キーである（今と同じ。P90） |
| `Normalize` | 今と同じ | 今と同じ（対象は、スケールをそろえていない、浮動小数の、離散でないキー。P99） | 空 |
| `DropKeys`・`SetSpec` | 今と同じ | 今と同じ | 空 |
| `PrevAction` | 通す | 通す（`prev_action` は、束に入って届く） | 列 `action` を、束での名前 `prev_action` で、−`count` から −1。埋め方は、決まった値の −1 |
| `Series` | 通す | 通す（`output_key` の名前で、束に入って届く） | 列 `input_key` を、束での名前 `output_key` で、`first` から `last`。埋め方は設定のとおり |

- 「答える範囲」の列は、`PerceptionFromSeries` の依頼での答えである。`FrameWithStatsUpdate` の依頼では、どの部品も空を答え、並びは、範囲を集めない（1 行を受けて Frame を返す依頼で、系列を読まない）。この依頼の Forwarder は、行動の spec を渡さずに作れ、`GetRequiredSeries` は空で、入力の spec は、1 行ぶんの spec である。範囲についての検査（E3〜E9・E16・E17）は、`PerceptionFromSeries` の依頼の Forwarder の構築で当たる。Agent は、構築のうちに、行動選択用を試しに作るので（D22）、範囲の設定の誤りは、構築で止まる。
- `FrameStack` が答える範囲の指定は、束での名前が、列の名前と同じである。
- 範囲を答える部品は、並びのどこに書いても、同じ動きになる（範囲は、1 行ぶんの spec を見て答える。§6.3）。ほかの部品（`Normalize`・`DropKeys`・`SetSpec`）は、束のキー（束での名前）に、今と同じ順で働く。
- 並びは、集めた範囲の指定を、束での名前でまとめる。中身（列・範囲・埋め方）が同じものは 1 つにし、違えば ERROR にする（E8）。
- 統計つきの正規化（`running`）の構成で、浮動小数の観測のキーを、別の名前で取ると、その名前の統計が無いので、構築のとき ERROR になる（今ある検査。D31）。正規化の対象にならないキー（P99）は、別の名前で取れる。
- `prev_action` の spec は、離散、クラス数は行動の数、下限は −1、形は [`count`] である。
- n-step 先と skip の終点は、基準点の側で、今と同じく、Replay と Learner の設定が決める（P72）。

### 6.5 持ち主の受け持ち

| 持ち主 | 構築のとき | 動くとき |
|---|---|---|
| Actor | 行動選択用の Forwarder を作り、範囲を聞いて、LB を作る（上書きあり）。LB が答える束の spec と、Forwarder の入力の spec を照合する | `MakeAction` で、観測を計算 device へ移し、観測・未行動の値（−1）の行動・開始の印を LB に書き、最新の行を基準点にして束を取り、Forward して行動を選び、強制行動を反映した行動を LB に書く |
| Learner | Sample 用の Forwarder を作り、範囲を渡して ReplayBuffer を作る。ReplayBuffer が答える束の spec と、Forwarder の入力の spec を照合する。上位エピソード記憶の検査を行う（D43） | `Sample` で束を受け、今の観測・次の観測・skip の終点・probe の観測を Forward する（今と同じ 4 行） |
| ReplayBuffer | 範囲を受けて、系列の列の置き場を作る | `Push` で、Frame・行動・info・開始の印を置き場に書く。`Sample` で、共有のロックの中で、抽選した 3 つの基準点から束を取る。info は、標本の時刻から先の向きの位置を作り、位置で読む口で、info の列だけを読む（今と同じ値。P123）。先読みと混合は、内側の `Sample` を呼ぶ（今と同じ） |
| Agent | 取り込み用の Forwarder を作る。行動選択用を試しに作り、範囲と束の spec、出力の spec を照合する（D22） | 経験の受入れは今と同じ。可視化は、1 行から開始直後の束を作って Forward する |

- `MakeAction` は const の口なので（P111）、LB の持ち方（書き換えられるメンバにするか、口を変えるか）は、実装計画で決める。[実装 レビュー観点](../quality/impl.md) に沿う形にする。
- 評価の Actor も、自分の LB を持つ（P43）。
- ReplayBuffer は、info のキーの一覧を持つ。置き場に無い info のキーが届いたら（`Push` でも、差し替えでも）、`AddKey` で足す。info を渡さない行（終端の行）と、info の一部のキーを持たないエピソードの行は、その列を省いて書き、ゼロになる。今は、差し替えではゼロになり、終端の行では、前に書いた値が残る（P124・P125）。終端の行は、抽出の基準点にならないので、unroll を使わない構成の `Sample` の値は変わらない。
- 書き出し（`ExportLastEpisode`）は、位置で読む口で全部の列を読み、ReplayBuffer が、観測・行動・info に分ける。エピソードの先頭は、最後の行から古いほうへ、置き場の、開始の印を読む口（`IsHistoryStart`。位置は、lane と時刻）で探す（今と同じ探し方で、残っている行と、長さの上限で止まる。P133）。切り出した先頭の行に、開始の印が付いていたかを、書き出したエピソードに持たせ（今の `starts_at_episode_start`）、差し替えは、その値を、最初の行の開始の印として `ReplaceLane` に渡す（ほかの行は、開始でない行である）。エピソードの割引収益の計算は、保存の `IsHistoryStart`（物理スロットを受ける口。次の箇条）で、最後の行のスロットから古いほうへ進み、開始の印の行が残っていれば、その行で終わり、上書きで消えていれば、残っているいちばん古い行で終わる（今と同じ。多くても、lane あたりの容量の行だけ進む）。
- ReplayBuffer の保存（`ReplayExperienceStorage`）の、物理スロットを受ける `IsHistoryStart` は、口の形を変えずに残す。中で、物理スロットを、置き場の時刻に直して、置き場の `IsHistoryStart` を呼ぶ（時刻を、lane あたりの容量で割った余りが、物理スロットである。ReplayBuffer は、置き場を、上書きする実体として、lane ごとの持てる時間の数を、保存の lane あたりの容量と同じにして作る）。まだ書いていないスロットは、置き場を呼ばずに、偽を返す（今と同じ。P133）。一周したあとは、どのスロットにも、残っている行が 1 つ対応し、その行の印を返す。終端の行のスロットは、偽である（終端の行は、開始の印を付けずに足す）。差し替えた lane の、差し替えで書いていないスロット（長さの位置の終端の行より後ろ）は、偽を返す。移行の前（今）は、前の中身の印が残り、テスト以外で、このスロットを読むのは、ログに出す処理だけである。移行のあとは、ログに出す処理も、このスロットを読まない（次の箇条）。
- 保存の中身をログに出す処理（`DumpToLog`）は、移行のあとは、lane ごとに、残っている行（書いてあって、上書きで消えていない行）だけを、位置で読む口で読んで出す。まだ書いていないスロットと、差し替えた lane の、終端の行より後ろのスロットは、出さない（容量 8 の lane を、長さ 3 のエピソードで差し替えたあとは、スロット 0〜3 の 4 行を出し、4〜7 は出さない）。空の ReplayBuffer では、行を 1 つも出さず、ERROR にしない。移行の前（今）は、容量ぶんのスロットを、書いていないものも、初期の値のまま出す（P133）。
- LB は、Actor の計算 device の上に置く。step ごとに device をまたぐのは、新しい 1 行だけである（今のフレーム積層と同じ。P119）。
- 持ち主は、置き場に最初に書く値の形と dtype を、1 行ぶんの spec と照合する（違えば ERROR）。構築のときの照合（D15・D22）は、同じ関数の答えどうしを比べるので、実際のデータとのずれは、ここで見つける。
- 覚えた系列は、checkpoint に保存しない（Actor の履歴は、今も保存していない）。

次の観測の基準点と、直前の行動（D27）:

次の観測の基準点は、標本の時刻に、実際の n を足した行である（今と同じ。P120）。抽出できる経験では、この行は、いつも書かれている（P132）。`Push` で書いた lane では、抽出できる範囲の上限が、標本の時刻に、未来側の余白（設定の n-step と、`window_rule` の上限の、大きいほう。P132）を足した行が書かれた経験までで（unroll を使う構成では、unroll の条件から決まる上限のほうが小さければ、そこまでに限る）、実際の n は、設定の n-step 以下だからである。差し替えた lane では、標本の時刻に、未来側の余白や、設定の n-step を足した行は、無いことがあるが、実際の n は、エピソードの終わりまでに短くなり、長さの位置に、終端の行を保存するからである。差し替えた lane で、抽出できる時刻の上限は、長さ − 1 − unroll の長さである（P132）。unroll の長さが 0 の構成（上位エピソード記憶を持つ DQN）では、最後の実遷移（時刻は、長さ − 1）まで抽出でき、その基準点は、長さの位置の終端の行である。抽出できる範囲の管理は、ReplayBuffer に残るので（D9）、どの経験が抽出できるかは、`window_rule` を使う構成でも、unroll を使う構成でも、今と変わらない。

この行が何かで、`prev_action` の値が決まる。表の `prev_action` は、専用の部品（`PrevAction`。範囲は −`count` から −1）の値である。汎用の部品で、行動の列を、ほかの範囲で取ったときも、同じ決まり（基準点からの相対位置と、開始の印より前の埋め方）で決まる。

| 基準点の行 | 基準点になる経験 | 開始の印 | `prev_action` |
|---|---|---|---|
| エピソードの途中の行 | n 先までに、エピソードが終わらない経験 | 付かない | 基準点の 1 つ前までの行動。n が 1 なら、最後が、その経験の行動 |
| 終端の行（終端の観測を持つ行） | 打ち切りで終わる経験。上位エピソード記憶の、差し替えた lane では、真の終端で終わる経験も（差し替えは、真の終端でも、最後の観測の写しを持つ終端の行を足す。今と同じ） | 付かない | 同じ取り方で、基準点の 1 つ前までの行動（終端で短くなった n でも同じ） |
| 次のエピソードの開始の行 | `Push` で書いた lane の、真の終端で終わる経験（終端の観測は保存しない。今と同じ） | 付く | 埋める値の −1 だけ |

- 真の終端で終わる経験の next_obs（重ねた観測と `prev_action`）は、学習の契約が保証しない値である（[設計文書 150](../design/150_replay_buffer.jp.md) の §2.3。今と同じ）。値は、上の表の決まりから、いつも同じに決まる。重ねた観測の値は、今と変わらない（受入 20）。
- 終端の行に入っている行動（意味の無い値）は、どの範囲にも入らない。行動の範囲は、基準点より前の位置で終わり（`last` は −1 以下。E5）、終端の行より新しい行があれば、それは開始の行で、開始の行より前は、埋めるからである。
- LB には、終端の行が無い。Actor が、エピソードの終わりの次に受けるのは、開始の印が付いた、次のエピソードの最初の観測である（P132）。

### 6.6 設定キー

`<部品>` は、`DefaultDQNAgent : perception.block.[<部品の名前>]` を指す。

| キー | 型と値域 | 既定 | 意味 |
|---|---|---|---|
| `<部品>.type` | `FrameStack`・`Normalize`・`DropKeys`・`SetSpec`・`PrevAction`・`Series` | 部品ごと | 部品の型。`PrevAction` と `Series` を足す |
| `<部品>.count`（`FrameStack`） | 1 以上の整数 | 4（agent.txt の `stack`） | 重ねる枚数。`frame_stack.count` から移す |
| `<部品>.keys.mode`（`FrameStack`） | `all`・`listed` | `all`（agent.txt の `stack`） | 重ねるキーの選び方。`frame_stack.keys.mode` から移す |
| `<部品>.keys.listed.names`（`FrameStack`） | キーの名前の並び。`listed` のときは 1 つ以上で、どれも観測の Frame のキー | なし | `listed` のときに重ねるキー。`all` のときは、書いてあっても使わない（今と同じ）。`frame_stack.keys.listed.names` から移す |
| `<部品>.count`（`PrevAction`） | 1 以上の整数 | 1 | 持つ行動の数 |
| `<部品>.input_key`（`Series`） | 観測のキーの名前か、`action` | なし（必ず書く） | 置き場の列 |
| `<部品>.first`・`<部品>.last`（`Series`） | 整数。`first` は `last` 以下。観測は `last` が 0 以下、行動は `last` が −1 以下 | なし（必ず書く） | 範囲。基準点からの相対位置 |
| `<部品>.output_key`（`Series`） | キーの名前 | なし（必ず書く） | 束での名前（Perception に出るキー）。`input_key` と同じでもよい |
| `<部品>.fill.mode`（`Series`） | `repeat_first`・`constant` | なし（必ず書く） | 開始より前の埋め方 |
| `<部品>.fill.constant.value`（`Series`） | 数。離散の列では、−1 か、クラスの番号。浮動小数でない dtype の列では、その dtype で値を変えずに表せる数。浮動小数の列では、その dtype に直しても有限の数 | なし（`constant` のとき、必ず書く） | 埋める値。浮動小数の列では、読めた数を、その dtype に直して使う（いちばん近い値に丸まる） |

消すキー: `DefaultDQNAgent : frame_stack.count`・`frame_stack.keys.mode`・`frame_stack.keys.listed.names`、`<LunarLander の Env> : obs_include_action`。旧いキーを書いた設定は、読まれない設定キーの WARN が出て、既定の値で動く。

設定の例:

```
# 専用の部品（LunarLander の移したあとの形）
A1 : perception.structure = stack > prev > norm
A1 : perception.block.[stack].count = 4
A1 : perception.block.[prev].type = PrevAction
A1 : perception.block.[prev].count = 4
DefaultDQNAgent : net.branch.[main_feature].bind = vector, prev_action
DefaultDQNAgent : net.branch.[main_feature].bind_concat_dim = -1

# 汎用の部品で、同じ中身を書いた形
A1 : perception.block.[prev].type = Series
A1 : perception.block.[prev].input_key = action
A1 : perception.block.[prev].first = -4
A1 : perception.block.[prev].last = -1
A1 : perception.block.[prev].output_key = prev_action
A1 : perception.block.[prev].fill.mode = constant
A1 : perception.block.[prev].fill.constant.value = -1

# 汎用の部品で、観測の、もう 4 枚古い範囲を足す形（Atari の観測のキー grid。stack は、既定のまま grid を -3〜0 で取る）
A1 : perception.structure = stack > old > norm
A1 : perception.block.[old].type = Series
A1 : perception.block.[old].input_key = grid
A1 : perception.block.[old].first = -7
A1 : perception.block.[old].last = -4
A1 : perception.block.[old].output_key = grid_old
A1 : perception.block.[old].fill.mode = repeat_first
```

画像だけの観測（Atari）では、畳み込みを平らにした特徴の branch の `bind` に `prev_action` を足すか、`prev_action` を平らにする branch を足して、あとの branch で合流する。Atari の Network は素材の連鎖で入れ替えているので（P93）、足す所は、使う素材の側である。本書は、Atari の既定の設定を変えない。受入 16・17 で使う形は、§7 の「直前の行動を足した Atari の構成」に書く。

### 6.7 Network の入口

- 離散の spec を持つ入力のうち、spec の下限（`min_values`）の最小が −1 のものに限り、−1 の位置を全ゼロ、ほかの番号を one-hot にする。下限は、1 つの値を全体に当てる書き方と、要素ごとの書き方のどちらでも、最小で見る。
- 下限が空か、最小が 0 以上の離散の入力は、今の処理のまま通す（−1 が届いたときの動きも、今と同じ）。
- 下限の最小が、0 より小さくて −1 でない離散の spec は、構築のとき ERROR にする。
- `SetSpec` で、離散のキーの下限を −1 に書き換えると、そのキーでも −1 が全ゼロになる（spec の宣言に従う）。
- 離散の Vector の入力で、長さ 1 の軸を落とす今の動き（[B, 1] を [B, クラス数] にする。P117）は変えない。束と Perception では、`prev_action` は、`count` が 1 でも stack 軸を持つ（D8）。軸が落ちるのは、Network の中の数値表現だけである。

### 6.8 エラーにするもの

どれも `ANET_SYSTEM_ERROR` で止める。E14 のほかは、構築のときに止める。E14 は、ReplayBuffer が info の列を足すとき（info が最初に届いた `Push` か、差し替え）に止める。行の当て方は、設定を読む所から順に、上の行が先に当たる。番号は足した順で、表の行の並びが、当てる順である。

| # | 条件 | 当たる所 |
|---|---|---|
| E1 | `Series` の `first` が `last` より大きい。必ず書くキーが無い。`output_key` が空である。`fill.mode` が 2 つの値のどれでもない | 部品の設定の読み込み |
| E2 | `PrevAction`・`FrameStack` の `count` が 1 未満 | 部品の設定の読み込み |
| E15 | `FrameStack` の `keys.mode` が 2 つの値のどれでもない。`keys.mode = listed` で、`keys.listed.names` が空である | 部品の設定の読み込み |
| E3 | 行動の列を求めたが、行動の spec が届いていない、または離散でない（連続行動） | 部品が範囲を答えるとき |
| E4 | `input_key` が、観測の Frame の spec にも、求めたときだけ届く列の spec にも無い（報酬など） | 部品が範囲を答えるとき |
| E16 | `FrameStack` の `keys.mode = listed` で、`keys.listed.names` の名前が、観測の Frame の spec に無い | 部品が範囲を答えるとき |
| E5 | 観測の列で `last` が 0 より大きい。行動の列で `last` が −1 より大きい | 部品が範囲を答えるとき |
| E6 | 行動の列で、埋め方が「開始の行を繰り返す」 | 部品が範囲を答えるとき |
| E7 | 離散の列で、埋める値が、−1 でもクラスの番号でもない | 部品が範囲を答えるとき |
| E17 | 浮動小数でない dtype の列で、埋める値が、その dtype で値を変えずに表せない（整数の列に小数、型の範囲の外の数）。浮動小数の列で、埋める値が、その dtype に直すと有限でなくなる（float32 の列に 1e40 など） | 部品が範囲を答えるとき |
| E8 | 同じ束での名前を、2 つの部品が、違う中身（列・範囲・埋め方のどれか）で求めた | 並びが範囲を集めるとき |
| E9 | 束での名前が、観測の Frame のキーと同じで、取る列が、そのキーでない（`output_key` に、ほかの観測のキーの名前を書いた） | 並びが範囲を集めるとき |
| E10 | 置き場が答えた束の spec と、Forwarder が答えた入力の spec が違う | 持ち主の照合（D15・D22） |
| E11 | 上位エピソード記憶の長さが、届く長さ + 1 を入れた下限に足りない | Learner の構築（D43） |
| E12 | 下限の最小が、0 より小さくて −1 でない離散の spec | Network の構築 |
| E13 | 観測の Frame に、`action` という名前のキーがある（置き場の行動の列の名前と重なる） | 持ち主の構築 |
| E14 | info のキーが、観測の Frame のキーか、`action` と同じである（置き場の列の名前が重なる） | ReplayBuffer が、info の列を足すとき |

動くときの ERROR: 置き場に、たまっていない位置・上書きで消えた位置・範囲外の lane を求めた（`Take` では、開始の印が付いた行より前の位置は、埋めるので、求めたことにならない。§6.2）。行を書く口（`Append`・`AppendLane`・`ReplaceLane`）で、最初の行の書き込みで決まった列が欠けた、置き場に無いキーを渡した、形・型・device が違う値を渡した。`Write` と、列を選ぶ `Gather` で、置き場に無い列を名指した。`AddKey` で、すでにある列と同じキーを足した。lane の数を渡さずに作った実体で、全 lane の書き込みより先に、lane ごとの口か `AddKey` を使った。最初に書く値の形か dtype が、1 行ぶんの spec と違う。lane ごとに行の数が違う実体か、上書きで消えた行がある実体で、`GetAll`・`GetTimeCount` を呼んだ。渡した開始の印の数が、全 lane の `Append` で lane の数と、`ReplaceLane` で行の数と違う。`ReplaceLane` に渡した行の数が、0 か、持てる時間の数を超える。開始の印の付き方は、置き場では調べない（§6.2）。

数の設定キーに、数として読めない値（整数のキーに小数や文字、空の値）を書いたときは、今ある設定の読み取りが ERROR にする（P122）。E10 は、正しく組んだ構成では起きない（置き場と Forwarder が、同じ関数で答える）。受入 8 では、テストが spec を食い違わせて確かめる。E2 の `FrameStack` の分と、E15・E16 は、今は Agent の `ResolveReplayFrameStack` が調べている検査で（P69）、部品へ移す。当たる所が「部品が範囲を答えるとき」と「並びが範囲を集めるとき」の行は、`PerceptionFromSeries` の依頼の Forwarder の構築で当たる（§6.4）。

黙って別の値で動かすことはしない（E17 は、埋める値が、列の dtype に入れると、別の値（浮動小数でない列）か、有限でない値（浮動小数の列）になる場合を止める。浮動小数の列で、いちばん近い値に丸まることは、止めない）。旧い設定キーだけは、読まれない設定キーの WARN になる（§6.6）。

### 6.9 流れの図

開発者が、現状の想定の図としてよいとした 3 つの流れ（2026-12-07。P36）を、決まった形に合わせて描く。

行動選択の 1 step:

```mermaid
flowchart LR
    RUN["Trainer・評価の Runner"] -- "1 観測と開始の印" --> ACT["Actor"]
    ACT -- "2 最新の行に観測を書く" --> LB["LB（Actor の置き場）"]
    LB -- "3 束（範囲の指定で取る）" --> ACT
    ACT -- "4 束" --> FWD["Forwarder（状態を持たない）"]
    FWD -- "5 Perception" --> ACT
    ACT -- "6 Perception" --> NET["方策と Network"]
    NET -- "7 行動" --> ACT
    ACT -- "8 最新の行に行動を書く" --> LB
    ACT -- "9 行動" --> RUN
```

経験の受入れ:

```mermaid
flowchart LR
    RUN["Trainer"] -- "1 経験" --> AGT["Agent"]
    AGT -- "2 観測、次の観測" --> FWD["Forwarder（Frame を作り、統計を更新する）"]
    FWD -- "3 Frame" --> AGT
    AGT -- "4 Frame・行動と info・報酬・開始の印" --> RB["ReplayBuffer（系列の列と info の列は置き場）"]
```

Sample:

```mermaid
flowchart LR
    LRN["Learner"] -- "1 Sample" --> RB["ReplayBuffer"]
    RB -- "2 基準点を 3 つ選ぶ" --> RB
    RB -- "3 置き場から、同じ範囲の指定で取る" --> RB
    RB -- "4 束を 3 つ" --> LRN
    LRN -- "5 束" --> FWD["Forwarder（状態を持たない）"]
    FWD -- "6 Perception" --> LRN
```

### 6.10 移行対象

直すもの:

| 対象 | 直す内容 |
|---|---|
| `src/core/base/include/anet/tensor_store.hpp`・`src/tensor_store.cpp`・`tensor_store_test.cpp` | §6.2 |
| `src/core/base/include/anet/forwarder.hpp`・`src/forwarder.cpp`・Forwarder のテスト | §6.3・§6.4。`SequenceStackForwarder` を消す |
| `src/core/base/include/anet/replay_buffer.hpp`・`src/replay_buffer_impl.{hpp,cpp}`・Replay のテスト | D9・D10。`stack_count`・`stack_keys` を、範囲の指定に置き換える |
| `src/core/base/src/nn_impl.cpp`・Network のテスト | §6.7 |
| `src/algo/dqn/src/` の `default_dqn_agent`・`dqn_actor`・`dqn_learner`・`dqn_assembler`・`dqn_config`・`dqn_math.hpp`・`dqn_network_model.hpp`・DQN のテスト | §6.5、D42・D43。`stacker.hpp` の読み込みを消す（P115） |
| `src/algo/dqn/src/rainbow_agent.cpp` | Learner の構築の引数が変わる分 |
| `src/env/lunarlander/src/` の env とテスト | D37 |
| `apps/runner/config/agent.txt` | `frame_stack.*` の 2 行を、`perception.block.[stack].*` へ移す |
| `apps/runner/config/LunarLander.txt` | D36。`A1.frame_stack.count` を移す。RND を使う Run プロファイル（`run.@rnd`）の行は、書き換えない（D47） |
| `apps/runner/config/DropMerge.txt`・`GridMaze.txt` と、`frame_stack.` を書いた並びの bat 3 本 | 設定キーを移す（コメントの中の例も直す。P73 の 7 ファイル・20 行） |
| `src/core/base/testdata/rfd0072/` の基準 17 ファイルと `perception_migration.py` | RFD0161・RFD0200 と同じ手順で、`frame_stack.*` の項目だけを入れ替える（P113）。固定の commit は保つ。同じフォルダの README.md の「golden の更新方針」に、本書の入れ替えを 1 行足す。`obs_include_action` を持つ 2 つも、この 17 ファイルに入る。その 2 つの `obs_include_action` の項目は、変えない（D40） |
| [設計文書 135](../design/135_forwarder_and_perception.jp.md) | Forward の種類、部品の動き、範囲を答える口、新しい部品、持ち主の受け持ち |
| [設計文書 150](../design/150_replay_buffer.jp.md) | 保存の系列の列と info の列が置き場であること、束の返し方、範囲の受け取り、info の読み方と、info を渡さない行がゼロになること、保存の中身をログに出す処理が、残っている行だけを出すこと |
| [設計文書 200](../design/200_dqn_agents.jp.md) | Actor が LB を持つこと、行動選択と Sample の流れの図、設定の節 |
| [設計文書 130](../design/130_neural_networks.jp.md) | 入口で、下限が −1 の離散の入力の −1 を全ゼロにすること。§2.2 の、stack 軸を持つキーの説明に、範囲で取ったキー（`prev_action` など）が、長さ 1 でも stack 軸を持つことを足す（D8） |
| [設計文書 010](../design/010_framework_overview.jp.md) | §4.3 の拡張点の表の「Forwarder の部品」の行に、系列を読む部品が範囲を答える口（`ForwarderModule::GetRequiredSeries` と、`anet/tensor_store.hpp` の `SeriesRange`）と、新しい部品（`PrevAction`・`Series`）を足す（P136） |
| [設計文書 110](../design/110_agents_and_learning.jp.md) | §2.2 の、DefaultDQN の Forwarder の作り方の段落を書き換える（P136）。どの依頼の Forwarder も、1 行ぶんの spec から作り、Forwarder が答えた範囲で、Actor が LB を、Learner が ReplayBuffer を作る（D15・D16）。「Sample の入力 spec は ReplayBuffer が返す」は、ReplayBuffer が答えた束の spec と、Forwarder の入力の spec を照合する、に直す |
| [設計文書の一覧](../design/README.jp.md) | 155 の行を足す。135 の行の説明を、書き換えたあとの中身に合わせる |
| [設計文書 020](../design/020_user_guide_run.jp.md) | `obs_include_action` の説明を、新しい部品の使い方に書き換える（重ねる設定のキーは、この文書に出ない。検索語 `frame_stack`、0 件） |
| [設計文書 220](../design/220_atari_env.jp.md) | 重ねる設定のキーと、行動選択の側の履歴の説明（33 行）を直す |
| [categories.json](../../reports/tools/categories.json) | 314 の行から、`stacker` を外す |
| 設計文書の新設: `docs/design/155_lane_time_tensor_store.jp.md` | 置き場と、系列の取り方（範囲の指定、束での名前、埋め方、束の形、あとから足す列、持ち主の受け持ち） |
| `CONTEXT.md` | 「Forward の種類」「Forwarder の部品」「直前行動観測」「prev-action trio」「stack 軸」を直し、「束」「範囲の指定」を足す |
| ADR | 0107 を足し、0095・0094・0096 の先頭に注記を足す |
| wiki | RFD0142 のサマリ、ADR 0107 のサマリ（新設）、ADR 0094・0095・0096 のサマリ、314・318・321・324・322 のトピック別まとめ |

設計文書は、部品と設定の名前で検索して洗った（下の K6。範囲は `docs/design` の `*.jp.md`、2026-12-12、当たったのは 12 ファイル）。直すのは、上の表の 9 つ（010・020・110・130・135・150・200・220 と、文書の一覧）で、115・140・212 は直さない（下の「直さないもの」）。

```
K6  Forwarder|LaneTimeTensorStore|frame_stack|FrameStack|stacker|obs_include_action|stack_count|stack_keys|GetSampleObsSpecs
```

消すファイル:

| ファイル | 中身の行き先 |
|---|---|
| `src/core/base/include/anet/stacker.hpp`・`src/stacker.cpp` | lane ごとに重ねる処理は、置き場の `Take` になる。開始の lane を今の Frame で塗る決まりは、埋め方「開始の行を繰り返す」になる |
| `src/core/base/src/stacker_test.cpp` | 6 件のテストの中身（開始で全スロットを埋める、古い順に並ぶ、reset した lane だけ空にする、対象外のキーを通す、枚数 1、出力が中のバッファと独立）は、置き場のテストと、行動選択の流れのテストへ移す |

ビルドの定義に、`stacker` を書いた行は無い（検索語 `stacker`、範囲は追跡している CMakeLists.txt と `*.cmake`、0 件）。

置き場を変えるときの扱い（消すファイルは上の 3 つ）:

| 見るもの | 扱い |
|---|---|
| 位置に依る計算 | 当たらない。消す 3 ファイルに、自分の置き場から別の場所を割り出す箇所は無い（検索語は下の K5、範囲は消す 3 ファイル、0 件） |
| 旧いパスを書くファイル | 直すもの: 設計文書 135・150・200 の、実装の箇所の表（`stacker.hpp`・`stacker.cpp` を指す 3 行）、categories.json、wiki のトピック別まとめ（実装のあとの書き戻しで直す）。直さないもの: 課題記録（9 ファイル）、ほかの RFD と実装計画（`docs/memo/` の 7 ファイル）、CHANGELOG.md、設計文書の英訳（3 ファイル）、道具が作る生成物（`reports/stats/` の 2 ファイル）。検証資材と、Git の設定（`.gitattributes`・`.gitignore`）に、`stacker` を書くものは無い（検索語 `stacker`、範囲は追跡しているファイルのうち `docs/memo/done/` を除くもの。2026-12-11） |
| 人が道具を起動して作り直すもの | 設計文書の英訳（翻訳の工程）と、統計の生成物（統計の道具）は、実装の中では直さない。次に道具を回したときに直る |
| 移る先が無いリンク | 設計文書 3 本のリンクは、表の行ごと、置き場のファイルを指す行に書き換える。課題記録と、ほかの RFD のリンクは、直さない（過去の記録で、リンクは切れたままになる） |

```
K5  __FILE__|source_location|testdata|current_path
```

直さないもの:

- 過去の記録（`docs/memo/done/` の RFD、実験記録、コミット済みの ADR の本文）。
- テスト用のデータ 5 ファイルの、`obs_include_action` の項目（D40）。rfd0092 の 3 つは、ファイルごと直さない。rfd0072 の 2 つは、`frame_stack.*` の項目だけを入れ替える（上の表）。
- [設計文書 115](../design/115_on_policy_learning.jp.md) と [設計文書 212](../design/212_rnd_lifelong_novelty.jp.md) の、置き場の説明。今ある口の挙動は変えない（D12）。
- [設計文書 140](../design/140_observability.jp.md) の、Perception の図の記録の行。可視化に使う Forwarder と、図の記録は残る。
- 設計文書の英訳（`*.en.md`）。翻訳の工程で追う。
- DropMerge の env の `obs_include_prev_action`（D39）。
- PPO、MuZero、ImageCls のコード（置き場の今ある口は変えない。D12）。

旧い exe が新しい設定を読むと、`perception.block.[stack].count` などが、部品に読まれないキーになり、並びの構築で ERROR になって止まる（P118）。新しい exe が旧い設定を読むと、`frame_stack.*` は Agent の直下の設定キーなので、読まれない設定キーの WARN が出て、重ねる枚数は既定の値で動く。Run の途中で exe と設定を入れ替える使い方は、対象にしない。

### 6.11 ほかの RFD との順序

同じ箇所を触る、まだ実装していない RFD を、部品の名前（`LaneTimeTensorStore`・`ReplayExperienceStorage`・`frame_stack`・`FrameStack`・`PerceptionFrom`）で `docs/memo/` を検索し、解決していない課題が指す RFD と突き合わせた（2026-12-11）。

| RFD | 重なる所 | 扱い |
|---|---|---|
| [RFD0171](0171_replay_eviction_sample_count_10rfd.md)（退去の抽選回数） | ReplayBuffer の保存の、slot ごとの欄 | 重なるのは、学習だけが使う列の側である。どちらが先でも、系列の列の載せ替えと独立に入る。あとに入る側は、保存のクラスの今の形に合わせる |
| RFD0173（内的報酬。暫定） | 直前の行動と直前の報酬を、条件付けに使う | 本書が先。RFD0173 は、本書の部品と置き場を使い、LB に報酬を書く道を足す（§5.6）。RFD0173 が先に実装へ入るなら、本書のステージ 1 を先に済ませる |
| [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（DQN の整理。対応中） | `dqn_actor`・`dqn_learner`・Replay のファイル | 挙動を変えない整理である。ステージの切れ目で入れる。本書のステージの途中に入ったときは、等価の確かめの比べる相手（変更の直前の exe）を、入ったあとの HEAD で取り直す |
| RFD0191（対応中）、[RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md) | `LaneTimeTensorStore` の今ある口 | 今ある口は変えない（D12）。どちらが先でも通る |
| [RFD0217](0217_sail_term_on_all_replay_rows_10rfd.md) | `ReplayExperienceStorage` の、エピソードの割引収益の列 | 学習だけが使う列である。履歴開始の印を読む所は、保存の `IsHistoryStart`（物理スロットを受ける口。残す）を呼ぶ形のままでよい。その中が、置き場の、開始の印を読む口を呼ぶ（§6.5） |

### 6.12 issue の対応表

| ID | 題 | area | 今のコードで確かめた根拠の位置 | 直す決定 | 確かめる受入 |
|---|---|---|---|---|---|
| [issue-20261103-9bd71e](../management/issues/issue-20261103-9bd71e.md) | 直前行動観測の共通部品（`prev_action` フレーム段） | 321_agent_core・318_rl_core・324_dqn・317_metrics | LunarLanderEnv.cpp 59・67・822 行（env ごとの実装）、forwarder.cpp 87〜90 行（部品の型に、行動を足すものが無い） | D24〜D39・D47 | 9〜16 |
| issue-20261128-29cd97 | 直近の系列を並びの外のバッファに置き、Forwarder の部品がいつでも見る形になっておらず、フレーム積層と直前の行動の観測が系列を別々に持つ | 314_tensor・318_rl_core・321_agent_core | forwarder.cpp 583・631 行（部品の中の履歴）、replay_buffer_impl.cpp 753・1238 行（Replay の重ね直し） | D1〜D8・D13〜D19 | 1〜5 |
| issue-20261122-4c0af5 | 観測をためる仕組みが別々に実装されていて、共通の置き場の部品へ載せ替えていない | 318_rl_core・314_tensor・321_agent_core | replay_buffer_impl.hpp 148・207〜215 行（保存の系列の列）、stacker.cpp（フレーム積層の履歴） | D1・D9・D12・D46 | 1〜4・22・23 |
| issue-20261125-d1dfc6 | DQN の Perception の組み立ての決まりが 3 ファイルに分かれ、依頼ごとに「作る → 補う → 照合する」を別々に書いている | 321_agent_core・324_dqn | P109 の各行 | D8・D15〜D17・D41〜D43 | 5〜7 |

補助学習の rollout の置き場（4c0af5 の題の 3 つ目）は、今も `LaneTimeTensorStore` を使っている（P31）。

## 7. 受入

| # | 受入 |
|---|---|
| 1 | 置き場の単体テストが通る。上書き、lane ごとの書き込み、列への書き込み、範囲つきの取り出し（2 つの埋め方、開始をまたぐ範囲、長さ 1 の範囲が stack 軸を持つこと）、lane を空にして書き直す口、開始の印を位置で読む口、範囲の指定を 1 つも渡さない取り出し、lane ごとに行の数が違う実体、上書きで一周したあとの読み出し、§6.8 の動くときの ERROR を含む。あとから足した列（すでにある行が全 lane でゼロ、省いた行がゼロ、すでにある列と同じキーで ERROR）と、列を選んで位置で読む口も確かめる |
| 2 | 同じ経験の列を、LB と ReplayBuffer に入れ、同じ step の行を基準点にして取った束が、値まで一致する（重ねた観測と、行動の列）。エピソードの先頭、真の終端の次と打ち切りの次の行（どちらも、次のエピソードの開始の行）、強制行動の step を含む。終端の行は、ReplayBuffer だけにあるので（§6.5）、受入 10 で確かめる。行動の範囲を求めた構成で、容量を小さくして一周させた ReplayBuffer と、上位エピソード記憶で途中から切り出したエピソードを、抽出できる位置の全部で取り、消えた行を読みに行かない（D44）。ReplayBuffer の観測を読む口（可視化の accessor と、書き出したエピソードの観測）が返すキーは、観測の Frame のキーだけである（行動と info の列が混ざらない。D45） |
| 3 | ステージ 1 の等価: 4 環境で、変更の直前の HEAD の exe と、ステージ 1 を終えた exe が、同じ seed で全レコード一致する（下の「等価性の比べ方」） |
| 4 | PPO の rollout と、RND の補助学習の今あるテストが、テストのコードを変えずに通る |
| 5 | Forward の種類が 2 つである。検索 S1・S2 が 0 件 |
| 6 | d1dfc6 の事象が残っていない。検索 S3・S4・S5 が 0 件。照合の関数（`RequireSameSpecs`）の定義に、Forward の種類の名前と、JSON への変換が出ない |
| 7 | 重ねる設定のキーが移っている。検索 S6 が 0 件。Agent から Learner へ、重ねる設定を渡す引数が無い |
| 8 | §6.8 の表の E1〜E17 が、それぞれテストで ERROR になる。1 つの行に 2 つ以上の条件があるときは、条件ごとに確かめる |
| 9 | 専用の部品と、同じ中身を書いた汎用の部品（§6.6 の例）が、同じ入力から、同じ Perception（キー、spec、値）を出す |
| 10 | `prev_action` の値が、どの流れでも D27 のとおりである。行動選択（開始直後は −1、次の step は直前の出力、強制行動の次の step は強制行動）、Sample（obs は 1 つ前まで。next_obs は、§6.5 の表のとおりで、基準点が、エピソードの途中の行と終端の行なら、その 1 つ前まで、次のエピソードの開始の行なら −1。n-step が 1 と 3 の両方で、表の 3 つの行を、それぞれ確かめる。打ち切り、`Push` で書いた lane の真の終端、差し替えた lane の真の終端、終端で短くなった n を含む）、可視化（−1） |
| 11 | 行動選択で Network に入った `prev_action` と、同じ step の行を基準点にして ReplayBuffer から取った `prev_action` が一致する（テストで、決まった行動の列を流す） |
| 12 | Network の入口: 下限が −1 の離散の入力で、−1 が全ゼロ、ほかが one-hot になる。下限が 0 の離散の入力の出力は、変更の前と同じである。`count` が 1 の `prev_action` が、入口で [B, 行動の数] になる |
| 13 | ステージ 2 の等価（部品を書かない Run）: GridMaze・DropMerge・Atari で、ステージ 1 を終えた exe と、ステージ 2 を終えた exe が、同じ seed で全レコード一致する |
| 14 | LunarLander の等価: 既定の Run プロファイルで、移す前（ステージ 1 を終えた exe と、その設定）と、移したあと（ステージ 2 を終えた exe と、その設定）が、同じ seed で一致する。比べ方と除くものは、下の「等価性の比べ方」と同じである（除くものを足さない）。Run の長さは、どの lane でも、ReplayBuffer に書いた行の数（打ち切りで足す終端の行を含む）が、lane あたりの容量を超えない範囲に収める。既定では、exp step が 500,000 に届く前である（lane あたり 1,953 step まで。打ち切りは、エピソードの 1,000 step ごとに 1 回までなので、終端の行は lane あたり 1 行までで、書いた行は 1,954 行まで。容量は 2,000 行。P120・P135、D38）。Run の記録の `config/config_data.txt` で、Train の Env の `limit_step` が 1,000 以上、lane の数が 256、Replay の容量が 512,000 であることを確かめる。件数の条件のために伸ばすときも、この中に収め、収まらなければ、止めて開発者に示す。観測の次元が変わったために一致しない tag が出たら、外さずに止めて、その tag と差を開発者に示す。一致しなければ D38 のとおりにする |
| 15 | `obs_include_action` が残っていない。検索 S7 が 0 件 |
| 16 | 画像だけの観測（Atari）で、下の「直前の行動を足した Atari の構成」の、行動 1 つの構成が、構築でき、使い捨ての短い Run（名前に `tmp` を入れる。learn の step 1,000 まで）が走る。その Run が、同じ段落の「確かめ方」の 3 つを満たす。成績は見ない（NG2） |
| 17 | 性能: 下の「実時間の比べ方」の閾値を満たす（D48）。満たさないときは、§9 の U4 の分かれ方に従う |
| 18 | 文書が同期している（§6.10 の設計文書、`CONTEXT.md`、ADR、wiki）。設計文書 155 がある |
| 19 | すべてのテストが通り、`git diff --check` が空である |
| 20 | Replay の今あるテスト（重ねる枚数・n-step・lane の数・容量の組み合わせを回すものを含む）が、期待する値を変えずに通る。変えてよいのは、重ねる設定の渡し方（範囲の指定への書き換え）だけである |
| 21 | 汎用の部品で、既定の `FrameStack`（観測の全キーを −3〜0）と並べて、同じ観測のキーを、別の名前と別の範囲（−7〜−4）で取った構成が構築でき、束と Perception に、両方のキーが、求めた範囲の値で入る。LB と ReplayBuffer の両方で確かめる。範囲を答える部品の、並びの中の順を入れ替えても、同じ Perception になる |
| 22 | info を持つ構成（skip の判断の印と、上位エピソード記憶の割引収益）のテストで、決まった info の列を流し、`Sample` の info、書き出したエピソードの info、差し替えたあとの info を、期待する値と比べる。info を渡して書いた行は、渡した値である（移す前と同じ）。info を渡さずに書いた行（終端の行、info が届く前の行、そのキーを持たないエピソードの行）は、ゼロである（D46）。差し替えで、新しい info のキーが増える流れを含む |
| 23 | 開始の印が、書き出しと差し替えで保たれる。書き出したエピソードの `starts_at_episode_start` は、書き出した先頭の行に、開始の印が付いていたかである。真のとき（エピソードの最初の行から書き出した）は、差し替えた lane の最初の行に、開始の印が付く。偽のとき（エピソードの最初の行が上書きで消えていた場合と、最初の行は残っているが、長さの上限で、途中の行から書き出した場合）は、差し替えた lane の最初の行に、開始の印が付かず、`Sample` が、その行より前を読みに行かない（D44）。エピソードの割引収益の計算（`Push` で書いた lane）は、開始の印の行が残っていれば、その行で終わり、上書きで消えていれば、残っているいちばん古い行で終わる。保存の `IsHistoryStart`（物理スロットを受ける口）は、まだ書いていないスロットで偽を返し、一周したあとは、残っている行の印を返す。容量 8 の lane に、`Push` で 8 行を書き（スロット 5 の行に、開始の印が付く）、その lane を、長さ 3 のエピソードで差し替えたあとは、スロット 4〜7 で偽を返す（スロット 0 は、差し替えたエピソードの `starts_at_episode_start` の値で、スロット 1〜3 は偽である）。保存の中身をログに出す処理は、この lane では、スロット 0〜3 の 4 行だけを出す。空の ReplayBuffer では、行を 1 つも出さず、ERROR にならない（§6.5） |

検索の文字列（範囲は、断らなければ `src/` の `.cpp` と `.hpp`。テストを含む）:

```
S1  PerceptionFromStack|PerceptionFromFrame|PerceptionFromSequence
S2  SequenceStackForwarder|DictFrameStacker|FrameStacker
S3  kPerceptionStartKey
S4  CompletePerception|CompletedPerception|RequirePerceptionSpecs
S5  ResolveReplayFrameStack|ReplayFrameStack|FindStackStart|RingSliceDict
S6  frame_stack\.          範囲: apps と src（src/core/base/testdata/rfd0092 と、src/core/base/testdata/rfd0072/README.md を除く）と docs/design の *.jp.md
S7  obs_include_action     範囲: src（testdata を除く）と apps と docs/design の *.jp.md
```

S6 の範囲から除く README.md は、基準を入れ替えた記録で、入れ替える前のキーの名前を書く。S6・S7 は、書いたあとに「旧」「互換」「案内」の語でも検索し、旧いキーを読む処理や、移行を案内する文が残っていないことを確かめる。

等価性の比べ方（RFD0200 §7 の受入 15 と同じ物差し）:

- 比べる 2 つの exe は、それぞれ自分のコミットの出荷の設定で流す（設定キーの移行があるため）。起動時の上書きは同じにする。
- 環境は、LunarLander（4 枚）・GridMaze（1 枚）・DropMerge・Atari（`E1.game=qbert`）。起動時に `backend.$=backend.@deterministic` を付け、`backend.deterministic_algorithms` と `backend.cudnn_deterministic` の実効値が true であることを確かめる。
- 長さは、learn の step 1,000 まで。合否は `src/core/base/testdata/rfd0097/compare_metrics.py` で見る。`--output` の JSON の `old.counts` で、`scalar:37_agent_qtd/01_td_mean` と `scalar:20_eps/10_train_reward` が 1 以上で、`exact_match` が真であること。除くのは、`90_perf/`・`91_resource/`・`92_resource/` で始まる tag だけである。`--allow-lives-values`・`--allow-migrated-edges` は付けない。
- 本書の「全レコードの一致」（G2、P11、受入 3・13）と、受入 14 の一致は、この道具が比べるレコードの一致を指す。道具が比べるのは、`metrics.jsonl` の、種類が `scalar` と `trace` のレコードで、上の 3 つの始まりの tag を除く。ほかの種類のレコードは、比べない（P134）。
- 件数の条件を満たさなければ、learn の step 10,000 まで伸ばして取り直す。一致しなければ、原因を調べ、実装を止めて開発者に示す。
- 比べる相手の exe を作り直すときに変えてよいのは、比べる相手のコミットを取り出して build することだけである（コードは変えない）。

直前の行動を足した Atari の構成（受入 16・17）:

- 土台は、Atari.txt の既定の Run プロファイルの連鎖（`run.$` の既定）である。Agent は `DefaultDQNAgent` で、Network の配線は、`value_stream` と `adv_stream` の branch が `iqn_fusion` を読む形である（P130）。
- Atari.txt は変えない。足す設定は、起動時に渡す作業用の設定ファイルか、起動時の上書きに書く。Network の配線は、素材の適用で戻るので（P93）、どの素材とプロファイルに書いて下の実効設定にするかは、実装計画で決める。
- 実効設定は、Run の記録の `config/config_data.txt` に出る形で書く（P131）。行動 1 つの構成（受入 16）は、`count` を書かない（既定の 1）。行動 4 つの構成（受入 17 の C）は、`count` を 4 にし、行動を平らにする branch を通す（D34）。

```
# 行動 1 つの構成（受入 16）
DefaultDQNAgent.perception.structure = stack > prev > norm
DefaultDQNAgent.perception.block.[prev].type = PrevAction
DefaultDQNAgent.net.branch.[value_stream].bind = iqn_fusion, prev_action
DefaultDQNAgent.net.branch.[value_stream].bind_concat_dim = -1
DefaultDQNAgent.net.branch.[adv_stream].bind = iqn_fusion, prev_action
DefaultDQNAgent.net.branch.[adv_stream].bind_concat_dim = -1

# 行動 4 つの構成（受入 17 の C）
DefaultDQNAgent.perception.structure = stack > prev > norm
DefaultDQNAgent.perception.block.[prev].type = PrevAction
DefaultDQNAgent.perception.block.[prev].count = 4
DefaultDQNAgent.net.branch.[prev_feature].bind = prev_action
DefaultDQNAgent.net.branch.[prev_feature].structure = Flatten
DefaultDQNAgent.net.branch.[value_stream].bind = iqn_fusion, prev_feature
DefaultDQNAgent.net.branch.[value_stream].bind_concat_dim = -1
DefaultDQNAgent.net.branch.[adv_stream].bind = iqn_fusion, prev_feature
DefaultDQNAgent.net.branch.[adv_stream].bind_concat_dim = -1
```

- 確かめ方（3 つ）: Run の記録の `config/config_data.txt` に、上の行が、その値で出ている。Run の記録の `dot/net.structure.dot` に、`input: prev_action` の節がある（P131）。Run のログに、`prev_action` がどの branch の `bind` にも書かれていないという WARN（P102）が出ていない。

実時間の比べ方（D48。RFD0201 §7 の受入 15 と同じ形）:

- 128 lane の Atari の構成（Atari.txt の既定の `run.train.num_envs = 128`）で、1 秒あたりの exp step を比べる。ゲームは、比べる Run のあいだで同じにする。
- A は、ステージ 1 に入る直前の HEAD の exe である。B は、そのステージを終えた exe を、既定の設定（並びに、新しい部品を書かない）で流す。C は、ステージ 2 を終えた exe で、上の「直前の行動を足した Atari の構成」の、行動 4 つの構成である。
- ステージ 1 の終わりに A・B を、ステージ 2 の終わりに A・B・C を、交互に 3 巡以上流す（使い捨ての Run で、名前に `tmp` を入れる）。
- C の Run は、上の「確かめ方」の 3 つを満たすものだけを数える。1 本でも満たさなければ、その回に流した A・B・C は数えず、設定を直して、3 巡以上流し直す。
- 測る区間は、学習を始めるまでの待ち（実効設定の `DefaultDQNAgent.learner.update_warmup_steps`。単位は exp step）が過ぎたあとの 20 万 exp step である。
- Run ごとの値は、tag `90_perf/12_exp_step_per_sec` の record のうち、横軸の exp step が測る区間に入り、値が有限のものの中央値である（P131）。値が無い record と、値が有限でない record は、入れない（平均が始まる前は、有限の値が出ない。P134）。測る区間に、有限の値の record が 1 つも無い Run が出たら、その回に流した Run は、どれも数えず、原因を調べてから、3 巡以上流し直す。構成ごとの値は、その構成の Run ごとの値の中央値である。数える単位は Run である。
- B の値が、A の値の 97% 以上である。C の値も、A の値の 97% 以上である。
- ステージのあいだに、ほかの RFD の変更が入ったときだけ、ステージ 2 の A を、ステージ 2 に入る直前の HEAD の exe にする（§6.11）。

## 8. 成功の測り方

| ゴール | 測り方 |
|---|---|
| G1 | 系列を持つ実装が 1 つである（受入 5・6 の検索 S2・S5 が 0 件）。行動選択と Sample の束が一致する（受入 2） |
| G2 | 受入 3・4・17・20・22・23 |
| G3 | 設定だけで、LunarLander（受入 14）と Atari（受入 16）に直前の行動を足せる。部品を書かない Run は変わらない（受入 13）。汎用の部品で、観測のキーの過去の範囲を足せる（受入 21） |
| G4 | §6.12 の 4 件が、受入の項番で確かめられる |

効果（止まり方が減るか、成績が上がるか）は測らない（NG2）。

先送りしたもの:

| 先送りしたもの | 理由 | 作る条件 |
|---|---|---|
| LB に報酬を書く道 | 別の関心（RFD0173） | §5.6 |
| Sample と Forward を包む口、読む側の基底、別の名前で取った列への正規化の統計、有効かどうかの列 | 別の関心（使い手が出たときの仕事） | §5.6 |
| 取り出しをまとめて読む形 | 実験の結果が要る（U4） | §9 の U4 |

## 9. 未決

| # | 未決 | 暫定の既定と理由 | 決め方 |
|---|---|---|---|
| U4 | 置き場で足す処理の実時間（P15） | 見積もり（下）で進め、受入 17 で測る。閾値を満たさなければ、まず、取り出しをまとめて読む形に直す。それでも満たさなければ、直前の行動を Frame に保存する形（§5.8）へ戻すかを、開発者に聞く | 開発者の選択（2026-12-06） |
| U5 | 範囲外の候補: キーを連結する汎用の部品（観測のキーへ行動を連結する形を、並びで作りたくなったとき） | 本書では作らない。起票の候補にする | 起票の候補として示す |
| U6 | 範囲外の候補: クラス構成の指針（§10.4 の 9 行と 5 つの問い）を置く先 | 本書では行わない（ハーネスの変更である）。AI の見立ては、差分で確かめやすい 4 行は実装レビュー観点、設計のときの 5 行と問いは RFD のグリルの決まり | 課題に記録した（[issue-20261212-371793](../management/issues/issue-20261212-371793.md)。開発者の選択、2026-12-12） |

U3（統一観測に `prev_action` が届くか）は、コードで答えが出たので閉じた（届かない。P114。2026-12-11）。U7（LunarLander の既定の Run が、ReplayBuffer が一周したあと、移す前の exe と数値で一致しなくなること）は、開発者が受け入れると決めたので閉じた（D38。2026-12-12）。U1（LunarLander で RND を使う Run プロファイルの扱い）と U2（実時間の受入の比べ方と閾値）は、開発者が、推奨の既定で埋めると決めたので閉じた（D47・D48。2026-12-12）。番号は詰めていない。

実時間の見積もり（測っていない）:

| 所 | 頻度 | 今 | 変更のあと |
|---|---|---|---|
| 行動選択 | env の 1 step に 1 回（全 lane をまとめて） | `DictFrameStacker` が、全 lane の履歴をずらして 1 枚書き、重ねた値を写して返す（Atari の 128 lane・4 枚で、約 3.6 MB の写し） | 置き場に 1 行書き、範囲の位置をまとめて読む（同じ量の写し）。行動を 1 列書く（整数が lane の数だけ） |
| Sample | 学習の更新 1 回に 1 回 | 標本ごとに、3 つの基準点で、範囲を探して切り出す（P30） | 置き場から、3 つの基準点で取る。行動の列を求めた構成では、整数が、標本の数 × 範囲の長さ × 3 だけ増える（P16） |

どちらも、運ぶ量は今と同じ桁である。受入の閾値（3%）の半分を超えるかは、見積もりからは言えない。開発者は、測らずに進めて受入で測る扱いを選んだ（U4）。

## 10. グリルの材料

この章は、決定ではない。グリルで使った材料である。開発者の発言と AI の案を分けて書く。

### 10.1 再グリルの材料（2026-11-24）

決定ではない。再グリルで使う材料である。詳しくは [0200_forwarder_public_interface_rework_10rfd.md](0200_forwarder_public_interface_rework_10rfd.md) の §10.4 にある。

- 2026-10-03 の版の「フレーム段のクラス」「経路」「実装対象」は、[0161_observation_pipeline_10rfd.md](0161_observation_pipeline_10rfd.md) が実装される前の形（`ObservationPipeline`）で書かれていた。RFD0161 は実装済みで、RFD0200 が、その公開の口を作り直した。再グリルでは、RFD0200 の口（依頼ごとに Forwarder を作る。部品は登録する）を前提に書き直す。
- RFD0200 の口に照らした机上の確かめ（2026-11-24。試作はしていない）: 口を変えずに載る。行動を入力の Dict に入れる仕事は、並びの手前（Actor と Agent）が行い、入口は、行動選択・経験の受入れ・可視化の 3 つになる。入った行動を Perception に混ぜる仕事は、並びの部品でも、NN の `bind` でもできる。
- 開発者のイメージ（2026-11-24 の発言）: 「とりあえずActionも入力に入れておいて、ActionConcatForwarder（仮）をかましたらそれがPerceptionに混ぜられるイメージ」。混ぜる場所を、並びの部品にするか、NN の `bind` にするかを、再グリルで決める。
- 開発者の案（2026-11-24 の発言）: 直近の系列（状態・行動・報酬・終端の情報）を貯めるバッファを並びの外に置き、部品がそれを見る形。採ると、`prev_action` を Frame のキーとして保存しない形になりうる（ReplayBuffer には行動の列が既にある）。RFD0200 の決定の一部も変わるので、どちらを先に再グリルするかも含めて決める。

### 10.2 グリルの材料（2026-12-04）

決定ではない。グリルで使う材料である。起点は、Montezuma の Greedy の止まり方を Evaluation Trace で見た会話（2026-12-03〜04）で、そこで見た事実は実験記録にまだ無い。

- 起点の観察（2026-12-03 の Trace）: Montezuma で、ロープの下端で RIGHTFIRE を押し続けて止まった。NOOP を 1 歩入れると、次の RIGHTFIRE で跳んだ。押しっぱなしの FIRE では跳び直せないが、画面には直前に FIRE を押していたかが映らない。直前の行動が 1 つ分かれば見分けられる。
- 開発者の発言（2026-12-04）: 「RFD0142 を入れるなら、Grid な Observation のみの現状にどう離散なアクションを入れるかが悩ましい」。
- AI の案（2026-12-04）: 画像だけの観測（Atari の `grid`）に離散の行動を入れる 3 案。

| | A: 畳み込みのあとで連結する | B: 行動を画像の平面にする | C: 行動で特徴を変調する |
|---|---|---|---|
| 形 | 直前の行動の one-hot（Montezuma は 18 次元）を別のキーに持ち、畳み込みを平らにした特徴に連結する | 行動の番号を一定値で塗った平面をフレームに重ね、畳み込みの入口へ入れる | 行動から作った係数で、畳み込みの特徴を掛け算と足し算で調整する（FiLM の型） |
| 事例 | NGU・Agent57 は、直前の行動を入力に含める（[rnn_family_rl_survey_2026-12-02.md](../../reports/survey/rnn_family_rl_survey_2026-12-02.md) §4.4。Network のどこに入れるかは、この資料では確かめていない）。TorchRL の LastAction は直前の行動を別のキーに書く（[torchrl_survey_2026-11-20.md](../../reports/survey/torchrl_survey_2026-11-20.md) §11.3） | MuZero の Atari は、過去の行動を平面にしてフレームに重ねる（記憶による。原典は確かめていない） | Atari の価値学習での例は確かめていない |
| anet での作り | `bind` で連結する。MuZero の GridMaze の dynamics の網が、`bind = hidden_state, action_one_hot` で同じ連結をしている（[GridMaze_muzero.txt](../../apps/runner/config/GridMaze_muzero.txt)） | 平面を作る部品が新しく要る。畳み込みの入口のチャンネル数が変わる | 変調する層が新しく要る |
| 速さ | ほぼ変わらない | 入口のチャンネルが増える分、少し重い | 少し重い |
| 保守性 | 画像の経路（フレームの積み上げから畳み込みまで）と、画像だけを見る RND を変えない | RND の入力と Q の入力を分けて扱う必要がある | 部品が増える |
| 弱み | 18 次元が畳み込みの特徴（512 次元）に埋もれないかは試すまで分からない | 全画素に同じ値を塗るので無駄が多く、畳み込みが一定値を読むよう学ぶ必要がある | 作りが重い |

- AI の推し（2026-12-04）: A。A にしたときにグリルで決めること:
  1. 混ぜる場所。NN の `bind` か、並びの部品（2026-11-24 の開発者の連結の案）か。
  2. 持つ行動の数。直前の 1 つか、フレームと同じく積むか。
  3. IQN での位置。τ と混ぜる前（混ぜる前の特徴の大きさへ戻す層が要る）か、混ぜたあとの価値と優位の流れか。
  4. RND の入力。行動ごとに新しさが割れないように、RND の predictor と target の `bind` は `grid` のままにするか。
  5. 設定を書く場所。Atari の網は `net.@` の素材を `DefaultDQNAgent.$` のチェーンで入れ替えていて、`run.@` から branch を書いても素材の適用で戻る（[Atari.txt](../../apps/runner/config/Atari.txt) の `DefaultDQNAgent.@nature` の下のコメント）。
- 開発者の発言（2026-12-04）: 「まあいくつかのパターン試すんでしょうね」。AI の読み: 上の 1〜3 の組を設定で切り替えられる形にするか、どの組を作るかをグリルで決める。
- 開発者の発言（2026-12-04）: 本書の範囲は実装と機能の確かめまでで、実験での確かめはゴールの外にする。

その後の扱い（2026-12-11）: 1 は `bind`（D25）、2 は部品の `count`（D29）、4 は変えない（D35）になった。3 と 5 は、Network の設定の書き方で、本書は決めない（§6.6 の末尾）。

### 10.3 グリルの材料（2026-12-06）

「開発者の決定」と書いた箇条のほかは、決定ではない。グリルで使う材料である。起点は、本書と、関係する課題の範囲を整理した会話（2026-12-06）である。

- 開発者の決定（2026-12-06）: [issue-20261128-29cd97](../management/issues/issue-20261128-29cd97.md)（直近の系列を並びの外のバッファに置き、Forwarder の部品が共有して見る仕組み）を、本書の対象に加える。理由は、フレーム積層と直前の行動は、履歴をためて参照する点が同じで、仕組みを同時に整えたいためである。実装の順は、共有するバッファを入れてフレーム積層を載せ替えるのを先にし（挙動を変えない）、`prev_action` を足すのをあとにする。
- 開発者の決定（2026-12-06）: 置き場の実装の共通化（[issue-20261122-4c0af5](../management/issues/issue-20261122-4c0af5.md)）は本書に入れず、本書の実装のあとのリファクタリングにする。考え方は「まず需要に答え、そのうえでリファクタリングとして整合を取る」である。この決定は、2026-12-08 に改まった（P52。近く来る LSTM で書き換えにならない形を選んだ）。
- 開発者の案（2026-12-06。開発者は、案であって決定ではないと述べた）:
  1. 共有するバッファは、設定に沿って作った各 Forwarder に要件を聞き、集めてまとめた結果に沿って作る。すべてをためると、資源を無駄に使うためである。
  2. 要件の例は、入力のどのキーをためるか（「すべて」も指定できる）、経験のどの要素（観測・行動・報酬など）をためるか、最大で何 step 分をためるか、である。
  3. 必要な情報が取れるなら、少し広めにためてもよい（絞り込みが面倒な要素がある場合）。
- AI の読み（2026-12-06。机上の整理で、コードでは確かめていない）:
  1. まとめた要件は、行動選択の側ではバッファの作り方を決め、Sample の側では ReplayBuffer が標本ごとに返す束の中身を決める。
  2. 29cd97 の対応方針にある AI の整理（部品が読むものは、依頼に渡す spec に現れている必要がある）と、この案は合う。要件が、束の spec の元になる。
  3. まとめ方は、キーと要素は和集合、step 数は最大で足りる見込みである。

### 10.4 再グリルの記録（2026-12-06〜12-12）

問いごとに、開発者の答えと、AI の推奨を書く。途中の図・選択肢の比較・ヘッダの草案の全文は、手元の控え（`.scratch/summary/grill-rfd0142_full_20261211.html`・`grill-rfd0142_full_20261211b.html`。追跡されないファイル）にある。

| 問い | 開発者の答え | AI の推奨 |
|---|---|---|
| ゴールと非ゴール | 合意（2026-12-06）。書き直しに合意（2026-12-08） | — |
| 置き場で足す処理の実時間（P15）の扱い | 結果ごとの分かれ方で決める（2026-12-06） | 同じ |
| S1: 合意した図のどこまでを作るか | 図のとおり作る（2026-12-07） | 同じ |
| S2: 置き場の実装をどこまで共有するか | ReplayBuffer の保存も、同じクラスに載せ替える（2026-12-08） | 同じ（開発者の発言 P48・P49 を受けて出し直した） |
| T1: 学習用のバッチを作る手順の受け持ち | 束まで Replay、Forward は Learner（2026-12-10） | 同じ |
| T2: 範囲の指定の出どころ | 部品の設定に書き、出来た Forwarder が答える（2026-12-11） | Agent 全体の設定から Agent が作る形だった |
| T3: LB の 1 step に入れるもの | 観測と行動まで（2026-12-11） | 同じ |
| T6: 範囲を答える口を置く型 | 今の `SpecForwarder` に足す（2026-12-11） | 最初は、広げた型を足す形だった。開発者の問いで改めた |
| T7: 直前の行動を Perception に出す形 | Network の入口で one-hot。未行動は −1 で、入口で全ゼロ（2026-12-11） | 最初は、部品が one-hot を作る形だった。開発者の問いで改めた |
| T8: 部品の型 | 専用と汎用の両方を作る（2026-12-11） | 専用だけだった |
| T9: LunarLander の今の入れ方 | 新しい部品へ移し、env のフラグを消す（2026-12-11） | 同じ |
| T10: d1dfc6 の扱い | 本書の題材に入れる（2026-12-11） | 同じ |
| 細部の一覧（14 件） | 推奨で埋める（2026-12-11） | 同じ。14 件のうち、LunarLander の RND のプロファイルの既定は、起草で前提の誤りが分かり、§9 の未決に置いた（のちに D47） |
| 別モデルの検討の問い 1: 汎用の部品で、同じ列を別の名前で取れるようにするか | 範囲の指定に、束での名前を足す（2026-12-12） | 同じ。別モデルも同じ案を推した |
| 別モデルの検討の問い 2: 行動に付く info を、置き場に載せるか、ReplayBuffer に残すか | 置き場に載せる（2026-12-12） | ReplayBuffer に残す（別モデルも同じ）。info が束にならず、列があとから増えることを理由にした（P123・P124） |
| 別モデルの検討の問い 3: LunarLander の既定の Run が、ReplayBuffer が一周したあと、移す前と数値で一致しなくなることを、受け入れるか | 受け入れる（2026-12-12） | 同じ。別モデルも、行動を観測と同じ行に置く形は推さなかった |
| 残る未決 2 件（LunarLander で RND を使う Run プロファイルの扱い、実時間の受入の比べ方と閾値）の扱い | 推奨の既定で埋める（2026-12-12） | 同じ。実時間の比べ方には、直前の行動の部品を足した構成（C）と、ステージ 2 の比べる相手を、AI が足して示した（D48） |

開発者の発言の要旨は、前提の表（§4）の「過去の判断」「守る線」の行に、日付つきで書いた。

AI の整理（机上の整理で、試作はしていない）:

- 入れる道を 1 本にする形（2026-12-07。開発者は、材料として残すとした）: 経験の受入れが、LB と ReplayBuffer の両方へ書く形。置き場は 2 つ、取る決まりは 1 つ、入れる道も 1 つになる。Actor の置き場は Actor ごとにあり、受入れは Agent の側なので、持ち主をまたぐ道が要る。本書の形（Actor が自分で書く）の土台の上に、あとから作れる。
- LB と ReplayBuffer の違い（2026-12-08。開発者が、合っているとした）: 実体は 2 つ要る。直近の履歴と Replay の保存は別のデータで、書き手も、ロックも、device も別である（P44・P45）。実装は 1 つにできる。
- 共有するものと、持ち主に残るもの（2026-12-08）: 入れる口、取る口、範囲の指定は共有する。基準点を決めることと、ReplayBuffer の `Push`・`Sample` は、持ち主に残る。
- 口の切れ目を確かめる問い（2026-12-10。サーベイを受けて直した）: (1) 使う側が 2 回に分けて呼ぶと、あいだで状態が変わって壊れるか。(2) 2 つの手順は、同じ知識か、同じ状態を使うか。(3) あいだの差し替えは、構築のときに選べば足りるか。(4) まとめると、使う側が知ることが減るか。(5) 近く来る変更と使い手を 1 つずつ当てて、変える所を数える。ロック・スレッド・device は、まとめるかどうかの基準にせず、口の契約に書く。
- クラス構成の指針の案（2026-12-10。9 行。置く先は §9 の U6）: (1) 分ける単位は、処理の順ではなく、変わりそうな設計判断で決める。(2) 1 つの口の後ろにまとめるのは、分けて呼ぶと壊れる手順と、同じ知識・同じ状態を使う手順である。(3) まとめた口を既定の入口にし、差し替えは、構築のときの引数で受ける。(4) 部品を順に呼ぶ役は、層ごとに置き、どれをどの順で呼ぶかの判断だけを持たせる。(5) 同じ層の部品は、互いを知らない。(6) 状態は、書き換える手続きと同じ部品に置き、書き手を 1 つにする。(7) ロックは、守る状態と一緒に置く。(8) 機能を足すときは、本体に分岐を足す前に、同じ口の包みか並びで足せるかを見る。(9) 共通化は、同じ知識を表す実例がそろってから行う。ただし口は、近く来る需要で書き換えにならない形にする。
- one-hot にする場所の比較（2026-12-11。開発者の求めで、観点別に比べた）: 誰の関心か、今の分担との一貫性、型の情報、拡張は、Network の入口が有利。未行動の扱いと、層の独立性は、部品が有利。性能は互角。外の事例は、両方ある（P96）。
- LunarLander の等価の理屈（2026-12-11。動かしていない。ReplayBuffer が一周するまでの区間の話である。D38）: 今は、env が `vector` 12 次元を出し、4 枚重ねて [B, 4, 12] になる。移したあとは、`vector` [B, 4, 8] と、`prev_action`（番号。−4 から −1 の範囲）を、Network の入口で one-hot [B, 4, 4] にして、最後の軸で連結し、[B, 4, 12] になる。エピソードの先頭でも、今の「開始の 1 枚を繰り返す」（その 1 枚の行動は未行動で全ゼロ）と、移したあとの「行動は −1 で埋める」が、同じ値になる。LunarLander.txt に正規化の設定は無い（P104）。

### 10.5 公開ヘッダの草案（2026-12-11。2026-12-12 に、束での名前と、info の列の口を足し、レビューの指摘への対応で、開始の印を読む口を足した。名前は仮）

```cpp
// ---- anet/tensor_store.hpp（RL に依らない層。置き場と、束の決まり） ----
namespace anet {

    /// 範囲の指定: 1 つの列から、基準点の前後のどこからどこまでを取るか。
    struct SeriesRange {
        std::string key;       // 置き場の列（観測のキー、行動）
        std::string name;      // 束での名前（束と Perception のキー）
        int64_t first = 0;     // 範囲の最初。基準点からの相対位置（過去は負）
        int64_t last = 0;      // 範囲の最後
        SeriesFill fill;       // 開始より前の埋め方（開始の行を繰り返す／決まった値）
    };
    // 観測 4 枚:  {"grid",   "grid",        -3,  0, 開始の行を繰り返す}
    // 直前の行動: {"action", "prev_action", -1, -1, 決まった値の -1}
    // 古い 4 枚:  {"grid",   "grid_old",    -7, -4, 開始の行を繰り返す}

    /// 1 行ぶんの spec と範囲から、束の spec を作る（キーは name）。置き場と Forwarder が、同じ関数を使う。
    /// input_specs のキーのうち、どの name にもなっていないものは、1 行の spec のまま入る。
    TensorSpecMap MakeSeriesSpecs(const TensorSpecMap& input_specs, const TensorSpecMap& extra_specs,
                                  std::span<const SeriesRange> ranges);
    /// 置き場を通さずに、1 行から「開始直後の束」を作る（可視化が使う。Take と同じ埋め方）。
    TensorDict MakeStartSeries(const TensorDict& row, const TensorSpecMap& extra_specs,
                               std::span<const SeriesRange> ranges);

    class LaneTimeTensorStore {
    public:
        /// capacity は lane ごと。lane_count が 0 なら、最初の全 lane の書き込みで決まる（今と同じ）。
        explicit LaneTimeTensorStore(int64_t capacity, bool overwrite_oldest = false, int64_t lane_count = 0);

        // 系列を入れる口
        void Append(const TensorDict& lanes);                                            // 今のまま
        void Append(const TensorDict& lanes, std::span<const uint8_t> history_starts);   // 印の数は、lane の数と同じ
        void AppendLane(int64_t lane, const TensorDict& row, bool history_start);
        /// lane を 1 つ空にして、rows（[行の数, …]）を時刻 0 から書く。行の数は、1 以上で capacity 以下。印の数は、行の数と同じ。
        void ReplaceLane(int64_t lane, const TensorDict& rows, std::span<const uint8_t> history_starts);
        void Write(const std::string& key, std::span<const LaneTimeIndex> at, const torch::Tensor& values);
        /// 列をあとから足す。row は、1 行ぶん（lane の軸なし）の手本で、形・型・device だけを使う。
        /// すでにある行は、全 lane でゼロ。足した列は、行を書くときに省け、省いた行はゼロになる。
        void AddKey(const std::string& key, const torch::Tensor& row);

        // 系列を取る口
        /// ranges ごとに、key の列を、name のキーで返す。frame_keys のうち、どの name にも
        /// なっていないキーは、基準点の 1 行で返す。時刻は、lane ごとの通し番号。
        TensorDict Take(std::span<const LaneTimeIndex> bases, std::span<const std::string> frame_keys,
                        std::span<const SeriesRange> ranges) const;
        int64_t GetLatestTime(int64_t lane) const;

        // 位置で読む口
        TensorDict Gather(std::span<const LaneTimeIndex> indices) const;                 // 今のまま（全部の列）
        /// 足す: 列を選んで読む。
        TensorDict Gather(std::span<const LaneTimeIndex> indices, std::span<const std::string> keys) const;

        /// 足す: その行に、開始の印が付いているか。
        bool IsHistoryStart(const LaneTimeIndex& at) const;

        // 今のまま: Clear。GetAll, GetTimeCount は、全 lane の行の数がそろっていて、上書きで消えた行が無い実体だけ
    };
}

// ---- anet/forwarder.hpp ----
namespace anet {
    class SpecForwarder : public Forwarder {
    public:
        virtual const TensorSpecMap& GetInputSpecs() const = 0;     // 今もある
        virtual const TensorSpecMap& GetOutputSpecs() const = 0;    // 今もある
        /// 足す: 入力を、置き場から切り出す範囲。系列を読まないものは、空を返す。
        /// 空でないとき、GetInputSpecs() は、この範囲で切り出した束の spec を返す。
        virtual std::vector<SeriesRange> GetRequiredSeries() const { return {}; }
    };

    class ForwarderBuilder final : public ModuleBase {
    public:
        /// input_specs は、1 行ぶんの spec。extra_specs は、部品が求めたときだけ届く列の spec（行動）。
        std::shared_ptr<SpecForwarder> BuildForwarder(const ForwarderRequest& request,
            const TensorSpecMap& input_specs, const TensorSpecMap& extra_specs = {}) const;
    };

    class ForwarderModule : public ModuleBase {
    public:
        virtual void ValidateForwardKinds(const std::optional<std::vector<ForwardKind>>&) const {}
        virtual std::shared_ptr<SpecForwarder> CreateForwarder(const ForwarderRequest& request,
            const TensorSpecMap& input_specs) const = 0;            // 変えない
        /// 足す: この部品が読む系列の範囲。並びが、部品を作る前に集める。
        virtual std::vector<SeriesRange> GetRequiredSeries(const ForwarderRequest& request,
            const TensorSpecMap& input_specs, const TensorSpecMap& extra_specs) const { return {}; }
    };
}
namespace anet::rl {
    inline constexpr char kForwardKindFrameWithStatsUpdate[] = "FrameWithStatsUpdate";  // 変えない
    inline constexpr char kForwardKindPerceptionFromSeries[] = "PerceptionFromSeries";  // 束から Perception
    ForwarderRequest MakeFrameWithStatsUpdateRequest();
    ForwarderRequest MakePerceptionFromSeriesRequest();   // 枚数とキーの引数は無い
}

// ---- 使う側 ----
// 経験の受入れ（Agent。今と同じ行）
frame_intake_ = builder.BuildForwarder(MakeFrameWithStatsUpdateRequest(), frame_specs);
// Learner
sample_perception_ = builder.BuildForwarder(MakePerceptionFromSeriesRequest(), frame_specs, action_specs);
replay_buffer_ = MakeReplay(..., sample_perception_->GetRequiredSeries());
// Actor（MakeAction の中）
lb_.Append(obs + {"action": 未行動の -1}, episode_start);
auto bundle = lb_.Take(latest_bases, frame_keys, perception_->GetRequiredSeries());
auto action = network(perception_->Forward(bundle));
lb_.Write("action", latest_bases, action);
// ReplayBuffer（info。Push と Sample の中）
if (!has_info_key("decision")) store_.AddKey("decision", info_row);     // 置き場に無い info のキーが届いたとき
auto info = store_.Gather(positions_from_sample_time, info_keys);       // 標本の時刻から先の向き
// ReplayBuffer の保存（書き出し。エピソードの先頭を探す。first は、lane の中の時刻）
while (first > oldest && !store_.IsHistoryStart({lane, first})) --first;
// ReplayBuffer の保存（割引収益の計算。slot は物理スロット。今と同じ行で、保存の IsHistoryStart を呼ぶ）
if (IsHistoryStart(lane, slot)) break;
// ReplayBuffer の保存の IsHistoryStart(lane, slot) の中（物理スロットを、置き場の時刻に直す。§6.5）
//   そのスロットに、残っている行が無い（まだ書いていない。差し替えで書いていない） → false
//   残っている行がある → store_.IsHistoryStart({lane, その行の時刻})        // 時刻 % lane あたりの容量 == slot
// 可視化（Agent）
auto bundle = MakeStartSeries(obs, action_specs, perception->GetRequiredSeries());
```

### 10.6 別モデルの検討の記録（2026-12-11）

起草のあと、別のモデル（Opus）に、会話を渡さずに草案を読ませた。論点は 20 件で、原文は手元の控え（`.scratch/rfd0142/other-model-opus-20261211.md`。追跡されないファイル）にある。事実の指摘は、どれもコードで確かめてから直した。

| # | 指摘 | 扱い |
|---|---|---|
| 1 | ReplayBuffer の履歴の余白が「重ねる枚数 − 1」のまま残り、行動の範囲を求めると、一周したあとに消えた行を読む | D44・P116 を足し、受入 2 に足した。LunarLander の一周したあとの差は、開発者が受け入れると決めた（2026-12-12。D38） |
| 2 | 置き場の口に、載せ替えに足りない所がある（時刻の意味、lane ごとに書いた実体での今ある口、あとから決まる列、lane を空にする口） | §6.2・§10.5 に書いた（P121） |
| 3 | G3 の後半（観測のキーの過去の範囲を足せる）が、既定の設定では成り立たない | 開発者が、範囲の指定に束での名前を足す形を選んだ（2026-12-12）。D8・D21・D31、§6.2・§6.4・§6.8、受入 21 を直した |
| 4 | 正規化の対象は、観測の Frame のキーではなく、spec で決まる | P99・D32・§6.4 を直した |
| 5 | Network の入口は、長さ 1 の軸を落とす | P117・D34・§6.7 を直した（今の動きを保つ） |
| 6 | 「spec の下限が −1」の定義が曖昧 | §6.7 に定義を書き、退けた案に 2 行足した |
| 7 | 行動に付く info を置き場に入れることに反対 | 開発者が、置き場に載せると決めた（2026-12-12。§10.4）。載せ方は、D46・§6.2・§6.5 に書いた |
| 8 | 旧い exe が新しい設定を読むと、ERROR で止まる | P118・§6.10 を直した |
| 9 | 次の観測の直前の行動が「その経験の行動」になるのは、n-step が 1 のときだけ | D27・受入 10 を直した（P120） |
| 10 | 構築のときの照合は、同じ関数の答えどうしの比べになる | §6.5 に、最初の書き込みの照合を足した。§6.8 に、E10 の位置づけを書いた |
| 11 | 統一観測に `prev_action` は届かない。代わりに、観測を読む口に行動が混ざりうる | U3 を閉じ、D45 を足した（P114） |
| 12 | 受入 14 の外す手段が無い。等価の区間は、上書きと余白を通らない | 受入 14 を直し、受入 20 を足した |
| 13 | 移行対象に抜けがある（設計文書 220、wiki の ADR のサマリ） | §6.10 に足した |
| 14 | ADR 0107 の文言が、§6.5 と合わない | ADR 0107 を直した |
| 15 | 用語集の「直前行動観測」の、未行動の値 | 用語集を直した |
| 16 | 置き場の列の名前 `action` と、Frame のキーの衝突 | E13 を足した |
| 17 | 部品が範囲を答えるときに見る spec と、並びの中の位置 | §6.3・§6.4 に書いた。範囲を答える部品は、並びの位置に依らない（D31） |
| 18 | 置き場の中の値の並び | 実装計画で決める（§6.2） |
| 19 | 「Series」が、部品の型・範囲の指定・Forward の種類の 3 つに出る | 変えない。3 つとも「系列」を扱うもので、§5.9 に語を足した |
| 20 | 非ゴールを外すと単純になるか | 3・7 の問いに含めた。行動を観測と同じ行に置く案は、§5.8 に足した |

## 11. 関連

- [0161_observation_pipeline_10rfd.md](0161_observation_pipeline_10rfd.md) — 観測の加工を Forwarder の並びにした RFD。D3 を、本書が決め直す。
- [0200_forwarder_public_interface_rework_10rfd.md](0200_forwarder_public_interface_rework_10rfd.md) — Forwarder の公開の口。D10・D13・D14・D15 を、本書が決め直す。等価性の比べ方の元。
- [0191_rnd_raw_error_and_recent_learning_10rfd.md](0191_rnd_raw_error_and_recent_learning_10rfd.md) — `LaneTimeTensorStore` を作った RFD。§8.5 に、載せ替えの対応表がある。
- [0173_intrinsic_reward_novelty_10rfd.md](0173_intrinsic_reward_novelty_10rfd.md) — 直前の行動と報酬を、条件付けに使う案（暫定）。
- [0032_lunarlander_obs_include_action_10rfd.md](done/0032_lunarlander_obs_include_action_10rfd.md) — LunarLander の env の側の入れ方（本書で、新しい部品へ移す）。
- [0040_dropmerge_prev_action_obs_10rfd.md](done/0040_dropmerge_prev_action_obs_10rfd.md) — DropMerge の env の側の入れ方（残す）。
- [0057_native_stack_dim_handling_10rfd.md](done/0057_native_stack_dim_handling_10rfd.md) — 重ねた軸を、Network の入力の spec に持つ契約。
- [0083_action_context_retire_10rfd.md](done/0083_action_context_retire_10rfd.md) — 強制行動を `MakeAction` の入力にした RFD。
- [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md) — 履歴開始と、開始の Frame の写しで埋める決まり。
- ADR 0107 — 本書の D13〜D16 の記録。ADR 0095 を改める。
- サーベイと作業ノート: [class_design_principles_survey_2026-12-09.md](../../reports/survey/class_design_principles_survey_2026-12-09.md)、[recent_history_and_replay_storage.md](../../reports/notes/recent_history_and_replay_storage.md)、[batch_assembly_ownership.md](../../reports/notes/batch_assembly_ownership.md)、[torchrl_survey_2026-11-20.md](../../reports/survey/torchrl_survey_2026-11-20.md)、[rnn_family_rl_survey_2026-12-02.md](../../reports/survey/rnn_family_rl_survey_2026-12-02.md)。
