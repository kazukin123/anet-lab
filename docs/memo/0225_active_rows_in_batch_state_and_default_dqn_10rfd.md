# RFD0225: BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる

> 2026-12-13 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 起点: 2026-12-13 の会話。開発者が、対応方針の大枠（§9 の 1）を示して課題 2 件を起票させ、続けて、2 件をまとめて扱う暫定 RFD の起票を指示した。
> 課題: 2 件（§8 の対応表）。どちらも機能追加で、後のほうが前のほうに依存する。

## 1. 目的と問題

### 1.1 問題

Runner の 1 step は、Actor に lane の数だけの行の観測を渡して行動を受け、Learner に同じ数の行の経験を渡す（P1）。2 人が交代で打つゲームの Env で、席ごとに別の Agent が打つと、エピソードは lane ごとに別々に進むので、どちらの席が打つ番かは lane ごとに違う。同じ呼び出しの中に、ある Agent が手を決める lane と、決めない lane が混ざる。両方の席を同じ Agent が打つ構成と、相手を Env の中で打たせる構成では、全部の行が手を決める行になり、この問題は起きない。

- **口に、行を区別するものが無い**（[issue-20261213-edb222](../management/issues/issue-20261213-edb222.md)）。`BatchState` が持つのは、観測と、行ごとの bool 3 本（done・truncated・episode_start）だけである（P2）。複数の Agent を束ねる Agent を作ると、手を決めない行を子に伝える口を、rl.hpp の外に別に定義することになる。
- **既存の DQN は、手を決めない行を受け取れない**（[issue-20261213-0ae4e3](../management/issues/issue-20261213-0ae4e3.md)）。Actor は、合法な行動が無い行で止まり、渡された全部の行を履歴に足す（P8・P9）。Replay の Push は、全部の lane の行を 1 行ずつ積む（P13）。

### 1.2 ゴール

- 題材の課題 2 件がすべて片付く。
- `BatchState` の行ごとのフラグで、「受け取った Agent が扱う行」を、行動選択と経験の両方で伝えられる。
- DefaultDQN が、§5.7 の制限の外の構成で、フラグに偽の行がある観測と経験を受け取れる。真の行だけが、行動として使われ、Replay に積まれる。
- フラグに対応していない Agent と、DefaultDQN の制限に当たる構成は、偽の行を受け取った時点で止まる。偽の行が、黙って学習に入らない。
- フラグを立てない構成（今あるすべての Env・Runner・出荷の設定）は、結果が前後で同じである。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **複数の Agent を束ねる Agent そのもの**を、範囲に入れない。本当の制約ではない。別の関心で、開発者が範囲の外に置いた（§9 の 1）。本書は、束ねる側が守る前提（§5.8）だけを書く。作る条件: 席ごとに別の Agent を束ねる構成を組むとき。
- **2 人対戦・手番・役を表す仕組み**（Env の口、Runner の進め方）を、範囲に入れない。本当の制約ではない。別の関心である。フラグは、ゲームの語を持たない行の性質として置く（U1）。作る条件: 上と同じ。
- **PPO・MuZero・ImageCls を、偽の行に対応させること**を、範囲に入れない。本当の制約ではない。別の関心（Agent ごとの学習の作り）で、題材の課題が挙げるのは DefaultDQN だけである。これらは、偽の行で止める側に置く（U6）。作る条件: その Agent を、束ねる構成の子にする需要が出たとき。
- **観測の履歴を持つ構成、skip、NoisyNet のエピソードごとの保持を、偽の行に対応させること**を、範囲に入れない。本当の制約ではない。別の関心（lane ごとの状態の持ち方）で、開発者が、最小限の直しの外に置いた（§9 の 1）。偽の行を受け取ったら止める（U10）。作る条件: これらの機能を使う構成を、束ねる構成の子にする需要が出たとき。
- **統計を持つ前処理（報酬スケーラの動的スケール、内的報酬、統計を更新する観測の正規化）と、上位エピソード記憶を、偽の行に対応させること**を、範囲に入れない。本当の制約ではない。別の関心（前処理の口）で、対応させるには、前処理の口に行の印を渡す直しが要り、最小限の直しを超える。偽の行を受け取ったら止める（U10・U13）。作る条件: 上と同じ。
- **Actor の指標と付帯の情報から、偽の行の値を除くこと**を、範囲に入れない。本当の制約ではない。別の関心（診断と表示）で、どの指標が偽の行で歪むかを、起票の時点で確かめていない（U15）。作る条件: 束ねる構成で、子の Actor の指標を読む需要が出たとき。
- **Env と Runner がフラグを立てること**は、しない。本当の制約ではない。フラグを立てるのは束ねる Agent だけで、Env と Runner から見ると、全部の行が有効である（U3）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| `BatchState` の行ごとのフラグ（U1〜U5） | 束ねる側が、手を決めない行を、rl.hpp の口のまま子に伝えられる | edb222 |
| フラグを読んで形を確かめる共通の関数と、偽の行を受け付けない側が呼ぶ共通の検査（U4・U6） | フラグに対応していない Agent が、偽の行を黙って学習に入れない | edb222 |
| DQN の Actor が、偽の行の合法手の検査を飛ばし、全部の lane を forward する（U8） | 空にした行が混ざった観測で、Actor が止まらない | 0ae4e3 |
| Replay の Push が、偽の行を飛ばす（U11） | 真の行だけが、その Agent から見た遷移の並びとして積まれる | 0ae4e3 |
| DQN の Learner の入口の検査が、偽の行を飛ばす（U12） | 空にした行が混ざった経験で、Learner が止まらない | 0ae4e3 |
| 制限に当たる構成を、偽の行を受け取った時点で止める（U10） | 対応していない機能（履歴、skip、統計）に、空にした行が黙って入らない | 0ae4e3 |

### 1.5 成功の測り方

- §7 のビルド・テスト・検索の受入を満たす。
- フラグを立てない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する（受入 A10）。
- フラグに偽の行がある観測と経験を、制限の外の DefaultDQN が止まらずに受け取り、Replay から取り出した遷移に、空にした行が入っていない（受入 A6・A7）。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | Runner の 1 step は、Actor の `MakeAction` に lane の数だけの行の `BatchState` を渡し、同じ状態と行動と報酬と次の状態を `BatchExperience` にして、Learner の `UpdateFromBatch` に渡す | [trainer.cpp](../../src/core/base/src/trainer.cpp) の 609〜648 行 | 対象外 |
| P2 | 事実 | `BatchState` は、観測（obs）と、行ごとの bool 3 本（done・truncated・episode_start）を持つ。`Clone`・`To`・`GetSingle` は 4 つを並べて写し、`ToString` は 4 つを書き出す。`GetSingle` は、src の中で呼ぶ所が無い（検索「GetSingle」で 2 行。定義と、コメントにした呼び出し） | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 486〜536 行、[rl.cpp](../../src/core/base/src/rl.cpp) の 521〜531 行、[issue-20261111-54c7e1](../management/issues/issue-20261111-54c7e1.md) | 対象外 |
| P3 | 事実 | `BatchState` は、Actor の `MakeAction` の引数と、Learner が受け取る `BatchExperience` の state・next_state の両方に入る | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 678〜690・811・828 行 | 対象外 |
| P4 | 事実 | 行動選択に渡す要求（`MakeActionOptions`）は、lane ごとの強制行動を持てる。Learner の `UpdateFromBatch` は、要求を受け取らない | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 379〜411・828 行 | 対象外 |
| P5 | 事実 | 観測の標準の鍵は vector・grid・action_mask の 3 つで、観測を 1 本の入力にまとめる関数（`ToUnifiedObservation`）は action_mask だけを除く | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 199〜210 行、[rl.cpp](../../src/core/base/src/rl.cpp) の 465〜489 行 | 対象外 |
| P6 | 用語 | 「判断」（decision）は、Actor が行動とスキップ長を選ぶ step を指す用語で、スキップを持たない Agent ではすべての step が判断である。行動の info の鍵 `decision` は、DQN の Actor が skip のために立て、偽の行（同じ行動を続けている行）も Replay に積む | [CONTEXT.md](../../CONTEXT.md) の 134〜136 行、[rl.hpp](../../src/core/base/include/anet/rl.hpp) の 576〜577 行、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1945 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1586 行 | 対象外 |
| P7 | 事実 | Agent の中で合法手のマスクを読むのは、DQN 系だけである。PPO・MuZero・ImageCls の src には、読む処理が無い（表の下の検索「mask を読む Agent」で、dqn の外は PPO のテストの 1 行だけ） | 表の下の検索「mask を読む Agent」（2026-12-13） | 対象外 |
| P8 | 事実 | DQN の Actor は、合法手のマスクに合法な行動が無い行があると、履歴や skip の状態を変える前に止まる。Rainbow も、同じ Actor を使う | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1699〜1704 行、[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp) の 57〜78 行、[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 124 行 | 対象外 |
| P9 | 事実 | DQN の Actor は、観測の加工（Perception）が過去の行を求めるときに、lane ごとの履歴を持ち、渡された全部の lane の行を履歴に足す。出荷の設定は、観測を 4 枚重ねる | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1606〜1612・1716〜1744 行、[agent.txt](../../apps/runner/config/agent.txt) の 184〜186 行、[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md) | 対象外 |
| P10 | 事実 | skip は、lane ごとに、続けている行動と残りの回数を持つ。NoisyNet の保持方式 episode は、forward に渡るエピソードの開始の印を lane ごとに読む。出荷の設定は、skip が無効で、保持方式は call である | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1747〜1749・1860 行〜、[nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 399・433 行、[agent.txt](../../apps/runner/config/agent.txt) の 224・418 行 | 対象外 |
| P11 | 事実 | DefaultDQN と Rainbow の `UpdateFromBatch` は、受け取った経験の next_state のうち、打ち切りの行の合法手のマスクを確かめ、合法な行動が無いと止まる | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1096 行、[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 145 行 | 対象外 |
| P12 | 事実 | DefaultDQN の `UpdateFromBatch` の前処理（報酬スケーラ、内的報酬、観測の取り込み）は、全部の行に掛かる。報酬スケーラの `Scale` は、動的スケールのとき、統計を更新する。出荷の設定は、報酬スケーラの動的スケールが有効（reward_std）、内的報酬が無効、観測の正規化が none である。正規化のモードは none・constant・running の 3 つで、観測の取り込みは、統計を更新する要求で組む | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 552・1104〜1126 行、[scaler.hpp](../../src/core/base/include/anet/scaler.hpp) の 95〜100 行、[forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 97〜99 行、[agent.txt](../../apps/runner/config/agent.txt) の 3・189・364〜366 行 | 対象外 |
| P13 | 事実 | DQN の Learner は、受け取った経験を、そのまま Replay の `Push` に渡す。`Push` は、報酬の行の数が lane の数であることと、lane ごとのエピソードの継ぎ目が続いていることを確かめてから、lane ごとに 1 行ずつ積む。次の局面は、同じ lane に次に積んだ行として持つ。打ち切りのときだけ、次の観測を別に積む | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1905 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1496〜1511・1554〜1631 行 | 対象外 |
| P14 | 過去の判断 | Replay の frame の履歴の始まりは、Push のときの `episode_start` で決める。`Push` は、「lane の最初の実の Push は `episode_start` が真、以降は、直前の実の Push の `done` か `truncated` と一致」を、全部の lane で先に確かめ、違えば止める | [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)、[CONTEXT.md](../../CONTEXT.md) の 234〜236 行 | 対象外 |
| P15 | 事実 | Replay を包む部品が 2 つある。先読み（`PrefetchingReplayBuffer`）の `Push` は、先読みが動いている間、経験を浅く写して、あとで内側の `Push` に渡す（動いていなければ、すぐ渡す）。上位エピソード記憶の取り込みの `Push` は、内側に渡したうえで、全部の lane の報酬とエピソードの長さを足す。この部品は、DQN の Learner が、`learner.top_episode.enabled` が true のときに組む。出荷の設定は、上位エピソード記憶が無効である | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 2557〜2575・3096〜3145 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1087〜1119 行、[agent.txt](../../apps/runner/config/agent.txt) の 308 行 | 対象外 |
| P16 | 事実 | 行動の情報の基底の型（`BatchActionInfo`）は、行動・info・付帯の情報・初期優先度のヒントを受け取る公開の構築子と、それぞれを読む口を持つ。Replay の `Push` は、行動の情報を、この基底の口で読む。受け取った行動の情報を別の型へ変換する処理は、src のテスト以外に無い（表の下の検索「行動情報の型の変換」で 0 行） | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 574〜632 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1514〜1547 行 | 対象外 |
| P17 | 過去の判断 | 行動選択に添える入力は、その回の `MakeAction` の引数の構造体（`MakeActionOptions`）で渡す。入力が増えるときは、同じ構造体の欄として足す | [ADR 0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md)（Consequences） | 対象外 |
| P18 | 過去の判断 | 強制行動は `MakeAction` の入力とし、Actor の出力を、そのまま実行する。行動から作る値（ヒント、skip の判断、直前の行動）は、どれも実行された 1 つの行動から作る | [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) | 対象外 |
| P19 | 過去の判断 | 合法な行動が 1 つも無い行は、行動選択と、打ち切りの観測の受け取りでは止める。合法な行動が無い行でマスクを外す形は、合法でない行動を黙って選ぶので退けた | [ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md)（Considered Options）、[RFD0222](0222_dqn_action_mask_10rfd.md) の §12.2 | 対象外 |
| P20 | 守る線 | skip の途中も、強制行動があっても、方策の処理（forward、探索の乱数、診断の集計）は全部の lane で行い、対象でない lane の結果と乱数を変えない。強制なしの `MakeAction` と、マスクの無い構成の学習の系列は、変えない | [321 Agent 共通基盤のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の「変えるときの条件」、[RFD0098](0098_temporl_skip_policy_10rfd.md) の §4 D2・§5.5、[RFD0161](0161_observation_pipeline_10rfd.md) の §7.2、[RFD0222](0222_dqn_action_mask_10rfd.md) の §1・§10 | 対象外 |
| P21 | 守る線 | 汎用層の型・関数・検証は、特定の Agent・Env・アルゴリズムの名前を持たない。汎用機構の局所的な情報だけで正誤が決まる検査は、個別の実装の中に書かず、共通の処理として置いて利用側から呼ぶ。実データで決まる条件は、実行時に検証する | [AGENTS.md](../../AGENTS.md) の「汎用機構と利用側の責任境界」（388〜410 行） | 対象外 |
| P22 | 守る線 | 現行契約として認識した入力が不正なら `ANET_SYSTEM_ERROR` で止める。エラーの文には、対象の識別子、指定値、期待値を入れる | [AGENTS.md](../../AGENTS.md) の「Fail-Fast 原則」（430〜458 行） | 対象外 |
| P23 | 事実 | `anet::rl::Actor` か `anet::rl::Learner` を継ぐクラスは 12 個ある（表の下の検索「Actor と Learner の実装」）。本体が 10 個（DQN の Actor・Learner、DefaultDQNAgent、RainbowAgent、ImageCls の Actor・Learner、MuZero の Actor・Learner、PPO の Actor・Learner）、テスト用の口が 2 個（StubActor・StubLearner） | 表の下の検索「Actor と Learner の実装」（2026-12-13） | 対象外 |
| P24 | 事実 | 外の事例。PettingZoo の論文は、全員が同時に行動する形では、ターン制のゲームで、行動しない agent にダミーの行動を渡し続けることになる、と書く。RLlib の複数 agent の Env は、観測の辞書に、次に行動する agent の分だけを入れる。EnvPool の非同期の形は、step を終えた Env の分だけを、Env の番号を添えて返す | [作業ノート](../../reports/notes/turn_based_multi_agent_api.md) の 1〜3 | 対象外 |
| P25 | 過去の判断 | 開発者が示した対応方針の大枠。フラグを `BatchState` に置く、扱いを Agent の側に任せる、束ねる側が空にして渡し、経験を席ごとにつなぎ直す、DefaultDQN は最小限の直しにする、など | 開発者の発言（2026-12-13）。§9 の 1 | 対象外 |
| P26 | 事実 | Env と Runner は、`BatchState` を、観測と 3 本の bool の 4 つの値で作る。`BatchState` を名指す src のファイルは 46 個で、うちテストとテスト用の口が 27 個である（表の下の検索「BatchState を使うファイル」） | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 494〜495 行、表の下の検索「BatchState を使うファイル」（2026-12-13） | 対象外 |
| P27 | 事実 | 設計文書は、`BatchState` を「Observation と done、truncated、episode_start をまとめる」と書き、Actor・Learner の口と、`Push` の継ぎ目の検査を書く | [010](../design/010_framework_overview.jp.md) の 49 行、[110](../design/110_agents_and_learning.jp.md) の 30・36 行、[150](../design/150_replay_buffer.jp.md) の 43 行 | 対象外 |

検索（どれも出力を切らずに引いた。2026-12-13）:

```text
GetSingle                  git grep -n "GetSingle(" -- src
mask を読む Agent          git grep -n "ReadActionMask\|kActionMask\|action_mask" -- src/algo   のうち、src/algo/dqn/ で始まらない行
行動情報の型の変換         git grep -n "_cast<.*ActionInfo" -- src   のうち、ファイル名に _test を含まない行
Actor と Learner の実装    git grep -n -E "public (anet::rl::)?(Actor|Learner)\b" -- 'src/*.hpp' 'src/*.cpp'   のうち、ファイル名に _test. を含まない行
BatchState を使うファイル  git grep -l "BatchState" -- src
```

## 3. 現状（2026-12-13 に確かめた）

行番号は `e314991e` の作業ツリーのものである（§2 が挙げる src のファイルに、未コミットの変更は無い）。

### 3.1 口

- `BatchState` の中身と写しは P2、入る場所は P3 のとおりである。行を区別する欄は無い。
- 行ごとに何かを伝える口は、今は 2 つある。強制行動（P4）は、行動選択にだけ渡り、Learner には渡らない。行動の info の `decision`（P6）は、Actor が出す値で、skip の区間の境を表し、偽の行も積む。
- 2 人対戦・手番・役に当たる仕組みは、src と設計文書に無い（`git grep -n -i` で、`two.player`・`2人対戦`・`手番`・`multi.agent`・`マルチエージェント`・`player_id`・`current_player`・`opponent`・`self.play`・`自己対戦`・`対戦相手`・`to_play` を、`src`・`docs/design` の `*.jp.md`・`CONTEXT.md` に引いて 0 行）。

### 3.2 DQN の Actor

- 入口で、合法な行動が無い行を調べて止まる（P8）。束ねる側が、手を決めない行のマスクを全部偽にして渡すと、ここで止まる。
- 履歴を持つ構成では、渡された全部の lane の行を履歴に足す（P9）。空にした行が、その lane の履歴に入る。
- skip と、NoisyNet の保持方式 episode は、lane ごとの状態を持つ（P10）。

### 3.3 DQN の Learner と Replay

- DefaultDQN と Rainbow の `UpdateFromBatch` は、入口で、打ち切りの行の合法手を確かめる（P11）。
- DefaultDQN の前処理は全部の行に掛かり、出荷の設定では、報酬スケーラが統計を更新する（P12）。Rainbow の `UpdateFromBatch` は、入口の検査のあと、Learner に渡すだけである（[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 142〜162 行）。
- Learner は、経験を Replay の `Push` に渡すだけで、ほかでは行を使わない（P13）。`Push` は、全部の lane を 1 行ずつ積み、継ぎ目を確かめる（P13・P14）。
- Replay を包む部品のうち、上位エピソード記憶の取り込みは、全部の lane の報酬を足す（P15）。

### 3.4 ほかの Agent

- PPO・MuZero・ImageCls は、合法手のマスクを読まない（P7）。空にした行を渡しても止まらず、その行を学習に入れる。

### 3.5 外の事例

P24 のとおりである。行動する分だけを抜き出して番号を添える形（RLlib・EnvPool）と、全員の分を渡してダミーで埋める形（PettingZoo の論文が弱みとして挙げる形）の両方がある。本書の暫定の既定は、行の数を変えずにフラグを添える形で、後者に近い。束ねる側が行を抜き出す形を採らない理由は、§9 の 1 にある。

## 4. 未決表

どの行も、グリルで開き直す。「暫定の既定」は AI が置いたもので、起点の会話の方向（§9 の 1）を理由に引く行も、確定した決定ではない。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | フラグの名前と用語 | 欄の名前は `BatchState::active`。行ごとの bool で、真は「受け取った Agent が扱う行」。用語は「有効な行」（active row）。用語集（CONTEXT.md）には、グリルで名前が決まってから足す | 「判断」（decision）は skip の用語で、スキップを持たない Agent ではすべての step が判断なので、言い換えに使えない（P6）。起点の会話は、ゲームの語（ターンなど）を使わないとし、未定義のときを「全部の行が有効」と呼んだ（P25）。rl.hpp と CONTEXT.md に、`active` を別の意味で使う箇所は無い（`grep -n -i -w "active"` で、どちらも 0 行） |
| U2 | フラグの意味 | 置く場所で、読み方が 2 つある。`MakeAction` の state では、真の行で、受け取った Agent が行動を決める。経験の state では、真の行は、その Agent から見た 1 つの遷移としてそろっていて、積んでよい。経験の next_state のフラグは、読まない | 起点の会話の方向（P25）。`BatchState` は両方の場所に入る（P3）ので、1 本の欄で両方に届く。next_state のフラグを読まないのは、行を積むかどうかが、遷移の始まりの側（state）で決まるためである |
| U3 | 未定義の扱いと、立てる側 | 欄が未定義なら、全部の行が有効とする。Env と Runner は、フラグを立てない。今ある 4 つの値での構築は、そのまま通る。未定義と「全部真」は、同じ意味として扱う | 起点の会話の方向（P25）。今ある Env・Agent・Runner を変えずに通すためである（P26）。依存: U1 |
| U4 | フラグの形の検査 | フラグを読む共通の関数（rl.hpp。名前は `ReadActiveRows`）が、§5.2 の表で検査する。定義されていて、bool の 1 次元で行の数が done と同じなら、その値を返す。反すれば `ANET_SYSTEM_ERROR` で止める。フラグを読む側は、この関数を通す | 形の正誤は、汎用機構の局所的な情報だけで決まるので、共通の処理に置く（P21・P22）。同じ役の今ある関数は `ReadActionMask`（P5 の rl.hpp 208〜210 行）で、名前の形をそろえた。依存: U1 |
| U5 | 写す範囲 | `Clone`・`To`・`GetSingle`・`ToString` が、フラグを写す。`ToString` は、フラグが定義されているときだけ項目を足し、未定義なら今の文字列のままにする。`GetSingle` は、未定義なら真を入れる | 起点の会話の方向（P25）。`GetSingle` は呼ぶ所が無い（P2）が、消すのは、呼ばれない関数の課題（§11）の仕事なので、ここでは写すだけにする。`ToString` を未定義で変えないのは、フラグを立てない構成のログを変えないためである |
| U6 | 偽の行を受け付けない側の止め方 | rl.hpp に共通の検査（名前は `RequireAllRowsActive`）を置く。フラグに偽の行があれば、呼び手の名前と最初の偽の lane を入れた文で、`ANET_SYSTEM_ERROR` で止める。未定義か全部真なら、何もしない。偽の行に対応していない Actor の `MakeAction` と、Learner の `UpdateFromBatch` が、入口で呼ぶ。本体では、PPO・MuZero・ImageCls の 6 つの入口である。基盤の外で書く Agent が守ることとして、設計文書 110 に書く | PPO・MuZero・ImageCls はマスクを読まず、空にした行で止まらない（P7）。検査の規則は、フラグだけで決まるので、共通の処理に置く（P21）。呼び手がリポジトリの中にいて、テストで確かめられる。弱みは、基盤の外の Agent が呼ばなければ止まらないことである。退けた形は §9 の 2。依存: U4 |
| U7 | Rainbow の扱い | Rainbow も、DefaultDQN と共有する Actor・Learner・Replay の直しで、偽の行を受け取れる側に入る。Rainbow だけの直しは、入口の検査（U12）だけである。制限（U10）のうち、共有の部品に置くもの（履歴、skip、NoisyNet、上位エピソード記憶）は、Rainbow にも当たる | Rainbow は、同じ Actor を使い（P8）、`UpdateFromBatch` は入口の検査と Learner への受け渡しだけである（§3.3）。共有の Actor を直すと、Rainbow の Actor も空にした行で止まらなくなるので、止める側に置くには、共有の部品に Agent ごとの切り替えが要る。起点の会話が名指したのは DefaultDQN だけ（P25）なので、グリルで確かめる。依存: U8・U11 |
| U8 | DQN の Actor の偽の行 | 偽の行の、合法な行動が無い行の検査を飛ばす。方策に渡すマスクは、偽の行だけ全部真に差し替え、全部の lane を forward する。偽の行の行動・Q・ヒント・付帯の情報は、作るが、呼び出し側が捨てる前提にする。真の行の検査は、今のまま残す | 起点の会話の方向（P25）。方策の処理を全部の lane で行う形は、skip と強制行動の今の決まりと同じである（P20）。マスクを外す形は ADR 0108 が退けた（P19）が、退けた理由は、合法でない行動を黙って選んで実行することで、偽の行の行動は実行しないので、前提が違う（§5.9）。依存: U4・U10 |
| U9 | 偽の行への強制行動 | 偽の行を指す強制行動は、合法の検査から外し、今の手順のまま反映する。結果は、呼び出し側が捨てる。真の行を指す強制行動は、今までどおり調べる | 強制行動は人の操作で、束ねる側が、手を決める Agent へ振り分ける前提にする（§5.8）。今の合法の検査は、Env の観測のマスクで調べる（[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp) の 69〜71 行）ので、空にした行では、どの行動も合法でないと判定される。偽の行の結果は捨てるので、止めずに外す。依存: U8 |
| U10 | 制限（偽の行を受け取ったら止める構成）と、止める所 | §5.7 の表の構成で、偽の行を受け取ったら、その呼び出しの入口で `ANET_SYSTEM_ERROR` で止める。Actor の履歴、skip、NoisyNet の保持方式 episode、報酬スケーラの動的スケール、内的報酬、統計を更新する観測の正規化、上位エピソード記憶の 7 つである。フラグが未定義か全部真なら、どの構成も止めない | 履歴・skip・NoisyNet は、起点の会話が対象の外に置いた（P25。lane ごとの状態に、空にした行が入る。P9・P10）。残りの 4 つは、AI が足した（統計と集計に、空にした行の値が入る。P12・P15）。止める所を実行時の入口にするのは、フラグが実行時のデータで、構築の時点では、偽の行が来るかが分からないためである（P21）。出荷の設定は、動的スケールが有効なので（P12）、子にする DefaultDQN は、設定で切ることになる。グリルで、4 つを制限にするか、対応させるか、そのまま通すかを決める（§9 の 2）。依存: U4 |
| U11 | Replay の Push | `DefaultReplayBuffer` の `Push` は、フラグが定義されていれば、偽の行を飛ばす。継ぎ目の検査、書き込み、n-step の記録、打ち切りの次の観測の書き込みの、どれも行わない。lane が次に `episode_start` を期待するかの状態も、偽の行では変えない。真の行は、今までどおり積む。報酬・行動・ヒントの行の数の検査（lane の数）は、今のまま残す。先読みの `Push` は、経験をそのまま運ぶので、直さない | 起点の会話の方向（P25）。偽の行を飛ばすと、ADR 0044 の継ぎ目の検査（P14）が、その Agent から見た遷移の並びに、そのまま当たる。先読みは、経験を浅く写すので、フラグも一緒に運ぶ（P15）。依存: U4 |
| U12 | DQN の Learner の入口の検査 | 打ち切りの行の合法手の検査（P11）は、state のフラグが偽の行を飛ばす。真の行は、今までどおり調べる | 束ねる側は、偽の行を空にして渡す（§5.8）ので、偽の行の next_state は読まない。検査の関数は DefaultDQN と Rainbow が共有する（P11）。依存: U2・U4 |
| U13 | DefaultDQN の前処理 | 制限（U10）の外の構成では、前処理をそのまま全部の行に掛ける。偽の行の結果は、`Push` が飛ばすので、Replay に入らない | 制限の外の構成（定数のスケール、内的報酬なし、統計を更新しない正規化）では、前処理が、学習の値に効く、行をまたぐ状態を持たない（P12）。定数のスケールが持つのは、直前の呼び出しの clip 率の診断だけで（[scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) の 780〜787 行）、これには偽の行も数える（U15 と同じ扱い）。依存: U10・U11 |
| U14 | 束ねる側が組み直した行動の情報 | DQN の Learner と Replay は、基底の `BatchActionInfo` に入れた行動・info・初期優先度のヒントを、そのまま受け取る。口は足さない。受入 A7 で、基底の型で組んだ経験を DefaultDQN が受け取れることを確かめる | Replay の `Push` は、基底の口で読み、型の変換は無い（P16）。info に `decision` が無ければ、全部の行を判断として扱う（P6 の replay_buffer_impl.cpp 1586 行）。DQN の Learner が、info とヒントのどの鍵を必ず要るとするかは、起票の時点で確かめていない。コードを読めば分かる事実なので、グリルで確かめる |
| U15 | Actor の指標と付帯の情報 | 変えない。Actor の指標（session の累積など）と、返す付帯の情報は、偽の行の値を含んだままにする。偽の行を除く集計は、範囲外の候補にする（工程末の起票の候補で開発者が選ぶ） | どの指標が偽の行で歪むかを、起票の時点で確かめていない。画面とメトリクスに何を出すかは、束ねる側が決める（§1.3）。グリルで、歪む指標の一覧を作ってから決める |
| U16 | 束ねる側の前提をどこまで検査するか | 検査しない。§5.8 の前提のうち、真の行の継ぎ目だけは、`Push` の今の検査が確かめる（U11）。偽の行が空であることは、確かめない | 束ねる側は範囲の外で（§1.3）、空であることを確かめるには、偽の行の全部の観測を読むことになる。利用側の責任に置く（P21） |
| U17 | 足すテストの置き場とタグ | フラグと共通の検査は `src/core/base/src` の rl・Replay のテスト、DQN は `src/algo/dqn/src` のテスト、止める側は各 Agent のテストに置く。タグは `[rfd0225]` に、`[active_rows]` と、部品の語（`[batch_state]`・`[replay]`・`[actor]`・`[learner]`・`[restriction]`）を足す。どれも既定のスイートで流す | 今あるテストのタグの形（`[rfd0222]` など）にそろえた。どれも小さな Network と CPU で、すぐ終わる |
| U18 | ADR | 暫定の起票では起こさない。グリルで決定が確定したら、「行ごとのフラグを、行動選択の要求ではなく `BatchState` に置く」判断の ADR を起こすかを決める。今ある ADR との関係は §5.9 に書く | 確定した決定が無い（暫定）。ADR 0072 の帰結（P17）と食い違う置き場なので、確定すれば、戻しにくく、背景を知らないと意外に見える判断になる見込みである |
| U19 | 実装の分け目の案（開発者は求めていない） | 本文は、分けずに書く。案: 段階 1 は、フラグと共通の検査と、止める側の Agent（課題 edb222。コード・テスト・設計文書 010・110）。段階 2 は、DQN の対応と制限（課題 0ae4e3。コード・テスト・設計文書 150・200）。分ける理由は、段階 1 だけで、フラグを立てない構成の等価性（A10）を先に確かめられること | 課題を 2 件に分けてあり、後のほうが前のほうに依存する（§8）。分けるかは、グリルで聞く |
| U20 | 速さの受入 | 置かない。等価性（A10）と、§5.10 の見積もりだけにする | フラグが未定義のときに増えるのは、1 回の呼び出しごとに、欄が定義されているかを見ることだけである（§5.10）。グリルで、要るなら足す |
| U21 | 文書の追随 | 設計文書 010（State の説明）・110（Actor・Learner の契約）・150（`Push`）・200（DefaultDQN の対応と制限）を直す。英訳と wiki のトピック別まとめは、道具と別の工程が作り直すので、本書の実装では直さない | P27。新しい仕組みではなく、今ある型の欄と、今ある部品の振る舞いの追加なので、設計文書は新設しない |

## 5. 仕様（§4 の暫定の既定を前提にした形）

### 5.1 フラグ（U1・U2・U3・U5）

- `BatchState` に、行ごとの bool の欄 `active` を足す。真の行を「有効な行」、偽の行を「偽の行」と呼ぶ。
- 未定義なら、全部の行が有効である。Env と Runner は立てない。立てるのは、複数の Agent を束ねる Agent である（範囲の外）。
- 読み方は、置く場所で決まる。

| 置く場所 | 真の行の意味 | 読む側 |
|---|---|---|
| `MakeAction` の state | 受け取った Agent が、この行の行動を決める | Actor |
| 経験の state | この行は、その Agent から見た 1 つの遷移としてそろっていて、積んでよい | Learner と Replay |
| 経験の next_state | 読まない | — |

- `Clone`・`To`・`GetSingle`・`ToString` が写す。`ToString` は、定義されているときだけ `active=` の項目を足す。`GetSingle` は、未定義なら真を入れる。

### 5.2 フラグの検査（U4）

フラグを読む側は、共通の関数 `ReadActiveRows` を通す。表は、上から順に当て、最初に当たった行で扱う。

| 入力 | 扱い |
|---|---|
| 欄が未定義 | 全部の行が有効として返す |
| 定義されていて、dtype が bool、次元が 1、行の数が done の行の数と同じ | その値を返す。全部が偽でも、行の数が 0 でも、そのまま返す |
| 上のどちらでもない（dtype が bool でない、次元が 1 でない、行の数が違う） | `ANET_SYSTEM_ERROR`。文に、`BatchState::active`、実際の dtype と形、期待する形（bool、[行の数]）を入れる |

置き場（device）は問わない。`To` が、ほかの欄と一緒に移す。

### 5.3 偽の行を受け付けない側（U6）

- 共通の検査 `RequireAllRowsActive` は、`ReadActiveRows` で読み、偽の行が 1 つでもあれば `ANET_SYSTEM_ERROR` で止める。文に、呼び手の名前と、最初の偽の lane（`lane=<番号>`）を入れる。未定義か全部真なら、何もしない。
- 呼ぶ所は、偽の行に対応していない Actor の `MakeAction`（state を渡す）と、Learner の `UpdateFromBatch`（経験の state を渡す）の入口である。本体では、PPO・MuZero・ImageCls の Actor と Learner の 6 つである。
- 上位エピソード記憶の取り込みの `Push` も、同じ検査を呼ぶ（§5.7 の R7）。
- 基盤の外で書く Actor・Learner は、偽の行を扱うか、入口でこの検査を呼ぶ。設計文書 110 に書く。

### 5.4 DQN の Actor（U8・U9）

フラグに偽の行があるとき、Actor は次のようにする。フラグが未定義か全部真なら、今と同じである。

- 制限（§5.7 の R1〜R3）に当たれば、履歴や skip の状態を変える前に止める。
- 合法な行動が無い行の検査は、真の行だけに当てる。真の行に合法な行動が無ければ、今までどおり止める。
- 方策に渡す合法手のマスクは、偽の行だけ、全部真に差し替える。観測に `action_mask` が無い構成では、差し替えるものが無い。
- 全部の lane を forward し、探索の乱数も、全部の lane で今の順に引く。返す行動の行の数は、lane の数のままである。
- 偽の行の行動・Q・ヒント・付帯の情報は、意味を持たない。呼び出し側が捨てる。
- 偽の行を指す強制行動は、合法の検査から外し、今の手順のまま反映する。真の行を指す強制行動は、今までどおり調べる。

### 5.5 Replay の Push（U11）

フラグ（経験の state の `active`）に偽の行があるとき、`DefaultReplayBuffer` の `Push` は次のようにする。未定義か全部真なら、今と同じである。

- 行の数の検査（報酬・行動の info の `decision`・初期優先度のヒントが、lane の数だけあること）は、今のまま、全部の行に当てる。
- 継ぎ目の検査（P14）は、真の行だけに当てる。偽の行の `episode_start` は読まない。
- 真の行だけを積む。偽の行は、観測・行動・報酬・終わり方のどれも書かず、n-step の記録にも入れず、打ち切りの次の観測も書かない。
- lane が次に `episode_start` を期待するかの状態は、真の行でだけ更新する。
- その結果、ある lane の遷移の次の局面は、同じ lane に次に積んだ真の行になる。

### 5.6 DQN の Learner（U12・U13・U14）

- DefaultDQN と Rainbow の `UpdateFromBatch` の入口の検査（打ち切りの行の合法手）は、経験の state のフラグが真の行だけに当てる。
- DefaultDQN は、制限（§5.7 の R4〜R6）に当たれば、前処理の前に止める。当たらなければ、前処理を全部の行に掛け、経験を Learner に渡す。
- 行動の情報は、基底の `BatchActionInfo` のままでよい。

### 5.7 制限（U10）

フラグに偽の行がある呼び出しで、次の構成なら、`ANET_SYSTEM_ERROR` で止める。止める所ごとに、表の上から順に当て、最初に当たった行の文で止める。フラグが未定義か全部真なら、どの行も当てない。

| 番号 | 止める所 | 条件 | 文に入れるもの |
|---|---|---|---|
| R1 | DQN の Actor の `MakeAction` | Perception が、過去の行を 1 つ以上求める（Actor が観測の履歴を持つ）。例: FrameStack の 2 枚以上、直前の行動の系列 | 履歴を持つことと、`actor_key`、最初の偽の lane |
| R2 | 同上 | skip が有効（`<Agent>.skip.enabled` が true） | 完全キーと値、最初の偽の lane |
| R3 | 同上 | 行動の forward の NN 実行設定が、NoisyNet を標本で引き、保持方式が episode（`noisy.hold` が `episode`） | 完全キーと値、最初の偽の lane |
| R4 | DefaultDQN の `UpdateFromBatch` | 報酬スケーラの動的スケールが有効（`DefaultDQNAgent.reward_scaler.use_dynamic_scaling` が true） | 完全キーと値、最初の偽の lane |
| R5 | 同上 | 内的報酬が有効（`DefaultDQNAgent.intrinsic.enabled` が true） | 完全キーと値、最初の偽の lane |
| R6 | 同上 | 観測の正規化のモードが running（`mode` が `running` の Normalize の block がある） | 完全キーと値、最初の偽の lane |
| R7 | 上位エピソード記憶の取り込みの `Push` | 上位エピソード記憶が有効（`<Agent>.learner.top_episode.enabled` が true のときに、この部品が組まれる） | 部品の名前、最初の偽の lane |

R1〜R3 と R7 は、DefaultDQN と Rainbow が共有する部品に置くので、どちらにも当たる。R4〜R6 は DefaultDQN だけである（Rainbow は、これらの前処理を持たない。§3.3）。

### 5.8 束ねる側の前提（範囲の外の Agent が守ること。U16）

本書の DQN の対応は、束ねる側が次を守ることを前提にする。本書は、4 つ目の一部（`Push` の継ぎ目の検査）を除いて、検査しない。

1. 偽の行は、空にして渡す。観測は 0、合法手のマスクは全部偽、報酬は 0、done・truncated・episode_start は偽にする。
2. 経験は、席ごとにつなぎ直してから渡す。子の番が次に来るか、エピソードが終わるまで報酬を足し、そろった lane だけ、フラグを真にする。真の行の state・行動・報酬・next_state は、その Agent から見た 1 つの遷移になる。
3. 行動の情報は、行ごとに、その遷移の行動を選んだときのものを集めて、基底の `BatchActionInfo` に入れる。
4. 真の行の episode_start・done・truncated は、その Agent から見た値にする。lane ごとに、最初の真の行で episode_start を真にし、以降は、前の真の行の done か truncated と一致させる。
5. 強制行動は、その行で手を決める Agent へ振り分ける。

### 5.9 今ある ADR との関係（U18）

| ADR | その判断 | 本書の暫定の既定との関係 |
|---|---|---|
| [ADR 0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md) | 行動選択に添える入力が増えるときは、`MakeActionOptions` の欄として足す（P17） | 食い違う。フラグは `MakeActionOptions` ではなく `BatchState` に置く。理由は、フラグが、行動選択に添える入力である前に、行の性質で、Learner と Replay にも要るためである（P3・P4）。`MakeActionOptions` は Learner に渡らない |
| [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) | Actor の出力を、そのまま実行する（P18） | 偽の行では成り立たない（その行の出力は捨てる）。真の行では成り立つ。行動から作る値のうち、ヒントは、偽の行を `Push` が飛ばすので使われない。skip と、直前の行動の系列は、制限で止める（R1・R2） |
| [ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md) | 合法な行動が無い行は、行動選択と、打ち切りの観測の受け取りで止める。マスクを外す形は退けた（P19） | 真の行では、そのまま守る。偽の行では、検査を飛ばしてマスクを全部真に差し替える。退けた理由（合法でない行動を黙って選んで実行する）は、偽の行の行動を実行しないので、当たらない。前提の変化（別の題材での採用）に当たる |
| [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md) | `Push` は、lane ごとの継ぎ目を確かめる（P14） | 守る。偽の行を飛ばしたうえで、真の行の並びに、そのまま当てる |

### 5.10 増える処理の見積もり

フラグが未定義のとき、`MakeAction`・`UpdateFromBatch`・`Push` の 1 回の呼び出しごとに増えるのは、欄が定義されているかを見ることだけで、Tensor の演算も、device との同期も増えない。フラグが定義されているときは、lane の数だけの bool を CPU で読む処理が、呼び出しごとに 1〜2 回増える（lane 128 で、数百 ns〜数 µs の見積もり）。forward と `Push` の書き込みに比べて小さい。速さの受入は置かない（U20）。

## 6. 実装契約

### 6.1 変えるもの

§5 のとおり。触るのは、基盤の rl（`BatchState`、共通の関数 2 つ）、Replay（`DefaultReplayBuffer` の `Push`、上位エピソード記憶の取り込みの `Push`）、DQN 系（Actor、合法手の検査、DefaultDQN と Rainbow の `UpdateFromBatch`）、PPO・MuZero・ImageCls の Actor と Learner の入口、それぞれのテスト、設計文書 4 本である。

### 6.2 変えないもの（本当の制約か）

- フラグを立てない構成の振る舞い（行動、乱数を引く順、Replay の中身、メトリクス、ログの文）。本当の制約である。今あるすべての Run が、この構成で動く（P26）。受入 A10 で確かめる。
- Env と Runner。本当の制約ではない。フラグを立てるのは束ねる Agent だけ（U3）で、直す行が無い。
- `MakeActionOptions` と、Actor・Learner の口の形（引数と戻り値）。本当の制約ではない。フラグを `BatchState` に置く（U1）ので、口の形を変える必要が無い。
- 行動の info の `decision` の意味。本当の制約ではない。skip の区間の境を表す別の値で（P6）、フラグを載せない（§9 の 1）。
- 設定キー。本当の制約ではない。本書は、設定キーを足さず、変えない。制限は、今ある設定キーの値で決まる（§5.7）。
- 出荷の設定（`apps/runner/config`）。本当の制約ではない。フラグを立てる構成が出荷の設定に無いので、直す行が無い。

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| BatchState | 変更 | 行ごとのフラグ `active` を持ち、写す | 強化学習 共通基盤（rl） |
| SingleState | 変更 | 1 行ぶんのフラグを持つ | 強化学習 共通基盤（rl） |
| DefaultReplayBuffer | 変更 | `Push` で、偽の行を飛ばす | 強化学習 共通基盤（replay_buffer_impl） |
| 上位エピソード記憶の取り込みの Replay（replay_buffer_impl の中の、名前を外に出さないクラス） | 変更 | `Push` の入口で、偽の行があれば止める | 強化学習 共通基盤（replay_buffer_impl） |
| dqn の Actor | 変更 | 偽の行の検査を飛ばし、マスクを差し替える。制限 R1〜R3 で止める | Agent 共通基盤（dqn_actor） |
| DefaultDQNAgent | 変更 | 入口の検査を真の行だけに当てる。制限 R4〜R6 で止める | DQN 系（default_dqn_agent） |
| RainbowAgent | 変更 | 入口の検査を真の行だけに当てる | DQN 系（rainbow_agent） |
| ppo の Actor・Learner、MuZeroActor・MuZeroLearner、ImageClsActor・ImageClsLearner | 変更 | 入口で、偽の行があれば止める | PPO 系（ppo_actor・ppo_learner）、MuZero 系（muzero_based_agent）、DQN 系（image_cls_agent） |

新しい機能グループは立てない。共通の関数 `ReadActiveRows`・`RequireAllRowsActive` は rl に置く。合法手の検査の関数（dqn_math の `ValidateLegalRows`）は、真の行だけに当てる形に直す。

### 6.4 移行対象

経路の検索は、Git が追跡する `src`・`apps`・`docs/design` に、出力を切らずにかけた（2026-12-13）。

- `BatchState` を写す・書き出す所: [rl.hpp](../../src/core/base/include/anet/rl.hpp) の `Clone`・`To`・`GetSingle` と、[rl.cpp](../../src/core/base/src/rl.cpp) の `ToString`（P2）。直す。
- `BatchState` を作る所: 名指すファイルは 46 個（P26）。4 つの値での構築は、そのまま通るので、直さない。
- Actor・Learner の入口（検索「入口」で 11 行）: PPO 2・MuZero 2・ImageCls 2 の 6 行に、共通の検査を足す（U6）。DQN の Actor 1 行、DefaultDQNAgent 1 行、RainbowAgent 1 行を、§5.4・§5.6 のとおり直す。DQN の Learner の 2 行は、直さない（経験を `Push` に渡すだけ。P13）。
- `Push` の実装（検索「Push」）: `DefaultReplayBuffer::Push` と、上位エピソード記憶の取り込みの `Push` を直す。先読みの `Push` と、内側へ渡すだけの `Push` は、直さない（U11）。MuZero の自前の Replay の `Push` は、MuZero の Learner の入口で止まるので、直さない。
- 合法手の検査（検索「ValidateLegalRows」で、本体の呼び出しが 3 行）: 関数を直し、呼び出しの 3 行（Actor、DefaultDQNAgent、RainbowAgent）は、フラグを渡す形に合わせる。
- 振る舞いが変わる今のテストと設定: 無い。今のテストと設定は、フラグを立てない。
- 設計文書: [010](../design/010_framework_overview.jp.md) の State の説明（49 行）、[110](../design/110_agents_and_learning.jp.md) の §2.1（Actor・Learner の契約と、基盤の外で書く Agent が守ること）、[150](../design/150_replay_buffer.jp.md) の §2.1・§2.2（経験と `Push`）、[200](../design/200_dqn_agents.jp.md)（DefaultDQN の対応と制限）。拡張点の表（010 の §4.3）は、Actor・Learner の口の形が変わらないので、行を足さない。
- 用語集: グリルで名前が決まってから、「有効な行」を足す（U1）。暫定の起票では足していない。

```text
入口                git grep -n -E "::MakeAction\(|::UpdateFromBatch\(" -- 'src/*.cpp'   のうち、ファイル名に _test.cpp を含まない行
Push                git grep -n "Push(const BatchExperience\|Push(const anet::rl::BatchExperience" -- 'src/*.cpp' 'src/*.hpp'   のうち、ファイル名に _test. を含まない行
ValidateLegalRows   git grep -n "ValidateLegalRows" -- 'src/algo/dqn/src/*.cpp' 'src/algo/dqn/src/*.hpp'   のうち、ファイル名に _test を含まない行
```

### 6.5 ほかの RFD との順序

同じ箇所を触る、まだ片付いていない RFD（その RFD を指す課題に、解決でないものがある RFD。`docs/memo` を `BatchState`・`MakeAction(`・`UpdateFromBatch`・`ValidateLegalRows`・`dqn_actor`・`replay_buffer_impl` で引いた）:

- [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（DQN の Actor・Learner・Replay の、挙動を変えない整理。残りの課題がある）。どちらが先でもよい。あとに入れる側は、先に入った側のコードに対して書く。本書は、RFD0212 が整理する関数の中身を変えない範囲で、入口の検査と `Push` の行の飛ばしを足す。
- [RFD0134](0134_network_lock_audit_10rfd.md)（Network の排他の監査）。本書は、排他の形を変えない。どちらが先でもよい。
- [RFD0171](0171_replay_eviction_sample_count_10rfd.md)（暫定）。未決に、Env の step の値を `Push` まで運ぶ経路を `BatchState` に足すかどうか、がある。本書が先に入ったら、同書のグリルで、`BatchState` に欄を足す先例として本書を引く。
- [RFD0145](0145_staged_batch_replay_schedule_10rfd.md)（暫定）、[RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md)（PPO 系。残りの課題がある）。触る行が重ならない（本書は、PPO の Actor と Learner の入口に 1 行ずつ足すだけ）。どちらが先でもよい。

## 7. 受入

| 番号 | 確かめること | 確かめ方 | 未決表 |
|---|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-core-base-test`・`anet-algo-dqn-test`・`anet-algo-ppo-test`・`anet-algo-muzero-test`・`anet-algo-imagecls-test` の既定スイートが通る。今あるテストの期待値を変えない | — |
| A2 | フラグと写し | 足したテスト（`[rfd0225][active_rows][batch_state]`）が通る。(a) 4 つの値で作った `BatchState` は、`active` が未定義である。(b) `active` が [真, 偽, 真] の `BatchState` を `Clone` し、元の `active` を書き換えても、写しは [真, 偽, 真] のままである。`To` で CPU へ移した結果も、同じ値を持つ。(c) `ToString` の結果が、`active` が定義されていれば `active=` を含み、未定義なら含まず、未定義のときの文字列が、変更の前と同じである（4 つの項目だけ）。(d) `GetSingle(1)` の `active` が偽、`GetSingle(0)` が真で、未定義の `BatchState` では、どの行も真である | U1・U3・U5 |
| A3 | フラグの検査 | 同じテストで、行の数 3 の `BatchState` について、`ReadActiveRows` が、(a) 未定義なら、3 行とも有効と答える。(b) bool の [真, 偽, 真] なら、その値を返す。(c) int64 の長さ 3、(d) bool の形 [3, 1]、(e) bool の長さ 4、(f) bool の長さ 0 のそれぞれで、例外で止まり、文に `BatchState::active` と、期待する形 `[3]` を含む。(g) bool の [偽, 偽, 偽] は、止まらずに、その値を返す | U4 |
| A4 | 偽の行を受け付けない Agent | PPO・MuZero・ImageCls のそれぞれで、Actor の `MakeAction` と、Learner の `UpdateFromBatch` に、lane 1 だけ `active` が偽の state（経験では、経験の state）を渡すと、例外で止まり、文に `lane=1` と、呼び手の名前を含む（6 つの入口）。同じ入力で、`active` が全部真なら止まらない。`RequireAllRowsActive` に、未定義の state を渡しても止まらない | U6 |
| A5 | DQN の Actor | 足したテスト（`[rfd0225][active_rows][actor]`）が通る。合法手のマスクを出すテスト用の Env（テスト用の口の `MaskedBatchEnv`）の spec で、履歴なし・skip なし・NoisyNet なし・ε 0 の DefaultDQN の Actor を、同じ seed で 2 つ作る。lane は 3 つ。(a) lane 1 の `active` を偽にし、その行の観測を 0、マスクを全部偽にした state で、止まらない。返る行動の行の数は 3 である。(b) (a) の lane 0・2 の行動が、もう 1 つの Actor に、lane 1 だけを合法な行動のある観測に替えて、`active` を未定義にして渡したときの、lane 0・2 の行動と一致する。(c) `active` が未定義で、lane 1 のマスクが全部偽なら、今までどおり `No legal action in action_mask.` と `lane=1` を含む文で止まる。(d) `active` が全部真で、lane 1 のマスクが全部偽でも、(c) と同じ文で止まる。(e) (a) で返る付帯の情報の `action_mask` の lane 1 の行が、全部真である。(f) ε を 1（全部ランダム）にした同じ作りの 2 つの Actor でも、(b) が成り立つ | U8 |
| A6 | Replay の Push | 足したテスト（`[rfd0225][active_rows][replay]`）が通る。lane 3 つ、n-step 1 の `DefaultReplayBuffer` に、観測と報酬で lane と step を見分けられる経験を、4 step 積む。step 2 だけ、lane 1 の `active` を偽にし、その行の観測を 0、報酬を 99 にする。(a) 止まらない。(b) 抽出できる遷移を、件数ぶんの重複なしの一様抽出で全部取り出すと、観測が 0 の行と、報酬が 99 の行が、state にも next_state にも無い。lane 1 の、step 1 の観測を state に持つ遷移の next_state は、step 3 の観測である。(c) step 2 の lane 1 の `episode_start` を真（食い違う値）にしても、止まらない。step 3 の lane 1（真の行）の `episode_start` を真にすると、今までどおり `episode_start mismatch` と `lane=1` を含む文で止まる。(d) step 2 の lane 1 の next_state の truncated を真にしても、止まらず、(b) の結果が変わらない。(e) 4 step とも `active` を全部真にして積んだ結果と、未定義で積んだ結果で、(b) の取り出し方の遷移（観測・行動・報酬・終わり方）が全部一致する | U11 |
| A7 | DefaultDQN の経験 | 足したテスト（`[rfd0225][active_rows][learner]`）が通る。A5 と同じ spec で、制限（§5.7）に当たらない構成の DefaultDQN の `UpdateFromBatch` に、基底の `BatchActionInfo` で組んだ経験を渡す。lane 1 の `active` を偽にし、その行の next_state を、truncated が真・マスクが全部偽にする。(a) 止まらない。(b) 2 step 以上渡したあと、Agent の Replay から、A6(b) の取り出し方で取り出した遷移に、lane 1 の偽の行が、state にも next_state にも無い。(c) 同じ経験で `active` を未定義にすると、今までどおり `No legal action in action_mask.` と `lane=1` を含む文で止まる。構成が初期優先度のヒントを求めるなら、(a)(b) の経験には、ヒントも基底の型に入れて渡す | U12・U13・U14 |
| A8 | 制限 | 足したテスト（`[rfd0225][active_rows][restriction]`）が通る。§5.7 の R1〜R7 のそれぞれの構成を 1 つずつ作り、lane 1 の `active` が偽の入力を、表の「止める所」に渡すと、例外で止まり、文に `lane=1` と、表の「文に入れるもの」（完全キーで決まる行は、完全キーと値）を含む。R1 は、FrameStack 2 枚の構成で確かめる。同じ 7 つの構成で、`active` が未定義か全部真の入力は、止まらない。R1 で止まったあと、同じ Actor に `active` が未定義の入力を渡すと、止まった呼び出しが無かったときと同じ行動を返す（止まる前に、履歴を変えていない） | U10 |
| A9 | Rainbow | A5 の (a) と、A7 の (a)(c) が、Rainbow の Agent でも成り立つ | U7 |
| A10 | 等価性 | フラグを立てない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 809〜816 行）に、そのまま従う。環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）、起動時の `backend.$=backend.@deterministic` と実効値の確かめ、learn の step 1,000 までの長さと、件数の条件を満たさないときに step 10,000 まで伸ばして取り直す規則、`src/core/base/testdata/rfd0097/compare_metrics.py` の `exact_match`、付けないオプション（`--allow-lives-values`・`--allow-migrated-edges`）を含む。除くのは `90_perf/`・`91_resource/`・`92_resource/` で始まる tag だけで、どれも実時間と資源の計測で Run ごとに変わる。seed は各環境の出荷の設定の値で、各環境 1 本ずつ比べる。変更の前の exe は、本書の実装を始める時点のコミットから作る | U3 |
| A11 | 設計文書 | `git grep -n -F "BatchState::active" -- docs/design/010_framework_overview.jp.md docs/design/110_agents_and_learning.jp.md docs/design/150_replay_buffer.jp.md docs/design/200_dqn_agents.jp.md` が、4 つのファイルのそれぞれで 1 行以上当たる（今は、どのファイルも 0 行）。110 に、基盤の外で書く Actor・Learner が、偽の行を扱うか `RequireAllRowsActive` を呼ぶことが書かれている。200 に、§5.7 の 7 つの制限が書かれている | U21 |
| A12 | 検索 | `git grep -n -F "RequireAllRowsActive(" -- src/algo/ppo/src src/algo/muzero/src src/algo/imagecls/src` のうち、ファイル名に `_test` を含まない行が 6 行（今は 0 行）。同じ検索を `src/core/base/src/replay_buffer_impl.cpp` にかけて 1 行（今は 0 行） | U6・U10 |
| A13 | 偽の行への強制行動 | A5 の (a) の入力に、lane 1 を指す強制行動（範囲内の行動）を添えても、止まらない。lane 0 を指す、マスクで合法でない強制行動を添えると、今までどおり、`is not legal in action_mask` を含む文で止まる | U9 |

## 8. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261213-edb222](../management/issues/issue-20261213-edb222.md) | BatchState に「手を決める行か」のフラグが無く、席ごとに別の Agent を束ねる構成を、rl.hpp の口のまま組めない | 318_rl_core | rl.hpp 486〜536・678〜690・811・828 行、rl.cpp 521〜531 行、trainer.cpp 609〜648 行 | U1〜U6・U16・U18・U21 | A1〜A4・A10〜A12 |
| [issue-20261213-0ae4e3](../management/issues/issue-20261213-0ae4e3.md) | DefaultDQN が、手を決めない行の混ざった観測と経験を扱えず、席ごとに別の Agent を束ねる構成の子にできない | 324_dqn、321_agent_core、318_rl_core | dqn_actor.cpp 1606〜1612・1699〜1704・1716〜1744 行、dqn_math.cpp 57〜78 行、default_dqn_agent.cpp 1096・1104〜1126 行、rainbow_agent.cpp 124・145 行、replay_buffer_impl.cpp 1496〜1511・1554〜1631 行 | U7〜U15・U17 | A1・A5〜A11・A13 |

## 9. グリルの材料

決定として扱わない。

### 1. 開発者の発言（2026-12-13。課題の起票の指示に添えた、対応方針の大枠の要旨）

1. `BatchState` に、行ごとの bool のフラグを 1 本足す。欄が未定義なら、全部の行が有効とする。今ある Env・Agent・Runner は、変えずに通る。`Clone`・`To`・`GetSingle`・`ToString` が、フラグを写す。フラグの名前は、CONTEXT.md を引いて決める。ゲームの語（ターンなど）は使わない。
2. フラグの意味は、`MakeAction` の state では「この行で、受け取った Agent が手を決める」、経験の state では「この行は、その Agent のそろった遷移で、積んでよい」とする。
3. フラグをどう扱うかは、Agent の側に任せる。束ねる側が行を抜き出して渡す形は、採らない。アルゴリズムによって、扱い方が変わりうるためである。
4. 束ねる側は、次を守る前提にする（束ねる Agent そのものは、範囲に入れない）。フラグの無い行は、中身を空にして渡す（観測は 0、合法手のマスクは全部偽）。経験は、席ごとにつなぎ直してから渡す。子の番が次に来るか、エピソードが終わるまで報酬を足し、そろった lane だけフラグを立てる。
5. DefaultDQN は、最小限の直しで対応させる。Actor は、フラグの無い行の合法手のマスクを全部真に差し替え、全部の lane を NN に通す。フラグの無い行の結果は、呼び出し側が捨てる。Replay は、Push がフラグの無い行を飛ばす（継ぎ目の検査と、書き込みの両方）。制限として、フラグに偽の行がある構成では、観測の重ねは 1 枚だけにする。skip と、NoisyNet のエピソードごとのノイズの保持は、対応の対象にしない。
6. 採らなかった形と、その理由。
   - 観測に新しい鍵を足す形。フラグは局面の性質ではなく、子ごとに値が違う。Env の仕様に無い鍵になり、観測を重ねる処理と Replay が、鍵を観測として扱う。
   - 行動選択に渡す要求に入れる形。Learner に渡らないので、経験の側に別の道が要る。
   - 束ねる側が行を抜き出して、lane の番号の列を添えて渡す形。子が lane ごとの状態を番号で引く直しは残り、扱いを Agent に任せられない。
   - Replay が、フラグを見て自分で報酬を持ち越す形。DQN の直しが増え、つなぎ直しが Agent ごとに重なる。
   - Replay が読む判断の印（`decision`）に載せる形。今の意味は、skip で同じ行動を続けている行の印である。
7. RFD で決めることとして挙げたもの。フラグに対応していない Agent が偽の行を受け取ったときに止める仕組み。制限に当たる設定で偽の行を受け取ったときに、どこで止めるか。DQN の Learner の前処理（報酬のスケール、観測の統計、内的報酬）が全部の行に掛かることの扱い。束ねる側が組み直した行動の情報を、DQN の Learner と Replay が受け取れるか。
8. 確かめていないこととして挙げたもの。DQN の Learner が、行動の情報に DQN 専用の型を求めるか。Actor が返す付帯の情報を読む画面とメトリクスが、フラグの無い行の値をどう扱うか。

### 2. AI の案（起票の時点で既定を置いた所と、退けた形）

- **U6（止め方）**: 既定は、受け取る側が入口で共通の検査を呼ぶ形。退けた形は、Agent が「偽の行を受け取れる」と宣言する口を持ち、束ねる側が構築の時点で確かめる形である。構築の時点で止まり、宣言しない Agent（基盤の外のものを含む）は既定で受け付けない側になる利点がある。退けた理由は、確かめる側（束ねる Agent）が範囲の外で、リポジトリの中に口の使い手がいなくなることと、束ねる側が確かめなければ、やはり黙って通ることである。両方を持つ形もありうる。
- **U7（Rainbow）**: 既定は、共有の直しの帰結として、受け取れる側に入れる形。別の形は、Rainbow を止める側に置き、共有の Actor に Agent ごとの切り替えを持つ形である。
- **U10（統計を持つ前処理と上位エピソード記憶）**: 既定は、制限に入れて止める形。別の形は 2 つある。前処理の口（報酬スケーラ、内的報酬、観測の正規化）に行の印を渡して、偽の行を統計から外す形（口の直しが 3 つ要る）と、そのまま全部の行に掛ける形（統計が、空にした行の値で薄まる）である。出荷の設定は、報酬スケーラの動的スケールが有効なので、既定の形では、子にする DefaultDQN の設定を直すことになる。
- **U8（マスクの差し替え）**: 束ねる側が、偽の行のマスクを全部真にして渡す形もありうる。起点の会話は、全部偽で渡す形を選んでいる。全部偽なら、マスクを読む対応していない Agent が、今の検査で止まる。
- **U19（分け目）**: 課題ごとの 2 段階の案を、未決表に置いた。
- 公開の実装の事例は、口の形について 3 件を確かめた（P24）。DQN が、行動しない行を Replay に積まない実装の事例は、確かめていない。

## 10. 用語

- **有効な行**（active row。暫定）: `BatchState` の行のうち、受け取った Agent が扱う行。行動選択では、その Agent が行動を決める行、経験では、その Agent から見た 1 つの遷移としてそろった行である。用語集に無い概念で、今ある語では言い換えられない。「判断」は、skip の用語で、スキップを持たない Agent ではすべての step を指す（P6）。「強制行動」は、人の操作で行動を指定する別の概念である。名前は、グリルで決めてから用語集に足す（U1）。
- **偽の行**: 有効な行でない行。本書の中だけの呼び方である。
- **束ねる側**: 複数の Agent を子に持ち、Runner から見て 1 つの Agent として振る舞う Agent。本書の範囲の外にある。

## 11. 関連

- 課題 [issue-20261213-edb222](../management/issues/issue-20261213-edb222.md)・[issue-20261213-0ae4e3](../management/issues/issue-20261213-0ae4e3.md)、[issue-20261111-54c7e1](../management/issues/issue-20261111-54c7e1.md)（呼ばれない関数。`GetSingle` を含む）
- 設計 [010](../design/010_framework_overview.jp.md)、[110 Agent と学習](../design/110_agents_and_learning.jp.md) §2.1、[150 ReplayBuffer](../design/150_replay_buffer.jp.md) §2.1・§2.2、[200 DQN 系 Agent](../design/200_dqn_agents.jp.md)
- ADR [0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)・[0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md)・[0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)・[0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)・[0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md)
- [RFD0098](0098_temporl_skip_policy_10rfd.md)、[RFD0142](0142_agent_prev_action_obs_10rfd.md)（等価性の比べ方）、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0222](0222_dqn_action_mask_10rfd.md)
- 作業ノート [交代で行動する複数 agent の Env の口の事例](../../reports/notes/turn_based_multi_agent_api.md)
- トピック別まとめ [318 強化学習 共通基盤](../wiki/concepts/framework/318_rl_core.md)、[321 Agent 共通基盤](../wiki/concepts/framework/321_agent_core.md)、[324 DQN 系列](../wiki/concepts/framework/324_dqn.md)
