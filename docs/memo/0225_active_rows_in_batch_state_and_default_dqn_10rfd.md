# RFD0225: BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる

> 2026-12-13 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を未決表に置いた。
> 2026-12-13 グリルを行い、暫定の印を外した。未決表の 21 行を、確定事項（§4）・現状（§3）・未決表（§5）へ振り分けた。D1〜D5 は 1 問ずつ聞いた決定、D6〜D17 は開発者の方針と今のコード・決まりから導いて一覧で示した決定、D18〜D33 は細部の一覧（推奨の既定で埋める、と開発者が答えた）、D34・D35 は起草で D5 から導いた決定、D36〜D38 は、起草のあとに残った未決（推奨で埋める、と開発者が答えた）である。暫定の既定から変わった所は、Rainbow を止める側に置く（D3）、統計を持つ前処理と上位エピソード記憶を偽の行に対応させる（D4・D5）、偽の行を指す強制行動を止める（D18）、欄を読む関数を `BatchState` のメンバ関数にする（D1）、step の診断を偽の行で止める（D16）の 5 つである。
> 2026-12-13 別モデル（Opus）の検討を反映した。制限 R1 の条件を「さかのぼる行の数が 1 以上」に改めた（P9・D15・D21・§6.8・A8）。内的報酬の、学習を呼び出しに配る構成と、観測の取り込みの clip 率・外れ値の割合を、真の行だけで進めるものに足した（P39・P40・D25・D27・§6.7・A16）。束ねる側の前提に 2 つ足した（§6.9 の 8・9）。D5 の範囲、D11・D13・D22・D34 の理由と中身、受入 A6・A7・A15・A17 を直した。論点の一覧は §10 の 4。
> 2026-12-13 レビューの 1 往復目の指摘を反映した。内的報酬の、学習を呼び出しに配る構成の step の数を、累積の式で決めた（D25）。真の行が足りないときの WARN の条件を、受入とそろえた（D36・A16）。制限のエラーの文の中身をそろえた（D20・A8）。ADR 0083 にも注記を足した（D38）。受入に、内的報酬の構成の値と、NaN の扱いを書いた（§8 の冒頭、A7・A9・A14〜A16）。
> 2026-12-13 工程末に、範囲の外に置いた 2 つを課題に記録し、§1.3 と §12 から指した。
> 2026-12-13 実装中に、[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の併用制限を保つため、開発者の判断で受入 A7（偽の行の中身）と A14（全行が偽）を動的スケールと上位エピソード記憶の 2 構成に分けた。両試験で真の行の報酬を正とし、A7 は 4・7 step 目の lane 1・2、A14 は c3 の全 lane で終了させる。空のままの一致を除くため、両試験で各 Agent の保存を 1 件以上、A14 で抽出も各 1 件以上とした。
> 2026-12-13 開発者の選択により、A7（無効行の影響）と A14（全行無効）で、通常の Replay は Agent が公開する全件の列を比較する。上位エピソード記憶は Agent の統計で比べ、A14 では別の Replay 単体試験で保存した遷移を全件抽出して比べる。
> 起点: 2026-12-13 の会話。開発者が、対応方針の大枠（§10 の 1）を示して課題 2 件を起票させ、続けて、2 件をまとめて扱う暫定 RFD の起票と、そのグリルを指示した。
> 課題: 2 件（§9 の対応表）。どちらも機能追加で、後のほうが前のほうに依存する。

## 1. 目的と問題

### 1.1 問題

Runner の 1 step は、Actor に lane の数だけの行の観測を渡して行動を受け、Learner に同じ数の行の経験を渡す（P1）。2 人が交代で打つゲームの Env で、席ごとに別の Agent が打つと、エピソードは lane ごとに別々に進むので、どちらの席が打つ番かは lane ごとに違う。同じ呼び出しの中に、ある Agent が手を決める lane と、決めない lane が混ざる。両方の席を同じ Agent が打つ構成と、相手を Env の中で打たせる構成では、全部の行が手を決める行になり、この問題は起きない。

- **口に、行を区別するものが無い**（[issue-20261213-edb222](../management/issues/issue-20261213-edb222.md)）。`BatchState` が持つのは、観測と、行ごとの bool 3 本（done・truncated・episode_start）だけである（P2）。複数の Agent を束ねる Agent を作ると、手を決めない行を子に伝える口を、rl.hpp の外に別に定義することになる。
- **既存の DQN は、手を決めない行を受け取れない**（[issue-20261213-0ae4e3](../management/issues/issue-20261213-0ae4e3.md)）。Actor は、合法な行動が無い行で止まり、渡された全部の行を履歴に足す（P8・P9）。経験の受け取りは、前処理を全部の行に掛け、Replay の Push は、全部の lane の行を 1 行ずつ積む（P12・P13）。Learner は、更新の回数を、呼び出しごとに決まった量で数え、偽の行があっても同じだけ進める（P41）。

### 1.2 ゴール

- 題材の課題 2 件がすべて片付く。
- `BatchState` の行ごとのフラグで、「受け取った Agent が扱う行」を、行動選択と経験の両方で伝えられる。
- DefaultDQN が、§6.8 の制限の外の構成で、フラグに偽の行がある観測と経験を受け取れる。真の行だけが、行動として使われ、Replay に積まれる。報酬のスケール、内的報酬、観測の正規化、上位エピソード記憶、更新の回数は、偽の行で値が変わらない。
- フラグに対応していない Agent と、DefaultDQN の制限に当たる構成は、偽の行を受け取った時点で止まる。偽の行が、黙って学習に入らない。
- フラグを立てない構成（今あるすべての Env・Runner・出荷の設定）は、結果が前後で同じである。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **複数の Agent を束ねる Agent そのもの**を、範囲に入れない。本当の制約ではない。別の関心で、開発者が範囲の外に置いた（§10 の 1）。本書は、束ねる側が守る前提（§6.9）だけを書く。作る条件: 席ごとに別の Agent を束ねる構成を組むとき。
- **2 人対戦・手番・役を表す仕組み**（Env の口、Runner の進め方）を、範囲に入れない。本当の制約ではない。別の関心である。フラグは、ゲームの語を持たない行の性質として置く（D1）。作る条件: 上と同じ。
- **PPO・MuZero・ImageCls・Rainbow を、偽の行に対応させること**を、範囲に入れない。本当の制約ではない。別の関心（Agent ごとの学習の作り）で、題材の課題が挙げるのは DefaultDQN だけである。これらは、偽の行で止める側に置く（D2・D3）。Rainbow は、共有の Actor の切り替えを外せば、Actor と Replay の対応がそのまま効く（D22）。作る条件: その Agent を、束ねる構成の子にする需要が出たとき。
- **観測の過去の行を読む構成、skip、NoisyNet のエピソードごとの保持を、偽の行に対応させること**を、範囲に入れない。本当の制約ではない。別の関心（Actor が lane ごとに持つ状態）で、開発者が、最小限の直しの外に置いた（§10 の 1）。偽の行を受け取ったら止める（D15）。出荷の設定は観測を 4 枚重ねるので（P9）、子にする DefaultDQN は、重ねを 1 枚にする設定が要る。作る条件: これらの機能を使う構成を、束ねる構成の子にする需要が出たとき。課題 [issue-20261213-d3b054](../management/issues/issue-20261213-d3b054.md) に記録した。
- **Actor の指標と付帯の情報、step の診断から、偽の行の値を除くこと**を、範囲に入れない。本当の制約ではない。別の関心（診断と表示）である。子の Actor の値が画面に出るかは束ねる側しだいで（P30）、束ねる側が無いうちは、どの値を直すかを決められない。step の診断は、偽の行を受け取ったら止める（D16）。作る条件: 束ねる構成で、子の Actor の指標か step の診断を読む需要が出たとき。課題 [issue-20261213-a79831](../management/issues/issue-20261213-a79831.md) に記録した。
- **Env と Runner がフラグを立てること**は、しない。本当の制約ではない。フラグを立てるのは束ねる Agent だけで、Env と Runner から見ると、全部の行が有効である（D8）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| `BatchState` の行ごとのフラグと、欄を読む関数（D1・D6〜D10・D14） | 束ねる側が、手を決めない行を、rl.hpp の口のまま子に伝えられる | edb222 |
| 偽の行を受け付けない側が呼ぶ共通の検査（D2） | フラグに対応していない Agent が、偽の行を黙って学習に入れない | edb222 |
| DQN の Actor が、偽の行の合法手の検査を飛ばし、全部の lane を forward する（D11） | 空にした行が混ざった観測で、Actor が止まらない | 0ae4e3 |
| Replay の Push が、偽の行を飛ばす（D12） | 真の行だけが、その Agent から見た遷移の並びとして積まれる | 0ae4e3 |
| 報酬スケーラ・内的報酬・観測の正規化・上位エピソード記憶・更新の回数が、真の行だけで進む（D4・D5・D23〜D28・D34・D35） | 学習の部品が、偽の行で値を歪めずに働く | 0ae4e3 |
| 制限に当たる構成、Rainbow、step の診断を、偽の行を受け取った時点で止める（D3・D15・D16） | 対応していない機能に、空にした行が黙って入らない | 0ae4e3 |

### 1.5 成功の測り方

- §8 のビルド・テスト・検索の受入を満たす。
- フラグを立てない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する（受入 A10）。
- フラグに偽の行がある観測と経験を、制限の外の DefaultDQN が止まらずに受け取り、偽の行の中身を変えても、Replay の中身・統計・診断・更新の回数が変わらない（受入 A7・A14）。

## 2. 前提

P1〜P27 は、グリルの最初に示した共通の前提で、説明が要る番号は挙がらなかった。このうち P9 は、別モデルの検討で、履歴を持つ条件の書き方の誤りが分かり、内容を直した。P28〜P31 は、範囲の確かめに添えた追加の共通の前提である。P32〜P41 は、問いに添えた前提、P42〜P44 は、起草で足した前提である。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | Runner の 1 step は、Actor の `MakeAction` に lane の数だけの行の `BatchState` を渡し、同じ状態と行動と報酬と次の状態を `BatchExperience` にして、Learner の `UpdateFromBatch` に渡す | [trainer.cpp](../../src/core/base/src/trainer.cpp) の 609〜648 行 | 済み |
| P2 | 事実 | `BatchState` は、観測（obs）と、行ごとの bool 3 本（done・truncated・episode_start）を持つ。`Clone`・`To`・`GetSingle` は 4 つを並べて写し、`ToString` は 4 つを書き出す。`GetSingle` は、src の中で呼ぶ所が無い（検索「GetSingle」で 2 行。定義と、コメントにした呼び出し） | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 486〜536 行、[rl.cpp](../../src/core/base/src/rl.cpp) の 521〜531 行、[issue-20261111-54c7e1](../management/issues/issue-20261111-54c7e1.md) | 済み |
| P3 | 事実 | `BatchState` は、Actor の `MakeAction` の引数と、Learner が受け取る `BatchExperience` の state・next_state の両方に入る | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 678〜690・811・828 行 | 済み |
| P4 | 事実 | 行動選択に渡す要求（`MakeActionOptions`）は、lane ごとの強制行動を持てる。Learner の `UpdateFromBatch` は、要求を受け取らない | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 379〜411・828 行 | 済み |
| P5 | 事実 | 観測の標準の鍵は vector・grid・action_mask の 3 つで、観測を 1 本の入力にまとめる関数（`ToUnifiedObservation`）は action_mask だけを除く | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 199〜210 行、[rl.cpp](../../src/core/base/src/rl.cpp) の 465〜489 行 | 済み |
| P6 | 用語 | 「判断」（decision）は、Actor が行動とスキップ長を選ぶ step を指す用語で、スキップを持たない Agent ではすべての step が判断である。行動の info の鍵 `decision` は、DQN の Actor が skip のために立て、`decision` が偽の行（同じ行動を続けている行）も Replay に積む | [CONTEXT.md](../../CONTEXT.md) の 134〜136 行、[rl.hpp](../../src/core/base/include/anet/rl.hpp) の 576〜577 行、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1945 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1586 行 | 済み |
| P7 | 事実 | Agent の中で合法手のマスクを読むのは、DQN 系だけである。PPO・MuZero・ImageCls の src には、読む処理が無い（表の下の検索「mask を読む Agent」で、dqn の外は PPO のテストの 1 行だけ） | 表の下の検索「mask を読む Agent」（2026-12-13） | 済み |
| P8 | 事実 | DQN の Actor は、合法手のマスクに合法な行動が無い行があると、履歴や skip の状態を変える前に止まる。Rainbow も、同じ Actor を使う | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1699〜1704 行、[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp) の 57〜78 行、[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 124 行 | 済み |
| P9 | 事実 | DQN の Actor は、観測の加工（Perception）が系列の範囲を 1 つでも宣言すると、lane ごとの履歴を持ち、渡された全部の lane の行を履歴に足す。履歴の長さは「1 ＋ さかのぼる行の数」である。FrameStack の 1 枚は、さかのぼる行が 0 の範囲を宣言するので、今の行だけの履歴になる。出荷の設定は、観測を 4 枚重ねる | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1606〜1612・1716〜1744 行、[forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 635 行、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) の 348〜358 行、[agent.txt](../../apps/runner/config/agent.txt) の 184〜186 行、[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md) | 済み |
| P10 | 事実 | skip は、lane ごとに、続けている行動と残りの回数を持つ。NoisyNet の保持方式 episode は、forward に渡るエピソードの開始の印を lane ごとに読む。出荷の設定は、skip が無効で、保持方式は call である | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1747〜1749・1860 行〜、[nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 399・433 行、[agent.txt](../../apps/runner/config/agent.txt) の 224・418 行 | 済み |
| P11 | 事実 | DefaultDQN と Rainbow の `UpdateFromBatch` は、受け取った経験の next_state のうち、打ち切りの行の合法手のマスクを確かめ、合法な行動が無いと止まる | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1096 行、[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 145 行 | 済み |
| P12 | 事実 | DefaultDQN の `UpdateFromBatch` の前処理（報酬スケーラ、内的報酬、観測の取り込み）は、全部の行に掛かる。報酬スケーラの `Scale` は、動的スケールのとき、統計を更新する。出荷の設定は、報酬スケーラの動的スケールが有効（reward_std）、内的報酬が無効、観測の正規化が none である。正規化のモードは none・constant・running の 3 つで、観測の取り込みは、統計を更新する要求で組む | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 552・1104〜1126 行、[scaler.hpp](../../src/core/base/include/anet/scaler.hpp) の 95〜100 行、[forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 97〜99 行、[agent.txt](../../apps/runner/config/agent.txt) の 3・189・364〜366 行 | 済み |
| P13 | 事実 | DQN の Learner は、受け取った経験を、そのまま Replay の `Push` に渡す。`Push` は、報酬の行の数が lane の数であることと、lane ごとのエピソードの継ぎ目が続いていることを確かめてから、lane ごとに 1 行ずつ積む。次の局面は、同じ lane に次に積んだ行として持つ。打ち切りのときだけ、次の観測を別に積む | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1905 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1496〜1511・1554〜1631 行 | 済み |
| P14 | 過去の判断 | Replay の frame の履歴の始まりは、Push のときの `episode_start` で決める。`Push` は、「lane の最初の実の Push は `episode_start` が真、以降は、直前の実の Push の `done` か `truncated` と一致」を、全部の lane で先に確かめ、違えば止める | [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)、[CONTEXT.md](../../CONTEXT.md) の 234〜236 行 | 済み |
| P15 | 事実 | Replay を包む部品が 2 つある。先読み（`PrefetchingReplayBuffer`）の `Push` は、先読みが動いている間、経験を浅く写して、あとで内側の `Push` に渡す（動いていなければ、すぐ渡す）。上位エピソード記憶の取り込みの `Push` は、内側に渡したうえで、全部の lane の報酬とエピソードの長さを足す。この部品は、DQN の Learner が、`learner.top_episode.enabled` が true のときに組む。出荷の設定は、上位エピソード記憶が無効である | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 2557〜2575・3096〜3145 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1087〜1119 行、[agent.txt](../../apps/runner/config/agent.txt) の 308 行 | 済み |
| P16 | 事実 | 行動の情報の基底の型（`BatchActionInfo`）は、行動・info・付帯の情報・初期優先度のヒントを受け取る公開の構築子と、それぞれを読む口を持つ。Replay の `Push` は、行動の情報を、この基底の口で読む。受け取った行動の情報を別の型へ変換する処理は、src のテスト以外に無い（表の下の検索「行動情報の型の変換」で 0 行） | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 574〜632 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1514〜1547 行 | 済み |
| P17 | 過去の判断 | 行動選択に添える入力は、その回の `MakeAction` の引数の構造体（`MakeActionOptions`）で渡す。入力が増えるときは、同じ構造体の欄として足す | [ADR 0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md)（Consequences） | 済み |
| P18 | 過去の判断 | 強制行動は `MakeAction` の入力とし、Actor の出力を、そのまま実行する。行動から作る値（ヒント、skip の判断、直前の行動）は、どれも実行された 1 つの行動から作る | [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) | 済み |
| P19 | 過去の判断 | 合法な行動が 1 つも無い行は、行動選択と、打ち切りの観測の受け取りでは止める。合法な行動が無い行でマスクを外す形は、合法でない行動を黙って選ぶので退けた | [ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md)（Considered Options）、[RFD0222](0222_dqn_action_mask_10rfd.md) の §12.2 | 済み |
| P20 | 守る線 | skip の途中も、強制行動があっても、方策の処理（forward、探索の乱数、診断の集計）は全部の lane で行い、対象でない lane の結果と乱数を変えない。強制なしの `MakeAction` と、マスクの無い構成の学習の系列は、変えない | [321 Agent 共通基盤のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の「変えるときの条件」、[RFD0098](0098_temporl_skip_policy_10rfd.md) の §4 D2・§5.5、[RFD0161](0161_observation_pipeline_10rfd.md) の §7.2、[RFD0222](0222_dqn_action_mask_10rfd.md) の §1・§10 | 済み |
| P21 | 守る線 | 汎用層の型・関数・検証は、特定の Agent・Env・アルゴリズムの名前を持たない。汎用機構の局所的な情報だけで正誤が決まる検査は、個別の実装の中に書かず、共通の処理として置いて利用側から呼ぶ。実データで決まる条件は、実行時に検証する | [AGENTS.md](../../AGENTS.md) の「汎用機構と利用側の責任境界」（388〜410 行） | 済み |
| P22 | 守る線 | 現行契約として認識した入力が不正なら `ANET_SYSTEM_ERROR` で止める。エラーの文には、対象の識別子、指定値、期待値を入れる | [AGENTS.md](../../AGENTS.md) の「Fail-Fast 原則」（430〜458 行） | 済み |
| P23 | 事実 | `anet::rl::Actor` か `anet::rl::Learner` を継ぐクラスは 12 個ある（表の下の検索「Actor と Learner の実装」）。本体が 10 個（DQN の Actor・Learner、DefaultDQNAgent、RainbowAgent、ImageCls の Actor・Learner、MuZero の Actor・Learner、PPO の Actor・Learner）、テスト用の口が 2 個（StubActor・StubLearner） | 表の下の検索「Actor と Learner の実装」（2026-12-13） | 済み |
| P24 | 事実 | 外の事例。PettingZoo の論文は、全員が同時に行動する形では、ターン制のゲームで、行動しない agent にダミーの行動を渡し続けることになる、と書く。RLlib の複数 agent の Env は、観測の辞書に、次に行動する agent の分だけを入れる。EnvPool の非同期の形は、step を終えた Env の分だけを、Env の番号を添えて返す | [作業ノート](../../reports/notes/turn_based_multi_agent_api.md) の 1〜3 | 済み |
| P25 | 過去の判断 | 開発者が示した対応方針の大枠。フラグを `BatchState` に置く、扱いを Agent の側に任せる、束ねる側が空にして渡し、経験を席ごとにつなぎ直す、DefaultDQN は最小限の直しにする、など | 開発者の発言（2026-12-13）。§10 の 1 | 済み |
| P26 | 事実 | Env と Runner は、`BatchState` を、観測と 3 本の bool の 4 つの値で作る。`BatchState` を名指す src のファイルは 46 個で、うちテストとテスト用の口が 27 個である（表の下の検索「BatchState を使うファイル」） | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 494〜495 行、表の下の検索「BatchState を使うファイル」（2026-12-13） | 済み |
| P27 | 事実 | 設計文書は、`BatchState` を「Observation と done、truncated、episode_start をまとめる」と書き、Actor・Learner の口と、`Push` の継ぎ目の検査を書く | [010](../design/010_framework_overview.jp.md) の 49 行、[110](../design/110_agents_and_learning.jp.md) の 30・36 行、[150](../design/150_replay_buffer.jp.md) の 43 行 | 済み |
| P28 | 事実 | Replay の `Push` は、行動の情報を基底の型（`BatchActionInfo`）で読む。読むのは、行動、info、初期優先度のヒントである。info の鍵は任意で、`decision` が無ければ、全部の行を判断として積む。ヒントが必ず要るのは、初期優先度のモードが actor_approx のときだけで、出荷の設定は fixed である。ヒントの型は、公開の構築子を持つ | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 377〜380・1514〜1536・1586 行、[rl.hpp](../../src/core/base/include/anet/rl.hpp) の 561〜565 行、[agent.txt](../../apps/runner/config/agent.txt) の 335 行 | 済み |
| P29 | 事実 | 経験が Agent の部品に渡る入口は、Learner の `UpdateFromBatch` のほかに、step の診断の口（`AgentStepDiagnosticsProvider::Observe`）がある。Runner の指標の部品が、Agent に診断の部品を作らせ、step ごとに経験を渡す。作るのは DefaultDQN と Rainbow だけで、実装は 2 つある（DQN 系が共有するものと、DefaultDQN が内的報酬の値を足すために包むもの）。DQN 系の診断は、DQN の Actor が作った行動の情報（γ の値、行動ごとの Q）を求め、全部の lane で集計する | [rl.hpp](../../src/core/base/include/anet/rl.hpp) の 863・876 行、[metrics.cpp](../../src/core/base/src/metrics.cpp) の 202 行、[dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp) の 109〜131 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1003 行、表の下の検索「step の診断を作る Agent」（2026-12-13） | 済み |
| P30 | 事実 | Actor の側で、lane をまたいで集計する指標は、行動の情報が答える lane の平均（価値の選択の診断、Q の差など）と、Actor の session の累積である。Runner が読むのは、Runner に返った行動の情報と、Runner が持つ Actor である。束ねる構成では、どちらも束ねる側のもので、子の値が画面に出るかは、束ねる側が決める | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 750〜831・1814〜1819・1973〜1992 行 | 済み |
| P31 | 事実 | 外の事例（経験をだれが作るか）。OpenSpiel の PyTorch 版の DQN は、agent 自身が、直前に行動した時点を覚えておき、次に呼ばれた時点とつないで遷移を積む。報酬は、次に渡された時点の 1 つである。RLlib は、行動していない agent の報酬を、同じ step の報酬の辞書で返せる。Tianshou は、行を agent の番号で分けて、それぞれの方策に渡し、ダミーの観測を作らない。次の手番まで報酬を足し合わせる処理と、更新の回数の数え方は、読んだ範囲には書かれていない | [作業ノート](../../reports/notes/turn_based_multi_agent_api.md) の 4〜6 | 済み |
| P32 | 事実 | Actor の `MakeAction` と Learner の `UpdateFromBatch` の実装は、本体に 11 か所ある（PPO 2、MuZero 2、ImageCls 2、DQN の Actor 1、DefaultDQNAgent 1、RainbowAgent 1、DQN の Learner 2）。テスト用の口にも、同じ関数を上書きするものがある | §7.4 の検索「入口」（2026-12-13） | 対象外 |
| P33 | 守る線 | フラグを立てるのは、束ねる Agent だけである（D8）。束ねる Agent は範囲の外で、リポジトリの中に、Agent が偽の行を受け取れるかを確かめる側がいない | §1.3、D8 | 対象外 |
| P34 | 事実 | Rainbow は、DefaultDQN と同じ Actor を、同じ組み立ての関数で作る。観測の加工と skip を渡さずに組むので、Rainbow の Actor は、観測の履歴も skip も持たない。Runner は、その Actor の `MakeAction` を直接呼ぶ | [rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 114〜127 行、[dqn_assembler.hpp](../../src/algo/dqn/src/dqn_assembler.hpp) の 66〜72 行 | 対象外 |
| P35 | 事実 | Rainbow の `UpdateFromBatch` は、打ち切りの行の合法手を確かめて、Learner に渡すだけである。報酬スケーラ、内的報酬、観測の取り込みを持たない | [rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 142〜162 行 | 対象外 |
| P36 | 事実 | DefaultDQN の前処理の口は、行の印を受け取らない。報酬スケーラの `Scale` は、報酬の Tensor だけを受け取る。内的報酬は、経験の全体を受け取って、採点と学習をする。観測の取り込みは、観測だけを受け取る | [scaler.hpp](../../src/core/base/include/anet/scaler.hpp) の 95〜100 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1105〜1126 行 | 対象外 |
| P37 | 事実 | 上位エピソード記憶の取り込みは、Replay の `Push` を包む部品である。内側に積んだあと、lane ごとに報酬と長さを足し、積んだ行の数を lane の数だけ進め、エピソードの終わりで、内側から直近のエピソードを写す | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 3096〜3145 行 | 対象外 |
| P38 | 事実 | 報酬スケーラの実装は 3 つある。定数のスケールは、統計を持たない。reward_std は、その回の報酬で統計を更新し、lane ごとの状態を持たない。return_std は、lane ごとの割引和を持ち、報酬の行の数が lane の数であることを求め、呼び出しごとに、全部の lane の割引和に割引率を掛けて報酬を足す。内的報酬の側のスケーラも、同じ型で作る | [scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) の 780・825・915〜932 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 202〜204 行 | 対象外 |
| P39 | 事実 | 内的報酬の採点（推定器の `Estimate`）は、観測の行のまとまりを受け取って統計を更新し、口に lane ごとの状態を持たない。学習は 2 方式ある。その回の lane から抽選する方式は、学習の回数を、lane の数に比例する値で数える。lane と時刻の格子にためてから抽選する方式は、時刻が決まった数だけたまると、1 回分として学習する。この方式には、ため終えた 1 回分の学習を、次の 1 回分をためる間の呼び出しに、同じ数ずつ配る構成（`intrinsic.learn.rollout.use_spread`。出荷の設定は false）がある。内的報酬の診断（ボーナスの平均など）は、全部の行で取る | [intrinsic.hpp](../../src/core/base/include/anet/intrinsic.hpp) の 23〜36 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 87〜158・254〜330 行、[agent.txt](../../apps/runner/config/agent.txt) の 68 行 | 対象外 |
| P40 | 事実 | 観測の正規化（Normalize の running）は、経験の取り込みで、渡された観測の全部の行から、統計と外れ値の割合と clip 率を更新し、観測はそのまま返す。constant のときも、取り込みで、clip 率を全部の行で更新する。DefaultDQN は、現在の観測と次の観測を、順に取り込みに通す | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 831〜838・868〜872 行、[scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) の 312〜317・507 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1118〜1126 行 | 対象外 |
| P41 | 事実 | DQN の Learner は、`UpdateFromBatch` の呼び出しごとに、決まった量（replay_ratio が正なら「lane の数 × replay_ratio ÷ batch の大きさ」、そうでなければ「1 ÷ update_interval」）を足し、たまった量が 1 以上の間、更新を繰り返す。warm-up と、学習率などのスケジュールは、渡された exp_step で進む | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 234〜240・1805〜1817・1861〜1874・1917〜1925 行 | 対象外 |
| P42 | 過去の判断 | 開発者が、統計を持つ前処理と上位エピソード記憶を止める案を退けたときの理由。最小限の直しといっても、アルゴリズムとして守りたい線がある。AI は、「学習の部品が、偽の行で値を歪めずに働くこと」と読み、確かめを添えて進めた | 開発者の発言（2026-12-13）。§10 の 1 の 9 | 対象外 |
| P43 | 事実 | DQN の Actor の `MakeAction` は、合法な行動が無い行と強制行動の合法の検査を、方策の刻み・履歴・skip の状態を変える前に、1 つの関数で行う。この関数は、Env の観測のマスクで調べる | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1694〜1703 行、[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp) の 57〜78 行 | 対象外 |
| P44 | 事実 | 内的報酬の、その回の lane から抽選する方式は、組むときに、lane の数が 1 回の学習の件数（`intrinsic.learn.intake.batch_size`）以上であることを確かめる。1 回の呼び出しでは、件数ぶんの行が取れる回数だけ学習し、たまった量は次の呼び出しへ持ち越す | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 211〜215・303〜327 行 | 対象外 |

検索（どれも出力を切らずに引いた。2026-12-13）:

```text
GetSingle                  git grep -n "GetSingle(" -- src
mask を読む Agent          git grep -n "ReadActionMask\|kActionMask\|action_mask" -- src/algo   のうち、src/algo/dqn/ で始まらない行
行動情報の型の変換         git grep -n "_cast<.*ActionInfo" -- src   のうち、ファイル名に _test を含まない行
Actor と Learner の実装    git grep -n -E "public (anet::rl::)?(Actor|Learner)\b" -- 'src/*.hpp' 'src/*.cpp'   のうち、ファイル名に _test. を含まない行
BatchState を使うファイル  git grep -l "BatchState" -- src
step の診断を作る Agent    git grep -n "CreateStepDiagnosticsProvider" -- 'src/*.hpp'   のうち、宣言に override がある行（2 行。DefaultDQNAgent と RainbowAgent）
```

## 3. 現状（2026-12-13 に確かめた）

行番号は `e314991e` の作業ツリーのものである（§2 が挙げる src のファイルに、未コミットの変更は無い）。

### 3.1 口

- `BatchState` の中身と写しは P2、入る場所は P3 のとおりである。行を区別する欄は無い。
- 行ごとに何かを伝える口は、今は 2 つある。強制行動（P4）は、行動選択にだけ渡り、Learner には渡らない。行動の info の `decision`（P6）は、Actor が出す値で、skip の区間の境を表し、`decision` が偽の行も積む。
- 2 人対戦・手番・役に当たる仕組みは、src と設計文書に無い（`git grep -n -i` で、`two.player`・`2人対戦`・`手番`・`multi.agent`・`マルチエージェント`・`player_id`・`current_player`・`opponent`・`self.play`・`自己対戦`・`対戦相手`・`to_play` を、`src`・`docs/design` の `*.jp.md`・`CONTEXT.md` に引いて 0 行）。
- 束ねる側が組み直した行動の情報は、基底の型のまま、Replay の `Push` が受け取れる（P28）。暫定の起票で確かめていなかった点である。

### 3.2 DQN の Actor

- 入口で、合法な行動が無い行を調べて止まる（P8・P43）。束ねる側が、手を決めない行のマスクを全部偽にして渡すと、ここで止まる。
- 履歴を持つ構成では、渡された全部の lane の行を履歴に足す（P9）。空にした行が、その lane の履歴に入る。
- skip と、NoisyNet の保持方式 episode は、lane ごとの状態を持つ（P10）。
- Actor の指標は、lane をまたいで集計する（P30）。暫定の起票で確かめていなかった点である。

### 3.3 DQN の経験の受け取りと Replay

- DefaultDQN と Rainbow の `UpdateFromBatch` は、入口で、打ち切りの行の合法手を確かめる（P11）。
- DefaultDQN の前処理は全部の行に掛かり（P12・P36）、報酬スケーラ・内的報酬・観測の正規化は、統計や lane ごとの状態を、全部の行で進める（P38〜P40）。
- Learner は、経験を Replay の `Push` に渡し、更新の回数を、呼び出しごとに決まった量で数える（P13・P41）。`Push` は、全部の lane を 1 行ずつ積み、継ぎ目を確かめる（P13・P14）。
- 上位エピソード記憶の取り込みは、全部の lane の報酬と長さを足す（P15・P37）。
- step の診断は、経験の 3 つ目の入口で、全部の lane で集計する（P29）。

### 3.4 ほかの Agent

- PPO・MuZero・ImageCls は、合法手のマスクを読まない（P7）。空にした行を渡しても止まらず、その行を学習に入れる。

### 3.5 外の事例

P24・P31 のとおりである。口の形は、行動する分だけを抜き出して番号を添える形（RLlib・EnvPool・Tianshou）と、全員の分を渡してダミーで埋める形（PettingZoo の論文が弱みとして挙げる形）の両方がある。本書は、行の数を変えずにフラグを添える形で、後者に近い。束ねる側が行を抜き出す形を採らない理由は、§10 の 1 にある。経験の作り方は、読んだ実装のうち 2 つが、agent から見た行だけで進める（OpenSpiel は agent 自身の遷移だけを積み、Tianshou は自分の行だけを方策に渡す）。RLlib の文書には、この点は書かれていない。本書の D5 は、この形と同じ向きである。

## 4. 確定事項

「決め方」の列は、問い（1 問ずつ聞いた）、一覧（聞かずに示し、番号が挙がらなかった）、細部（細部の一覧。推奨の既定で埋める、と開発者が答えた）、起草（決定から導いて AI が書いた）、残る未決（起草のあとに残った未決をまとめて聞き、推奨で埋める、と開発者が答えた）のどれかである。

| 番号 | 決定 | 理由と依存 | 決め方 |
|---|---|---|---|
| D1 | フラグの欄の名前は `BatchState::active`、用語は「有効な行」（active row）にする。偽の行は、有効な行でない行の、本書の中の呼び方である。欄を読む関数 `ReadActiveRows` と、偽の行を受け付けない側の検査 `RequireAllRowsActive` は、`BatchState` のメンバ関数にする | 「判断」（decision）は skip の用語で、言い換えに使えない（P6）。欄は、行動選択と経験の両方に入る（P3）ので、片方の場面だけを言う語（`acting`・`assigned`）は合わない。`valid` は、用語集が Replay の語として避けている。rl.hpp と用語集に、`active` の別の意味は無い。欄を読むことは State 自身のことなので、メンバ関数にする。公開ヘッダの草案は §10 の 3 | 問い |
| D2 | フラグに対応していない Agent は、受け取る側が、入口で `RequireAllRowsActive` を呼んで止める。本体では、PPO・MuZero・ImageCls の Actor の `MakeAction` と、Learner の `UpdateFromBatch` の 6 つの入口である。基盤の外で書く Actor・Learner は、偽の行を扱うか、入口でこの検査を呼ぶ。呼ばなければ、偽の行が黙って学習に入る。どちらも、設計文書 110 に書く | フラグを立てるのは束ねる Agent だけで、偽の行を渡す側が、子にする Agent を選ぶ（P33）。リポジトリの中の対応していない Agent は、6 つの入口で止まり、テストで確かめられる（P32）。退けた形は、Agent が「受け取れる」と答える口（確かめる側が範囲の外）と、基底の口が検査してから実装を呼ぶ形（全部の Agent が通る口の形を、リポジトリに無い構成のために変える）である。依存: D1・D8 | 問い |
| D3 | Rainbow は、対応していない側に置いて止める。共有の Actor に、偽の行を受け付けるかの切り替えを足し（D22）、Rainbow は、受け付けない側で組む。Rainbow の `UpdateFromBatch` も、入口で `RequireAllRowsActive` を呼ぶ | 開発者の選択である（AI の推奨は、受け取れる側に入れる形だった）。対応の対象を、起点の方針が名指した DefaultDQN に絞る（P25）。Rainbow は DefaultDQN と同じ Actor を使う（P34）ので、止めるには、共有の Actor に切り替えが要る。依存: D2・D22 | 問い |
| D4 | DefaultDQN の、報酬スケーラの動的スケール、内的報酬、統計を更新する観測の正規化、上位エピソード記憶は、偽の行に対応させる。偽の行を、統計と集計から外す。偽の行を受け取っても、この 4 つの構成では止めない | 開発者の選択である（AI の推奨は、4 つとも止める形だった）。最小限の直しといっても、学習の部品が、偽の行で値を歪めずに働くことは守る（P42）。止める形では、出荷の設定（動的スケールが有効。P12）のままでは子にできず、そのまま通す形では、統計が黙ってずれる。依存: D5 | 問い |
| D5 | 偽の行は、「その Agent にとって無かった step」として扱う。DefaultDQN の、経験の受け取りの側（前処理、Learner、Replay）で、統計・集計・件数・lane ごとの状態で進む仕組みは、どれも、真の行だけで進める。部品ごとの形は §6.7 である。行動選択の側（Actor の指標と session の累積）は、範囲の外である（§1.3） | `Push` が偽の行を飛ばし、その Agent から見た遷移の並びにする（D12）のと、同じ考え方である。件数を全部の行で数えると、積んだ遷移 1 件あたりの更新の回数が、フラグの有無で変わる（P41）。退けた形は、統計と集計の値からだけ外し、件数と時刻で進むものは全部の行で進める形である。外の事例のうち、OpenSpiel と Tianshou も、agent から見た行だけで進める（P31）。依存: D4・D12 | 問い |
| D6 | フラグは、`BatchState` の行ごとの bool の欄 1 本として置く。行動選択の要求（`MakeActionOptions`）にも、観測の鍵にも置かない | 開発者の方針（P25）。フラグは、行動選択と経験の両方で要るが、`MakeActionOptions` は Learner に渡らない（P4）。`BatchState` は両方に入る（P3）。[ADR 0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md) の帰結（P17）との関係は §6.10 | 一覧 |
| D7 | フラグの読み方は、置く場所で決まる。`MakeAction` の state では、真の行の行動を、受け取った Agent が決める。経験の state では、真の行が、その Agent から見た 1 つの遷移としてそろっていて、積んでよい。経験の next_state のフラグは、読まない | 開発者の方針（P25）。行を積むかは、遷移の始まりの側（state）で決まる。`Push` が継ぎ目を読むのも、state の側である（P13） | 一覧 |
| D8 | 欄が未定義なら、全部の行が有効である。Env と Runner は、フラグを立てない。今ある 4 つの値での構築は、そのまま通り、欄は未定義になる。未定義と「全部真」は、同じ意味として扱う | 開発者の方針（P25）。今ある Env・Agent・Runner を変えずに通す（P26） | 一覧 |
| D9 | `Clone`・`To`・`GetSingle`・`ToString` が、フラグを写す。`ToString` は、欄が定義されているときだけ項目を足し、未定義なら今の文字列のままにする。`GetSingle` は、未定義なら真を入れる | 開発者の方針（P25）。`ToString` を未定義で変えないのは、フラグを立てない構成のログを変えないためである（ゴールの 5 つ目）。`GetSingle` は呼ぶ所が無い（P2）が、消すのは、呼ばれない関数の課題（§12）の仕事なので、写すだけにする | 一覧 |
| D10 | フラグをどう扱うかは、受け取った Agent が決める。束ねる側は、行を抜き出さず、行の数を lane の数のままにして渡す | 開発者の方針（P25）。アルゴリズムによって、扱い方が変わりうる。行を抜き出すと、子が lane ごとの状態を番号で引く直しが残る（§10 の 1 の 6） | 一覧 |
| D11 | DQN の Actor（偽の行を受け付ける側で組んだもの）は、偽の行を、合法な行動が無い行の検査から外す。方策に渡す合法手のマスクは、偽の行だけ、全部真に差し替える。全部の lane を forward し、探索の乱数も、全部の lane で今の順に引く。偽の行の行動・Q・ヒント・付帯の情報は、意味を持たず、呼び出し側が捨てる。真の行の検査は、今のまま残す | 開発者の方針（P25）。方策の処理を全部の lane で行う形は、skip と強制行動の今の決まりと同じである（P20）。マスクを外す形は [ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md) が退けた（P19）が、退けた理由は、合法でない行動を黙って選んで実行することで、偽の行の行動は実行しないので、前提が違う（§6.10）。マスクを全部偽のまま方策に通さないのは、合法な行動が無い行を通す道が、方策のどの経路でも確かめられているとは言えないことと、lane をまたいで足す Actor の値に、合法でない行動を埋める値を入れないためである。依存: D3・D14・D15 | 一覧 |
| D12 | `DefaultReplayBuffer` の `Push` は、欄が定義されていれば、偽の行を飛ばす。継ぎ目の検査、書き込み、n-step の記録、打ち切りの次の観測の書き込みの、どれも行わない。lane が次に `episode_start` を期待するかの状態も、偽の行では変えない。真の行は、今までどおり積む。報酬・行動の info の `decision`・ヒントの行の数の検査（lane の数）は、今のまま、全部の行に当てる。先読みの `Push` は、経験をそのまま運ぶので、直さない | 開発者の方針（P25）。偽の行を飛ばすと、[ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md) の継ぎ目の検査（P14）が、その Agent から見た遷移の並びに、そのまま当たる。先読みは、経験を浅く写すので、フラグも一緒に運ぶ（P15）。依存: D14 | 一覧 |
| D13 | DefaultDQN の `UpdateFromBatch` の入口の検査（打ち切りの行の合法手。P11）は、経験の state のフラグが真の行だけに当てる | 偽の行は読まない（D12）。束ねる側は、偽の行を空にして渡す（§6.9）。真の行が打ち切りで終わるときに、束ねる側が守ることは、§6.9 の 8 である。依存: D7・D14 | 一覧 |
| D14 | フラグの形は、bool の 1 次元で、行の数が done の行の数と同じである。`ReadActiveRows` が、§6.2 の表で検査し、反すれば `ANET_SYSTEM_ERROR` で止める。フラグを読む側は、この関数を通す | 形の正誤は、汎用機構の局所的な情報だけで決まるので、共通の処理に置く（P21・P22）。依存: D1 | 一覧 |
| D15 | DQN の Actor は、観測の加工が過去の行を 1 つ以上読む構成、skip が有効な構成、NoisyNet のエピソードごとの保持の構成で、偽の行を受け取ったら、その呼び出しの入口で止める（§6.8）。構築の時点では止めない。フラグが未定義か全部真なら、どの構成も止めない | 開発者の方針（P25）。lane ごとの状態に、空にした行が入る（P9・P10）。今の行だけの履歴（さかのぼる行が 0）は、偽の行が入っても、あとの呼び出しで読まれないので、止めない。フラグは実行時のデータで、構築の時点では、偽の行が来るかが分からない（P21）。依存: D14・D21 | 一覧 |
| D16 | DQN 系の step の診断（2 つの実装）は、`Observe` の入口で、経験の state に `RequireAllRowsActive` を呼ぶ。偽の行を受け取ったら止まる | step の診断は、経験の 3 つ目の入口で、全部の lane で集計する（P29）。止めないと、偽の行が集計に黙って入る（ゴールの 4 つ目）。偽の行を除いて集計する形は、診断と表示の関心で、範囲の外である（§1.3）。依存: D2 | 一覧 |
| D17 | DQN の Learner と Replay は、束ねる側が基底の `BatchActionInfo` で組んだ行動の情報を、そのまま受け取る。口は足さない | Replay の `Push` は、基底の口で読み、info の鍵とヒントは任意である（P28）。行動の情報を別の型へ変換する処理は無い（P16） | 一覧 |
| D18 | 偽の行を指す強制行動は、`ANET_SYSTEM_ERROR` で止める。文に、lane を入れる。真の行を指す強制行動は、今までどおり、範囲と合法を調べる | 強制行動は、その行で手を決める Agent へ振り分ける（§6.9 の 5）。偽の行を指す強制は、束ねる側の振り分けの誤りで、契約に反する入力は止める（P22）。暫定の起票の「合法の検査から外して通す」から改めた。依存: D11 | 細部 |
| D19 | `ReadActiveRows` は、欄が定義されていれば、CPU の bool の 1 次元（行の数）を返し、未定義なら、空の値（全部の行が有効）を返す | フラグを立てない構成で、Tensor の演算を増やさない（§6.11）。依存: D14 | 細部 |
| D20 | エラーの文に入れるもの。`RequireAllRowsActive` は、呼び手の名前と、最初の偽の lane（`lane=<番号>`）。制限（§6.8）は、表の「文に入れるもの」の列のとおりで、どの行も、最初の偽の lane を入れる。設定キーの値で決まる行（R2・R3）は、完全キーと値を入れる。観測の加工の作りで決まる行（R1）は、決める設定キーが 1 つでないので、過去の行を読むことと、さかのぼる行の数と、`actor_key` を入れる。フラグの形の検査は、`BatchState::active`、実際の dtype と形、期待する形 | エラーの文には、対象の識別子、指定値、期待値を入れる（P22） | 細部 |
| D21 | 制限の条件は、§6.8 の表の 3 行である。観測の加工が宣言する系列の範囲の、さかのぼる行の数が 1 以上である。skip が有効である。行動選択の forward が使う NN 実行設定が、NoisyNet を標本で引き、保持方式が episode である | D15 を、今ある設定の値で言い直したものである（P9・P10） | 細部 |
| D22 | 共有の Actor の、偽の行を受け付けるかの切り替えは、Actor を組む関数の引数で持つ。設定キーは足さない。DefaultDQN は受け付ける側、Rainbow は受け付けない側で組む。引数の既定は、受け付けない側にする。受け付けない側の Actor は、`MakeAction` の入口で `RequireAllRowsActive` を呼ぶ | Agent の種類で決まることで、Run ごとに選ぶ値ではない（D3・D33）。既定を受け付けない側にするのは、これから足す DQN 系の Agent が、止まる側で組まれるようにするためである | 細部 |
| D23 | 報酬スケーラの `Scale` に、省略できる有効な行の引数を足す。省略すれば、今と同じである。渡せば、統計と lane ごとの状態を、真の行だけで進める（§6.7）。有効な行は、bool の 1 次元で、行の数が報酬の行の数と同じである。違えば、`ANET_SYSTEM_ERROR` で止める。公開ヘッダの草案は §10 の 3 | return_std が、lane ごとの割引和を持ち、行の数が lane の数であることを求める（P38）ので、真の行だけを抜き出して渡せない。依存: D5 | 細部 |
| D24 | 内的報酬の採点と、観測の取り込みは、DefaultDQN が、真の行だけを抜き出して通し、結果を、元の行の位置に戻す。偽の行の位置の中身は、意味を持たない。推定器と、観測の加工の口は、変えない。採点のあとの、終端のボーナスを消す処理と、ボーナスの診断も、同じ真の行で行う | どちらも、口に lane ごとの状態を持たない（P39・P40）ので、行を抜き出して渡せる。推定器が出すエラーの文の行の番号は、抜き出したあとの並びでの番号になる。lane の番号への読み替えは、実装計画で扱う。依存: D5 | 細部 |
| D25 | 内的報酬の、ためてから抽選する方式は、真の行だけをため、たまった観測の件数が「lane の数 × 長さ」に達したら、1 回分として学習する。1 回の呼び出しで、件数が境目を越えたら、境目までの行で 1 回分を閉じ、越えた行は、次の 1 回分の最初の行として数える。学習を呼び出しに配る構成（`intrinsic.learn.rollout.use_spread` が true）では、配る学習の step の数を、累積で決める。次の 1 回分に k 件目までをためた時点で、進んでいる step の数は、「1 回分の step の数 × k ÷（lane の数 × 長さ）」の小数を切り捨てた値である。呼び出しごとに、この値が増えた分だけ学習する。境目を越える呼び出しでは、境目までの行で、前の 1 回分の残りの step を全部進めてから、ためる側と学ぶ側を入れ替え、越えた行を、同じ式で数える | 1 回分の観測の件数と、学習の step 数の計算が、今のまま保てる（P39）。時刻の数で区切ると、1 回分の観測の件数が、毎回変わる。配る step の数を今のままにすると、真の行が少ないほど、1 回分をため終えるまでの呼び出しが増え、学習の step が、組むときに確かめた数を超える。累積の式は、全部の行が真のとき、今の配り方（余りを次の呼び出しへ持ち越す形）と同じ値になる。依存: D5 | 細部 |
| D26 | 真の行が 1 つも無い呼び出しは、止めない。統計・診断・更新の回数を動かさず、Replay にも積まない | 全部の lane が相手の番の step は、正常な入力である。依存: D5 | 細部 |
| D27 | 報酬スケーラと内的報酬と観測の取り込みの診断の値（平均、最大、clip 率、外れ値の割合など）は、真の行だけで取る。真の行が無い回は、前の値のままにする | D5 の帰結である。偽の行の値は、意味を持たない | 細部 |
| D28 | 上位エピソード記憶の取り込みは、真の行だけを数える。lane ごとの報酬と長さ、エピソードの終わり、積んだ行の数（記憶の寿命の基準）を、真の行だけで進める | 偽の行を数えると、長さが、内側の Replay に積んだ行の数とずれる（P37）。依存: D5・D12 | 細部 |
| D29 | 束ねる側の前提（§6.9）の検査は、足さない。真の行の継ぎ目は `Push` の今の検査（D12）が、偽の行を指す強制行動は Actor（D18）が、打ち切りで終わる真の行のマスクは入口の検査（D13）が確かめる。偽の行が空であることは、確かめない。前提に、「子に渡す step の数は、束ねる側が決める」を足す | 束ねる側は範囲の外で、空であることを確かめるには、偽の行の全部の観測を読むことになる。利用側の責任に置く（P21）。warm-up とスケジュールは、渡された exp_step で進む（P41）ので、数え方は、渡す側が決める | 細部 |
| D30 | 足すテストは、フラグと共通の検査を `src/core/base/src` の rl・Replay・報酬スケーラのテスト、DQN を `src/algo/dqn/src` のテスト、止める側を各 Agent のテストに置く。タグは `[rfd0225][active_rows]` に、部品の語を足す。どれも既定のスイートで流す | 今あるテストのタグの形（`[rfd0222]` など）にそろえた。どれも小さな Network と CPU で、すぐ終わる | 細部 |
| D31 | 速さの受入は、置かない。フラグを立てない出荷の 4 環境の、前後の一致（受入 A10）で確かめる | フラグが未定義のときに増えるのは、呼び出しごとに、欄が定義されているかを見ることだけである（§6.11） | 細部 |
| D32 | 設計文書 010（State の説明）、110（Actor・Learner の契約と、基盤の外で書く Agent が守ること）、150（`Push`）、200（DefaultDQN の対応と制限、Rainbow が止まること、更新の回数）、212（内的報酬）、216（上位エピソード記憶）を直す。設計文書は新設しない。英訳と wiki のトピック別まとめは、道具と別の工程が作り直すので、本書の実装では直さない | P27。新しい仕組みではなく、今ある型の欄と、今ある部品の振る舞いの追加である。内的報酬と上位エピソード記憶は、D4 で振る舞いが変わる | 細部 |
| D33 | 設定キーは、足さず、変えない。制限は、今ある設定キーの値で決まる | フラグを立てる構成が、出荷の設定に無い | 細部 |
| D34 | DQN の Learner が、`UpdateFromBatch` の呼び出しごとに足す量（P41）は、今の量に「真の行の数 ÷ lane の数」を掛けた値にする。欄が未定義なら、今の量のままである。全部の行が真のときも、今の量とちょうど同じ値にする | D5 を、Learner の更新の回数に当てたものである。replay_ratio の意味（積んだ遷移 1 件あたりの更新の回数）が、フラグの有無で変わらない。update_interval で数える構成にも、同じ比を掛け、決まりを 1 つにする。未定義と「全部真」は、同じ意味である（D8）ので、計算の順で値がずれないようにする | 起草 |
| D35 | 内的報酬の、その回の lane から抽選する方式は、たまる量を、真の行の数に比例させ、抽選を、真の行から行う | D5 を、この方式に当てたものである（P39・P44） | 起草 |
| D36 | 内的報酬の、その回の lane から抽選する方式で、その回の真の行が、1 回の学習の件数（`intrinsic.learn.intake.batch_size`）に満たないときは、その回は学習せず、たまった量を次の呼び出しへ持ち越す。その回の分を足したあとの、たまった量が 1 以上あるのに、真の行が件数に満たずに、1 度も学習できなかった呼び出しで、WARN を出す。WARN は、Agent ごとに一度だけである。文に、1 回の学習の件数、その回の真の行の数、件数の設定の完全キーを入れる。設計文書 212 に、件数を 1 回あたりの真の行の数以下にすることを書く | 今の作りは、件数ぶんの行が取れる回数だけ学習し、残りを持ち越す（P44）。組むときの検査（lane の数が件数以上）は、フラグの無い構成では、毎回学習できることを保証するが、偽の行がある構成では、真の行の数が毎回変わる。真の行が、いつも件数に満たない構成では、学習が 1 度も進まないので、黙らせない。出荷の設定は、件数が 32 で、2 席の束ねで lane が 64 に満たなければ、これに当たる。依存: D35 | 残る未決 |
| D37 | 実装は、段階に分けない | 開発者は、分け目を求めていない。課題ごとの 2 段階（フラグと共通の検査と止める側の Agent、そのあと DQN の対応）にも分けられるが、分けると、実装とレビューが 2 回ずつになる | 残る未決 |
| D38 | 「行ごとのフラグを `BatchState` に置き、偽の行の扱いを、受け取った Agent に任せる」判断を、[ADR 0109](../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md) に記録する。ADR 0072・ADR 0083・ADR 0108 の先頭に、注記を足す | ADR 0072 の帰結（P17）と別の置き場で、ADR 0083 の「Actor の出力を、そのまま実行する」が偽の行で成り立たず、ADR 0108 が退けた形を偽の行でだけ採る（§6.10）。公開の型の欄なので戻しにくく、背景を知らないと意外に見える。退けた形が複数ある（§10 の 1 の 6、§10 の 2） | 残る未決 |

## 5. 未決表

なし。グリルの終わりに残った 3 つ（内的報酬の学習で真の行が足りない回の扱い、実装の分け目、ADR を起こすか）は、開発者が「推奨で埋める」と答え、D36〜D38 に移した。

## 6. 仕様

### 6.1 フラグ（D1・D6〜D9）

- `BatchState` に、行ごとの bool の欄 `active` を足す。真の行を「有効な行」、偽の行を「偽の行」と呼ぶ。
- 未定義なら、全部の行が有効である。Env と Runner は立てない。立てるのは、複数の Agent を束ねる Agent である（範囲の外）。4 つの値で作ってから、欄に値を入れる。
- 読み方は、置く場所で決まる。

| 置く場所 | 真の行の意味 | 読む側 |
|---|---|---|
| `MakeAction` の state | 受け取った Agent が、この行の行動を決める | Actor |
| 経験の state | この行は、その Agent から見た 1 つの遷移としてそろっていて、積んでよい | Learner と Replay、step の診断 |
| 経験の next_state | 読まない | — |

- `Clone`・`To`・`GetSingle`・`ToString` が写す。`ToString` は、定義されているときだけ `active=` の項目を足す。`GetSingle` は、未定義なら真を入れる。

### 6.2 フラグの検査（D14・D19・D20）

フラグを読む側は、`BatchState::ReadActiveRows` を通す。表は、上から順に当て、最初に当たった行で扱う。

| 入力 | 扱い |
|---|---|
| 欄が未定義 | 空の値を返す（全部の行が有効） |
| 定義されていて、dtype が bool、次元が 1、行の数が done の行の数と同じ | CPU へ移した値を返す。全部が偽でも、行の数が 0 でも、そのまま返す |
| 上のどちらでもない（dtype が bool でない、次元が 1 でない、行の数が違う） | `ANET_SYSTEM_ERROR`。文に、`BatchState::active`、実際の dtype と形、期待する形（bool、[行の数]）を入れる |

欄の置き場（device）は問わない。`To` が、ほかの欄と一緒に移す。

### 6.3 偽の行を受け付けない側（D2・D3・D16・D22）

- `BatchState::RequireAllRowsActive` は、`ReadActiveRows` で読み、偽の行が 1 つでもあれば `ANET_SYSTEM_ERROR` で止める。文に、呼び手の名前と、最初の偽の lane（`lane=<番号>`）を入れる。未定義か全部真なら、何もしない。
- 呼ぶ所は、次の表のとおりである。Actor は、渡された state に、Learner と step の診断は、経験の state に呼ぶ。

| 呼ぶ所 | 数 |
|---|---|
| PPO・MuZero・ImageCls の、Actor の `MakeAction` と Learner の `UpdateFromBatch` | 6 |
| 偽の行を受け付けない側で組んだ DQN の Actor（Rainbow の Actor）の `MakeAction` | 1 |
| RainbowAgent の `UpdateFromBatch` | 1 |
| DQN 系の step の診断の `Observe`（DQN 系が共有するものと、DefaultDQN が包むもの） | 2 |

- 基盤の外で書く Actor・Learner は、偽の行を扱うか、入口でこの検査を呼ぶ。設計文書 110 に書く。

### 6.4 DQN の Actor（D11・D15・D18）

偽の行を受け付ける側で組んだ Actor（DefaultDQN の Actor）は、フラグに偽の行があるとき、次のようにする。フラグが未定義か全部真なら、今と同じである。

- 制限（§6.8）に当たれば、方策の刻み・履歴・skip の状態を変える前に止める。
- 偽の行を指す強制行動があれば、同じく、状態を変える前に止める。
- 合法な行動が無い行の検査は、真の行だけに当てる。真の行に合法な行動が無ければ、今までどおり止める。真の行を指す強制行動の合法の検査も、今のままである。
- 方策に渡す合法手のマスクは、偽の行だけ、全部真に差し替える。返す付帯の情報のマスクも、差し替えたあとの値になる。観測に `action_mask` が無い構成では、差し替えるものが無い。
- 全部の lane を forward し、探索の乱数も、全部の lane で今の順に引く。返す行動の行の数は、lane の数のままである。
- 偽の行の行動・Q・ヒント・付帯の情報は、意味を持たない。呼び出し側が捨てる。

### 6.5 Replay の Push（D12・D28）

フラグ（経験の state の `active`）に偽の行があるとき、`DefaultReplayBuffer` の `Push` は次のようにする。未定義か全部真なら、今と同じである。

- 行の数の検査（報酬・行動の info の `decision`・初期優先度のヒントが、lane の数だけあること）は、今のまま、全部の行に当てる。
- 継ぎ目の検査（P14）は、真の行だけに当てる。偽の行の `episode_start` は読まない。
- 真の行だけを積む。偽の行は、観測・行動・報酬・終わり方のどれも書かず、n-step の記録にも入れず、打ち切りの次の観測も書かない。
- lane が次に `episode_start` を期待するかの状態は、真の行でだけ更新する。
- その結果、ある lane の遷移の次の局面は、同じ lane に次に積んだ真の行になる。

上位エピソード記憶の取り込みの `Push` は、内側の `Push` に渡したあと、真の行だけを数える。lane ごとの報酬と長さ、エピソードの終わりの判定、積んだ行の数を、真の行だけで進める。

### 6.6 DefaultDQN の経験の受け取り（D13・D17・D24・D26）

`UpdateFromBatch` は、経験の state のフラグを読み、偽の行があるとき、次のようにする。未定義か全部真なら、今と同じである。

- 入口の検査（打ち切りの行の合法手）は、真の行だけに当てる。
- 報酬スケーラ、内的報酬、観測の取り込みは、§6.7 のとおり、真の行だけで進める。
- Learner に渡す経験は、行の数が lane の数のままで、state のフラグを保つ。偽の行の位置の報酬と観測は、意味を持たない。`Push` が飛ばすので、Replay に入らない。
- 行動の情報は、基底の `BatchActionInfo` のままでよい。
- 真の行が 1 つも無ければ、統計・診断・更新の回数を動かさず、Replay にも積まずに返る。

### 6.7 真の行だけで進めるもの（D5・D23〜D28・D34・D35）

フラグに偽の行がある呼び出しでの、部品ごとの形である。「偽の行は、その Agent にとって無かった step」の 1 つの決まりを、部品に当てたものである。

| 部品 | 真の行だけで進めるもの | 渡し方 |
|---|---|---|
| 報酬スケーラ（定数のスケール） | clip 率の診断 | `Scale` に、有効な行を渡す |
| 報酬スケーラ（reward_std） | 統計（件数・平均・ばらつき）と、clip 率の診断 | 同上 |
| 報酬スケーラ（return_std） | lane ごとの割引和（偽の行の lane は、割引率を掛けず、報酬も足さない）と、統計、clip 率の診断 | 同上 |
| 内的報酬の採点 | 推定器の統計と、内的報酬の側のスケーラ（上の 3 行と同じ）、終端のボーナスを消す処理、ボーナスの診断（平均・最大・最小・正の割合・外的の報酬との比） | 真の行の観測だけを抜き出して推定器に渡し、結果を元の位置に戻す。スケーラには、有効な行を渡す |
| 内的報酬の学習（その回の lane から抽選する方式） | たまる量（真の行の数に比例）と、抽選の対象（真の行）。真の行が 1 回の学習の件数に満たない回の扱いは D36 | Agent の中で行を選ぶ |
| 内的報酬の学習（ためてから抽選する方式） | ためる観測（真の行だけ）。たまった件数が「lane の数 × 長さ」に達したら、1 回分として学習する。越えた行は、次の 1 回分の最初の行として数える。学習を呼び出しに配る構成では、配る step の数を、ためた件数の累積で決める（D25 の式） | 同上 |
| 観測の取り込み（Normalize） | running の統計と外れ値の割合、constant と running の clip 率。現在の観測と次の観測の、どちらも、state のフラグが真の行だけ | 真の行だけを抜き出して取り込みに通し、結果を元の位置に戻す |
| 上位エピソード記憶 | lane ごとの報酬と長さ、エピソードの終わり、積んだ行の数 | 取り込みの `Push` が、経験の state のフラグを読む |
| Learner の更新の回数 | 呼び出しごとに足す量（今の量 ×「真の行の数 ÷ lane の数」） | Learner が、経験の state のフラグを読む |

偽の行の位置に返る値（スケールした報酬、ボーナス、取り込んだ観測）は、意味を持たない。

渡された step の数で進むもの（Learner の warm-up、学習率などのスケジュール、内的報酬の係数、方策の刻み）は、本書では変えない。渡す値は、束ねる側が決める（§6.9 の 6）。

### 6.8 制限（D15・D21）

偽の行を受け付ける側で組んだ DQN の Actor の `MakeAction` は、フラグに偽の行がある呼び出しで、次の構成なら、`ANET_SYSTEM_ERROR` で止める。表は、上から順に当て、最初に当たった行の文で止める。どの行にも当たらなければ、止めない。フラグが未定義か全部真なら、どの行も当てない。

| 番号 | 条件 | 文に入れるもの |
|---|---|---|
| R1 | 観測の加工（Perception）が宣言する系列の範囲の、さかのぼる行の数が 1 以上である。例: FrameStack の 2 枚以上、直前の行動の系列。FrameStack の 1 枚は、さかのぼる行が 0 なので、当たらない | 過去の行を読むことと、さかのぼる行の数、`actor_key`、最初の偽の lane |
| R2 | skip が有効（`DefaultDQNAgent.skip.enabled` が true） | 完全キーと値、最初の偽の lane |
| R3 | 行動選択の forward が使う NN 実行設定の `noisy.mode` が `sample` で、`noisy.hold` が `episode` | `noisy.hold` の完全キーと値、最初の偽の lane |

経験の受け取りの側には、制限が無い（D4）。Rainbow は、どの構成でも止まる（§6.3）。

### 6.9 束ねる側の前提（範囲の外の Agent が守ること。D29）

本書の DQN の対応は、束ねる側が次を守ることを前提にする。本書は、4 つ目の一部（`Push` の継ぎ目の検査）と、5 つ目（D18）と、8 つ目（D13）を除いて、検査しない。

1. 偽の行は、空にして渡す。観測は 0、合法手のマスクは全部偽、報酬は 0、done・truncated・episode_start は偽にする。
2. 経験は、席ごとにつなぎ直してから渡す。子の番が次に来るか、エピソードが終わるまで報酬を足し、そろった lane だけ、フラグを真にする。真の行の state・行動・報酬・next_state は、その Agent から見た 1 つの遷移になる。
3. 行動の情報は、行ごとに、その遷移の行動を選んだときのものを集めて、基底の `BatchActionInfo` に入れる。初期優先度のモードが actor_approx の子には、ヒントも、行ごとに集めて入れる。
4. 真の行の episode_start・done・truncated は、その Agent から見た値にする。lane ごとに、最初の真の行で episode_start を真にし、以降は、前の真の行の done か truncated と一致させる。
5. 強制行動は、その行で手を決める Agent へ振り分ける。偽の行を指す強制行動を渡すと、子が止まる。
6. 子に渡す step の数（`StepCounts`）は、束ねる側が決める。子の warm-up とスケジュールは、渡された exp_step で進む。
7. 子は、Runner の lane の数で組む。行の数は、どの呼び出しでも、lane の数のままにする。
8. マスクを出す Env では、打ち切りで終わる真の行の next_state に、その Agent に合法な行動が 1 つ以上あるマスクを入れる。交代で打つゲームでは、子が打った直後に打ち切られると、Env の観測のマスクは相手の番のもので、子から見て全部偽になりうる。そのまま渡すと、子の入口の検査（D13）で止まる。どう満たすかは、束ねる側が決める。
9. 子に渡した経験の Tensor（`active` を含む）は、渡したあとに書き換えない。先読みは、経験を浅く写して、あとで積む（P15）。

### 6.10 今ある ADR との関係（D38）

| ADR | その判断 | 本書の決定との関係 |
|---|---|---|
| [ADR 0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md) | 行動選択に添える入力が増えるときは、`MakeActionOptions` の欄として足す（P17） | 別の扱いにする。フラグは `MakeActionOptions` ではなく `BatchState` に置く（D6）。フラグは、step を進める側が、その回の行動選択に添える要求ではなく、行の性質で、Learner と Replay にも要る（P3・P4）。`MakeActionOptions` は Learner に渡らない。ADR 0072 の先頭に、注記を足した |
| [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) | Actor の出力を、そのまま実行する（P18） | 偽の行では成り立たない（その行の出力は捨てる。D11）。真の行では成り立つ。行動から作る値のうち、ヒントは、偽の行を `Push` が飛ばすので使われない。skip と、直前の行動の系列は、制限で止める（R1・R2）。ADR 0083 の先頭に、注記を足した |
| [ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md) | 合法な行動が無い行は、行動選択と、打ち切りの観測の受け取りで止める。マスクを外す形は退けた（P19） | 真の行では、そのまま守る。偽の行では、検査から外してマスクを全部真に差し替える（D11）。退けた理由（合法でない行動を黙って選んで実行する）は、偽の行の行動を実行しないので、当たらない。前提の変化（別の題材での採用）に当たる。ADR 0108 の先頭に、注記を足した。打ち切りの観測の検査は、真の行にそのまま当てるので、束ねる構成で、打ち切りのときに相手の番だと、止まりうる（§6.9 の 8） |
| [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md) | `Push` は、lane ごとの継ぎ目を確かめる（P14） | 守る。偽の行を飛ばしたうえで、真の行の並びに、そのまま当てる（D12） |

### 6.11 増える処理の見積もり

フラグが未定義のとき、`MakeAction`・`UpdateFromBatch`・`Push`・`Scale` の 1 回の呼び出しごとに増えるのは、欄が定義されているか（引数が渡されたか）を見ることだけで、Tensor の演算も、device との同期も増えない。フラグが定義されているときは、lane の数だけの bool を CPU で読む処理と、真の行を抜き出して戻す処理が、呼び出しごとに増える。forward と `Push` の書き込みに比べて小さい。速さの受入は置かない（D31）。

## 7. 実装契約

### 7.1 変えるもの

§6 のとおり。触るのは、基盤の rl（`BatchState`・`SingleState`）、報酬スケーラ（口と 3 つの実装）、Replay（`DefaultReplayBuffer` の `Push`、上位エピソード記憶の取り込みの `Push`）、DQN 系（Actor、Actor を組む関数、合法手の検査、Learner の更新の回数、DefaultDQN と Rainbow の `UpdateFromBatch`、DefaultDQN の前処理と内的報酬、step の診断）、PPO・MuZero・ImageCls の Actor と Learner の入口、それぞれのテスト、設計文書 6 本である。

### 7.2 変えないもの（本当の制約か）

- フラグを立てない構成の振る舞い（行動、乱数を引く順、Replay の中身、統計、更新の回数、メトリクス、ログの文）。本当の制約である。今あるすべての Run が、この構成で動く（P26）。受入 A10 で確かめる。
- Env と Runner。本当の制約ではない。フラグを立てるのは束ねる Agent だけ（D8）で、直す行が無い。
- `MakeActionOptions` と、Actor・Learner の口の形（引数と戻り値）。本当の制約ではない。フラグを `BatchState` に置く（D6）ので、口の形を変える必要が無い。
- 内的報酬の推定器と、観測の加工の口。本当の制約ではない。真の行だけを抜き出して渡せる（D24）ので、変える必要が無い。
- 行動の info の `decision` の意味。本当の制約ではない。skip の区間の境を表す別の値で（P6）、フラグを載せない（§10 の 1）。
- 設定キーと、出荷の設定（`apps/runner/config`）。本当の制約ではない。本書は、設定キーを足さず、変えない（D33）。フラグを立てる構成が出荷の設定に無いので、直す行が無い。
- 渡された step の数で進むもの（warm-up、スケジュール）。本当の制約ではない。渡す値を決めるのは束ねる側で、範囲の外である（§6.9 の 6）。

### 7.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| BatchState | 変更 | 行ごとのフラグ `active` を持ち、写す。欄を読む関数と、偽の行を受け付けない側の検査を持つ | 強化学習 共通基盤（rl） |
| SingleState | 変更 | 1 行ぶんのフラグを持つ | 強化学習 共通基盤（rl） |
| RewardScaler と、その 3 つの実装（ConstantRewardScaler・RunningStdRewardScaler・ReturnStdRewardScaler） | 変更 | `Scale` が、有効な行を受け取り、統計・lane ごとの状態・診断を、真の行だけで進める | 強化学習 共通基盤（scaler・scaler_impl） |
| DefaultReplayBuffer | 変更 | `Push` で、偽の行を飛ばす | 強化学習 共通基盤（replay_buffer_impl） |
| EpisodeCapturingReplayBuffer | 変更 | `Push` で、真の行だけを数える | 強化学習 共通基盤（replay_buffer_impl） |
| dqn の Actor | 変更 | 偽の行を受け付ける側では、偽の行の検査を飛ばし、マスクを差し替え、制限 R1〜R3 と偽の行を指す強制行動で止める。受け付けない側では、入口で止める | Agent 共通基盤（dqn_actor） |
| DqnComponentAssembler | 変更 | Actor を組む関数が、偽の行を受け付けるかを受け取る | Agent 共通基盤（dqn_assembler） |
| DQN 系の step の診断の部品（dqn_assembler の中の、名前を外に出さないクラス） | 変更 | `Observe` の入口で、偽の行があれば止める | Agent 共通基盤（dqn_assembler） |
| dqn の Learner | 変更 | 呼び出しごとに足す量を、真の行の数の比で決める | Agent 共通基盤（dqn_learner） |
| DefaultDQNAgent | 変更 | 入口の検査を真の行だけに当て、前処理を真の行だけで進める。Actor を、偽の行を受け付ける側で組む | DQN 系（default_dqn_agent） |
| IntrinsicRewardCoordinator と IntrinsicLearnRolloutBatcher、IntrinsicStepDiagnosticsProvider（default_dqn_agent の中のクラス） | 変更 | 採点・学習・診断を、真の行だけで進める。ためる方式は、件数で 1 回分を区切る。step の診断は、入口で、偽の行があれば止める | DQN 系（default_dqn_agent） |
| RainbowAgent | 変更 | `UpdateFromBatch` の入口で、偽の行があれば止める。Actor を、偽の行を受け付けない側で組む | DQN 系（rainbow_agent） |
| ppo の Actor・Learner、MuZeroActor・MuZeroLearner、ImageClsActor・ImageClsLearner | 変更 | 入口で、偽の行があれば止める | PPO 系（ppo_actor・ppo_learner）、MuZero 系（muzero_based_agent）、DQN 系（image_cls_agent） |

新しい機能グループは立てない。合法手の検査の関数（dqn_math の `ValidateLegalRows`）は、真の行だけに当てる形に直す。

### 7.4 移行対象

経路の検索は、Git が追跡する `src`・`apps`・`docs/design` に、出力を切らずにかけた（2026-12-13）。

- `BatchState` を写す・書き出す所: [rl.hpp](../../src/core/base/include/anet/rl.hpp) の `Clone`・`To`・`GetSingle` と、[rl.cpp](../../src/core/base/src/rl.cpp) の `ToString`（P2）。直す。
- `BatchState` を作る所: 名指すファイルは 46 個（P26）。4 つの値での構築は、そのまま通るので、直さない。
- Actor・Learner の入口（検索「入口」で 11 行）: PPO 2・MuZero 2・ImageCls 2 の 6 行に、共通の検査を足す（D2）。DQN の Actor 1 行、DefaultDQNAgent 1 行、RainbowAgent 1 行を、§6.3・§6.4・§6.6 のとおり直す。DQN の Learner の 2 行は、足す量を直す（D34）。
- step の診断の `Observe`（検索「step の診断」で、本体の実装が 2 行）: どちらも、入口に共通の検査を足す（D16）。
- `Push` の実装（検索「Push」で 9 行）: `DefaultReplayBuffer::Push` と、上位エピソード記憶の取り込みの `Push` を直す。先読みの `Push` と、内側へ渡すだけの `Push` は、直さない（D12）。MuZero の自前の Replay の `Push` は、MuZero の Learner の入口で止まるので、直さない。
- 合法手の検査（検索「ValidateLegalRows」で、本体の呼び出しが 3 行）: 関数を直し、Actor と DefaultDQNAgent の呼び出しは、フラグを渡す形に合わせる。RainbowAgent の呼び出しは、入口の共通の検査のあとなので、今のままでよい。
- 報酬スケーラの `Scale`（検索「Scale」で 7 行。口の宣言 1 行、実装の宣言 2 行と定義 2 行、呼び出し 2 行）: 口と 3 つの実装を直し（ReturnStdRewardScaler は、RunningStdRewardScaler の実装を継ぐ）、DefaultDQN の 2 つの呼び出しが、有効な行を渡す。
- Actor を組む関数（検索「CreateActor」）: 引数を足し、DefaultDQNAgent と RainbowAgent の呼び出しを直す。
- 振る舞いが変わる今のテストと設定: 無い。今のテストと設定は、フラグを立てない。報酬スケーラのテスト用の実装は無い（`git grep -n -E "public (anet::rl::)?RewardScaler" -- src` で、本体の 2 行だけ）。
- 設計文書: [010](../design/010_framework_overview.jp.md) の State の説明（49 行）、[110](../design/110_agents_and_learning.jp.md) の §2.1（Actor・Learner の契約と、基盤の外で書く Agent が守ること）、[150](../design/150_replay_buffer.jp.md) の §2.1・§2.2（経験と `Push`）、[200](../design/200_dqn_agents.jp.md)（DefaultDQN の対応と制限、Rainbow、更新の回数、報酬スケーラ）、[212](../design/212_rnd_lifelong_novelty.jp.md)（内的報酬の採点と学習の数え方）、[216](../design/216_top_episode_memory.jp.md)（取り込みの数え方）。拡張点の表（010 の §4.3）は、Actor・Learner の口の形が変わらないので、行を足さない。
- 用語集: 「有効な行」を、グリルの中で足した（[CONTEXT.md](../../CONTEXT.md) の「実行系統」）。

```text
入口                git grep -n -E "::MakeAction\(|::UpdateFromBatch\(" -- 'src/*.cpp'   のうち、ファイル名に _test.cpp を含まない行
step の診断         git grep -n "AgentStepDiagnosticsResult Observe(" -- 'src/*.cpp'   のうち、ファイル名に _test を含まない行
Push                git grep -n "Push(const BatchExperience\|Push(const anet::rl::BatchExperience" -- 'src/*.cpp' 'src/*.hpp'   のうち、ファイル名に _test. を含まない行
ValidateLegalRows   git grep -n "ValidateLegalRows" -- 'src/algo/dqn/src/*.cpp' 'src/algo/dqn/src/*.hpp'   のうち、ファイル名に _test を含まない行
Scale               git grep -n -E "Scale\(const torch::Tensor& reward\)|reward_scaler_->Scale\(" -- 'src/*.cpp' 'src/*.hpp'   のうち、ファイル名に _test を含まない行
CreateActor         git grep -n "DqnComponentAssembler::CreateActor(" -- 'src/*.cpp'   のうち、ファイル名に _test を含まない行
```

### 7.5 ほかの RFD との順序

同じ箇所を触る、まだ片付いていない RFD（その RFD を指す課題に、解決でないものがある RFD。`docs/memo` を `BatchState`・`MakeAction(`・`UpdateFromBatch`・`ValidateLegalRows`・`dqn_actor`・`replay_buffer_impl` で引いた）:

- [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（DQN の Actor・Learner・Replay の、挙動を変えない整理。残りの課題がある）。どちらが先でもよい。あとに入れる側は、先に入った側のコードに対して書く。
- [RFD0134](0134_network_lock_audit_10rfd.md)（Network の排他の監査）。本書は、排他の形を変えない。どちらが先でもよい。
- [RFD0171](0171_replay_eviction_sample_count_10rfd.md)（暫定）。未決に、Env の step の値を `Push` まで運ぶ経路を `BatchState` に足すかどうか、がある。本書が先に入ったら、同書のグリルで、`BatchState` に欄を足す先例として本書を引く。
- [RFD0145](0145_staged_batch_replay_schedule_10rfd.md)（暫定）、[RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md)（PPO 系。残りの課題がある）。触る行が重ならない（本書は、PPO の Actor と Learner の入口に 1 行ずつ足すだけ）。どちらが先でもよい。

## 8. 受入

テストの共通の形。診断の値の比較は、両方が NaN なら、一致とする。lane は 3 つ、合法手のマスクを出すテスト用の Env（テスト用の口の `MaskedBatchEnv`）の spec を使う。「偽の行を空にする」は、その行の観測を 0、マスクを全部偽、報酬を 0、done・truncated・episode_start を偽にすることである。「制限の外の DefaultDQN」は、観測の加工が過去の行を読まず、skip なし・NoisyNet なしの構成である。

| 番号 | 確かめること | 確かめ方 | 決定 |
|---|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-core-base-test`・`anet-algo-dqn-test`・`anet-algo-ppo-test`・`anet-algo-muzero-test`・`anet-algo-imagecls-test` の既定スイートが通る。今あるテストの期待値を変えない | — |
| A2 | フラグと写し | 足したテスト（`[rfd0225][active_rows][batch_state]`）が通る。(a) 4 つの値で作った `BatchState` は、`active` が未定義で、`ReadActiveRows` が空の値を返す。(b) `active` が [真, 偽, 真] の `BatchState` を `Clone` し、元の `active` を書き換えても、写しは [真, 偽, 真] のままである。`To` で CPU へ移した結果も、同じ値を持つ。(c) `ToString` の結果が、`active` が定義されていれば `active=` を含み、未定義なら含まず、未定義のときの文字列が、変更の前と同じである（4 つの項目だけ）。(d) `GetSingle(1)` の `active` が偽、`GetSingle(0)` が真で、未定義の `BatchState` では、どの行も真である | D1・D8・D9 |
| A3 | フラグの検査 | 同じテストで、行の数 3 の `BatchState` について、`ReadActiveRows` が、(a) bool の [真, 偽, 真] なら、その値を返す。(b) int64 の長さ 3、(c) bool の形 [3, 1]、(d) bool の長さ 4、(e) bool の長さ 0 のそれぞれで、例外で止まり、文に `BatchState::active` と、期待する形 `[3]` を含む。(f) bool の [偽, 偽, 偽] は、止まらずに、その値を返す | D14・D19・D20 |
| A4 | 偽の行を受け付けない側 | §6.3 の表の 10 の呼ぶ所のそれぞれに、lane 1 だけ `active` が偽の state（Learner と step の診断では、経験の state）を渡すと、例外で止まり、文に `lane=1` と、呼び手の名前を含む。同じ入力で、`active` が全部真か未定義なら、この検査では止まらない。Rainbow の Actor は、Rainbow の Agent が作った Actor で確かめる。止まった Rainbow の Actor に、`active` が未定義の入力を渡すと、止まった呼び出しが無かったときと同じ行動を返す | D2・D3・D16・D22 |
| A5 | DQN の Actor | 足したテスト（`[rfd0225][active_rows][actor]`）が通る。制限の外の DefaultDQN の Actor を、ε 0 で、同じ seed で 2 つ作る。(a) lane 1 を偽にして空にした state で、止まらない。返る行動の行の数は 3 である。(b) (a) の lane 0・2 の行動が、もう 1 つの Actor に、lane 1 だけを合法な行動のある観測に替えて、`active` を未定義にして渡したときの、lane 0・2 の行動と一致する。(c) `active` が未定義で、lane 1 のマスクが全部偽なら、今までどおり `No legal action in action_mask.` と `lane=1` を含む文で止まる。(d) `active` が全部真で、lane 1 のマスクが全部偽でも、(c) と同じ文で止まる。(e) (a) で返る付帯の情報の `action_mask` の lane 1 の行が、全部真である。(f) ε を 1（全部ランダム）にした同じ作りの 2 つの Actor でも、(b) が成り立つ | D11 |
| A6 | Replay の Push | 足したテスト（`[rfd0225][active_rows][replay]`）が通る。n-step 1 の `DefaultReplayBuffer` に、観測と報酬で lane と step を見分けられる経験を、4 step 積む。step 2 だけ、lane 1 の `active` を偽にし、その行の観測を 0、報酬を 99 にする。(a) 止まらない。(b) 抽出できる遷移を、件数ぶんの重複なしの一様抽出で全部取り出すと、観測が 0 の行と、報酬が 99 の行が、state にも next_state にも無い。lane 1 の、step 1 の観測を state に持つ遷移の next_state は、step 3 の観測である。(c) step 2 の lane 1 の `episode_start` を真（食い違う値）にしても、止まらない。step 3 の lane 1（真の行）の `episode_start` を真にすると、今までどおり `episode_start mismatch` と `lane=1` を含む文で止まる。(d) step 2 の lane 1 の next_state の truncated を真にしても、止まらず、(b) の結果が変わらない。(e) 4 step とも `active` を全部真にして積んだ結果と、未定義で積んだ結果で、(b) の取り出し方の遷移（観測・行動・報酬・終わり方）が全部一致する。(f) n-step 3 の `DefaultReplayBuffer` に、6 step を積み、step 2 だけ lane 1 を偽（報酬 99）にすると、lane 1 の、step 1 の観測を state に持つ遷移の報酬が、step 1・3・4 の報酬の割引和で、99 を含まず、next_state が step 5 の観測である | D12 |
| A7 | DefaultDQN の経験と、偽の行の中身 | 足したテスト（`[rfd0225][active_rows][learner]`）が通る。制限の外の DefaultDQN を、次の 2 構成それぞれで同じ seed で 2 つ作る。ともに内的報酬を有効にし（その回の lane から抽選する方式で、`DefaultDQNAgent.intrinsic.learn.intake.batch_size` が 2、`intrinsic.learn.intake.ratio` が 1。真の行が 2 つの呼び出しごとに、1 回学習する）、観測の正規化を running にする。動的スケールの構成は reward_std で上位エピソード記憶を切る。上位エピソード記憶の構成は外的報酬を固定スケール（自動の後段スケールも無効）にして価値を分解する。各組の両方に、同じ真の行を持つ経験を、基底の `BatchActionInfo` で組んで、8 step 渡す。1 step 目から順に lane 0・1・2 を繰り返し 1 つずつ偽にする。真の行の報酬は正とし、4 step 目と 7 step 目に真の行（lane 1 と 2）で done を真にする。上位エピソード記憶の構成では両方の Agent で 1 件以上の保存を確認する。片方は偽の行を空にし、もう片方は、偽の行の観測を 1000、報酬を 99、next_state を「truncated が真・マスクが全部偽」にし、そのうち 1 つの step では、next_state の done を真にする。(a) どちらも止まらない。(b) 2 つの Agent で、次が全部一致する。動的スケールの構成での `reward_scaler.count`・`reward_scaler.mean`・`reward_scaler.std`、内的報酬の診断の値の全部、観測の正規化の統計（`obs_norm.count`・`obs_norm.mean_mean`・`obs_norm.std_mean`・`obs_norm.clip_ratio`）、上位エピソード記憶の構成での統計（`TopEpisodeMemory` の保存件数・遷移数（各 1 件以上）・報酬の最小と最大・長さの最小と平均と最大）、返った更新の結果の件数の合計、通常の Replay について Agent の `GetTensorVector` で取得できる全遷移の各列（現在と次の観測、行動、割引報酬和、終端、n-step の長さ）。各列が空でないことを確かめ、同じ位置の値を比較する。動的スケールの構成で `reward_scaler.count` は、真の行の累計（8 step × 2 行で 16）に等しい。(c) 取り出した遷移に、観測が 0 か 1000 の行と、報酬が 99 の行が、state にも next_state にも無い。(d) 空にした側と同じ経験の、1 つの step だけ、偽にした行の next_state の truncated を真にして、`active` を未定義で渡すと、今までどおり `No legal action in action_mask.` を含む文で止まる。(e) 動的スケールの構成で内的報酬を切った状態で、偽にする lane をいつも lane 1 にした 3 lane の Agent と、lane 2 つで組んで、同じ真の行だけを渡した Agent とで、`reward_scaler.count`・`reward_scaler.mean`・`reward_scaler.std` と、観測の正規化の統計（(b) と同じ 4 つ）が一致する（偽の行を 0 で埋めて数える実装は、一致しない） | D4・D5・D13・D17・D24・D27 |
| A8 | 制限 | 足したテスト（`[rfd0225][active_rows][restriction]`）が通る。§6.8 の R1〜R3 のそれぞれの構成の DefaultDQN の Actor を 1 つずつ作り、lane 1 の `active` が偽の state を渡すと、例外で止まり、文に `lane=1` と、表の「文に入れるもの」を含む（R2・R3 は、完全キーと値。R1 は、さかのぼる行の数 `1` と、`actor_key` の値）。R1 は、FrameStack 2 枚の構成で確かめる。FrameStack 1 枚の構成では、同じ入力で止まらない。同じ 3 つの構成で、`active` が未定義か全部真の入力は、止まらない。R1 で止まったあと、同じ Actor に `active` が未定義の入力を渡すと、止まった呼び出しが無かったときと同じ行動を返す（止まる前に、履歴を変えていない） | D15・D20・D21 |
| A9 | 止めなくなった構成 | 報酬スケーラの動的スケール、内的報酬（A7 と同じ方式と件数）、観測の正規化の running、上位エピソード記憶のそれぞれを 1 つだけ有効にした、制限の外の DefaultDQN の `UpdateFromBatch` に、lane 1 の `active` が偽の経験を渡しても、止まらない | D4 |
| A10 | 等価性 | フラグを立てない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 809〜816 行）に、そのまま従う。環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）、起動時の `backend.$=backend.@deterministic` と実効値の確かめ、learn の step 1,000 までの長さと、件数の条件を満たさないときに step 10,000 まで伸ばして取り直す規則、`src/core/base/testdata/rfd0097/compare_metrics.py` の `exact_match`、付けないオプション（`--allow-lives-values`・`--allow-migrated-edges`）を含む。除くのは `90_perf/`・`91_resource/`・`92_resource/` で始まる tag だけで、どれも実時間と資源の計測で Run ごとに変わる。seed は各環境の出荷の設定の値で、各環境 1 本ずつ比べる。変更の前の exe は、本書の実装を始める時点のコミットから作る | D8・D31 |
| A11 | 設計文書 | `git grep -n -F "BatchState::active" -- docs/design/010_framework_overview.jp.md docs/design/110_agents_and_learning.jp.md docs/design/150_replay_buffer.jp.md docs/design/200_dqn_agents.jp.md docs/design/212_rnd_lifelong_novelty.jp.md docs/design/216_top_episode_memory.jp.md` が、6 つのファイルのそれぞれで 1 行以上当たる（今は、どのファイルも 0 行）。110 に、基盤の外で書く Actor・Learner が、偽の行を扱うか `RequireAllRowsActive` を呼ぶことが書かれている。200 に、§6.8 の 3 つの制限と、Rainbow が偽の行で止まることと、更新の回数の数え方（D34）が書かれている | D32 |
| A12 | 検索 | `git grep -n -F "RequireAllRowsActive(" -- src/algo/ppo/src src/algo/muzero/src src/algo/imagecls/src` のうち、ファイル名に `_test` を含まない行が 6 行（今は 0 行）。同じ検索を `src/algo/dqn/src/rainbow_agent.cpp` にかけて 1 行以上（今は 0 行） | D2・D3 |
| A13 | 強制行動 | A5 の (a) の入力に、lane 1（偽の行）を指す強制行動（範囲内の行動）を添えると、例外で止まり、文に `lane=1` を含む。止まったあと、同じ Actor に、強制行動なしの (a) の入力を渡すと、止まった呼び出しが無かったときと同じ行動を返す。(a) の入力に、lane 0 を指す、マスクで合法な強制行動を添えると、止まらず、lane 0 の行動がその行動になる。lane 0 を指す、マスクで合法でない強制行動を添えると、今までどおり、`is not legal in action_mask` を含む文で止まる | D18 |
| A14 | 真の行が無い呼び出し | A7 の 2 構成それぞれで、内的報酬だけを、ためてから抽選する方式（`DefaultDQNAgent.intrinsic.learn.rollout.length` が 2、`batch_size` が 3、`ratio` が 1、`epochs` が 1、`use_spread` が false。1 回分は観測 6 件で、学習は 2 step）にした DefaultDQN を、同じ seed で 2 つ作る。片方には、経験 c1・c2・c3 を順に渡し、c2 は、3 つの lane とも `active` が偽で、偽の行の観測を 1000、報酬を 99 にする。もう片方には、c1・c3 だけを、同じ step の数を添えて渡す。c1 と c3 は、3 つの lane とも真で、報酬は正とし、c1 で開始し c3 で全 lane の done を真にする。(a) どちらも止まらない。どちらも、c3 のあとに、内的報酬の学習の回数の診断が 2 である。(b) A7(b) の項目が、2 つの Agent で全部一致する。(c) 上位エピソード記憶は (b) の Agent 同士の統計比較に加え、独立した Replay 単体試験（`[rfd0225][active_rows][top_episode]`）で遷移を比較する。単一報酬、上位 6 件、n-step 1 で、3 lane とも正の報酬で開始し、次の有効な遷移で全 lane を終了する。間に全行無効（観測 1000、報酬 99、done と truncated は真）の呼び出しを 1 回挟む場合と挟まない場合で、上位記憶に保存した全 6 遷移を同じ seed で重複なしに一様抽出し、現在と次の観測、行動、割引報酬和、終端、打ち切りが一致する。Agent 内の上位記憶の個々の遷移は直接比較しない | D5・D25・D26・D28・D34 |
| A15 | 報酬スケーラ | 足したテスト（`[rfd0225][active_rows][reward_scaler]`）が通る。reward_std と return_std のそれぞれで、lane 2 つのスケーラに、報酬 [a0, a1]、[b0, 99]（有効な行は [真, 偽]）、[c0, c1] を、順に `Scale` する。(a) reward_std は、`reward_scaler.count` が 5 で、`reward_scaler.mean`・`reward_scaler.std` が、a0・a1・b0・c0・c1 の 5 つから求めた値と一致する。return_std は、`reward_scaler.count` が 5 で、統計が、次の 5 つの割引和から求めた値と一致する: a0、a1、γ·a0＋b0、γ·(γ·a0＋b0)＋c0、γ·a1＋c1（lane 1 の割引和は、偽の行の呼び出しで減衰しない）。(b) 3 回とも、有効な行に [真, 真] を渡した結果（統計と、返った値）が、渡さない結果と一致する。(c) 定数のスケールで、偽の行に clip の範囲を超える報酬を入れても、`reward_scaler.clip_ratio` が、真の行だけで取った値になる。(d) 2 行の報酬に、長さ 1 の有効な行（[真]）を渡すと、例外で止まる | D23・D27 |
| A16 | 内的報酬の学習の数え方 | 足したテスト（`[rfd0225][active_rows][intrinsic]`）が通る。(a) ためてから抽選する方式（lane 2、`rollout.length` が 2、`batch_size` が 2、`ratio` が 1、`epochs` が 1。1 回分は観測 4 件で、学習は 2 step）に、1 回の呼び出しごとに真の行が 1 つだけの経験を渡すと、内的報酬の学習の回数の診断が、3 回目の呼び出しまで 0 のままで、4 回目の呼び出しで 2 になる。lane 2 つとも真の経験を 2 回渡したときも、2 である。真の行の数が 1・2・2・2・2 の順の経験を渡すと、診断は、3 回目のあとに 2（境目を越える呼び出し）、4 回目のあとも 2、5 回目のあとに 4 である。(b) その回の lane から抽選する方式で、lane 2、1 回の学習の件数 1、比 1 の構成に、真の行が 1 つだけの経験を 1 回渡すと、学習の回数の診断が 1 増える（2 ではない）。同じ方式で、lane 2、1 回の学習の件数 2、比 1 の構成に、真の行が 1 つだけの経験を 3 回渡し、続けて、lane 2 つとも真の経験を 1 回渡す。どの呼び出しも止まらない。たまる量は、0.5、1.0、1.5 と進み、3 回目までは、学習の回数の診断が増えない。WARN のログは、2 回目の呼び出し（たまる量が 1 に達したのに、真の行が件数に満たない）で 1 度だけ出て、文に、件数の設定の完全キーを含む。1 回目と 3 回目では出ない。4 回目で、学習の回数の診断が 1 増える。(c) (a) の構成で、学習を呼び出しに配る設定（`DefaultDQNAgent.intrinsic.learn.rollout.use_spread` が true）にして、真の行が 1 つだけの経験を 8 回渡すと、学習の回数の診断が、5 回目のあとまで 0、6 回目のあとに 1、7 回目のあとも 1、8 回目のあとに 2 である。lane 2 つとも真の経験を 4 回渡すと、3 回目のあとに 1、4 回目のあとに 2 である | D25・D35・D36 |
| A17 | Learner の更新の回数 | 足したテスト（`[rfd0225][active_rows][update_count]`）が通る。lane 2 で、1 回の呼び出しに足す量がちょうど 1 になる replay_ratio の、warm-up なしの DefaultDQN で、Replay に batch の大きさ以上の遷移を積んだあと、lane 0 だけが真の経験を 4 回渡すと、返る更新の結果の件数の合計が 2 である。同じ作りの Agent に、`active` が未定義の経験を 4 回渡しても、全部真の経験を 4 回渡しても、4 である | D8・D34 |

## 9. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261213-edb222](../management/issues/issue-20261213-edb222.md) | BatchState に「手を決める行か」のフラグが無く、席ごとに別の Agent を束ねる構成を、rl.hpp の口のまま組めない | 318_rl_core | rl.hpp 486〜536・678〜690・811・828 行、rl.cpp 521〜531 行、trainer.cpp 609〜648 行 | D1・D2・D6〜D10・D14・D19・D20・D29〜D33・D37・D38 | A1〜A4・A10〜A12 |
| [issue-20261213-0ae4e3](../management/issues/issue-20261213-0ae4e3.md) | DefaultDQN が、手を決めない行の混ざった観測と経験を扱えず、席ごとに別の Agent を束ねる構成の子にできない | 324_dqn、321_agent_core、318_rl_core | dqn_actor.cpp 1606〜1612・1694〜1744 行、dqn_math.cpp 57〜78 行、default_dqn_agent.cpp 254〜330・1096〜1126 行、dqn_learner.cpp 234〜240・1917〜1925 行、rainbow_agent.cpp 124・145 行、replay_buffer_impl.cpp 1496〜1511・1554〜1631・3096〜3145 行、scaler_impl.cpp 825・927〜932 行 | D3〜D5・D11〜D13・D15〜D18・D21〜D28・D34〜D36 | A1・A4〜A9・A13〜A17 |

## 10. グリルの材料

決定として扱わない。決定は §4 にある。

### 1. 開発者の発言（2026-12-13）

課題の起票の指示に添えた、対応方針の大枠の要旨（1〜8）と、グリルの中の発言（9）である。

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
9. グリルで、統計を持つ前処理と上位エピソード記憶を「4 つとも止める」とする AI の推奨に対して、「4 つとも対応させる」を選んだときの発言。最小限といっても、アルゴリズム的に守りたいラインがある。Rainbow については、理由を添えずに「止める側に置く」を選んだ。

### 2. AI の案と、退けた形

- **止め方（D2）**: 退けた形は、Agent が「偽の行を受け取れる」と答える口を持ち、束ねる側が組むときに確かめる形と、基底の口（`Actor::MakeAction`・`Learner::UpdateFromBatch`）が検査してから実装を呼ぶ形である。前者は、確かめる側が範囲の外にある。後者は、呼び忘れが起きないが、Actor・Learner を継ぐ 12 クラスと、テスト用の口の全部で、上書きする関数の名前が変わる。
- **Rainbow（D3）**: AI の推奨は、共有の直しの帰結として、受け取れる側に入れる形だった。
- **統計を持つ前処理と上位エピソード記憶（D4）**: AI の推奨は、4 つとも制限に入れて止める形だった。ほかの形は、そのまま全部の行に掛ける形（統計が、空にした行の値で薄まる）と、上位エピソード記憶だけを対応させる形である。
- **数え方（D5）**: 退けた形は、統計と集計の値からだけ外し、件数と時刻で進むもの（更新の回数、ためる方式の区切り、return_std の割引和の減衰）は、全部の行で進める形である。
- **マスクの差し替え（D11）**: 束ねる側が、偽の行のマスクを全部真にして渡す形もありうる。起点の方針は、全部偽で渡す形を選んでいる。全部真で渡すと、子の結果が、偽の行の中身に頼る。対応していない Agent を止める役は、D2 の検査が持つ。全部偽のまま、検査だけを外す形は、合法な行動が無い行を方策に通すことになる（D11 の理由）。
- **名前（D1）**: 候補は、`active`（有効な行）、`acting`（行動する行）、`valid`、`assigned`（担当の行）だった。行ごとの真偽の印に付けた名前の、公開の実装の事例は、確かめていない。

### 3. 公開ヘッダの草案（グリルで示したもの）

rl.hpp:

```cpp
namespace anet::rl {

    struct SingleState {
        TensorDict obs;
        bool done;
        bool truncated;
        bool episode_start;
        bool active = true;   ///< 受け取った Agent が扱う行か。BatchState::active が未定義なら true。
    };

    struct BatchState {
        TensorDict obs;
        torch::Tensor done;            ///< (N) kBool
        torch::Tensor truncated;       ///< (N) kBool
        torch::Tensor episode_start;   ///< (N) kBool

        /// (N) kBool。受け取った Agent が扱う行の印。未定義なら、全部の行が有効。
        /// MakeAction の state では、真の行の行動を、受け取った Agent が決める。
        /// 経験の state では、真の行が、その Agent から見た 1 つの遷移としてそろっている。
        /// 経験の next_state では読まない。Env と Runner は立てない。
        torch::Tensor active;

        /// 今のまま。active は未定義で作る。
        BatchState(const TensorDict& o, torch::Tensor d, torch::Tensor t, torch::Tensor e);

        /// active を CPU の (N) kBool で返す。未定義なら nullopt（全部の行が有効）。
        /// bool の 1 次元で、行の数が done と同じでなければ ANET_SYSTEM_ERROR。
        std::optional<torch::Tensor> ReadActiveRows() const;

        /// 偽の行が 1 つでもあれば、caller と最初の偽の lane を入れた文で ANET_SYSTEM_ERROR。
        /// 未定義か全部真なら、何もしない。
        void RequireAllRowsActive(std::string_view caller) const;

        BatchState Clone() const;                        // active も写す
        SingleState GetSingle(int64_t index) const;      // active も写す
        BatchState To(torch::Device device, bool non_blocking = false) const;   // active も移す
        std::string ToString() const;                    // active が定義されているときだけ項目を足す
    };
}
```

scaler.hpp:

```cpp
class RewardScaler : virtual public Module, public anet::Serializable {
public:
    /// 報酬 [N] を受け取り、統計を更新し、スケールした [N] を返す。
    /// active は [N] kBool。真の行だけで、統計と lane ごとの状態を進める。空なら全部の行。
    /// 偽の行の戻り値は、意味を持たない。
    virtual torch::Tensor Scale(const torch::Tensor& reward,
        const std::optional<torch::Tensor>& active = std::nullopt) = 0;
};
```

### 4. 別モデル（Opus）の論点（2026-12-13）

反映したものと、反映しなかったものである。開発者に聞く選択に当たる論点は、無かった。

- 反映した（コードで分かる事実と、決定から導けるもの）: 制限 R1 の条件（さかのぼる行の数が 1 以上）、内的報酬の、学習を呼び出しに配る構成、観測の取り込みの clip 率と外れ値の割合、採点のあとの終端の処理、打ち切りで終わる真の行のマスク（§6.9 の 8）、渡した経験を書き換えない前提（§6.9 の 9）、D5 の範囲、D11 の理由、切り替えの既定（D22）、全部真と未定義の一致（D34）、受入の強化（A6・A7・A15〜A17）、「`decision` が偽の行」の言い換え。
- 理由の確認にとどまるもの: Rainbow は、受け取れる側に置くほうが、作りが小さい（D3 は開発者の選択で、変えない）。D2 は、基盤の外で書く Agent が検査を呼ばなければ止まらない（設計文書 110 に書く）。真の行が足りない回の WARN は、出荷の設定の件数では、当たる場面が広い（D36 に書いた）。
- 確かめられたこと: 真の行だけを抜き出して、推定器と観測の取り込みに通す形（D24）は、今のコードで成り立つ。推定器は、件数を行の数で数え、lane ごとの状態を持たない。取り込みでは、どの部品も、観測をそのまま返す。Replay の追い出しの統計、初期優先度を仕上げる処理、Replay の件数が足りたかの判定は、`Push` が偽の行を飛ばせば、真の行だけになる。

## 11. 用語

- **有効な行**（active row）: `BatchState` の行のうち、受け取った Agent が扱う行。行動選択では、その Agent が行動を決める行、経験では、その Agent から見た 1 つの遷移としてそろった行である。用語集に無い概念で、今ある語では言い換えられない。「判断」は、skip の用語で、スキップを持たない Agent ではすべての step を指す（P6）。「強制行動」は、人の操作で行動を指定する別の概念である。用語集に足した（D1）。
- **偽の行**: 有効な行でない行。本書の中だけの呼び方である。
- **束ねる側**: 複数の Agent を子に持ち、Runner から見て 1 つの Agent として振る舞う Agent。本書の範囲の外にある。
- **制限**: 偽の行を受け取ったら止める、DQN の Actor の構成（§6.8）。

## 12. 関連

- 課題 [issue-20261213-edb222](../management/issues/issue-20261213-edb222.md)・[issue-20261213-0ae4e3](../management/issues/issue-20261213-0ae4e3.md)、[issue-20261111-54c7e1](../management/issues/issue-20261111-54c7e1.md)（呼ばれない関数。`GetSingle` を含む）、範囲の外に置いて記録した [issue-20261213-a79831](../management/issues/issue-20261213-a79831.md)（Actor の指標と step の診断）・[issue-20261213-d3b054](../management/issues/issue-20261213-d3b054.md)（過去の行を読む構成・skip・NoisyNet のエピソード保持）
- 設計 [010](../design/010_framework_overview.jp.md)、[110 Agent と学習](../design/110_agents_and_learning.jp.md) §2.1、[150 ReplayBuffer](../design/150_replay_buffer.jp.md) §2.1・§2.2、[200 DQN 系 Agent](../design/200_dqn_agents.jp.md)、[212 RND](../design/212_rnd_lifelong_novelty.jp.md)、[216 上位エピソード記憶](../design/216_top_episode_memory.jp.md)
- ADR [0109](../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md)（本書の判断）、[0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)・[0072](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md)・[0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)・[0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)・[0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md)
- [RFD0098](0098_temporl_skip_policy_10rfd.md)、[RFD0142](0142_agent_prev_action_obs_10rfd.md)（等価性の比べ方）、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0222](0222_dqn_action_mask_10rfd.md)
- 作業ノート [交代で行動する複数 agent の Env の口の事例](../../reports/notes/turn_based_multi_agent_api.md)
- トピック別まとめ [318 強化学習 共通基盤](../wiki/concepts/framework/318_rl_core.md)、[321 Agent 共通基盤](../wiki/concepts/framework/321_agent_core.md)、[324 DQN 系列](../wiki/concepts/framework/324_dqn.md)
