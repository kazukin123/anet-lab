# Atari のメトリクスに、最後の報酬からの長さと、RAM の滞在・条件・今の値・初めての時点の畳み方を足す RFD

> 2026-12-05 起票（グリルあり）。題材は課題 [issue-20261129-6aec52](../management/issues/issue-20261129-6aec52.md)（Atari のメトリクスに、最後に報酬が出た step、部屋ごとにいた長さ、命を失った部屋など、コードが要る値が無く、長いゲームの止まり方を測れない）。
> 行番号は 2026-12-05 の作業ツリーの位置。実装のときは近傍の名前で探し直す。
> 関連: 設計文書 [220 §4.7・§4.9・§5.1](../design/220_atari_env.jp.md)（ゲーム単位の値、RAM メトリクス、AtariView）・[120 §2.1](../design/120_environments.jp.md)（EnvSpec）・[140](../design/140_observability.jp.md)（記録の例）、[ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md)（番号つきの汎用の鍵とゲーム別の RAM 定義）、[ADR 0060](../adr/0060-transition-results-travel-in-step-result-and-event-decides-provisional-or-final.md)（遷移の値は Step の結果が答える）、[ADR 0043](../adr/0043-episode-steps-shared-scope-is-step-count.md)（長さの共通の鍵 `episode_steps`）、[ADR 0057](../adr/0057-eval-trace-columns-declared-apart-from-metrics-and-read-at-transition-time.md)（Evaluation Trace の列）、[ADR 0009](../adr/0009-imagecls-batch-env-seam.md)（`EnvSpec.info` をよりどころにしない）、[RFD0082](done/0082_atari_ram_progress_metrics_10rfd.md)・[RFD0126](0126_atari_ram_metric_distinct_and_bit_reducers_10rfd.md)（RAM メトリクスと畳み方の追加）、[RFD0108](0108_metrics_tag_numbering_10rfd.md)（tag の番号の振り直し。暫定）、[RFD0218](0218_top_episode_shorter_on_tie_10rfd.md)（同じ Run の止まり方を別の側から扱う）。

## 1. 目的と問題

### 1.1 問題

Montezuma's Revenge の Run では、ゲームが道の途中で止まり、打ち切り（27,000 step）まで続く形が多い。n-step 10 の群の Greedy では、3,500・3,600・5,600 点のゲーム 149 本のうち 144 本が打ち切りで終わった。段 118 の Run は、34M の Evaluation Trace で、部屋 21 の右端と部屋 22 の左端を 1 手ごとに行き来していた（どちらも[題材の課題](../management/issues/issue-20261129-6aec52.md)の事象の節）。上位のゲームのどこで報酬が出たかも、[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の未決（長いエピソードのどこで報酬が出たか）の確かめに要る。こうした止まり方を調べるのに要る値のうち、次のものが今のメトリクスに無い。

- 最後に報酬が出た step と、そこからゲームの終わりまでの長さ。止まってから何 step 居座ったかを、得点と長さの組から推すしかない。
- 部屋ごとにいた長さ。今あるのは部屋に入った回数（`room00_in`〜`room23_in`）で、往復と居座りを分けられない。
- 命を失った部屋、剣で倒した部屋。今あるのはゲーム全体の回数（`lives_lost`・`sword_kill`）である。
- ゲームの終わりにいた部屋と、Evaluation Trace の行ごとの今の部屋。今あるのは到達した最大の部屋番号（`room_max`）である。
- 部屋に入った側、部屋に初めて入った step。

どれも、RAM の番地を知っていても、今の畳み方（8 語）と定義の書式（番地と畳み方の 2 語）では書けない。Montezuma 専用の数え方を C++ に足す形は退けてあり（[ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md)）、設定で書ける語を足す必要がある。

### 1.2 ゴール

1. 題材の課題がすべて片付く。課題に集めた候補 K1〜K8（§2.3）のそれぞれに、行き先が付く。K1〜K6 と K8 は本書で作る。K7 は、数える語を本書で作り、Montezuma の定義は条件つきで先に送る（D8・§11 の U1）。
2. そのゲームで最後に 0 でない報酬が出た step と、そこからの長さを、ゲームごとの記録とログ行で読める。そこからの長さは、グラフと Evaluation Trace でも読める（K1）。
3. 「値が N だった長さ」「別の番地が条件を満たすあいだに起きた出来事の数」「今の値」「値が初めて N になった時点」「値が A から B に変わった回数」を、設定だけで定義できる。Montezuma で、部屋ごとの滞在、命を失った部屋、剣で倒した部屋、ゲームの終わりにいた部屋、部屋に初めて入った step を数える（K2〜K5・K8）。
4. Evaluation Trace に、今の部屋番号を列で出せる（K6）。
5. 部屋に入った側（K7）を数える仕組みを作る。「値が A から B に変わった回数」の語で、入った回数を元の部屋ごとに定義できる。Montezuma の定義（部屋 22 に、部屋 14・21・23 から入った回数など）は、数え落とさないことを確かめてから足すので、本書では入れない（§11 の U1）。

### 1.3 非ゴール

| 入れないもの | 消える案 | 本当の制約か |
|---|---|---|
| 今ある 8 語の意味、値なし（NaN）の規則、集計の単位（実ゲーム 1 回）を変えること | 回数の語を step 単位に数え直す案 | 制約である。過去の Run と比べられなくなる（[ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md) の Consequences）。step を単位に数えるものは、新しい語として足す |
| 学習の信号（報酬、終わり方、観測）を変えること | RAM の値で報酬を足す案 | 制約である。Atari の枠ではゲームの仕様を変えない |
| tag の番号の全体の振り直し | `20_game_len_mean` などの tag の名前を今回変える案 | 制約ではない。別の関心なので [RFD0108](0108_metrics_tag_numbering_10rfd.md) へ送る（D2）。改める tag 13 本と、本書が足す tag 5 本の番号は、RFD0108 の課題 [issue-20261103-0ef7b8](../management/issues/issue-20261103-0ef7b8.md) の対応方針に書いた（2026-12-05） |
| 最後の報酬からの長さが、Replay の lane の窓を超えたゲームの割合 | `since_reward_steps` がしきい値を超えた割合の tag | 制約ではない。Env は窓の大きさ（Replay の容量 ÷ lane の数）を知らず、しきい値を鍵に書く仕組みが要るので、別の関心である（開発者の指示、2026-11-29。[題材の課題](../management/issues/issue-20261129-6aec52.md)の対応方針）。要るときは、記録の `since_reward_steps` から数える |
| 学習側の step ごとの記録 | 学習側の全 step に部屋番号を記録する案 | 制約である。記録の量が step の数に比例する。step ごとの値は Evaluation Trace で見る |
| 面（レベル）をまたぐ数え方 | 部屋番号とレベルの組で数える案 | 制約ではない。Run がまだ 2 面に届いていないので、届いてから別の RFD で扱う |
| Montezuma 以外のゲームへの新しい定義 | ほかのゲームに滞在や条件つきの定義を足す案 | 制約ではない。要るゲームが出たときに、設定の行として足す |
| Montezuma の部屋の移り方の定義（部屋 22 に、どの部屋から入ったか） | `0x83 change_count:14:22` などの 4 本を、本書で Atari.txt に入れる案 | 制約ではない。実験の結果が無いと決められないので、先に送る。部屋が変わるフレームで、部屋の番地が別の部屋の番号を経るなら、定義が数え落とす（P35 の後半）。確かめたら足す（開発者の選択、2026-12-05。足す条件は §11 の U1） |

### 1.4 機構ごとのゴールへの寄与

| 機構 | 寄与するゴール |
|---|---|
| 鍵 `last_reward_steps`・`since_reward_steps` と、その出口（D1・D13・D15） | 2 |
| 畳み方 `stay_steps:N`（D4） | 3（部屋ごとの滞在） |
| 条件 `when`（D3・D7） | 3（命を失った部屋、剣で倒した部屋） |
| 畳み方 `last_seen`（D5） | 3（ゲームの終わりにいた部屋）、4 |
| 畳み方 `first_seen_steps:N` と値なし（D6） | 3（部屋に初めて入った step） |
| 畳み方 `change_count:A:B`（D8） | 5 |
| Montezuma の定義 98 本と記録の列（D10・D14） | 3・4 |
| ログ行とオーバーレイの省き方（D11）、補助データを 1 本にまとめ、ラベルを Env の仕様で宣言する形（D12・D16）、Step のたびの確保を定義の数に比例させない契約（D22） | 3（定義が 135 本になっても、ログと画面を読め、Step の負荷が増えない） |
| Evaluation Trace のダンプが、ラベルを宣言した鍵を要素ごとに開く形（D21） | 3・4（補助データを 1 本にまとめても、ダンプで RAM の値を読める） |
| `game_len` を `game_steps` に改める（D2） | 2（新しい 2 つの鍵と、単位の語をそろえる） |

## 2. 現状

### 2.1 ゲーム単位の値と出口

AtariEnv は、実ゲーム 1 回（hard reset から、実 game over または打ち切りまで。命を失うたびの soft reset をまたぐ）の値を持つ。

- `game_score`: 丸める前の報酬の合計。step の報酬（[AtariEnv.cpp:886](../../src/env/atari/src/AtariEnv.cpp#L886)）、命を失ったあとの NOOP の報酬（[AtariEnv.cpp:907-910](../../src/env/atari/src/AtariEnv.cpp#L907)）、soft reset の FIRE の報酬（[AtariEnv.cpp:839](../../src/env/atari/src/AtariEnv.cpp#L839)）を足す。hard reset のあとの NOOP と FIRE の報酬は足さない（[AtariEnv.cpp:842-846](../../src/env/atari/src/AtariEnv.cpp#L842)）。
- `game_len`: Env が Step を返した回数（[AtariEnv.cpp:887](../../src/env/atari/src/AtariEnv.cpp#L887)）。単位は step である。
- `game_frames`: ALE のフレーム番号。

出口は次のとおりである。

- Step の結果の鍵（[AtariEnv.cpp:954-965](../../src/env/atari/src/AtariEnv.cpp#L954)）。ふつうの step では途中の値、命だけを失った終わり（`episodic_life` の終わりで、ゲームは続く）では値なし（NaN）、実ゲームの終わりでは確定値を返す。ゲームごとの記録（trace）、グラフ（scalar）、Evaluation Trace の列は、どれもこの口から読む（[metrics.cpp:18-24](../../src/core/base/src/metrics.cpp#L18)）。
- 補助データ（AuxData）の `game_score`・`game_len`・`game_frames`・`lives`（[AtariEnv.cpp:797-809](../../src/env/atari/src/AtariEnv.cpp#L797)）。命を失ったあとの NOOP の前に作る（[AtariEnv.cpp:906](../../src/env/atari/src/AtariEnv.cpp#L906)）。AtariView のオーバーレイが読む（[AtariView.cpp:229-246](../../src/env/atari/src/AtariView.cpp#L229)）。
- ゲーム完了のログ行（[AtariEnv.cpp:811-827](../../src/env/atari/src/AtariEnv.cpp#L811)）。`Game over.` または `Game truncated by max_episode_frames.` のあとに、`game_score=`・`game_len=`・`game_frames=`・`episode_count=` と、RAM の値が続く。

### 2.2 RAM メトリクス

定義は `AtariEnv.ram_metric.[game].[label] ?= <0x80..0xFF> <畳み方>` の 2 語で、同じゲームの `.metrics ?= n:label ...` が番号に結ぶ（[220 §4.9](../design/220_atari_env.jp.md)）。畳み方は 8 語（`max_seen`・`min_seen`・`distinct_seen`・`inc_count`・`dec_count`・`reach_count:N`・`bit_rise_count:MASK`・`bit_fall_count:MASK`）で、名前と種別の表は 1 つである（[AtariEnv.cpp:321-330](../../src/env/atari/src/AtariEnv.cpp#L321)）。

- AtariEnv は、現在のゲームの番号つきの定義だけを持つ（[AtariEnv.cpp:538-541](../../src/env/atari/src/AtariEnv.cpp#L538)、[AtariEnv.hpp:173](../../src/env/atari/src/AtariEnv.hpp#L173)）。
- `reset_game()` の直後に始めの値を採り（[AtariEnv.cpp:566-572](../../src/env/atari/src/AtariEnv.cpp#L566)）、`act()` のたびに 1 バイトを読んで前のフレームの値と比べる（[AtariEnv.cpp:272-293](../../src/env/atari/src/AtariEnv.cpp#L272)、[AtariEnv.cpp:574-587](../../src/env/atari/src/AtariEnv.cpp#L574)）。読むフレームは、1 step の frame skip の窓（[AtariEnv.cpp:867-875](../../src/env/atari/src/AtariEnv.cpp#L867)）のほか、命を失ったあとの NOOP、soft reset の FIRE、hard reset のあとの NOOP と FIRE を含む。
- 1 つの定義は、1 つの番地だけを見る。別の番地の値を条件にする書式は無い。
- 値は整数で、値なしの状態を持たない。
- 定義の値の読み取り（[AtariEnv.cpp:345-401](../../src/env/atari/src/AtariEnv.cpp#L345)）は、語が 2 つでなければ ERROR にする。

RAM の値の出口は 3 つである。

- Step の結果の鍵 `ram_metric.[n]`（[AtariEnv.cpp:974-993](../../src/env/atari/src/AtariEnv.cpp#L974)）。どのゲームも使わない番号は未知、現在のゲームに無い番号は NaN を返す。Step のたびに、番号から値への対応を作る（[AtariEnv.cpp:919-922](../../src/env/atari/src/AtariEnv.cpp#L919)）。
- 補助データの `ram_metric.<ラベル>`。番号つきの定義ごとに、整数 1 個の tensor を Step のたびに作る（[AtariEnv.cpp:805-807](../../src/env/atari/src/AtariEnv.cpp#L805)）。読むのは、AtariView のオーバーレイ（[AtariView.cpp:239-245](../../src/env/atari/src/AtariView.cpp#L239)。ラベルの文字順に全部を並べる。[AtariView.cpp:83-88](../../src/env/atari/src/AtariView.cpp#L83)）、Evaluation Trace のダンプ、テストである。ダンプは、補助データの全部の鍵を名前の順に回し、要素が 1 つの tensor は値を、それ以外は形・型・device だけを出す（[gui.cpp:715-733](../../src/core/base/src/gui.cpp#L715)、[gui.cpp:771-773](../../src/core/base/src/gui.cpp#L771)）。今は、RAM の値がラベルごとに `step_result.aux.ram_metric.<ラベル>=値` の形で出る。Atari の外に、ラベルの鍵を名前で読む箇所は無い（`git grep -n "ram_metric" -- src ':!src/env/atari'` は 6 ファイル 23 行で、22 行は番号の鍵 `ram_metric.[n]` か tag の名前、残る 1 行は済んだ RFD の検証の資材の説明である）。補助データを、鍵の名前によらずに回して読む箇所は、ダンプの 2 か所（INFO の 1 行の [gui.cpp:771](../../src/core/base/src/gui.cpp#L771) と、VERBOSE の [gui.cpp:790](../../src/core/base/src/gui.cpp#L790)）と、Step の結果の文字列化（[rl.cpp:615](../../src/core/base/src/rl.cpp#L615)）である（`git grep -n "GetAuxDataList" -- src apps` の 35 行のうち、宣言と上書きが 18、コメントが 1、テストが 9、Env ごとの View が 4 で、残る 3 行）。
- ゲーム完了のログ行。番号の順に全部を並べる（[AtariEnv.cpp:816-822](../../src/env/atari/src/AtariEnv.cpp#L816)）。

### 2.3 Montezuma の定義と、測れないもの

Montezuma の番号つきの定義は 37 本ある（[Atari.txt:1431-1471](../../apps/runner/config/Atari.txt#L1431)）。番号 1〜13 がゲーム全体の値（`room_max`・`rooms_visited`・`key_get`・`sword_kill`・`sword_get`・`door_open`・`lives_lost`・`torch_get`・`amulet_get`・`sword2_get`・`sword2_kill`・`lives_gain`・`level_max`）、番号 100〜123 が部屋 N に入った回数（`room00_in`〜`room23_in`）である。番地は、`0x83` が部屋、`0xBA` が残機、`0xC1` が持ち物（鍵 2・4・8・16、剣 32）、`0xAA` が x である。

題材の課題は、測れないものを K1〜K8 に集めた。

| 記号 | 測りたいもの | 今できない理由 |
|---|---|---|
| K1 | 最後に報酬が出た step と、そこからの長さ | Env が持っていない |
| K2 | 部屋ごとにいた長さ | 「値が N だった長さ」を数える語が無い |
| K3 | 命を失った部屋 | 別の番地（部屋）を条件にする書式が無い |
| K4 | ゲームの終わりにいた部屋 | 今の値を返す語が無い |
| K5 | 剣で倒した部屋 | K3 と同じ |
| K6 | Evaluation Trace の行ごとの今の部屋 | K4 と同じ。語があれば、列は設定で足せる（[ADR 0057](../adr/0057-eval-trace-columns-declared-apart-from-metrics-and-read-at-transition-time.md)） |
| K7 | 部屋に入った側 | 前のフレームの値と今のフレームの値の組（どの部屋から入ったか）を数える語が無い |
| K8 | 部屋 N に初めて入った step | 「初めて N になった時点」を返す語が無く、一度も入らないゲームの値が決まっていない |

K7 と K3 に関わる事実は次のとおりである。

- 部屋 22 の出入り口は 3 つで、上の梯子が部屋 14、左が部屋 21、右が部屋 23 へつながる（[作業ノート](../../reports/notes/montezuma_game_mechanics.md)の 2026-12-04 の節。部屋 14 の梯子から部屋 22 へ降り、左へ歩いて部屋 21 へ出て、右へ歩いて部屋 23 へ入った）。段 118 が行き来していたのは、部屋 21 と部屋 22 のあいだである（§1.1）。
- 部屋の番地（`0x83`）は、0〜23 の外の値を取らない。段 115 の seed 2 の Run（`run_20261205-062838_115_mz_r1k_sail_s2`。番号つきの定義は 37 本）のゲームごとの記録 36,166 行（学習側 35,142、評価側 1,024）のすべてで、`rooms_visited`（`0x83 distinct_seen`）が、始めの部屋 1 と、`roomNN_in` が 1 以上の部屋を合わせた数に等しかった（2026-12-05 に数えた。うち 9,316 行は部屋 22 に入っている）。0〜23 の外の値を 1 フレームでも読めば、`rooms_visited` だけが増えて等しくならない。部屋が変わるフレームで、別の部屋の番号を経ることがあるかは、この照合では見分けられない（§11 の U1）。
- x（`0xAA`）が、部屋が変わるフレームで、すでに新しい部屋の座標になっているかは、確かめていない。Evaluation Trace の 1 行は 1 step（4 フレーム）なので、行を読んでも、フレームの単位の順序は分からない。
- `lives_lost`（`0xBA dec_count`）は、最後の命を失うときには増えない。ゲームオーバーで終わったゲームは 5 になる（[220 §4.9](../design/220_atari_env.jp.md) の Montezuma の 7 の説明）。

### 2.4 補助データと Env の仕様

補助データ（`AuxData`）は、鍵から tensor への対応で（[rl.hpp:361](../../src/core/base/include/anet/rl.hpp#L361)）、Step の結果が lane ごとに持つ。鍵の名前と tensor の形を宣言する場所は無い。

Env の仕様（`EnvSpec`。[rl.hpp:294-304](../../src/core/base/include/anet/rl.hpp#L294)）は、観測（`state_spec`）、行動（`action_spec`）、報酬の範囲、文字列の対応 `info` を持つ。観測の仕様の型 `TensorSpec` は、要素ごとの表示用のラベルを持てる（[common.hpp:118-119](../../src/core/base/include/anet/common.hpp#L118)）。CartPole は観測の vector に `x`・`theta` などのラベルを付けている（[CartPoleEnv.cpp:54](../../src/env/cartpole/src/CartPoleEnv.cpp#L54)）。AtariView は、行動の名前を Env の仕様から読んでいる（[AtariView.cpp:256](../../src/env/atari/src/AtariView.cpp#L256)）。

- 仕様どうしの比較（`CheckSameStateActionSpec`）は、観測と行動の仕様だけを比べる（[rl.cpp:326-344](../../src/core/base/src/rl.cpp#L326)）。
- 仕様の JSON（`ToJson`）は、Run の最初にログと記録 `env/env_spec` へ 1 度出る（[trainer.cpp:1085-1089](../../src/core/base/src/trainer.cpp#L1085)）。この JSON を読む・比べるコードとテストの基準データは無い（`git grep -n -E '"reward_range"' -- src apps reports docs/design` は出力する側の [rl.cpp](../../src/core/base/src/rl.cpp) の 1 ファイルだけ。`git grep -n "env_spec" -- src/apps/metrics-viewer apps/tools reports/tools '*.py' '*.java'` は 0 件）。
- 仕様は値で返る。既定の Runner（pipeline。[common.txt:4](../../apps/runner/config/common.txt#L4)）は、最初に 1 度だけ取り出す（[trainer.cpp:667](../../src/core/base/src/trainer.cpp#L667)）。serial の Runner は、step のたびに取り出す（[trainer.cpp:520](../../src/core/base/src/trainer.cpp#L520)。使うのは観測の検査）。lane をまとめる Env は、最初の lane の仕様の写しを持つ（[env.cpp:581](../../src/core/base/src/env.cpp#L581)）。
- Step の結果の鍵の読み口は、Env が答えない鍵を、補助データから読む。要素が 1 つの tensor なら、どの鍵でもその値を返す（[rl.cpp:1272-1278](../../src/core/base/src/rl.cpp#L1272)。AtariEnv の読み口 [AtariEnv.cpp:954-993](../../src/env/atari/src/AtariEnv.cpp#L954) も、答えない鍵をここへ回す）。
- `info` は、製品のコードで書き込む箇所が無い。ImageCls のとき、データセットの鍵をこの欄に載せる案を取り下げ、「参考の情報で、仕組みがよりどころにしない」と決めた（[ADR 0009](../adr/0009-imagecls-batch-env-seam.md)、[RFD0034](done/0034_imagecls_batch_input_10rfd.md)）。

### 2.5 量の実測と見積もり

段 118 の Run（Montezuma、50M、学習側 128 lane。`run_20261204-211637_118_mz_r1k_sail_memlbtd_s1`）で数えた（2026-12-05）。この Run の番号つきの定義は 7 本だった（Run フォルダの `config/env.train.txt` の `.metrics` の行。`room00_in`〜`room23_in` などを足す前である）。

| 対象 | 実測 |
|---|---|
| 学習側のゲームごとの記録（`42_env/episode`） | 18,465 行、6.1 MB、1 行の平均 329 バイト |
| 評価側のゲームごとの記録（`52_eval2/episode`・`53_evalg/episode`） | 240 行と 784 行 |
| ゲーム完了のログ行 | 19,824 行、3.98 MB、1 行の平均 210 バイト |
| 記録のファイル（`metrics.jsonl`）の全体 | 3.1 GB |

記録の 1 行は、列ごとに鍵の名前と値を持つ JSON である（[observers.cpp:919-930](../../src/core/base/src/observers.cpp#L919)。値なしは `null` になる）。番号が 3 桁の RAM の列は、1 列が約 24 バイトである（`"ram_metric.[200]":123.0,` の形）。

定義を今の 37 本から 135 本にしたときの見積もり（測っていない）は次のとおりである。記録は、段 118 の記録の行の数（学習側と評価側で 19,489 行）に、1 列を 24 バイトとして掛けた。ログ行は、段 118 のログ行の数に、1 つの値を 16 バイトとして掛けた。

| 対象 | 見積もり | 扱い |
|---|---|---|
| ゲームごとの記録 | 98 列ぶんで、1 行が約 2.4 KB、Run あたり約 46 MB 増える（記録のファイルの全体の約 1.5%）。ほかのゲームの Run でも、値なしの列が 98 本増える | 受け入れる（D14） |
| ゲーム完了のログ行 | 全部を並べると、Run あたり約 43 MB になる | 何も起きていない定義を省く（D11） |
| フレームごとの観測 | 98 本ぶん増える。1 本あたり数 ns として、1 lane・1 step（4 フレーム）に約 2 µs。128 lane の 1 intake で約 0.25 ms | 受入で測る（D18） |
| 補助データの tensor | 今は 1 lane・1 step に 37 個。そのままなら 135 個になる | 1 個にまとめる（D12）。今の 37 個から 1 個に減る |
| 番号から値への対応 | 今は 1 lane・1 step に、37 個の要素を 1 つずつ確保して作る（[AtariEnv.cpp:919-922](../../src/env/atari/src/AtariEnv.cpp#L919)）。そのままなら 135 個になる | Step のたびの確保を、定義の数に比例させない（D22） |
| 仕様の写し | 既定の pipeline の Runner は最初に 1 度だけ取り出すので、増えない。serial の Runner では、ラベル 135 個ぶんの写しが、step のたびに 1 回増える（数 µs） | 受け入れる。Atari の Run は既定の pipeline で走る（[Atari.txt](../../apps/runner/config/Atari.txt) と bat に、Runner の種類の上書きは無い） |

増える分と減る分の差し引き（測っていない）は次のとおりである。増える分は、フレームごとの観測の約 0.25 ms である（128 lane の合計。lane は worker に分かれて進む（[env.cpp:909](../../src/core/base/src/env.cpp#L909)）ので、実時間ではこれより小さい）。Env の 1 intake の 14.4 ms（P24）の 2% 弱に当たり、受入の閾値（3%。D18）の半分を少し超える。減る分は、1 intake で、補助データの tensor が 128 × 36 = 4,608 個、番号から値への対応の要素の確保が 128 × 37 = 4,736 回である（D12・D22）。1 つを 0.1 µs と低く置いても、合わせて約 0.93 ms になり、増える分を上回る。差し引きで増えない見込みなので、決める前の試作はせず、受入で測る（D18）。

Env の Step の時間は、lane をまとめる Env の `ThreadPoolDiscreteEnv::Step` の区間（[env.cpp:891-893](../../src/core/base/src/env.cpp#L891)）で測れる。Runner の区間 `env_step`（[trainer.cpp:562](../../src/core/base/src/trainer.cpp#L562)）は serial の Runner にしか無く、既定の pipeline の Runner では測れない。

### 2.6 `game_len` の出現と線引き

2026-12-05 の作業ツリー（追跡していないファイルを含む）で数えた。鍵としての出現だけを引く検索は `git grep --untracked -c -E '(^|[^0-9A-Za-z_])game_len([^0-9A-Za-z_]|$)'` で、tag の名前（`20_game_len_mean` など）とメンバの名前（`game_len_`）には当たらない。本書と、本書の wiki のサマリ（[0220 のサマリ](../wiki/summary/rfd/0220_atari_stall_metrics_and_ram_conditions_10rfd_summary.md)）は、改める経緯として旧い名前を引くので、数から除いた。用語集（[CONTEXT.md](../../CONTEXT.md)）の 1 行は本書の起草で直したので、当たらない。

| 範囲 | ファイル | 行 |
|---|---|---|
| リポジトリ全体 | 407 | 9,197 |
| うち [docs/experiments](../experiments) | 370 | 8,966 |
| うち [docs/memo](.) | 13 | 37 |
| うち、それ以外 | 24 | 194 |

「それ以外」の 24 ファイル 194 行は、次のとおりに分かれる。

| 扱い | ファイル（行の数） |
|---|---|
| 直す（9 ファイル 52 行） | [AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp)（3）、[AtariEnv_test.cpp](../../src/env/atari/src/AtariEnv_test.cpp)（5）、[AtariView.cpp](../../src/env/atari/src/AtariView.cpp)（2）、[AtariView.hpp](../../src/env/atari/src/AtariView.hpp)（1）、[Atari.txt](../../apps/runner/config/Atari.txt)（19。コメント 1、ゲームごとの記録 5、グラフの値の鍵 13）、[inspect_run_test.py](../../apps/tools/inspect_run_test.py)（14）、[MetricsIngestorIntegrationTest.java](../../src/apps/metrics-viewer/src/test/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestorIntegrationTest.java)（3）、[140_observability.jp.md](../design/140_observability.jp.md)（2）、[220_atari_env.jp.md](../design/220_atari_env.jp.md)（3） |
| 残す（15 ファイル 142 行） | [CHANGELOG.md](../../CHANGELOG.md)（1。リリースの前にまとめて更新する）、[ADR 0043](../adr/0043-episode-steps-shared-scope-is-step-count.md)（2。設計判断の記録は書き換えない）、設計文書の英訳 2 本（140 が 2、220 が 3。英訳の工程が作り直す）、題材の課題（4。起票の時点の事象の記録である）、wiki の過去の Run の値を引くページ 2 本（[breakout.md](../wiki/concepts/subjects/breakout.md) が 2、[2026-08-17_baseline_summary.md](../wiki/summary/experiments/default-dqn/atari/2026-08-17_baseline_summary.md) が 3）、[RFD0218 の wiki のサマリ](../wiki/summary/rfd/0218_top_episode_shorter_on_tie_10rfd_summary.md)（1。RFD0218 の本文の要約で、元の RFD に合わせる。RFD0218 は docs/memo の側で、§7.7 の読み替えで扱う）、[rfd0072 の基準データ](../../src/core/base/testdata/rfd0072) 6 本（120。固定のコミットの固定の入力から作った記録で、今の Atari.txt を読まない。[置き場の説明](../../src/core/base/testdata/rfd0072/README.md)）、[rfd0104 の検証の資材](../../src/core/base/testdata/rfd0104/run_experiments.py)（4。済んだ RFD の検証の資材である） |

tag の名前に `game_len` を含むものは、[Atari.txt](../../apps/runner/config/Atari.txt) の 13 行（1547・1548・1565・1577・1578・1593・1605・1606・1621・1631・1633・1648・1650 行）、[metrics_viewer_tag_sets.json](../../data/workspaces/metrics_viewer_tag_sets.json)、[atari5.py](../../apps/tools/atari5.py)（100 行の `LEN_SUFFIX = "20_game_len_mean"`）とそのテスト、wiki のサマリにある。

### 2.7 記録の鍵と、古い exe

- 知らない畳み方を書いた設定は、起動時に ERROR で止まる（[AtariEnv.cpp:371-373](../../src/env/atari/src/AtariEnv.cpp#L371)）。
- ゲームごとの記録は、エピソードの終わりに値を読めない鍵があると ERROR で止まる（[observers.cpp:922](../../src/core/base/src/observers.cpp#L922)）。
- したがって、新しい語と鍵を [Atari.txt](../../apps/runner/config/Atari.txt) に入れると、それより古い exe は、その設定で起動できないか、最初のゲームの終わりで止まる。bat の並びは、exe を起動時に写し、設定を Run ごとに読む。

## 3. 用語

| 語 | 意味 |
|---|---|
| step | Env が Step を 1 回返すこと。Atari では frame skip のフレーム（既定 4）をまとめた 1 回 |
| フレーム | エミュレータの 1 フレーム。`act()` 1 回に当たる |
| 実ゲーム | hard reset から、実 game over または打ち切りまで。命を失うたびの soft reset をまたぐ |
| 畳み方 | RAM 定義が、フレームごとの値の列を 1 つの値に畳む規則（[CONTEXT.md](../../CONTEXT.md) の「畳み方」） |
| 到達値の語 | 名前が `_seen` で終わる畳み方。始めの値を含めて、見た値から決まる |
| 数える語 | 名前が `_count` で終わる畳み方と `stay_steps`。0 から始めて足していく |
| 値なし | その時点で値が決まっていないこと。Step の結果の鍵は NaN を返し、ゲームごとの記録の行は `null` と書く（§6.4） |
| 条件 | 定義の `when` のあとに書く「別の番地の値と、決まった値の比べ」 |
| 補助データ | `AuxData`。Step の結果が lane ごとに持つ、鍵から tensor への対応（[rl.hpp:361](../../src/core/base/include/anet/rl.hpp#L361)）。設計文書は aux と書く |
| ダンプ | Evaluation Trace の行のダブルクリックで、その行の通知の中身をログに出すこと。INFO の 1 行と VERBOSE の 1 件が出る（[160 §3.4](../design/160_applications_and_tools.jp.md)） |

## 4. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | RAM メトリクスの 1 つの定義は、1 つの番地をフレームごとに読み、実ゲーム 1 回ぶんを 1 つの整数に畳む。定義は `<番地> <畳み方>` の 2 語で、畳み方は 8 語 | §2.2、[AtariEnv.cpp:272](../../src/env/atari/src/AtariEnv.cpp#L272)、[AtariEnv.cpp:321](../../src/env/atari/src/AtariEnv.cpp#L321) | 済み |
| P2 | 既存部品の働き | 値の出口は 3 つ（Step の結果の鍵、補助データ、ゲーム完了のログ行）。ゲーム単位の鍵は、ふつうの step では途中の値、命だけを失った終わりでは値なし、実ゲームの終わりで確定値 | §2.1・§2.2、[AtariEnv.cpp:954](../../src/env/atari/src/AtariEnv.cpp#L954) | 済み |
| P3 | 事実 | Evaluation Trace の列、ゲームごとの記録、グラフは、同じ読み口から鍵を読む。今の値を返す畳み方があれば、設定だけで Trace に部屋番号の列を出せる。実機では試していない | [metrics.cpp:18](../../src/core/base/src/metrics.cpp#L18)、[ADR 0057](../adr/0057-eval-trace-columns-declared-apart-from-metrics-and-read-at-transition-time.md) | 済み |
| P4 | 事実 | 長さの単位が 2 つある。`game_len` は step、RAM を読むのはフレームごと（frame skip 4 なら 1 step に 4 回。命を失ったあとの NOOP と FIRE のフレームも読む） | §2.1・§2.2、[AtariEnv.cpp:867](../../src/env/atari/src/AtariEnv.cpp#L867)、[AtariEnv.cpp:582](../../src/env/atari/src/AtariEnv.cpp#L582) | 済み |
| P5 | 事実 | 古い exe は、知らない畳み方を書いた設定で起動時に止まり、知らない鍵を書いた記録は、最初のゲームの終わりで止まる | §2.7 | 済み |
| P6 | 過去の判断 | 畳み方の語を足すのは、今の契約を壊さない追加として扱える。意味や値なしの規則を変えるなら、新しい設計判断の記録が要る | [ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md) の Consequences、[RFD0126](0126_atari_ram_metric_distinct_and_bit_reducers_10rfd.md) の §4 | 済み |
| P7 | 過去の判断 | 退けてある形がある。番地やラベルを鍵へ直接出す、ゲーム別の番地や数え方をコードの固定の表に持つ、frame skip の窓のあとだけ RAM を読む | [ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md) の Considered Options | 済み |
| P8 | 既存部品の働き | 値は「番号 1 つに数 1 つ」で出る。部屋ごとのように値で分けた数は、部屋ごとに 1 定義を並べている（`room00_in`〜`room23_in`、番号 100〜123） | [Atari.txt:1446-1471](../../apps/runner/config/Atari.txt#L1446) | 済み |
| P9 | 守る線 | tag は群の名前と `/` を含めて 40 文字以内。tag の番号の決まりは RFD0108（暫定で、今の Atari.txt には入っていない。今は長さが 2x、RAM が 50〜59） | [impl.md:186](../quality/impl.md#L186)、[RFD0108](0108_metrics_tag_numbering_10rfd.md) | 済み |
| P10 | 既存部品の働き | ゲーム完了のログ行は `episode_count` を持つ。この行に値を足すと、ログの文を比べるテストと、設計文書の例が変わる | [AtariEnv.cpp:823-826](../../src/env/atari/src/AtariEnv.cpp#L823)、[AtariEnv_test.cpp:946](../../src/env/atari/src/AtariEnv_test.cpp#L946) | 済み |
| P11 | 事実 | Montezuma の番地は、`0x83` 部屋、`0xBA` 残機、`0xC1` 持ち物（鍵 2・剣 32）、`0xAA` x。命を失っても部屋番号は変わらない | [Atari.txt:1431-1445](../../apps/runner/config/Atari.txt#L1431)、[wiki の Montezuma のページ](../wiki/concepts/subjects/montezuma_revenge.md) | 済み |
| P12 | 過去の判断 | K1 の数え方は開発者が決めた。長さと同じに数え、命を失ったあとの NOOP と FIRE で入る報酬も数える。最後の報酬からの長さを別の鍵で返し、学習側と Greedy に平均と最大の tag を足す | 開発者の発言（2026-11-29）。[題材の課題](../management/issues/issue-20261129-6aec52.md) の対応方針 | 済み |
| P13 | 用語 | 畳み方の名前の族。`_seen` は始めの値を含む到達値、`_count` は遷移の回数 | [CONTEXT.md](../../CONTEXT.md) の「畳み方」、[220 §4.9](../design/220_atari_env.jp.md) | 済み |
| P14 | 過去の判断 | RFD0126 のグリルでは、Atari.txt の定義の変更を RFD の対象外にし、実験の段取りと一緒に調整した | [RFD0126](0126_atari_ram_metric_distinct_and_bit_reducers_10rfd.md) の §1 の非ゴール | 対象外 |
| P15 | 事実 | 2026-12-05 の `room00_in`〜`room23_in` も、題材の課題の外で、実験の側が足した | [題材の課題](../management/issues/issue-20261129-6aec52.md) の対応方針 | 対象外 |
| P16 | 既存部品の働き | RAM を読むのは、1 step の 4 フレームのほか、命を失ったあとの NOOP と FIRE、実ゲームの始めの NOOP と FIRE のフレームも含む | §2.2 | 対象外 |
| P17 | 既存部品の働き | `game_len` は step の数、`game_frames` は ALE のフレーム番号 | §2.1 | 対象外 |
| P18 | 事実 | 段 118 の Run（番号つきの定義 7 本）では、ゲームごとの記録が学習側 18,465 行・6.1 MB、評価側 1,024 行、ゲーム完了のログ行が 19,824 行・平均 210 バイト | §2.5 | 対象外 |
| P19 | 過去の判断 | エピソードの長さの共通の鍵は `episode_steps`（単位は step）。その設計判断の記録に、AtariEnv の `game_len` と GridMazeEnv の `episode_len` は名前がそろっていない、とある | [ADR 0043](../adr/0043-episode-steps-shared-scope-is-step-count.md) | 対象外 |
| P20 | 事実 | `game_len` は、鍵としての出現が 407 ファイル 9,197 行ある（本書とそのサマリを除く）。うち過去の記録（実験記録と、RFD・実装計画）が 383 ファイル 9,003 行 | §2.6 | 対象外 |
| P21 | 既存部品の働き | ゲーム完了のログ行とオーバーレイは、定義を全部並べる | §2.2 | 対象外 |
| P22 | 既存部品の働き | Step のたびに、lane ごとに、ラベルごとの tensor と、番号から値への対応を作っている | §2.2 | 対象外 |
| P23 | 事実 | 補助データの RAM の値を読むのは、AtariView のオーバーレイ、Evaluation Trace のダンプ、テスト | §2.2 | 対象外 |
| P24 | 事実 | 2026-11-16 の Tracy の計測では、128 lane の 1 intake で、Env が 14.4 ms、学習スレッドが約 99 ms だった。Montezuma の番号つきの定義は、段 118 を起動した 2026-12-04 の時点で 7 本、今は 37 本で、補助データの tensor もその数だけ増えている | リンクにできない出典（RFD0130 の受入の Tracy の計測の控え。計測は Git の追跡外の `.scratch/prd130/` にある。2026-11-17 に確かめた値で、本書では測り直していない） | 対象外 |
| P25 | 既存部品の働き | 仕様の型 `TensorSpec` は、要素ごとの表示用のラベルを持てる。CartPole は観測の vector にラベルを付けている | §2.4 | 対象外 |
| P26 | 既存部品の働き | 画面は、行動の名前を Env の仕様から読んでいる | §2.4 | 対象外 |
| P27 | 過去の判断 | Env の仕様の `info` は参考の情報にとどめ、仕組みがよりどころにしない | [ADR 0009](../adr/0009-imagecls-batch-env-seam.md)、[RFD0034](done/0034_imagecls_batch_input_10rfd.md) | 対象外 |
| P28 | 既存部品の働き | 仕様は値で返る。既定の pipeline の Runner は最初に 1 度だけ取り出し、serial の Runner は step のたびに取り出す。仕様は Run の最初に、ログと記録に 1 度出る | §2.4 | 対象外 |
| P29 | 事実 | 何も起きていない定義の省き方は、値だけでは決まらない（「今の値」の 0 は出す、「減った回数」の 0 は出さない）。画面で省くなら、定義の種類か、Env が決めた出す・出さないが要る | §6.5 | 対象外 |
| P30 | 事実 | 仕様どうしの比較は観測と行動だけを比べ、仕様の JSON を読む・比べるコードと基準データは無い | §2.4 | 対象外 |
| P31 | 事実 | `game_len` を鍵として書く、過去の記録でないファイルは 24 本で、直すものが 9 本 52 行、残すものが 15 本 142 行（用語集の 1 行は起草で直した） | §2.6 | 対象外 |
| P32 | 事実 | ゲーム完了のログ行を読む道具は無い（表の下の「P32 の検索」が 0 件） | 検索の結果（2026-12-05） | 対象外 |
| P33 | 事実 | 足す tag の番号（`42_env` の 25〜27、`53_evalg` の 25・27）、Evaluation Trace の列の番号（320・330・340）、RAM の番号（14・15、200〜223、300〜323、400〜423、500〜523）は、Atari の設定で使っていない | [Atari.txt:1547-1650](../../apps/runner/config/Atari.txt#L1547)、[Atari.txt:1724-1725](../../apps/runner/config/Atari.txt#L1724)、[common.txt:177-178](../../apps/runner/config/common.txt#L177)、[Atari.txt:1409-1471](../../apps/runner/config/Atari.txt#L1409)（`.metrics` の 7 行） | 対象外 |
| P34 | 事実 | Montezuma の部屋 22 の出入り口は 3 つで、上の梯子が部屋 14、左が部屋 21、右が部屋 23 へつながる | §2.3、[作業ノート](../../reports/notes/montezuma_game_mechanics.md)（2026-12-04 の節） | 対象外 |
| P35 | 事実 | Montezuma の部屋の番地は、0〜23 の外の値を取らない（段 115 の Run の 36,166 ゲームで確かめた）。部屋が変わるフレームで、別の部屋の番号を経ることがあるかは、分かっていない | 前半は §2.3。後半は欠け（分かれ方で決めた。§11 の U1） | 対象外 |
| P36 | 事実 | Evaluation Trace の 1 行は 1 step で、frame skip（既定 4）のフレームをまとめる。フレームの単位の順序は、行からは読めない | §3、[220 §4.2](../design/220_atari_env.jp.md)（`frame_skip`） | 対象外 |
| P37 | 既存部品の働き | Step の結果の鍵の読み口は、Env が答えない鍵を補助データから読み、要素が 1 つの tensor なら、どの鍵でも値を返す | §2.4、[rl.cpp:1272-1278](../../src/core/base/src/rl.cpp#L1272) | 対象外 |
| P38 | 既存部品の働き | ゲームごとの記録の 1 行は、列ごとに鍵の名前と値を持つ JSON である。値を読めない鍵は ERROR で止まり、値なしは `null` になる | §2.5・§2.7、[observers.cpp:919-930](../../src/core/base/src/observers.cpp#L919) | 対象外 |
| P39 | 事実 | 既定の Runner は pipeline である。区間 `env_step` は serial の Runner にしか無い。Env の Step の全体は、`ThreadPoolDiscreteEnv::Step` の区間で測れる | §2.5、[common.txt:4](../../apps/runner/config/common.txt#L4)、[trainer.cpp:562](../../src/core/base/src/trainer.cpp#L562)、[env.cpp:891-893](../../src/core/base/src/env.cpp#L891) | 対象外 |
| P40 | 既存部品の働き | Evaluation Trace のダンプは、補助データの全部の鍵を回し、要素が 1 つの tensor は値を、それ以外は形・型・device だけを出す | §2.2、[gui.cpp:715-733](../../src/core/base/src/gui.cpp#L715) | 対象外 |
| P41 | 事実 | Montezuma の残機の番地（`0xBA`）は、最後の命を失うときには減らない。`lives_lost` は、ゲームオーバーで終わったゲームで 5 になる | §2.3、[220 §4.9](../design/220_atari_env.jp.md) | 対象外 |
| P42 | 事実 | 到達値の語に条件を付けたい定義の候補はある。Montezuma の `x_min`（`0xAA min_seen`）は、部屋 1 にいるあいだの値だけが、鍵までの進みとして読める | [220 §4.9](../design/220_atari_env.jp.md)（`x_min` の説明） | 対象外 |

P32 の検索は次のとおりである。

```
git grep -n -E 'ram_metric:|Game over|game_len=|episode_count=' -- apps/tools reports/tools .agents '*.py' '*.java' ':!src/core/base/testdata'
```

## 5. 確定事項

### 5.1 確定事項

| D | 決定 | 理由 |
|---|---|---|
| D1 | Step の結果の鍵に `last_reward_steps`（そのゲームで、丸める前の報酬が 0 でなかった最後の時点の `game_steps`）と `since_reward_steps`（`game_steps` から `last_reward_steps` を引いた値）を足す。報酬が 1 度も出ていないあいだは、`last_reward_steps` が 0、`since_reward_steps` が `game_steps` に等しい。値なしの規則は `game_steps` と同じにする。報酬を数える範囲は `game_score` と同じにする（§6.1） | 開発者の指示による（P12）。値なしの規則と数える範囲を今ある鍵にそろえると、記録とグラフの読み方が増えない（P2）。報酬が 1 度も出ないゲームでは `since_reward_steps` がゲームの長さになるので、得点の無いゲームが多い Run では、平均がゲームの長さの平均に近づく。指示どおりの数え方で、読むときは得点とあわせて見る（§8） |
| D2 | 鍵 `game_len` を `game_steps` に改める。改めるのは、Step の結果の鍵、補助データの鍵、ゲーム完了のログ行、ゲームごとの記録の列、グラフの値の鍵（`mean.game_len`・`max.game_len`）、コードの名前、今の設計文書、用語集である。別名は残さない。グラフの tag の名前（`20_game_len_mean` など 13 本）は変えず、RFD0108 の振り直しで改める。過去の記録は書き換えない。直すものと残すものの線引きは §2.6 の表のとおりにする | 新しい 2 つの鍵が単位を語尾で言う（D1）ので、同じ単位の今の鍵も語尾をそろえる（開発者の選択。§9）。共通の鍵 `episode_steps` とも語尾がそろう（P19）。tag の名前を今変えると、過去の Run と同じ tag で比べられなくなり、番号の振り直し（RFD0108）と二度手間になる（P9）。記録の列の名前は変わるので、Run をまたいで長さを読む集計は、新旧の 2 つの名前を読む必要がある。旧い名前だけを読む集計は、新しい Run の値を取れない。別名を残さない決まりのまま、この不利益を受け入れる。線引きは、今の Atari.txt を読むものを直し、固定の入力から作った基準データと、済んだ RFD の検証の資材と、過去の Run の値の引用を残す、で引いた（P31） |
| D3 | 定義に条件を書ける。書式は `<番地> <畳み方> when <番地> <比べ方> <値>` とする。比べ方は `==`・`!=`・`<`・`<=`・`>`・`>=`、値は 10 進の 0〜255、条件は 1 つだけとする | 命を失った部屋や剣で倒した部屋は、「出来事が起きた番地」と「場所を表す番地」の 2 つを見ないと数えられない（§2.3 の K3・K5）。値は「番号 1 つに数 1 つ」で出る（P8）ので、部屋ごとに 1 定義を並べる今の形に条件を足すのが最小である。本書が入れる定義が使う比べ方は `==` だけだが、6 つとも作る（開発者の選択。§9.5）。大小の比べは、部屋の中の位置で分ける定義（`0x83 stay_steps:22 when 0xAA < 40` など）を、あとで設定だけで足すのに使う。比べ方をあとから足すと、そのたびに、古い exe で走る並びと exe をそろえる手間が要る（P5）。作る量は、比べ方の数にほぼよらない。条件を 2 つ以上つなぐ書式は足さない。つなぎ方（かつ・または）と順序の意味を決める必要があり、語の数で書式を判定できなくなるためである。つなぎ方の意味は別の関心なので、つなぐ条件が要る定義を足すときに、別の RFD で決める |
| D4 | 畳み方 `stay_steps:N` を足す。step の終わりに読んだ値が N だった step の数を返す（§6.2） | 滞在の長さは、ゲームの長さ（`game_steps`）と比べて読むので、単位を step にそろえる（P4）。同じ番地の全部の値の `stay_steps` を足すと `game_steps` に等しくなり、割合を出せる |
| D5 | 畳み方 `last_seen` を足す。最後に読んだ値を返し、ゲームの始めの値を含む | ゲームの終わりにいた部屋（K4）と、Evaluation Trace の今の部屋（K6）は、同じ語で足りる（P3）。始めの値を含むのは、到達値の語の族にそろえるためである（P13） |
| D6 | 畳み方 `first_seen_steps:N` を足す。値が初めて N になった時点の `game_steps` を返し、一度も N にならないあいだは値なしを返す。ゲームの始めから N なら 0 を返す（§6.2・§6.4） | 一度も入らなかったゲームに 0 や −1 を返すと、「始めから N」や平均の計算と紛れる。値なしなら、集約が分母から外す（[220 §4.7](../design/220_atari_env.jp.md) の「集約の分母」）。値なしの場合を増やすので、設計判断の記録を起こす（D17。P6） |
| D7 | 条件を付けられるのは、数える語（`inc_count`・`dec_count`・`reach_count:N`・`bit_rise_count:MASK`・`bit_fall_count:MASK`・`stay_steps:N`・`change_count:A:B`）だけとする。到達値の語と `first_seen_steps:N` に付けた定義は、起動時に ERROR にする。条件は、`_count` の語では遷移を見たフレームに読んだ値で、`stay_steps:N` では step の終わりに読んだ値で判定する | 数える語は「条件が成り立つときだけ足す」で意味が 1 つに決まる。到達値の語と `first_seen_steps:N` は、条件が成り立たないあいだの値（始めの値を含むか、値なしにするか）を別に決める必要がある。付けたい定義の候補はある（P42）が、値の決め方は別の関心なので本書では扱わず、その定義を足すときに別の RFD で決める。判定の時点は、その語が値を読む時点にそろえる（D4・D19） |
| D8 | 畳み方 `change_count:A:B` を足す。前のフレームで読んだ値が A で、今のフレームで読んだ値が B のとき、1 足す（§6.2）。部屋に入った側（K7）は、この語で、元の部屋ごとの回数として定義できる。Montezuma の部屋の移り方の定義は、本書では Atari.txt に入れない | 部屋 22 の出入り口は 3 つで、元の部屋が入った側を決める（P34）。x の値の条件で分ける形は、部屋が変わるフレームで x がすでに新しい部屋の座標になっているかを確かめる必要があり、しきい値も測らないと決められない。Evaluation Trace の 1 行は 4 フレームなので、行を読んでも確かめきれない（P36）。元の部屋で数える形は、番地 1 つで閉じ、しきい値が要らない。部屋 21 と部屋 22 の行き来も、向きごとに数えられる（開発者の選択。§9.5）。今ある `_count` の語と同じく、毎フレームの値を前のフレームと比べる（D19）。Montezuma の定義を入れないのは、部屋が変わるフレームで、部屋の番地が別の部屋の番号を経ずに変わること（P35 の後半）を確かめておらず、経るなら定義が数え落とすためである。実験の結果が無いと決められないので先に送り、確かめてから足す（開発者の選択。§9.1。足す条件は §11 の U1） |
| D9 | [Atari.txt](../../apps/runner/config/Atari.txt) に入れる行（§7.4）を、本書で決めて実装で入れる。入れる前に、古い exe で走っている bat の並びが無いことを確かめる（§7.7） | 開発者の選択による（§9）。RFD0126 では定義を実験の側に任せた（P14・P15）が、今回は、止まり方の調べに要る定義がそろっていることが成果である。古い exe は新しい語と鍵で止まる（P5） |
| D10 | Montezuma に定義 98 本を足す。`room_last`（番号 14）、`x_last`（15）、`roomNN_stay`（200＋N）、`roomNN_lost`（300＋N）、`roomNN_kill`（400＋N）、`roomNN_first`（500＋N）で、N は 0〜23 とする（§7.4）。ゲームオーバーで終わったゲームでは、最後の命を失った部屋は `roomNN_lost` に入らないので、`room_last` で読む | K2〜K6・K8 を読む（§1.2 のゴール 3・4）。番号は、今の「100＋部屋番号」（P8）と同じ決まりで、百の位を値の種類に使う。番号は空いている（P33）。残機の番地は、最後の命を失うときには減らない（P41） |
| D11 | ゲーム完了のログ行とオーバーレイは、数える語の値が 0 の定義と、`first_seen_steps:N` が値なしの定義を省く。到達値の語は常に出す。どのゲームでも同じにする。出す定義が 1 つも無いときは、ログ行の ` ram_metric:` の見出しも出さない | 135 本を全部並べると、ログ行が Run あたり約 43 MB になり、画面の 1 行に収まらない（§2.5。P18・P21）。数える語の 0 は「起きなかった」で、読む側に情報が無い。到達値の語の 0 は値である（P29） |
| D12 | Env の仕様（`EnvSpec`）に、補助データの鍵のうち Env が形と要素のラベルを宣言するものの仕様 `aux_spec` を足す。AtariEnv は、鍵 `ram_metric` を宣言し、番号つきの定義の値を 1 本の tensor にまとめて補助データに載せる。D11 で出さない要素は NaN にする。補助データの鍵 `ram_metric.<ラベル>` はやめる。番号なしの `ram_metric` は、Step の結果の鍵としては未知にする（§7.2・§7.3） | 番号つきの定義ごとに Step のたびに作る tensor が 135 個になる（P22。§2.5）のを、1 個にする。読むのは、画面、Evaluation Trace のダンプ、テストである（P23）。ダンプは D21 で合わせる。ラベルを値と同じ経路の近くで渡し、画面が設定を直接読まない形にする（開発者の発言。§9）。観測の仕様は要素のラベルを持てて（P25）、画面は今も行動の名前を仕様から読む（P26）ので、同じ形を補助データに当てる。`info` は使わない（P27）。出す・出さないを Env が決めれば、画面とダンプは定義の種類を知らずに済む（P29）。補助データの `ram_metric` は表示のための出口で、要素の NaN は「表示しない」だけを表す。値は、Step の結果の鍵 `ram_metric.[n]` で読む（開発者の選択。§9.5）。鍵の読み口は、要素が 1 つの補助データをどの鍵でも値として返す（P37）ので、定義が 1 本のゲームで、表示のための値が `ram_metric` の鍵で読めてしまう。これを塞ぐ |
| D13 | `last_reward_steps` と `since_reward_steps` を、ゲームごとの記録 5 本に足す。グラフは、`since_reward_steps` の 5 本（学習側の平均・平均の EMA・最大、Greedy の評価の平均・最大）を、どの Atari の Run にも出る設定（`M1`）に足す。`last_reward_steps` のグラフは足さない。Evaluation Trace に `since_reward_steps` の列を、どのゲームにも足す。補助データとオーバーレイには足さない（§7.4） | 開発者の指示による（P12）。`last_reward_steps` は、ゲームの長さと得点の進み方に左右され、平均しても読めない。居座りを読むのは「そこからの長さ」である。Evaluation Trace の列で step ごとの値を読めるので、オーバーレイに重ねない。番号は空いている（P33） |
| D14 | Montezuma の新しい定義 98 本を、ゲームごとの記録 5 本の列に足す。グラフは足さない。Evaluation Trace の部屋と x の列は、新しい Run プロファイル `run.@montezuma_columns` に置く（§7.4） | 記録の列は、ほかのゲームでは値なしになる（今の番号 5〜13・100〜123 と同じ扱い。§2.5）。グラフの tag は、番号の決まり（RFD0108）が固まってから足す（P9）。Evaluation Trace の列は、ほかのゲームで空の列が並ばないように、プロファイルで選ぶ（[Atari.txt:34](../../apps/runner/config/Atari.txt#L34) の `run.@rnd` と同じ形）。記録と Evaluation Trace で置き場を分けるのは、不利益の形が違うためである。記録の値なしの列は容量だけの不利益で（1 Run に約 46 MB。§2.5）、列を足し忘れた Run の値は、あとから取り戻せない。Evaluation Trace の空の列は、ほかのゲームの画面でいつも幅を取り、足し忘れても、Run プロファイルを足して起動し直せば出る（開発者の選択。§9.5） |
| D15 | ゲーム完了のログ行は、`game_len=` を `game_steps=` に改め、`episode_count=` のあとに `last_reward_steps=` と `since_reward_steps=` を足す（§7.2） | ログ行は、記録を持たない Run（Evaluation View など）でも残る出口である（P10）。この行を読む道具は無い（P32） |
| D16 | オーバーレイの RAM の値の並びを、ラベルの文字順から、定義の番号の順に改める | 値を 1 本の tensor にまとめると、要素の並びは仕様のラベルの並びで決まる（D12）。ログ行と同じ順になる |
| D17 | 設計判断の記録を 2 本起こす。[ADR 0104](../adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md)（RAM メトリクスに、step を単位に数える語、別の番地を見る条件、ゲームの終わりの値なしを足す）と、[ADR 0105](../adr/0105-aux-data-element-labels-are-declared-in-envspec.md)（補助データの要素のラベルは Env の仕様で宣言する）である。[ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md) の先頭に注記を足す | ADR 0046 は、変えるときは新しい記録で行うと決めている（P6）。step の終わりにだけ数える語は、ADR 0046 が退けた「窓のあとだけ読む」（P7）と紛れるので、今の語は毎フレームのまま、新しい語だけが step を単位にする、と残す。補助データのラベルを仕様に置く判断は、`info` を使わない理由（P27）と合わせて、あとから読む人が驚く |
| D18 | 性能は、Montezuma の Run を、変更前の exe と設定（定義 37 本）と、変更後の exe と設定（定義 135 本）で交互に 3 巡以上走らせ、`ThreadPoolDiscreteEnv::Step` の区間の時間（Run ごとの中央値を、群ごとに中央値でまとめた値）が、変更前の 1.03 倍以下であることを受入にする（§8 の 15） | フレームごとの観測が 98 本増える一方、Step のたびの tensor と確保は減る（§2.5。D12・D22）。どちらも測っていないので、受入で確かめる。機械のぶれがあるので、交互に走らせて中央値で比べる。区間は、既定の pipeline の Runner で測れるものを使う（P39） |
| D19 | 今ある 8 語の意味、値なしの規則、集計の単位は変えない。`_count` の語は、毎フレームの値を前のフレームと比べるままにする。今ある 8 語の定義で変わるのは、ログ行とオーバーレイで 0 の数える語を省くこと（D11）、補助データの形（D12）、オーバーレイの並び（D16）、ダンプで 0 の数える語を省くこと（D21）で、Step の結果の `ram_metric.[n]` の値は変わらない | 過去の Run と比べられるようにする（P6・P7） |
| D20 | Montezuma 専用の処理を C++ に書かない。番地、部屋の数、番号は、設定の行だけが持つ | 番地やゲーム別の数え方をコードに持たない（P7） |
| D21 | Evaluation Trace のダンプの INFO の 1 行は、Step の結果の補助データのうち、Env の仕様の `aux_spec` が要素のラベルを宣言した鍵を、要素ごとに `step_result.aux.<鍵>.<ラベル>=値` の形に開き、NaN の要素を省く。宣言の無い鍵は今のままにする。ダンプの口（`TraceDumpFormatter::FormatInfo`）は、行動の仕様の代わりに、Env の仕様を受け取る（§7.2・§7.3） | ダンプは補助データの全部の鍵を回し、要素が 2 つ以上の tensor は形だけを出す（P40）。値を 1 本にまとめる（D12）と、今はダンプで読めている RAM の値が読めなくなる。ラベルを仕様から読めば、項目の形は今と同じ（`step_result.aux.ram_metric.<ラベル>=値`）になる（開発者の選択。§9.5）。出す・出さないは NaN で決まるので、ダンプも定義の種類を知らずに済む（P29）。行動の名前と補助データのラベルは、どちらも Env の仕様にあるので、口が受け取るものを 1 つにまとめる |
| D22 | AtariEnv は、Step のたびの領域の確保の回数を、定義の数に比例させない。番号から値への対応を Step のたびに作り直す今の形をやめる（§7.2） | 今の形のままだと、1 lane・1 step の確保が、定義の数（37 本から 135 本）に比例して増える（P22。§2.5）。D18 の見積もりは、この契約を前提にする |

### 5.2 選ばなかった形

| 形 | 選ばなかった理由 |
|---|---|
| 値ごとに分けた数を 1 つの定義で出す（`0x83 stay_by_value` が 24 個の値を返す） | 値は「番号 1 つに数 1 つ」で出る（P8）。鍵・記録・グラフの読み口を、1 つの鍵が複数の値を返す形に広げることになる。部屋ごとに 1 定義を並べれば、今の読み口のまま足りる |
| 滞在をフレームで数える（`stay_frames:N`） | ゲームの長さ（step）と比べるのに、frame skip で割る必要がある。命を失ったあとの NOOP のフレームも入り、全部の値の合計がどの長さにも一致しない（P4・P16） |
| `first_seen_steps:N` で、一度も N にならないゲームに −1 を返す | 平均と最大の集約に −1 が混ざる。値なしなら、集約が分母から外す |
| 鍵の名前を `last_reward_len`・`since_reward_len` にする（今の `game_len` にそろえる） | 単位が語から読めない。開発者は、語尾で単位を言い、今の鍵もそろえる形を選んだ（§9） |
| グラフの tag の名前も今回 `game_steps` に改める | 過去の Run と同じ tag で比べられなくなる。番号の振り直し（RFD0108）で一緒に改める（D2） |
| ラベルを、Step と Reset の結果に足す文字列の対応で運ぶ | 毎 step 変わる文字列を運ぶのは別の関心で、今は使い手がいない。ラベルは Run のあいだ変わらないので、仕様に 1 度載せれば足りる。使い手になる RFD が出たときに足す |
| 今の経路のまま、出すものだけを補助データに入れる | tensor の数が、通った部屋の数に比例して増える（23 部屋で 70 個を超える）。画面の並びも、ラベルの文字順のままになる |
| ラベルを `EnvSpec.info` に入れる | この欄は、仕組みがよりどころにしないと決めてある（P27） |
| 画面が設定（`.metrics` の行）からラベルを読む | 画面が Env の設定キーの書式を知ることになり、Env が読んだ結果と食い違いうる（開発者の指摘。§9） |
| 画面が Step の結果の鍵 `ram_metric.[n]` を番号ごとに読む | 画面が番号の一覧とラベルを別に知る必要があり、出す・出さないの判定（D11）を画面にも持つことになる |
| Atari.txt の定義を実験の側に任せ、本書では語だけを足す | 止まり方の調べに要る定義がそろわないと、題材の課題が片付かない（開発者の選択。§9） |
| 部屋に入った側を、x の値の条件で分ける（`0x83 reach_count:22 when 0xAA < しきい値`） | 部屋が変わるフレームの x を確かめる必要があり、しきい値も測らないと決められない（P36）。元の部屋で数える形（D8）は、どちらも要らない |
| Montezuma の部屋の移り方の定義 4 本（`0x83 change_count:14:22` など）を、本書で Atari.txt に入れ、数え落とさないかを実装のあとの Run で確かめる | 確かめが済むまでの Run の列が、少なめに出ている恐れがある。確かめてから足せば、足した列をそのまま読める。足す時点で記録の列が増え、その前後の Run は列の数が違う（開発者の選択。§9.1。D8） |
| 条件に、前のフレームの値との比べを書けるようにする | 条件の書式が広がる。語を 1 つ足す形（D8）は、今の「番地と畳み方」の型のままで足りる |
| 条件の比べ方を、`==` だけ、または `==` と `!=` だけにする | 作る量は、比べ方の数にほぼよらない。大小の比べをあとから足すと、exe を新しくして、走っている並びとそろえる手間が要る（D3） |
| 補助データを、値の tensor と「出す」の印の tensor の 2 本に分ける | 補助データで 0 の値も読めるようになるが、値を読む口は Step の結果の鍵 `ram_metric.[n]` にあり、補助データは表示のための出口である（D12）。画面とダンプが、2 本を突き合わせる処理を持つことになる |
| 補助データを 1 本にまとめ、ダンプは今の決まりのまま形だけを出す | 今ダンプで読めている RAM の値が、読めなくなる（P40） |
| Evaluation Trace の Montezuma の部屋と x の列を、どのゲームにも出す | ほかのゲームで、空の列が 2 本いつも並ぶ（D14） |
| Montezuma の定義の記録の列を、Run プロファイルで選ぶ | 足し忘れた Run の値は、あとから取り戻せない。容量の不利益は 1 Run に約 46 MB である（D14） |

## 6. 仕様

### 6.1 最後の報酬の 2 つの鍵

`game_steps` は、そのゲームで Env が Step を返した回数である（今の `game_len` と同じ値）。

`last_reward_steps` は、そのゲームで、丸める前の報酬が 0 でなかった最後の時点の `game_steps` である。

| 報酬が出た場所 | `last_reward_steps` に入る値 |
|---|---|
| step（frame skip の窓の報酬の合計が 0 でない） | その step を数えたあとの `game_steps`（その step の番号。1 始まり） |
| 命を失ったあとの NOOP | その時点の `game_steps`（直前に終えた step の番号） |
| soft reset の FIRE | その時点の `game_steps` |
| hard reset のあとの NOOP と FIRE | 数えない（`game_score` にも入らない） |
| そのゲームで 1 度も出ていない | 0 |

`since_reward_steps` は、`game_steps` から `last_reward_steps` を引いた値である。報酬が 1 度も出ていないあいだは `game_steps` に等しい。

Step の結果が返す値は、`game_steps` と同じ規則に従う。

| Step の種類 | 返す値 |
|---|---|
| ふつうの step | その step までの途中の値 |
| 命だけを失った終わり | 値なし（NaN） |
| 実ゲームの終わり | 確定値。命を失ったあとの NOOP の報酬を含めて決める |

### 6.2 畳み方

畳み方は 12 語になる。今ある 8 語は変えない。

| 語 | 始めの値（`reset_game()` の直後） | 値の変わり方 | 条件 | 出す・出さない |
|---|---|---|---|---|
| `max_seen`・`min_seen`・`distinct_seen` | 今のまま | 今のまま | 付けられない | 常に出す |
| `last_seen`（新） | 始めに読んだ値 | フレームごとに、読んだ値に置き換わる | 付けられない | 常に出す |
| `inc_count`・`dec_count`・`reach_count:N`・`bit_rise_count:MASK`・`bit_fall_count:MASK` | 0 | 今のまま（フレームごとに、前のフレームと比べて足す） | 付けられる | 0 のとき省く |
| `stay_steps:N`（新） | 0 | step の終わりに、その step の最後のフレームで読んだ値が N なら 1 足す | 付けられる | 0 のとき省く |
| `change_count:A:B`（新） | 0 | フレームごとに、前のフレームで読んだ値が A で、今のフレームで読んだ値が B なら 1 足す | 付けられる | 0 のとき省く |
| `first_seen_steps:N`（新） | 始めに読んだ値が N なら 0、そうでなければ値なし | 値なしのあいだ、フレームごとに、読んだ値が N なら、その時点の値に決まる。決まった値は、そのゲームのあいだ変わらない | 付けられない | 値なしのとき省く |

- N は 0〜255 の 10 進である（`reach_count:N` と同じ形で、先頭の 0 を許す）。
- 「step の終わり」は、frame skip の窓の最後のフレームのあとで、`game_steps` を数える時点である。命を失ったあとの NOOP、soft reset の FIRE、hard reset のあとの NOOP と FIRE のフレームは、どの step にも属さない。`stay_steps:N` はこれらのフレームを数えない。
- `first_seen_steps:N` が決まる値は、初めて N を読んだフレームが step に属するなら、その step の番号（1 始まり。その step を終えた時点の `game_steps`）、step に属さないなら、その時点の `game_steps`（それまでに終えた step の数）である。hard reset のあとの NOOP と FIRE のフレームで初めて N になったときは 0 になる。
- 条件の無い `stay_steps:N` を、同じ番地の 0〜255 の全部の N について足すと、`game_steps` に等しい。
- `change_count:A:B` の A と B は、数字だけの 10 進の 0〜255 である（`reach_count:N` の N と同じ形で、先頭の 0 を許す）。A と B が同じ定義は、ERROR にする（同じ値への変化は起きない）。
- `change_count:A:B` の「前のフレーム」は、今ある `_count` の語と同じである。step の境をまたいで続き、step に属さないフレーム（命を失ったあとの NOOP など）も含む。始めの値を読んだときは、前のフレームが無いので数えない。
- 条件の無い `reach_count:N` は、同じ番地の、A が N でない全部の `change_count:A:N` を足した値に等しい。

### 6.3 条件

`<番地> <畳み方> when <番地> <比べ方> <値>` と書く。`when` の前が数える対象、`when` のあとが条件である。

- 条件の番地は `0x80`〜`0xFF`、比べ方は `==`・`!=`・`<`・`<=`・`>`・`>=`、値は 10 進の 0〜255 である（先頭の 0 を許す）。条件は 1 つだけ書ける。
- 条件の番地は、数える対象の番地と同じでもよい。
- `_count` の語は、遷移を見たフレームで、同じフレームに読んだ条件の番地の値が条件を満たすときだけ足す。
- `stay_steps:N` は、step の終わりに、その step の最後のフレームで読んだ条件の番地の値が条件を満たすときだけ足す。
- コマンドラインから定義を渡すときは、`<` と `>` をシェルが解釈しないように、引数を引用符で囲む。設定ファイルでは、値の中の `<`・`>`・`==` はそのまま書ける。

### 6.4 値なし

`first_seen_steps:N` が値なしのとき、出口は次のとおりに表す。

| 出口 | 表し方 |
|---|---|
| Step の結果の鍵 `ram_metric.[n]`、Evaluation Trace の列 | NaN。実ゲームの終わりでも NaN を返す |
| ゲームごとの記録 | `null`。記録は、鍵が返した NaN を `null` と書く（P38） |
| グラフの集約（`mean.`・`max.`） | NaN を分母から外す（今の集約の決まりのまま） |
| ゲーム完了のログ行、オーバーレイ | 省く |
| 補助データの `ram_metric` | その要素を NaN にする |

### 6.5 例

```
AtariEnv.ram_metric.[montezuma_revenge].[room_last]    ?= 0x83 last_seen
AtariEnv.ram_metric.[montezuma_revenge].[room22_stay]  ?= 0x83 stay_steps:22
AtariEnv.ram_metric.[montezuma_revenge].[room22_lost]  ?= 0xBA dec_count when 0x83 == 22
AtariEnv.ram_metric.[montezuma_revenge].[room06_kill]  ?= 0xC1 bit_fall_count:32 when 0x83 == 6
AtariEnv.ram_metric.[montezuma_revenge].[room23_first] ?= 0x83 first_seen_steps:23
AtariEnv.ram_metric.[montezuma_revenge].[room22_from21] ?= 0x83 change_count:21:22
```

最後の行（`room22_from21`）は `change_count:A:B` の書き方の例で、本書では Atari.txt に入れない（D8）。

部屋 1 から始め、step 300 で部屋 2 に入り、step 500 で部屋 2 の中で命を 1 つ失い、step 1,000 で打ち切られたゲームでは、`room_last` が 2、`room01_stay` が 299、`room02_stay` が 701、`room02_lost` が 1、`room01_first` が 0、`room02_first` が 300、`room23_first` が値なしになる。`0x83 change_count:1:2` を定義していれば、1 になる。ログ行とオーバーレイは、`room22_stay`（0）、`room22_from21`（0）、`room23_first`（値なし）を省き、`room_last=2` は出す。0 を出すか省くかは値だけでは決まらず、語の族で決まる（到達値の語の 0 は出す）。

このゲームが、打ち切りでなくゲームオーバーで終わっていたら、最後の命を失った部屋は、どの `roomNN_lost` にも入らない。残機の番地が、最後の命を失うときには減らないためである（P41）。その部屋は、ゲームオーバーで終わった行の `room_last` で読む。

## 7. 実装契約

### 7.1 設定と失敗の扱い

定義の値（`AtariEnv.ram_metric.[game].[label]` の値）を空白で語に分け、次の表を上から順に当てて、最初に当たった行で扱う。どの行も、設定を読むとき（ROM を読む前）に判定する。

| 順 | 当たる条件 | 扱い |
|---|---|---|
| 1 | 語の数が 2 でも 6 でもない（空の値を含む） | ERROR（E1） |
| 2 | 1 語目が `0x` と 16 進 2 桁の形でない | ERROR（E1） |
| 3 | 1 語目の番地が `0x80` 未満 | ERROR（今の `has invalid address` の文のまま） |
| 4 | 2 語目が、12 語のどの形でもない。引数の無い語（`max_seen`・`min_seen`・`distinct_seen`・`last_seen`・`inc_count`・`dec_count`）は、2 語目の全体が名前に等しいことを形とする。引数つきの語（残りの 6 語）は、2 語目が「名前と `:`」で始まることを形とする。知らない名前のほか、`:` の無い `stay_steps` と、`:` を付けた `last_seen:3` が当たる | ERROR（E7。今の `has invalid reducer` の文で、一覧が 12 語になる） |
| 5 | 2 語目が引数つきの語で、`:` のあとの引数が、その語の形でない（空の引数を含む）。`reach_count`・`stay_steps`・`first_seen_steps` の形は、数字だけの 10 進の 0〜255 である。`bit_rise_count`・`bit_fall_count` の形は、今のまま（10 進の 1〜255 か、`0x` と 16 進 2 桁の `0x01`〜`0xFF`）である。`change_count` の形は、`A:B`（A と B は、それぞれ数字だけの 10 進の 0〜255）で、A と B が違うことである | ERROR（`reach_count`・`stay_steps`・`first_seen_steps` は E8、`bit_rise_count`・`bit_fall_count` は E9、`change_count` は E6） |
| 6 | 語の数が 2 | 受け付ける（条件なし） |
| 7 | 3 語目が `when` でない | ERROR（E1） |
| 8 | 2 語目が、条件を付けられる語でない | ERROR（E2） |
| 9 | 4 語目が `0x` と 16 進 2 桁の形でない、または `0x80` 未満 | ERROR（E3） |
| 10 | 5 語目が 6 つの比べ方のどれでもない | ERROR（E4） |
| 11 | 6 語目が、数字だけの 10 進の 0〜255 でない | ERROR（E5） |
| 12 | 上のどれにも当たらない | 受け付ける（条件つき） |

ERROR の文は次のとおりにする（`<key>` は設定キー、`<value>` は書かれた値、`<reducer>` は 2 語目の全体）。

| 記号 | 文 |
|---|---|
| E1 | `<key> must be '<0x80..0xFF> <reducer>' or '<0x80..0xFF> <reducer> when <0x80..0xFF> <op> <0..255>', but was '<value>'.` |
| E2 | `<key> has condition on reducer '<reducer>' in '<value>'; expected a counting reducer: inc_count, dec_count, reach_count:N, bit_rise_count:MASK, bit_fall_count:MASK, stay_steps:N, or change_count:A:B.` |
| E3 | `<key> has invalid condition address '<text>' in '<value>'; expected 0x80..0xFF.` |
| E4 | `<key> has invalid condition operator '<text>' in '<value>'; expected ==, !=, <, <=, >, or >=.` |
| E5 | `<key> has invalid condition value '<text>' in '<value>'; expected 0..255.` |
| E6 | `<key> has invalid reducer '<reducer>' in '<value>'; expected change_count:A:B with A and B in 0..255 and A != B.` |
| E7 | `<key> has invalid reducer '<reducer>' in '<value>'; expected max_seen, min_seen, distinct_seen, inc_count, dec_count, reach_count:N, bit_rise_count:MASK, bit_fall_count:MASK, last_seen, stay_steps:N, first_seen_steps:N, or change_count:A:B.`（今の文の一覧のあとに、新しい 4 語をこの順で足す） |
| E8 | `<key> has invalid reducer '<reducer>' in '<value>'; expected <name>:N with N in 0..255.`（`<name>` は、`reach_count`・`stay_steps`・`first_seen_steps` のうち、書かれた語。今の `reach_count:N` の文と同じ形） |
| E9 | `<key> has invalid reducer '<reducer>' in '<value>'; expected <name>:MASK with MASK in 1..255 or 0x01..0xFF.`（`<name>` は、`bit_rise_count`・`bit_fall_count` のうち、書かれた語。今の文のまま） |

`.metrics` の行の読み取りと、評価側の上書きを読まない決まり（[220 §4.9](../design/220_atari_env.jp.md)）は変えない。新しい語と条件は定義の値の中で閉じ、番号に結ぶ行と評価側の扱いには及ばないためである。

### 7.2 値の出口

| 出口 | 変えること |
|---|---|
| Step の結果の鍵 | `game_len` をやめ、`game_steps`・`last_reward_steps`・`since_reward_steps` に答える（§6.1）。`game_len` は未知の鍵になる。`ram_metric.[n]` は、`first_seen_steps:N` が値なしのとき、実ゲームの終わりでも NaN を返す。番号なしの `ram_metric` は、番号つきの定義が 1 本のゲームでも未知の鍵にし、補助データの値を返さない |
| 補助データ | 鍵 `game_len` を `game_steps` に改める。鍵 `ram_metric.<ラベル>` をやめ、鍵 `ram_metric` の tensor 1 本にする。`last_reward_steps` と `since_reward_steps` は載せない |
| ゲーム完了のログ行 | `Game over. game_score=6500 game_steps=4123 game_frames=16492 episode_count=12 last_reward_steps=1803 since_reward_steps=2320 ram_metric: room_max=22 ...` の形にする。` ram_metric:` のあとは、D11 で出す定義だけを、番号の順に ` ラベル=値` で並べる。出す定義が無ければ ` ram_metric:` も出さない |
| オーバーレイ | `Game step:` の値は補助データの `game_steps` から読む。`RAM:` のあとは、補助データの `ram_metric` の要素のうち NaN でないものを、仕様のラベルの順（番号の順）に ` ラベル=値` で並べる。全部が NaN なら `RAM:` も出さない |
| Evaluation Trace のダンプ | INFO の 1 行で、Step の結果の補助データのうち、仕様の `aux_spec` が要素のラベルを宣言した鍵を、要素ごとに ` step_result.aux.<鍵>.<ラベル>=値` で、仕様のラベルの順に並べる。NaN の要素は省き、全部が NaN なら、その鍵の項目を出さない。宣言と実データの照らし方は、下の「宣言を読む側の扱い」による。宣言の無い鍵と、ラベルの無い宣言の鍵は、開く名前が無いので、今のまま（要素が 1 つなら値、それ以外は形・型・device）にする。VERBOSE の出力は変えない。tensor の全要素を出す出口なので、NaN の要素もそのまま出す |

補助データの `ram_metric` は次のとおりにする。

- 要素の数は、現在のゲームの番号つきの定義の数である。並びは番号の小さい順である。
- 値は float32 で、D11 で出す定義はその値、出さない定義は NaN である。出す・出さないは Env が決め、ゲーム完了のログ行と同じ判定を使う。
- 作る時点は今と同じ（命を失ったあとの NOOP の前）である。
- 番号つきの定義が無いゲームでは、補助データにも仕様にも `ram_metric` を載せない。
- 補助データの `ram_metric` は表示のための出口である。値を読む口は、Step の結果の鍵 `ram_metric.[n]` である。
- AtariEnv が Step のたびに行う領域の確保の回数は、定義の数によらない（D22）。補助データの tensor 1 本と、Step の結果が `ram_metric.[n]` に答えるための値の並びを含めて、決まった回数にする。

AtariEnv の仕様は、`aux_spec` の鍵 `ram_metric` に、形（要素の数）、float32、要素のラベル（定義のラベルを番号の順に並べたもの）を宣言する。AtariEnv は、Reset の結果と Step の結果のどちらの補助データにも、鍵 `ram_metric` を載せる（今の `ram_metric.<ラベル>` と同じ。[AtariEnv.cpp:852](../../src/env/atari/src/AtariEnv.cpp#L852)・[AtariEnv.cpp:906](../../src/env/atari/src/AtariEnv.cpp#L906)）。

**宣言を読む側の扱い。** Evaluation Trace のダンプは、補助データのまとまりの鍵ごとに、次の表を上から順に当てて、最初に当たった行で扱う。

| 順 | 当たる条件 | 扱い |
|---|---|---|
| 1 | 鍵の tensor が未定義である（鍵はあるが、中身の無い tensor。宣言の有無によらない） | 今のまま、`<鍵>=undefined` と出す（[gui.cpp:715-721](../../src/core/base/src/gui.cpp#L715)）。例外にしない |
| 2 | 鍵が仕様の `aux_spec` に無い。または、その鍵の宣言に要素のラベルが無い | 今のまま出す（要素が 1 つなら値、それ以外は形・型・device）。要素の数は照らさない |
| 3 | tensor の、平らに並べた要素の数が、宣言のラベルの数と違う | 例外で止める。Env が宣言を守っていない |
| 4 | 上のどれにも当たらない | 平らに並べた要素を、ラベルの順に開く。NaN の要素は省く |

- 宣言した鍵が補助データのまとまりに無いときは、鍵を回しても当たらないので、その鍵の項目は出ない。例外にしない。鍵があって tensor が未定義のとき（行 1）は、これと違い、`undefined` の項目が出る。未定義の tensor には要素も形も無く、ラベルと照らせないので、宣言があっても今の出力のままにする。補助データは lane ごとに複数のまとまりで返ることがあり、宣言した鍵を持たないまとまりや、空の一覧がある（[AtariView.cpp:229-230](../../src/env/atari/src/AtariView.cpp#L229)）。
- 照らすのは、要素の数とラベルの数だけである。宣言の形の次元（`[4]` か `[2, 2]` か）は、読む側も基盤も照らさない。要素のラベルは、平らに並べた要素に 1 つずつ対応する決まりである（[common.hpp:119](../../src/core/base/include/anet/common.hpp#L119)）。
- AtariView は、仕様のラベルを最初に 1 度読んで持つ。補助データの先頭のまとまりに鍵 `ram_metric` が無いとき（補助データの一覧が空のときを含む）と、鍵があって tensor が未定義のときは、`RAM:` を出さない。それ以外で、平らに並べた要素の数がラベルの数と違うときは、例外で止める。

### 7.3 公開ヘッダ

[anet/rl.hpp](../../src/core/base/include/anet/rl.hpp) の `EnvSpec` に、欄 `aux_spec` を足す（草案は §9.2）。

- 補助データの鍵ごとに、形・型・要素のラベルを宣言する。宣言の書き方は、観測の仕様（`obs_spec`）と同じである。
- Env は、ラベルを宣言した鍵の tensor を補助データに載せるとき、いつも、宣言したラベルの数の要素を、宣言した並びで載せる。その鍵を載せない結果があってもよい（読む側は、鍵が無ければ出さない。§7.2）。宣言しない鍵は、仕様に載せない。宣言は、Env が任意に行う。今ある Env は、AtariEnv を除いて、何も宣言しない。
- 仕様どうしの比較（`CheckSameStateActionSpec`）には入れない。仕様の JSON（`ToJson`）には、宣言が無いときも、空の対応として出す。
- 基盤は、補助データが宣言どおりかを step のたびには検査しない。宣言を読む側（画面とダンプ）が、読むときに、要素の数をラベルの数と照らす（§7.2 の「宣言を読む側の扱い」）。

[anet/gui.hpp](../../src/core/base/include/anet/gui.hpp) の `TraceDumpFormatter::FormatInfo` は、行動の仕様の代わりに、Env の仕様を受け取る（宣言の形の草案は §9.2）。行動の名前は仕様の `action_spec` から、補助データの要素のラベルは `aux_spec` から読む。呼ぶ側（EvalTracePanel）は、持っている Env の仕様を渡す。`FormatVerbose` は、仕様を使わないので変えない。

### 7.4 Atari.txt に入れる行

**Montezuma の定義（98 本）。** 今の定義（1431〜1470 行）のあとに足す。

```
AtariEnv.ram_metric.[montezuma_revenge].[room_last] ?= 0x83 last_seen
AtariEnv.ram_metric.[montezuma_revenge].[x_last] ?= 0xAA last_seen
AtariEnv.ram_metric.[montezuma_revenge].[room00_stay] ?= 0x83 stay_steps:0
AtariEnv.ram_metric.[montezuma_revenge].[room00_lost] ?= 0xBA dec_count when 0x83 == 0
AtariEnv.ram_metric.[montezuma_revenge].[room00_kill] ?= 0xC1 bit_fall_count:32 when 0x83 == 0
AtariEnv.ram_metric.[montezuma_revenge].[room00_first] ?= 0x83 first_seen_steps:0
```

`roomNN_stay`・`roomNN_lost`・`roomNN_kill`・`roomNN_first` は、NN が `00`〜`23` の 24 行ずつで、引数と条件の値は部屋番号（先頭の 0 を付けない 10 進）である。

`.metrics` の行（1471 行）の末尾に、`14:room_last 15:x_last`、`200:room00_stay`〜`223:room23_stay`、`300:room00_lost`〜`323:room23_lost`、`400:room00_kill`〜`423:room23_kill`、`500:room00_first`〜`523:room23_first` を足す。番号つきの定義は 135 本になる。`change_count:A:B` を使う定義は、本書では入れない（D8）。

**ゲームごとの記録（5 本。1535〜1539 行）。** どの行も同じに直す。

- `game_len` を `game_steps` に改める。
- `game_frames` の直後に `last_reward_steps since_reward_steps` を足す。
- `ram_metric.[13]` の直後に `ram_metric.[14] ram_metric.[15]` を足す。
- `ram_metric.[123]` の直後に、`ram_metric.[200]`〜`ram_metric.[223]`、`ram_metric.[300]`〜`ram_metric.[323]`、`ram_metric.[400]`〜`ram_metric.[423]`、`ram_metric.[500]`〜`ram_metric.[523]` を、この順に足す。

**グラフ。** 値の鍵 `mean.game_len`・`max.game_len` を書く 13 行（§2.6）は、鍵だけを `mean.game_steps`・`max.game_steps` に改め、tag の名前は変えない。1528 行のコメントの `game_len` も改める。次の 5 行を、`M1` の同じ群の並びに足す。

```
M1.[42_env/25_since_reward_steps_mean]     = $env_step mean.since_reward_steps @episode_end $exp_step
M1.[42_env/26_since_reward_steps_mean_ema] = $env_step mean.since_reward_steps @episode_end $exp_step $ema ema_alpha:0.001
M1.[42_env/27_since_reward_steps_max]      = $env_step max.since_reward_steps  @episode_end $exp_step
M1.[53_evalg/25_since_reward_steps_mean]   = $eval.[greedy] @session_end $env mean.since_reward_steps
M1.[53_evalg/27_since_reward_steps_max]    = $eval.[greedy] @session_end $env max.since_reward_steps
```

`M1` は、どの Atari の Run の連鎖にも入っている（1531 行）ので、5 本はどの Atari の Run にも出る。基準の比較に使う今の tag は変わらない。

**Evaluation Trace の列。** 1724〜1725 行のあとに、どのゲームにも出る列を 1 本足す。

```
app.eval_trace_panel.columns.[320] = $env_step since_reward_steps
```

Montezuma の列は、新しい Run プロファイルに置く。

```
run.@montezuma_columns : app.eval_trace_panel.columns.[330] = $env_step ram_metric.[14] label:room
run.@montezuma_columns : app.eval_trace_panel.columns.[340] = $env_step ram_metric.[15] label:x
```

Montezuma を画面つきで走らせるときに、連鎖に `run.@montezuma_columns` を足して使う（`run.$=...>run.@rnd>run.@montezuma_columns`）。bat の行は、次に Montezuma の Run を並べるときに足す。済んだ Run の行は書き換えない。

### 7.5 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| `RamMetricReducer` | 変更 | 畳み方の種別。`LastSeen`・`StaySteps`・`FirstSeenSteps`・`ChangeCount` を足す | AtariEnv |
| `RamMetricComparison` | 新規 | 条件の比べ方（6 つ）の種別 | AtariEnv |
| `RamMetricDefinition` | 変更 | 定義 1 行の番地・畳み方・引数（`change_count` は 2 つ）。条件（番地・比べ方・値）を、あれば持つ | AtariEnv |
| `RamMetricState` | 変更 | 1 ゲームの畳み込みの状態。条件の番地の値、step の終わりの数え、値なしの状態を持ち、ログと画面に出すかどうかを答える | AtariEnv |
| `AtariEnvConfig` | 変更 | Atari の設定の読み取り。条件つきの定義と新しい 4 語を読み、§7.1 の表で検証する | AtariEnv |
| `AtariEnv` | 変更 | ゲームの長さを `game_steps` の名前で持ち、最後の報酬の時点を持つ。step の終わりを RAM の状態に知らせる。補助データの `ram_metric` を 1 本で作り、仕様に宣言する。Step のたびの確保を、定義の数に比例させない。ログ行を §7.2 の形にする | AtariEnv |
| `AtariStepResult` | 変更 | 鍵 `game_steps`・`last_reward_steps`・`since_reward_steps` に答える。`ram_metric.[n]` の値なしを NaN で返す。番号なしの `ram_metric` には答えない | AtariEnv |
| `AtariViewData` | 変更 | 画面へ渡す値。長さを `game_steps` の名前で持ち、RAM の値を、ラベルと値の組の並び（番号の順、出すものだけ）で持つ | AtariView |
| `AtariView` | 変更 | 仕様のラベルを最初に 1 度読み、補助データの `ram_metric` から、NaN でない要素を取り出す | AtariView |
| `AtariPanel` | 変更 | オーバーレイを §7.2 の形で出す | AtariView |
| `EnvSpec` | 変更 | Env の仕様。補助データの鍵の仕様 `aux_spec` を持ち、JSON に出す | rl |
| `TraceDumpFormatter` | 変更 | Evaluation Trace の行の通知を、ダンプの文字列にする。Env の仕様を受け取り、ラベルを宣言した補助データの鍵を、要素ごとに開く | gui |
| `EvalTracePanel` | 変更 | ダンプに、持っている Env の仕様を渡す | EvalTracePanel |

### 7.6 移行対象

| 種類 | 対象 | 直すこと |
|---|---|---|
| コード | [AtariEnv.hpp](../../src/env/atari/src/AtariEnv.hpp)・[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp) | §7.5 のとおり。`game_len` の名前（鍵 3 行とメンバ）を `game_steps` に改める |
| コード | [AtariView.hpp](../../src/env/atari/src/AtariView.hpp)・[AtariView.cpp](../../src/env/atari/src/AtariView.cpp) | §7.5 のとおり |
| コード | [rl.hpp](../../src/core/base/include/anet/rl.hpp)・[rl.cpp](../../src/core/base/src/rl.cpp) | `EnvSpec` に `aux_spec` を足し、JSON に出す |
| コード | [gui.hpp](../../src/core/base/include/anet/gui.hpp)・[gui.cpp](../../src/core/base/src/gui.cpp) | `TraceDumpFormatter::FormatInfo` の引数を Env の仕様に替え、§7.2 のとおりに開く |
| コード | [EvalTracePanel.cpp](../../src/apps/runner/src/EvalTracePanel.cpp) | ダンプの呼び出し（522 行）で、Env の仕様を渡す |
| テスト | [AtariEnv_test.cpp](../../src/env/atari/src/AtariEnv_test.cpp) | 補助データの `ram_metric.<ラベル>` を読むテスト（622〜635・1008・1035〜1041・1759 行）を、1 本の tensor と仕様のラベルを読む形に直す。ログ行の文を比べるテスト（946・951・1303・1315・1590・1717 行）を §7.2 の形に直す。畳み方の一覧の文を照らすテスト（741〜744 行）を 12 語に直す。`game_len` を読む 5 行を `game_steps` に直す。新しい語・条件・値なし・§7.1 の表の各行のテストを足す |
| テスト | [gui_test.cpp](../../src/core/base/src/gui_test.cpp) | `FormatInfo` を呼ぶ 2 か所（225・240 行）を、Env の仕様を渡す形に直す。ラベルを宣言した鍵を開くテストを足す（§8 の 19） |
| テスト | [inspect_run_test.py](../../apps/tools/inspect_run_test.py)（14 行）、[MetricsIngestorIntegrationTest.java](../../src/apps/metrics-viewer/src/test/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestorIntegrationTest.java)（3 行） | 鍵の例として書いた `game_len` を `game_steps` に改める |
| 設定 | [Atari.txt](../../apps/runner/config/Atari.txt) | §7.4 のとおり |
| 設計文書 | [220_atari_env.jp.md](../design/220_atari_env.jp.md) | §4.7 の表（`game_steps`・`last_reward_steps`・`since_reward_steps` の行、ログ行の形と省き方）、§4.9（畳み方 12 語、条件、値なし、Montezuma の表と番号 14・15・200〜523 の説明、最後の命を失った部屋は `roomNN_lost` に入らず `room_last` で読むこと、補助データの 1 本の tensor と仕様の宣言、ダンプでの出方）、§5.1（オーバーレイの並びと省き方）を直す |
| 設計文書 | [120_environments.jp.md](../design/120_environments.jp.md) | §2.1 の `EnvSpec` の箇条に `aux_spec` を足す |
| 設計文書 | [140_observability.jp.md](../design/140_observability.jp.md) | 記録の例の `game_len`（351・359 行）を `game_steps` に改める |
| 設計文書 | [160_applications_and_tools.jp.md](../design/160_applications_and_tools.jp.md) | §3.4 のダンプの説明（142 行）に、仕様がラベルを宣言した補助データの鍵は要素ごとに開き、NaN の要素を省くことを足す |
| 用語集 | [CONTEXT.md](../../CONTEXT.md) | 「RAM 定義」「畳み方」を直し、「エピソード長」の `_Avoid_` の `game_len` を `game_steps` に改める（本書の起草で直した） |
| 設計判断の記録 | [ADR 0104](../adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md)・[ADR 0105](../adr/0105-aux-data-element-labels-are-declared-in-envspec.md) を起こし、[ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md) の先頭に注記を足す | 本書の起草で行った |

次のものは直さない。

- 過去の記録（[docs/experiments](../experiments)、[docs/memo](.)、過去の Run の成果物）と、§2.6 の「残す」の 15 ファイル、本書の wiki のサマリ。
- グラフの tag の名前に `game_len` を含むもの（§2.6 の末尾）。RFD0108 の振り直しで改める。
- 設計文書の英訳（`*.en.md`）。英訳の工程が、日本語版から作り直す。
- 拡張点の表（[010 §4.3](../design/010_framework_overview.jp.md)）。interface・部品・登録口を足さない。Env の拡張点が返す `EnvSpec` に、任意の欄が 1 つ増えるだけである。
- [CHANGELOG.md](../../CHANGELOG.md)。リリースの前にまとめて更新する決まりである。
- bat（[apps/11_batch_run.bat](../../apps/11_batch_run.bat) など）。済んだ Run の行は記録である。
- 利用者向けの手引き（[020](../design/020_user_guide_run.jp.md) の Evaluation Trace のダンプの説明）。ダンプを「列値と通知の概要」と書いていて、項目の形を書いていない。

互換の仕組み（旧い鍵の別名、旧い補助データの鍵の並行出力、読み替え）は足さない。ファイルの置き場は変えない（RFD レビュー観点の項番 42 には当たらない）。新しい種類の Markdown は起こさない（項番 44 には当たらない）。

### 7.7 実装の順序

実装は段階に分けない。コード・テスト・設定・設計文書を 1 つの変更で入れる。設定（§7.4）は新しい語と鍵を使うので、コードと別の時機に入れると、どちらかの exe が止まる（P5）。

Atari.txt を変える前に、古い exe で走っている bat の並びが無いことを確かめる（D9）。走っている並びがあれば、その並びが終わるか、exe をそろえて起動し直すまで、変更を作業ツリーに入れない。

同じ箇所を触る、まだ実装していない RFD との順序は次のとおりである。

| RFD | 触る箇所 | 順序の扱い |
|---|---|---|
| [RFD0081](0081_evalpanel_episode_trace_10rfd.md)（EvalPanel のエピソードの記録） | ログ行の `game_len=` と、記録の行 `game_score game_len game_frames hns57` を本文に書く | 本書が先なら、RFD0081 を実装するときに `game_steps` に読み替える。RFD0081 が先なら、その実装が足した行を本書の移行対象に加える |
| [RFD0108](0108_metrics_tag_numbering_10rfd.md)（tag の番号。暫定） | Atari.txt のグラフの tag | 本書が先である。振り直しのときに、`game_len` を含む tag の名前を `game_steps` に改め、本書が足した 25〜27 の tag を番号の表に入れる |
| [RFD0218](0218_top_episode_shorter_on_tie_10rfd.md)（同じ点なら短いエピソード） | 受入 10 が、学習側の `Game over` の行の `game_len` を読む。成功の測り方が、`ram_metric.[121]`・`ram_metric.[122]` を読む。コードと設定は重ならない | 本書が先なら、RFD0218 の受入 10 の `game_len` を `game_steps` に読み替える（RFD0218 の §12 も同じ扱いを書いている）。RFD0218 が先なら、読み替えは要らない。番号 121・122 は変わらない |
| [RFD0118](0118_atari_run_profile_flatten_10rfd.md)（Atari の Run プロファイルの整理。暫定） | Atari.txt の Run プロファイル | 本書が先なら、`run.@montezuma_columns` が整理の対象に加わる。RFD0118 が先なら、本書のプロファイルを、整理のあとの決まりに合わせて置く |
| [RFD0184](0184_eval_session_step_trace_10rfd.md)（評価の step の記録） | Evaluation Trace の列の宣言を読む | 衝突しない。本書の列（320・330・340）は、今の宣言の書式のまま足す |
| [RFD0170](0170_nn_trace_capture_unification_10rfd.md)（nn_trace を、要求した step だけ作る） | Evaluation Trace のダンプの `action_info.aux.` の項目 | 衝突しない。本書が変えるのは、`step_result.aux.` のうち仕様が宣言した鍵の出し方と、口の引数である。どちらが先でも、あとの実装が、そのときの口に合わせる |
| [RFD0159](0159_input_mapping_joystick_10rfd.md)・[RFD0160](0160_input_target_train_forced_action_10rfd.md) | AtariEnv.cpp の行動の別名の表 | 同じファイルだが別の関数である。どちらが先でもよい |

## 8. 成功の測り方と受入

成功は、Montezuma の Run のゲームごとの記録から、止まり方を次のとおりに読めることで測る。

- 最後の報酬のあとの居座りが、`since_reward_steps` の値として読める。報酬が 1 度も出ないゲームではゲームの長さになるので、得点（`game_score`）とあわせて読む。
- 居座った部屋が、`roomNN_stay` の割合と `room_last` から読める。
- 命を失った部屋と剣で倒した部屋が、`roomNN_lost` と `roomNN_kill` から読める。ゲームオーバーで終わったゲームの最後の命は、`room_last` で読む（D10）。
- 部屋に入った側（K7）は、Montezuma の定義を先に送ったので、本書の Run では読まない。先に送る理由は、実験の結果が要るためである（部屋が変わるフレームでの、部屋の番地の変わり方。P35 の後半）。足す条件は §11 の U1 に書いた。数える語（`change_count:A:B`）の働きは、テストで確かめる（受入 17）。

受入は次のとおりである。1〜12・17・18 は Atari の Env のテスト（`anet-env-atari-test`）、19 は基盤のテスト（`anet-core-base-test`）、13 は検索、14〜16 は人が Run を起動して確かめる。

1. 新しい 4 語と条件つきの定義を受け付ける。`0x83 last_seen`、`0x83 stay_steps:22`、`0x83 first_seen_steps:0`、`0x83 change_count:21:22`、`0xBA dec_count when 0x83 == 22`、`0x83 reach_count:22 when 0xAA < 80`、`0x83 stay_steps:2 when 0xC1 != 0`、`0x83 change_count:21:22 when 0xBA >= 1` を書いた設定で、Env を作れる。
2. §7.1 の表の ERROR の行（1〜5・7〜11）のそれぞれに、その行だけに当たる値を書いた設定で、作るときに例外が出て、文が表のとおりである。行 4（E7）は、知らない名前（`unknown`）、`:` の無い引数つきの語（`stay_steps`・`first_seen_steps`・`change_count`）、`:` を付けた引数の無い語（`last_seen:3`）のそれぞれで確かめる。行 5 の E8 は、空の引数（`stay_steps:`）、値域の外（`stay_steps:256`）、数字でない引数（`first_seen_steps:x`）のそれぞれで確かめる。E2 は、到達値の 4 語と `first_seen_steps:N` のそれぞれで確かめる。E6 は、引数が 1 つ（`change_count:21`）、3 つ（`change_count:1:2:3`）、値域の外（`change_count:21:256`）、A と B が同じ（`change_count:22:22`）のそれぞれで確かめる。
3. `last_seen` が、値の列 `5, 5, 7, 3` に対して、始めに 5、最後に 3 を返す。
4. `stay_steps:N` が、step の終わりの値だけを数える。1 step の 4 フレームの値が `1, 2, 2, 1` のとき、`stay_steps:1` が 1 増え、`stay_steps:2` は増えない。step に属さないフレームでは増えない。
5. `first_seen_steps:N` が、始めの値が N なら 0、step 3 の中のフレームで初めて N になれば 3、step 3 を終えたあとの step に属さないフレームで初めて N になれば 3、一度も N にならなければ値なしを返す。値が決まったあとに N から離れてまた N になっても、値は変わらない。
6. 条件つきの `dec_count` が、条件の番地の値が条件を満たすフレームの遷移だけを数える。条件つきの `stay_steps:N` が、step の終わりに条件を満たす step だけを数える。
7. 今ある 8 語のテスト（`[ram_metric]`）が、値の期待を変えずに通る。変えるのは、畳み方の一覧の文を照らす行（12 語になる）と、補助データとログ行を読む行（§7.6）だけである。
8. Step の結果の鍵 `game_steps`・`last_reward_steps`・`since_reward_steps` が、§6.1 の表のとおりに返る。報酬が 1 度も出ないゲームで `last_reward_steps` が 0、`since_reward_steps` が `game_steps` に等しい。命だけを失った終わりで 3 つとも NaN になる。
9. 実ゲームの終わりの Step の結果で、`first_seen_steps:N` が値なしの番号の `ram_metric.[n]` が NaN になり、値がある番号は値を返す。
10. ゲーム完了のログ行が §7.2 の形である。数える語が 0 の定義と値なしの定義がログ行に無く、到達値の語の定義は値が 0 でもある。出す定義が無いゲームでは ` ram_metric:` が無い。
11. 仕様の `aux_spec` の鍵 `ram_metric` のラベルが、定義の番号の順である。補助データの `ram_metric` が、その数の要素を持つ float32 の tensor で、出さない定義の要素が NaN である。補助データに `ram_metric.` で始まる鍵が無い。番号つきの定義が無いゲームでは、仕様にも補助データにも `ram_metric` が無い。
12. 仕様の JSON に `aux_spec` があり、宣言の無い Env では空の対応である。`aux_spec` だけが違う 2 つの仕様で、`CheckSameStateActionSpec` が通る。
13. `git grep --untracked -n "game_len" -- src/env/atari` が 0 行である。`git grep --untracked -n -E '(^|[^0-9A-Za-z_])game_len([^0-9A-Za-z_]|$)'` をリポジトリ全体（追跡していないファイルを含む）にかけ、当たるファイルが、[docs/experiments](../experiments)、[docs/memo](.)、§2.6 の「残す」の 15 ファイル、本書の wiki のサマリのどれかである。
14. Montezuma の tmp の Run（学習つき）を、コマンドラインで `E1.game=montezuma_revenge` と tmp の Run 名（`app.run_name` に `_tmp_` を含む名前）だけを渡し、ほかは [Atari.txt](../../apps/runner/config/Atari.txt) の既定のまま起動して、学習側のゲームが 1 回以上終わるまで走らせる（数分の見込み。終わっていなければ、終わるまで延ばす）。既定の連鎖では、学習側の Env の `episodic_life` が false である（[Atari.txt:149](../../apps/runner/config/Atari.txt#L149) の `AtariEnv.@v5_noop30` と、1369 行。Run フォルダの設定の dump で確かめる）。そのため、ゲームごとの記録（`42_env/episode`）の行は、どれも実ゲームの終わりで、値なしにならない。その行に、`game_steps`・`last_reward_steps`・`since_reward_steps` と、`ram_metric.[14]`・`ram_metric.[200]`〜`ram_metric.[223]` がある。どの行でも、`ram_metric.[200]`〜`ram_metric.[223]` の和が `game_steps` に等しい。Run のログに、`game_steps=` と `since_reward_steps=` を持つゲーム完了の行がある。グラフに `42_env/25_since_reward_steps_mean` が出る。
15. 性能を、2 つの群で比べる。変更前の群は、実装を始める時点の HEAD から build した exe と、変更前の Atari.txt（定義は 37 本）である。変更後の群は、変更後の exe と Atari.txt（定義は 135 本）である。どの Run も、Montezuma の tmp の Run（学習つき。`E1.game=montezuma_revenge`、Runner は既定の pipeline、ほかの設定と seed は同じ）で、プロファイルの区間を記録できる build にして Tracy をつなぎ、exp step が 300,000 を超えるまで走らせる（`ThreadPoolDiscreteEnv::Step` の呼び出しは、lane が 128 本なら約 2,300 回になる）。2 つの群を交互に、群ごとに 3 本以上走らせる。Run ごとの値は、その Run の `ThreadPoolDiscreteEnv::Step` の区間の全部の呼び出しの、1 回あたりの時間の中央値とする（Tracy の Find zone で読む。起動直後の呼び出しも除かない）。この区間の置き場は 1 か所（[env.cpp:891-893](../../src/core/base/src/env.cpp#L891)）なので、評価側の Env が同じクラスを使うときは、その Step も同じ区間に記録される。呼び出し元では分けず、全部を数える（2 つの群は、評価の設定も同じである）。群の値は、その群の Run ごとの値の中央値とする。変更後の群の値が、変更前の群の値の 1.03 倍以下である。
16. 画面で確かめる。下の (a) と (c) のどちらの起動でも、評価は自動では始まらず、起動のときに出る画面は学習側だけである（[Atari.txt:1701](../../apps/runner/config/Atari.txt#L1701) の `app.online.eval_panel.auto_start = false` と、[common.txt:115](../../apps/runner/config/common.txt#L115) の `app.main_view ?= train`）。ウィンドウが出たら、`View > Evaluation View` で評価の画面を出し、`View > Evaluation Trace` で Evaluation Trace を出してから、`Space` で評価を始める（操作は [020 利用者ガイド](../design/020_user_guide_run.jp.md)による）。Evaluation Trace を先に出すのは、評価の最初の行を表に残すためである。(a) Montezuma を、コマンドラインで `E1.game=montezuma_revenge` を渡し、連鎖の末尾に `run.@montezuma_columns` を足して起動する（`run.$` の値の末尾に `>run.@montezuma_columns` を足した値を渡す。§7.4）。Evaluation Trace に `since_reward_steps`・`room`・`x` の列が出る。評価を始めて最初の行（最初のゲームの最初の step の行。表は新しい順なので、評価を一時停止して表の下端で読む）で、`room` が 1 である。Joe が左右に動いた行で、`x` の値が前の行から変わる。方策が Joe を左右に動かさないときは、`View > Evaluation QValue View` で出る表の行のクリック（強制行動）で、`RIGHT` か `LEFT` を選んで動かす。部屋を移る場面と報酬が出る場面は、この項目では求めない（学習の前の方策では、数分のうちに起きる見込みが無い。読んだ値に置き換わることは受入 3 で、報酬で 0 に戻ることは受入 8 と下の (c) で確かめる）。AtariView のオーバーレイの `RAM:` のあとが番号の順で、何も起きていない定義が並ばない。(b) (a) と同じ起動で、Evaluation Trace の行をダブルクリックして出るログの `Trace dump` の行に、`step_result.aux.ram_metric.room_last=` があり、形だけの項目（`step_result.aux.ram_metric=`）が無い。(c) Breakout を、何も渡さずに既定の連鎖で起動する（既定は `E1.game = breakout`）。Evaluation Trace に `since_reward_steps` の列が出て、`room`・`x` の列が出ない。ブロックを崩して点が入った行を 1 つ選ぶ。その行で `since_reward_steps` が 0 である。同じゲームの中で、その行のあと、次に点が入る行の手前まで（点が入らないままゲームが終わるなら、そのゲームの最後の行まで）、`since_reward_steps` が 1 行ごとに 1 ずつ増える。次に点が入った行と、次のゲームの行は、この照合に入れない。画面の評価の Env は `episodic_life` が false なので（[Atari.txt:1714](../../apps/runner/config/Atari.txt#L1714)）、命を失った行でも値なしにならない。方策が点を取らないときは、学習が進んで点が入るまで評価を続けるか、同じ表の行のクリック（強制行動）で球を打ち返して点を入れる。点が入った行を 1 つも得られないうちは、この項目は済んでいないものとし、通ったと扱わない。
17. `change_count:A:B` が、前のフレームの値が A で今のフレームの値が B の変化だけを数える。値の列 `21, 21, 22, 22, 21, 22` に対して、`change_count:21:22` が 2、`change_count:22:21` が 1 を返す。変化が step の境をまたぐ（前の step の最後のフレームが 21、次の step の最初のフレームが 22）ときも数える。始めの値が 22 のゲームで、`change_count:21:22` は 0 から始まる。条件つきの `change_count` は、変化を見たフレームで条件を満たすときだけ数える。
18. 番号つきの定義が 1 本のゲームで、Step の結果の鍵 `ram_metric`（番号なし）が未知である。
19. Evaluation Trace のダンプの INFO の 1 行で、仕様の `aux_spec` が鍵 `sample` に 3 つのラベル `a`・`b`・`c` を宣言し、補助データの値が 22・NaN・0 のとき、`step_result.aux.sample.a=22` と `step_result.aux.sample.c=0` があり、`step_result.aux.sample.b` の項目が無い。全部が NaN なら、`step_result.aux.sample` で始まる項目が無い。宣言の無い鍵と、ラベルの無い宣言の鍵は、要素が 1 つなら値、2 つ以上なら形が出る。ラベルを宣言した鍵の、平らに並べた要素の数がラベルの数と違うと、例外が出る。形が `[2, 2]` で、ラベルを 4 つ宣言した鍵は、4 つの項目に開く。宣言した鍵が補助データに無いときは、その鍵の項目が無く、例外も出ない。鍵があって tensor が未定義のときは、宣言の無い鍵でも、ラベルを宣言した鍵でも、`step_result.aux.<鍵>=undefined` が出て、例外は出ない。

build と Run の起動は [AGENTS.md](../../AGENTS.md) の決まりに従う。

## 9. グリルの材料

この節は、グリルで出た開発者の発言と AI の案の控えである。決定は §5 に書いた。

### 9.1 開発者の発言と選択（2026-12-05）

- 範囲: 優先度の低い K7・K8 も、仕組みを今回作る（推奨どおり）。
- Atari.txt: 語を足すだけにせず、全部の行を RFD で決めて実装で入れる。
- 別の番地の出来事: 条件を付ける形（`when`）を選んだ（推奨どおり）。
- 滞在の単位: step で数える（推奨どおり）。
- 名前: 「語尾で単語を付ける、game_lenなど？既存も変えて揃えておきたい」。AI は、鍵・ログ行・記録の列・tag の名前をすべて改める案を推したが、開発者は「鍵だけ変え、tag は RFD0108 で」を選んだ。
- Montezuma の定義: 98 本を全部入れる（推奨どおり）。別モデルの検討のあと、部屋の移り方の 4 本を足して 102 本にしたが（§9.5）、残る未決をまとめた問いで開発者がこの 4 本を外し、98 本に戻した（この節の末尾の箇条）。
- ログ行とオーバーレイ: 何も起きていない定義を省く（推奨どおり）。
- 補助データ: AI は最初、値を 1 本の tensor にまとめ、ラベルは画面が設定から読む案を推した。開発者は「Qの優位性はわかるしEvalViewのデモとか考えると負荷は下げたいけど、画面側が設定の.metricsを直接読むのはちょっと危ういと思う。RAMメトリクス値と同じもしくは近い経路でラベルを渡せないかな？ImageClsの時も少し引っかかったんだよね。なんならmap<string, string>も渡せるようにしとく？」と返した（Q は、最初に推した案の記号である）。AI は、ラベルの渡し方を 4 案（仕様に欄を足す、Step の結果に文字列の対応を足す、今の経路で出すものだけ、`info` に入れる）で比べ直し、開発者は「仕様に欄を足す」を選んだ（推奨どおり）。文字列の対応を Step の結果に足す案は、使い手になる RFD が出たときに足すものとして見送った。
- 細部 20 件（条件の書式、条件を付けられる語、判定の時点、記録とグラフの行、ログ行の書式、補助データの形、設計判断の記録、性能の受入など）: 推奨で埋める。
- 残る未決の扱い（自己点検のあと）: AI は、部屋の移り方の定義 4 本を本書で入れ、数え落とさないかを実装のあとの Run で確かめる形（未決のまま残す）を推した。開発者は「定義 4 本を今回は外す」を選んだ。語と書式は本書で作り、定義は確かめてから足す（D8・§11 の U1）。

### 9.2 公開ヘッダの草案

開発者に示して選ばれた草案である。

```cpp
// 環境仕様
struct EnvSpec {
    StateSpec state_spec;
    ActionSpec action_spec;
    std::pair<float, float> reward_range;
    std::map<std::string, std::string> info;

    /// 補助データ（AuxData）の鍵のうち、Env が形と要素のラベルを宣言するものの仕様。
    /// ラベルを宣言した鍵の tensor は、載せるとき、宣言したラベルの数の要素を、宣言した並びで持つ。宣言しない鍵は載せない。
    anet::TensorSpecMap aux_spec;

    void CheckSameStateActionSpec(const EnvSpec& actual) const;
    anet::json ToJson() const;
    std::string ToString() const;
};
```

草案の上で見た点は次のとおりである。型の名前（`aux_spec`）は、同じ struct の `state_spec`・`action_spec` と並ぶ。欄の型は、観測の仕様（`StateSpec` の `obs_spec`）と同じ `TensorSpecMap` で、要素のラベルは `TensorSpec` の `labels` に入る。`AuxData`（鍵から tensor への対応）と `aux_spec`（鍵から tensor の仕様への対応）は、鍵で 1 対 1 に結ばれる。

ダンプの口の草案は次のとおりである。別モデルの検討（§9.5）のあとで AI が書いた。開発者が選んだのは振る舞い（ラベルつきで開く）で、引数の形は起草で足した細部である（§9.3）。

```cpp
/// 行の寿命で保持した通知内容を、明示要求時だけ文字列化する。
class TraceDumpFormatter {
public:
    /// env_spec の action_spec から行動の名前を、aux_spec から補助データの要素のラベルを読む。
    static std::string FormatInfo(const Data& data, const StepTrace& trace,
        std::span<const StepTraceColumnSpec> columns, std::span<const float> displayed_values,
        const EnvSpec& env_spec);
    static std::string FormatVerbose(const Data& data, const StepTrace& trace);
};
```

### 9.3 起草で足した細部

細部の一覧（20 件）に無く、起草で AI が既定を置いたものである。どれも、決定から導けるか、今の形にそろえたものである。

- 出す定義が 1 つも無いとき、ログ行の ` ram_metric:` の見出しと、オーバーレイの `RAM:` も出さない（D11・§7.2）。
- 性能の受入は、`ThreadPoolDiscreteEnv::Step` の区間の時間を Tracy で読んで比べる（D18・§8 の 15）。細部の一覧では「Env の step 時間」とだけ書いていた。起草では Runner の区間 `env_step` としていたが、既定の pipeline の Runner には無いので替えた（§9.5）。
- `aux_spec` は、宣言が無い Env でも、仕様の JSON に空の対応として出す（§7.3）。`info` の出し方にそろえた。
- 基盤は、補助データが宣言どおりかを step のたびには検査せず、読む側が、要素の数をラベルの数と照らす（§7.2・§7.3）。宣言した鍵が補助データに無いときは、項目を出さず、例外にしない。形の次元は照らさない。鍵があって tensor が未定義のときは、宣言の有無によらず、今の出力（`undefined`）のままにする（レビューの指摘で足した。今の出力を変えない側にそろえた）。
- `first_seen_steps:N` が、hard reset のあとの NOOP と FIRE のフレームで初めて N になったときは 0 を返す（§6.2）。「step に属さないフレームでは、その時点の `game_steps`」から導いた。
- Montezuma の bat の行は本書では変えず、次に Montezuma の Run を並べるときに `run.@montezuma_columns` を足す（§7.4）。
- 変わり方の語の細部。A と B が同じ定義は ERROR にし、文は E6 とする（§6.2・§7.1）。Montezuma の 4 本のラベル（`room22_from14` など）と番号（600〜603）も置いたが、開発者が定義を外したので、足すときの案として §11 の U1 に移した。
- ダンプの口は、行動の仕様の引数を Env の仕様に替える。引数の数は変えない。ラベルを宣言した鍵の、平らに並べた要素の数がラベルの数と違えば、例外で止める。VERBOSE は変えない（§7.2・§7.3）。
- 番号なしの鍵 `ram_metric` を、未知にする（D12・§7.2）。
- Step のたびの確保を、定義の数に比例させない（D22）。

### 9.4 グリルのあとで確かめて直した点

グリルの問いでは、`game_len` を改める範囲を「鍵・ログ行・記録の列・コード・設計文書・用語集に加えて、テストの基準データ、道具 3 本、wiki の今の鍵の説明」と示した。起草で実物を確かめ、次のとおりに直した（D2・§2.6）。

- テストの基準データ（[rfd0072](../../src/core/base/testdata/rfd0072)）は、固定のコミットの固定の入力から作った記録で、今の Atari.txt を読まない。残す。
- 道具のうち、[atari5.py](../../apps/tools/atari5.py) とそのテストが読むのは tag の名前（`20_game_len_mean`）で、鍵ではない。残す。鍵の例を書いているのは [inspect_run_test.py](../../apps/tools/inspect_run_test.py) と [MetricsIngestorIntegrationTest.java](../../src/apps/metrics-viewer/src/test/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestorIntegrationTest.java) の 2 本で、これを直す。
- wiki に、今の鍵を説明するページは無い。`game_len` を書く wiki のページは、過去の Run の値の引用である。残す。

### 9.5 別モデルの検討（2026-12-05）

起草のあと、別モデル（Opus）に草案の検討を頼んだ。返った論点と扱いは次のとおりである。

聞かずに本文を直した点（事実の誤りと、理由の補い）は次のとおりである。

- 性能を測る区間。起草の区間 `env_step` は serial の Runner にしか無く、既定の pipeline では測れない。`ThreadPoolDiscreteEnv::Step` の区間に替えた（D18・§2.5・P39）。「仕様の写しが step のたびに増える」も、serial だけだった（§2.4・P28）。
- 補助データの読み手。起草は「画面とテストだけ」としていたが、Evaluation Trace のダンプが、全部の鍵を回して読む（§2.2・P23・P40）。
- 最後の命を失った部屋は、`roomNN_lost` に入らない（D10・§6.5・P41）。
- 受入 7 を、「今ある 8 語の値の期待を変えない」に絞った。畳み方の一覧の文と、補助データを読む行は変わる。
- 記録の量。学習側の行の数を 19,491 行としていたのは、評価側と見出しの行を含む数だった。学習側は 18,465 行である。1 つの値を 16 バイトとした見積もり（約 31 MB）も、鍵の名前を持つ行の形（P38）に合わせて、約 48 MB に直した（102 列のときの値。98 列に戻したあとは約 46 MB。§2.5）。
- 番号なしの鍵 `ram_metric` が、定義が 1 本のゲームで読めてしまう（D12・P37）。
- `game_len` を改めると、Run をまたぐ集計が、新旧の名前を読む必要がある（D2）。
- 見積もりに、番号から値への対応の確保が入っていなかった（§2.5・D22）。
- D7 の理由。起草は「要る定義が出ていない」としていたが、候補はある（P42）。理由を「値の決め方が別の関心である」に直した。
- `since_reward_steps` の平均は、報酬が 1 度も出ないゲームではゲームの長さになる（D1・§8）。

開発者に聞いて決めた点は次のとおりである。

- 部屋に入った側の数え方。起草は、x の値の条件で分ける仕組みだけを作り、Montezuma の定義を未決にしていた。Opus は、部屋 22 の出入り口と元の部屋の対応（P34）から、前のフレームの値と今のフレームの値の組を数える語を挙げた。開発者は「変わり方の語を足す」を選んだ（D8）。このときは Montezuma の定義 4 本も本書で入れるとしたが、そのあと開発者が外した（§9.1 の末尾の箇条）。
- 補助データの値の渡し方とダンプ。Opus は、補助データの NaN が「値なし」と「出さない」の 2 つの意味を持つとして、値の tensor と「出す」の印の tensor に分ける形を挙げた。開発者は「1 本にして、ダンプはラベルつきで開く」を選んだ（D12・D21）。
- Montezuma 専用の列の置き場。Opus は、Run プロファイルを足し忘れると部屋の列が出ないとして、Evaluation Trace の部屋と x の列をいつも出す形を挙げ、記録の列を全ゲームに足すこととの理由の違いも問うた。開発者は「記録は全ゲーム共通、Evaluation Trace は Run プロファイル」（起草のまま）を選んだ（D14）。
- 「初めて N になった時点」の語の名前。起草は `first_reach_steps:N` としていた。Opus は、`reach_count:N` が始めの値を数えないのに、この語は始めの値が N なら 0 を返し、同じ reach で意味が逆になると指摘した。開発者は `first_seen_steps:N` を選んだ（D6）。
- 条件の比べ方の数。変わり方の語で K7 を書くと、大小の比べを使う定義が本書に無くなる。開発者は「6 つのまま」を選んだ（D3）。

採らなかった案は次のとおりである。

- 番号の範囲に 1 つの定義を結ぶ書式（部屋ごとの 24 行を 1 行で書く）。設定の行は減るが、「番号 1 つに数 1 つ、1 行に 1 定義」（P8）の読み口に、書式を足すことになる。行が多いことの不利益は、設定ファイルの長さだけである。Opus も推していない。
- 最後の報酬からの長さを、Env でなく Runner が数えて、どの Env にも出す形。命を失ったあとの NOOP と FIRE で入る報酬と、soft reset をまたぐゲームの単位は、Env の中でしか見えない（D1・P12）。Opus も推していない。
- グラフの tag の名前を、今回改める形。開発者が「tag は RFD0108 で」を選んでいる（D2）。
- 性能の受入を、Run の比較でなく、テストの中の小さな計測で確かめる形。Run の比較（§8 の 15）で足りる。

## 10. issue の対応表

| ID | 題 | area | 現在のコードで確かめた根拠の位置 | 直す確定事項 | 確かめる受入 |
|---|---|---|---|---|---|
| [issue-20261129-6aec52](../management/issues/issue-20261129-6aec52.md) | Atari のメトリクスに、最後に報酬が出た step・部屋ごとにいた手数・命を失った部屋など、コードが要る値が無く、長いゲームの止まり方を測れない | 322_env_individual・317_metrics | [AtariEnv.cpp:272-293](../../src/env/atari/src/AtariEnv.cpp#L272)、[AtariEnv.cpp:321-330](../../src/env/atari/src/AtariEnv.cpp#L321)、[AtariEnv.cpp:345-401](../../src/env/atari/src/AtariEnv.cpp#L345)、[AtariEnv.cpp:797-827](../../src/env/atari/src/AtariEnv.cpp#L797)、[AtariEnv.cpp:954-993](../../src/env/atari/src/AtariEnv.cpp#L954)、[Atari.txt:1431-1471](../../apps/runner/config/Atari.txt#L1431) | D1〜D22。K7 の Montezuma の定義は §11 の U1 | 1〜19 |

課題の候補と決定の対応は次のとおりである。

| 候補 | 決定 |
|---|---|
| K1 | D1・D13・D15 |
| K2 | D4・D10 |
| K3・K5 | D3・D7・D10 |
| K4・K6 | D5・D10・D14 |
| K7 | D8（数える語）。Montezuma の定義は U1 |
| K8 | D6・D10 |

## 11. 未決表

| 番号 | 未決の点 | 決まらない理由 | 確かめ方と、結果ごとの分かれ方 |
|---|---|---|---|
| U1 | Montezuma の部屋の移り方の定義（部屋 22 に、部屋 14・21・23 から入った回数と、部屋 22 から部屋 21 へ出た回数）を足す | 部屋が変わるフレームで、部屋の番地が別の部屋の番号を経ることがあるかを、確かめていない（P35 の後半）。経るなら、定義は数え落とす。実験の結果が無いと決められないので、開発者が本書の範囲から外した（§9.1） | エミュレータを単体で動かす試し（frame skip 1。[作業ノート](../../reports/notes/montezuma_game_mechanics.md)の 2026-12-04 の節と同じやり方）で、4 つの移り方（部屋 14 から 22、21 から 22、23 から 22、22 から 21）のそれぞれを 1 回以上起こし、部屋の番地（`0x83`）を 1 フレームごとに読む。4 つとも、元の部屋の番号を読んだフレームの次のフレームで、先の部屋の番号を読むなら、定義の案 4 本（`room22_from14 ?= 0x83 change_count:14:22`、`room22_from21 ?= 0x83 change_count:21:22`、`room22_from23 ?= 0x83 change_count:23:22`、`room21_from22 ?= 0x83 change_count:22:21`。番号の案は 600〜603 で、今は使っていない）を、案のまま Atari.txt と記録の列に足す。あいだに別の値を読む移り方があれば、その値に合わせて A と B を直してから足す。直しても元の部屋を見分けられない（どの移り方も同じ値を経る）なら、定義は足さず、理由を課題に書く。どの結果でも、本書の語と書式は変えない。足す仕事は、本書の課題とは別の課題に起こす。工程の終わりに起票の候補として示したが、開発者は記録を見送った（2026-12-05）。足すと決めたときに起こす |
