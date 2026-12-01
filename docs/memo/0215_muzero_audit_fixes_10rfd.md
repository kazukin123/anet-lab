# RFD0215: MuZero の設定の範囲検証・低温での溢れ・学習の診断値の分母と、探索のテスト

> 2026-12-01 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 2026-12-02 改訂（実装入口のレビュー）。比較の盤面 seed・出力・必須系列・実時間の範囲、抽選と平均を区別する入力、探索の合否、移行対象の件数を明記した。
> 起点: 2026-12-01 の会話。開発者は、別のワークツリーで進む連続行動の PPO（RFD0213。ブランチ `feature/20261201-continuous-ppo`）と並べて、見張らずに Codex が判断を待たずに実装できる仕事をもう 1 つ振りたいと述べ、監査で増えた課題から 2 本（同じ日に起票した RFD0214 と本書）の暫定 RFD を作る案を選んだ。本書は、`src/algo/muzero` の中で閉じる MuZero の課題の束である。
> 課題: 5 件（§8 の対応表）。不具合 4 件と、テストの空白 1 件。

## 1. 目的と問題

### 1.1 問題

MuZero 試作（`src/algo/muzero`）に、2026-12-01 の監査で見つかった課題が 5 件ある。どれも直し方まで課題に書かれている。

- **設定の範囲検証（2 件）。** 展開数 `MuZeroAgent.buffer.unroll_steps` が 0 以下でも構築を通り、0 なら初回の学習で勾配のスケール 1/K がゼロ除算になる（[issue-20261201-363581](../management/issues/issue-20261201-363581.md)）。探索回数 `MuZeroAgent.mcts.num_simulations` が 0 以下でも構築を通り、根の訪問回数が全部 0 のまま、総和 0 の方策ターゲットが学習に渡る（[issue-20261201-72b2db](../management/issues/issue-20261201-72b2db.md)）。
- **低温での溢れ（1 件）。** Actor の訪問回数の温度が 0.001 以上で低いとき（例: 0.01）、訪問回数を float で 1/温度 乗して上限を超え、方策ターゲットが NaN になる（[issue-20261201-d413e6](../management/issues/issue-20261201-d413e6.md)）。
- **学習の診断値の分母（1 件）。** Learner が、起点を含む K+1 時点の方策エントロピーとターゲット価値を足し、学習用の勾配のスケール 1/K を掛けるので、診断値が (K+1)/K 倍に見える（[issue-20261201-7ed321](../management/issues/issue-20261201-7ed321.md)）。
- **探索のテストの空白（1 件）。** 探索の逆伝播（辺の平均 Q・辺と子の訪問回数）と、根の訪問回数を、探索後の木で突き合わせるテストが無い（[issue-20261201-ca50b8](../management/issues/issue-20261201-ca50b8.md)）。

### 1.2 ゴール

- 題材の課題 5 件がすべて片付く（各課題の事象が今のコードから無くなり、課題の対応方針が挙げる確かめがテストで通る）。
- 直しで変わる挙動は §5 の表に挙げたものだけにする。それ以外の挙動（出荷設定での学習の式、乱数を引く位置・順・回数、同 seed の更新結果と行動、metrics の名前、ログ・WARN・ERROR の文言と時機）は前後で同じにする（P1・P6）。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **ほかの整数の設定キーの範囲検証**（`MuZeroAgent.buffer.n_step`・`MuZeroAgent.learner.batch_size`・`MuZeroAgent.buffer.capacity` など）を範囲に入れない。本当の制約ではない。題材の課題が挙げるのは展開数と探索回数だけで、ほかのキーが 0 以下で何が起きるかは確かめていない。新しい課題の候補にする（U8）。
- **MuZero の Replay の truncated の補い値**（[issue-20261110-d21e5f](../management/issues/issue-20261110-d21e5f.md)）を範囲に入れない。本当の制約ではない。直し方の判断が残る別の課題で、今のテストが今の値を断定している（P1）。
- **NN 構造図の 8 設定の読み取りの写し**（[issue-20261201-254e13](../management/issues/issue-20261201-254e13.md)。`muzero_proto_agent.hpp` の 8 行も含む）を範囲に入れない。本当の制約ではない。DQN・ImageCls・PPO にもまたがる別の関心で、PPO の連続行動のブランチと同じ時期に PPO の読み取りを触ることになる。
- **低温の計算を、いつも最大訪問回数で割ってから累乗する 1 本の式にする案。** 本当の制約ではない。値は数学的に同じだが、float の丸めが変わり、出荷設定の温度でも方策ターゲットの末尾の桁と、まれに抽選の境目の行動が変わる。同 seed の選択を保つという課題の確かめ（d413e6 の対応方針の最後の文）に反するので、既定にしない（U3）。
- **損失の metrics（`loss.total`・`loss.value`・`loss.policy`・`loss.reward`）の値を変えること。** 本当の制約ではない。これらは勾配のスケール 1/K を掛けた学習の目的の値で、課題の対応方針は「診断の分母を勾配のスケールと分ける」としているので、目的の値は今のまま残す（U4）。
- **基盤の汎用 Replay の `muzero.unroll_steps`**（[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp) 95 行。0 は展開しないの意味）を触らない。本当の制約ではない。本書の展開数は MuZero 試作の自前の Replay の設定 `MuZeroAgent.buffer.unroll_steps` で、名前が似た別のキーである。
- **探索のテストで見つかった食い違いを、本書の中で直すこと。** 本当の制約ではない。今のコードの手計算では食い違いは見込まれない（§3.5）が、見つかったら直さずに起票の候補にする（P13）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| 展開数を、設定を読んだ時点で 1 以上か検査する | 無効な展開数の Run が、データを集める前に完全キーつきで止まる | 363581 |
| 探索回数を、設定を読んだ時点で 1 以上か検査する | 総和 0 の方策ターゲットが作られなくなる | 72b2db |
| 訪問回数から方策ターゲットと行動を作る計算を、溢れたときだけ最大訪問回数で割ってから累乗する形にし、テストから呼べる関数に切り出す | 受理した温度で方策ターゲットがいつも有限になり、出荷設定では値も行動も同じ | d413e6 |
| 学習の診断値を、有効な標本を持つ時点の数で平均する | 展開数の違う Run の診断値を比べられる | 7ed321 |
| 出力が定数の小さな Network で探索を回し、木の値を手計算と突き合わせるテストを足す | 逆伝播の割引や訪問回数の二重計上を、テストが止める | ca50b8 |

### 1.5 成功の測り方

- §7 のビルド・テスト・検索の受入を満たす。
- 前後比較（A7）で、性能・4診断・基準間で揺れた背景評価を除く scalar の全点、設定の記録、WARN・ERROR が一致する。固定入力の Actor・Learner テストで、各 lane の行動、勾配と更新後の全パラメータの同一性を直接確かめる。正式 Run との競合で速さを測れない場合は、A8 のとおり保留する。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 守る線 | MuZero の Replay の価値ターゲットの打ち切りと展開の窓の mask は、5 場面のテストが今の値のまま断定している。MuZero のライブラリは基盤の公開ヘッダだけを読み、テストは兄弟のライブラリに依存しない | [325 MuZero のトピック別まとめ](../wiki/concepts/framework/325_muzero.md) の 48・49 行 | 対象外 |
| P2 | 事実 | `MuZeroAgentConfig` は `mcts.num_simulations`（115 行）と `buffer.unroll_steps`（149 行）を整数として読むだけで、値域を検査しない。同じ構築子は、Actor の温度の予定を読んだ直後に、完全キーつきの文面で検査して止める（135〜141 行） | [muzero_proto_agent.hpp](../../src/algo/muzero/src/muzero_proto_agent.hpp) の 115・135〜141・149 行 | 対象外 |
| P3 | 事実 | Learner は展開数 K を sample の actions の幅から取り（952 行）、勾配のスケールを 1/K にする（991 行）。自前の Replay の sampler は、展開数で系列の長さを決める（208〜212 行）ので、負の展開数では長さが負になる | [muzero_based_agent.cpp](../../src/algo/muzero/src/muzero_based_agent.cpp) の 952・991 行、[muzero_rb.cpp](../../src/algo/muzero/src/muzero_rb.cpp) の 208〜212 行 | 対象外 |
| P4 | 事実 | 探索は `num_simulations` 回だけループし（678 行）、根の訪問回数はループの中でだけ増える（720 行）。1 回の探索は、根から出る辺を必ず 1 本通って逆伝播し（683〜695・637〜645 行。根は最初に展開済み）、その辺の訪問回数を 1 増やす。よって、根の訪問回数と、根から出る辺の訪問回数の総和は、どちらも探索回数に等しい | [muzero_based_agent.cpp](../../src/algo/muzero/src/muzero_based_agent.cpp) の 637〜645・670・678〜721 行 | 対象外 |
| P5 | 事実 | Actor は、温度が 0.001 未満なら訪問回数の最大の辺を選び（同じ最大なら先の辺）、乱数を引かない（852〜861 行）。それ以外は、訪問回数が 1 以上の辺に `pow(訪問回数, 1/温度)` を float で置き（868〜874 行）、総和を 1e-8 以上にし（875 行）、lane ごとに一様乱数を 1 回引いて（877 行）累積で行動を選び、方策ターゲットを重みと総和の比にする（881〜887 行） | [muzero_based_agent.cpp](../../src/algo/muzero/src/muzero_based_agent.cpp) の 815〜888 行 | 対象外 |
| P6 | 事実 | 出荷設定の値: 探索回数は agent.txt の既定 50、GridMaze_muzero.txt の上書き 40。展開数は既定 5、上書き 3。train の Actor の温度は 1.0 から 0.05 へ下がり、eval の Actor は 0。0.05 では 1/温度 = 20 で、訪問回数 50 でも 50^20 ≒ 9.5×10^33 が float の上限 ≒ 3.4×10^38 を下回る。個別の重みの溢れは `(1/温度)×ln(最大訪問回数) > ln(float の上限) ≒ 88.7` のときに起きる（訪問回数 50 なら温度 0.044 未満）。各重みが有限でも、それらの float の和が上限を超えることがある（A4） | [agent.txt](../../apps/runner/config/agent.txt) の 96・104〜106・112・505〜514 行、[GridMaze_muzero.txt](../../apps/runner/config/GridMaze_muzero.txt) の 33・34・55 行 | 対象外 |
| P7 | 事実 | Learner の診断値: `metric.value_mae`・`metric.policy_entropy`・`metric.target_value_mean` は k = 0〜K の K+1 時点、`metric.reward_mae` は k = 1〜K の K 時点で、時点ごとに「mask で有効な標本の平均」（分母は mask の和 + 1e-8）を足し、最後に 1/K を掛ける。損失の 4 つは、損失の和に同じ 1/K を掛ける（`loss.total` は学習の目的そのもの） | [muzero_based_agent.cpp](../../src/algo/muzero/src/muzero_based_agent.cpp) の 993〜1074・1090・1133〜1141 行 | 対象外 |
| P8 | 事実 | 自前の Replay の系列の mask は、起点（k = 0）では必ず 1 である（起点の記録はいつも有効）。よって、k = 0 は必ず有効な標本を持ち、`metric.reward_mae` の最初の時点（k = 1 の前の mask = k = 0 の mask）も必ず有効な標本を持つ | [muzero_rb.cpp](../../src/algo/muzero/src/muzero_rb.cpp) の 205〜252 行 | 対象外 |
| P9 | 事実 | 4 つの診断値を記録する tag は GridMaze_muzero.txt の `37_agent_learn/01_value_mae`・`02_reward_mae`・`04_target_v_mean`・`05_policy_entropy`。ほかの出荷設定はこの 4 つの鍵を購読しない | [GridMaze_muzero.txt](../../apps/runner/config/GridMaze_muzero.txt) の 171〜178 行、表の下の検索「診断の鍵」（2026-12-01） | 対象外 |
| P10 | 事実 | 逆伝播は、経路を末端から遡り、各辺で「辺の報酬 + 割引率 × 下の値」を作って辺の平均 Q を更新し、辺と子の訪問回数を 1 ずつ増やす。未訪問の辺の UCB は親の価値の正規化に事前確率の項を足し、正規化は最小と最大が等しいとき 0.5 を返す。同じ UCB なら先の辺を選ぶ | [muzero_based_agent.cpp](../../src/algo/muzero/src/muzero_based_agent.cpp) の 398〜411・592〜655 行 | 対象外 |
| P11 | 既存部品の働き | 重みの初期化の `constant` は weight と bias の両方を `constant_val` にする。MuZero の Head の初期化は `ModelConfig` の `head_init_weight` が決め（既定は 0 の定数）、Body の block は `net.block.[名前].init.mode`・`init.constant_val` で定数にできる | [nn.hpp](../../src/core/base/include/anet/nn.hpp) の 77 行、[nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp) の 63〜77 行、[muzero_proto_agent.hpp](../../src/algo/muzero/src/muzero_proto_agent.hpp) の 30〜40 行、[nn_test.cpp](../../src/core/base/src/nn_test.cpp) の 4427・4428 行 | 対象外 |
| P12 | 過去の判断 | 設定キーを示す文面は完全キーで書き、完全キーは読み口が読むときに記録する。値域の検査の文面は「`Invalid <完全キー>=<値>; expected >= 1.`」の形が並んでいる | [ADR 0087](../adr/0087-messages-name-config-keys-by-full-key-recorded-at-read-time.md)、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 90 行、[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp) の 705 行 | 対象外 |
| P13 | 過去の判断 | テストを足す直しの中で、テストが見つけた食い違いを直す形は退けた（振る舞いを変えると、今の振る舞いを固めるゴールに反し、直し方の判断が要る）。見つかったら起票の候補にする | [RFD0122](0122_small_refactor_and_test_gap_fixes_10rfd.md) の §3.2・§4 D15、[325 MuZero のトピック別まとめ](../wiki/concepts/framework/325_muzero.md) の 38 行 | 対象外 |
| P14 | 守る線 | Run の構築が終わるまでに判定する現行契約違反の設定は `ANET_SYSTEM_ERROR` で止める。型に反する整数（数として読めない値、小数）は、今ある設定の読み取りが完全キーつきで止める | [AGENTS.md](../../AGENTS.md) の「Fail-Fast 原則」の表（440 行）、[config.cpp](../../src/core/base/src/config.cpp) の 65〜76・437〜446 行 | 対象外 |
| P15 | 既存部品の働き | `MCTSEngine`・`MuZeroActor`・`MuZeroLearner` は、ライブラリの内部ヘッダ `muzero_based_agent.hpp` に公開の構築子とメンバ関数（`Search`・`MakeAction`・`UpdateFromBatch`）を持ち、同じライブラリのテストはそれを読める。Actor のテストは、小さな Network の設定から Agent を作って Actor を作る | [muzero_based_agent.hpp](../../src/algo/muzero/src/muzero_based_agent.hpp) の 140〜158・166〜190・236〜254 行、[ADR 0080](../adr/0080-tests-read-own-library-internals-and-reach-other-libraries-through-public-headers-and-test-support.md)、[muzero_actor_test.cpp](../../src/algo/muzero/src/muzero_actor_test.cpp) の 60〜93 行 | 対象外 |
| P16 | 事実 | 別のワークツリーの RFD0213（連続行動と PPO、未コミット）は、`src/algo/muzero` を触らない（本文を `muzero` で引いて 0 件、2026-12-01）。Env の基盤・`ActionSpec`・PPO・LunarLander・Runner を触る | `.scratch/continuous-ppo-worktree/docs/memo/0213_continuous_actions_and_ppo_10rfd.md` を `grep -ci muzero` で引いた結果（2026-12-01） | 対象外 |

検索「診断の鍵」（正規表現。`apps` と `src` の全体）:

```text
git grep -n -E "policy_entropy|target_value_mean|value_mae|reward_mae" -- apps src
```

## 3. 現状（2026-12-01 に確かめた）

行番号は `8b77dea4` の作業ツリーのものである（`src/algo/muzero` に未コミットの変更は無い）。課題の本文の行番号も同じ版を指す（同じ箇所の前後 1 行を指すものがある）。

### 3.1 展開数（363581）

- 読み取り: [muzero_proto_agent.hpp](../../src/algo/muzero/src/muzero_proto_agent.hpp) 149 行の `ANET_READ_CONFIG(config_data, buffer.unroll_steps)`。既定は 5（`ReplayBufferConfig`、65 行）。
- 使う側: 自前の Replay の sampler（[muzero_rb.cpp](../../src/algo/muzero/src/muzero_rb.cpp) 164〜166・208〜212・222〜251 行）と、Learner の K と 1/K（[muzero_based_agent.cpp](../../src/algo/muzero/src/muzero_based_agent.cpp) 952・991 行）。0 では actions と rewards の幅が 0 になり、1/K が無限大になる。
- テストは展開数を正の値でだけ使う（[rfd0101_muzero_test.cpp](../../src/algo/muzero/src/rfd0101_muzero_test.cpp) 89 行で 1、同 44〜78 行の sampler で 3）。

### 3.2 探索回数（72b2db）

- 読み取り: muzero_proto_agent.hpp 115 行。既定は 50（45 行）。
- 使う側: `MCTSEngine::Search` のループ（muzero_based_agent.cpp 678 行）だけ。0 以下ではループを通らず、根から出る辺の訪問回数が全部 0 のまま、Actor の重みが全部 0 になる（P5 の 875 行で総和だけが 1e-8 になり、方策ターゲットの和が 0）。
- テストは 32 を使う（[muzero_actor_test.cpp](../../src/algo/muzero/src/muzero_actor_test.cpp) 79 行）。

### 3.3 低温での溢れ（d413e6）

- 温度の予定の検査は、有限で 0 以上だけを求める（P2）。温度 0.01 なら 1/温度 = 100 で、3 回訪問した辺の重み 3^100 ≒ 5.15×10^47 が float の上限を超えて無限大になり、方策ターゲットが無限大どうしの比（NaN）になる（P5）。
- 出荷設定の温度では溢れない（P6）。
- 訪問回数から方策ターゲットと行動を作る計算は `MuZeroActor::MakeAction` の中にあり（852〜888 行）、テストから訪問回数を与えて呼ぶ口が無い。

### 3.4 学習の診断値（7ed321）

- 足し込み: 993〜997 行で 4 つの和を 0 で始め、ループ（1003〜1113 行）で、1033・1034 行（value_mae・target_value_mean）、1048 行（policy_entropy）、1073 行（reward_mae。k ≥ 1 のとき）に時点ごとの平均を足す。
- 仕上げ: 1138〜1141 行で 4 つとも 1/K を掛ける。すべての時点が有効で値が一定なら、value_mae・policy_entropy・target_value_mean は値の (K+1)/K 倍になる（K = 3 なら 4/3 倍）。reward_mae は K 時点に 1/K なので、全時点が有効なら一定値のまま。
- どの時点の標本も全部 mask で落ちると、その時点の平均は 0 になって和に入る（分母の 1e-8 による）。
- 損失の 4 つ（1134〜1137 行）は、学習の目的と同じ 1/K のスケールである（P7）。

### 3.5 探索のテスト（ca50b8）

- 逆伝播（629〜655 行）と探索（657〜724 行）を名指しで通すテストは無い。今ある MuZero のテストは、Actor の設定と強制行動（muzero_actor_test.cpp 60〜136 行）、Replay のキューと割引のターゲット（rfd0101_muzero_test.cpp）を扱う。
- 手計算の見込み: 行動 2 つ、事前確率が等しく、どの遷移の報酬も r、どの状態の価値も v、割引率 γ、ノイズなし、探索 3 回のとき、P10 の規則で、1 回目は行動 0、2 回目は行動 1、3 回目は行動 0 の下の行動 0 へ降りる。探索後は、根の訪問回数 3、根から出る辺の訪問回数 2 と 1、行動 0 の子の訪問回数 2、行動 1 の子の訪問回数 1、行動 0 の下の辺の訪問回数 1 になる。Q は、行動 1 の辺と行動 0 の下の辺が r + γv、行動 0 の辺が ((r + γv) + (r + γ(r + γv))) / 2 になる。r = 0.5、v = 2.0、γ = 0.5 なら、1.5・1.5・1.375 で、どれも float で丸めずに表せる。

## 4. 未決表

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 363581 の検査の置き場と文面 | `MuZeroAgentConfig` の構築子で、`buffer.unroll_steps` を読んだ直後に、1 未満なら `ANET_SYSTEM_ERROR("Invalid " << GetFullKey("buffer.unroll_steps") << "=" << 値 << "; expected >= 1.")` で止める。上限は設けない。型に反する値は今ある設定の読み取りのまま | 課題の対応方針のとおり「設定を読む時点」。Learner が扱えるのは K ≥ 1（P3）。同じ構築子が温度の予定を読んだ直後に検査している（P2）。文面は P12 の並びにそろえる。構築の時点で止めるのは P14。出荷設定は 5 と 3 なので止まらない（P6） |
| U2 | 72b2db の検査の置き場と文面 | U1 と同じ形で、`mcts.num_simulations` を読んだ直後に、1 未満なら `"Invalid " << GetFullKey("mcts.num_simulations") << "=" << 値 << "; expected >= 1."` で止める。上限は設けない。Actor の総和を 1e-8 以上にする行（875 行）は残す（U2 のあとは通らないが、消す理由も無い） | 課題の対応方針のとおり。探索回数が 1 以上なら、根から出る辺の訪問回数の総和は探索回数に等しく（P4）、重みの総和が 1 以上になるので、方策ターゲットの和は 1 になる。出荷設定は 50 と 40（P6） |
| U3 | d413e6 の計算の形 | 訪問回数・温度・一様乱数から方策ターゲットと行動を作る計算を、`MuZeroActor::MakeAction` から関数に切り出し、同じライブラリのテストから呼べる内部ヘッダ（muzero_based_agent）に置く（名前は実装で決める）。温度が 0.001 未満の分岐は今のまま。それ以外は、まず今の式（訪問回数を 1/温度 乗）で重みと総和を作り、総和が有限ならそのまま使う。総和が有限でなければ、訪問回数を最大訪問回数で割ってから 1/温度 乗した重みで作り直す（最大の辺の重みは 1、ほかは 0 へ下がりうる）。未訪問の辺の重みは、どちらでも 0。一様乱数を引くのは、今と同じく、温度が 0.001 以上のとき lane ごとに 1 回で、重みを作り直しても引き直さない | 課題の対応方針は「最大訪問回数を基準に重みを求めるなど」と「通常設定の同一 seed の選択と実時間も比較する」。出荷設定の温度では今の式が溢れない（P6）ので、今の式を先に使えば、値も行動も乱数の順も同じになる（P5）。いつも最大で割る 1 本の式は、丸めが変わるので退けた（§1.3）。溢れたときの作り直しは、比が数学的に同じ重みへの置き換えで、設定を黙って別の値へ置き換えることには当たらない。訪問回数を与えて呼べないと、溢れる場面をテストで作れない（§3.3） |
| U4 | 7ed321 の分母 | 4 つの診断値（`metric.value_mae`・`metric.policy_entropy`・`metric.target_value_mean`・`metric.reward_mae`）を、「その診断が足す時点のうち、有効な標本を 1 つ以上持つ時点の数」で割る（value_mae・policy_entropy・target_value_mean は k = 0〜K、reward_mae は k = 1〜K の前の時点の mask で数える）。時点ごとの「有効な標本の平均」の作り方は今のまま。有効な標本を持たない時点は、和にも分母にも入れない。損失の 4 つ（`loss.*`）は今の 1/K のまま。metrics の鍵の名前は変えない | 課題の対応方針の「診断ごとに有効な標本・時点の分母を定め、勾配のスケールと分ける」を、時点ごとの平均（有効な標本）と、時点の数（有効な時点）に当てた。分母は P8 のとおり 1 以上なので、0 除算の補いは要らない。value_mae と reward_mae は課題の題に無いが、同じ 1/K を掛けていて（P7）、「診断ごとに」に当たるので入れた。値が一定なら、mask の形によらず診断値がその値になる（一定入力の確かめが mask に左右されない）。退けた形: 時点の数を K+1 に固定する形（全部 mask で落ちた時点が 0 として平均を下げる）、全時点の有効な標本をまとめて 1 つの平均にする形（標本の多い時点ほど重くなり、今の時点ごとの平均の形から離れる）。公開実装の事例は未確認（グリルで確かめる） |
| U5 | ca50b8 のテストの形 | 出力が定数の小さな Network で `MuZeroNetworkModel` を作る。Body の block を weight・bias とも 0 の定数にし（特徴量が 0、隠れ状態も 0）、Head の初期化を定数にして、報酬 r = 0.5、価値 v = 2.0、方策の logit を全行動で同じ値にする（P11）。`MCTSConfig` は割引率 0.5、探索 3 回。行動 2 つ、根の logit を全部 0、ノイズなしで `MCTSEngine::Search` を CPU で呼び、§3.5 の値（根と各辺・各子の訪問回数、3 つの Q）を突き合わせる。あわせて、根の訪問回数と根から出る辺の訪問回数の総和が、どちらも探索回数に等しいことを確かめる。手計算と食い違う場合は、A6 を未達とし、実測値と疑いを実装記録に残して起票の候補にする。探索本体と期待値は維持する | 課題の対応方針のとおり（公開の `Search` 経由、固定 seed と CPU で決定的に）。定数の出力なら隠れ状態によらず報酬と価値が決まるので、手計算ができる（P10・P11）。ノイズなしの探索は乱数を引かない（muzero_based_agent.cpp 671〜673 行）。値は 2 の累乗の組み合わせで、丸めの誤差が出ない（§3.5）。食い違いの扱いは P13 |
| U6 | 足すテストの置き場とタグ | 足すテストは `src/algo/muzero/src` のテストのファイルに置く（Search と Learner は新しいファイル、Actor の計算と設定の検査は既存の muzero_actor_test.cpp でもよい。実装で決める）。タグは `[rfd0215][muzero]` に、課題ごとの語（`[config_range]`・`[visit_policy]`・`[learn_diagnostics]`・`[mcts_backprop]`）を足す。どれも既定のスイートで流れる（hidden にしない） | 既存の MuZero のテストのタグの形（`[rfd0122][muzero][unroll_mask]` など）にそろえた。どれも小さな Network と CPU で、すぐ終わる |
| U7 | 課題どうしの実装の順 | 363581 → 72b2db → ca50b8 → d413e6 → 7ed321 の順にする。前後比較の基準の実行体は、本書の変更を入れる直前の作業ツリーから作る | 設定の検査を先に入れると、あとのテストの設定がその検査を通ることも見られる。ca50b8 はテストだけで、探索の値を固めてから Actor の計算に触る。7ed321 は metrics の値を変えるので最後にし、前後比較の例外（A7）がこの 1 件だけに当たるようにする |
| U8 | 範囲外の候補（ほかの整数の設定キー） | `MuZeroAgent.buffer.n_step`・`MuZeroAgent.learner.batch_size`・`MuZeroAgent.buffer.capacity`・`MuZeroAgent.model.hidden_state_dim` などが 0 以下のときの扱いを調べ、要るなら検査を足す仕事を、新しい課題の候補にする（工程末の起票の候補で開発者が選ぶ） | §1.3。題材の課題が挙げていない |
| U9 | 前後比較の Run の形 | GridMaze_muzero.txt の比較用設定で `app.$ = app.batchrun > P1`、`app.exp_exit_step = 2048`・`app.batchrun.exp_exit_step = 2048`、`backend.torch_num_threads = 1`、`run.seed = 1`・`GridMazeEnv.seed = 1` を用いる。Debug の基準2本を先に比較し、基準間で揺れた背景評価系列（`21_eval/`）だけを理由・件数付きで除外する。それ以外の通常系列が基準間で揺れた場合は比較不能と記録して原因を調べる。Run 名は `run_{t}_tmp_215_` で始める。Release も同じ入力を使う | 盤面 seed 未指定で seed_mode が process の場合はプロセスごとに盤面を生成する（[GridMazeEnv.cpp](../../src/env/gridmaze/src/GridMazeEnv.cpp) の GridMazeProcessSeedState とコンストラクタ）。同じ盤面を指定し、背景評価の揺れは [RFD0141](0141_background_eval_snapshot_ordering_10rfd.md) に沿って事前に切り分ける |
| U10 | 文書の追随 | 設計文書と用語集は直さない。wiki のトピック別まとめは道具が作る節を持つので手で直さない | 設計 110 §2.4 は MuZero を一覧に挙げるだけで、展開数・探索回数・温度・診断値を書いていない（`git grep` で `docs/design` を 4 つの鍵と 2 つの設定キーで引いて 0 件、2026-12-01） |

## 5. 変わる挙動と等価の線

### 5.1 変わる挙動

| 課題 | 変わる挙動 | 前 | 後 |
|---|---|---|---|
| 363581 | `MuZeroAgent.buffer.unroll_steps` が 0 以下の設定 | 構築を通り、0 なら初回の学習で非有限、負なら Replay の抽出で止まる | 構築の時点で `Invalid <完全キー>=<値>; expected >= 1.` で止まる（U1） |
| 72b2db | `MuZeroAgent.mcts.num_simulations` が 0 以下の設定 | 構築を通り、方策ターゲットの和が 0 | 構築の時点で同じ形の文面で止まる（U2） |
| d413e6 | 温度が 0.001 以上で、今の式の重みの総和が float で有限でない場面 | 方策ターゲットが NaN、行動は最後の行動へ倒れうる | 最大訪問回数で割ってから累乗した重みで、有限な方策ターゲットと行動を作る（U3）。今の式が有限な場面は変わらない |
| 7ed321 | 4 つの診断値（tag は P9 の 4 つ） | 時点ごとの平均の和 × 1/K | 時点ごとの平均の和 ÷ 有効な標本を持つ時点の数（U4）。全時点が有効なら、value_mae・policy_entropy・target_value_mean は前の K/(K+1) 倍、reward_mae は同じ |
| ca50b8 | なし（テストを足すだけ） | — | — |

### 5.2 等価の線

§5.1 のほかは前後で同じである。どれも §7 の受入で確かめる。

| 課題 | 同じであること |
|---|---|
| 363581・72b2db | 1 以上の値の設定の構築と、構築後の動き。設定の記録（config dump と Agent の設定の記録） |
| d413e6 | 今の式が有限な場面の方策ターゲットの値・行動・乱数を引く回数と順。温度が 0.001 未満の分岐の結果 |
| 7ed321 | 学習の目的（`loss.total`）と勾配、更新後のパラメータ、損失の 4 つの metrics、4 つの診断の鍵の名前 |
| ca50b8 | 本体のコード |

## 6. 実装契約

### 6.1 変えるもの

§4 の U1〜U6 の既定のとおり。触るファイルは `src/algo/muzero/src` の muzero_proto_agent.hpp、muzero_based_agent.hpp・muzero_based_agent.cpp と、MuZero のテストのファイルである。

### 6.2 変えないもの（本当の制約か）

- 出荷設定（`apps/runner/config`）。本当の制約ではないが、展開数も探索回数も 1 以上で（P6）、直す行が無い。
- 損失の 4 つの metrics の値（U4）。本当の制約ではない。課題の対応方針が、目的の値と診断の分母を分けるとしているので、目的の値を残す。
- 探索・逆伝播・UCB・Replay の本体（P1・P10）。本当の制約ではない。ca50b8 はテストを足す課題で、食い違いが見つかっても本書では直さない（P13）。
- 基盤のコードと公開ヘッダ。本当の制約ではない。どの課題も MuZero のライブラリの中で閉じる。
- 基盤の汎用 Replay の `muzero.unroll_steps`（§1.3）。本当の制約ではない。名前が似た別のキーで、題材の課題に当たらない。

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| MuZeroAgentConfig | 変更 | 展開数と探索回数を、読んだ時点で 1 以上か検査する | MuZero 系（muzero_proto_agent） |
| MuZeroActor | 変更 | 訪問回数から方策ターゲットと行動を作る計算を切り出した関数に任せる | MuZero 系（muzero_based_agent） |
| MuZeroLearner | 変更 | 4 つの診断値を、有効な標本を持つ時点の数で平均する | MuZero 系（muzero_based_agent） |

新しい機能グループは立てない。訪問回数から方策ターゲットと行動を作る関数は muzero_based_agent に置く（名前は実装で決める）。`MCTSEngine` と `MuZeroUpdateResult` は変えない。

### 6.4 移行対象

経路の検索では `src/` と `apps/` の Git 追跡ファイルを、各項目に記載した範囲で集計した（2026-12-02）。過去の実験記録と課題本文は件数から除く。

- `num_simulations`（固定文字列）: `src/algo` と `apps` に 7 行（muzero_proto_agent.hpp 2、muzero_based_agent.cpp 1、muzero_actor_test.cpp 1、agent.txt 1、GridMaze_muzero.txt 2。うち GridMaze_muzero.txt の 1 行はコメントアウト）。ほかに `src/core/base/testdata` の 28 ファイル（`rfd0072/baseline` の 17 ファイルと `rfd0092/config` の 11 ファイル）。割り振り: 当たり 33 ファイル（本体・設定・テスト5、検証資材28）＝直す 0 件＋残す 33 件。MuZero の本体の 2 ファイルは U2 で検査を足すが、当たる行（構造体の既定と読み取り）は残る。テストと設定の値はどれも 1 以上。`rfd0072/baseline` は設定の解決の比較の期待値（今の検査の入力。[README](../../src/core/base/testdata/rfd0072/README.md) の「固定17入力比較」）、`rfd0092/config` は勾配ノイズの検証資材の Run の設定の写しで、どちらも値は 40 か 50。本書は設定の値も、設定の記録の形も変えないので直さない。
- `unroll_steps`（固定文字列）: MuZero のライブラリに 15 行（muzero_proto_agent.hpp 2、muzero_rb.hpp 2、muzero_rb.cpp 10、rfd0101_muzero_test.cpp 1）と、agent.txt・GridMaze_muzero.txt に 1 行ずつ。ほかに、基盤の汎用 Replay の `muzero.unroll_steps`（`src/core/base` の replay_buffer.hpp・replay_buffer_impl.hpp・replay_buffer_impl.cpp・replay_buffer_test.cpp の 4 ファイル）と、上の testdata の 28 ファイルが当たる。割り振り: 当たり 38 ファイル（MuZero・設定6、汎用 Replay 4、検証資材28）＝直す 0 件＋残す 38 件。MuZero の本体の muzero_proto_agent.hpp は U1 で検査を足すが、当たる行（構造体の既定と読み取り）は残る。汎用 Replay のものは別のキー（§1.3）、testdata は値が 3 か 5 で、記録の形を変えないため。
- 4 つの診断の鍵（`policy_entropy`・`target_value_mean`・`value_mae`・`reward_mae`）: muzero_based_agent.cpp 4 行・muzero_based_agent.hpp 8 行・GridMaze_muzero.txt 4 行（P9）と、`rfd0072/baseline/gridmaze_muzero-default.json` の 14 行。割り振り: 当たり 4 ファイル＝直す 1 件（muzero_based_agent.cpp。U4 で分母を直し、鍵の名前の行は残る）＋残す 3 件（鍵の名前を変えないので、muzero_based_agent.hpp・GridMaze_muzero.txt・testdata は直さない）。
- `gradient_scale`: muzero_based_agent.cpp に 9 行。診断値の 4 行（1138〜1141 行）だけを U4 の分母に変え、定義と損失の 5 行（991・1090・1135〜1137 行）は残す。
- 振る舞いが変わる今のテストと設定: 無い（今のテストと設定は、展開数・探索回数とも 1 以上で、温度が溢れる場面と、4 つの診断値の値を断定するテストも無い）。
- 文書: 無い（U10）。

### 6.5 ほかの RFD・課題との順序

- 同じファイルを触る、まだ実装していない RFD（`docs/memo` を MuZero のファイル名とクラス名で引き、指す課題が全部は解決していないもの）: [RFD0079](0079_cpp_internal_linkage_convention_10rfd.md)（.cpp の内部リンケージの一括是正）、[RFD0134](0134_network_lock_audit_10rfd.md)（Network の排他の監査。MuZero の Learner と Actor の排他を名指す）、[RFD0157](0157_test_line_coverage_10rfd.md)（テストの行の網羅率）、[RFD0164](0164_nn_forward_amp_consolidation_10rfd.md)（AMP の集約）、[RFD0169](0169_outside_core_extension_layout_10rfd.md)（core の外の拡張点の規約）、[RFD0173](0173_intrinsic_reward_novelty_10rfd.md)（NGU。MuZero の Replay を参考に挙げるだけ）。本書を先に入れる。あとの RFD は本書のあとのコードに対して書く。本書は排他・AMP・内部リンケージの形を変えない。
- 別のワークツリーの RFD0213（連続行動と PPO）は `src/algo/muzero` を触らない（P16）。RFD0213 が `ActionSpec` の口を変えても、本書は MuZero の `GetNumActions` の呼び出しを変えないので、本書の直しは重ならない。マージの順はどちらでもよい。
- 同じ日に起票した RFD0214（基盤・道具・Viewer の監査の課題）とは、触るファイルが重ならないように分けた。RFD0214 が NN の Forward の参照元（入力と branch の同名）を直しても、MuZero の出荷設定の branch の名前（`main_branch`・`main_feature`・`reward_branch`・`value_branch`・`policy_branch`）は入力の名前（`vector`・`hidden_state`・`action_one_hot`）と重ならない（[GridMaze_muzero.txt](../../apps/runner/config/GridMaze_muzero.txt) 86〜128 行）。続けて実装するときは、前の RFD の変更を含む作業ツリーから本書の基準の実行体を作り、前の RFD の変更が比較の差に混ざらないようにする（U7）。

## 7. 受入

| 番号 | 確かめること | 確かめ方 |
|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-algo-muzero-test` の既定スイートが通る。失敗を例外とできるのは、変更前の同じケース・順・seed でも再現し、ケース名、原因、結果を記録したときだけ。既存のテストの期待値を変えない |
| A2 | 展開数の検査（U1） | 足したテスト（`[rfd0215][muzero][config_range]`）が通る。`MuZeroAgent.buffer.unroll_steps` を 0 と -1 にした設定で `MuZeroAgentFactory::CreateAgent` が例外で止まり、文面に `MuZeroAgent.buffer.unroll_steps=0`（-1 なら `=-1`）と `expected >= 1` を含む。1 にした設定では構築を通り、Learner が初回の学習（Replay が batch を満たした最初の `UpdateFromBatch`）で返す `loss.total` が有限 |
| A3 | 探索回数の検査（U2） | 同じテストで、`MuZeroAgent.mcts.num_simulations` を 0 と -1 にした設定が例外で止まり、文面に `MuZeroAgent.mcts.num_simulations=0`（-1 なら `=-1`）と `expected >= 1` を含む。1 にした設定で Actor の `MakeAction` を呼ぶと、各 lane の `target_policy` の和が 1（許容差 1e-6）で、成分が全部有限 |
| A4 | 訪問回数の計算（U3） | 足したテスト（`[rfd0215][muzero][visit_policy]`）が、切り出した関数を直接呼んで通る。(1) 訪問回数 [3, 1, 0]・温度 0.01: 方策ターゲットの成分が全部有限、和が 1（許容差 1e-6）、未訪問の成分が 0、行動が 0（一様乱数 0.0・0.5・0.999 のどれでも）。(2) 訪問回数 [3, 1, 0]・温度 1.0: 方策ターゲットが [0.75, 0.25, 0]（float で一致）。(3) 訪問回数 [50, 30, 1, 0]・温度 0.05: 方策ターゲットと行動が、今の式（各成分を `pow(訪問回数, 20)` とし総和で割る）を同じ float の演算で計算した値と一致（許容差なし）。(4) 温度 0: 訪問回数の最大の辺（同じ最大なら先の辺）が 1、ほかが 0。(5) 訪問回数 [2, 2, 0]・温度 1/127.5 では個々の正の重みは有限で、総和だけが溢れる。方策が [0.5, 0.5, 0]、一様乱数0.25で行動0、0.75で行動1になる |
| A5 | 学習の診断値（U4） | 足したテスト（`[rfd0215][muzero][learn_diagnostics]`）が通る。出力が定数の Network（U5 と同じ作り。報酬 r、価値 v、方策は全行動で同じ）と、どの記録も報酬が c で 1 step で終わる（ターゲット価値も c）Replay で `MuZeroLearner::UpdateFromBatch` を 1 回学習させ、返す結果の `metric.policy_entropy` が ln(行動数)、`metric.target_value_mean` が c、`metric.value_mae` が v − c の絶対値、`metric.reward_mae` が r − c の絶対値になる（許容差 1e-5。NaN は不合格）。この Replay では k ≥ 1 の時点が全部 mask で落ちる（途中からマスクされる場合）。同じ確かめを、どの記録も終わらない長い系列（割引率 0 で Push し、ターゲット価値を c にする。k ≥ 1 の時点にも有効な標本がある場合）でも行う。損失の 4 つの値が変わらないことは A7 で確かめる。さらに、報酬と系列長の異なる固定 Replay を使う。同じ seed・同じ Push の別の Replay で学習が引く mask とターゲットを再現して、長い系列で全列に有効標本があることを明示的に検査する。混在する系列では有効件数・時点平均が異なり、時点平均を等しく平均した期待値と全標本をまとめた期待値に差があることを確認し、4診断を各時点から求めた期待値と照合する |
| A6 | 探索のテスト（U5） | 足したテスト（`[rfd0215][muzero][mcts_backprop]`）が、§3.5 の条件で `MCTSEngine::Search` を呼び、次が一致する（Q は許容差なし、訪問回数は整数で一致）。根の訪問回数 3。根から出る辺の訪問回数 2（行動 0）と 1（行動 1）で、総和が 3。行動 0 の子の訪問回数 2、行動 1 の子の訪問回数 1。行動 0 の下の、行動 0 の辺の訪問回数 1。Q は行動 0 の辺 1.375、行動 1 の辺 1.5、行動 0 の下の行動 0 の辺 1.5 |
| A7 | 前後比較 | U9 の Debug において基準2本と変更後の実効設定で、両方の終了設定2048、Torch 1スレッド、MuZeroAgent、Run と盤面の seed 1を確認する。train の報酬・温度・損失4種とその EMA を含む全 scalar の step・値を比較する。除外は `90_perf/`・P9 の4診断・基準間で揺れた `21_eval/` だけ。4診断の前後と比を各点で報告する（K=3 の全時点有効なら価値・方策の3系列は3/4、報酬は1が目安）。`config/` の全ファイル・全行、`json/agent.json` と `json/MuZeroAgent.json`、WARN・ERROR の文面と順を比較する。Run 名・パスとログのソース位置は正規化する。固定入力の別テストで、変更前後の同じ seed・CPU の実 Actor と Learner に同じバッチを複数回渡し、各 lane の行動と、各更新の名前付きパラメータ・定義された勾配を全要素で直接比較する。通常 Run で直接保存しない行動・勾配・重みの照合範囲はこの固定入力テストである。必要な点・記録・比較が欠けるか等価なものに差があれば未達と記録する |
| A8 | 速さ | Release の U9 の短い Run を、捨て Run 後に基準・変更後を交互に3巡以上流す。プロセス起動から正常終了までを単調時計で測り、最後の `90_perf/90_elapse_hour` の値と step も記録する。後者は100間隔の最終 train 計測点までの時間。各指標で変更後の中央値が基準の最大値以下なら合格。正式 Run 等と競合するときは条件を記録して保留する |
| A9 | 検索 | `git grep -n -F "gradient_scale" -- src/algo/muzero/src/muzero_based_agent.cpp` で、`value_mae`・`reward_mae`・`policy_entropy`・`target_value_mean` の 4 つの代入の行に当たらない（今は 4 行が当たる。定義と損失の 5 行は残る）。`git grep -n -F "expected >= 1" -- src/algo/muzero/src/muzero_proto_agent.hpp` が 2 行（今は 0 行） |

見積もり（項番 33 の頻度と単価）: Learner の更新 1 回あたり、有効な標本を持つ時点を数える小さな Tensor の演算が時点ごとに数個（K + 1 ≤ 6 時点）、または mask からまとめて 1〜2 個増える。どれも要素数が B 以下の CPU の演算で、1 回あたり数 µs〜数十 µs の見積もりであり、batch 128 の 3 つの Network の forward と backward（K + 1 回）に比べて小さい。追加の forward と同期（`.item()`）は計上しない。Actor の step 1 回あたりは、lane ごとに総和が有限かを見る比較が 1 つ増えるだけで、溢れたときだけ重みを作り直す。設定の検査は構築時だけ。A8 で Run 全体の実時間を測る。Learn 単体の測定は受入の範囲外。

## 8. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261201-363581](../management/issues/issue-20261201-363581.md) | MuZero が展開数0を設定時に受理し、初回学習でゼロ除算する | 325_muzero | muzero_proto_agent.hpp 149 行、muzero_rb.cpp 208〜212 行、muzero_based_agent.cpp 952・991 行 | U1 | A1・A2・A7・A9 |
| [issue-20261201-72b2db](../management/issues/issue-20261201-72b2db.md) | MuZero で探索回数を0にすると総和0の方策ターゲットが学習に渡る | 325_muzero | muzero_proto_agent.hpp 115 行、muzero_based_agent.cpp 678・720・875・882 行 | U2 | A1・A3・A7・A9 |
| [issue-20261201-d413e6](../management/issues/issue-20261201-d413e6.md) | MuZero の低温で訪問回数の累乗があふれ、方策ターゲットが NaN になる | 325_muzero | muzero_proto_agent.hpp 135〜141 行、muzero_based_agent.cpp 852〜888 行、agent.txt 104〜106 行 | U3 | A1・A4・A7・A8 |
| [issue-20261201-7ed321](../management/issues/issue-20261201-7ed321.md) | MuZero の方策エントロピーと平均ターゲット価値が展開数 K によって過大になる | 325_muzero | muzero_based_agent.cpp 991・993〜1074・1138〜1141 行、GridMaze_muzero.txt 171〜178 行 | U4 | A1・A5・A7・A8・A9 |
| [issue-20261201-ca50b8](../management/issues/issue-20261201-ca50b8.md) | MuZero の探索で訪問回数と割引した価値の逆伝播を確かめるテストがない | 325_muzero | muzero_based_agent.cpp 592〜724 行、muzero_actor_test.cpp 60〜136 行 | U5・U6 | A1・A6 |

## 9. グリルの材料

開発者の発言（2026-12-01。決定として扱わない）:

1. 「Codexリセット権が12月2日 7:39期限なんだけど、同日9時に一斉リセットがあるらしい。PPOの連続行動空間対応は専用ワークツリーで振るとして、もう一個ふりたい。何かない？監査で増えたIssueを対応するか、もしくは別の何かでも。」
2. 提示した案（基盤・道具・Viewer の束、MuZero の束、RFD0212 の前後比較の残り）に対し、「A と B の 2 本」と答えた。

AI の案（決定として扱わない）: 起票の時点で、課題の対応方針に複数の案や「など」が残っていた行に既定を置いた。U3（溢れたときだけ作り直す 2 段の計算。出荷設定の同 seed の選択を保つため）、U4（有効な標本を持つ時点の数で割る。value_mae と reward_mae も入れる）、U5（定数の出力の Network と、r = 0.5・v = 2.0・γ = 0.5・探索 3 回の値）である。どれも公開実装の事例は確かめていない。

## 10. 関連

- 設計 [110 Agent と学習](../design/110_agents_and_learning.jp.md) §2.4
- ADR [0080](../adr/0080-tests-read-own-library-internals-and-reach-other-libraries-through-public-headers-and-test-support.md)・[0087](../adr/0087-messages-name-config-keys-by-full-key-recorded-at-read-time.md)
- [RFD0122](0122_small_refactor_and_test_gap_fixes_10rfd.md)、[RFD0141](0141_background_eval_snapshot_ordering_10rfd.md)、[RFD0194](0194_config_key_full_names_in_messages_10rfd.md)、[RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（前後比較の形の手本）
- トピック別まとめ [325 MuZero](../wiki/concepts/framework/325_muzero.md)
