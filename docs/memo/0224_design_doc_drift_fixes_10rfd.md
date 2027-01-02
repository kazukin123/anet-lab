# 設計文書 9 か所の食い違いを今のコードと ADR に合わせて直す RFD

> 2026-12-13 起票。開発者の指示（§13）により、問いを出さずに起草した。開発者に選んでもらう論点（ゴール・優先度・許容する不利益の選択）が無いことを確かめ、課題の方針・今のコード・設計文書の慣習から導ける事項と、細部の推奨の既定で決定を埋めた（§5）。共通の前提の確かめは、開発者の指示で飛ばした（§4）。
> 起点: 課題の整理の会話（2026-12-13）で、開発者の手間（`size`）が 1〜2 の課題を束ねる案の 1 つとして、設計文書の食い違いの 9 件を 1 本の RFD にすると決めた。
> 課題: §9.3 の対応表の 9 件。
> 関連: [RFD0222](0222_dqn_action_mask_10rfd.md)（同じ設計文書 4 本を直している。§9.2）

## 1. 目的と問題

8 つの設計文書（1xx・2xx）と ADR 1 本（合わせて 9 ファイル）に、今のコードや ADR と食い違う記述と、書くべきことの欠けがある。どれも監査で課題になった（§9.3）。設計文書は今の仕様の正本なので（[AGENTS.md](../../AGENTS.md) の 491〜492 行）、読んだ人がコードと違う振る舞いを前提にしてしまう。

| 文書 | 食い違いと欠け（§2 に詳細） | 課題 |
|---|---|---|
| 設計 115 | λ=1 の GAE の説明に、rollout の末尾の value が抜けている | 255bf8 |
| 設計 100 | 今は無い `DoStep(action, counts, options)` と、役目を終えた旧 AutoMerge との比較のテストを、今あるものとして書く | 97677c |
| 設計 110 | 本文が書く仕組みの ADR 0079・0083 をリンクしない。コードマップの「初期登録」が Agent を登録しない core の `init.cpp` を指し、Agent の共通の口の一部を載せない | d9f403・3c358c |
| 設計 216 | 設定表に `batch_size` の予定と上限、`max_episode_length` の下限が無い。検証の記録のログの例が今の書式と違うのに注記が無い。ADR 0102・0103 への入口が無い | 295a68 |
| 設計 212 | RFD0191 の、誤差を標準化しない `none` の倍率（`1 + e` で 1 以上）と、内的報酬スケーラと価値の分解を通る報酬の合成を反映していない。§7 の設定の一覧に無いキーがある | 32cca5 |
| 設計 214 | 消えた「差し替え後に選び直す」ヒントの経路を書く。margin・上位エピソード記憶との組み合わせ、損失の重み、値の空間の説明が欠ける | b3f6cc |
| 設計 135・ADR 0026 | 選ばない部品の定義を黙って在庫にすること、`running` の既定、`obs_norm.*` の診断値、PPO、上位エピソード記憶の 2 つの Replay などが書かれていない。ADR 0026 の注記が、今の決定の ADR を指さない | fbdd6c |
| 設計 140 | scalar の宣言の正本の §6 に、target を省いたときの探索順・属性の既定・`ema_alpha` だけで EMA になること・event の制限が無く、§7 に動画の設定キーが無い | eb6135 |

この RFD は、文書をコードと ADR に合わせて直す。コードは変えない。

## 2. 現状

コードの行番号は HEAD（2a453b6e）での値である。作業ツリーには RFD0222 の実装の未コミットの変更があり、`src/algo/dqn` などの行がずれるので、コードは関数名か識別子を添えて指す。設計文書は節で指し、行は 2026-12-13 の作業ツリーでの目安として添える。

### 2.1 設計 115（255bf8）

- [115 §3.1](../design/115_on_policy_learning.jp.md#31-computegae) の 82 行は「λが1なら、割引した報酬の和からvalueを引いた値」と書く。
- [advantage.cpp](../../src/core/base/src/advantage.cpp#L61) の 61 行の δ は `γ·next_values·(1−terminated)` を含み、69 行で後ろから足し込み、75 行で value の目標を advantage と value の和にする。[advantage_test.cpp](../../src/core/base/src/advantage_test.cpp#L82) の 82〜89 行は、途中の `next_values` を次の時刻の `values` と同じにして、末尾の目標を 4 + 0.9×3 = 6.7 とする。λ=1 の advantage は、episode の終わりか rollout の末尾までの割引報酬和に、最後の時刻の `next_values` を割り引いて足し（`terminated` なら 0）、`values[t]` を引いた値である。

### 2.2 設計 100（97677c）

- [100 §2.2](../design/100_runtime_and_configuration.jp.md#22-runとrunner) の 94 行は「`EvalRunner` の手動行動は `DoStep(action, counts, options)` でも要求を渡せる」と書く。
- 今の `DoStep` は [trainer.hpp](../../src/core/base/include/anet/trainer.hpp#L148) の 148〜150 行の 3 つで、行動を受け取る形は無い。強制行動は [rl.hpp](../../src/core/base/include/anet/rl.hpp#L402) の 402〜405 行の `MakeActionOptions::forced_actions` で渡す。画面の手動行動は [EvalPanel.cpp](../../src/apps/runner/src/EvalPanel.cpp#L296) の 296〜297 行が `ForcedActions::ByLane(0, action)` を詰めて `DoStep(counts, options)` を呼ぶ。
- [100 §8](../design/100_runtime_and_configuration.jp.md#8-テストと拡張時の確認事項) の 389 行は、config_test.cpp の中身に「旧AutoMergeとのgolden同値性」を挙げる。[config_test.cpp](../../src/core/base/src/config_test.cpp#L1496) の 1496〜1497 行は、その比較が役目を終えたと書く。出荷設定の固定の入力を比べるのは、[config_baseline_test.cpp](../../src/core/base/src/config_baseline_test.cpp#L171) の 171 行の hidden のテスト `[.][rfd0072-baseline]` である。

### 2.3 設計 110（d9f403・3c358c）

- 110 が ADR を指すのは §9 の ADR の一覧へのリンクだけで、ADR 0079（系統ごとのライブラリでの Agent の登録）と ADR 0083（強制行動は `MakeAction` の入力）を個別に指す設計文書は無い（`0079` と `0083` を `docs/design` の日英の全部と `CONTEXT.md` で引いて 0 件）。
- 決定とコードは合っている。Agent の登録は系統ごとの初期化関数（[dqn.cpp](../../src/algo/dqn/src/dqn.cpp#L7) の 7〜14 行、[ppo.cpp](../../src/algo/ppo/src/ppo.cpp#L10) の 10 行、[muzero.cpp](../../src/algo/muzero/src/muzero.cpp#L9) の 9 行、[imagecls.cpp](../../src/algo/imagecls/src/imagecls.cpp#L9) の 9 行）が行い、[RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp#L421) の 421〜424 行が呼ぶ。DefaultDQN の Actor は、強制行動を反映してから（[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp#L1732) の 1732 行の `ApplyForcedActions`）、Q のヒントを作る（1778〜1780 行の `ResolveActorQHintValues` と `MakeActorQHint`）。
- [110 §4](../design/110_agents_and_learning.jp.md#4-コードマップ) の「初期登録」の行（98 行）は [init.cpp](../../src/core/base/src/init.cpp#L86) を指す。86 行の `InitRL` は 163〜164 行で `InitNN` と `InitForwarderModules` を呼ぶだけで、Agent の factory を登録しない。
- Agent の共通の口のうち、step 診断の `CreateStepDiagnosticsProvider`（[rl.hpp](../../src/core/base/include/anet/rl.hpp#L870) の 870 行）、同期に従う相手の `ActorSyncFollower` と `AttachSyncFollower`（794・811 行）、設定の prefix の宣言 `AgentFactory::GetConfigPrefixes`（1449 行）、読まれない設定の在庫の印 `AgentRepository::MarkUnusedConfigInventory`（[agent.hpp](../../src/core/base/include/anet/agent.hpp#L77) の 77 行。[trainer.cpp](../../src/core/base/src/trainer.cpp#L1116) の 1116〜1117 行が Env と Agent の両方で呼ぶ）は、110 の §2.1・§3・§5・§8 のどこにも無い。`GetConfigPrefixes` と `MarkUnusedConfigInventory` は `docs/design` と `CONTEXT.md` で 0 件である。

### 2.4 設計 216（295a68）

- `learner.top_episode.batch_size` は予定で変えられる値で（[dqn_config.hpp](../../src/algo/dqn/src/dqn_config.hpp#L351) の 351 行、既定 32、0 以上）、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1844) の 1844〜1846 行が更新ごとに値を進め、変われば混ぜる遷移の数を設定し直す。[216 §3](../design/216_top_episode_memory.jp.md#3-設定と打ち切り) の設定表の行（69 行）に「予定」の印が無い。
- [dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L76) の 76〜92 行は、有効なときだけ、次の 2 つで構築を止める。`max_episode_length` が「max(n-step の長さ（無効なら 1）, skip の最大の長さ) ＋ 1 ＋ Sample 用の Forwarder が答える系列の範囲が過去へさかのぼる行数」（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1003) の 1003〜1004 行の `ValidateTopEpisodeLearning(1 + GetSeriesLookback(ranges), …)`）より小さいとき。`batch_size` の予定の最大が `replay_batch_size` 以上のとき。216 はどちらも書かない。構築時に止まる SAIL の組は [dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L45) の 45〜54 行に 2 つあり、216 §2（55 行）は 1 つだけを書く（設計 200 の 606 行は 2 つとも書く）。
- [216 §5](../design/216_top_episode_memory.jp.md#5-実装と検証の記録) の 131〜139 行のログの例は RFD0201 の時点の書式で、今の書式（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1082) の 1082〜1091 行が `episode_length`・`replaced_episode_length`・`replaced_expired` を出す）と違う。90 行の説明は今の書式である。注記は無い。
- `adr/0102`・`adr/0103` をリンクする設計文書は 0 件で、216 が引く ADR は 35 行の 0101 だけである。0103 の帰結（記憶の Replay は割引収益の欄を持たず、写すときに計算して渡す）はコードと合う（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1074) の 1074〜1075 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L3047) の 3047〜3048 行）。

### 2.5 設計 212（32cca5）

- 誤差 `none` の倍率: [212 §3](../design/212_rnd_lifelong_novelty.jp.md#3-観測誤差と倍率) の表は、誤差を標準化しない `none`（RFD0191）の倍率を $1 + e$ と書き、[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp#L293) の 293 行もそうする。誤差 $e$ は 0 以上なので、clip が無くても倍率は 1 以上である。[212 §9.1](../design/212_rnd_lifelong_novelty.jp.md#91-用語)・§9.2・§9.4 の 180・201・279・325 行は、clip を切った方式をひとまとめに「負の値も取る」「`1+z` のまま」と書き、`none` を分けない。
- 報酬の合成: [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L264) の 264〜268 行で、mask(α − 1) を内的報酬スケーラに通す。誤差 `none` の待ちのあいだ（[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp#L284) の 284〜286 行の `SuppressesBonus`）だけは、スケーラを通したあとの値を 0 にする。標準化の待ちと predictor の待ちのあいだは倍率が 1 なので、スケーラに入る値が 0 になる（[212 §4](../design/212_rnd_lifelong_novelty.jp.md#4-待ちとスケーラの準備) の表）。`combined` は、その値に β を掛けたボーナスを外的の報酬へ足す（1109〜1112 行）。`decomposed` は、β を掛ける前のスケーラの出力を内的の成分として、外的の報酬と積む（β は価値を結合するときに掛ける。設計 214）。この形は [212 §1](../design/212_rnd_lifelong_novelty.jp.md#1-採点と補助学習の流れ) の 22 行にすでに書かれている。§9.1・§9.2・§9.4 の 181・273・280・322 行は「`β × (α − 1)` をスケール済みの外的報酬へ加える」とだけ書き、内的報酬スケーラと `decomposed` を書かない。
- [212 §7](../design/212_rnd_lifelong_novelty.jp.md#7-設定の一覧) に無いキー: [intrinsic_rnd.hpp](../../src/core/base/src/intrinsic_rnd.hpp#L55) の 55〜59 行の `learning_rate`（既定 1e-4）・`weight_decay`（0）・`adam_eps`（1e-8）・`head.output_dim`（128）、[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp#L646) の 646 行の `head.init.*`、623〜624 行の `target.net`・`predictor.net`。whiten の既定（649〜652 行。平均を引く、`use_robust_update=false`、後処理なし、clip 5）は共通の観測の正規化の既定と違うが、書かれていない。
- §9.1 の Coordinator が持つものの説明（212 行）に、`DefaultDQNAgent::IntrinsicRewardCoordinator`（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L181) の 181 行）の `reward_scaler_`（467 行）と `rollout_`（473 行）が無い。
- `intrinsic.reward_scaler.scale` の鍵は、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L374) の 374〜375 行で、休止の判定（378 行）より前に値を返す。§9.4 の表（318〜334 行）にこの鍵が無く、351 行は休止中の鍵を一律に書く。
- Evaluation Trace: 写しを持つ Actor の経路（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L1075) の 1075 行）は、ロックを取らずに `ScoreTrace` を呼び、454 行で学習側の `reward_scaler_` の `ScaleWithoutUpdate` を読む。学習側は 1100 行の排他のロックの中で、266 行の `Scale` で統計を更新する。§9.5（367 行）と §9.8（420 行）はこの経路を書かない。

### 2.6 設計 214（b3f6cc）

- [214 §5.3](../design/214_value_decomposition.jp.md#53-actor-qヒント) の 148 行は、強制行動に差し替えたあとにヒントを選び直す経路を書く。本番のコードに `WithAction` は 0 件で、ヒントは強制行動を反映した最終の行動から 1 回だけ作る（§2.3 の `ApplyForcedActions` と `MakeActorQHint`）。
- [214 §8](../design/214_value_decomposition.jp.md#8-関連文書) の ADR は 0073・0074 だけで、ヒントの列の ADR 0075 と強制行動の ADR 0083 が無い。
- [214 §3.3](../design/214_value_decomposition.jp.md#33-損失優先度最適化)（78 行）は margin の扱いを書かない。`decomposed` の margin は、結合したスコアで順位を付け、内的を detach して勾配を外的の Head だけに流す（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3090) の 3090〜3096 行、[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L582) の 582 行の `DecomposedValueCombiner::ComputeMarginScores`）。設計 216 の 45 行に同じ説明がある。同じ 78 行の「skip の損失は 0」は、`decomposed` と skip の組を [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp#L295) の 295 行が拒むので起きない。
- [214 §4.1](../design/214_value_decomposition.jp.md#41-分解と行動)（90 行）の条件に、上位エピソード記憶と intrinsic を両方有効にすると `decomposed` が要ること（[default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp#L132) の 132〜134 行）と、全行の SAIL 項（`learner.sail.enabled`）と intrinsic の組でも要ること（129〜130 行）が無い。
- [214 §5.1](../design/214_value_decomposition.jp.md#51-head別の値と学習)（122 行）は `extrinsic_loss`・`intrinsic_loss` を「重みを掛ける前の各損失」と書く。PER の重要度の重みは掛かっており、掛からないのは `loss_weight` だけで、通常の行だけの平均である（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3118) の 3118〜3124 行）。値の空間（`q_sa_mean` は Head の出力の空間、`intrinsic_q_share` は実の値の空間。3046〜3054 行）と、`extrinsic_state_value` の中身（ヒントの第 2 列。[dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp#L169) の 169 行。[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp#L139) の 139〜194 行の `MakeActorQHint` が、選び方で決まる行動での外的 Q、Munchausen が有効なら soft の価値、TBO なら変換したあとの値で作る）の説明が無い。

### 2.7 設計 135 と ADR 0026（fbdd6c）

設計 135 は 2026-12-12 の RFD0142 の実装で改稿され、課題に書かれた項目の一部は直った（`CompletedPerception` の記述、「単フレーム」の語、§6.5 の図、`post_process_type` の 0〜3 の意味、`stacker_test.cpp` の行）。残るのは次である。

- ① [135 §7.3](../design/135_forwarder_and_perception.jp.md#73-構築時の検証とエラー)（168 行）は「選んだブロックの未読キー」を拒むことだけを書く。`structure` に無いブロックの定義は在庫として扱われ、エラーも WARN も出ない（[forwarder.cpp](../../src/core/base/src/forwarder.cpp#L246) の 246〜266 行の `ReadNamedBlocks`。テストは [forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp#L894) の 894 行）。
- ② [135 §7.1](../design/135_forwarder_and_perception.jp.md#71-設定キー)（154 行）は `running` のキー名だけを並べ、既定を書かない（既定は [forwarder.cpp](../../src/core/base/src/forwarder.cpp#L149) の 149〜158 行）。
- ③ `obs_norm.*` の診断値の 7 つの鍵（[scaler.hpp](../../src/core/base/include/anet/scaler.hpp#L25) の 25〜31 行）の説明が、どの設計文書にも無い。`ForwarderBuilder::GetScalar` は最初に値を返した部品の値だけを使う（[forwarder.cpp](../../src/core/base/src/forwarder.cpp#L516) の 516〜521 行）。[metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt#L349) の 349〜353 行が 5 つを記録する。
- ④ [135 §1.3](../design/135_forwarder_and_perception.jp.md#13-記載範囲)（22 行）は、Builder を使わない Agent に PPO を挙げない。PPO も Builder を使わず、stack 軸を自分で足す（[ppo_network_model.cpp](../../src/algo/ppo/src/ppo_network_model.cpp#L73) の 73〜89 行）。
- ⑤ [135 §4](../design/135_forwarder_and_perception.jp.md#4-コードマップ)（75 行）は `HeatMapPanel.cpp` を状態スイープの呼び出し元とする。呼ぶのは [observers.cpp](../../src/core/base/src/observers.cpp#L486) の 486 行の `SweepedHeatMapObserver::Render` である。
- ⑥ [135 §6.1](../design/135_forwarder_and_perception.jp.md#61-構築)（112 行）と §7.2（162 行）は、Learner の ReplayBuffer を 1 個として読める。上位エピソード記憶が有効なら EpisodeCapturing と Mixed の 2 つを組み（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1101) の 1101・1111 行）、Sample の spec は primary が返す（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L2708) の 2708 行）。
- ⑦ [135 §8](../design/135_forwarder_and_perception.jp.md#8-テストと拡張時の確認事項)（176 行）のテストの表に、`scaler_test.cpp`・`tensor_store_test.cpp`・Env の `[forwarder]` のタグのテストが無い（`TEST_CASE.*\[forwarder\]` は `src` の全体で 12 件。forwarder_test 4、env_test 2、各 Env 5、nn_test 1）。
- ⑧ 課題の起票のあとで前提が変わった: `learner.enabled=false` でも、Learner は Sample 用の Forwarder を作り、その出力の spec を可視化の Perception の出力の spec と照合する（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L995) の 995〜1002 行。照合の相手は [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の `expected_specs`）。飛ばすのは 1009 行より後の Replay の構築と、1122 行の Replay の入力の照合だけである。135 §6.1 はこれを書かない。
- ⑨ [ADR 0026](../adr/0026-atari-env-single-seam-own-preprocessing.md) の 3 行目の注記（2026-11-23。Actor と Replay の frame stack は Perception の FrameStack の定義を使う）は、ADR 0086 だけを指す。課題の起票のとき（12/02）は、ADR 0095 が重ねる設定を Agent 全体の `frame_stack.*` へ移していて、注記の中身と食い違っていた。その後、[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)（12/11）が 0095 を改め、重ねる設定は `FrameStack` の部品の設定へ戻った（[ADR 0095](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md) の先頭の注記）。注記の中身は今の決定と合うが、0095 も 0107 も指さない。注記のリンク先の見出しが無い件は [issue-20261123-98baff](../management/issues/issue-20261123-98baff.md) が持つ。

### 2.8 設計 140（eb6135）

- target を省いた scalar の宣言は、[observers.cpp](../../src/core/base/src/observers.cpp#L1021) の 1021〜1088 行の `GetMetricsDataList` で、UpdateResult → Agent → Experience（通知にあるとき）→ Runner → Env の順に探す。UpdateResult が知っている鍵なら、値が無くてもそこで止まる（1049〜1051 行）。Actor と `$action_info` は探さない。出荷の設定で target を省いた scalar の宣言は 57 件ある（DropMerge 13、GridMaze_muzero 12、ImageCls 12、LunarLander 8、metrics_scalar 12。Trace の列の定義は除く）。
- 属性の既定: `interval` は 1（1394 行）、`ema_alpha` は 0.01（1396 行）で、`ema_alpha` を書くだけで EMA になる（1406〜1409 行）。[140 §6](../design/140_observability.jp.md#6-metric設定contract) の表（285〜299 行）には無い。
- event の制限: `$action_info` は `@train` だけ（1487〜1490 行）、`$exp`・`$update_result` は `@episode_end`・`@session_end` で使えない（1491〜1495 行）。§6 の 330 行は Eval の scope の制限だけを書く。
- 動画: `video_codec`（既定 auto）と `video_fps`（既定 30）は [metrics_logger.hpp](../../src/core/base/include/anet/metrics_logger.hpp#L189) の 189〜190 行にあり、選び方は [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp#L94) の 94〜111 行、読み込みは [RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp#L133) の 133〜134 行である。`docs/design` と `CONTEXT.md` で 0 件。[140 §7](../design/140_observability.jp.md#7-出力とlifetime) の表（424〜435 行）の動画の行に無い。

### 2.9 英訳と wiki

- 8 つの設計文書には英訳（`.en.md`）があり、同じ箇所が同じに食い違う。英訳は、人が翻訳の道具（`anet-translate-docs`）を起動したときに、日本語の版の blob の変化から作り直す（[anet-translate-docs](../../.agents/skills/anet-translate-docs/SKILL.md) の 21 行）。日本語版だけを編集する依頼に英訳の作成を足す決まりは無く、英訳の一部だけを追随させるときは、更新前の翻訳元情報を保ち、残る差分を検証の記録に書く（[実装 レビュー観点](../quality/impl.md) の 500〜502 行）。110・135・140・212 の英訳は今の日本語版より前の版から訳されていて（135.en.md は 12/12 の改稿の前の版）、ほかの差分も残る。
- 題材の課題のうち 6 件（255bf8・97677c・32cca5・b3f6cc・fbdd6c・eb6135）は、対応方針で英訳も直すと書く。
- wiki の設計文書のサマリ（`docs/wiki/summary/design/`）は、設計文書の変化を取り込み（`anet-ingest-wiki`）で拾う。9 件の食い違いの文を写した wiki のページは無い（作業ツリーで確かめた）。

## 3. ゴールと非ゴール

**ゴール**

- G1: 題材の 9 件の課題の事象が、日本語の設計文書と ADR 0026 から無くなる。直した文は、今のコード・ADR と合う。

**非ゴール**

| 非ゴール | 理由 |
|---|---|
| コードを変える | 課題の方針は、どれも文書をコードに合わせる。本当の制約ではない。コードの振る舞いに疑いがあるもの（§2.5 の最後の点）は、別の課題の候補にする（D11） |
| 英訳を直す | 人が翻訳の道具を起動して作り直す（D12）。本当の制約ではない |
| 同じ意味の別の書き方（`$action`・`$result` など）を設計 140 に載せる | 字句の解析の統一の課題（[issue-20261111-645ecc](../management/issues/issue-20261111-645ecc.md)）と一緒に決める（課題 eb6135 の対応方針）。本当の制約ではない |
| 設計 110 の「単フレーム spec」の語（`CONTEXT.md` の Frame の項が避ける「フレーム」）を直す | 題材のどの課題も挙げていない。範囲外の候補にする（D11）。本当の制約ではない |
| 設計 110 の Agent の口の `notifier` の引数の説明 | [issue-20261123-8cf911](../management/issues/issue-20261123-8cf911.md) が持つ。本当の制約ではない |
| ADR 0026 の注記のリンク先の見出しが無い件 | [issue-20261123-98baff](../management/issues/issue-20261123-98baff.md) が持つ。本当の制約ではない |
| 設計 200・150・020 に同じことを書き足す | 課題が挙げるのは 216・140 で、200 §6.6 は SAIL の組を既に書く。本当の制約ではない（要れば別に起こす） |

**成功の測り方**は §8 に書く。

## 4. 前提

確かめの列は、開発者の指示（§13）で共通の前提の確かめを飛ばしたので、どの行も「飛ばした」である。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 守る線（規約） | 今の仕様は設計文書が正本で、ADR は当時の判断の理由として読む | [AGENTS.md](../../AGENTS.md) の 491〜492 行 | 飛ばした |
| P2 | 守る線（規約） | コミット済みの ADR の本文は書き換えない。判断が変わったら先頭に注記を足す | [anet-create-rfd](../../.agents/skills/anet-create-rfd/SKILL.md) の Offer ADRs sparingly、[RFD レビュー観点](../quality/rfd.md) の項番 23 | 飛ばした |
| P3 | 事実（文書・コード） | 8 件は課題に書かれた食い違いが今も残り、fbdd6c は 135 の改稿で一部が直り、ADR の前提が変わった | §2.1〜§2.8 | 飛ばした |
| P4 | 既存部品の働き | 部品の鍵とその意味は、その部品の設計文書が書く（RND は 212 §9.4、PPO は 230 §9.2、価値の分解は 214 §5） | [212 §9.4](../design/212_rnd_lifelong_novelty.jp.md#94-メトリクスを一緒に読む)、[230 §9.2](../design/230_ppo_agents.jp.md#92-更新結果の鍵)、[214 §5](../design/214_value_decomposition.jp.md#5-診断) | 飛ばした |
| P5 | 過去の判断 | ADR 0107 が ADR 0095 を改め、重ねる設定は `FrameStack` の部品の設定に戻った | [ADR 0095](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md) の先頭の注記、[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md) | 飛ばした |
| P6 | 事実（作業ツリー） | RFD0222 の実装の未コミットの変更が、設計 110（§2.1・§2.2・§6.1）・140（§6.1・§6.5）・214（§5.2）・216（§1）を直している | `git diff -- docs/design`（2026-12-13） | 飛ばした |
| P7 | 守る線（規約） | 過去の Run artifact・ADR・実験記録・履歴資料は書き換えない | [RFD レビュー観点](../quality/rfd.md) の項番 17 | 飛ばした |

## 5. 確定事項

どの決定も、文書をコードと ADR に合わせる（P1）。理由の列は、導いた事実か、細部の推奨の既定であることを書く。

| 番号 | 決定 | 理由 |
|---|---|---|
| D1 | 設計 115 §3.1 の λ=1 の説明を「episode の終わりか rollout の末尾までの割引報酬和に、最後の時刻の `next_values` を割り引いて足し（`terminated` なら 0）、`values[t]` を引いた値」に直す。途中の `next_values[t]` が `values[t+1]` に等しいという前提と、例（報酬 4、γ 0.9、次の value 3 なら目標 6.7、終端なら 4）を添える | §2.1 のコードとテストから一意に導ける（課題 255bf8） |
| D2 | 設計 100 §2.2 の手動行動の文を「手動行動は `forced_actions`（`ForcedActions::ByLane`）を詰めた `MakeActionOptions` を `DoStep(counts, options)` に渡す」に直し、検査の段取りは設計 110 §2.2 へリンクする。§8 の config_test.cpp の行から旧 AutoMerge を消し、config_baseline_test.cpp の行に hidden の `[.][rfd0072-baseline]`（出荷設定の固定の入力の比較）を足す | §2.2 のコードから一意に導ける（課題 97677c） |
| D3 | 設計 110 の §2.4 の登録の文に ADR 0079、§2.2 と §6.1 の強制行動の文に ADR 0083 へのリンクを足し、§9 の関連文書に 2 本を個別の行で足す | §2.3 の決定とコードが合うので、入口を足すだけである（課題 d9f403）。置き場は、本文で仕組みを書く節（細部の推奨） |
| D4 | 設計 110 §4 の「初期登録」の行を、系統ごとの公開の初期化関数（`src/algo/<系統>/src/<系統>.cpp`。呼ぶのは RunnerApp）に直す。§2.1 に `CreateStepDiagnosticsProvider`（詳細は設計 140 へ）と `AttachSyncFollower`（詳細は設計 100 と 200 へ）を 1 行ずつ、§3 の表と §5 の図に `GetConfigPrefixes` と `MarkUnusedConfigInventory` を足し、§8 に「class ID と違う prefix の設定を読む Agent は `GetConfigPrefixes` を上書きする」を足す | §2.3 のコードから一意に導ける（課題 3c358c）。`notifier` の引数は非ゴール |
| D5 | 設計 216 §3 の設定表の `batch_size` の行に「予定で変えられる。有効なときは予定の最大が `replay_batch_size` 未満」、`max_episode_length` の行に §2.4 の下限を書く。§2 の本文に、構築時に止まる SAIL の 2 つ目の組（`td.mode = plain` の記憶が `truncation_mode = terminal` で、`sail.truncation_mode = exclude`）を名指し、今の設計 200 §6.6 へのリンクは残す。§5 のログの例の前に「RFD0201 の時点の書式。今の書式は §4」の注記を置き、例は書き換えない。§2 から ADR 0102、§1 から ADR 0103 へリンクする | 設定表と ADR の入口は §2.4 から一意に導ける（課題 295a68）。例はその時点の出力を写した検証の記録なので、P7 の履歴資料に準じて書き換えず、注記にする（細部の推奨）。ADR 0103 の入口は 216 にだけ置く（課題が挙げるのは 216。細部の推奨） |
| D6 | 設計 212 の倍率と符号の説明（§9.1・§9.2・§9.4）を方式ごとに書き分ける（誤差 `none` は $1 + e$ で 1 以上、`standardize` と `variance_feedback` は clip が無いと 1 未満もありうる）。報酬の合成の式（§9.1・§9.2・§9.4）を §1 の 22 行と同じ形に直す。mask(α − 1) を内的報酬スケーラに通し、`combined` はそれに β を掛けて外的の報酬へ足し、`decomposed` は β を掛ける前の値を内的の成分として積む（設計 214 へリンク）。待ちのあいだの扱いは §4 の表と食い違わないように書く（誤差 `none` の待ちだけスケーラを通したあとの値を 0 にし、ほかの待ちは倍率 1 でスケーラに 0 が入る）。§7 に §2.5 のキーと既定を足し、whiten の既定が共通の観測の正規化と違うことを書く。§9.1 の Coordinator が持つものに `reward_scaler_` と `rollout_` を足す。§9.4 の表に `intrinsic.reward_scaler.scale` を足し、休止中も値を返すことを書く。§9.5 と §9.8 に、写しを持つ Actor の Trace の経路が学習側の内的報酬スケーラを読むことを書く | §2.5 のコードから一意に導ける（課題 32cca5）。ロックなしで読むことが意図かは、文書では今の振る舞いだけを書き、判断は D11 の候補にする |
| D7 | 設計 214 §5.3 の差し替えの文を消し、「ヒントは強制行動を反映した最終の行動から 1 回作る（ADR 0083）」にする。§8 に ADR 0075・0083 を足す。§3.3 に margin の扱いを 1 文で書いて設計 216 §2 へリンクし、「skip の損失は 0」の文を消す。§4.1 の条件に §2.6 の 2 つの組を足す。§5.1 の損失の文を「PER の重みは掛け、`loss_weight` は掛けない。通常の行だけの平均」に直し、値の空間と `extrinsic_state_value` の中身を説明する段落を足す | §2.6 のコードから一意に導ける（課題 b3f6cc）。margin は 216 に説明があるので、214 は 1 文とリンクにする（細部の推奨） |
| D8 | 設計 135 に §2.7 の①〜⑧を、それぞれの節に書き足す。`obs_norm.*` の 7 つの鍵の名前と意味、最初に値を返した部品の値だけを使うことは、135 に置く（§7.1 の近く。140 には置かない） | §2.7 のコードから一意に導ける（課題 fbdd6c）。鍵の置き場は P4 の慣習（部品の鍵は部品の設計文書）から導ける |
| D9 | ADR 0026 の先頭に、2026-12-13 の注記を 1 行足す。中身は「重ねる設定は `FrameStack` の部品の設定が持ち、要る範囲は出来た Forwarder が答える（ADR 0107。ADR 0095 を改めた）」とし、0107 と 0095 へリンクする。本文と 3 行目の注記は書き換えない | 課題の方針は 0095 を指す注記だったが、起票のあとに 0107 が 0095 を改めた（P5）。今の決定を指すのが注記の目的に合う。注記を足すのは ADR の書き換えに当たらない（P2） |
| D10 | 設計 140 §6 に、target を省いたときの探索順（UpdateResult → Agent → Experience（通知にあるとき）→ Runner → Env。UpdateResult が知っている鍵なら値が無くてもそこで止まる。Actor と `$action_info` は探さない）、属性の既定（`interval` は 1、`ema_alpha` は 0.01）と「`ema_alpha` を書くと EMA が有効になる」、event の制限（`$action_info` は `@train` だけ、`$exp`・`$update_result` は `@episode_end`・`@session_end` で使えない）を足す。§7 の動画の行に `video_codec`（既定 auto）と `video_fps`（既定 30）を書く | §2.8 のコードから一意に導ける（課題 eb6135）。動画の設定キーは 140 にだけ書く（課題が挙げるのは §7。細部の推奨） |
| D11 | 直す途中で見つかった、文書では直せないことと範囲外のことは、直さずに起票の候補にする。今の時点の候補は 2 つ。写しを持つ Actor の Trace の経路が、ロックなしで学習側の内的報酬スケーラを読むこと（§2.5）と、設計 110 の「単フレーム spec」の語 | 非ゴールの「コードを変える」と、範囲を題材の課題で覆う決まり（[memo README](README.md) の冒頭）による |
| D12 | 英訳は直さない。日本語版を直すと、翻訳の道具が 8 つの英訳を「更新あり」として拾い、全体を作り直す。wiki の設計文書のサマリは、実装のあとの取り込みで直す | 題材の 6 件の対応方針（英訳も直す）を改める。英訳を手で一部だけ直すと、更新前の翻訳元情報を保って残る差分を記録する手間が 8 本に掛かり、4 本は直したあとも古い版のままである（§2.9）。道具で全体を作り直せば、この RFD の直しも一緒に入る（細部の推奨） |

## 6. 未決表

なし。

## 7. 仕様

文書だけを直すので、振る舞いの仕様は無い。直す中身は §5 の決定が正本である。書くときは次を守る。

- 直した文には、根拠のコードか ADR へのリンクを、文書の今の書き方（リンクの形と行番号の有無）に合わせて付ける。
- 節を新しく立てない。足すのは今ある節の箇条・表の行・段落である。§5 が「段落を足す」とした箇所（D7 の値の空間）だけは段落でよい。
- 用語は `CONTEXT.md` と [AGENTS.md](../../AGENTS.md) の避ける語の表に従う。

## 8. 成功の測り方

§10 の受入の検索が、直す前は期待と違い、直したあとに期待どおりになる。9 件の課題のそれぞれに、受入の項が 1 つ以上ある（§9.3）。

## 9. 実装契約

### 9.1 移行対象

クラスは足さず、変えず、消さないので、クラス一覧は無い。直すファイルは次である。

| ファイル | 直すこと | 決定 |
|---|---|---|
| [docs/design/115_on_policy_learning.jp.md](../design/115_on_policy_learning.jp.md) | §3.1 | D1 |
| [docs/design/100_runtime_and_configuration.jp.md](../design/100_runtime_and_configuration.jp.md) | §2.2・§8 | D2 |
| [docs/design/110_agents_and_learning.jp.md](../design/110_agents_and_learning.jp.md) | §2.1・§2.2・§2.4・§3・§4・§5・§6.1・§8・§9 | D3・D4 |
| [docs/design/216_top_episode_memory.jp.md](../design/216_top_episode_memory.jp.md) | §1・§2・§3・§5 の例の前の注記 | D5 |
| [docs/design/212_rnd_lifelong_novelty.jp.md](../design/212_rnd_lifelong_novelty.jp.md) | §7・§9.1・§9.2・§9.4・§9.5・§9.8 | D6 |
| [docs/design/214_value_decomposition.jp.md](../design/214_value_decomposition.jp.md) | §3.3・§4.1・§5.1・§5.3・§8 | D7 |
| [docs/design/135_forwarder_and_perception.jp.md](../design/135_forwarder_and_perception.jp.md) | §1.3・§4・§6.1・§7.1・§7.2・§7.3・§8 | D8 |
| [docs/adr/0026-atari-env-single-seam-own-preprocessing.md](../adr/0026-atari-env-single-seam-own-preprocessing.md) | 先頭の注記を 1 行足す | D9 |
| [docs/design/140_observability.jp.md](../design/140_observability.jp.md) | §6・§7 | D10 |

直さないもの: 8 つの設計文書の英訳（D12）、wiki の設計文書のサマリ（D12）、過去の記録（RFD・実装計画・実験記録、ほかの ADR の本文）、課題記録（題材の 9 件の対応内容には、実装の工程が行を足す）。

### 9.2 実装の順序と、ほかの RFD

- 段階に分けない。D1〜D10 は互いに独立である。
- [RFD0222](0222_dqn_action_mask_10rfd.md) の実装の未コミットの変更が、同じ設計文書 4 本を直している（P6）。同じ行を書き換えるのは D3（設計 110 §2.2 と §6.1 の強制行動の文）で、D4（110 の §2.1）と D7（214 の §5.3・§3.3。RFD0222 はヒントの状態価値と margin を合法な行動の範囲で計算する形にした）は同じ節か同じ仕組みに触れる。
  - RFD0222 の変更が先に入った場合: その文面の上に D3・D4・D7 を書く。D7 の §5.3・§3.3 の文は、合法な行動の範囲で計算することと食い違わないように書く。
  - この RFD が先に入る場合: RFD0222 の実装は、110 §2.2・§6.1 と 214 §5.3 で、この RFD が足したリンクと文を残して書き足す。
- 同じ日に起こした [RFD0223](0223_ppo_metric_keys_and_entropy_gradient_fixes_10rfd.md) が、設計 115 の §2.1 を直す。この RFD は §3.1 を直すので、節が違い、どちらが先でもよい。後から入る側は、先に入った側の文を残して書き足す。
- 同じ設計文書と ADR を触るまだ実装していないほかの RFD は、`docs/memo` を §9.1 の表の 9 つのファイルの名前で引いて、RFD0222 と RFD0223 のほかに見つからなかった。

### 9.3 issue の対応表

| ID | 題（要点） | area | 根拠の位置 | 確定事項 | 受入 |
|---|---|---|---|---|---|
| [issue-20261202-255bf8](../management/issues/issue-20261202-255bf8.md) | 設計115 の λ=1 の説明に rollout 末尾の value が抜ける | 318_rl_core | [advantage.cpp](../../src/core/base/src/advantage.cpp#L61) 61・69・75 行 | D1 | 1 |
| [issue-20261209-97677c](../management/issues/issue-20261209-97677c.md) | 設計100 が無い `DoStep(action, …)` と旧 AutoMerge の比較を書く | 318_rl_core・316_config | [trainer.hpp](../../src/core/base/include/anet/trainer.hpp#L148) 148〜150 行、[config_test.cpp](../../src/core/base/src/config_test.cpp#L1496) 1496 行 | D2 | 2 |
| [issue-20261209-d9f403](../management/issues/issue-20261209-d9f403.md) | ADR 0079・0083 をどの設計文書もリンクしない | 321_agent_core・318_rl_core | [dqn.cpp](../../src/algo/dqn/src/dqn.cpp#L7) 7 行、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp#L1732) 1732 行 | D3 | 3 |
| [issue-20261209-295a68](../management/issues/issue-20261209-295a68.md) | 設計 216 の設定表・ログの例・ADR 0102/0103 の入口 | 324_dqn・318_rl_core | [dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L76) 76〜92 行 | D5 | 4 |
| [issue-20261209-3c358c](../management/issues/issue-20261209-3c358c.md) | 設計110 のコードマップと Agent の共通の口 | 321_agent_core・318_rl_core | [init.cpp](../../src/core/base/src/init.cpp#L86) 86 行、[rl.hpp](../../src/core/base/include/anet/rl.hpp#L1449) 1449 行 | D4 | 5 |
| [issue-20261202-32cca5](../management/issues/issue-20261202-32cca5.md) | 設計 212 が RFD0191 の式・報酬の合成・一部の設定キーを反映しない | 321_agent_core・324_dqn | [intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp#L293) 293 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L264) 264 行 | D6・D11 | 6 |
| [issue-20261202-b3f6cc](../management/issues/issue-20261202-b3f6cc.md) | 設計 214 のヒントの経路・組み合わせ・損失と値の空間 | 324_dqn・321_agent_core | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp#L1778) 1778 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3118) 3118 行 | D7 | 7 |
| [issue-20261202-fbdd6c](../management/issues/issue-20261202-fbdd6c.md) | 設計 135 の未記載事項と ADR 0026 の注記 | 314_tensor・324_dqn | [forwarder.cpp](../../src/core/base/src/forwarder.cpp#L246) 246 行、[scaler.hpp](../../src/core/base/include/anet/scaler.hpp#L25) 25 行 | D8・D9 | 8・9 |
| [issue-20261125-eb6135](../management/issues/issue-20261125-eb6135.md) | 設計140 §6・§7 の scalar の宣言と動画の設定キー | 317_metrics・318_rl_core | [observers.cpp](../../src/core/base/src/observers.cpp#L1021) 1021 行、[metrics_logger.hpp](../../src/core/base/include/anet/metrics_logger.hpp#L189) 189 行 | D10 | 10 |

## 10. 受入

項 1〜10 は、直したあとの作業ツリーで `git grep` を引いて確かめる。どの語も、直す前の該当の節には無いか、無くなることを期待する語であることを、2026-12-13 の作業ツリーで確かめた（§5.1 の `extrinsic_state_value`、212 §9.8 の「写し」、140 §6 の「探索」と `interval` のように、直す前からある語は使わない）。作業ツリーは RFD0222 の実装で書き換えが続くので、実装の始めにも同じことを確かめ直す。「節の中」は、その節の見出しの行から、同じかより上の階層の次の見出しの前までである。項 11 は人が読んで確かめる。

| 項 | 確かめること | 確かめ方 |
|---|---|---|
| 1 | D1 | 設計 115 の §3.1 の中に「6.7」がある。λ が 1 のときを書く行（`λが1` か `λ が 1` で引いて当たる行）に `next_values` と `terminated` がある。`git grep -n "割引した報酬の和からvalueを引いた値" -- docs/design/115_on_policy_learning.jp.md` が 0 件 |
| 2 | D2 | `git grep -n "DoStep(action" -- docs/design/100_runtime_and_configuration.jp.md` が 0 件。`git grep -n "AutoMerge" -- docs/design/100_runtime_and_configuration.jp.md` が 0 件。§2.2 の中に `forced_actions` がある。§8 の中に `rfd0072-baseline` がある |
| 3 | D3 | `git grep -n "adr/0079-" -- docs/design/110_agents_and_learning.jp.md` が 2 件以上（§2.4 と §9）。`git grep -n "adr/0083-" -- docs/design/110_agents_and_learning.jp.md` が 3 件以上（§2.2・§6.1・§9） |
| 4 | D5 | 設計 216 の §3 の表の `batch_size` の行に「予定」と `replay_batch_size` がある。`max_episode_length` の行に「系列の範囲」の語がある。§2 の中に `truncation_mode` がある。§5 の中に「RFD0201 の時点の書式」がある。`git grep -n "adr/0102-" -- docs/design/216_top_episode_memory.jp.md` と `adr/0103-` がそれぞれ 1 件以上 |
| 5 | D4 | `git grep -n "init.cpp" -- docs/design/110_agents_and_learning.jp.md` が、§4 の「初期登録」の行に当たらない。§2.1 の中に `CreateStepDiagnosticsProvider` と `AttachSyncFollower` がある。§3 の中と §5 の中のそれぞれに、`GetConfigPrefixes` と `MarkUnusedConfigInventory` がある。§8 の中に `GetConfigPrefixes` がある |
| 6 | D6 | `git grep -n "α − 1" -- docs/design/212_rnd_lifelong_novelty.jp.md` が 1 件以上当たり、当たりの行がどれも「スケーラ」の語を含む。§9.1 の「学習報酬」の行に `decomposed` がある。§9.1 の「clip・倍率 α」の行と §9.2 の「倍率の扱い」の行に、`none` と「1 以上」の語がある。§7 の中に `learning_rate`・`adam_eps`・`weight_decay`・`output_dim`・`head.init`・`target.net`・`predictor.net` がある。§9.1 の中に `reward_scaler_` と `rollout_` がある。§9.4 の中に `reward_scaler.scale` がある。§9.8 の中に「ロック」の語がある |
| 7 | D7 | 設計 214 の §5.3 の中に「選び直」と「差し替えた場合」の語が無く、`adr/0083-` へのリンクがある。§8 の中に `adr/0075-` と `adr/0083-` がある。§3.3 の中に `margin` があり、「skip の損失は 0」が無い。§4.1 の中に `sail.enabled` と `top_episode` がある。§5.1 の中に「重みを掛ける前」が無く、`loss_weight`・`PER`・「通常の行」・「空間」・`soft` がある |
| 8 | D8 | 設計 135 の §7.3 の中に「在庫」の語がある。§7.1 の中に、`running` の既定の `200`（`robust_warmup_count`）がある。135 に `obs_norm.count`・`obs_norm.mean_mean`・`obs_norm.std_mean`・`obs_norm.clip_ratio`・`obs_norm.robust_outlier_ratio`・`obs_norm.mean`・`obs_norm.std` の 7 つがある。§1.3 の中に `PPO` がある。§4 の中に `SweepedHeatMapObserver` がある。§6.1 の中に `EpisodeCapturing` と `learner.enabled` がある。§8 の中に `scaler_test.cpp` と `tensor_store_test.cpp` がある |
| 9 | D9 | ADR 0026 の 3 行目の前に足した注記の行に `0107-series-ranges` と `0095-frame-stack` へのリンクがあり、`git diff HEAD -- docs/adr/0026-atari-env-single-seam-own-preprocessing.md` の差分が、その 1 行（と空行）の追加だけである |
| 10 | D10 | 設計 140 の §6 の中に、`UpdateResult`・`Agent`・`Experience`・`Runner`・`Env` をこの順に含む行（`git grep -n -E "UpdateResult.*Agent.*Experience.*Runner.*Env"`）がある。§6 の中に `ema_alpha` の既定 `0.01` がある。`@episode_end` と `$update_result` を同じ行に含む行がある（直す前の §6 には無い）。§7 の中に `video_codec` と `video_fps` がある |
| 11 | 決定の事項が全部、コードと合う形で書かれている | D1〜D10 の決定の文が書けと定める事項を、読点と「。」で区切って 1 つずつ挙げ、直した文書の中で対応する文を探し、§2 に挙げたコードの行と照らす（人が行う）。対応する文が無い事項が 1 つでもあるか、コードと合わない文が 1 つでもあれば不合格である。項 1〜10 の検索は、この照らしの入口で、検索が通っても事項が欠ければ不合格である |
| 12 | 範囲の外を変えていない | 除くものを、§9.1 の表の 9 つのファイルと、実装の工程が書く記録（実装計画・題材の課題記録・wiki とその記録。新しく作るものを含む）とする。実装の前に、作業ツリーで変更済みか未追跡のファイルから除くものを除いて一覧（前の一覧）にし、それぞれの `git hash-object` を控える。実装のあとに、同じ手順で一覧（あとの一覧）を作る。前の一覧とあとの一覧のファイルの組が同じで、どのファイルも hash が同じなら合格である。除く理由は、この RFD の実装が書き換えるか作るファイルだからである。同じ時期に別の作業（RFD0222 の実装など）が書き換えて組か hash が違ったら、その違いがその作業の差分だけであることを人が確かめる |

## 11. 用語

新しい語は無い。

## 12. 選ばなかった形（材料）

| 形 | 選ばなかった理由 |
|---|---|
| ADR 0026 の注記を課題の方針どおり ADR 0095 へ向ける | 0095 は 0107 に改められた（P5）。古い決定を入口にすると、読んだ人が `frame_stack.*` に書こうとする |
| 設計 216 §5 のログの例を今の書式に書き換える | 検証の記録の節で、当時の出力である（P7 の履歴資料に準じる）。注記で今の書式の節へ案内する |
| `obs_norm.*` の鍵を設計 140 に置く | 部品の鍵は部品の設計文書が書く慣習（P4）。140 は宣言の文法を持つ |
| margin の説明を設計 214 に詳しく書く | 設計 216 §2 に同じ説明がある。写しを増やすと食い違いの種になる |
| ロックなしで読む Trace の経路を、この RFD でロックを取る形に直す | コードの変更で、非ゴール。意図かどうかの判断が要る（D11）。[issue-20261213-52f01c](../management/issues/issue-20261213-52f01c.md) に起票した |

## 13. グリルの材料

- 開発者の発言（2026-12-13）: 「案１と案２をそれぞれRFD化したい。調整要素ないならグリル無しの推奨内容で生成してレビューまで実施。」
- AI の確かめ: 9 件の事実を今のコードで調べ直した（§2）。事実の調べで「判断が要るかもしれない」と挙がったのは 5 件（ADR 0103 の入口の置き場、ログの例を替えるか、margin をどこまで書くか、`obs_norm.*` の置き場、ADR 0026 の注記の向き先）で、どれも P4・P5・P7 から導けるか、課題が挙げる文書に限る細部の推奨で決まった。ゴール・優先度・許容する不利益を開発者に選んでもらう論点（③）は無かった。細部は、開発者の指示を「推奨案で埋める」として扱った。
- AI の案（決定ではない）: Trace の写しの経路がロックなしで学習側のスケーラを読む件は、データの競合のおそれがあり、コードの課題として起こす候補にする（D11）。
