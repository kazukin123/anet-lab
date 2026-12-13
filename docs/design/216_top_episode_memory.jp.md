# 上位エピソード記憶の TD・下限・margin 損失

上位エピソード記憶は、まれに高い報酬を得た経験を、通常の Replay が上書きしたあとも学習に使うための記憶である。RND が新しい状態を探す手掛かりを作るのに対し、こちらは一度得た経験を再利用する。DQN の `learner.top_episode.enabled` で有効にする。[RFD0201](../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) ／ [RFD0216](../memo/0216_top_episode_sail_form_10rfd.md) ／ [RND](212_rnd_lifelong_novelty.jp.md)

## 1. 何を保存するか

`EpisodeCapturingReplayBuffer` は `Push` を通常の Replay に渡し、lane ごとに学習用の外的報酬を足す。写せる長さは `max_episode_length` と通常の Replay の lane の容量の小さいほうである。打ち切りでは、リセット直前の観測が 1 枠使うため、lane の容量から 1 を引いて上限を求める。`exclude` では打ち切りを採否に掛けない。

`TopEpisodeMemory` は写せる末尾の割引なしの報酬の和で順位を付ける。全モードで、和を 10 進の有効数字 6 桁に丸めて比較する。末尾の和が正なら、空きがある場合はそのまま採用する。満杯時は候補と既存の枠を一緒に順位付けし、最下位が既存の枠なら入れ替える。

- `tie.mode = newer` は同点なら古い枠を外す。
- `tie.mode = shorter` は同点ならエピソード全体が短いほうを残す。長さも等しければ、新しいほうを残す。
- `tie.mode = fresh_shorter` は同じ和の中で、期限内を期限切れより上に置く。期限内どうしは `shorter` と同じ順で比べ、期限切れどうしでは最も古い枠を外す。切れた枠も候補に押し出されるまで記憶に残り、引き続き抽選に使える。

長さは lane ごとに前の区切りの次から今回の終端または打ち切りまでに受けた有効な遷移の数。経験の state の `BatchState::active` が偽の行は、報酬、長さ、終了判定のいずれにも使わない。寿命は採用時から次に採否を判定する時点までの exp step の差で測り、設定の値に達したら期限切れになる。Replay 本体へ積む遷移数は `Push` ごとに 有効な行の数だけ増える（未定義なら全 lane）。同じ `Push` で終わった候補は同じ時刻を持ち、lane 番号の小さいものから判定する。採用順で新しさを決める。

採用したときにだけ末尾の遷移を取り出し、別の Replay に写す。コピーの先頭でフレームスタック用の履歴が欠けた遷移は抽選から外す。[RFD0218](../memo/0218_top_episode_shorter_on_tie_10rfd.md)

候補を選ぶ値と学習の目標は別々に計算する。遅い時刻に報酬を得たエピソードも順位に入る一方、各遷移の目標には、その行動のあとに得た報酬が、遠いほど小さく効く。

```mermaid
flowchart LR
    P[Push] --> C[EpisodeCapturingReplayBuffer]
    C -->|append| R[Ordinary Replay]
    C -->|suffix score at episode end| A{TopEpisodeMemory admits?}
    A -->|yes| X[Copy selected suffix]
    R -->|read on admission| X
    X --> T[Second Replay]
    R --> M[MixedReplayBuffer]
    T --> M
    M --> F[Prefetch]
    F --> L[Learner]
```

上位エピソードは別の Replay に1枠1本で保存する。通常の Replay と同じ n-step、フレームスタック、報酬成分を使い、上位からは一様に抽選する。たとえば256行の束のうち32行を上位から引く設定では、上位の抽選可能な遷移が32件に届くまでは256行すべてを通常の Replay から引く。本数が満杯でも、この条件は別に確かめる。[ReplayBuffer](150_replay_buffer.jp.md) ／ [構成を選んだ理由](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md)

[通常の Replay の割引収益欄](../adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md)は、[上位エピソード用の Replay](../../src/algo/dqn/src/dqn_learner.cpp) では無効にする。必要な割引収益は[記憶へ写すとき](../../src/core/base/src/replay_buffer_impl.cpp)に計算する。

## 2. どの損失で学ぶか

記憶の行に掛ける TD を `td.mode` で選ぶ（[ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md)）。`none` は TD を外し、`plain` は通常の目標を使う。`sail` は通常の目標の報酬側に次の SAIL項を加える。

`b = α × clip(max(G, Q⁻(s,a)) − max_j Q⁻(s,j), clip_min, clip_max)`

Q⁻ は現在の状態を target の網で評価した外的の Q。分位点ごとに実空間へ戻してから平均する。記憶の行の n-step 収益へ1回加え、全分位点に同じ値を使う。Munchausen が有効なら両方の項を加え、目標を完成させてから TBO 変換を掛ける。Replay 本体の行と skip の窓の SAIL項は 0。

下限と margin はそれぞれ有効にできる。margin 損失は `max_j[Q(s,j) + width × 1(j ≠ a)] − Q(s,a)`。現在の網が行動を選ぶ Q を使う。価値分解では外的に β 倍の内的を加え、内的側を detach する。TBO の合成と分位点平均は行動選択と同じである。記憶の行動がほかの行動を幅以上上回れば損失と勾配は 0。各損失は重みを掛け、束全体で平均する。

`action_mask` があるとき、両式の最大は合法手の範囲で取る。上位エピソードの SAIL 項は合成の bootstrap でも外的 Q の最大を使う。記憶した行動以外に合法手がなければ margin 損失は 0 になる。

上位の行には内的報酬の損失と skip の損失を掛けず、IS 重みを 1 にする。通常の Replay の優先度は、そこから引いた行だけで更新する。価値を分解する構成では、下限の対象は外的の Head である。[外的と内的の価値の分解](214_value_decomposition.jp.md)

各遷移からエピソード末尾までの割引収益を G とする。Q（QR・IQN では予測分位点の平均）が G を下回るときだけ、その差に Huber 損失を掛ける。Huber の折れ目 κ は、QR・IQN では `learner.quantile_huber_kappa`、それ以外では 1 を使う。κ が 1 で差が 3 なら、重み付け前の損失は 2.5、Q に対する勾配は −1。`learner.use_td_clip` を通常の TD で有効にしても、下限の勾配は残る。Q が目標以上なら下限の損失は 0 になる。

TBO が有効なら G を変換し、モデルが出した変換後の Q と比べる。元の尺度に戻した予測分位点に負値が混じると、変換後の平均が下限に届いても、元の尺度での平均は G を下回り得る。

全行の SAIL項を有効にすると、本体の行と `td.mode = plain` の記憶の行に同じ項が掛かる。記憶専用の `td.mode = sail` との併用は構築時に止まる。全行の SAIL 項（`learner.sail.enabled = true`）と記憶の両方を有効にして `td.mode = plain` を使う場合は、記憶の `truncation_mode = terminal` と全行の `learner.sail.truncation_mode = exclude` が重なると[構築時に止まる](../../src/algo/dqn/src/dqn_config.cpp)。[DQN 系 Agent 6.6](200_dqn_agents.jp.md#66-全行の-sail項)

## 3. 設定と打ち切り

各キーには `learner.top_episode.` を付ける。たとえば上位エピソードの TD に SAIL を使う設定は `learner.top_episode.td.mode = sail`。

| キー | 既定値 | 役割・指定値ごとの動作 |
|---|---|---|
| `enabled` | `false` | `false`：通常の Replay だけを使う。<br>`true`：上位エピソードを別に保存し、通常の Replay と混ぜて学習する。 |
| `episodes` | `16` | 保持するエピソード数の上限 |
| `max_episode_length` | `4096` | 1本からコピーする末尾の長さの上限。記憶を有効にしたときの[下限](../../src/algo/dqn/src/dqn_config.cpp)は、n-step の長さ（無効なら 1）と skip の最大長の大きい方に、1 と [Sample 用 Forwarder が答える系列の範囲](../../src/algo/dqn/src/dqn_learner.cpp)が過去へさかのぼる行数を足した値 |
| `truncation_mode` | `exclude` | `exclude`：打ち切りで終わったエピソードを上位の採用候補から外す。<br>`terminal`：打ち切りで終わったエピソードも候補に含める。採用時の割引収益 G は打ち切りまでの報酬で計算する。 |
| `tie.mode` | `newer` | 同じ点の扱い。第 1 章の `newer`、`shorter`、`fresh_shorter` から選ぶ。 |
| `tie.fresh_shorter.lifetime_steps` | `8000000` | `fresh_shorter` で使う枠の寿命。1 以上の 64 bit 整数。選んだモードや記憶の有効・無効によらず検査する。 |
| `batch_size` | `32` | 1回の更新で上位から引く遷移数。0 以上で[予定に従って変更できる](../../src/algo/dqn/src/dqn_learner.cpp)。記憶が有効なときは[予定の最大値が `learner.replay_batch_size` 未満](../../src/algo/dqn/src/dqn_config.cpp)でなければならない |
| `td.mode` | `plain` | `none`：上位から引いた遷移には TD 損失を掛けない。記憶を有効にするには `lower_bound.enabled` と `margin.enabled` の少なくとも一方を `true` にする。<br>`plain`：上位の遷移にも通常の外的 TD 目標を使う。<br>`sail`：上位の遷移の n-step 収益に、第2章の SAIL 項を1回加えて外的 TD 目標を作る。 |
| `td.sail.alpha` | `0.9` | クリップ後に掛ける係数（予定可） |
| `td.sail.clip_min` | `0` | 非正の下端 |
| `td.sail.clip_max` | `1` | 正の上端 |
| `lower_bound.enabled` | `false` | `false`：下限の損失を使わない。<br>`true`：上位の遷移で、記憶した行動の予測価値が割引収益 G を下回るときだけ、その差に損失を掛ける。 |
| `lower_bound.loss_weight` | `1` | 下限の損失の重み（予定可） |
| `margin.enabled` | `false` | `false`：margin 損失を使わない。<br>`true`：上位の遷移で、記憶した行動の予測価値が他の行動を `margin.width` 以上上回るように損失を掛ける。 |
| `margin.width` | `0.1` | 正の幅 |
| `margin.loss_weight` | `1` | margin 損失の重み（予定可） |

`truncation_mode = terminal` で採用した場合も、通常の TD では元の打ち切りフラグを保ち、リセット直前の次観測から見積もった続きの価値を足す。一方、下限や SAIL に使う G は、打ち切り後の報酬を含まない。打ち切り後の割引収益が負なら G は最後まで続けた場合の収益を上回るため、残りの割引収益が非負と見込めない用途では `exclude` を使う。

有効時は少なくとも1つの損失を選び、外的報酬のスケールを固定する。内的報酬を使うときは価値を分解する。下限と SAIL は保存時の割引収益を使うため、外的 γ を定数にする。margin 単独や通常 TD では γ を予定で変えられる。Munchausen はいずれとも併用できる。モード名と各値の範囲は無効時も検査し、重みと α は有限・非負、クリップの両端と幅も有限とする。

## 4. ログと検証

共通の `TopEpisodeMemory` は格納の完了を通知する。DQN Learner 側でその通知を受け、採用と入れ替えを VERBOSE に1行ずつ残す。元の `source_lane` と `episode_count` は経験を特定し、`slot` は上位エピソード記憶の格納先を示す。入れ替え行には外した経験の `replaced_source_lane` と `replaced_episode_count` も残る。`episode_count` は今回の終了を含む、その lane の通算本数である。同じ Run の学習側の Atari Env 終端ログ（VERBOSE）と照合すると、部屋23に到達したゲームが採用されたかを確認できる。DropMerge では、Learner の VERBOSE 採用行と同じ Run・学習 lane・`episode_count` を持つ DropMerge Env の VERBOSE 終端行から、その局の終了理由・得点（`episode_score`）・手数（`step_count`）を読む。後から調べるときは Run のログファイルを使う。通常画面では非表示で、LogPanel を `verbose` にすると画面でも確認できる。Atari・DropMerge の各 Env と採用側は独立に、各 lane の最初を1として、終端または打ち切りのたびに1回だけ番号を進める。不採用の回も数える。Learner の採用行には、エピソード全体と写した部分の外的報酬の和（ともに割引なし）も残る。全体から写した部分を引いた差が、コピーから外れた正味の報酬で、負にもなり得る。`38_agent_top_episode/16_rank_lost` は、末尾だけを使った結果、採用されなかったか順位が下がったエピソードの Run 全体での累計である。どの部屋のどの時点でその報酬が出たかは、この差や累計からは分からない。

`episodic_life=true` なら、ゲームが続くライフ終了にも番号付きの行を出す。ゲームも終了した場合はゲーム終了行で1回だけ記録する。`false` ではゲーム終了と打ち切りを記録する。抽選した個々の遷移や勾配を追う Trace は追加しない。

採用・入れ替え行は `suffix_reward_sum` の後ろに全体の `episode_length` を出す。入れ替え行では外れた枠の情報が続き、`replaced_episode_count` の後ろに `replaced_episode_length` と `replaced_expired`（期限切れなら 1、ほかは 0）が並ぶ。採否に掛けたエピソードが写せる長さを超え、全体か末尾の和が正なら、最初の 1 本について WARN が出る。WARN は Run ごとに 1 回で、lane、エピソード番号、全体と写せる長さ、コピーの 2 つの上限を示す。DQN でコピーの上限による順位低下を調べるときは、上記の `38_agent_top_episode/16_rank_lost` を参照する。

`metrics.scalar.@top_episode` で学習更新ごとに取得する。記憶行が無い更新と該当の損失が無効な更新では、その指標と EMA の行が出ない。下限が有効な更新の `03_lb_active` が 0 なら、記憶から引いた全行で下限の勾配が 0 だったことを表す。状態の指標は記憶が有効なときに取得する。`13_return_min` と `14_return_max` は丸める前の和を出し、`16_rank_lost` は丸めた和で順位低下を数える。

| 生値 / EMA（38_agent_top_episode） | 計算と条件 |
|---|---|
| `05_sail_bonus` / `06_sail_bonus_ema` | SAIL項の記憶行平均。SAIL 有効時 |
| `07_sail_active` / `08_sail_active_ema` | G が target の最大外的 Q を上回る割合。SAIL 有効時 |
| `09_act_match` / `10_act_match_ema` | 記憶の行動がほかの全行動を上回る割合。記憶有効時 |
| `17_length_min` | 保持するエピソード全体の長さの最小。記憶が空のあいだは出ない |
| `18_length_mean` | 同じく平均。記憶が空のあいだは出ない |
| `19_length_max` | 同じく最大。記憶が空のあいだは出ない |
| `20_length_lost` | 最小の和と同点だが長さで入らなかった累積数。`newer` では 0 |
| `21_mg_loss` / `22_mg_loss_ema` | 重みを掛ける前の記憶行の margin 損失平均。margin 有効時 |
| `23_mg_active` / `24_mg_active_ema` | margin 損失が正の記憶行の割合。margin 有効時 |
| `25_expired_replaced` | 期限が切れていた枠の入れ替えの累積数。`fresh_shorter` 以外では 0 |
| `26_expired_count` | 直近の採否を済ませた時点で残っている期限切れの枠の数。不採用の場合も数え直す。`fresh_shorter` 以外では 0 |

## 5. 実装と検証の記録

[RFD0218 の受入検証](../../src/core/base/testdata/rfd0218/README.md) で、Montezuma の試運転とログの照合を再実行できる。

通常の Replay だけで学ぶときは既定の `DefaultDQNAgent.learner.top_episode.enabled = false` を使う。短い Breakout Run では次を指定した。学習中の報酬のスケールと外的 γ を固定し、上位2本の末尾256 stepまでを保存する。

```ini
DefaultDQNAgent.learner.top_episode.enabled = true
DefaultDQNAgent.learner.top_episode.td.mode = none
DefaultDQNAgent.learner.top_episode.lower_bound.enabled = true
DefaultDQNAgent.learner.top_episode.episodes = 2
DefaultDQNAgent.learner.top_episode.max_episode_length = 256
DefaultDQNAgent.learner.munchausen.enabled = false
DefaultDQNAgent.reward_scaler.use_dynamic_scaling = false
DefaultDQNAgent.reward_scaler.use_auto_post_scale = false
metrics.scalar.$ = metrics.scalar.@min > metrics.scalar.@top_episode
```

採用・入れ替え・混合・不採用時の補充は [Replay の実装](../../src/core/base/src/replay_buffer_impl.cpp)、抽選後の外的・内的・skip 損失の処理と採用通知は [DQN Learner](../../src/algo/dqn/src/dqn_learner.cpp)、片側 Huber は [DQN の数値計算](../../src/algo/dqn/src/dqn_math.cpp)にある。数値の境界、勾配、先読みの有無は [DQN のテスト](../../src/algo/dqn/src/dqn_learner_test.cpp)、打ち切り直後の観測や入れ替え後の抽選は [Replay のテスト](../../src/core/base/src/replay_buffer_test.cpp)からたどれる。

`tmp_rfd0201_verify1_atari_1`（AtariSmoke-01、実 ROM の Breakout）と `tmp_rfd0201_verify1_dropmerge_1`（DropMerge-01）は各16 lane、8,192 exp step。両方の Run で、学習側の全 lane の番号が1から連続した。Atari は終端189件・採用33件（うち入れ替え31件）、DropMerge は終端256件・採用10件（うち入れ替え8件）。全43件の採用について同じ Run・lane・番号の終端行がちょうど1件あった。以下は各 Run の VERBOSE 記録で、時刻を省いている。

> 以下は RFD0201 の時点の書式。現在の[採用ログ](../../src/algo/dqn/src/dqn_learner.cpp)の書式は [§4](#4-ログと検証)を参照。

```text
[V] env.[train].[1]: Life lost. episode_count=1 lives=4
[V] Top episode admitted: source_lane=1 episode_count=1 slot=0 episode_reward_sum=2 suffix_reward_sum=2
[V] env.[train].[10]: Life lost. episode_count=1 lives=4
[V] Top episode replaced: source_lane=10 episode_count=1 slot=0 episode_reward_sum=2 suffix_reward_sum=2 replaced_source_lane=1 replaced_episode_count=1

[V] env.[train].[0]: Episode truncated. Maximum step count exceeded. episode_score=48 step_count=32 x=0.853448 episode_count=1
[V] Top episode admitted: source_lane=0 episode_count=1 slot=0 episode_reward_sum=0.48 suffix_reward_sum=0.48
[V] env.[train].[2]: Episode truncated. Maximum step count exceeded. episode_score=129.4 step_count=32 x=0.853448 episode_count=1
[V] Top episode replaced: source_lane=2 episode_count=1 slot=1 episode_reward_sum=1.294 suffix_reward_sum=1.294 replaced_source_lane=1 replaced_episode_count=1
```

Atari の `metrics.jsonl` では状態を示す `11_count`（保持本数）、`12_transitions`（抽選可能な遷移数）、`15_replaced`（入れ替え累計）、`16_rank_lost`（写せる末尾で順位が落ちた累計）が各59件。記憶が空のときは `13_return_min` と `14_return_max`（順位に使う和の範囲）は出ない。上位から実際に引いた更新について `01_lb_loss`（上位の行だけの重み付け前の平均）、`03_lb_active` と対応する EMA の `02_lb_loss_ema`・`04_lb_active_ema` が各50件出た。測定条件と判定は[実装メモ](../memo/0201_top_episode_memory_sil_lower_bound_20impl.md)にも記録する。

Atari の短い Run では640 exp stepで保持本数0の値があり、同じ step に活動率の行はない。初めて活動率が出た1,792 exp stepでは0.78125（32行中25行）だった。この Run で活動率0の更新は観測されなかった。

### Breakout の速度測定

AtariSmoke-01 の `run.@v5_iqn_impala_x2` を使用した。共通条件は RTX 5090、Release、128 lane、seed 201、batch 128、replay ratio 1、γ=0.997、先読みあり。各 Run で学習待ち4,096 exp stepの後、204,096 exp stepまでの速度97点の中央値を取った。表中のAは変更前、Bは変更後無効、Cは変更後下限有効。Run 名は `tmp_rfd0201_perf1_` に条件名、アンダースコア、巡の番号を続ける（例 `tmp_rfd0201_perf1_C_1`）。測定順は各巡ともA・B・C。

下限有効では `max_episode_length=16384`、保持16本、1バッチ中32行を指定した。速度の測定、終端ログ照合、テストの再現方法は[受入手順](../../src/core/base/testdata/rfd0201/README.md)にまとめた。

| 巡 | A（変更前）exp step/s | B（無効）exp step/s | C（下限有効）exp step/s | C 保持本数 | C 入れ替え | C 活動率の有限値件数 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,290.83 | 6,052.16 | 5,532.83 | 16 | 260 | 1,540 |
| 2 | 5,754.23 | 6,137.76 | 5,818.65 | 16 | 237 | 1,540 |
| 3 | 6,064.89 | 6,154.39 | 5,782.12 | 16 | 232 | 1,540 |

無効時の中央値6,137.76は変更前の最小5,290.83を上回り、有効時の中央値5,782.12は変更前の中央値5,754.23の100.48%で、97%の基準を満たした。1巡目の有効 Run で `01`〜`04` は各1,540件、`13_return_min` と `14_return_max` は各1,541件の値を記録した。各有効 Run は16枠を使い切り、測定区間中に上位から抽選した。

### レビュー修正後の再測定

同じ基準実行体と同じ設定で3巡した。Run 名は前表の `perf1` を `perf2` に替えたもの。各 Run の実効設定、自動終了ログ、学習待ち後の速度97点を再検査した。

| 巡 | A（変更前）exp step/s | B（無効）exp step/s | C（下限有効）exp step/s | C 保持本数 | C 入れ替え | C 活動率の有限値件数 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,143.78 | 4,809.23 | 5,253.86 | 16 | 245 | 1,540 |
| 2 | 5,717.28 | 5,654.29 | 5,721.21 | 16 | 265 | 1,540 |
| 3 | 6,142.08 | 6,305.36 | 5,645.96 | 16 | 248 | 1,540 |

無効時の中央値5,654.29は変更前の最小5,143.78以上。下限有効の中央値5,645.96は変更前の中央値5,717.28の98.75%で、97%の基準を満たした。最初の有効 Run で損失・活動率と各EMAは各1,540件、保持した報酬和の最小・最大は各1,541件だった。
