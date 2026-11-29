# 上位エピソード記憶と SIL の下限の損失

上位エピソード記憶は、まれに高い報酬を得た経験を、通常の Replay が上書きしたあとも学習に使うための記憶である。RND が新しい状態を探す手掛かりを作るのに対し、こちらは一度得た経験を再利用する。**実装状況：設計段階。** このページの設定キーはまだ使用できない。実装時に設定例・ログ・測定結果を追記する。[RFD0201](../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) ／ [RND](212_rnd_lifelong_novelty.jp.md)

## 1. 何を保存するか

`EpisodeCapturingReplayBuffer` は `Push` を通常の Replay に渡し、lane ごとに学習用の外的報酬を足していく。学習上の終端では、Replay にまだ残る末尾のうち `max_episode_length` までを対象とし、その範囲の割引なしの和で `TopEpisodeMemory` が採用を決める。打ち切りは `exclude` なら除く。和が正で、空きがあるか満杯時の最小値以上なら、ここで初めて末尾の遷移を取り出し、別の Replay に写す。入れ替えるのは最小の経験で、同点なら古いものを外す。コピーの先頭でフレームスタック用の履歴が欠けた遷移は抽選から外す。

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

## 2. どの損失で学ぶか

| `learner.top_episode.mode` | 上位から引いた行に掛ける外的の損失 |
|---|---|
| `none` | 上位エピソード記憶を作らない |
| `lower_bound` | 下限の損失 |
| `lower_bound_td` | 下限の損失と通常の TD 損失 |
| `td` | 通常の TD 損失 |

上位の行には内的報酬の損失と skip の損失を掛けず、IS 重みを 1 にする。通常の Replay の優先度は、そこから引いた行だけで更新する。価値を分解する構成では、下限の対象は外的の Head である。[外的と内的の価値の分解](214_value_decomposition.jp.md)

各遷移からエピソード末尾までの割引収益を G とする。Q（QR・IQN では予測分位点の平均）が G を下回るときだけ、その差に Huber 損失を掛ける。Huber の折れ目 κ は、QR・IQN では `learner.quantile_huber_kappa`、それ以外では 1 を使う。κ が 1 で差が 3 なら、重み付け前の損失は 2.5、Q に対する勾配は −1。`learner.use_td_clip` を通常の TD で有効にしても、下限の勾配は残る。Q が目標以上なら下限の損失は 0 になる。

TBO が有効なら G を変換し、モデルが出した変換後の Q と比べる。元の尺度に戻した予測分位点に負値が混じると、変換後の平均が下限に届いても、元の尺度での平均は G を下回り得る。

## 3. 設定と打ち切り

以下は `learner.top_episode.` 配下の設計値である。

| キー | 既定値 | 役割 |
|---|---|---|
| `mode` | `none` | 上位の行に掛ける損失 |
| `episodes` | `16` | 保持するエピソード数の上限 |
| `max_episode_length` | `4096` | 1本からコピーする末尾の長さの上限 |
| `truncation_mode` | `exclude` | 打ち切りで終わった経験を採用候補にするか |
| `batch_size` | `32` | 1回の更新で上位から引く遷移数 |
| `lower_bound.loss_weight` | `1` | 下限だけを掛けるモードでの重み |
| `lower_bound_td.loss_weight` | `1` | TD と併用するときの下限の重み |

`exclude` は打ち切りを候補から外す。`terminal` は打ち切りまでの経験を候補にし、G の計算をそこで閉じる。通常の TD は元の打ち切りフラグと、最後の行動直後・リセット前の次観測を使って、続きの価値を足す。下限が実際に得た報酬だけに基づくことと、通常の TD が先の価値を使うことを両立させる。 打ち切り後に負の報酬が続くと、そこまでの G は、本来の続きまで含む収益を上回り得る。残りの割引収益が非負と見込めない用途では `exclude` を使う。

上位エピソード記憶を使う3モード（`lower_bound`、`lower_bound_td`、`td`）では、内的報酬を使う場合に外的と内的の価値を分解し、外的報酬の尺度を学習中は固定する。`none` では上位エピソード記憶に伴うこれらの制約は掛からない。下限を使う2モードでは、保存時と学習時で下限の意味をそろえるため、外的の割引率は定数、Munchausen は無効とする。

## 4. ログと検証

共通の `TopEpisodeMemory` は格納の完了を通知する。DQN Learner 側でその通知を受け、採用と入れ替えを VERBOSE に1行ずつ残す。元の `source_lane` と `episode_count` は経験を特定し、`slot` は上位エピソード記憶の格納先を示す。入れ替え行には外した経験の `replaced_source_lane` と `replaced_episode_count` も残る。`episode_count` は今回の終了を含む、その lane の通算本数である。同じ Run の学習側の Atari Env 終端ログ（VERBOSE）と照合すると、部屋23に到達したゲームが採用されたかを確認できる。DropMerge では、Learner の VERBOSE 採用行と同じ Run・学習 lane・`episode_count` を持つ DropMerge Env の VERBOSE 終端行から、その局の終了理由・得点（`episode_score`）・手数（`step_count`）を読む。後から調べるときは Run のログファイルを使う。通常画面では非表示で、LogPanel を `verbose` にすると画面でも確認できる。Atari・DropMerge の各 Env と採用側は独立に、各 lane の最初を1として、終端または打ち切りのたびに1回だけ番号を進める。不採用の回も数える。Learner の採用行には、エピソード全体と写した部分の外的報酬の和（ともに割引なし）も残る。全体から写した部分を引いた差が、コピーから外れた正味の報酬で、負にもなり得る。`38_agent_top_episode/16_rank_lost` は、末尾だけを使った結果、採用されなかったか順位が下がったエピソードの Run 全体での累計である。どの部屋のどの時点でその報酬が出たかは、この差や累計からは分からない。

`episodic_life=true` なら、ゲームが続くライフ終了にも番号付きの行を出す。ゲームも終了した場合はゲーム終了行で1回だけ記録する。`false` ではゲーム終了と打ち切りを記録する。抽選した個々の遷移や勾配を追う Trace は追加しない。

`metrics.scalar.@top_episode` の `38_agent_top_episode/03_lb_active` は、上位から引いた行のうち比較目標が Q を上回った割合である。`lower_bound` または `lower_bound_td` の更新で値が **0** の行があれば「上位から引いたが、下限を下回る行はなかった」と読める。この2モードで上位から引かなかった更新では、値の行自体が出ない。`td` では上位から引いたときもこの指標は出ず、行の有無で実抽選を判別できない。性能比較では `lower_bound` を有効にした各 Run の測定区間に、有限な値の行が少なくとも1行あることを確かめる。0 の行も数える。実装前の基準 Run と `mode=none` の Run にはこの条件を課さない。部屋23の特定の経験に勾配が出たかは、この割合からは分からない。
