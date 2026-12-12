# Env の出来事ごとの報酬の設定を `reward` にそろえ、Atari で Life を失った step に報酬を足す RFD

> 2026-12-11 起票（暫定）。質疑を省き、決めきれない点は暫定の既定を置いて §6 の未決表に残した。確定事項の節は置かない。§7〜§11 は §6 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 2026-12-11 改訂: グリルを行って暫定の印を外した。題を範囲に合わせて改めた（起票の題は「Atari で Life を失った step に負の報酬を足す（エピソードは続ける）RFD」）。ゴールから序盤の短縮を外し、効果の測定を範囲の外へ出した。範囲に、Atari の報酬の切り方をモードにすること（`reward_clip` を `reward.mode` へ）と、DropMerge・GridMaze の 8 つの設定キーを同じ型へ移すことを足した。評価用の Env にも同じ報酬を入れる形に改め、失った Life の数のメトリクスを足した。起票の未決表 U1〜U14 の行き先は §6 に書いた。節の番号は起票のときと変わった。起草のあとに、別のモデルの検討を入れた。Life を失ったとみなす条件に、game over の step では前の残機が 1 のときだけ、を足した（残機を残したまま終わるゲームのため）。読まれない設定キーを WARN で知らせる今の仕様は変えないと決めた。あわせて ADR 0106 を起こし、ADR 0014 と ADR 0092 の先頭に注記を足した。レビューの対応で、次を直した。未決表から「担当と時期」を外した（どの枠が、いつ実装するかは、RFD の決定ではない）。NaN と無限大は今も設定の読み取りが止めているので、DropMerge・GridMaze の 8 つの設定キーに検査を足す決定を取り下げた（P37・D12）。game over の step を、補助の NOOP より前の時点と定めた（§7.3）。受入 3・6・8・11・12・13・14・15 を、報酬を足さない実装や、別の値を描くグラフでは通らない形と、数え方の決まった形に改めた。現状の節の数（DropMerge の効く値、報酬の倍率、測定の件数、集計の条件）を出典に合わせた。
> 起点: Montezuma's Revenge の Run を読む 2026-12-09 の会話で、開発者が「Life が減ったら負の報酬を与え、エピソードは終わらせない」案を出した。狙いは、どちらの道に入るか（最終成績）ではなく、序盤の立ち上がりを早めて 1 本の総 step を減らし、seed の本数を稼ぐことだと補った。2026-12-11 に、課題と暫定 RFD を起こすよう指示した（§13）。
> 課題: [issue-20261211-0cb166](../management/issues/issue-20261211-0cb166.md)（Atari の部分）。DropMerge・GridMaze の設定キーを移す部分の課題は、§10 の対応表に書く。
> 関連: [設計 220 AtariEnv](../design/220_atari_env.jp.md)、[設計 120 環境](../design/120_environments.jp.md)、[作業ノート: Atari の学習で Life を失うことの扱い](../../reports/notes/atari_life_loss_handling.md)、[Montezuma's Revenge の RND の実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)、[ADR 0092](../adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md)、[ADR 0106](../adr/0106-env-event-rewards-live-under-a-reward-scope-named-by-event.md)。

## 1. 目的と問題

Montezuma の学習側のゲームは、序盤の数 M step の間、最後を除く Life を全部、開始の部屋で失う（§2.1）。今の AtariEnv は、Life を失ったことに対して報酬を足さない。その step にゲームの点が入れば、ふだんと同じ報酬の変換（`reward_clip` が真なら符号、偽なら生の点。§2.2）をかけて返すだけである。Montezuma の測定では、残機が減った step の生報酬は 102 回とも 0 だった（§2.4）。`episodic_life = false` では、Life を失ってもエピソードは続く。測定した Montezuma の 17 ゲームでは、最後の Life を失った step（残機 1 から 0）が game over だった（§2.3）。Life を失ったことを報酬で知らせる手段が、AtariEnv に無い。

足そうとすると、2 つの問題に当たる。

- **値の単位が、報酬の切り方で変わる。** AtariEnv は `reward_clip` が真なら報酬を −1・0・1 に切り、偽なら生の点を返す（§2.2）。同じ「Life を失ったら −10」でも、切らない構成では鍵（100 点）の 1/10 で、切る構成では報酬の範囲の 10 倍になる。1 つの設定キーでは、どちらの単位かを名前から読めない。
- **出来事に結び付けた報酬の設定の型が、Env ごとに違う。** DropMerge は名前に `penalty` を持つ 4 つの設定キー、GridMaze は `reward_<出来事>` の 4 つの設定キーを持つ（§2.9）。開発者は、DropMerge の `penalty` の形と名前はよく考えて決めたものではなく、これを機に整理したいと述べた（§13）。3 つ目の型を足すと、そろえる量が増える。

この RFD は、出来事に結び付けた報酬の設定を、どの Env でも `<Env>.reward.<出来事の名前>` の型にそろえる。そのうえで AtariEnv に、Life を失った step の報酬に値を足す設定を、報酬の切り方（モード）ごとに持たせる。これで学習の序盤が縮むかは分かっておらず、この RFD では確かめない（§3 の非ゴール）。

## 2. 現状

### 2.1 土台の Run の序盤

2026-12-11 に、今の土台（IQN、n-step 10、RR4、価値の分解、点を切らず 1/1000 倍、replay の全行に SAIL項、学習側に UQE、学習側の ε は全 lane 0.05）の seed 1〜5 の Run を数えた。順に `run_20261207-062523_122_mz_uqe_s1`・`run_20261208-215805_125_mz_uqe_s2`・`run_20261209-103035_126_mz_uqe_s3`・`run_20261210-202049_130_mz_uqe_s4`・`run_20261211-023339_131_mz_uqe_s5`（131 は走行中で、8.5M の手前まで）。

数え方: 学習側のゲームごとの記録（`42_env/episode`）を、終わった時点の経験の step で 0.5M の窓に分けた。鍵は 100 点以上、扉は 400 点以上（鍵と扉 1 枚）のゲームとした。節目は、50 本以上が終わった窓だけを見て、割合が初めて届いた窓の始まりである。

| Run | 0〜3M に終わったゲーム | その長さの中央値（step） | 鍵を取った割合 | 部屋 1 で失った Life（平均） | 鍵が 10% 以上の窓 | 扉が 50% 以上の窓 | 扉が 80% 以上の窓 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 122 | 5,185 本 | 289 | 1.1% | 5.00 | 5.0M | 6.0M | 6.5M |
| 125 | 5,638 本 | 290 | 0.6% | 5.00 | 5.0M | 6.5M | 7.0M |
| 126 | 6,676 本 | 268 | 1.0% | 5.00 | 3.5M | 5.0M | 5.0M |
| 130 | 6,183 本 | 302 | 1.2% | 5.00 | 3.5M | 5.0M | 7.0M |
| 131 | 6,561 本 | 280 | 0.3% | 5.00 | 4.0M | 5.5M | 7.5M |

- 部屋 1 で失った Life は RAM メトリクス `room01_lost`（番地 `0xBA` の減りを、部屋 1 にいる間だけ数える）で、最後の Life は入らない。5.00 は、ゲームの始めの 6 つのうち最後を除く全部を、部屋 1 で失ったことを表す。死に方（落下か、骸骨か）は、この記録では分からない。
- 打ち切りで終わったゲームは、5 本とも 0〜3M には無かった。

序盤の長さを、扉が 50% 以上になる窓で測ると 5.0〜6.5M である。それが半分になると、30M の Run で減るのは 2.5〜3.3M（8〜11%）で、残りの長さ（部屋 22 から部屋 23 へ抜けるまで）は、この計算には入らない。

### 2.2 Life を失ったときの AtariEnv の動き

`AtariEnv::Step` は、frame skip の窓を進めたあとに、ALE の残機を 1 回読み、前の step の値（`current_lives_`）と比べる。`episodic_life = true` で、減っていて、残りが 1 以上なら、学習上の終端にする。`episodic_life = false` では、比べた結果を何にも使わない。返す報酬は、`reward_clip = true` なら窓の生報酬の符号（−1・0・1）、`false` なら生報酬である（[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L1073) の 1073〜1117 行。切る式は 1090〜1092 行）。

`episodic_life` の終端のあとは、補助の NOOP を 1 回打ち、次の `Reset` が FIRE の系列を打ってから残機を読み直す（同じファイルの 1019〜1036 行）。その間の残機の減りは、前の step との比較に入らない。

生スコア（`game_score`）と、最後に報酬が出た step（`last_reward_steps`）は、返す報酬を作る前の生報酬から数える（同じファイルの `AddGameReward`、1008〜1013 行）。返す報酬を変えても、どちらも変わらない。

Env の仕様の `reward_range` は、`reward_clip = true` なら −1〜1、`false` なら float の全範囲である（同じファイルの 883〜885 行）。`src/` と `apps/` で `reward_range` を検索すると（2026-12-11）、読む側は仕様を JSON にする箇所（[rl.cpp](../../src/core/base/src/rl.cpp#L354) の 354〜356 行）だけで、学習は読まない。

`reward_clip` は平らな真偽の設定キーで、コードの既定は真（[AtariEnv.hpp](../../src/env/atari/src/AtariEnv.hpp#L121) の 121 行）、[Atari.txt](../../apps/runner/config/Atari.txt#L1408) の既定も真（1408 行）である。今の Run の構成は 2 つある。切る構成は、−1・0・1 の報酬を倍率 1.0 で学ぶ。切らない構成は、生の点を返す。学習での倍率は、Agent の報酬スケーラの設定で、Run ごとに決める。Montezuma の土台は 0.001 倍である（bat の `R1K=AtariEnv.reward_clip=false DefaultDQNAgent.reward_scaler.constant_scale=0.001`。[11_batch_run.bat](../../apps/11_batch_run.bat#L624) の 624 行）。13 bat の `NOCLIP` の組は 0.005 倍である（[13_batch_run.bat](../../apps/13_batch_run.bat#L42) の 42 行）。倍率 1.0 のまま、点そのものを学んだ Run もある（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)の `noclip`）。

### 2.3 ALE の残機

ALE 0.12.0 の `games/supported/` のヘッダ 104 本で、1 行で書かれた `lives()` の定義を数えた（2026-12-11）。

| 定義 | 本数 | 意味 |
|---|---:|---|
| `isTerminal() ? 0 : <残機>` | 63 | game over で 0 になる。最後の Life も、残機の減りとして見える。Montezuma を含む |
| `return m_lives` | 2 | Alien・Chopper Command。最後の Life が減りとして見えるかは確かめていない |
| `isTerminal() ? 0 : 1` | 2 | Backgammon・Video Checkers。終わると 1 から 0 になる |
| `return 0` | 15 | Pong・Freeway など。残機の減りは起きない |
| `return 1` | 1 | 残機の減りは起きない |
| 上の形に当たらない | 21 | 調べていない |

手元の ROM で、一様乱数の方策のゲームを動かした（ale_py 0.12.0、sticky 0、frame skip 4、2026-12-11）。

- Montezuma の 17 ゲームは、どれも残機 6 で始まり、game over の step に 1 から 0 になった。
- Qbert・Breakout・Kung-Fu Master・Seaquest の各 3 ゲームは、残機が 1 つずつ減り、最後は game over の step に 1 から 0 になった。Pong・Freeway の各 3 ゲームは、残機が 0 のまま変わらなかった。
- Qbert は、game over の数フレーム前に残機 0 を報告することがある（[設計 220](../design/220_atari_env.jp.md#45-報酬と終端) の §4.5）。この場合も、0 になる step は 1 回だけである。

表の 1 行目の 63 本について、終わりの条件（同じ置き場の `.cpp` の、`m_terminal` への代入）を読んだ（2026-12-11）。残機が 0 でなくても終わる条件を持つゲームが、少なくとも 3 本ある。

| ゲーム | 残機が 0 のほかに、終わる条件 | 起きること |
|---|---|---|
| Space Invaders | RAM の 1 ビットが立つ（`some_byte & 0x80`） | 残機が残っていても終わる |
| Haunted House | 壺を持って脱出した（`escaped_with_urn`） | 残機が残っていても終わる |
| Pitfall II | 点が上限に届いた（`m_score == 199000`。残機が 0 の条件は無い） | 残機が残っていても終わる |

この 3 本では、終わりの step に、ALE の `lives()` が残機 k（2 以上のこともある）から 0 になる。Life を失っていなくても、残機の減りとして見える。終わりの条件を RAM の状態の番地だけで書くゲーム（Seaquest・Time Pilot など）は、ソースからは残機との関係が分からず、確かめていない。

### 2.4 死が決まってから残機が減るまでの遅れ

同じ条件で、Montezuma の部屋 1 で Life を失った 100 回を調べた。残機が減った step から k 手さかのぼった状態に戻し、乱数の行動を 60 通り試して、残機が減らずに済む行動の列が 1 つでもある最小の k を求めた。k は中央値 11、90% 点 20、最大 30 だった。残機が減った step の生報酬は、102 回とも 0 だった。102 回は、この測定で動かした 17 ゲーム（§2.3）で残機が減った全部（17 ゲーム × 6 回）で、遅れを調べた 100 回は、そのうち部屋 1 で減った最初の 100 回である。

報酬は、避けられた最後の行動の約 11 手あとに届く。土台の n-step は 10、割引率は 0.997 なので、割引でほとんど縮まず（0.997 の 11 乗は 0.968）、価値の更新 1〜3 回分で元の行動に届く。試した乱数の列は 60 通りなので、k は本当の値より大きめに出うる。

### 2.5 報酬のスケール

土台の 4 本（122・125・126・130）の、学習の更新の数の割合で 1M ごとに分けた窓の平均を読んだ（`77_agent_value`）。

| 値 | 1〜5M の窓の平均の範囲 |
|---|---|
| 外的の Q の、上位 2 行動の差（`13_ext_gap`） | 0.0011〜0.0051 |
| β 倍した内的の Q の、上位 2 行動の差（`14_int_gap`） | 0.0013〜0.0053 |
| 外的の Q（`03_ext_q`） | −0.0006〜0.0756 |

土台は生報酬を 0.001 倍して学ぶ。鍵（100 点）は 0.1 である。Life を失った step に −10 点を足すと、学習では −0.01 になる。

| 1 回に足す値（生の点） | 学習の報酬 | 上位 2 行動の差との比 | Life を 6 つ失ったゲームの合計 |
|---:|---:|---|---:|
| −10 | −0.01 | 2〜9 倍 | −60 点（鍵 0.6 本分） |
| −20 | −0.02 | 4〜18 倍 | −120 点（鍵 1.2 本分） |
| −50 | −0.05 | 9〜45 倍 | −300 点（鍵 3 本分） |

### 2.6 学習側だけに効かせている Atari の設定

学習側と評価側で値を変えている Atari の設定には `episodic_life` がある。学習側は `AtariEnv.episodic_life`、評価側は `run.eval.[<評価の名前>].env.episodic_life = false` の 4 行で戻す（[Atari.txt](../../apps/runner/config/Atari.txt#L1605) の 1605・1606・1623・1821 行。`[greedy_single]` は `[greedy]` を継ぐ）。これはエピソードの区切りの設定で、報酬の設定ではない。

### 2.7 外の事例

- Go-Explore の方策で探索する形は、Life を失っても罰が無いので、危険を越えるために Life を捨てることを覚え、宝の部屋に Life を残さずに着いて先へ進めなかった。手当ては、最初に Life を失った時点でエピソードを終えることで、負の報酬ではない。
- Machado らの §3.1 は、終端に game over の信号だけを使うよう勧める。理由は、ゲーム固有の情報を減らすことと、Life の信号で終える効用が疑わしいことである。
- エピソードを続けたまま負の報酬を与え、与えない形と比べた Montezuma の報告は、見つかっていない。

出典は[作業ノート](../../reports/notes/atari_life_loss_handling.md)の 2026-12-09 の項。

### 2.8 `episodic_life` を使った Run

学習側だけを `episodic_life = true` にした 106・110・109 は、学習側で 400 点以上のゲームが 1M の窓で 50% 以上になり、次の窓も 50% 以上だった最初の窓の始まりが 8M・16M・13M で、しない 112・113 の 7M・5M より早くなかった。この数え方は、§2.1 の節目（0.5M の窓で、割合が初めて届いた窓）と違うので、§2.1 の数と直接には比べない。30M 以降の Greedy の 31〜47% が、開始の部屋のまま 0 点で終わった（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)の探索ブロック36）。Life を失うことを学習に知らせる形でも、終端にする形では序盤は縮まなかった。

### 2.9 出来事に結び付けた報酬の設定の、今の形

| Env | 設定キー | コードの既定 | 設定ファイルの既定（`?=`） | 既定の連鎖で効く値 | 動き |
|---|---|---:|---:|---:|---|
| DropMerge | `time_penalty` | −0.0001 | −0.0001 | 0.0 | 選んだ命令が DROP でない step の報酬に足す |
| DropMerge | `noop_penalty` | −0.001 | 0.0 | 0.0 | 選んだ命令が NOOP の step の報酬に足す |
| DropMerge | `game_over_penalty` | −5.0 | 0 | −10.0 | game over の step の報酬に足す |
| DropMerge | `no_drop_timeout_gameover_penalty` | 0.0 | −10.0 | −10 | NoDropTimeout を終端にしたとき、その step の報酬に足す。今の判定は、`no_drop_timeout_steps` が 1 以上で、ほかの終端と打ち切りが先に起きないまま、DROP しない step の数がその値に届くことである。0 のときは、この理由では終わらない（[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp#L1120) の 1120 行）。`use_no_drop_timeout_gameover = true` のときだけ使う |
| GridMaze | `reward_goal` | 1.0 | 1.0 | 1.0 | ゴールに着いた step の報酬 |
| GridMaze | `reward_hole` | −1.0 | −1.0 | −1.0 | 穴に落ちた step の報酬 |
| GridMaze | `reward_wall` | −0.1 | −0.1 | −0.1 | 壁に当たった step の報酬 |
| GridMaze | `reward_step` | −0.01 | −0.01 | −0.01 | どれも起きなかった step の報酬 |

- 「既定の連鎖で効く値」は、bat の引数を足さない Run で Env が読む値である。DropMerge の既定の連鎖（[DropMerge.txt](../../apps/runner/config/DropMerge.txt#L30) の 30 行の `DropMergeEnv.@baseline > … > E1`）では、`DropMergeEnv.@baseline` が `time_penalty = 0.0`（1680 行）と `game_over_penalty = -10.0`（1682 行）を、`E1` が `no_drop_timeout_gameover_penalty = -10`（203 行）を書く。bat の一部の並びは、引数で −20 を渡す。DropMerge は、4 つとも、効く値とコードの既定が違う。GridMaze は、どれも同じである。
- DropMerge は、起きた出来事の値を全部足す（[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp#L1123) の 1123〜1128・1183〜1190・1202〜1204 行。既定は [DropMergeEnv.hpp](../../src/env/dropmerge/src/DropMergeEnv.hpp#L101) の 101〜104 行と [DropMerge.txt](../../apps/runner/config/DropMerge.txt#L1729) の 1729〜1732 行）。
- GridMaze は、その step の報酬を 4 つの値から 1 つ選ぶ（[GridMazeEnv.cpp](../../src/env/gridmaze/src/GridMazeEnv.cpp#L377) の 377〜398 行）。成功と穴の判定は、報酬の値が `reward_goal`・`reward_hole` と等しいかで行う（同じファイルの 93〜96 行）。既定は [GridMazeEnv.hpp](../../src/env/gridmaze/src/GridMazeEnv.hpp#L31) の 31〜34 行と [GridMaze.txt](../../apps/runner/config/GridMaze.txt#L296) の 296〜299 行。
- どの設定キーも、値は報酬そのものである。符号の検査は無く、`penalty` の名前のキーに正の値を書けば、そのまま足される。
- DropMerge の NoDropTimeout は、打ち切りではなく敗着（終端と負の報酬）にする判断が [ADR 0014](../adr/0014-dropmerge-nodroptimeout-loss-not-truncation.md) にある。その値は `game_over_penalty` と独立に決める。フラグ `use_no_drop_timeout_gameover` は、観測のスカラーの次元（4 か 5）にも結び付く。

9 つの名前（上の 8 つと `reward_clip`）を書く追跡ファイルの数は、§9.2 に置き場ごとに書いた。

### 2.10 評価側の報酬の使われ方

- 評価の Runner は、step の結果を通知に渡すだけで、Replay に入れない（[trainer.cpp](../../src/core/base/src/trainer.cpp#L333) の 333〜340 行）。評価のエピソードの報酬の和は、メトリクスとログ行になる（同じファイルの 403〜405・419 行）。
- 評価の報酬で checkpoint を選ぶ仕組みは無い。`src/` を `best_eval|save_best|best_return|best_score|best_reward` で検索して 0 件だった（2026-12-11）。
- 報酬を学習用と評価用で変える設定は無い。`apps/runner/config` を `run\.eval\.\[[^]]+\]\.env\.` で検索すると 20 行（Atari.txt 11、ImageCls.txt 5、LunarLander.txt 3、GridMaze_muzero.txt 1）で、`reward` か `penalty` を含む行は 0 行だった。bat の同じ形の行は `max_episode_frames` の上書きだけである（11_batch_run.bat と 12_batch_run.bat に 2 行ずつ）。`reward_clip` も評価側で上書きしていない。
- Env が学習用か評価用かで動きを変える前例は、CartPole の初期状態（[CartPoleEnv.cpp](../../src/env/cartpole/src/CartPoleEnv.cpp#L87) の 87 行）と ImageCls のデータの回し方（[ImageClsEnv.cpp](../../src/env/imagecls/src/ImageClsEnv.cpp#L139) の 139・198・222 行）で、報酬を変えるものは無い。DropMerge と GridMaze は、評価用の Env にも同じ報酬を返す。

### 2.11 Atari のメトリクス

- AtariEnv の Step の結果が返すゲーム単位の数は、`game_score`・`game_steps`・`game_frames`・`last_reward_steps`・`since_reward_steps`・`hns57`・`hns49`・`ram_metric.[n]` である。ゲームの途中は途中の値、Life だけの終端は NaN、game over と打ち切りは確定値を返す（[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L1146) の 1146〜1195 行、[設計 220](../design/220_atari_env.jp.md#47-env-accessormodule-インターフェース) の §4.7）。1 ゲームで Life を失った回数は、この中に無い。
- Montezuma だけ、RAM メトリクス `lives_lost`（番地 `0xBA` の減った回数）がある。ゲームごとの記録とログ行に出て、グラフは無い（[Atari.txt](../../apps/runner/config/Atari.txt#L1452) の 1452 行）。最後の Life は入らない。
- 残機のグラフは、今の残機の平均（`42_env/30_lives_mean` など）である（同じファイルの 1665・1666・1694・1695・1717・1718・1740・1756 行）。
- ゲーム完了のログ行（`Game over.` と `Game truncated by max_episode_frames.`）は、`since_reward_steps=<値>` のあとに RAM メトリクスが続く（[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L985) の 985〜1006 行）。この行を読む道具は [rfd0218 の受入の道具](../../src/core/base/testdata/rfd0218/acceptance.py#L24) で、行の先頭と `game_steps`・`episode_count` だけを照らす（24〜27 行）。

## 3. ゴールと非ゴール

ゴール:

1. AtariEnv で、Life を失った step の報酬に、設定した値を足せる。既定では足さない。値は、報酬の切り方（モード）ごとの設定キーに持つ。
2. 足しても、エピソードの区切り、観測、生スコアは変わらない。評価用の Env にも同じ報酬が入る（学習用と評価用で報酬を変えない）。
3. 出来事に結び付けた報酬の設定が、どの Env でも 1 つの型（`reward` のスコープに出来事の名前）にそろう。DropMerge と GridMaze の報酬の値は変わらない。
4. 題材の課題（§10 の対応表）がすべて片付く。

非ゴール:

- 学習の序盤を縮めること、どちらの道に入るか、最終成績、Run ごとのぶれを変えることは、この RFD では狙わず、確かめない。消える案は「土台と 1 つの設定だけが違う Run を組んで序盤を比べる」（起票の §8）である。開発者が、序盤の短縮はゴールにせず、効かなくても仕組みは残し、効果の測定は Atari の枠で行うと述べた（§13）ことによる線引きで、制約ではない。測定は起票の候補にする。
- RAM の値や部屋の番号で報酬を変えない。「落下で死んだときだけ」「部屋 1 で死んだときだけ」の形が消える。ゲームの仕様を変えず、RAM で報酬を足さないという開発者の線による本当の制約である（P9）。
- 既定のプロトコル（`AtariEnv.@v5_noop0` など）の動きは変えない。消える案は「既定で 0 でない値を足す」「プロトコルのプロファイルに値を書く」である。`life_loss` に 0 でない値を書いた Run は、Life の情報を使わない公開の成績と同じ条件にならない（P8）。公開の条件で比べる Run には書かない、という使い分けで、設定で切れるので制約ではない。
- Env 共通の仕組み（どの Env にも効く報酬の整形の層）は作らない。消える案は「汎用の層が出来事と値の表を持ち、Env が出来事を知らせる」である。出来事を知るのは各 Env で、そろえるのは設定の型だけで足りる（P16）。あとで移せるので、本当の制約ではない。
- DropMerge・GridMaze の報酬の値、足し方（DropMerge は足す、GridMaze は 1 つ選ぶ）、コードの既定は変えない。消える案は「設定ファイルとコードで違う既定をそろえる」「GridMaze を足す形にする」である。値と動きを変えると、名前の移行と成績の変化が 1 つの変更に混ざるための線引きで、制約ではない。
- GridMaze の、報酬の値に頼る判定は直さない。成功と穴を、報酬の値が `goal`・`hole` の値と等しいかで判定し、仕様の報酬の範囲の上限を `goal` の値と決め打ちしている（§2.9、[GridMazeEnv.cpp](../../src/env/gridmaze/src/GridMazeEnv.cpp#L187) の 187・188 行）。消える案は「出来事を、報酬の値からではなく、起きたことから判定する」である。2 つの報酬に同じ値を書く設定や、`goal` より大きい値を書く設定で崩れるが、今の既定では起きない。上の行の線（動きを変えない）による線引きで、別の関心として [issue-20261111-6c0bf1](../management/issues/issue-20261111-6c0bf1.md) が扱う。制約ではない。
- DropMerge の NoDropTimeout の 3 つの設定（`no_drop_timeout_steps`・`use_no_drop_timeout_gameover` と、その報酬）を、モードの形（`no_drop_timeout.mode`）へ組み替えない。消える案は「NoDropTimeout のまとまりごと ADR 0092 の形へ移す」である。フラグが観測の次元に結び付くので（P32）、別の関心として [issue-20261211-e3dc7e](../management/issues/issue-20261211-e3dc7e.md) が扱う。制約ではない。
- 序盤のあとに値を 0 へ下げる予定は入れない（値は一定）。消える案は「step に応じて値を下げる予定の設定」である。先送りで、理由は実験の結果が要ることである。再開の条件は、Atari の枠の測定で、序盤は縮んだが部屋 22 から先が遅れる、と出たときである。あとで足せるので制約ではない。
- Env の既定の側に書いた読まれない設定キーを ERROR にする仕組みは足さない（今は WARN だけ。P38）。消える案は「読まれない設定キーの一覧を、WARN でなく ERROR にする」である。この案は、読まれなくても誤りでない設定キーの見分けを Run で確かめてから決めるとして、ADR 0071 が先送りしている（P40）。汎用の設定の読み取りの関心で、どの Env にも Agent にも効く。開発者が、WARN で知らせる今の仕様のままでよいと述べたので（D22）、起票の候補にもしない。制約ではない。

## 4. 前提

確かめの列は、グリル（2026-12-11）の結果である。P1〜P12 は goal anchor で示し、説明が要る番号は挙がらなかった。P13〜P32 は 1 つの論点に添えた前提、P33〜P41 は起草（別のモデルの検討を含む）で足した前提である。P7 は、goal anchor では「Env が読まない設定キーがあると、Run の組み立てで止まる」と示した。起草の点検で、止まるのは評価の定義の下に書いた設定キーだけと分かったので、P7 を改め、P38 を足した。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実（測定） | 土台の 5 本は、0〜3M に終わったゲームの 0.3〜1.2% しか鍵を取らず、最後を除く Life を全部、部屋 1 で失った。扉が 50% 以上になる窓は 5.0〜6.5M | §2.1 | 済み |
| P2 | 事実（コード） | Step は窓の終わりに残機を 1 回比べ、`episodic_life = false` ではその結果を使わない。生スコアは返す報酬より前に数える | §2.2 | 済み |
| P3 | 事実（測定・コード） | Montezuma の最後の Life は、game over の step に残機 1 から 0 への減りとして見える。残機の無いゲームでは減りが起きない | §2.3 | 済み |
| P4 | 事実（測定） | 避けられた最後の行動から残機が減るまでは、中央値 11 手、最大 30 手 | §2.4 | 済み |
| P5 | 事実（測定） | 序盤の上位 2 行動の Q の差は 0.001〜0.005。−10 点は学習で −0.01、鍵は 0.1 | §2.5 | 済み |
| P6 | 既存部品の働き | DropMerge の `*_penalty` は、値のまま step の報酬に足し、生スコアを変えない | §2.9 | 済み |
| P7 | 既存部品の働き | 評価の Env は `AtariEnv.*` を継ぎ、`run.eval.[<評価の名前>].env.*` で上書きする。評価の定義の下（`run.eval.[<評価の名前>].*`）に書いた設定キーは、読まれなければ Run の組み立てで ERROR で止まる | [trainer.cpp](../../src/core/base/src/trainer.cpp#L1128) の 1128・1158・1159 行 | 済み |
| P8 | 事例 | Machado らは終端に game over の信号だけを使うよう勧める。負の報酬の形を比べた報告は見つかっていない | §2.7 | 済み |
| P9 | 守る線 | Atari のゲームの仕様を変えず、RAM で報酬を足さない。残機は ALE の標準の信号で、`episodic_life` もこれを使う | 開発者の発言（以前からの方針。§13）、§2.2 | 済み |
| P10 | 既存部品の働き | 上位エピソード記憶は、学習の報酬の割り引かない和で順位を付け、和が正のものだけを採る。replay の全行の SAIL項は、実際の割引収益 G を使う | [設計 216](../design/216_top_episode_memory.jp.md#L9) の 9 行、[設計 200](../design/200_dqn_agents.jp.md#66-全行の-sail項) の §6.6 | 済み |
| P11 | 事実 | 足した報酬で序盤が縮むか。縮むなら、どの大きさか | 欠け（前提なしで決めた。測定は範囲の外） | 済み |
| P12 | 事実 | 序盤の部屋 1 の死が、落下によるものか | 欠け（前提なしで決めた。結果によらず形は変わらない） | 済み |
| P13 | 過去の判断 | モードで使うかどうか・意味・単位・適した値が変わる設定キーは、関心のスコープに `mode` を置き、モードの名前の名前空間に持つ。沿わない今あるまとまりに設定キーを足す・変えるときは、まとまりごと同じ変更で移す。値を選ぶだけのモードは平らでよい | [ADR 0092](../adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md)、[実装 レビュー観点](../quality/impl.md#名前)の「名前の付け方」の 10 | 対象外 |
| P14 | 事実（コード） | `reward_clip` は平らな真偽の設定キーで、既定は真 | §2.2 | 対象外 |
| P15 | 事実（設定） | 切る構成の報酬は −1・0・1、切らない構成の報酬は生の点で、単位が違う。学習での倍率は Run ごとの設定で、切る構成は 1.0、切らない構成の Montezuma の土台は 0.001 である。同じ値を足しても、効く大きさが 2 つの構成で違う | §2.2、§2.5 | 対象外 |
| P16 | 事実（コード） | 出来事に結び付けた報酬の設定は、今 2 つの型（DropMerge の `<出来事>_penalty` と GridMaze の `reward_<出来事>`）がある。値は報酬そのもので、符号の検査は無い | §2.9 | 対象外 |
| P17 | 開発者の方針 | 値が負であることの検査は要らない。DropMerge の `penalty` の形と名前は、よく考えて決めたものではない。これを機に整理したい | 開発者の発言（2026-12-11。§13） | 対象外 |
| P18 | 事実（検索） | 9 つの名前を書く追跡ファイルの数と、置き場ごとの内訳 | §9.2 | 対象外 |
| P19 | 事実（コード） | `episodic_life` の終端の条件は「減って、残りが 1 以上」である。Qbert は game over の数フレーム前に残機 0 を報告することがある | §2.2、§2.3 | 対象外 |
| P20 | 事実（測定） | ALE の残機の定義はゲームで違う。Alien・Chopper Command は、最後の Life が減りとして見えるかを確かめていない | §2.3 | 対象外 |
| P21 | 既存部品の働き | DropMerge と GridMaze は、評価用の Env にも同じ報酬を返す | §2.10 | 対象外 |
| P22 | 既存部品の働き | Env が学習用か評価用かで動きを変える前例は、CartPole の初期状態と ImageCls のデータの回し方で、報酬を変えるものは無い | §2.10 | 対象外 |
| P23 | 事実（検索） | bat の評価側の Env の上書きは `max_episode_frames` だけである | §2.10 | 対象外 |
| P24 | 事実（検索） | 報酬を学習用と評価用で変える設定は 0 行。`reward_clip` も評価側で上書きしていない | §2.10 | 対象外 |
| P25 | 既存部品の働き | 評価の報酬を読むのは、メトリクス・ログ・表示だけである。Replay に入らず、checkpoint の選択にも使わない | §2.10 | 対象外 |
| P26 | 事実（コード） | Atari の Step の結果が返す数に、1 ゲームで Life を失った回数は無い | §2.11 | 対象外 |
| P27 | 事実（設定） | Montezuma だけ RAM メトリクス `lives_lost` があり、記録とログ行に出る。最後の Life は入らない | §2.11 | 対象外 |
| P28 | 開発者の方針 | メトリクスの EMA は最初から置く。受入後の開発者指定により、Evaluation Trace の Life 回数と直近の報酬からの step 数は任意表示とする | 開発者の発言（以前からの方針。§13） | 対象外 |
| P29 | 事実（導出） | 切らない構成では、評価の報酬の和と生スコアの差から、足した合計を逆算できる（`episodic_life = true` の Env では、補助の NOOP と FIRE の報酬の分だけずれる）。切る構成では、生スコアからは逆算できず、Life を失った回数が要る。回数があれば、点が入った回数を「報酬の和 − 足す値 × 回数」で戻せる（収めた step があると、その分だけずれる） | §7.3 の式 | 対象外 |
| P30 | 事実（コード） | DropMerge の `no_drop_timeout_gameover_penalty` は、`use_no_drop_timeout_gameover = true` のときだけ使われる | §2.9 | 対象外 |
| P31 | 守る線 | 名前の付け方の 10 は、有効フラグで使うかどうかが変わる設定キーにも当たる | [実装 レビュー観点](../quality/impl.md#名前)の「名前の付け方」の 10 | 対象外 |
| P32 | 過去の判断 | DropMerge の NoDropTimeout は敗着にする。値は `game_over_penalty` と独立に決める。フラグは観測の次元にも結び付く | [ADR 0014](../adr/0014-dropmerge-nodroptimeout-loss-not-truncation.md)、§2.9 | 対象外 |
| P33 | 既存部品の働き | 選んだモードで結果を変えない設定キーは黙って読み、値域だけ検査する | [ADR 0091](../adr/0091-config-keys-idle-under-chosen-mode-or-intended-pause-are-range-checked-not-notified.md) | 対象外 |
| P34 | 既存部品の働き | `episodic_life` の終端のあと、`Reset` が残機を読み直す。補助の NOOP と FIRE の間の減りは、前の step との比較に入らない | §2.2 | 対象外 |
| P35 | 既存部品の働き | 固定の比較資材 `rfd0072` は、manifest の固定コミットの設定ファイルを取り出して解決し、解決した値だけを比べる。Env は作らない | [prepare.py](../../src/core/base/testdata/rfd0072/prepare.py#L37) の 37〜49 行、[config_baseline_test.cpp](../../src/core/base/src/config_baseline_test.cpp#L171) の 171〜237 行 | 対象外 |
| P36 | 既存部品の働き | bat の並びは、exe を起動時に写し、設定ファイルを Run ごとに読む。設定キーを移すと、古い exe は新しい名前を読まず、止まらずに、旧い名前のコードの既定で走る。DropMerge は、コードの既定と、既定の連鎖で効く値が違うので（§2.9）、報酬が変わる | P38、§2.9、開発者の発言（以前からの方針。§13） | 対象外 |
| P37 | 既存部品の働き | 数の設定値の、空、数として読めない文字列、NaN、無限大は、設定の読み取りが ERROR で止める。文は `ConfigData::Read failed. key=<設定キーの全名> value="<指定値>" expected=float` で、値域は出ない | [config.cpp](../../src/core/base/src/config.cpp#L64) の 64〜95 行（有限かの検査は 89〜93 行）・449〜458 行、[config_test.cpp](../../src/core/base/src/config_test.cpp#L351) の 351〜372 行 | 対象外 |
| P38 | 既存部品の働き | Env の既定の側（`AtariEnv.*`・`DropMergeEnv.*`・`GridMazeEnv.*`。bat の引数で渡す分を含む）に書いた設定キーは、読まれなくても Run が止まらない。最初の step の前に WARN `Unread config keys` に名前が出るだけで、Env は、読む設定キーの既定の値で動く | [RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp#L568) の 568 行、[config.cpp](../../src/core/base/src/config.cpp#L416) の 416〜427 行 | 対象外 |
| P39 | 事実（コード） | 残機が 0 でなくても終わるゲームがある（Space Invaders・Haunted House・Pitfall II）。終わりの step に、残機は k から 0 になり、Life を失っていなくても減りとして見える | §2.3 | 対象外 |
| P40 | 過去の判断 | 読まれない設定キーは、実体化したカタログ項目（評価の定義、Actor、NN の block など）では構築時に止め、それ以外は Run の構築の終わりに WARN で一覧する。一覧を最初から ERROR にする案は、実績を見てから決めるとして先送りしている | [ADR 0071](../adr/0071-warn-means-user-must-fix-and-unread-config-leaves-are-detected.md) | 対象外 |
| P41 | 守る線 | 不正値や範囲外の値など、意味が破綻する設定は、ERROR で止める。黙って既定の値へ替えず、範囲の外の値を収めて読み替えない | [AGENTS.md](../../AGENTS.md) の設定値の扱いの箇条（465・466・468 行） | 対象外 |

## 5. 確定事項

グリル（2026-12-11）で決めた。D1〜D10 は 1 問ずつ聞いた決定、D11〜D21 は細部の一覧（推奨の既定で埋める、と開発者が答えた）である。D22 は、起草の点検で前提の誤り（P7）が見つかったあとに、1 問で聞いた決定である。D6 の game over の step の条件は、別のモデルの検討で見つかった前提（P39）を受けて、1 問で聞いて足した。選ばなかった形は §12 に書いた。

| 番号 | 決定 | 理由と依存 |
|---|---|---|
| D1 | Life を失ったことは、AtariEnv が `Step` の返す報酬に値を足して知らせる。生スコア（`game_score`）と `last_reward_steps` には入れない | 残機を知るのは AtariEnv で、生スコアは返す報酬より前に数えるので変わらない（P2）。Agent が残機を読む形は、汎用の層がゲームの語を知ることになる |
| D2 | 報酬の切り方を、モード `AtariEnv.reward.mode`（`raw`＝切らない、`clip`＝−1・0・1 に切る）にする。`reward_clip` は消す。足す値は、モードごとの設定キー（`reward.raw.life_loss` と `reward.clip.life_loss`）に持つ | 足す値の単位と適した大きさが、切り方で変わる（P15）。ADR 0092 は、そういう設定キーをモードの名前空間に持ち、沿わないまとまりは同じ変更で移すと決めている（P13）。`reward_clip` は平らな真偽なので（P14）、モードへ移す。値の語は、広く使われる reward clipping の語に合わせた `clip` と、その対の `raw` にした |
| D3 | `clip` のモードでは、切った報酬に値を足したあと、−1〜1 に収める | 切る構成の報酬が −1〜1 に収まる、という今の性質を保つ（依存: D2）。収めないと、仕様の報酬の範囲と、切る構成を前提にした倍率 1.0（P15）が崩れる。収めるのは返す報酬の定義で、設定値を黙って直すことではない（設定値は D12 で −1〜1 だけを受ける） |
| D4 | 出来事に結び付けた報酬の設定は、`<Env>.reward.<出来事の名前>` に置く。値は報酬そのもので、符号は自由である。名前に符号の語（`penalty`・`bonus`）を使わず、符号を検査しない | 今ある 2 つの型（P16）のどちらも、値は報酬そのものである。開発者が、負の検査は要らず、`penalty` の形を整理したいと述べた（P17）。`reward` のスコープは、D2 の `reward.mode` と同じ階層になる |
| D5 | 今ある 8 つの設定キー（DropMerge 4、GridMaze 4）も、この RFD で D4 の型へ移す。報酬の値と足し方は変えない。旧い 9 つの名前（8 つと `reward_clip`）は消し、別名や互換の読みを置かない | ゴール 3。Atari だけを新しい型で足すと、3 つの型が並ぶ期間ができる（P16）。あとで移しても、移す設定キーは同じ 8 つで、直す量は変わらない（P18）。並ぶ期間を作らないことを、開発者が選んだ（§13）。別名を残すと、2 つの名前が読める状態が続く。値と足し方を変えない線は §3 の非ゴールに書いた。帰結: 旧い名前を Env の既定の側に書いた設定（bat の引数を含む）は、止まらずに、WARN とともに新しい設定キーの既定で走る（P38）。今も動かす bat と道具は同じ変更で直し（D18）、走行中の並びは §9.3 のとおり扱う。依存: D4 |
| D6 | Life を失ったとみなすのは、frame skip の窓の終わりの残機が、前の step より小さい step である。ただし、game over の step（frame skip の窓の終わりに、ALE がゲームの終わりを報告した step。補助の NOOP より前の時点で見る）では、前の残機が 1 のときだけとみなす。最後の Life（game over の step の 1 から 0）は含む。1 つの step で 2 つ以上減っても 1 回だけ足す。増えたときは足さない | 今の比較を使える（P2・P3）。最後の Life だけを除くと、最後の 1 つを捨てるほうが得になる。残機が残っていても終わるゲームでは、終わりの step に残機が 2 以上から 0 になるが、Life は失っていない（P39）。その step を除くために、game over の step の条件を足した。開発者が、この形を選んだ（§13）。帰結: 前の残機が 1 のときに同じ終わり方をすると、最後の Life と見分けられないので数える。最後の Life を 2 以上から 0 と報告するゲームがあれば、最後の 1 回を数え落とす（そういうゲームは見つかっていない。確かめたのは §2.3 の 5 本である）。Alien と Chopper Command では、最後の Life が減りとして見えるかを確かめていない（P20）。見えないゲームでは、最後の Life には足されない |
| D7 | 評価用の Env にも、同じ報酬を入れる。評価側で 0 に戻す行は、設定ファイルに置かない | 報酬を学習用と評価用で変える設定は今 0 行で（P24）、DropMerge と GridMaze も同じ報酬を返す（P21）。評価の報酬はメトリクスとログにしか使わず（P25）、成績は生スコアで読める。評価側だけ戻したい Run は、上書きの層（`run.eval.[<評価の名前>].env.reward.raw.life_loss = 0`）で書ける（P7）。帰結: 切らない構成の評価の報酬の和は「生スコア ＋ 足した合計」になり（`episodic_life = true` の Env では、補助の NOOP と FIRE の報酬の分だけずれる）、切る構成では、評価の報酬の和が「点が入った回数」そのものではなくなる（P29）。足した Run では、D8 の数を使って §7.3 の式で戻すか、生スコアで読む。切る構成の式は、足したあとに −1〜1 へ収めた step があると、その分だけずれる（§7.3） |
| D8 | AtariEnv が、1 ゲームで Life を失った回数 `life_loss_count` を数えて出す。D6 と同じ step に 1 増やし（1 つの step で 2 つ減っても 1 と数える）、足す値が 0 でも数える。RAM は読まない。ゲームごとの記録、ログ行、グラフに出す。Evaluation Trace では列を指定して表示できる | 足した合計を読むには回数が要り（P29）、今は無い（P26）。Montezuma の `lives_lost` は RAM によるもので、最後の Life が入らず、ほかのゲームに無い（P27）。新しい仕組みは先にメトリクスを置く方針による（P28）。Montezuma では、game over で終わるゲームの値はほぼ 6 で一定になる。依存: D6 |
| D9 | DropMerge の 4 つ目の設定キーは `DropMergeEnv.reward.no_drop_timeout` にする。フラグ `use_no_drop_timeout_gameover` と `no_drop_timeout_steps` は変えない | D4 の型にそろえる。この設定キーは、フラグが真のときだけ使われる（P30）ので、名前の付け方の 10 に当たりうる（P31）。有効フラグを 2 値のモードと読めば、ADR 0092 の「沿わない今あるまとまりの設定キーを変えるときは、まとまりごと同じ変更で移す」（P13）に沿わない。この RFD は、出来事の報酬を `reward` に置く決まりを先に立て、出来事が起きない設定では使われないまま読むことを、決まりと ADR 0106 に書く（D19）。ADR 0092 の先頭には、この扱いを指す注記を足した。NoDropTimeout のまとまりをモードの形へ移す仕事は、フラグが観測の次元に結び付くので（P32）、別の関心として [issue-20261211-e3dc7e](../management/issues/issue-20261211-e3dc7e.md) が扱う（§3 の非ゴール） |
| D10 | DropMerge の `time_penalty` は `reward.no_drop`、`noop_penalty` は `reward.noop`、`game_over_penalty` は `reward.game_over` にする。GridMaze は `reward.goal`・`reward.hole`・`reward.wall`・`reward.step` にする | 出来事の名前にする（D4）。`time_penalty` は、DROP でない step に足すので（§2.9）、時間ではなく「DROP しなかった」を名前にした。`no_drop_timeout` と語がそろう |
| D11 | 既定は、`AtariEnv.reward.mode` が `clip`、`life_loss` はどちらのモードも 0 である。0 は「0 を足す」で、特別な意味を持たせない | 今の `reward_clip` の既定（真）と同じ動きになる（P14）。既定では足さない（ゴール 1）。依存: D2 |
| D12 | 値の検査は、`reward.raw.life_loss` は有限な実数、`reward.clip.life_loss` は −1〜1 の実数だけを受ける。`reward.mode` は `raw` と `clip` だけを受ける。DropMerge と GridMaze の 8 つの設定キーは、有限な実数だけを受ける。外れた値は、構築時に ERROR で止める。足す検査は、`reward.mode` の語と、`reward.clip.life_loss` の −1〜1 の 2 つである。NaN と無限大は、今ある設定の読み取りが止めるので（P37）、Env に検査を足さない。選んでいないモードの設定キーと、有効フラグが偽のときの `reward.no_drop_timeout` も、読んで値域を検査し、通知はしない。符号は検査しない | `clip` は −1〜1 に収めるので（D3）、範囲の外の値は書いた値と違う動きになる。選んでいないモードの扱いは ADR 0091 による（P33）。符号は D4 による。NaN と無限大は、数の設定値の読み取りが、どの設定キーでも止めている（P37）。8 つの設定キーも今その読み取りを通るので、名前を移しても止まる。意味が破綻する設定は止める決まり（P41）は、これで満たされる。値と足し方を変えない線（§3 の非ゴール）には触れない。別のモデルの検討を受けて、8 つの設定キーに有限かの検査を足すといったん決めた。レビューの対応で、今も止まっていると分かったので、検査を足す決定は取り下げた |
| D13 | `episodic_life = true` との併用は許す。Life を失って終端になる step にも足す。終端のあとの補助の NOOP と FIRE の間の減りは、足さず、数えない | 関心が独立で、止める理由が無い。補助の間の減りは、今の比較に入らない（P34）。依存: D6 |
| D14 | Env の仕様の報酬の範囲は、`clip` は −1〜1、`raw` は今のまま（float の全範囲）にする | D3 で −1〜1 に収まるので、今の範囲が正しいままである。範囲を広げることになるのは、`clip` で収めない形（§12.2）だけで、その形は D3 で選ばなかった |
| D15 | 上位エピソード記憶の順位は変えない。足した報酬を含む学習の報酬の和で並べる | 記憶は学習の報酬の和で並べる（P10）。消える案は「足した報酬を除いた和で並べる口を足す」で、Env の報酬の内訳を汎用の層へ運ぶことになる。今の土台はこの記憶を使っておらず、要るときに別に決められるので、制約ではない。帰結: 和が正のものだけを採るので、足す値が大きいと、点を取ったゲームが記憶に入らなくなる（§12.4） |
| D16 | `life_loss_count` は、Step の結果のスカラーとして返す。ゲームの途中は途中の値、Life だけの終端は NaN、game over と打ち切りは確定値にする。次のゲームの始めに 0 へ戻す | 今あるゲーム単位の数（`game_steps` など）と同じ成立条件にそろえる（§2.11）。依存: D8 |
| D17 | グラフは、Atari の既定の連鎖（`metrics.scalar.M1`）に 8 本置く。tag は `42_env/32_life_loss_mean`・`42_env/33_life_loss_mean_ema`、`51_eval1` と `52_eval2` の `32_life_loss_mean`・`33_life_loss_mean_ema`、`53_evalg` と `54_evalgs` の `32_life_loss_mean` である。ゲームごとの記録の 5 つの定義にも足す。Evaluation Trace の 2 列は任意表示にする | 残機のグラフ（30・31 番）の隣で、番号が空いている（§7.5）。EMA は、今ある残機のグラフと同じ 3 つの群（`42_env`・`51_eval1`・`52_eval2`）に最初から置く（P28）。既定の連鎖に足すのは新しい tag だけで、今ある tag の値は変わらない。依存: D8・D16 |
| D18 | bat の 3 本（11・12・13）の旧い設定キーを直す。過去の記録（実験記録、ほかの RFD、課題、サーベイ）と、固定の比較資材 `rfd0072` の旧い期待値、受入の Run の設定の写し `rfd0092` は直さない | bat は今も動かす並びである。旧い設定キーを渡すと、新しい exe は止まらずに WARN だけを出し、新しい設定キーの既定（Atari は `clip`、DropMerge の NoDropTimeout の報酬は −10）で走るので、意図と違う Run になる（P38）。消える案は「旧い名前を書く追跡ファイルを、すべて新しい名前に置き換える」である。過去の記録は当時の設定を書いたもので、書き換えないのは規約による本当の制約である。`rfd0072` は固定コミットの設定を解決した値で、Env を作らないので、旧い名前のまま通る（P35）。線引きの全体は §9.2 |
| D19 | 名前の付け方の規約に、出来事に結び付けた報酬の設定の決まりを 1 項足し、ADR を 1 本起こす | 次に Env へ報酬の設定を足すときの基準になる。D9 の判断（出来事が起きない設定では使われない設定キーを、`reward` に置く）を、決まりとして残す |
| D20 | RFD のファイル名は変えない。[Atari.txt](../../apps/runner/config/Atari.txt) に、この設定を使う Run プロファイルは置かない。性能の受入は持たない | 消える案は「題に合わせてファイル名を改める」と「値を書いた Run プロファイルを置く」である。ファイル名は、課題と wiki が指していて、改めても得るものが少ない。使う Run の値は、Atari の枠で決める（§3 の非ゴール）。どちらも、あとで変えられるので制約ではない。step ごとの追加は、今ある残機の比較の結果による足し算 1 回と、数の加算 1 回である（§7.7） |
| D21 | 実装は段階に分けない。Atari の部分と、DropMerge・GridMaze の移行を、1 つの変更で入れる | 規約（D19）が、3 つの Env の設定と同じ時点でそろう。消える案は「Atari の部分を先に入れ、DropMerge・GridMaze の移行をあとの変更にする」で、2 つの型が並ぶ期間ができる。開発者が分け目を求めていないので分けない。制約ではない。決めるのは、実装とレビューを 1 回で行うことで、コミットの切り方は縛らない。ただし、1 つの Env のコードと、その Env の設定ファイル・bat は、同じ時機に入れる。別の時機に入れると、片方の名前が読まれないまま、Run が既定の値で走る（P36・P38） |
| D22 | 読まれない設定キーの扱いは変えない。旧い名前を Env の既定の側に書いた Run は、止めずに、今の仕様どおり WARN `Unread config keys` で知らせる。止める仕組みは、この RFD で足さず、起票の候補にもしない | 開発者が、WARN のログで知らせる今の仕様のままで問題ないと述べた（§13）。設定と exe に少し違いがある状態の Run を、ログを確かめたうえで許す運用があり、止めるとその運用ができなくなる。今の仕様は ADR 0071 による（P40）。消える案は「読まれない設定キーの一覧を、WARN でなく ERROR にする」（§12.3）で、開発者の選択による線引きであり、制約ではない。帰結: 直し漏れは起動では見つからないので、受入 12 の検索と、受入 13 の WARN の確かめで見つける。依存: D5・P38 |

## 6. 未決表

なし。

起票の未決表の行き先は、次のとおりである。

| 起票の行 | 行き先 |
|---|---|
| U1 知らせる形 | D1 |
| U2 設定キーの名前と符号 | D2・D4・D11 |
| U3 足す位置 | D2・D3 |
| U4 Life を失ったとみなす条件 | D6 |
| U5 評価側に効かせない方法 | D7（評価側にも入れる形に改めた） |
| U6 `episodic_life` との併用 | D13 |
| U7 不正な値 | D12（符号の検査を外した） |
| U8 仕様の報酬の範囲 | D14 |
| U9 メトリクス | D8・D16・D17（足す形に改めた） |
| U10 最初に試す値、U11 比べ方 | 外した。効果の測定は範囲の外で、起票の候補にする（§3 の非ゴール） |
| U12 序盤のあとに 0 へ下げる予定 | §3 の非ゴール（先送り） |
| U13 上位エピソード記憶の順位 | D15 |
| U14 担当と時期 | 外した。どの枠が、いつ実装するかは、RFD の決定ではない（開発者の発言。§13） |

## 7. 仕様

### 7.1 AtariEnv の報酬のモードの全体

| 軸 | 設定キー | 値 | 今あるか |
|---|---|---|---|
| 報酬の切り方 | `AtariEnv.reward.mode` | `raw`・`clip` | 今は `reward_clip`（真偽）。この RFD で移す |
| Life を失った step に足す値 | `AtariEnv.reward.<モード>.life_loss` | 実数 | 新しく足す |
| Life を失ったら終端にするか | `AtariEnv.episodic_life` | 真偽 | 今ある。変えない |

`reward.mode` と `episodic_life` は独立である（D13）。組み合わせごとの動きは次のとおりである。

| `reward.mode` | 使う設定キー | 使わない設定キー | Step が返す報酬 |
|---|---|---|---|
| `raw` | `reward.raw.life_loss` | `reward.clip.life_loss` | 窓の生報酬 ＋（Life を失った step なら `reward.raw.life_loss`） |
| `clip` | `reward.clip.life_loss` | `reward.raw.life_loss` | 窓の生報酬の符号（−1・0・1）＋（Life を失った step なら `reward.clip.life_loss`）を、−1〜1 に収めた値 |

今の Run の構成との対応は、切る構成が `clip`、切らない構成（`R1K` など）が `raw` である。

### 7.2 設定キー

AtariEnv（D2・D11・D12）:

| 設定キー | 型と値域 | 既定 | 動作 |
|---|---|---|---|
| `AtariEnv.reward.mode` | 文字列。`raw` か `clip` | `clip` | 報酬の切り方を選ぶ（§7.1） |
| `AtariEnv.reward.raw.life_loss` | 実数。有限 | 0 | `raw` のとき、Life を失った step の報酬に足す。単位は生の点 |
| `AtariEnv.reward.clip.life_loss` | 実数。−1 以上 1 以下 | 0 | `clip` のとき、Life を失った step の切った報酬に足す。単位は切った報酬 |

不正な値の扱い:

- `reward.mode` がほかの語か空のときと、`reward.clip.life_loss` が有限な値で −1〜1 の外のときは、ROM を読む前に ERROR で止める。文には、設定キーの全名、指定値、期待する値域を出す。評価側の上書きで指定したときは、上書きの設定キーの全名を出す。今ある検査と同じ形である（[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L751) の 751〜780 行）。
- 2 つの `life_loss` の、NaN、無限大、空、数として読めない文字列は、今ある設定の読み取りが ERROR で止める（P37）。文には、設定キーの全名と指定値が出て、値域は出ない。これも ROM を読む前である。設定の読み取りは、上の箇条の検査より先に当たるので、`reward.clip.life_loss` の NaN と無限大は、この箇条による。
- 選んでいないモードの `life_loss` も、読んで、同じ検査をする。値が正しければ、何も出さずに読む（P33）。
- 正の値は受ける（D4）。Life を失うと報酬が増える設定になる。
- `reward.mode` の語は、大文字と小文字を区別する（`Clip` は受けない）。
- 旧い 9 つの名前を書いた設定は、読まれない設定キーになる。評価の定義の下（`run.eval.[<評価の名前>].env.reward_clip` など）に書けば、Run の組み立てで ERROR で止まる（P7）。Env の既定の側（`AtariEnv.reward_clip` など。bat の引数を含む）に書けば、WARN `Unread config keys` に名前が出て、Run は新しい設定キーの既定で進む（P38）。別名も、旧い名前を見つけて止める検査も置かない（D5）。

設定例（コロン記法）。Run プロファイルの名前は例で、[Atari.txt](../../apps/runner/config/Atari.txt) には置かない（D20）。

```text
run.@life_raw  : AtariEnv.reward.mode = raw
run.@life_raw  : AtariEnv.reward.raw.life_loss = -10
run.@life_clip : AtariEnv.reward.clip.life_loss = -0.5
```

DropMerge と GridMaze（D5・D9・D10・D12）。型（実数）、既定、有限な値の動きは今のまま（§2.9）で、名前が変わる。8 つとも、有限な実数だけを受ける。NaN、無限大、空、数として読めない文字列は、今も設定の読み取りが ERROR で止めていて（P37）、名前を移しても同じである。Env に検査は足さない。符号と大きさは検査しない。

| 今の設定キー | 新しい設定キー |
|---|---|
| `DropMergeEnv.time_penalty` | `DropMergeEnv.reward.no_drop` |
| `DropMergeEnv.noop_penalty` | `DropMergeEnv.reward.noop` |
| `DropMergeEnv.game_over_penalty` | `DropMergeEnv.reward.game_over` |
| `DropMergeEnv.no_drop_timeout_gameover_penalty` | `DropMergeEnv.reward.no_drop_timeout` |
| `GridMazeEnv.reward_goal` | `GridMazeEnv.reward.goal` |
| `GridMazeEnv.reward_hole` | `GridMazeEnv.reward.hole` |
| `GridMazeEnv.reward_wall` | `GridMazeEnv.reward.wall` |
| `GridMazeEnv.reward_step` | `GridMazeEnv.reward.step` |

`DropMergeEnv.reward.no_drop_timeout` は、`use_no_drop_timeout_gameover = false` のとき使われない。そのときも黙って読む（今と同じ）。読むので、NaN と無限大は止まる（P37、D12）。

### 7.3 Step が返す報酬

D1・D3・D6・D13 による。Life を失った step の判定は、今ある比較（窓の終わりの残機が、前の step より小さい）を使う。game over の step では、前の残機が 1 のときだけ当てる。game over の step は、frame skip の窓の終わりに、ALE がゲームの終わりを報告した step である。今のコードが、補助の NOOP を打つ前に見ている時点で（[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L1076) の 1076 行）、補助の NOOP のあとにゲームが終わった step は含まない。まとめると、条件は「今の残機が前の残機より小さく、かつ、game over の step でないか、前の残機が 1 である」の 1 つで、どの step も、当たるか当たらないかが決まる。残機も、窓の終わりの、補助の NOOP より前の値で比べる。`episodic_life` の終端の条件（減って、残りが 1 以上）とは別の条件である。

次の表は、この条件と §7.1 の式を当てた例である。行は条件の一覧ではない。`raw` は `reward.raw.life_loss = -10`、`clip` は `reward.clip.life_loss = -0.5` の例を示す。

| その step に起きたこと | `raw` の報酬 | `clip` の報酬 | `game_score` の増分 | `life_loss_count` の増分 | 終端 |
|---|---:|---:|---:|---:|---|
| 何も起きない | 0 | 0 | 0 | 0 | なし |
| 鍵を取った（100 点） | 100 | 1 | 100 | 0 | なし |
| 残機が 4 から 3 | −10 | −0.5 | 0 | 1 | なし（`episodic_life = true` なら終端） |
| 鍵を取り、同じ step に残機が 4 から 3 | 90 | 0.5 | 100 | 1 | 同上 |
| 負の点（−50 点）が入り、同じ step に残機が 4 から 3 | −60 | −1（−1.5 を収める） | −50 | 1 | 同上 |
| 残機が 1 から 0（game over） | −10 | −0.5 | 0 | 1 | 終端 |
| 残機が 0 になった数フレームあとの step に game over（Qbert で起きうる） | 0（0 になった step に足し済み） | 0 | 0 | 0 | 終端 |
| 残機が 4 から 2（1 つの step で 2 つ減った） | −10 | −0.5 | 0 | 1 | なし（同上） |
| 残機が 3 のまま game over になり、残機が 3 から 0（Space Invaders・Haunted House・Pitfall II で起きうる） | 0 | 0 | 0 | 0 | 終端 |
| 上と同じ終わり方で、前の残機が 1（1 から 0） | −10 | −0.5 | 0 | 1 | 終端（最後の Life と見分けられない） |
| `episodic_life = true` で、窓の終わりに残機が 4 から 3（game over ではない）になり、そのあとの補助の NOOP でゲームが終わった | −10 | −0.5 | 0（補助の NOOP で点が入れば、その分だけ増える） | 1 | 終端（Life の終端。ゲームも終わるので、`life_loss_count` は確定値） |
| 残機が 3 から 4 | 0 | 0 | 0 | 0 | なし |
| フレームの上限で打ち切り（残機は変わらない） | 0 | 0 | 0 | 0 | 打ち切り |

`clip` で正の値（0.5）を書いたときは、点が入った step（1）と重なると 1.5 を 1 に収める。

`episodic_life = true` の終端のあとに AtariEnv が打つ補助の NOOP と、次の `Reset` の FIRE の間に残機が減っても、足さず、数えない（D13・P34）。補助の NOOP でゲームが終わった step は、ゲームの終わりとして `life_loss_count` の確定値を返すが、補助の間の減りは入らない。上の表の、補助の NOOP でゲームが終わる行では、窓の終わりの 4 から 3 に 1 回足し、確定値はその 1 回を含む。補助の間に残機が 3 から 0 になっても、足さず、数えない。

観測、終端と打ち切りのフラグ、`game_score`、`game_steps`、`last_reward_steps`、RAM メトリクスは、`life_loss` の値によらず同じである。学習用の Env と評価用の Env で、返す報酬は同じである（D7）。

切らない構成の 1 ゲームの報酬の和は、`game_score ＋ reward.raw.life_loss × life_loss_count` になる（`episodic_life = true` では、補助の NOOP と、次の `Reset` の FIRE の報酬が生スコアだけに入るので、その分だけ違う）。

切る構成の 1 ゲームの報酬の和から `reward.clip.life_loss × life_loss_count` を引くと、足さないときの報酬の和（点が入った回数。負の点は −1 と数える）になる。収めた step（上の表の −1.5 を −1 にした行、1.5 を 1 にした行）があると、その分だけずれる。負の値を足す設定でずれるのは、負の点と Life を失うことが同じ step に重なったときだけである。

### 7.4 `life_loss_count`

D8・D16 による。

- AtariEnv が、ゲームの始め（ROM を作り直す `Reset`）に 0 にし、§7.3 の「Life を失った step」ごとに 1 増やす。`episodic_life` の Life だけの終端では 0 に戻さない。
- Step の結果のスカラー `life_loss_count` として返す。成立条件は `game_steps` と同じで、ゲームの途中は途中の値、Life だけの終端は NaN、game over と打ち切りは確定値である。Env 本体への問い合わせ（`Env.GetScalar`）では返さない（ほかのゲーム単位の数と同じ）。
- 補助データの鍵は足さない。
- ゲーム完了のログ行に、`since_reward_steps=<値>` のあと、RAM メトリクスの前に、`life_loss_count=<値>` を足す。

### 7.5 Atari.txt に足す設定

D11・D17 による。既定の節の `AtariEnv.reward_clip ?= true`（1408 行）を、次の 3 行に置き換える。

```text
AtariEnv.reward.mode ?= clip
AtariEnv.reward.raw.life_loss ?= 0
AtariEnv.reward.clip.life_loss ?= 0
```

グラフは、残機のグラフ（30・31 番）の次に置く。2026-12-11 に `apps/runner/config` と `apps/*.bat` を tag の形（`42_env`・`51_eval1`・`52_eval2`・`53_evalg`・`54_evalgs` の 30 番台）で検索し、32・33 番が空いていることを確かめた。tag は、どれも 40 文字以内である。

```text
M1.[42_env/32_life_loss_mean]      = $env_step mean.life_loss_count @episode_end $exp_step
M1.[42_env/33_life_loss_mean_ema]  = $env_step mean.life_loss_count @episode_end $exp_step $ema ema_alpha:0.001
M1.[51_eval1/32_life_loss_mean]      = $eval.[eval_target] @session_end $env mean.life_loss_count
M1.[51_eval1/33_life_loss_mean_ema]  = $eval.[eval_target] @session_end $env mean.life_loss_count $ema ema_alpha:0.1
M1.[52_eval2/32_life_loss_mean]      = $eval.[eval] @session_end $env mean.life_loss_count
M1.[52_eval2/33_life_loss_mean_ema]  = $eval.[eval] @session_end $env mean.life_loss_count $ema ema_alpha:0.1
M1.[53_evalg/32_life_loss_mean]      = $eval.[greedy] @session_end $env mean.life_loss_count
M1.[54_evalgs/32_life_loss_mean]     = $eval.[greedy_single] @session_end $env mean.life_loss_count
```

学習側は、生スコアのグラフ（`42_env/10_game_score_mean`）と同じく、ゲームが終わった時点の値を集める。EMA の係数は、同じ群の今あるグラフと同じである。

ゲームごとの記録の 5 つの定義（`metrics.trace.@atari` の `42_env/episode`・`51_eval1/episode`・`52_eval2/episode`・`53_evalg/episode`・`54_evalgs/episode`。1653〜1657 行）は、`since_reward_steps` の次に `life_loss_count` を足す。

Atari の Evaluation Trace の既定列には `game_score` と `lives` を置く。`life_loss_count` と `since_reward_steps` を画面で調べるときは、必要な列を個別に指定する。次は両方を表示する設定例である。

```text
app.eval_trace_panel.columns.[315] = $env_step life_loss_count
app.eval_trace_panel.columns.[320] = $env_step since_reward_steps
```

ゲームごとの記録は、定義の順に鍵の名前を持つので（[設計 140](../design/140_observability.jp.md#62-trace-チャネル) の §6.2）、列を途中に足しても、名前で読む道具（`inspect_run.py trace-csv`）は壊れない。

### 7.6 名前の付け方の規約に足す項

D4・D9・D12・D19 による。[実装 レビュー観点](../quality/impl.md#名前)の「名前の付け方」に、次の 1 項を 12 として足す。

> Env が、決まった出来事に結び付けて返す報酬の値は、`<Env>.reward.<出来事の名前>` に置く（`DropMergeEnv.reward.game_over`、`GridMazeEnv.reward.goal`）。ゲームの点（生スコア）を決める値（DropMerge の `fruit_scores` など）は、この項の対象にしない。値は報酬そのもので、有限な実数だけを受け、符号は自由である。名前に符号の語（`penalty`・`bonus`）を使わず、符号を検査しない。報酬の単位が報酬のモードで変わるときは、10 の形で `reward.mode` を置き、値をモードの名前空間に持つ（`AtariEnv.reward.raw.life_loss` と `AtariEnv.reward.clip.life_loss`）。出来事が重なったときに値を足すか 1 つ選ぶかは、Env が決める。ほかの関心のモードや有効フラグ、ゲームによって、その出来事が起きないときは、設定キーは使われないまま黙って読む。この設定キーは、そのまとまりが 10 の形であってもなくても、まとまりのモードの名前空間ではなく `reward` に置く（`DropMergeEnv.reward.no_drop_timeout`）。

あわせて、10 の末尾に「Env が出来事に結び付けて返す報酬の設定キーの置き場は、12 による」を足し、確認観点の表の項番 69 の確認内容の列挙に「出来事の報酬の置き場」を足す。10 だけを読むと、`reward.no_drop_timeout` が 10 に沿わない例に見え、69 に無いと、照らす表から 12 が抜けるためである。

対象にしないゲームの点は、DropMerge では合体の点の表（`fruit_scores`）である。生スコアと、`Step` の報酬の両方になるが（[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp#L760) の 760〜762・1176〜1178 行）、ゲームの決まりを書く値で、報酬を足すための値ではない。この RFD は移さない。

### 7.7 性能

step ごとに、今ある残機の比較と game over の判定の結果で、条件を 1 つ見て、足し算を 1 回と、数の加算を 1 回する。`clip` では、収める比較が 2 回増える。画面の読み取りと縮小に比べて無視できるので、性能の受入は持たない（D20）。

## 8. 成功の測り方

この RFD の成功は、設定したとおりに報酬が足され、ほかが変わらないことである。§10 の受入のテストで確かめる。

- Atari: 値だけが違う 2 つの Env で、報酬の差が Life を失った step だけに出て、観測・終端・生スコアが等しい（受入 1〜5）。前の残機が 2 以上のまま game over になった step には足されない（前の残機が 1 のときは、最後の Life と見分けられないので足す。受入 15）。
- DropMerge・GridMaze: 設定キーの名前だけを改めた今あるテストが、期待値を変えずに通り、設定の解決結果の差が名前だけである（受入 10・11）。NaN と無限大は、新しい名前でも、今と同じく止まる（受入 14）。
- 型がそろったこと: 旧い 9 つの名前が、直す範囲に残らない（受入 12）。

学習の序盤が縮むか、どの値が適するかは、この RFD では測らない。先送りの理由は、別の関心（成績の比較は Atari の枠の仕事）である。開発者が、効かなくても仕組みは残すと述べたので（§13）、測定の結果は、この RFD の成否を変えない。測定は起票の候補にする。値を選ぶ材料は §2.1・§2.4・§2.5 と §12.4 に残した。

## 9. 実装契約

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| `AtariEnvConfig` | 変更 | `reward_clip` をやめ、`reward.mode` と、モードごとの `life_loss` を読み、値域を検査する（D2・D11・D12） | `AtariEnv`（`src/env/atari/src/`） |
| `AtariEnv` | 変更 | Life を失った step の返す報酬に値を足し、`clip` では −1〜1 に収める。1 ゲームで Life を失った回数を数え、ログ行に出す（D1・D3・D6・D8・D13・D14） | 同上 |
| `AtariStepResult` | 変更 | `life_loss_count` を、ゲーム単位の数の成立条件で返す（D16） | 同上 |
| `DropMergeEnvConfig` | 変更 | 4 つの設定キーを `reward.<出来事>` の名前で読む。値と既定は変えない（D5・D9・D10・D12） | `DropMergeEnv`（`src/env/dropmerge/src/`） |
| `DropMergeEnv` | 変更 | 設定の名前の変更に合わせる。報酬の計算は変えない（D5） | 同上 |
| `GridMazeEnvConfig` | 変更 | 4 つの設定キーを `reward.<出来事>` の名前で読む。値と既定は変えない（D5・D10・D12） | `GridMazeEnv`（`src/env/gridmaze/src/`） |
| `GridMazeEnv` | 変更 | 設定の名前の変更に合わせる。報酬の選び方と、成功・穴の判定は変えない（D5、§3 の非ゴール） | 同上 |

守ること:

- `episodic_life` の終端の条件（残りが 1 以上のときだけ終端にする）は変えない。足す条件は、残り 0 への減りも含み、game over の step では前の残機が 1 のときだけ当たるので（D6）、2 つの条件を分ける。消える案は「足す条件と終端の条件を 1 つの判定にまとめる」である。まとめると、Qbert が game over の数フレーム前に報告する残機 0 が、Life だけの終端になる（§2.3）。今の動きを守るための本当の制約である。
- 生スコアと `last_reward_steps` に、足した報酬を入れない（D1）。
- 汎用の層（Runner、Agent、Replay）は変えない。Agent が残機を読む形（§12.1 の B）が消える。汎用の層にゲームの語を持たせないという規約による本当の制約である。
- 旧い 9 つの名前を、コードの識別子（メンバ、定数、テストのタグ）の一部としても残さない（D5）。受入 12 の検索が、設定キーと識別子を区別しないためである。DropMerge のテストのタグ `[noop_penalty]` は `[reward_noop]` に改める。
- 学習用か評価用か（`RunMode`）で、報酬を変えない（D7）。消える案は §12.3 の D7 の 3 行で、開発者の選択による線引きであり、制約ではない。
- DropMerge と GridMaze の報酬の値、既定、計算は変えない（D5）。検査も足さない（NaN と無限大は、今も設定の読み取りが止める。D12）。消える案と、制約でないことは §3 の非ゴールに書いた。

### 9.1 移行対象

| 種類 | 対象 | 直すこと |
|---|---|---|
| コード | [AtariEnv.hpp](../../src/env/atari/src/AtariEnv.hpp)・[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp) | 設定の読み取りと検査、`Step`、仕様の報酬の範囲の条件、`life_loss_count`、ログ行（§7.2〜§7.4） |
| コード | [DropMergeEnv.hpp](../../src/env/dropmerge/src/DropMergeEnv.hpp)・[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp) | 4 つの設定キーの名前とメンバの名前（§7.2） |
| コード | [GridMazeEnv.hpp](../../src/env/gridmaze/src/GridMazeEnv.hpp)・[GridMazeEnv.cpp](../../src/env/gridmaze/src/GridMazeEnv.cpp) | 4 つの設定キーの名前とメンバの名前（§7.2） |
| テスト | [AtariEnv_test.cpp](../../src/env/atari/src/AtariEnv_test.cpp) | 既定値のテスト（317 行の `reward_clip` の断定）を `reward.mode` と 2 つの `life_loss` の既定に改める。`reward_clip` を設定する 4 か所（1684・1687・1781・1917 行）を `reward.mode` に改める。不正な値のテスト（327 行から）に §7.2 の値を足す。ゲーム完了のログ行の文を組み立てて比べるテスト（1592 行）に `life_loss_count` を足す。§10 のテストを足す |
| テスト | [DropMergeEnv_test.cpp](../../src/env/dropmerge/src/DropMergeEnv_test.cpp) | メンバの名前（147・150・1128〜1131 行）とタグ（193・203・227 行）を改める。期待値は変えない。受入 14 のテストを足す |
| テスト | [GridMazeEnv_test.cpp](../../src/env/gridmaze/src/GridMazeEnv_test.cpp) | 旧い名前は書いていない。受入 14 のテストを足す |
| 設定 | [Atari.txt](../../apps/runner/config/Atari.txt) | §7.5 のとおり |
| 設定 | [DropMerge.txt](../../apps/runner/config/DropMerge.txt) | 4 つの設定キーを書く行を、新しい名前に改める。値は変えない。効いている行は、既定の 4 行（1729〜1732 行）、`E1.` の 1 行（203 行）、`DropMergeEnv.@baseline` の 2 行（1680・1682 行）である。`#` で止めてある行（235・239・400〜413・1678・1679・1683〜1685・1770 行）も、同じ名前に改める |
| 設定 | [GridMaze.txt](../../apps/runner/config/GridMaze.txt)・[GridMaze_muzero.txt](../../apps/runner/config/GridMaze_muzero.txt) | 4 つの設定キーを書く行を、新しい名前に改める。値は変えない。効いている行は既定の 4 行ずつ（GridMaze.txt の 296〜299 行、GridMaze_muzero.txt の 230〜233 行）で、`#` で止めてある行（GridMaze_muzero.txt の 235〜238 行）も改める |
| bat | [11_batch_run.bat](../../apps/11_batch_run.bat)・[12_batch_run.bat](../../apps/12_batch_run.bat)・[13_batch_run.bat](../../apps/13_batch_run.bat) | `AtariEnv.reward_clip=false` と `E1.reward_clip=false` を `reward.mode=raw` の形に、`E1.no_drop_timeout_gameover_penalty=-20` を `E1.reward.no_drop_timeout=-20` に改める |
| 検証の道具 | [rfd0201 の acceptance.py](../../src/core/base/testdata/rfd0201/acceptance.py)（91 行） | Runner に渡す `DropMergeEnv.time_penalty=0`・`DropMergeEnv.noop_penalty=0` を新しい名前に改める。今も動かす道具で、旧い名前のままだと、Runner は止まらずに WARN を出し、2 つの報酬を 0 にする指定が効かない（P38） |
| 検証の道具 | [rfd0115 の README](../../src/core/base/testdata/rfd0115/README.md)（5 行） | 再実行の手順が名指すテストのタグを `[reward_noop]` に改める |
| 設計文書 | [220_atari_env.jp.md](../design/220_atari_env.jp.md) | §4.2 の設定の表（`reward_clip` の行を、§7.2 の 3 行に）、§4.5（切り方のモード、足す条件、収め方）、§4.7（`life_loss_count` の行と、ログ行の説明）、§5.1 のオーバーレイの「直前 reward（clip 後）」（363 行。足した値を含む報酬になるので、`Step` が返した報酬と書く） |
| 設計文書 | [120_environments.jp.md](../design/120_environments.jp.md) | §7.6 の `noop_penalty`（261 行）と、§8 のテストのタグ（269 行）を新しい名前に改める |
| 設計文書 | [020_user_guide_run.jp.md](../design/020_user_guide_run.jp.md) | §6.5 の列の表に Atari の既定列と任意で追加できる 2 列を書く |
| 規約 | [実装 レビュー観点](../quality/impl.md#名前) | 「名前の付け方」に §7.6 の 12 を足し、10 の末尾に 12 への参照を足し、確認観点の表の項番 69 の確認内容に「出来事の報酬の置き場」を足す |
| 用語集 | [CONTEXT.md](../../CONTEXT.md) の「生スコア」 | `reward_clip=true` の説明を `reward.mode` の語に改め、`Step()` が返す報酬に、Life を失った step の値が入りうることを足す |
| 設計判断の記録 | [ADR 0106](../adr/0106-env-event-rewards-live-under-a-reward-scope-named-by-event.md) を起こし、[ADR 0014](../adr/0014-dropmerge-nodroptimeout-loss-not-truncation.md) の先頭に、設定キーの名前を改めた注記を足す。[ADR 0092](../adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md) の先頭に、出来事の報酬の扱い（D9）を指す注記を足す | 本書の起草で行った |

用語集の直しは、設定キーが変わる実装と同じ変更で行う（今の説明は、実装の前の設定キーを書いている）。

互換の仕組み（旧い設定キーの別名、読み替え、旧い名前を見つけて知らせる検査）は足さない（D5）。ファイルの置き場は変えない。新しい種類の Markdown は起こさない。拡張点の表（[010 §4.3](../design/010_framework_overview.jp.md)）は変えない。interface・部品・登録口を足さない。

### 9.2 直すものと残すものの線引き

2026-12-11 に、追跡しているファイルの全体を次の 3 つで検索した。

```text
検索 1: git grep -n "reward_clip"
検索 2: git grep -n -E "time_penalty|noop_penalty|game_over_penalty|no_drop_timeout_gameover_penalty"
検索 3: git grep -n -E "reward_(goal|hole|wall|step)" | sed -E "s/(last|since)_reward_steps//g" | grep -E "reward_(goal|hole|wall|step)"
```

当たったファイルを、置き場ごとに割り振った。数はファイルの数で、本書の起草で足した ADR 0106（まだ追跡していない）を含む。

| 置き場 | 検索 1 | 検索 2 | 検索 3 | 扱い |
|---|---:|---:|---:|---|
| `src/env/`（コードとテスト） | 3 | 3 | 2 | 直す |
| `apps/runner/config/` | 1 | 1 | 2 | 直す |
| `apps/*.bat` | 3 | 3 | 0 | 直す |
| `docs/design/*.jp.md` | 1 | 1 | 0 | 直す |
| `CONTEXT.md` | 1 | 0 | 0 | 直す |
| `src/core/base/testdata/rfd0201/acceptance.py`・`rfd0115/README.md` | 0 | 2 | 0 | 直す |
| `docs/design/*.en.md` | 1 | 1 | 0 | 残す。英訳の工程が、日本語版から作り直す |
| `docs/experiments/` | 399 | 108 | 15 | 残す。実験記録は当時の設定の記録である |
| `docs/memo/`（本書を含む） | 4 | 10 | 2 | 残す。ほかの RFD は記録である。本書は旧い名前を引用する |
| `docs/management/issues/` | 1 | 4 | 1 | 残す。課題は記録である |
| `docs/adr/` | 1 | 1 | 0 | 残す。ADR の本文は書き換えない。ADR 0014 は先頭の注記で新しい名前を示す。ADR 0106 は旧い名前を引用する |
| `docs/wiki/` | 7 | 7 | 0 | 残す。wiki のページは、出典（実験記録、RFD、設計文書）の時点の設定を書く。設計文書を直したあとは、wiki の取り込みの工程が反映する。本書のサマリは旧い名前を引用する |
| `reports/survey/` | 2 | 0 | 0 | 残す。サーベイは記録である |
| `reports/stats/` | 0 | 2 | 0 | 残す。統計の道具が作る生成物で、RFD0115 のファイル名を含む |
| `src/core/base/testdata/rfd0072/baseline/` | 6 | 3 | 2 | 残す。固定コミットの設定を解決した期待値で、Env を作らない（P35）。更新は、契約を意図して変えるときだけ行う決まりである（[rfd0072 の README](../../src/core/base/testdata/rfd0072/README.md) の「golden の更新方針」） |
| `src/core/base/testdata/rfd0092/config/` | 0 | 8 | 0 | 残す。受入の Run の実効設定を逐語で保存した記録である（[rfd0092 の README](../../src/core/base/testdata/rfd0092/README.md)）。検証の道具は、この写しを読まない |
| 合計 | 430 | 154 | 24 | |
| うち直す | 9 | 10 | 4 | |
| うち残す | 421 | 144 | 20 | |

- 検索 2 は、[RFD0115](0115_heatmap_image_ownership_and_dropmerge_noop_penalty_10rfd.md) のファイル名（`noop_penalty` を含む）へのリンクにも当たる。残す置き場の当たりには、これが含まれる。
- 3 つの検索は、語の区切りを見ない。旧い名前を一部に持つ識別子（`reward_goal_`・`reward_steps_` など）にも当たる。検索 3 は、当たった行から、今あるゲーム単位の数の名前 `last_reward_steps` と `since_reward_steps`（これを一部に持つ tag とメンバを含む）の文字列を消し、残りにもう一度当てる。同じ行に旧い名前があれば、当たる。数えるのは、残った行のファイルである。
- 新しい名前（§7.2 の 11 の設定キー、`life_loss_count`、8 つの tag、タグ `[reward_noop]`）は、3 つの検索のどれにも当たらない。

### 9.3 実装の順序と、走行中の並び

実装は段階に分けない（D21）。コード・テスト・設定・bat・設計文書・規約を、1 つの変更で入れる。

変更した設定ファイルと bat を、Run を流している機械（メイン機、サブ機）の作業ツリーに入れる前に、その機械で、古い exe の並びが走っていないことを確かめる（P36）。確かめる時機は、機械ごとに、変更がその機械に入る時である。古い exe は、新しい設定ファイルの名前を読まず、止まらずにコードの既定で走るためである。変わる値は次のとおりである（§2.9 の「既定の連鎖で効く値」から「コードの既定」へ）。

| Env | 報酬 | 今の Run の値 | 古い exe が新しい設定ファイルで使う値 |
|---|---|---:|---:|
| DropMerge | NoDropTimeout | −10（bat の一部の並びは −20） | 0 |
| DropMerge | game over | −10 | −5 |
| DropMerge | NOOP | 0 | −0.001 |
| DropMerge | DROP でない step | 0 | −0.0001 |
| Atari | 報酬の切り方 | 切らない（bat が `reward_clip=false` を渡す並び） | 切る（bat を新しい名前に直したあと） |
| GridMaze | 4 つの報酬 | コードの既定と同じ | 変わらない |

走っている並びがあれば、その並びが終わるか、exe をそろえて起動し直すまで、その機械に変更を入れない。Atari と DropMerge の並びが当たる。

### 9.4 ほかの RFD との順序

| RFD | 触る箇所 | 順序の扱い |
|---|---|---|
| [RFD0118](0118_atari_run_profile_flatten_10rfd.md)（Atari の Run プロファイルの整理、未実装） | [Atari.txt](../../apps/runner/config/Atari.txt) の節を並べ替える | 本書が先なら、足した行（§7.5）は、あちらの割り振りの対象に入る。あちらが先なら、§7.5 の行を、`reward_clip` の行と残機のグラフの新しい置き場に入れる |
| [RFD0108](0108_metrics_tag_numbering_10rfd.md)（メトリクスの tag の番号の振り直し、未実装） | tag の番号 | 本書が先なら、足した 8 本は、あちらの振り直しの対象に入る。あちらが先なら、残機のグラフの新しい番号の次に置く |
| [RFD0085](0085_dropmerge_eval_score_axes_10rfd.md)・[RFD0167](0167_smdp_transition_duration_10rfd.md)（DropMerge の評価の軸、遷移の長さ。未実装） | 本文が、DropMerge の 4 つの設定キーを旧い名前で書く。RFD0167 は `time_penalty` と `noop_penalty` の重なりの整理を案にする | どちらが先でもよい。本書が先なら、あちらのグリルで §7.2 の新しい名前に読み替える。あちらが先に設定キーを変えたら、本書の実装の入口で §7.2 の表を取り直す |
| [RFD0159](0159_input_mapping_joystick_10rfd.md)（入力の割り当て、未実装） | AtariEnv の行動の側 | 重なる行は無く、どちらが先でもよい |
| [RFD0173](0173_intrinsic_reward_novelty_10rfd.md)（NGU などの内的報酬、未実装） | 内的報酬の側 | 足す値は外的報酬に入るので、順序の制約は無い |
| [RFD0181](0181_config_file_layout_10rfd.md)（設定ファイルの置き場、未実装） | 設定ファイルの配置 | どちらが先でもよい。あちらが先なら、§9.1 の設定の行を新しい置き場で読み替える |

## 10. 受入

題材と課題の対応:

| 課題 | 題 | area | 現在のコードの根拠 | 直す決定 | 確かめる受入 |
|---|---|---|---|---|---|
| [issue-20261211-0cb166](../management/issues/issue-20261211-0cb166.md) | Atari で Life を失った step に負の報酬を足す | Env 個別 | §2.2（Life を失ったことに対して足す報酬が無い） | D1〜D3・D6〜D8・D11〜D17 | 1〜9・13・15 |
| [issue-20261211-5a4551](../management/issues/issue-20261211-5a4551.md) | DropMerge と GridMaze の出来事の報酬の設定キーを、`reward` のスコープの型へ移す | Env 個別 | §2.9（2 つの型） | D4・D5・D9・D10・D12・D18・D19 | 10〜12・14 |

テストは、ROM が無ければ今ある ROM のテストと同じくスキップする。スキップは合格に数えない。

| 番号 | 確かめること | よる決定 |
|---|---|---|
| 1 | `reward.mode = raw` で、`reward.raw.life_loss` が 0 と −10 の Env 2 つを、同じ seed と行動の列で Breakout の 1 ゲームの終わりまで進める。報酬の差は、Step の結果の `lives` が前の step より小さい step でちょうど −10、ほかは 0。差が出た回数は、開始の残機（5）と同じ | D1・D6 |
| 2 | 1 の 2 つで、観測、`done`、`truncated`、`game_score`、`game_steps`、`last_reward_steps` が全 step で等しい（NaN どうしは等しいとみなす） | D1 |
| 3 | `reward.mode = clip` で、`reward.clip.life_loss` が 0 と −0.5 の Env 2 つを 1 と同じに進める。返す報酬は全 step で −1 以上 1 以下で、値 0 の Env の報酬は、全 step で、1 の値 0 の Env（`reward.mode = raw`。seed と行動の列が同じ）の同じ step の報酬の符号（負なら −1、0 なら 0、正なら 1）と等しい。値 −0.5 の Env の報酬は、Step の結果の `lives` が前の step より小さい step では、値 0 の Env の同じ step の報酬に −0.5 を足して −1〜1 に収めた値と等しく、ほかの step では値 0 の Env の報酬と等しい。違いが出た step の数は、開始の残機（5）と同じ。仕様の報酬の範囲は、どちらも −1〜1 | D2・D3・D14 |
| 4 | 切った報酬と足す値の組（1 と 0.5、−1 と −0.5、1 と −0.5、0 と −0.5、0 と 0.5）で、返す報酬が 1、−1、0.5、−0.5、0.5 になる。ROM なしで動くテストで確かめる | D3 |
| 5 | `episodic_life = true` でも、1 と同じ条件の step に足され、終端の列は値 0 の Env と等しい。学習用（`RunMode::Train`）と評価用（`RunMode::Eval`）の Env で、報酬の列が等しい | D7・D13 |
| 6 | Pong（残機なし）で、`reward.mode = raw` にした、`reward.raw.life_loss` が 0 と −10 の Env 2 つを、同じ seed と行動の列で 1 ゲームの終わりまで進める。報酬の列が等しく、`life_loss_count` は、どちらも 0 のままである | D6・D8 |
| 7 | 1 の Env で、Step の結果の `life_loss_count` が、`lives` の減った回数と全 step で等しく、game over の step で 5。値 0 の Env でも同じ。`episodic_life = true` の Life だけの終端では NaN。次のゲームの最初の step で 0。ゲーム完了のログ行に `life_loss_count=5` が、`since_reward_steps=` のあとにある | D8・D16 |
| 8 | 次の設定は、ROM を読む前に ERROR で止まる: `reward.mode` が `sign` と `Clip` と空、`reward.clip.life_loss` が 1.5 と −1.5、2 つの `life_loss` のそれぞれが NaN、無限大、空、数でない文字列。`reward.mode` の 3 つと、`reward.clip.life_loss` の 1.5・−1.5 では、文に、設定キーの全名、指定値、期待する値域（`reward.mode` は `raw` と `clip`、`reward.clip.life_loss` は −1 以上 1 以下）が入る。`life_loss` の NaN、無限大、空、数でない文字列は、今ある設定の読み取りが止め（P37）、文に設定キーの全名と指定値が入ればよい。選んでいないモードの `life_loss` の不正な値でも止まる。`reward.raw.life_loss = 10` と `reward.clip.life_loss = 0.5` は受ける | D4・D12 |
| 9 | 設定キーを書かない Env は `reward.mode = clip`、2 つの `life_loss` が 0 で、今ある Atari のテストが、§9.1 の直しのほかは変えずに通る | D11 |
| 10 | DropMerge と GridMaze の今あるテストが、設定キーとメンバの名前、タグだけを改めて、期待値を変えずに通る | D5・D9・D10 |
| 11 | 変更の前と後の設定の解決結果を、今ある採取のテスト（`[rfd0093-config-snapshot]`。全部の設定キーを文字列の値で JSON に出す）で採り、`Atari`・`DropMerge`・`GridMaze`・`GridMaze_muzero` を比べる。変更の前は、実装を始める時点のコミットの `apps/runner/config` を取り出した置き場を `ANET_RFD0093_CONFIG_ROOT` で指して採る（採取は設定を解決するだけで、Env を作らない）。差は次の 4 つだけである。(a) 名前の末尾が §7.2 の表の旧い 8 つの名前の設定キーが消え、同じスコープに、対応する新しい名前の設定キーが同じ値で増える。(b) `AtariEnv.reward_clip`（`true`）が消え、`AtariEnv.reward.mode`（`clip`）と 2 つの `life_loss`（`0`）が増える。(c) §7.5 の 8 つの tag のそれぞれについて、定義元の `M1.[<tag>]` と、展開先の `metrics.scalar.[<tag>]` の 2 つの設定キーが増える（計 16）。16 の値は、どれも、§7.5 のその tag の定義の `=` の右の文字列と、空白の数を除いて等しい。Evaluation Trace の既定列から `app.eval_trace_panel.columns.[320]`（`$env_step since_reward_steps`）が消え、既定の列には `life_loss_count` と `since_reward_steps` がどちらも含まれない。(d) ゲームごとの記録の 5 つの定義（`metrics.trace.[42_env/episode]` など）の値に、`life_loss_count` が `since_reward_steps` の次の語として入り、ほかの語と順は変わらない。`LunarLander`・`ImageCls`・`CartPole` は差が無い | D5・D11・D17 |
| 12 | §9.2 の検索 1〜3 を、追跡しているファイルの全体にかけ、§9.2 の表で「残す」とした置き場を除くと、0 行である | D5・D18 |
| 13 | Atari の tmp の Run 1 本を、[Atari.txt](../../apps/runner/config/Atari.txt) の既定の構成（学習側は `episodic_life = false`）に `AtariEnv.reward.mode=raw` と `AtariEnv.reward.raw.life_loss=-10` を足して流す。長さは、`[eval]` と `[greedy]` の最初の評価が終わり、学習側のゲームが 1 本以上終わるまでである。(a) `config/env.train.txt` の `AtariEnv.reward.mode` と `AtariEnv.reward.raw.life_loss`、`config/env.eval.txt` の `run.eval.[eval].env.reward.mode` と `run.eval.[eval].env.reward.raw.life_loss`、`config/env.greedy.txt` の同じ 2 つが、どれも `raw` と `-10` である。(b) §7.5 の tag のうち、`42_env` の 2 つ、`52_eval2` の 2 つ、`53_evalg` の 1 つに、NaN でない値が 1 点以上ある。`51_eval1` と `54_evalgs` の 3 つは、この長さの Run で評価が終わるとは限らないので、ここでは確かめない（設定キーが入ったことは受入 11 で確かめる）。(c) `42_env/episode` の記録の定義に `life_loss_count` の鍵がある。(d) Run のログに ERROR が無く、WARN `Unread config keys` の一覧に、`reward` を含む名前が無い（今の土台の Run は、この WARN に `app.eval_panel.episode_end_border` の 1 件を出している。それは数えない）。(e) Evaluation Trace に §7.5 の任意列を指定すると `life_loss_count` を表示できる。既定列は受入 11 の設定比較で確かめる | D7・D17 |
| 14 | DropMerge の 4 つと GridMaze の 4 つの新しい設定キーのそれぞれに、NaN と無限大を書くと、Env の構築で ERROR で止まり、文に設定キーの全名と指定値が入る（止めるのは、今ある設定の読み取りである。P37。新しい名前を数として読んでいることを確かめる）。`use_no_drop_timeout_gameover = false` のときの `DropMergeEnv.reward.no_drop_timeout` の NaN でも止まる。正の値、負の値、0 は受ける | D12 |
| 15 | Life を失ったかの判定を、ROM なしで動くテストで確かめる。「game over の step か」は、frame skip の窓の終わり（補助の NOOP より前）の値である。（前の残機、今の残機、game over の step か）の組が、(4, 3, いいえ)・(4, 2, いいえ)・(1, 0, はい)・(1, 0, いいえ) のときは「失った」、(3, 0, はい)・(2, 0, はい)・(3, 4, いいえ)・(3, 3, いいえ)・(0, 0, はい) のときは「失っていない」になる。このテストは、`Step` が報酬と `life_loss_count` の更新に使う判定（窓の終わりの残機と、補助の NOOP より前の game over を受け取るもの）を、そのまま呼ぶ。テストのために別の判定を作らない。同じ判定であることは、実装のレビューでコードを読んで確かめる。受入 1・7 が確かめるのは、Breakout で見た 5 回の減り（最後は game over の step の 1 から 0）が、`Step` の報酬と回数に反映されることまでである。前の残機が 2 以上のまま終わる場面は、ROM のゲームでは決まった手順で起こせないので、ROM では確かめない | D6 |

性能と成績の受入は持たない（D20、§8）。

## 11. 用語

| 語 | この RFD での意味 |
|---|---|
| Life を失う | ALE の残機が前の step より減ること。game over の step では、前の残機が 1 のときだけをいう（D6）。訳さずに Life と書く。設定とコードの `life_loss` は、今ある `life_loss_pending_` と同じ語で、学習の損失（loss）とは関係が無い |
| game over の step | frame skip の窓の終わりに、ALE がゲームの終わりを報告した step。`episodic_life` の終端のあとの補助の NOOP でゲームが終わった step は含まない |
| 出来事に結び付けた報酬 | Env が、決まった出来事（Life を失う、game over、ゴールに着く、など）が起きた step に、足すか返す報酬の値 |
| 切る（`clip`） | 窓の生報酬を、符号に応じて −1・0・1 に変えること。今の `reward_clip = true` の動きで、値を範囲に収めることではない。`clip` のモードで足したあとに −1〜1 へ直すことは「収める」と書いて分ける |
| 学習の報酬 | Env の `Step` が返す報酬。用語集の「生スコア」とは別である |
| `life_loss_count` の `count` | 回数。用語集の NoisyNet のノイズの引き直しの区分 `count` とは関係が無い |

新しい名前（§7.2 の 11 の設定キー、`life_loss_count`、§7.5 の 8 つの tag）を、記号で区切った語に分けて、用語集で引いた（2026-12-11。大文字と小文字を区別しない語の一致と、カタカナの表記）。

| 語 | 用語集での現れ方 | この RFD での使い方との関係 |
|---|---|---|
| `reward` | 項目「報酬の成分」「報酬スケーラ」と、「生スコア」の説明に現れる。「生スコア」は、生スコアを `reward` と呼ぶことを避ける語にしている | `reward` のスコープは、`Step` が返す報酬（「生スコア」の項目がいう学習報酬）の設定で、生スコアの設定ではない。合っている |
| `clip` | 「生スコア」の説明の「reward clip」と、Munchausen と優先度の説明に現れる | `reward.mode = clip` は「生スコア」の説明の reward clip と同じ意味である |
| `raw` | 項目「raw priority」 | 変換する前の値という同じ向きの意味である |
| `life` | 項目「評価プロトコル」と「生スコア」の説明の episodic life | 同じ Atari の Life である |
| `no`・`drop`・`timeout` | 項目「NoDropTimeout」（DROP しないままショットクロックを使い切った敗着の終端） | `reward.no_drop_timeout` は、この終端の step の報酬で、項目の語と合う。`reward.no_drop` は DROP でない step の報酬で、終端ではない |
| `noop` | 項目「NEET」と観測の説明の NOOP | 同じ NOOP の命令である |
| `game`・`over` | 「生スコア」「RAM メトリクス」の説明の game over | 同じ意味である |
| `step` | 項目「train step」「exp step」など | `GridMazeEnv.reward.step` は、Env の 1 step ごとの報酬で、数え方の軸の名前ではない。今の `reward_step` と同じ語である |
| `count` | 項目「学習側 counts」と、NoisyNet の区分の値 | `life_loss_count` は回数で、どちらとも関係が無い |
| `mode`・`env`・`eval1`・`eval2`・`mean`・`ema` | 別の項目の説明と、今ある tag の例に現れる | 今ある設定キーと tag の語と同じ使い方である |
| `loss`・`goal`・`hole`・`wall`・`evalg`・`evalgs` | 現れない | `evalg`・`evalgs` は今ある tag の群の名前、`goal`・`hole`・`wall` は今ある設定キーの語である |

避ける語（`_Avoid_`）に当たる名前は無い。用語集に新しい語は足さない。「出来事に結び付けた報酬」は、今ある語（報酬、Env）で言い換えた句で、新しい用語にしない。「生スコア」の説明だけを、実装のときに直す（§9.1）。

## 12. 選ばなかった形（材料）

### 12.1 Life を失うことを学習に知らせる形（D1）

| | A 学習側の Env が報酬に足す（採った） | B Agent が残機を読んで足す | C `episodic_life = true`（今ある形） |
|---|---|---|---|
| 正常 | 残機が減った step の報酬に値が足され、ゲームは続く | 同じ | 残機が減った step が終端になり、先の価値が 0 で切れる |
| 境界 | 残機の無いゲームでは何も起きない | Agent に「残機」の意味と、減りの判定を持たせる | エピソードが Life 1 つ分の長さになり、エピソード長のグラフの意味も変わる |
| 失敗時 | 値が大きすぎると、動かずに立ち止まる方策が得になる（§12.4） | 同じ | 土台では序盤が縮まず、Greedy が開始の部屋に残った（§2.8） |
| 性能 | step ごとに足し算 1 回 | 補助データを学習の経路に通す | 変わらない |
| 保守性 | 出来事を知る Env が持つ | 汎用の層がゲームの語を知る | 変わらない |
| 事例 | 見つかっていない（§2.7） | 見つかっていない | Mnih ら、baselines 系の実装、Go-Explore の手当て |

### 12.2 報酬の切り方と、足す値の持ち方（D2〜D4）

| 形 | 中身 | 選ばなかった理由 |
|---|---|---|
| 1 つの設定キーで、切ったあとに足す（起票の既定） | `life_loss_penalty` を、`reward_clip` を当てたあとに足す。単位は設定の説明に書く | 切り方を変えると適した値が変わるのに、名前から単位を読めない（P15）。ADR 0092 に沿わない（P13） |
| 1 つの設定キーで、生の点に足してから切る | 切る構成では、値によらず −1 になる。同じ step に点が入ると、Life を失った印が消える | 切る構成で、値の大きさが意味を持たない |
| モードごとの設定キーで、`clip` は収めない | `clip` で −0.5 を足した報酬が、−1.5 まで出る | 切る構成の報酬が −1〜1 に収まる性質が崩れる（D3） |
| 平らな `reward_<出来事>`（GridMaze の今の型）にそろえる | `AtariEnv.reward_life_loss` | モードの名前空間を置く場所が無い（D2） |
| 平らな `<出来事>_penalty`（DropMerge の今の型）にそろえる | `AtariEnv.life_loss_penalty` | 名前が符号を言うのに、値の符号は自由である（P16・P17） |
| モードの値の語を `sign` にする | `reward.mode = sign` | 広く使われる reward clipping の語と違う。開発者が `clip` を選んだ（§13） |
| 今は `raw` にだけ足せるようにする | `reward.mode` と `reward.raw.life_loss` を足し、`reward.clip.life_loss` は要るときに同じ型で足す。収める処理（D3）と −1〜1 の検査が要らなくなる | 開発者が、`clip` でも足せて −1〜1 に収まる形を選んだ（§13）。切る構成（Atari-5 など）で試すたびに、コードの変更が要る |

今ある設定キーを移す範囲（D5）は、Atari だけを新しい型にして、DropMerge と GridMaze を起票の候補にする形も比べた。3 つの型が並ぶ期間ができるので、開発者が全部移す形を選んだ。Atari だけにすると、あとで移す量は同じで、ADR 0092 の注記（D9）と、DropMerge の並びを起動し直す手順（§9.3）が、今は要らなくなる。

### 12.3 そのほかの決定で選ばなかった形

| 決定 | 選ばなかった形 | 理由 |
|---|---|---|
| D6 | ゲームが続く減りだけに足す（最後の Life を除く） | 最後の 1 つを捨てるほうが得になる |
| D6 | game over の step でも、残機が減っていれば、前の残機によらず数える（グリルの途中までの形） | 残機が残っていても終わるゲームで、Life を失っていない終わりの step に足される（P39）。Haunted House では、勝った step に足される。比較 1 つで言い切れる利点はあったが、開発者が、前の残機が 1 のときだけ数える形を選んだ（§13） |
| D6 | `life_loss` と `game_over` の 2 つの設定キーに分ける | 残機の無いゲームの game over まで含めると、別の出来事になる。要るときに足せる |
| D6 | Life が増えた step にも値を足す（`reward.<モード>.life_gain`） | 題材の課題に無い。要るときに、同じ型で足せる |
| D7 | 設定で評価側を 0 に戻す行を常設する（起票の既定） | 報酬を学習用と評価用で変える設定は、今は無い（P24）。評価の定義を足すたびに行が要る |
| D7 | Env が学習用のときだけ足す | 実効設定に値が出るのに、評価では効かない。報酬を `RunMode` で変える前例が無い（P22） |
| D7 | 学習側だけの上書きの層（`run.train.env.*`）を Runner に足す | 汎用の層の変更で、この RFD の関心の外である。起票の候補にする |
| D8 | メトリクスを足さない（起票の既定） | 切る構成で、足した合計を読めない（P29） |
| D8 | 記録とログ行だけに出し、グラフは置かない | あとからグラフを足すと、tag の番号がずれる（P28） |
| D9 | NoDropTimeout のまとまりごと `no_drop_timeout.mode` の形へ移す | フラグが観測の次元に結び付く（P32）。別の関心である |
| D9 | `no_drop_timeout_gameover_penalty` を今の名前のまま残す | DropMerge の中に 2 つの型が残る |
| D12 | 0 以下だけを受ける（起票の既定） | 開発者が、負の検査は要らないと述べた（P17） |
| D22 | 読まれない設定キーの一覧を、WARN でなく ERROR にする仕組みを、この RFD で足す | 開発者が、今の仕様のままでよいと述べた（§13）。ADR 0071 が先送りした判断で（P40）、今の土台の Run も、別件の 1 件をこの WARN に出している |

### 12.4 効き目を損ねうること

値を選ぶときの材料である。この RFD では確かめない。

- **立ち止まる。** 鍵をまだ取れない間は、外的の価値だけで見ると、動かずに Life を減らさないのが最良になる。足す報酬が無い構成でも、Greedy が開始の部屋から出ずに、Life を 1 つも失わないまま 27,000 step の打ち切りで終わった Run があった（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)の探索ブロック35 の burda_lbmg。その場に止まっていたかは、記録からは分からない）。内的報酬が動く側へ引くので、値の大きさの釣り合いで決まる。
- **部屋 22 を渡らない。** 部屋 22 の青い横線の上で線が消えると、落ちて Life を失う（[作業ノート](../../reports/notes/montezuma_game_mechanics.md)の部屋 22 の項）。渡る試しを控えると、部屋 23 へ抜けるのが遅れうる。
- **上位エピソード記憶の順位が変わる。** 和が正のものだけを採るので（P10）、−20 点では、鍵を取って Life を 6 つ失ったゲーム（100 − 120 = −20）は記憶に入らない。同じ点のゲームも、失った Life の数で和が変わり、RFD0218 の同点の規則に当たらなくなる（D15）。今の土台は、この記憶を使っていない。
- **SAIL項が価値を下げる向きに効く。** G に負の報酬が入り、G と行動価値がどちらも状態の価値より低い行では、足す項が負になる（P10）。TD で入る負の報酬に重なるので、同じ値でも、SAIL項の無い構成より強く効きうる。
- **評価の報酬の読み方が変わる。** 切る構成では、評価のエピソードの報酬を「点が入った回数」として読んできた（§13）。0 でない値を足した Run では、報酬の和から `reward.clip.life_loss × life_loss_count` を引いて戻すか（§7.3 の式）、生スコアで読む（D7）。グラフの平均どうしでも、同じ式を使える。どちらも、足したあとに −1〜1 へ収めた step があると、その分だけずれる（§7.3。負の値を足す設定では、負の点と Life を失うことが同じ step に重なったときだけである）。

## 13. グリルの材料

決定ではない。決定は §5 にある。

開発者の発言:

- 2026-12-09: Life が減ったら負の報酬を与えるのはどうか。エピソードは終わらせない。恣意的な情報にはなる。Run のばらつきは変わらないだろうが、収束を早められて、30M でも評価が十分にならないか。
- 2026-12-09: どちらの道に行くか（最終成績）は目指していない。そこは seed を稼ぐしかなく、そのために立ち上がりを早くして、できれば総 step を下げたい。序盤はどの Run も落下死の回避に費やしているはずなので、そこは短縮できるのではないか。
- 2026-12-11: この案の課題と暫定 RFD を起こす。
- 2026-12-11（グリル）: 序盤の短縮はゴールにしなくてよい。効果が無くても残すつもりである。効果の測定は Atari の枠で行う。
- 2026-12-11（グリル）: `reward.mode = raw` は分かるが、`sign` は違和感がある。広く知られた reward clipping と同じ意味なら `clip` でよい。
- 2026-12-11（グリル）: `clip` のときは、`life_loss` の設定がどうであっても −1〜1 に必ず収まるか（収まる形を選んだ）。
- 2026-12-11（グリル）: 値の検査で、負であることは確かめなくてよい。DropMerge の `penalty` という設定の形と名前は、あまりよく考えずにそうなった。これを機に、改めて整理したい。
- 2026-12-11（グリル）: 今ある設定キーは全部移す。
- 2026-12-11（グリル）: 普遍の評価はスコアでできる。学習と評価で報酬を変えるのは変ではないか。評価側にも入れる形でよい。評価の上書きの設定は、入れようと思えば入れられるが、入れない。
- 2026-12-11（グリル）: 読まれない設定キーを WARN のログで知らせる今の仕様は、そのままで問題ない。以前は、そのログ自体が要らないと思っていたほどである。設定と exe に少し違いがある状態の Run を許している運用もある（ログを見て、問題が無いかを確かめるだけ）。
- 2026-12-11（グリル）: 残機を残したまま終わるゲームの終わりの step は、前の残機が 1 のときだけ、Life を失ったと数える。
- 2026-12-11（グリル）: RFD には、どこで、いつ実装するかを入れない。RFD は、作業の依頼の内容を定義するところまでである。
- 以前からの方針: Atari のゲームの仕様は変えない。RAM で報酬を足すのは不可。新しい仕組みは、先にメトリクスと Evaluation Trace の列を置く。メトリクスの EMA は最初から置く。設定キーを移したら、exe をそろえて並びを起動し直す。報酬を切る構成の評価は、エピソードの報酬（点が入った回数）で読む（2026-11-30）。

AI の案と見立て:

- 縮む上限は、扉に届くまでの 5.0〜6.5M で、半分になっても 30M の 8〜11% である（§2.1）。それより大きく効くとすれば、部屋 2 から先の死も減る場合で、確かめていない。
- 序盤の長さを決めているのが「死を避けること」か「鍵を見つけること」かは分からない。129 は ε を 1.0 から始めて最初の鍵が 0.42M と早かったが、5M までに鍵を取ったゲームは 1.0% で、122・125（0.7%・1.2%）と同じ程度だった（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)の探索ブロック33）。最初の鍵の早さだけでは決まらないことは、死を避ける側に時間がかかるという見立てと食い違わない。ただし 129 は、ε の下げ方もほかの Run と違う。
- 最初に試す値の案は、切らない構成で −10（学習で −0.01）である。序盤の上位 2 行動の差の 2〜9 倍で、Life を 6 つ失っても鍵 1 本に届かない（§2.5）。比べ方の案は、土台に設定を足した 10M の Run を seed 1〜3 で流し、§2.1 と同じ数え方の「扉が 50% 以上の窓」（土台は 5.0〜6.5M）を比べる形である。Atari の枠で決める。
- 評価側の扱いは、起票のときに `episodic_life` にならって「設定で戻す」を既定に置いた。グリルで、報酬を学習用と評価用で変える設定が 1 つも無いことを確かめ、評価側にも入れる形へ改めた（D7）。
- goal anchor で示した前提の 1 つ（Env が読まない設定キーがあると Run が止まる）は誤りだった。起草の点検で、Env の既定の側では WARN だけと分かり、前提（P7・P38）と、それを引く決定の理由（D5・D18・D21）を改めた。
- 別のモデルの検討（2026-12-11、会話の中身は渡していない）で出た論点のうち、事実の誤り（DropMerge の既定の連鎖で効く値、読まれない設定キーの扱いの範囲、EMA を置く群の数）、規約の文の線引き（ゲームの点を対象にしない、ほかの関心のモードも含める）、D5 の理由を反映した。8 つの設定キーに有限かの検査を足す論点（D12）は、いったん反映したが、NaN と無限大は今も設定の読み取りが止めていると、レビューの対応で分かり（P37）、取り下げた。残機を残したまま終わるゲーム（P39）は、この検討で見つかった。その数え方は、AI は「今のまま、減りはすべて数える」を推し、開発者は「game over の step では、前の残機が 1 のときだけ数える」を選んだ（D6）。
