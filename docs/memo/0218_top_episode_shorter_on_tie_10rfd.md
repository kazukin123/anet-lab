# 上位エピソード記憶で、同じ点なら短いエピソードを残す RFD

> 2026-12-05 起票（暫定）。質疑を省き、決めきれない点は暫定の既定を置いて §6 の未決表に残した。確定事項の節は置かない。§7〜§12 は §6 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 起点: Montezuma's Revenge の段 118（`run_20261204-211637_118_mz_r1k_sail_memlbtd_s1`、AtariRnd-02）を 44M まで読んだ 2026-12-05 の会話。評価の Trace に、部屋 21 の右端と部屋 22 の左端を行き来して点の入らない往復が出た。開発者は、経路ごとに見えてくる事象を 1 つずつ詰めていくと、事象の型を集めるだけで時間が尽きると述べ、「同じ点なら短いゲームを記憶に残す」を暫定 RFD として起こすよう指示した。課題の priority は高にすること、週末に実装して来週の実験に回したいことも述べた（2026-12-05。§14）。
> 題材: [issue-20261130-eb5240](../management/issues/issue-20261130-eb5240.md)（上位エピソード記憶の採用と入れ替えが報酬の回数と新しさだけで決まり、下位の枠は最新の長いゲームで埋まる）。
> 関連: [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)（上位エピソード記憶。§6.1 の D3 が今の同点の規則）、[RFD0216](0216_top_episode_sail_form_10rfd.md)（設定キーを関心ごとに分けた）、[RFD0217](0217_sail_term_on_all_replay_rows_10rfd.md)（SAIL項を Replay の全行に掛ける）、[設計 216](../design/216_top_episode_memory.jp.md)。

## 1. 目的と問題

上位エピソード記憶は、写した部分の学習の報酬の、割り引かない和で順位を付け、満ちたら最小のもの（同点なら古いもの）を外す（P1・P2）。点の入り方が離散の課題では、上位の点のエピソードが枠の全部にそろったあと、同じ点のエピソードが終わるたびに一番古い枠を外して入れる。記憶は「同じ点を取った、最近のエピソード」になり、その点に何手でたどり着いたかを問わない。

段 118 では、6,500 点（学習の報酬の和 6.5）のゲームが 22.1M に 16 枠をそろえ、44.2M までに 150 回入れ替わった（§2.2）。同じ 6,500 点のゲームの長さは 766〜27,000 step（27,000 は打ち切り）に広がり、記憶の 16 本の長さの平均は 22.1M・32.0M・44.2M の時点で 3,135・3,807・2,284 step だった。6,500 点のゲームのうち短い 16 本の平均は 969 step である。長いゲームには、点の入らない手数が多く含まれる。

この RFD は、同じ点のエピソードどうしでは、短いほうを上位エピソード記憶に残す規則を足す。

## 2. 現状

### 2.1 今の採用と入れ替えの規則

RFD0201 の D3 は、順位を写した部分の学習の報酬の割り引かない和で付け、和が 0 より大きいものだけを候補にし、満ちていれば和が最小以上のときだけ入れて最小のもの（同点なら古いもの）を外す、と決めた。同点で新しいものを残す理由は、方策が変わったあとのエピソードを優先するためである（[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D3）。

コードでは、`TopEpisodeMemory::Select` が、新しいエピソードより和が真に大きい枠の数を数え、それが枠の数に等しければ入れない。空きが無ければ、(和, 入った順) が最小の枠を外す（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L2939) の 2939〜2958 行）。

候補を渡すのは、Replay 本体を包む `EpisodeCapturingReplayBuffer` である。lane ごとに、エピソード全体の報酬の和、写せる末尾の報酬の和、写せる末尾の step ごとの報酬の列を持ち、区切り（終端か、`truncation_mode = terminal` の打ち切り）で `TopEpisodeMemory::Entry`（元の lane、`episode_count`、全体の和、末尾の和）を渡す。エピソード全体の長さは数えておらず、`Entry` に長さの欄は無い（同じファイルの 3012〜3049 行、[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L216) の 216〜250 行）。

採用と入れ替えの VERBOSE 行は、`source_lane`・`episode_count`・`slot`・`episode_reward_sum`・`suffix_reward_sum` と、入れ替えでは `replaced_source_lane`・`replaced_episode_count` を出す（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1143) の 1143〜1151 行）。長さは出さない。

メトリクスの群 `38_agent_top_episode` は、01〜10 が学習の更新ごとの値、11〜16 が上位エピソード記憶の状態、21〜24 が margin 損失で、17〜20 は空いている（[metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt#L131) の 131〜150 行）。

### 2.2 段 118 の記憶の中身

段 118 は、IQN、n-step 10、RR4、価値の分解、burda の RND、点を切らず 1/1000 倍（r1k）、SAIL項を全行に（α 0.9）、上位エピソード記憶（`td.mode = plain`、下限あり、16 枠、1 本 16,384 step、打ち切りも終端として入れる）、`episodic_life = false` の構成である（[11_batch_run.bat](../../apps/11_batch_run.bat#L754) の 754〜757 行と段 118 の行）。

2026-12-05 05:37 の時点の Run のログ（Run は走っている）で、採用・入れ替えの VERBOSE 行（2,606 行）を順にたどって各枠の中身を再現し、各枠の (lane, `episode_count`) を、学習側のゲームの終わりの行（`Game over` と `Game truncated by max_episode_frames`）の `game_len` と照合した。経験の step は、近い時刻の INFO 行の `exp_step` で読んだ。四分位は Python の `statistics.quantiles` の既定（exclusive）で求めた。

| 時刻 | 経験の step | 枠の和 | 枠の長さ（中央値・平均・最大、step） |
|---|---|---|---|
| 23:39 | 約 13.8M | 3.5・4.5・6.5 | 13,516・11,022・15,359 |
| 01:06 | 約 22.1M | 6.5 だけ（初めて 16 枠がそろった） | 2,750・3,135・6,012 |
| 02:51 | 約 32.0M | 6.5 だけ | 2,301・3,807・13,433 |
| 05:18 | 約 44.2M | 6.5 だけ | 1,442・2,284・12,865 |

- 学習側のゲームの終わりの行は 18,090 本（`Game over` 17,393 本、27,000 step の打ち切り 697 本）で、そのうち 6,500 点が 204 本（打ち切り 10 本。最初は 23:13、約 11.4M）だった。
- 6,500 点のゲームは、204 本とも到達した部屋の最大が 23 で、通った部屋の数は 8〜10 だった。
- 6,500 点のゲームの長さは、最小 766、第 1 四分位 1,791、中央値 5,402、第 3 四分位 11,038、最大 27,000 step（打ち切り）だった。16,384 step を超えたものが 38 本、1,095 step 以下のものが 16 本（平均 969）あった。
- 16 枠がそろった 22.1M から 44.2M までの採用・入れ替えは 150 回で、どれも和 6.5 どうしの入れ替えだった。

### 2.3 長いゲームの行が記憶で何をするか（見立て）

確かめていない（P11）。記憶の行は、どれも最後に 6.5 を取ったゲームから来る。そのゲームの中の点の入らない往復の行も、次の報酬までの割引で縮んだ正の割引収益を持ち、下限の損失と SAIL項は、その行の Q を割引収益の側へ押し上げる。同じ往復から抜け出せずに終わったゲームは記憶に入らないので、記憶の中の往復の行は、抜け出せた場合の続きだけを代表する。長いゲームが記憶を占めるほど、往復の行が記憶から引かれる割合が増える。短いゲームを残せば、記憶の行に占める往復の行は減る。

### 2.4 外の事例

最良の軌跡を持つ Go-Explore の archive は、点の高い軌跡で上書きし、同じ点なら短い軌跡で上書きする。公式のコードも点、長さの順で比べる。DTSIL も、状態の塊ごとに 1 本の軌跡を持ち、報酬の和が高いか、同じ和で短い軌跡に替える。原典の SIL は、記憶を収益の順位で外さない（[作業ノート: 自己模倣の記憶の持ち方の事例](../../reports/notes/self_imitation_memory.md)、項目 7〜9）。

### 2.5 触る既存部品

| 部品 | 今の働き |
|---|---|
| `TopEpisodeMemory`（[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L216)） | 採否と外す枠を決め（`Select`）、採った経験を 2 つ目の Replay の lane に入れて割引収益を書き（`Store`）、状態の値を返す（`GetStats`） |
| `EpisodeCapturingReplayBuffer`（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L2999)） | `Push` を Replay 本体へ渡し、lane ごとの報酬の和を数え、区切りで `Select` を呼ぶ |
| DQN の `LearnerConfig`（[dqn_config.hpp](../../src/algo/dqn/src/dqn_config.hpp#L354) の 354〜377 行） | `top_episode` の設定を持ち、`ValidateTrainingValues` で値を検査する（[dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L11) の 11〜50 行） |
| `DefaultDQNAgent`・`RainbowAgent` | `learner.top_episode.*` を読む（[default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp#L507) の 507 行、[rainbow_agent.hpp](../../src/algo/dqn/src/rainbow_agent.hpp#L78) の 78 行のあたり） |
| DQN の `Learner` | 上位エピソード記憶を作り、採用の行を出し、メトリクスの値の出どころを持つ（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1133) の 1133〜1152 行、57 行） |

トピック別まとめの「選ばなかった形」のうち関係するのは、上位エピソード記憶の行に掛ける損失を 1 つのキーの値で選ぶ形が、関心ごとのキーに分ける形に置き換わったことである（[324 DQN 系列](../wiki/concepts/framework/324_dqn.md)、[ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md)）。この RFD の同点の扱いも、ほかの関心と独立のキーで持つ（U1）。

### 2.6 同点の判定と浮動小数

`EpisodeCapturingReplayBuffer` は、float で受けた step の報酬を double に足し、写せる末尾から外れた報酬を double から引く（P3）。同じ点の報酬は、毎回同じ float の値になる。Montezuma の点に 0.001 を掛けた値（0.1 から 3 程度）や、±1 に切った報酬は、仮数 24 bit の float で、指数の幅は数 bit に収まる。数十個を double（仮数 53 bit）に足しても、途中の和はどれも正確に表せるので、足す順と引く順によらず、同じ点の組の和は等しい。報酬が連続の値をとる Env（LunarLander の整形された報酬など）では和は正確でないが、和がちょうど等しくなること自体がまれである。計算による見立てで、測っていない（P9）。

## 3. ゴールと非ゴール

ゴール:

- 順位の値（写した部分の学習の報酬の割り引かない和）が等しいエピソードどうしで、学習のエピソードが短いものを上位エピソード記憶に残す規則を、設定で選べるようにする。
- 題材の課題 [issue-20261130-eb5240](../management/issues/issue-20261130-eb5240.md) が片付く（同点の入れ替えで、最新の長いゲームが記憶を占める点。報酬を切る構成の点は U10）。
- 来週の Montezuma の Run で、段 118 と 1 つの設定だけが違う構成を組めるようにする。

非ゴール:

- 順位の値そのもの（割り引かない和）を変えない。割引収益や、和を長さで割った値で並べる形は採らない（§5.2）。
- 経路の多様さを記憶に持たせない。16 枠が同じ経路のゲームで埋まってもよい。方策のばらつきを互いに切り離して持つ形（リーグ学習など）は別の関心である。
- RAM の値とゲームの名前を使わない。汎用の層はゲームを知らない（P7）。
- 損失の側（下限、SAIL項、margin、TD）を変えない。
- 報酬を ±1 に切る構成で、切る前の点で順位を付ける形（題材の課題の候補の 1 つ）は入れない（U10）。

## 4. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 過去の判断 | 順位は写した部分の学習の報酬の割り引かない和。満ちたら最小（同点なら古いもの）を外す。同点で新しいものを残すのは、方策が変わったあとを優先するため | [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D3 | 対象外 |
| P2 | 事実（コード） | `Select` は、和が真に大きい枠の数で順位を出し、(和, 入った順) の最小の枠を外す | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L2939) の 2939〜2958 行 | 対象外 |
| P3 | 事実（コード） | 包む部品は lane ごとに全体の和・末尾の和・末尾の報酬の列を持ち、`Entry` に長さの欄は無い | 同じファイルの 3012〜3049 行、[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L216) の 216〜250 行 | 対象外 |
| P4 | 事実（測定） | 段 118 の 16 枠は 22.1M に 6.5 でそろい、44.2M まで 6.5 どうしで 150 回入れ替わった。枠の長さの平均は 2,284〜3,807 step | §2.2 | 対象外 |
| P5 | 事実（測定） | 段 118 の 6,500 点のゲーム 204 本は、どれも部屋 23 に届き、長さは 766〜27,000 step。16,384 を超えたものが 38 本、短い 16 本の平均は 969 | §2.2 | 対象外 |
| P6 | 事例 | Go-Explore の archive と DTSIL は、和（点）が同じなら短い軌跡に替える | [作業ノート](../../reports/notes/self_imitation_memory.md)、項目 8・9 | 対象外 |
| P7 | 守る線 | 汎用の層はゲームの名前と RAM を持たない | [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D3（P42 を引く） | 対象外 |
| P8 | 過去の判断 | 上位エピソード記憶の設定は関心ごとのキーで持つ | [ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md) | 対象外 |
| P9 | 事実（計算） | 離散の報酬なら、同じ点の組の double の和は足す順によらず等しい | §2.6 | 対象外 |
| P10 | 事実（設定） | 今の Montezuma の土台は、点を切らず 1/1000 倍し、上位エピソード記憶を 16 枠・16,384 step・打ち切りも終端で使う | [11_batch_run.bat](../../apps/11_batch_run.bat#L754) の 754〜757 行 | 対象外 |
| P11 | 事実 | 長いゲームの往復の行が、記憶の中で往復の状態の価値を支える | 欠け（§2.3 は見立て） | 対象外 |
| P12 | 事実 | 記憶を短いゲームに寄せると、評価の報酬が上がるか、往復が減るか | 欠け（この RFD の Run で確かめる。§8） | 対象外 |
| P13 | 事実（コード） | 採用・入れ替えの VERBOSE 行は長さを出さない | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1143) の 1143〜1151 行 | 対象外 |
| P14 | 過去の判断 | 写しは採用のときだけ行い、1 回あたり、ふつうのゲームで約 7〜16 MB、枠いっぱいで約 116 MB と見積もった | [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D21 | 対象外 |
| P15 | 過去の判断 | 群 `38_agent_top_episode` の 11 番からは状態の値で、EMA を置かない。17〜20 は空いている | [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D16・§6.6、§2.1 | 対象外 |

## 5. 候補の比較（材料）

### 5.1 形

| | A 今の形 | B 同点なら短いもの（暫定の既定） | C 割引収益で並べる | D 和を長さで割った値で並べる |
|---|---|---|---|---|
| 正常 | 同じ点の最近の 16 本を持つ | 同じ点のうち短い 16 本に向かって入れ替わる。和が高いものは長さによらず入る | 早く点を取ったものほど上に並ぶ | 点の速いものが上に並ぶ |
| 境界 | 同点が続くと終わるたびに写す | 和も長さも同じなら、今と同じく新しいものを残す。満ちたあとは、より短いものが終わるまで写さない | 割引で後半の報酬が効かず、長いゲームの後半の高い点が順位に効かない（RFD0201 の P23） | 点の低い短いゲーム（100 点で 200 step など）が 6,500 点のゲームより上に並ぶ |
| 性能 | 今のまま | 比べる値が 1 つ増えるだけ。満ちたあとは写しが減る（P14） | 和の代わりに割引の和を数える | 割り算が 1 つ増える |
| 保守性 | 今のまま | 規則が辞書順の 3 段になる | D3 の物差しを変える | 点の物差しを変える |
| 事例 | 原典の SIL は順位で外さない（P6 の作業ノート、項目 7） | Go-Explore、DTSIL（P6） | GASIL（作業ノート、項目 1） | 見当たらない |

### 5.2 選ばなかった形

- C（割引収益で並べる）: 割引で、長いゲームの後半の報酬が順位に効かない。D3 が退けた理由のまま。
- D（和を長さで割る）: 点の高いゲームより、点の低い短いゲームが上に並び、記憶の目的（まれな高い点を持ち続けること）と逆になる。
- 状態の塊ごとに 1 本を持つ形（DTSIL）: 状態の塊を決める物差しが要り、汎用の層では RAM もゲームの名前も使えない（P7）。経路の多様さは非ゴール。

## 6. 未決表

すべて暫定の既定である。グリルで、各行を決まっていない論点として扱う。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 同点の扱いを選ぶ形 | 設定キー `learner.top_episode.tie_mode` を足し、`newer`（今の形）と `shorter` から選ぶ | 段 118 と 1 キーだけ違う対照を組める（P4）。上位エピソード記憶の設定を関心ごとのキーで持つ形（P8）に合う。キーを置かずに常に短いほうを残す形（クリーンブレーク）は、過去の Run を新しい実行体で組み直せなくなる。名前の `_mode` は今の `truncation_mode` にそろえた |
| U2 | 既定値 | `newer` | 今ある設定（11 bat・12 bat の上位エピソード記憶の並び、LunarLander の SIL の群）の意味を変えない。依存: U1 |
| U3 | 長さの定義 | 学習のエピソード全体の長さ。その lane で、前の区切りの次から今の区切りまでに Replay 本体が受けた遷移の数で、写した部分の長さではない | 写した部分の長さは `max_episode_length` で頭打ちになり、段 118 の 6,500 点のゲームのうち 38 本は 16,384 を超えて区別できない（P5）。`episodic_life = true` の構成では命 1 つ分の長さになる。汎用の層は区切りだけを知る（P7）。用語集の「エピソード長」の、lane ごとに数える形（単位は agent step）と同じ意味で、Atari の `game_len` とは `episodic_life = false` のときだけ一致する |
| U4 | 「同じ点」の判定 | 順位の値（double）がちょうど等しいとき。許容の幅を置かない | 離散の報酬なら、同じ点の組の和は等しい（P9）。連続の報酬の Env では同点がまれで、`shorter` は `newer` と同じに振る舞う。幅を置くと、`newer` の挙動も変わるか、2 つの値で比べ方が分かれる |
| U5 | 満ちたときの採否と外す枠 | `shorter` では、(和の大きい順, 長さの短い順, 新しい順) の辞書順で最下位の枠を決める。新しいエピソードが最下位の枠より上なら入れて最下位の枠を外す。和と長さが最下位の枠と等しいときは入れて、最下位のうち最も古い枠を外す。空きがあるときは今と同じく和が正なら入れる | 和と長さが同じなら、D3 の「方策が変わったあとを優先」が残る（P1）。事例は和、長さの順で比べる（P6）。依存: U3・U4 |
| U6 | メトリクス | `metrics.scalar.@top_episode` に `38_agent_top_episode/17_length_min`・`18_length_mean`・`19_length_max`（記憶が持つエピソードの U3 の長さ）を足す。EMA は置かない。`newer` でも出す | 効き目（記憶の長さが下がること）を Run の中で見る（§8）。11〜14 と同じく写しのときだけ変わる状態の値で、EMA は要らない（P15）。`newer` の Run とも比べるため、モードによらず出す。依存: U3 |
| U7 | 採用の VERBOSE 行 | `episode_length=` を足し、入れ替えの行には `replaced_episode_length=` も足す | §2.2 の集計は、採用の行と Atari の終端の行を照合して長さを得た（P13）。行だけで長さが分かれば、DropMerge でも同じに読める。依存: U3 |
| U8 | 同点で長さに負けて入れなかった回数 | 数えない（tag を足さない） | 長さの 3 本（U6）で効き目が見える。足すなら 20 番が空いている（P15） |
| U9 | 新しい RFD か RFD0201 の改訂か | 新しい RFD（この RFD）にし、RFD0201 の本文は変えない。D3 の同点の規則は、この RFD の `tie_mode = newer` として引き継ぐ | RFD0201 は実装済みで、RFD0216・RFD0217 も上に積む形で起こした。今の契約は設計 216 に書く（§11） |
| U10 | 題材の課題の、報酬を ±1 に切る構成の点 | この RFD の非ゴールにする。課題を閉じるとき、対応内容に「Montezuma の土台を点を切らない構成（r1k）に移したので、切る構成の順位は扱わない」と書く | 今の土台は r1k で、点の大きさがそのまま順位になる（P10）。切る構成の順位を扱うなら、子の課題に分ける |
| U11 | 担当と時期 | 実装の入口で決める | 開発者は週末に実装して来週の Run に回したいと述べた（起点）。だれが実装するかは決まっていない |
| U12 | 試運転と並びへの入れ方 | 実装のあと、tmp の Run 名の試運転（Montezuma、`tie_mode = shorter`、数分）で採用の行の長さと 17〜19 の出方を確かめ、11 bat の並びに入れるかを Atari の枠で決める | 並びの実行体は bat の起動時に写すので、走っている並び（段 115〜117）には入らない |
| U13 | PPO 系の入口 | `TopEpisodeMemory::Entry` に長さの欄を必須で足す。PPO 系から上位エピソード記憶を使う課題（末尾 216561）を直すときも、長さを渡す | 汎用の部品の口を 1 つに保つ |

## 7. 仕様（暫定の既定による）

### 7.1 設定キー

U1・U2 による。

| 設定キー | 型と値域 | 既定 | 動作 |
|---|---|---|---|
| `learner.top_episode.tie_mode` | 文字列。`newer`・`shorter` | `newer` | `newer`: 和が等しい枠のうち古いものを外す（今の形）。<br>`shorter`: §7.2 の辞書順で外す |

不正な値は、`truncation_mode` と同じ検査の関数で、構築時に止め、設定キーの全名と受け付ける値を示す（[dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L23) の 23〜24 行と同じ扱い）。

設定例（コロン記法）:

```text
run.@top_short : DefaultDQNAgent.learner.top_episode.tie_mode = shorter
```

### 7.2 採否と外す枠

U3〜U5 による。`shorter` での例を示す。記憶は 16 枠とも和 6.5 で、最も長い枠が 12,865 step とする。

| 新しいエピソード | 結果 |
|---|---|
| 和 6.5、900 step | 入れる。12,865 step の枠を外す |
| 和 6.5、13,000 step | 入れない |
| 和 6.5、12,865 step | 入れる。12,865 step の枠のうち最も古いものを外す |
| 和 7.5、20,000 step | 入れる。最下位（和 6.5 の中で最も長い枠）を外す |
| 和 3.5 | 入れない |

空きがあるときは、和が正なら長さによらず入れる。`16_rank_lost`（写しで順位を落とした数）と `13_return_min`・`14_return_max` は、今と同じく和だけで数える。

### 7.3 長さの数え方

U3 による。`EpisodeCapturingReplayBuffer` は、lane ごとに、`Push` で受けた遷移の数を数え、区切りで `Entry` に入れてから 0 に戻す。全体の和を数えるのと同じ箇所で数え、区切りの扱い（打ち切りを候補にしないときも番号と同じく戻す）も全体の和と同じにする。

### 7.4 メトリクス

U6 による。

| tag | 中身 |
|---|---|
| `38_agent_top_episode/17_length_min` | 上位エピソード記憶が持つエピソードの長さ（U3）の最小 |
| `38_agent_top_episode/18_length_mean` | 同じく平均 |
| `38_agent_top_episode/19_length_max` | 同じく最大 |

設定の行は 11〜16 と同じく、学習の更新（`@learn`）で `$agent` から取る。記憶が空のあいだは、13・14 と同じく値を出さない。

### 7.5 ログ

U7 による。

```text
[V] Top episode replaced: source_lane=21 episode_count=90 slot=7 episode_reward_sum=6.5 suffix_reward_sum=6.5 episode_length=957 replaced_source_lane=78 replaced_episode_count=149 replaced_episode_length=2104
```

### 7.6 性能

`Select` は 16 枠の比較に長さの比較を足すだけで、`Push` には lane ごとに 1 回の加算（1 step あたり lane の数、128 回）を足す。`shorter` では、記憶が満ちたあと、より短いか和の高いエピソードが終わるまで写さないので、写しの回数は今より減る（P14）。性能の受入は持たない。

## 8. 成功の測り方

- 主: 評価側のエピソード報酬（Greedy と ε 0.01）を、段 118 と、同じ土台の Run のぶれ幅で比べる。
- 仕組みが働いたこと: `17_length_min`〜`19_length_max` が、上位の点で 16 枠がそろったあとに下がる。段 118 の分布なら、6,500 点の短い 16 本の平均 969 step（§2.2）に近づく。
- 往復が減ったか: 段 115 から入った部屋ごとの入室の回数（`ram_metric.[121]` の部屋 21、`ram_metric.[122]` の部屋 22）が、学習側と評価側で減るか。6,500 点のゲームの長さの分布（`Game over` 行の `game_len`）が短い側へ寄るか。
- 見立て（§2.3）の確かめ: Trace の部屋 22 の左端の外的の V（段 118 で 1.4〜1.6）が下がるか。

先送りしたものは無い。

## 9. 実装契約

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| `anet::rl::TopEpisodeMemory` | 変更 | 長さの欄を持つ `Entry` を受け、同点の扱いに従って採否と外す枠を決める。持つエピソードの長さの最小・平均・最大を `Stats` で返す | Replay（`replay_buffer.hpp`・`replay_buffer_impl.cpp`） |
| `anet::rl::TopEpisodeMemory::TieMode` | 新規 | 同点の扱い（`Newer`・`Shorter`）の列挙 | Replay（`replay_buffer.hpp`） |
| `EpisodeCapturingReplayBuffer`（実装の中のクラス） | 変更 | lane ごとに学習のエピソードの長さを数え、`Entry` に入れる | Replay（`replay_buffer_impl.cpp`） |
| `anet::rl::dqn::LearnerConfig` | 変更 | `top_episode.tie_mode` を持ち、値を検査する | DQN（`dqn_config.hpp`・`dqn_config.cpp`） |
| `DefaultDQNAgent`・`RainbowAgent` | 変更 | `learner.top_episode.tie_mode` を読む | DQN（`default_dqn_agent.hpp`・`rainbow_agent.hpp`） |
| `anet::rl::dqn::Learner` | 変更 | 同点の扱いを上位エピソード記憶に渡し、採用の行に長さを足し、長さの 3 つの値の出どころを持つ | DQN（`dqn_learner.cpp`） |

## 10. 受入

1. `shorter` の採否（Replay のテスト）: 満ちた記憶（和が同じで長さが違う枠）に対し、§7.2 の 5 つの例のとおりに入れる・入れない・外す枠が決まる。空きがあるときは、和が正なら長さによらず入る。
2. `newer` では、今のテスト（`Episode admission ranks copied rewards and replaces the oldest minimum`、[replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp#L1325)）が、既定の値のまま通る。
3. 長さの数え方: `max_episode_length` より長いエピソードで、`Entry` の長さが写した部分ではなくエピソード全体の遷移の数になる。終端と打ち切りのどちらの区切りでも、次のエピソードは 0 から数える。
4. 設定: `tie_mode` に表に無い値を書くと、構築時に止まり、設定キーの全名と受け付ける値を示す（[dqn_learner_test.cpp](../../src/algo/dqn/src/dqn_learner_test.cpp#L105) の設定の表に行を足す）。
5. メトリクス: `metrics.scalar.@top_episode` を付けた構成で 17〜19 が出て、記憶が空のあいだは出ない。
6. ログ: 採用の行に `episode_length`、入れ替えの行に `replaced_episode_length` が出る（同じテストのファイルの採用の行の期待値を直す）。
7. 試運転: Montezuma の tmp の Run（数分）で、Run フォルダの `config/DefaultDQNAgent.txt` に `DefaultDQNAgent.learner.top_episode.tie_mode = shorter`、`config/env.train.txt` で学習側の `episodic_life` が `false` であることを確かめる。その Run のログの採用・入れ替えの行（`Top episode admitted` と `Top episode replaced`）のすべてについて、`episode_length` が、同じ lane と `episode_count` の学習側の `Game over` 行の `game_len` と一致する。試運転で採用の行が 1 行も出なければ、Run を延ばして出るまで見る。
8. 設計 216 に、同点の扱い、キー、ログの欄、17〜19 が書かれている。`docs/design/216_top_episode_memory.jp.md` を固定文字列 `同点なら古い` で、`docs/design/216_top_episode_memory.en.md` を固定文字列 `oldest among ties` で検索し、当たる行が `tie_mode = newer` の動作の説明だけである。

## 11. 移行対象

- [設計 216](../design/216_top_episode_memory.jp.md)（jp と en）: §1 の採用の規則、§3 の設定の表に `tie_mode` の行、§4 のログの欄と 17〜19。
- [metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt#L146): `@top_episode` に 17〜19 の 3 行。
- テスト: [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp#L1325)、[dqn_learner_test.cpp](../../src/algo/dqn/src/dqn_learner_test.cpp#L98)。
- 用語集（`CONTEXT.md`）は変えない。「上位エピソード記憶」と「エピソード長」はすでにある。
- `apps/runner/config/Atari.txt` と bat の行は、この RFD では変えない。Run に使うかは Atari の枠で決める（U12）。
- 変えないもの: `src/core/base/testdata/rfd0201/acceptance.py` は採用の行の先頭（`source_lane` と `episode_count`）だけを正規表現で読むので、欄を後ろに足しても読める（[acceptance.py](../../src/core/base/testdata/rfd0201/acceptance.py#L128) の 128 行）。[LogPanel_test.cpp](../../src/apps/runner/src/LogPanel_test.cpp#L562) の 562 行の採用の行は、VERBOSE の表示の判定に使う見本で、欄の並びを確かめない。RFD0201 と題材の課題の「同点なら古い」は、当時の記録として残す。

## 12. 実装の順序（ほかの RFD との関係）

`docs/memo/` を `top_episode` と `TopEpisodeMemory` で検索した（2026-12-05、件数の上限なし）。当たった RFD は 0201・0202・0207・0209・0211・0216・0217 で、0202 は wiki の RFD、ほかは実装記録があり、同じ箇所を触るまだ実装していない RFD は無い。

同じ部品を触る未着手の課題に、[issue-20261201-06f84b](../management/issues/issue-20261201-06f84b.md)（写せる末尾の長さを Replay と呼び出し側が別々に決める）がある。どちらが先でもよく、課題が先なら、長さの数えは組み直したあとの部品に足す。この RFD の範囲には入れない。

## 13. 題材の課題の対応表

| ID | 題 | area | 現在のコードで確認した根拠の位置 | 未決表 | 受入 |
|---|---|---|---|---|---|
| [issue-20261130-eb5240](../management/issues/issue-20261130-eb5240.md) | 上位エピソード記憶の採用と入れ替えが報酬の回数と新しさだけで決まり、下位の枠は最新の長いゲームで埋まる | 318_rl_core、324_dqn | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L2939) の 2939〜2958 行 | U1〜U5・U10 | 1〜3・7 |

## 14. グリルの材料

決定ではない。

開発者の発言（2026-12-05）:

- 部屋 22 の左端の価値が高いのは健全かを問い、うまくいけば宝石が取れて高く、うまくいかなければ往復で 0 になる、隔たった分布を平均すればおかしくなるのは当然で、分位点の学習はそのためではないか、分位点の学習とその使い方はどこまでできていて何ができていないか、と問うた。
- 部屋 21 経由ではなく部屋 14 経由のほうがよいと気づかない作りになっているのではないか、それは方策として正しいようでも局所解として望ましくない、リーグ学習のように方策のばらつきを切り離して持つしかないか、と問うた。
- 段 115 の結果を見ても、別の経路をたどれば別の分析になり、ばらばらに見える事象をそれぞれ詰めていると、事象の型を集めるだけで時間が尽きる、と述べた。そのうえで、同じ点なら短いゲームを記憶に残す形を暫定 RFD として起こし、課題の priority を高にするよう指示した。週末に実装し、来週までに実験に回したいと述べた。

AI の案（同日の応答。確かめていない）:

- 分位点は、TD の目標の分布として学ぶが、SAIL項と下限の損失は、分位点の平均から作った 1 つの値に掛けて、どの分位点にも同じ量を足す（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2346) の 2346〜2369 行、[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L60) の 60〜103 行）。上側の分位で行動を比べる UQE 方策と楽観ターゲット（`use_optimistic_target`）は実装にあるが、段 118 の構成は行動の選択も bootstrap も分位点の平均で行う（`EpsilonGreedy`、`use_optimistic_target = false`、`target_policy.policy_type = Greedy`）。同日の最初の応答では「分位点の形を使った行動の選び方は入っていない」と述べたが、入っていて Montezuma の構成で使っていないだけ、と確かめ直した。この件は[課題 issue-20261205-256a1f](../management/issues/issue-20261205-256a1f.md) に記録した。
- 部屋 22 の左端の価値が高いことの主な原因は、期待値を目的にすること自体ではなく、目標の偏り（SAIL項が割引収益の側へ片側だけに押し上げること、上位エピソード記憶が成功したゲームだけを持つこと）にあるという見立て。
- 経路の局所解については、リーグ学習より手前に、同じ点なら短いゲームを残す形（この RFD）と、部屋 22 の青い横線を左から渡り切る率を sticky 0.25・frame skip 4 で測る形がある。

## 15. 参照

- [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D3・D16・D21、§6.6。
- [設計 216](../design/216_top_episode_memory.jp.md)。
- [ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md)。
- [作業ノート: 自己模倣の記憶の持ち方の事例](../../reports/notes/self_imitation_memory.md)、項目 1・7〜9。
- [作業ノート: Montezuma's Revenge のゲームの仕組み](../../reports/notes/montezuma_game_mechanics.md)。
- 段 118 の Run のログ（`data/workspaces/AtariRnd-02/runs/run_20261204-211637_118_mz_r1k_sail_memlbtd_s1/`。リポジトリの外）。
