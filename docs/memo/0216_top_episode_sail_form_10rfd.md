# 上位エピソード記憶を SAIL の形でも学べるようにする（行動の差を作る形と、Munchausen と組める形） 暫定 RFD

> 2026-12-02 起票（暫定）。質疑を省き、決めきれない点は暫定の既定を置いて §6 の未決表に残した。確定事項の節は置かない。
> 起点: Montezuma's Revenge の段 90（上位エピソード記憶と下限の損失）と段 48（使わない）の 30M の重みを Evaluation Trace で見た分析（§2.2）。開発者は、対策の候補のうち「上位エピソード記憶を、行動の差を作る形にする」を SAIL の形で進め、新しく起票せず [issue-20261129-fea3ad](../management/issues/issue-20261129-fea3ad.md) に足すよう指示し、この課題の暫定 RFD の起票までを求めた（2026-12-02）。
> 関連: [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)（上位エピソード記憶と下限の損失。§3 で margin 損失と Replay 本体への SAIL の形を先送りした）、[RFD0168](0168_nstep_target_correction_10rfd.md)（n-step の窓の途中の Munchausen の項。同じ目標の計算を触る。§13）、[issue-20261130-eb5240](../management/issues/issue-20261130-eb5240.md)（上位エピソード記憶の採用と入れ替えの規則）。

## 1. 目的と問題

上位エピソード記憶（[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)）の下限の損失には、2 つの問題がある。

1. **下限は Q を上げるだけで、行動の差を作れない。** 記憶の行動の Q が割引収益より低いときだけ引き上げ、ほかの行動の Q は下げない（§2.1）。Montezuma's Revenge では、上位エピソード記憶に部屋 23 まで行ったゲームを持っていても、Greedy は外的の Q がほぼ同点の場面で往復や待ちに入り、打ち切りまで止まった（§2.2）。
2. **下限を使うモードは Munchausen と組めない。** 構築時に止まるので、Munchausen を使う構成（BTR に寄せた Atari、DropMerge、LunarLander の既定）では、下限を使うには Munchausen を切るしかない（§2.3）。

SAIL（§2.4）は、Advantage Learning で最適でない行動の目標を下げ、収益の高い行動はその減点から外す。上位エピソード記憶の行は割引収益を持つので（§2.5）、SAIL の形を記憶の行に掛ければ、記憶の行動を選ばせる向きに目標を変えられ、Munchausen の項とも同じ形で組める見込みがある。

## 2. 現状

### 2.1 下限の損失の働き

- 上位エピソード記憶から来た行に掛ける損失は、`learner.top_episode.mode` の `lower_bound`（下限だけ）・`lower_bound_td`（下限と通常の損失）・`td`（通常の損失だけ）から選ぶ（[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D9、§6.5）。
- 下限の損失は、割引収益 G_t が Q̄(s_t, a_t) を上回る分にだけ Huber を掛ける。Q̄ ≥ G_t なら損失も勾配も 0 で、Q を下げない（同 §6.3 の表）。Learner は、束の後ろの行（上位エピソード記憶から来た行）だけにこの項を足す（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3036) の 3036〜3049 行）。
- 段 90 の、上位から引いた行のうち下限が効いた割合（`38_agent_top_episode/03_lb_active`）は、4M 窓の平均で 10〜14M 9.0%、14〜30M 5.9〜7.7% だった（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L1501) の 1501 行）。

### 2.2 Montezuma の Trace で見たこと

段 90（`mz_burda_sillb_s1`、報酬を ±1 に切る、下限 `lower_bound`、Munchausen 無効）と段 48（`mz_n10_burda_s1`、上位エピソード記憶なし）の 30M の重みを、Greedy の評価と同じ条件（online の網、τ 固定、sticky 0.25、学習なし）で Evaluation Trace に出し、行動ごとの外的・内的の Q をダンプした（2026-12-01〜02。ダンプは tmp の Run `run_20261201-223158_tmp_trace_sillb_s1`・`run_20261202-001834_tmp_trace_burda_s1` のログ）。行動は、外的の Q に内的の Q の 0.5 倍を足した値の最大で選ばれる。

- 段 90 の Greedy が打ち切りまで止まる型は 4 つあった。そのうち 3 つ（部屋 23 でその場で跳ぶ往復、部屋 21 で右へ跳ぶ往復、部屋 21 と 22 の境目の行き来）は、行動を決めた外的の Q の差が 0.0004〜0.004 で、1 step 遅らせる損（γ 0.997 で (1−γ)V、約 0.004〜0.006）より小さかった。残る 1 つ（部屋 22 の見えない蛇の手前の足場で待つ）は、外的の Q が右へ動く行動を待つ行動より 0.045〜0.114 低く見た。
- 同じ重みで、ε 0.01 の評価は 100 本ずつで報酬の平均 5.73（online の網）・5.93（target の網）、Greedy の 48 本はすべて打ち切りで報酬の平均 3.75〜3.88 だった。
- 段 48 は部屋 22 へ別の道（部屋 14 から梯子）で入り、梯子の上で、青い線が消えている間は外的の Q が「待つ」を 0.007 上に見て、点く 1 step 前に「下りる」を 0.032 上に見て抜けた。
- この節の値は、まだ実験記録に書いていない（延長の Run がそろってから書く）。課題 fea3ad の事象の節に同じ値がある。

### 2.3 Munchausen と組めない

- 下限を使うモードで `learner.munchausen.enabled = true` だと、構築時に止まる（[dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L52) の 52〜53 行）。RFD0201 の D13 は、理由を「Munchausen の Q は方策の項を含み、実際の収益が下限になる理屈がそのままでは当たらない」とだけ書く。
- anet の Munchausen は、取った行動の目標に α·clip(τ log π(a|s), clip_value_min, 0) を足す（[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L130) の 130 行）。既定は α 0.9、τ 0.03、clip_value_min −1（[agent.txt](../../apps/runner/config/agent.txt#L303) の 303〜305 行）。目標の計算は、分位点の Learner、スカラーの Learner、価値を分解した構成の 3 か所で Munchausen の項を作る（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2489) の 2489・2825・2916 行）。
- Montezuma の RND β 0.01・Munchausen 有効の Run（`rnd_b001`）は、20.2〜29.2M の Greedy 160 ゲームのうち 106 本（66%）が 500 点だった（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L220) の 220 行）。Advantage Learning に近い項（§2.4）があっても、Greedy は止まった。

### 2.4 文献の事例

出典は、断らないかぎり [SIL を価値ベースへ広げた手法のサーベイ](../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)（以下「サーベイ」）である。

- **SAIL**（Ferret ら 2020）: 報酬を r ＋ α(max(G, Q⁻(s,a)) − max_b Q⁻(s,b)) に書き換えて、通常の TD の損失に入れる。Advantage Learning の書き換えに α(G − Q⁻(s,a))₊ を足したものに分解でき、自己模倣の部分は収益が Q を上回るときだけ効く。α は 0.9、足す項は [−1, 1] に切る。記憶は別に持たず、replay の各遷移に収益 G の欄を足す。優先度は使わない（サーベイ §2.5）。
- **SAIL の数値**: Montezuma's Revenge で SAIL-IQN は最終 833、RND と n = 3 を足して最終 5,180（サーベイ §3）。sticky ありでも AL-DQN に対する改善を保ったが、幅は小さくなった（サーベイ §6）。素直な移植版（r ＋ α(G − max_b Q⁻)₊）は劣り、著者は古い軌跡の収益が悲観側へずれることを理由に挙げる（サーベイ §2.5）。
- **分布型**: SAIL-IQN の論文は、IQN にも同じ書き換えを掛けるとだけ書き、分位点への掛け方は書かない。分位点の平均から 1 つの値を取り、目標の分位点の全部に同じ値を足す（サーベイ §5）。
- **Advantage Learning**（Bellemare ら 2016）: 最適方策を変えずに、最適でない行動の Q だけを下げて行動の差を広げる。論文は、時間刻みの細かい系で特に大事と位置づける（[論文の解説のサマリ](../wiki/summary/reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03_summary.md) の 30・36 行）。
- **Munchausen**: 極限で action gap を (1+α)/(1−α) 倍にし、温度 τ → 0 で Advantage Learning に帰着する（[Munchausen RL](../wiki/concepts/methods/munchausen.md) の 42 行）。
- **DQfD の large margin 損**（記憶による。リポジトリの資料では確かめていない）: 手本の行動の Q を、ほかのどの行動の Q より幅 m 以上高くする損を、手本の行に掛ける。人の手本での事例で、自分の上位エピソードでの事例は確かめていない。

### 2.5 触る既存部品

- 上位エピソード記憶から来た行は、束の後ろに並び、割引収益を `info` の `episode_discounted_return`（`TopEpisodeMemory::kReturnKey`）で持つ（[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L225) の 225 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3040) の 3040 行）。割引収益は入れたときの γ で計算してあり、打ち切りを `terminal` で入れたときも先を足さない（RFD0201 §6.3）。
- 上位エピソード記憶から来た行には、内的の Head の損失も skip の損失も掛けず、優先度を返さず、IS 重みは 1 である（RFD0201 の D11）。
- 下限を使うモードは、外的の γ を予定で変える構成と、Munchausen が有効の構成で、構築時に止まる（[dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L50) の 50〜53 行）。内的報酬を足して 1 本の Q で学ぶ構成と、報酬のスケールを動的に変える構成は、どのモードでも止まる（RFD0201 の D13）。
- Munchausen の項は、Replay が集約した N-step の収益の先頭の遷移へ一度だけ加え、実空間で計算する。目標の式は `Learner::MakeBellmanTarget` に共通化してある（[ADR 0035](../adr/0035-munchausen-target-learner-local-real-space.md) と先頭の注記）。上位エピソード記憶は 2 つ目の Replay と混ぜる包みで作る（[ADR 0101](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md)）。この RFD はどちらの判断も変えない。
- メトリクスのプロファイル `metrics.scalar.@top_episode` は 10 本（01〜04、11〜16）を持ち、既定の連鎖に入らない（RFD0201 §6.6）。

## 3. ゴールと非ゴール

**ゴール**: 上位エピソード記憶から来た行に、SAIL の形の目標の書き換えを掛けるモードを、設定で選べる形で DQN 系の Learner に足す。そのモードは Munchausen が有効でも使える。Montezuma で、上位エピソード記憶に持ったゲームの道を Greedy が選ぶ割合を、下限の損失より上げられるかを確かめる。題材の課題（fea3ad）が片付く。

| 課題 ID・題 | area | 現行コードの根拠 | 決定 | 受入 |
|---|---|---|---|---|
| [fea3ad 上位エピソード記憶の下限の損失が Munchausen と組めず構築時に止まるので、組める形（SAIL の形など）を足す](../management/issues/issue-20261129-fea3ad.md) | `324_dqn` | [構築時に止める箇所](../../src/algo/dqn/src/dqn_config.cpp#L52)、[下限を足す箇所](../../src/algo/dqn/src/dqn_learner.cpp#L3039) | 未決 U1〜U5・U7・U10 | 1〜6 |

**非ゴール**:

| 退ける案 | 理由（本当の制約か） |
|---|---|
| 上位エピソード記憶の採用・入れ替えの規則を変えること | 記憶に何を残すかの関心で、[eb5240](../management/issues/issue-20261130-eb5240.md) が扱う。制約ではなく分担 |
| Greedy の評価に同点崩しを入れること（τ を毎回引く、ε を小さく足す） | 開発者は、Greedy の結果は学習の結果が遅れて出るものとして取らなかった（2026-12-02。§14）。学習の側を直す |
| 見えない状態の変化を網に持たせること（再帰の網） | 別の関心で、課題も無い（§14）。制約ではない |

**入れないもの（先送り）**: 次のものは、この RFD では作らない。理由は、実験の結果が要るか、別の関心である。どれも本当の制約ではない。

| 入れないもの | 理由 | 作る条件 |
|---|---|---|
| Replay 本体の行にも SAIL の形を掛ける形（論文どおり、§5 の案 B） | 実験の結果が要る。Replay 本体に割引収益の欄とエピソードの終わりの書き込みが要り、すべての目標が変わる。上位エピソード記憶の行だけの効果を先に測る（RFD0201 §3 と同じ線） | 記憶の行だけでは Greedy が乗らず、記憶の道の外の同点が主に残るとき（U8） |
| DQfD の型の幅つき損（§5 の案 C） | 実験の結果が要る | 記憶の行の G が今の V⁻ を下回る場面が多く、SAIL の形では差が付かないと分かったとき（U9・P15） |
| 下限を Munchausen の項の分だけずらす形（fea3ad の 2 つ目の候補） | SAIL の形で Munchausen と組めるなら要らない | SAIL の形を Munchausen と組んだ Run が、下限の組より劣ったとき（U10） |

## 4. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | 下限の損失は、記憶の行動の Q が割引収益より低いときだけ引き上げ、ほかの行動の Q を下げない | RFD0201 §6.3 の表、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3036) の 3036〜3049 行 | 対象外 |
| P2 | 事実（測定） | 段 90 の Greedy の止まり方の 3 型は、外的の Q の差が 1 step 分より小さく、1 型は外的が右を損と見る | §2.2 | 対象外 |
| P3 | 事実（測定） | 段 90 の下限が効いた行は、14〜30M で 5.9〜7.7% | [実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L1501) の 1501 行 | 対象外 |
| P4 | 既存部品の働き | 下限を使うモードは Munchausen と外的の γ の予定で構築時に止まる | [dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L50) の 50〜53 行 | 対象外 |
| P5 | 既存部品の働き | Munchausen は取った行動の目標に α·clip(τ log π(a|s), clip_value_min, 0) を足し、目標を作る箇所は 3 つ | [dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L130) の 130 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2489) の 2489・2825・2916 行 | 対象外 |
| P6 | 既存部品の働き | 記憶の行は束の後ろに並び、割引収益を `episode_discounted_return` で持つ | [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L225) の 225 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3040) の 3040 行 | 対象外 |
| P7 | 事実（文献） | SAIL の書き換えの式、α 0.9、[−1, 1] に切る、記憶を別に持たない | サーベイ §2.5 | 対象外 |
| P8 | 事実（文献） | SAIL-IQN は Montezuma で 833、RND と n = 3 を足して 5,180 | サーベイ §3 | 対象外 |
| P9 | 事実（文献） | Advantage Learning は最適でない行動の Q を下げて差を広げ、時間刻みの細かい系で大事 | [論文の解説のサマリ](../wiki/summary/reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03_summary.md) の 30・36 行 | 対象外 |
| P10 | 事実（文献） | Munchausen は τ → 0 で Advantage Learning に帰着する | [Munchausen RL](../wiki/concepts/methods/munchausen.md) の 42 行 | 対象外 |
| P11 | 事実（測定） | Munchausen 有効の Montezuma の Run も、Greedy の 66% が 500 点で止まった | [実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L220) の 220 行 | 対象外 |
| P12 | 過去の判断 | RFD0201 は margin 損失と Replay 本体への SAIL の形を先送りし、作る条件を書いた | RFD0201 §3 の「入れないもの」 | 対象外 |
| P13 | 過去の判断 | RFD0201 の D12 は、損失の種類が増えるときは関心ごとに `mode` を分ける形へ組み替える、とした | RFD0201 §6.1 の D12 | 対象外 |
| P14 | 事実（文献） | SAIL-IQN は、分位点の平均から 1 つの値を取り、目標の分位点の全部に同じ値を足す | サーベイ §5 | 対象外 |
| P15 | 事実（測定） | 止まった場面で、記憶の行の G が今の V⁻ を上回るか（上回らなければ、SAIL の形は記憶の行動を上げない） | 欠け | 対象外 |
| P16 | 事実（文献） | SAIL を n-step の目標とどう組むか（SAIL-IQN に n = 3 を足した版の書き換えの位置） | 欠け | 対象外 |
| P17 | 用語 | 上位エピソード記憶・下限の損失・割引収益 | [CONTEXT.md](../../CONTEXT.md#L50) の 50〜60 行 | 対象外 |

## 5. 候補の比較（材料）

| 観点 | A: SAIL の形を記憶の行だけに掛ける | B: SAIL の形を Replay の全行に掛ける | C: 記憶の行に幅つき損（DQfD の型） | 今: 下限の損失 |
|---|---|---|---|---|
| 差の作り方 | 記憶の行の目標に α(max(G, Q⁻(s,a)) − V⁻(s)) を足す。G が V⁻ を上回れば記憶の行動を上げ、下回れば AL の減点だけが残る | 全行で、最適でない行動の目標を AL で下げ、収益の高い行動は減点から外す | 記憶の行動の Q を、ほかのどの行動より幅 m 上にする | 記憶の行動の Q を G まで上げるだけ |
| 効く場面 | 記憶の道の上（P6）。G が V⁻ を上回る場面だけ（P15） | 記憶の道の外の同点にも AL が効く（P2・P9） | 記憶の道の上。G と V⁻ の大小によらない | 記憶の行動の Q が G より低い場面（P3 の 6〜9%） |
| Munchausen との組 | Munchausen の項の Q(s,a) を max(G, Q(s,a)) に置き換えて組める（P5・P10） | 同じ | 組める（目標を変えない） | 組めない（P4） |
| 事例 | 論文は全行（P7・P8）。記憶の行だけの事例は無い | SAIL（P7・P8） | 人の手本の事例（記憶による）。自分の上位エピソードの事例は確かめていない | Tang の下限 Q 学習（サーベイ §2.2） |
| 作りの大きさ | 小。記憶の行は割引収益を持つ（P6） | 大。Replay 本体に割引収益の欄と書き込みが要る | 小 | — |
| 欠点 | G が V⁻ を下回る場面では差を作らない（P15）。記憶の道を強める分、記憶の中身（eb5240）が大事になる | すべての目標が変わり、比べる土台が変わる。Munchausen と役割が重なる | 記憶の道を強く固定する。記憶に悪い道が入ると、それも固める | 差を作れない（P1・P2） |

AL に近い項だけでは止まり方が直らない見込みがある（P11）。どの案でも、収益の高い行動を減点から外す部分、または記憶の行動を上げる部分が効くかが要点になる。

## 6. 未決表

この RFD は暫定の起票なので、確定した決定は置かない。各行の暫定の既定は、グリルで見直す。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | どの形にするか | 案 A（SAIL の形を上位エピソード記憶の行だけに掛ける） | 開発者の方向（起点の行）。記憶の行は割引収益を持ち（P6）、Replay 本体に欄を足さずに済む。RFD0201 が先送りした Replay 本体への形（P12）は、記憶の行だけの効果を測ってから |
| U2 | 設定の形 | `learner.top_episode.mode` に値 `sail` を足す。`sail` は「記憶の行に SAIL の書き換えを掛けた通常の損失」で、下限の項は足さない | 最小の変更。ただし RFD0201 の D12 は、損失の種類が増えるときに関心ごとの `mode` へ組み替えるとした（P13）。組み替えるかはグリルで決める。U1 に依る |
| U3 | Munchausen との組み方 | Munchausen が無効なら、記憶の行の目標に SAIL の足す値（§7.1）を足す。有効なら、記憶の行の Munchausen の項を作るときに、取った行動の Q を max(G, Q⁻(s,a)) に置き換え、SAIL の足す値は別に足さない | Munchausen は Advantage Learning に近い項を持つので（P10）、両方を足すと減点が二重になる。fea3ad の候補 1 と同じ形。U1・U2 に依る |
| U4 | 足す値の大きさと切り方 | `learner.top_episode.sail.alpha`（実数の ProfiledValue、既定 0.9）と `learner.top_episode.sail.bonus_clip`（実数、既定 1。足す値を [−c, c] に切る）。Munchausen が無効のときだけ使う | 論文の値（P7）。名前は `learner.munchausen.alpha` にそろえた。報酬を 1/1000 にする構成（r1k）では Q の大きさが違うので、切る幅の既定は構成ごとに見直す見込み。U3 に依る |
| U5 | Q⁻ と n-step の扱い | Q⁻ は target の網の外的の Q（価値を分解した構成では外的の Head、内的報酬の無い構成では唯一の Q）、分位点の Learner では分位点の平均。足す値は n-step の目標に 1 回だけ足す | SAIL の書き換えは target の網の値を使い（P7）、分布型は平均を取って全分位点に同じ値を足す（P14）。Munchausen の項も N-step の収益の先頭の遷移へ一度だけ加える（[ADR 0035](../adr/0035-munchausen-target-learner-local-real-space.md)）。SAIL の論文の n-step との組み方は欠け（P16）。U1 に依る |
| U6 | TBO との組 | `sail` は `learner.use_tbo = true` で構築時に止める | TBO の変換のスケールで SAIL の足す値をどう作るかは、事例も試しも無い。RFD0201 は下限を変換後のスケールで比べたが、足す値は加算なので同じ理屈が当たらない |
| U7 | 構築時の検査 | `sail` は、外的の γ の予定・報酬のスケールの動的な設定・内的報酬を足して 1 本の Q で学ぶ構成で止める（RFD0201 の D13 と同じ）。Munchausen では止めない。`lower_bound`・`lower_bound_td` の Munchausen の止め方は変えない | 割引収益は入れたときの γ とスケールで固まる（RFD0201 の D13）。Munchausen と組めることがこの RFD の目的の 1 つ。下限のモードの組み方は U10 |
| U8 | Replay 本体の行 | 変えない。Replay 本体から来た行の目標は `td` のときと同じ | U1 に依る。Replay 本体への形は先送り（§3） |
| U9 | 幅つき損（案 C） | この RFD では作らない | 実験の結果が要る（§3）。P15 が欠けているので、SAIL の形で差が付く場面が多いかを先に見る |
| U10 | 下限のモードを Munchausen と組むこと | この RFD では変えない（構築時に止めたまま） | SAIL の形で Munchausen と組めるなら要らない（§3）。fea3ad の 2 つ目の候補は §3 の「入れないもの」 |
| U11 | メトリクス | `metrics.scalar.@top_episode` に、`38_agent_top_episode/05_sail_bonus`（記憶の行に足した値の平均、切ったあと）、`06_sail_bonus_ema`、`07_sail_active`（記憶の行のうち G が Q⁻(s,a) を上回った割合）、`08_sail_active_ema` を足す。`sail` 以外のモードでは値を出さず、`sail` では 01〜04 が値を出さない | 下限の 01〜04 と同じ並びにそろえ、割合の名前も `03_lb_active` にそろえた。EMA は最初から置く。`07` は P15 を Run で数える物差しになる。tag は群名と `/` を含めて 40 文字以内 |
| U12 | 効果の比べ方 | 物差しは §9 に書き、基準の構成・seed の数・流す順は、実装のあと Run の段取りとして決める | RFD0201 の D17 と同じ線。Montezuma は Run ごとのぶれが大きいので、数は段取りで決める |
| U13 | 段階 | 分けない | 開発者は分け目を求めていない |
| U14 | 置き場 | 今ある DQN の設定・Learner・数式の機能グループと、メトリクスの設定ファイル、設計文書 216。新しい機能グループは立てない | 足すのは記憶の行の目標の書き換えだけで、RFD0201 の部品の中に収まる |
| U15 | 記憶の順位（eb5240）との関係 | この RFD では順位を変えない。試す Run は、点の順で記憶を選ぶ r1k の構成を主にする | SAIL の形は記憶の道を強める（§5）。報酬を ±1 に切る構成では、骸骨の道のゲームが記憶に残る（eb5240） |

## 7. 仕様（暫定の既定を前提にした形）

この節は、§6 の暫定の既定（U1〜U8・U11）を前提に書く。

### 7.1 SAIL の足す値（Munchausen が無効のとき。U3・U4・U5）

上位エピソード記憶から来た行 i（取った行動 a、割引収益 G）について、Q⁻ を target の網の Q（U5）、V⁻(s) = max_b Q⁻(s, b) とすると、足す値は次のとおりである。

```text
b_i = α · clip( max(G, Q⁻(s, a)) − V⁻(s), −c, c )
y_i = （今の n-step の目標）＋ b_i
```

分位点の Learner では、b_i を目標の分位点の全部に同じだけ足す（U5）。Replay 本体から来た行の目標は変えない（U8）。

| 場面 | b_i |
|---|---|
| a が Q⁻ の最大で、G ≥ Q⁻(s, a) | α · min(G − V⁻, c) ≥ 0。記憶の行動の目標を上げる |
| a が Q⁻ の最大で、G < Q⁻(s, a) | 0 |
| a が最大でなく、G ≤ Q⁻(s, a) | α · max(Q⁻(s, a) − V⁻, −c) ≤ 0。Advantage Learning の減点 |
| a が最大でなく、Q⁻(s, a) < G | α · clip(G − V⁻, −c, c)。G が V⁻ を上回れば正、下回れば減点が小さくなる |

行の当て方: 4 行は「a が Q⁻ の最大か」と「G と Q⁻(s, a) の大小」で条件が重ならず、どの行も 1 行だけに当たる。全行動が同点（V⁻ = Q⁻(s, a)）のときは、a が最大に当たり、1 行目か 2 行目で扱う。

例: §2.2 の部屋 23 の場面のように 18 行動の Q⁻ が 1.85 前後でほぼ同点のとき、記憶の行の G が 2.00 なら b_i は 0.9 × 0.15 = 0.135 で、記憶の行動の目標だけが 0.135 上がる。G が 1.70 なら b_i は 0 で、差は付かない（P15）。

### 7.2 Munchausen が有効のとき（U3）

記憶の行の Munchausen の項を作るとき、今の Q のうち取った行動 a の値を max(G, Q⁻(s, a)) に置き換えてから log π を作る。ほかの行動の値と、Replay 本体から来た行は変えない。b_i は足さない。

### 7.3 設定キー（U2・U4）

| 設定キー | 型と値域 | 既定 | `sail` 以外 | `sail` |
|---|---|---|---|---|
| `learner.top_episode.mode` | 文字列。`none`・`lower_bound`・`lower_bound_td`・`td`・`sail` | `none` | — | — |
| `learner.top_episode.sail.alpha` | 実数の ProfiledValue。0 以上の有限の値。それ以外は構築時に止める | 0.9 | 使わない | Munchausen が無効のときだけ使う |
| `learner.top_episode.sail.bonus_clip` | 実数。0 より大きい有限の値。それ以外は構築時に止める | 1 | 使わない | Munchausen が無効のときだけ使う |

`sail` では、`learner.top_episode.episodes`・`max_episode_length`・`truncation_mode`・`batch_size` を、ほかのモードと同じに使う。

設定例（コロン記法）:

```text
run.@top_sail : DefaultDQNAgent.learner.top_episode.mode = sail
run.@top_sail : DefaultDQNAgent.learner.top_episode.max_episode_length = 16,384
run.@top_sail : DefaultDQNAgent.learner.top_episode.truncation_mode = terminal
```

構築時に止める組（U6・U7。上から順に当て、最初に当たった行で止める。どれにも当たらなければ止めない）:

| 条件（`mode = sail` のとき） | 扱い |
|---|---|
| 内的報酬を足して 1 本の Q で学ぶ構成 | 止める（今の検査のまま） |
| 報酬のスケールを動的に変える設定が有効 | 止める（今の検査のまま） |
| 外的の γ を予定で変える構成 | 止める |
| `learner.use_tbo = true` | 止める |
| `sail.alpha` か `sail.bonus_clip` が値域の外 | 止める |

メッセージは、今の検査と同じく完全キーを示す。

### 7.4 メトリクス（U11）

| tag | 中身 |
|---|---|
| `38_agent_top_episode/05_sail_bonus` | 記憶の行に足した値 b_i（切ったあと）の平均。Munchausen が有効の構成では値を出さない |
| `38_agent_top_episode/06_sail_bonus_ema` | 05 の EMA |
| `38_agent_top_episode/07_sail_active` | 記憶の行のうち、G が Q⁻(s, a) を上回った行の割合 |
| `38_agent_top_episode/08_sail_active_ema` | 07 の EMA |

## 8. 機構ごとのゴールへの寄与と、仮説・比べ方・終わり方

- **SAIL の足す値（U1・U3）**: 記憶の行動の目標を、G が V⁻ を上回る場面で上げ、記憶を持つことを Greedy の行動に乗せる（ゴールの 1 つ目）。Munchausen と組めるようにする（ゴールの 2 つ目）。
- **メトリクス 05〜08（U11）**: 足す値が効いた量と、G が Q⁻ を上回った割合を Run で見る。P15 の欠けを Run で埋める。
- **仮説**: 上位エピソード記憶の行に SAIL の形を掛けると、下限の損失より、Greedy が記憶の道を選ぶ割合が上がる。
- **比べ方**: 同じ seed・同じ構成で、`mode` が `lower_bound`・`sail`・`none` の Run を並べる（数と順は U12）。LunarLander で先にふるい、Montezuma で確かめる。
- **終わり方**: 物差し（§9）で `sail` が `lower_bound` を Run ごとのぶれ幅より上回れば、この形を残す。上回らなければ、`07_sail_active` を見て、G が V⁻ を下回る場面が多いなら案 C、記憶の道の外の同点が主なら案 B を検討する（§3）。

## 9. 成功の測り方

- 主: 評価側の、ε 0.01 の評価のエピソード報酬（開発者の方針。点は参考）。
- 副: Greedy の打ち切りの割合と、止まった部屋。Greedy の点は止まる位置の当たり外れを強く含むので、主にしない。
- 仕組みの確かめ: `05_sail_bonus` が正の値を持ち、`07_sail_active` が 0 に張り付かないこと。
- LunarLander では、RFD0201 の試しと同じ物差し（UQE full と Greedy の平均、評価の局の長さ）を、Munchausen の有無で並べる。

## 10. 実装契約

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場 |
|---|---|---|---|
| `LearnerConfig` | 変更 | `top_episode.mode` の値 `sail` と `top_episode.sail` の設定を持ち、§7.3 の構築時の検査を行う | DQN の設定（`dqn_config`） |
| `Learner` | 変更 | 上位エピソード記憶から来た行の目標に、§7.1 の足す値（Munchausen が無効のとき）か、§7.2 の置き換え（有効のとき）を掛け、§7.4 の値を結果に載せる | DQN の Learner（`dqn_learner`） |

足す値と置き換えの計算は、今ある下限の計算（`ComputeTopEpisodeLowerBound`）と同じく、DQN の数式の機能グループ（`dqn_math`）の関数に置く。

## 11. 受入

1. `learner.top_episode.mode = sail` の DefaultDQN の Learner が、Munchausen 無効と有効のどちらでも構築できる（`dqn_learner_test.cpp` に足すテスト。タグは今の上位エピソード記憶のテストと同じ）。
2. `lower_bound` と `lower_bound_td` は、Munchausen 有効で、今と同じメッセージ（`expected false for lower bound`）で構築時に止まる（今のテストが通る）。
3. Munchausen 無効の `sail` で、記憶の行の目標が「`td` のときの目標 ＋ §7.1 の b_i」に一致する。§7.1 の表の 4 つの場面と全行動が同点の場面と、切る境目（b_i が c と −c に届く値）を、固定の値のテストで確かめる。Replay 本体から来た行の目標は、`td` のときと一致する。
4. Munchausen 有効の `sail` で、記憶の行の Munchausen の項が、取った行動の Q を max(G, Q⁻(s, a)) に置き換えて作られる。Replay 本体から来た行は `td` のときと一致する（固定の値のテスト）。
5. 分位点の Learner で、b_i が目標の分位点の全部に同じだけ足される（固定の値のテスト）。
6. §7.3 の止める組の 5 行が、それぞれ構築時に止まり、メッセージに完全キーが出る（行ごとのテスト）。`sail.alpha` に −0.1 と非有限、`sail.bonus_clip` に 0 と −1 と非有限を渡すと止まる。
7. `metrics.scalar.@top_episode` を連鎖に入れた LunarLander の tmp の Run（30 万 exp step、`mode = sail`）の `metrics.jsonl` に、05〜08 の tag が出て、01〜04 の tag の値が出ない。`mode = lower_bound` の同じ Run では、05〜08 の値が出ず、01〜04 が出る。どちらも WARN が 0 件。
8. 設計文書 216 の日英両版に、`sail` のモード、§7.1〜§7.4 の中身、構築時に止める組が書かれている。

## 12. 移行対象

| 対象 | 直すこと |
|---|---|
| `src/algo/dqn/src/dqn_config.hpp`・`dqn_config.cpp` | `sail` の値、`top_episode.sail` の設定、§7.3 の検査 |
| `src/algo/dqn/src/dqn_learner.cpp` | 記憶の行の目標の書き換え（分位点・スカラー・価値の分解の 3 か所の目標の計算） |
| `src/algo/dqn/src/dqn_math.hpp`・`dqn_math.cpp` | 足す値と置き換えの関数 |
| `src/algo/dqn/src/default_dqn_agent.hpp`・`rainbow_agent.hpp` | 上位エピソード記憶の設定を書く箇所に、`sail` と新しいキーを足す（今 `top_episode.mode` を書く箇所） |
| `apps/runner/config/agent.txt` | `DefaultDQNAgent.@baseline` と `RainbowAgent.@baseline` の `learner.top_episode` の既定に、`sail.alpha`・`sail.bonus_clip` を足す（274〜280 行と 425 行からの並び） |
| `apps/runner/config/metrics_scalar.txt` | `metrics.scalar.@top_episode` に 05〜08 を足す |
| `src/algo/dqn/src/dqn_learner_test.cpp` | 受入 1〜6 のテスト |
| `docs/design/216_top_episode_memory.jp.md`・`.en.md` | 受入 8 |
| `src/core/base/testdata/rfd0194/expected.jsonl` | `dqn_config.cpp` が完全キーを出す呼び出しの一覧（今は `top_episode.lower_bound_td.loss_weight` などの行がある）。§7.3 の検査で `top_episode.sail.alpha`・`top_episode.sail.bonus_clip` の完全キーを出す呼び出しを足すので、その行を足す。作り直す手段は、置き場の説明と、この一覧を読む検査を読んで決める |
| `docs/design/README.jp.md`・`README.en.md` | 216 の行の説明（今は「採用・入れ替え、Replay の混合、下限の損失、終端ログとの照合」）に SAIL の形を足す |

過去の記録（RFD0201 の受入の資材 `src/core/base/testdata/rfd0201/`、実験記録、bat）は書き換えない。

## 13. 実装の順序（ほかの RFD との関係）

- [RFD0168](0168_nstep_target_correction_10rfd.md)（暫定、未実装）は、n-step の窓の途中の Munchausen の項を直し、同じ目標の計算（§2.3 の 3 か所）を触る。どちらが先でもよい。この RFD が先なら、RFD0168 は記憶の行の置き換え（§7.2）を窓の途中の項にも掛けるかを決める。RFD0168 が先なら、この RFD の §7.2 は、窓の途中の項の作り方に合わせて置き換える。
- [eb5240](../management/issues/issue-20261130-eb5240.md)（記憶の採用と入れ替え）は、触る部品が違い、どちらが先でもよい（U15）。

## 14. グリルの材料

決定ではない。グリルで見直す材料として置く。

- 開発者の発言（2026-12-02）: Greedy の結果は学習の結果が遅れて出るので、Greedy に同点崩しを入れる案は取らない。今の探索は行き詰まっていたので、Trace の結果をもとに仕切り直すのはあり（命を失うことを学習で終端にする設定 `E1.episodic_life = true` を含む）。SIL を差を作る形にする案・エピソード内の新しさ・履歴を持つ網は、どれも RFD が要る。LSTM は通るべき道。
- 開発者の発言（2026-12-02）: 差を作る形は SAIL の形で進め、fea3ad に足す。暫定 RFD の起票まで行う。
- AI の案（2026-12-02）: 対策の順は、差を作る形 → 履歴を持つ網 → エピソード内の新しさ。エピソード内の新しさの内的報酬は、そのゲームの履歴で変わるので、履歴を持つ網があると素直。差を作る形の比べる案として DQfD の幅つき損（§5 の案 C）。
- AI の見立て（2026-12-02、未検証）: 止まる場面では、待つ行動の Q が次の状態の値に支えられて 1 step 分しか下がらず、わずかな偏りで決まる。往復は Greedy だけが入るので、学習で直らない。

## 15. 参照

- [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)
- [SIL を価値ベースへ広げた手法のサーベイ](../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)
- [Bellemare ら 2016 の解説](../../reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03.md)
- [Munchausen RL](../wiki/concepts/methods/munchausen.md)
- [Montezuma の実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)
- [設計文書 216](../design/216_top_episode_memory.jp.md)
