# 上位エピソード記憶を、行動の差を作る形（SAIL の形と margin 損失）でも学べるようにする RFD

> 2026-12-02 起票（暫定）。質疑を省き、決めきれない点は暫定の既定を置いて未決表に残した。確定事項の節は置かない。
> 2026-12-02 グリルを行い、暫定の印を外した。未決表の U1〜U15 を、確定事項（§6.1 の D1〜D16）と §3 へ移した。記憶の行に margin 損失を掛ける形（§5 の案 C）を範囲に入れ、設定を関心ごとのキーに組み替える形に改めた。題を「SAIL の形でも学べるようにする」から改めた。残る未決は §9。
> 2026-12-02 同じグリルの中で、別モデル（Opus）の検討を受けて改めた。下限の損失も Munchausen と組めるようにした（D10）。margin 損失は、行動を選ぶ値で比べる形にした（D7）。SAIL項の位置づけ（D4）、比べる群（D12）、分かれ方の表（U16）、スキップが有効の構成の扱い（D5）、記憶の行動が Q の最大である割合のメトリクス（D11）、前提 P24〜P28 を足した。旧い設定キーの扱いの誤り（構築時に止まる、と書いていた）を直した（D15）。足した用語を「SAIL項」に改めた（D16）。レビューの指摘で、受入 2・9・11〜14 の確かめ方、§12 の割り振り（ADR 0102 を足して 60 ファイル）、§6.2 の 2 つ目の表の条件、§3 の案 B の作る条件を直した。
> 起点: Montezuma's Revenge の段 90（上位エピソード記憶と下限の損失）と段 48（使わない）の 30M の重みを Evaluation Trace で見た分析（§2.2）。開発者は、対策の候補のうち「上位エピソード記憶を、行動の差を作る形にする」を SAIL の形で進め、新しく起票せず [issue-20261129-fea3ad](../management/issues/issue-20261129-fea3ad.md) に足すよう指示し、この課題の暫定 RFD の起票までを求めた（2026-12-02）。
> 関連: [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)（上位エピソード記憶と下限の損失。§3 で margin 損失と Replay 本体への SAIL の形を先送りした）、[RFD0168](0168_nstep_target_correction_10rfd.md)（n-step の窓の途中の Munchausen の項。同じ目標の計算を触る。§13）、[issue-20261130-eb5240](../management/issues/issue-20261130-eb5240.md)（上位エピソード記憶の採用と入れ替えの規則）。

## 1. 目的と問題

上位エピソード記憶（[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)）の下限の損失には、2 つの問題がある。

1. **下限は Q を上げるだけで、行動の差を作れない。** 記憶の行動の Q が割引収益より低いときだけ引き上げ、ほかの行動の Q は下げない（§2.1）。Montezuma's Revenge では、上位エピソード記憶に部屋 23 まで行ったゲームを持っていても、Greedy は外的の Q がほぼ同点の場面で往復や待ちに入り、打ち切りまで止まった（§2.2）。
2. **下限を使うモードは Munchausen と組めない。** 構築時に止まるので、Munchausen を使う構成（BTR に寄せた Atari、DropMerge、LunarLander の `run.@munch`）では、下限を使うには Munchausen を切るしかない（§2.3）。

この RFD は、記憶の行に掛ける「行動の差を作る形」を 2 つ足す。1 つは SAIL の形（§2.4）で、記憶の行の目標に、割引収益が Q の最大を上回る分を足す。もう 1 つは margin 損失（§2.4 の DQfD）で、記憶の行動の Q を、ほかのどの行動の Q より決まった幅以上高くする。どちらも Munchausen が有効の構成で使える。あわせて、下限の損失も Munchausen が有効の構成で使えるようにする（D10）。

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
- anet の Munchausen は、取った行動の目標に α·clip(τ log π(a|s), clip_value_min, 0) を足す（[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L130) の 130 行）。この値は 0 以下である。既定は α 0.9、τ 0.03、clip_value_min −1（[agent.txt](../../apps/runner/config/agent.txt#L303) の 303〜305 行）。目標の計算は、分位点の Learner、スカラーの Learner、価値を分解した構成の 3 つの関数で Munchausen の項を作る（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2489) の 2489・2825・2916 行）。
- Montezuma の RND β 0.01・Munchausen 有効の Run（`rnd_b001`）は、20.2〜29.2M の Greedy 160 ゲームのうち 106 本（66%）が 500 点だった（[実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L220) の 220 行）。Advantage Learning に近い項（§2.4）があっても、Greedy は止まった。

### 2.4 文献の事例

出典は、断らないかぎり [SIL を価値ベースへ広げた手法のサーベイ](../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)（以下「サーベイ」）である。

- **SAIL**（Ferret ら 2020）: 報酬を r ＋ α(max(G, Q⁻(s,a)) − max_b Q⁻(s,b)) に書き換えて、通常の TD の損失に入れる。Advantage Learning の書き換えに α(G − Q⁻(s,a))₊ を足したものに分解でき、自己模倣の部分は収益が Q を上回るときだけ効く。α は 0.9、足す項は [−1, 1] に切る。記憶は別に持たず、replay の各遷移に収益 G の欄を足す。優先度は使わない（サーベイ §2.5）。
- **SAIL の数値**: Montezuma's Revenge で SAIL-IQN は最終 833、RND と n = 3 を足して最終 5,180（サーベイ §3）。sticky ありでも AL-DQN に対する改善を保ったが、幅は小さくなった（サーベイ §6）。素直な移植版（r ＋ α(G − max_b Q⁻)₊）は劣り、著者は古い軌跡の収益が悲観側へずれることを理由に挙げる（サーベイ §2.5）。
- **SAIL の公式実装**: IQN 版は、足す値を target の網で今の状態（replay の状態）を評価した Q から作る。取った行動の Q と収益の大きいほうから Q の最大を引き、[−切る幅, 切る幅] に切ってから α を掛け、n-step でまとめた報酬に 1 回だけ足す。目標の分位点の全部に同じ値が足される（[作業ノート](../../reports/notes/self_imitation_memory.md)の項目 12。原典は [sail_rl](https://github.com/google-research/google-research/tree/master/sail_rl) の `agents/sail_iqn.py`）。DQN 版は、負を切り捨ててから [0, 1] に切るので、負の足す値が出ない（サーベイ §4.3）。
- **分布型**: SAIL-IQN の論文は、IQN にも同じ書き換えを掛けるとだけ書き、分位点への掛け方は書かない。公式実装は、分位点の平均から 1 つの値を取り、目標の分位点の全部に同じ値を足す（サーベイ §5）。
- **Advantage Learning**（Bellemare ら 2016）: 最適方策を変えずに、最適でない行動の Q だけを下げて行動の差を広げる。論文は、時間刻みの細かい系で特に大事と位置づける（[論文の解説のサマリ](../wiki/summary/reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03_summary.md) の 30・36 行）。
- **Munchausen**: 極限で action gap を (1+α)/(1−α) 倍にし、温度 τ → 0 で Advantage Learning に帰着する（[Munchausen RL](../wiki/concepts/methods/munchausen.md) の 42 行）。
- **DQfD の margin 損失**（Hester ら 2018）: 損は max_a [Q(s, a) + l(a_E, a)] − Q(s, a_E) で、a_E は手本の行動、l は a = a_E のとき 0、それ以外で正の幅である。幅は 0.8、この損の重みは 1.0。手本の遷移にだけ掛け、自分で集めた遷移には掛けない。通常の TD（1-step と 10-step）は両方に掛ける。この損を外すと、Montezuma's Revenge と Q-Bert で学習中の報酬が下がった（値は図だけ）。手本は人が遊んだ記録で、自分で集めた上位のエピソードに掛けた事例は、この論文に無い（[作業ノート](../../reports/notes/self_imitation_memory.md)の項目 13。原典は [arXiv 1704.03732](https://arxiv.org/abs/1704.03732) の p.3〜6 と補足 p.10）。

### 2.5 触る既存部品

- 上位エピソード記憶から来た行は、束の後ろに並び、割引収益を `info` の `episode_discounted_return`（`TopEpisodeMemory::kReturnKey`）で持つ（[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L225) の 225 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3040) の 3040 行）。割引収益は入れたときの γ で計算してあり、打ち切りを `terminal` で入れたときも先を足さない（RFD0201 §6.3）。
- 上位エピソード記憶から来た行には、内的の Head の損失も skip の損失も掛けず、優先度を返さず、IS 重みは 1 である（RFD0201 の D11）。
- 下限を使うモードは、外的の γ を予定で変える構成と、Munchausen が有効の構成で、構築時に止まる（[dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L50) の 50〜53 行）。内的報酬を足して 1 本の Q で学ぶ構成と、報酬のスケールを動的に変える構成は、どのモードでも止まる（[default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp#L127) の 127〜133 行、RFD0201 の D13）。
- Munchausen の項は、Replay が集約した N-step の収益の先頭の遷移へ一度だけ加え、実空間で計算する。目標の式は `Learner::MakeBellmanTarget` に共通化してある（[ADR 0035](../adr/0035-munchausen-target-learner-local-real-space.md) と先頭の注記）。上位エピソード記憶は 2 つ目の Replay と混ぜる包みで作る（[ADR 0101](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md)）。この RFD はどちらの判断も変えない。
- メトリクスのプロファイル `metrics.scalar.@top_episode` は 10 本（01〜04、11〜16）を持ち、既定の連鎖に入らない（RFD0201 §6.6）。

### 2.6 グリルで確かめたコードの事実

- **足す口**: `Learner::MakeBellmanTarget` は、行ごとの足す値を受け取り、N-step の収益に 1 回だけ足す。TBO が有効でも、実空間で目標を完成させてから変換を 1 回掛ける（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2251) の 2251〜2283 行）。Munchausen の項はこの口を通る。
- **target の網を回す状態**: Munchausen が無効のとき、スカラーの Learner も分位点の Learner も、target の網を次の状態でしか回さない（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2835) の 2835 行と 2781 行）。今の状態の target の Q は、今は計算していない。
- **Munchausen の log π を作る網**: `learner.munchausen.log_policy_mode` で `target`・`online`・`online_reuse` から選び、既定は `target` である（[dqn_config.hpp](../../src/algo/dqn/src/dqn_config.hpp#L248) の 248〜253 行）。
- **価値を分解した構成の Munchausen**: log π は、既定で「外的＋β×内的」の Q から作る。`extrinsic_bootstrap_mode = extrinsic` のときだけ外的の Q から作る（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2916) の 2916〜2923 行）。
- **今の状態の target の Q を計算している構成**: Munchausen が有効で `log_policy_mode = target` の構成だけである。`online`・`online_reuse` では、target の網は次の状態でしか回さない（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2299) の 2299〜2314 行）。
- **行動を選ぶ Q**: 価値を分解した構成では、行動を選ぶ Q は「外的の Q ＋ β × 内的の Q」である。TBO が有効なら、それぞれを実空間へ戻して合わせてから変換を掛ける（[dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L540) の 540〜557 行）。段 90 の β は 0.5 である（§2.2）。
- **スキップが有効の構成の目標**: スキップ（TempoRL）が有効のとき、目標の計算には、束の行の 2 倍の行（通常の n-step の行と、スキップの窓の行）が渡る（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2692) の 2692〜2698 行）。LunarLander の既定の Run プロファイルは、スキップが有効である（[LunarLander.txt](../../apps/runner/config/LunarLander.txt#L34) の 34 行）。
- **IQN の分位点の抽選**: IQN の目標は、次の状態の行動を選んだあとに、target の網へ渡す分位点を引く（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2775) の 2775〜2781 行）。引く順が変わると、同じ seed でも目標の値が変わる。
- **読まれない設定キー**: Learner の設定キーは、読まれなくても構築時に止まらず、Run の構築の終わりに WARN の一覧に 1 回出るだけである。DefaultDQNAgent が読み残しを止めるのは、Actor の設定の範囲だけである（[default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp#L719) の 719〜721 行、[AGENTS.md](../../AGENTS.md) の「クリーンブレーク方針」）。
- **Munchausen が有効のときの Q の高さ**: Munchausen の目標は、次の状態の値に、方策で重み付けした Q − τ log π を使う（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2826) の 2826 行）。方策のエントロピーを H とすると、次の状態の側で 1 step あたり約 γτH が足され、取った行動の側で α·τ log π が引かれる。Q がほぼ同点の状態では、差し引き約 (γ − α)τH が 1 step ごとに積み上がる。そのため Q は、外的報酬だけの割引収益より高く出る向きにずれる。既定（α 0.9、τ 0.03）と γ 0.997 で、方策が一様に近い状態が続くなら、ずれは最大で H（nats）と同じ桁になる（18 行動の一様で H は約 2.9）。大きさは Run で測らないと分からない（U19）。
- **P15 の手がかり**: §2.1 の 5.9〜7.7% は、記憶の行のうち G が今の網の Q̄(s, a) を上回った割合である。Q の最大は Q̄(s, a) 以上なので、G が Q の最大を上回る行は、この割合以下になる。ただし、下限の損失で Q を G まで引き上げた網の値で、止まった場面に限った値ではない。記憶の中身は checkpoint に残らず（RFD0201 の D15）、§2.2 の Trace のログは詳しいダンプが 25 step 分だけなので、今ある記録からは、止まった場面に限った値を出せない。

## 3. ゴールと非ゴール

**ゴール**: 上位エピソード記憶から来た行に、行動の差を作る形（SAIL の形の目標の書き換えと、margin 損失）を掛けられるようにし、設定で選べる形で DQN 系の Learner に足す。下限の損失を含め、記憶の行に掛ける形はどれも Munchausen が有効でも使える。Montezuma で、上位エピソード記憶に持ったゲームの道を Greedy が選ぶ割合を、下限の損失より上げられるかを確かめる。題材の課題（fea3ad）が片付く。

| 課題 ID・題 | area | 現行コードの根拠 | 決定 | 受入 |
|---|---|---|---|---|
| [fea3ad 上位エピソード記憶の下限の損失が Munchausen と組めず構築時に止まるので、組める形（SAIL の形など）を足す](../management/issues/issue-20261129-fea3ad.md) | `324_dqn` | [構築時に止める箇所](../../src/algo/dqn/src/dqn_config.cpp#L52)、[下限を足す箇所](../../src/algo/dqn/src/dqn_learner.cpp#L3039) | D1〜D16 | 1〜16 |

**非ゴール**:

| 退ける案 | 理由（本当の制約か） |
|---|---|
| 上位エピソード記憶の採用・入れ替えの規則を変えること | 記憶に何を残すかの関心で、[eb5240](../management/issues/issue-20261130-eb5240.md) が扱う。制約ではなく分担 |
| Greedy の評価に同点崩しを入れること（τ を毎回引く、ε を小さく足す） | 開発者は、Greedy の結果は学習の結果が遅れて出るものとして取らなかった（2026-12-02。§14）。学習の側を直す。制約ではなく方針 |
| 見えない状態の変化を網に持たせること（再帰の網） | 別の関心で、課題も無い（§14）。制約ではない |

**入れないもの（先送り）**: 次のものは、この RFD では作らない。理由は、実験の結果が要るか、別の関心である。どれも本当の制約ではない。

| 入れないもの | 理由 | 作る条件 |
|---|---|---|
| Replay 本体の行にも SAIL の形を掛ける形（論文どおり、§5 の案 B） | 別の関心（ふつうの経験全体の目標を変える）で、実験の結果も要る。Replay 本体に割引収益の欄とエピソードの終わりの書き込みが要り、すべての目標が変わる | §9 の U16 の (4) に当たり、margin 損失の群でも `09_act_match` が上がったのに Greedy の打ち切りの割合が変わらなかったとき |
| 下限と SAIL項の割引収益を、Munchausen の項の分だけずらす形（fea3ad の 2 つ目の候補を、SAIL項にも当てたもの） | 実験の結果が要る。Munchausen が有効だと Q が割引収益より高く出て、下限も SAIL項も効きにくくなる見込みがあるが（P27）、大きさが分からない（U19） | LunarLander か Breakout の、Munchausen が有効の構成で、`03_lb_active` か `07_sail_active` のどちらか一方でも、Munchausen が無効の同じ構成の値の半分を下回り、margin 損失の群も、Munchausen が有効で上位エピソード記憶を使わない基準を上回らなかったとき |

## 4. 前提

P1〜P21 は、グリルの最初に共通の前提として示し、説明が要る番号は挙がらなかった。P22・P23 は、D1 の問いに添えた前提である。P24〜P28 は、起草のあとの別モデルの検討で足した前提である。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | 下限の損失は、記憶の行動の Q が割引収益より低いときだけ引き上げ、ほかの行動の Q を下げない | RFD0201 §6.3 の表、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3036) の 3036〜3049 行 | 済み |
| P2 | 事実（測定） | 段 90 の Greedy の止まり方の 3 型は、外的の Q の差が 1 step 分より小さく、1 型は外的が右を損と見る | §2.2 | 済み |
| P3 | 事実（測定） | 段 90 の下限が効いた行は、14〜30M で 5.9〜7.7% | [実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L1501) の 1501 行 | 済み |
| P4 | 既存部品の働き | 下限を使うモードは Munchausen と外的の γ の予定で構築時に止まる | [dqn_config.cpp](../../src/algo/dqn/src/dqn_config.cpp#L50) の 50〜53 行 | 済み |
| P5 | 既存部品の働き | Munchausen は取った行動の目標に α·clip(τ log π(a|s), clip_value_min, 0) を足す。0 以下の値で、目標を作る関数は 3 つ | [dqn_math.cpp](../../src/algo/dqn/src/dqn_math.cpp#L130) の 130 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2489) の 2489・2825・2916 行 | 済み |
| P6 | 既存部品の働き | 記憶の行は束の後ろに並び、割引収益を `episode_discounted_return` で持つ | [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp#L225) の 225 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3040) の 3040 行 | 済み |
| P7 | 事実（文献） | SAIL の書き換えの式、α 0.9、[−1, 1] に切る、記憶を別に持たない | サーベイ §2.5 | 済み |
| P8 | 事実（文献） | SAIL-IQN は Montezuma で 833、RND と n = 3 を足して 5,180 | サーベイ §3 | 済み |
| P9 | 事実（文献） | Advantage Learning は最適でない行動の Q を下げて差を広げ、時間刻みの細かい系で大事 | [論文の解説のサマリ](../wiki/summary/reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03_summary.md) の 30・36 行 | 済み |
| P10 | 事実（文献） | Munchausen は τ → 0 で Advantage Learning に帰着する | [Munchausen RL](../wiki/concepts/methods/munchausen.md) の 42 行 | 済み |
| P11 | 事実（測定） | Munchausen 有効の Montezuma の Run も、Greedy の 66% が 500 点で止まった | [実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L220) の 220 行 | 済み |
| P12 | 過去の判断 | RFD0201 は margin 損失と Replay 本体への SAIL の形を先送りし、作る条件を書いた | [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) §3 の「入れないもの」 | 済み |
| P13 | 過去の判断 | RFD0201 の D12 は、損失の種類が増えるときは関心ごとに `mode` を分ける形へ組み替える、とした | [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) §6.1 の D12 | 済み |
| P14 | 事実（文献） | SAIL-IQN の公式実装は、分位点の平均から 1 つの値を取り、目標の分位点の全部に同じ値を足す | サーベイ §5 | 済み |
| P15 | 事実（測定） | 止まった場面で、記憶の行の G が今の Q の最大を上回るか（上回らなければ、SAIL の形は記憶の行動を上げない）。手がかりは §2.6 | 欠け（分かれ方で決めた。§9 の U16） | 済み |
| P16 | 事実（文献） | SAIL の公式実装の IQN 版は、足す値を target の網の今の状態の Q から作り、切ってから α を掛け、n-step でまとめた報酬に 1 回だけ足す | [作業ノート](../../reports/notes/self_imitation_memory.md)の項目 12 | 済み |
| P17 | 用語 | 上位エピソード記憶・下限の損失・割引収益 | [CONTEXT.md](../../CONTEXT.md#L50) の 50〜60 行 | 済み |
| P18 | 既存部品の働き | 目標の計算には、実空間で 1 回だけ足す口がある。TBO でも実空間で足してから変換する | §2.6、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2251) の 2251〜2283 行 | 済み |
| P19 | 既存部品の働き | Munchausen の log π を作る網は `learner.munchausen.log_policy_mode` で 3 通り（既定は `target`） | [dqn_config.hpp](../../src/algo/dqn/src/dqn_config.hpp#L248) の 248〜253 行 | 済み |
| P20 | 事実（文献） | SAIL の公式実装の DQN 版は負を切り捨てるので負の足す値が出ない。IQN 版は負も出る | サーベイ §4.3 | 済み |
| P21 | 事実（測定） | 段 90 は 14M 以降、記憶が部屋 23 のゲームで埋まったが、Greedy は 26〜30M の 64 本中 39 本が部屋 22 で打ち切りまで続いた。P12 の 2 つの作る条件に当たる | [自己模倣による価値学習](../wiki/concepts/methods/self_imitation.md) の 34 行、[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md) §3 | 済み |
| P22 | 事実（文献） | DQfD は、手本の遷移にだけ、手本の行動の Q をほかの行動より幅 0.8 以上高くする損（重み 1）を掛ける。外すと Montezuma と Q-Bert で学習中の報酬が下がった。自分の上位エピソードに掛けた事例は無い | [作業ノート](../../reports/notes/self_imitation_memory.md)の項目 13 | 対象外 |
| P23 | 既存部品の働き | SAIL項には、target の網で今の状態を評価した Q が要る。Munchausen が無効のとき、target の網は次の状態でしか回していない | §2.6、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L2835) の 2835 行 | 対象外 |
| P24 | 事実（測定） | LunarLander（3 seed × 2M）では、Munchausen と `td` の組が、Munchausen なしの `td` と同じ帯に入った。下限が効いた行の割合は 1.5〜2M で 0.40〜0.61 で、Montezuma の段 90（5.9〜9.0%）と桁が違う | [自己模倣による価値学習](../wiki/concepts/methods/self_imitation.md) の 30・32 行、[実験記録](../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md) | 対象外 |
| P25 | 事実（測定） | Montezuma（RND β 0.01、seed 1 の 1 本ずつ）の 20.2〜29.2M の Greedy 160 ゲームで、2500 点に届いたのは Munchausen 無効で 99 本、有効で 5 本だった。無効の側は Double DQN も有効にした 2 変数の比較である | [Munchausen RL](../wiki/concepts/methods/munchausen.md) の 52 行 | 対象外 |
| P26 | 事実（測定） | 止まった場面で、通常の損失と両立できる行動の差は、1 step 遅らせる損 (1−γ)V（約 0.004〜0.006）までである | §2.2 | 対象外 |
| P27 | 既存部品の働き | Munchausen が有効だと、Q は外的報酬だけの割引収益より高く出る向きにずれる。大きさは測っていない | §2.6。大きさは欠け（分かれ方で決めた。§9 の U19） | 対象外 |
| P28 | 事実（測定） | 止まった場面で、内的の Q の行動の間の差が、margin 損失の幅より大きいか | 欠け（前提なしで決めた。D7 は行動を選ぶ値で比べるので、差の大きさに依らない） | 対象外 |

## 5. 候補の比較（材料）

| 観点 | A: SAIL の形を記憶の行だけに掛ける | B: SAIL の形を Replay の全行に掛ける | C: 記憶の行に margin 損失（DQfD の型） | 今: 下限の損失 |
|---|---|---|---|---|
| 差の作り方 | 記憶の行の目標に α(max(G, Q⁻(s,a)) − V⁻(s)) を足す。G が V⁻ を上回れば記憶の行動を上げる | 全行で、最適でない行動の目標を AL で下げ、収益の高い行動は減点から外す | 記憶の行動の Q を、ほかのどの行動より幅以上、上にする | 記憶の行動の Q を G まで上げるだけ |
| 効く場面 | 記憶の道の上（P6）。G が V⁻ を上回る場面だけ（P15） | 記憶の道の外の同点にも AL が効く（P2・P9） | 記憶の道の上。G と V⁻ の大小によらない | 記憶の行動の Q が G より低い場面（P3 の 5.9〜7.7%） |
| Munchausen との組 | 足す値を Munchausen の項に重ねて足せる（P18） | 同じ | 損失なので、そのまま組める | 組めない（P4） |
| 事例 | 論文は全行（P7・P8）。記憶の行だけの事例は無い | SAIL（P7・P8） | DQfD（P22）。自分の上位エピソードの事例は無い | Tang の下限 Q 学習（サーベイ §2.4） |
| 性能 | Munchausen が無効のとき、記憶の行のぶん target の網の計算が増える（P23） | 全行のぶん増える | 増えない。今の網の全行動の Q は計算済み | — |
| 作りの大きさ | 小。記憶の行は割引収益を持つ（P6） | 大。Replay 本体に割引収益の欄と書き込みが要る | 小。下限の項を足す箇所の隣に入る | — |
| 欠点 | G が V⁻ を下回る場面では差を作らない（P15）。記憶の道を強める分、記憶の中身（eb5240）が大事になる | すべての目標が変わり、比べる土台が変わる。Munchausen と役割が重なる | 記憶の道を強く固定する。記憶に悪い道が入ると、それも固める | 差を作れない（P1・P2） |

AL に近い項だけでは止まり方が直らない見込みがある（P11）。どの案でも、収益の高い行動を上げる部分、または記憶の行動をほかより上にする部分が効くかが要点になる。

表の「今」の列の「組めない」は、今のコードの検査のことで、この RFD は下限も Munchausen と組めるようにする（D10）。案 A の列は、論文の式（負の値も足す）で書いてある。この RFD の既定は負の値を出さないので（D4）、式は、論文が劣ったと書く素直な移植版と同じになる。P8 の数値は、Advantage Learning の部分を含む全行の形の数値で、この RFD の既定の形の裏付けにはならない。

## 6. 確定事項と仕様

### 6.1 確定事項

| 番号 | 決定 | 理由と、よりどころ |
|---|---|---|
| D1 | 案 A（SAIL の形を記憶の行だけに掛ける）と案 C（記憶の行に margin 損失を掛ける）の両方を作り、設定で選ぶ。2 つは一緒にも掛けられる。案 B は作らない（§3） | P15（止まった場面で G が Q の最大を上回るか）は欠けたまま、Run の結果ごとの分かれ方で決めた（U16）。その「割合が低い」の行に、案 C が要る。P3（段 90 で下限が効いた行は 5.9〜7.7%）から、案 A の足す値が正になる行は少ない見込みがある。P2（止まる 4 型のうち 3 型は Q の差が 1 step 分より小さい）の場面は、G と Q の最大がほぼ同じになりやすい。同じ実行体で下限・案 A・案 C を比べれば、ビルドの違いが比較に混ざらない。開発者が選んだ（2026-12-02）。起点の方向（SAIL の形で進める）は、案 A を作ることで保つ |
| D2 | 設定は、記憶の行に掛けるものを関心ごとのキーに分ける。関心は、記憶を持つか、通常の損失とその目標、下限の損失、margin 損失の 4 つである。今の `learner.top_episode.mode` と `lower_bound_td.loss_weight` は消し、現用の設定・bat・文書・テストを新しいキーへ移す（§12） | P13（RFD0201 の D12 は、損失の種類が増えるときは関心ごとに分ける、とした）の条件に、D1 の margin 損失が当たる。1 つのキーに値を足す形では、案 A と案 C を一緒に掛ける組を表せず、関心を足すたびに値が掛け算で増える。Learner は、行ごとの損失を項ごとの重みで足しているので（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L3036)）、関心ごとのキーがそのまま合う。開発者が選んだ（2026-12-02）。判断は [ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md) に記録した |
| D3 | 設定キーの名前と既定は §6.5 の表のとおりとする。記憶を持つかは `enabled`、通常の損失は `td.mode`（`none`・`plain`・`sail`）、SAIL の値は `td.sail` の下、下限は `lower_bound` の下、margin 損失は `margin` の下に置く。下限の重みは `lower_bound.loss_weight` の 1 つにまとめる | するかしないかは真偽のキー、形を選ぶものは `mode`、量は値のキーで持つ（[実装 レビュー観点](../quality/impl.md#名前)の「名前の付け方」の 5・10）。`td.mode` は、通常の損失を掛けるかと、その目標の作り方が切り離せない（目標の書き換えは、通常の損失を掛けるときだけ意味がある）ので、1 つのキーにする。`alpha` と `loss_weight` は、今ある `learner.munchausen.alpha` と `lower_bound.loss_weight` にそろえた。`clip_min` と `clip_max` は、今ある `learner.munchausen.clip_value_min` と同じく切る端の値で、SAIL項は下と上の両方の端を持つので、2 つのキーにした。下限の重みを 1 つにすると、通常の損失の有無で重みを別にできなくなるが、どちらも既定は 1 で、分けた値を使った Run は無い（D2 に依る） |
| D4 | SAIL項は、§6.2 の式で作る。差を [`clip_min`, `clip_max`] に切ってから α を掛ける。`clip_min` の既定は 0 で、負の値を出さない | 式と順は公式実装と同じ（P16）。負の足す値は、最適でない行動の目標を下げる Advantage Learning の部分で、論文では全行に掛かる。記憶の行だけに掛けると、記憶の行動の目標だけが下がり、比べる相手の行動（Replay 本体の行にある）には掛からないので、記憶の行動を選ばせるゴールと逆に働く（D9 に依る）。公式実装の DQN 版は負を出さない（P20）。論文の IQN 版の形は、`clip_min = -1` で選べる。既定では、Q⁻(s, a) が V⁻(s) 以下なので、式は α · clip(G − V⁻(s), 0, `clip_max`) と同じになり、論文が劣ったと書く素直な移植版（§2.4）と同じ式である。記憶の行動を引き上げる強さは、下限の損失より弱い（通常の目標を T とすると、釣り合いの Q は (T ＋ αG)/(1 ＋ α) で、T から開く差は下限の約半分）。SAIL項の役目は、下限より強く引き上げることではなく、目標の側から引き上げる形を、同じ実行体で比べられるようにすることである |
| D5 | SAIL項に使う Q は、target の網で今の状態を評価した、実空間の外的の Q（価値を分解した構成では外的の Head、内的報酬の無い構成では唯一の Q）とする。分位点の Learner では、分位点ごとに実空間へ戻してから平均した値を使う。足す値は、n-step の目標に 1 回だけ足し、分位点の全部に同じ値を足す。TBO が有効の構成でも使える。SAIL項のための計算は、今ある乱数の引きの順を変えず、Replay 本体から来た行の目標の値を変えない。スキップが有効の構成では、スキップの窓の行の SAIL項を 0 とする | 公式実装と同じ（P14・P16）。分位点ごとに実空間へ戻してから平均する点は、今の Munchausen の項にそろえた（§2.6）。乱数の引きの順を変えると、IQN では Replay 本体の行の目標まで変わり、`td.mode = plain` の構成と比べられなくなる（§2.6）。記憶の行は skip の損失に入らないので（D9）、窓の行の値は学習に効かない。足す口はすでにあり、TBO でも実空間で足してから変換する（P18、[ADR 0035](../adr/0035-munchausen-target-learner-local-real-space.md)）。暫定の既定は TBO で止めるとしていたが、止める理由が無い。割引収益は実空間の外的報酬の割引和なので、比べる相手も実空間の外的の Q にする（P6） |
| D6 | Munchausen が有効のときも、Munchausen の項は今のまま作り、SAIL項を同じ式で重ねて足す。Munchausen の項の中の Q は置き換えない | Munchausen の項は 0 以下なので（P5）、項の中の Q を置き換える形では、記憶の行動は減点を外されるだけで、目標は通常より上がらない。ゴールは記憶の行動を選ばせることである。式が Munchausen の有無によらず 1 つで済み、足す口も 1 つである（P18）。`clip_min` が既定の 0 なら、Munchausen の減点と重ならない（D4 に依る）。開発者が選んだ（2026-12-02）。ただし、Munchausen が有効だと Q が割引収益より高く出る向きにずれるので（P27）、G が V⁻ を上回る行は、Munchausen が無効の構成より少なくなる見込みである。大きさは Run で測る（U19） |
| D7 | margin 損失は、§6.3 の式で作る。使う Q は、今の網の、行動を選ぶのと同じ Q とする。価値を分解した構成では「外的の Q ＋ β × 内的の Q」で、内的の Head へは勾配を流さず、外的の Head だけを動かす。内的報酬の無い構成では唯一の Q である。分位点の Learner では分位点の平均とし、TBO では、行動を選ぶときと同じ変換後のスケールのまま比べる。行の損失は、束の全部の行で平均する。幅の既定は 0.1、重みの既定は 1 とする。Munchausen が有効の構成と、外的の γ を予定で変える構成でも使える | 式は DQfD と同じ（P22）。ゴールは Greedy が記憶の行動を選ぶことで、Greedy は外的と内的を合わせた値で選ぶので（§2.6）、同じ物差しで比べる。外的の Q だけで比べると、内的の Q の差が幅より大きい場面では、margin 損失を満たしても Greedy の行動が変わらない（P28）。内的の Head へ勾配を流さないのは、記憶に写した遷移の内的報酬が古く、記憶の行に内的の損失を掛けない扱い（D9）にそろえるためである。代わりに、学習側も、記憶の状態では新しさより記憶の行動を選びやすくなる。開発者が選んだ（2026-12-02）。束の全部の行で平均する点は、今ある下限の損失にそろえた（RFD0201 の D10）。幅 0.1 は、報酬を ±1 に切る構成の止まった場面で、Q が 1.85 前後、行動の差が 0.0004〜0.114 だったこと（P2）から置いた。通常の損失と両立できる差（P26 の約 0.005）の約 20 倍なので、止まった場面では、差が幅に届かず、margin 損失が掛かり続けるのが既定の姿になる（U18）。報酬のスケールが違う構成では、構成ごとに置く（U17）。目標を変えず、割引収益も使わないので、Munchausen と γ の予定に制約が無い |
| D8 | 構築時の検査は §6.5 の表のとおりとする。記憶を持つのに何の損失も掛けない組、γ を予定で変える構成で割引収益を使う組（下限か SAIL）は、構築時に止める。Munchausen が有効で下限を使う組は、止めない（D10） | 何の損失も掛けない組は、束の行を使って何も学ばない。割引収益は入れたときの γ で固まる（RFD0201 の D13）。SAIL も割引収益を使うので、同じ制約が掛かる（D5 に依る） |
| D9 | Replay 本体から来た行の目標と損失は変えない。記憶の行に、内的の Head の損失も skip の損失も掛けず、優先度を返さず、IS 重みを 1 にする扱いも変えない | 案 B を先送りにした（§3）。記憶の行の扱いは RFD0201 の D11 のままで、変える理由がこの RFD に無い |
| D10 | 下限の損失も、Munchausen が有効の構成で使えるようにする。今ある「下限を使うモードで Munchausen が有効なら構築時に止める」検査を消す。知らせもしない。RFD0201 の D13 のうち、この組を止める部分を改める | RFD0201 の D13 が止めた理由（Munchausen の Q は方策の項を含み、実際の収益が下限になる理屈がそのままでは当たらない）は、割引収益と Q を比べる SAIL項にも同じに当たる（P27）。SAIL項は許して（D6）下限だけを止めると、理由がそろわない。組は実行でき、効いたかは今ある `03_lb_active` で見える。Munchausen を使う構成（Breakout、DropMerge など）で、下限をそのまま試せるようになり、fea3ad の題の「組める形を足す」を直接満たす。Munchausen が下げた記憶の行動の Q を、下限が押し戻す引っ張り合いが起きうるが、Run で見る（U19）。別モデルの検討の指摘を受けて、開発者が選んだ（2026-12-02）。起草のときは、止めたままにしていた。知らせないのは、効き目が弱まるかを測っていないためで、Fail-Fast 原則の表の「組み合わせで効き目が弱まる構成」には、まだ当てない。U19 で弱まると分かったら、WARN を足すかをそのときに決める。SAIL項と Munchausen の組（D6）も同じ扱いにする |
| D11 | メトリクスは、プロファイル `metrics.scalar.@top_episode` に §6.6 の 10 本を足し、既定の連鎖には入れない。SAIL項の平均、割引収益が Q の最大を上回った行の割合、記憶の行動が Q の最大である行の割合、margin 損失の平均、margin 損失が 0 でない行の割合と、それぞれの EMA である | 既定の連鎖に入れると、ほかの Run の比較の設定が変わる（RFD0201 の D16）。記憶の行動が Q の最大である行の割合は、ゴール（Greedy が記憶の行動を選ぶ）を、記憶の状態で直接測る。掛ける損失によらず同じ意味なので、どの群でも出す。tag の語 `sail_bonus` は、用語集の「SAIL項」の値を指す。今ある Munchausen項の tag（`36_agent_munchausen/04_bonus_mean`）が `bonus` の語を使うので、それにそろえた。割引収益が Q の最大を上回った行の割合は、P15 を Run で測る物差しである（U16）。EMA は、あとから足すと tag の番号がずれるので、最初から置く |
| D12 | 効果の比べ方は、物差しと判定の基準をこの RFD に書く（§7・§8）。狙いの確かめは Greedy の打ち切りの割合と止まった部屋で、悪くなっていないかの確かめは ε 0.01 の評価のエピソード報酬とする。Montezuma で比べる群は、下限、SAIL、下限と margin 損失、通常の損失と margin 損失、SAIL と margin 損失の 5 つで、どれも Munchausen を無効にそろえる。Munchausen と組めることは、LunarLander で、Munchausen が有効で上位エピソード記憶を使わない群と、Munchausen と `td` の群（P24）を基準にして確かめる。seed の数と流す順は、実装のあと Run の段取りとして決める。記憶の順位は変えない（eb5240 が扱う。§3 の非ゴール） | Montezuma では Munchausen が有効の Run が大きく劣ったので（P25）、Munchausen の有無を群に混ぜると、その差が結果に混ざる。「下限と margin 損失」は、段 90（下限だけ）から 1 つだけ変えた群である。LunarLander は下限が効く行が 4〜6 割で、Montezuma と状況が違うので（P24）、LunarLander の結果から Montezuma の効き目を見込まない。ゴールは Greedy が記憶の道を選ぶことなので、狙いは Greedy で見る。Greedy の点は止まる位置の当たり外れを強く含むので、点ではなく打ち切りの割合で見て、全体の良し悪しは ε 0.01 の評価で見る（開発者の方針、§14）。Montezuma は Run ごとのぶれが大きいので、数は段取りで決める（RFD0201 の D17 と同じ線） |
| D13 | 実装を段階に分けない | 開発者は分け目を求めていない |
| D14 | 置き場は、今ある DQN の設定・Learner・数式の機能グループと、設定ファイル、設計文書 216 とする。新しい機能グループは立てない | 足すのは記憶の行の目標の書き換えと損失の項で、RFD0201 の部品の中に収まる |
| D15 | 旧い設定キーを書くファイルのうち、現用のもの（設定、番号付きの bat、設計文書、コードとテスト、道具が読む検証資材）は新しいキーへ移す。過去の記録（実験記録とその設定の写し、課題記録、RFD0201 とその実装計画）は書き換えない。線引きは §12 | クリーンブレーク方針による。新しい実行体は、旧いキーを読まれない設定キーとして WARN の一覧に 1 回出すだけで、上位エピソード記憶なしのまま走る（§2.6）。移し漏れは結果を黙って変えるので、bat の該当の行も書き換える（開発者の確認、2026-12-02）。移し漏れは受入 12 の検索で見つける。旧いキーを見張るコードは足さない |
| D16 | 用語集に「margin 損失」と「SAIL項」を足す。ADR を 1 本起こす（D2） | どちらも、今の用語集の語では言い換えられない。「margin 損失」は、RFD0201 と DQfD が同じ語を使う。起票のときの「幅つき損」は、この語に改める。用語集の「history margin」（Replay の履歴の余白）とは別のもので、設定のスコープ `learner.top_episode.margin` は margin 損失を指す。「SAIL項」は、用語集の「Munchausen項」にそろえた。設定の組み替えは、戻すのに移行が要り、背景を知らないと「1 つの mode で足りたのでは」と見え、選ばなかった形がある |

### 6.2 SAIL項

上位エピソード記憶から来た行 i（取った行動 a、割引収益 G）について、Q⁻ を D5 の Q、V⁻(s) = max_b Q⁻(s, b) とすると、足す値は次のとおりである。Replay 本体から来た行の足す値は 0 である（D9）。

```text
b_i = α · clip( max(G, Q⁻(s, a)) − V⁻(s), clip_min, clip_max )
y_i = （td.mode = plain のときの目標）＋ b_i
```

「`td.mode = plain` のときの目標」は、Munchausen が有効ならその項を含む（D6）。b_i は、Munchausen の項と同じ口で、n-step の収益に 1 回だけ足す。分位点の Learner では、b_i を目標の分位点の全部に同じだけ足す（D5）。スキップが有効の構成では、スキップの窓の行の b_i は 0 とする（D5）。

既定（`clip_min = 0`）では、Q⁻(s, a) ≤ V⁻(s) なので、b_i は α · clip(G − V⁻(s), 0, clip_max) と同じ値になり、Q⁻(s, a) に依らない（D4）。場面は、次の 2 行である。行は条件を重ねず、どの行も 1 行だけに当たる。

| 場面 | b_i |
|---|---|
| G > V⁻(s) | α · min(G − V⁻(s), clip_max) で、正。記憶の行動の目標を上げる |
| G ≤ V⁻(s) | 0（差は 0 以下で、`clip_min` の 0 に切られる） |

`clip_min` を負にしたときは、G ≤ V⁻(s) の行が次の 2 行に分かれる。m = max(G, Q⁻(s, a)) と書く。G ≤ V⁻(s) なら m ≤ V⁻(s) である。

| 場面 | b_i |
|---|---|
| G ≤ V⁻(s) で、m = V⁻(s)（a が Q⁻ の最大であるか、G が V⁻(s) と等しい） | 0 |
| G ≤ V⁻(s) で、m < V⁻(s)（a が Q⁻ の最大でなく、G も V⁻(s) より小さい） | α · max(m − V⁻(s), clip_min) で、負。記憶の行動の目標を下げる |

例: §2.2 の部屋 23 の場面のように 18 行動の Q⁻ がほぼ同点で、最大が 1.852、記憶の行動が 1.850 のとき、記憶の行の G が 2.00 なら b_i は 0.9 × 0.148 = 0.133 で、記憶の行動の目標だけが 0.133 上がる。G が 1.80 なら b_i は 0 である。Munchausen が有効の構成では、同じ場面でも V⁻ が割引収益より高く出る向きにずれるので（P27）、この例の数は当てはまらず、G が V⁻ を上回る行は少なくなる見込みである（U19）。

### 6.3 margin 損失

上位エピソード記憶から来た行 i（取った行動 a）について、Q̄ を D7 の Q、幅を w（`margin.width`）とすると、行ごとの損失は次の値で、重みを含まない。行の損失には、重み（`margin.loss_weight`）を掛けて足す（§6.4）。価値を分解した構成では、Q̄ は外的の Q と β × 内的の Q を合わせた値で、勾配は外的の Head にだけ流れる（D7）。

```text
L_mg,i = max_b [ Q̄(s, b) + w · 1(b ≠ a) ] − Q̄(s, a)
```

記憶の行動の Q と、ほかの行動の Q の最大との差を g = Q̄(s, a) − max_{b≠a} Q̄(s, b) と書く。行は条件を重ねず、どの行も 1 行だけに当たる。

| 場面 | L_mg,i |
|---|---|
| g ≥ w | 0。勾配も 0 |
| g < w（g が負のときを含む） | w − g で、正。記憶の行動の Q を上げ、最大のほかの行動の Q を下げる向きに勾配が出る |
| 行動が 1 つだけの Env | 0 |

例: §6.2 と同じ場面（最大 1.852、記憶の行動 1.850、w = 0.1）では、g = −0.002 で、損失は 0.102 である。記憶の行動の Q がほかの最大より 0.1 以上高くなるまで、損失が掛かる。記憶の割引収益の大きさには依らない。価値を分解した構成（β 0.5）で、外的の Q が同じ値（最大 1.852、記憶の行動 1.850）、内的の Q がほかの最大の行動で 0.30、記憶の行動で 0.10 なら、合わせた値は 2.002 と 1.900 で、g = −0.102、損失は 0.202 である。外的の Q だけで比べる形では 0.102 になり、外的の差が 0.1 に届いても、合わせた値では記憶の行動が最大にならない。

### 6.4 行ごとの重み

行の損失は「通常の損失の重み × 外的の TD の損失 ＋ 内的の損失の重み × 内的の TD の損失 ＋ 下限の重み × 下限の損失 ＋ margin 損失の重み × margin 損失」で、内的報酬の無い構成では内的の項が無い。「通常の損失の重み」は設定キーではなく、記憶の行では `td.mode = none` なら 0、それ以外は 1、Replay 本体から来た行では 1 である。

| | Replay 本体から来た行 | 上位エピソード記憶から来た行 |
|---|---|---|
| 通常の損失（外的の Head、または唯一の Q） | 掛ける（今のまま） | `td.mode = none` なら掛けない。`plain` なら今の目標で掛ける。`sail` なら §6.2 の目標で掛ける |
| 下限の損失 | 掛けない | `lower_bound.enabled = true` なら掛ける（`lower_bound.loss_weight`） |
| margin 損失 | 掛けない | `margin.enabled = true` なら掛ける（`margin.loss_weight`） |
| 内的の Head の損失、skip の損失 | 今のまま | 掛けない（D9） |
| IS 重み、優先度の更新 | 今のまま | IS 重みは 1、優先度は Replay 本体に届かない（D9） |

今ある指標のうち、行ごとの値から作るものを Replay 本体から来た行だけで集計する扱い（RFD0201 の D11）は変えない。

### 6.5 設定キー

スコープは `learner.top_episode` である。関心ごとのモードの全体は、次のとおりである。4 つの関心は、下の「不正な値の扱い」の 6・7 を除いて、独立に組める。

| 関心 | 設定キー | 型と値域 | 既定 |
|---|---|---|---|
| 記憶を持つか | `enabled` | 真偽 | `false` |
| 記憶の器（今のまま） | `episodes`・`max_episode_length`・`truncation_mode`・`batch_size` | RFD0201 §6.5 のとおり | 今のまま |
| 通常の損失と目標 | `td.mode` | 文字列。`none`（掛けない）・`plain`（今の目標で掛ける）・`sail`（§6.2 の目標で掛ける） | `plain` |
| SAIL の値 | `td.sail.alpha` | 実数の ProfiledValue。0 以上の有限の値 | 0.9 |
| | `td.sail.clip_min` | 実数。0 以下の有限の値 | 0 |
| | `td.sail.clip_max` | 実数。0 より大きい有限の値 | 1 |
| 下限の損失 | `lower_bound.enabled` | 真偽 | `false` |
| | `lower_bound.loss_weight` | 実数の ProfiledValue。0 以上の有限の値 | 1 |
| margin 損失 | `margin.enabled` | 真偽 | `false` |
| | `margin.width` | 実数。0 より大きい有限の値 | 0.1 |
| | `margin.loss_weight` | 実数の ProfiledValue。0 以上の有限の値 | 1 |

`td.sail` の 3 つのキーは `td.mode = sail` のときだけ、`lower_bound.loss_weight` は `lower_bound.enabled = true` のときだけ、`margin.width` と `margin.loss_weight` は `margin.enabled = true` のときだけ使う。

今の `mode` の値は、次の組に移る。

| 今の `mode` | 移したあと |
|---|---|
| `none` | `enabled = false` |
| `lower_bound` | `enabled = true`、`td.mode = none`、`lower_bound.enabled = true` |
| `lower_bound_td` | `enabled = true`、`td.mode = plain`、`lower_bound.enabled = true` |
| `td` | `enabled = true`、`td.mode = plain` |

今の `lower_bound.loss_weight` と `lower_bound_td.loss_weight` は、`lower_bound.loss_weight` の 1 つになる（D3）。

設定例（コロン記法）:

```text
run.@top_sail : DefaultDQNAgent.learner.top_episode.enabled = true
run.@top_sail : DefaultDQNAgent.learner.top_episode.td.mode = sail

run.@top_margin : DefaultDQNAgent.learner.top_episode.enabled = true
run.@top_margin : DefaultDQNAgent.learner.top_episode.margin.enabled = true
```

不正な値の扱い（AGENTS.md の Fail-Fast 原則の、設定の誤りの区分）。行は上から順に当て、最初に当たった行で止める。どの行にも当たらなければ、構築を続ける。1〜3 は `enabled` の値によらず当てる。4〜9 は、`enabled = true` のときだけ当てる。「実行時に読む欄」は RFD0201 §6.5 と同じ意味である。

| 順 | 場面 | 挙動 |
|---|---|---|
| 1 | 真偽のキー（`enabled`・`lower_bound.enabled`・`margin.enabled`）が空か真偽で読めない。数値のキーが空、数として読めない、整数のキーに小数。ProfiledValue の型の名前が不正、または型が必要とする期間の定義が無い | 今ある設定の読み取りと ProfiledValue の検証が、構築時に止める（RFD0201 §6.5 の 1 と同じ仕組み） |
| 2 | `td.mode` か `truncation_mode` が、表の値のどれでもない（空を含む） | 構築時に止め、設定キーの全名と受け付ける値を示す |
| 3 | `episodes` か `max_episode_length` が 1 未満、`batch_size` の実行時に読む欄が 0 未満。`td.sail.alpha`・`lower_bound.loss_weight`・`margin.loss_weight` の実行時に読む欄が 0 未満か有限でない。`td.sail.clip_min` が 0 より大きいか有限でない。`td.sail.clip_max` が 0 以下か有限でない。`margin.width` が 0 以下か有限でない | 構築時に止め、設定キーの全名と値と値域を示す。使わないモードや無効の関心のキーにも当てる |
| 4 | 内的報酬があり、価値を分解していない（`intrinsic.value_mode = combined`） | 構築時に止め、`intrinsic.value_mode` の全名を示す（今の検査のまま） |
| 5 | 外的の報酬のスケールを動的に変える設定（`reward_scaler.use_dynamic_scaling` か `reward_scaler.use_auto_post_scale`）が有効 | 構築時に止め、有効だった設定キーの全名を示す（今の検査のまま） |
| 6 | `td.mode = none` で、`lower_bound.enabled` も `margin.enabled` も `false` | 構築時に止め、3 つの設定キーの全名を示す |
| 7 | 外的の γ（`learner.gamma`）の ProfiledValue の型が `constant` でなく、`lower_bound.enabled = true` か `td.mode = sail` | 構築時に止め、`learner.gamma` の全名を示す |
| 8 | `max_episode_length` が、RFD0201 §6.5 の 8 の下限より小さい | 構築時に止める（今の検査のまま） |
| 9 | `batch_size` の実行時に読む欄が `learner.replay_batch_size` 以上 | 構築時に止める（今の検査のまま） |

Munchausen が有効で `lower_bound.enabled = true` の組は、今は構築時に止まるが、止めず、知らせない（D10）。

`enabled = false` のときのスコープの中のキーと、使わないモードや無効の関心のキーは、書いてあっても知らせず、使わない（Fail-Fast 原則の表の「選んだモードのために、書いた値が結果を何も変えない設定キー」の行）。`td.sail.clip_min` を負にして Munchausen と組む構成は、Munchausen の減点と SAIL の負の値が重なるが、止めず、知らせない。値を選んだ利用側の責任とする。

### 6.6 メトリクス

`apps/runner/config/metrics_scalar.txt` の `metrics.scalar.@top_episode` に、次の 10 本を足す。既定の連鎖には入れない（D11）。群は今と同じ `38_agent_top_episode` である。

| tag | 中身 | 値を出す構成 |
|---|---|---|
| `38_agent_top_episode/05_sail_bonus` | 上位エピソード記憶から来た行の、足す値 b_i（§6.2）の平均 | `td.mode = sail` |
| `38_agent_top_episode/06_sail_bonus_ema` | 05 の EMA | 同上 |
| `38_agent_top_episode/07_sail_active` | 上位エピソード記憶から来た行のうち、G が V⁻(s) を上回った行の割合（§6.2）。P15 の物差し | 同上 |
| `38_agent_top_episode/08_sail_active_ema` | 07 の EMA | 同上 |
| `38_agent_top_episode/09_act_match` | 上位エピソード記憶から来た行のうち、記憶の行動が、今の網の行動を選ぶ Q（D7 の Q）の最大である行の割合（§6.3 の g が 0 より大きい行） | `enabled = true` |
| `38_agent_top_episode/10_act_match_ema` | 09 の EMA | 同上 |
| `38_agent_top_episode/21_mg_loss` | 上位エピソード記憶から来た行の、margin 損失（重みを掛ける前。§6.3）の平均 | `margin.enabled = true` |
| `38_agent_top_episode/22_mg_loss_ema` | 21 の EMA | 同上 |
| `38_agent_top_episode/23_mg_active` | 上位エピソード記憶から来た行のうち、margin 損失が 0 より大きい行の割合 | 同上 |
| `38_agent_top_episode/24_mg_active_ema` | 23 の EMA | 同上 |

`mg` は margin の略である（今の `lb` と同じ付け方）。今ある 01〜04 は、`lower_bound.enabled = true` の構成で値を出す。値を出さない構成と、上位エピソード記憶から来た行が束に無い更新では、値の出どころが NaN を返し、行を出さない（RFD0201 §6.6 と同じ扱い）。11〜16 は今のままで、`enabled = true` の構成で値を出す。10 本の設定の行は、01〜04 と同じく学習の更新（`@learn`）で取り、EMA は生の値の直後に組で置く。

## 7. 機構ごとのゴールへの寄与と、仮説・比べ方・終わり方

| 機構 | ゴールへの寄与 |
|---|---|
| SAIL項（D4・D5・D6） | 記憶の行動の目標を、G が Q の最大を上回る場面で上げる。目標の側から引き上げる形を、下限（損失の側から引き上げる形）と同じ実行体で比べられるようにする。P15（G が Q の最大を上回る割合）を測る |
| margin 損失（D7） | 記憶の行動の、行動を選ぶ Q を、G と Q の大小によらず、ほかの行動より上にする。Munchausen と組める |
| 下限と Munchausen の組を止める検査を消す（D10） | Munchausen を使う構成で、下限の損失を使えるようにする |
| 関心ごとの設定キー（D2・D3） | 下限・SAIL・margin 損失を、設定だけで組み替えて比べられるようにする |
| メトリクス 05〜10・21〜24（D11） | 仕組みが効いた量、P15、記憶の行動が Q の最大である割合を Run で見る |

- **仮説**: 群ごとに分ける。(1) margin 損失の群（下限と margin 損失、通常の損失と margin 損失、SAIL と margin 損失）は、下限だけの群より、Greedy が記憶の道を選ぶ割合が上がる。(2) SAIL だけの群は、下限だけの群より上がるとは見込まない（D4）。確かめるのは、G が Q の最大を上回る行がどれだけあるか（P15）と、下限と比べて悪くならないかである。(3) Munchausen が有効の構成では、下限と SAIL項は Munchausen が無効の構成より効きにくく（P27）、margin 損失は同じように効く。
- **比べ方**: Montezuma は、同じ seed・同じ構成・Munchausen 無効で、D12 の 5 群の Run を並べる。Munchausen と組めること（仮説 3）は、LunarLander の Munchausen が有効の構成で確かめる（数と順は D12）。
- **終わり方**: 仮説 1・2 は §9 の U16 の表で判定する。仮説 3 は §9 の U19 で読む。

## 8. 成功の測り方

- 狙いの確かめ: Greedy の評価の、打ち切りで終わったゲームの割合と、止まった部屋。下限だけの群と比べる。あわせて `09_act_match`（記憶の行動が Q の最大である割合）を、下限だけの群と並べる。打ち切りの割合は、同点を少し揺らすだけの変化でも下がりうるので、それだけでは記憶の道を選んだ証拠にしない。Greedy の点は止まる位置の当たり外れを強く含むので、判定に使わない。
- 悪くなっていないかの確かめ: 評価側の、ε 0.01 の評価のエピソード報酬が、対照の Run ごとのぶれ幅より下がっていないこと（開発者の方針。点は参考）。margin 損失の群では、Q の水準（`37_agent_qtd/11_q_max_mean`）が下限だけの群から離れて上がり続けていないこと（U18）。
- 仕組みの確かめ: SAIL の群では `05_sail_bonus` が正の値を持つこと。`07_sail_active` は、SAIL項が効いて Q が G に近づくほど下がるので、記憶が埋まったあとの早い時期の窓で読む。margin 損失の群では、`09_act_match` が下限だけの群より高いこと。`23_mg_active` は、差が幅に届かない場面が残るかぎり高いままになるので（D7）、診断として見て、合否にはしない。
- LunarLander では、RFD0201 の試しと同じ物差し（UQE full と Greedy の平均、評価の局の長さ）を、Munchausen の有無で並べる。

## 9. 未決表

グリルで決めなかったものである。番号は起票のときの続きで、U1〜U15 は §6.1 と §3 へ移した。

| 番号 | 論点 | 確かめ方と、結果ごとの分かれ方 |
|---|---|---|
| U16 | P15（止まった場面で、記憶の行の G が今の Q の最大を上回るか） | 先にそろえず、Montezuma の SAIL だけの群の Run で `07_sail_active` を測る（開発者の選択、2026-12-02）。`07_sail_active` は、記憶が埋まったあとの最初の 4M の窓の平均で読む（効くほど下がるため。§8）。Greedy の打ち切りの割合は、下限だけの群と比べ、対照の Run ごとのぶれ幅を超えたときだけ「下がった」「上がった」と読む。行は上から順に当て、最初に当たった行で扱う。(1) 打ち切りの割合が上がった: SAIL だけの群は悪くなったと見て、既定の組から外す。(2) 打ち切りの割合が下がった: `07_sail_active` の値によらず、SAIL の形を残す。(3) 打ち切りの割合が変わらず、`07_sail_active` が 10% 未満: SAIL の形は差を作れていないと見て、margin 損失の群の結果で判定する。(4) 打ち切りの割合が変わらず、`07_sail_active` が 10% 以上: 足す値はあるのに Greedy に乗っていない。margin 損失の群でも `09_act_match` が上がったのに打ち切りの割合が変わらないなら、記憶の道の外の同点が主と見て、案 B（§3）を検討する。margin 損失の群で打ち切りの割合が下がったなら、SAIL項の引き上げが弱いため（D4）と見て、案 B は検討しない。10% は目安で、段 90 の下限が効いた行の割合（4M 窓で 5.9〜9.0%）から置いた。下限の割合は今の網の Q̄(s, a) との比べ、`07_sail_active` は target の網の Q の最大との比べなので、同じ量ではない。`07_sail_active` は束の記憶の行の全体の割合で、止まった場面に限った値ではないので、P15 そのものは欠けたまま残る |
| U17 | 報酬のスケールが違う構成での margin 損失の幅 | 既定の 0.1 は、報酬を ±1 に切る構成向けである（D7）。報酬を 1/1000 にする構成など、Q の大きさが違う構成では、その構成の Run の Q の大きさ（`37_agent_qtd/11_q_max_mean`）を見て、Run の段取りで幅を置く |
| U18 | margin 損失と通常の損失の引っ張り合い | margin 損失は記憶の行動をほかより幅以上、上にし、Replay 本体の行の通常の損失は、待つ行動の Q を 1 step 分（P26 の約 0.005）だけ下に保とうとする。既定の幅 0.1 では、止まった場面で引っ張り合いが起きるのが既定の姿である（D7）。Run の段取りで、幅 0.1 と 0.01 を並べる。`37_agent_qtd/11_q_max_mean` が下限だけの群から離れて上がり続けるなら、幅か重みを下げる。`09_act_match` が下限だけの群より上がらないなら、幅か重みを上げる |
| U19 | Munchausen が有効の構成で、Q が割引収益よりどれだけ高く出るか（P27） | LunarLander の Munchausen が有効の群で、`03_lb_active` と `07_sail_active` を、Munchausen が無効の同じ構成の値と並べる。どちらか一方でも半分を下回るなら、ずれが効いていると見て、§3 の「ずらす形」の作る条件に照らす。下回らないなら、今の形のままとする。下限と Munchausen の組で、学習側の指標（`38_agent_loss/01_loss`、`37_agent_qtd/21_grad_norm`）が Munchausen と `td` の群（P24）から離れて大きいなら、引っ張り合い（D10）の可能性を調べる |

## 10. 実装契約

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場 |
|---|---|---|---|
| `LearnerConfig` | 変更 | `top_episode` の関心ごとの設定（§6.5）を持ち、§6.5 の 2・3・6〜9 の検査を行う。`top_episode.mode` と `lower_bound_td` を持たず、下限と Munchausen の組を止める検査を持たない | DQN の設定（`dqn_config`） |
| `DefaultDQNAgentConfig` | 変更 | §6.5 の設定キーを読み、§6.5 の 4・5 の検査を `enabled` で行う | DQN の Agent（`default_dqn_agent`） |
| `RainbowAgentConfig` | 変更 | §6.5 の設定キーを読む | DQN の Agent（`rainbow_agent`） |
| `Learner` | 変更 | 上位エピソード記憶から来た行に、§6.4 の表のとおり損失を掛ける。`td.mode = sail` では §6.2 の足す値を目標に足す。§6.6 の値を結果に載せる | DQN の Learner（`dqn_learner`） |

SAIL項と margin 損失の計算は、今ある下限の計算（`ComputeTopEpisodeLowerBound`）と同じく、DQN の数式の機能グループ（`dqn_math`）の関数に置く。

性能の見積もり（測っていない。性能の受入は持たない）: `td.mode = sail` の構成のうち、今の状態の target の Q を計算していない構成（Munchausen が無効の構成と、Munchausen が有効で `log_policy_mode` が `online`・`online_reuse` の構成。§2.6）でだけ、更新ごとに、上位エピソード記憶から来た行（既定 32 行。束 256 行の 12.5%）について target の網を今の状態で回す分が増える（P23）。Munchausen が有効で `log_policy_mode = target` の構成は、計算済みの値を使える。margin 損失と `09_act_match` は、計算済みの今の網の全行動の Q を使う。`td.mode` が `sail` でない構成では、網を回す回数も行の数も変わらない。

実装で守ること（D5）: SAIL項のために target の網を回すときは、分位点の抽選を今ある引きのあとに置き、可塑性の指標の取り込みに行を混ぜない。margin 損失と下限の損失は、外的の損失と内的の損失を分けて最適化する構成（`intrinsic.feature_gradient = split`）でも、外的の損失の側に足す（今の下限の損失と同じ位置）。

## 11. 受入

テストは `dqn_learner_test.cpp` に足し、タグは今の上位エピソード記憶のテストと同じ `[dqn][top_episode]`（設定の検査は `[dqn][top_episode][config]`）とする。「固定の値のテスト」は、Q と割引収益を決めた値にして、目標か損失を手で計算した値と比べるテストである。

1. `enabled = true`・`td.mode = sail` の DefaultDQN の Learner が、Munchausen 無効と有効のどちらでも構築できる。`enabled = true`・`margin.enabled = true` の Learner が、Munchausen 有効と、外的の γ の型が `constant` でない構成のどちらでも構築できる。
2. `enabled = true`・`lower_bound.enabled = true` の Learner が、Munchausen 有効で構築できる（`td.mode` は `none` と `plain` の両方。例外が出ない）。知らせないこと（D10）は、WARN を足さないことで満たし、受入では確かめない。今ある「下限と Munchausen の組が構築時に止まる」ことを確かめるテストは、構築できることを確かめるテストに改める。
3. Munchausen 無効・`td.mode = sail` で、記憶の行の目標が「`td.mode = plain` のときの目標 ＋ §6.2 の b_i」に一致する。既定の `clip_min = 0` で、G が V⁻ を上回る場面、G − V⁻ が `clip_max` を超える場面（b_i が α × `clip_max` になる）、G が V⁻ と等しい場面、G が V⁻ を下回る場面を、固定の値のテストで確かめる。`clip_min = -1` で、§6.2 の 2 つ目の表の 2 行と、差が `clip_min` を下回る場面（b_i が α × `clip_min` になる）を確かめる。Replay 本体から来た行の目標は、`td.mode = plain` のときと一致する。
4. Munchausen 有効・`td.mode = sail` で、記憶の行の目標が「`td.mode = plain` のときの目標（Munchausen の項を含む）＋ §6.2 の b_i」に一致する。Replay 本体から来た行は `td.mode = plain` のときと一致する（固定の値のテスト）。
5. 分位点の Learner で、b_i が目標の分位点の全部に同じだけ足される（固定の値のテスト）。IQN の Learner で、同じ seed・同じ束に対して、Replay 本体から来た行の目標が `td.mode = sail` と `td.mode = plain` で一致する（SAIL項の計算が乱数の引きの順を変えないことの確かめ）。
6. TBO が有効・`td.mode = sail` で、記憶の行の目標が、実空間の「`td.mode = plain` のときの目標 ＋ b_i」に変換を 1 回掛けた値に一致する（固定の値のテスト）。
7. 価値を分解した構成・`td.mode = sail` で、b_i が target の網の外的の Head の Q から作られ、内的の目標は `td.mode = plain` のときと一致する（固定の値のテスト）。
8. `margin.enabled = true` で、記憶の行の margin 損失が §6.3 の表の 2 行（g ≥ w で 0、g < w で w − g。g が負の場面を含む）に一致し、Replay 本体から来た行には掛からない。分位点の Learner では、分位点の平均から計算した値に一致する（固定の値のテスト）。価値を分解した構成では、外的の Q と β × 内的の Q を合わせた値から計算した値（§6.3 の 2 つ目の例の 0.202）に一致し、margin 損失から内的の Head の重みへの勾配が 0 で、外的の Head の重みへの勾配が 0 でない。
9. `td.mode = none`・`lower_bound.enabled = true` の損失が、今の `mode = lower_bound` の損失と一致し、`td.mode = plain`・`lower_bound.enabled = true` が今の `lower_bound_td` と、`td.mode = plain` だけが今の `td` と一致する。確かめ方は、今ある `[dqn][top_episode]` のテストのうち、損失・勾配・指標の値を断定する 4 本（`A completed positive episode contributes lower bound loss through DQN replay`、`DQN reports only primary replay rows while optimizing the mixed batch`、`Top episode Huber differentiates transformed action values on the active side`、`Top episode rows leave intrinsic head gradients zero`）で、設定の選び方だけを §6.5 の対応の表のとおり新しいキーへ書き換え、期待値を変えずに通ることである。変えてよいのは、(a) 設定を組む行（設定キーを書く行、設定の値を直接書き換える行、モードの定数を並べて群を作る行）と、(b) 群を見分ける条件の式（今の `mode == …` の形。期待値を作る式や断定の行の中にあるものを含む）だけである。期待値の数（損失・指標・勾配の数の定数と、それを組み合わせる演算）と、断定の種類（値の一致、NaN であること）は変えない。この 4 本で、それ以外が変わっていないことは、`dqn_learner_test.cpp` の `git diff` で確かめる。変更のある行は (a) か (b) の書き換えだけで、数の定数を足した・消した・変えた行が無いことを見る。設定の検査のテスト（タグ `[dqn][top_episode][config]` の 2 本）は、この範囲に入れない。旧いキーと旧い設定の値そのものを断定しているので、受入 2・10 と D2 に合わせて書き直す。`mode` の不正な値の組は `td.mode` の不正な値の組に、`lower_bound_td.loss_weight` の組は `lower_bound.loss_weight` の組に替え、Munchausen が有効で止まる組は外し、既定で上位エピソード記憶を持たないことの断定は `enabled` で書く。
10. §6.5 の「不正な値の扱い」の 2・3・6・7 が、それぞれ構築時に止まり、メッセージに完全キーが出る（行ごとのテスト）。3 は、`td.sail.alpha` に −0.1 と非有限、`td.sail.clip_min` に 0.1 と非有限、`td.sail.clip_max` に 0 と −1 と非有限、`margin.width` に 0 と −1 と非有限、`margin.loss_weight` に −0.1 と非有限を渡して確かめる。`enabled = false` でも 3 が当たることと、`enabled = false` では 6・7 が当たらないことを確かめる。
11. `metrics.scalar.@top_episode` を連鎖に入れた LunarLander の tmp の Run（30 万 exp step、seed 1 本）を 3 本流す。実効設定は、Run の `config/config_data.txt` の `DefaultDQNAgent.learner.top_episode.*`、`DefaultDQNAgent.learner.munchausen.enabled`、`DefaultDQNAgent.skip.enabled` で確かめる。3 本とも `learner.top_episode.enabled = true`・`learner.munchausen.enabled = false`・`skip.enabled = true`（既定の Run プロファイル `run.@skip > run.@sil` のとおり）である。(a) `td.mode = sail`、ほかの 2 つの関心は `false`: `metrics.jsonl` に 05〜10 の tag の行が 1 行以上あり、01〜04 と 21〜24 の tag の行が無い。(b) `td.mode = plain`・`margin.enabled = true`: 09・10 と 21〜24 の行が 1 行以上あり、01〜08 の行が無い。(c) `td.mode = none`・`lower_bound.enabled = true`: 01〜04 と 09・10 の行が 1 行以上あり、05〜08 と 21〜24 の行が無い。3 本とも、Run フォルダのログ（`<Run 名>.log`）に、固定文字列 `[W]` と `top_episode` の両方を含む行が 0 行で、30 万 exp step まで止まらずに走る。この RFD に関わらない WARN は数えない。
12. 旧い設定キーが現用の範囲に残っていない。追跡しているファイルの全体を、固定文字列 `top_episode.mode` と `lower_bound_td` のそれぞれで検索し（`git grep -l -F`）、当たるファイルが §12 の「残すもの」の行のファイルだけである。この変更で足すファイル（ADR 0102 と、この RFD の実装計画）が追跡されていても、合否は変わらない（どちらも「残すもの」の行にある）。
13. `src/core/base/testdata/rfd0194/audit_config_messages.py` を、置き場の README の手順で `expected.jsonl` に当てた終了コードが 0 である。`expected.jsonl` は、道具で作り直さず、名前が `top_episode.` で始まる行を、実装後のコードの呼び出しに合わせて手で足し引きする。差分は、名前が `top_episode.` で始まる行の追加と削除だけである（`git diff` で確かめる）。置き場の README の方針（期待を変更するときは、RFD0194 §8.7 の規則と根拠を実装記録に残す）に従い、変えた行と、当たる規則を、この RFD の実装計画に書く。
14. 設計文書を、ファイルごとに次のとおり直してある。(a) 216 の日英両版: §6.2〜§6.6 の 5 つ（関心ごとの設定キーと既定、SAIL項の式、margin 損失の式、構築時に止める組、メトリクスの 10 本）がすべて書かれている。(b) 200 の日英両版: 今 `learner.top_episode.mode` を説明している段落が、`enabled`・`td.mode`・`lower_bound.enabled`・`margin.enabled` の 4 つのキーを名指し、詳しい中身は 216 を指している。(c) 設計文書の一覧（`docs/design/README` の日英）: 216 の行の説明に SAIL項と margin 損失が加わり、名指す設定キーが `learner.top_episode.enabled` になっている。6 ファイルのどれにも旧いキーが無いことは、受入 12 で確かめる。
15. `CONTEXT.md` に「margin 損失」と「SAIL項」の項目があり、ADR 0102 がある。
16. スキップが有効・`td.mode = sail` の Learner で、通常の n-step の行のうち記憶の行の目標が「`td.mode = plain` のときの目標 ＋ b_i」に一致し、Replay 本体から来た行の目標と、スキップの窓の行の目標が、`td.mode = plain` のときと一致する（固定の値のテスト）。

## 12. 移行対象

旧い設定キーを書くファイルの線引きは、次のとおりである。受入 12 の 2 つの固定文字列で、追跡しているファイルの全体を検索した結果（2026-12-02、59 ファイル）と、この変更で足す 1 ファイル（ADR 0102。まだ追跡していない）の 60 ファイルを、全部どれかの行に割り振った。新しい設定キーの名前（§6.5）は、どちらの文字列にも当たらない。

| 行 | ファイル | 件数 | 扱い |
|---|---|---|---|
| 直すもの | `apps/runner/config/agent.txt`・`LunarLander.txt` | 2 | 新しいキーへ移す |
| 直すもの | `apps/11_batch_run.bat`・`apps/12_batch_run.bat` | 2 | 該当の 7 行を新しいキーへ書き換える（D15） |
| 直すもの | `src/algo/dqn/src/` の `default_dqn_agent.hpp`・`rainbow_agent.hpp`・`dqn_config.hpp`・`dqn_config.cpp`・`dqn_learner.cpp`・`dqn_learner_test.cpp` | 6 | 新しい設定と検査、損失の合成、テストへ移す |
| 直すもの | `docs/design/` の 216・200・README の日英 | 6 | 受入 14 |
| 直すもの | `src/core/base/testdata/rfd0194/expected.jsonl` | 1 | 今の検査（`audit_config_messages.py`）が読む期待の一覧。受入 13 |
| 直すもの | `src/core/base/testdata/rfd0201/acceptance.py` | 1 | RFD0201 の受入を流し直す道具で、Runner に旧いキーを渡す。93 行と 99 行を新しいキーへ書き換える |
| 残すもの | `docs/experiments/` の実験記録 2 本と、設定の写し 25 本 | 27 | 過去の記録。書き換えない |
| 残すもの | `docs/management/issues/` の課題記録 3 本と `INDEX.md` | 4 | 課題記録は当時の記録。`INDEX.md` は道具が課題の題から作る |
| 残すもの | `docs/memo/` の RFD0201 とその実装計画 | 2 | 過去の RFD。書き換えない |
| 残すもの | この RFD | 1 | 旧いキーを、移す元として書く |
| 残すもの | `docs/adr/0102-top-episode-row-losses-are-configured-per-concern.md` | 1 | 旧いキーを、やめた形として書く |
| 残すもの | `docs/wiki/` の 7 ページ | 7 | 出典の写し。設計文書を直したあとの取り込みで追随する。実験記録と RFD0201 のサマリは、過去の記録の要約なので、そのまま残る |

合計は、直すもの 18、残すもの 42 で、60 ファイルである。これから書くこの RFD の実装計画（`docs/memo/0216_top_episode_sail_form_20impl.md`）は、旧いキーを移す元として書けば当たるので、「残すもの」に入れる（今は無いので、件数に数えていない）。

そのほかに直すものは、次のとおりである。

| 対象 | 直すこと |
|---|---|
| `src/algo/dqn/src/dqn_math.hpp`・`dqn_math.cpp` | SAIL項と margin 損失の関数 |
| `apps/runner/config/metrics_scalar.txt` | `metrics.scalar.@top_episode` に 05〜10 と 21〜24 を足す |
| `CONTEXT.md`、`docs/adr/0102-…` | 受入 15（この RFD の起草で書いた） |

`apps/runner/config/LunarLander.txt` の `run.@sil` は、今の `mode = lower_bound` を、§6.5 の対応の表のとおり 3 行に書き換える。`agent.txt` は、`DefaultDQNAgent.@baseline` と `RainbowAgent.@baseline` の `learner.top_episode` の既定を、§6.5 の表のキーと既定に置き換える。

移行を入れる前に、11・12 の bat が走っていないかを確かめる。走っている bat は、起動のときに写した古い実行体で、Run ごとに設定ファイルを読む。古い実行体が、移したあとの設定ファイルを読むと、`top_episode.mode` が見つからず、上位エピソード記憶なしで走る。走っていれば、実行体と設定の世代をそろえて起動し直す。

追跡しているファイルやフォルダを移す・改名する・消すことは、この RFD に無い。

## 13. 実装の順序（ほかの RFD との関係）

- [RFD0168](0168_nstep_target_correction_10rfd.md)（暫定、未実装）は、n-step の窓の途中の Munchausen の項を直し、同じ目標の計算（§2.3 の 3 つの関数）を触る。どちらが先でもよい。SAIL項は、窓の先頭の状態の Q から作って 1 回だけ足すので（D5）、RFD0168 が窓の途中の項を足しても、足す値の式は変わらない。あとから入る側が、目標の計算の差分を相手に合わせる。
- [eb5240](../management/issues/issue-20261130-eb5240.md)（記憶の採用と入れ替え）は、触る部品が違い、どちらが先でもよい（D12）。

## 14. グリルの材料

決定ではない。グリルの前後の材料として置く。

### 起票のとき（2026-12-02）

- 開発者の発言: Greedy の結果は学習の結果が遅れて出るので、Greedy に同点崩しを入れる案は取らない。今の探索は行き詰まっていたので、Trace の結果をもとに仕切り直すのはあり（命を失うことを学習で終端にする設定 `E1.episodic_life = true` を含む）。SIL を差を作る形にする案・エピソード内の新しさ・履歴を持つ網は、どれも RFD が要る。LSTM は通るべき道。
- 開発者の発言: 差を作る形は SAIL の形で進め、fea3ad に足す。暫定 RFD の起票まで行う。
- AI の案: 対策の順は、差を作る形 → 履歴を持つ網 → エピソード内の新しさ。エピソード内の新しさの内的報酬は、そのゲームの履歴で変わるので、履歴を持つ網があると素直。差を作る形の比べる案として DQfD の margin 損失（§5 の案 C）。
- AI の見立て（未検証）: 止まる場面では、待つ行動の Q が次の状態の値に支えられて 1 step 分しか下がらず、わずかな偏りで決まる。往復は Greedy だけが入るので、学習で直らない。

### グリル（2026-12-02）

- ゴールと非ゴール、共通の前提 P1〜P21 を示し、開発者は「これでよい」と答えた。
- P15（欠けた前提）の扱い: 開発者は「結果ごとの分かれ方で決める」を選んだ（推奨どおり）。
- どの形を作るか（D1）: 開発者は「案 A と案 C の両方」を選んだ（推奨どおり）。暫定の既定は案 A だけだった。
- 設定の形（D2）: 開発者は「関心ごとに分ける」を選んだ（推奨どおり）。暫定の既定は、`mode` に値 `sail` を足す形だった。
- 開発者の指示: 残りは、グループ単位でまとめて推奨案を示し、相違点があれば指摘する形にする。質問は、特に判断が要る点に絞る。
- これを受けて、AI は残り（D3〜D5、D7、D8、D11、D12、D15、D16 と U16 の境目）を 7 つのグループの推奨案で示し、Munchausen が有効のときの形（D6）だけを問いにした。開発者は「同じ式で足す」を選び（推奨どおり）、グループの推奨案への指摘は無かった。
- 暫定の既定から変えた点: Munchausen が有効のときに Q を置き換える形（旧 U3）をやめた（D6）。足す値の下の端を −1 から 0 にした（D4）。TBO で止める（旧 U6）をやめた（D5）。margin 損失を作らない（旧 U9）をやめた（D1）。

### 別モデルの検討（2026-12-02）

起草のあと、別モデル（Opus）に草案の検討を頼んだ。会話は渡していない。

- 別モデルの指摘: 既定の SAIL項は素直な移植版と同じ式で、下限より引き上げが弱い。Munchausen が有効だと Q が割引収益より高く出るので、RFD0201 が下限を止めた理由は SAIL項にも当たる。margin 損失の幅 0.1 は、通常の損失と両立できる差の約 20 倍である。margin 損失を外的の Q だけで比べると、Greedy の物差しと違う。比べる群に Munchausen の有無が書かれていない。U16 の表が網羅していない。スキップが有効の構成への言及が無い。旧い設定キーは構築時に止まらない。
- 問い 1（下限も Munchausen と組めるようにするか）: 開発者は「組めるようにする」を選んだ（AI の推奨どおり。D10）。起草のときは、聞かずに決める事項として「止めたまま」を示し、指摘は無かった。
- 問い 2（margin 損失で比べる Q）: 開発者は「行動を選ぶ値で比べ、勾配は外的の Head にだけ流す」を選んだ（AI の推奨どおり。D7）。起草のときは、外的の Q だけで比べる形だった。
- 聞かずに直すものとして AI が示し、指摘が無かったもの: SAIL項の位置づけと群ごとの仮説（D4・§7）、記憶の行動が Q の最大である割合のメトリクス（D11）、比べる群（D12）、U16 の表、margin 損失の確かめ（§8・U18）、スキップが有効の構成（D5・受入 16）、乱数の引きの順（D5・受入 5）、性能の見積もり（§10）、bat が走っているときの扱い（§12）、前提 P24〜P28、ADR と用語集の直し。
- AI の訂正: グリルで「新しい実行体では、旧い設定キーで構築時に止まる」と示したのは誤りだった（D15）。

## 15. 参照

- [RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)
- [SIL を価値ベースへ広げた手法のサーベイ](../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)
- [作業ノート: 自己模倣の記憶の持ち方の事例](../../reports/notes/self_imitation_memory.md)（項目 12・13）
- [Bellemare ら 2016 の解説](../../reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03.md)
- [Munchausen RL](../wiki/concepts/methods/munchausen.md)
- [Montezuma の実験記録](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)
- [設計文書 216](../design/216_top_episode_memory.jp.md)
- [ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md)
