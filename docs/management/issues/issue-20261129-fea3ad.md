---
id: issue-20261129-fea3ad
title: 上位エピソード記憶の下限の損失（lower_bound・lower_bound_td）が Munchausen と組めず構築時に止まるので、組める形（SAIL の形など）を足す
status: 解決
raised: 2026-11-29
phase: その他
scope: DQN 系の Learner（上位エピソード記憶の下限の損失、Munchausen の目標、設定の検査 LearnerConfig::ValidateTopEpisodeLearning）
kind: コード
area:
  - 324_dqn
type: 機能追加
domain: アルゴリズム
ai_judge: 残件無し
ai_judged: 2026-12-02
docs:
  - docs/memo/0201_top_episode_memory_sil_lower_bound_10rfd.md
  - docs/design/216_top_episode_memory.jp.md
rfd: "[[0216_top_episode_sail_form_10rfd]]"
priority: 中
depends: []
parent:
value: 5
urgency: 3
risk: 1
size: 8
wsjf: 1.1
resolved: 2026-12-02
resolution: 対応済み
memo:
tags: []
---

## 背景

上位エピソード記憶と下限の損失（[RFD0201](../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)）は 2026-11-29 に実装を終え、LunarLander で試しの Run を流し始めた。そのとき、下限を使うモードは Munchausen と組めないことが分かった。開発者は「BTR を入れたときに単独で一番効いた Munchausen が使えない組み合わせは、影響が大きいのでは」と問い、Munchausen と組める下限を課題として起票するよう指示した。RFD は起こしていない。

- 2026-12-02 Montezuma の Trace の分析: 段 90（SIL の下限）と段 48（SIL なし）の 30M の重みを Evaluation Trace で見て、下限では記憶の行動をほかの行動より上にできない場面が分かった（下の事象）。対策の候補のうち「SIL を、行動の差を作る形にする」を、開発者が SAIL の形で進めると決め、新しく起票せずこの課題に足すよう指示した。この課題は、Munchausen と組める形に加えて、記憶の行動を選ばせる形（行動の差を作る形）も扱う。RFD は起こしていない。

## 事象

- 掛ける損失のモードが `td` 以外（`lower_bound`・`lower_bound_td`）で `learner.munchausen.enabled = true` だと、構築時に止まる。`td` は Munchausen と組める（[dqn_config.cpp](../../../src/algo/dqn/src/dqn_config.cpp) の 48〜49 行）。
- RFD0201 の D13 は、止める理由を「Munchausen の Q は方策の項を含み、実際の収益が下限になる理屈がそのままでは当たらない」の 1 文だけで書く。組める形は RFD で検討していない（[RFD0201](../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D13）。
- anet の Munchausen は、取った行動の目標に α·clip(τ log π(a|s), clip_value_min, 0) を足す（[dqn_math.cpp](../../../src/algo/dqn/src/dqn_math.cpp) の 108・130 行）。既定は α 0.9、τ 0.03、clip_value_min −1 で（[agent.txt](../../../apps/runner/config/agent.txt) の 303〜305 行）、足す値は 1 step あたり −0.9〜0 である。Kung-Fu Master の実時間優先の Run では、この項が −0.05〜−0.18 だった（[Kung-Fu Master](../../wiki/concepts/subjects/kung_fu_master.md) の 53 行）。
- Munchausen は、RND を使わない Breakout と DropMerge で、それぞれの系列の単独の変更のうち最大の上乗せだった。Breakout の 25〜50M の壁を抜ける割合は 11.35%・11.52% で、基準は 6.00 ± 0.30%（N=4）だった（[Munchausen RL](../../wiki/concepts/methods/munchausen.md) の 13・31 行）。LunarLander の既定の Run プロファイルは `run.$ = run.@munch > run.@skip` である（コミット済みの [LunarLander.txt](../../../apps/runner/config/LunarLander.txt) の 28 行）。
- Montezuma's Revenge の n-step 10 の群の 26 本は、どれも Munchausen が無効である（RFD0201 の §2.3）。RND（β 0.01）の構成では、20.2〜29.2M の Greedy 160 ゲームで 2500 点に届いたのは、Munchausen 有効で 5 本、無効で 99 本だった。seed 1 の 1 本ずつの比較で、無効の側は Double DQN も有効にしている（[Montezuma's Revenge](../../wiki/concepts/subjects/montezuma_revenge.md) の 71 行）。
- 2026-12-02 Montezuma の Trace の分析: 段 90（`mz_burda_sillb_s1`、報酬を ±1 に切る、下限 `lower_bound`、Munchausen 無効）の 30M の重みを、Greedy の評価と同じ条件（online の網、τ 固定、sticky 0.25）で見た。Greedy が打ち切りまで止まる 4 つの型のうち 3 つは、行動を決めた外的の Q の差が 0.0004〜0.004 で、1 step 遅らせる損（γ 0.997 で (1−γ)V、約 0.004〜0.006）より小さい。残る 1 つ（部屋 22 の見えない蛇の手前の足場で待つ）は、外的の Q が右へ動く行動を待つ行動より 0.045〜0.114 低く見る。同じ重みで、ε 0.01 の評価は 100 本ずつで報酬の平均 5.73（online）・5.93（target）、Greedy の 48 本はすべて打ち切りで報酬の平均 3.75〜3.88 だった。出典は Trace のダンプ（`run_20261201-223158_tmp_trace_sillb_s1` のログ）。
- 2026-12-02 Montezuma の Trace の分析: 段 90 の、上位から引いた行のうち下限が効いた割合（`38_agent_top_episode/03_lb_active`）は、4M 窓の平均で 10〜14M 9.0%、14〜30M 5.9〜7.7% だった（[実験記録](../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md) の 1501 行）。
- 2026-12-02 Montezuma の Trace の分析: 段 48（`mz_n10_burda_s1`、SIL なし）は、部屋 22 へ別の道（部屋 14 から梯子）で入り、梯子の上で青い線が消えている間は外的の Q が「待つ」を 0.007 上に見て、点く 1 step 前に「下りる」を 0.032 上に見て抜けた。出典は Trace のダンプ（`run_20261202-001834_tmp_trace_burda_s1` のログ）。

## 影響

- Munchausen を使う構成（Breakout など BTR に寄せた Atari、DropMerge、LunarLander の既定）では、下限を使うには Munchausen を切るしかない。比べる形が「Munchausen ありの基準」と「Munchausen なしに下限を足したもの」になり、下限は Munchausen を切った損を取り返さないと基準に勝てない。各題材の最良の構成に下限を重ねた効果は測れない。Munchausen に重ねられるのは `td` だけである。
- Montezuma の最初の SIL の Run（11 bat の 90〜92）は、土台がもともと Munchausen を切っているので当たらない。
- 2026-12-02 Montezuma の Trace の分析: 下限は記憶の行動の Q を記憶の収益まで上げるだけで、ほかの行動の Q を下げられない。上位エピソード記憶に部屋 23 まで行ったゲームを持っていても、Greedy は外的の Q がほぼ同点の場面で往復や待ちに入り、打ち切りまで止まる。記憶を持つことが、Greedy の行動に乗らない。

## 対応方針

未定。次の順で決める。

1. LunarLander で、Munchausen＋`td`、Munchausen なし＋下限を、Munchausen ありの基準と比べ、この制約でどれだけ損をするかを測る。下限に効き目があっても Munchausen ありの基準に届かなければ、組める形を RFD に起こす（RFD0201 の改訂か、別の RFD かはそのときに決める）。
2. 組める形の候補（どちらも未検証）:
   - **SAIL の形を上位エピソード記憶の行だけに掛ける**: Munchausen の項の τ log π(a|s) を計算するときの Q(s,a) を、max(G, Q(s,a)) に置き換える。良い収益を出した行動からは、Munchausen の減点を外す形になる。根拠: Munchausen は τ → 0 で Advantage Learning に帰着する（[Munchausen RL](../../wiki/concepts/methods/munchausen.md) の 42 行）。SAIL は Advantage Learning の補正の項の Q(s,a) を max(G, Q(s,a)) に置き換える（[SIL のサーベイ](../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md) の §2.5）。上位エピソード記憶の行は割引収益 G を持つので（RFD0201 の §6.3）、RFD0201 が §3 で入れないとした「Replay 本体の遷移にも下限を掛ける形（SAIL の形）」をしなくても、記憶の行だけに掛けられる。SAIL の論文では、Montezuma で SAIL-IQN が 833、RND と n = 3 を足して 5,180 だった（同サーベイ §3）。
   - **下限の比べる目標に、その行動の Munchausen の項を足す**: 下限を max(G + α·clip(τ log π(a|s), clip_value_min, 0) − Q, 0) のように、Munchausen が目標に足す分だけずらす。
3. 止めている理由の読み（未検証）: Munchausen は、今の方策が選ばない行動の Q を項の分だけ下げる。上位エピソードの行動は、今の方策が選ばない行動であることが多い。そこに素直に max(G − Q, 0) を掛けると、Munchausen が下げた分を下限が押し戻し、Q が本当に低すぎなくても下限の損失が効く。
- 2026-12-02 Montezuma の Trace の分析: 開発者が、記憶の行動を選ばせる形（行動の差を作る形）を SAIL の形で進めると決めた。候補（どれも未検証）: (a) 上の 2 の SAIL の形を上位エピソード記憶の行だけに掛ける。(b) 論文どおり Replay の全行に掛ける（各遷移に収益 G を持たせ、報酬を r ＋ α(max(G, Q⁻(s,a)) − max_b Q⁻(s,b)) に書き換える。α 0.9、足す項は [−1, 1] に切る。[SIL のサーベイ](../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md) の §2.5）。Advantage Learning の部分が記憶の道の外の同点にも効くが、すべての目標が変わるので比べる土台が変わり、Munchausen と役割が重なる。Advantage Learning は、最適でない行動の Q だけを下げて行動の差を広げ、時間刻みの細かい系で特に大事とされる（[Bellemare ら 2016 の解説](../../../reports/paper/bellemare2016_increasing_action_gap_paper_2026-10-03.md)）。(c) 比べる案として、記憶の行に DQfD の型の幅つき損（記憶の行動を、ほかのどの行動より幅 m だけ上にする）を掛ける。人の手本での事例で、自分の上位エピソードでの事例は確かめていない。根拠に引く事実: Montezuma の RND β 0.01・Munchausen 有効の Run（`rnd_b001`）は、20.2〜29.2M の Greedy 160 ゲームのうち 106 本（66%）が 500 点だった（[実験記録](../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md) の 220 行）。Advantage Learning に近い項だけでは止まり方が直らない見込みがあり、SAIL のうち収益の高い行動を減点から外す部分が効くかが要点になる。記憶に何を残すか（[issue-20261130-eb5240](issue-20261130-eb5240.md)）は、記憶の道を強める分だけ大事になるので、一緒に決める。

## 対応内容

- 2026-12-02 記憶行の TD に SAIL項を加える設定と、記憶行動を他の行動より高くする margin 損失を追加した。下限・margin は独立に選べ、Munchausen とも併用できる。構築・固定値のテストと LunarLander 3 構成各30万 exp step で、関心別の指標と関連 WARN 0 件を確認した。[実装と検証](../../memo/0216_top_episode_sail_form_20impl.md)

## 備考

- 2026-12-02 状態を `未着手` から `調査中` へ変更。工程の出来事による（RFD0216 のグリルを始めた）。
- 2026-12-02 状態を `調査中` から `対応中` へ変更。工程の出来事による（RFD0216 の実装計画を保存した）。
- 2026-12-02 状態を `対応中` から `解決` へ変更。コミットの準備で解決の候補を選んだ。記憶行の SAIL項と margin 損失を追加し、下限損失と Munchausen の併用を検証したため、AI の判定は「残件無し」。
