---
id: issue-20261129-fea3ad
title: 上位エピソード記憶の下限の損失（lower_bound・lower_bound_td）が Munchausen と組めず構築時に止まるので、組める形（SAIL の形など）を足す
status: 未着手
raised: 2026-11-29
phase: その他
scope: DQN 系の Learner（上位エピソード記憶の下限の損失、Munchausen の目標、設定の検査 LearnerConfig::ValidateTopEpisodeLearning）
kind: コード
area:
  - 324_dqn
type: 機能追加
domain: アルゴリズム
ai_judge: 残件有り
ai_judged: 2026-12-01
docs:
  - docs/memo/0201_top_episode_memory_sil_lower_bound_10rfd.md
  - docs/design/216_top_episode_memory.jp.md
rfd:
priority: 中
depends: []
parent:
value: 5
urgency: 3
risk: 1
size: 8
wsjf: 1.1
resolved:
resolution:
memo:
tags: []
---

## 背景

上位エピソード記憶と下限の損失（[RFD0201](../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)）は 2026-11-29 に実装を終え、LunarLander で試しの Run を流し始めた。そのとき、下限を使うモードは Munchausen と組めないことが分かった。開発者は「BTR を入れたときに単独で一番効いた Munchausen が使えない組み合わせは、影響が大きいのでは」と問い、Munchausen と組める下限を課題として起票するよう指示した。RFD は起こしていない。

## 事象

- 掛ける損失のモードが `td` 以外（`lower_bound`・`lower_bound_td`）で `learner.munchausen.enabled = true` だと、構築時に止まる。`td` は Munchausen と組める（[dqn_config.cpp](../../../src/algo/dqn/src/dqn_config.cpp) の 48〜49 行）。
- RFD0201 の D13 は、止める理由を「Munchausen の Q は方策の項を含み、実際の収益が下限になる理屈がそのままでは当たらない」の 1 文だけで書く。組める形は RFD で検討していない（[RFD0201](../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) の §6.1 の D13）。
- anet の Munchausen は、取った行動の目標に α·clip(τ log π(a|s), clip_value_min, 0) を足す（[dqn_math.cpp](../../../src/algo/dqn/src/dqn_math.cpp) の 108・130 行）。既定は α 0.9、τ 0.03、clip_value_min −1 で（[agent.txt](../../../apps/runner/config/agent.txt) の 303〜305 行）、足す値は 1 step あたり −0.9〜0 である。Kung-Fu Master の実時間優先の Run では、この項が −0.05〜−0.18 だった（[Kung-Fu Master](../../wiki/concepts/subjects/kung_fu_master.md) の 53 行）。
- Munchausen は、RND を使わない Breakout と DropMerge で、それぞれの系列の単独の変更のうち最大の上乗せだった。Breakout の 25〜50M の壁を抜ける割合は 11.35%・11.52% で、基準は 6.00 ± 0.30%（N=4）だった（[Munchausen RL](../../wiki/concepts/methods/munchausen.md) の 13・31 行）。LunarLander の既定の Run プロファイルは `run.$ = run.@munch > run.@skip` である（コミット済みの [LunarLander.txt](../../../apps/runner/config/LunarLander.txt) の 28 行）。
- Montezuma's Revenge の n-step 10 の群の 26 本は、どれも Munchausen が無効である（RFD0201 の §2.3）。RND（β 0.01）の構成では、20.2〜29.2M の Greedy 160 ゲームで 2500 点に届いたのは、Munchausen 有効で 5 本、無効で 99 本だった。seed 1 の 1 本ずつの比較で、無効の側は Double DQN も有効にしている（[Montezuma's Revenge](../../wiki/concepts/subjects/montezuma_revenge.md) の 71 行）。

## 影響

- Munchausen を使う構成（Breakout など BTR に寄せた Atari、DropMerge、LunarLander の既定）では、下限を使うには Munchausen を切るしかない。比べる形が「Munchausen ありの基準」と「Munchausen なしに下限を足したもの」になり、下限は Munchausen を切った損を取り返さないと基準に勝てない。各題材の最良の構成に下限を重ねた効果は測れない。Munchausen に重ねられるのは `td` だけである。
- Montezuma の最初の SIL の Run（11 bat の 90〜92）は、土台がもともと Munchausen を切っているので当たらない。

## 対応方針

未定。次の順で決める。

1. LunarLander で、Munchausen＋`td`、Munchausen なし＋下限を、Munchausen ありの基準と比べ、この制約でどれだけ損をするかを測る。下限に効き目があっても Munchausen ありの基準に届かなければ、組める形を RFD に起こす（RFD0201 の改訂か、別の RFD かはそのときに決める）。
2. 組める形の候補（どちらも未検証）:
   - **SAIL の形を上位エピソード記憶の行だけに掛ける**: Munchausen の項の τ log π(a|s) を計算するときの Q(s,a) を、max(G, Q(s,a)) に置き換える。良い収益を出した行動からは、Munchausen の減点を外す形になる。根拠: Munchausen は τ → 0 で Advantage Learning に帰着する（[Munchausen RL](../../wiki/concepts/methods/munchausen.md) の 39 行）。SAIL は Advantage Learning の補正の項の Q(s,a) を max(G, Q(s,a)) に置き換える（[SIL のサーベイ](../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md) の §2.5）。上位エピソード記憶の行は割引収益 G を持つので（RFD0201 の §6.3）、RFD0201 が §3 で入れないとした「Replay 本体の遷移にも下限を掛ける形（SAIL の形）」をしなくても、記憶の行だけに掛けられる。SAIL の論文では、Montezuma で SAIL-IQN が 833、RND と n = 3 を足して 5,180 だった（同サーベイ §3）。
   - **下限の比べる目標に、その行動の Munchausen の項を足す**: 下限を max(G + α·clip(τ log π(a|s), clip_value_min, 0) − Q, 0) のように、Munchausen が目標に足す分だけずらす。
3. 止めている理由の読み（未検証）: Munchausen は、今の方策が選ばない行動の Q を項の分だけ下げる。上位エピソードの行動は、今の方策が選ばない行動であることが多い。そこに素直に max(G − Q, 0) を掛けると、Munchausen が下げた分を下限が押し戻し、Q が本当に低すぎなくても下限の損失が効く。

## 対応内容
