---
title: 自己模倣による価値学習
page_kind: 手法
aliases:
  - SIL
  - SAIL
  - self-imitation learning
  - 自己模倣
description: 過去に得た高い収益を使う方法には、良い軌跡を再利用できる利点と、偶然の高収益を繰り返し学ぶ偏りがある。
updated: 2026-12-05
---
# 自己模倣による価値学習

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [手法](../../index.md#手法)

## 今の結論

過去に得た高い収益を使う方法には、良い軌跡を再利用できる利点と、偶然の高収益を繰り返し学ぶ偏りがある。
padへの接触で着陸とするLunarLanderの3 seed×2Mでは、RFD0201の上位エピソード記憶を使う4群が使わない群より早く立ち上がった。2Mの水準で範囲が離れたのは一部の群だけだった。

## 分かっていること

### anet の知見

- 上位エピソードの行に対し、SAIL項は通常の目標を変え、margin 損失は記憶に残った行動と他の行動の Q の差に働く。両方を指定できるよう、設定を関心ごとに分けることが決まった（出典: [ADR 0102](../../../adr/0102-top-episode-row-losses-are-configured-per-concern.md)、決定とその影響）。

- 見積もり（Run では未確認）: RFD0201 の既定（更新のバッチ 256 行のうち 32 行を、上位エピソード記憶から一様に引く）を Montezuma の n-step 10 の構成（replay ratio 4、バッチ 256、Replay 2,097,152 遷移・128 lane）に当てると、Replay の遷移は Replay にいる間に平均 3.5 回（上位エピソード記憶なしなら 4 回）引かれる。上位エピソード記憶を 1 ゲームの平均の長さ（44・45 の 1,077・2,229 step）のエピソード 16 本（約 1.7 万〜3.6 万遷移）とすると、その遷移は Replay の遷移の 8〜17 倍の頻度で引かれ、18M exp step 残れば 1 遷移あたり約 250〜520 回になる。引く件数は、下限の損失が働いているか（G が Q を上回るか）に依らない（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§2.3・§6.1 の D3・D14；[44 の設定](../../../experiments/default-dqn/atari/config/run_20261121-211321_mz_g99ne_n10_rr4_s1.txt)、`DefaultDQNAgent.learner.replay_ratio`・`replay_batch_size`・`replay_capacity`）。

- 上位エピソード記憶の採用を調べる設計では、Atari・DropMerge の終端行と Learner の採用行（ともに VERBOSE）を学習 lane・`episode_count` で照合する。採用行の全体と末尾の報酬和から分かるのはコピーで失った正味の報酬までであり、報酬が出た時刻や部屋は分からない。Breakout と DropMerge の検証では、採用行と終端行をこの組で照合した。`tmp_rfd0201_verify1_atari_1`（終端 189 件・採用 33 件）と `tmp_rfd0201_verify1_dropmerge_1`（終端 256 件・採用 10 件）の全 43 件の採用に、同じ Run・lane・番号の終端行がちょうど 1 件あった。DropMerge では、その終端行から局の終了理由・得点・手数を読む（出典: [216 上位エピソード記憶の TD・下限・margin 損失](../../../design/216_top_episode_memory.jp.md)、§4「ログと検証」・§5「実装と検証の記録」。Run: `tmp_rfd0201_verify1_atari_1` / `tmp_rfd0201_verify1_dropmerge_1`）。
- LunarLander（起伏0.25・`contact_mode=pad`・`landing_detection_mode=contact`、IQN、TempoRL分離×合算、報酬のスケール0.015に固定、Munchausenなし・Double DQN有効、3 seed×2M）では、上位エピソード記憶を使う群のほうが使わない群（`none`）より立ち上がりが早かった。UQE fullのEMA（`21_eval/04_policy_reward_ema`）が180に届いたexp stepは、`lower_bound_td` 0.60〜0.71M、`lower_bound` 0.85〜0.94M、`td` 0.80〜1.05Mで、`none`の1.33〜1.75Mと範囲が重ならない。Munchausenありの`td`も0.93〜0.98Mだった。0.5〜1MのUQE full（`21_eval/02_policy_reward`）は`lower_bound_td` 184.5〜190.3に対し`none`は82.7〜105.6だった（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ1・立ち上がりの時期。Run: `run_20261130-023721_silx_lbtd_s1` / `run_20261130-020021_silx_fix_s1`ほか同記録の21本）。
- 同じ条件の2Mの水準では、上位エピソード記憶を使わない群と範囲が離れたのは一部だった。1.5〜2MのUQE fullは`none` 182.9〜206.4に対し、`lower_bound_td` 208.4〜213.2だけが離れ、`lower_bound` 197.2〜204.3と`td` 205.9〜207.1は重なった。Greedy（`21_eval/09_greedy_reward`）は`none` 183.3〜204.3に対し、`td` 207.9〜216.7だけが離れた（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ2・targetとGreedy）。
- 同じ条件で、上位エピソード記憶の16本は0.047〜0.147M exp stepで埋まり、2Mまでに168〜241回入れ替わった。1.5〜2Mの行数は1,324〜1,498（1本あたり83〜94行）で、`td`・`lower_bound_td`の評価の局の長さ（81〜97 step）に近く、枠の収益（学習用のスケール後の割引なしの和）の最小と最大は3.585〜3.716に収まった。`16_rank_lost`は全本で0。下限が効いた行の割合（`38_agent_top_episode/03_lb_active`）は1.5〜2Mで`lower_bound` 0.40〜0.49、`lower_bound_td` 0.57〜0.61だった（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ6・上位エピソード記憶）。
- 同じ条件で、上位の行にTD損失を掛ける3群は勾配のノルムが大きかった。1.5〜2Mの`37_agent_qtd/21_grad_norm`は、Munchausenありの`td` 1.14〜1.30、`lower_bound_td` 1.09〜1.19、`td` 1.09〜1.40に対し、`lower_bound` 0.65〜0.78、`none` 0.40〜0.78、Munchausenありの`none` 0.19〜0.34。損失（`38_agent_loss/01_loss`）は`lower_bound`の0.061〜0.067が最も大きかった（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ7・学習側の指標）。
- LunarLanderでは、Munchausenありでも`td`なら、Munchausenなしの`td`と同じ帯に入った → 詳しくは [LunarLander](../subjects/lunarlander.md)（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ4）。
- LunarLanderでは、Munchausenありで上位エピソード記憶を使わない群に、時間切れの打ち切りで終わる局が残った → 詳しくは [LunarLander](../subjects/lunarlander.md)（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ3）。
- Montezuma（n-step 10・replay ratio 4 の IQN、Burda らの形の RND、`reward_clip`）で上位エピソード記憶と下限の損失（`lower_bound`、16 本、1 本 16,384 step まで、束 256 行のうち 32 行）を使った sillb（seed 1、30M）は、記憶の採用・入れ替えが 4,801 回で、すべて学習側のゲームの終わりの行と対応した。順位は点が入った回数で、10.7M には部屋 21・22 まで行った 3,500 点と部屋 7 までの 2,500 点がどちらも 4 で並び、報酬 3 の 6 枠が長いゲーム（8,318〜9,088 step）で記憶の行の約 58% を占めた。14M 以降は部屋 23 のゲーム（報酬 7・8）で埋まった。下限が効いた行は 4M 窓で 5.9〜9.0%。Greedy は 26〜30M の 64 本中 39 本が部屋 22・3,500 点で 27,000 step の打ち切りまで続き、最後の 5 回の平均は 2,601.2（SIL なしの同じ構成の 3 本は 6,536.2・2,605.0・6,166.2）。学習側の 1 ゲームの長さの平均は 16〜30M の 2M 窓で 3,011〜5,728 step で、SIL なしの 3 本（1,099〜3,010）より長かった → 詳しくは [Montezuma's Revenge](../subjects/montezuma_revenge.md)（出典: [Montezuma's Revenge の RND（Taiga ら寄せ）の記録](../../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)、現時点のまとめ48、探索ブロック28）。
- Montezuma（sillb と同じ構成、Munchausen 無効）で、上位エピソード記憶の行だけに負を出さない SAIL項（`td.mode = sail`、`clip_min` 0）を掛けた段 102（seed 1、30M）は、効いた記憶の行の割合（`38_agent_top_episode/07_sail_active`）が 2M ごとの窓で 0.05〜0.13 だった。ε 0.01 の評価のエピソード報酬は 8〜30M に 3.4〜4.2 で平らで、同じ seed の下限だけの段 90 は 26M・28M に 5.2・4.0 だった。Greedy の打ち切りの割合は 20〜30M に 124/184（67%）で、下限だけの 3 seed（段 90〜92）の 99%・44%・80% の幅の中だった。学習側で部屋の番号の最大の平均が 7 を超えたのは 20〜22M で、段 90 の 10〜12M より遅かった（出典: [RFD0217](../../../memo/0217_sail_term_on_all_replay_rows_10rfd.md)、§2.2。Run: `run_20261202-102058_mz_burda_sail_s1`）。
- Montezuma の段 118（点を切らず 1/1000 倍、SAIL項を全行、上位エピソード記憶は `td.mode = plain` と下限、16 枠・16,384 step、seed 1）では、記憶の 16 枠が 22.1M に和 6.5（6,500 点）でそろい、44.2M までに和 6.5 どうしで 150 回入れ替わった。同点では古い枠を外すので、記憶は最近の 6,500 点のゲームになり、枠の長さの平均は 22.1M・32.0M・44.2M で 3,135・3,807・2,284 step だった。6,500 点のゲーム 204 本はどれも部屋 23 に届き、長さは 766〜27,000 step（中央値 5,402。27,000 は打ち切り）、短い 16 本の平均は 969 step だった。同じ点なら短いエピソードを残す規則を足す暫定の RFD を起こした（出典: [RFD0218](../../../memo/0218_top_episode_shorter_on_tie_10rfd.md)、§2.2。Run: `run_20261204-211637_118_mz_r1k_sail_memlbtd_s1`）。
- Montezuma の r1k_burda（点を切らず 1/1000 倍、Burda らの形の RND）を 50M にした 3 本（seed 1）では、部屋 23 に定着したのは replay 全体に SAIL項を足した 113 だけだった。学習側の部屋 23 のゲームは、112（SAIL項なし）・113・118（113 に上位エピソード記憶と下限）で 30〜40M に 0.3・64.1・10.4%、40〜50M に 0.2・79.9・5.6%。Greedy の 40〜50M の平均は 3,091.2・5,462.5・3,591.2（部屋 23 が 0・99・12%）。118 は学習側で 10〜20M から部屋 22 に入った（26.7%。112・113 は 0%）が、27,000 step の打ち切りのゲームの手数の割合が 30〜40M に 64.2%、40〜50M に 90.7%（113 は 20.7%・1.4%）だった。SAIL項が正に働いた行の割合（`37_agent_qtd/53_sail_active`）は 113 が 0〜50M の 10M 窓で 6.8〜17.0%、118 は 10〜50M に 0.5〜1.3%、収益が分かっていた行の割合（`55_sail_return_known`）は 113 が 65.0〜78.3%、118 は 10〜50M に 26.4〜45.7%で、SAIL項の平均（`51_sail_bonus`）は 2 本とも負（113 は −0.025〜−0.004、118 は −0.048〜−0.010）だった。118 の記憶の行で下限が効いた割合（`38_agent_top_episode/03_lb_active`）は 6.6〜11.8%、記憶は 2.14M に 16 枠がそろい、22.10M から 50M まで枠の和の最小が 6.5 だった（出典: [Montezuma's Revenge の RND（Taiga ら寄せ）の記録](../../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)、現時点のまとめ51、探索ブロック31。Run: `run_20261204-033003_112_mz_r1k_burda_s1` / `run_20261204-115523_113_mz_r1k_sail_s1` / `run_20261204-211637_118_mz_r1k_sail_memlbtd_s1`）。
- 同じ r1k_burda に replay 全体の SAIL項を足した Run の seed 2（115）も、42.5M から部屋 23 に定着した。45〜50M の Greedy は 80 本中 77 本が 6,500 点で、そのゲームの長さの平均は 864 step（seed 1 の 113 の 5,500 点のゲームは 4,922 step）。定着の前の 27.5〜42.5M は、2.5M 窓で Greedy の 83〜100% が 27,000 step の打ち切りで終わり、収益が分かっていた行の割合は 22.5〜53.0%、SAIL項が正に働いた行の割合は 0.8〜4.4% だった（47.5〜50M は 69.0%・14.2%）。同じ 2.5M 窓で Greedy の打ち切りが 83% 以上だった時期は 113 が 27.5〜32.5M で、118 は 10〜50M の各窓で 54〜100% だった。115 の 30〜35M の Greedy の打ち切りのゲーム 75 本のうち、入った部屋の番号の最大が 21 か 22 のものが 42 本で、そのうち 18 本は部屋 21 と部屋 22 にそれぞれ 100 回以上入った（113・118 の実行体には部屋ごとに入った回数のメトリクスが無い）（出典: [Montezuma's Revenge の RND（Taiga ら寄せ）の記録](../../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)、現時点のまとめ53、探索ブロック31。Run: `run_20261205-062838_115_mz_r1k_sail_s2`）。

### 外の事例

- Montezuma の比較では、自己模倣に探索報酬と複数ステップの更新を組み合わせた群が最高点だった。 → 詳しくは [Montezuma’s Revenge](../subjects/montezuma_revenge.md)（出典: [自己模倣の調査](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、§3）。
- 決定的な Atari を扱った MFEC の予備実験では、記憶を最大収益で更新する方法をやめ、観測収益で上書きすると性能が落ちた。確率的報酬下の最大値の偏りを、その実験で直接検証したものではない（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、7. 偏りへの対策と効果）。
- 方策ベースの自己模倣には、収益の上位の軌跡だけを持つ記憶を使う手法がある。GASIL は割引収益で上位 K 本（大きさは step 数で 1,000・10,000）、SIDP は割り引かない和の優先度つきキューで 10 本を持つ。どちらも Atari の実験は無い（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 1・2）。
- 価値ベースへ広げた手法（Optimality Tightening、EMDQN、Tang の下限 Q 学習、SAIL、GEM、DB-ADP）には、上位の何本だけを残す方式が見つからなかった（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、9. 総合評価）。
- 上位の軌跡を真似る自己模倣は、確率的な環境では過去の上位の軌跡を真似るだけでは最適方策に戻りにくい、と SIDP は 2 本腕のバンディットの例で述べる。GASIL も、決定的な環境を要する点を今後の課題とする（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 1・2）。
- 原典の SIL を PPO に足した版は、MuJoCo の 6 課題・10 seed のうち Swimmer・Walker2d・Ant で PPO より良く、報酬を 20 step ごとにまとめて渡す版では PPO との差が大きくなった。PPO の 1 回の更新ごとに SIL の更新を 10 回足し、SIL の損失には新旧の方策の比を使わない（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 4）。
- 2022 年以後の SIL の後続には、手続き生成のまれな報酬の環境（MiniGrid・ProcGen）で内的動機づけや再生の多様化と組む手法（Andres ら 2022・2023）と、PPO の上で成功した軌跡を一様に再生する on-policy の手法（Chaudhary ら 2026）がある。どれも要旨だけを読んだ（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 5）。
- 記憶の遷移の混ぜ方: SIL（A2C、Atari）は別のバッチで別の最適化の段を足し（80 遷移ごとに 512 件を 4 回、優先度は R − V を [0, 1] に切った値）、Tang は別の記憶から引いたバッチを同じ更新の別の項にする。SAIL・Optimality Tightening・EMDQN・GEM は通常の replay の遷移に収益を持たせ、同じバッチの目標に混ぜるので、引く件数の枠を別に持たない。Tang は優先度つきの抽選と重要度補正の両方がある形が最もよく、優先度なしは下がったと報告する（TD3、状態入力の連続制御）。記憶を減衰させたり、下限を掛ける頻度・時期を変えたりして効果を測った報告は見つからなかった。SIL 本体は、序盤の活用しすぎで準最適に留まったゲームで、後半に SIL の更新を減らすと解消したと述べる（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、§4.1 の表・§4.2・§7）。
- 上位だけを持つ器の実装の組み方: TorchRL は器・抽選・書き込みを組み合わせて Replay を作り、書き込みの部品 `TensorDictMaxValueWriter` が順位の鍵で上位の要素を残す（軌跡は 1 要素として持つ）。Reverb の Table は抽選と取り除く規則を選べ、MinHeap は最小の優先度の項目を選ぶ（上位 K 本の使い方は書いていない）。SIL の公式実装は ring の Replay を自分で書き、遷移ごとに観測・行動・割引収益だけを持ち、次の観測と終端の旗は持たない（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 6）。
- 報酬の切り方: Atari の価値ベースの自己模倣（SIL・SAIL・EMDQN・Optimality Tightening）は、どれも記憶の収益を切った報酬で計算する。原典の SIL は、記憶に入れるかを切る前の報酬が 1 回でも正かで決め、収益 R は符号に切った報酬の γ 0.99 の割引和にし、記憶は収益の順位でなく古い順に外す。最良の軌跡を持つ Go-Explore の archive は切る前のゲームの点で上書きを決め、同じ点なら短い軌跡を残す。切るのは方策に渡す報酬だけで、2019 年版の頑健化の段は [−1, 1]、Nature 版は切る代わりに倍率を掛ける。DTSIL も報酬の和が高いか同じ和で短い軌跡に替えるが、Atari で切る前の報酬で並べるかは確かめられなかった。この系統で報酬を切る・切らないを比べた実験は見つからず、NEC は切ると大きな報酬と小さな報酬の区別が無くなると述べる（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 7〜10）。
- SAIL の Montezuma の比較: RND のコードとハイパーパラメータは Taiga らのもの（Rainbow に合わせて調整した値）をそのまま使い、SAIL-IQN に RND と n-step 3 を足した版が最終 5,180 で、著者は Taiga らの RND-Rainbow と並ぶと書く。同じ比較の RND-IQN は最終 161、SAIL-IQN は 833 で、主な SAIL-IQN は n-step も PER も使わない。最後の版の期間の平均と、図 8 の seed の数は書いていない（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 11）。
- SAIL の公式実装（IQN 版）は、足す値を target の網で今の状態を評価した Q から作る。取った行動の Q と収益の大きいほうから Q の最大を引き、切る幅で切ってから α を掛け、n-step でまとめた報酬に 1 回だけ足す（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 12）。
- DQfD は、手本の遷移にだけ、手本の行動の Q をほかの行動より幅 0.8 以上高くする損（重み 1）を掛け、自分で集めた遷移には掛けない。この損を外すと、Montezuma's Revenge と Q-Bert で学習中の報酬が下がった（値は図だけ）。手本は人が遊んだ記録で、自分で集めた上位のエピソードに掛けた事例は、この論文に無い（出典: [作業ノート: 自己模倣の記憶の持ち方の事例](../../../../reports/notes/self_imitation_memory.md)、項目 13）。
- 文献の比較条件: SAIL の論文の Montezuma の値は最終の値で、期間の平均を別に書く（RND-IQN は最終 161、期間の平均 45）。指標は 1M step ごとの 200 回の値で、総学習量は書いていない。Montezuma の値の seed の数は書いておらず、seed は部分集合の比較が 6、全ゲームが 3 とする（出典: [montezuma_published_scores_survey_2026-11-27.md](../../../../reports/survey/montezuma_published_scores_survey_2026-11-27.md)、§3.2）。

## 横断的知見

- 補完: anet の 2 つの RFD が持つ器は、別のものである。RFD0173 は「エピソード記憶」「エピソード内の記憶」、RFD0201 は「上位エピソード記憶」と書く。RFD0173 の NGU のエピソード内の記憶は、lane の今のエピソードで見た観測の埋め込みを持ち、新しさを算出してから記録し、終わった lane の分を空にする。算出した内的報酬は収集時の事実として Replay に保存し、記憶そのものは学習の抽選に出さず、checkpoint からの再開でも引き継がない。RFD0201 の上位エピソード記憶は、学習の外的報酬の和で選んだ上位のエピソードの遷移と割引収益を Run を通して持ち、更新のバッチの一部をそこから引く。checkpoint には保存しない。順位と割引収益は外的報酬だけで計算し、内的報酬を足して 1 本の Q で学ぶ構成では構築時に止める。RFD0201 は 2 つの関係を「NGU が見つけ、この仕組みが持ち続ける」分担とする。NGU の原典の記憶はエピソードごとにリセットし、容量 30,000、k=10 である。条件の違い: NGU の記憶の中身は埋め込みのベクトルで、近傍の探索に使う。上位エピソード記憶の中身は Replay と同じ遷移で、一様の抽選に使う（出典: [内的報酬の RFD](../../../memo/0173_intrinsic_reward_novelty_10rfd.md)、§4.6・§4.9；[上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§1・§6.1 の D3・D13・D15・D18；[内的報酬の手法の全体像](../../../../reports/survey/intrinsic_reward_landscape_survey_2026-11-18.md)、§7 の表の NGU の行・NGU の再訪の行）。
- 補完: 2 つの器の実装は、置き場と共有の範囲が違う。今の RND は facade（`DefaultDQNAgent::UpdateFromBatch`）で、Learner の `UpdateFromBatch` が Replay へ Push するより前に採点する。RFD0173 は、エピソード内の新しさの算出時点と Replay へ保存する中身の変更先の候補に同じ facade を挙げる。RFD0201 は、Replay 本体を包む部品が、Push を Replay 本体へ渡したあとに終わったエピソードを取り出し、2 つ目の Replay として作る上位エピソード記憶の lane へ入れる。Learner はエピソードの終わりを知らせない。2 つの RFD が共有するのはエピソードの終わりの通知の口で、どちらが先に入っても後から入る側が合わせる。RFD0173 は、SIL との将来の共有を理由に新しさの記憶を k 近傍の入れ物へ固定せず、学習用の Replay とエピソード内の記憶を同じ入れ物へ統合することを前提にしない。条件の違い: NGU の記憶は Push の前に毎 step 読み書きし、上位エピソード記憶は Push の後にエピソードの終わりで書き、更新ごとに読む（出典: [default_dqn_agent.cpp](../../../../src/algo/dqn/src/default_dqn_agent.cpp)、`DefaultDQNAgent::UpdateFromBatch`；[内的報酬の RFD](../../../memo/0173_intrinsic_reward_novelty_10rfd.md)、§6・§7.4；[上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D5・D8・§6.2・§13）。

## 見立て

- Montezuma の上位エピソードで同じ画面から異なる行動が選ばれていると、margin 損失を掛けても、記憶の行動を Greedy が選ぶ割合は、一つの行動にそろった画面ほど上がらないのではないか。 状態: 未検証
  - 支える事実: DQfD の損失は、手本の行動の Q が他のどの行動よりも指定幅だけ高くなるように更新する。人の手本からこの項を除くと Montezuma と Q-Bert の学習中の報酬が下がった（出典: [自己模倣の作業ノート](../../../../reports/notes/self_imitation_memory.md)、§13）。
  - 合わない事実: DQfD の比較は人の手本を保存した条件である。自分の上位エピソードで、同じ入力に対する行動の不一致がどの程度あるかは測っていない。
  - 条件の違い: 同じ部屋や同じ一枚の画像でも、直前の観測が違えば Actor の入力は異なる。同じ観測履歴として照合できた行だけを比べる。
  - 確かめ方: 同一の観測履歴が複数回出た記憶の行を、行動が一致する群と分かれる群に分ける。同じ記憶・初期重みで margin 損失の有無を比べ、各群で記憶の行動と Greedy の一致率がどれだけ変化したかを測る。
  - 出どころ: AI、2026-12-02。

- Montezuma では、上位エピソード記憶を満たしてからも、収益が低く長いゲームから学ぶ行の割合が一時的に高くなるのではないか。 状態: 未検証
  - 支える事実: 記憶全体から遷移を一様に引く。Montezuma の 10.7M 時点では、報酬 3 の 6 本が 16 枠の保存行の約 58% を占めた。一方、LunarLander の 1.5〜2M では保存された 1 本の平均は 83〜94 行で、枠内の収益の最小と最大も 3.585〜3.716 に収まった。保存行の内訳と実際に引いた行の内訳は別に数える必要がある。（出典: [上位エピソード記憶の設計](../../../design/216_top_episode_memory.jp.md)、抽選方式。[Montezuma の実験記録](../../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)、探索ブロック28。[LunarLander の実験記録](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ6。）
  - 合わない事実: Montezuma でも 14M 以降は部屋 23 のゲームで枠が埋まった。初期の偏りが最後まで続く説明にはならない。
  - 条件の違い: Montezuma の記録は 1 seed の途中の一点、LunarLander は 3 seed の終盤の集計で、報酬の付け方も異なる。
  - 確かめ方: 各環境の同じ経過区間で、枠の本数、保存行数、抽選された行数を収益順位ごとに集計する。短い成功例と長いゲームの混在が消えた区間も同じ集計で比べる。
  - 出どころ: AI、2026-12-02。

- DropMerge に RFD0201 の下限の損失を当てると、上位として選ばれたエピソードは運のよかった回に偏り、その遷移の外的の Q を期待値より高く引き上げる偏りが、Montezuma より強く出るのではないか。 状態: 未検証
  - 支える事実: (1) SIL 本体・Tang・GEM の下限の理論は決定的な環境を前提にし、1 本の軌跡の収益を下限に使うと、遷移の確率性で収益の分散が大きいときに偏りが入ると指摘されている。記憶して下限を最大化する The Brute は、sticky actions を入れると 5 ゲームすべてで大きく下がった（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、6.1・6.2）。 (2) RFD0201 のグリルの材料は、上位を選ぶと同じ道の中でも運のよかった回を選ぶと書く。対策は、試してから考えるものとして入れていない（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§3 の入れないもの・§14 の 2026-11-28 の会話）。 (3) `dmfb_47b_scr_ctl`（2026-11-01）の実効設定では、`DropMergeEnv.drop_noise` は 0.01、外的の γ は 0.997 だった（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、参照 Run；[run_20261101-081421_dmfb_47b_scr_ctl.txt](../../../experiments/default-dqn/dropmerge/config/run_20261101-081421_dmfb_47b_scr_ctl.txt)、`DropMergeEnv.drop_noise`・`DefaultDQNAgent.learner.gamma`）。
  - 合わない事実: SAIL は sticky actions のある条件でも AL-DQN に対する改善を保った（改善の幅は sticky なしより小さい）（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、6.3）。
  - 条件の違い: Montezuma の確率性は sticky actions で、報酬はまれである。DropMerge は合体ごとに点が積まれ（[RFD0085](../../../memo/0085_dropmerge_eval_score_axes_10rfd.md)、2. 現状）、落とす位置にノイズが入る。RFD0201 の学習効果の比較は Montezuma の n-step 10 の構成で行う。DropMerge は終了理由・得点・手数を採用行と照合する受入の対象である（[上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§8・§11）。DropMerge に SIL を当てた記録は無い。
  - 確かめ方: DropMerge で SIL を有効にした Run を流し、上位エピソード記憶に入ったエピソードの外的報酬の和と、同じ時点の Greedy の評価の平均点を並べる。上位エピソード記憶から引いた遷移の Q̄_ext と G の差が、学習が進んでも縮まらずに残るかを見る（新しい Run が要る）。
  - 出どころ: AI（開発者の質問を起点、2026-11-29）

- Montezuma では、上位エピソード記憶の行だけに負を出さない SAIL項を足す既定（`td.mode = sail`）は、下限の損失を掛けた sillb に比べて、部屋 22 で打ち切りまで続く Greedy の割合を大きくは下げないのではないか。 状態: 未検証
  - 支える事実: SAIL項は `α × clip(max(G, Q⁻(s,a)) − max_j Q⁻(s,j), clip_min, clip_max)` で、`clip_min` の既定は 0、記憶専用の `td.mode = sail` では Replay 本体の行の SAIL項は 0 である（出典: [設計216](../../../design/216_top_episode_memory.jp.md)、§2・§3）。この既定の式は、SAIL の論文が劣ったと書く素直な移植版と同じになる（出典: [RFD0216](../../../memo/0216_top_episode_sail_form_10rfd.md)、§5）。論文は、素直な移植版（r + α(G − max_b Q⁻)₊）が劣った理由に、古い軌跡の収益が悲観側へずれることを挙げる（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、2.5 SAIL）。下限の損失を burda に足した sillb は、26〜30M の Greedy 64 本のうち 39 本が部屋 22・3,500 点で 27,000 step の打ち切りまで続いた（出典: [Montezuma's Revenge の RND（Taiga ら寄せ）の記録](../../../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md)、現時点のまとめ 48）。`td.mode = sail` の段 102（seed 1、30M）は、Greedy の打ち切りの割合が 20〜30M に 67% で、下限だけの 3 seed の 99%・44%・80% の幅の中だった。効いた記憶の行の割合は 2M ごとの窓で 0.05〜0.13 だった（出典: [RFD0217](../../../memo/0217_sail_term_on_all_replay_rows_10rfd.md)、§2.2）。
  - 合わない事実: 難探索ゲームでの SAIL の素直な移植版に対する相対改善は、IQN 系で平均 +16.0%・中央値 +22.3% と、DQN 系（+72.2%・+45.2%）より小さい（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、2.8）。Montezuma の Run は IQN である。
  - 条件の違い: 論文は Replay の全行に掛け、記憶を別に持たない。anet は上位エピソード記憶の行（既定で 1 回の更新の 32 行）だけに掛け、記憶には収益の高いエピソードだけが残る。論文の Montezuma の値は SAIL-IQN 単独と、RND と n-step 3 を足した組の値である。anet にも Replay の全行に SAIL項を掛ける設定があり、`td.mode = sail` との併用は構築時に止まる（出典: [設計216](../../../design/216_top_episode_memory.jp.md)、§2）。
  - 確かめ方: 同じ構成と seed で、`td.mode = sail` だけの群と下限だけの群の Greedy を、打ち切りの割合と止まった部屋で比べる（[RFD0216](../../../memo/0216_top_episode_sail_form_10rfd.md) §7 の物差し）。あわせて記憶の行の `07_sail_active`（G が target の最大外的 Q を上回る割合）を数え、SAIL項が正になった行の割合と打ち切りの割合の変化を並べる。
  - 出どころ: AI、2026-12-02。

## 分かっていないこと

- 上位エピソード記憶から引く割合が固定だと、記憶の中身が変わらず引き上げが済んだあとも学習の枠を使い続け、学習の効率が落ちないか。その経験が強調されすぎて局所解に陥らないか。記憶が固定の容量を占め続ける影響は大きくないか（出典: 開発者の発言（2026-11-29））？
- 上位エピソード記憶の値（本数、1回の更新で引く行数、損失の重み）と報酬のスケールの固定値を変えると、LunarLanderの立ち上がりの早さと2Mの水準はどう変わるか。測ったのは既定値と0.015だけである（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、解釈の限界と残る問い）？
- 報酬が密で収益が正の局が早くから出るLunarLanderでの効き方は、まれな高収益の局を忘れない使い方（Montezumaなど）にも当てはまるか（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、解釈の限界と残る問い）？

## 撤回・更新

- 2026-12-04: 「Replay 本体の行の SAIL項は 0」→「記憶専用の `td.mode = sail` では本体の行の SAIL項は 0。全行の SAIL項を有効にすると、本体の行と `td.mode = plain` の記憶の行に同じ項が掛かる」（出典: [設計216](../../../design/216_top_episode_memory.jp.md)、§2）。
- 2026-12-02: 設定例とログの照合が実装待ちという記述を更新した。設計216には検証で得たログの例と速度の再測定がある（出典: [設計216](../../../design/216_top_episode_memory.jp.md)、§5）。
- 2026-11-29: 「RFD0201 の上位エピソードの記憶は、保存・復元も受け持つ」→「checkpoint には保存しない。延長の Run では空から始まる」（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D15）。
- 2026-11-29: 「順位と割引収益は外的報酬だけで計算し、価値の分解が無効なら構築時に止める」→「内的報酬の無い構成と、価値を分解した構成で使える。内的報酬を足して 1 本の Q で学ぶ構成では構築時に止める」（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D13）。
- 2026-11-29: 「Replay から新しい部品 `TopEpisodeStore` へ写す」→「2 つ目の Replay として作る上位エピソード記憶の lane へ写し、混ぜる包みが Replay 本体の束と 1 つにつなぐ」（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D5・D6）。
- 2026-11-29: 「anet の 2 つの暫定 RFD は、どちらも『エピソード記憶』と書く」→「RFD0201 は『上位エピソード記憶』と書く」（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D18）。

## 関連

- [LunarLander](../subjects/lunarlander.md)。
- [Munchausen RL](munchausen.md)。
- 仕組み: [216 上位エピソード記憶の TD・下限・margin 損失](../../../design/216_top_episode_memory.jp.md) §2「どの損失で学ぶか」。
- [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)。
- [SAIL項を Replay の全行に掛ける RFD](../../../memo/0217_sail_term_on_all_replay_rows_10rfd.md)。
