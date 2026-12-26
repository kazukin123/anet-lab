---
title: LunarLander
page_kind: 題材
aliases:
  - LunarLander
  - ll
  - ホバリング
description: 同条件の 3 seed では、ホバリングを抜ける時期に QR と IQN で明確な差はなかった。持続的に T180 に達したのは QR が 1 本、IQN が 3 本だった。
updated: 2026-12-07
---
# LunarLander

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [題材](../../index.md#題材)

## 今の結論

同条件の 3 seed では、ホバリングを抜ける時期に QR と IQN で明確な差はなかった。持続的に T180 に達したのは QR が 1 本、IQN が 3 本だった。
TempoRL の学習中の繰り返しと評価時のスキップは分けて比べている。学習中の設定が同じでも、評価で行動を繰り返すかによって成績が変わる。
padへの接触で着陸とする編集したEnvでは、上位エピソード記憶を使うと（margin 0.1の群を除く）、Munchausenの有無によらず記憶なしより早く立ち上がった。Munchausenありで記憶を使わない群には時間切れの打ち切りの局が多く残り、Munchausenと全行のSAIL項の組は、項の下側を−1に切るとそれより低く、0に切ると上回った。
同じEnvで、同じ設定の3 seedが日と機械をまたいで範囲が離れることがあり、3 seedの範囲の差だけでは言い切れない。
同じEnvでMunchausenなし・報酬のスケール固定の構成にRND（β 0.1）を混ぜると、bonusが2Mまで残り、TempoRLの有無によらず成績が下がった。RNDなしでは、TempoRLの有無は同じ帯だった。

## 分かっていること

### anet の知見

- Trainの繰り返しの時期と長さを変えた4群×3seed×2M（分離×合算、J=4）で、UQE τ0.25のsingleの報酬は、Run全体の平均が基準129.9・一様乱択127.6・50万まで121.0・warmupだけ79.8、1.5〜2Mが211.0・199.1・195.2・182.5だった。warmupだけの0.25〜0.5Mは78.1／−37.2／15.6で、基準の112.6／147.4／89.9と範囲が離れ、局の長さは673対155だった。50万までと一様乱択は基準と範囲が重なり、Greedyの1.5〜2Mは基準より高い向きだった（singleが211.1・203.1対200.7、fullが209.7・208.8対200.5）（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ1〜3・報酬・ホバリングの抜け出し。Run: `run_20261105-025614_ll_tw_base_s1` / `run_20261105-012413_ll_tw_wu_s1` / `run_20261105-022454_ll_tw_e05_s1` / `run_20261105-005313_ll_tw_uni_s1`ほか同記録の12本）。
- これまでの比較と合わせると、LunarLanderの得は序盤のTrainの繰り返しで説明できる。学習した長さ、0.5Mより後の繰り返し、補助の勾配（分離×遮断の1.5M〜は209 [176〜231]、分離×合算は209 [189〜228]）、評価時の繰り返しは、それぞれ無くても基準と同じ帯だった。同時に外した組み合わせは測っていない（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ4、[0098_temporl_skip_policy_10rfd.md](../../../memo/0098_temporl_skip_policy_10rfd.md)、§7「段 2 の結果」）。
- 基準のTrainのスキップ長は序盤にほぼ一様で、0〜0.5Mの長さ1の割合は0.20〜0.27、長さ4は0.22〜0.31、平均の長さは2.41〜2.69だった。1.5〜2Mでは長さ1が0.40〜0.43、平均の長さが2.10〜2.15になった（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ3・繰り返しと教材）。
- 基準の同じRunのfullとsingleは立ち上がりでも同じ帯で、0.25〜0.5Mはsingle 112.6／147.4／89.9、full 34.6／109.4／118.6だった（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ5）。
- warmupだけの群と繰り返しの無い過去の群の差は確定していない。Run全体の範囲45.3〜115.9は、スキップなし−6.8〜68.4、k=1対照−32.78〜50.35、STOP対照18.20〜102.58と重なる（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ6・比較に使った過去のRun）。
- 基準と同じ学習設定の過去9本のfullはRun全体が112.5〜143.4、1.5〜2Mが188.6〜228.5で、一様乱択と50万までのfullはこの中に収まった。ただし12本は独立ではなく、基準のs3は10/28のs3と312点すべて一致した（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、比較に使った過去のRun）。
- 行動固定なしのSingle行動変化窓（`t104r1_ac`）は3seedのAUCが73.04／62.65／18.08で、無効（`t104r1_off`）の64.93／4.50／−6.83を同seedで上回った。ただしRFDの範囲による「上回る」は満たさず、終盤平均は156.45対161.83だった。通常TempoRLは平均138.43で、Single全群より高かった（出典: [Singleの7群比較](../../../experiments/default-dqn/lunarlander/2026-10-29_temporl-auxiliary-only-stage1.md)、現時点のまとめ・AUC・立ち上がりと終盤。Run: `run_20261029-154259_t104r1_ac_s1`ほか同記録の21本）。
- LunarLander の決定的な比較で、補助損失を変えた場合と、乱数列・target 計算を分けた場合の双方で Q 側の一致を確かめた。 → 詳しくは [行動の時間尺度](../methods/temporal_abstraction.md)（出典: [STOP×Single と無効の bit 比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-stop-single-bit-compare.md)、現時点のまとめ・解釈の限界と残る問い）。
- STOP対照（`t104r1_ctl`）も同seedの無効を3本ともAUCで改善し、平均57.25だったが、この差は無効の別の標本どうしの偶然である（上の項目）。行動変化窓mergeとの優劣はseedで揃わず、補助勾配が改善を生むことは特定できなかった。k=1対照の平均は16.55で、無効を上回る得を再現しなかった。終了窓＋splitの終盤平均は179.99だったが、AUCは−24.37〜78.15と広く、終了窓mergeと同じ帯だった（出典: [Singleの7群比較](../../../experiments/default-dqn/lunarlander/2026-10-29_temporl-auxiliary-only-stage1.md)、現時点のまとめ・対照・教材と解釈の限界。Run: `run_20261029-162638_t104r1_ctl_s1` / `run_20261029-230213_t104r1_spl_s3`ほか同記録）。
- 分離×合算（J=4）と無効の2M終了checkpointを評価専用Runで各条件1,600局（400局×4 session）比べると、報酬の3seed平均はUQE τ0.25がfull 215.06・single 214.93・無効168.00、Greedyがfull 214.94・single 215.96・無効167.19だった。同じ重みのsingle−fullは−1.14〜+2.97で符号が揃わず、sessionの範囲も重なった。合算のfull・singleは3seedとも同じ番号の無効の最大より最小が高かった。Greedyの局の長さの平均はfull 158.2、single 176.6、無効314.2 stepだった。singleと無効はどちらも毎step判断するので、この差は評価時の行動の選び方ではなく学習済みの重みの差である（出典: [Singleの7群比較](../../../experiments/default-dqn/lunarlander/2026-10-29_temporl-auxiliary-only-stage1.md)、現時点のまとめ7・同じ重みのfullとsingleの評価。Run: `run_20261104-233950_ll_ev_mrg_s1` / `run_20261104-234427_ll_ev_off_s1`ほか同節の6本）。
- RNDの内的報酬（β 0.1、`clipped`・`whiten`）を分離×合算の構成に混ぜた3 seed×2Mでは、UQE full（`21_eval/02_policy_reward`）のRun全体が114.5／129.2／109.9、1.5〜2Mが210.7／225.5／181.1で、RNDなしの基準9本（117.4〜144.0、188.6〜225.7）と同じ帯だった。bonusは採点5〜10万件で消えた（出典: [RNDの害の確認とpredictorの周期リセット](../../../experiments/default-dqn/lunarlander/2026-11-08_rnd-harm-check-and-predictor-reset.md)、現時点のまとめ1・2・報酬。Run: `run_20261108-061056_ll_rnd_s1`ほか同記録の3本）。
- predictorを採点50,000件ごとに初期化する暫定の機構を足した3 seed×2Mでは、UQE fullの1.5〜2Mが183.7／196.8／213.5で同じ帯だった。seed 2は0.78〜0.9Mに崩れ、−1,000未満の局が8つ出た。完走した2MのLunarLander 89本で、0.5〜1.5Mにこれが3つ以上あるのはこのRunだけだった。局の長さのRun全体は268／329／233で、RNDだけの192〜225より長かった（出典: [RNDの害の確認とpredictorの周期リセット](../../../experiments/default-dqn/lunarlander/2026-11-08_rnd-harm-check-and-predictor-reset.md)、現時点のまとめ4〜6・seed 2の崩れ・学習側の指標と局の長さ。Run: `run_20261108-133857_ll_rnd_rs50k_s2`ほか同記録の3本）。
- matched 3-seedのQR/IQN比較ではホバリング離脱の早さに明確な差はなく、離脱後のT180到達と終盤rewardはIQNが有利な可能性を示した。（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ3・9・10）。
- RB満杯付近の変化はcapacity半減で前へ動き、IQN固有より経験分布切替が有力だった。current N削減によるloss低下は集約尺度も変えるため、過学習改善と断定できない。（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ5〜8）。
- LunarLanderEnv の観測（既存 8 次元）には風・乱流が含まれず POMDP で、エージェントはフレームスタック（stack_count=4）の速度履歴の差分から風を推すしかない。速度差分には自機エンジンの推力も混ざる（出典: [0032_lunarlander_obs_include_action_10rfd.md](../../../memo/done/0032_lunarlander_obs_include_action_10rfd.md)、Context（背景・目的）・確定した設計判断2）。
- NoisyNetの9 Runは有限値で完走したが、3 seedの成績差はseedの幅内だった。σと行動変化率は学習中に縮み、探索置換でホバリング離脱が遅くなったとは言えなかった。（出典: [2026-10-06_noisynet.md](../../../experiments/default-dqn/lunarlander/2026-10-06_noisynet.md)、現時点のまとめ。Run: run_20261006-233023_ll_qr_off_s1 / run_20261006-233110_ll_qr_nzadd_s1）。
- IQNについて: learner update、eval、full distribution表示、finiteなloss/Q/gradを確認した（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- QR対IQNについて: matched 3-seed A/Bで`T50`は重なった。持続的`T180`到達はQR 1/3対IQN 3/3、終盤policy reward平均は144.3対186.0だった（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- update_warmup_steps=38,400について: QR/IQNの正式比較で一致させた値。LunarLanderの最適値とはみなさず、warmup探索は継続する（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- IQN learner N=32, M=32について: QR 32 quantilesとpair数を揃えやすく、3 seedで学習成立と終盤の健全性を確認した（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- IQN learner N=32, M=64について: `N=64, M=64`よりraw loss/gradを抑え、単一Runでは良好。ただしtarget計算量が多い（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- IQN learner N=32, M=8について: 単一Runで終盤が不安定。論文上の一般傾向だけでLunarLanderへ採用しない（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- UQE個別調整について: tau end、tail mean、epsilon floor、optimistic targetの単発probeでは一貫した改善を確認できなかった（出典: [2026-08-08_iqn.md](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- NoisyNet（V/A ストリームの FC と Head の射影）について: QR の matched 3-seed で、spatial UQE への上乗せも ε の置き換えも、1.5M〜2.0M の policy reward 平均（134.0 / 127.3）が OFF（145.1）の seed の幅（96.6〜199.4）に収まった。σ と probe の指標は学習とともに縮んだ（出典: [2026-10-06_noisynet.md](../../../experiments/default-dqn/lunarlander/2026-10-06_noisynet.md)、現時点のまとめ・対応する探索ブロック）。
- TempoRL（スキップ、J=4）について: IQN＋Munchausen の 3 seed・2M で、評価 policy 報酬の Run 全体の平均は無効 21、分離×遮断 122、分離×合算 137、包含×遮断 96。分離×合算は 3 seed とも約 1.0〜1.1M で評価の EMA が 200 に届いた（無効は 3 seed 中 1 seed だけ）。これを受けて 2026-10-26 から LunarLander の既定を有効（分離×合算）にし、無効の Run は CLI で `run.$=run.@munch` を渡す（出典: [0098_temporl_skip_policy_10rfd.md](../../../memo/0098_temporl_skip_policy_10rfd.md)、§7「段 2 の結果」・§6 の 21）。
- TempoRL 第二弾の段 2 について: 合算の基準に対して分割・`kmax`・学習側のスキップ長の ε-greedy を同じビルドの 3 seed・2M で比べ、評価 policy 報酬の Run 全体の平均は合算 135／113／125、分割 148／133／98、`kmax` 141／135／134、ε-greedy 150／104／84。3 腕とも基準以上だが上回る腕は無く、LunarLander の既定は据え置き。基準は `[greedy]` session を足した分、10/26 の同 seed の Run（131／143／138）と値が違う（出典: [2026-10-28_temporl-split-kmax-epsilon.md](../../../experiments/default-dqn/lunarlander/2026-10-28_temporl-split-kmax-epsilon.md)、現時点のまとめ 1・5・探索ブロック 01・02。Run: run_20261028-131118_t103_ll_mrg_s1 ほか 11 本）。
- LunarLander は低い実験コストを利用して、IQN・UQE・Replay や learner の τ 本数の動作確認、仮説生成、回帰確認に使う。DropMerge の採否はその環境の Run で判断する（出典: [DefaultDQNAgent / LunarLander 実験記録](../../../experiments/default-dqn/lunarlander/README.md)、探索環境としての位置付け）。
- current τ の本数を減らしたときの loss や勾配の低下には、IQN loss の集約方法も効く。 → 詳しくは[τ配置とIQN比較](../methods/tau_sampling.md)。（出典: [IQN導入とQR比較の探索履歴](../../../experiments/default-dqn/lunarlander/2026-08-08_iqn.md)、現時点のまとめ。Run: `run_20260809-010602_ll_iqn_ctau32`）。
- 合算条件の再実行を含めると通常のばらつきが広く、kmax 条件の優位とは判定できなかった。 → 詳しくは[評価と比較の条件](../measurement/evaluation.md)。（出典: [TempoRL 第二弾の段 2（分割・k_max の重み・スキップ長の ε-greedy）、LunarLander 探索履歴](../../../experiments/default-dqn/lunarlander/2026-10-28_temporl-split-kmax-epsilon.md)、現時点のまとめ。Run: `run_20261028-131118_t103_ll_mrg_s1`・`run_20261028-135410_t103_ll_kmx_s1`）。
- predictor の周期リセットで bonus は持続したが、終盤評価の改善は確認できなかった。 → 詳しくは[内的報酬による探索の比較](../methods/intrinsic_novelty.md)。（出典: [RNDの害の確認とpredictorの周期リセット](../../../experiments/default-dqn/lunarlander/2026-11-08_rnd-harm-check-and-predictor-reset.md)、現時点のまとめ。Run: `run_20261108-061056_ll_rnd_s1`・`run_20261108-125542_ll_rnd_rs50k_s1`）。
- 小型 MLP の DQN 更新では AdamW のカーネル起動負荷が測定された。 → 詳しくは [計測の負荷と比較条件](../measurement/diagnostic_cost.md)（出典: [RFD0011](../../../memo/done/0011_fused_adamw_10rfd.md)、Context（背景・目的））。
- 0.5M まで基準と同じ設定の群は、full の点が s1・s3 で 501,248 exp step の直前まで基準と全点一致し、s2 は 14,848 exp step から違った。single の点は s1 が 130,048 exp step から違い、理由は確かめていない（出典: [2026-11-05_temporl-train-repeat-timing.md](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、解釈の限界と残る問い）。
- `ll_tw_base_s3`（2026-11-05。TempoRLのTrainの繰り返しの時期と長さの比較）の実効設定では、LunarLander の `update_warmup_steps` は 8,192 で、最初の学習は 8,448 exp step だった（出典: [2026-11-05_temporl-train-repeat-timing.md](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、条件と判定方法・Runと実効config；[run_20261105-061647_ll_tw_base_s3.txt](../../../experiments/default-dqn/lunarlander/config/run_20261105-061647_ll_tw_base_s3.txt)、`DefaultDQNAgent.learner.update_warmup_steps = 8,192`）。
- 起伏0.25・`contact_mode=pad`・`landing_detection_mode=contact`（両足がpadに触れた時点で着陸として局が終わる）のEnvで、IQN・TempoRL分離×合算・3 seed×2Mの場合、Munchausenありで上位エピソード記憶を使わない群には、時間切れ（1,000 step）の打ち切りで終わる局が残った。UQE fullの1,000 stepの局は1.5〜2Mの78点のうち、Munchausenあり・動的なスケールが46／33／26、Munchausenあり・固定のスケールが47／15／36、Munchausenなし（Double DQN有効）・固定のスケールが2／10／4だった。1.5〜2MのUQE fullは、Munchausenあり・固定の127.0〜171.7に対し、なしは182.9〜206.4で範囲が重ならない。Munchausenありの6本のうち4本は、2MまでにUQE fullのEMAが180に届かなかった。Munchausenのprofile（`run.@munch`）はDouble DQNも切るので、どちらによる差かは分けていない（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ3・局の長さと打ち切り。Run: `run_20261130-011834_silx_mh_fix_s1` / `run_20261130-020021_silx_fix_s1`ほか同記録の12本）。
- 同じEnvと条件で、Munchausenありでも上位エピソード記憶の`td`なら、Munchausenなしの`td`と同じ帯に入った。1.5〜2MのUQE fullはMunchausenありの`td`が205.7〜211.5で、Munchausenありの`none`（127.0〜171.7）と重ならず、Munchausenなしの`td`（205.9〜207.1）と重なる。Greedyも重なる（205.8〜211.8と207.9〜216.7）。Munchausenありの`td`の`37_agent_qtd/17_q_gap`は0.30〜0.32で、Munchausenありの`none`（0.28〜0.55）と同じ水準にあり、Munchausenなしの群（0.042〜0.066）より大きかった（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ4・学習側の指標。Run: `run_20261130-014322_silx_mh_td_s1` / `run_20261130-025117_silx_td_s1`ほか同記録の9本）。
- 同じEnvでは、既定の構成（Munchausenあり・動的なスケール、上位エピソード記憶なし）の1.5〜2MのUQE fullが127.2〜150.0で、Envを編集する前の基準9本（188.6〜225.7、別の実行体）より低かった。Envが違うので参考の比較である（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ8。Run: `run_20261130-005354_silx_mh_dyn_s1`ほか同記録の3本）。
- 同じEnvと構成の19群×3 seed×2M（2026-12-05〜06、報酬のスケールは固定0.015）では、Munchausenあり（Double DQN無効）でも、上位エピソード記憶を使う5群（記憶の行のTD、下限、記憶の行のSAIL項、TDとmargin 0.1、TDと下限）は記憶なしの群より早く立ち上がった。Run全体のUQE fullは、記憶なしの6本（11/30の3本を含む）が70.0〜89.7、5群の15本が114.2〜164.1だった。UQE fullのEMAが180に届いたのは、記憶なしが6本中2本（1.62M、1.85M）、5群は15本すべてで0.61〜1.44Mだった（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ3・立ち上がりの時期。Run: `run_20261205-234641_L07_ll_b_s1` / `run_20261206-001152_L08_ll_c_s1`ほか同記録の計18本）。
- 同じ比較で、MunchausenとReplayの全行のSAIL項（α 0.9、[−1, 1]）の組（Wm）は、3 seedとも記憶なしのMunchausen（B）より低かった。Run全体のUQE fullはWmが12.8〜44.5で、Bの6本（70.0〜89.7）と25.5離れた。1.5〜2MのUQE fullはWmが82.5〜135.0、Bの6本が127.0〜187.7で重なった。EMAが150に届いたのはWm s2の1.54Mだけで、1.5〜2MのUQE fullの78点のうち1,000 stepの局は23／9／14だった。全行の項の平均（`37_agent_qtd/51_sail_bonus`、1.5〜2M）はWmが−0.218〜−0.195で、Munchausenなしで全行の項だけの群（0.017〜0.022）と符号が逆だった。`17_q_gap`は1.295〜1.312だった。Wmのlogには、2つの目標の項がどちらもGreedyでない行動を減点するというWARNが1行ずつ出た（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ6・7・条件と判定方法・局の長さと打ち切り。Run: `run_20261206-013219_L12_ll_wm_s1` / `run_20261205-234641_L07_ll_b_s1`ほか同記録の計6本）。
- 同じ比較で、Munchausenありでも、記憶の行に下限と記憶の行のSAIL項が効いた行の割合は、なしの群の半分を下回らなかった。1.5〜2Mの`38_agent_top_episode/03_lb_active`は、下限だけの群がMunchausenなし0.349〜0.430・あり0.392〜0.434、TDと下限の群がなし0.592〜0.628・あり0.506〜0.661だった。`07_sail_active`は、記憶の行のSAIL項の群がなし0.374〜0.440・あり0.413〜0.474だった。下限とMunchausenの組の損失（`38_agent_loss/01_loss`）は0.0667〜0.0846で、なしの0.0596〜0.0723と同じ帯だった。勾配のノルム（`37_agent_qtd/21_grad_norm`）は0.712〜0.754と0.615〜0.711だった（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ10・11。Run: `run_20261206-003157_L09_ll_em_s1` / `run_20261205-215827_L02_ll_e_s1`ほか同記録の計18本）。
- 同じEnvと構成で、MunchausenとReplayの全行のSAIL項の組の、項の下側を0に切った群（Wm0、2026-12-07）は崩れなかった。Run全体のUQE fullはWm0が112.5〜138.5で、下側を−1に切るWm（12.8〜44.5）と68.0、記憶なしのMunchausen（B）の6本（70.0〜89.7）と22.8離れた。1.5〜2MのUQE fullはWm0が208.6〜212.5で、Bの6本（127.0〜187.7）と20.9離れた。EMAが180に届いたのは、Wm0が3本とも（0.98〜1.49M）、Bが6本中2本（1.62M、1.85M）だった。1.5〜2Mの1,000 stepの局は、Wm0が0／0／0、Wmが23／9／14、Bが34／10／40だった。`17_q_gap`はWm0が0.247〜0.257で、Bの0.241〜0.407と重なり、Wmの1.295〜1.312より小さい。全行の項の平均（`37_agent_qtd/51_sail_bonus`、Run全体）はWm0が0.040〜0.043で、Wmの−0.276〜−0.253と符号が逆だった。Munchausenなしで全行の項だけのW（seed 4〜6を含む6本）とは、Run全体のUQE full（135.0〜165.7）と1.5〜2M（205.6〜211.1）が重なり、EMA 180はWの0.73〜0.91Mと0.07M離れた（Wm0が遅い）。Wmで出たMunchausenと負の`clip_min`のWARNは、Wm0では出なかった（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ12・4段目の条件・4段目の報酬・4段目の全行のSAIL項。Run: `run_20261207-111443_L58_ll_wm0_s1` / `run_20261206-013219_L12_ll_wm_s1`ほか同記録の計15本）。
- 同じ比較で、WFにMunchausen（Double DQNは無効）を戻して全行の項の下側を0に切った群（WFm0）は、WF・Fm（Munchausenと記憶の行のTDと下限）と同じ帯だった。Run全体のUQE fullは、WFm0が128.0〜168.0、WFの6本が147.1〜182.4、Fmが135.2〜148.3で、1.5〜2MはWFm0が203.5〜212.4だった。EMAが180に届いたのは、WFm0が0.62〜0.87M、WFの6本が0.39〜0.77M、Fmが0.81〜1.30Mだった。記憶なしのWm0とは、Run全体のUQE fullが重なり、EMA 180が0.11M離れた（WFm0が早い）。全行の項の平均（1.5〜2M）は0.030〜0.031で、割引収益が分かる行のうち項が効いた行の割合は0.227〜0.237だった（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ13・4段目の報酬・4段目の全行のSAIL項。Run: `run_20261207-120038_L61_ll_wfm0_s1` / `run_20261206-162811_L38_ll_fm_s1`ほか同記録の計12本）。
- 同じEnvで、上位エピソード記憶を使う群は使わない群より早く立ち上がり、2Mの水準で範囲が離れたのは一部の群だけだった → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md)（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ1・2）。
- 同じEnvで、報酬のスケールを固定した影響は見えなかった → 詳しくは [報酬尺度と割引率](../methods/reward_scale_discount.md)（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ5）。
- 同じ設定・同じseedを別の実行体で流した2本は、この記録のseed 1と同じ向きだった → 詳しくは [評価と比較の条件](../measurement/evaluation.md)（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、前夜の同じ設定の2本）。
- 同じEnvの19群の比較で、margin 0.1の群を除く上位エピソード記憶の群と、Replayの全行にSAIL項を足した記憶なしの群は、記憶なしの群より早く立ち上がった。記憶と全行のSAIL項を重ねても、立ち上がりは記憶だけの群と重なった → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md)（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ2・4・5）。
- 同じ比較で、全行のSAIL項とmargin 0.1は行動価値の差を広げ、margin 0.1は記憶の行動をほぼいつもQの最大にした → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md)（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ7〜9）。
- 同じ設定の群が、日と機械を変えた3 seedどうしで範囲が離れた → 詳しくは [評価と比較の条件](../measurement/evaluation.md)（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ1）。
- 同じEnvで、記憶の行のTD・下限・全行のSAIL項を重ねた組と、記憶の行のTDだけ・全行の項だけの組は、seedを6本にしても同じ帯で、記憶の設定を1つずつ変えた5通りもその組と同じ帯だった → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md)（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ14・15）。
- 同じ3群のseed 4〜6は、3群ともseed 1〜3より平均が高かった → 詳しくは [評価と比較の条件](../measurement/evaluation.md)（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、4段目の解釈の限界）。
- 同じEnvでMunchausenなし・報酬のスケール固定の構成にRNDを混ぜると、TempoRLなしでは中盤に崩れてRun全体が下がり、TempoRLありでは終盤まで戻らず、bonusは2Mまで消えなかった → 詳しくは [内的報酬による探索の比較](../methods/intrinsic_novelty.md)（出典: [RNDとTempoRLの2×2](../../../experiments/default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2.md)、現時点のまとめ2〜6）。
- 同じ構成で、RNDなしではTempoRLの有無は同じ帯だった → 詳しくは [行動の時間尺度](../methods/temporal_abstraction.md)（出典: [RNDとTempoRLの2×2](../../../experiments/default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2.md)、現時点のまとめ1）。

### 外の事例

なし

## 横断的知見

なし

## 見立て

なし

## 分かっていないこと

- Single行動変化窓（補助のlossの勾配を共有部へ返す）は、無効と別の分布か（出典: [STOP×Singleと無効のbit比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-stop-single-bit-compare.md)、解釈の限界と残る問い）。
- 無効の局が長いのはなぜか（出典: [Singleの7群比較](../../../experiments/default-dqn/lunarlander/2026-10-29_temporl-auxiliary-only-stage1.md)、同じ重みのfullとsingleの評価の解釈の限界）。
- Trainの繰り返しが効く経路は、訪れる状態が広がることか、TDの学習がしやすくなることか。繰り返す期間は8,192と500,000のあいだのどこまで短くできるか。補助の勾配を止め、長さを無作為にし、繰り返しを序盤だけにする組み合わせでも基準と同じ帯か（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、解釈の限界と残る問い）。
- RND（β 0.1）を混ぜたとき、2026-11-08の構成（Munchausenあり・Double DQNなし、動的なスケール、編集前のEnv）ではbonusが早く消えて基準と同じ帯で、2026-12-07の構成（Munchausenなし・Double DQNあり、固定のスケール、padへの接触で着陸とするEnv）ではbonusが2Mまで残って成績が下がったのは、どの違いによるか（出典: [RNDの害の確認とpredictorの周期リセット](../../../experiments/default-dqn/lunarlander/2026-11-08_rnd-harm-check-and-predictor-reset.md)、現時点のまとめ1・2；[RNDとTempoRLの2×2](../../../experiments/default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2.md)、2026-11-08の記録との条件の差・解釈の限界と残る問い）？
- padへの接触で着陸とするEnvで、Munchausenありで上位エピソード記憶を使わない群は、2Mより長く回すとMunchausenなしの群に追いつくか。終盤にEMAが180を超えた本もある（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、解釈の限界と残る問い）？
- 着陸の判定がnot_awake（Envの編集前）のとき、上位エピソード記憶はどう効くか（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、解釈の限界と残る問い）？
- padへの接触で着陸とするEnvで、Munchausenありで上位エピソード記憶を使わない群（B）は、なしの群（D）より2Mの水準で低いか。2026-11-30の3本どうしでは、1.5〜2MのUQE fullが127.0〜171.7と182.9〜206.4で範囲が離れた。2026-12-05の3本は142.8／187.7／139.1と148.3／204.6／203.7で、6本どうしでは重なった。1.5〜2Mの1,000 stepの局も、2026-12-05のDのseed 1は78点中37あった（2026-11-30のDは2〜10）（出典: [上位エピソード記憶のモードとMunchausenの組み合わせ](../../../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md)、現時点のまとめ3；[上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、UQE full（主指標）・局の長さと打ち切り）？
- Munchausenなしで全行のSAIL項の下側を0に切ると、下側を−1に切るW・WFと比べてどうか。測ったのはMunchausenありで0に切る形だけである（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、4段目の解釈の限界）？

## 撤回・更新

- 2026-12-07: 「Munchausenと全行のSAIL項を組むとき、全行の項の下側を0に切れば、記憶なしのMunchausenより低くなるのは避けられるか」→「避けられた。下側を0に切ったWm0は、Run全体のUQE fullがBの6本と22.8、1.5〜2Mが20.9離れて上回った」。今の結論の「Munchausenと全行のSAIL項の組はそれより低かった」も、下側を−1に切る形に限定した（出典: [上位エピソード記憶の行の損失の形と全行のSAIL項](../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md)、現時点のまとめ12）。
- 2026-12-07: 「bonusが続く状態の内的報酬を混ぜたとき、成績は落ちるか」→「Munchausenなし・報酬のスケール固定・padへの接触で着陸とするEnvの構成では、bonusが2Mまで残り、TempoRLなしは0.5〜1Mに崩れてRun全体がRNDなしと25.9離れ、TempoRLありは1.5〜2MがRNDなしと15.5離れた」（出典: [RNDとTempoRLの2×2](../../../experiments/default-dqn/lunarlander/2026-12-07_rnd-temporl-2x2.md)、現時点のまとめ2〜4）。

- 2026-11-06: 「STOPでも立ち上がりが改善し、原因は分からない」→「STOP×Singleは決定的モードのseed 1で乱数とtargetのforwardを分けると無効と全点一致し、無効の別の標本だった。改善に見えた差は偶然である」（出典: [STOP×Singleと無効のbit比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-stop-single-bit-compare.md)、現時点のまとめ1〜4）。
- 2026-11-05: 「通常TempoRLと無効の重みの差を作ったのが、学習中の繰り返しか、補助のlossか、その組み合わせかは分からない」→「序盤のTrainの繰り返しで説明できる。warmupの間だけでは足りず、学習した長さ、0.5Mより後の繰り返し、補助の勾配、評価時の繰り返しは、それぞれ無くても基準と同じ帯だった。同時に外した組み合わせは測っていない」（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ1〜4）。
- 2026-11-05: 「立ち上がりの速さの差が同じ重みの評価でどう分かれるかは分からない」→「基準の同じRunのfullとsingleは立ち上がりでも同じ帯だった」（出典: [Trainの繰り返しの時期と長さの比較](../../../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md)、現時点のまとめ5）。

## 関連

- [上位エピソードの長さと抽選行の割合についての見立て](../methods/self_imitation.md#見立て)。
- [全行のSAIL項のMontezumaとの共通点](../methods/self_imitation.md#横断的知見)。

- [atari](atari.md)。
- [evaluation](../measurement/evaluation.md)。
- [内的報酬による探索の比較](../methods/intrinsic_novelty.md)。
- [campaignにない独自の分析](../../../experiments/default-dqn/lunarlander/README.md#独自の分析)。
- [temporal_abstraction](../methods/temporal_abstraction.md#見立て)（TempoRL の得と最大スキップ長の見立て）。
- [noisynet](../methods/noisynet.md#見立て)（ε ラダーの置き換えとノイズの残り方の見立て）。
- [temporal_abstraction](../methods/temporal_abstraction.md#横断的知見)（TempoRL の得と損の出どころを題材で比べた横断的知見）。
- [intrinsic_novelty](../methods/intrinsic_novelty.md#横断的知見)（内的報酬が消える・下がる局面の並べ）。
- [自己模倣による価値学習](../methods/self_imitation.md)。
- [Munchausen RL](../methods/munchausen.md)。
