---
title: DropMerge
page_kind: 題材
aliases:
  - DropMerge
  - dm
  - Suika
  - NEET
description: IQNとQR51の順位はUQE評価とGreedy評価で逆転した。NoisyNetへの探索置換はNEETを抑えたが、batch増加の学習側の上乗せの大部分はノイズ感度の差だった。TempoRLのscratch（分離×合算、1本）はGreedyで無効の対照の下で、新ビルドの対照は旧ビルドより30M以降に低いが、決定的モードでは新旧のexeの学習系列が30Mまで一致した。
updated: 2026-12-13
---
# DropMerge

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [題材](../../index.md#題材)

## 今の結論

IQNとQR51の順位はUQE評価とGreedy評価で逆転した。NoisyNetへの探索置換はNEETを抑えたが、batch増加の学習側の上乗せの大部分はノイズ感度の差だった。NEET期にはNOOPと最善DROPの差が0付近まで潰れ、NoDropTimeoutの終局は投了ではなくNEETだった。

TempoRLのscratch（分離×合算、1本）はGreedyの評価で無効の対照を下回り、補助学習のみは10.8Mで止めるまで対照を上回った（1本）。新ビルドの対照2本は旧ビルド3本より30M以降に低かったが、決定的モードではUQEのεを揃えると新旧のexeの学習系列が30Mまで一致し、原因は特定できていない。

上位エピソード記憶と全行のSAIL項を47eのレシピに足した3群（各1本）は、どれも対照より低かった。全行のSAIL項を入れた2群だけでNoDropTimeoutの局が出て、記憶を入れた2群だけでQの最大と勾配のクリップが大きく上がった。

## 分かっていること

### anet の知見

- TempoRL（分離×合算、J=10、scratch、seed 1、61Mで閉じた）のGreedyの50・55・60Mの3回平均（full / single）は1,033 / 1,145で、同じseedの無効の対照は1,233 / 1,242だった。maxrankの平均は9.75 / 9.85対10.05 / 10.06。fullの対照との差は10〜20Mの−30%から50〜60Mの−16%へ縮んだ。評価専用RunのEval1は721で、Greedyの1,099より低かった（対照はEval1とGreedyがほぼ同じ）（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ1・2・4、探索ブロック02。Run: run_20261101-015439_dmfb_47a_scr_skmrg / run_20261101-081421_dmfb_47b_scr_ctl）。
- TempoRLの補助学習のみ（1本、10.8Mで止めた）のEval3は6Mまで対照と同じ帯で、8〜10Mは963（対照703、744）、10MのGreedyは1,069（対照733、768）だった。DropMergeの判断の予算（50M）には届いていない（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ5・探索ブロック03。Run: run_20261102-080236_dmfb_47f_aux_mrg）。
- nzrepのレシピの対照で、新ビルド（11/01）2本のEval3の40〜50Mは1,158、1,254、旧ビルド3本（10/15のexeを11/02に走らせた47dを含む）は1,422、1,450、1,476だった。20〜30Mまでは重なり、30M以降に分かれた。100Mの評価専用Runは47bがnzrepの−8〜−10%だった。実効設定で学習に効く差はUQEのε（旧は全lane 1e-4、新は0）だけである（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ6・9、探索ブロック04。Run: run_20261008-015339_dmfb_21_nzrep / run_20261015-204705_dmfb_40_s2 / run_20261102-032037_dmfb_47d_ctl_old / run_20261101-081421_dmfb_47b_scr_ctl / run_20261101-204458_dmfb_47c_scr_ctl_s2）。
- 同じ対照で、Qの最大（実空間）は旧3本が30〜50Mで8.3〜9.0に上がり、新2本は40〜50Mで6.3〜6.5だった。47bは70〜80Mで8.1に届き、そのときバッチの優先度の平均・loss・replayの指標も旧の30〜50Mの値の範囲に入った（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ7・探索ブロック04）。
- 決定的モード・評価オフで、UQEのεを1e-4に揃えた10/15のexeと11/01のexeの学習系列は、30Mまで7指標（lossは117,086点）の全点が値まで同じだった（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ8・探索ブロック05。Run: run_20261102-091611_rg_e0L / run_20261102-114539_rg_e7L）。
- 特徴ノルム・Q側の勾配ノルム・序盤の次状態のエントロピーの水準はビルドではなくseedで揃い、40〜50Mまでseed 1の2本がseed 2の2本より低いままで、Eval3の新旧の差とは対応しなかった（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ10・探索ブロック04）。
- 成熟checkpointでB512/RR2が有利という初期判断は、後の長期評価で弱められた。1窓の比較を長期の普遍的優位とは扱わない。（出典: [2026-07-27_longrun-batch-replay.md](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、現時点のまとめ11・探索ブロック07）。
- random tau IQNとQR51の初期100M比較ではQRが上だったが、各1 Runであり最終汎化の優劣は確定していない。層化とantitheticは後の複製でrandomより良い傾向を示した。（出典: [2026-08-09_iqn.md](../../../experiments/default-dqn/dropmerge/2026-08-09_iqn.md)、現時点のまとめ。Run: run_20260811-113930_dm_iqn32-b256-rr100 / run_20260812-003400_dm_qr51-b256-rr100）。
- IQNがQR51に負けるという判断はUQE評価との相互作用で、Greedyでは順位が変わった。Munchausenはこの系列で改善を示したが、AtariのReLUなどはそのまま持ち込めなかった。（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ）。
- εラダーを残してNoisyNetを足してもNEETを防げず、εをNoisyNetで置換した基準ではNEETが抑えられた。RR4の同stepの優位とRR1の実時間の優位は両立する。（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ6〜9。Run: run_20261008-015339_dmfb_21_nzrep / run_20261006-135602_dmfb_20_rr4sn）。
- batch増加による学習側の上乗せの大部分はNoisyNetへの感度差で説明され、targetネットの評価専用Runの最終差は小さかった。（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ3〜6。Run: run_20261017-185400_dmfb_42a_34a_ctl）。
- batch_size=512, replay_ratio=2.0について: 170→230Mの分岐（42D）で評価専用Runの平均点は対照と±0.5%。学習側の+0.5〜1.2%はNoisyNetの揺らぎへの感度の差だった。7月のcy07/cy08も学習中の評価は300Mの間ほぼ横ばいで、B256の枝との差は1〜3%（[勾配ノイズの機序](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md) 探索ブロック05・06・09）。scratch開始の80M RunではQバブルと条件付きNEETが発生した（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。
- batch_size=128, replay_ratio=1.25について: cy01の立ち上がりとQ / lossは安定。IQN対応後binaryのQR対照も35.59Mまで旧cy01と同水準で正常closeした（出典: [2026-07-27_longrun-batch-replay.md](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、現時点のまとめ・対応する探索ブロック）。
- batch_size=256, replay_ratio=1.0について: scratch QR51が100Mで過去B128/RR1.25 QRと同等の終盤rewardを維持し、同条件IQNより約9%高速だった。RR1によるReplay coverage低下は残る（出典: [2026-08-09_iqn.md](../../../experiments/default-dqn/dropmerge/2026-08-09_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- batch_size=512, replay_ratio=1.0について: 50→150Mの分岐（41b）で分岐直後に学習側+2.4%上がり、30〜40Mで消えた。学習中の評価は対照と同点（[勾配ノイズの機序](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md) 探索ブロック02）。100→170Mの分岐（31d・34b）の学習側+0.6〜2.0%は評価で確かめていない（[Atari からのフィードバック](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md) 探索ブロック12・14）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。
- batch_size=1024, replay_ratio=2.0について: 170→230Mの分岐（42H）で学習中の評価は分岐後20Mまでに対照より約3%高いが、40–60Mで対照が追いつき、最終の評価専用Runも+0.3%。実時間は対照の2.2倍（同 探索ブロック04・12）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。
- batch_size=1024, replay_ratio=1.0について: 計算量・実時間は対照とほぼ同じ。170→230Mの分岐（42J）で、学習中の評価は対照が40–60Mで着く水準に0–20Mで着き、最終の評価専用Run（Eval1・Eval3）も+0.9%（約2.4σ）。分岐後20〜60Mの学習中の評価は横ばいで、勾配ノイズの比も対照並みに戻った。230Mから続けると、評価専用Runは2,051→2,099（290M）→2,148（350M）と60Mごとに+2.3%伸び、230–290Mの学習中の評価はB256/RR1の系列より約1.6%高いまま同程度の傾きで伸びた。B2048はGPUメモリが溢れて1/4の速度、B4096は最初の更新で止まる（同 探索ブロック03・08・12・13・15・16）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ14・対応する探索ブロック。Run: run_20261018-225933_dmfb_42j_34a_b1024rr1 / run_20261021-001853_dmfb_45a_42j_ctl / run_20261022-132905_dmfb_46a_45a_ctl）。
- batch_size=256, replay_ratio=2.0について: 取りこぼしは29%→5.6%に減ったが、ダブルスイカ率は増えず、評価専用Runは−0.8%。重みの増え方は対照の約3倍（同 探索ブロック10・13）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。
- 学習率 7.1e-5（B256/RR1、checkpoint継続）について: 50→150Mの分岐（41c）で分岐直後に学習側+2.3%上がり、30〜40Mで消えた。学習中の評価は対照と同点（同 探索ブロック02）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。停滞区間（170→230M）の同じ腕（42B）では、学習中の評価の上乗せが60M続き（+1.2〜1.8%）、最終の評価専用Runも+1.0%（約2.5σ）でB1024/RR1と同じだった。230Mから続けた45dも評価専用Runで+1.5%伸びた。230MからのB1024/RR1にさらに学習率7.1e-5を足した腕（45b）は、online と target の食い違いが最も小さく（4.6%）なったが、評価の上積みは無かった（−0.4%）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ13・14、探索ブロック14・15。Run: run_20261019-184443_dmfb_42b_34a_lr7.1e-5 / run_20261022-011640_dmfb_45d_42b_lr71e-6 / run_20261021-071918_dmfb_45b_42j_lr71e-6）。
- Munchausen は IQN の checkpoint の評価専用 Run で評価を上げ、QR では Greedy の NEET が消えたが、UQE での利得は seed で割れた → 詳しくは [Munchausen RL](../methods/munchausen.md)（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- Munchausen の α を下げると次状態のエントロピーと NoisyNet で行動が変わる割合が上がったが、評価には差が出なかった → 詳しくは [Munchausen RL](../methods/munchausen.md)（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、探索ブロック15 探索結果・考察）。
- 学習中のActorの全laneに一定のε 0.02（B1024/RR1の230Mから）について: replayの行動のMunchausenのτ log πが約1.9倍負になり、次状態のエントロピーは0.835→0.745に下がり、Qの1位と2位の差は+12%と、方策はかえって尖った。評価専用Runは−1.3%（約3σ）。最後の2Mで終局がNoDropTimeoutに寄り、最終checkpointの評価専用Runでは86%がNoDropTimeoutで終わった。学習中の評価の60Mの平均は対照と同点圏（−0.4%）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、探索ブロック15 探索結果・考察。Run: run_20261021-172358_dmfb_45c_42j_eps0.02）。
- IQN と QR51について: 「IQNはQR51に負ける」は評価方策UQEとの相互作用で、Greedyで評価するとIQN 1,572対QR51 1,552。Munchausen入りの2 seed平均はIQN 1,784対QR51 1,671（同 探索ブロック02・04）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- ReLU（Aストリーム、τ埋め込み、main_feature末尾）について: Aストリームは50Mで差なし、全部ReLUはmain_feature末尾の90%がdormant、τ ReLUはQバブルで−30%（50M、Munchausen前の基準。同 探索ブロック03）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- target の hard 更新（C=200）について: IQN+Mでsoftの2 seedより3方策とも低く、QR+MではNoDropTimeoutが39〜58%出た（同 探索ブロック05）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- NoDropTimeout 罰 −20について: 評価専用Runの時間切れの終局が21〜62%から0〜5%へ。待ちは締切直前に落とす長考型に変わっただけで、成績は−10と同水準（同 探索ブロック06）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- ε ラダーを NoisyNet に置き換える（uqe_eps_start=0、τ ラダーは残す）について: NEETの入口はε ラダーの上端のlane。εを0にするだけだと評価専用Runで−7〜−11%、NoisyNetで置き換えると同水準に戻りNEETは0。spatial explorationを切ると−5〜−10%（同 探索ブロック08）。学習側の平均点にはNoisyNetの揺らぎへの感度が混ざる（[勾配ノイズの機序](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md) 探索ブロック06）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- n-step を増やすと、ε ラダー基準の上で長考型 NEET に入り、評価専用 Run で下がった → 詳しくは [n-step の収益](../methods/nstep_return.md)（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- replay ratio 4について: NoisyNet基準で100Mの学習中の評価が+4.1%（1 Run、Runごとのぶれの内側）。同じ実時間ではRR1の300M継続が約10%上。ε ラダーの上のRR4+SNは−11〜−16%（同 探索ブロック07・09・11）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- 共有トランク Linear_2048について: RR1で512と4,096はどちらも−8%、列の位置を残す縮約（map16）は−21%、Transformer 8層は−9%（同 探索ブロック10）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- γ0.999について: 100Mでnzrepと同点（−0.6%）（同 探索ブロック13）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- PER 初期優先度（per_initial_priority_mode=max、per_initial_priority=0.03）について: 一度もsampleされずに捨てられる割合は設計どおり23% / 35%に動いたが、100→120Mの学習側の平均点は±0.8%以内（同 探索ブロック12）（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ・対応する探索ブロック）。
- 評価方策のUQE τについて: 0.5と0.85の差は4 checkpoint中1つで約+1%（約2σ）、他は差なし。1組目の+1.8%は別の局の組で再現しなかった（同 探索ブロック07）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。
- 腕の判定方法について: NoisyNetを使う構成では、学習側の平均点に揺らぎへの感度の差が混ざる。online ネットのEval2は同じ設定の複製でも2.2%ずれた（target の2本は0.0%）。最終checkpointだけでは到達の速さの差を見落とす。学習中の評価は1セッション1局なら平均点の2%以上、Eval1・Eval3を8局にすると20M窓で1%程度の差が読める（実時間+9%）（同 探索ブロック05〜07・11・12）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。学習中の評価の値は終局の罰（−10、NoDropTimeoutは−20）を含む報酬の合計で、評価専用Runの平均点（ゲームの点）とは種類が違う。罰をそろえると、×8の最後の10Mと最終の評価専用Runの差は8本で平均−0.1%（−1.5〜+0.8%）で、系統的には低く出ない（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ15・探索ブロック11 判断更新）。
- alpha=5e-5 / 7.5e-5について: checkpoint load により AdamW の param group options が復元され、設定ファイル上の alpha が実効学習率になっていない可能性が高い（出典: [2026-07-27_longrun-batch-replay.md](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、現時点のまとめ・対応する探索ブロック）。
- per_alpha=0.1について: 単一分岐では明確な改善がなく、NEET 増加の懸念もあった。確度は低い（出典: [2026-07-27_longrun-batch-replay.md](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、現時点のまとめ・対応する探索ブロック）。
- IQN 32/32 randomについて: 同一B256/RR1のQR51に対し、90–100MのEval target rewardが約8%、Policy rewardが約13%低い。Q/TD/lossは安定し正常close（出典: [2026-08-09_iqn.md](../../../experiments/default-dqn/dropmerge/2026-08-09_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- IQN tau samplingについて: 両方式とも2-seedでrandom改善を再現し、seed 2の50Mでも同率。全stratum被覆と2-seed Targetからstratifiedを標準化。systematic / fixedは棄却（出典: [2026-08-09_iqn.md](../../../experiments/default-dqn/dropmerge/2026-08-09_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- IQN tau本数について: M探索では変更利得なし。K8は2-seedで20M首位を再現し50Mまで安定したが、K32比の速度利得がなくPolicy marginも低い。K8/K32長期matched A/Bは保留（出典: [2026-08-09_iqn.md](../../../experiments/default-dqn/dropmerge/2026-08-09_iqn.md)、現時点のまとめ・対応する探索ブロック）。
- batch sizeの段階的引き上げについて: 停滞区間（170→230M）でBを上げた3腕は、評価で同じ水準に早く着いたが、60Mでは対照が追いつき、最終の評価専用Runの差は+0.2〜0.9%だった。学習側の水準の段差の大部分はNoisyNetの揺らぎへの感度の差（[勾配ノイズの機序](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)）（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ・対応する探索ブロック）。
- scratch B512/RR2の観察では、ResetのNOOP marginが負でも、数回DROPした後に待機を選ぶ状態依存性が見られた。Reset直後の診断だけでは途中の待機を否定できない（出典: [長期Run](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、探索ブロック10「NOOP、終端、映像所見」・考察。single-seedとbinary差があるため原因は未確定）。
- NoDropTimeout と SpawnBlocked の終局の罰は同じ −10 で、100 step 先の −10 は γ0.997 で −7.4 に割り引かれる。負けが確定した局面では待つ方が 2.6 点得になる（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、探索ブロック02 考察）。
- Munchausen の bonus と割り引いた soft gap を足した正味の項は全窓で負で、毎 step の加点が NEET を生むという仮説は否定された → 詳しくは [Munchausen RL](../methods/munchausen.md)（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、探索ブロック04 探索結果・考察・判断更新）。
- QR51 素の 100M の NEET 期（8〜30M）には、評価の NOOP と最善 DROP の差（UQE スコア）が −0.020〜−0.026 から −0.001〜−0.002 に潰れ、NOOP の選択率は 74〜84% だった。基準 IQN は −0.021〜−0.033 のままで、選択率は 0〜19% だった。QR51+Munchausen τ0.03 は健全な時期に差が −0.10〜−0.16 に開いたが、NEET 期（10〜22M）には 12〜14M に +0.024 まで振れ、選択率は 86% に達した（出典: [0163_dropmerge_neet_diagnostics_10rfd.md](../../../memo/0163_dropmerge_neet_diagnostics_10rfd.md)、§2。QR51 素の NOOP 選択率は [RFD0086](../../../memo/0086_dropmerge_macro_actions_10rfd.md) §1 にも記載。Run: run_20261002-031314_dmfb_qr / run_20261001-191232_dmfb_base / run_20261003-081944_dmfb_qr_munch）。
- 評価で時間切れの瞬間に置ける列が無かった割合は、どの Run でもほぼ 0 だった。NoDropTimeout の終局は投了ではなく NEET である（出典: [0163_dropmerge_neet_diagnostics_10rfd.md](../../../memo/0163_dropmerge_neet_diagnostics_10rfd.md)、§2）。
- 割引は Agent の step 単位で掛かる（γ0.997、n-step 1）。use_instant_drop = true では DROP の 1 step は落とした果物が着地するまで物理を進め、NOOP の 1 step は 1 フレームしか進めないが、割引はどちらも 1 回である（出典: [0167_smdp_transition_duration_10rfd.md](../../../memo/0167_smdp_transition_duration_10rfd.md)、§1）。
- IQN+M・n-step 1・RR1・soft 更新の基準から hard 更新・n-step 3・RR4+SN のどれかに変えた 3 腕は、どれも Q の差（h 空間）が基準の約 2〜3 倍に開き、NOOP の差が 0 付近から上へ寄って長考型の NEET が深まった（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、探索ブロック07 考察。Run: run_20261006-033243_dmfb_19_nstep3 / run_20261006-135602_dmfb_20_rr4sn）。
- use_instant_drop=true でも NOOP 一回で物理が 1 frame 進む。stack 4 の grid、直前行動と timeout の観測は、動いている間だけ待つ行動を表現できる。この分析単独では方策の獲得を判定できない（出典: [DefaultDQNAgent / DropMerge 実験記録](../../../experiments/default-dqn/dropmerge/README.md)、NOOP中の物理進行）。
- cy07 の 175〜200M は NoLegal EMA が Eval1 約46.7%、Eval2 約45.2%、SpawnBlocked 約37〜39%。UQE の選択は risk-tail score も使うので、Mean の順位と選択表示が違うだけでは不具合と判定できない（出典: [DefaultDQNAgent / DropMerge 実験記録](../../../experiments/default-dqn/dropmerge/README.md)、高度NEETとQ値の読み方・NoLegalDropを長期で読むための補助観測）。
- Phase 2 は詰み盤面の終端裁定を扱う。投了に直接報酬を与える変更ではなく、未静止時には裁定まで NOOP の維持も必要になる。no_drop_timeout_on_candidate がほぼゼロなら大量の誤分類を示す根拠は弱い（出典: [DefaultDQNAgent / DropMerge 実験記録](../../../experiments/default-dqn/dropmerge/README.md)、終端分類と投了学習を分ける）。
- 成熟後の分岐で見えた大きな優位は、長い評価窓と再実行の結果をそろえると小さくなった。 → 詳しくは[Replay ratioとlane窓](../methods/replay_ratio_lane_window.md)。（出典: [長期 Run における batch / replay 探索履歴](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、現時点のまとめ。Run: `run_20260805-115101_apx-ll_cy07`・`run_20260807-162046_apx-ll_cy08_b256`）。
- NoLegalDrop 導入前の direct_noop の評価では、500 step の上限まで NOOP が続いた例の盤面と Q 値を確認すると、多くはどの列への DROP でも SpawnBlocked になる局面だった（出典: [RFD0005](../../../memo/done/0005_no_legal_drop_10rfd.md)、背景）。
- NoLegalDrop 導入後に診断を足した100M Run では、学習の「詰み候補での NoDropTimeout」が非ゼロのサンプルは0/267,111、eval2 の NoDropTimeout 19件もすべて候補外だった。いったん塞がってから合法な列が復活した時間は最長29物理フレームだった（出典: [RFD0039](../../../memo/done/0039_dropmerge_nolegal_adjudication_10rfd.md)、再精査による問題の再定義。Run: `run_20260724-221301_imp2-vit128_tgtgreedy`）。
- DropMerge の Transformer では、CUDA 起動の同期条件によって自己注意の負荷の見え方が変わった。 → 詳しくは [計測の負荷と比較条件](../measurement/diagnostic_cost.md)（出典: [RFD0012](../../../memo/done/0012_sdpa_attention_10rfd.md)、Context（背景・目的））。
- 新規遷移の初期優先度を変え、未抽選のままの追い出しと、Learner がまだ更新していない遷移への抽選の集中を比較した。 → 詳しくは [優先度付き経験再生（PER）](../methods/prioritized_replay.md)（出典: [RFD0132 の旧草案](../../../memo/dropped/0132_actor_priority_per_10rfd.md)、Problem Statement・Further Notes、[正式採番後の RFD0035](../../../memo/done/0035_approx_actor_priority_per_10rfd.md)、問題）。
- serial の環境遷移を変更した比較では、基準側の速度のばらつきが大きく、性能判定を持ち越した。 → 詳しくは [計測の負荷と比較条件](../measurement/diagnostic_cost.md)（出典: [RFD0179](../../../memo/0179_rfd0097_performance_remeasurement_10rfd.md)、「背景と問題」「22implでの関連変更」）。
- checkpoint の引き継ぎで optimizer の設定が checkpoint 側の値に戻る問題は、DropMerge の長期 Run で実際に起き、学習率を変えたつもりの Run が変わっていなかった（出典: [RFD0091](../../../memo/done/0091_checkpoint_load_optimizer_options_10rfd.md)、§1）。
- `dmfb_47b_scr_ctl`（2026-11-01。DropMerge の TempoRL（scratch 第 1 弾）と、対照の新旧の差の探索履歴）の実効設定では、DropMerge の batch size は 256、replay ratio は 1.0 だった（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、メタデータ・参照 Run；[run_20261101-081421_dmfb_47b_scr_ctl.txt](../../../experiments/default-dqn/dropmerge/config/run_20261101-081421_dmfb_47b_scr_ctl.txt)、`DefaultDQNAgent.learner.replay_batch_size = 256`・`DefaultDQNAgent.learner.replay_ratio = 1.0`）。
- DropMerge の TempoRL の対照の実効設定では、main_feature の初期値に torch の既定を指定した block も、SN を指定した block も無かった → 詳しくは [重みの初期値](../methods/weight_init.md)（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、参照 Run）。

- 上位エピソード記憶の採用行（Learner の VERBOSE）は、DropMerge の Env の VERBOSE 終端行と学習 lane・`episode_count` で照合でき、局の得点・手数・終了理由は終端行から読む。検証の Run では採用ごとに終端行が対応した → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md)（出典: [216 上位エピソード記憶の TD・下限・margin 損失](../../../design/216_top_episode_memory.jp.md)、§4「ログと検証」・§5「実装と検証の記録」）。
- 上位エピソード記憶と全行の SAIL 項を 47e のレシピに足した 3 群（各 1 本）は、どれも対照より低かった。全行の SAIL 項を入れた群だけで NoDropTimeout で終わる局が出て、記憶を入れた群だけで Q の最大と勾配のクリップが大きく上がった。記憶の行の TD だけの群は序盤が最も高く、その後は横ばいだった → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md)（出典: [2026-12-08_top-episode-memory-and-all-row-sail.md](../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md)、現時点のまとめ1〜4）。

### 外の事例

なし

## 横断的知見

- 補完: NoLegalDrop 導入前の評価では、無操作が上限に達した例の多くが、どこに落としても終局する盤面だった。導入後に調べた100M Run の eval2 では、NoDropTimeout 19件の終端に置ける列がなかった例は0件だった。条件の違い: 前者は direct_noop・上限500 step で盤面と Q 値を調べた例、後者は NoLegalDrop を別に裁定した構成で終了時の瞬間判定を記録したもの（出典: [RFD0005](../../../memo/done/0005_no_legal_drop_10rfd.md)、背景、[RFD0039](../../../memo/done/0039_dropmerge_nolegal_adjudication_10rfd.md)、再精査による問題の再定義。Run: `run_20260724-221301_imp2-vit128_tgtgreedy`）。

## 見立て

- DropMerge には、RND より SIL（RFD0201 の上位エピソード記憶と下限の損失）のほうが効きそうではないか。 状態: 未検証
  - 支える事実: (1) KFM では内的報酬の割合が大きい群ほど評価の点が低く、割合 0.12 の β 0.03 の群は RND なしの 8 本の範囲の中だった（出典: [kung_fu_master の RND の内的報酬の尺度](../../../experiments/default-dqn/atari/2026-11-11_kfm-rnd-error-scale.md)、現時点のまとめ 2・4）。 (2) RFD0201 の目的は、まれに出た上位のエピソードを Replay の上書きで失わずに学習に使い続けることである（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§1）。DropMerge の 47 系列の評価専用 Run 3 本では、ダブルスイカは 1 局だけだった（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、探索ブロック 02 の探索結果）。
  - 合わない事実: 自己模倣の下限の理論は決定的な環境を前提にし、確率的な環境では 1 本の収益で偏りが入るという指摘があり、`dmfb_47b_scr_ctl` の実効設定では落とす位置にノイズ（`DropMergeEnv.drop_noise` 0.01）が入る → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md#見立て)（出典: [Survey: 自己模倣（SIL）を価値ベースへ広げた手法と、確率的な環境での偏り](../../../../reports/survey/sil_value_based_lower_bound_survey_2026-11-24.md)、6.1；[run_20261101-081421_dmfb_47b_scr_ctl.txt](../../../experiments/default-dqn/dropmerge/config/run_20261101-081421_dmfb_47b_scr_ctl.txt)、`DropMergeEnv.drop_noise`）。 47e のレシピに上位エピソード記憶と全行の SAIL 項を足した 3 群（各 1 本、seed 1、50M）は、40〜50M の Greedy（Eval3）が 353・1,179・803 で、同じ seed の対照 3 本（1,422〜1,526）より低かった → 詳しくは [自己模倣による価値学習](../methods/self_imitation.md#分かっていること)（出典: [2026-12-08_top-episode-memory-and-all-row-sail.md](../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md)、現時点のまとめ1）。
  - 条件の違い: RFD0201 は、内的報酬の無い構成でも上位エピソード記憶を使えると決めたので、SIL だけを RND なしで DropMerge に当てられる。内的報酬を足して 1 本の Q で学ぶ構成では構築時に止まる（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D13）。RFD0201 は実装済みで、DropMerge では採用行と終端行の照合を検証した（出典: [設計216](../../../design/216_top_episode_memory.jp.md)、§5）。DropMerge で RND を有効にした Run は `run_20261114-204650_dmfb_50a_rnd_grid`（`run.@rnd`、17.7M で止まった）の 1 本だけで、実験記録は無い。SIL は 3 群を各 1 本流した（出典: [2026-12-08_top-episode-memory-and-all-row-sail.md](../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md)、探索ブロック01）。
  - 確かめ方: 対照は流し直さず、同じレシピの既存の対照（`dmfb_21_nzrep`・`dmfb_47d_ctl_old`・`dmfb_47e_ctl_eps1e4`）と、`run.@rnd` と SIL を有効にした構成の Run を並べる。見る値は、Greedy の評価の平均点、NoDropTimeout で終わった局の割合、ダブルスイカの局数（新しい Run が要る）。
  - 出どころ: 開発者の発言（2026-11-29）

- DropMerge で落下を選ばずに時間切れになる局は、同じ盤面で Greedy が移動を繰り返し、UQE ならその繰り返しを抜けられる局に偏っているのではないか。 状態: 未検証
  - 支える事実: 全行の SAIL 項と記憶を併用した群の評価専用 Run では、同じ target ネットの NoDropTimeout の割合が Greedy で 99.9%、UQE で 15% だった（出典: [DropMerge の比較](../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md)、探索ブロック 01・02）。
  - 合わない事実: 全行の SAIL 項だけの群でも Greedy で 35%、UQE で 15% だった。UQE でも発生し、記憶だけの群ではどちらも 0 だった（出典: [DropMerge の比較](../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md)、探索ブロック 02）。
  - 条件の違い: 各群は 1 本で、集計だけでは同じ盤面で選択が分かれたかは分からない。
  - 確かめ方: 時間切れ直前と通常の落下直前を分け、同じ局面で両方策が選ぶ行動を比較する。往復する移動が増えないか、UQE でも同じ往復を続けるなら見立てを退ける。
  - 出どころ: AI

## 分かっていないこと

- ε ラダーのランダムな DROP が Munchausen の bonus で DROP 側の Q を押し下げ、NEET の入口になっているか → 詳しくは [Munchausen RL](../methods/munchausen.md)（出典: [2026-10-01_atari-feedback.md](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、探索ブロック08 考察）。
- 新ビルドの対照が旧ビルドより30M以降に低いのは、UQEのε（0か1e-4か）の差か、本番モードだけで通る経路の差か、Runごとのぶれか（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、現時点のまとめ9・探索ブロック05 考察）？
- DropMerge の `dmfb_47b_scr_ctl`（2026-11-01）の実効設定の構成で初期値を torch の既定に戻すと、序盤の立ち上がりと成績は変わるか → 詳しくは [重みの初期値](../methods/weight_init.md)（出典: [2026-11-01_temporl-and-control-gap.md](../../../experiments/default-dqn/dropmerge/2026-11-01_temporl-and-control-gap.md)、参照 Run）。
- B256/RR1 の系列では、勾配ノイズの臨界バッチが学習とともに増え、50M 以降は分散が横ばいのまま信号が 1/3 に細った。170→230M の停滞区間の対照は、評価専用 Run の平均点が 60M で +4.2%（1,950→2,032）伸び、7 月の長期 lineage も学習中の評価は 300M の間ほぼ横ばいだった。長い Run の伸びを遅くしているのは何か。先を読む長い計画が要るなら、DQN 系のままで伸び続けるか（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ 1・2・8。開発者の発言（2026-10-24））。

## 撤回・更新

- 2026-12-11: 見立て（RND より SIL）の条件の違い「SIL は流していない」→「3 群を各 1 本流した」（出典: [2026-12-08_top-episode-memory-and-all-row-sail.md](../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md)、探索ブロック01）。
- 2026-12-04: 「RFD0201 は設計段階で、DropMerge の終端行と Learner の採用行を照合する予定」「RFD0201 は未実装」→「実装済みで、検証の Run では採用ごとに同じ Run・lane・番号の終端行が対応した」（出典: [設計216](../../../design/216_top_episode_memory.jp.md)、§4・§5）。
- 2026-11-29: 「RFD0201 の暫定の既定は価値の分解が無効だと構築時に止まり、今の形では SIL だけを RND なしで DropMerge に当てられない」→「内的報酬の無い構成でも使えると決めたので、SIL だけを RND なしで当てられる」（出典: [上位エピソード記憶と SIL の RFD](../../../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、§6.1 の D13）。
- 2026-10-01: IQNがQR51より劣るという一般化 → UQEとGreedyで比較結果が異なり、評価方策との相互作用があった（出典: [Atariフィードバック](../../../experiments/default-dqn/dropmerge/2026-10-01_atari-feedback.md)、現時点のまとめ2）。
- 2026-10-19: 成熟checkpointのB512/RR2の大幅優位 → 後続の長期比較で初期判断を弱めた（出典: [長期batch/replay](../../../experiments/default-dqn/dropmerge/2026-07-27_longrun-batch-replay.md)、現時点のまとめ11）。
- 2026-10-18: 停滞区間（170→230M）では B を上げた順に学習側の平均点の水準が上がり、B が停滞に効く → 評価専用 Run の平均点は 3 本（2,032 / 2,027 / 2,038）で差がなく、学習側の差は NoisyNet の揺らぎへの感度の差だった。10/19 に、学習中の評価でも B を上げると同じ水準に早く着き、60M で対照が追いつくと読み直された（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、探索ブロック04 判断更新・探索ブロック05・06・12。Run: run_20261017-185400_dmfb_42a_34a_ctl / run_20261017-235549_dmfb_42d_34a_b512rr2 / run_20261018-074714_dmfb_42h_34a_b1024rr2）。
- 2026-10-23: B1024/RR1（42J）の学習中の評価は分岐後 20M までに上がり、その後は横ばい → 横ばいは分岐後 20〜60M の 40M のことで、230M から続けると評価専用 Run は 60M ごとに +2.3%（2,051 → 2,099 → 2,148）伸び、350M でも止まっていない（出典: [2026-10-15_gradient-noise-batch.md](../../../experiments/default-dqn/dropmerge/2026-10-15_gradient-noise-batch.md)、現時点のまとめ14・探索ブロック15 考察・探索ブロック16。Run: run_20261021-001853_dmfb_45a_42j_ctl / run_20261022-132905_dmfb_46a_45a_ctl）。

## 関連

- [atari](atari.md)。
- [evaluation](../measurement/evaluation.md)。
- [temporal_abstraction](../methods/temporal_abstraction.md)。
- [campaignにない独自の分析](../../../experiments/default-dqn/dropmerge/README.md#独自の分析)。
- [LunarLander を先に使う探索と性能判定の範囲](../../../experiments/default-dqn/lunarlander/README.md#探索環境としての位置付け)。
- [noisynet](../methods/noisynet.md#見立て)（ε ラダーの置き換えとノイズの残り方の見立て）。
- [reward_scale_discount](../methods/reward_scale_discount.md#見立て)（NEET と Greedy の止まりの見立て）。
- [gradient_noise_batch](../phenomena/gradient_noise_batch.md#横断的知見)（batch を上げた比較を DropMerge と Atari で並べた横断的知見）。
- [intrinsic_novelty](../methods/intrinsic_novelty.md#見立て)（DropMerge に RND を足したときの見込みの見立て）。
- [Munchausen RL](../methods/munchausen.md#横断的知見)（Munchausen の効き方の RND の有無による対立点）。
- [temporal_abstraction](../methods/temporal_abstraction.md#横断的知見)（TempoRL の得と損の出どころを題材で比べた横断的知見）。
- [temporal_abstraction](../methods/temporal_abstraction.md#見立て)（同じ行動を続ける得が DropMerge で小さいという見立て）。
- [重みの初期値](../methods/weight_init.md#見立て)（初期値の効き方（SN と Adam の更新幅）の見立て）。
- [自己模倣による価値学習](../methods/self_imitation.md#横断的知見)（全行の SAIL 項と上位エピソード記憶の効き方を題材で比べた横断的知見）。
- [自己模倣による価値学習](../methods/self_imitation.md#見立て)（DropMerge で SIL の下限が運のよい回に偏る見立て）。
