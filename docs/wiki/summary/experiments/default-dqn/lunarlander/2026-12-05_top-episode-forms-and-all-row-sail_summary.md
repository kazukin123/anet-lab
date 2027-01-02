---
title: 上位エピソード記憶の行の損失の形と全行のSAIL項
page_kind: サマリ
material: "[[docs/experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md|default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail]]"
material_kind: 実験記録
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/methods/munchausen.md|Munchausen RL]]"
  - "[[docs/wiki/concepts/subjects/lunarlander.md|LunarLander]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
updated: 2026-12-07
---
# 上位エピソード記憶の行の損失の形と全行のSAIL項

[anet-lab](../../../../../../README.md) › [wiki の目録](../../../../index.md) › [サマリの一覧](../../../README.md#実験記録)

## 元の材料

[上位エピソード記憶の行の損失の形と全行のSAIL項](../../../../../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md) blob:bc65291e17c550822ebfcbbd22910b77b5ecf6f6

## 要点

- RFD0216（記憶の行のSAIL項・margin損失、下限とMunchausenの組）とRFD0217（Replayの全行のSAIL項）を、2026-11-30と同じ編集したLunarLanderで、19群×3 seed×2Mで比べた。
- 同じ設定のC（Munchausen＋記憶の行のTD）が11/30の3本と範囲が離れた。その離れ方（Run全体のUQE fullで9.2、1.5〜2Mで5.7、EMA 180で0.03M）を超えるときだけ「差」と呼んだ。
- 立ち上がりでは、margin 0.1の2群を除く記憶の群と、全行のSAIL項だけのWが、記憶なしのDより早い。Munchausenありでも、記憶を使う5群は記憶なしのBより早い。
- 全行のSAIL項を記憶の群に足しても、Run全体のUQE fullとEMA 180は重なった。下限だけの群に足したWEは終盤の1,000 stepの局が少なく、1.5〜2MのUQE fullは範囲が離れたが、離れ方は物差しより小さい。
- Munchausenと全行のSAIL項の組（Wm）は、3 seedともBより低かった。全行の項の平均は負で、行動価値の差が大きく広がった。
- margin 0.1では記憶の行動がQの最大になる割合がほぼ1になり、立ち上がりはK01や記憶の行のTDより遅かった。
- Munchausenありでも、下限と記憶の行のSAIL項が効いた行の割合は半分を下回らず、下限との組の損失は同じ帯だった。
- Run全体のUQE fullの3 seedの平均で並べると、上位7群（WF・WG・G・S・F・K01・W）は3 seedの範囲がどの2群でも重なり、下位はD・B・Wmだった。終盤の点は、この3群を除いて同じ帯だった。
- 4段目（2026-12-07）で、Munchausenと組む全行のSAIL項の下側を0に切ると（Wm0）崩れず、記憶なしのMunchausen（B）とRun全体・1.5〜2Mで差が付いた。WFにMunchausenを戻して0に切った組（WFm0）は、WF・Fmと同じ帯だった。
- WF・G・Wにseed 4〜6を足した6本でも範囲は重なり、平均の順はWF、G、Wのままだった。WFを土台に記憶の設定（行数16・64、下限の重み0.3、局の数4・64）を1つずつ変えた5通りも、WFと同じ帯だった。

## 内容

### 条件と判定方法

IQN、TempoRL分離×合算、256 env、batch 256、replay ratio 8、n_step 5、γ 0.99、報酬のスケールは固定0.015。上位エピソード記憶は既定値（16本、1回の更新で32行）。群は、記憶の行のTD（`none`／`plain`／`sail`）、下限、margin損失（幅0.1／0.01）、全行のSAIL項（α 0.9、[−1, 1]）、Munchausenの有無の組。MunchausenのprofileはDouble DQNも切る。途中でOSの再起動があり、L01〜L19とL20〜L57は別の実行体（学習の経路のソースは同じ）。主指標はUQE full。D・E・G・F・B・Cは11/30の3本も含めた6本で比べた。

### 報酬と立ち上がり

EMA 180に届いたのは、E・G・F・S・K01・W・WE・WG・WFの27本が0.52〜1.07M、Dの6本が1.31〜1.75Mか届かず。K（0.99〜1.34M）はDと重なった。Run全体のUQE fullは、G・F・K01・WG・WFがDの6本（81.6〜128.2）と14.2以上離れ、E・S・W・WEは3.0〜8.6だった。Munchausenありでは、Bの6本が70.0〜89.7、記憶を使う5群の15本が114.2〜164.1。Wmは12.8〜44.5で、EMA 180に届いた本は無い。

### 全行のSAIL項

EとWE、GとWG、FとWFは、Run全体のUQE fullとEMA 180が重なった。WEの1.5〜2Mの1,000 stepの局は78点中0〜1で、Eの6本の4〜14より少ない。WEの1.5〜2MのUQE fullは210.3〜215.0、Eの6本は186.9〜206.1、Greedyは重なった。全行の項の平均（1.5〜2M）はWが0.017〜0.022、記憶と重ねた3群が−0.007〜0.001、Wmが−0.218〜−0.195。割引収益が分かる行のうち項が効いた割合は、Wの0.313〜0.315に対し記憶と重ねた群は0.186〜0.269。

### 学習側の指標と上位エピソード記憶

`17_q_gap`（1.5〜2M）は、全行の項もmargin 0.1も使わないMunchausen無効の群が0.035〜0.072、全行の項を使う4群が0.115〜0.156、K・EKが0.118〜0.137、Munchausenありの群が0.198〜0.407、Wmが1.295〜1.312。`09_act_match`はmargin 0.1の群が0.973〜0.981、K01が0.923〜0.936、margin損失を使わない記憶の群が0.614〜0.836。16本の枠は0.04〜0.23Mで埋まった。下限が効いた行の割合はEmとE、FmとFで同じ程度、記憶の行のSAIL項が効いた行の割合はSmとSで同じ程度だった。

### 解釈の限界と残る問い

3 seed、2Mまで、編集したEnvの1課題だけ。同じ設定のCが別の日・別の機械の3本と範囲が離れたので、範囲が離れることだけでは差と言い切れない。MunchausenとDouble DQNは分けていない。全行のSAIL項は既定の値だけで、Munchausenと組むときに下側を0に切る形は1〜3段目では測っていない（4段目で測った。Munchausenなしで0に切る形は4段目でも測っていない）。marginの重みは1だけ。

### 4段目: 下側を0に切る全行のSAIL項、seed 4〜6、記憶の設定（2026-12-07）

2・3段目と同じ実行体で、Wm0（Wmの`clip_min`を−1→0）、WFm0（WFにMunchausenを戻し`clip_min` 0）、WF・W・Gのseed 4〜6、WFを土台に記憶の設定を1つずつ変えた5通り（1回の更新で記憶から取る行数16・64、下限の損失の重み0.3、記憶する局の数4・64）を流した。Wm0はRun全体のUQE fullが112.5〜138.5で、Wm（12.8〜44.5）と68.0、Bの6本（70.0〜89.7）と22.8離れ、1.5〜2Mの1,000 stepの局は0／0／0だった。`17_q_gap`は0.247〜0.257でBと重なり、全行の項の平均（Run全体）は0.040〜0.043で、Wmと符号が逆だった。EMA 180はWの6本より0.07M遅い。WFm0はRun全体が128.0〜168.0、EMA 180が0.62〜0.87MでWF・Fmと同じ帯で、Wm0よりEMA 180が0.11M早い。6本のRun全体のUQE fullは、WFが147.1〜182.4（平均169.8）、Gが148.4〜170.9（159.8）、Wが135.0〜165.7（152.6）で、平均の順はseed 1〜3でも4〜6でも同じだった。同じseedどうしではWFがWを6本とも上回った。3群ともseed 4〜6の平均が高く、その上がり幅（3.8〜15.3）は群どうしの差と同じ程度である。記憶の設定の5通りは、Run全体・EMA 180・1.5〜2MのどれでもWFのseed 1〜3の範囲と重なった。seed 1〜3の平均は、局の数64が165.2、4が163.0でWFの162.2より高く、下限の重み0.3が157.4、行数64が153.9、16が153.3で低かった。局の数が多いほど、割引収益が分かる行のうち全行のSAIL項が効いた行の割合は下がった（4本で0.282〜0.300、64本で0.174〜0.185）。26群をseed 1〜3の平均で並べると、1〜11位はRun全体のUQE fullの範囲がどの2群でも重なった。記憶の設定は1つずつ変えただけで、組み合わせは測っていない。

## 主要な概念

- [自己模倣による価値学習](../../../../concepts/methods/self_imitation.md)
- [Munchausen RL](../../../../concepts/methods/munchausen.md)
- [LunarLander](../../../../concepts/subjects/lunarlander.md)
- [評価と比較の条件](../../../../concepts/measurement/evaluation.md)
