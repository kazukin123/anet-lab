---
title: SAIL項を Replay の全行に掛ける
page_kind: サマリ
material: "[[docs/memo/0217_sail_term_on_all_replay_rows_10rfd.md|0217_sail_term_on_all_replay_rows_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/methods/munchausen.md|Munchausen RL]]"
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
updated: 2026-12-02
---
# SAIL項を Replay の全行に掛ける

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0217　SAIL項を Replay の全行に掛ける（各遷移の割引収益と、負の部分を含む形）](../../../memo/0217_sail_term_on_all_replay_rows_10rfd.md) blob:c43f9e84a18ef74ba5403d2aa09225d4bb742f88

## 要点

- 題材は課題 00bcbc。グリルを終えて暫定の印を外した。確定事項は D1〜D19、残る未決は、Run の結果で決める U13・U14 と、比べる群を流す前に確かめる U19（Montezuma の報酬が負にならないか）である。別モデルの検討と別枠のレビューが開いた論点（U15〜U18）は、同じグリルの中ですべて決まった。
- RFD0216 の SAIL項は上位エピソード記憶の行だけに掛かり、既定では負を出さない。段 102（seed 1、30M）では、効いた記憶の行が 5〜13% で、評価の報酬と Greedy の打ち切りは下限の群の幅の中だった。
- SAIL の論文の Montezuma の最終の値は、AL-IQN 0、SAIL-IQN 833 で、効くのは自己模倣の部分を全行に掛けることと読める。
- 決定: 負の部分を含む SAIL項（α 0.9、切る端 −1 と 1）を、通常の損失を掛ける行すべて（Replay 本体から来た行と、`td.mode = plain` の記憶の行）の目標に足す形を、`learner.sail.enabled`（既定 `false`）で選ぶ。
- 割引収益の欄は Replay 本体が持ち、エピソードの終わりに後ろから書き戻す（ADR 0103）。割引収益が分からない行は `unknown_return_mode`（`advantage_only` が既定、ほかに `zero`）で扱い、抽選からは外さない。
- Munchausen と一緒でも止めず、`clip_min` が負のときだけ WARN を Run ごとに 1 回出す。γ の予定、報酬のスケールの動的な設定、内的報酬を足して 1 本の Q で学ぶ構成、`td.mode = sail` との組は、構築時に止める。
- 効果は、Montezuma の新しい土台（点を切らず 1/1000、学習の命の終端、50M）で「記憶なし」「下限」と並べ、ε 0.01 の評価のエピソード報酬を主に見る。

## 内容

### 問題と現状（§1・§2）

上位エピソード記憶の行だけでは、SAIL項が効く行が束の 256 行のうち 3 行ほどで、Greedy が記憶の道を選ぶところまで届かなかった。割引収益を持つのは記憶の行だけで、Replay 本体の 1 件は 1 step の報酬と終わり方を持つが、エピソードの終わりまでの割引収益の欄は無い。段 102 は、効いた記憶の行の割合が 2M ごとの窓で 0.05〜0.13、ε 0.01 の評価のエピソード報酬が 8〜30M に 3.4〜4.2、Greedy の打ち切りが 20〜30M に 67% だった。文献では、SAIL の項は減点の部分（Advantage Learning）と自己模倣の部分に分けられ、公式実装は終わっていないエピソードの遷移を抽選から外し、分位点の版は項を目標の分位点の全部に同じだけ足す。新しい土台の Replay は、lane 1 本の窓が 16,384 step である。

### ゴールと前提（§3・§4）

ゴールは、Replay の各遷移に割引収益を持たせること、全行の SAIL項を設定で選べること、新しい土台で効果を確かめられることである。記憶の行だけの SAIL項、記憶の順位の規則、優先度は変えない。Replay の保存に欄を入れること、γ の予定で作り直すこと、Munchausen と組むための別の式、抽選から外す形は先送りにした。前提の表は P1〜P44 で、欠けた前提は、全行で割引収益が基準の値を上回る行の割合（P10）、エピソードの終わりの書き込みの時間（P11）、割引収益が分からない行の割合（P28）、Montezuma の報酬が負にならないこと（P42）である。

### 選ばなかった形（§5）

本体の行だけに掛ける形、設定キーをまとめる形、引いたあとで学習から外す形、Munchausen と一緒ならいつも止める形、別の包みが割引収益を書く形、Sample のときにたどる形、累積和の差で出す形、スキップの窓の行の項を 0 にする形は不採用。抽選から外す形と、Actor の初期優先度の見積もりに減点の部分を入れる形は先送りである。

### 確定事項と仕様（§6）

項は b = α・clip(m − V⁻(s), `clip_min`, `clip_max`) で、m は割引収益と、取った行動の Q⁻ を基準の値 V⁻ で頭打ちにした値の大きいほう、Q⁻ は target の網の今の状態の外的の Q である。V⁻ は、外的の Head の目標が次の状態で読む行動と同じ決まりで選んだ行動の外的の Q⁻ で、1 本の Q と `extrinsic_bootstrap_mode = extrinsic` では Q⁻ の最大（論文の式）、`combined` では、外的＋β×内的が最大の行動の外的の Q⁻ である。割引収益が分からない行は、`advantage_only` では m を頭打ちにした Q⁻ にし、`zero` では項を 0 にする。項は n-step の目標に 1 回足し、分位点の全部に同じだけ足し、スキップの窓の行にも同じ項を足す。割引収益は、外的の成分のスケール後の報酬を外的の γ で割り引き、区切りは Replay に入った終端である。打ち切りは `truncation_mode`（`exclude` が既定、ほかに `terminal`）で扱い、Montezuma の比べる群は `terminal` で流す。Replay は、指定されたときだけ欄を持ち、上書きされた件を「分からない」に戻し、束に割引収益と分かるかどうかの 2 つの鍵で返す。欄を持つ Replay で、エピソードをまとめて入れ替える口（`ReplaceLane`）が呼ばれたら止める。抽選の分布、件のキー、優先度の準備の基準は変えない。メトリクスは `metrics.scalar.@sail` に `37_agent_qtd/51`〜`58`（項の平均、割引収益が基準の値 V⁻ を上回った割合、割引収益が分かる行の割合、自己模倣の部分の平均と、それぞれの EMA）を置き、既定の連鎖には入れない。

### 比べ方と未決（§7〜§9）

主は ε 0.01 の評価のエピソード報酬で、Greedy の打ち切りの割合と止まった部屋で狙いを確かめる。U13 は、評価のエピソード報酬（終盤の 10M の平均。「記憶なし」が 3 seed そろってから判定する）の上下と、自己模倣の量（`57_sail_imitation`）が減点の量（`57_sail_imitation` − `51_sail_bonus`）の 1/10 を超えるかで、以後の Montezuma の Run の並びに入れないか（コード・設定キー・メトリクスは消さない）・形を残すか・margin 損失の群と並べて決め直すか・α と切る端の値を変えた Run を足すかを分ける。U19 は、得点が減る場面が無ければ、比べる群を打ち切りも終端として書く設定のまま流し、あるか確かめられなければ、群の打ち切りの値を決め直す。U14 は、エピソードの終わりの書き込みの時間が Run の実時間の 1% を超えたら書き方を見直す。U15（外的と内的の 2 Head の構成での V⁻ の取り方）は決まり、D8 へ移した。U16（優先度つきの抽選を踏まえた、割引収益が分からない行の既定の確かめ直し）も決まり、既定は `advantage_only` のままで、割引収益を書いたときに優先度を戻す形は先送りにした。U17（`td.mode = plain` の記憶が打ち切りも採り、本体が打ち切りに割引収益を書かない構成）も決まり、構築時に止める（D10）。U18（細部の 7 件）は、推奨の既定で埋めた。全行の項の説明は、設計文書 200 の 6 章の末尾に節（6.6）を足して置き、200 の 6.3（Munchausen RL）と 216 から指す。「減点の部分」「自己模倣の部分」は、用語集の「SAIL項」に定義を足した。「抽選から外す形」を作る条件は、割引収益が分かる行の割合（`55_sail_return_known`）の終盤の平均が 0.5 を下回り、成績が変わらなかったときである。

### 実装契約・受入・移行対象（§10〜§13）

足すクラスは `ReplayEpisodeDiscountedReturnConfig` で、`ReplayBufferConfig`・`TopEpisodeMemory`・`ReplayExperienceStorage`・`DefaultReplayBuffer`・`LearnerConfig`・`DefaultDQNAgentConfig`・`RainbowAgentConfig`・`Learner` を変える。記憶の鍵の定数 `kReturnKey` は、共通の `kEpisodeDiscountedReturnKey` に改める。記憶の Replay は割引収益の欄を持たず、写すときに自分で計算する。受入は 17 項で、既定で変わらないこと、欄の値、欄を持っても抽選が変わらないこと、項の固定の値のテスト、Munchausen との組の WARN、構築時に止める組、tmp の Run の tag、設計文書 150・216・200 の更新を確かめる。RFD0168・RFD0212 とは同じ目標の計算を触り、どちらが先でもよい。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [Munchausen RL](../../concepts/methods/munchausen.md)
- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
