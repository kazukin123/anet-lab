---
title: 上位エピソード記憶を、行動の差を作る形（SAIL の形と margin 損失）でも学べるようにする
page_kind: サマリ
material: "[[docs/memo/0216_top_episode_sail_form_10rfd.md|0216_top_episode_sail_form_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-02
---
# 上位エピソード記憶を、行動の差を作る形（SAIL の形と margin 損失）でも学べるようにする

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0216　上位エピソード記憶を、行動の差を作る形（SAIL の形と margin 損失）でも学べるようにする](../../../memo/0216_top_episode_sail_form_10rfd.md) blob:37980c1f1ec2fcee33b89ec9f0d26c80fb07c9b0

## 要点

- 2026-12-02 にグリルを行い、暫定の印を外した。確定事項は D1〜D16、残る未決は U16〜U19 である。
- 題材は課題 fea3ad。上位エピソード記憶の下限の損失は Q を上げるだけで行動の差を作れず、下限を使うモードは Munchausen と組めない。
- 記憶の行に掛ける形を 2 つ足す。SAIL項（目標に α × clip(max(G, Q⁻(s,a)) − Q⁻ の最大, clip_min, clip_max) を足す）と、margin 損失（記憶の行動の Q を、ほかのどの行動より幅以上高くする）である。2 つは一緒にも掛けられ、どちらも Munchausen が有効でも使える。下限の損失も、Munchausen が有効の構成で使えるようにする（構築時に止める検査を消す）。
- SAIL項は、既定で負の値を出さない（clip_min 0）。既定の式は、論文が劣ったと書く素直な移植版と同じで、引き上げは下限より弱い。Munchausen が有効のときも、Munchausen の項は今のまま作り、同じ式の値を重ねて足す。TBO でも実空間で足す。
- 別モデルの検討で、Munchausen が有効だと Q が割引収益より高く出る向きにずれ、割引収益と Q を比べる下限と SAIL項が効きにくくなる見込みが分かった。大きさは Run で測る。
- 設定は、`learner.top_episode.mode` の 1 つの値で組を名指す形をやめ、記憶を持つか・通常の損失とその目標・下限の損失・margin 損失を、関心ごとのキーで選ぶ形に組み替える（ADR 0102）。
- 止まった場面で記憶の行の G が今の Q の最大を上回るか（P15）は欠けたままで、Run の `07_sail_active` の結果ごとの分かれ方で決める。
- Replay の全行に SAIL の形を掛ける形と、下限を Munchausen の項の分だけずらす形は先送りにした。

## 内容

### 問題と現状

下限の損失は、記憶の行動の Q が割引収益より低いときだけ引き上げ、ほかの行動の Q を下げない。段 90 の下限が効いた行は 14〜30M で 5.9〜7.7% だった。段 90 の 30M の重みは、ε 0.01 の評価で報酬の平均 5.7〜5.9 だったが、Greedy は 48 本すべて打ち切りで、止まる 4 型のうち 3 型は、行動を決めた外的の Q の差が 1 step 遅らせる損より小さかった。

文献では、SAIL は報酬を書き換えて通常の TD に入れる。公式実装の IQN 版は、足す値を target の網の今の状態の Q から作り、切ってから α を掛け、n-step でまとめた報酬に 1 回だけ足す。DQN 版は負の足す値を出さない。DQfD は、手本の遷移にだけ、手本の行動の Q をほかの行動より幅 0.8 以上高くする損を掛ける。自分の上位エピソードに掛けた事例は無い。

グリルで確かめたコードの事実は 3 つある。目標の計算には実空間で 1 回だけ足す口があり、TBO でも実空間で足してから変換する。Munchausen が無効のとき、target の網は次の状態でしか回していない。価値を分解した構成の Munchausen の log π は、既定で外的と内的を合わせた Q から作る。

### 確定事項

- 作る形（D1）: SAIL の形を記憶の行だけに掛ける案と、記憶の行に margin 損失を掛ける案の両方を作り、設定で選ぶ。
- 設定（D2・D3）: `enabled`、`td.mode`（`none`・`plain`・`sail`）、`td.sail.alpha`・`clip_min`・`clip_max`、`lower_bound.enabled`・`loss_weight`、`margin.enabled`・`width`・`loss_weight`。今の `mode` と `lower_bound_td.loss_weight` は消し、現用の設定・bat・文書・テストを移す。
- SAIL項（D4〜D6）: 差を切ってから α を掛ける。使う Q は target の網で今の状態を評価した実空間の外的の Q で、分位点は平均。n-step の目標に 1 回だけ足す。
- margin 損失（D7）: 使う Q は、今の網の行動を選ぶのと同じ Q（価値を分解した構成では外的の Q ＋ β × 内的の Q で、勾配は外的の Head にだけ流す）で、分位点は平均。幅の既定 0.1 は、報酬を ±1 に切る構成向けで、通常の損失と両立できる差（約 0.005）の約 20 倍である。
- 構築時に止める組（D8）: 記憶を持つのに何の損失も掛けない組、γ を予定で変える構成で下限か SAIL を使う組。Munchausen が有効で下限を使う組は止めない（D10）。
- メトリクス（D11）: `metrics.scalar.@top_episode` に 05〜08（SAIL）、09・10（記憶の行動が Q の最大である割合）、21〜24（margin 損失）を足し、既定の連鎖には入れない。
- 比べる群（D12）: Montezuma は Munchausen 無効で、下限、SAIL、下限と margin 損失、通常の損失と margin 損失、SAIL と margin 損失の 5 群。Munchausen と組めることは LunarLander で確かめる。

現用の設定と番号付きの bat は新キーへ移す。古いキーを残すと警告が出て上位記憶を使わずに学習するため、移行は検索でも検査する。過去の実験記録と設定の写しは当時のまま保存する。

### 受入と成功の測り方

受入は、構築の可否、固定の値のテスト（SAIL項の場面と切る境目、Munchausen の有無、分位点、TBO、価値の分解、margin 損失）、今のモードとの一致、構築時に止める組、LunarLander の tmp の Run 3 本の tag、旧い設定キーの検索、検証資材の期待の一覧、設計文書・用語集・ADR である。狙いの確かめは Greedy の打ち切りの割合と止まった部屋、それに記憶の行動が Q の最大である割合で、悪くなっていないかの確かめは ε 0.01 の評価のエピソード報酬である。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
