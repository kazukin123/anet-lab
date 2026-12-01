---
title: 上位エピソード記憶を SAIL の形でも学べるようにする
page_kind: サマリ
material: "[[docs/memo/0216_top_episode_sail_form_10rfd.md|0216_top_episode_sail_form_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
updated: 2026-12-02
---
# 上位エピソード記憶を SAIL の形でも学べるようにする

## 元の材料

[RFD0216　上位エピソード記憶を SAIL の形でも学べるようにする（行動の差を作る形と、Munchausen と組める形）](../../../memo/0216_top_episode_sail_form_10rfd.md) blob:fdbd5d6f04a5341b03341a694dcf5ea8eaed9957

## 要点

- 暫定の起票で、確定した決定は無い。§7 は §6 の未決表の暫定の既定を前提にした試案である。
- 題材は課題 fea3ad。上位エピソード記憶の下限の損失は Q を上げるだけで行動の差を作れず、下限を使うモードは Munchausen と組めない。
- 段 90・48 の Evaluation Trace では、段 90 の Greedy が止まる 4 型のうち 3 型で、行動を決めた外的の Q の差が 1 step 遅らせる損より小さかった。
- 既定の案は、上位エピソード記憶から来た行だけに SAIL の書き換え（α(max(G, Q⁻(s,a)) − max_b Q⁻(s,b)) を [−c, c] に切って目標に足す）を掛けるモード `sail` を足すこと。Munchausen が有効なら、記憶の行の Munchausen の項で取った行動の Q を max(G, Q⁻(s,a)) に置き換える。
- Replay の全行に掛ける形（論文どおり）と、DQfD の型の幅つき損は、実験の結果が要るので先送りにした。
- 止まった場面で記憶の行の G が今の V⁻ を上回るか（上回らなければ SAIL の形は差を作らない）と、SAIL を n-step の目標とどう組むかは、欠けた前提として残した。

## 内容

### 問題と現状

下限の損失は、記憶の行動の Q が割引収益より低いときだけ引き上げ、ほかの行動の Q を下げない。段 90 の下限が効いた行は 14〜30M で 5.9〜7.7% だった。段 90 の 30M の重みは、ε 0.01 の評価で報酬の平均 5.7〜5.9 だったが、Greedy は 48 本すべて打ち切りだった。下限を使うモードは Munchausen と外的の γ の予定で構築時に止まる。

文献では、SAIL は報酬を書き換えて通常の TD に入れ、Advantage Learning の減点と、収益が Q を上回るときの上乗せを 1 つの項にする。Munchausen は τ → 0 で Advantage Learning に帰着する。Munchausen 有効の Montezuma の Run でも Greedy の 66% が 500 点で止まったので、減点の項だけでは止まり方が直らない見込みがある。

### 未決表に置いた既定

設定は `learner.top_episode.mode` に値 `sail` を足し、`learner.top_episode.sail.alpha`（既定 0.9）と `learner.top_episode.sail.bonus_clip`（既定 1）を置く（関心ごとに `mode` を組み替えるかはグリルで決める）。`sail` は TBO・外的の γ の予定・報酬のスケールの動的な設定・内的報酬を足して 1 本の Q で学ぶ構成で構築時に止め、Munchausen では止めない。Replay 本体から来た行は変えない。メトリクスは `metrics.scalar.@top_episode` に 05〜08（足した値と、G が Q⁻ を上回った割合、それぞれの EMA）を足す。
現用の設定と番号付きの bat は新キーへ移す。古いキーを残すと警告が出て上位記憶を使わずに学習するため、移行は検索でも検査する。過去の実験記録と設定の写しは当時のまま保存する。

### 受入と成功の測り方

受入は、構築の可否、記憶の行の目標の固定の値のテスト（Munchausen の有無・分位点）、構築時に止める組、tmp の Run の tag、設計文書 216 の追記である。成功は、評価側の ε 0.01 の評価のエピソード報酬を主にし、Greedy の打ち切りの割合と止まった部屋を副にする。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
