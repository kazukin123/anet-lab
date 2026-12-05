---
title: 上位エピソード記憶で、同じ点なら短いエピソードを残す
page_kind: サマリ
material: "[[docs/memo/0218_top_episode_shorter_on_tie_10rfd.md|0218_top_episode_shorter_on_tie_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
updated: 2026-12-05
---
# 上位エピソード記憶で、同じ点なら短いエピソードを残す

## 元の材料

[RFD0218　上位エピソード記憶で、同じ点なら短いエピソードを残す](../../../memo/0218_top_episode_shorter_on_tie_10rfd.md) blob:ff5350a2d38aee913455bf316c006aab2254dc5a

## 要点

- 暫定の起票（2026-12-05）。題材は課題 eb5240。確定事項は無く、未決表の U1〜U13 に暫定の既定を置いた。
- 今の規則（RFD0201 の D3）は、和が同じなら古いエピソードを外すので、記憶は「同じ点を取った最近の 16 本」になり、長さを問わない。
- 段 118 では、記憶が 22.1M に 6,500 点（和 6.5）でそろい、44.2M までに 150 回入れ替わった。枠の長さの平均は 2,284〜3,807 step、6,500 点のゲーム 204 本の長さは 766〜27,000 step で、短い 16 本の平均は 969 step だった。
- 暫定の既定: 設定キー `learner.top_episode.tie_mode`（`newer` が既定で今の形、`shorter` が新しい形）。`shorter` は (和の大きい順, 長さの短い順, 新しい順) の辞書順で最下位を外す。長さは学習のエピソード全体の遷移の数で、写した部分の長さではない。同点は double の和がちょうど等しいとき。
- メトリクス `38_agent_top_episode/17_length_min`・`18_length_mean`・`19_length_max` と、採用の VERBOSE 行の `episode_length`・`replaced_episode_length` を足す。
- 事例: Go-Explore の archive と DTSIL は、点（和）が同じなら短い軌跡に替える。
- 非ゴール: 順位の値の変更、経路の多様さ、RAM とゲームの名前、損失の側、報酬を切る構成の順位。
- 効き目は、評価側のエピソード報酬を段 118 とぶれ幅で比べ、記憶の長さ、部屋 21・22 の入室の回数、6,500 点のゲームの長さで確かめる。

## 内容

### 問題と現状

`TopEpisodeMemory::Select` は、和が真に大きい枠の数で順位を出し、(和, 入った順) が最小の枠を外す。候補を渡す `EpisodeCapturingReplayBuffer` は、lane ごとに報酬の和と写せる末尾の報酬の列を持つが、エピソード全体の長さは数えていない。採用の行も長さを出さない。長いゲームには点の入らない手数が多く、記憶の中のその行は、最後に点が入ったゲームの割引収益を持って往復の状態の価値を支える側に働きうる（見立てで、確かめていない）。

### 暫定の既定

採否は、空きがあれば今と同じく和が正なら入れる。満ちていれば、`shorter` では新しいエピソードが最下位の枠より上のときに入れ、和と長さが最下位と等しいときも入れて最も古い枠を外す。和が最下位と等しく長いときは入れない。`16_rank_lost`・`13_return_min`・`14_return_max` は和だけで数える。性能の受入は持たない。満ちたあとの写しは今より減る。

### 移行と順序

設計 216（jp・en）、`metrics_scalar.txt` の `@top_episode`、Replay と DQN の Learner のテストを直す。同じ箇所を触る未実装の RFD は無い。課題 06f84b（写せる末尾の長さを 2 か所で決める）とはどちらが先でもよい。走っている 11 bat の並び（段 115〜117）には入らない。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
