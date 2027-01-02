---
id: issue-20261227-ebb2fc
title: 共通 Replay で actor_approx と 2 行の unroll を併用すると、正しいヒントを毎回渡しても Push が止まる
status: 未着手
raised: 2026-12-27
phase: 監査
scope: InitialPriorityCompleter で初期優先度を確定する時点と Actor のヒントを渡す時点
kind: コード
area:
  - 318_rl_core
type: 不具合
domain: 学習基盤
ai_judge: 未確認
ai_judged:
docs:
  - docs/design/150_replay_buffer.jp.md
rfd:
priority: 中
depends: []
parent:
value: 3
urgency: 3
risk: 2
size: 5
wsjf: 1.6
resolved:
resolution:
memo:
tags: []
---

## 背景

2026-12-27 の定常整備で、318_rl_core の不具合を監査した。コードとテストの静的な確認に基づく。開発者への質問はしていない。

`actor_approx` は Actor が各 step で渡すヒントを使い、初期優先度を見積もる。継続する遷移では起点と実際の n-step 先のヒントが要る。[CreateReplayBuffer](../../../src/core/base/src/replay_buffer_impl.cpp#L3356) は推定器の有無を確認する。割引率が一定なら [DefaultSampleExtractor](../../../src/core/base/src/replay_buffer_impl.cpp#L1315) の unroll に関する検査も通る。

[直近 90 日の統計](../../../reports/stats/stats.json) で `replay_buffer_impl.cpp` は変更 14 回で、`src` 配下でこれを超えるファイルは 5 本だった。発生条件は限られるが、変更が集中するため `urgency` を 2 から 3 に上げた。

## 事象

[既存のヒントのテスト](../../../src/core/base/src/replay_buffer_test.cpp#L4458) と同じ 1 lane、容量 8、`n_step = 1`、`actor_approx` と推定器に `muzero.unroll_steps = 2` を組み合わせ、有限のヒント付きの継続する遷移を 3 回入れる。

- 論理位置 0 が必要とするのは位置 1 のヒントである。2 回目の書き込みでは確定済み 2 行に対し [GetLogicalReadyRange](../../../src/core/base/src/replay_buffer_impl.cpp#L269) の末尾が `2 − 1 − 2 = −1` となり、[CompleteReady](../../../src/core/base/src/replay_buffer_impl.cpp#L357) はまだ位置 0 を処理しない。
- 3 回目で末尾が 0 になる。[Push](../../../src/core/base/src/replay_buffer_impl.cpp#L1745) から渡される今回のヒントは位置 2 である。[CompleteReady の時点の検査](../../../src/core/base/src/replay_buffer_impl.cpp#L405) は `expected_logical=1 actual_logical=2` となり例外を送出する。

[unroll の検査](../../../src/core/base/src/replay_buffer_test.cpp#L5432) では `actor_approx` を指定していない。

## 影響

容量が十分でも共通 API の呼び出しが最初の優先度を確定するところで失敗する。ヒントの欠落や値の異常が原因ではない。通常の DQN で使う `unroll_steps = 0` はこの例に当たらない。

## 対応方針

併用を認めるなら必要な時点のヒントを確定まで保持する。扱わない組み合わせなら `actor_approx` と unroll の値を示して構築時に拒否する。定数の割引率で unroll が 0、1、2 のときの継続、終端と打ち切りを確かめる。[318 の変更時の条件](../../wiki/concepts/framework/318_rl_core.md#変えるときの条件) に沿って、正常な経路で初期優先度の確定時点と同じ seed の抽選列を保ち、Push と Sample の速度が落ちないことを比べる。

## 対応内容
