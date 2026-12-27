---
id: issue-20261227-fefadd
title: 設計 230 の評価間隔の説明では、PPO の最初の評価時点を特定できない
status: 未着手
raised: 2026-12-27
phase: 監査
scope: docs/design/230_ppo_agents.jp.md の §10 と run.eval_schedule.[tag] の発火条件
kind: 文書
area:
  - 326_ppo
  - 318_rl_core
type: 不整合
domain: 学習基盤
ai_judge: 未確認
ai_judged:
docs:
  - docs/design/230_ppo_agents.jp.md
  - docs/design/140_observability.jp.md
  - docs/adr/0070-eval-schedule-skips-warmup-fires-by-default-and-shifts-with-offset.md
rfd:
priority: 中
depends: []
parent:
value: 2
urgency: 2
risk: 2
size: 1
wsjf: 6
resolved:
resolution:
memo:
tags: []
---

## 背景

[設計 230 の §10](../../design/230_ppo_agents.jp.md#L408) は、`interval` の区切りをまたいだ最初の `LearnEvent` で評価が 1 回発火すると説明する。[ADR 0070](../../adr/0070-eval-schedule-skips-warmup-fires-by-default-and-shifts-with-offset.md#L3) の `offset` と `warmup_count` もこの評価に効く。

## 事象

- [CartPole の配布設定](../../../apps/runner/config/CartPole_ppo.txt#L67) は 1 rollout で learn step が 16 進み、`interval = 80` である。[SerialTrainRunner::DoStep](../../../src/core/base/src/trainer.cpp#L648) は学習後に `LearnEvent` を通知し、[その後にカウントを加算する](../../../src/core/base/src/trainer.cpp#L669)。このため通知の値は 0、16、32、48、64、80 と進む。
- [設定の読み込み](../../../src/core/base/src/trainer.cpp#L946) の既定は `offset = 0`、`warmup_count = 1` である。[EpisodeEvalObserver::OnLearn](../../../src/core/base/src/observers.cpp#L675) は `offset` に達してからその分を引き、[IntervalGate::ShouldFire](../../../src/core/base/include/anet/util.hpp#L285) の先頭の発火を指定回数だけ抑止する。上の例で初回の評価は 6 回目の更新後、通知上の learn step 80 になる。
- 同じ間隔で `offset = 32`、`warmup_count = 0` にすると、80 では発火せず、32 と 112 で発火する。[共通のテスト](../../../src/core/base/src/episode_end_test.cpp#L631)にも初回の抑止と間隔の起点を変える例がある。

## 影響

評価の開始を遅らせた Run や、最初の更新直後も評価する Run では、§10 の間隔だけで想定した時点に評価が現れない。通知の learn step と評価した重みの更新回数も対応を取り違えやすい。

## 対応方針

§10 に [設計 140 の発火条件](../../design/140_observability.jp.md#L328) への案内を置き、CartPole を例に通知が加算前の値を持つことと、既定の初回評価が何回目の更新後かを記す。`offset` と `warmup_count` を変えた場合も照合する。

## 対応内容
