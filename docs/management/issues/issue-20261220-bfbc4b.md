---
id: issue-20261220-bfbc4b
title: DQN の学習回数を数える値が単精度で増減しなくなり、更新が始まらないかループを抜けられない
status: 未着手
raised: 2026-12-20
phase: 監査
scope: Learner の更新回数の加算と消費、learner.update_interval と learner.replay_ratio
kind: コード
area:
  - 321_agent_core
  - 324_dqn
type: 不具合
domain: アルゴリズム
ai_judge: 残件有り
ai_judged: 2026-12-25
docs:
  - docs/design/200_dqn_agents.jp.md
rfd:
priority: 中
depends: []
parent:
value: 3
urgency: 3
risk: 5
size: 3
wsjf: 3.7
resolved:
resolution:
memo:
tags: []
---

## 背景

[設計 200](../../design/200_dqn_agents.jp.md#L476) の更新処理は、ためた値が 1 以上の間、学習を繰り返す。[以前の課題](issue-20261123-eb0a0c.md) で値域を検査するようになったが、正の整数の間隔と正の有限な比率でも加減算が進まない場合がある。dqn_learner.cpp は [直近 90 日](../../../reports/stats/stats.json) の変更が 16 回で、これを超える src 内の cpp は 1 本なので urgency を 2 から 3 に補正した。

## 事象

- [設定の検査](../../../src/algo/dqn/src/dqn_config.cpp#L68) と [加算量の計算](../../../src/algo/dqn/src/dqn_learner.cpp#L235) を通る 2 例。全行有効で学習可能になった後を考える。[earned_credit_](../../../src/algo/dqn/src/dqn_learner.hpp#L615) と [update_credit_](../../../src/algo/dqn/src/dqn_learner.hpp#L773) は float である。
- 比率を負、間隔を 67108864（2 の 26 乗）にすると、毎回の加算は 2 の −26 乗になる。[1931 行の加算](../../../src/algo/dqn/src/dqn_learner.cpp#L1931) は 16777216 回で 0.25 に達する。次の加算は単精度の隣り合う値のちょうど中間になり、最近接偶数丸めで 0.25 に戻る。以降も 1 に届かない。
- DefaultDQN で lane 数とバッチ件数をともに 32、比率を 67108864 にすると、最初の加算結果が 67108864 になる。[更新後の減算](../../../src/algo/dqn/src/dqn_learner.cpp#L2020) で 1 を引いても同じ値に丸められる。[ループ条件](../../../src/algo/dqn/src/dqn_learner.cpp#L1935) は真のままである。

## 影響

前者ではいつまでもモデルが更新されず、後者では学習結果が `result_list` に増え続け、呼び出し元へ戻れない。通常の配布設定での発生は確認していない。

## 対応方針

更新量が進まない設定を構築時に検出するか、整数の回数と端数の扱いを見直す。部分的な有効行も含める。長い学習を回さずに 0.25 と 67108864 の境界で加減算を確認し、通常設定の更新 step、同じ seed の抽選列、実時間を比較する。

## 対応内容
