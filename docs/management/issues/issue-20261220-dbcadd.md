---
id: issue-20261220-dbcadd
title: ImageCls の混合相手が同じラベルでも target_prob_mix_norm の分母が異なるラベル用のままになる
status: 未着手
raised: 2026-12-20
phase: 監査
scope: ImageClsLearner の Mixup・CutMix の学習指標
kind: コード
area:
  - 324_dqn
type: 不具合
domain: 学習基盤
ai_judge: 残件有り
ai_judged: 2026-12-25
docs:
  - docs/experiments/image-cls/imagecls/2026-06-25_food101-scratch.md
rfd:
priority: 中
depends: []
parent:
value: 3
urgency: 2
risk: 2
size: 3
wsjf: 2.3
resolved:
resolution:
memo:
tags: []
---

## 背景

[Food-101 の実験記録](../../experiments/image-cls/imagecls/2026-06-25_food101-scratch.md#L295) は、混ぜたラベルへの確率を平滑化込みの理論上の上限で割った指標として比較している。

## 事象

- [ApplyMix](../../../src/algo/imagecls/src/image_cls_agent.cpp#L269) は randperm で相手を選ぶ。自分自身や同じラベルの別画像も選べる。
- [UpdateFromBatch](../../../src/algo/imagecls/src/image_cls_agent.cpp#L428) はラベルの一致を区別せず、平滑化なしなら全行の平均を λ²＋(1−λ)² で割る。[テストの期待値](../../../src/algo/imagecls/src/image_cls_agent_test.cpp#L646) も同じ式を使う。
- 全行が同じラベルで λ＝0.5、平滑化なし、正解クラスの確率が各行 0.9 なら、混合後も正解は一つで分子は 0.9。分母は 0.5 なので指標は 1.8 になる。式による確認で、実測値ではない。

## 影響

確率を固定しても同じラベルの組の割合で指標が変わる。上限に対する比として読むと混合の有無やバッチ構成の違いを学習の進み具合と取り違える。損失計算は別である。

## 対応方針

上限と、予測分布が平滑化した教師に等しいときの基準値のどちらで比べるかを明記する。後者なら同じラベルの係数を合算してから基準値を計算する。同一・異なるラベルと混在を手計算で照合し、同じ seed で学習結果と乱数順を保ち、計測の実時間を比較する。

## 対応内容
