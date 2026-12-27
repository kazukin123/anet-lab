---
id: issue-20261225-eedfe8
title: 用語集が避ける語にした「尺度」「プロトコルプリセット」「継続長」が、現用の設計文書・トピック別まとめ・コードのコメントに残る
status: 未着手
raised: 2026-12-25
phase: 監査
scope: docs/design の 030・100・130・200・212・216・220・230 の日本語版、wiki のトピック別まとめ 5 本、コードのコメント 4 か所、検証資材の README 1 か所
kind: コード
area:
  - 322_env_individual
  - 324_dqn
  - 315_nn
  - 326_ppo
type: 不整合
domain: 学習基盤
ai_judge: 残件有り
ai_judged: 2026-12-27
docs:
  - CONTEXT.md
  - docs/design/220_atari_env.jp.md
  - docs/design/100_runtime_and_configuration.jp.md
  - docs/design/130_neural_networks.jp.md
  - docs/design/200_dqn_agents.jp.md
  - docs/design/212_rnd_lifelong_novelty.jp.md
  - docs/design/216_top_episode_memory.jp.md
  - docs/design/230_ppo_agents.jp.md
  - docs/design/030_user_guide_analysis.jp.md
rfd:
priority: 中
depends: []
parent:
value: 2
urgency: 1
risk: 1
size: 1
wsjf: 4
resolved:
resolution:
memo:
tags: []
---

## 背景

2026-12-25 の定常監査（観点 drift、範囲 `CONTEXT.md`）で、用語集の `_Avoid_` の語を、現用のコード・出荷の設定・設計文書で引いて見つけた。分類は用語ずれ。

- 「プロトコルプリセット」は、2026-08-27 の設定体系の移行（fd8d755b）で「プロトコルプロファイル」に改めた旧称である。
- 「尺度」は、2026-11-30 の ab5fd05a で「スケール」に改めた。このとき直したのは `AGENTS.md` の表と用語集で、既にあった文は残った。

近い課題は 2 つある。[issue-20261123-6bb71d](issue-20261123-6bb71d.md) はコードの名前・エラー文・tag に残る別の 3 語、[issue-20261123-c7c3ae](issue-20261123-c7c3ae.md) は RFD0195 の差分に出た行で、どちらもこの課題の行を含まない。

## 事象

- 「プロトコルプリセット」（用語集の [408〜410 行](../../../CONTEXT.md#L408)）
  - 設計 220 の [11 行](../../design/220_atari_env.jp.md#L11)・[149 行](../../design/220_atari_env.jp.md#L149)・390 行・[398 行](../../design/220_atari_env.jp.md#L398) と、設計 100 の [390 行](../../design/100_runtime_and_configuration.jp.md#L390) が使う。220 の 17・153・160 行と、設計文書の目録の 82 行は「プリセット」と書く。
  - 398 行は、用語集にある語としてこの旧称を挙げる。用語集の見出し「プロトコルプロファイル」は、設計文書に 1 度も出てこない。
  - コードでは [config_baseline_test.cpp の 90 行](../../../src/core/base/src/config_baseline_test.cpp#L90) のコメントと、[RFD0082 の検証資材の 17 行](../../../src/core/base/testdata/rfd0082/README.md#L17) が使う。
- 「尺度」（用語集の [729 行](../../../CONTEXT.md#L729)、`AGENTS.md` の避ける語の表）
  - 設計文書は 030 の 322 行、130 の [41 行](../../design/130_neural_networks.jp.md#L41)、200 の [186 行](../../design/200_dqn_agents.jp.md#L186)、212 の 208・286 行、216 の 55 行、230 の 228 行。130 の 41 行は「spec の尺度」と書くが、リンク先の設計 135 は「値のスケール」と書く。
  - コードのコメントは [ppo_math.cpp の 45 行](../../../src/algo/ppo/src/ppo_math.cpp#L45) と [atari5.py の 77 行](../../../apps/tools/atari5.py#L77)。
  - トピック別まとめは 110_runner_app・320_env_core・321_agent_core・324_dqn・326_ppo に 1 行ずつある。
- 「継続長」（用語集のスキップ長の [128 行](../../../CONTEXT.md#L128)）
  - [dqn_heads.hpp の 76 行](../../../src/algo/dqn/src/dqn_heads.hpp#L76) のコメントが「行動・継続長の軸」と書く。

## 影響

- 設計 220 が挙げる語で用語集を引くと、避ける語の行にしか当たらない。逆に用語集の見出しで設計文書を引いても 0 件になる。
- 「尺度」の行は、次に触る変更で、実装のレビューの避ける語の検索（[実装 レビュー観点](../../quality/impl.md) の項番 76）に当たり、そのたびに直すかどうかを決めることになる。

## 対応方針

語の置き換えだけで済む見立て。挙動は変わらない。

- 「プロトコルプリセット」「プリセット」（Atari の条件の組を指すもの）を「プロトコルプロファイル」に、「尺度」を「スケール」に、「継続長」を「スキップ長」にする。
- 設計 220 の §4.2 は [issue-20261225-8a5d1a](issue-20261225-8a5d1a.md) が同じ行を直すので、一緒に直す。
- ADR 0085 と、実験記録・RFD は当時の記録なので変えない。

## 対応内容
