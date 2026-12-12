---
id: issue-20261202-6fcfdc
title: PPO の行動別メトリクスが負号付きのゼロを行動0のキーとして受け付ける
status: 未着手
raised: 2026-12-02
phase: 監査
scope: PPO の行動別統計の購読と値の取得
kind: コード
area:
  - 326_ppo
type: 不具合
domain: アルゴリズム
ai_judge: 残件有り
ai_judged: 2026-12-02
docs:
  - docs/design/230_ppo_agents.jp.md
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

PPO の行動別メトリクスは、キーの末尾に数字を並べて行動番号を指定する。設計では、数字以外を含むキーは未知キーとして扱う。[設計230 §9.3](../../design/230_ppo_agents.jp.md#93-行動ごとの鍵)

## 事象

`ParseActionIndex` は符号付きの整数に `std::from_chars` で変換し、負の値を除く。`-0` は変換結果が 0 なので、この検査を通る。`IsDeviceStatKey` による購読判定と `GetScalar` による値の取得は同じ関数を使う。既存テストは負の `-1` と文字を含むキーを確認している。[解析](../../../src/algo/ppo/src/ppo_learner.cpp#L60)・[購読判定](../../../src/algo/ppo/src/ppo_learner.cpp#L114)・[読み出し](../../../src/algo/ppo/src/ppo_learner.cpp#L150)・[テスト](../../../src/algo/ppo/src/ppo_learner_test.cpp#L384)

## 影響

Train の LEARN で `action_prob_-0` だけを購読しても device 統計が有効になり、グラフには行動0の確率が出る。`action_freq_-0` も同じ理由で行動0の頻度を返すため、設定の誤記を値から見分けられない。

## 対応方針

接尾辞に十進数字だけを受け付け、数値への変換と行動数の境界を区別する。`-0` と `-00` の購読・取得、通常の `0`、範囲外の番号を確かめる。購読なしで統計を計算しない契約を維持する。

## 対応内容
