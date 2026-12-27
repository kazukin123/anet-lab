---
id: issue-20261227-3ccafe
title: Atari の RAM 指標 1〜3 をゲーム共通とする ADR 0046 に、Montezuma で別の値を記録する例外が無い
status: 未着手
raised: 2026-12-27
phase: 監査
scope: 設計 220 §4.9 と ADR 0046 の番号の意味、配布する Atari.txt の Montezuma の定義
kind: 文書
area:
  - 322_env_individual
type: 不整合
domain: Env
ai_judge: 未確認
ai_judged:
docs:
  - docs/design/220_atari_env.jp.md
  - docs/adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md
  - docs/adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md
rfd:
priority: 中
depends: []
parent:
value: 2
urgency: 3
risk: 2
size: 2
wsjf: 3.5
resolved:
resolution:
memo:
tags: []
---

## 背景

[ADR 0046](../../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md#L27) は、RAM 指標の 1 を面クリア、2 をボス撃破、3 をボス命中の回数と決め、当てはまらないゲームでは番号を付けずに NaN にするとした。[同じ番号で別の意味を使う案](../../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md#L47) は、複数ゲームをまたいで列を読むときの混同を理由に退けている。

設計 220 は[直近 90 日の変更回数](../../../reports/stats/stats.json)が 27 回で、変更の多い文書に当たるため、urgency を 2 から 3 に補正した。

## 事象

- [設計 220 §4.9 の総則](../../design/220_atari_env.jp.md#L316) は同じ規約を掲げているが、[Montezuma の説明](../../design/220_atari_env.jp.md#L346) は面やボスの区切りが無いので 1〜3 を別の意味に使うとしている。
- [Atari.txt の定義](../../../apps/runner/config/Atari.txt#L1461) と [番号付け](../../../apps/runner/config/Atari.txt#L1603) は、順に到達した最大の部屋番号、訪れた部屋の数、鍵を取った回数である。[AtariEnvConfig::ReadRamMetrics](../../../src/env/atari/src/AtariEnv.cpp#L660) が番号と定義を結び、[AtariStepResult::GetScalar](../../../src/env/atari/src/AtariEnv.cpp#L1222) はこのゲームに番号があるので、実ゲームの完了時にその値を返す。
- [ADR 0046 冒頭の後発決定](../../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md#L3) には番号の意味を維持するとある。後発の [ADR 0104](../../adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md#L3) が扱うのは集計の単位・条件と未到達時の値で、ゲームによる番号の例外は記されていない。

- 2026-12-27 監査（drift、用語集）で [RAM メトリクスの説明](../../../CONTEXT.md#L417) と [配布設定の注記](../../../apps/runner/config/Atari.txt#L1432) を確認した。どちらも 1〜3 を面・ボスの指標とし、Montezuma の例外に触れていない。番号を横断比較するときには、[通常の Step での途中の値と実終端での確定値](../../design/220_atari_env.jp.md#L243) の区別も必要である。

## 影響

[同じ scalar の列](../../../apps/runner/config/Atari.txt#L1688) をゲーム横断で比較すると、例えばボスのいない Montezuma で開始の部屋から動かなかった 1 ゲームの `ram_metric.[2]` が 1 になり、ボスを 1 回倒したと読み違える。

## 対応方針

当時の判断と既存の記録は保ち、ADR 0046 に現行の例外と設計 220 への参照を添える。日英の §4.9 でも、1〜3 の意味を説明する箇所でこの例外に触れ、ゲームをまたぐ比較では Run の実効設定を照合するよう案内する。

## 対応内容
