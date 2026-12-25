---
id: issue-20261220-fff6bc
title: PER の優先度を更新した後に、並行して読んだ古い可視化データが新しい版のキャッシュに戻る
status: 未着手
raised: 2026-12-20
phase: 監査
scope: DefaultReplayBuffer::GetTensorVector の PER_VALUES・PER_DIST と UpdatePriorities
kind: コード
area:
  - 318_rl_core
type: 不具合
domain: 学習基盤
ai_judge: 残件有り
ai_judged: 2026-12-25
docs:
  - docs/design/150_replay_buffer.jp.md
rfd:
priority: 中
depends: []
parent:
value: 3
urgency: 3
risk: 3
size: 3
wsjf: 3
resolved:
resolution:
memo:
tags: []
---

## 背景

[設計 150](../../design/150_replay_buffer.jp.md#73-エラーと並行性) では優先度の更新を metadata のロックで保護する。[既存課題の群 13](issue-20261111-d1d12b.md) には版の比較が常に一致するという整理の候補がある。版の比較を消しても古い値の再登録は防げず、ここでは更新後の値を読む契約を扱う。replay_buffer_impl.cpp は [直近 90 日](../../../reports/stats/stats.json) に変更 12 回で、これを超える src 内の cpp は 6 本なので urgency を 2 から 3 に補正した。

## 事象

1. 読み手が [GetTensorVector](../../../src/core/base/src/replay_buffer_impl.cpp#L2392) で `PER_DIST` のキャッシュに当たらず、[優先度の写し](../../../src/core/base/src/replay_buffer_impl.cpp#L1242) と総量から分布を作る。[2426 行](../../../src/core/base/src/replay_buffer_impl.cpp#L2426) で metadata のロックを解く。storage の共有ロックは保持する。
2. 書き手が [UpdatePriorities](../../../src/core/base/src/replay_buffer_impl.cpp#L2205) で現在のキーに異なる優先度を適用する。storage の排他ロックは要らない。[InvalidateAccessorCacheForPriority](../../../src/core/base/src/replay_buffer_impl.cpp#L2251) が版を増やし、全項目を消して更新が完了する。
3. 読み手が [2460 行](../../../src/core/base/src/replay_buffer_impl.cpp#L2460) へ進む。[StoreTensorVectorCache](../../../src/core/base/src/replay_buffer_impl.cpp#L2272) は抽出時の版を受け取らず、登録時の版を古い値に付ける。`PER_VALUES` も同じ順序を取り得る。

## 影響

例えば質量が 1 対 1 の 2 件を 3 対 1 に更新しても、その後に始めた別の読み出しまで 0.5 対 0.5 を返し得る。次に無効化されるか追い出されるまで表示が実際の抽選とずれる。抽選木の更新自体には影響しない。

## 対応方針

優先度の抽出時の版と登録時の版が違えばキャッシュへの登録を見送るなど、既存のロック順を保って書き戻しを防ぐ。抽出と登録の間に更新を挟み、更新完了後に始める読み出しで両キーの新しい値を確認する。通常のヒットと Push 後の無効化、同じ seed の抽選列、更新と抽選の実時間も比較する。

## 対応内容
