---
id: issue-20261220-bfdee6
title: Metrics Viewer で取得中に Workspace の切り替えに失敗すると読み込み表示が残る
status: 未着手
raised: 2026-12-20
phase: 監査
scope: onWorkspaceChanged が古い取得を打ち切った後の読み込み表示
kind: コード
area:
  - 120_metrics_viewer
type: 不具合
domain: UI
ai_judge: 残件有り
ai_judged: 2026-12-27
docs:
  - docs/design/210_metrics_viewer.jp.md
rfd:
priority: 中
depends: []
parent:
value: 2
urgency: 2
risk: 1
size: 2
wsjf: 2.5
resolved:
resolution:
memo:
tags: []
---

## 背景

切り替え前の取得は古い結果を表示しないように中止する。[読み込み表示](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L2662) はメタデータの取得とグラフの取得が共用している。

## 事象

- 通常表示で Auto Reload はオフとする。手動 Reload で [refreshMetadata](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3251) が読み込み表示を出し、`runs.json` が返る前に別の Workspace を選ぶ。
- [onWorkspaceChanged](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3153) は取得を中止し `metadataRevision` を増やす。元の取得は [finally](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3297) で世代が一致しないので表示を消さない。
- 切り替えの POST が通信エラーになると [失敗の分岐](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3195) は通知して戻る。選択欄は操作可能に戻るが、次のメタデータ取得が始まらず、ほかに取得が無ければ表示を消す処理が無い。

- 2026-12-27 監査: 切り替え先が消えて POST が 404 `unknown_workspace` を返し、切り替え前の workspace が引き続き一覧にある場合も、[onWorkspaceChanged](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3211) は [一覧の再取得](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3143) と通知だけで戻る。中止した [refreshMetadata の終了時](../../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js#L3328) は世代が違い、この分岐でも読み込み表示を消す処理が無い。

## 影響

切り替えが失敗して通信が終わったあとも処理中に見える。利用者は古い Workspace のまま待ち続けることになる。

## 対応方針

切り替えで打ち切った取得の読み込み表示を解除する。遅らせた `runs.json` と失敗する POST で、選択欄、通常とスクリーンショット用の両方の表示を確認する。後続の取得が始まった場合に古い失敗がその表示を消さないことも確かめる。

## 対応内容
