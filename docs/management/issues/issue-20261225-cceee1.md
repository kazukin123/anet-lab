---
id: issue-20261225-cceee1
title: 行動の名前を画面に出す仕組みが Env の View ごとに 3 通りあり、DropMerge と GridMaze は Env の行動の一覧を View に書き写している
status: 未着手
raised: 2026-12-25
phase: 監査
scope: AtariView・ImageClsView・DropMergeView・GridMazeView の行動の名前の取り方
kind: コード
area:
  - 319_gui
  - 322_env_individual
type: リファクタリング
domain: UI
ai_judge: 残件有り
ai_judged: 2026-12-27
docs:
  - docs/design/160_applications_and_tools.jp.md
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

2026-12-25 の監査（観点 refactor、範囲 319_gui）で見つけた。分類は「1 関心 1 機構違反」と「分岐で書いた対応表」。開発者には質問していない。

行動の名前は、Env の仕様の `ActionSpec.value_labels` が持つ。Evaluation Actions・Evaluation Trace・メトリクスの probe は、これを読む。

変更回数は、改名の前のパスを足しても Env の View はどれも 90 日で 4 回以下で、上位 5% の境（11 回）に届かないので、urgency は補正していない。

## 事象

- 仕様から 1 回だけ読む: [AtariView](../../../src/env/atari/src/AtariView.cpp#L224) は、最初の通知で `value_labels` を受け取り、メンバに持つ。
- 仕様を更新のたびに写す: [ImageClsView](../../../src/env/imagecls/src/ImageClsView.cpp#L243) は、表示データを作るたびに `event.env->GetSpec()`（仕様を値で返す）を呼び、名前の列を写す。
- 仕様を読まず、View に書き写す。
  - [DropMergeView](../../../src/env/dropmerge/src/DropMergeView.cpp#L547) は、補助データの `action_mode` を 0〜3 の数で場合分けし、`NOOP`・`LEFT`・`DROP`・`RIGHT`・`F_LEFT`・`F_RIGHT`・`DROP_n` を組み立てる。同じ一覧を [DropMergeEnv](../../../src/env/dropmerge/src/DropMergeEnv.cpp#L285) が行動モードごとに `value_labels` へ入れている。View が `action_mode` を読むのは、この名前のためだけである。
  - [GridMazeView](../../../src/env/gridmaze/src/GridMazeView.cpp#L79) は `Up`・`Left`・`Down` を条件式で並べ、それ以外の番号をすべて `Right` と出す。同じ一覧は [GridMazeEnv](../../../src/env/gridmaze/src/GridMazeEnv.cpp#L180) にある。
- 今は、書き写した文言と `value_labels` は一致している。
- LunarLander は番号だけ、CartPole は向きの矢印だけを出す。名前を出していないので、対象にしない。

## 影響

DropMerge か GridMaze で行動を足す・並べ替える・改名すると、Evaluation View だけが古い名前を出し、隣の Evaluation Actions や Trace の表と違う名前になる。DropMerge では行動モードを 1 つ足すたびに、Env と View の 2 か所の場合分けを直す。学習・評価の値には影響しない。

## 対応方針

`value_labels` を最初の通知で 1 回だけ受け取る AtariView の形に、ImageCls・DropMerge・GridMaze をそろえる。受け取りと、範囲を確かめて名前を引く処理は、View の基底（[ViewBase](../../../src/core/base/include/anet/gui.hpp#L300)）か小さな部品に 1 つ置く。表示データの作成は学習・評価のスレッドと画面のスレッドの両方から呼ばれうるので、1 回だけの受け取りは AtariView と同じく排他つきにする。

- 画面に出る文言は変えない。範囲の外の番号のときの表示（GridMaze の `Right`、DropMerge の `UNKNOWN`）だけは、そろえると変わるので、どれにするかを先に決める。
- 補助データの `action_mode` は、View が読まなくなっても残す。DropMerge の Env のテストが鍵の数と値を固定している。
- 性能の区分は「軽くなる」。ImageCls が更新のたびに行う仕様の写しが無くなる。更新は表示の周期でしか起きないので、差は小さい。
- これらの View の表示データを名指しするテストは 0 件（検索語 `CreateViewData`・`Data::Create`・`View.hpp`。当たるのは基底を確かめる代役の View だけ）。直す前に、行動モード 4 種と GridMaze の 4 行動について、出る名前を固定するテストを足す（[issue-20261225-7f7119](issue-20261225-7f7119.md)）。

## 対応内容
