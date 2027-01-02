---
title: エピソード長の汎用メトリクス化と評価セッションの実行ログ
page_kind: サマリ
material: "[[docs/memo/done/0075_episode_steps_and_eval_session_log_10rfd.md|0075_episode_steps_and_eval_session_log_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
  - "[[docs/wiki/concepts/framework/317_metrics.md|317 可視化・メトリクス]]"
  - "[[docs/wiki/concepts/subjects/atari.md|Atari横断]]"
updated: 2026-11-28
---
# エピソード長の汎用メトリクス化と評価セッションの実行ログ

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[エピソード長の汎用メトリクス化と評価セッションの実行ログ](../../../memo/done/0075_episode_steps_and_eval_session_log_10rfd.md) blob:24a5050fd2a5635d2375a90817c8751ba9ce215f

## 要点

- Atari の評価エピソードが長引くと、次回発火時の待ち合わせが学習時間に影響する。
- エピソード長を Runner 共通の episode_steps として集計する。
- 個体単位の Env では完了 step を含む lane ごとの長さ、共有エピソードではバッチ全体の Step 呼び出し回数とする。
- 共有エピソードの長さに lane 数は掛けない。
- 評価セッションの開始・終了を info で残し、Viewer で引ける指標名を実行ログにも用いる。

## 内容

### エピソード長を数える単位

`episode_steps` は Env の `Step()` 呼び出し回数で、エピソードを完了させた呼び出しも含む。lane ごとにエピソードが終わる環境は各 lane で数え、バッチ全体で一つのエピソードを扱う環境はバッチへの呼び出しを1回と数える。Atari の frameskip 前の生フレーム数とは単位が異なる。

### 報酬との対応

エピソード報酬と同じ開始・完了時点で長さを集計し、採用したエピソードの報酬とステップ数を対応させて返す。`$runner mean.episode_steps`、`max.episode_steps` などの集約で読む。平均と最大の両方を評価に記録すると、一部の長いエピソードだけがセッションを引き延ばしていないかを見分けられる。GridMaze 固有の同じ値は Runner の指標へ移し、Atari のゲーム長・生フレーム数は用途が異なるため別に保つ。

### 評価の実行ログ

起動時の予定行に評価エピソード数とバッチサイズを出し、各セッションの開始と終了には実際の学習・経験ステップを出す。終了行の所要時間は同期とリセットから評価ループ、完了通知までを含む。背景評価と並行して学習が進むので、この秒数だけから学習スレッドの待ち時間は求められない。

## 主要な概念

- [評価と比較の条件](../../concepts/measurement/evaluation.md)
- [317 可視化・メトリクス](../../concepts/framework/317_metrics.md)
- [Atari横断](../../concepts/subjects/atari.md)
