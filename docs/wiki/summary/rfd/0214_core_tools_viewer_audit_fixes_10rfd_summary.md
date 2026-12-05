---
title: 監査で見つかった基盤・道具・Metrics Viewer の不具合と小さな整理 10 件の案
page_kind: サマリ
material: "[[docs/memo/0214_core_tools_viewer_audit_fixes_10rfd.md|0214_core_tools_viewer_audit_fixes_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/312_util.md|312 ユーティリティ]]"
  - "[[docs/wiki/concepts/framework/316_config.md|316 設定管理]]"
  - "[[docs/wiki/concepts/framework/317_metrics.md|317 可視化・メトリクス]]"
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/framework/311_dev_tools.md|開発プロセス・開発ツール・テスト基盤（311）]]"
  - "[[docs/wiki/concepts/apps/120_metrics_viewer.md|Metrics Viewer]]"
  - "[[docs/wiki/concepts/apps/110_runner_app.md|RunnerApp（110）]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
updated: 2026-12-02
---
# 監査で見つかった基盤・道具・Metrics Viewer の不具合と小さな整理 10 件の案

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0214　監査で見つかった基盤・道具・Metrics Viewer の不具合と小さな整理 10 件（空白の判定、JSON の空のオブジェクト、転送先のログのパス、補助ファイルの書き込みの失敗、NN の同名の入力と branch、Optuna の試行の終端とメトリクスの開き方、Viewer の統計と同値の極値、設計 200 の構築の手順）](../../../memo/0214_core_tools_viewer_audit_fixes_10rfd.md) blob:7d79565e87c70f83fb4dc9b650ea96b6b66870b9

## 要点

- 暫定の起票で、確定した決定は無い。§5〜§7 は §4 の未決表の暫定の既定を前提にした試案である。
- 起点は、Codex のリセット権の期限が近いので、別のワークツリーで振る連続行動の PPO と並べてもう 1 本振りたいという開発者の発言である。2026-12-01 の全領域の監査で起票した課題から、連続行動の PPO の作業と触る場所が重ならず、判断の要らないものを、本 RFD（基盤・道具・Viewer・設計文書の 10 件）と RFD0215（MuZero の 5 件）に分けた。
- 題材は 10 件。入力の端で起きる不具合（`TrimCopy` の空白の判定、JSON の空のオブジェクトが null になる、転送先のログのパスの表記、Network の入力と同名の branch）、失敗の取りこぼし（個別の JSON・設定・DOT の書き込みの失敗、Optuna の `run-trial` の試行が RUNNING に残る）、同じ規則の写し（Optuna のメトリクスの開き方、Viewer の全期間の統計と範囲統計、LOD と射影の同値の極値の選び方）、文書の食い違い（設計 200 の構築の手順）である。
- 変わる挙動は §5.1 の表の 9 行に限る。出荷している設定の Run の結果は変えず、Network の入力と同名の branch は出荷している設定に無い。
- 範囲外に置いたものは、NN の設定の読み取りの同じ種類の符号の扱い、同名の branch を構築時に止めることと body output の参照元、通常の通知の文字列の変換、画像の tag の衝突、`run-study` の探索空間、Viewer の step の端と LOD の平均の計算である。起票の候補として未決表に残した。
- 挙動が変わらないことは、RFD0103 の検証資材の 6 構成で、全 scalar・定義の記録・WARN と ERROR の行・個別の JSON と設定と DOT を前後で比べて確かめる。毎 forward の bind の読み取りは、Release の交互の実行で速さを比べる。
- `run-trial` は不正な `--nhead` と固定した `d_model` との不整合を試行作成前に検査する。補助ログは書き出し後の flush までを検査し、同じ種類・タグの失敗を一度だけ知らせる。

## 内容

### 問題とゴール

10 件は、どれも課題の対応方針に直す形が書いてある。ゴールは、10 件が片付くこと、直しで変わる挙動を §5.1 の行に限ること、毎 forward の経路の速さを落とさないことである。連続行動の PPO の作業と同じファイルを触る課題は入れず、PNG・動画の失敗と tag の衝突は判断が残る別の課題に残した。

### 現状

`TrimCopy` は、文字列のバイトをそのまま空白の判定に渡し、同じヘッダの `ToLower` だけが 0〜255 の値に直している。`round_numbers` は、空のオブジェクトを null にする。標準出力の転送先のログだけが、パスを UTF-8 でない既定の表記で出す。個別の JSON・設定・DOT の 6 か所は、ファイルを開いた結果も書いた結果も確かめない。通常の Forward だけが、入力と同名の branch の出力を後の branch に読ませ、builder・部分 Forward・構造図は入力を優先する。Optuna の `run-trial` は、試行を作ったあとの想定外の例外を捕まえない。Optuna と道具の共通の部品は、同じ選び方を別々に持つ。Viewer は、同じ逐次の統計の式と、同じ同値の極値の選び方を 2 か所ずつに書く。設計 200 は、今は無い関数を構築の手順として案内する。

### 未決表に置いた既定

`TrimCopy` は各バイトを 0〜255 の値で判定する。`round_numbers` は空のオブジェクトを空のオブジェクトとして返す。転送先のログは、ほかのパスのログと同じ UTF-8 の表記を使う。個別のファイルの失敗は、種類と tag の組ごとに Run で 1 回 WARN を出して Run を続け、JSON は `metrics.jsonl` へも書く。bind の各項の参照元は構築時に決め（入力にあれば入力）、通常の Forward・部分 Forward・構造図がそれを使う。body output の参照元は今のままにする。Optuna は、`--nhead` を 1 以上に限り、`run-trial` で固定した組を試行の前に確かめ、試行を作ったあとの想定外の失敗を `run-study` と同じく FAIL にする。メトリクスは道具の共通の部品で、BOM を読み飛ばす文字コードを渡して開く。Viewer は、統計の足し込みと組み立ての部品 `ScalarStatsAccumulator` と、同値の極値の選び方の部品 `LodExtremeOrder` を置く。設計 200・130・140・210 と Optuna の利用ガイドを追随させる。

### 条件付きの仕様と受入

仕様は、変わる挙動の表（課題・条件・今・直したあと）と、補助ファイルの失敗の WARN の文言である。受入は、課題ごとのテスト（C++ は `[rfd0214]` のタグ、Python は今のテストのファイル、Java は今のテストのクラス）、消す名前と写しが検索で残らないこと、文書と英訳の blob、6 構成の前後の比較、速さの比べ、既存のテストの全部である。

## 主要な概念

- [312 ユーティリティ](../../concepts/framework/312_util.md)
- [316 設定管理](../../concepts/framework/316_config.md)
- [317 可視化・メトリクス](../../concepts/framework/317_metrics.md)
- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [開発プロセス・開発ツール・テスト基盤（311）](../../concepts/framework/311_dev_tools.md)
- [Metrics Viewer](../../concepts/apps/120_metrics_viewer.md)
- [RunnerApp（110）](../../concepts/apps/110_runner_app.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [314 テンソル処理](../../concepts/framework/314_tensor.md)
