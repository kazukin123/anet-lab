---
title: NN・設定・Env 個別の挙動を変えない整理と道具のテストの案
page_kind: サマリ
material: "[[docs/memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md|0211_nn_config_env_refactors_and_tool_tests_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/316_config.md|316 設定管理]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
  - "[[docs/wiki/concepts/framework/311_dev_tools.md|開発プロセス・開発ツール・テスト基盤（311）]]"
  - "[[docs/wiki/concepts/apps/120_metrics_viewer.md|Metrics Viewer]]"
updated: 2026-12-02
---
# NN・設定・Env 個別の挙動を変えない整理と道具のテストの案

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0211　NN と設定の部品・Env 個別の、挙動を変えない整理と、道具のテストの追加](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md) blob:f3354bbb00429b749803c68d223c92d82ad89d7d

## 要点

- 暫定の起票で、確定した決定は無い。§5〜§7 は §4 の未決表の暫定の既定を前提にした試案である。
- 起点は、SIL のあとに別の枠へ渡す実装待ちの RFD を用意したい、確かめる余裕が無いので質問の要らない危うさの小さいリファクタリングを先にしたい、という開発者の発言で、置き場ごとに 3 本（RFD0210・本 RFD・RFD0212）に分けた。
- 題材は 10 件。NN の写し（Network の走査、SN の式、重みの写しの対）、設定と変換の写し（ProfiledValue の有無の判定、報酬の変換と clip）、DropMerge の Env の作り（Step の分割、エピソード統計のまとまり）、道具のテストの穴（BTR 変換、Optuna の途中失敗、Viewer の容量・Copy Name・分割した数列）である。
- 挙動は変えない。外から見える違いは、`shared_ptr` で持たない `LunarLanderEnv` の Reset と Step が止まらなくなることだけである。
- 公開ヘッダの変更は、`Config` に「設定キー自体か配下が書かれているか」を答える protected の口を 1 つ足すことだけである。
- 振る舞いが変わらないことは、RFD0103 の検証資材の 6 構成に SN の 2 構成を足した 8 構成の短い Run で、時間と資源を除く全 scalar を前後で比べて確かめる。速さは Release の交互の測定で確かめる。
- 重みは source の登録順で照合し、後続の名前が欠けてもそれまでの即時コピー結果を保つ。DropMerge の行動方式別の比較や Viewer の Reload、BTR 変換は個別の検証資材で確かめる。

## 内容

### 問題とゴール

10 件は、どれも課題の記録に直し方が書いてあり、挙動を変えずに直せる。ゴールは、対応方針の直しが済むこと、正しい設定の Run の結果を変えないこと、道具の 3 件はテストを足すだけで本体を変えないことである。対の並びを持っておく案、clip が無効のときの割合の書き方と初期値の食い違い、scaler の `GetScalar` の並び、観測の正規化の Factory の位置引数、DQN と ImageCls の SN の見張りの写しは、測定か判断が要るか別の関心なので、範囲の外に置いた。

### 現状

Network の branch・struct・block・module の入れ子は 6 か所に写され、null の飛ばし方が違う。SN の行列化・分母・無効の判定・単位化は 3〜5 か所ずつ、`kEps` は 4 か所にある。`CopyTo` と `SoftCopyTo` は名前で対にする処理を別々に持つ。DefaultDQN の設定は ProfiledValue の有無を 3 通りに調べ、通らない上書きの接頭辞の分岐を持つ。scaler は clip と割合を 4 か所、報酬の変換を 2 回ずつ書く。DropMerge の Step は約 270 行で、行動の解釈が 4 か所、果物のループが 8 か所、盤面の float の写しが 2 回ある。エピソード統計は 5 か所へ同じ形で書く。BTR 変換・Optuna の途中失敗・Viewer の容量とコピーと分割の復号には、通すテストが無い。

### 未決表に置いた既定

走査は Body の内部の関数 1 つにし、null は 1 か所で飛ばす。SN の式は `nn_impl.cpp` の中の関数に寄せ、公開の口は変えない。重みの対は呼ぶたびに作る内部の関数 1 つにする。ProfiledValue の有無は `Config` の新しい口で調べ、RFD0194 の集計の道具の並びにその名前を足す。scaler は clip の関数と変換の関数を 1 つずつにし、食い違いはそろえない。DropMerge は Step を 4 つの private の関数へ分け、行動を 1 回で解釈し、合体スコアを今と同じ順で足す。盤面は観測の Tensor を参照で持つが、受け手が書き換えないと確かめられなければ int8 の複製を持つ。エピソード統計は 1 つの型にまとめる。道具のテストは対象の隣に足し、本体は変えない。Viewer の設計文書のテストの表に 1 行足す。

### 条件付きの仕様と受入

仕様は、`Config` に足す口の宣言の草案と、その答えを決める表である。受入は、検索で写しの件数が減ったこと、直す前のコードで記録した値と一致する特性テスト、道具の 3 つのテスト（破壊の確かめを含む）、8 構成の全 scalar の前後一致、Release の速さの比較、Viewer の設計文書の和英の行を見る。これらは暫定の既定を採った場合の試案で、実装の入口のレビューで見直す。

## 主要な概念

- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [316 設定管理](../../concepts/framework/316_config.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
- [開発プロセス・開発ツール・テスト基盤（311）](../../concepts/framework/311_dev_tools.md)
- [Metrics Viewer](../../concepts/apps/120_metrics_viewer.md)
