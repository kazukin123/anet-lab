---
title: Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件の案
page_kind: サマリ
material: "[[docs/memo/0210_runner_metrics_core_refactors_10rfd.md|0210_runner_metrics_core_refactors_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/317_metrics.md|317 可視化・メトリクス]]"
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
  - "[[docs/wiki/concepts/apps/110_runner_app.md|RunnerApp（110）]]"
updated: 2026-12-02
---
# Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件の案

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0210　Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件（設定の記録のファイル名、RunManager と EvalRunner の分割、episode group の対応、メトリクスの宣言の語と定義、Evaluation Trace の列、probe、観測のキー、テストの文字列）](../../../memo/0210_runner_metrics_core_refactors_10rfd.md) blob:4a1a01e495071a3bc25d716eed234c69b31a1f45

## 要点

- 暫定の起票で、確定した決定は無い。§5〜§7 は §4 の未決表の暫定の既定を前提にした試案である。
- 起点は、見る余裕が無いので、質問の要らない危険の少ないリファクタリングを先にしたいという開発者の発言である。種別がリファクタリングで判断が残らない課題を、置き場ごとに 3 本（本 RFD・RFD0211・RFD0212）にまとめた。
- 題材は 10 件。同じ規則の写し（設定の記録のファイル名、episode group と lane の対応、観測のキーの解き方、宣言の語と種類の対応、テストの文字列）、長い関数（RunManager と ObserverFactory のコンストラクタ、EvalRunner の 1 step）、文字列で持つ種類（解決済みの定義、Evaluation Trace の列）、使われない probe と写しの集計である。
- 割り当てた 11 件のうち、Agent の拡張点から Notifier の引数を外す課題（8cf911）は、テストの細工を移す先の判断が残るので外した。
- 挙動は変えない。わざと変えるのは、probe が値を取れないときの WARN の文言の中のクラス名だけである。課題が「別に決める」とした食い違い（graph の宣言の文法、宣言の語の 2 つの食い違い、観測のキーの空の subkey の扱いなど）は揃えない。
- 公開の口は、`BatchEnvSpec` の group と lane の対応の 4 関数、`MetricsLogger::ConfigDumpFileName`、`StepTraceColumnSpec` の種類の値と `StepTraceDisplay`、解決済みの定義の共通の欄、`TensorVectorProbe` と `SelectIdxExtractor` を足すか変える。観測のキーを分ける関数は内部のヘッダ `rl_impl.hpp` に置く。
- 挙動が変わらないことは、RFD0103 の検証資材の 6 構成（評価停止）に評価を通す 1 構成を足した 7 構成で、全 scalar・定義の記録・WARN と ERROR の行を前後で比べて確かめる。毎 step の経路は Release の交互の実行で速さを比べる。
- group と lane の対応は `BatchEnvSpec` に集め、EvalRunner の二つの生成経路で seed・lane 数・session の違いを保つ。速度は変更後の中央値を変更前の最小値と比べる。

## 内容

### 問題とゴール

2026-11-03〜23 のリファクタリング候補の抽出と定常整備で見つかった 10 件は、どれも課題の対応方針に直す形が書いてある。ゴールは、10 件が片付くこと、挙動を変えないこと、毎 step の経路の速さを落とさないことである。graph の宣言の文法を揃えること、宣言の語の食い違いと trace の集約の接頭辞の判定を揃えること、観測のキーと 2 つの probe の食い違いを揃えること、lane ごとの書き込みの写し（006d9a）、評価 session の EvalRunner が Env を 2 つの欄に持つ形は、判断が要るか別の関心なので範囲の外に置いた。

### 現状

設定の記録のファイル名は、RunManager が MetricsLogger の private な置換の規則を写して予測する。RunManager のコンストラクタは 289 行で、名前の検査と EvalRunner を作る手順が 2 回ずつあり、構築の中でしか働かない配線のクラスをメンバに持つ。EvalRunner の 1 step は、真偽の引数でエピソード終了の通知を切り替え、カウンタを別名で渡す（強制行動の扱いは RFD0161 で直っている）。episode group と lane の対応の式が 15 行に写され、終端の印の CPU への移し替えが 3 か所で別々に書かれる。ObserverFactory のコンストラクタは 351 行で、graph だけが共通の字句の解析を通らない。宣言の語と種類の対応が語の解析と observers の 2 つの表に分かれ、解決済みの定義は同じ値を文字列と種類の値の 2 形で持つ。Evaluation Trace の列は target と display を文字列で比べる。probe は約 3 分の 1 が使われず、2 つの probe と 5 つの集計が写しになっている。観測のキーの解き方が 4 か所にある。Runner と Atari のテストが同じ文字列を重ねて書く。

### 未決表に置いた既定

MetricsLogger が設定の記録のファイル名を答える口を持ち、RunManager はそれを使う。RunManager のコンストラクタは役割ごとの 5 つの関数に分け、名前の検査と EvalRunner を作る手順を 1 つにし、配線は trainer.cpp の中の関数にする。EvalRunner の 1 step は「進める」と「通知する」の 2 つの関数に分け、その間にエピソード終了の集計を挟んで通知の順を保つ。`BatchEnvSpec` に group と lane の対応の 4 関数を置き、終端の印は結果ごとに 1 回作る `GetEpisodeEndMask` で読む。ObserverFactory は設定の種類ごとの関数に分け、graph も共通の字句の解析で語を分けたうえで、今の受け付ける語と扱いを表のとおり保つ。宣言の語と種類の値の組は 1 つの表にし、解決済みの定義は種類の値で 1 回だけ持って、文字列は JSON にするときだけ作る。probe は 1 つのクラスにまとめ、取得元ごとの違いを保つ。観測のキーは内部のヘッダの関数 1 つで分け、各所の文言と dtype の違いは残す。テストの文字列はファイルごとの定数にする。設計 100・120・140 を直し、英訳は翻訳の skill で追随させる。

### 条件付きの仕様と受入

仕様は、公開の口の宣言の草案と、graph の宣言の語の扱いの表（上から順に当てる 8 行と、key が無いとき・間隔が無いときの扱い）である。受入は、課題ごとに `[rfd0210]` のタグの特性テストを手を入れる前に足して前後で通すこと、消す名前と写しが検索で残らないこと、関数の行数が半分か 3 分の 1 以下になること、7 構成の前後一致、Release の速さの比べ、既存のテストの非退行である。これらは暫定の既定を採った場合の試案で、実装の入口のレビューで見直す。

## 主要な概念

- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [317 可視化・メトリクス](../../concepts/framework/317_metrics.md)
- [320 Env 共通基盤](../../concepts/framework/320_env_core.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
- [RunnerApp（110）](../../concepts/apps/110_runner_app.md)
