# RFD0214: 監査で見つかった基盤・道具・Metrics Viewer の不具合と小さな整理 10 件（空白の判定、JSON の空のオブジェクト、転送先のログのパス、補助ファイルの書き込みの失敗、NN の同名の入力と branch、Optuna の試行の終端とメトリクスの開き方、Viewer の統計と同値の極値、設計 200 の構築の手順）

> 2026-12-01 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 2026-12-02 改訂。入口レビューを受け、引数検査の優先順と受入の期待値、乱数の順の点検、Release の測定区間と Runner が読む終了 step を明記した。
> 起点: 2026-12-01 の会話。開発者は、Codex のリセット権の期限が近いので、別のワークツリーで振る連続行動の PPO と並べてもう 1 本振りたいと述べ、監査で増えた課題を対応する案と MuZero の案の 2 本を選んだ（§9）。2026-12-01 の全領域の監査で起票した課題から、連続行動の PPO の作業と触る場所が重ならず、対応方針に開発者の判断が残らないものを選び、基盤・道具・Viewer・設計文書の 10 件を本 RFD に、MuZero の 5 件を RFD0215 にまとめた。
> 課題: [issue-20261201-5f3ca7](../management/issues/issue-20261201-5f3ca7.md)・[issue-20261201-9f029d](../management/issues/issue-20261201-9f029d.md)・[issue-20261201-b30f2f](../management/issues/issue-20261201-b30f2f.md)・[issue-20261201-d66829](../management/issues/issue-20261201-d66829.md)・[issue-20261201-064883](../management/issues/issue-20261201-064883.md)・[issue-20261201-f238d4](../management/issues/issue-20261201-f238d4.md)・[issue-20261201-a50734](../management/issues/issue-20261201-a50734.md)・[issue-20261201-9ab26a](../management/issues/issue-20261201-9ab26a.md)・[issue-20261201-9bef9e](../management/issues/issue-20261201-9bef9e.md)・[issue-20261201-a75f81](../management/issues/issue-20261201-a75f81.md)（いずれも題材）。

## 1. 目的と問題

### 1.1 問題

2026-12-01 の全領域の監査で、基盤（`src/core/base`）、Python の道具（`apps/tools`）、Metrics Viewer（`src/apps/metrics-viewer`）、設計文書に、次の 10 件が見つかった（§3）。種類は 4 つである。

- 入力の端で起きる不具合: 5f3ca7（空白の判定に符号付きのバイトを渡す）、9f029d（JSON の空のオブジェクトが null で記録される）、b30f2f（標準出力の転送先のログだけがパスをコードページの表記で出す）、064883（Network の入力と同名の branch があると、通常の Forward だけが branch の出力を読む）。
- 失敗の取りこぼし: d66829（個別の JSON・設定・DOT の書き込みの失敗を知らせない）、f238d4（Optuna の `run-trial` で想定外の失敗が起きると、試行が RUNNING のまま残る）。
- 同じ規則の写し: a50734（Optuna がメトリクスのファイルの選び方と開き方を別に持つ）、9ab26a（Viewer の全期間の統計と範囲統計が、平均と分散を別々に計算する）、9bef9e（LOD の保存と表示範囲への射影が、同値の極値の選び方を別々に持つ）。
- 文書の食い違い: a75f81（設計 200 が、今は無い関数 `MakeNetworkInputSpec` を構築の手順として案内する）。

どれも、課題の対応方針に直す形が書いてある。方針に選択肢がある点は §4 で既定を置き、方針の外に残る食い違いは範囲外に置いた（§1.3）。

### 1.2 ゴール

- G1. 題材の課題 10 件が片付く（各課題の事象のうち、§1.3 で範囲の外に置いたもの以外が残らない）。
- G2. 直しで変わる挙動を、§5.1 の表の行に限る。ほかの、正しい設定の Run の結果（性能・資源の3群を除く全 scalar、メトリクスの定義の記録、設定の記録、個別の JSON と DOT、ログの WARN と ERROR の行、乱数の順）を変えない（A12）。
- G3. 毎 forward の経路（064883 の bind の読み取り）の速さを落とさない（A13）。

### 1.3 非ゴール（退けた案と、本当の制約か）

| 退けた案 | 理由 | 本当の制約か |
|---|---|---|
| NN の設定の読み取りの `Trim` と名前の文字の判定（[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) 522〜528・552 行）の符号の扱いも直す | 5f3ca7 は `TrimCopy` の課題である。同じ種類の直しだが、別の箇所で、別の読み手を持つ | 制約ではない。起票の候補（U14 の 1） |
| Network の入力と同名の branch を、構築時に止める | 設計 130 と ADR 0031 は「bind の項が入力にも同名の branch にもあるときは入力を優先する」を契約にしている（P3）。止めると契約が変わる | 制約ではない。契約を変えるなら別に決める（U14 の 2） |
| body output（`net.body.output`）の参照元も入力優先にそろえる | 064883 は bind の課題である。body output は、通常の Forward と構造図がどちらも branch を優先して一致している（P6）。食い違うのは、使われない入力を知らせる WARN の判定だけである | 制約ではない。起票の候補（U14 の 2） |
| 通常の通知（INFO と、1 回だけでない WARN）の文字列の変換を UTF-8 にそろえる | b30f2f はパスの表記の課題である。通知の変換はすべての通知に効く別の関心である（P13・P14） | 制約ではない。起票の候補（U14 の 3） |
| PNG・動画の書き込みの失敗と、異なる tag が同じファイル名になる衝突（[issue-20261201-b5b576](../management/issues/issue-20261201-b5b576.md)）も扱う | d66829 は JSON・設定・DOT の課題である。b5b576 は、書き出し先を分けるか衝突を報告するかの判断が残る | 制約ではない。b5b576 で決める |
| `run-study` で、選ばれた `d_model` が `nhead` で割り切れない組を、試行を作る前に除く | `run-study` の params は、試行を作ってから選ばれる（P16）。除くには探索空間を変える | 制約ではない。探索空間の変更は別の判断 |
| 全期間の統計と範囲統計の step の端の求め方（最小と最大、最初と最後）を 1 つにする | 9ab26a の方針は、1 点の足し込みと最後の統計の計算だけを共通にする。同じ系列の step は非減少（P21）なので、値は同じになる | 制約ではない |
| LOD の平均の計算（子の加重和を件数で割る形と、逐次に更新する形）をそろえる | 9bef9e の方針と、120 のトピック別まとめの「変えるときの条件」が、今の計算順を保つとする（P23） | 制約（浮動小数点の値が変わる） |
| 連続行動の PPO の作業と同じファイルを触る課題も入れる | 開発者は、連続行動の PPO を別のワークツリーで並べて振る（§9）。並べるために触る場所を分けた（P28） | 制約ではない。その作業のあとなら入れられる |

### 1.4 機構とゴールの対応

新しい機構と概念は足さない。変えるものとゴールの対応は次のとおり。

| 変えるもの | ゴール |
|---|---|
| 文字の判定・JSON の型・パスの表記・bind の参照元を、ほかの箇所と同じ規則にそろえる（U2・U3・U4・U6） | G1・G2 |
| 失敗を知らせる、試行の終端を記録する（U5・U7） | G1・G2 |
| 写しを 1 か所の部品にまとめる（U8・U9・U10） | G1・G2 |
| 文書の追随（U11・U12） | G1 |
| 毎 forward の bind の読み取りを、構築時に決めた参照元から行う（U6） | G2・G3 |

### 1.5 成功の測り方

- §7 の受入が全部通り、題材の 10 件の AI の判定が「残件無し」になる。
- 6 構成の比較（A12）で、時間と資源を除く全 scalar の点、定義の記録、WARN と ERROR の行が一致し、個別の JSON・設定・DOT の差が §5.1 の行（空のオブジェクト）だけになる（G2）。
- 速さの比べ（A13）で、変更後の中央値が変更前の最小値以上になる（G3）。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 守る線 | 「挙動を変えない」には、ログの文言と WARN の出る回数を含める。変わる直しは、変わることを書く | [リファクタリング観点](../quality/refactor.md) の「運用ルール」（82 行） | 対象外 |
| P2 | 既存部品の働き | RFD0103 の検証資材は、8 lane・batch 16・warmup 256・容量 4096・RR1・seed 1・8704 experience・FP32・決定的な backend・評価停止の短い Run を、前と後の実行体で 6 構成走らせ、`90_perf/`・`91_resource/`・`92_resource/` を除く全 scalar を比べる | [RFD0103 の検証資材の README](../../src/core/base/testdata/rfd0103/README.md) の 9〜11 行、[run_validation.py](../../src/core/base/testdata/rfd0103/run_validation.py) | 対象外 |
| P3 | 過去の判断 | bind の項が入力にも同名の branch にもあるときは、builder と同じく入力 key を優先する（部分 Forward の依存の探索） | [ADR 0031](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md) の 40 行、[設計 130](../design/130_neural_networks.jp.md) の 357 行 | 対象外 |
| P4 | 事実 | 出荷している設定（`apps/runner/config` と `src` の `.txt`）の branch の名前は 20 種類で、Network の入力の名前（`taus`・`vector`・`grid`・`hidden_state`・`action_one_hot`・`skip_context`）と同じものは無い | §6.4 の検索（2026-12-01） | 対象外 |
| P5 | 既存部品の働き | 通常の Forward は、整えた入力と各 branch の出力を同じ辞書に置き、branch は自分の名前で出力を書く。bind の項はその辞書から読むので、入力と同名の branch が先に走ると、後の branch は branch の出力を読む | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1289・1388・1410〜1443 行 | 対象外 |
| P6 | 既存部品の働き | builder の依存の辺（1732 行）、部分 Forward の依存の閉包（1493 行）、構造図の bind の辺（2238〜2250 行）は入力を優先する。body output は、通常の Forward（1435 行）と構造図（2283〜2296 行）が branch を優先する。使われない入力の WARN（1786〜1800 行）は、body output の参照元が入力にあれば入力を使ったと数える | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の各行 | 対象外 |
| P7 | 過去の判断 | Run の構築のあとに起きて、学習と評価の値を変えずに出力の一部だけが欠ける異常と、補助の出力先の失敗は、WARN で対象ごとに 1 回知らせ、Run を止めない。1 回だけの通知は共通の部品（`LOG::warn_once`）で出し、Run ごとに数える | [RFD0117](0117_warn_policy_and_unread_config_10rfd.md) の §4 D1（195 行）・§5.1（366〜372 行）、[log.hpp](../../src/core/base/include/anet/log.hpp) の 241〜245・270〜274 行 | 対象外 |
| P8 | 既存部品の働き | `metrics.jsonl` の書き込みと flush は、stream を受ける内部の関数で成否を確かめ、最初の失敗だけを ERROR で知らせる。テストは、失敗した stream を渡して確かめる | [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) の 139〜200 行、[metrics_logger_test.cpp](../../src/core/base/src/metrics_logger_test.cpp) の 103 行 | 対象外 |
| P9 | 事実 | 個別の JSON（tag ごとと step ごと）、設定の記録（`Config` と `ConfigData`）、DOT（tag ごとと step ごと）の 6 か所は、ファイルを開いた結果も書いた結果も確かめない。JSON は、個別のファイルのあとに `metrics.jsonl` へ書く | [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) の 678〜696・698〜717・719〜734・741〜762・864〜875・877〜890 行 | 対象外 |
| P10 | 事実 | `round_numbers` は、オブジェクトの結果を既定の JSON 値（null）から組み立て、メンバがあるときだけキーを足す。呼ぶのは、MetricsLogger の JSON の 2 か所と、`Config::ToConfigString` | [json_util.cpp](../../src/core/base/src/json_util.cpp) の 9〜25 行、[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) の 680・745 行、[config.cpp](../../src/core/base/src/config.cpp) の 973 行 | 対象外 |
| P11 | 事実 | `TrimCopy` は、文字列のバイトを、そのまま C ライブラリの空白の判定に渡す。同じヘッダの `ToLower` と、`SplitPipelineString` は、判定の前に 0〜255 の値へ直す | [str_util.hpp](../../src/core/base/include/anet/str_util.hpp) の 13〜18・100〜106 行、[str_util.cpp](../../src/core/base/src/str_util.cpp) の 48 行 | 対象外 |
| P12 | 事実 | テストの実行体は、文字の分類のロケールを UTF-8 にする。Runner の `src/apps` には、ロケールを設定する呼び出しが無い | [src_testing/main.cpp](../../src/core/base/src_testing/main.cpp) の 18〜20 行、§6.4 の検索 | 対象外 |
| P13 | 既存部品の働き | 1 回だけの通知は本文を UTF-8 として読む。通常の通知は、本文の文字列を wxWidgets の既定の変換（このビルドでは、今のロケールの変換）で読む | [log.cpp](../../src/core/base/src/log.cpp) の 50〜51 行、[log.hpp](../../src/core/base/include/anet/log.hpp) の 141〜152 行、wxWidgets 3.3.3 の `strconv.h` の `wxSTRING_DEFAULT_CONV_ARG` と `setup.h` の `wxUSE_UTF8_LOCALE_ONLY 0`（2026-12-01 に確認） | 対象外 |
| P14 | 事実 | UTF-8 でないコードページの Windows で、Runner の通常の通知に UTF-8 のパスを渡したときに、Run のログに正しく出るか | 欠け | 対象外 |
| P15 | 既存部品の働き | app_util は、ほかのパスのログと例外の文言を UTF-8 の表記（`PathToUtf8`）で出す。転送先のログだけが、パスの既定の表記を使う | [app_util.cpp](../../src/core/base/src/app_util.cpp) の 97〜101・361〜400・469・483・597〜610 行 | 対象外 |
| P16 | 既存部品の働き | `run-trial` は、試行を作ったあと、剪定と試行の失敗（`TrialPrunedError`・`TrialExecutionError`）だけを捕まえる。`run-study` は、想定外の例外も失敗の情報を残して FAIL にする | [optuna_common.py](../../apps/tools/optuna_common.py) の 2728〜2797・3111〜3181 行 | 対象外 |
| P17 | 過去の判断 | 重複の判定は COMPLETE と RUNNING の試行だけを見て、FAIL は数えない。grid の FAIL の組は、未実行に戻して積み直す | [Optuna の利用ガイド](../design/optuna.md) の 262・270 行 | 対象外 |
| P18 | 既存部品の働き | 道具の共通の部品 `metrics_source` と Optuna の写しは、生のファイルを優先し、無ければ gzip を開く同じ規則である。違いは、Optuna が文字コードを `utf-8-sig`（先頭の BOM を読み飛ばす）にすることと、見つからないときの文言である | [metrics_source.py](../../apps/tools/metrics_source.py) の 13〜55 行、[optuna_common.py](../../apps/tools/optuna_common.py) の 917〜938 行 | 対象外 |
| P19 | 守る線 | `inspect_run` の読み取り専用の動きと workspace の境界、Optuna の BOM の扱い、生のファイルの優先と gzip の代わりを保つ | 課題 a50734 の「対応方針」、[311 のトピック別まとめ](../wiki/concepts/framework/311_dev_tools.md) の「変えるときの条件」 | 対象外 |
| P20 | 既存部品の働き | 取り込みの `TagWriteState.record` と範囲統計の `RangeStatsQuery.summarize` は、同じ逐次の式で件数・平均・偏差の平方和・最小・最大・最後の値を足す。分散への直しは、全期間が件数 0 のとき 0 にし、範囲統計は件数 1 以上のときだけ呼ばれる | [MetricsIngestor.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestor.java) の 970〜988 行、[RangeStatsQuery.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RangeStatsQuery.java) の 15〜66 行、[MetricsRepository.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRepository.java) の 168〜180・417〜435 行 | 対象外 |
| P21 | 用語 | 同じ系列の step は非減少で、点の順は序数が持つ | [CONTEXT.md](../../CONTEXT.md) の「序数」（593 行） | 対象外 |
| P22 | 既存部品の働き | LOD の保存（子 4 件の合成）と表示範囲への射影は、どちらも「値が小さい、同値なら序数が小さい」で最小を、「値が大きい、同値なら序数が小さい」で最大を選ぶ | [LodIngestWriter.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodIngestWriter.java) の 119〜158 行、[MetricsRangeProjector.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRangeProjector.java) の 235〜265 行、[設計 210](../design/210_metrics_viewer.jp.md) の 757 行 | 対象外 |
| P23 | 守る線 | 再構築や射影を変えても、同じ step の複数の点・序数・同値の極値の選び方・点数による加重平均を変えない。TagStats と範囲統計は、commit 済みの L0 の全点から作る | [120 のトピック別まとめ](../wiki/concepts/apps/120_metrics_viewer.md) の「変えるときの条件」（89・98 行） | 対象外 |
| P24 | 事実 | `MakeNetworkInputSpec` は `src` に無い。DefaultDQN の構築は、Perception を作って照合し、Head の Factory を選び、可視化の Perception の出力 spec（IQN では taus を足す）を Network の入力にし、Learner を作り、構造図を記録する | §6.4 の検索、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 590〜663 行 | 対象外 |
| P25 | 既存部品の働き | 英訳は、和文を直したあとに `anet-translate-docs` でファイルを指定して追随させる。英訳の 1 行目は、元の和文の blob を持つ | [RFD0205](0205_design_doc_and_glossary_alignment_10rfd.md) の U11、[RFD0210](0210_runner_metrics_core_refactors_10rfd.md) の U12 | 対象外 |
| P26 | 事実 | Viewer のテストは、`src/apps/metrics-viewer` で Maven Wrapper（`mvnw.cmd -B test`）を回す | [設計 040](../design/040_development_environment.jp.md) の 426 行、[設計 210](../design/210_metrics_viewer.jp.md) の 1100 行 | 対象外 |
| P27 | 事実 | Python の道具のテストは、repo の `.venv` の Python でファイルごとに回す | [AGENTS.md](../../AGENTS.md) の 589〜595 行 | 対象外 |
| P28 | 守る線 | 別のワークツリーの連続行動の PPO の作業（ブランチ `feature/20261201-continuous-ppo`）は、Env の基盤・経験・Runner の行動の強制と表示・LunarLander・PPO・分布を触る | 開発者の発言（2026-12-01。§9）、連続行動の PPO の作業の指示（2026-12-01 に確認） | 対象外 |

## 3. 現状（2026-12-01 に確かめた）

行番号は 2026-12-01 の HEAD（`8b77dea4`。RFD0210〜0212 の実装と、C++ の宣言の区切りの整形のあと）による。課題の記録の行番号と違うものは、ここが新しい。

### 3.1 空白の判定（5f3ca7）

- `TrimCopy`（[str_util.hpp](../../src/core/base/include/anet/str_util.hpp) 13〜18 行）は、前と後ろから `::isspace` を `find_if_not` に渡し、`char` の値をそのまま渡す。日本語の UTF-8 のバイト（0x80 以上）は、符号付きの `char` では負の値になる。
- 同じヘッダの `ToLower`（100〜106 行）と、[str_util.cpp](../../src/core/base/src/str_util.cpp) 48 行の `SplitPipelineString` は、判定の前に 0〜255 の値へ直している。
- `TrimCopy` を呼ぶのは、`ParseDevice`（[tensor_util.cpp](../../src/core/base/src/tensor_util.cpp) 16〜39 行。21 行）、[init.cpp](../../src/core/base/src/init.cpp) 101 行、[init.hpp](../../src/core/base/include/anet/init.hpp) 72 行、[observers.cpp](../../src/core/base/src/observers.cpp) 32・40 行、`Split`（str_util.cpp 20・27 行）、[RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp) 158 行、[EvalPanel.cpp](../../src/apps/runner/src/EvalPanel.cpp) 48 行である（範囲を追跡しているファイルの全体にして `TrimCopy` で引いた。課題記録と wiki を除く）。
- `ParseDevice` の不正な値は、`Invalid <キー>='<値>'. Expected auto, cpu, cuda, or cuda:<non-negative integer>.` で止まる。[init_test.cpp](../../src/core/base/src/init_test.cpp) 211〜225 行が文法を確かめるが、ASCII でない値は無い。

### 3.2 JSON の空のオブジェクト（9f029d）

- `round_numbers`（[json_util.cpp](../../src/core/base/src/json_util.cpp) 9〜25 行）は、オブジェクトのとき既定の JSON 値（null）を作り、メンバごとにキーを足す（16〜18 行）。空の `{}` では null を返す。配列は空の配列から組み立てる（20 行）。
- 呼ぶのは、MetricsLogger の JSON の 2 か所（[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) 680 行の tag ごとと 745 行の step ごと。どちらも個別のファイルと `metrics.jsonl` の `type=json` の行へ書く）と、`Config::ToConfigString`（[config.cpp](../../src/core/base/src/config.cpp) 973 行。設定の記録の `config/*.txt` の値）である。
- テストに `round_numbers` と `json_util` を名指すものは無い（範囲を `src` の `_test.cpp` にして引いた結果 0 件）。

### 3.3 標準出力の転送先のログ（b30f2f）

- `StandardStreamLogger::Impl::LogStatus`（[app_util.cpp](../../src/core/base/src/app_util.cpp) 597〜610 行）は、転送できたときの INFO（`stdout redirected to `・`stderr redirected to `）と、できなかったときの 1 回だけの WARN（`Failed to redirect stdout to `・`Failed to redirect stderr to `）と、その WARN の対象名に、パスの `.string()` を渡す。
- 同じファイルのほかのパスのログと例外の文言は、`PathToUtf8`（97〜101 行）で UTF-8 の表記にしている（361〜400・469・483 行ほか。P15）。
- 転送の失敗の WARN は、[app_util_test.cpp](../../src/core/base/src/app_util_test.cpp) 419〜441 行（Windows だけ。418・442 行）が、ASCII のパスで確かめる。転送できたときの INFO を確かめるテストは無い（範囲を `src` の `_test.cpp` にして `StandardStreamLogger` で引いた結果、427 行の 1 件）。

### 3.4 補助ファイルの書き込みの失敗（d66829）

- P9 の 6 か所は、`std::ofstream` を開いて書くだけで、開けたかも書けたかも確かめない。JSON は、個別のファイルに書いたあと、ファイルの結果に依らず `metrics.jsonl` へ書く（[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) 678〜696 行の 695 行）。
- `metrics.jsonl` の書き込みは、stream を受ける内部の関数（`WriteJsonlLine`・`FlushJsonl`。172〜189 行）で成否を確かめ、`LogJsonlIoFailure`（191 行）で知らせる（P8）。
- ディレクトリの作成（`create_directories`）の失敗は、今は例外になる（689・711・727・754・870・883・885 行）。

### 3.5 Network の入力と同名の branch（064883）

- 通常の Forward（[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) 1410〜1443 行）は、1420 行で入力を整えた辞書に、各 branch が 1388 行で自分の名前の出力を書く。bind の項は 1289 行でその辞書から読む。
- 部分 Forward（1445〜1464 行）は、依存の閉包（1466〜1500 行）を、入力にある名前は branch として辿らない（1493 行）。
- [nn_test.cpp](../../src/core/base/src/nn_test.cpp) 3645 行のテストは、入力 `obs=[1,2]`・`aux=[9,9]`、branch `obs` ← `aux`、branch `target` ← `obs` を組み、部分 Forward の `target` が `[1,2]` であることを確かめる。同じ構成で通常の Forward を回すと、branch の順（名前の順で `obs` が先）により、`target` は branch `obs` の出力 `[9,9]` を読む。
- 構造図（2204 行の `Network::MakeGraphViz`）の bind の辺は、入力を先に引く（2240 行）。body output の辺は branch を先に引く（2283〜2296 行）。P6 のとおり、入力を優先しないのは通常の Forward の bind だけである。
- 出荷している設定には、入力と同名の branch が無い（P4）。

### 3.6 Optuna の `run-trial` の終端（f238d4）

- `--nhead` は整数を受けるだけで、0 や負の数も通る（[dropmerge_optuna.py](../../apps/tools/dropmerge_optuna.py) 501 行）。
- `run-trial`（[optuna_common.py](../../apps/tools/optuna_common.py) 2728〜2809 行）は、2756 行で試行を作ったあと、2772〜2796 行で `TrialPrunedError` と `TrialExecutionError` だけを捕まえる。DropMerge の設定の生成（[dropmerge_optuna.py](../../apps/tools/dropmerge_optuna.py) 360〜366 行の `render_config`）の `params.d_model % nhead` は、`nhead = 0` で `ZeroDivisionError` になり、捕まらずに抜けるので、試行は RUNNING のまま残る。割り切れないときの `ValueError` は、seed の失敗として `TrialFailedError` に直され（3035〜3055 行）、試行は FAIL になる。
- `run-study` の objective（3111〜3158 行）は、想定外の例外も失敗の情報（`set_trial_failure_attrs`）と harness のログ（`trial-unexpected-error`）を残して `TrialFailedError` にし、3159〜3181 行の `execute_asked_trial` が FAIL にする。`KeyboardInterrupt` と `SystemExit` は捕まえない。
- 結果の保存は `write_multiseed_summary_files`（1965〜1975 行）で、設定の生成は 1901 行の `render_config` の呼び出しである。どちらも試行を作ったあとに走る。

### 3.7 Optuna のメトリクスの開き方（a50734）

- [optuna_common.py](../../apps/tools/optuna_common.py) は、`resolve_metrics_path`（917〜930 行）と `open_metrics_text`（933〜938 行）を持ち、`scalar_records`（941 行）、`summarize_metrics`（1000 行）、2904 行がそれを使う。[metrics_source.py](../../apps/tools/metrics_source.py)（13〜55 行）は同じ規則で、`inspect_run`・`metrics_viewer`・`mlflow_bridge`・`tb_bridge`・`btr_to_metrics_test` が使う（P18）。
- Optuna は文字コードを `utf-8-sig` にし、見つからないときは `metrics.jsonl(.gz) not found: <path>` で止まる。`metrics_source` は `open_metrics_text` が文字コードを引数で受け（既定 `utf-8`）、見つからないときは `Metrics file not found: <path>` で止まる。Optuna の文言を確かめるテストは無い（範囲を `apps/tools` にして文言で引いた結果、optuna_common.py の 1 件だけ）。
- [optuna_metrics_gzip_test.py](../../apps/tools/optuna_metrics_gzip_test.py) は、optuna_common の `resolve_metrics_path` と `scalar_records` で、生のファイルの優先と gzip の代わりを確かめる。

### 3.8 Viewer の全期間の統計と範囲統計（9ab26a）

- 取り込みの `MetricsIngestor.TagWriteState.record`（[MetricsIngestor.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestor.java) 970〜988 行）と、範囲統計の `RangeStatsQuery.summarize`（[RangeStatsQuery.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RangeStatsQuery.java) 15〜66 行）は、同じ逐次の式（Welford の式）を別々に書く。
- step の端は、取り込みが最小と最大、範囲統計が最初と最後で求める。step は非減少（P21。減る点は 462 行で tag を隔離する）なので、値は同じになる。
- 分散と標準偏差への直しと `TagStats` の組み立ては、全期間が [MetricsRepository.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRepository.java) 417〜435 行（件数 0 なら分散 0）、範囲統計が RangeStatsQuery.java 60〜65 行にある。範囲統計は、点がある範囲（`ordinalTo > ordinalFrom`）でだけ呼ばれる（MetricsRepository.java 176〜179 行）。
- 取り込みの状態は、`tag_stats` の行（件数・平均・偏差の平方和・最小・最大・step の端・最後の値）として保存し、読み戻す（MetricsIngestor.java 560〜590・949〜967 行）。

### 3.9 LOD と射影の同値の極値（9bef9e）

- LOD の保存は、子 4 件がそろったときに `LodIngestWriter.combine`（[LodIngestWriter.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodIngestWriter.java) 119〜158 行）で親を作り、最小と最大を 131〜142 行で選ぶ。平均は子の加重和を件数で割る。
- 表示範囲への射影は、完成した bucket と端の L0 の点を `MetricsRangeProjector.AggregateBuilder.add`（[MetricsRangeProjector.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRangeProjector.java) 235〜265 行）でまとめ、最小と最大を 247〜258 行で選ぶ。平均は逐次に更新する。
- 選び方は同じ（P22）で、範囲を `src/apps/metrics-viewer/src/main` にして `minOrdinal() <` と `maxOrdinal() <` で引くと、この 2 ファイルだけに当たる。

### 3.10 設計 200 の構築の手順（a75f81）

- [設計 200](../design/200_dqn_agents.jp.md) の 218 行（英訳 [200_dqn_agents.en.md](../design/200_dqn_agents.en.md) の 219 行）は、DefaultDQN の構築が `SelectHeadFactory`・`MakeNetworkInputSpec`・`RecordNetworkStructure`・`InitializeLearner` に分かれるとする。`MakeNetworkInputSpec` は `src` に無い（P24）。
- 今の構築（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) 590〜663 行）は、Perception の取り込み・可視化・Actor 用を作って出力 spec を照合し（596〜609 行）、`SelectHeadFactory`（616 行）、可視化の Perception の出力 spec を Network の入力にし（623 行。IQN では taus を足す）、`InitializeLearner`（662 行）、`RecordNetworkStructure`（663 行）の順に進む。
- 同じ文書の 247 行は、可視化の Perception の出力 spec を Network に渡す経路を書いている。

## 4. 未決表

すべて暫定の既定である。課題の対応方針をそのまま既定にした行は、理由にその旨を書く。課題の方針に選択肢があるときは、挙動を保ち変更の小さい案を既定にした。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 実装の順と段階 | 段階に分けない。C++（U2〜U6）、Python（U7・U8）、Java（U9・U10）、文書（U11・U12）は、どの順でもよい。コードに手を入れる前に、A12 の比較に使う変更前の実行体（HEAD の Debug の Runner と DLL）と、A13 の Release の実行体を保存する。RFD0215 とはどちらが先でもよい | 4 つの群は触るファイルが重ならない（§6.1）。比較の基準は、手を入れる前に保存したものに限る（P2）。段階の分け目は求められていない |
| U2 | 空白の判定（5f3ca7） | `TrimCopy` は、前からも後ろからも、各バイトを 0〜255 の値として空白の判定に渡す。結果は、ASCII の文字列では今と同じで、0x80 以上のバイトは空白にしない。直すのは `TrimCopy` だけにする | 課題の対応方針どおり。同じヘッダの `ToLower` と `SplitPipelineString` と同じ扱いにそろえる（P11）。テストの実行体とRunner のロケール（P12）のどちらでも、0x80 以上の 1 バイトは空白に分類されない。ほかの箇所の同じ種類の直しは範囲外（§1.3、U14 の 1） |
| U3 | JSON の空のオブジェクト（9f029d） | `round_numbers` は、オブジェクトを、メンバが無くても空のオブジェクトとして返す。入れ子のオブジェクトにも同じ関数を当てる。数値・配列・null・文字列の扱いは今のまま | 課題の対応方針どおり。変わるのは、空のオブジェクトがある記録だけである（§5.1 の 2 行目）。`Config::ToConfigString` も同じ関数を通るので、値が空のオブジェクトの設定の記録は `null` から `{}` になる |
| U4 | 転送先のログのパス（b30f2f） | `LogStatus` の INFO と WARN の文言と、WARN の対象名に、ほかのパスのログと同じ UTF-8 の表記（`PathToUtf8`）を使う。文言の形と、出る回数（対象ごとに 1 回）は今のまま | 課題の対応方針どおり。同じファイルのほかのパスのログにそろえる（P15）。WARN は本文を UTF-8 として読む（P13）ので、日本語のパスが正しく出る。通常の INFO が、UTF-8 でないコードページの Runner で正しく出るかは確かめていない（P14）。そうでなくても、同じファイルのほかの INFO と同じ扱いになり、直すなら通知の変換の側の課題になる（§1.3、U14 の 3） |
| U5 | 補助ファイルの書き込みの失敗（d66829） | P9 の 6 か所は、ファイルを開いたあとと、書いて flush したあとに成否を確かめる。失敗したら、種類（`JSON`・`config`・`DOT`）と tag の組ごとに Run で 1 回だけ WARN を出し（`LOG::warn_once`。対象名は `<種類>:<tag>`）、Run は止めない。step ごとの JSON と DOT も、tag ごとに数える。文言は §5.2 のとおり。JSON は、個別のファイルに失敗しても、今と同じく `metrics.jsonl` へ書く。ディレクトリの作成の失敗（例外）は今のまま | 課題の対応方針（RFD0117 の補助の出力の方針）どおり。出力の一部が欠ける異常と補助の出力先の失敗は、WARN で対象ごとに 1 回（P7）。対象を tag にすると、step ごとのファイルが毎回失敗しても 1 回で済む。`metrics.jsonl` を先に止めないのは、個別のファイルが補助で、マスタが正本だから（P9）。書き込みと flush の失敗も検出する（P8） |
| U6 | Network の入力と同名の branch（064883） | 構築のときに、各 branch の bind の各項の参照元を「入力」か「branch の出力」かに決める。名前が Network の入力にあれば入力にし、無ければ同じ名前の branch の出力にする（builder・部分 Forward・構造図と同じ規則。P3・P6）。どちらにも無い名前は、今と同じく構築時に止める。通常の Forward・部分 Forward・構造図の bind の辺は、どれもこの参照元を使う。入力と同名の branch の出力は、後の branch の bind からは読まれない。次は今のまま: body output の参照元（同名なら branch を優先。P6）、部分 Forward が返す結果（走った branch の出力を branch の名前で持つ）、branch の出力の capture（branch の名前の鍵に branch の出力）、branch の名前の検査と並べる順 | 課題の対応方針どおり。4 か所のうち 3 か所が既に入力を優先しており（P6）、契約（P3）とも合う。出荷している設定に同名の branch は無い（P4）ので、Run の結果は変わらない（§5.1 の 5 行目）。同名を止める案と body output をそろえる案は、契約か別の経路を変える（§1.3、U14 の 2） |
| U7 | Optuna の `run-trial` の終端（f238d4） | (1) `--nhead` は、引数を読む時点で 1 以上の整数だけを受ける（`dry-run`・`run-trial`・`run-study` の全部）。(2) `run-trial` は、試行を作る前に、固定した params と `--nhead` の組を DropMerge の側の確かめの関数で確かめる（`d_model` が `nhead` で割り切れる）。外れたら、今の `render_config` と同じ文言を標準エラーに出し、終了値 2 で終わり、試行を作らない。`render_config` も同じ関数を使う。(3) `run-trial` で試行を作ったあと、`TrialPrunedError`・`TrialExecutionError`・`KeyboardInterrupt`・`SystemExit` のほかの例外が起きたら、`run-study` と同じく、失敗の情報と harness のログ（`trial-unexpected-error`）を残して FAIL にし、文言を標準エラーに出して終了値 2 で終わる。今ある剪定と失敗の経路は変えない | 課題の対応方針どおり。試行を作る前に分かる不正値は先に止める（(1)・(2)）。作ったあとの失敗は `run-study` の扱いにそろえる（P16）。FAIL にすれば、重複の判定に数えられず、同じ params で再実行できる（P17）。`KeyboardInterrupt` と `SystemExit` は、`run-study` と同じく捕まえない。`run-study` で選ばれた組の割り切れなさは、今と同じく FAIL になる（§1.3） |
| U8 | Optuna のメトリクスの開き方（a50734） | optuna_common の `resolve_metrics_path` と `open_metrics_text` を消し、`metrics_source` の 2 つを使う。開くときは文字コード `utf-8-sig` を渡す。見つからないときの文言は `metrics_source` の `Metrics file not found: <path>` になる | 課題の対応方針どおり。選び方（生のファイルの優先と gzip の代わり）は同じで（P18）、BOM の扱いは文字コードの引数で保つ（P19）。文言を 1 つにすると、規則を変えるときに直す場所も 1 つになる。Optuna の文言を確かめるテストは無い（§3.7）。文言の変化は §5.1 の a50734 の行 |
| U9 | Viewer の統計（9ab26a） | service の package に、1 点の足し込み（件数・平均・偏差の平方和・最小・最大・最後の値。今と同じ式と順）と、`TagStats` の組み立て（分散は件数 0 なら 0、そうでなければ偏差の平方和を件数で割って 0 未満を 0 にする。標準偏差はその平方根）を持つ部品 `ScalarStatsAccumulator` を置く。取り込みの `TagWriteState` と `RangeStatsQuery` は足し込みにそれを使い、`MetricsRepository` の全期間と `RangeStatsQuery` の範囲統計は組み立てにそれを使う。取り込みの状態は、今と同じ欄で保存し、読み戻せる。step の端の求め方、取り込みの transaction、範囲統計の打ち切りと件数の照合は、各側に残す | 課題の対応方針どおり。式と順が同じなので値は変わらない（P20）。件数 0 の扱いは全期間の今の扱いで、範囲統計は件数 1 以上でだけ呼ばれる（P20）ので変わらない。step の端は §1.3 のとおり各側に残す |
| U10 | LOD と射影の同値の極値（9bef9e） | service の package に、「値・序数の組で、どちらが最小・最大の代表になるか」を答える部品 `LodExtremeOrder` を置く（最小: 値が小さい、同値なら序数が小さい。最大: 値が大きい、同値なら序数が小さい）。`LodIngestWriter.combine` と `MetricsRangeProjector.AggregateBuilder.add` はそれを使う。平均の計算と計算の順、子 4 件、共通 step 区間は今のまま | 課題の対応方針どおり。共有するのは選び方だけに絞る（P22・P23）。比べる式は今と同じなので、NaN を含む値の扱いも変わらない |
| U11 | 設計 200 の構築の手順（a75f81） | 設計 200 の 218 行の最後の文を、今の手順（Perception の作成と出力 spec の照合、Head の Factory の選択、可視化の Perception の出力 spec を Network の入力にすること、Learner の作成、構造図の記録）に書き直し、入力の spec の説明は、同じ文書の 247 行の段落と、[設計 135 の §6.1](../design/135_forwarder_and_perception.jp.md#61-構築) へ結ぶ。英訳は和文を直したあとに `anet-translate-docs` で追随させる | 課題の対応方針どおり。手順の正本はコード（P24）で、入力の spec の経路は 247 行と設計 135 が既に書いている。英訳の扱いは P25 |
| U12 | 文書の追随 | (1) [設計 130](../design/130_neural_networks.jp.md) の 357 行（英訳は 356 行）の、部分 Forward が入力を優先する文に、通常の Forward と構造図も同じ参照元を使うことを足す（U6）。(2) [設計 140](../design/140_observability.jp.md) の §7 の表（`config/*.txt`・`json/*.json`・`dot/**/*.dot` の行。英訳も同じ行）に、書けなかったときは種類と tag ごとに Run で 1 回 WARN を出して Run を続け、JSON は `metrics.jsonl` へも書くことを足す（U5）。(3) [Optuna の利用ガイド](../design/optuna.md) の `--nhead`（148・242 行）に 1 以上の整数であること、`run-trial` の節（203 行）に、固定した組を試行の前に確かめることと、試行を作ったあとの想定外の失敗も FAIL にすることを足す（U7）。(4) [設計 210](../design/210_metrics_viewer.jp.md) の §5 のクラスの表（255〜275 行。英訳も同じ表）に、`ScalarStatsAccumulator` と `LodExtremeOrder` の行を足す（U9・U10）。英訳は、和文を直したあとに `anet-translate-docs` で追随させる。Optuna の利用ガイドは英訳を持たない | 変える形を書いている現用の文書（§6.4 の検索）。英訳の扱いは P25 |
| U13 | 正しい設定の Run が変わらないことの確かめ方 | A12 の比較を、本 RFD の C++ の変更を全部入れた最後に 1 回行う。組は RFD0103 の検証資材の 6 構成（P2）。比べるのは、全 scalar、メトリクスの定義の記録、WARN と ERROR の行に加え、Run の `json/`・`config/`・`dot/` のファイル | 064883 は全部の forward に、d66829 と 9f029d は個別のファイルに効く。課題ごとに Run を分けると同じ比較を何度も回すことになる |
| U14 | 範囲外の起票の候補（実装の報告で、起票するかを開発者に聞く） | 1. NN の設定の読み取りの `Trim`・名前の文字の判定（nn_impl.cpp 522〜528・552 行）の符号の扱い。2. Network の入力と同名の branch の扱い（構築時に止めるか、body output の参照元と使われない入力の WARN の判定をそろえるか）。3. 通常の通知の文字列の変換（UTF-8 として読むか）。起票は、実装の報告に候補として挙げ、開発者が選んだものだけ行う | §1.3。どれも題材の課題の外にある、別の箇所か別の判断である |
| U15 | 速さの確かめ方（064883） | A13 のとおり、Release で変更前と変更後を交互に 3 巡以上流し、群ごとの中央値で比べる | 毎 forward の経路（bind の読み取り）を触る。見積もりは §6.1 の下 |

## 5. 仕様

### 5.1 変わる挙動

本 RFD が変える挙動は、次の表の行だけである（G2）。行の当て方: 入力（設定・データ・操作）ごとに、当たる行をすべて当てる。どの行にも当たらない入力では、挙動は変わらない。

| 課題 | 条件 | 今 | 直したあと | 未決表 |
|---|---|---|---|---|
| 5f3ca7 | `TrimCopy` に 0x80 以上のバイトを含む文字列を渡す | 符号付きの値を空白の判定に渡す（範囲の外の値。Debug の実行時ライブラリでは検査に当たりうる） | 0〜255 の値で判定し、前後の ASCII の空白だけを除く。0x80 以上のバイトは残す | U2 |
| 9f029d | MetricsLogger の JSON か `Config::ToConfigString` に、空のオブジェクトを含むデータを渡す | 空のオブジェクトが `null` になる | `{}` になる | U3 |
| b30f2f | 転送先のパスに ASCII でない文字がある | パスを既定の表記（コードページ）で出す | UTF-8 の表記で出す。ASCII だけのパスでは文言は今と同じ | U4 |
| d66829 | 個別の JSON・設定・DOT のファイルを開けない、または書けない | 何も知らせない | §5.2 の WARN を、種類と tag の組ごとに Run で 1 回出す。Run は止めない。JSON は `metrics.jsonl` へも書く（今と同じ） | U5 |
| 064883 | 入力と同名の branch があり、別の branch の bind がその名前を項に持つ | 通常の Forward だけ、branch の順しだいで branch の出力を読む | 通常の Forward も入力を読む（部分 Forward・構造図と同じ） | U6 |
| f238d4 | `--nhead` に 0 以下を渡す | 引数検査を通る。0 は試行作成後のゼロ除算で RUNNING に残る。負数は剰余計算ができ、割り切れなければ seed の失敗になる | 引数を読む時点で止まる（終了値 2）。試行を作らない | U7 |
| f238d4 | `run-trial` で `nhead >= 1` かつ固定した `d_model` が `nhead` で割り切れない | 試行を作ったあとに、seed の失敗として FAIL になる（終了値 2） | 試行を作る前に、今の `render_config` と同じ文言で止まる（終了値 2）。試行を作らない | U7 |
| f238d4 | `run-trial` で試行を作ったあと、想定外の例外が起きる | 試行が RUNNING に残り、例外がそのまま抜ける | FAIL にし、失敗の情報と `trial-unexpected-error` のログを残し、終了値 2 で終わる | U7 |
| a50734 | Optuna がメトリクスのファイルを見つけられない | `metrics.jsonl(.gz) not found: <path>` | `Metrics file not found: <path>` | U8 |

### 5.2 補助ファイルの失敗の WARN の文言（d66829）

本文は英語で、1 行にする。`<種類>` は `JSON`・`config`・`DOT`、`<操作>` は `open`・`write`、`<path>` は `metrics.jsonl` の失敗の ERROR（`LogJsonlIoFailure`）と同じ書き方にする。

```text
Metrics <種類> file write failed: operation=<操作> tag=<tag> path=<path>. The run continues.
```

`<種類>` が `JSON` のときだけ、`The run continues.` の前に ` The record is still written to metrics.jsonl.` を入れる。2 回目からの失敗は、同じ種類と tag の組では出さない（P7）。

## 6. 実装契約

### 6.1 変えるもの

| 課題 | ファイル | 変えること | 未決表 |
|---|---|---|---|
| 5f3ca7 | str_util.hpp | 空白の判定に渡す値 | U2 |
| 9f029d | json_util.cpp | 空のオブジェクトの組み立て | U3 |
| b30f2f | app_util.cpp | 転送先のログのパスの表記 | U4 |
| d66829 | metrics_logger の補助ファイルの出力 | 個別のファイルの成否の判定と WARN | U5 |
| 064883 | nn_impl.hpp・nn_impl.cpp | bind の参照元を構築時に決め、通常の Forward・部分 Forward・構造図で使う | U6 |
| f238d4 | dropmerge_optuna.py、optuna_common.py | `--nhead` の範囲、試行の前の確かめ、試行のあとの想定外の失敗の FAIL | U7 |
| a50734 | optuna_common.py、optuna_metrics_gzip_test.py | metrics_source の部品への寄せ | U8 |
| 9ab26a | ScalarStatsAccumulator.java（新設）、MetricsIngestor.java、RangeStatsQuery.java、MetricsRepository.java | 統計の足し込みと組み立ての共通化 | U9 |
| 9bef9e | LodExtremeOrder.java（新設）、LodIngestWriter.java、MetricsRangeProjector.java | 同値の極値の選び方の共通化 | U10 |
| a75f81 | 設計 200 の jp・en | 構築の手順の文 | U11 |
| （文書） | 設計 130・140・210 の jp・en、Optuna の利用ガイド | U12 の行 | U12 |

足す C++ のテストは、どれもタグ `[rfd0214]` を付ける（A2〜A6 で引く）。Python のテストは今のテストのファイルに、Java のテストは今のテストのクラスか同じ package の新しいテストのクラスに足す。置き場は実装計画で決める。

ホットパスの見積もり（064883）: bind の各項の読み取りは、forward ごとに branch の項の数だけ起きる（DQN の学習では、行動の選択の forward が 1 step に 1 回、更新の forward が更新ごとに数回）。今は 1 項につき値を 1 回引く。直したあとも、構築時に決めた参照元から値を 1 回引くだけで、回数は変わらない。増えるのは、参照元が入力か branch かの判定（1 項につき整数の比べ 1 つほど）で、1 step の実時間（ミリ秒の単位）に比べて無視できる見込みである。A13 で確かめる。d66829 の成否の判定は、個別のファイルを書くたびに stream の状態を 2 回見るだけで、書き出しの頻度（tag ごとの間隔）に比べて無視できる。

### 6.2 変えないもの（本当の制約か）

| 変えないもの | 理由 | 本当の制約か |
|---|---|---|
| §5.1 の行のほかの、正しい設定の Run の性能・資源の3群を除く全 scalar・定義の記録・設定の記録・個別の JSON と DOT・WARN と ERROR の文言と時機・乱数の順 | P1。G2 | 制約（この RFD のゴール） |
| `TrimCopy`・`round_numbers` の名前と、引数と戻り値 | U2・U3 は中身の直しで、呼ぶ側を変えない | 制約ではない |
| `metrics.jsonl` の書き込みの順と、その失敗の ERROR | U5。マスタは正本（P9） | 制約ではない |
| ディレクトリの作成の失敗の扱い（例外） | U5。課題は、ディレクトリが使える状態でファイルだけが失敗する場面を扱う | 制約ではない |
| body output の参照元（同名なら branch を優先）と、使われない入力の WARN の判定 | U6。§1.3 | 制約ではない。U14 の 2 |
| 部分 Forward の戻りの形と、branch の出力の capture | U6 | 制約（nn_trace と可塑性の測定が読む） |
| Optuna の workspace ごとの DB の分け方、剪定と既存の失敗の経路、`KeyboardInterrupt`・`SystemExit` の扱い | U7。[ADR 0021](../adr/0021-run-classification-by-workspace-folder.md)、P16 | 制約ではない（`KeyboardInterrupt` は止める操作で、失敗ではない） |
| `inspect_run` の読み取り専用の動きと workspace の境界、Optuna の BOM の扱い、生のファイルの優先と gzip の代わり | U8。P19 | 制約（P19） |
| Viewer の step の端の求め方、取り込みの transaction、範囲統計の打ち切り、LOD の平均の計算と計算の順、子 4 件、共通 step 区間、`tag_stats` の欄 | U9・U10。P23。§1.3 | LOD の平均の計算は制約（浮動小数点の値が変わる）。ほかは制約ではない |

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務（1 行） | 置き場（機能グループ） |
|---|---|---|---|
| `StandardStreamLogger` | 変更 | 転送先のパスを UTF-8 の表記でログに出す | app_util（`anet/app_util.hpp`・`app_util.cpp`） |
| `MetricsLogger` | 変更 | 個別の JSON・設定・DOT の書き込みの成否を確かめ、失敗を種類と tag ごとに 1 回知らせる | metrics_logger（`anet/metrics_logger.hpp`・`metrics_logger.cpp`） |
| `NetworkBranch` | 変更 | bind の各項を、構築時に決めた参照元（入力か branch の出力か）から読む | nn（`nn_impl.hpp`・`nn_impl.cpp`） |
| `NetworkBody` | 変更 | 通常の Forward と部分 Forward で、入力と branch の出力を参照元の決まりで読み分ける | nn（`nn_impl.hpp`・`nn_impl.cpp`） |
| `NetworkBodyBuilder` | 変更 | bind の各項の参照元を決めて branch へ渡す | nn（`nn_impl.hpp`・`nn_impl.cpp`） |
| `Network` | 変更 | 構造図の bind の辺を、構築時に決めた参照元から引く | nn（`nn_impl.hpp`・`nn_impl.cpp`） |
| `DropMergeDomain` | 変更 | `--nhead` を 1 以上に限り、固定した params と `--nhead` の組を確かめる関数を持つ | `apps/tools/dropmerge_optuna.py` |
| `OptunaHarnessRuntime` | 変更 | `run-trial` で試行の前に組を確かめ、試行のあとの想定外の失敗を FAIL にし、メトリクスを `metrics_source` で開く | `apps/tools/optuna_common.py` |
| `ScalarStatsAccumulator` | 新規 | scalar の点を 1 つずつ足し込み、`TagStats` を組み立てる | Viewer の service（`metricsviewer/service`） |
| `MetricsIngestor.TagWriteState` | 変更 | 統計の足し込みを `ScalarStatsAccumulator` に任せる | Viewer の service |
| `RangeStatsQuery` | 変更 | 範囲の点の足し込みと組み立てを `ScalarStatsAccumulator` に任せる | Viewer の service |
| `MetricsRepository` | 変更 | 全期間の `TagStats` の組み立てを `ScalarStatsAccumulator` に任せる | Viewer の service |
| `LodExtremeOrder` | 新規 | 値と序数の組から、最小と最大の代表を選ぶ規則を答える | Viewer の service |
| `LodIngestWriter` | 変更 | 子 4 件の合成で、極値の選び方を `LodExtremeOrder` に任せる | Viewer の service |
| `MetricsRangeProjector.AggregateBuilder` | 変更 | 射影の集約で、極値の選び方を `LodExtremeOrder` に任せる | Viewer の service |

新しい機能グループは立てない。Java の 2 つの新しいクラスは、今ある service の package に入れる。

### 6.4 移行対象

検索は、範囲を追跡しているファイルの全体（`git grep -i -F`）にした。件数は 2026-12-01 の作業ツリーによる。

| 検索語 | 当たった所 | 移すもの |
|---|---|---|
| `TrimCopy` | 12 ファイル: §3.1 のコードの 8 ファイル、課題記録 1、`INDEX.md` 1、wiki のトピック別まとめ 312・316 | コードは str_util.hpp だけを U2 で直す。呼ぶ側は変えない。課題記録・`INDEX.md`・トピック別まとめは道具が作るか過去の記録なので直さない |
| `round_numbers` | 6 ファイル: json_util.hpp・json_util.cpp・config.cpp・metrics_logger.cpp、課題記録、RFD0054 の実装記録 | json_util.cpp を U3 で直す。ほかは呼ぶ側か過去の記録なので直さない |
| `redirected to`・`Failed to redirect` | app_util.cpp、app_util_test.cpp、RFD0117（過去の判断の表）、設計 040 の英訳（別の意味の 1 行。32 ビットの PowerShell の説明） | app_util.cpp を U4 で直し、app_util_test.cpp に日本語のパスのテストを足す。RFD0117 と設計 040 は直さない |
| `ofstream`（範囲 metrics_logger.cpp） | P9 の 6 か所 | U5 |
| `HasInputKey`・`input_specs.find(bind_key)`・`input_nodes.find(bind_factor)`・`current_state.Get(factor)`（範囲 `src/core/base/src`） | nn_impl.cpp の 4 行（1289・1493・1732・2240 行）と nn_impl.hpp の 1 行（227 行の `HasInputKey`） | U6 で、構築時に決めた参照元を使う形へ |
| `branch\.\[` と `\.bind`（範囲 `apps/runner/config` と `src` の `.txt`。正規表現） | branch の名前 20 種類（P4） | 移すものは無い（同名の branch が無いことの確かめ） |
| `setlocale`・`wxLocale`・`wxUILocale`（範囲 `src`） | テストの実行体の 5 ファイル（src_testing/main.cpp と Env のテスト 4 つ）。`src/apps` は 0 件 | 移すものは無い（P12 の確かめ） |
| `nhead`（範囲 `apps/tools`・`docs/design/optuna.md`） | dropmerge_optuna.py・optuna_common.py・Optuna の利用ガイド | dropmerge_optuna.py の `--nhead` と `render_config` を U7 で、利用ガイドを U12 で直す。optuna_common.py の 1564〜1565 行（再開の引数に `--nhead` を渡す）は変えない |
| `d_model must be divisible by nhead` | dropmerge_optuna.py、nn_modules.cpp（Transformer の block の構築時の検査。別の検査） | dropmerge_optuna.py の文言は U7 の確かめの関数へ移す（文言は同じ）。nn_modules.cpp は変えない |
| `resolve_metrics_path`・`open_metrics_text`（範囲 `apps/tools`） | metrics_source.py とその利用 6 ファイル、optuna_common.py の定義と 4 か所の呼び出し、optuna_metrics_gzip_test.py | optuna_common.py の定義を U8 で消し、呼び出しを metrics_source へ。テストは、`resolve_metrics_path` を metrics_source から引く形に直す（optuna_common を経由しない） |
| `metrics.jsonl(.gz) not found` | optuna_common.py の 1 件 | U8 で消える |
| `RangeStatsQuery`・`TagWriteState` | Viewer の 3 ファイル、設計 210 の jp・en のクラスの表、RFD0196（実装済み）、課題記録、`docs/archify/README.md`、`reports/stats` の生成物、120 のトピック別まとめ | コードは U9。設計 210 は U12 の (4) で新しい行を足す（今の行は直さない）。RFD0196・課題記録・`docs/archify`・`reports/stats`・トピック別まとめは過去の記録か道具が作るもので、直さない |
| `minOrdinal() <`・`maxOrdinal() <` | LodIngestWriter.java・MetricsRangeProjector.java | U10 |
| `MakeNetworkInputSpec` | 10 ファイル: 設計 200 の jp・en、課題記録 3、`INDEX.md`、RFD0128 の実装記録、RFD0161（実装済み）、トピック別まとめ 314・324 | 設計 200 を U11 で直す。ほかは過去の記録か道具が作るもので直さない |
| `json/*.json`・`config/*.txt`・`dot/**/*.dot`（設計 140） | 設計 140 の jp・en の §7 の表 | U12 の (2) |
| `ForwardUpTo`（設計 130） | 設計 130 の jp 357 行・en 356 行 | U12 の (1) |

設定キーとメトリクスの名前は変えないので、設定とサンプルの移行は無い。公開ヘッダの口（関数の名前・引数・戻り値）は変えず、基盤の外で書ける拡張点も変えない。

### 6.5 ほかの作業・RFD との実装の順序

- 連続行動の PPO の作業（P28）とは、触るファイルが重ならない見込みである（§6.1 のファイルは、Env の基盤・経験・Runner の行動の強制と表示・LunarLander・PPO・分布のどれでもない）。その作業が設計 130・140 や nn_impl.cpp も直していたら、ブランチを main へ取り込むときに `anet-merge-branch` で突き合わせる。
- RFD0215（MuZero）とは触るファイルが重ならない。どちらが先でもよい。
- まだ実装していない RFD のうち、同じ箇所を名指すものを `docs/memo` の RFD の本文で引いた（検索語は §6.4 の名前と `StandardStreamLogger`・`LogStatus`・`LogJsonInternal`・`NetworkBranch::Execute`・`NetworkBody::Forward`・`ComputeDependencyClosure`・`MakeGraphViz`・`optuna_common`・`run-trial`・`LodIngestWriter`・`MetricsRangeProjector`・`MetricsIngestor`・`200_dqn_agents`。実装済みかは各 RFD を指す課題の状態で見た）。
  - RFD0169（core の外の拡張点）は、`json_util` を依存の表に挙げるだけで、契約を持たない。どちらが先でもよい。
  - RFD0096（メトリクスの step の軸）は、Viewer の取り込みの step の扱いを変える。本 RFD は step の端の求め方を各側に残す（U9）ので、どちらが先でもよい。後から入る側は、`ScalarStatsAccumulator` の足し込みの形のまま step の扱いを変える。
  - 設計 200 は、RFD0107・RFD0108・RFD0142・RFD0155・RFD0164・RFD0165・RFD0173・RFD0183・RFD0191・RFD0212 が別の節を直す。本 RFD が直すのは §2.2 の最後の 1 文だけなので、どちらが先でもよい。後から入る側は、今の文で読み直す。
- 段階を持つ RFD の途中で本 RFD が入っても、取り直す基準は無い（§5.1 の行は、出荷している設定の Run の結果を変えない）。

### 6.6 置き場を変えるときの扱い

追跡しているファイルやフォルダを移す・改名する・分ける・消すことはしない（Java の 2 ファイルを足すだけ）。[RFD レビュー観点](../quality/rfd.md) の「契約の変更」の表の行には当たらない。

## 7. 受入

C++ のテストの実行体は Debug（`out/test/Debug/` と `apps/runner/bin/Debug/`）を使う。「既知の失敗」は、本 RFD のコードに手を入れる前に同じ実行体を回して記録した失敗を指す。Python は repo の `.venv` の Python（P27）、Viewer は `src/apps/metrics-viewer` の `mvnw.cmd -B test`（P26）で回す。

| 番号 | 確かめること | 確かめ方 |
|---|---|---|
| A1 | ビルド | AGENTS.md の「AI エージェントでのビルド注意事項」の形で `cmake --build --preset x64-Debug` と、A13 用の Release の Runner の build が終了値 0 |
| A2 | 空白の判定（5f3ca7） | 足したテスト（`anet-core-base-test.exe "[rfd0214]"`）で、`TrimCopy` が `"  日本語  "` から `"日本語"`、`"日本語"` から `"日本語"`、`""` から `""`、`" \t\r\n"` から `""` を返す。`ParseDevice(" 日本語 ", "agent.device")` が、文言 `Invalid agent.device='` を含む誤りで止まる。init_test.cpp の「RFD0070 parses device specifications and preserves current CUDA index」が期待値を変えずに通る。str_util.hpp で、文字列 `::isspace)` が 0 件 |
| A3 | JSON の空のオブジェクト（9f029d） | 足したテスト（`"[rfd0214]"`）で、`round_numbers` に `{"options":{},"list":[],"none":null,"x":1.23456789,"nested":[{}]}` を渡すと、`options` と `nested` の要素が空のオブジェクト、`list` が空の配列、`none` が null、`x` が小数点以下6桁の `1.234568` になる。`round_numbers` に空のオブジェクトだけを渡すと空のオブジェクトを返す。MetricsLogger の `Log(tag, json)` で同じデータを記録し、`json/<tag>.json` と `metrics.jsonl` の同じ tag の `type=json` の行を読み戻すと、`data` が同じ形になる |
| A4 | 転送先のログのパス（b30f2f） | 足したテスト（`"[rfd0214]"`。app_util_test.cpp の Windows の区画）で、名前に日本語を含むディレクトリの下に `stdout.log` と `stderr.log` の名前のディレクトリを置いて `Start`・`LogStatus` を呼ぶと、`Failed to redirect stdout to ` と `Failed to redirect stderr to ` の WARN が 1 回ずつ出て、本文に UTF-8 の表記のパス（日本語の部分を含む）がある。app_util.cpp で、文字列 `_log_path_.string()` が 0 件。app_util_test.cpp の「Standard stream redirection failures warn once per path」が期待値を変えずに通る。転送できたときの INFO は、テストの実行体の標準出力を移すので単体テストに入れず、文字列の検索で確かめる |
| A5 | 補助ファイルの書き込みの失敗（d66829） | 足したテスト（`"[rfd0214]"`）で、Run のディレクトリに、書き出し先と同じ名前のディレクトリを置き（`json/<tag>.json`、`json/<tag>_<step>.json`、`config/<名前>.txt`、`dot/<tag>.dot`、`dot/<tag>/<tag>_<step>.dot`）、P9 の 6 つの口をそれぞれ 2 回呼ぶ。どれも例外を出さず、§5.2 の WARN（`operation=open`）が種類と tag の組ごとに 1 回だけ出る。JSON の 2 つでは、`metrics.jsonl` に `type=json` の行が呼んだ回数だけある。書き込みまたは flush に失敗すると `operation=write` の WARN に種類・tag・パスが含まれ、Run は継続する。失敗させない呼び出しでは WARN が 0 件 |
| A6 | Network の入力と同名の branch（064883） | 足したテスト（`"[rfd0214]"`）で、nn_test.cpp 3645 行と同じ構成（入力 `obs=[1,2]`・`aux=[9,9]`、branch `obs` ← `aux`、branch `target` ← `obs`、body output `features` ← `target`）について、(1) 通常の Forward の `features` が `[1,2]`、(2) 部分 Forward の `target` が `[1,2]`（今のテストのまま）、(3) capture で要求した `nn_trace/target/00_Input` が `[1,2]`、(4) 構造図の DOT に、入力 `obs` から branch `target` への辺と、入力 `aux` から branch `obs` への辺があり、branch `obs` から branch `target` への辺が無い。`anet-core-base-test.exe "[nn]"` が既知の失敗を除いて通る |
| A7 | Optuna の `run-trial` の終端（f238d4） | optuna_workspace_test.py に足したテストで、(1) `--nhead 0` と `--nhead -1` の `run-trial` が終了値 2 で終わり、workspace の Optuna の DB に試行が無い。(2) `--d-model` が `--nhead` で割り切れない `run-trial` が、文言 `d_model must be divisible by nhead` を標準エラーに出して終了値 2 で終わり、試行が無い。(3) 試行を作った直後（params の取り出し）、設定の生成（`render_config`）、結果の保存（`write_multiseed_summary_files`）のそれぞれで想定外の例外（`ValueError` でも `TrialExecutionError` の仲間でもないもの。例: `RuntimeError`）を起こすと、試行が FAIL になり、`failure_message` に例外の文言があり、harness ログに `trial-unexpected-error`、標準エラーに例外の文言が出て、終了値 2 で終わる。(4) (3) のあと、同じ params で `run-trial` を回し直すと、新しい試行が COMPLETE になる。Runner は、今のテストと同じく `run_runner` の代役で動かす |
| A8 | Optuna のメトリクスの開き方（a50734） | optuna_common.py で、文字列 `def resolve_metrics_path`・`def open_metrics_text`・`gzip.open` が 0 件、`metrics_source` からの読み込みが 1 件以上。optuna_metrics_gzip_test.py に、先頭に BOM を付けた生のファイルと gzip のファイルのそれぞれで `scalar_records` が最初の行を読むテストを足す。optuna_metrics_gzip_test.py・metrics_source_test.py・inspect_run_test.py・optuna_workspace_test.py が通る |
| A9 | Viewer の統計（9ab26a） | 足した Java のテストで、同じ点の列を取り込み、全期間の `TagStats` と、step の全範囲を指定した範囲統計の件数・平均・分散・標準偏差・最小・最大・最後の値・step の端が、どれも等しい（浮動小数点は値の完全一致）。`src/apps/metrics-viewer/src/main` で、文字列 `m2 += delta` が `ScalarStatsAccumulator.java` の 1 件だけ。`MetricsCacheIntegrationTest`・`MetricsApiIntegrationTest`・`MetricsIngestorIntegrationTest` が通る |
| A10 | LOD と射影の同値の極値（9bef9e） | 足した Java のテストで、同じ最小値と同じ最大値を別々の子に持つ点の列を取り込むと、保存した親の bucket の最小と最大の step が、序数の小さい点の step になる。表示範囲の端が bucket の途中にかかる射影（完成した bucket と端の L0 の点を合わせる場面）でも、同じ step になる。`src/apps/metrics-viewer/src/main` で、文字列 `minOrdinal() <` と `maxOrdinal() <` が `LodExtremeOrder.java` だけに当たる。`MetricsLodIntegrationTest`・`LodPageCacheTest` が通る |
| A11 | 文書（U11・U12） | 設計 200 の jp・en で `MakeNetworkInputSpec` が 0 件で、構築の手順が §3.10 の順で書かれ、247 行の段落と設計 135 §6.1 へのリンクがある。設計 130 の jp・en の部分 Forward の文に、通常の Forward と構造図も同じ参照元を使うことがある。設計 140 の jp・en の §7 の表に、U12 の (2) の扱いがある。Optuna の利用ガイドに、U12 の (3) の 2 点がある。設計 210 の jp・en の §5 の表に、`ScalarStatsAccumulator` と `LodExtremeOrder` の行がある。設計 130・140・200・210 の英訳の 1 行目の `translated-from` の blob が、直したあとの和文の `git hash-object` と一致し、`progress:done` である |
| A12 | 正しい設定の Run の結果（G2・U13） | RFD0103 の検証資材（[run_validation.py](../../src/core/base/testdata/rfd0103/run_validation.py)）の 6 構成・短縮条件（P2）と正規化の方法を使い、今回の着手時に今の設定を固定して解決し、同じ入力を U1 で保存した Debug の実行体と、変更後の Debug の実行体に渡す。各 Run の終了値が 0 で、各構成の比較点が 1 点以上あることを確かめる。(1) `90_perf/`・`91_resource/`・`92_resource/` を除く全 scalar の tag・step・値が、6 構成とも一致する（除くのは、走らせるたびに変わる実時間と資源の値だから。NaN は同じ表記どうしで一致とする）。(2) `json/metrics.scalar.defs.json` が前後で同じ中身。(3) ログの WARN と ERROR の行（時刻の欄を除く）の並びが一致する。(4) Run の `json/`・`config/`・`dot/` のファイル名の集合が一致し、中身は、Run の名前と Run のディレクトリの文字列を同じ印に置き換えたうえで一致する。残る差は、空のオブジェクトの位置の `null` と `{}` の違い（§5.1 の 2 行目）だけで、差のあったファイルと位置を実装記録に書く。乱数呼び出しの追加・削除・並べ替え、および乱数を使う module の構築順・呼び出し順の変化がないことを C++ 差分の読解でも確認する。比較の入出力は `.scratch/rfd0214/` に置く |
| A13 | 速さ（G3・U15） | U1 で保存した Release の実行体と変更後の Release の実行体を、LunarLander の評価停止の短い Run（A12 の LunarLander の skip 無効の設定を使い、`app.exp_exit_step = 20000` と `app.batchrun.exp_exit_step = 20000` を指定する。`config/config_data.txt` で Runner が読む `app.exp_exit_step = 20000` と `run.eval_schedule.[eval].interval`・`run.eval_schedule.[eval_target].interval`・ほかの有効な各評価スロットの `interval` がすべて 0 であることを確認する。前後とも `90_perf/12_exp_step_per_sec` が3点以上あること）で、捨て Run のあと交互に 3 巡以上流す。各 Run の `90_perf/12_exp_step_per_sec` の最後の点を群（変更前・変更後）ごとに中央値にとり、変更後の中央値が変更前の最小値以上。メイン機で正式の Run が走っているときは測らず、測れなかったことを実装記録に書いて残件にする |
| A14 | 既存のテスト | `anet-core-base-test`・`anet-algo-dqn-test`・`anet-algo-imagecls-test`・`anet-algo-muzero-test`・`anet-algo-ppo-test`・`anet-env-*-test` が、既知の失敗のほかに失敗を出さない。AGENTS.md の 589〜595 行の Python のテストと、`atari5_test.py`・`btr_to_metrics_test.py` が通る。Viewer の `mvnw.cmd -B test` が通る（Edge が無い環境では Playwright のテストは skip され、失敗に数えない） |

## 8. issue の対応表

| issue | 題（要点） | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261201-5f3ca7](../management/issues/issue-20261201-5f3ca7.md) | TrimCopy が UTF-8 の非 ASCII バイトを負の値のまま空白判定へ渡す | 312_util・316_config | [str_util.hpp](../../src/core/base/include/anet/str_util.hpp) 13〜18・100〜106 行、[str_util.cpp](../../src/core/base/src/str_util.cpp) 48 行、[tensor_util.cpp](../../src/core/base/src/tensor_util.cpp) 16〜39 行 | U2 | A2・A12・A14 |
| [issue-20261201-9f029d](../management/issues/issue-20261201-9f029d.md) | JSON の数値を丸めると空のオブジェクトが null として記録される | 312_util・317_metrics | [json_util.cpp](../../src/core/base/src/json_util.cpp) 9〜25 行、[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) 680・745 行、[config.cpp](../../src/core/base/src/config.cpp) 973 行 | U3 | A3・A12・A14 |
| [issue-20261201-b30f2f](../management/issues/issue-20261201-b30f2f.md) | 非 ASCII の workspace で標準出力の転送先ログだけがコードページに依存する | 312_util・110_runner_app | [app_util.cpp](../../src/core/base/src/app_util.cpp) 97〜101・597〜610 行、[app_util_test.cpp](../../src/core/base/src/app_util_test.cpp) 419〜441 行 | U4 | A4・A14 |
| [issue-20261201-d66829](../management/issues/issue-20261201-d66829.md) | MetricsLogger の個別 JSON・設定・DOT の書き込み失敗が報告されない | 317_metrics | [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) 678〜696・698〜717・719〜734・741〜762・864〜875・877〜890 行 | U5・U12 | A5・A11・A12・A14 |
| [issue-20261201-064883](../management/issues/issue-20261201-064883.md) | NN 入力と branch が同名のとき通常 Forward と部分 Forward の参照元が異なる | 315_nn | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) 1289・1388・1410〜1500・1732・2238〜2250 行、[nn_test.cpp](../../src/core/base/src/nn_test.cpp) 3645 行 | U6・U12・U15 | A6・A11・A12・A13・A14 |
| [issue-20261201-f238d4](../management/issues/issue-20261201-f238d4.md) | Optuna の run-trial で設定生成などに失敗すると試行が RUNNING に残る | 311_dev_tools | [optuna_common.py](../../apps/tools/optuna_common.py) 2728〜2809・3111〜3181 行、[dropmerge_optuna.py](../../apps/tools/dropmerge_optuna.py) 360〜366・501 行 | U7・U12 | A7・A11・A14 |
| [issue-20261201-a50734](../management/issues/issue-20261201-a50734.md) | Optuna が Run のメトリクスを raw と gzip から選んで開く処理を別に持つ | 311_dev_tools | [optuna_common.py](../../apps/tools/optuna_common.py) 917〜941・1000・2904 行、[metrics_source.py](../../apps/tools/metrics_source.py) 13〜55 行 | U8 | A8・A14 |
| [issue-20261201-9ab26a](../management/issues/issue-20261201-9ab26a.md) | Metrics Viewer の全期間統計と範囲統計が平均・分散を別々に計算している | 120_metrics_viewer | [MetricsIngestor.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestor.java) 970〜988 行、[RangeStatsQuery.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RangeStatsQuery.java) 15〜66 行、[MetricsRepository.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRepository.java) 417〜435 行 | U9・U12 | A9・A11・A14 |
| [issue-20261201-9bef9e](../management/issues/issue-20261201-9bef9e.md) | LOD 保存と表示範囲への射影が同値の極値の選び方を別々に持つ | 120_metrics_viewer | [LodIngestWriter.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodIngestWriter.java) 131〜142 行、[MetricsRangeProjector.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRangeProjector.java) 247〜258 行 | U10・U12 | A10・A11・A14 |
| [issue-20261201-a75f81](../management/issues/issue-20261201-a75f81.md) | 設計200の日英版が廃止済みの MakeNetworkInputSpec を案内している | 324_dqn・314_tensor | [設計 200](../design/200_dqn_agents.jp.md) 218・247 行、[200_dqn_agents.en.md](../design/200_dqn_agents.en.md) 219 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) 590〜663 行 | U11 | A11 |

## 9. グリルの材料

起票の会話（2026-12-01）の開発者の発言。決定としては扱わない。

1. 「３RFDまとめて対処してもらいました。んで、Codexリセット権が12月2日 7:39期限なんだけど、同日9時に一斉リセットがあるらしい。PPOの連続行動空間対応は専用ワークツリーで振るとして、もう一個ふりたい。何かない？監査で増えたIssueを対応するか、もしくは別の何かでも。」
2. 「A と B の 2 本」（AI が示した案のうち、A＝監査で増えた不具合と小さな整理の 10 件、B＝MuZero の不具合とテストの 5 件の 2 本を選んだ）

AI が会話で示した案: 監査で増えた課題から、連続行動の PPO の作業と触る場所が重ならず、判断の要らないものを集める。A（基盤・道具・Viewer・設計文書の 10 件）を本 RFD に、B（MuZero の 5 件）を RFD0215 にする。判断が残るので外したもの: [issue-20261201-a79486](../management/issues/issue-20261201-a79486.md)（設定の記録の数値の有効桁。直すと記録の書式が変わり、過去の Run との比較に響く）、[issue-20261201-b5b576](../management/issues/issue-20261201-b5b576.md)（画像の tag のファイル名の衝突。分けるか報告するかの選択）、[issue-20261201-fe9b95](../management/issues/issue-20261201-fe9b95.md)（Runner の GUI で、PPO の作業も Runner を触る）、[issue-20261201-06f84b](../management/issues/issue-20261201-06f84b.md)・[issue-20261201-e77032](../management/issues/issue-20261201-e77032.md)（DQN の上位エピソード記憶と RND。e77032 は測ってから決める）。

## 10. 関連

- 設計 [130](../design/130_neural_networks.jp.md)・[135](../design/135_forwarder_and_perception.jp.md)・[140](../design/140_observability.jp.md)・[200](../design/200_dqn_agents.jp.md)・[210](../design/210_metrics_viewer.jp.md)・[Optuna の利用ガイド](../design/optuna.md)
- [ADR 0031](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md)、[ADR 0021](../adr/0021-run-classification-by-workspace-folder.md)
- [RFD0117](0117_warn_policy_and_unread_config_10rfd.md)、[RFD0103](done/0103_temporl_reference_alignment_10rfd.md)、[RFD0210](0210_runner_metrics_core_refactors_10rfd.md)、[RFD0215](0215_muzero_audit_fixes_10rfd.md)、[RFD0169](0169_outside_core_extension_layout_10rfd.md)、[RFD0096](0096_metrics_step_axis_interval_10rfd.md)
- トピック別まとめ [312](../wiki/concepts/framework/312_util.md)・[316](../wiki/concepts/framework/316_config.md)・[317](../wiki/concepts/framework/317_metrics.md)・[315](../wiki/concepts/framework/315_nn.md)・[311](../wiki/concepts/framework/311_dev_tools.md)・[324](../wiki/concepts/framework/324_dqn.md)・[314](../wiki/concepts/framework/314_tensor.md)・[Metrics Viewer](../wiki/concepts/apps/120_metrics_viewer.md)・[RunnerApp（110）](../wiki/concepts/apps/110_runner_app.md)
