# RFD0210: Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件（設定の記録のファイル名、RunManager と EvalRunner の分割、episode group の対応、メトリクスの宣言の語と定義、Evaluation Trace の列、probe、観測のキー、テストの文字列）

> 2026-11-30 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 起点: 2026-11-29〜30 の会話。開発者は、実装を待つ RFD をできるだけ用意したいと述べ、続けて、見る余裕が無いので質問の要らない、危険の少ないリファクタリングを先にしたいと述べた（§9）。課題の台帳から、種別がリファクタリングで、対応方針に開発者の判断が残らない課題を選び、置き場ごとに 3 本（本 RFD は Runner・メトリクス・Env 基盤、RFD0211・RFD0212 は別の置き場）に分けた。本 RFD に割り当てた 11 件のうち、[issue-20261123-8cf911](../management/issues/issue-20261123-8cf911.md) は、コードを読んで判断が残ると分かったので外した（§1.3）。
> 課題: [issue-20261123-3ebab4](../management/issues/issue-20261123-3ebab4.md)・[issue-20261111-4a6b6f](../management/issues/issue-20261111-4a6b6f.md)・[issue-20261111-7cc67b](../management/issues/issue-20261111-7cc67b.md)・[issue-20261111-fe23e0](../management/issues/issue-20261111-fe23e0.md)・[issue-20261103-78c643](../management/issues/issue-20261103-78c643.md)・[issue-20261111-645ecc](../management/issues/issue-20261111-645ecc.md)・[issue-20261111-be150a](../management/issues/issue-20261111-be150a.md)・[issue-20261111-0ef722](../management/issues/issue-20261111-0ef722.md)・[issue-20261123-79bf13](../management/issues/issue-20261123-79bf13.md)・[issue-20261123-b1205d](../management/issues/issue-20261123-b1205d.md)（いずれも題材）。

> 2026-11-30 実装入口のレビューで、評価ログの比較対象、観測キーの経路別の期待値、削除対象と件数を訂正した。

## 1. 目的と問題

### 1.1 問題

2026-11-03〜23 のリファクタリング候補の抽出と定常整備で、基盤（`src/core/base`）と Runner（`src/apps/runner`）のテストに、同じ規則の写し、長い関数、文字列で持つ種類、使われないコードが 10 件見つかった（§3）。種類は 4 つである。

- 同じ規則の写しが別々の場所にある（3ebab4 の設定の記録のファイル名、fe23e0 の episode group と lane の対応、79bf13 の観測のキーの解き方、645ecc の宣言の語と種類の対応、b1205d のテストの文字列）。
- 1 つの関数が複数の仕事を抱える（4a6b6f の RunManager のコンストラクタ、7cc67b の EvalRunner の 1 step、78c643 の ObserverFactory のコンストラクタ）。
- 取りうる値が決まっているものを文字列で持ち、比べている（645ecc の解決済みの定義、be150a の Evaluation Trace の列）。
- 使われないコードと、写しになった 2 つの probe・5 つの集計がある（0ef722）。

どれも、課題の対応方針に直す形が書いてある。方針が「別に決める」とした食い違いは、本 RFD では揃えず、今の挙動を保つ（§1.3）。

### 1.2 ゴール

- G1. 題材の課題 10 件が片付く（各課題の事象のうち、§1.3 で範囲の外に置いたもの以外が残らない）。
- G2. 挙動を変えない。§7 の A13 の 7 構成で、時間と資源を除く全 scalar、メトリクスの定義の記録、ログの WARN と ERROR の行が、実装の前後で一致する。設定キー、受け付ける語、エラーの文言と時機、乱数の順を変えない（P1・P2）。わざと変えるのは、probe が値を取れないときの WARN の文言の中のクラス名（`BatchExperienceVectorProbe` を `TensorVectorProbe` へ）だけで、出る回数は変えない（U9）。
- G3. 毎 step の経路（fe23e0）の速さを落とさない（A14）。

### 1.3 非ゴール（退けた案と、本当の制約か）

| 退けた案 | 理由 | 本当の制約か |
|---|---|---|
| Agent の拡張点 `AgentFactory::CreateAgent` から Notifier の引数を外す（[issue-20261123-8cf911](../management/issues/issue-20261123-8cf911.md)） | 唯一の利用は RunnerApp のテストの代役で、RunnerFrame の train observer より前に probe を付けるためである。RunnerApp は、構築した RunManager の受け取りと RunnerFrame の初期化を 1 つの関数の中で続けて行う（[RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp) 459〜548 行の `ReceiveRunConstructionResult`）ので、引数を外すと、テストの細工を RunnerApp のテスト用の口か Notifier の新しい口へ移す判断が要る。基盤の外で書ける拡張点の口の変更でもある | 制約ではない。8cf911 で、移す先を決めてから行う |
| graph の宣言の文法を scalar・trace と揃える（`@event`・`$step` を受ける、未知の `@`・`$` の語を止める、既定の間隔を変える） | 受け付ける語が変わる。graph の未知の語と既定の間隔の扱いは [issue-20261125-29c3b2](../management/issues/issue-20261125-29c3b2.md) に判断が残る（P7）。本 RFD は字句の分け方だけを共通にし、graph が受け付ける語と扱いは §5.2 のとおり保つ | 制約ではない。29c3b2 で決める |
| 宣言の語の 2 つの食い違い（`$agent_step` がメトリクスの宣言の語に無いこと、属性形の step が `step:train_step`・`step:learn_step` を受けないこと）を揃える | 受け付ける語が増える。645ecc の方針が「別に決める」とする | 制約ではない。起票の候補（U7） |
| trace の宣言の集約の接頭辞の判定（`mean.` などで始まるキーを拒む）を、共通の `ParseScalarAggregationKey` に寄せる | 長さの条件が違い、`mean.` だけのキーの扱いが変わる（§3.6） | 制約ではない。起票の候補（U7） |
| 観測のキーの解き方の、subkey が空のときの文言と扱い、subkey を付けた経路の dtype を揃える | 79bf13 の方針が、挙動に関わるので各所に残すとする | 制約ではない。揃えるなら別の課題 |
| 2 つの probe の食い違い（取れないときの WARN の有無、index が負のときの扱い、min・max の設定の仕方）を揃える | 0ef722 の方針が、取得元ごとの引数として残すとする（WARN のクラス名だけを U9 のとおり変え、回数を保つ） | 制約ではない |
| lane ごとの Reset・Step の書き込みの写しをまとめる（[issue-20261111-006d9a](../management/issues/issue-20261111-006d9a.md)） | 006d9a は、食い違い（範囲の外の `env_index` など）を揃えるかの判断を先に要する。fe23e0 とは別の関心 | 制約ではない。006d9a で行う |
| 評価 session 用の EvalRunner が、同じ Env を基底の `env_` と `session_env_` の両方に持つ形をやめる | 基底の Runner が `env_` を要る。7cc67b の方針はこの形を変えると書いていない | 制約ではない（U4 で RunSession の中の読み先だけを揃える） |

### 1.4 機構とゴールの対応

新しい機構と概念は足さない。変えるものとゴールの対応は次のとおり。

| 変えるもの | ゴール |
|---|---|
| 写しを 1 か所の口にまとめる（U2・U5・U7・U10・U11） | G1・G2 |
| 長い関数を、役割ごとの関数に分ける（U3・U4・U6） | G1・G2 |
| 文字列で持つ種類を、種類の値で持つ（U7・U8） | G1・G2 |
| 使われないコードを消し、写しの probe と集計をまとめる（U9） | G1・G2 |
| 毎 step の経路で、終端の印の CPU への移し替えを結果ごとの 1 回へ寄せる（U5） | G2・G3 |
| 文書の追随（U12） | G1 |

### 1.5 成功の測り方

- §7 の受入が全部通り、題材の 10 件の AI の判定が「残件無し」になる。
- 7 構成の比較（A13）で、時間と資源を除く全 scalar の点、定義の記録、WARN と ERROR の行が一致する（G2）。
- 速さの比べ（A14）で、変更後の中央値が変更前の最小値以上になる（G3）。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 守る線 | 読み口と配線の整理では、metrics の出力・定義の記録・WARN・fail-fast の文言と時機を変えない。同じ seed・決定的モードの短い Run で比べる | [RFD0094](done/0094_evalpanel_step_history_10rfd.md) の §4.1 D3、[317 のトピック別まとめ](../wiki/concepts/framework/317_metrics.md) と [318](../wiki/concepts/framework/318_rl_core.md)・[320](../wiki/concepts/framework/320_env_core.md) の「変えるときの条件」 | 対象外 |
| P2 | 守る線 | 「挙動を変えない」には、ログの文言と WARN の出る回数を含める | [リファクタリング観点](../quality/refactor.md) の「運用ルール」（82 行） | 対象外 |
| P3 | 既存部品の働き | RFD0103 の検証資材は、8 lane・batch 16・warmup 256・容量 4096・RR1・seed 1・8704 experience・FP32・決定的な backend・評価停止の短い Run を、前と後の実行体で走らせ、`90_perf/`・`91_resource/`・`92_resource/` を除く全 scalar を比べる。評価は止めるので、評価の経路は通らない | [RFD0103 の検証資材の README](../../src/core/base/testdata/rfd0103/README.md) の 9〜11 行、[run_validation.py](../../src/core/base/testdata/rfd0103/run_validation.py) の 13〜14・29〜63 行 | 対象外 |
| P4 | 事実 | seed は、群の名前の hash と master seed から作る。引く順には依らない | [random.cpp](../../src/core/base/src/random.cpp) の 164〜171 行 | 対象外 |
| P5 | 事実 | `EpisodeStatsAccumulator::Add` を呼ぶのは 2 か所で、どちらも直前に `ValidateEpisodeStructure` を通す。`ValidateEpisodeStructure` は done・truncated・`continue_state.episode_start` が Bool で長さ num_envs かを `ReadBoolMask` で確かめ、外れたら止める。`EvalSessionEnv::Reset` が `HasAllFreshGroups` に渡す継続状態は、同じ確かめを通った Step の結果の控えである | [trainer.cpp](../../src/core/base/src/trainer.cpp) の 92〜93 行、[env.cpp](../../src/core/base/src/env.cpp) の 132〜148・190〜200・379〜380・417〜418・446 行 | 対象外 |
| P6 | 事実 | MetricsLogger は、設定の記録（`Log(tag, Config)` と `Log(tag, ConfigData)`）を Run の `config` ディレクトリの `<SanitizeFilename(tag)>.txt` に書く。`SanitizeFilename` は private である | [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) の 592〜605・689〜692・706〜709 行、[metrics_logger.hpp](../../src/core/base/include/anet/metrics_logger.hpp) の 236 行 | 対象外 |
| P7 | 過去の判断 | graph の宣言の字句の解析を scalar・trace と共通にする形は、受け付ける語が変わりうるので、RFD0206 では数の読み取りの直しから分け、78c643 で行えるとした | [RFD0206](0206_core_and_app_small_fixes_10rfd.md) の §1.3、[317 のトピック別まとめ](../wiki/concepts/framework/317_metrics.md) の「選ばなかった形」 | 対象外 |
| P8 | 既存部品の働き | `ParseMetricTokens` は、空白で区切った語を種類（key・event・step・target・scope・ema・属性）に分けるだけで、止めない。知らない語は key になり、止めるかは呼び出し側が決める | [metrics.cpp](../../src/core/base/src/metrics.cpp) の 39〜117 行、[metrics_impl.hpp](../../src/core/base/src/metrics_impl.hpp) の 5〜17 行 | 対象外 |
| P9 | 守る線 | 名前を変える・消すときは、旧い名前の別名や互換の分岐を残さない | [AGENTS.md](../../AGENTS.md) の「クリーンブレーク方針」 | 対象外 |
| P10 | 事実 | Runner の GUI のテストの実行体 `AnetRLRunner-gui-test` は全体の build に入らない（`EXCLUDE_FROM_ALL`）。EvalTracePanel・LogPanel・RunnerApp のテストはこの実行体にある | [src/apps/runner/CMakeLists.txt](../../src/apps/runner/CMakeLists.txt) の 151 行 | 対象外 |
| P11 | 事実 | RFD0161 の再グリルの D8 で、EvalRunner の強制行動は `MakeActionOptions` で渡す形になり、「負の数で強制なし」と行動を引数に取る `DoStep` は消えた。`last_forced_` は lane の印から作る | [trainer.cpp](../../src/core/base/src/trainer.cpp) の 257〜340 行、課題 7cc67b の「事象」の 2026-11-23 の行 | 対象外 |

## 3. 現状（2026-11-30 に確かめた）

行番号は 2026-11-30 の作業ツリー（HEAD 96b82055。SIL のコミット bbe72a51 と PPO のマージのあと）による。課題の記録の行番号と違うものは、ここが新しい。

### 3.1 設定の記録のファイル名（3ebab4）

- [trainer.cpp](../../src/core/base/src/trainer.cpp) 20〜34 行の `SanitizeEnvConfigFilename` は、`MetricsLogger::SanitizeFilename`（[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) 592〜605 行）と同じ置換の表である。22 行のコメントも「同じ置換規則」と書く。
- `RunManager::LogEnvConfig`（trainer.cpp 1244〜1262 行）は、`"env." + 名前` を置換して `".txt"` を足し（1254 行）、実際に書かれるファイル名を予測して衝突を確かめる。衝突なら `Env config filename collision. filename='...'` で止まる（1256〜1259 行）。実際の書き出し先は P6 のとおり。
- 呼び出しは、コンストラクタの 1050 行（train）と 1191 行（評価 session）、`CreateEvalRunner` の 1277 行。衝突で止まることは [trainer_test.cpp](../../src/core/base/src/trainer_test.cpp) 1196 行の TEST_CASE が確かめる。

### 3.2 RunManager のコンストラクタ（4a6b6f）

- `RunManager::RunManager`（trainer.cpp 928〜1216 行、289 行）が、評価の予定の読み取りと検証、名前の予約の検査、seed、Env、Agent、TrainRunner、評価 tag ごとのループ（1081〜1209 行）、メトリクスの配線を抱える。
- 名前の検査が 2 つあり、文言が同じである（ラムダ `validate_planned_name` の 949〜961 行と、`EnsureEnvNameAvailable` の 1224〜1236 行）。
- 「definition-only」の 3 行（INFO・`dormant_eval_tags_` への追加・名前の登録）が 2 回ある（1124〜1126 行と 1138〜1140 行）。
- 関数の中の `EvalScheduleConfig`（940〜946 行）に 5 項目を詰め、ループの中で 5 つのローカルへ取り出し直す（1129〜1134 行）。
- 「読む → 負なら止める」の検査が 5 回ある（983・990・996・1108・1115 行の文言）。
- EvalRunner を作る手順（名前の検査 → seed → `CreateBatchEnv` → `LogEnvConfig` → `ActorRequest` → 構築 → 登録 → 名前の登録）が、コンストラクタ（1172〜1199 行）と `CreateEvalRunner`（1264〜1287 行）に 2 回ある。違いは、seed の群の名前（`eval_env/<tag>` と `eval_panel/<tag>`）、lane の数、評価 session の包み（`EvalSessionEnv`）である。
- コンストラクタの中でしか使わないものがメンバになっている。`metrics_wiring_`（[trainer.hpp](../../src/core/base/include/anet/trainer.hpp) 289 行）は 1211 行の代入だけで、作ったあとは誰も触らない。`dormant_eval_tags_`（288 行）を使うのはコンストラクタの中だけである。`MetricsWiring`（trainer.cpp 835〜926 行）はコンストラクタの中で配線を行うクラスで、作ったあとは仕事をしない。
- seed は P4 のとおり引く順に依らない。

### 3.3 EvalRunner の 1 step（7cc67b）

- 公開の `DoStep` は 3 つある（trainer.hpp 137〜139 行）。`DoStep(event_counts, options)`（trainer.cpp 257〜261 行）は `DoStepInternal(event_counts, true, options)` を呼ぶ。`DoStep(event_counts)`（332〜335 行）と `DoStep(options)`（337〜340 行）はそこへ渡す。評価 session の `RunSession` は `DoStepInternal(event_counts, false, {})` を直接呼ぶ（363 行）。
- `DoStepInternal`（263〜330 行）は、真偽の引数 `notify_episode_end` で、エピソード終了の集計と通知（`AccumulateAndNotifyEpisodeEnd`）を行うか、`last_step_had_episode_end_ = false` だけを書くかを切り替える（320〜325 行）。この切り替えは、カウンタを進めたあと（312〜314 行）、TrainEvent の通知（326 行）の前にある。
- `DoStep(options)` は、メンバの `step_counts_` を const の参照のまま `event_counts` として渡す（339 行）。`DoStepInternal` は途中で `step_counts_` を進める（312〜314 行）ので、`AccumulateAndNotifyEpisodeEnd` が読む `event_counts` は進めたあとの値になる。引数の型からは、呼んだ時点の値に見える。
- 強制行動の扱いは P11 のとおり直っている（課題の事象の `-1` と `last_forced_` の全要素の書き込みは残っていない）。
- コンストラクタ 2 つ（213〜223 行と 225〜236 行）は、`session_env_` の初期化 1 行のほかは同じ文である。
- `RunSession` は、Reset・`GetBatchSpec`・EpisodeEndEvent の `.env` では `session_env_` を（355・365・369 行）、`ValidateEpisodeStructure`（356 行）と SessionEndEvent の `.env`（405 行）では `env_` を使う。2 つは同じ Env である（225〜236 行）。

### 3.4 episode group と lane の対応（fe23e0）

- `BatchEnvSpec`（[rl.hpp](../../src/core/base/include/anet/rl.hpp) 310〜317 行）は `num_envs`・`num_threads`・`episode_scope` と `ToJson`・`ToString` だけを持つ（定義は [rl.cpp](../../src/core/base/src/rl.cpp) 370・389 行）。
- 範囲 `src` の `_test.cpp` 以外で `episode_scope ==` を引くと 19 行（env.cpp 12 行、trainer.cpp 4 行、observers.cpp 3 行）。このうち、次の 4 種の式が 14 行である。
  - group の数（PER_LANE なら num_envs、SHARED なら 1）: env.cpp 211・237・285・315 行、trainer.cpp 1182 行、observers.cpp 1123 行。
  - group の終端を読む lane（PER_LANE なら group、SHARED なら 0）: env.cpp 215・290 行。
  - 通知と scalar の読み出しの env_index（PER_LANE なら group、SHARED なら -1）: env.cpp 397 行、trainer.cpp 103・365 行、observers.cpp 1126 行。
  - lane の属する group（PER_LANE なら lane、SHARED なら 0）: env.cpp 181 行、trainer.cpp 187 行。
  - 残る 4 行は、SHARED のときの印の検証（env.cpp 175・203 行）、lane の範囲の検査（env.cpp 254 行）、集約の要否の検査（observers.cpp 1117 行）で、対応の式ではない。env.cpp 274 行の `Add` の分岐（報酬を足すループを PER_LANE と SHARED で 2 つ書く）は、lane の属する group の式で 1 つにできる。
- 終端の印を CPU へ移して読む処理が、`ReadBoolMask`（env.cpp 132〜148 行）のほかに 3 か所ある。`EpisodeStatsAccumulator::Add`（260〜300 行）は done と truncated を Bool にして OR を取り CPU へ移す（268〜269 行）。`EvalSessionEnv::HasAllFreshGroups`（342〜351 行）は episode_start を CPU へ移して読む。`ThreadPoolDiscreteEnv::Step` は `logical_or` を取り、cuda なら CPU へ移して数える（958〜963 行）。
- `BatchStepResult::GetEpisodeEndMask`（rl.cpp 1252〜1259 行）は、`done.logical_or(truncated)` を CPU へ移した結果を、結果ごとに 1 回だけ作って持つ。
- `Add` が受ける印は P5 のとおり Bool で長さ num_envs に決まっているので、Bool へ直す変換は効かず、`GetEpisodeEndMask` と同じ値になる。

### 3.5 ObserverFactory のコンストラクタと graph の宣言（78c643）

- `ObserverFactory::ObserverFactory`（[observers.cpp](../../src/core/base/src/observers.cpp) 1397〜1747 行、351 行）は、1 つのループの中で scalar（1412〜1600 行付近）・trace（1601〜1673 行付近）・graph（1677〜1745 行）の宣言を読む。tag の切り出しは 3 つとも `ReadFlatMetricTag` を使う（1405〜1407 行）。
- scalar と trace は `metric_tokens::ParseMetricTokens`（P8）で語を分ける（1415・1615 行）。graph は `anet::Split` で分け、独自の if の連鎖で読む（1683〜1726 行）。graph の扱いは §5.2 の表のとおりである。
- graph の宣言のテストは、[observers_test.cpp](../../src/core/base/src/observers_test.cpp) の 1796 行（宣言 1 つで Observer を作る）と、2104〜2130 行付近（RFD0206 の数の属性）にある。§5.2 の各行を通すテストは無い。

### 3.6 宣言の語と種類の対応、解決済みの定義（645ecc）

- 語の解析 `ParseMetricTokens`（metrics.cpp 40〜117 行）は、語を種類に分ける if の連鎖（44〜74 行）と、同じ語をもう一度比べて種類の値にする if の連鎖（75〜114 行）を別に持つ。同じ意味の語を複数受け付ける（`$exp`・`$batch_experience`、`$update_result`・`$batch_update_result`・`$result`、`$action`・`$action_info`、属性名の `step`・`step_axis` など）。
- 種類の値から語へ戻す表が observers.cpp にもある。`StepAxisToken`（1301 行）・`EventToken`（1314 行）・`FieldToken`（1325 行）と、`MetricsLogTraceObserver::OnEpisodeEnd` の中の switch（885 行からの関数の 891 行付近。エラーの文言の中だけで使う）。StepAxis から語へは rl.hpp 141 行の `toString` もあり、こちらは `train` の形を返す（`StepAxisToken` は `train_step` の形）。
- 解決済みの定義（[observers.hpp](../../src/core/base/include/anet/observers.hpp) 495 行の `ScalarMetricDef`、513 行の `TraceMetricDef`）は、step の軸・event・target を文字列で持つ。`ScalarMetricDef` は、source_key・interval・scope・eval_name と event・target を、`subscription`（`ScalarMetricSubscription`、rl.hpp 1073〜1080 行）の中にも種類の値で持つ。記録の所（observers.cpp 1543〜1567 行付近）で同じ値を 2 回ずつ書く。
- 2 つの定義は 9 個の欄が同じで、JSON 化（`ScalarMetricDefsToJson` 1354 行、`TraceMetricDefsToJson` 1379 行）の 6 項目も同じ式である。trace の定義は event を直書きの `"episode_end"` で入れる（1669 行）。
- 定義の文字列の欄を本番で読むのは JSON 化だけである（範囲 `src` の `_test.cpp` 以外を `def.step_axis`・`def.runner`・`def.event`・`def.target` で引いた結果、observers.cpp 1360・1361・1368・1369・1384・1391 行）。テストでは、[observers_test.cpp](../../src/core/base/src/observers_test.cpp)・[dqn_trainer_test.cpp](../../src/algo/dqn/src/dqn_trainer_test.cpp)・[config_baseline_test.cpp](../../src/core/base/src/config_baseline_test.cpp)・[ppo_config_baseline_test.cpp](../../src/algo/ppo/src/ppo_config_baseline_test.cpp) が定義の型を名指す。
- 宣言の語の食い違いが 2 つある（`$agent_step` が `ParseMetricTokens` の語に無く、Evaluation Trace の列の解析が生の文字列で受ける。属性形の step が `step:train_step` を受けない）。trace の宣言は集約の接頭辞を `starts_with` で手で判定し（observers.cpp 1654〜1655 行）、`mean.` だけのキーも拒む。ほかの箇所が使う `ParseScalarAggregationKey`（util.cpp）は接頭辞より長いことを求めるので、`mean.` だけのキーを集約の無いキーとして扱う。

### 3.7 Evaluation Trace の列（be150a）

- `StepTraceColumnSpec`（[metrics.hpp](../../src/core/base/include/anet/metrics.hpp) 34〜41 行）は、target を `$` 付きの語（`$runner` など）の文字列で、display を `"value"`・`"name"`・`"value_name"`・`"pct"` の文字列で持つ。
- 文字列の比べが 3 ファイルにある。metrics.cpp（137〜186 行の Parse、241〜250 行の `StepTraceBuilder` の取得元の決定、280 行）、[gui.cpp](../../src/core/base/src/gui.cpp)（942〜949 行）、[EvalTracePanel.cpp](../../src/apps/runner/src/EvalTracePanel.cpp)（65・324・336・348〜349・472・668 行）。
- metrics.cpp 241〜244 行は、target を EventField へ直す 4 段の三項演算で、lane ごと・列ごとに毎回走る。4 つの語に当たらなければ ENV_STEP とみなす。
- 「離散 action の列か」（target が `$action_info` で key が `action`）の判定が、metrics.cpp 154 行と gui.cpp 942 行にある。EvalTracePanel.cpp 668 行は、key が `action.[` で始まる列も含めて判定する（別の判定である）。

### 3.8 probe（0ef722）

- [probe.hpp](../../src/core/base/include/anet/probe.hpp)（455 行）と [probe.cpp](../../src/core/base/src/probe.cpp)（1219 行）のうち、範囲 `src` で構築・呼び出しが 0 件のものは次のとおり（各名前で `git grep`。probe.hpp・probe.cpp の中と、コメントの行を除く）。
  - `ScalarProbe` の系統（probe.hpp 15 行の `ScalarProbe`、65 行の `StaticScalarProbe`、84 行の `FunctionScalarProbe`）。
  - `BatchExperienceBasedVectorProbe`（112 行）、`BatchExperienceStateProbe`（140 行）、`BatchExperienceRewardProbe`（163 行）、`BatchUpdateResultTensorToVectorProbe`（209 行）。
  - extractor のうち 12 個。名前に `Idx` の無い 5 つ（probe.hpp 344〜348 行。probe.cpp 809〜832 行で `Idx` の付く版を呼ぶだけ）と、`DiffIndexExtractor`・`PairDiffExtractor`・`QdeltaQmaxCombined`・`QdeltaQmaxCombinedAuto`・`QdeltaQdiffCombinedAuto`・`BoundaryMaskFromQdiffAuto`・`BoundaryMaskedQdeltaAuto`（356〜381 行。probe.cpp の中でも互いに呼ばない）。
  - コメントアウトされた旧クラス（48 行の `MetricsScalarProbe`、225 行の `BatchActionInfoToVectorProbe`）。
  - `VectorProbe::GetFlattenSize`（テストの代役 [observers_test.cpp](../../src/core/base/src/observers_test.cpp) 428 行が override しているだけ）と、`StateSweepProcessor` の代入だけのメンバ（課題の事象の 4 つ）。
- 使われている probe は `BatchExperienceVectorProbe`（181 行）と `AgentTensorVectorProbe`（247 行）の 2 つで、構築は [image.cpp](../../src/core/base/src/image.cpp) の 107・154 行と、テスト（[probe_test.cpp](../../src/core/base/src/probe_test.cpp) 154・196 行の TEST_CASE、observers_test.cpp 1509〜1510 行）である。2 つは構築と `GetVector` が同じ並びで、違いは取得元、取れないときの WARN の有無（probe.cpp 251 行は WARN を 1 回出し、489 行はコメントアウト）、min・max の設定の仕方、index が負のときの扱い、自動のスケールの有無の 5 点である。
- 使われている 5 つの集計（probe.hpp 350〜354 行の `MaxIdxExtractor` ほか）は同じ骨格の写しで、名前から集計を選ぶ if の連鎖が image.cpp 217〜255 行と [HeatMapPanel.cpp](../../src/apps/runner/src/HeatMapPanel.cpp) 431〜470 行に同じ形で 2 つある。知らない名前は mean になる。5 つを名指しで実行するテストは無い（probe_test.cpp 126 行が `MeanIdxExtractor` を代役の中で使うだけ）。

### 3.9 観測のキーの解き方（79bf13）

- 「base か base.subkey」の解き方が 4 か所にある。[rl.cpp](../../src/core/base/src/rl.cpp) 127〜151 行の `GetObservationTensor`、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) 796〜809 行の `ParseObservationSubKey`（858〜876 行の `GatherObservationRows` が subkey を使う）、[probe.cpp](../../src/core/base/src/probe.cpp) 13〜27 行の `GetObservationSpecKeyForBase`、[image.cpp](../../src/core/base/src/image.cpp) 98〜101 行と 138〜141 行。
- subkey が空（`base.`）のとき、rl.cpp は `BatchExperience::GetTensor: empty observation subkey. key=...` で、Replay は `ReplayBuffer observation key requires a subkey after '...'.` で止まる。probe.cpp は空の文字列を返し、image.cpp は state の spec を付ける。接尾の無い base のとき、rl.cpp と Replay は観測の全体（`ToUnifiedObservation` の形）を、probe.cpp は `vector` の spec を使う。subkey を付けた経路で、Replay は float32 へ変換し（869 行）、rl.cpp は元の dtype のまま返す。
- 名指しのテストは、probe_test.cpp 132・196 行の TEST_CASE と、[replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) 2313 行の TEST_CASE。subkey が空の場合のテストは無い。
- 4 か所はどれも同じライブラリ（`src/core/base`）にある。内部のヘッダは `metrics_impl.hpp`・`replay_buffer_impl.hpp` などがあり、rl の機能群の内部のヘッダは無い。

### 3.10 テストの文字列（b1205d）

- 環境変数の名前 `RFD0094_UI_DARK` を、[EvalTracePanel_test.cpp](../../src/apps/runner/src/EvalTracePanel_test.cpp) 1021・1612 行と [LogPanel_test.cpp](../../src/apps/runner/src/LogPanel_test.cpp) 193 行で文字列で書く（LogPanel_test.cpp 191 行のコメントにも名前がある）。
- 検証資材のパス `src/core/base/testdata/rfd0099/frames_210x160.u8` を、[AtariEnv_test.cpp](../../src/env/atari/src/AtariEnv_test.cpp) 2080・2123 行で文字列で書く。
- Runner のテストに、ファイルをまたいで共有するテスト用のヘッダは無い（`src/apps/runner/src` に `_test` を含む `.hpp` は 0 件）。

## 4. 未決表

すべて暫定の既定である。課題の対応方針をそのまま既定にした行は、理由にその旨を書く。課題の方針が 2 案を並べるときは、挙動を保ち変更の小さい案を既定にした。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 実装の順と段階 | 段階に分けない。本 RFD の中では、645ecc（U7）を be150a（U8）と 78c643（U6）より先に行う。コードに手を入れる前に、A13 の比較に使う変更前の実行体（HEAD の Debug と Release の Runner と DLL）を保存する。RFD0211・RFD0212 とはどちらが先でもよい | be150a は語と種類の表を、78c643 は同じコンストラクタを 645ecc と共有する。比較の基準は手を入れる前に保存したものに限る（P1・P3）。段階の分け目は求められていない |
| U2 | 設定の記録のファイル名（3ebab4） | MetricsLogger に、tag から設定の記録のファイル名（`config` ディレクトリの中の名前）を返す公開の口 `ConfigDumpFileName` を、インスタンスに依らない形で置く（§5.1）。MetricsLogger の 2 つの設定の記録（P6）と `RunManager::LogEnvConfig` がそれを使い、trainer.cpp の `SanitizeEnvConfigFilename` を消す。衝突の文言と時機は今のまま | 課題の方針の 2 案のうち、置換の関数そのものを公開せず、書き出す側が自分の書くファイル名を答える案を採った。書き出し先を決めるのは MetricsLogger なので、置換の規則と拡張子を変えても衝突の検査が追随する。インスタンスに依らない形にするのは、ファイル名が Run の置き場に依らず tag だけで決まるため（P6） |
| U3 | RunManager のコンストラクタ（4a6b6f） | 次の 5 つの関数に分け、コンストラクタはそれを呼ぶだけにする。(a) 評価 tag 1 件の設定（run_mode・actor・eval_batch_size・eval_episodes・予定）を読んで検証する。(b) 名前を予約する。(c) Train 側（seed・Env・Agent・TrainRunner）を作る。(d) 評価 tag ごとに EvalRunner を作る。(e) メトリクスを配線する。名前の検査は 1 つの関数にし、予約の段（構築前）と登録の段（構築中）の両方が呼ぶ。コンストラクタと `CreateEvalRunner` は EvalRunner の生成手順を共有する。入口ごとの seed の群の名前、lane の数、評価 session の有無は保つ。`MetricsWiring` は trainer.cpp の中の関数にし、`metrics_wiring_` と `dormant_eval_tags_` はメンバから外す。設定キー、ログの文言と順、メトリクスへ書く順、seed の群の名前は変えない | 課題の対応方針どおり。各関数を呼ぶ順は今の処理の順と同じにする（評価 tag ごとの設定の記録と INFO は、今と同じく tag のループの中で出す）。seed は引く順に依らない（P4）ので、関数に分けても値は変わらない |
| U4 | EvalRunner の 1 step（7cc67b） | `DoStepInternal` を、(a) 1 step 進める（行動選択・Env の Step・カウンタの更新）、(b) 遷移を通知する（TrainEvent の通知と状態の更新）の 2 つの private の関数に分け、真偽の引数を消す。`DoStep` は (a) → エピソード終了の集計と通知 → (b) の順に、`RunSession` は (a) → `last_step_had_episode_end_` を偽にする → (b) の順に呼ぶ。`DoStep(options)` は、(a) のあとの `step_counts_` を、進めたあとの自分のカウンタとして明示して渡す。コンストラクタは片方へ委ねる。`RunSession` の中の Env の読み先を `session_env_` に揃える。公開の `DoStep` の 3 つの形と、EpisodeEndEvent に載る counts の値は今のまま | 課題の対応方針どおり。強制行動の扱いは P11 で直っているので、残る事象（真偽の引数、別名の counts、写しのコンストラクタ、2 つの Env の読み分け）だけを扱う。通知の順（エピソード終了 → TrainEvent）を保つため、(a) と (b) の間に集計を挟む形にした（§3.3）。2 つの Env は同じものなので、読み先を揃えても値は変わらない |
| U5 | episode group と lane の対応（fe23e0） | `BatchEnvSpec` に、group の数、group の終端を読む lane、group の env_index、lane の属する group の 4 つを返す関数を置く（§5.1）。§3.4 の 14 行と env.cpp 274 行の分岐をその呼び出しにする。`Add` と `ThreadPoolDiscreteEnv::Step` は `GetEpisodeEndMask` を使い、`HasAllFreshGroups` は `ReadBoolMask` を使う。エラーの文言は変えない | 課題の対応方針どおり。課題の「Bool でない印のときに同じ結果になるかを先に確かめる」は、P5 のとおり `Add` に届く印が Bool に決まっているので、同じ値になる。`HasAllFreshGroups` が読む継続状態も P5 の確かめを通っているので、`ReadBoolMask` の検査で止まる場面は無い。env_index の関数は、課題の「env_index を返すものを含む」の分 |
| U6 | ObserverFactory のコンストラクタと graph（78c643） | 設定の種類（scalar・trace・graph）ごとの読み取りを関数に分ける。graph も `ParseMetricTokens` で語を分け、§5.2 の表の扱いを保つ（受け付ける語、無視する語、既定の間隔、エラーの文言と時機を変えない）。先に §5.2 の各行を通す特性テストを足す | 課題の対応方針どおり。字句の分け方を共通にしても、`ParseMetricTokens` は止めない（P8）ので、受け付けるかは graph の関数が今と同じに決められる。文法を揃えることは 29c3b2 に残す（P7、§1.3） |
| U7 | 宣言の語と種類の対応、解決済みの定義（645ecc） | 語・種類・種類の値の組を 1 つの表にして metrics_impl.hpp に置き、`ParseMetricTokens` と、種類の値から語へ戻す関数（observers.cpp の 3 関数と switch の代わり）がそれを引く。表の各語に、出力に使う正式の語かを持たせ、JSON とエラーの文言には今と同じ語を出す。解決済みの定義は step の軸・event・target を種類の値で 1 回だけ持ち、文字列は JSON 化のときだけ作る（runner の名前も JSON 化のときに導く）。購読の情報（`ScalarMetricSubscription`）は定義から作る関数にし、定義の中の写しを消す。Scalar と Trace は共通の欄と、その欄の JSON 出力規則を共有する。受け付ける語、WARN の文言と回数、出力する JSON の形、設定キー、メトリクスの名前は変えない。§3.6 の 2 つの食い違いと、trace の集約の接頭辞の判定は揃えない（起票の候補） | 課題の対応方針どおり。食い違いを揃えると受け付ける語が増え、方針が「別に決める」とする（§1.3）。`$agent_step` は今と同じく Evaluation Trace の列の解析だけが受ける |
| U8 | Evaluation Trace の列（be150a） | `StepTraceColumnSpec` に target を EventField で、display を 4 つの値を持つ種類（§5.1 の `StepTraceDisplay`）で持たせ、Parse で 1 回だけ決める。エラーの文言に出す語は、U7 の表から引く。「離散 action の列か」（target が `$action_info` で key が `action`）は spec の関数 1 つにし、metrics.cpp と gui.cpp が使う。EvalTracePanel.cpp 668 行の、`action.[` で始まる列も含める判定は、別の判定として今のまま残す。設定の語（`display:pct` など）とエラーの文言は変えない | 課題の対応方針どおり。668 行は判定の中身が違う（§3.7）ので、1 つの関数に入れると挙動が変わる |
| U9 | probe（0ef722） | §3.8 の使われないクラス・関数・メンバとコメントアウトされた旧クラスを消し、observers_test.cpp の `GetFlattenSize` の override も消す。2 つの probe は 1 つのクラス（§5.1 の `TensorVectorProbe`）にし、取得元（experience か agent か）を構築で受ける。WARN の有無、index が負のときの扱い、min・max の設定の仕方は、今の違いを取得元ごとに保つ。experience の取得元の WARN は、文言の中のクラス名だけを新しい名前にし（`TensorVectorProbe::GetVector() failed to get value. name=...`）、出る回数（名前ごとに 1 回）は変えない。動かない自動のスケール（`auto_scale_mode` と変わらない min・max の控え）は消す。集計は「名前 → 集計の種類と 1 次元のときの扱い」の表と、名前から集計を選ぶ関数 1 つ（§5.1 の `SelectIdxExtractor`）にし、image.cpp と HeatMapPanel.cpp はそれを呼ぶ。知らない名前を mean にする挙動は残す。先に 5 つの集計と知らない名前の特性テストを足す | 課題の対応方針どおり。自動のスケールは、DISABLE 以外を渡す箇所が無い（§3.8）ので、消しても挙動は変わらない。WARN のクラス名は、消すクラスの名前を残すと、文言が指す先がコードに無くなる。旧い名前を残さない決まり（P9）に合わせ、変わることを本文に書いた（P2） |
| U10 | 観測のキーの解き方（79bf13） | 「base か base.subkey」を解く関数 1 つ（§5.1 の `SplitObservationKey`）を、rl の機能群の内部のヘッダ `rl_impl.hpp`（新設。定義は rl.cpp）に置き、§3.9 の 4 か所がそれを呼ぶ。関数は、そのキーが base に当たらないか、当たるなら「subkey なし・subkey あり・subkey が空」のどれかを返す。subkey が空のときの文言と扱い、接尾の無い base の扱い、dtype の違いは、各所に残して変えない。公開の定数（`STATE_OBS` など）は変えない | 課題の対応方針どおり。置き場は、4 か所がどれも同じライブラリにあり、公開の口を増やさずに済む内部のヘッダにした。rl の機能群（`anet/rl.hpp`・`rl.cpp`）の内部のヘッダで、新しい機能群ではない（`metrics_impl.hpp` と同じ形。§3.9） |
| U11 | テストの文字列（b1205d） | ファイルごとに名前の付いた定数を置き、使う箇所はそれを参照する。EvalTracePanel_test.cpp と LogPanel_test.cpp は、環境変数の名前の定数をそれぞれに持つ。AtariEnv_test.cpp は、検証資材のパスの定数を 1 つ持つ | 課題の方針は「未定」で、RFD0195 の実装記録の案（ファイルごとの定数。共有はテストの共通のヘッダの有無で決める）を既定にした。Runner のテストに共通のヘッダは無い（§3.10）ので、共有しない |
| U12 | 文書の追随 | 設計 100 の `MetricsWiring` の図と説明（[jp](../design/100_runtime_and_configuration.jp.md) 150・167〜169・182 行、[en](../design/100_runtime_and_configuration.en.md) の同じ行）と、設計 140 の `RunManager::MetricsWiring` の 1 文（[jp](../design/140_observability.jp.md) 374 行、[en](../design/140_observability.en.md) 375 行）を、RunManager の構築の中の配線の関数として書き直す。設計 120 の `BatchEnvSpec` の段落（[jp](../design/120_environments.jp.md) 35 行、[en](../design/120_environments.en.md) 36 行）に、group の数と group・lane の対応を返す関数を持つことを足す。英訳は、和文を直したあとに `anet-translate-docs` でファイルを指定して追随させる | 変える形を書いている現用の文書（§6.4 の検索）。英訳を手で部分的に直すと、英訳が持つ元の和文の blob と中身がずれる（[RFD0205](0205_design_doc_and_glossary_alignment_10rfd.md) の U11 と同じ） |
| U13 | 振る舞いが変わらないことの確かめ方 | A13 の比較を、本 RFD の全部の変更を入れた最後に 1 回行う。組は、RFD0103 の検証資材の 6 構成（評価停止）に、評価の経路を通す 1 構成を足した 7 構成。足す 1 構成は、GridMaze の評価停止の構成に、評価 tag `eval` の予定を前景（`use_background = false`）で有効にし、`eval_episodes = 3`・`eval_batch_size = 2` にしたもの | 6 構成は評価を止める（P3）ので、評価の経路（U3・U4・U5 の評価 session の側）を通らない。課題ごとに Run を分けると同じ比較を何度も回すことになる |
| U14 | 速さの確かめ方（fe23e0） | A14 のとおり、Release で変更前と変更後を交互に 3 巡以上流し、群ごとの中央値で比べる | 毎 step の経路（`Add`、`ThreadPoolDiscreteEnv::Step`）を触る。見積もりは §6.1 の下 |

## 5. 仕様

### 5.1 公開の口の草案

公開ヘッダの口は、次の 5 つのヘッダで足すか変える。内部のヘッダ `rl_impl.hpp` の宣言も添える。

```cpp
// anet/rl.hpp
namespace anet::rl {
    struct BatchEnvSpec {
        int num_envs;
        int num_threads;
        EpisodeScope episode_scope = EpisodeScope::PER_LANE;

        /// episode group の数。PER_LANE は num_envs、SHARED は 1。
        int64_t GroupCount() const;
        /// group の終端の印を読む lane。PER_LANE は group、SHARED は 0（全 lane で同じ値）。
        int64_t LaneOfGroup(int64_t group) const;
        /// 通知と scalar の読み出しに使う env_index。PER_LANE は group、SHARED は -1（全体）。
        int64_t EnvIndexOfGroup(int64_t group) const;
        /// lane が属する group。PER_LANE は lane、SHARED は 0。
        int64_t GroupOfLane(int64_t lane) const;

        anet::json ToJson() const;
        std::string ToString() const;
    };
}

// anet/metrics_logger.hpp
namespace anet {
    class MetricsLogger {
    public:
        /// tag の設定の記録を書くファイル名（Run の config ディレクトリの中の名前）。
        static std::string ConfigDumpFileName(const std::string& tag);
        // ...（ほかは今のまま）
    };
}

// anet/metrics.hpp
namespace anet::rl {
    /// Evaluation Trace の列の値の見せ方。設定の語は value・name・value_name・pct。
    enum class StepTraceDisplay { VALUE, NAME, VALUE_NAME, PCT };

    struct StepTraceColumnSpec {
        int number = 0;
        EventField target = EventField::ENV_STEP;
        std::string key;
        std::string label;
        StepTraceDisplay display = StepTraceDisplay::VALUE;
        /// target が $action_info で key が action の列か。
        bool IsDiscreteActionColumn() const;
        static std::vector<StepTraceColumnSpec> Parse(const ConfigData& config, const EnvSpec& spec);
    };
}

// anet/observers.hpp（ObserverFactory の中）
struct MetricDefBase {            // Scalar と Trace の共通の欄
    std::string tag;
    StepAxis step_axis = StepAxis::EXP;
    EventType event = EventType::TRAIN;
    std::optional<EventField> target;
    RunnerScope scope = RunnerScope::TRAIN;
    std::string eval_name;
    std::optional<int> eval_episodes;
    std::optional<int64_t> num_envs;
};
struct ScalarMetricDef : MetricDefBase {
    std::string source_key;
    bool has_ema = false;
    float ema_alpha = 0.0f;
    int interval = 1;
    std::optional<float> clip;
    ScalarMetricSubscription ToSubscription() const;
};
struct TraceMetricDef : MetricDefBase {
    std::vector<std::string> keys;
};

// anet/probe.hpp
namespace anet::rl {
    /// experience か agent から、キーと index を指定して数値列を取り出す probe。
    class TensorVectorProbe : public VectorProbe {
    public:
        enum class Source { EXPERIENCE, AGENT };
        TensorVectorProbe(Source source, const std::string& key, int index,
            const StateSpec* state_spec = nullptr, const ActionSpec* action_spec = nullptr
            /* min・max の指定は今の AgentTensorVectorProbe の引数を引き継ぐ */);
        // ...
    };
    namespace extractor {
        using IdxExtractor = std::function<ExtractResult(
            const torch::Tensor&, const std::unordered_set<std::string>&, int)>;
        /// 名前（max・min・mean・std・argmax）から集計を選ぶ。知らない名前は mean。
        IdxExtractor SelectIdxExtractor(const std::string& name);
    }
}

// src/core/base/src/rl_impl.hpp（内部のヘッダ。新設）
namespace anet::rl::detail {
    struct ObservationKeyParts {
        enum class Kind { WHOLE, SUBKEY, EMPTY_SUBKEY };   // subkey なし・subkey あり・subkey が空
        Kind kind;
        std::string subkey;
    };
    /// key が base_key か base_key.<subkey> なら分けて返す。どちらでもなければ値なし。
    std::optional<ObservationKeyParts> SplitObservationKey(const std::string& key, std::string_view base_key);
}
```

- 草案の関係: `BatchEnvSpec` の 4 つの関数は、[CONTEXT.md](../../CONTEXT.md) の「episode group」と「lane」の対応を答える（§3.4 の 4 種の式）。`ConfigDumpFileName` は、MetricsLogger が書く設定の記録のファイル名を、書く側が答える口である。`StepTraceDisplay` は `StepTraceColumnSpec` の display の欄の種類である。`MetricDefBase` は 2 つの解決済みの定義の共通部分で、`ToSubscription` は scalar の定義から購読の情報を作る。`TensorVectorProbe` は `BatchExperienceVectorProbe` と `AgentTensorVectorProbe` を置き換える。`SelectIdxExtractor` は 2 か所の if の連鎖を置き換える。`SplitObservationKey` は内部の口で、公開しない。
- `BatchEnvSpec` の 4 つの関数は、範囲の外の group・lane を確かめない。呼ぶ側が範囲を守るのは、今の式（§3.4）と同じである。
- 公開ヘッダから消える名前は、§6.4 の表のとおり。旧い名前の別名は残さない（P9）。

### 5.2 graph の宣言の語の扱い（78c643 で保つもの）

graph の宣言（`metrics.graph.[tag]` の値）を空白で区切った語のそれぞれに、上から順に当て、最初に当たった行で扱う。字句を `ParseMetricTokens` で分けたあとも、この表の扱いを変えない（U6）。

| 順 | 語の条件 | 扱い |
|---|---|---|
| 1 | 最初の `:` より前（前後の空白を除く）が `interval` か `step_interval` | 後ろを RFD0206 の数の属性の読み取りで読み、step の間隔にする（読めなければ今の文言で止める） |
| 2 | 最初の `:` より前が `episode_interval` か `eps_interval` | 同じく読み、episode の間隔にする |
| 3 | 語が `$action` か `$action_info` | target を action の情報にする |
| 4 | `:` で区切り、空の部分を除いた部分が 2 つで、1 つ目が `key` | 2 つ目を key にする |
| 5 | 同じく 2 つで、1 つ目が `target` | 2 つ目が `action` か `action_info` なら target を action の情報にする。ほかは `Unknown target value for graph.` の文言で止める |
| 6 | 同じく 2 つで、1 つ目がほかの語 | `Unknown attribute key for graph.` の文言で止める |
| 7 | 上のどれでもなく、`@` か `$` で始まる | 何もしない（無視する） |
| 8 | 上のどれでもない | 語を key にする（あとの語が勝つ） |

全部の語を当てたあと、key が無ければ `ObserverFactory: graph key not found.` の文言で止める。step と episode の間隔がどちらも 0 以下なら、step の間隔を 1000 にする。この 2 つも今のまま保つ（既定の間隔の扱いは 29c3b2 に残る）。例として、`$actor`・`@train`・`$train_step` は 7 行目、`step:exp`・`event:train` は 6 行目、`key:` は（空の部分を除くと 1 つなので）8 行目に当たる。

## 6. 実装契約

### 6.1 変えるもの

| 課題 | ファイル | 変えること | 未決表 |
|---|---|---|---|
| 3ebab4 | metrics_logger.hpp・metrics_logger.cpp、trainer.cpp | 設定の記録のファイル名の口、写しの消去 | U2 |
| 4a6b6f | trainer.hpp・trainer.cpp | コンストラクタの分割、名前の検査と EvalRunner を作る手順の 1 本化、配線の関数化 | U3 |
| 7cc67b | trainer.hpp・trainer.cpp | 1 step の 2 つの private の関数、コンストラクタの委譲、RunSession の Env の読み先 | U4 |
| fe23e0 | rl.hpp・rl.cpp、env.cpp・trainer.cpp・observers.cpp | group と lane の対応の関数、終端の印の読み方 | U5 |
| 78c643 | observers.cpp | 設定の種類ごとの関数、graph の字句の分け方 | U6 |
| 645ecc | metrics_impl.hpp・metrics.cpp、observers.hpp・observers.cpp、trainer.cpp（購読の情報の読み方） | 語の表、解決済みの定義の形 | U7 |
| be150a | metrics.hpp・metrics.cpp、gui.cpp、EvalTracePanel.cpp・EvalPanel.cpp | 列の target と display の種類、離散 action の列の判定 | U8 |
| 0ef722 | probe.hpp・probe.cpp、image.cpp、HeatMapPanel.cpp、observers_test.cpp | 使われないコードの消去、probe と集計の 1 本化 | U9 |
| 79bf13 | rl_impl.hpp（新設）・rl.cpp、replay_buffer_impl.cpp、probe.cpp、image.cpp | 観測のキーの解き方の 1 本化 | U10 |
| b1205d | EvalTracePanel_test.cpp・LogPanel_test.cpp・AtariEnv_test.cpp | 文字列の定数化 | U11 |
| （文書） | 設計 100・120・140 の jp・en | U12 の行 | U12 |

足すテストは、どれもタグ `[rfd0210]` を付ける（A2〜A11 で引く）。置き場は実装計画で決める。特性テスト（U6・U9 と A4・A7 の前の値）は、コードに手を入れる前に足して、今のコードで通ることを確かめる。

ホットパスの見積もり（fe23e0）: `Add` は train の 1 step に 1 回、`ThreadPoolDiscreteEnv::Step` も 1 step に 1 回呼ばれる。変えるのは、終端の印の OR と CPU への移し替えを、結果ごとに 1 回作って持つ `GetEpisodeEndMask` へ寄せることで、回数は減るか同じになる（同じ結果を 2 か所で読むときに 2 回から 1 回へ）。増えるのは、`GetEpisodeEndMask` の 1 回だけの初期化の判定（1 step に 1〜2 回）と、`BatchEnvSpec` の関数の呼び出し（1 step に group の数だけ）で、どちらも整数の比べ 1 つほどである。1 step の実時間（ミリ秒の単位）に比べて無視できる見込みで、A14 で確かめる。

### 6.2 変えないもの（本当の制約か）

| 変えないもの | 理由 | 本当の制約か |
|---|---|---|
| 正しい設定の Run の metrics・定義の記録・WARN・fail-fast の文言と時機（U9 の WARN のクラス名を除く） | P1・P2。G2 | 制約（この RFD のゴール） |
| 設定キー、メトリクスの宣言と Evaluation Trace の列が受け付ける語、出力する JSON の形 | U6・U7・U8 | 制約（G2） |
| seed の群の名前と、seed・乱数を引く順 | U3。P4 | 制約（G2） |
| 公開の `EvalRunner::DoStep` の 3 つの形と、EpisodeEndEvent の counts の値 | U4。課題の対応方針 | 制約（G2） |
| graph の宣言の文法（§5.2） | 29c3b2 に判断が残る（§1.3） | 制約ではない。29c3b2 |
| 宣言の語の 2 つの食い違い、trace の集約の接頭辞の判定 | U7。§1.3 | 制約ではない。起票の候補 |
| 観測のキーの subkey が空のときの文言と扱い、dtype の違い | U10。§1.3 | 制約ではない |
| 2 つの probe の WARN・負の index・min・max の違い | U9。§1.3 | 制約ではない |
| EvalTracePanel.cpp 668 行の、`action.[` で始まる列を含む判定 | U8 | 制約ではない |
| `AgentFactory::CreateAgent` の Notifier の引数 | §1.3（8cf911 を外した） | 制約ではない。8cf911 |

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務（1 行） | 置き場（機能グループ） |
|---|---|---|---|
| `MetricsLogger` | 変更 | 設定の記録のファイル名を答える | metrics_logger（`anet/metrics_logger.hpp`・`metrics_logger.cpp`） |
| `RunManager` | 変更 | 構築を役割ごとの関数に分け、EvalRunner を作る手順を 1 つにする | trainer（`anet/trainer.hpp`・`trainer.cpp`） |
| `RunManager::MetricsWiring` | 削除 | trainer.cpp の中の配線の関数に置き換える | trainer（`trainer.cpp`） |
| `EvalRunner` | 変更 | 1 step を進める関数と通知する関数に分ける | trainer（`anet/trainer.hpp`・`trainer.cpp`） |
| `BatchEnvSpec` | 変更 | episode group と lane の対応を答える | rl（`anet/rl.hpp`・`rl.cpp`） |
| `EpisodeStatsAccumulator` | 変更 | 結果の終端の印を `GetEpisodeEndMask` で読む | env（`env.cpp`） |
| `EvalSessionEnv` | 変更 | 継続状態の印を `ReadBoolMask` で読む | env（`env.cpp`） |
| `ThreadPoolDiscreteEnv` | 変更 | 終端の数を `GetEpisodeEndMask` で数える | env（`env.cpp`） |
| `ObserverFactory` | 変更 | 設定の種類ごとの関数で宣言を読む | observers（`anet/observers.hpp`・`observers.cpp`） |
| `ObserverFactory::MetricDefBase` | 新規 | 2 つの解決済みの定義の共通の欄 | observers（`anet/observers.hpp`） |
| `ObserverFactory::ScalarMetricDef`・`ObserverFactory::TraceMetricDef` | 変更 | step の軸・event・target を種類の値で 1 回だけ持つ | observers（`anet/observers.hpp`） |
| `MetricsLogTraceObserver` | 変更 | エラーの文言の語を U7 の表から引く | observers（`observers.cpp`） |
| `StepTraceColumnSpec` | 変更 | target と display を種類の値で持ち、離散 action の列かを答える | metrics（`anet/metrics.hpp`・`metrics.cpp`） |
| `StepTraceDisplay` | 新規 | 列の値の見せ方の種類 | metrics（`anet/metrics.hpp`） |
| `StepTraceBuilder` | 変更 | 列の target を種類の値で読む | metrics（`metrics.cpp`） |
| `TensorVectorProbe` | 新規 | experience か agent から数値列を取り出す | probe（`anet/probe.hpp`・`probe.cpp`） |
| `BatchExperienceVectorProbe`・`AgentTensorVectorProbe` | 削除 | `TensorVectorProbe` に置き換える | probe |
| `ScalarProbe`・`StaticScalarProbe`・`FunctionScalarProbe`・`BatchExperienceBasedVectorProbe`・`BatchExperienceStateProbe`・`BatchExperienceRewardProbe`・`BatchUpdateResultTensorToVectorProbe` | 削除 | 使われない | probe |
| `StateSweepProcessor` | 変更 | 代入だけのメンバを消す | probe（`anet/probe.hpp`・`probe.cpp`） |
| `detail::ObservationKeyParts` | 新規 | 観測のキーを分けた結果 | rl（内部のヘッダ `rl_impl.hpp`・`rl.cpp`） |

新しい機能グループは立てない。`rl_impl.hpp` は rl の機能群の内部のヘッダである（U10）。

### 6.4 移行対象

検索は、範囲をリポジトリ全体（`git grep -i`）にした。件数は 2026-11-30 の作業ツリーによる。

| 検索語 | 当たった所 | 移すもの |
|---|---|---|
| `SanitizeEnvConfigFilename` | trainer.cpp の定義と呼び出し 2 行、課題記録 | コードは U2 で消す。課題記録は過去の記録なので直さない |
| `MetricsWiring`・`metrics_wiring_`・`dormant_eval_tags_` | trainer.hpp・trainer.cpp、設計 100 の jp・en（150・167〜169・182 行）、設計 140 の jp 374 行・en 375 行、過去の RFD と課題記録、RFD0184（未実装。§6.5） | コードは U3。設計 100・140 は U12。過去の RFD・課題記録は直さない |
| `DoStepInternal` | trainer.hpp・trainer.cpp、過去の RFD（RFD0160・RFD0176 などの本文）と課題記録 | コードは U4。RFD の本文は、その RFD を実装するときに読み直す（§6.5） |
| `episode_scope ==`・`episode_scope !=`（範囲 `src`） | §3.4 の 19 行と、テスト | コードの 14 行と env.cpp 274 行の分岐を U5 で関数の呼び出しにする。テストの比べは、テストが scope を作る側なので直さない |
| `BatchEnvSpec`（設計文書） | 設計 100・110・120 の jp・en | 120 の段落だけ U12 で足す。100・110 は受け渡しの記述で、形の説明ではないので直さない |
| `ParseMetricTokens`・`StepAxisToken`・`EventToken`・`FieldToken` | metrics.cpp・metrics_impl.hpp・observers.cpp、318 のトピック別まとめ、過去の RFD | コードは U7。トピック別まとめは実装のあとの取り込みで直す |
| `ScalarMetricDef`・`TraceMetricDef`・`.subscription` | observers.hpp・observers.cpp・trainer.cpp、テスト 4 ファイル（§3.6） | コードとテストを U7 の形へ直す。テストの期待値（JSON の形と値）は変えない |
| `StepTraceColumnSpec`・`.display ==`・`.target ==`（範囲 `src`） | metrics.hpp・metrics.cpp・gui.cpp・EvalTracePanel.cpp・EvalPanel.cpp とテスト、設計 140 の jp・en 374〜375 行（機能群の名前だけ） | コードとテストは U8。設計 140 は名前だけなので直さない |
| §6.3 で削除する probe の名前と `MaxIdxExtractor` などの集計の名前、`GetFlattenSize`、`auto_scale_mode` | probe.hpp・probe.cpp・image.cpp（コメントを含む）・image.hpp（113〜116・141 行のコメント）・HeatMapPanel.cpp・probe_test.cpp・observers_test.cpp、RFD0056（未実装。§6.5）、課題記録。`auto_scale_mode` は検証資材（`src/core/base/testdata` の rfd0072・rfd0092 の設定の写し、rfd0117・rfd0170 の道具と README）にも当たる。これは廃止済みの設定キー `heatmap.probe.*.auto_scale_mode` の過去の写しと、それを除く道具で、今のコードは読まない（image.hpp 141 行がコメント） | コードとテストは U9（image.hpp・image.cpp のコメントの行も消すか直す）。RFD0056・課題記録・検証資材は直さない |
| `GetObservationSpecKeyForBase`・`ParseObservationSubKey`・`GetObservationTensor` | rl.cpp・replay_buffer_impl.cpp・probe.cpp、RFD0142（未実装。§6.5）、課題記録 | コードは U10 |
| `RFD0094_UI_DARK`・`rfd0099/frames_210x160.u8` | §3.10 のテスト 3 ファイル | U11。テストの外の参照（検証資材の README など）は変えない |

設定キー・メトリクスの名前・ログの文言（U9 の WARN のクラス名を除く）は変えないので、設定とサンプルの移行は無い。U9 の WARN の文言を引く現用のものは、probe_test.cpp 193 行だけである（範囲をリポジトリ全体にして `GetVector() failed` で引いた結果。ほかの当たりは probe.cpp の文言そのものと、過去の記録の [RFD0117](0117_warn_policy_and_unread_config_10rfd.md) の WARN の表（459 行）と課題記録で、直さない）。公開ヘッダの変更（§5.1）は基盤の中の部品の形で、基盤の外で書ける拡張点（`AgentFactory`・`EnvFactory`・Observer の登録口）の口は変えない。

### 6.5 ほかの RFD との実装の順序

- まだ実装していない RFD のうち、同じ箇所を触るものを `docs/memo` の RFD の本文で引いた（検索語は §6.4 の名前と `RunManager`・`EvalRunner`・`ObserverFactory`・`LogEnvConfig`・`LogPanel_test`・`AtariEnv_test`。実装済みかは各 RFD を指す課題の状態で見た）。
- RFD0184（評価 session の step trace）は `StepTraceColumnSpec` と、RunManager のメトリクスの配線（`MetricsWiring`）を変える。本 RFD が先なら、RFD0184 は種類の値で持つ列と、配線の関数へ足す。RFD0184 が先なら、本 RFD は RFD0184 が足した列の扱いと配線を、U7・U8・U3 の形へ移す。
- RFD0056（TimeHistogram）は `AgentTensorVectorProbe::GetVector` に間引きを足す。本 RFD が先なら、RFD0056 は `TensorVectorProbe` の agent の取得元の経路へ足す。課題 0ef722 は「時期を合わせる」とするが、RFD0056 は未着手で予定が無いので、本 RFD を待たせない。
- RFD0142（直前の行動を観測へ）は、probe.cpp の「`vector` が先頭」の扱い（`GetObservationSpecKeyForBase`）に触れる。本 RFD は接尾の無い base の扱いを変えないので、どちらが先でもよい。後から入る側は、U10 の関数の呼び出しの形のまま扱いを変える。
- RFD0081・RFD0141・RFD0155・RFD0159・RFD0160・RFD0169・RFD0176・RFD0186・RFD0113・RFD0118 は、RunManager・EvalRunner・ObserverFactory・LogPanel_test・AtariEnv_test を名指すが、本 RFD が変える口（§5.1）と関数の分け方に契約を持たない。RFD0159・RFD0160・RFD0176 の本文の `DoStep(action)`・`DoStepInternal` は、RFD0161 で消えた形を書いており（P11）、実装するときに今のコードで読み直す。どちらが先でもよい。
- 段階を持つ RFD の途中で本 RFD が入っても、取り直す基準は無い（本 RFD は挙動を変えない）。

### 6.6 置き場を変えるときの扱い

追跡しているファイルやフォルダを移す・改名する・分ける・消すことはしない（`rl_impl.hpp` を足すだけ）。[RFD レビュー観点](../quality/rfd.md) の「契約の変更」の表の行には当たらない。

## 7. 受入

テストの実行体は Debug（`out/test/Debug/` と `apps/runner/bin/Debug/`）を使う。「既知の失敗」は、本 RFD のコードに手を入れる前に同じ実行体を回して記録した失敗を指す。

| 番号 | 確かめること | 確かめ方 |
|---|---|---|
| A1 | ビルド | AGENTS.md の「AI エージェントでのビルド注意事項」の形で `cmake --build --preset x64-Debug` と、`--target AnetRLRunner-gui-test`（P10）が終了値 0 |
| A2 | 設定の記録のファイル名（3ebab4） | 範囲 `src` で `SanitizeEnvConfigFilename` が 0 件。`ConfigDumpFileName(` が metrics_logger.hpp の宣言 1・metrics_logger.cpp の定義と 2 つの設定の記録の呼び出し・trainer.cpp 1 で当たる。足したテスト（`anet-core-base-test.exe "[rfd0210]"`）で、`ConfigDumpFileName("env.a/b:c")` が `env.a-b-c.txt` を返し、`Log(tag, ConfigData)` が Run の `config` ディレクトリのその名前のファイルへ書く。trainer_test.cpp の「RunManager rejects distinct Env names that map to one config filename」が期待値を変えずに通る |
| A3 | RunManager のコンストラクタ（4a6b6f） | trainer.hpp で `MetricsWiring`・`metrics_wiring_`・`dormant_eval_tags_` が 0 件。trainer.cpp で、文字列 `Duplicate Env name '` が 1 件、文字列 `definition-only` が 1 件。`RunManager::RunManager` の定義の行数（開き括弧から閉じ括弧まで）を実装記録に書き、変更前の 289 行の半分以下。`anet-core-base-test.exe "[trainer]"` と、`AnetRLRunner-gui-test.exe` の RunnerApp・RunnerFrame・EvalTracePanel のテストが、既知の失敗を除いて通る |
| A4 | EvalRunner の 1 step（7cc67b） | trainer.hpp と trainer.cpp で `DoStepInternal` と `notify_episode_end` が 0 件。足した特性テスト（`anet-core-base-test.exe "[rfd0210]"`。手を入れる前に足して通す）で、(1) `DoStep(options)` が配る EpisodeEndEvent の counts が、その step を進めたあとの EvalRunner の counts と等しい、(2) `DoStep(event_counts)` が配る counts が渡した counts と等しい、(3) 1 step の通知の順が EpisodeEndEvent、TrainEvent の順である、(4) `RunSession` が step の途中で EpisodeEndEvent を出さず、採用した group ごとに出して、最後に SessionEndEvent を 1 回出す。4 つとも変更の前後で通る |
| A5 | group と lane の対応（fe23e0） | 足したテスト（`anet-core-base-test.exe "[rfd0210]"`）で、PER_LANE と SHARED のそれぞれ、num_envs が 1 と 4 のとき、4 つの関数が §5.1 のコメントの値を返す。範囲 `src` の `_test.cpp` 以外で、文字列 `episode_scope ==` と `episode_scope !=` の当たりが、rl.cpp（4 つの関数の定義）のほかは、§3.4 の残る 4 行（env.cpp の SHARED の印の検証 2 行と lane の範囲の検査 1 行、observers.cpp の集約の要否の検査 1 行）だけ。env.cpp で `logical_or` が 0 件、`to(torch::kBool)` が 0 件。`anet-core-base-test.exe "[env]"` が既知の失敗を除いて通る |
| A6 | ObserverFactory と graph（78c643） | 足した特性テスト（`anet-core-base-test.exe "[rfd0210]"`。手を入れる前に足して通す）で、§5.2 の 8 行と、表の下の 2 つ（key が無い、間隔がどちらも 0 以下）のそれぞれを、表の例の語を含む宣言で通し、止まる行は文言の先頭の文（`Unknown target value for graph.`・`Unknown attribute key for graph.`・`ObserverFactory: graph key not found.`）を、止まらない行は作った GraphVizObserver の key・target・間隔を確かめる。変更の前後で通る。observers.cpp で `anet::Split(config_value` が 0 件。`ObserverFactory::ObserverFactory` の定義の行数を実装記録に書き、変更前の 351 行の 3 分の 1 以下 |
| A7 | 宣言の語と定義（645ecc） | 足した特性テスト（`anet-core-base-test.exe "[rfd0210]"`。手を入れる前に足して通す）で、`ParseMetricTokens` が今受け付ける語（metrics.cpp 44〜114 行の比べに出る語の全部と、属性形の `event:`・`step:`・`step_axis:`・`target:` の各値）のそれぞれについて、種類・値・種類の値が変更の前後で同じ。observers.hpp の `ScalarMetricDef`・`TraceMetricDef`・`MetricDefBase` に、型が `std::string` の `step_axis`・`event`・`target`・`runner` の欄と `subscription` の欄が無い。observers.cpp で `StepAxisToken`・`EventToken`・`FieldToken` が 0 件。A13 の 7 構成で、`json/metrics.scalar.defs.json` と `json/metrics.trace.defs.json`（ある構成だけ）が前後で同じ中身 |
| A8 | Evaluation Trace の列（be150a） | metrics.hpp の `StepTraceColumnSpec` の target と display の型が文字列でない。範囲を metrics.cpp・gui.cpp・EvalTracePanel.cpp にして、target・display を旧設定の文字列リテラルと等値・不等値で比べる箇所が 0 件。`anet-core-base-test.exe "[step_trace]"` と、`AnetRLRunner-gui-test.exe` の EvalTracePanel・EvalPanel のテストが、既知の失敗を除き、期待値（エラーの文言を含む）を変えずに通る |
| A9 | probe（0ef722） | 範囲を `src` の `.cpp`・`.hpp` にして（検証資材の写しは §6.4 のとおり除く）、§6.3 で削除する probe の名前 9 つ、名前に `Idx` の無い 5 つの集計の名前（`MaxExtractor(` の形で引く）、`DiffIndexExtractor`・`PairDiffExtractor`・`QdeltaQmaxCombined`・`QdeltaQdiffCombinedAuto`・`BoundaryMaskFromQdiffAuto`・`BoundaryMaskedQdeltaAuto`・`GetFlattenSize`・`MetricsScalarProbe`・`BatchActionInfoToVectorProbe`・`auto_scale_mode` がそれぞれ 0 件。足した特性テスト（`anet-core-base-test.exe "[rfd0210]"`。手を入れる前に足して通す）で、5 つの名前と知らない名前（mean になる）について、決まった入力の tensor に対する集計の結果が前後で同じ。image.cpp と HeatMapPanel.cpp で `SelectIdxExtractor(` が 1 件ずつ、`extractor_name == "` が 0 件。`anet-core-base-test.exe "[probe]"` が既知の失敗を除いて通る。期待値を直すのは、probe_test.cpp 186〜193 行の WARN の文言のクラス名（U9。`TensorVectorProbe::GetVector() failed` へ）と、消したクラスの名前で probe を作る箇所だけで、WARN が 1 回出ることの期待は変えない |
| A10 | 観測のキー（79bf13） | 範囲 `src` で `GetObservationSpecKeyForBase`・`ParseObservationSubKey` が 0 件、`SplitObservationKey(` が rl_impl.hpp の宣言 1 と、rl.cpp・replay_buffer_impl.cpp・probe.cpp・image.cpp の呼び出しで当たる。足したテスト（`anet-core-base-test.exe "[rfd0210]"`。手を入れる前に足して通す）で、`BatchExperience::GetTensor` は `experience.state.obs.`、Replay の `GetTensorVector` は `replaybuffer.storage.state.` を渡すと、それぞれ §3.9 の文言で止まる。probe の構築では `experience.state.obs.` の spec キーが従来どおり空になる。`anet-core-base-test.exe "[probe]"` と `"[replay_buffer]"` が既知の失敗を除いて通る |
| A11 | テストの文字列（b1205d） | EvalTracePanel_test.cpp と LogPanel_test.cpp で、文字列 `"RFD0094_UI_DARK"` がそれぞれ 1 件（定数の定義）。AtariEnv_test.cpp で `rfd0099/frames_210x160.u8` が 1 件（定数の定義）。`AnetRLRunner-gui-test.exe` の EvalTracePanel・LogPanel のテストと、`anet-env-atari-test.exe` の 2080・2123 行の TEST_CASE が既知の失敗を除いて通る |
| A12 | 文書（U12） | 設計 100・140 の jp・en で `MetricsWiring` が 0 件で、RunManager の構築の中の配線の関数として書かれている。設計 120 の jp・en の `BatchEnvSpec` の段落に、group の数と group・lane の対応を返す関数がある。設計 100・120・140 の英訳の 1 行目の `translated-from` の blob が、直したあとの和文の `git hash-object` と一致し、`progress:done` である |
| A13 | 正しい設定の Run の結果（G2・U13） | RFD0103 の検証資材（[run_validation.py](../../src/core/base/testdata/rfd0103/run_validation.py)）の 6 構成・短縮条件（P3）と正規化の方法に、U13 の評価の構成を足した 7 構成を使う。今回の着手時に今の設定を固定して解決し、同じ入力を U1 で保存した Debug の実行体と、変更後の Debug の実行体に渡す。各 Run の終了値が 0 で、各構成の比較点が 1 点以上あり、評価の構成では評価 tag `eval` の scalar が 3 点以上あることを確かめる（足りなければ評価の予定の間隔を詰める）。`90_perf/`・`91_resource/`・`92_resource/` を除く全 scalar の tag・step・値が、7 構成とも一致する。除くのは、走らせるたびに変わる実時間と資源の値だからである。値は検証資材が正規化した記録の表記で比べる（NaN は同じ表記どうしで一致とする）。あわせて、各 Run のログの WARN と ERROR の行（時刻の欄を除く。U9 の WARN が出たら、クラス名の部分を除いて比べる）の並びと、`run.eval.[` を含む INFO 行の並びが一致する。INFO の比較では時刻欄を除き、実時間で出る `session progress` 行（`elapsed` と `eta` を含む）を対象外とし、ほかの行では `elapsed` の値だけを正規化する。前景評価では開始・終了が各 1 件以上あり、対応する tag・step・順序と終了時の評価値が一致することも確かめる。評価の構成の作り方（設定の行の足し方）と比較の入出力は `.scratch/rfd0210/` に置き、作り方を実装記録に書く |
| A14 | 速さ（G3・U14） | U1 で保存した Release の実行体と変更後の Release の実行体を、LunarLander の評価停止の短い Run（ThreadPool の Env、`num_threads` は 2 以上、`90_perf/12_exp_step_per_sec` の点が 3 点以上出る長さ）で、捨て Run のあと交互に 3 巡以上流す。各 Run の `90_perf/12_exp_step_per_sec` の最後の点を群（変更前・変更後）ごとに中央値にとり、変更後の中央値が変更前の最小値以上。メイン機で正式の Run が走っているときは測らず、測れなかったことを実装記録に書いて残件にする |
| A15 | 既存のテスト | `anet-core-base-test`・`anet-algo-dqn-test`・`anet-algo-imagecls-test`・`anet-algo-muzero-test`・`anet-algo-ppo-test`・`anet-env-*-test`・`AnetRLRunner-gui-test` が、既知の失敗のほかに失敗を出さない。定義の型を名指すテスト 4 ファイル（§3.6）は、U7 の形へ直したうえで、期待値（JSON の形と値）を変えずに通る |

## 8. issue の対応表

| issue | 題（要点） | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261123-3ebab4](../management/issues/issue-20261123-3ebab4.md) | 設定のファイル名の衝突検査が MetricsLogger の置換規則を写す | 318_rl_core・317_metrics | [trainer.cpp](../../src/core/base/src/trainer.cpp) 20〜34・1244〜1262 行、[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) 592〜605・689〜709 行 | U2 | A2・A13・A15 |
| [issue-20261111-4a6b6f](../management/issues/issue-20261111-4a6b6f.md) | RunManager のコンストラクタが長い | 318_rl_core | [trainer.cpp](../../src/core/base/src/trainer.cpp) 835〜926・928〜1216・1224〜1287 行、[trainer.hpp](../../src/core/base/include/anet/trainer.hpp) 276・288・289 行 | U3・U12 | A3・A12・A13・A15 |
| [issue-20261111-7cc67b](../management/issues/issue-20261111-7cc67b.md) | EvalRunner の 1 step が多重定義と真偽の引数で経路を切り替える | 318_rl_core | [trainer.cpp](../../src/core/base/src/trainer.cpp) 213〜236・257〜340・342〜420 行、[trainer.hpp](../../src/core/base/include/anet/trainer.hpp) 137〜148 行 | U4 | A4・A13・A15 |
| [issue-20261111-fe23e0](../management/issues/issue-20261111-fe23e0.md) | BatchEnvSpec に group の数と対応の関数が無い | 318_rl_core・320_env_core | [rl.hpp](../../src/core/base/include/anet/rl.hpp) 310〜317 行、[env.cpp](../../src/core/base/src/env.cpp) 175〜397・958〜963 行、[rl.cpp](../../src/core/base/src/rl.cpp) 1252〜1259 行 | U5・U12・U14 | A5・A12・A13・A14・A15 |
| [issue-20261103-78c643](../management/issues/issue-20261103-78c643.md) | ObserverFactory のコンストラクタが長く、graph だけが共通の字句解析を使わない | 318_rl_core | [observers.cpp](../../src/core/base/src/observers.cpp) 1397〜1747 行 | U6 | A6・A13・A15 |
| [issue-20261111-645ecc](../management/issues/issue-20261111-645ecc.md) | 宣言の語と種類の対応が分かれ、定義が文字列と種類の値の 2 形で持つ | 317_metrics・318_rl_core | [metrics.cpp](../../src/core/base/src/metrics.cpp) 40〜117 行、[observers.cpp](../../src/core/base/src/observers.cpp) 1301〜1391・1543〜1567 行、[observers.hpp](../../src/core/base/include/anet/observers.hpp) 495〜524 行 | U7 | A7・A13・A15 |
| [issue-20261111-be150a](../management/issues/issue-20261111-be150a.md) | StepTraceColumnSpec の target と display を文字列で比べる | 317_metrics | [metrics.hpp](../../src/core/base/include/anet/metrics.hpp) 34〜41 行、[metrics.cpp](../../src/core/base/src/metrics.cpp) 137〜280 行、[gui.cpp](../../src/core/base/src/gui.cpp) 942〜949 行、[EvalTracePanel.cpp](../../src/apps/runner/src/EvalTracePanel.cpp) 65〜668 行 | U8 | A8・A15 |
| [issue-20261111-0ef722](../management/issues/issue-20261111-0ef722.md) | probe の約 3 分の 1 が使われず、2 つの probe と 5 つの集計が写し | 317_metrics | [probe.hpp](../../src/core/base/include/anet/probe.hpp) 15〜357 行、[image.cpp](../../src/core/base/src/image.cpp) 217〜255 行、[HeatMapPanel.cpp](../../src/apps/runner/src/HeatMapPanel.cpp) 431〜470 行 | U9 | A9・A15 |
| [issue-20261123-79bf13](../management/issues/issue-20261123-79bf13.md) | 観測のキーの解き方が 4 か所にある | 318_rl_core・317_metrics | [rl.cpp](../../src/core/base/src/rl.cpp) 127〜151 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) 796〜876 行、[probe.cpp](../../src/core/base/src/probe.cpp) 13〜27 行、[image.cpp](../../src/core/base/src/image.cpp) 98〜141 行 | U10 | A10・A15 |
| [issue-20261123-b1205d](../management/issues/issue-20261123-b1205d.md) | Runner と Atari のテストが同じ文字列を重ねて書く | 110_runner_app・322_env_individual | [EvalTracePanel_test.cpp](../../src/apps/runner/src/EvalTracePanel_test.cpp) 1021・1612 行、[LogPanel_test.cpp](../../src/apps/runner/src/LogPanel_test.cpp) 193 行、[AtariEnv_test.cpp](../../src/env/atari/src/AtariEnv_test.cpp) 2080・2123 行 | U11 | A11・A15 |

## 9. グリルの材料

起票の会話（2026-11-29〜30）の開発者の発言。決定としては扱わない。

1. 「グリル頑張ってSIL実装中。だけどまだクレジット余りそうなので実装待ちRFDを出来るだけ用意したい。仕様調整軽いのを出来るだけ集めてー」
2. 「SILと同時にふるわけなじゃない」（SIL の実装と同時に Codex へ渡すのではない、の意）
3. 「ちゃんと見る余裕ないからまずは質問不要でリスク低いリファクタリングを優先したいかも」

AI が会話で示した案: 種別がリファクタリングで、対応方針に判断が残らない課題を、置き場ごとに 3 本（本 RFD は Runner・メトリクス・Env 基盤 11 件、RFD0211 は NN・設定の部品・Env 個別・道具のテスト、RFD0212 は DQN の Actor・Learner・Replay・RND）にまとめる。起草でコードを読み、8cf911 は判断が残るので外した（§1.3）。

## 10. 関連

- 設計 [100](../design/100_runtime_and_configuration.jp.md)・[120](../design/120_environments.jp.md)・[140](../design/140_observability.jp.md)
- [RFD0094](done/0094_evalpanel_step_history_10rfd.md)、[RFD0103](done/0103_temporl_reference_alignment_10rfd.md)、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0184](0184_eval_session_step_trace_10rfd.md)、[RFD0056](0056_timehistogram_fine_grid_10rfd.md)、[RFD0142](0142_agent_prev_action_obs_10rfd.md)、[RFD0195](0195_document_term_rfd_and_4digit_numbers_10rfd.md)、[RFD0206](0206_core_and_app_small_fixes_10rfd.md)
- トピック別まとめ [318](../wiki/concepts/framework/318_rl_core.md)・[317](../wiki/concepts/framework/317_metrics.md)・[320](../wiki/concepts/framework/320_env_core.md)・[322](../wiki/concepts/framework/322_env_individual.md)・[110 Runner](../wiki/concepts/apps/110_runner_app.md)
