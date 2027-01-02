# 可観測性

> 主たる観点: 機能単位（Event、Observer、metrics、log、profile、artifact）

## 1. はじめに

### 1.1 目的

本書は、ANETの実行状態をeventからscalar、trace、画像、動画、GraphViz、text log、profileへ変換する仕組みを説明する。計測処理を学習本体から分離し、出力の意味とstep軸を追跡できることを目的とする。

### 1.2 対象読者

- metric、Observer、可視化を追加・変更する開発者
- `metrics.jsonl`とRun内artifactの生成経路を確認する開発者
- logging、flush、profilingの性能・lifetime境界をレビューする担当者

### 1.3 記載範囲

現行の`Notifier`、Observer群、`ObserverFactory`、`MetricsLogger`、runner text log、profile macroを扱う。Metrics ViewerのUI操作は[分析ユーザーガイド](030_user_guide_analysis.jp.md)、application構造は[アプリケーションとツール](160_applications_and_tools.jp.md)を参照する。

## 2. コンポーネント定義

| コンポーネント | 定義 |
|---|---|
| `TrainEvent` | Env step後のExperience、ActionInfo、Env、Agent、Runner、countsを運ぶevent |
| `LearnEvent` | Learner更新後のExperience、UpdateResult、Agent、Runner、countsを運ぶevent |
| `EpisodeEndEvent` | episode終端group、Agent、Env、Runner、counts、step_resultを運ぶevent。return値はRunner scalarから取得する |
| `Notifier` | 4種類のObserverを登録し、対応するeventを呼び出し元のスレッドで登録順に配信する。登録・解除・通知・終了・一覧の操作を並行して呼べる。`RunManager`がTrain/Eval間で共有する |
| Runner-scoped Observer | Trainまたは特定Eval Runnerのeventだけを実Observerへ通すwrapper |
| `SessionEndEvent` | configured Eval の採用 N episode の集約が確定したことを運ぶ event。セッションごとに1回通知する |
| `MetricsLogTraceObserver` | episode 完了 callback 内で個体値を取得し、1行の trace を記録する Observer |
| `ObserverFactory` | `metrics.scalar.*`、`metrics.trace.*`、`metrics.graph.*`などのConfigDataからObserverを組み立てるfactory |
| `MetricsLog*Observer` | event内の指定sourceからscalarを取得し、step選択、interval、EMA、clipを適用するObserver |
| `EpisodeEvalObserver` | Learn eventを契機にconfigured Eval sessionを同期またはbackgroundで駆動し、worker例外を呼出側へ再送出するObserver |
| Image/Graph Observer | ProbeやNN出力からHeatMap、TimeHistogram、Conv2d、GraphVizを生成するObserver。Conv2dは要求したstepだけ作られるnn_traceを読む。画像 Observer は `ImageProviderFactory` が生成し、`ImageProviderManager` が登録する。 |
| `MetricsLogger` | Run名とRun directoryを所有し、scalar、JSON、画像、動画、DOTを共通形式で保存するsingleton |
| `IBackend` / `JsonlBackend` | metric recordの永続化境界。現行backendは`metrics.jsonl`へ追記する |
| `anet::log::Logger` | 構築時に確定したprefixを先頭へ書き込んだ`WxLogStream`を生成する軽量logger |
| `FileLogger` | wxLogをUTF-8の`<run_name>.log`へ複製し、warning以上を即時flushする |
| `StandardStreamLogger` | GUI processのstdout/stderrをRun directoryへ退避する |
| `ProfileRange`とmacro | 関数・処理phaseをCPU/GPU profilerへ安定名で記録する計測境界 |

`Notifier`は値を収集せず、event配送だけを担当する。何をどのstepで記録するかはObserver、どこへ保存するかは`MetricsLogger`とbackendの責務である。

## 3. コードマップ

| 領域 | 主なファイル |
|---|---|
| event、Observer interface、Notifier | [rl.hpp](../../src/core/base/include/anet/rl.hpp)、[rl.cpp](../../src/core/base/src/rl.cpp) |
| 具象Observer、Config parser | [observers.hpp](../../src/core/base/include/anet/observers.hpp)、[observers.cpp](../../src/core/base/src/observers.cpp) |
| メトリクスの値読出しと StepTrace | [metrics.hpp](../../src/core/base/include/anet/metrics.hpp)、[metrics.cpp](../../src/core/base/src/metrics.cpp) |
| 画像プロバイダ | [image.hpp](../../src/core/base/include/anet/image.hpp)、[image.cpp](../../src/core/base/src/image.cpp) |
| HeatMap とヒストグラム | [heat_map.hpp](../../src/core/base/include/anet/heat_map.hpp)、[heat_map.cpp](../../src/core/base/src/heat_map.cpp) |
| Trace 再生（`gui::TracePlayer`） | [gui.hpp](../../src/core/base/include/anet/gui.hpp)、[gui.cpp](../../src/core/base/src/gui.cpp) |
| MetricsLogger contract | [metrics_logger.hpp](../../src/core/base/include/anet/metrics_logger.hpp) |
| JSONL、画像、動画、DOT出力 | [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) |
| text logging | [log.hpp](../../src/core/base/include/anet/log.hpp) |
| stdout/stderr capture | [app_util.hpp](../../src/core/base/include/anet/app_util.hpp)、[app_util.cpp](../../src/core/base/src/app_util.cpp) |
| profiling | [profile.hpp](../../src/core/base/include/anet/profile.hpp)、[profile.cpp](../../src/core/base/src/profile.cpp) |
| scalar metric設定例 | [metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt) |
| image/graph metric設定例 | [metrics_image.txt](../../apps/runner/config/metrics_image.txt) |
| runner側の初期化・flush | [RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp) |

## 4. 静的構造

```mermaid
classDiagram
direction LR

class Runner
class Notifier {
  +Attach(observer)
  +Detach(observer)
  +Notify(event)
}
class TrainObserver
class LearnObserver
class EpisodeEndObserver
class SessionEndObserver
class ObserverFactory
class MetricsLogObserverBase
class MetricsLogTrainObserver
class MetricsLogLearnObserver
class MetricsLogEpisodeEndObserver
class MetricsLogSessionEndObserver
class MetricsLogTraceObserver
class ImageProviderFactory
class ImageProviderManager
class HeatMapVectorObserver
class MultiPairHeatMapObserver
class Conv2dVisualizationObserver
class TimeHistogramObserver
class SweepedHeatMapObserver
class GraphVizObserver
class MetricsLogger {
  +LogScalar(tag, step, value)
  +Log(tag, data)
  +Flush()
}
class IBackend
class JsonlBackend
class RunArtifacts

Runner --> Notifier : eventを通知
Notifier o-- TrainObserver
Notifier o-- LearnObserver
Notifier o-- EpisodeEndObserver
Notifier o-- SessionEndObserver
ObserverFactory ..> TrainObserver : Configから生成
ObserverFactory ..> LearnObserver : Configから生成
ObserverFactory ..> EpisodeEndObserver : Configから生成
ObserverFactory ..> SessionEndObserver : Configから生成
MetricsLogObserverBase <|-- MetricsLogTrainObserver
MetricsLogObserverBase <|-- MetricsLogLearnObserver
MetricsLogObserverBase <|-- MetricsLogEpisodeEndObserver
MetricsLogObserverBase <|-- MetricsLogSessionEndObserver
TrainObserver <|.. MetricsLogTrainObserver
LearnObserver <|.. MetricsLogLearnObserver
EpisodeEndObserver <|.. MetricsLogEpisodeEndObserver
SessionEndObserver <|.. MetricsLogSessionEndObserver
EpisodeEndObserver <|.. MetricsLogTraceObserver
ImageProviderManager *-- ImageProviderFactory
ImageProviderManager --> Notifier
ImageProviderFactory ..> HeatMapVectorObserver
ImageProviderFactory ..> MultiPairHeatMapObserver
ImageProviderFactory ..> Conv2dVisualizationObserver
ImageProviderFactory ..> TimeHistogramObserver
ImageProviderFactory ..> SweepedHeatMapObserver
TrainObserver <|.. HeatMapVectorObserver
TrainObserver <|.. MultiPairHeatMapObserver
TrainObserver <|.. Conv2dVisualizationObserver
LearnObserver <|.. TimeHistogramObserver
LearnObserver <|.. SweepedHeatMapObserver
TrainObserver <|.. GraphVizObserver
MetricsLogObserverBase --> MetricsLogger
MetricsLogTraceObserver --> MetricsLogger
GraphVizObserver --> MetricsLogger
MetricsLogger *-- IBackend
IBackend <|.. JsonlBackend
JsonlBackend --> RunArtifacts : metrics.jsonl
MetricsLogger --> RunArtifacts : json/video/image/dot
```

ObserverはRunner本体のdomain stateを所有せず、eventまたは明示されたProbe/APIから断面を取得する。一方、`MetricsLogObserverBase`のEMAや`GraphVizObserver`のepisode captureなど、観測・集約に必要なstateは各Observerが所有する。runner scopeが必要なObserverはwrapperを介して対象Runnerだけへ絞る。

## 5. 処理フロー

### 5.1 scalar と trace の記録

```mermaid
sequenceDiagram
    participant R as Train/Eval Runner
    participant N as Notifier
    participant O as MetricsLog Observer (scalar / trace)
    participant S as Agent/Runner/Env/Experience/Result
    participant M as MetricsLogger
    participant J as JsonlBackend
    participant F as metrics.jsonl

    R->>N: Notify(Train/Learn/EpisodeEnd/SessionEnd event)
    loop 登録順の対応Observer
        N->>O: OnTrain / OnLearn / OnEpisodeEnd / OnSessionEnd
        alt EpisodeEndを受けるMetricsLogTraceObserver
            O->>S: 指定laneの個体値を取得
            S-->>O: trace data
            O->>M: LogTrace(tag, step, lane, data)
            M->>J: WriteJsonl(record)
            J->>F: trace行を追記
        else scalar Observer（SessionEndを含む）
            O->>O: runner scopeとstep軸を確認
            O->>S: GetScalarまたはevent fieldを取得
            S-->>O: optional scalar
            opt 値があり記録対象
                O->>O: EMAを更新
                O->>O: interval・finite値を確認し、clipを適用
                O->>M: LogScalar(tag, step, value)
                M->>J: WriteJsonl(record)
                J->>F: scalar行を追記
            end
        end
    end
```

Observer callbackは、`Notify()`を呼んだスレッドで登録順に実行する。Notifierは呼び出し開始時の一覧を保持し、Observerを呼ぶ間はロックを持たない。Observer内から登録・解除・通知を呼べる。登録・解除は次に始まる通知から効く。`Detach()`と`Clear()`は進行中の通知を待たず、すでに始まった通知の一覧はその通知が終わるまでObserverを保持する。Observerが触る相手の寿命は、登録する側が管理する。`Shutdown()`、`WillBlockOnShutdown()`、`LogObservers()`も、呼び出し開始時の一覧を使い、ロックの外でObserverを呼ぶ。

重いrender、device同期、I/Oを追加する場合はTrain/Learnのcritical pathへ入ることを前提にprofileする。`EpisodeEvalObserver`のbackground evalは専用poolを使う。worker例外は次のLearn境界または明示`Shutdown()`で呼び出し側へ再送出する。デストラクタ安全網だけは例外を捕捉してFATALを記録する。

Runnerは直近Stepで完了したepisode returnとepisode_steps群を共通集約し、`mean.episode_return`、`max.episode_return`、`min.episode_return`、`std.episode_return`と同じprefixの`episode_steps`を公開する。episode_stepsは終端を含むEnvのStep回数で、SHAREDでもlane数を掛けない。trainの従来値は`max.episode_return`、configured Evalはsessionで採用したN本の集約である。`EvalSessionEnv`は解決済みmetric定義のうち対象Evalの`@session_end $env` source keyだけを購読し、episode完了Step直後に値をsnapshotする。`nullopt`が一つでもあれば集約も`nullopt`、NaNは除外する。有効値0件の集約と有効値1件のstdはNaN、2件以上のstdは母集団標準偏差とする。

### 5.2 Run終了時の出力確定

```mermaid
sequenceDiagram
    participant UI as RunnerFrame
    participant A as RunnerApp
    participant T as RunnerThread
    participant N as Notifier
    participant G as Agent
    participant M as MetricsLogger
    participant L as wxLog/FileLogger

    UI->>A: StopTraining()
    A->>T: Stop()
    opt app.save_agent_on_close=true かつ RunManagerがRUNNING
        UI->>A: SaveAgent(agent_close.anet)
        A->>G: Save(archive)
    end
    UI->>A: DrainBackgroundObservers(mode)
    A->>N: Shutdown(shared deadline, mode)
    N-->>A: background Observer停止
    UI->>N: Detach(StepStatusObserver)
    UI->>A: ShutdownRunLogging()
    A->>A: periodic text-log timerを停止
    A->>M: Flush()
    A->>L: FlushActive()
    A->>L: chainをdetachしてclose
```

RunnerFrameは学習を停止し、背景評価を排水してから、状態表示用の`StepStatusObserver`をDetachする。Detach前に始まった通知は解除後もそのObserverを呼びうるため、先に通知を終えてからFrameを破棄する。

periodic timerは`RunName.log`だけをflushする。metrics、stdout、stderrはpause、save、shutdownなどの明示的な`FlushRunOutputs()`境界でまとめてflushする。

### 5.3 Evaluation Trace の採点と同期

内的報酬の列を求めたDefaultDQNと、価値分解が有効なDefaultDQNのstep診断は、全laneをまとめて読むだけの採点を行う。分解時は近似優先度の内的の収益にも使う。写しを持つActorでは、推定器とβをnetworkと同じ読み取りロックの中で写す。部品を作っただけでは写さず、paneを閉じた間の同期では写しを捨てる。写しを持たないActorでは採点のたびにAgentの読み取りロックを取る。値と制約は[内的報酬の診断](212_rnd_lifelong_novelty.jp.md#46-evaluation-trace-で読む値)を参照する。

```mermaid
sequenceDiagram
    actor U as 利用者
    participant T as EvalTracePanel
    participant A as EvalPanel / Actor
    participant G as 学習側Agent
    participant D as step診断 / 推定器の写し
    U->>T: pane を開く
    T->>D: Resume（写しが要るか）
    opt 写しが無いとき
        T->>A: 通常の同期
        A->>G: 読み取りロックを取る
        A->>A: network を写す
        A->>D: 同じロックで推定器とβを写す
        A->>G: ロックを離す
    end
    A->>T: 評価stepの遷移
    T->>D: Observe（全laneを1回）
    D-->>T: 列の値を行へ保存
    U->>T: pane を閉じる
    T->>D: Suspend
    Note over A,D: 休止中のActor同期では写しを捨てる
```

### 5.4 nn_trace の要求と通知

nn_trace は、行動選択に使った forward の途中の出力を可視化へ渡す。EvalPanel は、自分の Runner に付いた Conv2d の pane が `IsPaneOpen` で1枚以上開いているときだけ、タイマー・Step・手動行動に `MakeActionOptions.nn_trace = true` を添える。Trace の記録やダンプだけでは要求しない。

```mermaid
sequenceDiagram
    participant E as EvalPanel（step を進める側）
    participant R as Runner
    participant A as Actor
    participant N as NN の forward
    participant T as Notifier
    participant C as Conv2d の pane（読む側）
    E->>R: DoStep / DoUpdateFrame(MakeActionOptions)
    R->>A: MakeAction(step, state, options)
    alt nn_trace を要求する step
        A->>N: nn_trace/ を要求する capture
        N-->>A: capture に branch 入力・描画可能な出力
        Note over A: env 0 を切り出し、detach・FP32 化・clone<br/>AuxData の同じ nn_trace/ 鍵に積む
    else 要求しない step
        A->>N: capture なし
        Note over A,N: nn_trace を作らず、切り出し・FP32 化・clone もしない
    end
    A-->>R: action_info（AuxData を含む）
    R->>T: TrainEvent（action_info）
    T->>C: Runner 限定の通知
```

学習側は、RunnerApp が登録した Conv2d 画像記録に `interval >= 1` が1件でもあれば、RunnerThread の構築時に要求を固定して毎 step 渡す。`interval <= 0` の登録だけの Run と、画像記録の無い Run、背景評価の `RunSession` は要求しない。Runner・Actor・Observer・Notifier に要求の登録は持たない。nn_trace を実装していない Actor は最初の要求で WARN を1回出し、nn_trace を含めずに続ける。

## 6. Metric設定contract

scalar定義の基本形は次である。

```text
metrics.scalar.[tag] = key [$step_axis] [@event] [$target] [$runner_scope] [$ema] [interval:N] [ema_alpha:A] [clip:C]
```

| 要素 | 主な値 | 意味 |
|---|---|---|
| `@event` | `@train`、`@learn`、`@episode_end`、`@session_end`（eval専用） | Observerを呼ぶevent。省略時は`@train` |
| `$step_axis` | `$train_step`、`$learn_step`、`$episode_step`、`$exp_step`、`$update_step`、`$sim_step` | JSONLの`step`へ使うcounter |
| `$target` | `$runner`、`$agent`、`$actor`、`$env`、`$env_step`、`$exp`、`$update_result`、`$action_info` | 値を取得するsource |
| `$runner_scope` | `$train`、`$eval.[name]` | eventを発生させたRunnerを限定する。stepがどのRunnerのcounterに載るかも変わる |
| `$ema` | - | Observer内でEMAを計算する |
| `ema_alpha:A` | 0 より大きく 1 以下の有限値。[既定は 0.01](../../src/core/base/src/observers.cpp) | EMA で新しい値に掛ける係数。これを指定するだけで `$ema` を省いても EMA が有効になる |
| `interval:N` | 1 以上の整数。[既定は 1](../../src/core/base/src/observers.cpp) | event を間引く |
| `clip:C` | 0以上のfinite値を指定する | 記録前に値を`[-C, C]`へclipする |

`$target` を省くと、[Observer](../../src/core/base/src/observers.cpp) は UpdateResult → Agent → Experience（通知に含まれる場合）→ Runner → Env の順で鍵を探す。UpdateResult が知っている鍵なら、記録できる値がなくてもそこで探索を終える。Actor と `$action_info` は探索しない。

step軸を省略した場合、`@train`は`train_step`、`@learn`、`@episode_end`、`@session_end`は`exp_step`を使う。scalar JSON recordは`type`、`tag`、`step`、`value`だけを持ち、軸名を保存しない。このため設定変更時は同じtagへ別step軸を流用しない。

### 6.1 step座標系

`StepCounts`はRunnerごとのメンバであり、軸名はグローバルに一意な座標を指さない。**stepの同一性は「どのRunnerのcounterか」と「どの軸か」の組で決まる。** 本書ではこの組を[step座標系](../../CONTEXT.md)と呼ぶ。

Eval scopeでは、載るcountsがeventによって変わる。`EvalRunner`は`@train`系eventへ自分の`step_counts_`を載せ、`@episode_end`と`@session_end`へは呼び出し元（train runner）から渡された`event_counts`を載せる。したがって次の2つは、どちらも`$eval.[eval1]`かつ`$exp_step`と書かれていながら別座標系になる。

```text
metrics.scalar.[51_eval1/13_double_suika_created_mean] = $eval.[eval1] @session_end $env $exp_step ...
metrics.scalar.[51_eval1/41_noop_uqe_win_rate]         = $eval.[eval1] @train $exp_step ... $action_info
```

実測では前者の最大stepが19,993,856、後者が151,185で、比はRun中に0.000039から0.0075へ単調にドリフトする。定数倍の換算は成立しない。configには「どのRunnerのcountsか」を書くtokenが無いため、この区別は`@event`と`$runner_scope`の組からしか導けない。

解析側がこの導出を再実装しないよう、Runnerは構築済みobserverの解決済み定義を`metrics.scalar.defs`として出力する（[ADR 0029](../adr/0029-analysis-metadata-emitted-by-runner.md)）。tagごとに`step_axis`、`runner`、`scope`、`eval_name`、`eval_episodes`、`num_envs`、`event`、`target`、`source_key`、`ema_alpha`、`interval`、`clip`を持ち、既存の`type: "json"` recordとしてMetricsマスタへ1回だけ書く。scalar定義は既存のJSON recordであり、Metrics ViewerのSQLite schemaを変更しない。`runner`は「runner scopeがEVALかつeventが`train`のときだけそのeval名、それ以外は`train`」となる。

scalar / trace の各定義には、座標系所有者の `runner` と別に、購読先の `scope`（`train` / `eval`）、`eval_name`、`eval_episodes`、`num_envs` を保存する。`eval_episodes` は1セッションの採用予定数、`num_envs` は構築済み eval Env の lane 数（`GetBatchSpec().num_envs`）である。SHARED では複数 lane が1エピソードを共有するため並列エピソード数とは限らず、採用予定数もセッション完了を保証しない。train scope では `eval_name` / `eval_episodes` / `num_envs` は `null`。eval の情報は各 metric 定義に重複して持たせ、tag 名から推測しない。

scalar 定義には `clip` も保存する。未指定は `null`、指定時は出力時に適用する対称クリップ幅であり、値取得 → EMA 更新 → interval 判定 → clip → 出力の順に適用する。解決済みの購読先と clip は Factory、eval の実条件は RunManager が attach 済み定義に付与する。

`$ema`は、ゼロ初期化した内部値と観測済み重み和を同じ`ema_alpha`で更新し、内部値を重み和で正規化するバイアス補正EMAを使う。初回サンプルから欠損なく値を出力し、途中で`ema_alpha`が変わっても観測済み重み和に基づく補正を継続する。

`interval:N`は出力判定であり、値取得とEMA状態更新の後に適用する。このため初回Learner priority更新のような疎な値も、`$ema interval:100`では各eventのfinite値でEMAを更新し、記録だけを100 step間隔へ抑えられる。sourceが返す`NaN`は非イベントまたは統計未成立を表し、0としてEMAへ投入しない。

`interval:N`の発火判定はbucket-crossingである。`step / N`の商が前回発火時より増えたeventで1回だけ発火し、剰余が0になるstepを待たない。step軸の刻みは軸ごとに異なる（`train_step`はroundあたり+1、Observerが直参照する`learn_step`は`num_envs × replay_ratio / batch`刻み、`exp_step`は`num_envs`刻み）ため、剰余判定では実効周期が`LCM(刻み, N)`へ伸び、刻みがNを割り切らない構成では発火が丸ごと欠落する。bucket-crossingでは実効周期が`max(N, 刻み)`に丸まり、位相ジッタは1 event以内に収まる。判定は共通部品`IntervalGate`が持ち、初回eventは`step`の値によらず必ず発火する。1回の呼び出しで複数bucketを跨いだ場合も発火は1回で、catch-upはしない。詳細は[ADR 0028](../adr/0028-interval-fires-on-bucket-crossing.md)を参照する。

eval schedule は共通の `IntervalGate` を変えず、`EpisodeEvalObserver` が offset 到達前の問い合わせを止め、到達後は learn step から offset を引いて問い合わせる。先頭の `warmup_count` 回の発火ではゲートを進めて評価を走らせず、抑止ごとのログは出さない。既定は offset 0・warmup_count 1、刻み 1 なら最初の評価は interval である。offset は interval 以上も指定でき、複数の bucket を跨いでも発火は 1 回で catch-up しない。`warmup_count` は Learner の `update_warmup_steps`（学習を始める前に経験をためる期間）とは別で、評価の発火列の先頭から数える回数である。

EMA状態は`interval`と無関係に毎event更新する。`interval`を変えても`$ema`系の値は変わらず、生値の記録解像度だけが変わる。

不明なevent、step軸、target、属性は構築時の`ANET_SYSTEM_ERROR`で停止し、対応しないEval scope/fieldの組み合わせはfail-fastする。scalarのEval scopeは`@session_end`、またはEvalの`@train $action_info`に限定される。eval scalarの`@episode_end`は置換先を示してfail-fastする。train scalarの`@session_end`も拒否する。

[`$action_info` は `@train` だけで使える](../../src/core/base/src/observers.cpp)。`$exp` と `$update_result` は `@episode_end` と `@session_end` では使えない。

`$agent`、`$actor`、`$action_info`、`$update_result`で取得できるkeyは、共通interfaceと具象Agentが公開するmetricの組合せで決まる。対応しないkeyを全Agentで同じ値に見せることはせず、Observer側は`std::optional`や`NaN`の意味をmetric定義ごとに扱う。DefaultDQNのTrain Actor snapshot診断など、Agent固有keyの意味は[DQN系Agent](200_dqn_agents.jp.md)を参照する。

価値分解の`$agent`の鍵は、Head別の`extrinsic_loss`・`intrinsic_loss`、`extrinsic_q_sa_mean`・`intrinsic_q_sa_mean`、`extrinsic_head_grad_norm`・`intrinsic_head_grad_norm`、split専用の`extrinsic_grad_norm`・`intrinsic_grad_norm`、`intrinsic_q_share`である。内的スケーラの倍率は`intrinsic.reward_scaler.scale`で読む。スケーラはreward_stdとreturn_stdを選べ、Traceは統計を更新しない。定義とNaNの条件は[価値の分解](214_value_decomposition.jp.md#5-診断)を参照する。

行動選択の4指標は、`extrinsic_q_argmax_disagreement`・`extrinsic_q_regret`・`extrinsic_q_gap`・`intrinsic_q_gap`をlane指定の`$action_info`で読む。学習にはlane平均の別の鍵を`@train $action_info`で、評価にはsession累積の別の鍵を`$eval.[eval] $actor @session_end`・`$eval.[eval_target] $actor @session_end`で使う。任意の組`metrics.scalar.@value_decomposition`が`77_agent_value`へ記録する。既定の連鎖とTrace列へは足さない。12個の鍵と解釈は[行動選択への影響](214_value_decomposition.jp.md#52-行動選択への影響)を参照する。

DQN の `action_mask` が有効なとき、最大値と argmax は合法手だけで求める。policy churn と Noisy probe の Q 差は合法な全要素で平均する。行動別の平均ではその行動が合法な行だけを数え、対象のない行動を除く。`q_gap`・`q_gap_rel`・UQE の margin 比など順位差には合法手が二つ以上必要である。行動別の勝率と margin は指定した行動と他の合法手がある行だけで求める。集計対象が空なら NaN とする。

`GetScalar()`の`std::nullopt`は「指定keyを知らない、または委譲先でも処理できない」ことを表す。指定keyが既知だが現在の状態、タイミング、設定、入力不足で値が成立しない場合は`NaN`を返す。Observer、wrapper、aggregatorは`std::nullopt`を未知key、`NaN`を値未成立として扱い、未初期化EMA、episode未確定、PER無効、batch不足などを0、前回値、既定値へ読み替えない。

IQN診断ではdevice同期をmetric keyごとに発生させない。Policy診断は複数scalarをdetached packed Tensorへまとめ、`DQNActionInfo`が最初のkey参照時だけCPUへmaterializeする。Learnerの既存IQN診断はPER有効時にpriority readbackへ同梱し、PER無効時も固定長の診断packだけを既存の非同期readback経路で回収する。`metrics.scalar.@iqn_search_p0`は`metrics.scalar.@full`全体を有効化せず、PER健全性とthroughputのP0選抜だけを合成するgroupである。

QR / IQNの分位tail診断も同じ同期境界を使う。Policy側5 scalarはper-action上下幅、detached full quantile alias、globalなdisagreement / crossingを共有する。最初の参照時だけ最終actionをgatherし、positive crossing深度のlane別nearest-rank p90をdevice上で選んで、全5値を1本のCPU cacheへまとめる。行動生成時と cache の再参照時には percentile sort を行わない。Learner側のsample単位upper-tail幅はPER有効時だけ既存priority readbackへ同梱し、CPU上でclip後raw priorityとのSpearman相関へ集約する。PER無効時は追加packも追加waitも作らず`NaN`を返す。tail入力はfloat32へdetachし、loss、priority、action、sampling、RNGへ接続しない。

scalar は `interval`・`ema_alpha`・`clip`、graph は `interval`・`step_interval`・`episode_interval`・`eps_interval` を数値属性として読む。最初のコロンの後ろ全体を変換し、空値、末尾の余分な文字、変換先の型の範囲外は、設定キー・宣言・属性名・属性の値を示して構築時に拒否する。符号や小数の指数表記も、値の全体を読み切れれば受け付ける。scalar の `interval` は 1 以上、`ema_alpha` は有限な `0 < ema_alpha <= 1` を検証する。`clip` には非負の値を指定する。

scalar・trace・graphは`metrics.<channel>.[tag] = 宣言`の1値を読むカタログであり、`[tag]`の下にフィールドは置けない。tag内の`.[01]`などの添字は保持する。画像は`metrics.image.[tag].type`や`conv2d.*`などのフィールドを持ち、項目ごとの読み口が受け付けないフィールドは構築時に拒否する。画像の形式によらず既知フィールドを型付きで読み、共通の`metrics.image.*`の既定値は画像項目が0件でも読む。項目の検査はほかの読み口の既読状態から独立させ、実際の読み取り結果は元の完全なキーへ届ける。

### 6.2 trace チャネル

```text
metrics.trace.[51_eval1/episode] = $eval.[eval1] @episode_end $env_step game_score game_steps game_frames hns57
```

trace は統計を集約せず、完了した採用 episode を1行で保存する。宣言がなければ observer も行も生成しない。event と target は明示必須で、event は `@episode_end` / `event:episode_end` のみ、target は `$env_step` / `$env` / `$runner` / `$agent` / `$actor`（属性形も可）。scope の既定は `$train`、step 軸は `exp_step` とする。

裸トークンは1個以上のキーで、取得順と定義の `keys` 配列は宣言順。キー重複、集約 prefix、EMA、clip、interval、`key:`、未知・不正な制御指定を読み込み時に拒否する。event・target・scope・step軸の重複は同値・異値・別表記を問わず拒否し、後続指定による上書きで不正指定を隠せない。scalarも未知のevent・step軸・target・属性は構築時に停止する。

```json
{"type":"trace","tag":"51_eval1/episode","step":456,"lane":3,"data":{"game_score":422,"game_steps":1242,"game_frames":4968,"hns57":31.2}}
```

系列は `(type, tag)` で区別し、scalar と trace の同名 tag を許可する。`lane` はイベントの `env_index`（PER_LANE は lane、SHARED は -1）。`step` は scalar と同じ整数座標で、同一 step・同一 lane に複数 episode が並ぶことも許容する。行の固定属性は `tag`・`step`・`lane` で、時刻や top-level `value` は持たない。`data` のキー順は保証しない。未知キーの `nullopt` は tag/key/lane/target 付きで fail-fast、NaN / ±Inf はキーを残して `null` とする。

`EvalSessionEnv::LastAdoptedGroups()` は直前 Step で完了した採用 group のみを返し、EvalRunner は Step 直後・次の Step より前に通知する。SHARED の group 0 は通知時に -1 へ変換する。確定値はevent.step_resultからlane指定で読むため、個体値列をdecoratorに蓄積しない。セッション末尾の return 集約と SessionEnd は一度だけ行う。train も同じ trace observer を使う。

attach 済み定義だけを `metrics.scalar.defs` / `metrics.trace.defs` に分けて記録し、dormant eval を除外する。空の定義は出力しない。trace 定義は `{tag: {step_axis, runner, scope, eval_name, eval_episodes, num_envs, event, target, keys}}` で、両定義は同じ内容で `json/<定義tag>.json` にミラーされる。Agent への購読ヒントは scalar 定義だけを渡す。

`inspect_run` の master/cache は新名 `metrics.scalar.defs` を優先し、不在時だけ旧 `metrics.defs` を読む。どちらも `def_source=metrics_defs` で、改名のみを理由とする WARN は出さない。旧名の互換読取りは現用 Run 作業セットがすべて新名になるまでの例外で、過去 artifact は変更しない。定義不在時の設定導出は維持し、cache 未構築時の selector 展開と `tags --no-observed` でも `session_end` を導出する。

Metrics Viewer は trace を既存の `json_lines` に保持し、scalar と混ぜない。読み取りは `inspect_run.py trace-csv` が担い、行をそのまま CSV へ落とす（[030 §6.9](030_user_guide_analysis.jp.md#69-traceの個体行をcsvで取り出す)）。分位点・閾値越え率などの集約、Metrics Viewer 上の可視化、追加イベント、`episode_id`、`model_version` は本機能の範囲外。決定の背景は [ADR 0037](../adr/0037-metrics-trace-channel-and-session-end-event.md) を参照する。

### 6.3 Evaluation Traceの列と読み取り

`MetricValueContext`・`MetricValueReader`と`StepTraceColumnSpec`・`StepTrace`・`StepTraceBuilder`は共通のmetrics機能群（include/anet/metrics.hpp・src/metrics.cpp）に置く。`MetricValueReader`はtarget・鍵・laneと通知の借用から値を取得する。DSLの共通字句分類はsrc/metrics_impl.hppで内部宣言し、metrics.cppで実装する。metricsはobserversやguiをincludeしない。scalarの探索・集約・EMAとtraceの未知キー診断はそれぞれのObserverが持つ。RunManager 構築時に呼ぶ `WireMetrics`が購読先を結び付け、`StepTraceBuilder`は鏡写しEvalRunnerの`TrainEvent`からlaneごとの`StepTrace`を生成する。列はmetrics定義とは独立した`app.eval_trace_panel.columns.[番号]`で選ぶ。番号は1以上で飛び番を許し、昇順に表示する。`StepTrace.step`はcounts.exp_stepと同じstep_tの座標である。

| target | 時点・鍵 |
|---|---|
| `$action_info` | 判断時点の値。`action`は強制を含む実行行動。連続行動は`action.[次元]` |
| `$actor` | その判断時点のActorのscalar |
| `$env_step` | 遷移の結果。`reward`・`done`・`truncated`と結果型のscalar。終端でもリセット前 |
| `$runner` | 今回を数えたcounts・報酬・完了集計。`step_in_episode`は1始まりで終端行は完了長。EvalRunnerだけはlane指定の`forced`も持ち、強制行動のstepは1、通常stepと初期値は0。lane省略は値なし、範囲外はfail-fast |
| `$agent_step` | Agentの診断が所有するModuleのscalar。DQNでは`q_sa`・`q_state_value`・`approx_priority`。DefaultDQNはさらに`intrinsic.error`・`intrinsic.normalized_error`・`intrinsic.bonus`。診断非対応Agentではtarget全体をNaNにする |

DefaultDQNはHead別の`extrinsic_q_sa`・`intrinsic_q_sa`・`extrinsic_q_state_value`・`intrinsic_q_state_value`も返す。combinedでは4鍵ともNaNで、分解時の既存q_sa・q_state_valueはそのActorのβで結合した値である。

既定列 410 の `V_q` は合法な行動の最大 Q を表す。Munchausen を使う場合は、温度を反映した soft な価値になる。DefaultDQN では `app.eval_trace_panel.columns.[411] = $agent_step state_value label:V` を追加すると、環境の外的報酬から学んだ V を横に表示できる。行動時の履歴と直前の行動をそのまま使う。target で行動しても V は online から計算し、Actor が重みを写す構成では最後の同期時、共有する構成では各 step の値になる。V 無効なら空欄になる。

`$agent`・`$env`・`$exp`・`$update_result`は列で使えない。集約prefixを使えるのは`$runner`のepisode_return/episode_stepsだけで、完了しない行ではNaNになる。未知キーは最初の読出しでfail-fast、既知未成立と非有限値は空欄にする。metrics DSLへ`$agent_step`を足すものではない。

`AgentStepDiagnosticsResult.current`は`unique_ptr<const Module>`でbatchの値を所有し、`GetScalar(key, lane)`で読む。共通層はキーを制限せず、提供元があるときの未知キー（nullopt）は最初の読み取りで列番号・キー付きfail-fastにする。提供元がないAgentでは任意の`$agent_step`列をNaNとし、既定列を使える。既知NaNと未確定は独立で、lane別`pending_keys`のうち選択列に対応するものだけを待つ。

Agentは`CreateStepDiagnosticsProvider`で`AgentStepDiagnosticsProvider`を生成する。入力の`AgentStepDiagnosticsRequest`はlane数、重複を除いた列の鍵、そのRunnerのActorを運ぶ。鍵は追加の採点の要否だけを決め、既知の鍵の認識を変えない。Providerはlaneごとの系列窓を所有し、pendingに示す鍵もcurrentでは既知NaNを返す。pendingの鍵は値が成立しなかった場合もNaNで必ず確定を返す。遅延確定は`AgentStepDiagnosticsCompletion`の`lane`・`steps_back`・`resolved_keys`と、対象1行を所有する`values`で通知する。値は`GetScalar(key, 0)`で読む。`StepTrace.value_ready`は列ごとに確定を表し、NaNでの確定でもtrueにする。全選択列の確定で`complete`になる。更新handlerは新たに確定した列の0始まりindexを同期`span<const size_t>`で受ける（spanは通知中だけ有効）。同じキーの複数列も各列を一度ずつ確定する。

`BatchActionInfo`はModuleBaseから派生し、lane指定の`action`・`action.[次元]`を共通のGetScalarで読む。次元は文字列全体と範囲を検証する。lane=-1のscalar問い合わせではこの2キーを認識せず、Agent固有のscalarは派生型が提供する。DQNActionInfoは自分のキー以外を基底へ委譲する。非DQNを含め未知キーはnulloptとなり、scalar Observerでは通常のvalue not found WARNをtagごとRunに1回出す。通知にActionInfo自体が無い要求は従来どおりエラーにする。

DQNの具体的な提供元と鍵の認識はDQN実装内に閉じる。DQNのstep診断部品はActorと共有したQヒント生成、replayと共有したn-stepの組立て、既存の初期優先度推定器を使う。既存の3キーのQ計算はPERの有無によらず、追加のQ forwardやRNG消費を行わない。reward scalerは統計とclip率を更新せずに現在の変換を適用する。RunningStdRewardScalerはScaleで算出済みのstdとReset・Load時のstdをatomicへ公開し、診断は可変Tensor統計を参照せず、この値だけを読む。動的な外的・内的報酬スケーラは統計をcheckpointへ保存する。打ち切りの窓は優先度を未成立にする。非終端ではbootstrapのQが得られてから元の行へ値を埋め、終端では短い窓を確定する。non_episodicの終端の初期優先度の内的の見積もりもbootstrapなしである。

生成器は行追加と遅延列確定を別々に知らせる。GUIの保持上限を超えた行の画像を保持し続けない。列解析・時点・診断・再生の公開経路と数値等価性は[RFD0094検証資材](../../src/core/base/testdata/rfd0094/README.md)で確かめる。

### 6.4 遷移値のtarget `env_step`

`$env_step`は`TrainEvent.step_result`または`EpisodeEndEvent.step_result`を読む。scalarのtrainは全lane、episode_endはdoneまたはtruncatedのlaneだけを昇順に読み、既存のmean/std/min/maxでNaNを除外して集約する。同じStepで複数のEpisodeEnd通知があっても、scalar読出しとEMA更新は1回だけである。SHAREDではlane=-1のbatch値を1回読む。traceは通知ごとのenv_indexだけを読み、1完了groupにつき1行を記録する。

`$env_step`はtrain/episode_end専用。結果を持たないlearn/session_endの宣言は構築時に拒否する。未知・非スカラーキーは最初の読出しでtag/key/lane付きfail-fast、既知未成立はNaN。組込みreward/done/truncatedと、具象結果が答える派生・引数つきキーを同じtargetで読む。`$env`は現在envの状態、session_endではEvalSessionEnvが採用結果から蓄積した集約値を読む。

完了統計をtrainからepisode_endへ移す設定は、tag・EMAと明示したstep軸を維持する。定義レコードのtargetは`env_step`。inspect_runは設定導出も認識し、Java Metrics Viewerは定義JSONをtarget値に制限を置かず保存する。Atariのlivesはtrainの全lane速報値、ゲーム統計はepisode_endの確定値として設定する。

### 6.5 TempoRL の scalar と Trace

variableのActor上限は `$actor skip_max_length @learn $exp_step` で取得し、群の設定キーで `50_agent_skip/07_max_length` に出す。既定のmetrics連鎖には加えない。full/single/skip無効では既知キーのNaNとして扱う。singleでは判断率と長さ平均は1となり、Traceのskip_q.[j]は引き続き1..Jを参照する。窓の規則の比較には既存の13_sample_k_mean・14_kmax_mean・11_lossを使う。[RFD0104検証資材](../../src/core/base/testdata/rfd0104/README.md)を参照する。

DefaultDQN の skip 指標は `50_agent_skip` 群を使う。metrics_scalar.txtの `metrics.scalar.@skip` を選ぶと、Actor の decision_rate・判断laneの平均長・長さ別割合・選択長とj=1のQ差、および Learner の loss・平均絶対TD・k平均・k_max平均・clip前の勾配normを記録する。長さ別割合は `skip_length_rate.[j]` を1始まりで指定し、宣言したJを超える添字は fail-fast する。

scalar tag内にも添字を含められる。たとえば設定key `metrics.scalar.[50_agent_skip/03_skip_length_rate.[01]]` のtagは、内側の閉じ括弧を保持した `50_agent_skip/03_skip_length_rate.[01]` になる。tagの添字は2桁、source keyの添字は`[1]`のままである。

Actor 指標の `skip_length_mean`・`skip_length_rate.[j]`・`skip_q_gap` は判断laneだけを集計し、判断がないstepではNaNとなる。skip無効の場合も既知キーはNaNを返す。payloadはdevice上で集約し、初回の読出しでCPUへまとめて転送する。Learnerの7指標も結果オブジェクトが値を保持し、初回参照時に転送する。追加の`17_skip_primary_grad_norm`と`18_skip_primary_clip_ratio`はsplitのprimaryに入るskip勾配のclip前normと閾値超過のフラグで、split以外はNaNになる。`19_skip_primary_clip_ratio_ema`は18のフラグの既定係数のEMAで、split以外は出力されない。 継続する行動が `action_mask` で禁止された lane は新しい判断に数える。

評価は`skip_session_decision_rate`・`skip_session_length_mean`・`skip_session_length_rate.[j]`を`$eval.[greedy] $actor @session_end`で読む。ActorがSync間の判断回数・選択長・lane step数を保持し、判断率・平均・長さ別割合を返す。tagは`21_greedy_decision_rate`、`22_greedy_length_mean`、`23_greedy_length_rate.[01]`～で、`runner=train`の学習側座標に並ぶ。複数lane・途中終了のあるsessionでは判断回数の近似指標である。GridMaze/LunarLander/DropMergeのgreedy報酬は`21_eval/09_greedy_reward`、EMA・episode steps・最大stepsは`10`～`12`。Atariのsession名も`greedy`で、既存の`53_evalg`群・評価条件は維持する。数値例・短縮Run・metrics定義の確認は[RFD0103検証資材](../../src/core/base/testdata/rfd0103/README.md)を参照する。

Evaluation Trace は `$action_info skip_decision` と `$action_info skip_length` で指定laneを読む。長さは継続中も最初に選んだjを示す。各envの `run.@skip` がこの2列を宣言する。追加の `skip_q.[j]` は指定laneの長さjのQ値を読み、jは1..J、範囲外はエラー、skip無効はNaNである。Q列は既定には足さず、envかCLIで `app.eval_trace_panel.columns.[420] = $action_info skip_q.[1] label:q1` のように指定する。初回のskip診断読取りでQ値も同じcacheへ転送するため、列ごとの同期は増えない。性能と4環境の等価性、学習確認の手順は [RFD0098検証資材](../../src/core/base/testdata/rfd0098/README.md) を参照する。

### 状態価値の指標

`metrics.scalar.@state_value` は任意の設定で、更新ごとに `57_agent_state_value/` の下へ次の 6 本を出す。

| tag の末尾 | 更新結果の鍵 | 値 |
|---|---|---|
| 01_loss | state_value_loss | 重み付け前の平均二乗誤差 |
| 02_return_known | state_value_return_known | Replay 本体の行のうち教師がある割合 |
| 03_mean | state_value_mean | 予測の平均 |
| 04_target_mean | state_value_target_mean | 倍率を掛けた教師の平均 |
| 05_explained_var | state_value_explained_variance | 1 から誤差の分散を教師の分散で割った値を引く |
| 06_grad_norm | state_value_grad_norm | クリップ前の V の勾配ノルム |

平均と分散には教師のある本体の行だけを使う。無効ならすべて NaN、教師が 0 行なら割合と勾配ノルムが 0 で残りは NaN。1 行または教師の分散が 0 なら説明分散だけが NaN になる。`merge` の Q の勾配と更新量には V からの寄与を含める。勾配の雑音は Q の損失だけで測る。

## 7. 出力とlifetime

| 出力 | 生成主体 | 更新・flush境界 |
|---|---|---|
| `metrics.jsonl` | `JsonlBackend` | scalar/metadataごとに追記し、明示flushで確定 |
| `config/*.txt` | `MetricsLogger` | ConfigをLogした時点でtag別に書出し。Envは`env.<Env name>.txt`。書き込みに失敗した場合は種類とtagごとにRunで1回WARNを出し、Runを続ける |
| `json/*.json` | `MetricsLogger` | JSON metadataをLogした時点で上書きまたはstep別生成。個別ファイルへの書き込みに失敗した場合は種類とtagごとにRunで1回WARNを出し、`metrics.jsonl`への出力とRunを続ける |
| `json/eval.[<tag>].session_cancelled.json` | `MetricsLogger` | 評価セッションの協調キャンセル時に座標、経過時間、完了episode数を記録。Metrics masterにも`type=json`で追記 |
| `videos/<tag>.mkv` | `VideoLogger` | [Runner の設定](../../src/apps/runner/src/RunnerApp.cpp)は `app.metrics_logger.video_codec`（既定 `auto`）と `app.metrics_logger.video_fps`（既定 `30`）。[既定値](../../src/core/base/include/anet/metrics_logger.hpp)と[コーデックの選択](../../src/core/base/src/metrics_logger.cpp)を参照。最初のframeの幅と高さでloggerを作り、Run終了時にclose。以降、幅か高さが違う画像と無効な画像（0x0）は動画から除き、tagごとにRunで1回WARNする。ffmpegの終了通知を受けた側がwxProcessをdeleteする（所有者が先に手放せば通知時に自己削除） |
| `images/<tag>/*.png` | `MetricsLogger` | `use_png_dump=true`時にframeごとに生成 |
| `dot/**/*.dot` | `MetricsLogger` | GraphViz eventごとに生成。書き込みに失敗した場合は種類とtagごとにRunで1回WARNを出し、Runを続ける |
| `dot/perception.structure.dot`、`dot/perception.detail.dot` | `DefaultDQNAgent`、`MetricsLogger` | 構築時に可視化用 Forwarder の図を記録。詳細図には各部品の出力 spec、seed、使用した設定値を含む |
| `<run_name>.log` | `FileLogger` | periodic timer、warning以上、明示flush |
| `stdout.log` / `stderr.log` | `StandardStreamLogger` | process標準streamをcaptureし、明示flush/停止 |

`MetricsLogger`はprocess singletonだが、1 processで1 active Runを前提にRun directoryを所有する。`Reset()`はRun終了時にsingletonを解放する。動画loggerやwxLog chainをfile利用中に破棄しないよう、applicationのshutdown順序を維持する。

具象Env本体のtext logは`env.[<Env name>]`、single Envではさらに`.[<lane index>]`を続けたlane name（例: `env.[train].[37]: `、`env.[eval_target].[0]: `、`env.[EvalPanel].[0]: `）を先頭へ付け、Train、configured Eval、EvalPanelとbatch laneの出力元を人間が識別できるようにする。評価セッション行の`run.eval.[<tag>]: `と同じ設定記法で、configured Evalの`[ ]`内はtagと同じ文字列になる。`SingleDiscreteEnvBase`と`BatchEnvBase`がprotectedな`anet::log::Logger log`を保持し、具象Envは`log.info()`、`log.verbose()`、`log.warn()`、`log.error()`を使う。Env本体で`LOG::`を直接使わず、prefix書式や`GetName()`連結を各ログ行へ分散させない。Env外のfactory、free関数、Runner、Agent、Viewは従来どおり`LOG::`を使用する。

debug logは`ANET_LOG_DEBUG_PREFIXED(expr)`を使用する。このmacroは`ANET_LOG_DEBUG(log.prefix() << expr)`へ委譲し、デバッガ接続・level guard、source情報、`ANET_ENABLE_DEBUG_LOG=0`での式非評価を維持する。Env nameは表示専用の不透明な文字列であり、`MetricsLogger`のtag、JSONL field、artifact path、runner scopeを変更・代替しない。Viewは共通Env accessorから表示に利用できるが、nameをEnv挙動やmetric identityの分岐へ使用しない。

### 7.1 疎なscalarと購読情報

既知keyだが現在値が成立しない疎なscalarは`NaN`、未知keyは`nullopt`とする。休止中や設定で無効にした機能も既知keyを保って`NaN`を返す。Observerは非有限値をEMA更新前、および複数UpdateResultの平均へ加える前に除外する。後続の有限値は直前までの有限なEMA stateから正常に再開する。

scalar定義のsource key、event、target、interval、runner scope、eval名は、実際にattachされた定義から型付き購読情報としてAgentへ渡される。metrics行の`interval`が重い計測のcadenceの正になる機能では、定義のコメントアウトが計算自体の停止まで到達する必要がある。

### 7.2 評価セッションの実行ログ

configured Eval は verbose レベルで `run.eval.[<tag>]: session start` と `run.eval.[<tag>]: session end` を各1行記録する。
開始行は評価の発火時点、つまり background の前セッション完了待ちより前に train thread から出し、終了行は実行した thread から出す。
両行の learn_step / exp_step は train 側から渡されたセッション開始座標で、session_end scalar と対応する。
終了行の elapsed は Sync 前から SessionEnd 通知後までの所要秒（小数2桁）であり、background 時の train 実待機時間ではない。開始行の時刻からの経過とも一致しない。
background 時、前セッション完了を待ってブロックした場合だけ、待ち始めに `waiting for previous session`、回収後に `waited for previous session` を info で1行ずつ出し、どちらにも今回の発火の learn_step / exp_step を載せる。
完了行の elapsed は train thread の実待機秒（小数2桁）である。foreground と終了処理の待機では2行とも出さず、待機中の例外では待ち始めの行だけが残る。
待った場合は `session start`、`waiting for previous session`、前セッションの `session end`、`waited for previous session` の順に並ぶ。
終了行には確定済み scalar と同じ mean.episode_return、max.episode_return、mean.episode_steps、max.episode_steps を出す。
session が 30 秒以上続くと、実行した thread から 30 秒ごとに `session progress completed=<採用済み>/<採用数> elapsed=... eta=... learn_step=... exp_step=...` を info で1行出す。elapsed は終了行と同じく Sync 前からの秒、eta は採用済みの1件あたりの所要から見込んだ残り秒で、採用済みが0件の間は `n/a` とする。全 episode を採用した後は出さず、30 秒より短い session は開始行と終了行だけになる。
終了排水で待つ場合は`draining in-flight session on exit`、協調キャンセルへ切り替える場合は`cancelling in-flight session on exit reason=close|config|timeout`を出す。キャンセル完了時は正常`session end`を出さず、`session cancelled learn_step=... exp_step=... elapsed=... completed=...`を出す。対応するsession scalarは出さず、完了済みepisodeのtraceは維持する。
異常終了時は正常終了行を出さない。起動時の `scheduled` 行は各欄を完全キーで示し、既定値の `offset` と `warmup_count` も記録する。

```text
run.eval.[<tag>]: scheduled (run.eval_schedule.[<tag>].interval=…, run.eval_schedule.[<tag>].offset=…, run.eval_schedule.[<tag>].warmup_count=…, run.eval_schedule.[<tag>].use_background=…, run.eval_schedule.[<tag>].wait_on_exit=…, run.eval.[<tag>].eval_episodes=…, run.eval.[<tag>].eval_batch_size=…)
```
汎用のエピソード長は、`$runner` の `mean.episode_steps`・`max.episode_steps` を次の tag で記録する。単位は Env の `Step()` の回数である。

| tag | 一覧 | 中身 |
|---|---|---|
| `20_eps/16_train_ep_steps`・`17_train_ep_steps_max` | baseline / full / ppo | 学習側の平均と最大。横軸は exp step |
| `21_eval/05_target_ep_steps`〜`08_policy_ep_steps_max` | baseline / full | `eval_target` と `eval` の session の平均と最大 |
| `21_eval/11_greedy_ep_steps`・`12_greedy_ep_steps_max` | `[greedy]` の評価を持つ env の設定 | `[greedy]` の session の平均と最大 |

学習側の2本と、`05`・`06` には、末尾に `_ema` を付けた EMA の tag がある。

### 7.3 画像メモリの所有権

TimeHeatMapのScale描画、Histgram、SweepedHeatMapは、wxImage自身が確保した画素領域へ描く。返した画像の寿命が画素領域の寿命を持ち、生成元や元の画像を破棄しても、画像のコピーが残る間は画素を保持する。空のTimeHeatMapは1×1の黒画像を返す。画像を確保できないときは画素へアクセスする前にANET_SYSTEM_ERRORで停止し、描画対象と要求した幅・高さを報告する。

## 8. Profilingと性能上の注意

- 関数全体は`ANET_PROFILE_FUNC()`、通常phaseは`ANET_PROFILE_SCOPE(phase)`を使う。
- 連続phaseは`ANET_PROFILE_SCOPE_NEXT(...)`で切り替え、同じ可視lifetimeで比較できるようにする。
- callbackやasync workerなど自動名が論理処理名にならない場合だけ`ANET_PROFILE_SCOPE_FULL`を使う。
- `interval=1`の重いProbe、画像render、GraphViz、CPU転送は学習throughputへ直接影響する。
- EMA、clip、間引きは表示・保存量を制御するが、元データと同じ意味ではない。分析側へ設定を残す。
- text logのperiodic flushはGUI FPSから分離する。metrics/stdoutまで同じtimerでflushしてI/O頻度を増やさない。

## 9. テストと拡張時の確認事項

内的報酬の採点・同期・休止と学習不変性の検証は[RFD0127検証資材](../../src/core/base/testdata/rfd0127/README.md)を参照する。

画像の固定画素・所有権の回帰テストは`heat_map_test.cpp`で確認する。確保・解放の不一致と確保失敗は通常の描画成功だけで判定せず、[画像メモリの検証資材](../../src/core/base/testdata/rfd0115/README.md)で実際のwxWidgets境界を通して確認する。

- nn_trace の受入は [RFD0170 の検証資材](../../src/core/base/testdata/rfd0170/README.md)を参照する。

- [RFD0094検証資材](../../src/core/base/testdata/rfd0094/README.md): 列、時点、診断、再生、snapshot、5構成の数値等価性。

Observerまたは出力形式を変更する場合は次を確認する。

1. event、runner scope、step軸、targetの組み合わせが明示されている。
2. callbackが必要以上のclone、device同期、I/Oを追加していない。
3. 同じtagの型とstep軸をRun途中で変えない。
4. background処理の例外とshutdown待機が失われていない。
5. `metrics.jsonl`の既存readerとMetrics Viewerが新recordを安全に無視または解釈できる。
6. Run close後にfile handle、timer、ffmpeg processが残らない。

主な回帰testは[observers_test.cpp](../../src/core/base/src/observers_test.cpp)、[metrics_logger_test.cpp](../../src/core/base/src/metrics_logger_test.cpp)、[log_test.cpp](../../src/core/base/src/log_test.cpp)、[episode_end_test.cpp](../../src/core/base/src/episode_end_test.cpp)に置く。

eval schedule の発火列・設定移行・短い Run の確認手順は [RFD0158 検証資材](../../src/core/base/testdata/rfd0158/README.md) を参照する。

## 10. 関連文書

- [Run実行ユーザーガイド](020_user_guide_run.jp.md)
- [Run分析ユーザーガイド](030_user_guide_analysis.jp.md)
- [実行基盤と設定](100_runtime_and_configuration.jp.md)
- [Agentと学習](110_agents_and_learning.jp.md)
- [環境](120_environments.jp.md)
- [ReplayBuffer](150_replay_buffer.jp.md)
- [アプリケーションとツール](160_applications_and_tools.jp.md)
- [DQN系Agent](200_dqn_agents.jp.md)
- [DropMerge Optuna利用ガイド](optuna.md)


### ADR

- [ADR 0028 interval の bucket-crossing](../adr/0028-interval-fires-on-bucket-crossing.md) — §6.1
- [ADR 0029 Runner が出す解析用メタデータ](../adr/0029-analysis-metadata-emitted-by-runner.md) — §6.1
- [ADR 0034 評価セッションの集約](../adr/0034-eval-session-aggregation-in-batchenv-decorator.md) — §6.2
- [ADR 0037 trace チャネルと SessionEndEvent](../adr/0037-metrics-trace-channel-and-session-end-event.md) — §6.2
- [ADR 0043 SHARED のエピソード長](../adr/0043-episode-steps-shared-scope-is-step-count.md) — §5.1
- [ADR 0047 鏡写し Eval の trace 購読と行の時刻](../adr/0047-mirror-eval-instance-subscribes-dormant-trace-and-trace-rows-carry-timestamp.md) — §6.2（trace 行の時刻は未実装）
- [ADR 0055 鍵要求型の forward capture](../adr/0055-forward-capture-request-keyed-carries-module-diagnostics.md) — §5.4
- [ADR 0060 Step の結果と遷移値を読むイベント](../adr/0060-transition-results-travel-in-step-result-and-event-decides-provisional-or-final.md) — §6.4
- [ADR 0070 eval schedule の warm-up と offset](../adr/0070-eval-schedule-skips-warmup-fires-by-default-and-shifts-with-offset.md) — §6.1
- [ADR 0071 WARN と読まれない設定キー](../adr/0071-warn-means-user-must-fix-and-unread-config-leaves-are-detected.md) — §6
- [ADR 0072 呼び出しごとの行動選択への入力](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md) — §5.4
