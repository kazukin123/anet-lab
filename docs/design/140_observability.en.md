<!-- translated-from: 140_observability.jp.md blob:466e90c50f43a8968bf6b0374d9ef98ee6269a4e date:2026-12-27 progress:done -->
# Observability

> Primary perspective: function (Events, Observers, metrics, logs, profiling, and artifacts)

## 1. Introduction

### 1.1 Purpose

This document explains how ANET transforms runtime events into scalars, traces, images, videos, GraphViz, text logs, and profiling data. It aims to separate measurement from learning itself while preserving traceability of output meaning and step axes.

### 1.2 Audience

- Developers adding or modifying metrics, Observers, or visualization
- Developers tracing creation of `metrics.jsonl` and Run artifacts
- Reviewers of performance and lifetime boundaries for logging, flushing, and profiling

### 1.3 Scope

This document covers current `Notifier`, Observers, `ObserverFactory`, `MetricsLogger`, runner text logging, and profiling macros. See the [Analysis User Guide](030_user_guide_analysis.en.md) for Metrics Viewer UI operations and [Applications and Tools](160_applications_and_tools.en.md) for application structure.

## 2. Component Definitions

| Component | Definition |
|---|---|
| `TrainEvent` | Carries Experience, ActionInfo, Env, Agent, Runner, and counts after an Env step |
| `LearnEvent` | Carries Experience, UpdateResult, Agent, Runner, and counts after a Learner update |
| `EpisodeEndEvent` | Carries the terminating episode group, Agent, Env, Runner, counts, and step_result. Return values come from Runner scalars |
| `Notifier` | Registers four Observer types and delivers events in registration order on the calling thread. Registration, removal, notification, shutdown, and listing can run concurrently. `RunManager` shares it between Train and Eval |
| Runner-scoped Observer | Wrapper forwarding only Train or a particular Eval Runner's events to the actual Observer |
| `SessionEndEvent` | Reports finalized aggregation of N adopted configured-Eval episodes, once per session |
| `MetricsLogTraceObserver` | Reads individual values within episode-completion callbacks and records one trace row |
| `ObserverFactory` | Constructs Observers from ConfigData such as `metrics.scalar.*`, `metrics.trace.*`, and `metrics.graph.*` |
| `MetricsLog*Observer` | Retrieves scalars from event-specified sources and applies step selection, interval, EMA, and clipping |
| `EpisodeEvalObserver` | Drives configured Eval sessions synchronously or in the background on Learn events, rethrowing worker exceptions to callers |
| Image/Graph Observer | Generates HeatMap, TimeHistogram, Conv2d, and GraphViz output from Probes or NN outputs. Conv2d reads nn_trace created only for requested steps. `ImageProviderFactory` creates image Observers and `ImageProviderManager` registers them. |
| `MetricsLogger` | Singleton owning Run name/directory and saving scalars, JSON, images, videos, and DOT in shared formats |
| `IBackend` / `JsonlBackend` | Metric-record persistence boundary; the current backend appends to `metrics.jsonl` |
| `anet::log::Logger` | Lightweight logger creating `WxLogStream` with a prefix fixed at construction |
| `FileLogger` | Copies wxLog to UTF-8 `<run_name>.log`, immediately flushing warnings and above |
| `StandardStreamLogger` | Captures GUI-process stdout/stderr in the Run directory |
| `ProfileRange` and macros | Instrumentation boundary recording functions/phases with stable names in CPU/GPU profilers |

`Notifier` only delivers events; it does not collect values. Observers decide what to record and at which step; `MetricsLogger` and backends decide where to save it.

## 3. Code Map

| Area | Main files |
|---|---|
| Events, Observer interfaces, Notifier | [rl.hpp](../../src/core/base/include/anet/rl.hpp), [rl.cpp](../../src/core/base/src/rl.cpp) |
| Concrete Observers, Config parser | [observers.hpp](../../src/core/base/include/anet/observers.hpp), [observers.cpp](../../src/core/base/src/observers.cpp) |
| Metric value lookup and StepTrace | [metrics.hpp](../../src/core/base/include/anet/metrics.hpp), [metrics.cpp](../../src/core/base/src/metrics.cpp) |
| Image providers | [image.hpp](../../src/core/base/include/anet/image.hpp), [image.cpp](../../src/core/base/src/image.cpp) |
| HeatMap and histograms | [heat_map.hpp](../../src/core/base/include/anet/heat_map.hpp), [heat_map.cpp](../../src/core/base/src/heat_map.cpp) |
| Trace playback (`gui::TracePlayer`) | [gui.hpp](../../src/core/base/include/anet/gui.hpp), [gui.cpp](../../src/core/base/src/gui.cpp) |
| MetricsLogger contracts | [metrics_logger.hpp](../../src/core/base/include/anet/metrics_logger.hpp) |
| JSONL, image, video, DOT output | [metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) |
| Text logging | [log.hpp](../../src/core/base/include/anet/log.hpp) |
| stdout/stderr capture | [app_util.hpp](../../src/core/base/include/anet/app_util.hpp), [app_util.cpp](../../src/core/base/src/app_util.cpp) |
| Profiling | [profile.hpp](../../src/core/base/include/anet/profile.hpp), [profile.cpp](../../src/core/base/src/profile.cpp) |
| Scalar metric configuration examples | [metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt) |
| Image/graph metric configuration examples | [metrics_image.txt](../../apps/runner/config/metrics_image.txt) |
| Runner initialization/flushing | [RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp) |

## 4. Static Structure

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

Observers do not own Runner's domain state; they obtain snapshots through events or explicit Probe/APIs. Each Observer does own state needed for observation/aggregation, such as EMA in `MetricsLogObserverBase` or episode capture in `GraphVizObserver`. Observers requiring runner scope use wrappers to restrict delivery to their target Runner.

## 5. Processing Flows

### 5.1 Recording Scalars and Traces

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

Observer callbacks run in registration order on the thread that calls `Notify()`. The Notifier retains the list as it stood when the call began and releases the lock before invoking the Observers. An Observer can register or remove Observers and send notifications. Registration and removal take effect with the next notification that starts. `Detach()` and `Clear()` return without waiting for notifications in progress. Each such notification retains its Observers until it finishes. The caller registering an Observer manages the lifetime of the objects it accesses. `Shutdown()`, `WillBlockOnShutdown()`, and `LogObservers()` also use the list captured at entry and invoke Observers outside the lock.

Profile expensive rendering, device synchronization, and I/O on the Train/Learn critical path. Background evaluation in `EpisodeEvalObserver` uses a dedicated pool. Worker exceptions propagate to the caller at the next Learn boundary or on explicit `Shutdown()`. The destructor catches exceptions and records FATAL.

Runner aggregates episode returns and episode_steps completed in the latest Step, exposing `mean.episode_return`, `max.episode_return`, `min.episode_return`, `std.episode_return`, and `episode_steps` with the same prefixes. episode_steps counts Env Steps including the terminal one, without multiplying by lane count even for SHARED. The existing train value is `max.episode_return`; configured Eval aggregates the N adopted session episodes. `EvalSessionEnv` subscribes only to the target Eval's `@session_end $env` source keys from resolved metric definitions and snapshots values immediately after episode-completion Steps. Any `nullopt` makes the aggregate `nullopt`; NaNs are excluded. Aggregates with no valid values, and std with one valid value, are NaN. With at least two values, std is population standard deviation.

### 5.2 Finalizing Output at Run Shutdown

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

RunnerFrame stops training and drains background evaluation before detaching its `StepStatusObserver`. A notification that started before detachment can still call that Observer, so the Frame is destroyed after notifications finish.

The periodic timer flushes only `RunName.log`. Metrics, stdout, and stderr are flushed together at explicit `FlushRunOutputs()` boundaries such as pause, save, and shutdown.

### 5.3 Evaluation Trace Scoring and Synchronization

DefaultDQN with requested intrinsic columns, and DefaultDQN step diagnostics with value decomposition enabled, perform read-only scoring once for all lanes. Decomposed mode also uses it for intrinsic returns in approximate priorities. With a cloned Actor, the estimator and beta are copied under the same read lock as the network. Creation alone does not copy them; synchronization while the pane is closed discards the snapshot. With an Actor that shares its network, each scoring call takes the Agent read lock. See [intrinsic diagnostics](212_rnd_lifelong_novelty.en.md#98-values-in-evaluation-trace) for values and constraints.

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

### 5.4 nn_trace requests and notifications

nn_trace delivers intermediate outputs from the actual action-selection forward to visualization. EvalPanel adds `MakeActionOptions.nn_trace = true` to timer, Step, and manual-action calls only while at least one Conv2d pane attached to its Runner is open according to `IsPaneOpen`. Recording or dumping Trace alone does not request it.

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

For training, RunnerApp fixes the request when constructing RunnerThread if any registered Conv2d image recording has `interval >= 1`, and RunnerThread passes it on every step. Runs with only `interval <= 0` registrations, runs without such recordings, and background evaluation through `RunSession` do not request it. Runner, Actor, Observer, and Notifier have no request registration. An Actor without nn_trace support warns once on its first request and continues without nn_trace.

## 6. Metric Configuration Contracts

The basic scalar definition is:

```text
metrics.scalar.[tag] = key [$step_axis] [@event] [$target] [$runner_scope] [$ema] [interval:N] [ema_alpha:A] [clip:C]
```

| Element | Main values | Meaning |
|---|---|---|
| `@event` | `@train`, `@learn`, `@episode_end`, `@session_end` (eval only) | Event invoking the Observer; defaults to `@train` |
| `$step_axis` | `$train_step`, `$learn_step`, `$episode_step`, `$exp_step`, `$update_step`, `$sim_step` | Counter used for JSONL `step` |
| `$target` | `$runner`, `$agent`, `$actor`, `$env`, `$env_step`, `$exp`, `$update_result`, `$action_info` | Value source |
| `$runner_scope` | `$train`, `$eval.[name]` | Restricts the originating Runner; also affects whose counter supplies the step |
| `$ema` | - | Computes EMA inside the Observer |
| `ema_alpha:A` | Finite, greater than 0 and at most 1. [Default 0.01](../../src/core/base/src/observers.cpp) | Weight of the new value in the EMA. Specifying it enables EMA even without `$ema` |
| `interval:N` | Integer of at least 1. [Default 1](../../src/core/base/src/observers.cpp) | Subsamples events |
| `clip:C` | Finite value at least 0 | Clips values to `[-C, C]` before recording |

Without `$target`, the [Observer](../../src/core/base/src/observers.cpp) looks up the key in UpdateResult → Agent → Experience (if included in the notification) → Runner → Env order. If UpdateResult recognizes the key, the search ends there even when there is no recordable value. It searches neither Actor nor `$action_info`.

Without an explicit step axis, `@train` uses `train_step`; `@learn`, `@episode_end`, and `@session_end` use `exp_step`. Scalar JSON records contain only `type`, `tag`, `step`, and `value`, not the axis name. Do not reuse a tag for a different step axis when changing configuration.

### 6.1 Step Coordinate Systems

`StepCounts` belongs to individual Runners; axis names do not identify globally unique coordinates. **A step is identified by the pair of its owning Runner and its axis.** This document calls that pair a [step coordinate system](../../CONTEXT.md).

In Eval scope, the counts depend on the event. `EvalRunner` attaches its own `step_counts_` to `@train` events, but attaches caller-supplied (train runner) `event_counts` to `@episode_end` and `@session_end`. Thus these two definitions use different coordinate systems despite both specifying `$eval.[eval1]` and `$exp_step`.

```text
metrics.scalar.[51_eval1/13_double_suika_created_mean] = $eval.[eval1] @session_end $env $exp_step ...
metrics.scalar.[51_eval1/41_noop_uqe_win_rate]         = $eval.[eval1] @train $exp_step ... $action_info
```

Measured maximum steps were 19,993,856 for the former and 151,185 for the latter, with their ratio drifting monotonically from 0.000039 to 0.0075 during the Run. Constant-factor conversion is invalid. Configuration has no token specifying whose Runner counts are used, so this distinction can only be derived from the combination of `@event` and `$runner_scope`.

To avoid reimplementing that derivation in analysis tools, Runner outputs resolved definitions from constructed Observers as `metrics.scalar.defs` ([ADR 0029](../adr/0029-analysis-metadata-emitted-by-runner.md)). Each tag includes `step_axis`, `runner`, `scope`, `eval_name`, `eval_episodes`, `num_envs`, `event`, `target`, `source_key`, `ema_alpha`, `interval`, and `clip`, written once to the Metrics master as an existing `type: "json"` record. These scalar definitions do not change the Metrics Viewer SQLite schema. `runner` is the eval name only when runner scope is EVAL and event is `train`; otherwise it is `train`.

Each scalar/trace definition stores subscription `scope` (`train` / `eval`), `eval_name`, `eval_episodes`, and `num_envs` separately from coordinate-owner `runner`. `eval_episodes` is the planned adopted count per session; `num_envs` is the constructed eval Env's lane count (`GetBatchSpec().num_envs`). SHARED lanes share one episode, so lane count need not equal parallel episode count; the planned count does not guarantee session completion either. Train scope uses `null` for `eval_name`, `eval_episodes`, and `num_envs`. Eval information is repeated in each metric definition rather than inferred from tag names.

Scalar definitions also store `clip`: `null` if absent, otherwise the symmetric clipping width applied on output. Processing order is value retrieval → EMA update → interval decision → clip → output. Factory supplies resolved subscriptions and clip; RunManager adds actual eval conditions to attached definitions.

`$ema` uses bias-corrected EMA: a zero-initialized internal value and observed-weight sum are updated with the same `ema_alpha`, and the value is normalized by the weight sum. It produces values from the first sample without gaps and continues correcting from accumulated weights even if `ema_alpha` changes.

`interval:N` controls output after value retrieval and EMA state updates. Sparse values such as first Learner priority updates can therefore update EMA from every finite event with `$ema interval:100`, while recording only every 100 steps. Source `NaN` indicates a non-event or unavailable statistic and is not fed into EMA as zero.

`interval:N` fires on bucket crossings: it fires once when the quotient `step / N` exceeds that at the previous firing, rather than waiting for zero remainder. Step increments differ by axis (`train_step`: +1 per round; Observer-visible `learn_step`: `num_envs × replay_ratio / batch`; `exp_step`: `num_envs`). Remainder-based checks stretch the effective interval to `LCM(increment, N)` and can omit firings when the increment does not divide N. Bucket crossing rounds the effective interval to `max(N, increment)` with phase jitter within one event. Shared `IntervalGate` implements this; the first event always fires regardless of `step`. Crossing several buckets in one call still fires only once, without catch-up. See [ADR 0028](../adr/0028-interval-fires-on-bucket-crossing.md).

Eval schedules leave shared `IntervalGate` unchanged. `EpisodeEvalObserver` waits until offset is reached, then queries the gate with learn step minus offset. The first `warmup_count` firings advance the gate without running an evaluation or logging each suppression. Defaults are offset 0 and warmup_count 1; with increments of 1, the first evaluation is at interval. Offset may equal or exceed interval, and crossing several buckets still fires once without catch-up. `warmup_count` is separate from Learner `update_warmup_steps` (the period for collecting experience before learning starts); it counts firings from the beginning of the evaluation sequence.

EMA state updates on every event independently of `interval`. Changing `interval` changes raw recording resolution, not `$ema` values.

Unknown events, step axes, targets, and attributes stop construction with `ANET_SYSTEM_ERROR`; unsupported Eval scope/field combinations fail fast. Scalar Eval scope is limited to `@session_end` or Eval `@train $action_info`. Eval scalar `@episode_end` fails fast with its replacement indicated; train scalar `@session_end` is also rejected.

[`$action_info` is available only with `@train`](../../src/core/base/src/observers.cpp). Neither `$exp` nor `$update_result` is available at `@episode_end` or `@session_end`.

Keys available through `$agent`, `$actor`, `$action_info`, and `$update_result` depend on the shared interface and concrete Agent's metrics. Unsupported keys are not made to appear equivalent across Agents; Observers handle `std::optional` and `NaN` according to metric definitions. See [DQN Agents](200_dqn_agents.en.md) for Agent-specific keys such as DefaultDQN Train Actor snapshot diagnostics.

Value decomposition exposes `$agent` keys for per-head `extrinsic_loss` / `intrinsic_loss`, `extrinsic_q_sa_mean` / `intrinsic_q_sa_mean`, `extrinsic_head_grad_norm` / `intrinsic_head_grad_norm`, split-only `extrinsic_grad_norm` / `intrinsic_grad_norm`, and `intrinsic_q_share`. Read the intrinsic scaler factor through `intrinsic.reward_scaler.scale`. Scalers support reward_std and return_std; Trace does not update statistics. See [value decomposition](214_value_decomposition.en.md#5-diagnostics) for definitions and NaN conditions.

Read the four action-selection metrics `extrinsic_q_argmax_disagreement`, `extrinsic_q_regret`, `extrinsic_q_gap`, and `intrinsic_q_gap` through lane-specific `$action_info`. Training uses separate lane-mean keys with `@train $action_info`. Evaluation uses separate keys for values accumulated over the evaluation session with `$eval.[eval] $actor @session_end` and `$eval.[eval_target] $actor @session_end`. The optional `metrics.scalar.@value_decomposition` group records them under `77_agent_value`. It is absent from default chains and Trace columns. See [effect on action selection](214_value_decomposition.en.md#52-effect-on-action-selection) for all twelve keys and their interpretation.

When DQN uses `action_mask`, maxima and argmax consider only legal actions. Policy churn and Noisy probe Q differences average over all legal entries. Per-action means include only rows where that action is legal and omit actions with no eligible rows. Rank gaps such as `q_gap`, `q_gap_rel` and the UQE margin ratio require at least two legal actions. Per-action win rates and margins require both the specified action and another legal action. Empty aggregates yield NaN.

`GetScalar()` returning `std::nullopt` means the key is unknown or cannot be handled by a delegate. A known key whose value is unavailable because of current state, timing, configuration, or missing input returns `NaN`. Observers, wrappers, and aggregators treat `std::nullopt` as an unknown key and `NaN` as an unavailable value. They do not replace uninitialized EMA, unfinished episodes, disabled PER, or insufficient batches with zero, previous values, or defaults.

IQN diagnostics do not synchronize devices per metric key. Policy diagnostics pack multiple scalars into a detached Tensor; `DQNActionInfo` materializes them on CPU only at the first key access. Existing Learner IQN diagnostics share priority readback when PER is enabled. With PER disabled, a fixed-length diagnostic pack still uses the existing asynchronous readback path. `metrics.scalar.@iqn_search_p0` composes only P0 selections for PER health and throughput without enabling all of `metrics.scalar.@full`.

QR/IQN quantile-tail diagnostics use the same synchronization boundary. Five Policy scalars share per-action upper/lower widths, a detached full-quantile alias, and global disagreement/crossing values. On first access only, they gather the final action, select lane-wise nearest-rank p90 of positive crossing depth on device, and cache all five values together on CPU. Action creation and repeated cache access do not sort percentiles. Learner per-sample upper-tail width joins existing priority readback only with PER enabled, then aggregates into Spearman correlation with clipped raw priority on CPU. With PER disabled, it adds neither a pack nor a wait and returns `NaN`. Tail inputs are detached to float32 and do not feed loss, priority, action, sampling, or RNG.

Scalar reads `interval`, `ema_alpha`, and `clip` as numeric attributes. Graph reads `interval`, `step_interval`, `episode_interval`, and `eps_interval`. The parser converts the entire value after the first colon. Empty values, trailing characters, and values outside the destination type's range fail during construction, with a diagnostic that includes the configuration key, declaration, attribute name, and value. A sign or floating-point exponent is accepted when the entire value converts. Scalar `interval` must be at least 1, and scalar `ema_alpha` must be finite and satisfy `0 < ema_alpha <= 1`. Specify a nonnegative value for `clip`.

Scalar, trace, and graph catalogs read one value in the form `metrics.<channel>.[tag] = declaration`; fields cannot appear below `[tag]`. Indices inside tags, such as `.[01]`, are retained. Images have fields such as `metrics.image.[tag].type` and `conv2d.*`; each item's reader rejects unsupported fields at construction. Known fields are read with their types regardless of image type, and shared `metrics.image.*` defaults are read even with zero image items. Item validation is independent of other readers' read state, while actual reads update the original fully qualified keys.

### 6.2 Trace Channel

```text
metrics.trace.[51_eval1/episode] = $eval.[eval1] @episode_end $env_step game_score game_steps game_frames hns57
```

Trace saves each completed adopted episode as one row without aggregation. Without declarations, neither Observers nor rows are created. Event and target are mandatory: only `@episode_end` / `event:episode_end` is supported; targets are `$env_step`, `$env`, `$runner`, `$agent`, or `$actor` (attribute forms are also accepted). Scope defaults to `$train`, and the step axis to `exp_step`.

Bare tokens specify one or more keys. Retrieval and the definition's `keys` array follow declaration order. Duplicate keys, aggregate prefixes, EMA, clip, interval, `key:`, and unknown/invalid controls are rejected at load time. Duplicate event, target, scope, or step-axis controls are rejected regardless of equal/different values or notation; later assignments cannot conceal invalid earlier ones. Scalars also reject unknown events, step axes, targets, and attributes at construction.

```json
{"type":"trace","tag":"51_eval1/episode","step":456,"lane":3,"data":{"game_score":422,"game_steps":1242,"game_frames":4968,"hns57":31.2}}
```

Series are identified by `(type, tag)`, allowing scalar and trace to share a tag. `lane` is the event's `env_index` (lane for PER_LANE, -1 for SHARED). `step` uses the same integer coordinates as scalars; multiple episodes may share a step and lane. The fixed row attributes are `tag`, `step`, and `lane`. Rows omit timestamps and a top-level `value`. The order of keys in `data` is unspecified. Unknown-key `nullopt` fails fast with tag/key/lane/target; NaN and ±Inf retain the key with a `null` value.

`EvalSessionEnv::LastAdoptedGroups()` returns only adopted groups completed in the immediately preceding Step. EvalRunner notifies immediately after that Step and before the next. SHARED group 0 becomes -1 at notification. Finalized values are read for the specified lane from event.step_result, so individual-value sequences are not accumulated in the decorator. Return aggregation and SessionEnd happen only once at session end. Train uses the same trace Observer.

Only attached definitions are recorded, separately as `metrics.scalar.defs` and `metrics.trace.defs`, excluding dormant eval. Empty definitions are not output. Trace definitions use `{tag: {step_axis, runner, scope, eval_name, eval_episodes, num_envs, event, target, keys}}`; both definition records are mirrored unchanged to `json/<definition tag>.json`. Only scalar definitions are passed to Agent as subscription hints.

The `inspect_run` master/cache paths prefer new `metrics.scalar.defs`, reading old `metrics.defs` only if absent. Both report `def_source=metrics_defs` without a WARN solely for renaming. Old-name compatibility is an exception lasting until the active Run working set uses only the new name; historical artifacts remain unchanged. Configuration derivation when definitions are absent is retained, including `session_end` derivation for selector expansion without caches and for `tags --no-observed`.

Metrics Viewer stores traces in existing `json_lines`, separately from scalars. `inspect_run.py trace-csv` reads and exports rows directly to CSV ([030 Section 6.9](030_user_guide_analysis.en.md#69-extracting-individual-trace-rows-as-csv)). Aggregates such as quantiles and threshold exceedance rates, Metrics Viewer visualization, additional events, `episode_id`, and `model_version` are outside this feature's scope. See [ADR 0037](../adr/0037-metrics-trace-channel-and-session-end-event.md) for rationale.

### 6.3 Evaluation Trace Columns and Value Reading

`MetricValueContext`, `MetricValueReader`, `StepTraceColumnSpec`, `StepTrace`, and `StepTraceBuilder` belong to the shared metrics functional group (include/anet/metrics.hpp and src/metrics.cpp). `MetricValueReader` retrieves values using a target, key, lane, and borrowed notification. Shared DSL token classification is declared internally in src/metrics_impl.hpp and implemented in metrics.cpp. Metrics does not include observers or gui. Scalar lookup/aggregation/EMA and trace unknown-key diagnostics remain in their respective Observers. `WireMetrics`, called during RunManager construction, connects subscriptions, while `StepTraceBuilder` generates a `StepTrace` per lane from a mirror EvalRunner's `TrainEvent`. Columns are chosen independently of metrics definitions through `app.eval_trace_panel.columns.[number]`. Numbers are at least 1, may have gaps, and appear in ascending order. `StepTrace.step` uses the same step_t coordinate as counts.exp_step.

| target | Timing and keys |
|---|---|
| `$action_info` | Decision-time values. `action` is the executed action, including forced actions; continuous actions use `action.[dimension]` |
| `$actor` | Actor scalars at that decision time |
| `$env_step` | Transition results: `reward`, `done`, `truncated`, and result-type scalars, before Reset even at termination |
| `$runner` | Counts including this step, rewards, and completion aggregates. `step_in_episode` starts at 1 and gives the completed episode length on a terminal row. Only EvalRunner exposes the lane-specific `forced` flag. It is 1 for a forced action and 0 initially and on ordinary steps. Omitting the lane yields no value. An out-of-range lane fails fast. |
| `$agent_step` | Scalars from the Module owned by Agent diagnostics. DQN provides `q_sa`, `q_state_value`, and `approx_priority`. DefaultDQN also provides `intrinsic.error`, `intrinsic.normalized_error`, and `intrinsic.bonus`. Agents without diagnostics make the entire target NaN |

DefaultDQN also returns `extrinsic_q_sa`, `intrinsic_q_sa`, `extrinsic_q_state_value`, and `intrinsic_q_state_value` for the individual Heads. All four are NaN in combined mode. In decomposed mode, q_sa and q_state_value combine the two Heads using that Actor's β.

Default column 410, `V_q`, shows the maximum Q over legal actions. With Munchausen, it shows a soft value that accounts for temperature. In DefaultDQN, add `app.eval_trace_panel.columns.[411] = $agent_step state_value label:V` to display V learned from the environment's extrinsic rewards alongside it. This uses the same history and previous action as at action selection. V is computed from the online network even when the Actor selects actions using the target network. An Actor that copies weights uses the weights from the last synchronization. An Actor that shares them uses the current weights at each step. The column is blank when V is disabled.

Columns cannot use `$agent`, `$env`, `$exp`, or `$update_result`. Aggregation prefixes are supported only for `$runner` episode_return/episode_steps, returning NaN on non-completion rows. Unknown keys fail fast on first read; known unavailable and nonfinite values appear blank. This does not add `$agent_step` to the metrics DSL.

`AgentStepDiagnosticsResult.current` owns batch values through `unique_ptr<const Module>` and exposes them via `GetScalar(key, lane)`. The shared layer does not restrict keys. If a provider exists, an unknown key (nullopt) fails fast on first read with the column number and key. Without a provider, arbitrary `$agent_step` columns yield NaN, allowing default columns to work. Known NaN and pending status are independent; only lane-specific `pending_keys` corresponding to selected columns are awaited.

Agent creates an `AgentStepDiagnosticsProvider` through `CreateStepDiagnosticsProvider`. `AgentStepDiagnosticsRequest` carries the lane count, deduplicated column keys, and that Runner's Actor. Keys select additional scoring, without changing which keys are recognized. The Provider owns a sequence window per lane, and even pending keys return known NaN in current. Every pending key eventually resolves, including with NaN if a value could not be established. Delayed resolution uses `AgentStepDiagnosticsCompletion` with `lane`, `steps_back`, `resolved_keys`, and `values` owning the target row; read the value through `GetScalar(key, 0)`. `StepTrace.value_ready` marks resolution per column, becoming true even for a resolved NaN. All selected columns resolving makes the row `complete`. An update handler receives newly resolved zero-based column indices through a synchronous `span<const size_t>` valid only during notification. Multiple columns for the same key each resolve once.

`BatchActionInfo` derives from ModuleBase and exposes lane-specific `action` and `action.[dimension]` through shared GetScalar. The entire dimension string and range are validated. Scalar queries with lane=-1 do not recognize these two keys; derived types provide Agent-specific scalars. DQNActionInfo delegates keys it does not own to the base. Unknown keys, including for non-DQN Agents, return nullopt, causing scalar Observers' ordinary value not found WARN once per tag per Run. Requests whose notification lacks ActionInfo remain errors.

The concrete DQN provider and key recognition stay inside DQN. DQN step diagnostics use Q-hint generation shared with Actor, n-step assembly shared with replay, and the existing initial-priority estimator. Q calculations for the existing three keys are independent of PER and add no Q forward or RNG consumption. The reward scaler applies its current transform without updating statistics or clipping rates. RunningStdRewardScaler publishes the std computed by Scale and the std at Reset or Load through an atomic; diagnostics read only this value without accessing mutable Tensor statistics. Dynamic extrinsic and intrinsic reward scalers save their statistics in checkpoints. Windows containing truncation leave priority unavailable. Nonterminal values fill their original row once bootstrap Q is available; terminal steps resolve shorter windows. Intrinsic initial-priority estimates at non_episodic terminals also omit bootstrap.

The builder reports row additions separately from delayed column resolution. Images are not retained for rows beyond the GUI's retention limit. Verify public paths for column parsing, timing, diagnostics, playback, and numerical equivalence with the [RFD0094 validation resources](../../src/core/base/testdata/rfd0094/README.md).

### 6.4 Transition-Value Target `env_step`

`$env_step` reads `TrainEvent.step_result` or `EpisodeEndEvent.step_result`. Scalar train reads all lanes; episode_end reads only done or truncated lanes in ascending order, excluding NaN through the existing mean/std/min/max aggregation. Even when the same Step emits several EpisodeEnd notifications, scalar reading and EMA update occur only once. SHARED reads the lane=-1 batch value once. Trace reads only each notification's env_index and records one row per completed group.

`$env_step` is limited to train/episode_end. Declarations for learn/session_end, which have no result, are rejected at construction. Unknown or nonscalar keys fail fast on first read with tag/key/lane; known unavailable keys yield NaN. Built-in reward/done/truncated and derived or parameterized keys supplied by concrete results use the same target. `$env` reads current Env state, or at session_end the aggregates accumulated by EvalSessionEnv from adopted results.

When moving completion-statistic definitions from train to episode_end, preserve tags, EMA, and explicitly selected step axes. Definition records use target `env_step`. inspect_run also recognizes configuration-derived definitions, and Java Metrics Viewer stores definition JSON without restricting target values. Atari lives is configured as provisional values from all lanes at train, while game statistics are final values at episode_end.

### 6.5 TempoRL Scalars and Trace

Read a variable Actor's limit through `$actor skip_max_length @learn $exp_step` and opt into `50_agent_skip/07_max_length` using the group's configuration keys. The default metric chain does not include it. Full/single/disabled skip return NaN for the recognized key. Single has decision rate and mean length 1, while trace skip_q.[j] still accepts 1..J. To compare window rules, use the existing 13_sample_k_mean, 14_kmax_mean, and 11_loss metrics. See [RFD0104 validation](../../src/core/base/testdata/rfd0104/README.md).

DefaultDQN skip metrics use the `50_agent_skip` group. Selecting `metrics.scalar.@skip` in metrics_scalar.txt records Actor decision_rate, mean length over decision lanes, per-length proportions, and the Q difference between the selected length and j=1, together with Learner loss, mean absolute TD, mean k, mean k_max, and gradient norm before clipping. `skip_length_rate.[j]` uses 1-based indices; an index greater than the declared J fails fast.

Scalar tags may also contain indices. For example, configuration key `metrics.scalar.[50_agent_skip/03_skip_length_rate.[01]]` produces tag `50_agent_skip/03_skip_length_rate.[01]`, retaining the inner closing bracket. Tag indices have two digits, while source-key indices remain `[1]`.

Actor metrics `skip_length_mean`, `skip_length_rate.[j]` and `skip_q_gap` cover decision lanes only and yield NaN on steps without decisions. Recognized keys also return NaN when skip is disabled. The device aggregates the payload and transfers it to the CPU in one batch on first read. The result object also stores the seven Learner metrics and transfers them to the CPU on first access. `17_skip_primary_grad_norm` and `18_skip_primary_clip_ratio` report the pre-clip norm and threshold flag for skip gradients entering the primary network in split mode. Both yield NaN outside split mode. `19_skip_primary_clip_ratio_ema` is the EMA of flag 18 with the default coefficient and is emitted only in split mode. A lane whose continuing action is prohibited by `action_mask` counts as a new decision.

Read evaluation `skip_session_decision_rate`, `skip_session_length_mean`, and `skip_session_length_rate.[j]` through `$eval.[greedy] $actor @session_end`. Actor retains decision counts, selected lengths, and lane-step counts between Sync calls, returning the decision rate, mean length, and per-length proportions. Tags are `21_greedy_decision_rate`, `22_greedy_length_mean`, and `23_greedy_length_rate.[01]` onward, recorded with `runner=train` in training-side coordinates. These are approximate decision-count metrics for sessions with multiple lanes and early termination. GridMaze/LunarLander/DropMerge greedy reward uses `21_eval/09_greedy_reward`; its EMA, episode steps, and maximum steps use `10`–`12`. Atari also uses session name `greedy`, retaining the existing `53_evalg` group and evaluation conditions. See [RFD0103 validation assets](../../src/core/base/testdata/rfd0103/README.md) for numerical examples, shortened Runs, and metric-definition checks.

Evaluation Trace reads a specified lane through `$action_info skip_decision` and `$action_info skip_length`. Length remains the initially selected j during continuation. Each Env's `run.@skip` declares these two columns. Additional `skip_q.[j]` reads the specified lane's Q value for length j: j must be 1..J, out-of-range values are errors, and disabled skip returns NaN. Q columns are not added by default; specify them in the Env or CLI, for example `app.eval_trace_panel.columns.[420] = $action_info skip_q.[1] label:q1`. The first skip-diagnostic read transfers Q values into the same cache, avoiding per-column synchronization. See [RFD0098 validation assets](../../src/core/base/testdata/rfd0098/README.md) for performance, equivalence across four Envs, and learning verification.

### State value metrics

The optional `metrics.scalar.@state_value` setting emits six metrics under `57_agent_state_value/` at each update.

| Tag suffix | Update result key | Value |
|---|---|---|
| 01_loss | state_value_loss | Mean squared error before weighting |
| 02_return_known | state_value_return_known | Fraction of rows in the main Replay batch with a known target |
| 03_mean | state_value_mean | Mean prediction |
| 04_target_mean | state_value_target_mean | Mean scaled target |
| 05_explained_var | state_value_explained_variance | 1 minus the ratio of error variance to target variance |
| 06_grad_norm | state_value_grad_norm | Gradient norm of V before clipping |

Means and variances use only rows in the main Replay batch with known targets. When state value learning is disabled, all six metrics are NaN. If no rows have known targets, the fraction and gradient norm are 0 and the other metrics are NaN. If only one row has a known target or the target variance is 0, only explained variance is NaN. In `merge` mode, the gradients and updates for Q include the contribution from V. Gradient noise is measured using only the Q loss.

## 7. Output and Lifetimes

| Output | Producer | Update/flush boundary |
|---|---|---|
| `metrics.jsonl` | `JsonlBackend` | Appended per scalar/metadata record; finalized by explicit flush |
| `config/*.txt` | `MetricsLogger` | Written per tag when Config is logged; Env uses `env.<Env name>.txt`. On write failure, logs one WARN per kind and tag per Run and continues the Run |
| `json/*.json` | `MetricsLogger` | Overwritten or created per step when JSON metadata is logged. If the individual file write fails, logs one WARN per kind and tag per Run, continues writing to `metrics.jsonl`, and continues the Run |
| `json/eval.[<tag>].session_cancelled.json` | `MetricsLogger` | Records the coordinates, elapsed time, and number of completed episodes when an evaluation session is cooperatively cancelled. Also appended to the Metrics master with `type=json` |
| `videos/<tag>.mkv` | `VideoLogger` | [Runner settings](../../src/apps/runner/src/RunnerApp.cpp) include `app.metrics_logger.video_codec` (default `auto`) and `app.metrics_logger.video_fps` (default `30`). See [defaults](../../src/core/base/include/anet/metrics_logger.hpp) and [codec selection](../../src/core/base/src/metrics_logger.cpp). The logger uses the first frame's width and height and closes at the end of the Run. It skips subsequent images of different dimensions and invalid images (0×0), logging one WARN per tag per Run. The recipient of the ffmpeg exit notification deletes wxProcess. If the owner relinquishes it earlier, it deletes itself on notification |
| `images/<tag>/*.png` | `MetricsLogger` | Created per frame when `use_png_dump=true` |
| `dot/**/*.dot` | `MetricsLogger` | Created per GraphViz event. On write failure, logs one WARN per kind and tag per Run and continues the Run |
| `dot/perception.structure.dot`, `dot/perception.detail.dot` | `DefaultDQNAgent`, `MetricsLogger` | Records the diagrams of the visualization Forwarder at construction. The detailed diagram includes each module's output specs, seed, and configuration values used |
| `<run_name>.log` | `FileLogger` | Periodic timer, warnings and above, explicit flush |
| `stdout.log` / `stderr.log` | `StandardStreamLogger` | Captured process standard streams; explicit flush/stop |

`MetricsLogger` is a process singleton owning the Run directory under the assumption of one active Run per process. `Reset()` releases it at Run end. Preserve application shutdown order so video loggers and wxLog chains are not destroyed while files are in use.

Concrete Env text logs begin with `env.[<Env name>]`, or for a single Env with the lane name that further appends `.[<lane index>]` (for example, `env.[train].[37]: `, `env.[eval_target].[0]: `, `env.[EvalPanel].[0]: `), allowing people to distinguish Train, configured Eval, EvalPanel, and batch lanes. This is the same configuration notation as `run.eval.[<tag>]: ` on evaluation-session lines, and for configured Eval the string inside `[ ]` matches the tag. `SingleDiscreteEnvBase` and `BatchEnvBase` hold protected `anet::log::Logger log`; concrete Envs use `log.info()`, `log.verbose()`, `log.warn()`, and `log.error()`. Do not use `LOG::` directly inside Envs or scatter prefix formatting/`GetName()` concatenation across log lines. Factories, free functions, Runners, Agents, and Views outside Env continue using `LOG::`.

Debug logs use `ANET_LOG_DEBUG_PREFIXED(expr)`, delegating to `ANET_LOG_DEBUG(log.prefix() << expr)` and preserving debugger/level guards, source information, and non-evaluation with `ANET_ENABLE_DEBUG_LOG=0`. Env names are opaque display strings and neither replace nor change `MetricsLogger` tags, JSONL fields, artifact paths, or runner scopes. Views may display them through common Env accessors but must not use them to branch Env behavior or metric identity.

### 7.1 Sparse Scalars and Subscription Information

Sparse known keys without current values return `NaN`; unknown keys return `nullopt`. Suspended or disabled features also retain their known keys and return `NaN`. Observers exclude nonfinite values before EMA updates and before averaging multiple UpdateResults. Later finite values resume normally from the last finite EMA state.

Source key, event, target, interval, runner scope, and eval name are passed to Agent as typed subscriptions from actually attached scalar definitions. Where a metrics row's `interval` is authoritative for expensive measurement cadence, commenting out the definition must stop the computation itself.

### 7.2 Evaluation Session Logs

Configured Eval writes one verbose-level `run.eval.[<tag>]: session start` line and one `run.eval.[<tag>]: session end` line.
The start line is written from the train thread when the evaluation fires, that is, before any wait for the previous background session to complete; the end line is written from the thread that ran the session.
Both lines' learn_step/exp_step are session-start coordinates supplied by Train and correspond to session_end scalars.
The end line's elapsed time runs from before Sync through after SessionEnd notification, in seconds with two decimals; it is not Train's actual background wait time. Nor does it match the time elapsed since the start line.
In background mode, only when blocked waiting for the previous session, one info-level `waiting for previous session` line is written when the wait begins and one `waited for previous session` line after collection; both include the current trigger's learn_step/exp_step.
The completion line's elapsed is actual Train-thread wait time in seconds with two decimals. Neither line appears for foreground execution or shutdown waits; for an exception during the wait, only the wait-start line remains.
When a wait occurs, the lines appear in the order `session start`, `waiting for previous session`, the previous session's `session end`, and `waited for previous session`.
The end line includes mean.episode_return, max.episode_return, mean.episode_steps, and max.episode_steps matching finalized scalars.
For a session lasting at least 30 seconds, the executing thread writes one info-level `session progress completed=<adopted>/<requested> elapsed=... eta=... learn_step=... exp_step=...` line every 30 seconds. As in the end line, elapsed is measured from before Sync; eta estimates the remaining seconds from the time per adopted episode and is `n/a` until at least one episode is adopted. No progress line is written after all episodes are adopted, and sessions shorter than 30 seconds have only start and end lines.
When the exit drain waits, `draining in-flight session on exit` is written; when it switches to cooperative cancellation, `cancelling in-flight session on exit reason=close|config|timeout` is written. When a cancellation completes, the normal `session end` is not written; `session cancelled learn_step=... exp_step=... elapsed=... completed=...` is written instead. The corresponding session scalars are not emitted, and traces of completed episodes are retained.
Abnormal termination does not emit a normal end line. The startup `scheduled` line shows each field by its full key and also records the default `offset` and `warmup_count`.

```text
run.eval.[<tag>]: scheduled (run.eval_schedule.[<tag>].interval=…, run.eval_schedule.[<tag>].offset=…, run.eval_schedule.[<tag>].warmup_count=…, run.eval_schedule.[<tag>].use_background=…, run.eval_schedule.[<tag>].wait_on_exit=…, run.eval.[<tag>].eval_episodes=…, run.eval.[<tag>].eval_batch_size=…)
```
The following tags record general episode length from `mean.episode_steps` and `max.episode_steps` on `$runner`. The unit is calls to the Env's `Step()`.

| Tag | List | Content |
|---|---|---|
| `20_eps/16_train_ep_steps` and `17_train_ep_steps_max` | baseline / full / ppo | Training mean and maximum on the exp step axis |
| `21_eval/05_target_ep_steps` through `08_policy_ep_steps_max` | baseline / full | Session means and maxima for `eval_target` and `eval` |
| `21_eval/11_greedy_ep_steps` and `12_greedy_ep_steps_max` | Env configurations with `[greedy]` evaluation | Session mean and maximum for `[greedy]` |

Both training tags and `05` and `06` have EMA counterparts with the suffix `_ema`.

### 7.3 Image Memory Ownership

TimeHeatMap in Scale mode, Histgram, and SweepedHeatMap draw into pixel storage allocated by wxImage itself. The returned image owns that storage; a copy retains the pixels after the original image and its source are destroyed. An empty TimeHeatMap returns a black 1-by-1 image. If allocation fails, ANET_SYSTEM_ERROR stops processing before pixel access and reports the rendering target and requested width and height.

## 8. Profiling and Performance Considerations

- Use `ANET_PROFILE_FUNC()` for whole functions and `ANET_PROFILE_SCOPE(phase)` for ordinary phases.
- Switch consecutive phases with `ANET_PROFILE_SCOPE_NEXT(...)` to compare within the same visible lifetime.
- Use `ANET_PROFILE_SCOPE_FULL` only when automatic names do not represent the logical operation, such as callbacks or asynchronous workers.
- Expensive Probes, image rendering, GraphViz, and CPU transfers with `interval=1` directly affect training throughput.
- EMA, clipping, and thinning control display/storage volume but do not have the same meaning as original data. Retain configuration for analysis.
- Separate periodic text-log flushing from GUI FPS. Do not increase I/O frequency by flushing metrics/stdout on the same timer.

## 9. Tests and Extension Checks

See the [RFD0127 validation assets](../../src/core/base/testdata/rfd0127/README.md) for intrinsic scoring, synchronization, suspension, and learning invariance.

The fixed-pixel and ownership regression tests are in `heat_map_test.cpp`. Successful rendering alone does not verify allocator compatibility or allocation failure handling; use the [image memory verification materials](../../src/core/base/testdata/rfd0115/README.md) to exercise the actual wxWidgets boundary.

- See the [RFD0170 validation assets](../../src/core/base/testdata/rfd0170/README.md) for nn_trace acceptance checks.

- [RFD0094 validation resources](../../src/core/base/testdata/rfd0094/README.md): columns, timing, diagnostics, playback, snapshots, and numerical equivalence across five configurations.

When changing Observers or output formats, check the following:

1. Event, runner scope, step axis, and target combinations are explicit.
2. Callbacks add no unnecessary clones, device synchronization, or I/O.
3. A tag's type and step axis do not change during a Run.
4. Background exceptions and shutdown waits are preserved.
5. Existing `metrics.jsonl` readers and Metrics Viewer can safely ignore or interpret new records.
6. No file handles, timers, or ffmpeg processes remain after Run close.

Main regression tests belong in [observers_test.cpp](../../src/core/base/src/observers_test.cpp), [metrics_logger_test.cpp](../../src/core/base/src/metrics_logger_test.cpp), [log_test.cpp](../../src/core/base/src/log_test.cpp), and [episode_end_test.cpp](../../src/core/base/src/episode_end_test.cpp).

See [RFD0158 validation assets](../../src/core/base/testdata/rfd0158/README.md) for evaluation firing sequences, configuration migration, and a short Run.

## 10. Related Documents

- [Run Execution User Guide](020_user_guide_run.en.md)
- [Run Analysis User Guide](030_user_guide_analysis.en.md)
- [Runtime Infrastructure and Configuration](100_runtime_and_configuration.en.md)
- [Agents and Learning](110_agents_and_learning.en.md)
- [Environments](120_environments.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [Applications and Tools](160_applications_and_tools.en.md)
- [DQN Agents](200_dqn_agents.en.md)
- [DropMerge Optuna Guide](optuna.md)


### ADR

- [ADR 0028 Bucket-crossing intervals](../adr/0028-interval-fires-on-bucket-crossing.md) — §6.1
- [ADR 0029 Analysis metadata emitted by Runner](../adr/0029-analysis-metadata-emitted-by-runner.md) — §6.1
- [ADR 0034 Evaluation session aggregation](../adr/0034-eval-session-aggregation-in-batchenv-decorator.md) — §6.2
- [ADR 0037 Trace channel and SessionEndEvent](../adr/0037-metrics-trace-channel-and-session-end-event.md) — §6.2
- [ADR 0043 Episode length in SHARED scope](../adr/0043-episode-steps-shared-scope-is-step-count.md) — §5.1
- [ADR 0047 Mirror Eval trace subscriptions and row timestamps](../adr/0047-mirror-eval-instance-subscribes-dormant-trace-and-trace-rows-carry-timestamp.md) — §6.2 (trace row timestamps are pending implementation)
- [ADR 0055 Keyed forward captures](../adr/0055-forward-capture-request-keyed-carries-module-diagnostics.md) — §5.4
- [ADR 0060 Step results and events for transition values](../adr/0060-transition-results-travel-in-step-result-and-event-decides-provisional-or-final.md) — §6.4
- [ADR 0070 Evaluation schedule warm-up and offset](../adr/0070-eval-schedule-skips-warmup-fires-by-default-and-shifts-with-offset.md) — §6.1
- [ADR 0071 WARN and unread config keys](../adr/0071-warn-means-user-must-fix-and-unread-config-leaves-are-detected.md) — §6
- [ADR 0072 Per-call action-selection inputs](../adr/0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md) — §5.4
