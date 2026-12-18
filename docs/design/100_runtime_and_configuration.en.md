<!-- translated-from: 100_runtime_and_configuration.jp.md blob:9f6632f510eb5736c350168fb29d07bbfdd8b078 date:2026-12-13 progress:done -->
# Runtime Infrastructure and Configuration

> Primary perspective: function (runtime infrastructure and configuration, with internal processing stages in chronological order)

## 1. Introduction

### 1.1 Purpose

This document explains the runtime infrastructure that constructs Envs, Agents, Runners, and Observers from configuration and starts and stops a Run.
It maps configuration resolution order, object ownership, and differences between Serial/Pipeline/Eval Runners to the code.

### 1.2 Audience

- Framework developers modifying Config, RunManager, or Runner
- Agent and Env developers checking Run construction order and lifetimes
- Reviewers of concurrency, evaluation, and shutdown

### 1.3 Scope

This document covers current `ConfigData`, `ConfigManager`, the private deep module `ConfigResolver`, `RunManager`, the Runner family, and `RunnerThread`.
See the [Run Execution Guide](020_user_guide_run.en.md) for GUI operations and [Observability](140_observability.en.md) for Events and Observers.

## 2. Basic Concepts and External Contracts

### 2.1 Configuration Resolution

Configuration is collected into `ConfigData`, which holds string key/value pairs.

1. `Properties` reads the shared main config and `$include` targets. Each line is split at the first `=`, removing an immediately preceding `?` as the default-key operator. For duplicate keys, `=` takes precedence over `?=`; later assignments win only at equal strength. Whitespace is removed from keys, and a single `:` is normalized to `.`. Multiple colons or empty segments fail fast. The old `foo: bar` syntax, where `:` separated key and value, is abolished; lines without `=` are skipped.
2. In workspace mode, Runner injects `app.runs_dir=<workspace>/runs`, then overlays the workspace's `config/_main.txt` with later values winning. Workspace includes fall back to the shared config directory.
3. `ConfigResolver` incorporates CLI assignments into resolution input and expands `run.$` before ordinary selections. Run terms supply values to the root from left to right, with later values winning and CLI assignments to the same key taking further precedence. `Env.$ = @base` inside a Run uses the destination root as its definition site.
4. Each configuration is assembled in this order: `?=` default keys, the base from the whole `.$`, nested partial `.$` selections, and direct explicit assignments. Line order between different keys does not change this precedence. Final selection values are merged left to right as differences, retaining keys absent from the right. Keys are not removed based on whether they were inherited or directly assigned.
5. Later changes, added keys, Run assignments, and CLI assignments to a source reach inheritors as part of that source's own final values. Dependency resolution order and override precedence are separate. CLI changes to a parent alter the parent's final values but do not unconditionally override a child's own explicit assignments.
6. Activate required profile definitions and validate dependencies at their definition sites. Unselected inner profiles remain dormant inventory. Undefined profiles, catalog items or their parts, self-supply, actual cycles, and selection depth above 10 fail fast. Empty ordinary prefixes are allowed regardless of name.
7. Expand `${full.key}` one level into final values. Undefined, chained, or unresolved value references fail fast. Return `ConfigData` excluding `.$` and definitions containing `@` segments, along with resolution JSON; each `Config` then reads typed fields. The workspace's final `app.runs_dir` must exactly match the injected string.
8. Runner saves effective configuration to `config/config_data.txt` and passes the structured resolution record to `MetricsLogger::Log("config_resolution", json)`. It is saved in `json/config_resolution.json` with a `type` / `tag` / `data` envelope, and the same record is written to the Metrics master.

Copies of the same effective configuration returned by `ConfigManager` share read records. `ConfigData::Read` / `Get` and typed `Config` reads mark existing original full keys as read. `Has` and `Map` scans do not. Splitting catalog entries into relative keys preserves their sources and propagates actual reads to the original keys. Original keys overridden by more local definitions count as consumed.

A closed-schema reader creates a fresh read scope with `CreateReadScope()` and rejects unread config keys with `RequireAllKeysRead()`. Prior reads by another reader or copy do not replace this validation. Reads propagate to the original keys. Read and inventory records support updates from multiple threads.

For readers using full keys, `CreateReadScope(prefix)` selects only that prefix. `Config::MakeReadScope` combines full keys from both default and override prefixes, preserving ordinary typed reads and configuration records. When the override prefix is empty, the reader skips the override when reading a value, checking whether a value exists, or creating a read scope.

`ConfigData` retains the full key that supplied each value when entries are extracted, copied, or placed in a read scope. When merged entries supply the same value slot, the later entry supplies the full key. Updating an existing entry in code preserves its full key. If an entry has no recorded key, the configuration joins its prefix and the relative key. A configuration with no prefix returns the key it received.

When reading a typed field, the reader records the full key that supplied its value. If the value is omitted and the field uses its default, the key points to the default location. The record travels with the typed configuration to the component. Copying the value to another field also copies the corresponding record. For a field that was never read, the component appends ` (not read from config)` to the relative key. Looking up a full key leaves its read status unchanged and is independent of recording the effective configuration.

Ordinary prefixes appearing as sources in input selection declarations are retained as inventory. This includes declarations replaced later, declarations inside unselected Run profiles, injected configuration, additional files, and CLI assignments. Neither a naming pattern nor `?=` alone makes a key inventory.

**`$` supplies the base; partial selections and explicit assignments override it.** Since `A2 > A3` merges each source's completed values as differences, epsilon.end absent from A3 remains from A2. Even a deeply nested partial selection in A2 does not override the same key supplied by A3. Reassigning the same input key retains later-wins behavior: `Env.$ = A3` after `Env.$ = A2` selects only A3.

The convention is **`?=` for base definitions in shared files; in Env-specific files, `?=` only for defaults and generally `=` elsewhere**. The canonical rule is Configuration File Assignment Operators in the Configuration Files rules of [Implementation Review Viewpoints](../quality/impl.md#%E8%A8%AD%E5%AE%9A%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB); see Section 3.6 of the [Run Execution Guide](020_user_guide_run.en.md) for explanations and examples.

Write defaults at the same location with `?=` and intentional explicit assignments with `=`. Do not add a defaults profile at the beginning of the chain. `?=` is prohibited in Run profiles, CLI assignments, and selection declarations `.$`. After adding configuration, use `check_default_leaves.py` to check for `=` remaining in shared bases/defaults and `?=` mixed into Env-specific explicit assignments. Update the checker's classification reasons when changing a setting's role.

Short `@name` resolves at the declaration's definition site. `Env.$ = @a` references Env.@a, and `Env.@a : $ = @b` references Env.@b; using `Other.$ = Env.@a` does not change it to Other.@b. Fully qualified terms are used as written. In explanations and configuration examples, `:` marks an `@` profile boundary; ordinary keys use dots, as in `Env.$`. The `.$` of Common or A2 is an ordinary dependency too; override layers are not identified by counting dots in names. A referenced selection instruction is not rerun at the copy destination.

Resolution JSON has `schema_version` 1. `selections[].key` records the declaration site literally, including `Env.@a.$` and `DefaultDQNAgent.@baseline.actor.[eval].$`. `run.$` comes first, then required dependencies are traversed in input declaration and term order; repeated references to the same definition are not duplicated. `references` records one-level value references in source-key order. `overrides` records `key` / `by` / `from` / `to` only when a final Run assignment changes the same key's final value before applying the Run assignment. Effects of Run changes to selection keys are included in that baseline. An intermediate 4→1→4 is not recorded. `to` is the Run value and may differ from the effective value after CLI assignment to the same key. Check `config_data.txt` for final values.

For example, these three DropMerge lines are all outside the Env-specific default-settings block and therefore use `=`.

```ini
DefaultDQNAgent.net.branch.[value_stream].structure = HeadFC1024 > SiLU
DefaultDQNAgent.net.branch.[vector_feature].structure = Embed5846_v2
app.run_name = run_{t}_dm_iqn-k32-n32-m32
```

Run and CLI assignments to the target key override explicit `=` assignments too. A CLI assignment to a selection key, however, replaces only the chain. A base definition using `?=` becomes an ordinary value after being resolved in its source and inherited; values on the right of `>` override those on the left.

Internally, the resolver activates required definitions and determines key sets, selects value suppliers in concrete owner/term order, and evaluates dependencies with explicit assignments taking precedence. Cycle/depth validation is separate from value caching, so declaration order or caching cannot change the depth-10 decision. See [RFD0072](../memo/done/0072_config_selection_final_value_10rfd.md) for contracts and examples and [ADR0042](../adr/0042-config-inheritance-as-differential-base.md) for rationale.

The DefaultDQN, ImageCls, and Rainbow Agent Factories pass `GetTargetAgentClassId() + ".net"` to `NetworkConfig` as the final NN-tree read prefix. Branches, bodies, and outputs are read from Agent-owned subtrees such as `DefaultDQNAgent.net.*`, `ImageClsAgent.net.*`, and `RainbowAgent.net.*`; the block catalog `net.block.[*]` and `net.config_profile` are global shared definitions merged into Agent-local definitions. After constructing both Configs and before constructing NetworkModel, DefaultDQN Factory fails fast unless a branch bind directly includes `taus` when `DefaultDQNAgent.quantile_mode=iqn`, or excludes it for `qr` / `none`. MuZero's actual final trees `net.rep` / `net.dyn` / `net.pred` remain a separate pending structure at the root in RFD0059 Phase 1a.

Explicit `--config` selects a fully self-contained mode, skipping workspace resolution, injection, and overlay in step 2. `--config`, `--workspace`, and `--select-workspace` are mutually exclusive.

`ConfigData::Read` / `Get` use caller-supplied defaults only when a key is absent. Conversion failures for present values fail fast with `ANET_SYSTEM_ERROR` containing the key, raw value, and expected type; they never fall back to defaults. Each default-prefix and override-prefix layer is validated independently, so later overrides cannot hide malformed earlier layers. Typed readers uniformly validate surrounding whitespace, consumption of the entire value, overflow, negative unsigned values, nonfinite values, invalid booleans, and vector tokens. Explicitly empty strings and vectors are valid. Ranges, enums, and combinations are checked by construction-time validators in each Config or reusable configuration type. Structural/bounds validation after combining layers uses the logical key from the Config owner's perspective rather than guessing a physical layer for diagnostics.

#### ProfiledValue Constants and Time-Varying Values

Specify constants as bare values at the root, such as `epsilon = 0.05`. `type` defaults to `constant`.
`linear` changes linearly from `start` to `end` over `steps` steps, and `cosine` connects the same interval smoothly with a cosine curve. `cosine_restart` repeats the cosine curve and multiplies the length of each next cycle by `cycle_mult`. `exponential` approaches `end` from `start` with time constant `time_constant`. When specified at the root, it continues approaching `end` asymptotically.
`phased` evaluates the `phase.[name]` entries listed in the whitespace-separated `phases` in order. Each phase ends after a positive number of `steps`; after the last phase, its final value is held. Specify phase constants with `phase.[name].value`.

Reading configuration and recording it are separate. A bare value inherited under a nonconstant type is retained but is not used for evaluation or typed dumps. Dumps record only the fields referenced by the effective type. To switch back to constant later, also specify the intended bare value explicitly.

### 2.2 Runs and Runners

- A Run combines one construction/execution with its artifacts.
- `RunManager` manages the main Train Env, Agent, Notifier, TrainRunner, and configured Eval Runners.
- `RunManager` determines human-facing BatchEnv names: `train` for main Train, the tag for configured Eval, and the supplied name in `CreateEvalRunner(name, ...)` for dynamic Eval, without reinterpreting it.
- BatchEnv names are unique within a Run by case-sensitive exact matching, owned by a private run-local registry in `RunManager`. Factories, Envs, and Runners hold no uniqueness state.
- `Runner` advances through `DoStep` or `DoUpdateFrame` and updates `StepCounts`. Both accept `MakeActionOptions` with an empty default and pass it unchanged to that step's `Actor::MakeAction`. `DoUpdateFrame` passes the same value to every step in the frame.
- [EvalPanel](../../src/apps/runner/src/EvalPanel.cpp) specifies a manual action with `ForcedActions::ByLane(0, action)`, sets `forced_actions` in `MakeActionOptions` and passes it to [EvalRunner's `DoStep(counts, options)`](../../src/core/base/include/anet/trainer.hpp). See also [forced action validation order](110_agents_and_learning.en.md#22-actor-catalog-and-creation). `RunSession` takes no requests and uses empty options. `RunnerThread` retains the options supplied at construction and passes them to each step. See [Observability](140_observability.en.md#54-nn_trace-requests-and-notifications) for how callers request nn_trace.
- `RunnerStatus` represents uninitialized, running, or completed. GUI pause keeps Runner alive and simply stops RunnerThread from invoking steps.
- `ControlSignal` returned by pre/post callbacks requests continuation within a frame, ending the frame, or stopping Runner.

### 2.3 Runner Types

| Runner | Purpose |
|---|---|
| `SerialTrainRunner` | Executes Action selection, Env Step, Learner updates, and Event notifications sequentially on one thread |
| `PipelineTrainRunner` | Overlaps the previous Experience's Learner update with current Actor/Env processing, one deep |
| `EvalRunner` | Advances evaluation or manual operation using Actor and Env without invoking Learner |

Runner passes the Actor name, spec, device, and seed to Agent in `ActorRequest`. Agent owns clone/network selection and shared-device validation. Dormant evaluation with disabled scheduling neither creates an Actor nor resolves its reference name. EvalPanel uses the referenced tag's Actor through `CreateEvalRunner(name, config_tag)`.

## 3. Component Definitions

| Component | Definition |
|---|---|
| `Properties` | Reads Properties-like files and includes |
| `ConfigManager` | Collects main files, injected values, later-wins overlays, and CLI overrides, then exposes resolver results |
| `ConfigResolver` | Private deep module resolving selections, CLI assignments, and value references from a source map into effective ConfigData and resolution JSON |
| `Config` | Base for reading one component's typed settings using default/override prefixes |
| `RunManager` | Manages seed, Env, Agent, Notifier, and Runner construction and Run-shared objects |
| `RunnerFactory` | Selects `serial` or `pipeline` TrainRunner |
| `RunnerBase` | Shared implementation for Actor, Env, State, step counts, and episode aggregation |
| `TrainRunner` | Training base with Learner and performance metrics |
| `EvalRunner` | Handles Eval Actor synchronization and explicit Actions |
| `RunnerThread` | Iterates Runner in the background and reports exceptions to the application boundary |
| `MasterSeedManager` | Allocates purpose-specific seeds from the Run's master seed |

## 4. Code Map

| Area | Main files |
|---|---|
| Configuration interface | [config.hpp](../../src/core/base/include/anet/config.hpp) |
| Configuration parser/management | [config.cpp](../../src/core/base/src/config.cpp) |
| Configuration resolution | [config_impl.hpp](../../src/core/base/src/config_impl.hpp), [config_impl.cpp](../../src/core/base/src/config_impl.cpp) |
| Runner interfaces/Events | [rl.hpp](../../src/core/base/include/anet/rl.hpp) |
| RunManager/Runners | [trainer.hpp](../../src/core/base/include/anet/trainer.hpp), [trainer.cpp](../../src/core/base/src/trainer.cpp) |
| Seed management | [random.hpp](../../src/core/base/include/anet/random.hpp), [random.cpp](../../src/core/base/src/random.cpp) |
| Thread infrastructure | [thread.hpp](../../src/core/base/include/anet/thread.hpp), [thread.cpp](../../src/core/base/src/thread.cpp) |
| Backend initialization | [init.hpp](../../src/core/base/include/anet/init.hpp), [init.cpp](../../src/core/base/src/init.cpp) |
| Application startup/shutdown | [RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp), [RunnerFrame.cpp](../../src/apps/runner/src/RunnerFrame.cpp) |
| Standard configuration | [apps/runner/config](../../apps/runner/config) |

## 5. Static Structure

```mermaid
classDiagram
direction LR

class ConfigManager
class ConfigResolver
class ConfigData
class RunManager
class ObserverFactory
class BatchEnvBuilder
class Agent
class Notifier
class TrainRunner
class SerialTrainRunner
class PipelineTrainRunner
class EvalRunner
class RunnerThread

ConfigManager *-- ConfigResolver : private
ConfigResolver --> ConfigData : effective map
ConfigManager --> ConfigData
ConfigData ..> RunManager : 構築入力
RunManager *-- BatchEnvBuilder
RunManager *-- Agent
RunManager --> ObserverFactory : 宣言を解析
RunManager --> Notifier : scopeとeventへ購読を接続
RunManager *-- Notifier
RunManager *-- TrainRunner
RunManager o-- EvalRunner
TrainRunner <|-- SerialTrainRunner
TrainRunner <|-- PipelineTrainRunner
RunnerThread --> TrainRunner : stepを反復
```

TrainRunner uses the main Train Env; each EvalRunner gets its own Env and Actor. Agent and Notifier are shared within the Run.

### 5.1 Ownership of Metrics Wiring

During construction, `RunManager` calls `WireMetrics` in trainer.cpp to resolve scopes, log dormant tags once per Run, register Observers by event, write the attached scalar and trace definitions, and notify the Agent of scalar subscriptions. Parsing by `ObserverFactory` and value retrieval/aggregation by Observers remain separate responsibilities. Trace wiring to mirror instances created after construction is outside this mechanism.

See the [RFD0094 validation resources](../../src/core/base/testdata/rfd0094/README.md) for validation procedures in this area.

## 6. Processing Flows

### 6.1 Run Construction

```mermaid
sequenceDiagram
    participant App as RunnerApp
    participant CM as ConfigManager
    participant CR as ConfigResolver
    participant RM as RunManager
    participant EB as BatchEnvBuilder
    participant AF as AgentFactory
    participant RF as RunnerFactory
    participant OF as ObserverFactory

    App->>CM: main config + CLI override
    CM->>CR: source map + CLI override
    CR-->>CM: effective map + resolution JSON
    CM-->>App: ConfigData + resolution JSON
    App->>App: MetricsLogger初期化 / config text・resolution metadata保存
    App->>App: backend / repository初期化
    App->>RM: RunManager(config, reserved_env_names)
    RM->>RM: train・configured Eval tag・アプリが渡す予約 Env 名と eval schedule を一括検証
    RM->>EB: Train BatchEnvを生成
    EB-->>RM: EnvSpec / BatchEnvSpec
    RM->>AF: Agentを生成
    AF-->>RM: Agent
    RM->>RF: TrainRunnerを生成
    RF-->>RM: SerialまたはPipeline Runner
    RM->>OF: activeなeval schedule / metrics Observerを構築
    RM-->>App: 実行可能なRun
```

Type conversion, EnvSpec, device, class ID, Env-name collisions, and Config inconsistencies detected during construction fail before RunnerThread starts. Before constructing the first BatchEnv, RunManager validates the fixed name `train`, every configured Eval tag, and any names reserved by the application. Runner supplies `EvalPanel` as a reserved name. Type-conversion failure follows the contract in [Configuration Resolution](#21-configuration-resolution).

`run.eval.[tag]` defines configured Eval; a definition alone creates nothing. Eval Env, Actor, Observer, and background worker are created only when `interval>0` in `run.eval_schedule.[tag]` periodically drives the same-named definition. Defined tags without schedules or with `interval=0` are dormant: only tag-name/schema validation and reservation occur. Metrics referencing dormant tags report INFO once per tag per Run and skip; references to undeclared tags and schedules targeting undefined tags are errors. For active configured Eval, `RunManager` wraps Env in `EvalSessionEnv`, treating parallel lane count `eval_batch_size` independently from adopted episode count `eval_episodes`. ImageCls requires the standard pair `ImageClsEnv.train.*` and `ImageClsEnv.eval.*`; untagged Eval uses standard Eval configuration, while configured Eval uses a `run.eval.[tag].env.eval.*` overlay.

### 6.2 Serial Train Step

`Learner` performs learning in `UpdateFromBatch()` and returns `BatchUpdateResultList`. Learner does not emit `LearnEvent` itself: `SerialTrainRunner` constructs it from the returned results and notifies `Notifier`. Notifier-to-Observer callbacks execute synchronously on the same RunnerThread.

```mermaid
sequenceDiagram
    participant RT as RunnerThread
    participant R as SerialTrainRunner
    participant A as Actor
    participant E as BatchEnv
    participant L as Learner
    participant N as Notifier
    participant O as Observer

    RT->>R: DoStep(options)
    opt 初回
        R->>E: Reset()
        E-->>R: 初期BatchState
    end
    R->>A: MakeAction(counts, state, options)
    A-->>R: BatchActionInfo
    R->>E: Step(action)
    E-->>R: reward / next_state
    opt 終了したEnvがある
        R->>N: Notify EpisodeEndEvent
        N->>O: OnEpisodeEnd(event)
    end
    R->>L: UpdateFromBatch(BatchExperience)
    L-->>R: BatchUpdateResultList
    opt update_resultsが1件以上
        R->>N: Notify LearnEvent
        N->>O: OnLearn(event)
    end
    R->>N: Notify TrainEvent
    N->>O: OnTrain(event)
    R->>R: StepCountsを更新
    R-->>RT: StepCounts
```

Events contain counts at completion of their corresponding processing; the counters themselves are advanced for the next step after notification.

### 6.3 Pipeline Train Step

`PipelineTrainRunner` clones and retains the previous Experience and submits Learner updates to one dedicated worker.
At the beginning of a later step, it collects completion or exceptions from the submitted update and emits `LearnEvent` and `TrainEvent` on RunnerThread. It then runs Actor inference, submits asynchronous learning for the previous Experience, and performs the current Env Step, including automatic Reset of terminal lanes. Existing notification counts, including those of the first two calls, are preserved, and state is updated from `continue_state`.
Neither Serial nor Pipeline implicitly calls `Actor::Sync()` from a Train step; synchronization requirements and timing belong to the concrete Actor's contract. DefaultDQN Train Actor handles periodic snapshot synchronization within `MakeAction()`; see [DQN Agents](200_dqn_agents.en.md).
Shutdown waits for outstanding learning and collects future exceptions before shutting down Env. It adds no Learn or Train notifications.

`Actor::AttachSyncFollower` attaches a non-owned synchronization follower. A DQN Actor calls `ActorSyncFollower` under the same source read lock used to copy the network, and skips destroyed followers.

```mermaid
sequenceDiagram
    participant RT as RunnerThread
    participant R as PipelineTrainRunner
    participant A as Actor
    participant E as BatchEnv
    participant W as LearnThread
    participant L as Learner
    participant N as Notifier
    participant O as Observer

    loop Pipeline step
        RT->>R: DoStep(options)
        opt 初回
            R->>E: Reset()
            E-->>R: 初期BatchState
        end
        opt 先に投入したlearn futureがある
            R->>W: future.getで完了待ち
            W-->>R: BatchUpdateResultList
            opt result_listが1件以上
                R->>N: Notify LearnEvent
                N->>O: OnLearn(event)
            end
            R->>N: Notify TrainEvent
            N->>O: OnTrain(event)
            R->>R: update_stepとlearn_stepを更新
        end
        Note over R,O: Event通知はRunnerThread上で同期実行
        R->>A: MakeAction(counts, state, options)
        A-->>R: BatchActionInfo
        opt 保持しているExperienceがある
            R->>W: EnqueueFuture(prev experience, prev counts)
        end
        par RunnerThread
            R->>E: Step(action)
            E-->>R: reward / next_state
            opt 終了したEnvがある
                R->>N: Notify EpisodeEndEvent
                N->>O: OnEpisodeEnd(event)
            end
        and LearnThread
            opt Experienceが投入された
                W->>L: UpdateFromBatch(prev counts, prev experience)
                L-->>W: 結果をfutureへ格納
            end
        end
        R->>R: 現在のExperienceを次回用に保存
        R->>R: train, exp, episode countsを更新
        R-->>RT: StepCounts
    end
```

The first step resets Env and submits no Learner update because no Experience is retained yet. In steady state, LearnThread's Learner update overlaps RunnerThread's Env Step, while collecting and notifying learning results is deferred to the beginning of a later `DoStep()`. RunnerThread submits learning only after Actor inference finishes, so Actor inference and Learner updates do not execute concurrently.

### 6.4 Configured Eval Session

`EpisodeEvalObserver` fixes `StepCounts` at trigger time and passes them to `EvalRunner::RunSession()`. After synchronizing Actor, it advances Steps until N adopted episodes complete, notifying adopted EpisodeEnds in group order after the Train notification. Each EpisodeEnd owns that Step result. The decorator accumulates adopted values from results and finally emits one SessionEnd with env_index=-1 and the triggering counts. Cancellation emits no final notification. At a session boundary, continue_state is reused if all groups are fresh. EvalPanel does not use the session decorator and retains step-driven execution, forced actions, and synchronization modes.

## 7. Configuration, Lifetimes, Errors, and Performance

### 7.1 Main Construction Settings

| Key | Meaning |
|---|---|
| `run.seed` | Run master seed. The actual seed for 0 is determined and recorded at runtime |
| `run.train.num_envs` | Main Train BatchEnv lane count |
| `run.train.runner_type` | `serial` performs action selection, Env execution, and training updates in sequence. `pipeline` (the shipped default) trains on the previous experience while advancing the current action selection and Env processing. Case-insensitive; other values stop construction |
| `run.train.actor` | Actor catalog name, default `train` |
| `run.eval_device` | `auto` (default) evaluates on the current GPU when CUDA is available and on the CPU otherwise. `cpu` evaluates on the CPU, `cuda` on the current GPU, and `cuda:N` on GPU number N. See `effective_eval_device` in `json/run.json` for the effective device |
| `run.eval.[tag].*` | Configured Eval RunMode, parallel lane count `eval_batch_size`, adopted count `eval_episodes` (default 1), Env overrides, and Actor name reference |
| `run.eval_schedule.[tag].*` | Required `interval`, learn-step shift `offset` (default `0`), initial suppressed-firing count `warmup_count` (default `1`), `use_background`, and `wait_on_exit` (default `true`) for periodic configured Eval |
| `app.drain_timeout_sec` | Deadline in seconds for the entire background Observer drain. Default 3600; must be a positive integer |
| `env.*` | Env class, workers, device |
| `agent.*` | Agent class, device |
| `backend.*` | libtorch backend settings such as TF32, cuDNN, and determinism |

Use Config classes and each Run's `config/config_data.txt` as the basis for the complete effective-key list. Device settings retain requested values such as `auto`. The effective devices appear in the individual fields of `json/run.json`, `json/env.json`, and `json/agent.json`. Selected profiles and `${}` resolution paths are recorded in `data` within `json/config_resolution.json` or the Metrics master's `config_resolution` record. Resolution is analysis/diagnostic metadata, not input for reloading configuration.

### 7.2 Lifetimes and Shutdown

- Normal application shutdown stops and joins `RunnerThread`; after the checkpoint is saved, `Notifier::Shutdown()` runs background Observers to completion or cooperatively cancels them, completing the drain before `ShutdownRunLogging()` and `MetricsLogger::Reset()`. It then stops Pipeline workers and Env through `TrainRunner::Shutdown()` and releases `RunManager`.
- `Notifier::Shutdown(deadline, mode)` iterates over every Observer list, and each `RunnerScoped*Observer` forwards to its underlying instance. Worker exceptions raised along the way are not caught but rethrown to the application boundary; only the destructor safety net records FATAL without letting the exception escape.
- To avoid racing with new evaluation submissions, a manual close stops and joins the Train thread before querying `WillBlockOnShutdown()`. With Keep running, the same thread resumes in its previous paused state. Reaching the budget cannot be vetoed, so no question is asked.
- Do not use the `RunManager` destructor alone as the worker-stop entry point; preserve application shutdown order.
- `RunnerThread` shares ownership of Runner and releases it after stop/join.
- Pipeline retains the previous Experience's storage until its next asynchronous update completes.
- Process-singleton repositories retain factories, not Run-specific Agents, Envs, or Runners.
- As an exception, ImageCls `ImageDatasetManager` retains per-DatasetKey manifests/caches until process exit. Each Env's Source owns its sampler, RNG, and decode pool.
- The Env-name registry lives only as long as `RunManager`. Names registered after successful construction cannot be reused until that RunManager is destroyed; failed Env construction does not register a name. Another RunManager may reuse the same name.

### 7.3 Errors

Configuration DTOs support `std::optional<T>` for native `ConfigData` value types. A missing key preserves the DTO initial value; an absent initial value also leaves the key out of recorded configuration. Present values delegate to the normal typed reader, preserving default-prefix then override-prefix precedence, validation and recording. Empty or invalid numeric values do not become absence. Wrapping a composite `ConfigReader` is unsupported and rejected at compile time.

- `ConfigData` conversion failures throw; defaults apply only to missing keys. Range, enum, and combination checks belong to each `Config` or reusable configuration type; class IDs are checked during repository resolution.
- Errors, WARNs, and INFO messages identify a configuration value by the full key that supplied it. Closed schemas also report unread config keys by their full keys.
- Requested configuration files that cannot be opened, empty include filenames, and mismatched include brackets stop with `ANET_SYSTEM_ERROR`. Callers check for existence before reading optional auxiliary files.
- Call `WarnUnreadConfigKeys` after RunManager construction and application image registration and panel initialization, before the first step. It excludes read keys and inventory, sorts the remaining keys, and emits their count and `key = value` lines as one WARN. Zero keys produce no notification, and a list does not stop the Run. Owners must read and validate settings needed later by this point or declare suspension with INFO.
- RunnerThread exceptions are passed to the application's exception callback rather than swallowed.
- Pipeline worker exceptions are rethrown on the caller thread when retrieving the future.
- Empty Env names or duplicates within a Run fail fast with `ANET_SYSTEM_ERROR`. A duplicate neither constructs a second Env nor overwrites an existing runner. Diagnostics include the name, existing owner, requesting owner, and uniqueness requirement.
- Shutdown preserves the order of outstanding worker completion and output flushing.

### 7.4 Performance

- Serial is easier to trace; Pipeline can overlap Learner GPU work with Env CPU work.
- Pipeline entails one-step delay, cloning, and future waits; check storage lifetimes and notification counts together.
- Batch size affects the meanings of `train_step_per_sec` and `exp_step_per_sec` differently. Compare using identical settings and step axes.

`run.eval_schedule.[tag].offset` and `warmup_count` use the same integer reader as interval; negative values are rejected before Env construction. They are validated even with `interval=0`, and neither key makes interval optional. `warmup_count` is separate from Learner `update_warmup_steps` (the period for collecting experience before learning starts); it counts firings from the beginning of the evaluation sequence.

## 8. Tests and Extension Checks

- [RFD0117 validation resources](../../src/core/base/testdata/rfd0117/README.md): original-key tracking, closed catalogs, unread config key lists, notifications per Run, and the configurations and stop conditions for normal Runs with zero WARNs.
- The [RFD0194 validation resources](../../src/core/base/testdata/rfd0194/README.md) describe how to inventory the configuration keys in diagnostic messages and compare them with the expected list.

- [RFD0094 validation resources](../../src/core/base/testdata/rfd0094/README.md): columns, timing, diagnostics, playback, snapshots, and numerical equivalence across five configurations.

- [config_test.cpp](../../src/core/base/src/config_test.cpp) covers fail-fast type conversions, defaults for missing keys, structured config, includes, selection, two-phase CLI handling and value references.
- [config_baseline_test.cpp](../../src/core/base/src/config_baseline_test.cpp) checks shipped configurations with `[shipped_config]`, including common defaults, resolution of every Actor reference, Atari protocol presets and consistent RAM metrics across groups. The hidden `[.][rfd0072-baseline]` compares resolution results for fixed shipped inputs. The Tests section of the [implementation review criteria](../quality/impl.md#%E3%83%86%E3%82%B9%E3%83%88) defines what tests that read production configuration may fix as expectations.
- [metrics_logger_test.cpp](../../src/core/base/src/metrics_logger_test.cpp): file/Metrics master output boundaries for config text and JSON resolution metadata
- [trainer_test.cpp](../../src/core/base/src/trainer_test.cpp): delegation of Train clone policy to Agent, prohibition of implicit Pipeline synchronization, and Eval Actor/Agent device consistency
- [episode_end_test.cpp](../../src/core/base/src/episode_end_test.cpp): Runner episode-end notifications and forced actions in Eval
- [init_test.cpp](../../src/core/base/src/init_test.cpp): initialization and backend settings
- [app_util_test.cpp](../../src/core/base/src/app_util_test.cpp): executable root and output paths
- [testdata/rfd0072/README.md](../../src/core/base/testdata/rfd0072/README.md): procedure for the fixed 17-input golden comparison of the configuration resolver and the default-key `?=` audit

Current `trainer_test.cpp` does not broadly cover complete Serial/Pipeline behavior, counts, or shutdown. When changing these areas, add regression tests for matching Serial/Pipeline action/snapshot boundaries, counts for B=1 and multiple lanes, Eval scope, and worker collection on shutdown.

## 9. Related Documents

- [Framework Overview](010_framework_overview.en.md)
- [Run Execution Guide](020_user_guide_run.en.md)
- [Agents and Learning](110_agents_and_learning.en.md)
- [Environments](120_environments.en.md)
- [Observability](140_observability.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [DQN Agents](200_dqn_agents.en.md)
- [Deterministic Algorithms ADR](../adr/0006-deterministic-algorithms.md)
