<!-- translated-from: 135_forwarder_and_perception.jp.md blob:1d0cc25b29c3283d9e61e17f72cfaa7415c52aad date:2026-12-28 progress:done -->
# Forwarder and Perception

> Primary focus: Forwarder construction and execution, observation flow in DefaultDQN, and ownership of history.

## 1. Introduction

### 1.1 Purpose

This document follows how a configured sequence of modules builds a Forwarder and how DefaultDQN turns observations into Frames and Perceptions for the Q Network. It traces both data and ownership when recent observations are stacked for action selection and stored Frames are stacked again for learning.

### 1.2 Audience

- Developers changing DefaultDQN observations, history, or its boundary with ReplayBuffer
- Developers adding Forwarder modules or configuration and checking shape, dtype, and device consistency

### 1.3 Scope

See [Agents and learning](110_agents_and_learning.en.md) for Agent, Actor, and Learner contracts, [Neural networks](130_neural_networks.en.md) for Network inputs and execution, [ReplayBuffer](150_replay_buffer.en.md) for storage, sampling, and retrieval, and [DQN agents](200_dqn_agents.en.md) for policies, updates, and TempoRL.

In production, [DefaultDQNAgent](../../src/algo/dqn/src/default_dqn_agent.cpp) calls `BuildForwarder` for experience intake, visualization, and Actors, and [dqn::Learner](../../src/algo/dqn/src/dqn_learner.cpp) calls it for Sample. The Learner reuses its Sample Forwarder for training, replay-fit diagnostics, and plasticity, policy churn, Noisy, and attention entropy probes using `SampleProbeObservation`.

[RainbowAgent](../../src/algo/dqn/src/rainbow_agent.cpp) supplies neither a Perception Forwarder to the Actor nor construction information to the Learner. The Actor moves observations to its device and the Learner uses the observations in the Sample. MuZero, ImageCls and [PPO](../../src/algo/ppo/src/ppo_network_model.cpp) also bypass this Builder. PPO adds a stack axis of length 1 to each observation key itself. The `Network` used by these Agents implements the common `Forwarder` interface. DefaultDQN's RND selects observations directly from experience. The [RND implementation](../../src/core/base/src/intrinsic_rnd.cpp) converts and normalizes byte observations.

## 2. Basic concepts and external contracts

### 2.1 Forwarders and requests

`Forward` on `Forwarder` transforms a `TensorDict`. Network implements the same interface. During synchronous calls, `ForwardCapture` exposes values supported by the implementation. See [Network forward capture](130_neural_networks.en.md#76-forward-capture-and-partial-forward).

| ForwardKind | Input | Output |
|---|---|---|
| `FrameWithStatsUpdate` | Batch of single rows of current or next observations | Frame retaining some or all Env observation keys with unchanged values, with normalization statistics updated as needed |
| `PerceptionFromSeries` | Bundle assembled by the Actor, ReplayBuffer or visualization path | Perception for the Q Network |

`ForwarderBuilder::BuildForwarder` takes the request, single-row observation specs and specs of columns read only on demand. For `PerceptionFromSeries` it queries each module's ranges through `GetRequiredSeries`. All modules receive the same single-row specs. The Builder groups ranges by bundle name, then derives each module's input specs in order from the bundle specs. The resulting `SpecForwarder` reports the result through `GetInputSpecs`, `GetOutputSpecs` and `GetRequiredSeries`. See [ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md).

### 2.2 Observation specs

In [TensorSpec](../../src/core/base/include/anet/common.hpp), `shape` excludes the batch axis. `ToJson` writes the value scale and presence of a stack axis as `scale` and `stack_axis`. [ADR 0085](../adr/0085-tensorspec-carries-value-scale-and-stack-axis-attributes.md)

| Attribute | Meaning |
|---|---|
| `scale = Scaled` | The producer or normalization determines the scale. This includes byte images and discrete indices. |
| `scale = Unscaled` | A continuous value whose scale should be normalized. Invalid for integer dtypes and discrete keys. |
| `has_stack_axis = true` | The leading non-batch axis is a stack axis. Each position represents one row of the series. |

### 2.3 Frames, Perceptions, and episode-start flags

A Frame is one row combining the Env observation keys retained by the Agent with information the Agent adds. The start marker `BatchState::episode_start` indicates that the observation is the first of the episode on that lane and accompanies the write to the series store.

A bundle is a `TensorDict` containing the reference observation and values from the requested ranges. Values requested by range have shape `[B, S, *frame_shape]` and retain the stack axis even for `S=1`. Observation keys unused as range names retain their reference values. The Forwarder converts the bundle into Perception. The caller adds IQN's `taus` when invoking the Network. See [LaneTimeTensorStore](155_lane_time_tensor_store.en.md).

## 3. Components

| Component | Responsibility |
|---|---|
| `ForwarderBuilder` | Holds modules in configuration order and constructs an executable instance per request |
| `ForwarderModuleFactory`, `ForwarderModule` | Build modules from configuration and supply required ranges and executable instances |
| `SpecForwarder`, `BuiltForwarder` | Hold input and output declarations and required ranges. Transform data and specs in configuration order |
| `DefaultDQNAgent`, `Actor`, `Learner` | The Agent handles ingestion and visualization. The Actor owns the action-selection Forwarder and the Learner owns the Sample Forwarder |
| `LaneTimeTensorStore`, `ReplayBuffer` | The Actor and ReplayBuffer each own a series store. ReplayBuffer also draws training samples and retrieves bundles |

## 4. Code map

| Role | Files |
|---|---|
| Public Forwarder interface, module registration, and requests | [forwarder.hpp](../../src/core/base/include/anet/forwarder.hpp) |
| Builder, diagrams, standard modules and their Forwarders | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) |
| Observation specs, JSON, and episode-start flags | [common.hpp](../../src/core/base/include/anet/common.hpp), [common.cpp](../../src/core/base/src/common.cpp), [rl.hpp](../../src/core/base/include/anet/rl.hpp), [env.cpp](../../src/core/base/src/env.cpp) |
| Per-lane series store | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp), [tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |
| Normalization and statistics | [scaler.hpp](../../src/core/base/include/anet/scaler.hpp), [scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) |
| Agent assembly, experience intake, and visualization | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp), [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) |
| Action selection and use by the Learner | [dqn_actor.hpp](../../src/algo/dqn/src/dqn_actor.hpp), [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp), [dqn_learner.hpp](../../src/algo/dqn/src/dqn_learner.hpp), [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) |
| Public ReplayBuffer contracts, prefetch, storage, and extraction | [rl.hpp](../../src/core/base/include/anet/rl.hpp), [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp), [replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp), [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| Network and state sweep callers | [nn.hpp](../../src/core/base/include/anet/nn.hpp), [SweepedHeatMapObserver::Render](../../src/core/base/src/observers.cpp) |
| Core, Replay, and DQN tests | [forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp), [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp), [dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp), [dqn_learner_test.cpp](../../src/algo/dqn/src/dqn_learner_test.cpp) |
| Baseline profile and configuration examples | [agent.txt](../../apps/runner/config/agent.txt), [GridMaze.txt](../../apps/runner/config/GridMaze.txt), [LunarLander.txt](../../apps/runner/config/LunarLander.txt) |

### 4.1 Standard modules

| Type | Behavior |
|---|---|
| `FrameStack` | Requests `count` rows ending at the reference point for each selected key. Repeats the first row for earlier positions and passes bundle values through during Forward |
| `PrevAction` | Requests the `count` rows preceding the reference point from the discrete action column as `prev_action`. Pads positions before the start with −1 |
| `Series` | Requests a relative range of observations or discrete actions under a specified bundle name. Passes bundle values through during Forward |
| `Normalize` | `none` passes values through, `constant` uses constants and `running` uses observation statistics. Applies to continuous floating-point values marked `Unscaled` |
| `DropKeys` | Removes the specified keys from intake data and specs. For Perception, removes only the specified keys still present |
| `SetSpec` | Changes the declarations of `scale`, `min_values`, `max_values` and `labels` for selected uses and keys without modifying values |

`SetSpec` validates attributes against the single-row shape. Supply one range value shared by all elements or one per element in a row. For `Vector` specify labels for all elements. For `Grid` and `Sequence` specify one per position along the first dimension of a row.

## 5. Static structure

```mermaid
flowchart LR
    A[DefaultDQNAgent] --> B[ForwarderBuilder]
    B --> M[ForwarderModule]
    B --> F[SpecForwarder]
    C[Actor] --> F
    L[Learner] --> F
    L --> R[ReplayBuffer]
    C --> H[Actor の系列ストア]
    R --> S[Replay の系列ストア]
```

## 6. Processing flows

### 6.1 Construction

The Agent builds the intake Forwarder from the Env observation specs. The output must retain at least one key and cannot introduce unknown keys or change shapes or dtypes. Frame specs use the Env declarations for retained keys and ignore changes made by `SetSpec` during intake. If keys are excluded, an INFO message lists them and their total bytes per row. The Agent builds the visualization Forwarder from Frame specs. It also builds a trial action-selection Forwarder, checks its inputs against the bundle specs derived from the ranges and checks its outputs against the visualization outputs. The latter define the Q Network input.

The [DefaultDQN Learner](../../src/algo/dqn/src/dqn_learner.cpp) builds the Sample Forwarder from Frame specs and checks its outputs against the [visualization output specs](../../src/algo/dqn/src/default_dqn_agent.cpp). It does this even with `learner.enabled=false`, skipping ReplayBuffer construction and the corresponding input check.

For training, it builds ReplayBuffer with the Frame specs and requested ranges. With top episode memory enabled, `EpisodeCapturingReplayBuffer` wraps the regular replay and `MixedReplayBuffer` combines it with the memory replay. The Learner checks the primary specs returned by [`GetSampleObsSpecs`](../../src/core/base/src/replay_buffer_impl.cpp) against the Sample Forwarder's input specs.

### 6.2 Action selection

On the first call, the DefaultDQN Actor checks the supplied observations against the Env specs. It reports missing required keys by name and accepts the absence of keys that `NeedsObservation` marked as optional. It checks row count, shape and dtype for supplied keys. On every call it transfers only the Frame keys to its compute device. When using history, the Actor writes a full set of lanes to its series store, with observations on its compute device and start markers on the CPU. An Actor activated partway through an episode starts its history at the first observation it receives. It takes a bundle relative to the latest row. For a stack of four starting at A followed by B, that lane's bundles are `[A,A,A,A]` and `[A,A,A,B]`. The policy runs after the Forwarder processes the bundle.

If the action column is requested, the new row initially records −1. After policy selection, skip and forced actions, the Actor writes the action index returned to the Env into that row. If action 2 executes on the first step, the next step's `prev_action` ends in 2.

### 6.3 Experience intake

An intake `SpecForwarder` declares which values it reads with `ReadsInput(key)` and whether its input updates state with `UpdatesStateFromInput()`. Both default to `true`. Each stage considers only the keys that reach it. Pass-through, `SetSpec` and `DropKeys` read no values and update no state. For example, a key selected for normalization before being dropped is still required.

The Agent passes current and next observations to `FrameWithStatsUpdate` to update statistics. ReplayBuffer stores Frames, actions, info and start markers. Keys removed by `DropKeys` are omitted from storage. With `active`, only active rows update statistics. Current and next observations sent to ReplayBuffer retain only Frame keys across all rows. This request collects no ranges.

### 6.4 Sample

ReplayBuffer builds bundles at the sampled position and n steps ahead. TempoRL also builds one at the skip window endpoint. The Learner applies the same Sample Forwarder to these bundles on its device. Training probes use current observations sampled uniformly without replacement.

At every reference point the previous action sequence ends one row earlier. A terminal observation saved by truncation or replacement therefore retrieves the last executed action. If the reference point is the start of the next episode after a true termination, `prev_action` is padded with −1.

### 6.5 Visualization

The Agent moves only the Frame keys of the observation to its compute device and uses `MakeStartSeries` to build a start-of-episode bundle. Every `PrevAction` position contains −1. The Network receives the Forwarder output for visualization. The Run's `dot/` directory contains `perception.structure.dot` and `perception.detail.dot`.

DefaultDQN's evaluation function borrows its inputs for the duration of the call. Keep them alive and do not mutate them through any alias. The function retains the transfer sources so that CPU inputs can be reused immediately on normal return or after a recoverable exception. Reading outputs on the CPU still requires completion of the computation and the copy back.

## 7. Configuration, lifetime, errors, and performance

### 7.1 Configuration keys

| Configuration key | Values and defaults |
|---|---|
| `perception.structure` | Use a sequence such as `stack > norm`. Empty in code and `stack > norm` in the shipped configuration |
| `perception.block.[name].type` | Module type |
| `perception.block.[stack].count` | At least 1. Defaults to 1 in code and 4 in the shipped configuration |
| `perception.block.[stack].keys.mode` | `all` selects all Frame keys and `listed` selects explicit keys. Defaults to `all` |
| `perception.block.[stack].keys.listed.names` | Specify at least one existing Frame key for `listed` |

Other modules also use settings under `perception.block.[name]`.

| Module | Relative keys |
|---|---|
| `PrevAction` | `count` is at least 1 and defaults to 1. The bundle name is `prev_action` |
| `Series` | Requires `input_key`, `first`, `last`, `output_key` and `fill.mode`. `last` must be at most 0 for observations and at most −1 for actions. Pad observations before the start with `repeat_first` or `constant`. Specify `constant` for actions. Set the constant in `fill.constant.value` |
| `Normalize` | `mode = none` skips normalization. `constant` normalizes with the specified mean and standard deviation, and `running` with statistics updated from observations. The code default is `running`. The shipped baseline profile uses `none`. |
| `Normalize` constants | `constant.mean`, `constant.std`, `constant.use_clipping`, `constant.clip_range`. Supplied means and standard deviations must match the number of elements in one frame for each key. |
| `Normalize` observation statistics | [Defaults](../../src/core/base/src/forwarder.cpp) are `running.use_clipping = true`, `running.clip_range = 10`, `running.use_centering = false`, `running.epsilon = 1`, `running.use_robust_update = true`, `running.robust_warmup_count = 200`, `running.robust_std_threshold = 5` and `running.post_process_threshold = 10`. `running.post_process_type` (default `1`) selects the post-normalization transform. `0` leaves values unchanged, `1` applies sign-preserving logarithmic compression (SymLog), `2` uses tanh and `3` uses Softsign to limit large values. |
| `DropKeys`, `SetSpec` | `keys` lists the keys to process. |
| `SetSpec` scale | `scale` inherits the input's scale attribute with `keep`, declares the key as adjusted with `Scaled`, and declares it as a continuous value to normalize with `Unscaled`. |
| `SetSpec` ranges and labels | `min_values.mode`, `max_values.mode`, and `labels.mode` each inherit the input's attribute with `keep` and replace it with the specified value with `set`. Supply replacement values through `min_values.set.values`, `max_values.set.values`, or `labels.set.names`. |
| `SetSpec` target kinds | `forward_kinds.mode` applies to all ForwardKinds with `all`. In `listed` mode, `forward_kinds.listed.names` specifies the ForwardKinds to process. |

For [observation normalization diagnostics](../../src/core/base/include/anet/scaler.hpp), the [Builder](../../src/core/base/src/forwarder.cpp) queries modules in order and uses only the first one that returns a value. When a module handles several observation keys, the [dictionary normalizer](../../src/core/base/src/scaler_impl.cpp) averages the per-key scalars excluding NaNs. All NaNs yield 0. An empty key set or a missing value for any key makes the result unavailable.

| Key | Meaning in `running` |
|---|---|
| `obs_norm.count` | Samples included in the statistics |
| `obs_norm.mean_mean`, `obs_norm.std_mean` | The first averages the element-wise means. The second averages the [element-wise standard deviations plus `epsilon`](../../src/core/base/src/scaler_impl.hpp). With the default `epsilon = 1`, zero-variance elements count as 1 |
| `obs_norm.clip_ratio` | Fraction of elements clipped at the most recent measurement |
| `obs_norm.robust_outlier_ratio` | Fraction of elements above the [outlier threshold](../../src/core/base/src/scaler_impl.cpp). Statistics exclude the entire row containing such an element. The fraction is 0 during warmup. After warmup a batch with no outliers leaves the previously recorded fraction unchanged |
| `obs_norm.mean`, `obs_norm.std` | Tensors of element-wise means and `sqrt(variance) + epsilon` returned by the [single-tensor normalizer](../../src/core/base/src/scaler_impl.cpp). The dictionary normalizer forwards neither |

The [shipped configuration](../../apps/runner/config/metrics_scalar.txt) records the five scalars above.

### 7.2 Ownership and lifetime

Training and evaluation Actors have separate series stores. Each retains the maximum lookback plus the latest row. ReplayBuffer also uses this range as a sampling margin. With [top episode memory](216_top_episode_memory.en.md) the [Learner](../../src/algo/dqn/src/dqn_learner.cpp) uses identical ranges for regular and memory replay. The Sample specs are [checked for agreement when mixed](../../src/core/base/src/replay_buffer_impl.cpp).

A `running` `Normalize` module creates statistics for the single-frame shape of each selected incoming key when building the first intake Forwarder. The module and every Forwarder processing that key hold shared references to the same `ObservationNormalizer`. Intake writes statistics. Training, probes, visualization, and training and evaluation Actors read them. With `DropKeys` before `Normalize`, excluded keys have no statistics. With the reverse order, intake updates statistics for eligible keys even if Perception never uses them. A `constant` normalizer is created per request. Statistics and diagnostics obtained through the Builder use the intake normalizer. Agent checkpoints omit Perception history and normalizer state. The Agent holds an exclusive lock for intake and learning updates. Visualization builds Perception under a shared lock. Actors produce action-selection Perception before taking the shared Network lock.

### 7.3 Construction checks and errors

The Builder checks module types, unread keys in selected blocks, request kinds and input specs. Definitions of blocks that `structure` does not select are [treated as inventory](../../src/core/base/src/forwarder.cpp) without errors or warnings. Duplicate range names merge only if column, relative positions and padding all agree. Any mismatch raises an error. `RequireSameSpecs` compares the specified range attributes directly. The Actor also checks input shapes and dtypes on the first history write. `DropKeys` rejects unknown keys when building the intake Forwarder. Both requests reject removal of all keys. Perception construction fails if `Series`, an explicit `FrameStack` list or `SetSpec` refers to an excluded key. An intake-only `SetSpec` can reference it before `DropKeys`.

### 7.4 Devices, dtypes, and performance

The Actor moves only the Frame keys of the latest observation to its device and reads start markers on the CPU. DefaultDQN stores replay data on the CPU. When prefetch is enabled, the prefetch path transfers the Sample. Normalization broadcasts single-row statistics along the stack axis on the input device.

## 8. Tests and extension checks

[forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp) checks registration, both request kinds, range and bundle shapes, statistics, configuration errors and diagrams. [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) checks sampled positions and window endpoints. [dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp) exercises actual Actor, Learner and visualization paths.

[scaler_test.cpp](../../src/core/base/src/scaler_test.cpp) checks normalization and [tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp) covers per-lane history and slicing. Tests tagged `[forwarder]` also cover [common Env specs](../../src/core/base/src/env_test.cpp), observations and transitions for [CartPole](../../src/env/cartpole/src/CartPoleEnv_test.cpp), [LunarLander](../../src/env/lunarlander/src/LunarLanderEnv_test.cpp), [GridMaze](../../src/env/gridmaze/src/GridMazeEnv_test.cpp), [DropMerge](../../src/env/dropmerge/src/DropMergeEnv_test.cpp) and [Atari](../../src/env/atari/src/AtariEnv_test.cpp), and [Network inputs and outputs](../../src/core/base/src/nn_test.cpp).

See [RFD0072 validation assets](../../src/core/base/testdata/rfd0072/README.md) for fixed-input comparisons and [RFD0097 validation assets](../../src/core/base/testdata/rfd0097/README.md) for Run comparisons.

## 9. Related documents

- [110 Agents and Learning](110_agents_and_learning.en.md)
- [130 Neural Networks](130_neural_networks.en.md)
- [150 ReplayBuffer](150_replay_buffer.en.md)
- [155 LaneTimeTensorStore](155_lane_time_tensor_store.en.md)
- [200 DQN Agents](200_dqn_agents.en.md)
