<!-- translated-from: 135_forwarder_and_perception.jp.md blob:e91931205ad645903069476b1079026a244c061b date:2026-12-09 progress:done -->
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

[RainbowAgent](../../src/algo/dqn/src/rainbow_agent.cpp) supplies neither a Perception Forwarder to its Actor nor construction information to its Learner. Its Actor moves observations to the device and its Learner uses Sample observations. MuZero and ImageCls also omit this Builder. Their Networks implement the shared `Forwarder` interface. DefaultDQN RND selects observations directly from experience and performs byte conversion and normalization in its [own implementation](../../src/core/base/src/intrinsic_rnd.cpp).

## 2. Concepts and external contracts

### 2.1 Forwarders and requests

[Forwarder](../../src/core/base/include/anet/forwarder.hpp) receives a `TensorDict` in `Forward` and returns a transformed `TensorDict`. Network implements the same interface. An optional `ForwardCapture` obtains implementation-defined values during a synchronous call. See [forward capture](130_neural_networks.en.md#76-forward-capture-and-partial-forward).

`ForwarderBuilder` holds modules in configuration order. The caller passes a `ForwarderRequest` and the actual input `TensorSpecMap` to `BuildForwarder`. The request carries a `ForwardKind` (a string alias) and additional `ConfigData`. Module factories tell the Builder which kinds they support. The following kinds and request constructors are defined in `anet::rl`.

| ForwardKind | Input to Forward | Result | Additional request data |
|---|---|---|---|
| `FrameWithStatsUpdate` | Batch of single current or next observations | Statistics update and a Frame for storage | None |
| `PerceptionFromSequence` | Batch of single observations and a start flag per lane | Perception from this Actor's history | Row count, seed, start key, frame count, selected keys |
| `PerceptionFromStack` | Observation stack retrieved by ReplayBuffer | Perception for learning or diagnostics | Frame count, selected keys |
| `PerceptionFromFrame` | Batch of single Frames for visualization | Perception derived from the same Frame | Frame count, selected keys |

A constructed `SpecForwarder` exposes the input and output specs for that request through `GetInputSpecs` and `GetOutputSpecs`. The Builder and modules construct Forwarders. The caller runs the transformation on the returned Forwarder. [ADR 0094](../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md)

### 2.2 Observation specs

In [TensorSpec](../../src/core/base/include/anet/common.hpp), `shape` excludes the batch axis. `ToJson` writes the value scale and presence of a stack axis as `scale` and `stack_axis`. [ADR 0085](../adr/0085-tensorspec-carries-value-scale-and-stack-axis-attributes.md)

| Attribute | Meaning |
|---|---|
| `scale = Scaled` | The producer or normalization determines the scale. This includes byte images and discrete indices. |
| `scale = Unscaled` | A continuous value whose scale should be normalized. Invalid for integer dtypes and discrete keys. |
| `has_stack_axis = true` | The first non-batch dimension is the stack axis, with one Frame at each position. |

### 2.3 Frames, Perceptions, and episode-start flags

A Frame is the observation portion of one experience step stored in ReplayBuffer. In current DefaultDQN it has the Env observation's keys, shapes, and dtypes. A Perception is the processed observation input passed to the Q Network. IQN adds `taus` to the Network input spec, and the Network's caller provides the values.

The start flag marks the first observation of an episode in its lane. The Actor temporarily adds the Env's `BatchState::episode_start` to the observation dictionary as `episode_start`. Each row is a scalar `bool` without a stack axis in the input spec. The actual tensor is `bool[N]` on the CPU. ReplayBuffer reads the flag from the experience's `BatchState` and stores it as metadata for that position.

Selected keys retained in the output Perception have a stack axis. Data is `[B, S, *frame_shape]`, with spec `[S, *frame_shape]` and frames ordered oldest to newest. Stacking adds no axis to unselected keys. A single frame still has `S=1` in Perception. DefaultDQN adds a length-one axis if a selected key lacks one in the sequence's final spec. [ADR 0086](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md), [ADR 0096](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)

## 3. Components

| Component | Responsibility |
|---|---|
| `Forwarder`, `SpecForwarder` | Transform a TensorDict. The latter exposes input and output specs and may provide diagrams. |
| `ForwarderRequest`, `ForwardKind` | Describe the Forwarder's input and product and supply the data required to build it. |
| `ForwarderModuleFactory` | Registers under a configured `type`, declares supported kinds, and creates a module from configuration. |
| `ForwarderBuilder`, `ForwarderModule` | The Builder holds modules in configuration order. Each module builds a Forwarder for the request and the input specs reaching its position. |
| `BuiltForwarder` | Holds the module Forwarders for one request. Passes specs and data through them in the same order and builds diagrams from the order and module names. |
| `ConfiguredForwarder`, `TransformForwarder` | Base class for a module Forwarder's input and output specs and diagram details, and a concrete implementation that transforms data with a function. |
| `SequenceStackForwarder`, `DictFrameStacker` | The Actor-side module Forwarder and the per-device history used to stack frames by lane. |
| `CompletedPerception` | An optional DefaultDQN Forwarder that adds a missing output stack axis and, for Actors, removes the start flag if it remains in the spec. |
| `DefaultDQNAgent`, `Actor`, `Learner` | The Agent owns the sequence and Agent-wide stacking settings. The Actor owns its action-selection Forwarder, and the Learner owns its Sample Forwarder. |
| `ReplayBuffer`, `Network` | ReplayBuffer stores Frames and history boundaries and constructs Sample stacks. The Network consumes Perception and returns Q values and other outputs. |

## 4. Code map

| Role | Files |
|---|---|
| Public Forwarder interface, module registration, and requests | [forwarder.hpp](../../src/core/base/include/anet/forwarder.hpp) |
| Builder, diagrams, standard modules and their Forwarders | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) |
| Observation specs, JSON, and episode-start flags | [common.hpp](../../src/core/base/include/anet/common.hpp), [common.cpp](../../src/core/base/src/common.cpp), [rl.hpp](../../src/core/base/include/anet/rl.hpp), [env.cpp](../../src/core/base/src/env.cpp) |
| Per-lane ring buffer | [stacker.hpp](../../src/core/base/include/anet/stacker.hpp), [stacker.cpp](../../src/core/base/src/stacker.cpp) |
| Normalization and statistics | [scaler.hpp](../../src/core/base/include/anet/scaler.hpp), [scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) |
| Agent assembly, experience intake, and visualization | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp), [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) |
| Action selection and use by the Learner | [dqn_actor.hpp](../../src/algo/dqn/src/dqn_actor.hpp), [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp), [dqn_learner.hpp](../../src/algo/dqn/src/dqn_learner.hpp), [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) |
| Public ReplayBuffer contracts, prefetch, storage, and extraction | [rl.hpp](../../src/core/base/include/anet/rl.hpp), [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp), [replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp), [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| Network and the state sweep caller | [nn.hpp](../../src/core/base/include/anet/nn.hpp), [HeatMapPanel.cpp](../../src/apps/runner/src/HeatMapPanel.cpp) |
| Core, Replay, and DQN tests | [forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp), [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp), [dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp), [dqn_learner_test.cpp](../../src/algo/dqn/src/dqn_learner_test.cpp) |
| Baseline profile and configuration examples | [agent.txt](../../apps/runner/config/agent.txt), [GridMaze.txt](../../apps/runner/config/GridMaze.txt), [LunarLander.txt](../../apps/runner/config/LunarLander.txt) |

### 4.1 Standard modules

| Type | Behavior |
|---|---|
| `FrameStack` | Takes frame count and keys from the request and stacks the selected keys reaching the module. Passes values through at intake. Uses history for Actors and repeats the same Frame for visualization. For Sample, preserves an existing stack axis or adds a length-one axis to a single frame without one. |
| `Normalize` | `none` passes values through, `constant` uses constants, and `running` uses observation statistics. It acts on incoming continuous floating-point keys marked `Unscaled`. Perception requests mark normalized keys `Scaled`. Experience intake preserves the values for storage. |
| `DropKeys` | Removes `keys` from Perception data and specs. Passes them through for experience intake. |
| `SetSpec` | Updates the specified declarations among `scale`, `min_values`, `max_values`, and `labels` for `keys`, passing values through unchanged. Configuration can restrict the ForwardKinds to which it applies. |

`SetSpec` validates only attributes being changed and uses the single-frame shape with the stack axis removed if present. A range accepts one value for all elements or one per element in a frame. Labels cover every element of a `Vector` or every position in the first frame dimension of a `Grid` or `Sequence`. Changing the scale before `Normalize` changes which keys it processes. Restricting ForwardKind can give requests different normalization targets even when their final specs agree.

## 5. Static structure

```mermaid
classDiagram
    Forwarder <|-- Network
    Forwarder <|-- SpecForwarder
    SpecForwarder <|-- BuiltForwarder
    SpecForwarder <|-- PassThroughForwarder
    SpecForwarder <|-- ConfiguredForwarder
    SpecForwarder <|-- CompletedPerception
    ConfiguredForwarder <|-- TransformForwarder
    ConfiguredForwarder <|-- SequenceStackForwarder
    ForwarderBuilder "1" *-- "0..*" ForwarderModule : 部品
    ForwarderBuilder ..> ForwarderModuleFactory : type で検索
    ForwarderBuilder ..> ForwarderRequest : 依頼を受ける
    ForwarderModuleFactory ..> ForwarderModule : CreateModule
    ForwarderBuilder ..> BuiltForwarder : BuildForwarder
    ForwarderModule ..> SpecForwarder : CreateForwarder
    BuiltForwarder "1" o-- "0..*" SpecForwarder : 部品の実行
    CompletedPerception "1" o-- "1" SpecForwarder : 補完対象
    SequenceStackForwarder "1" *-- "0..*" DictFrameStacker : device 別の履歴
    DefaultDQNAgent "1" *-- "1" ForwarderBuilder : perception_
    DefaultDQNAgent "1" o-- "2" SpecForwarder : 受入れと可視化
    DefaultDQNAgent ..> Actor : CreateActor
    DefaultDQNAgent o-- Learner
    DefaultDQNAgent *-- NetworkModel
    NetworkModel o-- Network
    Actor "1" o-- "0..1" Forwarder : perception_
    Learner "1" o-- "0..1" SpecForwarder : sample_perception_
    Learner o-- ReplayBuffer
```

Module factories are registered and supply modules when the Builder is constructed. Both the Builder and modules inherit `ModuleBase`. Inside `SequenceStackForwarder`, per-device groups of selected keys hold `DictFrameStacker` instances. In the diagram, DefaultDQN has one Forwarder per Actor and one in the Learner. The Network receives processed Perceptions.

## 6. Processing flows

### 6.1 Construction

```mermaid
sequenceDiagram
    participant A as DefaultDQNAgent
    participant B as ForwarderBuilder
    participant N as NetworkModel
    participant L as Learner
    participant R as ReplayBuffer
    A->>B: 設定順に部品を構築
    A->>B: BuildForwarder / FrameWithStatsUpdate
    B-->>A: 受入れ用 Forwarder
    A->>A: 出力と Frame のキー・形・dtype を照合
    A->>B: BuildForwarder / PerceptionFromFrame
    B-->>A: 可視化用 Forwarder
    A->>A: CompletePerception で出力 spec を確定
    A->>B: BuildForwarder / PerceptionFromSequence / 1 lane
    B-->>A: 照合用 Forwarder
    A->>A: 軸を補い、開始キーを除き、可視化用の出力と照合
    A->>N: 可視化用の出力 spec から Network を構築
    A->>L: Frame spec、重ね方、Builder、照合用 spec
    L->>R: Frame spec と重ね方で構築
    L->>R: GetSampleObsSpecs
    R-->>L: 取り出し後の観測 spec
    L->>B: BuildForwarder / PerceptionFromStack
    B-->>L: Sample 用 Forwarder
    L->>L: 軸を補完し、可視化用の出力と照合
```

The Agent determines stack targets from the Env observation specs. It uses Frame specs for ReplayBuffer construction, experience intake, and visualization. The action-selection input specs also include the start key. ReplayBuffer supplies Sample input specs. `BuildForwarder` passes the previous module's output specs to the next module to build a `BuiltForwarder` for each request. Building intake first makes its `running` statistics available to later requests.

`CompletePerception` uses the final specs to add a missing axis and remove the start key as needed. Completed action-selection and Sample specs are checked against visualization specs. IQN adds a `taus` spec to the visualization outputs when constructing the Network. Sample validation takes place during Learner construction after the Network is built. `CreateActor` builds each actual Actor's Forwarder with its own lane count and seed.

### 6.2 Action selection

```mermaid
sequenceDiagram
    participant E as Runner
    participant A as Actor
    participant P as PerceptionFromSequence
    participant H as DictFrameStacker
    participant N as 方策と Network
    E->>A: MakeAction / BatchState
    A->>P: device 上の観測と CPU 上の episode_start
    opt FrameStack がある場合
        P->>H: 対象キーと lane ごとの開始の印
        H->>H: 最古の位置に書く。開始 lane は全位置を埋め直す
        H-->>P: 最古から最新に並べた束
    end
    P-->>A: 補完後の Perception
    A->>A: 出力に episode_start が残っていないことを確認
    A->>N: Perception から行動を選ぶ
```

At each step, `Actor::MakeAction` moves observations to its device, adds `episode_start`, and calls the `PerceptionFromSequence` Forwarder. When the sequence includes `FrameStack`, it creates a `DictFrameStacker` for each input device on first use. On initial allocation, each lane's current value fills every history position. Subsequent calls overwrite the oldest position and refill only lanes whose start flag is true. With four frames, observations A then B in a new episode give `[A,A,A,A]` then `[A,A,A,B]`. Unselected keys pass their current values to downstream modules.

`FrameStack` removes the start key from its output. The flag is true for lanes immediately after Env reset and for observations used for action selection after automatic reset. If the key remains in the final spec, `CompletePerception` removes it. The Actor raises an error if it remains in the actual output. The start flag also reaches the Network separately through `NetworkForwardCallInfo`. History advances during TempoRL continuation steps, and the primary and skip policies share the same Perception.

### 6.3 Experience intake

```mermaid
sequenceDiagram
    participant R as Runner
    participant A as DefaultDQNAgent
    participant F as FrameWithStatsUpdate
    participant S as ObservationNormalizer
    participant L as Learner
    participant B as ReplayBuffer
    R->>A: UpdateFromBatch / BatchExperience
    loop 現在の観測、次の観測の順に 1 回ずつ
        A->>F: Forward / 観測 1 枚分のバッチ
        opt running または constant の対象キーがある
            F->>S: NormalizeAndUpdateStats
        end
        F-->>A: 保存用 Frame
    end
    A->>L: 受入れ後の BatchExperience
    L->>B: Push
    B->>B: lane ごとの Frame と履歴開始位置を記録
```

Under the exclusive lock, `DefaultDQNAgent::UpdateFromBatch` processes current and next observations in order, including terminal observations in statistics updates. Standard modules preserve Frame values for this request. `running` updates observation statistics and `obs_norm.clip_ratio`, while `constant` updates the clipping ratio. When RND is enabled, it computes intrinsic rewards and performs auxiliary learning on the original experience before this transformation.

The Learner passes the transformed experience to ReplayBuffer. Before writing, ReplayBuffer checks `state.episode_start` against its expectation for each lane. The initial expectation is true and subsequently follows the preceding `done` or `truncated`. It records the history boundary in the same lane as the Frame. The final observation at truncation occupies a dummy slot. See [Frame stacking](150_replay_buffer.en.md#23-frame-stacking).

### 6.4 Sample

```mermaid
sequenceDiagram
    participant L as Learner
    participant R as ReplayBuffer
    participant S as ReplayExperienceStorage
    participant F as PerceptionFromStack
    participant N as Network
    L->>R: Sample
    R->>S: lane と終点ごとに保存済み Frame と開始位置を参照
    S-->>R: 同じエピソード内の Frame
    R->>R: 過去の不足分を最古の有効 Frame で補う
    R-->>L: obs、next_state.next_obs、必要なら window.next_obs
    loop 学習で使う観測の束ごと
        L->>F: Forward / Learner device 上の束
        F-->>L: Perception
    end
    L->>N: 現在の値と各終点の学習用評価
```

ReplayBuffer walks backwards through stored Frames in the sampled lane. It stops at the requested frame count or history boundary and left-pads missing frames with the oldest valid Frame. For example, after storing A and B in a new episode, four frames ending at B yield `[A,A,A,B]`. Unselected keys use the endpoint value. The endpoints for `obs`, `next_state.next_obs`, and TempoRL's `window.next_obs` are the sampled position, the actual n-step successor, and the end of the window chosen from the same sampled position, respectively.

`GetSampleObsSpecs` returns observation specs after retrieval. With prefetch enabled, it delegates to the inner ReplayBuffer. A selected key with multiple frames has shape `[B, S, *frame_shape]`. A single frame in ReplayBuffer has shape `[B, *frame_shape]`. The Learner uses `MakeSamplePerception` to transform `obs` and `next_state.next_obs` on the device. TempoRL applies the same Forwarder to the window endpoint and evaluates it alongside the ordinary endpoint. `SampleProbeObservation` passes only the current-observation stacks drawn uniformly without replacement through that Forwarder.

### 6.5 Visualization

```mermaid
sequenceDiagram
    participant H as HeatMapPanel
    participant A as DefaultDQNAgent
    participant F as PerceptionFromFrame
    participant N as Network
    participant M as MetricsLogger
    Note over A,M: Agent 構築時の図の記録
    A->>F: 補完前の Forwarder に MakeGraphViz
    F-->>A: 構造図と詳細図
    A->>M: perception.structure と perception.detail を記録
    Note over H,N: 可視化時の観測の変換
    H->>A: GetTensorDictFunction で取得した関数を呼ぶ
    A->>F: device 上の単フレームを渡す
    F-->>A: 同じ Frame を重ねた Perception
    A->>N: Perception を渡す
    N-->>H: 可視化する出力
```

Under the Agent's shared lock, the visualization function moves observations to the Agent device and runs the completed Forwarder. `FrameStack` expands the same Frame in each input row to the requested count. This Forwarder has no lane history.

The Run records `perception.structure.dot` and `perception.detail.dot` in `dot/`. These diagrams show `PerceptionFromFrame` before completion. Each uses the ForwardKind as its title and connects the input, configured modules in order, and output. The detailed diagram includes shape, dtype, scale, and stack axis at each position, along with the seed, configuration, and other values returned by `GetGraphVizDetails`.

## 7. Configuration, lifetime, errors, and performance

### 7.1 Configuration keys

The Agent reads the frame count and keys from `frame_stack.*` and supplies them to ReplayBuffer and each Perception request. A module's `type` setting selects `FrameStack` at the point where stacking should occur. [ADR 0095](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md)

| Configuration key | Values and defaults |
|---|---|
| `frame_stack.count` | At least 1. The code default is 1. The shipped `DefaultDQNAgent.@baseline` uses 4. |
| `frame_stack.keys.mode` | `all` selects every Frame key. `listed` selects explicit keys. Defaults to `all`. |
| `frame_stack.keys.listed.names` | Frame keys to stack in `listed` mode. Empty by default. At least one entry is required when using this mode. |
| `perception.structure` | An ordered sequence such as `stack > norm`. The code default is empty. The shipped baseline profile uses `stack > norm`. |
| `perception.block.[name].type` | Type of the selected module. See [Standard modules](#41-standard-modules). |

Each module's settings are under `perception.block.[name]`.

| Module | Relative keys |
|---|---|
| `Normalize` | `mode = none` skips normalization. `constant` normalizes with the specified mean and standard deviation, and `running` with statistics updated from observations. The code default is `running`. The shipped baseline profile uses `none`. |
| `Normalize` constants | `constant.mean`, `constant.std`, `constant.use_clipping`, `constant.clip_range`. Supplied means and standard deviations must match the number of elements in one frame for each key. |
| `Normalize` observation statistics | `running.use_clipping`, `running.clip_range`, `running.use_centering`, `running.epsilon`, `running.use_robust_update`, `running.robust_warmup_count`, `running.robust_std_threshold`, `running.post_process_threshold`. `running.post_process_type` selects the transform after normalization. `0` leaves values unchanged, `1` compresses logarithmically while keeping the sign (SymLog), `2` applies tanh, and `3` applies Softsign to suppress large values. |
| `DropKeys`, `SetSpec` | `keys` lists the keys to process. |
| `SetSpec` scale | `scale` inherits the input's scale attribute with `keep`, declares the key as adjusted with `Scaled`, and declares it as a continuous value to normalize with `Unscaled`. |
| `SetSpec` ranges and labels | `min_values.mode`, `max_values.mode`, and `labels.mode` each inherit the input's attribute with `keep` and replace it with the specified value with `set`. Supply replacement values through `min_values.set.values`, `max_values.set.values`, or `labels.set.names`. |
| `SetSpec` target kinds | `forward_kinds.mode` applies to all ForwardKinds with `all`. In `listed` mode, `forward_kinds.listed.names` specifies the ForwardKinds to process. |

### 7.2 Ownership and lifetime

| Constructor or caller | Objects and counts | Lifetime |
|---|---|---|
| `DefaultDQNAgent` construction | One Builder, one intake Forwarder, one visualization Forwarder, and one temporary single-lane Forwarder for validation. | The temporary Forwarder is discarded during construction without allocating history. The Agent retains the Builder and intake and visualization Forwarders. A retrieved visualization function keeps shared references to the Agent and visualization Forwarder. |
| `DefaultDQNAgent::CreateActor` | One action-selection Forwarder per Actor, built for that training or evaluation Actor's lane count. | The Actor owns it. History ends with the Actor and has a lifetime independent of Network cloning or synchronization. |
| `dqn::Learner` construction | One Sample Forwarder and one ReplayBuffer. | Both belong to the Learner. It reuses the Forwarder for every Sample and probe. Replay stores Frames and history boundaries until their slots are overwritten. |

For each device, a `DictFrameStacker` inside the Actor's `SequenceStackForwarder` owns its recent observations. Its `[N, S, *frame_shape]` ring buffer per selected key holds the values that reached `FrameStack`. The start flag is a fresh input on every call. On first use or at episode start, the current value fills that lane's history. Each evaluation Actor has its own history. Starting another episode on an existing Actor refills history using the start flag. If `Normalize` precedes `FrameStack`, history contains the values normalized at that time.

For Sample, per-lane ReplayBuffer storage owns single Frames and their history boundaries. Reading backwards from a sampled position reconstructs a stack for the Sample Forwarder independently of the Actor's history. See [Action selection](#62-action-selection) and [Sample](#64-sample).

A `running` `Normalize` module creates statistics for the single-frame shape of each selected incoming key when building the first intake Forwarder. The module and every Forwarder processing that key hold shared references to the same `ObservationNormalizer`. Intake writes statistics. Training, probes, visualization, and training and evaluation Actors read them. Statistics include keys dropped later by `DropKeys`. A preceding `SetSpec` can mark keys `Scaled` if they need no statistics. A `constant` normalizer is created per request. Statistics and diagnostics obtained through the Builder use the intake normalizer. Agent checkpoints omit Perception history and normalizer state. The Agent holds an exclusive lock for intake and learning updates. Visualization builds Perception under a shared lock. Actors produce action-selection Perception before taking the shared Network lock.

### 7.3 Construction checks and errors

| Stage | Checks |
|---|---|
| Module registration and sequence construction | Reject duplicate `type` registrations, unregistered types, missing selected block definitions, and unread keys. Read every block's keys and check for unread ones before validating types and ranges and creating modules. Finally call each module's `ValidateForwardKinds`. |
| Resolving Agent stacking settings | Check that the frame count is at least one and the selection mode is valid. Reject empty lists or unknown keys in `listed` mode and a Frame key that conflicts with `episode_start`. |
| `BuildForwarder` | Reject empty input specs or a kind outside the intersection of kinds declared by the module factories. Each module validates its request and incoming specs at its position. |
| Per-module checks | `FrameStack` checks the start-flag spec and row count and the stack axes of selected keys. `DropKeys` rejects unknown keys and removal of all keys. `Normalize` validates constant element counts, presence of selected keys in running statistics, and single-frame shapes. Rebuilding intake also checks the set of statistics keys. `SetSpec` validates keys and attributes where it applies. |
| DefaultDQN consistency checks | `RequirePerceptionSpecs` compares intake outputs with Frame keys, shapes, and dtypes. The action-selection and Sample checks compare outputs against the completed visualization specs, including `ToJson` attributes. Missing structure or detail diagrams for visualization cause an error. |

Module checks and DefaultDQN output validation determine valid ordering. For example, when two `FrameStack` modules receive the same key, action selection and visualization detect the existing axis on the second module. At runtime, `SequenceStackForwarder` checks the start flag's device, dtype, and shape before updating history. The Actor stops action selection if the transformed dictionary still contains the flag.

### 7.4 Devices, dtypes, and performance

- The Actor requests `non_blocking` observation transfers and leaves start flags on the CPU to avoid synchronizing with the GPU when checking for starting lanes. `DictFrameStacker` advances history by overwriting the oldest position and updates reset lanes together. It returns a stack independent of history using `clone` or `cat`.
- DefaultDQN's ReplayBuffer stores Frames on the CPU. When prefetch is enabled, the prefetcher transfers the Sample. The Sample Forwarder operates on the Learner device and reuses existing stack axes. See [One-deep prefetch and CUDA transfer](150_replay_buffer.en.md#62-one-deep-prefetch-and-cuda-transfer).
- Visualization repeats frames using `unsqueeze` and `expand` without materializing a copy for every repetition. Stacking preserves dtype. On the input device, normalization broadcasts single-frame statistics over the stack axis and reuses single-precision copies of the mean and standard deviation from statistics updates when available on that device. Reads do not count clipping events.

## 8. Tests and extension checks

| Source | Main checks |
|---|---|
| [forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp) | `[forwarder]` covers registration and the public interface. `[perception]` covers inputs and outputs for all four kinds, lane history, statistics, configuration checks, and diagrams. |
| [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) | `[perception]` checks the Actor/Replay observation round trip, window endpoints, and Sample specs. |
| [dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp) | `[perception]` covers normal action selection, length-one axis completion, statistics diagnostics, and rejection of a start flag left by a registered module. |
| [env_test.cpp](../../src/core/base/src/env_test.cpp), [nn_test.cpp](../../src/core/base/src/nn_test.cpp) | `[forwarder]` covers JSON for value scale and stack axis, observation spec checks, Network outputs, and capture. `[perception]` checks Network handling of the stack axis. |

For fixed-configuration comparisons, see the [RFD0072 verification resources](../../src/core/base/testdata/rfd0072/README.md). For Run metric comparison tools, see the [RFD0097 verification resources](../../src/core/base/testdata/rfd0097/README.md).

To add a module, declare its supported ForwardKinds through `ForwarderModuleFactory` in the [public header](../../src/core/base/include/anet/forwarder.hpp) and register the configuration `type` name with `RegisterForwarderModuleFactory`. Read accepted keys in `ReadConfigKeys`, validate types and ranges, and build the module in `CreateModule`. Use `ValidateForwardKinds` to check combinations of settings and the kinds supported by the sequence. `CreateForwarder` returns an executable Forwarder for the request and incoming specs. Use `MakePassThroughForwarder` for pass-through requests.

Verify that data matches the declared specs and that excluded kinds receive the intended handling. For DefaultDQN modules, check all four transformations, one and multiple frames, a step where only some lanes start, the Replay window endpoint, and diagram output. For stateful modules, check the lifetime of state held by each request's Forwarder and any state shared by the module.

## 9. Related documents

- [110 Agents and learning](110_agents_and_learning.en.md), [130 Neural networks](130_neural_networks.en.md), [150 ReplayBuffer](150_replay_buffer.en.md), [200 DQN agents](200_dqn_agents.en.md)
- [ADR 0084 Shared Forwarder interface](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md), [ADR 0085 Value scale and stack axis](../adr/0085-tensorspec-carries-value-scale-and-stack-axis-attributes.md), [ADR 0086 Perception stack axis](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)
- [ADR 0094 Per-request Forwarders](../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md), [ADR 0095 Stack settings and Sample specs](../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md), [ADR 0096 Responsibility for stack axes and validation](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)
- [Agent baseline profile](../../apps/runner/config/agent.txt), [GridMaze configuration](../../apps/runner/config/GridMaze.txt), [LunarLander configuration](../../apps/runner/config/LunarLander.txt)
