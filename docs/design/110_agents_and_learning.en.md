<!-- translated-from: 110_agents_and_learning.jp.md blob:b5f70c84387a52e98fe40a3c671f56773f7ae287 date:2026-12-02 progress:done -->
# Agents and Learning

> Primary perspective: function (shared Agent, Actor, and Learner contracts, with processing stages in chronological order)

## 1. Introduction

### 1.1 Purpose

This document explains the shared `Agent`, `Actor`, and `Learner` contracts and ownership rules followed by ANET Agent implementations.
Independently of concrete algorithms, it clarifies the boundaries through which a Run uses action selection and learning updates, and the extension points for new Agents.

### 1.2 Audience

- Developers adding or modifying Agent implementations
- Developers checking shared Actor creation, learning update, and model synchronization flows
- Reviewers checking ownership paths for Networks, Optimizers, ReplayBuffers, and related resources

### 1.3 Scope

This document covers current shared Agent interfaces, `AgentBase`, factories, repositories, and registered Agents.
For family-specific architecture and learning, see [DQN Agents](200_dqn_agents.en.md) and [PPO Agents](230_ppo_agents.en.md). See [Shared components for policy-based learning](115_on_policy_learning.en.md) for the components used by policy-based Agents, [ReplayBuffer](150_replay_buffer.en.md) for replay internals, and [Neural Networks](130_neural_networks.en.md) for Network internals.
Future designs and unimplemented proposals are not normative specifications.

## 2. Basic Concepts and External Contracts

### 2.1 Agent, Actor, and Learner

- `Agent` is the Run-facing entry point and creates Actors and Learners. It also exposes device access, save/load, and visualization functions.
- `Actor::MakeAction(step, state, options)` produces `BatchActionInfo` from `StepCounts`, `BatchState`, and `MakeActionOptions` with an empty default. `Sync()` forces inference Resources to synchronize from Actor-specific sources.
- `MakeActionOptions.nn_trace` defaults to false. Only when it is true for that call does a supporting Actor create nn_trace from the action forward and place it in AuxData. False skips capture, slicing env 0, FP32 conversion, and cloning. An unsupported Actor warns only on the first request and continues without nn_trace. Requests are passed per call, without registration in Actor or Notifier.
- Do not invoke `MakeAction()` and `Sync()` concurrently on the same Actor instance. The Runner using the Actor must provide the required serialization.
- `Agent::CreateActor(const ActorRequest&)` receives target specs, device, seed, and `actor_key`. Agent resolves the name in its typed Actor catalog read during construction and selects policy, network, and clone behavior. Undefined names, unsupported cloning, and shared-device mismatches fail fast before creation.
- `Agent::CreateActor()` receives the target Env's `BatchEnvSpec` and `EnvSpec` in the request; the concrete Agent decides whether it can create that Actor. `EnvSpec::CheckSameStateActionSpec()` is available for ordinary matching state/action contracts, but the shared layer does not impose blanket restrictions on Agents capable of handling different specs.
- `Learner` accepts `BatchExperience` and returns zero or more `BatchUpdateResult` entries as `BatchUpdateResultList`. Accepting one Experience does not necessarily update parameters.
- `AgentBase` holds runtime resources shared across Agent implementations, such as device, Env specs, and a shared mutex.

`Actor` and `Learner` separate the dependency directions of action selection and learning updates. Neither Actor nor Policy may reference Learner's internal state.

### 2.2 Actor Catalog and Creation

`run.train.actor` defaults to `train`; `run.eval.[tag].actor` defaults to the tag name. Both reference `<Agent>.actor.[key]`. EvalPanel uses the selection from its referenced evaluation tag. Actor seeds derive from `actor/<Runner name>`, giving each Actor independent random and policy state. RunMode remains only for selecting the Env's usage.

Pass forced actions for the current call in `MakeActionOptions::forced_actions`. `ForcedActions::ByLane(lane, action)` selects one lane. `ByMask(mask, actions)` accepts bool and int64 tensors with one element per lane and applies actions where the mask is true. Eval Runner validates the request before Reset and records the transition's `forced` for each lane. The Env executes the action returned by Actor.

Actor is also a Module: epsilon, temperature, and similar values are available through `Runner::GetActor()` and metrics `$actor`. Policy schedules advance using the training-side counts passed to `MakeAction`. EvalRunner retains training-side counts via `Sync(source_counts)` while counting evaluation-event steps separately.

DefaultDQN accepts experience and constructs its ReplayBuffer using the same single-frame specs as the Env. Action selection, experience intake, Sample, and visualization share a Builder and supply their own input specs when building a Forwarder. ReplayBuffer supplies the Sample input specs. See [Forwarder and Perception, §6](135_forwarder_and_perception.en.md#6-processing-flows).

### 2.3 State and Resources

Agent-related ownership follows these principles:

- Agent is the Run-level lifetime owner of Resources such as Networks, Optimizers, ReplayBuffers, RNGs, and Configs. For DQN probes, the inner Learner constructs and owns dedicated RNGs from the Agent's base seed and purpose names. Reconfiguring subscriptions does not recreate them.
- Agent ownership does not require a direct field in the Agent class. Resources may reside beneath an Agent-owned Learner or Actor as long as their lifetimes remain within the Agent's.
- Mutable State such as epsilon, EMA, and warmup counters belongs to the component that updates it.
- Distinguish snapshot Networks used by only one Actor as Actor-owned private Resources from Networks referenced by multiple Actors and Learner as Agent-owned shared Resources.
- Policy references only Resources needed for inference, without reverse dependencies on Learner or cycles among Agent modules.

The [Agent Implementation Ownership Guidelines](../ownership_guideline.md) are authoritative for detailed decisions.

### 2.4 Registered Agents

| `agent.class_id` | Role | Details |
|---|---|---|
| `DefaultDQNAgent` | Configurable DQN Agent | [DQN Agents](200_dqn_agents.en.md) |
| `RainbowAgent` | Second Agent used to check responsibility boundaries in shared DQN components; not used for Runs | [DQN Agents](200_dqn_agents.en.md) |
| `PPOAgent` | PPO Agent that learns a discrete action policy directly from accumulated rollouts | [PPO Agents](230_ppo_agents.en.md) |
| `MuZeroAgent` | Prototype MuZero implementation | See current code |
| `ImageClsAgent` | Image classification on the shared Run/Agent contracts | See current code |

Runner registers factories by calling each Agent family's public initialization function, and `AgentRepository` resolves class IDs to `AgentFactory` instances.
Repeated calls to the same public initialization function register the factories only once. If the first call fails partway through registration, subsequent calls also fail. Registering a factory directly with the repository under an existing class ID throws an exception and preserves the original factory.

## 3. Component Definitions

| Component | Definition |
|---|---|
| `AgentRepository` | Process-wide AgentFactory registry mapping class IDs to factories |
| `AgentFactory` | Interface constructing concrete Agents from EnvSpec, BatchEnvSpec, device, ConfigData, and seed |
| `DefaultAgentFactory` | Resolves `agent.class_id` and `agent.device`, then delegates construction to a registered factory |
| `Agent` | Shared interface exposing Actor/Learner creation, device, and save/load |
| `AgentBase` | Base implementation providing device, Env information, and a shared mutex |
| `Actor` | Interface producing BatchActionInfo from BatchState and synchronizing inference Resources as needed |
| `Learner` | Interface accepting Experiences and returning zero or more update results |
| Agent Resource | Resources composed as needed by concrete Agents, such as Networks, Optimizers, and ReplayBuffers |

## 4. Code Map

| Area | Main files |
|---|---|
| Shared contracts | [rl.hpp](../../src/core/base/include/anet/rl.hpp) |
| Agent infrastructure, repository, factories | [agent.hpp](../../src/core/base/include/anet/agent.hpp), [agent.cpp](../../src/core/base/src/agent.cpp) |
| DQN family | [DQN Agents](200_dqn_agents.en.md) |
| PPO family | [PPO Agents](230_ppo_agents.en.md) |
| Shared policy-based components (action distributions and advantage estimation) | [distribution.hpp](../../src/core/base/include/anet/distribution.hpp), [advantage.hpp](../../src/core/base/include/anet/advantage.hpp). See [Shared components for policy-based learning](115_on_policy_learning.en.md). |
| ImageCls | [image_cls_agent.hpp](../../src/algo/imagecls/src/image_cls_agent.hpp), [image_cls_agent.cpp](../../src/algo/imagecls/src/image_cls_agent.cpp) |
| MuZero prototype | [muzero_proto_agent.hpp](../../src/algo/muzero/src/muzero_proto_agent.hpp), [muzero_proto_agent.cpp](../../src/algo/muzero/src/muzero_proto_agent.cpp) |
| Initial registration | [init.cpp](../../src/core/base/src/init.cpp) |

## 5. Static Structure

```mermaid
classDiagram
direction LR

class AgentRepository {
  +Register(factory)
  +GetAgentFactory(class_id)
}
class AgentFactory {
  +CreateAgent()
  +GetTargetAgentClassId()
}
class Agent {
  +CreateActor()
  +CreateLearner()
  +GetDevice()
  +Save(archive)
  +Load(archive)
}
class AgentBase
class Actor {
  +MakeAction(step, state, options)
  +Sync()
}
class Learner {
  +UpdateFromBatch(step, experience)
}
class AgentResource

AgentRepository o-- AgentFactory : 登録
AgentFactory ..> Agent : 生成
Agent <|-- AgentBase
Agent ..> Actor : 生成
Agent ..> Learner : 生成
Agent o-- AgentResource : lifetimeを束ねる
```

The diagram shows only shared contracts. Concrete Agents may place Resources within the Agent itself, an owned Learner, or a particular Actor. The existence and direct containment of Networks, Optimizers, and ReplayBuffers are not shared contracts.

## 6. Processing Flows

### 6.1 Actor Creation, Action Selection, and Synchronization

```mermaid
sequenceDiagram
    participant R as Runner
    participant G as Agent
    participant A as Actor

    R->>G: CreateActor(actor_request)
    G-->>R: Actor
    loop Runner step
        R->>A: MakeAction(step_counts, batch_state, options)
        A-->>R: BatchActionInfo
    end
    opt 強制同期が必要
        R->>A: Sync()
        A-->>R: 同期完了
    end
```

Observation preparation, Network forward, Policy, and snapshot synchronization inside Actor belong to concrete implementations. See [Runtime Infrastructure and Configuration](100_runtime_and_configuration.en.md) for Runner use of Actor creation and synchronization, and [Applications and Tools](160_applications_and_tools.en.md) for GUI Eval synchronization.

DefaultDQN selects the skip network configuration with `skip.network_mode=action_out|action_in`. action_in requires an action-input bind; action_out prohibits it. The skip network is constructed only when enabled; when disabled, only the configuration values are validated. The default IQN input is the primary network's fused features, and a taus bind on the skip side is not required. The Env supplies the default J; the implementation default is unspecified (0). An explicit 1 is allowed, while explicit values of 0 or less are rejected even when skip is disabled.

With DefaultDQN skip enabled, Actor owns each lane's ongoing action, selected length, and remaining count. `episode_start` clears continuation, and `decision` in info marks a new decision. Runner steps and Env frame skip remain unchanged, and the primary forward still runs every step. Primary and skip cloning and synchronization occur under the same Agent lock. Forced actions are passed per lane in `MakeActionOptions::forced_actions`. Actor applies them after policy selection, and Runner executes the resulting action. TempoRL records the forced step as a decision of length one and makes a new decision for that lane on the next step.

DefaultDQN Actors choose full, single or variable through `skip.max_length_mode`. Full/variable own continuation state; single decides every step and uses the primary proposal directly. Variable advances its integer ProfiledValue with the training exp_step supplied to MakeAction (evaluation uses the latest synchronized counts). Every mode retains skip forward and J-wide auxiliary values. The Agent validates the entire Actor catalog against the auxiliary target-window choice without inferring Runner roles. See [DQN skip policy](200_dqn_agents.en.md) and [RFD0104 validation](../../src/core/base/testdata/rfd0104/README.md).

### 6.2 Accepting Experiences and Returning Updates

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant G as Agent
    participant L as Learner
    participant N as Notifier

    R->>G: CreateLearner()
    G-->>R: Learner
    loop Train step
        R->>L: UpdateFromBatch(step_counts, experience)
        L-->>R: BatchUpdateResultList
        opt 更新結果が1件以上
            R->>N: Notify LearnEvent
        end
    end
```

The Runner creates the `LearnEvent` after it receives the update results. The concrete Learner determines whether to use ReplayBuffer and how many updates to perform per call. A PPO Learner returns an empty result while accumulating experience. The call that fills the rollout returns the results of multiple updates together.

## 7. Configuration, Lifetimes, Errors, and Performance

### 7.1 Construction Settings

- `agent.class_id` selects the concrete AgentFactory.
- `agent.device` accepts `auto`, `cpu`, `cuda`, or `cuda:N`. It defaults to `auto`. The effective device is recorded in `json/agent.json`.
- Factories pass EnvSpec, BatchEnvSpec, device, seed, and ConfigData to concrete Agents.
- Concrete Agent Configs read algorithm-specific settings. Shared `ConfigData` fails fast on conversion failure for present values; defaults apply only to missing keys. Enums, ranges, and combinations are validated during construction by each concrete Config or reusable configuration type.
- The concrete Agent resolves the Actor's policy, network selection, and model cloning from the Actor catalog (`<Agent>.actor.[key]`) referenced by `ActorRequest::actor_key`. It does not receive a RunMode.

The actual Config classes and [apps/runner/config](../../apps/runner/config) are authoritative for settings; this document does not duplicate every key.

### 7.2 Lifetimes and Synchronization

- Agent coordinates Resource lifetimes within a Run without adding implicit global state surviving Run completion.
- Train Actors, configured Eval Actors, and EvalPanel Actors are created for their respective uses. Distinguish shared from Actor-private Resources.
- Concrete Agents can use AgentBase's shared mutex at model-update/synchronization boundaries, but its presence does not automatically make every operation thread-safe.
- Serialize `MakeAction()` and `Sync()` on the same Actor. During shutdown, stop workers using Actors/Learners before destroying Agent.

### 7.3 Saving and Loading

`Agent` exposes archive APIs through `Serializable`, but base `Save()` and `Load()` are no-ops. Each concrete Agent must document save support, the included Networks/Optimizers/learning State, and compatibility.
When adding or changing checkpoint support, identify unsaved State and check the initial state of steps, RNGs, ReplayBuffer, and Actor-private Resources after restoration.

### 7.4 Errors and Performance

- Unregistered class IDs, EnvSpec shape/Action mismatches, unsupported devices, and incompatible settings fail fast at construction boundaries.
- Actor inference and Learner updates are high-frequency boundaries; instrument concrete operations such as Network forward, optimizer, ReplayBuffer, and device transfers.
- Model cloning and synchronization provide consistent snapshots at the cost of copy time and extra memory. Measure shared versus cloned behavior for each RunMode.

### 7.5 Scalar Metric Subscriptions

`RunManager` converts actually attached scalar metric definitions into `ScalarMetricSubscription` and passes them once to `Agent::ConfigureScalarMetricSubscriptions()` before learning begins. Subscriptions retain source key, event, optional target, interval, runner scope, and eval name. The base Agent does nothing. Concrete Agents filter only their own train-scope `LEARN` keys to determine activation and cadence of expensive capture or probes. Metric processing without subscriptions must be completely inactive. DQN's inner Learner separates subscription distribution, validation, and Resource preparation. Four fixed-metric groups share gates and requests through `DiagnosticDemandTable`; plasticity channels and attention's layer-specific demands retain their own structures.

## 8. Tests and Extension Checks

See the [extension point table in the framework overview](010_framework_overview.en.md#43-extension-points) for the public extension points.

Shared factory registration and Runner integration are checked in [init_test.cpp](../../src/core/base/src/init_test.cpp) and [trainer_test.cpp](../../src/core/base/src/trainer_test.cpp); algorithm internals are checked by each concrete Agent's tests. The Actor catalog contract tests `[rfd0061]` and the comparison procedure for the configuration rename and catalog migration are described in [testdata/rfd0061/README.md](../../src/core/base/testdata/rfd0061/README.md).

When adding or modifying an Agent, check at least the following:

1. Call `RegisterAgentFactory` from the Agent family's public initialization function to register the factory under a unique class ID.
2. Validate shape and action-count compatibility with EnvSpec/BatchEnvSpec during construction.
3. Define Actor sharing, cloning, and `Sync()` contracts for Train and every Eval use.
4. Ensure `UpdateFromBatch()` represents no updates with an empty list and returns multiple results in the correct order.
5. Do not introduce reverse dependencies from Actor or Policy to Learner.
6. Align State and Resource ownership with the [Agent Implementation Ownership Guidelines](../ownership_guideline.md).
7. Explicitly document and test save support, saved contents, unsaved State, and compatibility.
8. Connect metrics, visualization, errors, and instrumentation through existing Provider, Observer, and profiling boundaries rather than forcing them into shared interfaces.

## 9. Related Documents

- [Framework Overview](010_framework_overview.en.md)
- [Runtime Infrastructure and Configuration](100_runtime_and_configuration.en.md)
- [Environments](120_environments.en.md)
- [Neural Networks](130_neural_networks.en.md)
- [Observability](140_observability.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [Applications and Tools](160_applications_and_tools.en.md)
- [Shared components for policy-based learning](115_on_policy_learning.en.md)
- [DQN Agents](200_dqn_agents.en.md)
- [PPO Agents](230_ppo_agents.en.md)
- [Agent Implementation Ownership Guidelines](../ownership_guideline.md)
- [Glossary](../../CONTEXT.md)
- [ADR Index](../adr/)
