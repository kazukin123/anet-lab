<!-- translated-from: 110_agents_and_learning.jp.md blob:c531173f9ec3d1fe9110d00e082c9144c1cf0bbf date:2026-12-28 progress:done -->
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
- [Agent::CreateStepDiagnosticsProvider](../../src/core/base/include/anet/rl.hpp) creates a component for per-step diagnostics or returns an empty result when unsupported. See [Observability](140_observability.en.md).
- `Actor::MakeAction(step, state, options)` produces `BatchActionInfo` from `StepCounts`, `BatchState`, and `MakeActionOptions` with an empty default. `Sync()` forces inference Resources to synchronize from Actor-specific sources.
- [Actor::AttachSyncFollower](../../src/core/base/include/anet/rl.hpp) accepts a weak reference to an `ActorSyncFollower` synchronized with the Actor. It returns `false` when unsupported. See [synchronization](100_runtime_and_configuration.en.md#63-pipeline-train-step) and [DQN Agents](200_dqn_agents.en.md).
- `MakeActionOptions.nn_trace` defaults to false. Only when it is true for that call does a supporting Actor create nn_trace from the action forward and place it in AuxData. False skips capture, slicing env 0, FP32 conversion, and cloning. An unsupported Actor warns only on the first request and continues without nn_trace. Requests are passed per call, without registration in Actor or Notifier.
- Do not invoke `MakeAction()` and `Sync()` concurrently on the same Actor instance. The Runner using the Actor must provide the required serialization.
- `Agent::CreateActor(const ActorRequest&)` receives the target specs, device, seed and `actor_key`. The Agent resolves the name in the typed Actor catalog read at construction and selects a policy, network and clone mode. Unknown names, unsupported clones and device mismatches for shared models fail before creation. Evaluation and training Runners prefix exceptions from `MakeAction` and `UpdateFromBatch` with the Runner name, Env name and `actor_key`, retaining the original message. Asynchronous training adds this context when collecting results at the next step or during `Shutdown`.
- `Agent::CreateActor()` receives the target Env's `BatchEnvSpec` and `EnvSpec` in the request; the concrete Agent decides whether it can create that Actor. `EnvSpec::CheckSameStateActionSpec()` is available for ordinary matching state/action contracts, but the shared layer does not impose blanket restrictions on Agents capable of handling different specs.
- `Learner` accepts `BatchExperience` and returns zero or more `BatchUpdateResult` entries as `BatchUpdateResultList`. Accepting one Experience does not necessarily update parameters.
- `AgentBase` holds runtime resources shared across Agent implementations, such as device, Env specs, and a shared mutex.

`Actor` and `Learner` separate the dependency directions of action selection and learning updates. Neither Actor nor Policy may reference Learner's internal state.

#### Active Rows

`BatchState::active` is a per-lane bool array of shape `[N]`. If it is undefined, all rows are active. `ReadActiveRows()` checks its type and its row count against `done`, and returns the values on the CPU if it is defined. Envs and Runners do not set this field. In the state for action selection, it marks the rows in which that Agent chooses an action. In an Experience's state, it marks the rows that hold a complete transition for that Agent. The marks in an Experience's `next_state` are not read.

Actors and Learners written outside the framework must also either handle inactive rows or call `state.RequireAllRowsActive(caller_name)` at entry. PPO, MuZero, ImageCls, and Rainbow stop on an inactive row and report the first such lane. For DefaultDQN's restrictions, see [DQN Agents](200_dqn_agents.en.md).

Code that combines multiple Agents keeps the lane count and order. In inactive rows, it sets observations and rewards to 0 and every flag and the legal-action mask to false. It accumulates each Agent's rewards until that Agent's next turn or termination, and attaches the information from when the action was selected and any required priority hint. It passes forced actions only to the Agent choosing the action, and keeps that Agent's legal actions in the next observation at truncation. Prefetch references Experiences after they are passed, so do not modify them. See [RFD0225 §6.9](../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) for details.

#### Experience and observation keys per child

A parent combining multiple Agents builds every child with the full observation specs. The two queries are independent, default to `true`, and have no side effects. Propagate any exceptions.

- After construction, call `Agent::NeedsObservation(const std::string& key) const` for each declared key. The answer stays fixed. Keys read by the Actor or Learner are required. A key returning `false` may be omitted independently from action selection and the current and next observations in experience without affecting results or side effects. Undeclared names return `true`.
- Once per intake across all lanes, call `Learner::NeedsExperience(bool uses_results) const` before preparing experience for each child eligible for skipping. Pass `true` if any update result is used, including counts for evaluation, notifications or step increments. Keep the answer valid throughout that intake. Children that always receive updates need no query.
- On `true`, preserve row count, order, `active` and step counts when updating. Keep the results used in their original order. On `false`, skip extraction, assembly, copying and transfer specific to that child together with the update. Subsequent actions, random draws, updates and saved state remain unchanged. The only exceptions in saved state are scheduled learning rate and weight decay values until the next update with active rows.

Keep shared experience and the parent's notification data even if every child declines. Never infer the answer from disabled learning or empty results. See [DefaultDQN requirements](200_dqn_agents.en.md). The single-Agent Runner always updates and supplies all keys, including for diagnostics and visualization. Add the argument to previous no-argument calls and overrides, and rebuild all dependents including external subclasses.

### 2.2 Actor Catalog and Creation

`run.train.actor` defaults to `train`; `run.eval.[tag].actor` defaults to the tag name. Both reference `<Agent>.actor.[key]`. EvalPanel uses the selection from its referenced evaluation tag. Actor seeds derive from `actor/<Runner name>`, giving each Actor independent random and policy state. RunMode remains only for selecting the Env's usage.

Pass forced actions in `MakeActionOptions::forced_actions` for the current call. `ForcedActions::ByLane(lane, action)` targets one lane. `ByMask(mask, actions)` takes bool and int64 tensors of length equal to the lane count. Only lanes marked true receive the actions. The Eval Runner checks bounds before Reset and legality against the Env's `action_mask` after Reset. It records `forced` per lane in the transition. The Env executes the action returned by the Actor ([ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)).

Actor is also a Module: epsilon, temperature, and similar values are available through `Runner::GetActor()` and metrics `$actor`. Policy schedules advance using the training-side counts passed to `MakeAction`. EvalRunner retains training-side counts via `Sync(source_counts)` while counting evaluation-event steps separately.

DefaultDQN uses the same Builder and the Env's single-step observation specs to create Forwarders for ingestion, visualization, action selection and Sample. The Actor builds its series store and the Learner builds its ReplayBuffer for the ranges their Forwarders request. Each checks the resulting bundle specs against its Forwarder inputs. See [Forwarder and Perception](135_forwarder_and_perception.en.md#6-processing-flows).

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

Runner registers each family by calling its public initialization function. `AgentRepository` resolves the `AgentFactory` by class ID ([ADR 0079](../adr/0079-agents-live-in-per-family-libraries-outside-core-and-head-authoring-parts-are-public.md)).
Repeated calls to the same public initialization function register the factories only once. If the first call fails partway through registration, subsequent calls also fail. Registering a factory directly with the repository under an existing class ID throws an exception and preserves the original factory.

## 3. Component Definitions

| Component | Definition |
|---|---|
| `AgentRepository` | Process-wide AgentFactory registry mapping class IDs to factories. [MarkUnusedConfigInventory](../../src/core/base/src/agent.cpp) treats settings declared by each factory as inventory except for the prefixes used by the selected Agent |
| `AgentFactory` | Interface for constructing a concrete Agent from EnvSpec, BatchEnvSpec, device, ConfigData and seed. [GetConfigPrefixes](../../src/core/base/include/anet/rl.hpp) declares the configuration prefixes it reads, defaulting to the class ID |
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
| Initial registration | [RunnerApp](../../src/apps/runner/src/RunnerApp.cpp) calls each family's public initialization function, [InitDqn](../../src/algo/dqn/src/dqn.cpp), [InitMuZero](../../src/algo/muzero/src/muzero.cpp), [InitImageCls](../../src/algo/imagecls/src/imagecls.cpp) and [InitPpo](../../src/algo/ppo/src/ppo.cpp) |

## 5. Static Structure

```mermaid
classDiagram
direction LR

class AgentRepository {
  +Register(factory)
  +GetAgentFactory(class_id)
  +MarkUnusedConfigInventory(data, active_class_id)
}
class AgentFactory {
  +CreateAgent()
  +GetTargetAgentClassId()
  +GetConfigPrefixes()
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

With skip enabled in DefaultDQN, the Actor owns the continuing action, selected length and remaining count per lane. `episode_start` clears continuation and `decision` in info marks a new decision. Runner steps and Env frame skip stay unchanged. The primary forward runs every step. Cloning and synchronization of primary and skip networks use the same Agent lock. Forced actions arrive per lane via `MakeActionOptions::forced_actions`. The Actor applies them after policy selection and the Runner executes the result ([ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)). TempoRL records a forced step as a decision of length 1 and decides again on that lane at the next step. If a continuing action becomes illegal under the latest `action_mask`, the decision window closes immediately before that step and the lane selects a new action and length. The mask does not apply to lengths.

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

1. Call `RegisterAgentFactory` from the family's public initialization function to register a factory with a unique class ID. Override [GetConfigPrefixes](../../src/core/base/include/anet/rl.hpp) in the factory if the Agent reads settings under a different prefix.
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
- [ADR 0079](../adr/0079-agents-live-in-per-family-libraries-outside-core-and-head-authoring-parts-are-public.md) Agent registration in per-family libraries
- [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) Why forced actions are passed to MakeAction
- [Glossary](../../CONTEXT.md)
- [ADR Index](../adr/)
