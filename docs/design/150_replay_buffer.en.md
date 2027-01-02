<!-- translated-from: 150_replay_buffer.jp.md blob:867cd8839ad9576c47542895c979f89c0a7c71fb date:2026-12-27 progress:done -->
# ReplayBuffer

> Primary perspective: function (ReplayBuffer, with stages from Experience storage to sampling and transfer in chronological order)

## 1. Introduction

### 1.1 Purpose

This document explains the data path from retaining Env Observations as Experiences through ReplayBuffer storage/sampling to delivery on the Learner device.
It clarifies N-step, frame stacking, PER, prefetch, asynchronous H2D boundaries, and storage lifetimes.

### 1.2 Audience

- Developers changing ReplayBuffer, Learner inputs, or device transfers
- Developers improving training throughput or memory usage
- Reviewers of PER, prefetch, and pipeline ordering

### 1.3 Scope

This document covers current `BatchExperience`, `ExperienceSamples`, the `ReplayBuffer` interface, `DefaultReplayBuffer`, `PrefetchingReplayBuffer`, frame stacking, and device transfer.
DQN-specific Q-value schemas and learning formulas, MuZero-specific buffers, and ImageCls datasets/caches are outside this shared ReplayBuffer specification.

## 2. Basic Concepts and External Contracts

### 2.1 Experiences from Runner to Learner

`BatchExperience` represents one batch transition, primarily containing:

- Current `BatchState`
- Actor-generated `BatchActionInfo`
- Per-lane Rewards
- Next `BatchState`, including terminal states

Runner rewards have shape `[N]`. Only Agents using multiple reward components change the rewards passed from intake to Replay to `[N,C]`. Construction-time `ReplayBufferConfig.reward_component_count` fixes C (default 1). Single-component shapes and operation order remain unchanged. The consuming Agent owns component semantics.

Runner clones State, Reward, and next State at the required boundaries to detach Experiences from storage reused by Env.
Runner obtains the state for its next action from the Step result's `continue_state`. Terminal lanes are automatically Reset inside Step, while `next_state` stored in ReplayBuffer preserves the terminal observation before Reset.

Rows whose `BatchState::active` is false in an Experience's state do not count as transitions of that lane. For example, if only a lane's second row is inactive, the next observation of its first row is the third row. Inactive rows also write no next observation at truncation and do not advance N-step discounting. If the flag is undefined, all rows are processed.

### 2.2 Public ReplayBuffer Contracts

| Operation | Current contract |
|---|---|
| `Push(batch_exp, gammas)` | Accepts one step of Experience with the construction-time `num_envs` lane count and one discount per component. `BatchState::episode_start == true` must hold only for each lane's first active row and the active row after a preceding active row with `done || truncated`; all active rows are preflighted before any write. `DefaultReplayBuffer` immediately copies Observation, Action, info, and the history-start flag of active rows only into preallocated storage and queues lightweight per-lane records for N-step finalization |
| `Sample(out_samples, minibatch_size, beta, gammas)` | Accepts one discount per component. Requires `Size() >= minibatch_size` and constructs a minibatch from sampleable transitions. Insufficient data stops with an assertion rather than silently reducing batch size |
| `Size()` | Returns the number of sampleable transitions. From the raw slots, it counts only those in the ready range after applying the stack history margin and the extra lookahead margin for windows and excluding dummy slots. |
| `UpdatePriorities(item_keys, priorities)` | With PER, applies raw priorities to generation-aware keys and returns applied/stale counts. Uniform sampling performs no updates |

ReplayBuffer capacity is specified across all lanes. The current implementation uses `capacity_per_env = capacity / num_envs`, rounding down to `actual_capacity = capacity_per_env * num_envs`, with equal-length ring time series per lane. Generation-key radix and SumTree capacity use this `actual_capacity`.

`ExperienceSamples` contains Observations, Actions, target returns, N-step next states, terminals, N-step lengths, IS weights, and Agent-specific info. The metadata fields `replay_item_keys` and, for mixed batches, `replay_index` use CPU `int64`, and `per_priority_sources` uses CPU `int8`. All three remain on CPU after device transfer. Other Tensors are returned on the storage device by `DefaultReplayBuffer`, or the specified target device by `PrefetchingReplayBuffer`.

`To`, `ForEachTensor`, and `ToString` use the same field list. Whether transferring to CPU or CUDA, `To` preserves undefined Tensors and leaves validation of required fields to the caller. `ForEachTensor` visits only defined Tensors. `ToString` also includes every window field and `sampled_rewards` / `sampled_window_rewards`, which are used to recompute returns with γ.

Keys are `generation * actual_capacity + flat_slot_index`, not physical indices, enabling stale updates after ring overwrite to be identified. The caller owns sample Tensor handles and metadata. Asynchronous CUDA transfers internally retain source payloads until ready events complete and apply `record_stream` to consumer streams to prevent premature reuse.

`ValidIndexManager` tracks a ready range per lane containing retained experiences whose future requirements for n-step and unroll are settled. Uniform sampling, PER, `Size()` and visualization accessors exclude rows with missing history after overwrites, apply the window's future requirements and exclude terminal-only rows. The history margin after overwrite equals the longest lookback. `InitialPriorityCompleter` and eviction statistics use the ready range.

Push, Sample, uniform probes, and sampling-history probes receive a vector of current component discounts from the caller; builders and extractors do not retain γ persistently. Push stores each component's n-step return using its γ. Entries awaiting initial-priority completion retain component returns and bootstrap discounts evaluated at the same Push.

The `gammas` passed to `Push`, `Sample`, `SampleUniqueUniform`, and `ProbeSamplingHistory` is a `std::span<const float>` reading each component's one-step discount. It is borrowed only during the synchronous call; at the boundary where prefetching and deferred Push hand work to a worker, the values are copied into an owning vector.

With constant γ, stored returns are returned unchanged. Only configurations with scheduled γ add a snapshot of each sampled start's step rewards to `ExperienceSamples`, zero-padded to length N (J for windows). `FinalizeReturns(gammas)` computes returns with the same reverse-order sum as the existing builder, using the same γ as bootstrapping. With multiple components, only components selected by `needs_return_recompute` are recomputed; constant components retain stored values. Returns have shape `[B]` for one component or `[B,C]` for multiple components; step-reward snapshots have shape `[B,N]` or `[B,N,C]`, respectively. Actual done/truncated lengths follow existing `n_steps` and window lengths. Snapshots and recomputation flags are transferred through `To` and `ForEachTensor`.

Prefetch retains the snapshot taken at sampling and finalizes returns with γ at the point the consumer's `Sample` returns. It does not reread the original storage after ring overwrite. Window returns and diagnostic sampling follow the same contract. β still uses the value at sampling request time, separately from γ finalization.

### 2.3 Frame Stacking

The Actor and ReplayBuffer each own a [LaneTimeTensorStore](155_lane_time_tensor_store.en.md). ReplayBuffer saves start markers at `Push` and leaves terminal rows at truncation unmarked. `obs` uses the sampled row as its reference point and `next_obs` uses the row at `t + actual_n_steps`. The series store handles padding before the start marker. Sampling excludes positions whose history has been overwritten. The training contract makes no guarantees about `next_obs` at true termination.

The Learner builds ReplayBuffer for the ranges requested by the Sample Forwarder and checks `GetSampleObsSpecs` against its input specs. Keys requested by range have shape `[B, S, *frame_shape]` even at length 1. Other observation keys have shape `[B, *frame_shape]`. TempoRL uses the same ranges at the window endpoint. See [Forwarder and Perception](135_forwarder_and_perception.en.md#64-sample).

ReplayBuffer stores observations, actions, start markers and action info together. Late-arriving info columns have zeros for past rows and rows that omit the value. Visualization and episode export return only observation keys as observations. `DumpToLog()` emits only retained rows per lane and no rows for an empty ReplayBuffer.

The previous action sequence in a Sample ends one row before the reference point. Terminal rows saved at truncation or by replacement include the last action executed. If a regular `Push` ends in true termination and `next_obs` refers to the first row of the next episode, padding uses the configured value, −1 for `PrevAction`.

### 2.4 PER

Prioritized Experience Replay samples indices according to priorities and computes Importance Sampling weights from their probabilities.
For N eligible items and row probability P, use β from the sampling request to compute `w = (N P)^(-β)`. Assign w = 1 to rows filled uniformly after the retry limit. Divide each w by the maximum (`max`, default) or arithmetic mean (`mean`) over all rows, including each duplicate and fallback row. `none` returns w unchanged. Mean normalization permits weights above one. All modes return ones when β = 0 or every row falls back. Normalization is performed separately for each sampled batch, including prefetched batches. Merging rows from top episode memory (weight one) does not renormalize the weights.

Initial sources are `fixed_initial`, `max_initial`, or `actor_initial`; after learning, `learner_updated`; invalid slots use `none`. Sources distinguish zero priority from invalidation. Actor approximation mode carries the starting step's initial-priority hint as an opaque row until N-step finalization, then combines it with a bootstrap hint at the ready boundary. The shared layer does not interpret columns; an injected `InitialPriorityEstimator` validates the schema and estimates priority. True terminals use an empty bootstrap span. Truncation validates the starting hint before falling back to max initialization. Nonfinite hints or estimates fail fast in Debug builds and fall back to max initialization in `NDEBUG` builds. Component returns and discounts are also passed to the estimator. See [DQN Agents](200_dqn_agents.en.md) for DQN's schema and formula.

Learner computes new priorities from TD errors or similar values and calls `UpdatePriorities(item_keys, priorities)` with sampled keys. The entire update batch is preflighted: negative keys, generation 0/future generations, length mismatches, or negative/nonfinite priorities prevent partial application. Only past generations are rejected per element. `ReplayPriorityUpdateResult` returns applied/stale counts and comparison statistics between Actor initial and Learner-updated priorities. Duplicate keys use input-order last-wins semantics.
Uniform samplers also expose known PER scalar keys, returning NaN when PER is disabled.

### 2.5 Applicability by Agent

| Agent | Shared ReplayBuffer described here |
|---|---|
| `DefaultDQNAgent` | Used by inner `dqn::Learner` |
| `RainbowAgent` | Used by inner `dqn::Learner` |
| `MuZeroAgent` | Not used; the prototype has its own `MuZeroReplayBuffer` |
| `ImageClsAgent` | Not used; learns batches directly from Env/dataset |
| `PPOAgent` | Does not use the shared ReplayBuffer. It stores on-policy experience in `LaneTimeTensorStore` and consumes it all in a single update. |

Each concrete Agent decides whether to use the shared interface. Some Learners do not require a `ReplayBuffer`.

## 3. Component Definitions

| Component | Definition |
|---|---|
| `BatchExperience` | Batch transition produced by Runner in one step |
| `ExperienceSamples` | Minibatch extracted from ReplayBuffer for Learner |
| `ReplayBuffer` | Shared interface exposing Push, Sample, Size, priority updates, and visualization accessors |
| `DefaultReplayBuffer` | Facade combining storage, valid indices, sampling, and N-step/PER |
| `ReplayExperienceStorage` | Stores Observations, Actions, info, and real-slot history starts in per-lane rings. Unwritten and dummy slots have a false history start |
| `ExperienceQueueController` | Finalizes N-step targets from per-lane transitions |
| `ValidIndexManager` | Manages ready ranges from write state and future-side N-step/unroll conditions, supplying all consumers with sampleable ranges after history margins, additional window future margins, and dummy exclusion |
| `ReplayExperienceSampler` | Selects uniform or prioritized indices |
| `ReplayPriorityStore` / `SumTree` | Manages priority sources, leaves, totals, and weighted sampling |
| `InitialPriorityCompleter` | Completes fixed, max, or Actor-approximate initial priorities at N-step finalization |
| `ExperienceSampleExtractor` | Builds minibatches of stacks, N-step data, and next states from indices |
| `PrefetchingReplayBuffer` | Decorator prefetching one sample/device transfer ahead |
| `DeviceTransfer` | Transfers CPU samples synchronously or from pinned sources to a CUDA copy stream |
| `EventRecycler` | Retains/reuses CUDAEvents and source payload lifetimes through completion |
| `LaneTimeTensorStore` | ReplayBuffer and Actor each own one. Stores tensors for all lanes over time and supports reads by lane and time. `GetAll` exposes the stored range as time × lane without copying. Used by [RND rollout auxiliary learning](212_rnd_lifelong_novelty.en.md#5-predictor-auxiliary-learning) and [PPO rollouts](230_ppo_agents.en.md#61-collection). |

## 4. Code Map

| Area | Main files |
|---|---|
| Experience/Replay interfaces | [rl.hpp](../../src/core/base/include/anet/rl.hpp) |
| Replay configuration/factory/prefetch | [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp) |
| Replay internals | [replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp), [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| Device transfer | [transfer.hpp](../../src/core/base/include/anet/transfer.hpp), [transfer.cpp](../../src/core/base/src/transfer.cpp) |
| Series storage and retrieval | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp), [tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |
| Runner Experience creation | [trainer.cpp](../../src/core/base/src/trainer.cpp) |
| DQN usage | [DQN Agents](200_dqn_agents.en.md) |
| Tests | [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) |

## 5. Static Structure

```mermaid
classDiagram
direction LR

class TrainRunner
class BatchExperience
class Learner
class ReplayBuffer
class DefaultReplayBuffer
class PrefetchingReplayBuffer
class ReplayExperienceStorage
class ExperienceQueueController
class ValidIndexManager
class ReplayExperienceSampler
class ReplayPriorityStore
class SumTree
class InitialPriorityCompleter
class ExperienceSampleExtractor
class DeviceTransfer
class EventRecycler

TrainRunner ..> BatchExperience : 生成
Learner --> ReplayBuffer : Push/Sample
ReplayBuffer <|-- DefaultReplayBuffer
ReplayBuffer <|-- PrefetchingReplayBuffer
PrefetchingReplayBuffer o-- ReplayBuffer : decorator
PrefetchingReplayBuffer *-- DeviceTransfer
PrefetchingReplayBuffer *-- EventRecycler
DefaultReplayBuffer *-- ReplayExperienceStorage
DefaultReplayBuffer *-- ExperienceQueueController
DefaultReplayBuffer *-- ValidIndexManager
DefaultReplayBuffer *-- ReplayExperienceSampler
DefaultReplayBuffer *-- ReplayPriorityStore
ReplayPriorityStore *-- SumTree
DefaultReplayBuffer *-- InitialPriorityCompleter
DefaultReplayBuffer *-- ExperienceSampleExtractor
```

`ReplayPriorityStore`, `SumTree`, and `InitialPriorityCompleter` in the diagram exist only with PER enabled. In current DQN, the inner Learner directly holds ReplayBuffer, and the outer Agent coordinates that Learner's lifetime. See [DQN Agents](200_dqn_agents.en.md) for concrete placement.

## 6. Processing Flows

### 6.1 Push and Sample

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant L as Learner
    participant B as DefaultReplayBuffer
    participant Q as N-step Queue
    participant V as ValidIndexManager
    participant S as ReplayExperienceSampler
    participant P as Priority Store
    participant X as ExperienceSampleExtractor

    R->>L: UpdateFromBatch(BatchExperience)
    L->>B: Push(experience, gammas)
    B->>Q: laneごとの遷移を追加
    Q-->>B: 確定したtarget return / terminal
    B->>V: ready rangeを更新
    opt PER
        B->>P: 初期priorityとsourceを確定
    end
    alt warmupと更新条件を満たす
        L->>B: Sample(minibatch_size, beta, gammas)
        B->>V: GetValidIndices1D()
        V-->>B: sampleable indices
        B->>S: SampleIndices(sampleable indices, beta)
        S-->>B: sampled indices / IS weight
        B->>X: ExtractSamples(storage, sampled indices)
        X-->>B: stack/N-stepを組み立て
        B-->>L: ExperienceSamples
        opt PER
            L->>B: UpdatePriorities(item_keys, priorities)
            B->>P: 現generationのleafを更新
            B-->>L: ReplayPriorityUpdateResult
        end
    end
```

### 6.1.1 Variable-Length Windows at Sampling

If two or more components are combined with a window rule, construction rejects the configuration and reports the component count and window-rule presence. Window returns are not expanded into components.

Independently of n-step finalization, Push retains each transition's one-step reward, done/truncated flags, and `BatchActionInfo.info["decision"]`. decision is a bool vector over lanes; if omitted, every lane is treated as making a decision. Dummy slots after truncation store only terminal observations and cannot occur inside a window.

`ReplayBufferConfig.window_rule` is the window rule supplied at construction. The sampler's own RNG uniformly selects a length k of at least 1 up to the maximum returned by the rule. `CreateSampleWindowRule(SampleWindowRuleKind::DECISION, J)` ends that maximum immediately before the next decision, at a done/truncated transition inclusive, or at J, and validates identical actions inside the interval. Extracted `ExperienceSamples.window` contains k, maximum length, discounted reward sum, ending condition, and the stacked observation k steps ahead. Tensor enumeration, CPU/CUDA transfers, and prefetch carry this field too.

With a window configured, the sampleable range has a future-side delay of `max(1, n_step, J)`. Sample, uniform sampling without replacement, sampling-history probes, and counts use the same range. The minimum capacity includes this delay. PER initial-priority completion and eviction statistics retain the existing n-step ready range. Without a rule, the window is empty and no additional randomness is consumed.

Additional variable-window rules are constructed with `CreateSampleWindowRule(SampleWindowRuleKind::ACTION_CHANGE, J)` (the continuous interval with the starting action) and `CreateSampleWindowRule(SampleWindowRuleKind::EPISODE_END, J)` (an interval ignoring both actions and decisions). The former stops immediately before a different-action slot; the latter does not stop at action changes. Both ignore decision flags, include a done/truncated transition before closing, and stop at J. A dummy inside the window is an error. Sampling candidate ranges, uniform selection of k, PER, and transfer contracts are shared across rules. See [RFD0104 validation](../../src/core/base/testdata/rfd0104/README.md) for boundary and shortened-Run checks.

### 6.1.2 Discounted return to the episode end

`ReplayBufferConfig::episode_discounted_returns` lists the fields for discounted returns. The list is empty by default. The reward passed to Push contains `reward_component_count` components plus `episode_only_reward_count` extra columns. Its shape is [lane] if the total is 1 and [lane, total] if the total is 2 or more. The extra columns do not affect n-step returns, windows, initial priorities, or memory scores.

Each field specifies the reward column `reward_column` and discount component `gamma_component` independently. Both default to 0. Under the write lock, Replay computes G backward over the transitions of the same episode still present in the lane, using γ from the terminating Push and the one-step reward of each transition. Termination takes precedence when both termination and truncation occur. For truncation alone, Replay writes only fields with `include_truncated = true`. Overwriting a slot resets its value to 0 and its flag to false.

Sample info contains a floating-point value under `key` (default name `episode_discounted_return`) and a Boolean flag under `key + "_known"`. Empty keys, collisions with other fields or existing keys, and out-of-range columns or components are rejected. Prefetched bundles retain the values from the time of sampling. On admission, top episode memory independently computes the return under the default name and sets the known flag to true for every row. For fields defined only in the main Replay, memory rows contain 0 and false. ReplaceLane fails when Replay has return fields because it receives no γ.

### 6.2 One-Deep Prefetch and CUDA Transfer

```mermaid
sequenceDiagram
    participant L as Learner
    participant P as PrefetchingReplayBuffer
    participant B as Inner ReplayBuffer
    participant W as Prefetch worker
    participant C as CUDA copy stream
    participant U as Consumer CUDA stream

    L->>P: Sample()
    alt cold start
        P->>B: 同期Sample
        B-->>P: CPU samples
        P->>P: target deviceへTransferSamples
        opt target deviceがCUDA
            P->>C: pinned sourceからnon-blocking H2D
            C-->>P: ready event
        end
    else prefetched batchあり
        P->>W: 完了済みfutureをconsume
        W-->>P: device samplesとready event
    end
    P->>W: 次のFetchを1件enqueue
    par 次のFetchをbackground実行
        W->>B: Sample()
        B-->>W: CPU samples
        opt target deviceがCUDA
            W->>C: pinned sourceからnon-blocking H2D
            C-->>W: ready event
        end
    and 現在batchをconsume
        opt ready eventあり
            P->>U: event待ちとrecord_stream
        end
        P-->>L: target device上のsamples
    end
```

Before any future starts, `Push` delegates synchronously to the inner buffer. During prefetch, `Push` shallowly retains BatchExperience already stabilized by Runner and performs write-behind on the same worker FIFO. It does not affect the prefetched batch currently consumed but is applied before the next Fetch.
`UpdatePriorities` waits for in-flight Fetch and queued Push operations before delegating, fixing the ordering of sampling and mutation. At most one future exists at a time; worker exceptions are rethrown to the caller by future `get()` or at the next synchronization boundary.

## 7. Configuration, Lifetimes, Errors, and Performance

### 7.1 Main Settings

| Setting | Meaning |
|---|---|
| Replay capacity | Requested total capacity across lanes, rounded down to a multiple of lane count |
| `reward_component_count` / `needs_return_recompute` | Component count (default 1) and that many bool flags. Components whose flag is true have their returns rebuilt by `FinalizeReturns` with the γ at sampling/consumption time. A configuration whose length differs from the component count is an ERROR. If any flag is true, step-reward snapshots are retained |
| `n_step` | Future horizon of target returns. Must be at least 1. Values below 1 fail at ReplayBuffer construction |
| Sampler type | DQN's `learner.per.enabled = false` draws uniformly from sampleable transitions. `true` draws with probabilities based on priority |
| `per.alpha` | Strength of priority influence on sampling probability |
| `per.initial_priority.fixed.value` | Initial priority of new transitions |
| `per.initial_priority.mode` | `fixed` registers new transitions with the value of `per.initial_priority.fixed.value`, and `max` with the maximum priority. `actor_approx` approximates the TD error using values such as the Actor's Q values to set the initial priority |
| `per.is_weight_norm_mode` | `MAX`, `MEAN` or `NONE` from `ReplayImportanceWeightNormMode`. `ReplayBufferConfig::per` holds a `ReplayPerConfig` with default α of 0.5. DQN passes its configured α (default 0.6) |
| Stack count / keys | Number of past frames and Observation keys to stack |
| MuZero unroll steps | Additional future steps extracted during sampling |
| Prefetch decorator | One-deep prefetch of sampling and target-device transfer |

Concrete Agent Configs and Run configuration artifacts are authoritative for external keys.

`CreateReplayBuffer` validates the `sampler_type`, initial priority, and normalization enums and requires finite, nonnegative α and fixed priority. Direct uniform sampling requires `fixed` initialization. Pass an estimator for prioritized sampling with `actor_approx`.

### 7.2 Storage Lifetimes

Push validates start flags, observations, actions and info for active rows, including terminal observations if any active lane is truncated. Only then does it add new info columns and write active rows in batches by key. It adds no columns when all rows are inactive. After computing discounted returns for each lane, it writes the truncation rows together and resets their discounted returns to zero and known flags to false. This order preserves history boundaries even when a terminal row wraps around and overwrites the start of the episode.

- Runner clones Experiences away from reused Env storage.
- `DefaultReplayBuffer::Push()` copies Observations, Actions, info, and the `episode_start`-derived history start into the same internal slot, retaining them until ring overwrite.
- Each real/dummy write advances the slot generation, resets its source to `none`, and invalidates its leaf. SumTree capacity and key radix both use rounded `actual_capacity`.
- Asynchronous CUDA transfer retains pinned sources until the ready event completes.
- Tensors used on consumer streams receive `record_stream` to prevent early allocator reuse.
- Shutdown collects prefetch workers and outstanding events before destroying storage.

### 7.3 Errors and Concurrency

- Callers of `Sample()` do not start updates until `Size() >= minibatch_size`; ReplayBuffer fails fast on insufficient data.
- Before writing, `DefaultReplayBuffer::Push()` preflights `episode_start` for active rows. Each lane expects true for its first active row and then exactly when the preceding active row had `done || truncated`; a mismatch in any lane fails fast without writing any lane.
- Validate shapes, lane counts, stack keys, index ranges, and priorities at boundaries.
- Background sampling/transfer exceptions are rethrown by future `get()` or at the next synchronization boundary.
- `DefaultReplayBuffer` protects Push with a unique storage lock, Sample with a shared lock on storage and the metadata lock, and Size/priority updates with the metadata lock. Preserve lock order and determinism when optimizing concurrency.
- Optimizations changing Push/Sample/priority-update ordering must make reproducibility and stale-batch semantics explicit.
- `ReplayInitialPriorityHint::GetPayloadCpu()` performs synchronous D2H once for packed `float32[B,K]` as one Tensor and caches that CPU Tensor. ReplayBuffer copies each row into a small opaque array and passes non-owning spans to the Estimator. Concrete Agents define column schemas.

### 7.4 Performance

- Current DQN stores Replay data on CPU and overlaps H2D with CUDA learning using pinned memory and a copy stream.
- Prefetch benefits depend on the ratio of sampling/H2D time to GPU learning time. Always compare with profiling.
- Frame stacking, N-step, and MuZero unroll increase sampling reads and memory bandwidth use.
- PipelineTrainRunner and Replay prefetch are separate one-deep overlaps. When combined, measure separately which work each hides.

### 7.5 Observability

As a `Module`, `ReplayBuffer` exposes storage/PER scalar and Tensor accessors; `PrefetchingReplayBuffer` transparently delegates inner values. Main key groups are:

| Key group | Contents |
|---|---|
| `replaybuffer.storage.*` | State, action, target return, next state, terminal, N-step |
| `replaybuffer.per.total` / `values` / `distribution` | Total priority, leaves, distribution |
| `replaybuffer.per.*_initial_mass_ratio` | Mass ratios of initial sources, including fixed, max, and Actor approximation |
| `replaybuffer.per.actor_completion_*` | Actor-approximation completion attempts, successes, fallbacks |
| `replaybuffer.per.priority_update_stale_drop_count` | Cumulative updates rejected for overwritten generations |
| `replaybuffer.per.last_evicted_never_sampled_ratio` | Fraction of ready slots evicted before sampling in the latest Push |

Known PER scalar keys return `NaN` even when uniform sampling disables PER. Values are not replaced with zero; only unknown scalar keys return `std::nullopt`. See [Observability](140_observability.en.md) for metric definitions, Events, and step axes.

Eviction statistics use ready ranges. Since evicted slots have already been unsampleable during the history-margin period, `last_evicted_never_sampled_ratio` approximately overcounts slots that had a sampling opportunity but were never selected by the margin amount. Using sampleable ranges would structurally produce zero post-wrap evictions, so this approximation is accepted for monitoring provided the margin is small relative to capacity.

### 7.6 Checkpoints

Component step rewards and returns are also excluded from persistence. Component counts and recomputation flags are reconstructed from the new Run's consuming configuration.

The current shared ReplayBuffer is not serialized in Agent archives. Loading a DQN checkpoint initializes these as new:

- Storage contents, slot generations, valid indices, N-step queues
- SumTree, priority sources, Actor-hint completion state
- Sampling RNG
- Prefetch futures, queued Push operations, copy streams, EventRecycler

DQN's warmup latch and PER beta are also excluded. Loading therefore restarts warmup as a new Run with an empty ReplayBuffer, without guaranteeing continuity of sample sequences or learning steps from the old Run. See [DQN Agents](200_dqn_agents.en.md) for archived contents.

### 7.7 Uniform Sampling without Replacement for Probes

`SampleUniqueUniform(out, batch_size, random, gammas)` returns a unique CPU batch sampled uniformly without replacement from sampleable indices, with IS weights set to 1. The caller owns the RNG; ReplayBuffer stores no probe RNG. If insufficient items exist, it returns `false` without changing output or caller RNG. Selecting all indices consumes no RNG, but when a window is configured, selecting each start's length uses the caller RNG. It does not touch the ordinary sampler, priorities, `MarkSampledOnce`, or eviction statistics.

DQN's inner Learner constructs and owns independent `RandomGenerator` Resources from the Agent's base seed and names `plasticity_probe` and `policy_churn_probe`, passing them to each sample call. Their sequences continue across subscription reconfiguration. Policy-churn activation or cadence therefore changes neither ordinary Replay sampling nor plasticity-probe sequences. Each caller's base seed determines reproducibility; ReplayBuffer does not implicitly derive probe sequences from its own seed.

`PrefetchingReplayBuffer` settles accepted Push operations and in-flight prefetch in FIFO order before delegating, without consuming or reordering the ordinary prefetched batch. Probes therefore do not change the ordinary sample sequence.

### 7.8 Probes by Sampling History

`ProbeSamplingHistory(request, random, gammas)` uses the existing `sampled_once_` to partition sampleable entries from the same storage/metadata snapshot into the never-sampled group U and the sampled group S. Ordinary Sample, including prefetched samples, moves entries to S. Replacing an entry with a new generation on ring Push returns it to U. Dummies and history margins are excluded.

`counts` returns both group populations and mean ages. Age is the difference between the lane's write cursor and retained logical index, measured in Pushes to that lane including episode-end dummies. Dummies themselves do not contribute to the average. Empty groups have NaN mean age. Population-only requests create no candidate Tensors, sampling RNG, or Experience batches.

`unsampled_batch_size` and `sampled_batch_size` are independent optional extraction requests. Only requested groups' candidates are retained and sampled uniformly without replacement. Counts must be positive integers, and extraction requires a caller RNG. Insufficient groups return nullopt without invalidating the other group's result. IS weights are 1; the existing extractor reconstructs frame stacks, N-step data, and generation-aware keys. Ordinary sample sequences, sampling history, and PER priorities remain unchanged.

The Prefetching version uses the same FIFO wait as existing probes, settling accepted Push and prefetch operations before delegation while retaining the next ordinary batch. For DQN group extraction, the inner Learner constructs and owns its RNG at construction from the Agent's base seed and name `replay_fit_probe`, retaining it across subscription reconfiguration.

## 8. Tests and Extension Checks

`replay_buffer_test.cpp` checks weights per row in all modes, partial and full fallback, weights after merging, and rejection of invalid construction parameters.

See the [Replay comparison procedure](../../src/core/base/testdata/rfd0228/README.md) for the reference values and sampling checks for batched writes.

- [RFD0121 validation](../../src/core/base/testdata/rfd0121/README.md): component returns and discounts, constant preservation and scheduled recomputation, initial priorities, window rejection, and single-component equivalence.

- [RFD0128 validation](../../src/core/base/testdata/rfd0128/README.md): transfer, traversal, and string formatting of every field; preservation of undefined Tensors on CPU/CUDA; comparison with the original executable.
- [RFD0104 validation](../../src/core/base/testdata/rfd0104/README.md) covers action_change and episode_end windows, termination, dummy slots, ring wrap, and transfers.

Use [RFD0101 validation assets](../../src/core/base/testdata/rfd0101/README.md) for staged comparisons, short actual Runs, and comparison of every key across seven Envs.

Use the public ReplayBuffer tests in [RFD0098 validation assets](../../src/core/base/testdata/rfd0098/README.md) for decision boundaries, termination, truncation, stacking, ring wrap, uniform sampling, and sampleable delay in variable windows. Window additions also cover ordinary transfer, prefetch, and probe paths, preserving the RNG and sample sequence when no rule is configured.

Current [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) contains tests for:

- Multi-Env Push/Sample and valid indices
- N-step, terminals, frame stacks, unroll
- Uniform/PER, IS weights, generation-aware keys, stale priority updates
- Fixed/max/Actor-approximate initial-priority completion and fallback
- Visualization accessors
- Concurrent Push/Sample/UpdatePriorities
- CPU/CUDA device transfer
- Caller-owned probe RNG determinism, isolation between consumers, and no consumption for insufficient requests or all-item requests without a window
- PrefetchingReplayBuffer determinism, FIFO ordering, synchronization with Push/priority updates, and write-behind payload lifetimes
- History-start fail-fast behavior, capacity boundaries, short episodes, pending/wrapped metadata, and a 384-case non-default integrity assay combining stack, N-step, lane count, capacity, Uniform/PER, and CPU prefetch

Preserve the public `ReplayBuffer` contract when changing it. Check same-seed sample sequences, PER metadata, CPU paths, and asynchronous paths when CUDA is available. Tests changing capacity and lane count must check `actual_capacity`, not just requested capacity. Add dedicated regression tests when changing background exception propagation or shutdown order rather than assuming existing coverage.

The 384-case matrix uses `[.][integrity_assay]`, excluding it from the ordinary suite and `[replay_buffer]`. Run all cases as separate processes with `src/core/base/testdata/rfd0078/run_integrity_assay.py`, which records the fixed seed, completion marker, timeout, and exit code per case. See [testdata/rfd0078/README.md](../../src/core/base/testdata/rfd0078/README.md) for the procedure.

### Episode transfer and mixed batches

`CreateReplayBuffer()` returns an `EpisodeReplayBuffer`, which inherits from `ReplayBuffer` and `EpisodeLaneController`. Ordinary callers can use it as a `ReplayBuffer`. `CreateEpisodeCapturingReplayBuffer()` takes an `EpisodeReplayBuffer` so the resulting wrapper can extract the episode that just ended from the lane in the main Replay that received the Push. `TopEpisodeMemory` takes its destination as an `EpisodeLaneController` and replaces a lane in the uniform replay. When a suffix lacks earlier frames, sampling skips the starts that cannot reconstruct a full stack. Sampling includes the last real transition. Truncation retains the pre-reset observation so ordinary TD can bootstrap from it. A true terminal carries no bootstrap value.

`EpisodeCapturingReplayBuffer` passes the sum of rewards in the suffix that can be stored to `TopEpisodeMemory` and copies the suffix only if accepted. `CreateMixedReplayBuffer` draws the requested number of samples from each group, fills any shortfall from the Push destination, and concatenates the samples in group order. It records the source of each row in `replay_index`. Priority updates use the experience key to reach the original Replay. The prefetch wrapper surrounds the mixed Replay. [Top episode memory](216_top_episode_memory.en.md)

Each sampling path encodes its source group in the key it returns. History diagnostics on the main Replay can pass that same key back for priority updates. Before updating multiple PERs, the wrapper calls `ReplayPriorityController::TryValidatePriorityKeys()` on the destinations. It returns `true` after checking the keys, throws for invalid keys, and defaults to `false` for an implementation without preflight support. A previously valid generation that has been overwritten counts as stale at update time. If one destination lacks preflight support, the wrapper updates it first. If two or more lack support, it rejects the request before writing. Nested mixed replays check the underlying destinations and sum the applied and stale counts.

## 9. Related Documents

Use this document for current contracts, ADRs for rationale, and memos for implementation-time requirements and scope.

- [Framework Overview](010_framework_overview.en.md)
- [Runtime Infrastructure and Configuration](100_runtime_and_configuration.en.md)
- [Agents and Learning](110_agents_and_learning.en.md)
- [Neural Networks](130_neural_networks.en.md)
- [Observability](140_observability.en.md)
- [DQN Agents](200_dqn_agents.en.md)
- [Sample Prefetch ADR](../adr/0005-sample-prefetch-stale-per.md)
- [Actor Priority Approximation ADR](../adr/0010-actor-priority-mean-q-approx.md)
- [Generation-Aware Item Key ADR](../adr/0011-generation-aware-replay-item-key.md)
- [Initial-Priority Completion ADR](../adr/0012-replay-initial-priority-hint-completion.md)
- [Sample Prefetch Implementation Plan](../memo/done/0013_sample_prefetch_10rfd.md)
- [Device Transfer Implementation Plan](../memo/done/0020_device_transfer_common_part_10rfd.md)
- [PER Priority Transfer Implementation Plan](../memo/done/0021_replay_per_priority_transfer_10rfd.md)
