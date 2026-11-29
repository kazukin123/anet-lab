<!-- translated-from: 216_top_episode_memory.jp.md blob:d040c36c973d6d0de37f7ff8ca544e2ddc7bb17a date:2026-11-29 progress:done -->
# Top Episode Memory and the SIL Lower-Bound Loss

Top episode memory keeps rare, high-return experiences available for training after ordinary replay overwrites them. RND encourages exploration of unfamiliar states. Top episode memory reuses experience the agent has already collected. **Implementation status: planned.** The configuration keys on this page are not available yet. Configuration examples, logs, and measurements will be added during implementation. [RFD0201](../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) / [RND](212_rnd_lifelong_novelty.en.md)

## 1. What the memory stores

`EpisodeCapturingReplayBuffer` forwards each `Push` to ordinary replay and accumulates the extrinsic training rewards for each lane. At a learning episode boundary, `TopEpisodeMemory` ranks the suffix still in replay, limited to `max_episode_length`, by its undiscounted reward sum. The `exclude` setting skips truncated episodes. A positive sum qualifies if there is a free slot or if the sum equals or exceeds the current minimum. Only then does the capture wrapper read the selected transitions from ordinary replay for copying into the second replay. A replacement evicts the lowest-scoring entry, choosing the oldest among ties. Transitions at the start of a copy are ineligible for sampling if they lack the history needed for frame stacking.

Episode ranking and training targets use separate calculations. Late rewards still contribute fully to an episode's rank. For the target of an individual transition, rewards further in the future count less.

```mermaid
flowchart LR
    P[Push] --> C[EpisodeCapturingReplayBuffer]
    C -->|append| R[Ordinary Replay]
    C -->|suffix score at episode end| A{TopEpisodeMemory admits?}
    A -->|yes| X[Copy selected suffix]
    R -->|read on admission| X
    X --> T[Second Replay]
    R --> M[MixedReplayBuffer]
    T --> M
    M --> F[Prefetch]
    F --> L[Learner]
```

A second replay stores one episode per slot. It uses the same n-step horizon, frame stack and reward components as ordinary replay, and samples uniformly. For example, if the requested mix is 32 top transitions in a batch of 256, ordinary replay supplies all 256 until 32 transitions are eligible in top episode memory. Filling every episode slot does not establish eligibility for that draw. [ReplayBuffer](150_replay_buffer.en.md) / [Architecture decision](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md)

## 2. Which loss applies

| `learner.top_episode.mode` | Extrinsic loss on rows drawn from top episode memory |
|---|---|
| `none` | No top episode memory is created |
| `lower_bound` | Lower-bound loss |
| `lower_bound_td` | Lower-bound loss and ordinary TD loss |
| `td` | Ordinary TD loss |

Top rows receive no intrinsic or skip loss and have an importance-sampling weight of 1. Only rows drawn from ordinary replay update its priorities. With value decomposition, the lower bound applies to the extrinsic head. [Extrinsic and intrinsic value decomposition](214_value_decomposition.en.md)

Let G be the discounted return from a transition to the episode end. If Q (the mean predicted quantile for QR or IQN) falls below G, the gap incurs a Huber loss. The Huber threshold κ is `learner.quantile_huber_kappa` for QR and IQN, and 1 otherwise. With κ equal to 1 and a gap of 3, the unweighted loss is 2.5 and its derivative with respect to Q is −1. Enabling `learner.use_td_clip` for ordinary TD preserves this lower-bound gradient. When Q reaches or exceeds the target, the lower-bound loss is zero.

With TBO, the algorithm transforms G and compares it with Q in the model's transformed space. If any predicted quantile is negative on the original scale, the mean on that scale can fall below G even when the transformed mean meets its bound.

## 3. Configuration and truncation

The following design values are under `learner.top_episode.`

| Key | Default | Purpose |
|---|---|---|
| `mode` | `none` | Loss applied to top rows |
| `episodes` | `16` | Maximum episodes retained |
| `max_episode_length` | `4096` | Maximum suffix length copied per episode |
| `truncation_mode` | `exclude` | Whether a truncated episode is eligible for admission |
| `batch_size` | `32` | Top transitions requested per update |
| `lower_bound.loss_weight` | `1` | Weight in lower-bound-only mode |
| `lower_bound_td.loss_weight` | `1` | Lower-bound weight when combined with TD |

`exclude` discards truncated episodes from consideration. `terminal` admits them as candidates and ends the calculation of G at truncation. Ordinary TD still bootstraps using the original truncation flag and the observation immediately after the final action, before reset. This keeps the lower bound tied to observed rewards and allows TD to estimate the continuation value. If future rewards are negative, G at truncation can exceed the return including the continuation. Use `exclude` when the remaining discounted return cannot be assumed nonnegative.

All three active modes (`lower_bound`, `lower_bound_td`, and `td`) require value decomposition when intrinsic rewards are present and a fixed extrinsic reward scale during training. With `none`, top episode memory imposes neither restriction. Both lower-bound modes require a constant extrinsic discount and disabled Munchausen so the bound retains its meaning between storage and learning.

## 4. Logs and verification

The shared `TopEpisodeMemory` reports each completed admission or replacement. The DQN Learner logs one VERBOSE record per notification. `source_lane` and `episode_count` identify the incoming experience. `slot` identifies its destination in memory. The count includes the episode that has just ended in that lane. A replacement record identifies the evicted experience by `replaced_source_lane` and `replaced_episode_count`. Matching these records against the training Atari Env's VERBOSE end records in the same Run shows whether a game that reached room 23 was admitted. For DropMerge, match the Learner's VERBOSE admission record to the DropMerge Env's VERBOSE end record by Run, training lane, and `episode_count`. Read the end reason, score (`episode_score`), and step count (`step_count`) from that Env record. Both records are saved in the Run log file. The default panel hides them. Set the LogPanel display level to `verbose` to see them on screen. Each Env and the replay wrapper count independently. Each starts at 1 per lane and advances once on each termination or truncation, including rejected episodes. The admission record from the Learner also gives the undiscounted extrinsic reward sums for the whole episode and the copied suffix. Subtracting the suffix sum from the full sum gives the net reward omitted from the copy, which can be negative. `38_agent_top_episode/16_rank_lost` counts episodes across the Run that lost admission or rank when scored on the suffix. Neither the difference nor the count identifies the room or time of an omitted reward.

With `episodic_life=true`, a life loss that ends a learning episode while the game continues also produces a numbered record. If the game ends as well, the game-end record accounts for that episode once. With `false`, the Env records game ends and truncations. No additional Trace tracks individual draws or gradients.

In `metrics.scalar.@top_episode`, `38_agent_top_episode/03_lb_active` is the fraction of sampled top rows whose comparison target exceeds Q. A **zero** value record in `lower_bound` or `lower_bound_td` mode means top rows were sampled and none fell below its bound. In these two modes, an update with no top rows produces no value record. In `td` mode the metric is absent even when top rows are sampled, so the absence of a record does not identify whether a draw occurred. Performance verification requires at least one finite value record in the measurement window of each `lower_bound` Run. Zero counts. This condition applies only to those Runs, excluding the pre-implementation baseline and `mode=none`. The fraction cannot establish whether a particular room-23 experience produced a gradient.
