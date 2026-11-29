<!-- translated-from: 216_top_episode_memory.jp.md blob:c276a71f7d6b8d84d262bb8a232db64cc2b6ef20 date:2026-11-29 progress:done -->
# Top Episode Memory and the SIL Lower-Bound Loss

Top episode memory keeps rare, high-return experiences available for training after ordinary replay overwrites them. RND encourages exploration of unfamiliar states. Top episode memory reuses experience the agent has already collected. DQN enables it with `learner.top_episode.mode`. [RFD0201](../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) / [RND](212_rnd_lifelong_novelty.en.md)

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

## 5. Implementation and validation records

Use the default `DefaultDQNAgent.learner.top_episode.mode = none` to train from ordinary replay. The short Breakout Run used the settings below. The reward scale and extrinsic discount remain fixed during training. Each of the two slots retains up to 256 steps from the end of an episode.

```ini
DefaultDQNAgent.learner.top_episode.mode = lower_bound
DefaultDQNAgent.learner.top_episode.episodes = 2
DefaultDQNAgent.learner.top_episode.max_episode_length = 256
DefaultDQNAgent.learner.munchausen.enabled = false
DefaultDQNAgent.reward_scaler.use_dynamic_scaling = false
DefaultDQNAgent.reward_scaler.use_auto_post_scale = false
metrics.scalar.$ = metrics.scalar.@min > metrics.scalar.@top_episode
```

Admission, replacement, mixing, and fallback sampling are in the [replay implementation](../../src/core/base/src/replay_buffer_impl.cpp). The [DQN Learner](../../src/algo/dqn/src/dqn_learner.cpp) applies the extrinsic, intrinsic, and skip losses and logs admissions. [DQN math](../../src/algo/dqn/src/dqn_math.cpp) computes the one-sided Huber loss. The [DQN tests](../../src/algo/dqn/src/dqn_learner_test.cpp) exercise the loss boundary, gradients, and prefetch modes. The [replay tests](../../src/core/base/src/replay_buffer_test.cpp) check pre-reset observations on truncation and sampling after replacement.

Both `tmp_rfd0201_verify1_atari_1` (AtariSmoke-01, Breakout ROM) and `tmp_rfd0201_verify1_dropmerge_1` (DropMerge-01) ran for 8,192 exp steps with 16 training lanes. Episode numbers were consecutive from 1 in every lane. Atari produced 189 end records and 33 admissions including 31 replacements. DropMerge produced 256 end records and 10 admissions including 8 replacements. Each of the 43 admissions matched exactly one end record in the same Run and training lane with the same episode number. The following VERBOSE records omit the timestamps.

```text
[V] env.[train].[1]: Life lost. episode_count=1 lives=4
[V] Top episode admitted: source_lane=1 episode_count=1 slot=0 episode_reward_sum=2 suffix_reward_sum=2
[V] env.[train].[10]: Life lost. episode_count=1 lives=4
[V] Top episode replaced: source_lane=10 episode_count=1 slot=0 episode_reward_sum=2 suffix_reward_sum=2 replaced_source_lane=1 replaced_episode_count=1

[V] env.[train].[0]: Episode truncated. Maximum step count exceeded. episode_score=48 step_count=32 x=0.853448 episode_count=1
[V] Top episode admitted: source_lane=0 episode_count=1 slot=0 episode_reward_sum=0.48 suffix_reward_sum=0.48
[V] env.[train].[2]: Episode truncated. Maximum step count exceeded. episode_score=129.4 step_count=32 x=0.853448 episode_count=1
[V] Top episode replaced: source_lane=2 episode_count=1 slot=1 episode_reward_sum=1.294 suffix_reward_sum=1.294 replaced_source_lane=1 replaced_episode_count=1
```

In the Atari `metrics.jsonl`, `11_count` (occupied slots), `12_transitions` (sampleable transitions), `15_replaced` (cumulative replacements), and `16_rank_lost` (cumulative ranking losses due to suffix length) each had 59 value records. The minimum and maximum suffix scores, `13_return_min` and `14_return_max`, are available once the first episode is admitted. `01_lb_loss` (mean unweighted loss over top rows), `03_lb_active`, and their EMAs `02_lb_loss_ema` and `04_lb_active_ema` each had 50 records from updates that actually sampled top rows. The [implementation record](../memo/0201_top_episode_memory_sil_lower_bound_20impl.md) also records the measurement settings and verdict.

At exp step 640 in the short Atari Run, the occupied-slot count was zero and there was no activity record. The first activity record, at exp step 1,792, was 0.78125 (25 of 32 rows). This Run had no zero-valued activity records.

### Breakout throughput

All Runs used `run.@v5_iqn_impala_x2` in AtariSmoke-01, an RTX 5090, a Release binary, 128 lanes, seed 201, batch size 128, replay ratio 1, γ=0.997, and prefetch. Each entry is the median of 97 throughput readings after the 4,096-exp-step warm-up through exp step 204,096. Each round ran A (before implementation), B (feature off), and C (lower bound on) in that order. Run names append the condition, an underscore, and the round number to `tmp_rfd0201_perf1_`, for example `tmp_rfd0201_perf1_C_1`.

The enabled Runs used `max_episode_length=16384`, 16 episode slots and 32 memory rows per batch. The [acceptance procedure](../../src/core/base/testdata/rfd0201/README.md) reproduces the throughput measurements, episode log matching and tests.

| Round | A (before), exp steps/s | B (off), exp steps/s | C (lower bound), exp steps/s | C occupied slots | C replacements | C finite activity records |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,290.83 | 6,052.16 | 5,532.83 | 16 | 260 | 1,540 |
| 2 | 5,754.23 | 6,137.76 | 5,818.65 | 16 | 237 | 1,540 |
| 3 | 6,064.89 | 6,154.39 | 5,782.12 | 16 | 232 | 1,540 |

The disabled median of 6,137.76 exceeded the baseline minimum of 5,290.83. The enabled median of 5,782.12 was 100.48% of the baseline median of 5,754.23, meeting the 97% criterion. In the first enabled Run, tags `01` through `04` each had 1,540 value records. Tags `13_return_min` and `14_return_max` each had 1,541. Every enabled Run filled all 16 slots and sampled top rows within the measurement window.

### Throughput after review fixes

The three conditions ran for three further rounds using the same baseline binary and settings. Replace `perf1` with `perf2` in the Run names above. The resolved stop settings, automatic stop log and 97 post-warm-up throughput records were checked for every Run.

| Round | A (before), exp step/s | B (off), exp step/s | C (lower bound), exp step/s | C slots | C replacements | C finite activity records |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,143.78 | 4,809.23 | 5,253.86 | 16 | 245 | 1,540 |
| 2 | 5,717.28 | 5,654.29 | 5,721.21 | 16 | 265 | 1,540 |
| 3 | 6,142.08 | 6,305.36 | 5,645.96 | 16 | 248 | 1,540 |

The disabled median of 5,654.29 exceeded the baseline minimum of 5,143.78. With the lower bound enabled, 5,645.96 was 98.75% of the 5,717.28 baseline median, above the 97% threshold. The first enabled Run had 1,540 records each for the loss, active fraction and both EMAs, and 1,541 each for the minimum and maximum stored reward sums.
