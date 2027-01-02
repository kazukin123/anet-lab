<!-- translated-from: 216_top_episode_memory.jp.md blob:d2fc16bb21d2e774b33f764c71f46e643d2e1c42 date:2026-12-16 progress:done -->
# TD, Lower-Bound and Margin Losses for Top Episode Memory

Top episode memory keeps rare, high-return experiences available for training after ordinary replay overwrites them. RND encourages exploration of unfamiliar states. Top episode memory reuses experience the agent has already collected. DQN enables it with `learner.top_episode.enabled`. [RFD0201](../memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) / [RFD0216](../memo/0216_top_episode_sail_form_10rfd.md) / [RND](212_rnd_lifelong_novelty.en.md)

## 1. What the memory stores

`EpisodeCapturingReplayBuffer` forwards each `Push` to ordinary replay and accumulates extrinsic training rewards for each lane. The copyable length is the smaller of `max_episode_length` and the lane capacity in ordinary replay. At truncation, the observation immediately before reset uses one slot, so the capacity available for copying is one less. With `exclude`, truncated episodes do not enter admission.

`TopEpisodeMemory` ranks episodes by the undiscounted reward sum of the copyable suffix. Every mode compares sums rounded to six significant decimal digits. A positive suffix sum qualifies whenever there is a free slot. When memory is full, the incoming episode and the stored entries are ranked together. The candidate is admitted if a stored entry ranks last, and that entry is replaced.

- `tie.mode = newer` evicts the oldest among ties.
- `tie.mode = shorter` keeps the shorter full episode when scores tie. If lengths also tie, it keeps the newer episode.
- `tie.mode = fresh_shorter` ranks unexpired entries above expired entries with the same score. Two unexpired entries follow the `shorter` order, and the oldest expired entry ranks lowest among expired entries with the same score. Expired entries stay in memory and remain available to sample until a candidate replaces them.

An episode's length is the number of active transitions its lane receives from the previous boundary to the current termination or truncation. Rows whose `BatchState::active` is false in an Experience's state are not used for rewards, length, or end-of-episode checks. The lifetime is measured in exp steps from admission to the current admission decision. An entry expires once that difference reaches the configured lifetime. The number of transitions pushed to ordinary replay increases by the number of active rows on each `Push` (all lanes if the field is undefined). Episodes ending in the same `Push` have the same timestamp and are considered in ascending lane order. Admission order determines which entry is newer.

Only after admission does the capture wrapper read the suffix and copy it into the second replay. Transitions at the start of a copy are ineligible for sampling if they lack the history needed for frame stacking. [RFD0218](../memo/0218_top_episode_shorter_on_tie_10rfd.md)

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

The [regular Replay discounted return field](../adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md) is disabled for [top episode replay](../../src/algo/dqn/src/dqn_learner.cpp). Required discounted returns are computed [when copying into memory](../../src/core/base/src/replay_buffer_impl.cpp).

## 2. Which loss applies

`td.mode` selects the TD term for memory rows ([ADR 0102](../adr/0102-top-episode-row-losses-are-configured-per-concern.md)). `none` disables TD, `plain` uses the ordinary target and `sail` adds the following SAIL term to the reward side of the ordinary target.

`b = α × clip(max(G, Q⁻(s,a)) − max_j Q⁻(s,j), clip_min, clip_max)`

Q⁻ is the target network's extrinsic value at the current state. Convert each quantile to real space before taking its mean. Add b once to the n-step return on each memory row and broadcast it across target quantiles. Add the Munchausen term when enabled and apply TBO after completing the target. Ordinary replay rows and skip-window targets receive zero SAIL bonus.

Enable the lower-bound and margin losses independently. The margin loss is `max_j[Q(s,j) + width × 1(j ≠ a)] − Q(s,a)`. Use the online action-selection values, combining extrinsic and detached β-weighted intrinsic values with the same TBO and quantile averaging as action selection. The loss and gradient are zero once the recorded action leads all alternatives by the requested width. Weight the row losses and average over the entire mixed batch.

With `action_mask`, both equations maximize over legal actions only. Top episode SAIL uses maximum extrinsic Q even with combined bootstrapping. If the stored action is the only legal action, margin loss is zero.

Top rows receive no intrinsic or skip loss and have an importance-sampling weight of 1. Only rows drawn from ordinary replay update its priorities. With value decomposition, the lower bound applies to the extrinsic head. [Extrinsic and intrinsic value decomposition](214_value_decomposition.en.md)

Let G be the discounted return from a transition to the episode end. If Q (the mean predicted quantile for QR or IQN) falls below G, the gap incurs a Huber loss. The Huber threshold κ is `learner.quantile_huber_kappa` for QR and IQN, and 1 otherwise. With κ equal to 1 and a gap of 3, the unweighted loss is 2.5 and its derivative with respect to Q is −1. Enabling `learner.use_td_clip` for ordinary TD preserves this lower-bound gradient. When Q reaches or exceeds the target, the lower-bound loss is zero.

With TBO, the algorithm transforms G and compares it with Q in the model's transformed space. If any predicted quantile is negative on the original scale, the mean on that scale can fall below G even when the transformed mean meets its bound.

All-row SAIL applies the same term to regular rows and memory rows with `td.mode = plain`. Combining it with memory-only `td.mode = sail` fails at construction. With both all-row SAIL (`learner.sail.enabled = true`) and memory enabled using `td.mode = plain`, combining memory `truncation_mode = terminal` with all-row `learner.sail.truncation_mode = exclude` also [fails at construction](../../src/algo/dqn/src/dqn_config.cpp). See [DQN Agents §6.6](200_dqn_agents.en.md#66-all-row-sail).

## 3. Configuration and truncation

Prefix each key with `learner.top_episode.` For example, `learner.top_episode.td.mode = sail` uses SAIL for TD on memory rows.

| Key | Default | Purpose and behavior |
|---|---|---|
| `enabled` | `false` | `false` uses ordinary replay only.<br>`true` stores top episodes separately and mixes them with ordinary replay for training. |
| `episodes` | `16` | Maximum episodes retained |
| `max_episode_length` | `4096` | Maximum tail length copied from one episode. With memory enabled, the [minimum](../../src/algo/dqn/src/dqn_config.cpp) is the larger of the n-step length (1 if disabled) and maximum skip length, plus 1 and the lookback in rows of the [ranges requested by the Sample Forwarder](../../src/algo/dqn/src/dqn_learner.cpp) |
| `truncation_mode` | `exclude` | `exclude` omits truncated episodes from consideration.<br>`terminal` considers truncated episodes and computes the discounted return G from rewards through truncation. |
| `tie.mode` | `newer` | How ties are broken. Choose `newer`, `shorter`, or `fresh_shorter` as described in section 1. |
| `tie.fresh_shorter.lifetime_steps` | `8000000` | Entry lifetime for `fresh_shorter`. A signed 64-bit integer of at least 1. Validated in every mode, even when memory is disabled. |
| `batch_size` | `32` | Transitions drawn from top episodes per update. Nonnegative and [schedulable](../../src/algo/dqn/src/dqn_learner.cpp). With memory enabled, the [schedule maximum must be below `learner.replay_batch_size`](../../src/algo/dqn/src/dqn_config.cpp) |
| `td.mode` | `plain` | `none` skips TD loss on memory transitions. With memory enabled, at least one of `lower_bound.enabled` and `margin.enabled` must be `true`.<br>`plain` uses the ordinary extrinsic TD target on memory transitions.<br>`sail` adds the SAIL term from section 2 once to the n-step return to form the extrinsic TD target. |
| `td.sail.alpha` | `0.9` | Scheduled multiplier after clipping |
| `td.sail.clip_min` | `0` | Nonpositive lower limit |
| `td.sail.clip_max` | `1` | Positive upper limit |
| `lower_bound.enabled` | `false` | `false` disables lower-bound loss.<br>`true` penalizes the shortfall only when the stored action's predicted value on a memory transition falls below the discounted return G. |
| `lower_bound.loss_weight` | `1` | Scheduled lower-bound weight |
| `margin.enabled` | `false` | `false` disables margin loss.<br>`true` penalizes memory transitions when the stored action's predicted value fails to lead other actions by at least `margin.width`. |
| `margin.width` | `0.1` | Positive action gap |
| `margin.loss_weight` | `1` | Scheduled margin weight |

When `truncation_mode = terminal` admits a truncated episode, ordinary TD still uses the original truncation flag and adds the continuation value estimated from the observation before reset. The G used by the lower bound and SAIL covers the rewards through truncation. A negative discounted continuation return makes G exceed the full return. Use `exclude` when the remaining discounted return cannot be assumed nonnegative.

With memory enabled, select at least one loss, fix the extrinsic reward scale, and decompose the values if training with intrinsic rewards. The lower bound and SAIL require constant extrinsic γ because stored returns use the admission-time discount. Plain TD and margin allow scheduled γ. All combinations support Munchausen. Mode and range checks also apply while disabled. Weights and α must be finite and nonnegative. Clip limits and width must be finite.

## 4. Logs and verification

The shared `TopEpisodeMemory` reports each completed admission or replacement. The DQN Learner logs one VERBOSE record per notification. `source_lane` and `episode_count` identify the incoming experience. `slot` identifies its destination in memory. The count includes the episode that has just ended in that lane. A replacement record identifies the evicted experience by `replaced_source_lane` and `replaced_episode_count`. Matching these records against the training Atari Env's VERBOSE end records in the same Run shows whether a game that reached room 23 was admitted. For DropMerge, match the Learner's VERBOSE admission record to the DropMerge Env's VERBOSE end record by Run, training lane, and `episode_count`. Read the end reason, score (`episode_score`), and step count (`step_count`) from that Env record. Both records are saved in the Run log file. The default panel hides them. Set the LogPanel display level to `verbose` to see them on screen. Each Env and the replay wrapper count independently. Each starts at 1 per lane and advances once on each termination or truncation, including rejected episodes. The admission record from the Learner also gives the undiscounted extrinsic reward sums for the whole episode and the copied suffix. Subtracting the suffix sum from the full sum gives the net reward omitted from the copy, which can be negative. `38_agent_top_episode/16_rank_lost` counts episodes across the Run that lost admission or rank when scored on the suffix. Neither the difference nor the count identifies the room or time of an omitted reward.

With `episodic_life=true`, a life loss that ends a learning episode while the game continues also produces a numbered record. If the game ends as well, the game-end record accounts for that episode once. With `false`, the Env records game ends and truncations. No additional Trace tracks individual draws or gradients.

Admission and replacement records show the full `episode_length` after `suffix_reward_sum`. Replacement records then identify the evicted entry, with `replaced_episode_length` and `replaced_expired` (1 if expired, 0 otherwise) after `replaced_episode_count`. A warning is emitted for the first episode considered for admission that exceeds the copyable length and has a positive full or suffix sum. It appears once per Run and includes the lane, episode number, full and copyable lengths, and both limits on the copy. In DQN, use `38_agent_top_episode/16_rank_lost` above to check for rank loss caused by the copy limit.

Use `metrics.scalar.@top_episode` on learning updates. A batch with no memory rows or an inactive loss produces no rows for the corresponding loss metrics and EMAs. A zero `03_lb_active` record means all sampled memory rows met the lower bound. Storage metrics apply whenever memory is enabled. `13_return_min` and `14_return_max` report unrounded sums. `16_rank_lost` uses rounded sums for rank comparisons.

| Raw / EMA (38_agent_top_episode) | Definition and condition |
|---|---|
| `05_sail_bonus` / `06_sail_bonus_ema` | Mean SAIL bonus on memory rows, with SAIL enabled |
| `07_sail_active` / `08_sail_active_ema` | Fraction with G above the maximum target extrinsic Q, with SAIL enabled |
| `09_act_match` / `10_act_match_ema` | Fraction where the recorded action strictly leads all alternatives, with memory enabled |
| `17_length_min` | Minimum full episode length among stored entries. Omitted while memory is empty |
| `18_length_mean` | Mean full episode length among stored entries. Omitted while memory is empty |
| `19_length_max` | Maximum full episode length among stored entries. Omitted while memory is empty |
| `20_length_lost` | Cumulative count of episodes that tied the minimum sum and lost on length. Zero for `newer` |
| `21_mg_loss` / `22_mg_loss_ema` | Mean unweighted margin loss on memory rows, with margin enabled |
| `23_mg_active` / `24_mg_active_ema` | Fraction of memory rows with positive margin loss, with margin enabled |
| `25_expired_replaced` | Cumulative count of expired entries replaced. Zero outside `fresh_shorter` |
| `26_expired_count` | Expired entries remaining after the most recent decision, including when the incoming episode was rejected. Zero outside `fresh_shorter` |

## 5. Implementation and validation records

[RFD0218 acceptance verification](../../src/core/base/testdata/rfd0218/README.md) shows how to rerun the Montezuma smoke test and verify its logs.

Use the default `DefaultDQNAgent.learner.top_episode.enabled = false` to train from ordinary replay. The short Breakout Run used the settings below. The reward scale and extrinsic discount remain fixed during training. Each of the two slots retains up to 256 steps from the end of an episode.

```ini
DefaultDQNAgent.learner.top_episode.enabled = true
DefaultDQNAgent.learner.top_episode.td.mode = none
DefaultDQNAgent.learner.top_episode.lower_bound.enabled = true
DefaultDQNAgent.learner.top_episode.episodes = 2
DefaultDQNAgent.learner.top_episode.max_episode_length = 256
DefaultDQNAgent.learner.munchausen.enabled = false
DefaultDQNAgent.reward_scaler.use_dynamic_scaling = false
DefaultDQNAgent.reward_scaler.use_auto_post_scale = false
metrics.scalar.$ = metrics.scalar.@min > metrics.scalar.@top_episode
```

Admission, replacement, mixing, and fallback sampling are in the [replay implementation](../../src/core/base/src/replay_buffer_impl.cpp). The [DQN Learner](../../src/algo/dqn/src/dqn_learner.cpp) applies the extrinsic, intrinsic, and skip losses and logs admissions. [DQN math](../../src/algo/dqn/src/dqn_math.cpp) computes the one-sided Huber loss. The [DQN tests](../../src/algo/dqn/src/dqn_learner_test.cpp) exercise the loss boundary, gradients, and prefetch modes. The [replay tests](../../src/core/base/src/replay_buffer_test.cpp) check pre-reset observations on truncation and sampling after replacement.

Both `tmp_rfd0201_verify1_atari_1` (AtariSmoke-01, Breakout ROM) and `tmp_rfd0201_verify1_dropmerge_1` (DropMerge-01) ran for 8,192 exp steps with 16 training lanes. Episode numbers were consecutive from 1 in every lane. Atari produced 189 end records and 33 admissions including 31 replacements. DropMerge produced 256 end records and 10 admissions including 8 replacements. Each of the 43 admissions matched exactly one end record in the same Run and training lane with the same episode number. The following VERBOSE records omit the timestamps.

> The following format dates from RFD0201. See [§4](#4-logs-and-verification) for the current [adoption log](../../src/algo/dqn/src/dqn_learner.cpp) format.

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
