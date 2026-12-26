<!-- translated-from: 230_ppo_agents.jp.md blob:19f6d2ba4dadfecae196efb6da47c0ef055069f9 date:2026-12-13 progress:done -->
# PPO agents

> Primary focus: PPOAgent components, Network structure, action selection, rollout collection and updates, configuration, metrics, and persistence.

## 1. Introduction

### 1.1 Purpose and scope

This document describes the PPO Agent family and its first Agent, `PPOAgent`, which implements Proximal Policy Optimization for discrete actions.

PPO and DQN are separate Agent families. DQN learns action values (Q) and uses them to select actions. PPO learns the policy, a mapping from states to action probabilities, directly. Instead of keeping experience in Replay, it collects a rollout under the current policy and consumes it in one update.

See [Agents and learning](110_agents_and_learning.en.md) for the shared Agent, Actor, and Learner contracts, [Shared components for policy-based learning](115_on_policy_learning.en.md) for action distributions, advantage estimation, and Head composition, [Neural networks](130_neural_networks.en.md) for Network construction and configuration, and [Observability](140_observability.en.md) for metric declarations.

### 1.2 Responsibilities

- The PPO family lives in `src/algo/ppo` (library `anet-algo-ppo`, namespace `anet::rl::ppo`). It depends only on core and has no dependencies on sibling families such as DQN.
- Its only public entry point is `anet::rl::algo::InitPpo()` ([ppo.hpp](../../src/algo/ppo/include/anet/algo/ppo.hpp)). The Runner calls it at startup to register `PPOAgentFactory`.
- `PPOAgent` receives experience from the Runner and returns update results. It does not need to know the Runner type (Serial or Pipeline) or evaluation interval.
- The PPO family owns the loss functions and update procedure. It uses core components for action distributions, advantage estimation, and Head composition.

### 1.3 How PPO works

Policy gradients increase the probability of good actions and decrease that of poor actions. The advantage estimates how much better an action was than the average for its state.

Collecting experience takes time, so it is desirable to use a rollout for several training passes. Large updates move the policy away from the one that collected the experience, making the advantage estimates unreliable. PPO limits the size of the change by clipping the new-to-old action probability ratio `r = π_new(a|s) / π_old(a|s)` to `[1 − ε, 1 + ε]` in its objective. This allows multiple epochs per rollout.

## 2. Components

### 2.1 Components and ownership

| Component | Responsibility | Owner |
|---|---|---|
| `PPOAgent` | Creates Actors and the Learner, owns resources, saves and loads state | Run |
| `NetworkModel` | Builds and copies the policy/value Network and tracks the policy version | Agent (shared with Actors and the Learner) |
| `Actor` | Selects actions and attaches the values the Learner needs for the rollout | Runner (created by the Agent) |
| `Learner` | Accumulates rollouts, estimates advantages, runs multiple update epochs, owns the optimizer | Agent |
| `UpdateResult` | Returns statistics for one optimizer step | Update result list |
| `PPOAgentConfig` | Reads and validates configuration | Agent |
| Loss and statistics functions (`ppo_math`) | Pure calculations for policy loss, value loss, approximate KL, and related quantities | — |

The Agent owns the Network Resource. The Learner updates its weights, and training Actors share that Network. Evaluation Actors own copies and refresh them with `Sync()`. The Learner owns the rollout storage and optimizer.

### 2.2 Code map

| Area | Main files |
|---|---|
| Initialization | [ppo.hpp](../../src/algo/ppo/include/anet/algo/ppo.hpp), [ppo.cpp](../../src/algo/ppo/src/ppo.cpp) |
| Configuration | [ppo_config.hpp](../../src/algo/ppo/src/ppo_config.hpp), [ppo_config.cpp](../../src/algo/ppo/src/ppo_config.cpp) |
| Network | [ppo_network_model.hpp](../../src/algo/ppo/src/ppo_network_model.hpp), [ppo_network_model.cpp](../../src/algo/ppo/src/ppo_network_model.cpp) |
| Losses and statistics | [ppo_math.hpp](../../src/algo/ppo/src/ppo_math.hpp), [ppo_math.cpp](../../src/algo/ppo/src/ppo_math.cpp) |
| Action selection | [ppo_actor.hpp](../../src/algo/ppo/src/ppo_actor.hpp), [ppo_actor.cpp](../../src/algo/ppo/src/ppo_actor.cpp) |
| Learning | [ppo_learner.hpp](../../src/algo/ppo/src/ppo_learner.hpp), [ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp) |
| Agent and factory | [ppo_agent.hpp](../../src/algo/ppo/src/ppo_agent.hpp), [ppo_agent.cpp](../../src/algo/ppo/src/ppo_agent.cpp) |
| Shipped configurations | [agent.txt](../../apps/runner/config/agent.txt) (`PPOAgent.@baseline`), [nn.txt](../../apps/runner/config/nn.txt) (`PPO_FC1`, `PPO_FC2`, `Tanh`), [metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt) (`metrics.scalar.@ppo`), [CartPole_ppo.txt](../../apps/runner/config/CartPole_ppo.txt) |

## 3. Network

### 3.1 Policy and value Heads

One Network returns two outputs through its Head.

| Output key | Shape | Contents |
|---|---|---|
| `logits` | `[rows, action count]` | Policy logits for each action. Softmax converts them to probabilities. |
| `value` | `[rows, 1]` | State value, an estimate of the discounted return from the state onward |

The core `CompositeHeadFactory` combines two single-layer Linear Heads. The policy Head (named `policy`) consumes the Body output `policy_feature`, and the value Head (named `value`) consumes `value_feature`.

### 3.2 Shared and separate Bodies

The branches bound to these two keys in the configuration determine whether the policy and value share a Body or have completely separate Bodies. Both use the same code.

```text
# 完全に別（出荷の CartPole の設定）
PPOAgent.net.branch.[policy_body].bind = vector
PPOAgent.net.branch.[policy_body].structure = Flatten > PPO_FC1 > Tanh > PPO_FC2 > Tanh
PPOAgent.net.branch.[value_body].bind = vector
PPOAgent.net.branch.[value_body].structure = Flatten > PPO_FC1 > Tanh > PPO_FC2 > Tanh
PPOAgent.net.body.output.[policy_feature] = policy_body
PPOAgent.net.body.output.[value_feature] = value_body

# 共有層あり（2 つのキーを同じ branch に向ける）
PPOAgent.net.branch.[shared_body].bind = vector
PPOAgent.net.branch.[shared_body].structure = Flatten > PPO_FC1 > Tanh > PPO_FC2 > Tanh
PPOAgent.net.body.output.[policy_feature] = shared_body
PPOAgent.net.body.output.[value_feature] = shared_body
```

- To share a trunk and split afterward, add two branches that `bind` to `shared_body` and direct one output key to each branch.
- To supply different observations, give the two branches different observation keys in their `bind` settings.
- With a shared Body, gradients from the value loss also reach the policy Body. `learner.value_coef` controls their strength.

### 3.3 Network inputs

Each observation key is moved to the device and given a stack axis of length one, yielding `[lane, 1, …]`. PPO uses this layout even though it does not stack observations. Each Body branch starts with a module such as `Flatten` that collapses this axis.

Network construction fails if the Head outputs are not `[rows, action count]` and `[rows, 1]`, for example when the Body leaves the stack axis intact.

### 3.4 Initialization

The Heads use `head.policy.init.*` and `head.value.init.*`. The shipped configuration uses orthogonal initialization with gain 0.01 for the policy and 1.0 for the value Head. The small initial policy weights produce nearly uniform action probabilities and limit initial exploration bias. Each block controls Body initialization through `net.block.[name].init.*`.

## 4. One step

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant A as Actor
    participant E as Env
    participant L as Learner

    loop 毎 step
        R->>A: MakeAction(step, state)
        A-->>R: 行動と、log確率・value・Networkの入力・方策の世代
        R->>E: Step(行動)
        E-->>R: 報酬、次の状態（終端・打ち切りの印）
        R->>L: UpdateFromBatch(step, 経験)
        alt rolloutが埋まっていない
            L-->>R: 空の結果
        else rolloutが埋まった
            L->>L: advantageの推定 → epoch × ミニバッチの更新
            L-->>R: optimizerのstep 1回につき1件の更新結果
        end
    end
```

The rollout length (`rollout.length`) counts experience intakes. A rollout contains `rollout.length × lane count` transitions.

## 5. Action selection

At each step, `Actor::MakeAction` performs the following operations without recording gradients.

1. Move observations to the device and prepare the Network input.
2. Run the Network once to obtain logits and value.
3. Select an action from the distribution defined by the logits. `action_mode = sample` samples from it, while `greedy` selects the most probable action.
4. Apply any forced actions after policy selection.
5. Attach the Learner's inputs to the action information (the info in `BatchActionInfo`).

| Info key | Shape and location | Contents |
|---|---|---|
| `log_prob` | `[lane]`, device | Log probability of the executed action at selection time. It supplies the denominator of the policy ratio during updates. |
| `value` | `[lane]`, device | Value of the observation at selection time, used for advantage estimation and as the reference for value clipping |
| `policy_version` | Scalar (int64), CPU | Version of the policy that selected the action |
| `input.<observation key>` | `[lane, 1, …]`, device | Input passed to the Network and stored in the rollout by the Learner |

- A lane with a forced action records the log probability of that action, keeping the executed action and recorded probability consistent.
- Training Actors (`clone_model = false`) share the Learner's Network. Evaluation Actors (`clone_model = true`) own a copy. The evaluation Runner calls `Sync()` at the beginning of evaluation to copy the current weights and policy version.
- An Actor sharing the Network must run on the Agent's device.

## 6. Rollouts and advantages

### 6.1 Collection

The Learner accumulates experience in two stores.

| Store | Location | Values |
|---|---|---|
| Device store | Agent's device | Network inputs, actions, log probabilities, and values, already on the device from the Actor |
| CPU store | CPU | Rewards, termination flags, and truncation flags packed together for one transfer to the device at the end of the rollout |

The Learner stores the exact input attached by the Actor instead of transferring the observations again. The original and recomputed log probabilities therefore use the same inputs.

An intake fails if experience lacks the PPO Actor's information, as can happen with an Actor from another family. Before storage, the Learner checks that rewards, termination and truncation flags, log probabilities, and values each have one value per lane (`[lane count]`), and that the Actor's device values are on the same device type (CPU or CUDA) as the Agent.

### 6.2 Value of the next observation

Advantage estimation ([ComputeGae](115_on_policy_learning.en.md#3-advantage-estimation)) takes a next-observation value, a termination flag, and an episode-end flag for each step. The Learner uses the first applicable row below.

| # | Condition | Next-observation value | Terminated | Episode end |
|---|---|---|---|---|
| 1 | `next_state.done` is true | Unused (0) | True | True |
| 2 | `next_state.truncated` is true and `learner.truncation_mode = bootstrap` | Value of the observation before Reset (`next_state.obs`) | False | True |
| 3 | `next_state.truncated` is true and `learner.truncation_mode = terminal` | Unused (0) | True | True |
| 4 | Last step of the rollout | Value of the next observation (`next_state.obs`) | False | False |
| 5 | Otherwise | Value stored at the next step | False | False |

- If both `done` and `truncated` are true, row 1 applies.
- A truncated episode, for example at a time limit, could have continued. `bootstrap` estimates its continuation from the value before Reset. Treating truncation as terminal biases the value targets near truncation downward.
- The Learner evaluates the current Network for rows 2 and 4. Row 2 requires evaluation only on steps with a truncated lane. Row 4 requires one evaluation per rollout.

### 6.3 Policy version and lag

`NetworkModel` increments the policy version after each rollout update. An Actor attaches the version used for selection to its action information.

Before training on a rollout, the Learner measures lag for each experience as the current version minus the version that selected the action.

| Configuration | Lag |
|---|---|
| Serial Runner with an Actor sharing the Network | Zero throughout |
| Pipeline Runner with an Actor sharing the Network | One only for the first step of a rollout, because an action selected before the update enters the next rollout |
| Actor with a private copy selecting training actions | Increases after every update |

Training stops before using a rollout whose maximum lag is two or more. The training Runner never calls `Sync()`, so a private copy used for training would keep stale weights. A lag of one still yields a valid ratio because the recorded log probability comes from the policy that selected the action. `policy_lag` reports the mean lag.

## 7. Updates

### 7.1 Procedure

When the rollout is full, the Learner proceeds as follows. T is the rollout length, N the lane count, K `learner.epochs`, and M `learner.minibatch_count`.

1. Check policy lag (§6.3).
2. Transfer rewards and flags to the device together and compute advantages and value targets (§6.2).
3. Flatten the time and lane dimensions into a sequence of `T × N` transitions.
4. Read the time-varying values (`learner.learning_rate`, `learner.ratio_clip_range`, and `learner.entropy_coef`) once at the exp step supplied by the Runner for this intake. Use them for every step of the rollout update.
5. Run K epochs. Shuffle transitions in each epoch and split them into M equal minibatches so each transition appears once. For each minibatch, compute the loss and gradients, apply gradient clipping, and step the optimizer.
6. Increment the policy version and clear the stores.

Construction fails if `T × N` is not divisible by `M`. Transitions are never dropped or rounded away.

### 7.2 Loss

For each minibatch, recompute log probabilities, entropy, and values with current weights and minimize the following loss.

```text
L = L_policy − c_entropy · H + c_value · L_value
```

**Policy loss** (`ComputeClippedPolicyLoss`)

```text
r        = exp(log π_new(a|s) − log π_old(a|s))
L_policy = −mean( min( r · A, clip(r, 1 − ε, 1 + ε) · A ) )
```

- `A` is the advantage, and `ε` is `learner.ratio_clip_range`.
- When the ratio falls outside `[1 − ε, 1 + ε]` in a direction that improves the objective, the clipped term is selected and its gradient is zero. In the direction that worsens the objective, the unclipped term retains a corrective gradient.
- `learner.advantage_norm_mode = minibatch` normalizes each minibatch's advantages to zero mean and unit standard deviation. Their magnitudes depend on the reward scale and training progress, so normalization stabilizes gradient magnitudes. Construction fails if a minibatch would contain fewer than two items.

**Value loss** (`ComputeValueLoss`)

```text
基本      L_value = 0.5 · mean( (V_new − V_target)² )
clipあり  V_clip  = V_old + clip(V_new − V_old, −c, +c)
          L_value = 0.5 · mean( max( (V_new − V_target)², (V_clip − V_target)² ) )
```

- `V_target` is the value target from advantage estimation, `V_old` the value at collection, and `c` is `learner.value_clip_range`.
- `learner.use_value_clip = true` limits large value changes within one rollout.

**Entropy**

`H` is mean policy entropy. Subtracting it in the loss encourages higher entropy and prevents early concentration on a few actions. Increasing `learner.entropy_coef` preserves more exploration.

### 7.3 Gradient clipping and optimizer

- `learner.use_grad_clip = true` bounds the global gradient norm across all parameters by `learner.grad_clip_max_norm`, protecting the policy from unusually large gradients.
- The policy and value share one AdamW optimizer. When `learner.weight_decay` is zero, the update matches Adam. The shipped `learner.adam_eps` is 1e-5.
- `learner.use_fused_optimizer = true` selects fused AdamW.

### 7.4 KL early stopping

With `learner.kl_stop.mode = epoch`, skip the remaining epochs if approximate KL in the last minibatch exceeds `learner.kl_stop.epoch.threshold`. This ends reuse of a rollout once the policy has moved too far from the collecting policy. The check runs only at epoch boundaries.

```text
approx_kl = mean( (r − 1) − log r )
```

This approximation to KL(π_old ‖ π_new) is nonnegative for each transition. The check is disabled in `none` mode.

### 7.5 Update results and learn steps

A rollout update returns one update result for every optimizer step performed.

| Setting | Number of results |
|---|---|
| `kl_stop.mode = none` | `K × M` |
| `kl_stop.mode = epoch` with early stopping | Epochs executed `× M` |

The learn step advances by the number of results returned. Intakes before the rollout fills return an empty list, so the learn step does not advance and no `LearnEvent` is emitted.

## 8. Configuration

The prefix is `PPOAgent`. The shipped defaults in `PPOAgent.@baseline` in [agent.txt](../../apps/runner/config/agent.txt) follow the reference implementation (CleanRL's `ppo.py`). A time-varying value is a constant or an exp-step schedule.

| Configuration key | Type and range | Shipped default | Meaning |
|---|---|---|---|
| `rollout.length` | Integer ≥ 1 | 128 | Rollout length in intakes |
| `learner.epochs` | Integer ≥ 1 | 4 | Passes over each rollout |
| `learner.minibatch_count` | Integer ≥ 1 | 4 | Minibatches per epoch |
| `learner.gamma` | Real, [0, 1] | 0.99 | Discount factor |
| `learner.gae_lambda` | Real, [0, 1] | 0.95 | GAE λ |
| `learner.learning_rate` | Time-varying value ≥ 0 | 2.5e-4 | Learning rate |
| `learner.adam_eps` | Real > 0 | 1e-5 | Optimizer epsilon |
| `learner.weight_decay` | Real ≥ 0 | 0 | Weight decay |
| `learner.use_fused_optimizer` | Boolean | true | `true` updates with fused AdamW, and `false` with ordinary AdamW |
| `learner.ratio_clip_range` | Time-varying value > 0 | 0.2 | Ratio clipping range |
| `learner.use_value_clip` | Boolean | true | `true` also computes the loss with the value change clipped and uses the larger loss. `false` uses the unclipped loss |
| `learner.value_clip_range` | Real > 0 | 0.2 | Clipping range for value changes |
| `learner.entropy_coef` | Time-varying value ≥ 0 | 0.01 | Entropy coefficient |
| `learner.value_coef` | Real ≥ 0 | 0.5 | Value loss coefficient |
| `learner.use_grad_clip` | Boolean | true | `true` limits the global gradient norm to at most `learner.grad_clip_max_norm` before the update. `false` uses the gradient as is |
| `learner.grad_clip_max_norm` | Real > 0 | 0.5 | Maximum gradient norm |
| `learner.advantage_norm_mode` | `none`, `minibatch` | `minibatch` | `none` uses the original advantages. `minibatch` normalizes them within the minibatch being updated |
| `learner.truncation_mode` | `bootstrap`, `terminal` | `bootstrap` | `bootstrap` adds the value of the observation just before the reset. `terminal` treats the continuation value as 0. Both cut the GAE computation at truncations (§6.2) |
| `learner.kl_stop.mode` | `none`, `epoch` | `none` | `none` runs all configured epochs. `epoch` stops the remaining epochs when the approximate KL exceeds the threshold on the last minibatch of an epoch |
| `learner.kl_stop.epoch.threshold` | Real > 0 | 0.015 | Threshold in `epoch` mode |
| `head.policy.init.*` | Initialization settings | Orthogonal, gain 0.01 | Policy Head initialization |
| `head.value.init.*` | Initialization settings | Orthogonal, gain 1.0 | Value Head initialization |
| `actor.[<Actor key>].action_mode` | `sample`, `greedy` | `sample` for `[train]` and `[eval_sample]`, `greedy` for `[eval]` and `[eval_panel]` | `sample` draws actions according to the policy probabilities. `greedy` selects the action with the highest probability |
| `actor.[<Actor key>].clone_model` | Boolean | false for `[train]`, true for evaluation | `true` uses a Network copy synchronized by the Actor. `false` shares the Network with the training side |
| `net.*` | Network settings | Set by the env configuration | Body wiring. Requires `body.output.[policy_feature]` and `[value_feature]`. |
| `nn_viz.*` | Diagram settings | Same as DQN | Network diagram |
| `auto_load_file` | String | Empty | Saved file to load at startup |

- Invalid types and out-of-range values cause construction to fail. The message includes the full key, the supplied value, and the expected range.
- Inactive settings are still read and validated, including `value_clip_range` when `use_value_clip = false`. Switching modes alone is sufficient to activate them.
- Construction fails if the Env's actions are not discrete or there are fewer than two actions.
- The env configuration controls any schedule that reduces the learning rate to zero over the training period. The shipped CartPole schedule decreases linearly from 2.5e-4 to zero at 500,000 exp steps.

```text
A1.learner.learning_rate.type = linear
A1.learner.learning_rate.start = 2.5e-4
A1.learner.learning_rate.end = 0
A1.learner.learning_rate.steps = 500,000
```

## 9. Metrics

### 9.1 Profile

The shipped `metrics.scalar.@ppo` profile ([metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt)) groups PPO metrics. PPO env configurations select it with `metrics.scalar.$`. The DQN keys in `@baseline` make that profile unsuitable for layering onto PPO.

The horizontal axis is exp step. A metric row that reads update results produces one point per rollout by averaging its minibatch values.

### 9.2 Update result keys

Minibatch keys report one value per minibatch. Rollout keys report the same value in every update result for that rollout. Undefined quantities return NaN.

| Tag | Key | Unit | Interpretation |
|---|---|---|---|
| `78_agent_ppo/01_loss_total` | `loss_total` | minibatch | Total loss |
| `78_agent_ppo/02_loss_policy` | `loss_policy` | minibatch | Policy loss |
| `78_agent_ppo/03_loss_value` | `loss_value` | minibatch | Value loss before applying the coefficient |
| `78_agent_ppo/11_approx_kl` | `approx_kl` | minibatch | Distance from the collection policy. Persistent values well above 0.01–0.02 suggest too large an update. |
| `78_agent_ppo/12_kl_first_epoch` | `kl_first_epoch` | rollout | Mean `approx_kl` in the first epoch |
| `78_agent_ppo/13_kl_last_epoch` | `kl_last_epoch` | rollout | Mean `approx_kl` in the last epoch executed |
| `78_agent_ppo/14_epochs_run` | `epochs_run` | rollout | [CPU] Number of epochs run |
| `78_agent_ppo/15_ratio_clip_fraction` | `ratio_clip_fraction` | minibatch | Fraction of ratios outside the clipping range, indicating how often clipping applies |
| `78_agent_ppo/16_value_clip_fraction` | `value_clip_fraction` | minibatch | Fraction of value changes exceeding the clipping range (NaN when value clipping is disabled) |
| `78_agent_ppo/17_ratio_mean` | `ratio_mean` | minibatch | Mean ratio |
| `78_agent_ppo/18_ratio_std` | `ratio_std` | minibatch | Standard deviation of the ratio |
| `78_agent_ppo/19_ratio_max` | `ratio_max` | minibatch | Maximum ratio |
| `78_agent_ppo/20_first_ratio_deviation` | `first_ratio_deviation` | rollout | Maximum absolute deviation of the ratio from one in the first minibatch. It should be near zero for zero policy lag. A large value indicates a different policy at recomputation. |
| `78_agent_ppo/31_explained_variance` | `explained_variance` | rollout | Fraction of target variance explained by the value estimate. Near one is best. Zero or below is no better than predicting the mean. NaN if target variance is zero. |
| `78_agent_ppo/32_value_mean` | `value_mean` | rollout | Mean value at collection |
| `78_agent_ppo/33_value_std` | `value_std` | rollout | Standard deviation of values at collection |
| `78_agent_ppo/34_value_target_mean` | `value_target_mean` | rollout | Mean value target |
| `78_agent_ppo/35_value_target_std` | `value_target_std` | rollout | Standard deviation of value targets |
| `78_agent_ppo/36_value_error_std` | `value_error_std` | rollout | Standard deviation of target minus value |
| `78_agent_ppo/37_bootstrap_value_mean` | `bootstrap_value_mean` | rollout | Mean value of the next observation at the end of the rollout |
| `78_agent_ppo/41_advantage_mean` | `advantage_mean` | rollout | Mean advantage before normalization |
| `78_agent_ppo/42_advantage_std` | `advantage_std` | rollout | Standard deviation of advantages before normalization |
| `78_agent_ppo/43_advantage_norm_abs_max` | `advantage_norm_abs_max` | minibatch | Maximum absolute advantage used in the loss |
| `78_agent_ppo/51_grad_norm` | `grad_norm` | minibatch | Global gradient norm before clipping |
| `78_agent_ppo/52_grad_norm_shared` | `grad_norm_shared` | minibatch | Gradient norm of parameters shared by both Heads (NaN for separate Bodies) |
| `78_agent_ppo/53_grad_norm_policy` | `grad_norm_policy` | minibatch | Gradient norm of the policy Head and parameters feeding only that Head |
| `78_agent_ppo/54_grad_norm_value` | `grad_norm_value` | minibatch | Gradient norm of the value Head and parameters feeding only that Head |
| `78_agent_ppo/55_grad_clipped` | `grad_clipped` | minibatch | One if gradients were clipped, zero otherwise. The mean is the fraction of minibatches clipped. NaN if gradient clipping is disabled. |
| `78_agent_ppo/61_learning_rate` | `learning_rate` | rollout | [CPU] Learning rate used for the rollout |
| `78_agent_ppo/62_ratio_clip_range` | `ratio_clip_range` | rollout | [CPU] Ratio clipping width used for the rollout |
| `78_agent_ppo/63_entropy_coef` | `entropy_coef` | rollout | [CPU] Entropy coefficient used for the rollout |
| `79_agent_policy/01_entropy` | `entropy` | minibatch | Mean policy entropy |
| `79_agent_policy/02_entropy_ratio` | `entropy_ratio` | minibatch | Entropy divided by log(action count). One indicates a uniform policy and zero a policy concentrated on one action. |
| `79_agent_policy/03_max_prob_mean` | `max_prob_mean` | minibatch | Mean probability of the most probable action |
| `79_agent_policy/31_terminated_ratio` | `terminated_ratio` | rollout | Fraction of rollout transitions ending in termination |
| `79_agent_policy/32_truncated_ratio` | `truncated_ratio` | rollout | Fraction ending in truncation. A transition that also terminates counts as terminated. |
| `79_agent_policy/33_episode_end_count` | `episode_end_count` | rollout | Number of episodes ending in the rollout |
| `79_agent_policy/34_policy_lag` | `policy_lag` | rollout | [CPU] Mean policy lag (§6.3) |

### 9.3 Per-action keys

`action_prob_<n>` (mean probability of action n) and `action_freq_<n>` (fraction of minibatch actions equal to n) are per-minibatch values.

- Read n as one or more decimal ASCII digits (`0` through `9`). Leading zeros are allowed. `action_prob_00` refers to the same action as `action_prob_0`.
- Empty n or any non-ASCII-digit character such as a sign, space or full-width digit yields no value, as for an unknown key. This includes `action_prob_-0`.
- If n is below the action count, return that action's value (NaN when statistics are disabled). At or above the action count, return NaN even if the digits exceed the integer range.

The env configuration supplies tags because it determines the action count. CartPole ships `79_agent_policy/10_action_prob_0`, `11_action_prob_1`, `20_action_freq_0`, and `21_action_freq_1`.

### 9.4 Subscriptions and computation

The five [CPU] keys in §9.2 (`learning_rate`, `ratio_clip_range`, `entropy_coef`, `policy_lag` and `epochs_run`) return values regardless of subscription.
Device statistics are enabled by the remaining keys in §9.2 and the per-action keys in §9.3 with ASCII digits only. Indices at or above the action count also enable statistics.

| Keys subscribed to in Train LEARN | Device statistics and readback | Device key values | Five CPU key values |
|---|---|---|---|
| No enabling key, including empty subscriptions, CPU-only keys, unknown keys, invalid index formats or combinations of these | No computation or readback | NaN | Available |
| At least one enabling key | Aggregate on device and copy to CPU once per rollout on first demand | Available, or NaN when undefined | Available |

Subscribing to any gradient breakdown key (`grad_norm_shared`, `grad_norm_policy` or `grad_norm_value`) in Train LEARN computes all three. With none subscribed, the breakdown is skipped even if other statistics are enabled.

### 9.5 Performance measures

The profile reads performance using Runner keys and includes both greedy evaluation (`[eval]`) and sampled evaluation (`[eval_sample]`).

| Tag | Contents |
|---|---|
| `21_eval/11_return_greedy`, `12_return_sample` | Mean evaluation episode return |
| `21_eval/21_ep_steps_greedy`, `22_ep_steps_sample` | Mean evaluation episode length in steps |
| `20_eps/…`, `10_train/…` | Training episode returns, step counts, and episode counts |
| `90_perf/…` | Exp-step throughput and elapsed time |

Greedy evaluation measures the policy's most probable actions, while sampled evaluation measures the policy used during training.

## 10. Evaluation triggers

Evaluation can trigger only on a `LearnEvent` that returns a rollout update. The interval in `run.eval_schedule.[tag].interval` counts learn steps. Evaluation triggers once at the first `LearnEvent` crossing an interval boundary.

Learn steps advance in a batch at each rollout update (§7.5). Even an interval smaller than that batch triggers evaluation at most once per rollout update. With `kl_stop.mode = none`, use a multiple of `K × M` for a regular interval measured in rollout updates.

PPO has no target Network. PPO env configurations disable `[eval_target]` evaluation with `run.eval_schedule.[eval_target].interval = 0`.

## 11. Devices and synchronous transfers

The Agent supports CPU and CUDA. The table lists synchronous transfers between devices when using CUDA. None occur with a CPU Agent.

| Path | Direction | Frequency | Payload |
|---|---|---|---|
| Actor action selection | CPU → device | Once per step | Observations for all lanes |
| Env step | device → CPU | Once per step | Actions for all lanes |
| Truncation value | CPU → device | Only on steps with a truncated lane | Pre-Reset observations and truncation flags (omitted in terminal mode, `truncation_mode = terminal`) |
| End of rollout | CPU → device | Once per rollout | Packed rewards and flags, and final next observations |
| Update result readback | device → CPU | Once per rollout | Packed statistics (omitted without subscriptions) |
| KL stopping check | device → CPU | Once per epoch in `kl_stop.mode = epoch` | One `approx_kl` scalar |

- No synchronous transfers occur inside loops over lanes or rows.
- Minibatch permutation indices and action samples are generated on the device.
- For a small Network and few lanes, the two action-selection transfers per step are expected to make CPU execution faster. This has not been measured.

## 12. Locking

- The shared Network normally runs in eval mode. The Learner holds the Agent's exclusive lock and switches to train mode from the forward pass through the optimizer step of each minibatch. Releasing the lock between minibatches limits how long an evaluation Actor waits in `Sync()`.
- An Actor sharing the Network holds a shared lock during its forward pass. An Actor with a copy holds a shared lock only while copying weights during `Sync()`.
- Actors do not switch between eval and train during action selection.

## 13. Saving and loading

`PPOAgent` saves the format name (`PPOAgent-1`), configuration string, Network, and optimizer. If `auto_load_file` is set, construction loads the Network and optimizer from that format.

| Saved | Omitted |
|---|---|
| Network weights, optimizer state (Adam moments) | Partially collected rollout, policy version, RNG state, step |

- After loading, collection starts with an empty rollout and the policy version starts again at zero.
- Construction fails if the file has a different format name, is missing, or cannot be opened.
- Resuming a `PPOAgent` through Runner checkpoint restoration has not been verified.

## 14. Tests

Run `anet-algo-ppo-test`. Tests accepting a device run on CPU and CUDA, with the CUDA cases skipped if CUDA is unavailable.

| Tag | Checks |
|---|---|
| `[ppo]` | Entire default suite, including the tags below |
| `[ppo_math]` | Losses and statistics agree with hand calculations. Invalid shapes are rejected. |
| `[ppo_network]` | Configuration selects shared or separate Bodies. Input stack axis. Invalid settings are rejected. |
| `[ppo_actor]` | Sampling and greedy selection, action information, forced actions, and clone `Sync()` |
| `[ppo_learner]` | Rollout and update progression, truncation, policy lag, KL early stopping, and metric keys |
| `[ppo_config]` | Defaults and rejection of invalid values |
| `[ppo_save]` | Saving and loading with `auto_load_file`, including optimizer state |
| `[ppo_runner]` | Production Serial and Pipeline Train Runners emit a LearnEvent for each rollout. Lag is zero in Serial and one step in Pipeline. |
| `[ppo_learning]` | Final return on a small task exceeds the initial return |
| `[shipped_config]` | Shipped `PPOAgent.@baseline` defaults and `metrics.scalar.@ppo` keys |
| `[ppo_learn]` (hidden) | Solves a small task on all three seeds (about three minutes in Debug) |
| `[ppo_shipped_cartpole]` (hidden) | Builds the Agent with the shipped `CartPole_ppo.txt`, updates one rollout, and returns values for metric keys |

```powershell
out\test\Debug\anet-algo-ppo-test.exe "[ppo]"
```

```powershell
out\test\Debug\anet-algo-ppo-test.exe "[ppo_learn]"
```

```powershell
out\test\Debug\anet-algo-ppo-test.exe "[ppo_shipped_cartpole]"
```

The test fixture ([ppo_fixture_test.hpp](../../src/algo/ppo/src/ppo_fixture_test.hpp)) defines `CorridorEnv`, a corridor of length eight. Reaching the right end terminates the episode with a reward of one. Episodes truncate at 20 steps. The test has no dependency on the Env library.

## 15. Related documents

- [Agents and learning](110_agents_and_learning.en.md)
- [Shared components for policy-based learning](115_on_policy_learning.en.md)
- [Neural networks](130_neural_networks.en.md)
- [Observability](140_observability.en.md)
- [DQN agents](200_dqn_agents.en.md)
- [Glossary](../../CONTEXT.md)
