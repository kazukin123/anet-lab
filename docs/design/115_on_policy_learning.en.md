<!-- translated-from: 115_on_policy_learning.jp.md blob:702c8f69722d73c7ecf0ffd64bc360bd476d04fc date:2026-12-13 progress:done -->
# Shared components for policy-based learning

> Primary focus: core components for agents that learn policies directly, including action distributions, advantage estimation, and Head composition.

## 1. Introduction

### 1.1 Purpose and scope

This document describes the core components used by agents that learn a policy directly. Their interfaces are independent of any particular agent and are available through the public headers in `anet-core-base`.

| Component | Public header | Role |
|---|---|---|
| `CategoricalDistribution` | [distribution.hpp](../../src/core/base/include/anet/distribution.hpp) | Discrete action sampling, log probability, and entropy |
| `ComputeGae` | [advantage.hpp](../../src/core/base/include/anet/advantage.hpp) | Estimate advantages and value targets using GAE |
| `CompositeHeadFactory` | [nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp) | Combine multiple Heads in one Network |
| `LaneTimeTensorStore::GetAll` | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp) | Read all stored experience with time and lane dimensions |

[PPO agents](230_ppo_agents.en.md) describes a concrete agent that uses these components. See [Agents and learning](110_agents_and_learning.en.md) for the Agent, Actor, and Learner contracts, [Neural networks](130_neural_networks.en.md) for Network construction, and [ReplayBuffer component definitions](150_replay_buffer.en.md#3-component-definitions) for the underlying `LaneTimeTensorStore`.

### 1.2 Responsibilities

- The components perform the calculations. The agent defines the loss, decides when to use a rollout for an update, and owns the optimizer.
- Each component computes on the input device and returns its results on that device. The caller decides whether to read values back to the CPU.
- The caller's Config reads the configuration keys and validates their ranges.

## 2. Action distributions

### 2.1 CategoricalDistribution

`CategoricalDistribution` constructs a discrete distribution from a matrix of logits, shaped `[rows, action_count]`. Each row represents a lane or a single minibatch sample. Adding a constant to every logit in a row leaves its distribution unchanged.

```cpp
const anet::rl::CategoricalDistribution distribution(logits);            // [行, 行動数]
const auto actions = distribution.Sample(random.GetTorchGenerator(device)); // [行]。int64
const auto log_probs = distribution.ComputeLogProb(actions);             // [行]
const auto entropy = distribution.ComputeEntropy();                      // [行]
```

| Method | Result | Shape |
|---|---|---|
| `Sample(generator)` | An action sampled from the distribution. Supply a generator on the same device as the logits. | `[rows]` (int64) |
| `GetMode()` | The most probable action | `[rows]` (int64) |
| `ComputeLogProb(actions)` | Log probability of the supplied action for each row, `log π(a\|s)` | `[rows]` |
| `ComputeEntropy()` | Entropy for each row, `H = −Σ p log p` | `[rows]` |
| `GetProbs()` and `GetLogProbs()` | Probabilities and log probabilities of all actions | `[rows, action_count]` |
| `GetActionCount()` | Number of actions | Scalar |

- The distribution converts logits to float32 before applying `log_softmax`, keeping the probabilities normalized even with half-precision inputs.
- An action with zero probability (negative-infinite logits or probability rounded to zero in float32) contributes zero entropy. All components of the entropy gradient with respect to logits remain finite. The gradient for a zero-probability component is zero.
- For positive probabilities below the smallest normal float32 value, only the argument of the logarithm is raised to that minimum to keep values and gradients finite. When every probability is at least that minimum, the value and gradient are unchanged from `xlogy(p, p)`.
- Log probabilities and entropy retain gradients when the logits require gradients. Callers disable gradients for operations such as action selection.

### 2.2 Errors

| Condition | Where validation fails |
|---|---|
| Logits are undefined, non-floating-point, have rank other than two, or specify fewer than two actions | Construction |
| Actions are undefined, have a non-integer type, or do not have shape `[rows]` | `ComputeLogProb` |

## 3. Advantage estimation

### 3.1 ComputeGae

`ComputeGae` uses generalized advantage estimation (GAE) to compute advantages and value targets. An advantage estimates how much better the action was than the average for that state. It determines the direction and magnitude of the policy update.

The input tensors have shape `[time, lane]`, with the oldest step at time zero.

| Input | Meaning |
|---|---|
| `rewards` | Reward for that time step |
| `values` | Value of the current observation, `V(s_t)` |
| `next_values` | Value of the next observation for that step, `V(s_{t+1})` |
| `terminated` | If true, omit the next observation's value because there are no subsequent returns |
| `episode_end` | If true, stop propagating advantages across this episode boundary |
| `gamma` and `lambda` | Discount factor γ and GAE parameter λ, both in `[0, 1]` |

```text
delta[t]        = rewards[t] + γ · next_values[t] · (1 − terminated[t]) − values[t]
advantage[t]    = delta[t] + γ · λ · (1 − episode_end[t]) · advantage[t+1]      （最後の時刻の次は0）
value_target[t] = advantage[t] + values[t]
```

- `delta` is the one-step TD error. At λ = 0 the advantage equals `delta`, with higher bias and lower variance. At λ = 1, if `next_values[t] = values[t+1]` holds at intermediate steps, the advantage equals the discounted sum of rewards to the episode or rollout boundary, plus the discounted final `next_values` (zero if `terminated`), minus `values[t]`. See [ComputeGae](../../src/core/base/src/advantage.cpp).
- For example, with final reward 4, γ = 0.9 and next value 3, the final value target is [4 + 0.9 × 3 = 6.7](../../src/core/base/src/advantage_test.cpp). This also applies at truncation. At termination the target is 4.
- The returned `GaeResult` contains `advantages` and `value_targets`, both with the input shape. The computation does not track gradients.

### 3.2 Termination and episode boundaries

A truncation, such as a time limit, ends the recorded episode even though the process could have continued. Two flags allow the calculation to bootstrap from the next observation while preventing the advantage of the next episode from propagating across the boundary.

| Situation | `terminated` | `episode_end` | Value supplied in `next_values` |
|---|---|---|---|
| Episode continues | False | False | Value of the next observation |
| Terminal success or failure | True | True | Unused |
| Truncation with bootstrapping | False | True | Value of the observation before Reset |
| Truncation treated as terminal | True | True | Unused |

The caller fills `next_values` from the next stored time step, the observation before Reset, or the observation following the last step of the rollout. Interpretation of Env flags belongs to the caller.

### 3.3 Errors

Validation stops before computation if any input tensor is undefined, has rank other than two, or differs in shape or device from the others. Rewards and values must be floating-point, the masks must be boolean, and γ and λ must lie in `[0, 1]`.

## 4. Head composition

### 4.1 CompositeHeadFactory

`CompositeHeadFactory` combines multiple Heads into the Head of one Network. This lets one Network produce several outputs, such as policy logits and a state value.

```cpp
auto head_factory = std::make_shared<anet::nn::CompositeHeadFactory>(std::vector<anet::nn::CompositeHeadEntry>{
    { .name = "policy", .feature_key = "policy_feature",
      .factory = std::make_shared<anet::nn::LinearHeadFactory>(action_count, "logits", policy_init) },
    { .name = "value", .feature_key = "value_feature",
      .factory = std::make_shared<anet::nn::LinearHeadFactory>(1, "value", value_init) } });
auto network = anet::nn::NetworkBuilder::BuildNetwork(network_config, input_specs, head_factory, seed, device);
```

| Field in `CompositeHeadEntry` | Meaning |
|---|---|
| `name` | Registered name of the child Head. Parameter names start with `head.<name>.`. |
| `feature_key` | The Body output consumed by the child Head (`net.body.output.[key]`) |
| `factory` | Factory for the child Head |

- For each entry, the composite Head passes the tensor identified by `feature_key` as `features` to the child and collects the outputs in a single `TensorDict`.
- The setting `net.body.output.[key] = <branch name>` selects the branch for each child. Pointing two keys at the same branch shares the Body. Selecting distinct branches separates the Bodies using the same code.
- Registering each child by name makes it possible to group parameters by prefix, for example when measuring gradients by group.
- The composite collects the forward executors, Noisy parameter lists, and graph information from the child Heads in order.

### 4.2 Errors

| Condition | Where validation fails |
|---|---|
| No entries, an empty or duplicate name, a name containing `.`, an empty `feature_key`, or a missing factory | Factory construction |
| The Body outputs do not include `feature_key` | `CreateHead` during Network construction |
| Two child Heads produce the same output key | `CreateHead` during Network construction |

To detect duplicate keys, the factory moves each child Head to the device of a dummy feature tensor and runs one forward pass.

## 5. Reading a complete rollout

`LaneTimeTensorStore::GetAll` returns all stored time steps for each key with shape `[stored_time_steps, lane_count, …]`. The returned tensors reference the store's memory directly. Calling it on an empty store fails.

`Append` stores one tensor per key for all lanes in chronological order. A learner that consumes a rollout in one update reads the full store with `GetAll`, performs the update, then empties the store with `Clear`.

## 6. Code map

| Area | Main files |
|---|---|
| Action distribution | [distribution.hpp](../../src/core/base/include/anet/distribution.hpp), [distribution.cpp](../../src/core/base/src/distribution.cpp) |
| Advantage estimation | [advantage.hpp](../../src/core/base/include/anet/advantage.hpp), [advantage.cpp](../../src/core/base/src/advantage.cpp) |
| Head composition | [nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp), [nn_head.cpp](../../src/core/base/src/nn_head.cpp) |
| Tensor storage | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp), [tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |

## 7. Tests

The following tags select tests in `anet-core-base-test`. Device-parameterized tests run on both CPU and CUDA when CUDA is available.

| Tag | Coverage |
|---|---|
| `[distribution]` | Log probabilities and entropy match hand calculations, sampling frequencies match probabilities, and invalid shapes fail validation |
| `[advantage]` | Hand-calculated examples, termination, episode boundaries, λ = 0 and λ = 1, and invalid shapes and ranges |
| `[composite_head]` | Outputs are merged, each key receives the appropriate branch's features, and missing or duplicate keys fail validation |
| `[tensor_store]` | `GetAll` returns stored values in time-by-lane order |

```powershell
out\test\Debug\anet-core-base-test.exe "[distribution],[advantage],[composite_head],[tensor_store]"
```

## 8. Related documents

- [Agents and learning](110_agents_and_learning.en.md)
- [Neural networks](130_neural_networks.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [PPO agents](230_ppo_agents.en.md)
- [Glossary](../../CONTEXT.md)
