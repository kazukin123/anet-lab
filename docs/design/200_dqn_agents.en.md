<!-- translated-from: 200_dqn_agents.jp.md blob:56f6167c37bfe1c1beb21416f7a5e1fc559ead7b date:2026-12-28 progress:done -->
# DQN Agents

> This guide covers DefaultDQN and Rainbow by feature and describes action selection, learning, and synchronization in chronological order.

## 1. Introduction

### 1.1 Purpose

This document explains the structure, action selection, learning updates, model synchronization, and persistence contracts of ANET's DQN Agents, `DefaultDQNAgent` and `RainbowAgent`.
It separates shared Agent contracts from DQN-specific implementations and identifies changes needed when adding a DQN Agent or learning method.

### 1.2 Audience

- Developers changing DefaultDQN or Rainbow configuration/implementation
- Developers adding DQN Actors, Policies, Learners, or Network Heads
- Reviewers checking snapshot synchronization, PER, checkpoints, and metrics consistency

### 1.3 Scope

This document covers the current `DefaultDQNAgent` and `RainbowAgent` and the internal `anet::rl::dqn` components they use.
See [Agents and Learning](110_agents_and_learning.en.md) for shared Agent contracts, [ReplayBuffer](150_replay_buffer.en.md) for shared ReplayBuffer internals, and [Neural Networks](130_neural_networks.en.md) for Network modules.

## 2. DQN Overview and Basic Concepts

### 2.1 Supported Algorithms

This section first outlines learning and exploration methods; [Section 2.2](#22-implementation-layers) onward describes implementation components and their connections. Alongside published algorithms, it covers target computation and exploration-strength configurations available here. It summarizes each method's purpose and basic operations; see the references for derivations, evaluation conditions, and detailed comparisons.

#### 2.1.1 Overview

“Support” in the table means that the method can be selected, not that all methods can be combined or that the original experimental setup is reproduced. Check the actual composition through [Chapter 7](#7-defaultdqn-and-rainbow-composition-and-configuration) and the Run's resolved configuration.

| Method | Main change and purpose | Support in this implementation | Reference paper or implementation |
|---|---|---|---|
| DQN | Approximate Q values with a Network; stabilize learning with Experience Replay and a Target Network | Foundation of both Agents; ordinary Q uses `TDLearner` | [DQN (2015/02)][paper-dqn] |
| Double DQN | Separate bootstrap action selection from value evaluation to reduce maximization bias | `learner.use_double_dqn` in both Agents | [Double DQN (2015/09)][paper-double-dqn] |
| Dueling Network | Represent Q through separate state value V and action advantage A | Selectable in both Agents' Heads | [Dueling (2015/11)][paper-dueling] |
| N-step return | Combine rewards over multiple steps and bootstrap from a later state | `learner.use_n_step` and `learner.n_step` in both Agents | [Rainbow (2017/10), Multi-step learning][paper-rainbow] |
| Prioritized Experience Replay (PER) | Change sampling frequency by priority and correct sampling bias with importance weights | `learner.per.enabled` in both Agents; shared ReplayBuffer stores and samples experience | [PER (2015/11)][paper-per] |
| NoisyNet | Explore by varying Network outputs through learnable noisy weights | DefaultDQN Head projections and NN execution settings ([Section 7.3](#73-defaultdqn-noisy-execution-settings)) | [NoisyNet (2017/06)][paper-noisy] |
| Rainbow | Combine six DQN extensions | `RainbowAgent` remains to check shared component responsibilities and is not used for Runs; differences from the paper are in [Section 2.1.3](#213-rainbow-components) | [Rainbow (2017/10)][paper-rainbow] |
| QR-DQN | Represent a return distribution by learning returns at fixed quantile levels | `QRLearner` in both Agents | [QR-DQN (2017/10)][paper-qr] |
| Implicit Quantile Network (IQN) | Learn a quantile function with quantile level τ as input | DefaultDQN `IQNLearner` | [IQN (2018/06)][paper-iqn] |
| Upper Quantile Exploration (UQE) | Compare actions using an upper quantile or upper-tail mean instead of mean return | DefaultDQN QR/IQN policies ([Section 2.1.5](#215-uqe-action-selection-with-upper-quantiles)) | [Policy implementation](../../src/algo/dqn/src/dqn_actor.cpp); related: [IQN (2018/06), Section 4][paper-iqn] |
| Thompson Sampling | Draw from an uncertainty distribution and choose the best action under that sample | DefaultDQN `ThompsonSampling`; see [Section 2.1.6](#216-thompson-sampling-and-return-quantile-sampling-in-this-implementation) for how return-quantile sampling differs | [Thompson Sampling (2017/07), Chapter 4][paper-thompson] |
| Munchausen RL | Add a log-policy term to reward and combine it with a soft value update | DefaultDQN TD/QR/IQN ([Section 6.3](#63-munchausen-rl)) | [Munchausen (2020/07)][paper-munchausen] |
| TempoRL | Learn how long to repeat an action as well as which action to take | DefaultDQN skip policy ([Section 6.5](#65-defaultdqn-skip-policy)) | [TempoRL (2021/06)][paper-temporl] |
| Random Network Distillation (RND) and intrinsic reward | Use prediction error for a fixed random Network as a novelty signal added to reward | DefaultDQN `intrinsic.enabled` ([Section 2.1.9](#219-rnd-and-intrinsic-reward)) | [RND (2018/10)][paper-rnd], [explanation in 212](212_rnd_lifelong_novelty.en.md) |
| Transformed Bellman Operator (TBO) | Compress Q values and Bellman targets with invertible h to keep the value scale manageable | DefaultDQN `learner.use_tbo` ([Section 2.1.10](#2110-tbo-compressing-q-values-and-targets)) | [TBO (2018/05), Section 3.2][paper-tbo] |
| Optimistic target | Choose a bootstrap policy using scores from the upper return distribution, not only its mean | DefaultDQN `target_policy` and `use_optimistic_target` ([Section 2.1.11](#2111-optimistic-target)) | [Configuration and policy resolution](../../src/algo/dqn/src/default_dqn_agent.hpp), [target computation](../../src/algo/dqn/src/dqn_learner.cpp) |
| Spatial exploration (derived from Ape-X) | Assign different exploration strengths to concurrently running lanes | Per-lane ε in both Agents' Actors; UQE τ in DefaultDQN ([Section 2.1.12](#2112-spatial-exploration-per-lane-exploration-strength)) | [Ape-X (2018/03), Section 3.1][paper-apex], [SpatialLadderSchedule / ActionPolicy](../../src/algo/dqn/src/dqn_actor.cpp) |

See [Section 2.4](#24-actionpolicy-and-dqnactioninfo) for exploration-policy configuration and tau generation, and [Section 6.2](#62-experience-acceptance-and-learning-updates) for integrating RND intrinsic reward.

#### 2.1.2 DQN Basics

DQN approximates the expected discounted return after choosing action a in state s as `Q(s,a)` using a Network. It stores experience `(s,a,r,s')` in Replay and trains on sampled minibatches to move current Q values toward the Bellman target. This is the basic one-step, ordinary-Q form; d is 1 for a true terminal and 0 otherwise. [DQN (2015/02), Methods][paper-dqn]

$$
y = r + \gamma(1-d)\max_{a'}Q_{\theta^-}(s',a')
$$

`θ` denotes the updated online Network's parameters, and `θ⁻` those of the target Network used for bootstrapping. Experience Replay weakens correlations between consecutive experiences and reuses them; the Target Network separates changes in the learned values from changes in their targets. Epsilon-greedy action selection mixes the action with the highest Q value with random actions. [DQN (2015/02), Methods][paper-dqn]

Here, `NetworkModel` manages online/target Networks, `dqn::Learner` computes ordinary-Q loss, and the shared ReplayBuffer stores and samples experience. Ordinary Q selects the concrete `TDLearner` type. Distributional QR/IQN share this intake, learning, and target-synchronization structure ([Section 2.3](#23-online-and-target-networks) and [Section 2.5](#25-dqn-and-replaybuffer)).

#### 2.1.3 Rainbow Components

The original Rainbow combines six components that modify different parts of DQN. [Rainbow (2017/10), Extensions to DQN / The Integrated Agent][paper-rainbow]

```mermaid
flowchart LR
    subgraph T["target計算"]
        direction TB
        DD["Double DQN<br/>行動の選択と価値の評価を分離"]
        N["N-step<br/>複数stepの報酬を使う"]
        DD ~~~ N
    end
    subgraph V["価値の表現"]
        direction TB
        DU["Dueling<br/>Q = V + A − mean(A)"]
        C["C51<br/>固定した収益の値に対する確率"]
        DU ~~~ C
    end
    subgraph E["探索・Replay"]
        direction TB
        NZ["NoisyNet<br/>重みのノイズ振幅も学習"]
        P["PER<br/>抽選頻度と補正重みを変える"]
        NZ ~~~ P
    end
    T ~~~ V ~~~ E
```

This implementation retains `RainbowAgent` as a second Agent for checking responsibility boundaries in shared DQN components; it is not used for Runs. It uses ordinary Q or QR, epsilon-greedy Actors (`EpsilonGreedy` or `0`), and a fixed Greedy target. It has no IQN, Head projection settings (including Noisy selection), reward scaler, observation normalization, stacker, or `nn_viz`. See [Section 7.1](#71-main-differences) for differences between the original composition and the two Agents.

#### 2.1.4 Quantile Learning: QR-DQN and IQN

Ordinary Q learns mean returns; QR/IQN learn their distribution. τ specifies a position in that distribution: τ=0.9 corresponds to the 90th percentile. [QR-DQN (2017/10), Distributional RL][paper-qr]

```mermaid
flowchart LR
    S["観測"] --> TD["通常Q"] --> Q["行動ごとの平均Q"]
    S --> QR["QR-DQN<br/>τの位置は固定"] --> ZQ["N本の分位値<br/>本数は固定"]
    S --> IQN["IQN<br/>τを入力する"] --> ZI["指定したτの分位値"]
    T["問い合わせるτと本数"] --> IQN
```

**QR** learns return values at fixed `τ_i = (i − 0.5) / N`; **IQN** learns a quantile function taking τ as input. Both use quantile Huber loss. QR fixes probability masses and learns return values, whereas C51 fixes return values and learns their probabilities. [QR-DQN (2017/10), The Quantile Approximation / Quantile Huber Loss][paper-qr] [IQN (2018/06), Section 3][paper-iqn]

DefaultDQN selects ordinary Q, QR, or IQN through `quantile_mode`; Rainbow selects ordinary Q or QR through `use_qr`. Quantile outputs are `q_dist`, and their mean is `q`. See [Section 2.4](#24-actionpolicy-and-dqnactioninfo) for IQN tau generation and UQE queries, and [Section 7.2](#72-configuration-groups) for training taus and loss.

#### 2.1.5 UQE: Action Selection with Upper Quantiles

UQE here compares actions through the upper return distribution instead of mean Q. At τ=0.9, a point quantile is the 90th percentile and an upper-tail mean averages approximately the top 10%. [UQEActionPolicy](../../src/algo/dqn/src/dqn_actor.cpp), [MakeRiskBiasedScore](../../src/algo/dqn/src/dqn_math.cpp)

```mermaid
flowchart LR
    Z["収益分布"] --> M["分布全体の平均<br/>平均Qによる選択"]
    Z --> P["指定分位の値<br/>UQE: use_tail_mean=false"]
    Z --> T["指定分位から上側の平均<br/>UQE: use_tail_mean=true"]
    M --> A["score最大の行動<br/>ε探索を適用する前"]
    P --> A
    T --> A
```

QR sorts and extracts quantile values; IQN queries a specified quantile or `[τ,1]`. See [Section 2.4](#24-actionpolicy-and-dqnactioninfo) for time variation and lane placement of τ and subsequent `uqe.epsilon` exploration. [Implementation: MakeUQEActionInfo](../../src/algo/dqn/src/dqn_actor.cpp) For a general explanation of quantile-based policies, see [IQN (2018/06), Sections 3–4][paper-iqn].

#### 2.1.6 Thompson Sampling and Return-Quantile Sampling in This Implementation

Standard Thompson Sampling represents model uncertainty given observed experience with a posterior distribution, samples one model, and selects the best action under it. Unlike epsilon-greedy's uniform random action selection, it explores by comparing sampled values. [Thompson Sampling (2017/07), Chapters 3–4][paper-thompson]

Here, `ThompsonSampling` names a policy using quantiles of the learned return distribution, not a method maintaining a Bayesian model posterior. Non-spatial behavior differs between QR and IQN as follows. [Implementation: ThompsonSamplingActionPolicy / MakeUQEActionInfo](../../src/algo/dqn/src/dqn_actor.cpp)

- **QR** draws one uniform τ from `[0,1]` per call and lane and uses it for all actions. With `uqe.use_tail_mean=false`, compare the values at that quantile. With `true`, compare the means over that quantile and all higher quantiles.
- **IQN**: Place multiple taus across `[0,1]` according to `tau_rule` and compare mean outputs per action. Random placement gives a sample mean; a single tau compares one quantile. Fixed placement uses no randomness for tau generation.

With spatial exploration enabled, both pass each lane's τ to the UQE computation as a lower bound or point quantile. Epsilon randomization also applies separately. [Implementation: ThompsonSamplingActionPolicy / MakeUQEActionInfo](../../src/algo/dqn/src/dqn_actor.cpp) Distinguish outcome variability represented by a return distribution from model uncertainty in standard Thompson Sampling. [IQN (2018/06), Section 2.1][paper-iqn] [Thompson Sampling (2017/07), Chapter 4][paper-thompson]

#### 2.1.7 Munchausen RL

Munchausen RL adds `α τ log π(a|s)` to reward using the log of softmax policy π derived from Q values. α controls the term's strength and τ is the softmax temperature, distinct from IQN's quantile level. Bootstrapping uses policy-weighted `Q − τ log π`, rather than only the largest action value. The DQN formulation clips the log-policy term. This term is generally nonpositive and penalizes more probable actions less; it is different from adding a positive exploration bonus to extrinsic reward. [Munchausen (2020/07), Sections 2, 4 / Appendix B.1][paper-munchausen]

The paper explains the update through implicit KL regularization and an increased action gap, and demonstrates applications to DQN and IQN. [Munchausen (2020/07), Sections 3–4][paper-munchausen] This implementation supports TD/QR/IQN; [Section 6.3](#63-munchausen-rl) defines the first-transition term in N-step returns, distributional targets, and the Network used to compute the policy. The current contract does not allow combining it with Double DQN.

#### 2.1.8 TempoRL and the Skip Policy

TempoRL learns action a and skip length j separately. Skip Q is learned from discounted rewards over the interval and action values at its end. [TempoRL (2021/06), Sections 3.1–3.3][paper-temporl]

```mermaid
flowchart LR
    S["現在の状態"] --> A["primary方策<br/>行動aを選ぶ"]
    A --> J["skip方策<br/>スキップ長jを選ぶ"]
    J --> R["同じaをj step返す"] --> N["次の判断"]
```

N-step changes **the experience length included in the target**; TempoRL changes **how long an action is actually continued**. [Rainbow (2017/10), Multi-step learning][paper-rainbow] [TempoRL (2021/06), Section 3.2][paper-temporl] Select it with `skip.enabled`; primary forward still runs every step during repetition. See [Section 6.5](#65-defaultdqn-skip-policy) for Networks, learning windows, and gradients.

#### 2.1.9 RND and Intrinsic Reward

RND trains a predictor to reproduce a fixed random Network's output, using prediction error as a novelty signal. [RND (2018/10), Section 2.2][paper-rnd] DefaultDQN incorporates it into reward as follows.

```mermaid
flowchart LR
    S["次観測"] --> F["固定した教師"]
    S --> P["学習するpredictor"]
    F --> E["予測誤差"]
    P --> E
    E --> B["正規化・clip<br/>内的報酬 β × (α − 1)"]
    B --> R["学習報酬<br/>Replayへ保存"]
    X["スケール済み外的報酬"] --> R
```

UQE changes action-selection scores. RND changes training rewards. See [212 Novelty Estimation and Intrinsic Reward with RND](212_rnd_lifelong_novelty.en.md) for formulas, scoring/auxiliary-learning order, configuration, metrics, and checkpoint saving and restoration.

#### 2.1.10 TBO: Compressing Q Values and Targets

TBO compresses Q values and targets with an invertible nonlinear transformation h. Rewards are combined in real space, then the result is returned to h space. [TBO (2018/05), Section 3.2][paper-tbo]

```mermaid
flowchart LR
    Q["bootstrap値<br/>h空間"] --> I["逆変換 h⁻¹"]
    I --> V["実空間で<br/>報酬＋割引した価値"]
    V --> H["変換 h"] --> Y["target<br/>h空間"]
```

Select it with `learner.use_tbo`; QR/IQN invert each quantile. The reward scaler changes **reward scale**, while TBO changes **Q-value and target representations**. `TransformHInv` performs inversion and `TransformH` compression. [Implementation: dqn::Learner / QuantileLearnerBase](../../src/algo/dqn/src/dqn_learner.cpp)

#### 2.1.11 Optimistic Target

An optimistic target chooses the next-state bootstrap policy using scores from the upper return distribution. Actor-only UQE changes actual actions; using it in the target policy also changes the selection used to construct learning targets. With Munchausen OFF, select the action with the largest score and evaluate its value/distribution using the target Network. The upper-quantile selection score itself does not directly replace the bootstrap value. With Munchausen ON, mix through a soft policy derived from that score ([Section 6.3](#63-munchausen-rl)). [Implementation: target action selection and value evaluation](../../src/algo/dqn/src/dqn_learner.cpp)

With `use_optimistic_target=true`, DefaultDQN initializes the target policy from `actor.[train].policy`. After copying, it sets `epsilon` and `uqe.epsilon` to zero and changes `EpsilonGreedy` to `Greedy`. It emits one WARN if the source type is neither UQE nor ThompsonSampling. With `use_optimistic_target=false`, it defaults to `Greedy` with `epsilon` zero.

In both cases, `tau_rule` starts at fixed×32 and `full_distribution_query` starts at its default. The configuration then applies `target_policy.*` overrides and fixes `spatial.enabled` at false. [DefaultDQNAgentConfig implementation](../../src/algo/dqn/src/default_dqn_agent.hpp)

#### 2.1.12 Spatial Exploration: Per-Lane Exploration Strength

The idea of different ε values per Actor in Ape-X is applied to lanes within one Actor. [Ape-X (2018/03), Section 3.1][paper-apex] [Implementation: ActionPolicy / SpatialLadderSchedule](../../src/algo/dqn/src/dqn_actor.cpp)

```mermaid
flowchart LR
    subgraph A["Ape-X: Actorごとに配置"]
        A0["Actor 0: εが小さい"]
        A1["Actor 1: εが大きい"]
    end
    subgraph L["本実装: 同じActor内のlaneへ配置"]
        L0["lane 0: εが小さい"]
        L1["lane 1: εが大きい"]
    end
    A0 -.-> L0
    A1 -.-> L1
```

Ape-X's Atari experiments keep ε fixed during training. [Ape-X (2018/03), Section 4.1][paper-apex] Here, select `spatial.enabled` and place endpoints `first`/`last` using `linear` or `log`. Endpoints can vary over time; DefaultDQN also extends this to UQE ε/τ. Time variation and lane placement are configured independently ([Section 2.4](#24-actionpolicy-and-dqnactioninfo)). [Implementation: per-lane epsilon-greedy / UQE settings](../../src/algo/dqn/src/dqn_actor.cpp)

### 2.2 Implementation Layers

`DefaultDQNAgent` and `RainbowAgent` both implement `AgentBase` and the shared `rl::Learner`. `CreateLearner()` returns the outer Agent itself, which manages shared mutexes and pre/post-processing before delegating updates to an inner `dqn::Learner`. Both Agents call `DqnComponentAssembler`, supplying Head initialization and projection on each call. When RND is enabled, the target and predictor structure diagrams are recorded at the same time as the primary one. DefaultDQN creates the intake, visualization, and Actor Perception paths and checks their output specs, then selects the Head with `SelectHeadFactory`. It uses the visualization Perception output specs as Network inputs, adding `taus` for IQN. It creates the Learner with `InitializeLearner` and records the structure diagram with `RecordNetworkStructure`. See [Network input specs](#24-actionpolicy-and-dqnactioninfo) and [Perception construction and spec checks](135_forwarder_and_perception.en.md#61-construction).

The five shared DQN roles are learning, action selection, the Network, assembly, and shared computation. Both concrete Agents combine these components. Neither `DefaultDQNAgent` nor `RainbowAgent` inherits from the internal `dqn::Learner`.

### 2.3 Online and Target Networks

`dqn::NetworkModel` holds online and target Networks. The Actor selects actions using either the online or the target Network as specified by the `network` setting in its catalog entry. Learner computes current values with online and bootstrap values with target. Target updates follow learning according to `soft_update_tau` or `hard_update_interval`.

Heads and Learners combine as follows:

| Configuration | Output | Learner |
|---|---|---|
| Ordinary Q | Per-Action `q` | `TDLearner` |
| QR-DQN | Per-Action/quantile `q_dist` and mean `q` | `QRLearner` |
| IQN | `q_dist` for injected taus and sample-mean `q` | `IQNLearner` |
| Dueling | Q combining value and advantage | Can combine with TD, QR, or IQN |

Learner settings combine Double DQN, N-step, PER, gradient clipping, AMP, and more. Do not infer every combination from the name Rainbow alone; inspect each Run's resolved configuration.

### 2.4 ActionPolicy and DQNActionInfo

`ActionPolicy` performs Network forward and Action selection, combining Actions, Q values, quantiles, and related data into `DQNActionInfo`. Shared implementations include epsilon-greedy, UQE, and Thompson Sampling. In DefaultDQN and Rainbow, each call to `CreateActor` creates a policy from the catalog entry’s `policy` settings. That Actor owns the policy. The Agent owns the policy for learning targets, which the Learner references.

For DefaultDQN IQN, each Policy generates taus according to `tau_rule` (`num_taus` and `random|fixed|stratified|systematic|antithetic`), injecting them into a shallow Observation copy before forward. `random` draws each point independently and uniformly from the whole range. `stratified` independently samples one point per equal-width stratum; `systematic` uses equally spaced points sharing one phase per row; `antithetic` generates pairs mirrored around the range midpoint, with one final independent point for odd counts. `fixed` deterministically uses interval midpoints without consuming RNG. The policy defaults to random×32 in code. Target policy initialization resets it to fixed×32. For evaluation, `actor.@eval_base` in the shipped `agent.txt` selects fixed×32. UQE evaluates the time-varying tau and uses the resulting value as its lower bound: `uqe.use_tail_mean=true` scores actions by the mean from that bound to 1; `false` fixes all points at the bound and uses `Zτ`. Non-spatial Thompson uses `[0,1]`; spatial Thompson uses per-lane lower bounds. Tau placement mode and the time-varying value `uqe.tau` are separate settings. Thompson's `uqe_tau` metric is always NaN.

IQN+UQE supports optional `full_distribution_query`, disabled by default. When enabled, risk taus and full `[0,1]` taus are concatenated for one forward. `q_values`/`uqe_values`/`q_quantiles` represent risk outputs; `full_q_values`/`full_q_quantiles` represent full outputs. The Head's mean `q` over the combined set is not used. Point-UQE risk queries collapse to one equivalent α. Non-IQN modes retain the enabled setting dormant and ignore it, so changing quantile mode requires no simultaneous change. With IQN enabled, choosing a non-UQE Policy while full queries remain enabled is a configuration error.

The DefaultDQN Actor moves observations to its device and writes them with start markers to its series store. It builds a bundle at the latest row and passes it through the action-selection Forwarder. The policy and auxiliary information use the resulting Perception. If the action column is requested, it writes the action index after skip and forced actions to the latest row. The Rainbow Actor moves observations to its device and passes them to the policy.

DefaultDQN supplies the visualization Perception output specs to the Network and checks the action-selection and Sample outputs against them at construction. Observations requested by range have shape `[S, *frame_shape]` even when `perception.block.[stack].count` is 1. Storage uses the Env's single-frame specs. See [Forwarder and Perception](135_forwarder_and_perception.en.md#61-construction).

Under the shared lock, the function returned by `GetTensorDictFunction` inspects every selected key. For a CUDA destination with at least one CPU input and all defined inputs on the CPU or destination, it requests nonblocking CPU transfers on the current stream, records an event after the copies, then submits inference. It waits once for that event before returning. Other inputs, including those on another CUDA index, follow the usual `TensorDict::To` path. A partial transfer or failure to verify the event requires waiting for that stream. Failure to establish completion is fatal.

ProfiledValue root constants use a bare value such as `epsilon = 0.05`; `type` defaults to `constant`. With a nonconstant effective type, the bare value is retained in `value` but is not used for evaluation or typed dumps. A bare value alone cannot switch the type to constant: specify both `epsilon.type = constant` and the intended bare value. Phase constants use `phase.[name].value`.

Time-varying values are ProfiledValues at `epsilon`, `uqe.epsilon`, and `uqe.tau`. Select spatial exploration with `spatial.enabled`; set lane endpoints with `spatial.scale=linear|log`, `spatial.epsilon.first/last`, `spatial.uqe.epsilon.first/last`, and `spatial.uqe.tau.first/last`. Endpoints are also ProfiledValues. `SpatialLadderSchedule` evaluates them and constructs the ladder, reusing Tensors for constant endpoints. Existing lane assignment is retained; a single lane uses first.

Log ladders linearly rescale the sequence generated from `max(endpoint, 1e-4)` to the requested endpoints. If clamped endpoints are equal, they use linear interpolation between the requested endpoints. If both are at least the floor, the existing generation path is retained. DropMerge and LunarLander last=0 remain exactly zero, with intermediate lanes also changing from the old sequence. `epsilon`, `uqe_epsilon`, and `uqe_tau` return the active lane mean; each also exposes `_lane_min` and `_lane_max`. Recognized metrics unused by the policy return NaN.

#### Specifying Active Rows

DefaultDQN replaces the legal-action mask with all true only in rows where `BatchState::active` is false, and runs inference and exploration for all lanes. The caller discards the actions and accompanying information of inactive rows. Forced actions that target inactive rows are rejected. An Actor that uses any of the following stops when it receives an inactive row, before updating its history or policy.

- Perception that references past rows (such as FrameStack with two or more frames, or previous actions; a single frame is allowed)
- `DefaultDQNAgent.skip.enabled=true`
- The combination of `noisy.mode=sample` and `noisy.hold=episode` for action selection

The Rainbow Actor and Learner and the step diagnostics of DQN Agents also stop on inactive rows.

DefaultDQN learning uses only active rows to check legal actions at truncation and to update the statistics of current and next observations, the reward scaler's statistics and clip rate, intrinsic rewards, and Replay. Discounted sums of inactive lanes are retained. The increment to the number of updates is multiplied by the number of active rows divided by the lane count. If all rows are inactive, the update result is empty and neither statistics nor diagnostics advance. If the field is undefined or all rows are active, the existing increment is used. Warm-ups and similar settings follow the step counts passed by the caller.

### 2.5 DQN and ReplayBuffer

Inner `dqn::Learner` owns the shared CPU ReplayBuffer, Pushes Experiences, then checks warmup, sampleable count, and update credit. While updates are possible, it samples minibatches, transfers them to the learning device, and computes TD or quantile losses. [ReplayBuffer](150_replay_buffer.en.md) is authoritative for N-step, frame-stack, generation-aware item-key, PER, and prefetch contracts.

When PER is enabled and the initial priority mode is `actor_approx`, every Actor created by the Agent, regardless of the catalog entry’s name or purpose, builds a DQN-specific `float32[B,5]` hint from the existing forward. The combined-mode columns are listed below. In decomposed mode, the first three hold extrinsic-Head values and the two intrinsic columns are also used:

| Column | Value |
|---:|---|
| 0 | Action score of the Action actually selected |
| 1 | `max_a` action score when OFF; soft state value with Munchausen ON (h-space with TBO) |
| 2 | Munchausen bonus in real space; 0 when OFF |
| 3 | Intrinsic-Head Q_sa; 0 in combined mode |
| 4 | V_q of the intrinsic Head. The value is 0 in combined mode. |

Shared ReplayBuffer transports opaque rows; only DQN's `InitialPriorityEstimator` validates and decodes `K = 5`. After N-step finalization, it adds the starting hint's bonus once to finalized returns and estimates pre-Learner raw priority using the bootstrap hint's state value and discount. True terminals retain the bonus and omit only bootstrap. With TBO, state values are converted back to real space for composition, then the completed target is transformed to h-space.

Ordinary Q and QR use the existing mean Q for hints. IQN with UQE uses the same risk-biased action score as action selection. `uqe.use_tail_mean=true` uses the upper-tail mean and `false` uses `Zτ`. Even with full queries, the Actor Q hint does not use the full-distribution mean. Munchausen approximates the soft value from this score without another forward pass. Even for forced actions, the Actor finalizes the action before writing its Q and bonus into the hint. `ActorActionValueConfig` holds the shared `MunchausenConfig`, TBO, discount, value decomposition and β settings. `ActorQHintConfig` controls hint output and the policy for extrinsic bootstrapping under decomposition. `munchausen.enabled` controls the Munchausen calculation and `ActorQHintConfig::enabled` controls hint emission. Only the Learner uses the shared `log_policy_mode`. Rainbow disables Munchausen and emits the same five columns when PER uses `actor_approx` initial priorities. With `action_mask`, state and soft values use only legal actions. Recomputation after forcing uses the same mask in the action's aux data.

Learning-side `learning_rate`, `weight_decay`, `gamma`, `munchausen.alpha`, `munchausen.entropy_tau`, and `model.soft_update_tau` are evaluated from `exp_step` at the start of `UpdateFromBatch`, including during warmup. They update lr in all optimizer groups and decay in ordinary groups; σ groups retain fixed `noisy_weight_decay`. Soft updates receive the current τ. Only `per.beta` starts with its step-0 value and is evaluated at the end of each update for the next sampling request. Sampling-request order, including prefetch, is unchanged.

`MunchausenConfig` declares time-varying values; `MunchausenValues` holds evaluated values. Actor also evaluates γ, α, and entropy_tau at its own `exp_step`, retaining them in `DQNActionInfo`; `To` carries them forward. Forced actions are applied on the same device as the policy output. Step diagnostics obtain these values through existing `GetScalar` calls to compute current hints, returns, and bootstrap discounts. Scheduled γ also retains reward sequences pending completion and matches the γ at bootstrapping.

`$agent` exposes `learning_rate`, `weight_decay`, `soft_update_tau`, `gamma`, `munchausen_alpha`, and `munchausen_entropy_tau`. Checkpoint optimizer-option comparison/override, RewardScaler initialization, and initial-horizon logging use step-0 values. ProfiledValue bounds validate endpoints. Soft updates with spectral normalization allow a constant 1, while all scheduled endpoints must remain in [0,0.1].

The internal `dqn::Learner` sets `needs_return_recompute` for each component when it constructs the shared ReplayBuffer, based on whether that component's discount is constant or scheduled. At sampling time, it reconstructs returns from the stored per-step rewards for scheduled components. Constant components use the returns stored at Push.

For QR and IQN, the priority written back to PER is computed from the absolute difference between the mean of the current quantiles and the mean of the target quantiles, plus `per.eps`. This calculation does not average the absolute errors of individual quantile pairs.

## 3. Component Definitions

| Component | Definition |
|---|---|
| `DefaultDQNAgent` | Configurable DQN Agent combining scalers, the target policy, Train Actor snapshots, and more |
| `IntrinsicRewardCoordinator` | Private component nested in DefaultDQN. It handles intrinsic reward scoring, β, auxiliary learning, diagnostics, saving and loading, and scoring and snapshots for Evaluation Trace. |
| `RainbowAgent` | A second Agent for checking the division of responsibilities among shared DQN components. It is unused in Runs. |
| `DqnComponentAssembler` | Shares Head, Policy, Actor, and Learner construction and value routing without accepting concrete Agent config types |
| `DiagnosticDemandTable` | Holds subscription parsing, intervals, gates, and requests for one fixed-metric group |
| `NetworkModel` | Resource combining online/target Networks, target updates, and save/load |
| `DQNActionInfo` | ActionInfo carrying Actions, Q auxiliaries, Replay initial-priority hints, evaluated γ/Munchausen values, and snapshot diagnostics |
| `SpatialLadderSchedule` | Owns time-varying endpoints and spacing, retaining lane Tensors and statistics |
| `ActionPolicy` | Base component selecting Actions from Network outputs |
| `dqn::Actor` | Actor implementation combining the series store, Forwarder, Policy, Network, RNG and synchronization state |
| `dqn::Learner` | Internal Learner combining the single-batch update flow, scalar Q computation, ReplayBuffer, optimizer, update credit, target synchronization, and PER updates |
| `TDLearner` | Concrete type selected for ordinary Q. It prepares the ReplayBuffer and optimizer and defines no overrides. Its base, `dqn::Learner`, handles targets, errors, forward passes, and TBO transforms |
| `QuantileLearnerBase` / `QRLearner` / `IQNLearner` | Compute target quantiles and method-specific quantile Huber losses |
| `GenerateTaus` | Free function that generates taus on the specified device using the five IQN tau placement modes. Its overloads accept a fixed range or per-lane lower bounds |
| `RewardScaler` / `ObservationNormalizer` | DefaultDQN Experience preprocessing and Network-input normalization |

## 4. Code Map

| Area | Main files |
|---|---|
| Shared DQN parts | [Learning](../../src/algo/dqn/src/dqn_learner.hpp), [Action](../../src/algo/dqn/src/dqn_actor.hpp), [Network](../../src/algo/dqn/src/dqn_network_model.hpp), [Assembly](../../src/algo/dqn/src/dqn_assembler.hpp), [Shared computation](../../src/algo/dqn/src/dqn_math.hpp), [configuration types (dqn_config.hpp)](../../src/algo/dqn/src/dqn_config.hpp) |
| DQN Head | [dqn_heads.hpp](../../src/algo/dqn/src/dqn_heads.hpp), [dqn_heads.cpp](../../src/algo/dqn/src/dqn_heads.cpp) |
| DefaultDQN | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp), [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) |
| Rainbow | [rainbow_agent.hpp](../../src/algo/dqn/src/rainbow_agent.hpp), [rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) |
| ReplayBuffer | [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp), [replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp), [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| Intrinsic reward | [intrinsic.hpp](../../src/core/base/include/anet/intrinsic.hpp), [intrinsic.cpp](../../src/core/base/src/intrinsic.cpp), [intrinsic_rnd.hpp](../../src/core/base/src/intrinsic_rnd.hpp), [intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp). See [Intrinsic Reward](212_rnd_lifelong_novelty.en.md) |
| Series storage and retrieval | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp), [tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |
| Runner configuration examples | [apps/runner/config](../../apps/runner/config) |
| DQN tests | `dqn_*_test.cpp` for individual DQN roles and concrete Agents, [dqn_test.cpp](../../src/algo/dqn/src/dqn_test.cpp), [dqn_actor_test.cpp](../../src/algo/dqn/src/dqn_actor_test.cpp) (exploration ladder), [intrinsic_test.cpp](../../src/core/base/src/intrinsic_test.cpp) and [tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp) |


## 5. Static Structure

```mermaid
classDiagram
direction LR

class AgentBase
class LearnerInterface
class DefaultDQNAgent
class RainbowAgent
class IntrinsicRewardCoordinator
class LifelongNoveltyEstimator
class DqnComponentAssembler
class NetworkHeadFactory
class DiagnosticDemandTable
class DqnNetworkModel
class ActionPolicy
class DqnActor
class DqnLearner {
    step_t learn_step_
    float current_per_beta_
}
class TDLearner
class QuantileLearnerBase
class QRLearner
class IQNLearner
class ReplayBuffer
class Optimizer

AgentBase <|-- DefaultDQNAgent
AgentBase <|-- RainbowAgent
LearnerInterface <|.. DefaultDQNAgent
LearnerInterface <|.. RainbowAgent
DefaultDQNAgent ..> DqnComponentAssembler : 構築
RainbowAgent ..> DqnComponentAssembler : 構築
DqnComponentAssembler ..> NetworkHeadFactory : 生成
DqnComponentAssembler ..> ActionPolicy : 生成
DqnComponentAssembler ..> DqnActor : 生成
DqnComponentAssembler ..> DqnLearner : 生成
DqnLearner *-- DiagnosticDemandTable
DefaultDQNAgent *-- IntrinsicRewardCoordinator
IntrinsicRewardCoordinator *-- LifelongNoveltyEstimator
DefaultDQNAgent *-- DqnNetworkModel
RainbowAgent *-- DqnNetworkModel
DefaultDQNAgent *-- ActionPolicy : target用
RainbowAgent *-- ActionPolicy : target用
DefaultDQNAgent *-- DqnLearner
RainbowAgent *-- DqnLearner
DefaultDQNAgent ..> DqnActor : 生成
RainbowAgent ..> DqnActor : 生成
DqnLearner <|-- TDLearner
DqnLearner <|-- QuantileLearnerBase
QuantileLearnerBase <|-- QRLearner
QuantileLearnerBase <|-- IQNLearner
DqnLearner *-- ReplayBuffer
DqnLearner *-- Optimizer
DqnLearner --> DqnNetworkModel
DqnActor *-- ActionPolicy
DqnLearner --> ActionPolicy : target用
```

`LearnerInterface` denotes shared `anet::rl::Learner`; `DqnLearner` denotes internal `anet::rl::dqn::Learner`. The outer Agent is the Run-facing Learner facade, acquiring the shared mutex before invoking inner Learner.

## 6. Main Flows

### 6.1 Actor Creation and Action Selection

For [per-child queries](110_agents_and_learning.en.md), DefaultDQN returns `NeedsObservation(key) == false` only for observation keys dropped at intake and read by no other component. Keys read by normalization before removal and the full original observations passed to active RND remain required. The first call rejects missing required keys by name. Configurations that read past rows still reject inactive rows.

If Perception retains `action_mask`, DefaultDQN checks the [Env contract](120_environments.en.md) and the Actor and Learner series at construction. A series of that name must originate from the same Env key and end at the current row. If `has_stack_axis` is true, it uses the final row of `[B,S,A]`. Rainbow uses the Env's `[B,A]`. Q, skip and RND can explicitly bind the mask as input. An unused mask produces no warning. Removing it with `DropKeys` disables DQN legality checks and restrictions and excludes `action_mask` from replay storage. Evaluation Runner checks for forced actions and RND inputs follow the Env observation.

Greedy, UQE and Thompson select the legal action with the highest respective score, breaking ties by lowest index. ε exploration samples uniformly from legal actions per lane. The Actor stops before selection if a CPU observation has no legal actions. At truncation the Agent also checks the next observation with `done` false before inserting it into Replay. During training a row without legal actions has value 0. Double DQN online selection, QR and IQN quantiles, value decomposition and skip window endpoints all select among actions legal in the corresponding state and gather the original values. Diagnostics also [aggregate legal actions only](140_observability.en.md).

```mermaid
sequenceDiagram
    participant R as Runner
    participant G as DQN Agent
    participant A as DQN Actor
    participant S as 行動選択用Forwarder
    participant P as ActionPolicy
    participant N as Actor Network

    R->>G: CreateActor(actor_request)
    G->>G: カタログ項目のpolicyからPolicyを作り、source Networkを選ぶ
    opt DefaultDQN
        G->>G: 単フレームと行動のspecからForwarderを作成
    end
    opt modelを複製
        G->>N: sourceからcloneを作成
    end
    G-->>R: DQN Actor
    R->>A: MakeAction(step_counts, batch_state)
    A->>A: DefaultDQN Train snapshotを判定
    alt DefaultDQN
        A->>A: 観測をdevice転送し、系列を使う場合は開始の印とともに保存して束を取得
        A->>S: Forward(観測の束)
        S-->>A: Network入力
    else Rainbow
        A->>A: 観測をdevice転送
    end
    A->>P: SelectAction(observation, Network, RNG)
    opt DefaultDQN IQN
        P->>P: tausを生成して入力copyへ注入
    end
    P->>N: forward
    N-->>P: q または q_dist
    P-->>A: DQNActionInfo
    opt PER有効かつ初期優先度がactor_approx
        A->>A: Q hintをfloat32 Bx5でpack
    end
    opt 行動の系列を使う場合
        A->>A: 強制行動とスキップを反映した行動を同じ時刻に記録
    end
    A-->>R: DQNActionInfo
```

Actors using shared Networks invoke Policy under a shared lock to avoid conflicts with Learner updates. Cloned Actors use private Networks and do not access source Networks during forward.

### 6.2 Experience Acceptance and Learning Updates

See [212 Novelty Estimation and Intrinsic Reward with RND](212_rnd_lifelong_novelty.en.md) for basic concepts, formulas and processing order, and configuration and metric examples.

`EstimateWithoutUpdate` computes visualization values without updating the training-side scoring state. DefaultDQN step diagnostics delegate scoring and snapshots to `IntrinsicRewardCoordinator` and score when requested columns contain an `intrinsic.` key or decomposed initial-priority diagnostics require scoring. With a cloned Actor, diagnostics own an estimator/beta snapshot; `ActorSyncFollower` receives the copy boundary under the same read lock as the network. With an Actor sharing its network, diagnostics lock and read training state at each step. Training intake and Trace use the same bonus formula in the Coordinator's `CalculateBonus`.

With `intrinsic.enabled=true`, DefaultDQN constructs a private `IntrinsicRewardCoordinator`. Under the facade's existing write lock, DefaultDQN scales the extrinsic reward and calls the coordinator's `AdvanceBeta` to evaluate β at the current exp step, even when learning is disabled. When learning is enabled, `ScoreBonus` scores observations, publishes diagnostics, and returns the bonus after terminal handling, intrinsic reward scaling, and multiplication by β. The Agent adds it to the reward in one line. The coordinator's `Learn` then performs auxiliary learning. With `intrinsic.observation=next_state` (default), scoring and learning use the next observation. With `intrinsic.use_done_mask=true` (default), only the bonus for done lanes is zeroed. The bonus for truncated lanes is included. With false, the bonus for terminal observations is also included. The `state` mode scores and learns from the raw observation at action selection without masking done lanes. It ignores use_done_mask and logs one WARN at construction only for the nondefault value false. This input is separate from the Actor's frame-stacked input. With `intrinsic.value_mode=combined` (default), the bonus is folded into the reward. In `decomposed` mode, the intrinsic reward scaler runs after done handling. Replay receives separate extrinsic and intrinsic components without β weighting. Action selection combines the two Heads using β. With `learner.enabled=false`, DefaultDQN logs one INFO per Run and suspends scoring and auxiliary learning.

RND builds its fixed target and predictor from target.net and predictor.net, projecting both to the same head.output_dim. Whiten reads the observation and error statistics from before scoring and updates them after scoring. Either a standardized or a raw error formula can be selected. During raw-error warm-up, that value updates the intrinsic scaler, after which the reward is set to zero. variance_feedback updates the recurrent observation and error statistics in lane order. See the [RND design](212_rnd_lifelong_novelty.en.md) for each mode's formulas, clipping, and warm-up counts.

The Coordinator manages auxiliary-learning cadence and selection. Intake mode adds lane count × ratio ÷ batch size to credit and draws from the current intake without duplicates. Rollout mode accumulates raw observations from all lanes and learns from them, reshuffling each epoch. Learning can run all at once on completion or be spread across the next rollout. Both modes normalize with the observation statistics at learning time, and steps suspended by predictor warm-up do not count as successes. See [RND auxiliary learning](212_rnd_lifelong_novelty.en.md#5-predictor-auxiliary-learning) for detailed conditions.

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant G as DQN Agent
    participant L as Inner DQN Learner
    participant B as ReplayBuffer
    participant N as Online and Target Network
    participant O as Optimizer

    R->>G: UpdateFromBatch(step_counts, experience)
    G->>G: mutex取得とAgent固有前処理
    G->>L: UpdateFromBatch(processed experience)
    alt learner.enabled=false
        L-->>G: 未測定のBatchUpdateResultを1件
    else 学習有効
        L->>B: Push(experience)
        alt warmupまたはsample数が不足
            L-->>G: 空のBatchUpdateResultList
        else 更新可能
            loop update creditが1以上
                L->>B: Sample(minibatch, beta)
                B-->>L: ExperienceSamples（現在と次の観測の束）
                opt DefaultDQN
                    L->>L: Sample 用 Forwarder で束から Perception を作成
                end
                opt IQNLearner
                    L->>L: current/target用tausを独立生成
                end
                L->>N: currentとtargetを計算
                N-->>L: lossとTD error
                L->>O: backwardとstep
                opt PER有効
                    L->>B: UpdatePriorities(item_keys, priorities)
                    B-->>L: appliedとstale件数
                end
                L->>N: target Networkを更新
                L->>L: betaとlearn_stepを更新
            end
            L-->>G: 1件以上のBatchUpdateResult
        end
    end
    G->>G: ActionPolicyのscheduleを更新
    G-->>R: BatchUpdateResultList
```

DefaultDQN scales Rewards and updates ObservationNormalizer statistics in the outer Agent, then passes raw Observations and scaled Rewards inward. Rainbow has no such preprocessing and delegates directly to the same inner Learner contract.

`learner.enabled=false` is for evaluation-only Runs with learning completely stopped. `learner.enabled` defaults to `true`. For tags requiring evaluation immediately after learning, set `run.eval_schedule.[tag].warmup_count = 0` and also `offset = 0` when the inherited offset is unwanted (the default suppresses the first firing). With `learner.enabled=false`, no ReplayBuffer is constructed, and Push, Sample, forward, backward, and optimizer step are never called. The optimizer is still constructed for checkpoint payload compatibility. With active rows, the Learner returns one `BatchUpdateResult` whose diagnostic keys are all unavailable (`NaN`). This is because LEARN events do not fire for empty `update_results`, and evaluation is driven by `EpisodeEvalObserver::OnLearn`. This makes one train step equal one learn step, allowing `eval_schedule` `interval` to serve directly as a train-step period. Reward scaling, Perception statistics updates, and ActionPolicy schedules still operate. Configurations that do not update observation statistics omit Normalize or use `perception.block.[norm].mode=none` or `constant` with clipping disabled. `learner.enabled=false` without `auto_load_file` evaluates initial weights, so it logs one WARN.

`NeedsExperience(uses_results)` returns `false` only when learning is disabled, update results are unused and experience changes no state. Experience is required for eligible keys with `running` or clipped `constant` normalization, dynamic reward scaling or reward clipping. Advancing schedules alone does not require experience. Saved learning rate and weight decay values, evaluations and diagnostics using the intrinsic reward coefficient β may lag until the next update with active rows. Diagnostics using a snapshot taken in the meantime may differ until the Actor syncs again after that update. Always update if these values or the fixed multiplier's clipping rate are needed on every intake.

### 6.3 Munchausen RL

With `action_mask`, the current bonus and next soft value are normalized over each state's legal actions. Illegal actions have zero probability and zero-probability terms contribute zero.

When the SAIL term applies to all rows and the lower clipping limit is negative, the two penalties add up. The Learner logs a warning once per Run. See [Section 6.6, SAIL term for all rows](#66-all-row-sail).

DefaultDQN TD/QR/IQN defaults to `learner.munchausen.enabled=false`, with `log_policy_mode=target`, `alpha=0.9`, `entropy_tau=0.03`, and `clip_value_min=-1`. Modes and ranges are validated even when OFF. Enabling it with Double DQN or a resolved Thompson target is a construction error, checked after Policy copying through `use_optimistic_target`.

| Mode | Current output for bonus | Output for next value/policy |
|---|---|---|
| `target` | First B rows of a target forward concatenating normalized current/next inputs | Remaining endpoint rows from the same forward: total 2B without skip, or 3B including window endpoints with skip |
| `online` | Fresh NoGrad/eval online forward after current-train and target-value forwards | B target forward without skip, or 2B including window endpoints with skip |
| `online_reuse` | Detached existing current-train output | B target forward without skip, or 2B including window endpoints with skip |

When ON, hard action selection is not called. IQN generates current N taus, target M taus, then fresh-online N taus if required. Target-mode bonuses use M; other modes use N. OFF preserves forward order and RNG consumption. Target-mode plasticity capture validates `[2B,F]` without skip or `[3B,F]` with skip and returns the B rows starting at index B, which correspond to ordinary next states.

Policy, bonus, and soft bootstrap are computed in NoGrad FP32 real space. With TBO, each quantile is inverse-transformed separately. The initial state's clipped bonus is added once to N-step return; the terminal mask applies only to bootstrap. TD uses soft state values; QR/IQN mix all action distributions by policy probabilities, applying h-transform only to the completed target.

When `target_policy->GetRiskScoreSpec()` supplies UQE's current tau and tail-mean setting, `MakeRiskBiasedScore` sorts real-space quantiles to compute policy scores. Other supported Policies use quantile means. QR hard paths share this extraction, but IQN soft uses empirical-quantile approximation from existing taus and does not guarantee exact agreement with hard IQN. The helper accepts next mean Q separately from current/next scores and always computes `soft_gap` relative to mean Q. The Policy owns the state of the time-varying UQE tau.

`forward_target`, `forward_munchausen_online`, and `munchausen_target` are timed separately. The last measurement covers conversion to real space through target assembly. Initialization logs identify the mode and whether scores come from the mean or the risk score. The `@munchausen` Agent profile enables Munchausen, selects target mode, and disables Double DQN. Atari's `run.@munch` combines the IQN configuration and diagnostic subscriptions.

### 6.4 DefaultDQN Train Actor Snapshots

Actors with `DefaultDQNAgent.actor.[key].clone_model=true` and declared `sync_interval.*` maintain periodic private-Network snapshots. Synchronization-interval profiles advance by `exp_step`; current age is measured in `train_step`. Checks and copying occur immediately before forward in `MakeAction()`, producing the same action boundary for Serial and Pipeline Runners.

During synchronization, the Actor calls `ActorSyncFollower` under the same source read lock used to copy the network. The estimator and beta snapshot owned by step diagnostics follows this notification.

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant A as Clone Train Actor
    participant S as Source Online Network
    participant P as Private Network

    R->>A: MakeAction(step_counts, state)
    A->>A: sync intervalをexp_stepで更新
    alt train_step ageがinterval以上
        A->>S: parameterとbufferを読取
        S-->>A: snapshot
        A->>P: copy
        A->>A: last sync train_stepを更新
    end
    A->>P: action forward
    A-->>R: actionとsnapshot intervalとage
    opt RunnerまたはGUIが強制同期
        R->>A: Sync()
        A->>S: parameterとbufferを読取
        S-->>A: snapshot
        A->>P: copy
        A->>A: 次actionをage基準に予約
    end
```

Since `Sync()` takes no step, the first action's `train_step` after forced synchronization becomes the age-zero reference. Shared Actors and Actors without `sync_interval.*` declarations have no periodic snapshots.

DefaultDQN selects its primary Head via the bool `head.use_dueling`, whose true default uses V + A − mean(A). The Agent reads `head.init.*` through `ConfigReader<WeightInitConfig>`, with `linear` as the default `nonlinearity`. It reads projection settings from `head.projection.*`. Config DTOs mirror the `head.init`, `head.projection`, and `head.use_dueling` hierarchy. Skip uses `skip.head.*` and inherits any omitted field among the eight initialization settings from the primary Head.

### 6.5 DefaultDQN Skip Policy

Each Actor selects its length range with `actor.[key].skip.max_length_mode`: `full` (default, 1..J), `single` (always 1), or `variable` (1..the integer ProfiledValue `max_length`). Variable evaluates its limit at exp_step and restricts only the values passed to selection; lowering the limit does not interrupt an existing continuation. Single keeps no continuation state, uses the primary policy proposal every step, and skips only the skip policy's j selection. All modes retain skip forward, τ queries, and J-wide skip_q_values. `skip_max_length` returns the current variable limit and NaN for other modes or disabled skip.

`learner.skip.target_window` selects `decision` (default), `action_change`, or `episode_end`. The latter two are for auxiliary-only learning: with skip and Learner enabled, construction requires every declared Actor to use single or variable with all active values equal to 1. It does not infer training Actors from role names and reports all offending Actors. feature_gradient=stop is allowed as a control group, with one INFO per Run explaining that gradients do not reach shared features and that priority_lambda may affect priorities. Disabled Learner skips combination checks.

An explicit max_length receives shared ProfiledValue validation in every mode: lower bound 1, and upper bound J when skip is enabled. Enabled variable requires a value. Full/single ignore a supplied value and warn once per Actor when skip is enabled. Disabled skip performs neither required-value/J checks nor WARNs. See [RFD0104 validation assets](../../src/core/base/testdata/rfd0104/README.md) for default equivalence, all three modes, windows, shortened Runs, and experiments.

Shared skip settings remain disabled under `DefaultDQNAgent.@baseline` in agent.txt, using `?=`. The shared network uses `SkipFC1 > SkipReLU > SkipFC2 > SkipReLU` in nn.txt, with the branch bound to `skip_context`. Each Env supplies `skip.max_length ?= J` and IQN's fused `skip_context`. `run.@skip` selects enabled, metrics, Trace columns, and greedy evaluation without replacing the Agent chain. GridMaze also selects a separate skip epsilon-greedy policy (0.60→0.05). feature_gradient, Dueling, action_in, and layer widths are selected through CLI configuration keys.

`skip.enabled=false` is the default and constructs no skip network. Types, enums, and ranges are validated even when disabled. J's implementation default 0 means unspecified; enabled skip requires J. Explicit values of 0 or less are rejected even when disabled, while explicit 1 is allowed. Enabled skip adds online/target skip Networks to the primary online/target pair and synchronizes both pairs together. Only Actors based on target use the skip target; Learner bootstraps from primary.

`skip.net.*` uses the same branch, block, bind, and body.output syntax as ordinary Networks. Input specs include only referenced keys from public primary Body outputs, Observations, inclusive-mode `action`, and IQN `taus`; primary dummy outputs determine shapes. IQN may use primary fused features ([B,K,F]) or features fused with taus inside the skip network. A taus bind itself is not required: Head requires rank 3 for IQN and rank 2 otherwise. `skip.network_mode=action_out` (default) prohibits action binds; `action_in` requires them. Both are checked during Agent construction when skip is enabled. Inclusive-mode actions are one-hot encoded using the discrete spec. Separate GraphViz outputs use `skip.net.structure` and `skip.net.detail`, distinguishing mean `skip_q` from `skip_q_dist` with fixed QR K or variable IQN K (-1). Startup logs list skip parameter shapes with a `skip.` prefix, and online/target Tensor counts include skip.

Head reads `features`, returning `skip_q` for TD or both `skip_q_dist` and its quantile mean `skip_q` for QR/IQN. The default separate-output form predicts every action×J; inclusive `skip.network_mode=action_in` predicts only J values. `skip.head.use_dueling=true` (default false) detaches the primary selected action value and constructs `Q(s,a) + advantage(j) - advantage(1)` per quantile. Override projection and initialization with `skip.head.projection.*` and `skip.head.init.*`; omitted fields inherit primary settings.

The Actor runs primary for all lanes every step. Only decision lanes adopt the selected action and length j. The same action repeats for the remaining j−1 steps while legal. If it becomes illegal, that lane immediately chooses a new action and length. Episode start clears the remaining count. The skip forward runs once including continuing lanes and uses a policy RNG separate from primary. By default the skip policy uses the current ε, τ and spatial arrangement of the same ActionPolicy. Specifying `actor.[key].skip.policy.*` constructs an independent Policy. Greedy evaluation also makes skip greedy.

Actor `skip.nn_forward_mode=shared` (default) uses the same NN execution setting selected by the Q side's `nn_forward_key`. `dedicated` selects a declared setting through `skip.nn_forward_key`. Sharing settings does not share purpose-specific execution objects, noise, or RNG state. Both modes retain the same skip seed, clock, forward count, and order; even `single` performs skip forward. Learner skip continues using `learner.current.nn_forward_key`.

ActionPolicy temporarily retains primary features and the used taus through Actor. Default IQN skip uses the same risk query, excluding any optional full-query portion from scoring. A dedicated skip policy constructs queries from its own tau rule, current tau, and spatial layout, appending them to the primary query. Primary and skip each evaluate these same taus in one forward; primary selects only from the original region, skip only from the appended region. Mean policies query the full range; UQE directly queries its selected quantile or tail. Returned Actor info contains `decision`; aux contains `skip_decision`, `skip_length`, and `skip_q_values`. Actor-approximate PER Q hints use the executed action after continuation overrides.

Learner creates Q's n-step target and the window's skip target from the same Replay sample. Skip targets add γ^k times primary bootstrap to discounted window rewards, omitting bootstrap on done. The initial Munchausen bonus is added once; TBO computations first return to real space. Target-mode Munchausen forward batches current B, ordinary endpoint B, and window endpoint B as 3B; other endpoint evaluation batches 2B.

`learner.skip.feature_gradient=stop` detaches skip-current input features; `merge` sends gradients into primary. Both modes backpropagate Q loss plus `learner.skip.loss_weight` times skip loss once, then clip primary and skip separately with the same threshold.

`split` computes Q and weighted-skip gradients separately from the same forward and pre-update parameters. It independently clips primary Q gradients, primary skip gradients, and skip Network gradients with the same threshold, applying the sum of updates from separate Adam states to primary. Learner owns the additional optimizer over both ordinary and sigma primary parameters, using primary lr, eps, betas, and lr schedule with zero weight decay; decay is applied once on the Q side. In every mode, `loss_weight` multiplies skip loss, not update magnitude. Policy churn measures before and after both steps together. GNS receives only Q loss and primary parameters. FP16 AMP with enabled skip is rejected at construction; use BF16 or no AMP.

`learner.skip.sample_weight=uniform` is the default. `kmax` multiplies each row's skip loss by `max_lengths / mean(max_lengths)`; weights sum to B and multiply IS weights. TD values themselves are unchanged. PER uses `|δQ| + learner.skip.priority_lambda * |δskip| + ε`, with the coefficient defaulting to 0. Both losses receive the same IS weight.

Actor accumulates decision-length counts on device and clears them on `Sync()`, including periodic snapshot synchronization. `GetScalar()` exposes `skip_session_decision_rate` as decisions/lane steps, `skip_session_length_mean` as mean selected length, and `skip_session_length_rate.[j]` as the proportion of decisions selecting j. Only first access transfers to CPU, adding no per-step synchronization. Disabled/unavailable values are NaN; invalid indices fail fast. A session without decisions has rate 0 and NaN length means/proportions. `$eval.[greedy] $actor @session_end` subscriptions use training-side coordinates.

See [RFD0103 validation assets](../../src/core/base/testdata/rfd0103/README.md) for independent profiles comparing sharing through convolution against fully separate networks, numerical examples, checkpoints, configuration migration, and Run equivalence. These profiles do not change the default Network topology and are incompatible with its checkpoints.

### 6.6 All-row SAIL

With `action_mask`, choose the reference action among legal actions. Use the extrinsic Q of the action maximizing extrinsic Q plus β times intrinsic Q for combined bootstrapping, or of the action maximizing extrinsic Q otherwise.

For each ordinary extrinsic TD row, use current-state target-network values in real space. Invert TBO separately for each quantile before averaging. Let V be the extrinsic value of the reference action and q = min(Q(s,a), V).

| Configuration | Reference action |
|---|---|
| Single Head | The action that maximizes extrinsic Q |
| Two Heads, extrinsic bootstrap | The action that maximizes extrinsic Q |
| Two Heads, combined bootstrap | The action that maximizes extrinsic Q + β × intrinsic Q, with both values from the same target output |

| Row | Shift before multiplication by α |
|---|---|
| Known G > V | min(G − V, clip_max) |
| Known G ≤ V, max(G,q) = V | 0 |
| Known G ≤ V, max(G,q) < V | max(max(G,q) − V, clip_min) |
| Unknown, advantage_only | max(q − V, clip_min) |
| Unknown, zero | 0 |

Multiply the SAIL term by α and add it once to the n-step return, which also includes the Munchausen term, before transforming the target. Add the same value to every quantile and to the skip window starting at the same transition. Apply it to rows from the main Replay and memory rows using ordinary TD (plain). Memory rows with TD disabled use the lower-bound loss and margin loss. Intrinsic targets, diagnostic evaluation, and the Actor's initial priorities keep their usual definitions.

The six `learner.sail` defaults are `enabled=false`, `alpha=0.9` (a schedule is optional), `clip_min=-1`, `clip_max=1`, `unknown_return_mode=advantage_only` and `truncation_mode=exclude`. For rows whose G is unknown, `advantage_only` uses the action-value difference q − V, and `zero` sets the SAIL term to 0. For truncations, `exclude` treats G as unknown, and `terminal` uses the discounted return up to the truncation as G. Numeric values must be finite, with α ≥ 0, clip_min ≤ 0 and clip_max > 0. Modes and domains are checked even when disabled. When SAIL is enabled, the extrinsic discount and reward scale must be fixed. If intrinsic rewards are also enabled, value decomposition is required. Construction fails if this mode is combined with memory-only SAIL or if only plain TD memory accepts truncations. Combining negative clip_min with Munchausen logs one warning per Run.

The optional `metrics.scalar.@sail` profile reports four means over rows from the main Replay under `37_agent_qtd/`. Each pair contains the raw value and its EMA.

| Tags | Meaning |
|---|---|
| 51_sail_bonus / 52_sail_bonus_ema | Signed target shift |
| 53_sail_active / 54_sail_active_ema | Fraction with known G > V, including when α = 0 |
| 55_sail_return_known / 56_sail_return_known_ema | Fraction with known G |
| 57_sail_imitation / 58_sail_imitation_ema | Shift minus the clipped advantage penalty for known G, zero otherwise |

Disabled SAIL supplies NaN and the profile emits no rows.

## 7. DefaultDQN and Rainbow Composition and Configuration

### 7.1 Main Differences

| Aspect | `DefaultDQNAgent` | `RainbowAgent` |
|---|---|---|
| Policy | Actor catalog and Learner target configured separately; epsilon-greedy, UQE, Thompson Sampling | Per-Actor epsilon-greedy and greedy for the Learner target |
| Preprocessing | RewardScaler, ObservationNormalizer, frame stack | No frame stack (device transfer only); no dedicated scaler/normalizer configuration |
| Head/Learner | TD/QR/IQN with optional Dueling | TD/QR with optional Dueling; no Head projection settings |
| Replay extensions | N-step, PER, prefetch, replay ratio, TBO, etc. | N-step and PER; current Config disables prefetch, TBO, and fused optimizer |
| Actor clone | Catalog `clone_model` and optional `sync_interval.*`. Synchronized step-diagnostic snapshots update under the same lock | Catalog `clone_model`; no periodic snapshot |
| Spatial exploration | Available per Actor | Shared-policy spatial settings available per Actor |
| Save/load | Custom archive payload and `auto_load_file` | No custom Save/Load override |

### 7.2 Configuration Groups

Both DQN Agents support top episode memory through `learner.top_episode.enabled`. For rows sampled from memory, combine `td.mode` (none, plain, or sail), `lower_bound.enabled`, and `margin.enabled`. The capacity settings are `episodes` and `max_episode_length`. The `truncation_mode` setting determines whether to accept truncated episodes. The `batch_size` setting specifies how many transitions to draw from top episode memory per update. See [Top episode memory](216_top_episode_memory.en.md).

| Group | Main responsibilities |
|---|---|
| Network/Head | `quantile_mode` predicts a single Q value per action with `none`, a value per fixed quantile level with `qr`, and a value for each input quantile level with `iqn`. Also set the QR quantile count, Dueling, initialization, and online/target synchronization |
| ActionPolicy | Policy type, epsilon, time-varying UQE tau, IQN tau placement mode, policies for Actor catalog entries and learning targets |
| Train Actor | Shared/clone, snapshot synchronization interval |
| Learner | Learning enablement (`enabled`), optimizer, update interval/ratio, AMP, Double DQN, N-step, PER, TBO |
| Replay | Capacity, batch size, warmup, prefetch, priority mode |
| Preprocessing | Frame stack, reward scaling, observation normalization |
| Intrinsic reward | intrinsic.enabled, ProfiledValue intrinsic.beta, intrinsic.observation, intrinsic.use_done_mask, and intrinsic.learn.*. RND statistics, error formulas, predictor warm-up, and Networks are under intrinsic.rnd.*. See the [RND configuration list](212_rnd_lifelong_novelty.en.md#7-configuration-list) for per-stage keys |

RND defaults reside in agent.txt @baseline: auxiliary learning is intake (ratio 0.25, 32 items), the observation is next_state, statistics are whiten, the error is standardized with a multiplier cap of 5, and error-statistics warm-up is 12,800 observations. Atari, GridMaze, LunarLander, and DropMerge `run.@rnd` profiles enable it and select two Bodies and the group 56 metrics. Atari and DropMerge set error-statistics warm-up to 200,000 observations. See [RND combinations](212_rnd_lifelong_novelty.en.md#6-named-combinations) and [RND Network](212_rnd_lifelong_novelty.en.md#93-rnd-network) for how Atari's dedicated CNN with β = 0.03, DropMerge's `DMRnd*` with β = 0.01, `run.@rnd_vec`, and Atari's `run.@rnd_taiga` are selected.

With `intrinsic.enabled = false`, no RND Networks, optimizer, or statistics are created. Recognized decomposition and intrinsic reward scaler configuration values are still checked for types, enumerations, and ranges when disabled. Among decomposition and intrinsic-scaler settings, explicit nondefault unused values that fall under the current diagnostic targets warn once per target. Known diagnostic keys are retained when disabled and return NaN. DQN uses the Factory in `intrinsic.hpp`.

Evaluation Trace step diagnostics expose `intrinsic.error`, `intrinsic.normalized_error`, and `intrinsic.bonus`, separately from group 56 aggregate diagnostics. See [212](212_rnd_lifelong_novelty.en.md#98-values-in-evaluation-trace) for timing, unavailable values, done masks, units, and stochastic-layer constraints.

The authoritative definitions of all keys and defaults are `DefaultDQNAgentConfig`, `RainbowAgentConfig`, `LearnerConfig`, `ActionPolicyConfig`, and [apps/runner/config](../../apps/runner/config). Rather than duplicating the configuration list here, inspect the resolved results in the Run's `config/config_data.txt` and `config/<tag>.txt`.

`DefaultDQNAgentConfig` calls concern-specific readers in the original order: `ReadIntrinsic` for intrinsic reward, `ReadHeadAndCommon` for Head and common construction settings, and `ReadLearner` for learning settings. `ValidateChoice` and `ValidateRange` validate choices and numeric ranges. `CopyAndRecordPrefix` copies and records values under a prefix through the base `RecordConfigValue`. Policy and tau validation belong to `ValidateActionPolicy` and `ValidateTauRule` in [`dqn_config.hpp`](../../src/algo/dqn/src/dqn_config.hpp), alongside their types.

DefaultDQN defaults to `quantile_mode` set to `qr` and `qr.num_quantiles` set to 51. The IQN learner independently configures gradient-side `learner.iqn.current_taus` and target-distribution-side `learner.iqn.target_taus`; both default to random x 64 and allow N≠M. Target action selection uses `target_policy.tau_rule` separately from these two sets. The old DefaultDQN keys `use_qr` and the direct child `num_quantiles` are outside the current contract; Rainbow retains `use_qr` and `num_quantiles`.

The IQN-specific loss sums over current-side N, averages over target-side M, and divides the Huber term by `kappa`. For `N = 1`, it does not use an unbiased variance estimate and explicitly sets `q_std` to 0. With `quantile_mode=none`, there are no quantiles, so `q_std` is unavailable and returns `NaN`, without disguising it as 0.

For both Agents, `learner.per.enabled` defaults to true. With false, sampling is uniform and no initial priority estimator is built. Choose `fixed` (default), `max` or `actor_approx` for `per.initial_priority.mode`. The fixed value `per.initial_priority.fixed.value` (default 1) is exempt from clipping. When `per.priority_clip.enabled` is true, `per.priority_clip.value` caps raw priorities from the Learner and approximate Actor. Code defaults to disabled with a limit of 50. Both shipped `@baseline` profiles enable clipping at 20.

`per.alpha` (default 0.6), `per.eps` (default 1e-6), fixed priority and the clip limit must be finite and nonnegative. `per.beta` must be in [0, 1]. The code defaults to constant β of 0.4. Shipped profiles increase it linearly from 0.4 to 1 over 10 million exp steps for DefaultDQNAgent and 20,000 for RainbowAgent. Values and modes are checked even with PER or learning disabled. `per.is_weight_norm_mode` applies `max`, `mean`, or `none` to each draw from [shared Replay](150_replay_buffer.en.md#24-per). The default is `max`.

### 7.3 DefaultDQN Noisy Execution Settings

`nn_forward.[key]` is an immutable opaque catalog. `actor.[key].nn_forward_key` and `learner.current.nn_forward_key` / `learner.target.nn_forward_key` resolve references, rejecting missing and unknown keys during configuration loading. Actor skip selects `skip.nn_forward_mode=shared|dedicated` (default shared). With dedicated and enabled skip, a missing `skip.nn_forward_key` is rejected for every Actor. Explicit unknown references and invalid mode enums are rejected regardless of skip enablement or shared mode. Shared ignores an explicit key, warning once per Actor only when skip is enabled. Disabled skip performs no required-key check or WARN. Consuming preparation validates contents, and unread keys are rejected after all concrete components are prepared. Unreferenced entries are not validated. Noisy OFF still validates the types, enums, and ranges of explicit recognized values but does not require fields for an execution mode it does not use. Shared `act_sample` selects sample/call/batch and `mu_only` selects evaluation. Concrete types, interpretation, and validation remain inside each consuming Body Linear or Head; Actor/Learner pass opaque settings during initialization and call information during execution without interpretation.

TD, QR, IQN, and Dueling final projections use `head.projection.noisy.enabled=false` / `head.projection.noisy.sigma0=0.5` by default. Actor owns one dedicated box and advances its action-selection clock. Learner owns one current box, one target-purpose online box, and one target-purpose target box, using actual-update learn_step. Named seeds remain independent of existing acting, learning, and τ RNGs. Every target forward preserves its configuration, box, and clock. Munchausen target mode uses NetworkForwardRowMapping `[0..B-1,0..B-1]` for `[2B]` input without skip or `[0..B-1,0..B-1,0..B-1]` for `[3B]` with skip, validated on CPU and transferred once. Thus each transition's current, n-step endpoint, and window endpoint share ε. Each computation component validates online_reuse sample/sample or μ-only/μ-only compatibility.

When Munchausen is enabled in target mode, the Learner keeps only the most recent mapping for training and a separate one for Replay diagnostics. Both use current and next rows. Only TempoRL training adds window endpoints and skips the intermediate next/window mapping. Diagnostics always use two groups, including the PER training batch. A match on device type and index, transition count and group count avoids regenerating, range-checking, cloning and transferring indices. The mappings are not checkpointed. With Munchausen disabled or in online or online_reuse mode, TempoRL training still passes the next/window mapping.

Config DTOs contain only values and nn_forward_key; catalogs hold ConfigData. Agent resources retain selected carriers and initialize purpose-specific NetworkForwardExecutor objects. Actor has a dedicated execution; Learner has current/target executions. Target-purpose online and target calls use the same settings and clock kind but independent State, with network_forward.target_online and network_forward.target named seeds. The μ-only side of the probe uses the default Forward. Only the sample side has a dedicated execution object. CallInfo is constructed in a separate statement; Actor/Learner retain clock advancement. Learner owns the current executor and target/diagnostic executor pairs; target capture applies only to ordinary updates. ActionPolicy borrows its executor by reference. A common base handles preparation, reuse validation, and parameter enumeration for the six projection Heads while preserving value-before-adv order and Head-specific computation. Independent boxes change draw assignment for Double DQN and Munchausen online sample paths, preserving the distribution. For Networks with Noisy parameters, Agent prepares the sample/call/batch probe configuration at construction and passes it to Learner. Subscription setup does not recreate this configuration.

Learner forward_resources is a required initialization argument. Before preparation, an enabled Learner validates each current/target Resource against its selection key. Direct construction with an empty selection requires an explicit default Resource; disabled Learners preserve dormant settings.

With Noisy ON, ordinary and Fused AdamW use a separate σ group, defaulting to `learner.noisy_weight_decay=0`. OFF retains the previous single group and ordering. μ-only current evaluation creates no σ gradient and performs no σ update/decay. Defined sample σ gradients join the existing global norm/clip. Checkpoints and snapshots include σ parameters but exclude ε, clocks, and RNGs. When loading a checkpoint into a new Run, the σ group also uses the current optimizer settings, with weight_decay determined by learner.noisy_weight_decay.

Atari `nz_learning` inherits existing μ initialization and AMP. `nz_reference` / `nz_reference_off` use four default-initialized projections with σ0=0.5, force_fp32=true for both Body FCs, inherited AMP, and standard call/batch; only Noisy enabled differs. Episode/sample is an Actor override for the integration run. Append these profiles to the specified chain; see the [validation guide](../../src/core/base/testdata/rfd0084/README.md).

### Computing V and A in the Body

Ordinary DQN and QR-DQN can expose finished values as follows. Each right-hand side is the name of a Branch defined in the Body.

```ini
DefaultDQNAgent : head.use_dueling = true
DefaultDQNAgent.net.body : output.[dueling_value] = value_final
DefaultDQNAgent.net.body : output.[dueling_advantage] = adv_final
DefaultDQNAgent.net.body : output.[features] = common
```

For batch size B and action count K, V is [B,1] and A is [B,K] in action order. QR appends an axis for the quantile count N to both. The Head subtracts the mean over all actions from A, then adds V. Ordinary DQN returns q, v, and a; QR returns q_dist, v_dist, a_dist, and q, the quantile mean of q_dist. The auxiliary output A is the value before mean subtraction.

With direct combination, the Head has no weights and its Noisy projection cannot be enabled. Initialization and sigma0 are validated. Changing head.use_dueling to false in the example above projects only features. If only direct combination is used, features can be omitted. The finished-value pair and shapes are validated even after switching, and mixing them with value_feature or adv_feature is rejected. Without finished values, the existing feature inputs are used. IQN always uses feature inputs.

### State value V from extrinsic rewards

Set `DefaultDQNAgent.state_value.enabled = true` to create one state value network V alongside online Q. It is disabled by default. Action selection, TD targets, and priorities are independent of V's output. V has no target network of its own.

- V takes `state_value_context` exposed by Q (default `main_feature`), passes it through two fully connected layers of width 128, each followed by ReLU, and projects the result to a scalar. You can also configure `state_value.net` to take only observations as input. Features that depend on the quantile τ, Noisy layers in V, and FP16 AMP are unsupported. BF16 is supported.
- The last reward column in Replay stores the extrinsic reward returned by the environment. At the end of an episode, Replay writes returns discounted by the constant `learner.gamma` to the rows still present in that lane. The n-step calculation, intrinsic rewards, the reward scaler, and the SAIL term leave this column unchanged. If a long episode overwrites early rows, those rows never receive targets. Estimates of V for the early part of the episode then fall outside the training data.
- Histories collected by the training Actor include exploration through ε, NoisyNet, and skip, as well as actions from past policies. Exploration continues even with Q frozen. To approximate the value of the evaluation policy, match the training exploration settings to those used for evaluation.
- Use only rows with known targets from the main Replay. Multiply each squared prediction error by its sample weight, sum the results, and divide by the number of rows with known targets. Rows from top episode memory are also excluded from the denominator. If no targets are known, the gradient is 0. AdamW can still update parameters through past gradients and weight decay.

Place the following keys under `DefaultDQNAgent.learner.state_value`.

| Key | Default | Usage |
|---|---|---|
| `learning_rate` | 1e-4 | Learning rate for V's own AdamW optimizer. It can follow a nonnegative schedule. V and Q use the same eps and weight decay. Their gradients are clipped separately. |
| `feature_gradient` | stop | `stop` blocks gradients to the features. `merge` adds the V loss to the Q loss (the extrinsic loss when separated). The Q learning rate applies to shared features. |
| `loss_weight` | 1 | Nonnegative multiplier applied to the V loss before backpropagation. With `stop`, Adam divides by the gradient magnitude, so this mainly affects clipping. |
| `reward_scale` | 1 | Positive constant applied to the discounted return. Divide V by this constant to recover the environment's reward units. |
| `truncation_mode` | exclude | `exclude` omits truncations. `terminal` treats subsequent rewards as 0. Both modes use the target when termination and truncation coincide. |

Choose a multiplier that gives targets of roughly 1 to 10. A 200-point LunarLander episode can give targets in the hundreds at the default scale. This may slow learning, although the effect has not been measured. To match Q's units, use the same value as the constant `reward_scaler.constant_scale`. The two settings are independent. If the environment clips rewards, as in Atari, V uses the clipped values. If the Atari environment reports termination on each loss of a Life, V learns the return for one Life.

The `exclude` mode biases estimates downward when higher-scoring episodes are more likely to reach the time limit, and upward when faster finishes earn higher scores. The `terminal` mode underestimates values near truncation when positive rewards continue. The weight of a future reward falls below 1% after about 1,533 steps with γ = 0.997 or 458 steps with γ = 0.99. In GridMaze with γ = 0.995, the weight is still about 0.61 after 100 steps.

## 8. Lifetime, Synchronization, and Save/Load

### 8.1 Resources and State

- The outer Agent owns the lifetimes of `NetworkModel`, Policies, the inner Learner, scalers, and `IntrinsicRewardCoordinator`. The inner Learner constructs and owns five probe RNGs from the Agent's base seed and purpose names, retaining them across subscription reconfiguration.
- The Coordinator owns the estimator, beta schedule and latest value, auxiliary-learning credit/count/lane-selection RNG, and diagnostics. Trace retains the Coordinator for the Agent's lifetime and preserves the existing locking boundaries for copying or directly reading the estimator.
- The inner Learner references the outer `NetworkModel`. It owns the Optimizer, ReplayBuffer, learning progress `learn_step`, and PER `per_beta`.
- A shared Actor references the Agent-owned Network; a clone Actor owns a private Network. Neither references the Learner itself.
- Epsilon and the time-varying UQE tau are State updated and owned by ActionPolicy; update credit, the warmup latch, and per-update policy churn requests/probes/Q are owned by the inner Learner; snapshot interval and last sync step are owned by the clone Actor. IQN tau placement mode is configuration, while each forward's taus are temporary inputs generated from a Policy- or Learner-owned RNG. Policy churn's fixed midpoint taus consume no randomness and are shared across up to three forwards in the same update.
- The outer Agent's shared mutex serializes Learner updates, shared Actor forwards, and clone/sync copies.

### 8.2 Checkpoints

With V enabled, `DefaultDQNAgent-4` (with the suffix `;intrinsic` when intrinsic rewards are enabled) saves V and its dedicated optimizer as well. Loading a checkpoint containing V with V disabled is an error. Loading a checkpoint without V with V enabled produces one warning and starts V from its initial weights. On resumption, the current settings determine learning rate, weight decay, and eps. Changes to the multiplier, discount factor, or treatment of truncations go undetected. V must relearn the new targets.

When V is enabled, version 4 takes precedence regardless of decomposition or scaler type. With V disabled, value decomposition or a dynamic extrinsic or intrinsic reward scaler selects version 3 (`DefaultDQNAgent-3`, with `;intrinsic` when intrinsic rewards are enabled). Before loading weights, the loader checks whether decomposition is enabled, the value of `feature_gradient`, and the scaler types. A mismatch produces an ERROR. Checkpoints also store dynamic scaler statistics and the per-lane discounted sums for return_std. If only the lane count differs, the loader restores the statistics, starts the discounted sums at 0, and logs one WARN. With V disabled, combined mode with constant scalers retains the earlier format.

The version-1/version-2 descriptions below use `intrinsic.enabled=false` as their baseline. Enabled mode also saves and restores the additional section described next.

Intrinsic-enabled DefaultDQN appends `;intrinsic` to the Agent identifier. After the RND identifier and statistics mode, it saves the fixed target, predictor, AdamW state, observation and error statistics, target-output statistics, and scored-observation count. It then saves auxiliary-learning credit, selection RNG state, and success count. The new Run starts with an empty rollout and does not restore the position within auxiliary learning. A checkpoint saved with cumulative statistics can be read with the formula that does not divide. See [RND saving and checkpoint restoration](212_rnd_lifelong_novelty.en.md#97-saving-and-checkpoint-restoration) for the detailed format.

The `split` optimizer adds `primary_skip` to the ordinary four roles, saving the additional optimizer's moments and step. Loading a four-role checkpoint into split initializes the added state and warns once; loading five roles into stop/merge is rejected. After restoration, the additional optimizer also receives current lr, eps, and betas, retaining zero weight decay. Stop/merge save formats are unchanged.

With V disabled, combined mode with constant scalers uses formats identified by version-1 `DefaultDQNAgent` and version-2 `DefaultDQNAgent-2`. Their identifiers are centralized as `kCheckpointFormatV1` and `kCheckpointFormatV2` in default_dqn_agent.cpp, shared by writing, reading, and diagnostics. With skip disabled, the writer saves version 1. With skip enabled, it saves version 2 with four Networks, one online and one target for each of primary and skip. Byte layout beyond the identifier is unchanged. Optimizers save role names and state for primary ordinary, primary σ, skip ordinary, and skip σ groups. Loading matches groups by saved roles, restores moments and steps, then applies current options by role. Empty σ groups retain their roles.

Among these formats, checkpoints with skip disabled retain the existing header, two Networks, and optimizer format. Loading one with skip enabled transfers primary and its optimizer state, freshly initializes skip, and warns once. This branch is a current contract for moving from a baseline Run into skip learning. Loading a skip-enabled checkpoint with skip disabled fails fast. Actor continuation and replay are not saved.

Current `DefaultDQNAgent::Save()` saves the archive header, Config string, NetworkModel, and inner Learner. NetworkModel follows the enabled/disabled formats above; inner `dqn::Learner::Save()` saves Optimizer state and group roles when enabled. `auto_load_file` restores the payload into Network and Optimizer during Agent construction. Enabled intrinsic-reward persistence delegates to the Coordinator's `Save` and `Load`.

The current DefaultDQN checkpoint does not save or restore:

- ReplayBuffer contents, generations, priorities, normal sample RNG, or prefetch state
- Plasticity/policy churn probe RNGs and policy churn measurement State during an update
- Learning progress State in the Learner, including `learn_step`, update credit, the state in which warm-up start has been reported and completion is pending, and PER `per_beta`
- Q-input ObservationNormalizer statistics (dynamic extrinsic/intrinsic RewardScalers and RND statistics are saved)
- Run StepCounts and metric series
- Actor-private snapshots, synchronization interval runtime, last sync step, or Actor RNGs

Checkpoint loading transfers the Networks and Optimizer into a new Run, along with RND, auxiliary-learning state, and the intrinsic and extrinsic reward scalers when configured. The Config string is read from the archive and logged, but does not replace the current Agent Config. Optimizer moments and step are transferred from the checkpoint, while all options (lr, weight_decay, eps, betas, and amsgrad) for each parameter group are replaced with values built from the current configuration. Each differing option is reported once per Run at INFO with its group, corresponding configuration key, saved value, and configured value; betas and amsgrad have no configuration key, so that field is omitted. Each group also logs the applied lr, weight_decay, and eps at INFO level. Identical settings produce no difference notification. The same rule applies with learner.enabled=false. Network composition and the Optimizer payload must be compatible.

`RainbowAgent` currently does not override `Save()` / `Load()` and uses the base Agent's no-op. Do not assume it has the same checkpoint support as DefaultDQN.

Rainbow reads all eight `head.init.*` settings through `ConfigReader<WeightInitConfig>` and validates them before construction. `nonlinearity` defaults to `linear`, and recorded keys match the nested DTO member paths. Rainbow uses `use_dueling_net` for its Dueling setting.

Actor and Replay share the decision info key through `BatchActionInfo::kKeyDecision`. DQN-owned types hold skip-output, action-input, auxiliary, and GetScalar keys and distribution modes; constants local to consuming cpp files hold optimizer roles, Torch archive keys, and GraphViz tags. Writing, reading, comparison, display, and diagnostics refer to the same definitions, without changing external string values or save order.

Network SN u/v are named buffers and are saved/restored with the online/target Networks in DefaultDQN checkpoints. `Clone()` reuses the construction seed to reconstruct the same structure, then fully copies parameters and buffers.

## 9. Observability, Performance, and Errors

For fixed metrics in gradient noise, noisy, policy churn, and replay fit, `DiagnosticDemandTable` owns subscription parsing, intervals, gates, and requests. Plasticity's three channels and attention's layer-specific demands retain their own structures. Each group's scalars use `ReadDiagnosticScalar`, returning NaN for known values that are unavailable and nullopt for unknown keys. Skip, Munchausen, IQN, and weight norms use the same reader. Metrics and range boundaries use named references; `MakeDiagnosticMetricKeys` and value-pack compile-time checks validate their order.

### 9.1 Metrics

Read the intrinsic reward group `56_agent_in` through `$agent intrinsic.<key> @learn`. `bonus_mean`, `bonus_max`, and `bonus_min` describe the bonus after multiplication by β and application of the selected mask. `bonus_pos_ratio` is the positive-lane fraction. `bonus_share` is `Σ|bonus| / (Σ|scaled external reward| + Σ|bonus|)` (NaN for a zero denominator), remaining within 0–1 for negative bonuses. `error_mean`/`error_std` describe the selected statistics (std is the square root of variance), and `error_step` is the current mean error. `target_feature_var` is the mean lifelong population variance across output dimensions (zero for the first observation). `target_feature_max` is the current maximum absolute output. `clip_ratio` is the fraction of lanes at the multiplier cap, or zero when clipping is disabled. `predictor_loss` retains the most recent successful step's loss through intakes without learning (NaN before learning or immediately after loading). `learn_count` counts actual optimizer steps, excluding steps suspended by predictor warm-up. Known keys remain available and return NaN when disabled or suspended because the Learner is disabled. Only unknown keys return nullopt. Fixed diagnostic keys hold atomic values, so UI reads acquire no additional lock. With whiten standardization, cumulative or EMA statistics are updated after error-statistics warm-up ends. Raw-error formulas update cumulative diagnostic statistics after their own warm-up ends. Both report NaN while statistics are empty.

Step diagnostics retain `intrinsic.error`, `intrinsic.normalized_error`, and `intrinsic.bonus` for each evaluation transition, separately from group 56 aggregates.

- `DQNActionInfo` carries the Action, auxiliary Q/quantile information, and an optional replay initial-priority hint.
- `episode_start_action_uqe_margin.[i]` and `episode_start_action_q_margin.[i]` average the difference between action `i` and the best other action over episode-start lanes in the batch. The UQE version uses UQE values; the Q version uses Q-related scores from the network output, remaining in h-space even with TBO. With IQN+UQE, both use the same risk-biased action score, not full-distribution `E[Z]`. Steps without episode-start lanes return `NaN` and skip scalar output.
- DefaultDQN exposes `train_actor_snapshot_interval` and `train_actor_snapshot_age` through ActionInfo. Actors without periodic snapshots return `NaN` for both; a synchronized action has age 0.
- Rainbow does not configure snapshot diagnostics, so retrieving the same keys returns `std::nullopt`.
- `BatchUpdateResult` exposes loss, TD error, Q statistics, gradients, and PER update results. The inner Learner delegates `replaybuffer.*` keys to ReplayBuffer.

IQN exploration diagnostics reuse Tensors already used for action selection and loss calculation. With Policy-side risk quantile count `K` and the top two UQE actions `a1,a2`, `iqn_policy_margin_mc_ratio` is defined below. Standard deviations are unbiased float32 estimates.

```text
s[b,a] = std_k(risk_quantiles[b,a,k]) / sqrt(K)
ratio[b] = (uqe[b,a1] - uqe[b,a2]) / (sqrt(s[b,a1]^2 + s[b,a2]^2) + 1e-6)
```

`iqn_uqe_full_q_argmax_disagreement` is the argmax disagreement rate between UQE and full Q; `action_full_q_margin.[i]` is `mean_b(full_q[b,i] - max_{a != i}(full_q[b,a]))`. Without a full query for visualization, full-dependent values are `NaN`. The margin ratio is defined for IQN UQE and Thompson policies when action selection uses `K >= 2` quantiles from a tail or from the full interval used by non-spatial Thompson. A point query for action selection gives `NaN` even with a separate full query for visualization. An invalid action index fails fast with its valid range. Diagnostics are passed to ActionInfo as one detached packed Tensor, materialized on CPU only once across multiple key accesses. No diagnostic forward or tau generation is added.

On the Learner side, with current quantiles `z[b,i]`, target quantiles `y[b,j]`, `delta=y-z`, and counts `N,M`, use:

```text
current_scale[b] = std_i(z[b,i]) / sqrt(N)
target_scale[b]  = std_j(y[b,j]) / sqrt(M)
priority_ratio[b] = abs(mean_i(z[b,i]) - mean_j(y[b,j]))
                    / (sqrt(current_scale[b]^2 + target_scale[b]^2) + 1e-6)
pair_abs_td[b] = mean_ij(abs(delta[b,i,j]))
cancellation[b] = clamp(1 - abs(mean_ij(delta[b,i,j])) / (pair_abs_td[b] + 1e-6), 0, 1)
```

`iqn_current_mc_scale`, `iqn_target_mc_scale`, and `iqn_priority_mc_ratio` are batch means. `iqn_first_*` averages only rows undergoing their first Learner priority update, whose priority source is `fixed_initial|max_initial|actor_initial`; `iqn_first_quantile_loss_norm` divides the current sample loss by `N`. Without first-update rows, `per_sample_initial_count=0` and `iqn_first_*=NaN`. The same first-update contract applies with PER disabled, while general scale/ratio values are still calculated. For `N < 2` or `M < 2`, the corresponding scale and dependent ratio are `NaN`. With TBO, measurements use the same h-space as priorities. Learner diagnostics accompany the existing priority readback; with PER disabled, they are still retrieved in one fixed-length pack.

QR and IQN tail diagnostics use the quantiles `z[0..K-1]` in τ order without sorting them by value. Let `h=floor(K/2)`. The median is `(z[h-1]+z[h])/2` for even K and `z[h]` for odd K. For odd K, exclude the center element from both tails. In both cases, compute the following widths in Q-value units.

```text
upper_std = sqrt(mean_{i=K-h..K-1}((z[i] - median)^2))
lower_std = sqrt(mean_{i=0..h-1}((median - z[i])^2))
```

Policy metrics `policy_upper_truncated_std` and `policy_lower_truncated_std` average the final executed action's widths across the batch. `lower_risk_full_q_argmax_disagreement` is the argmax disagreement rate between `mean(z)` and `mean(z)-lower_std`. `quantile_crossing_ratio` is the fraction of adjacent τ pairs for which `z[i] > z[i+1]`, over all samples and actions in the batch. For the final executed action, `policy_selected_crossing_depth_p90_ratio` normalizes `d[i]=max(z[i]-z[i+1],0)` by that action's range, computes nearest-rank p90 over positive crossings per lane, and averages across the batch. A lane without crossings or with zero range contributes `0`. QR uses existing `q_quantiles`. IQN uses only fixed `full_q_quantiles`. The five values retain per-action widths, a detached full-quantile alias, and global diagnostics in a shared payload. The first scalar access gathers the final action and materializes one Tensor on CPU. Percentile sorting also occurs only at this first access. With forced actions too, this access uses the action finalized by Actor.

Learner metric `upper_tail_priority_spearman` is the average-rank Spearman correlation between per-sample `upper_std` from current quantiles for the experienced action and raw PER priority after clipping but before `per.alpha`. QR uses quantile index order; IQN also applies the ascending `current_taus` permutation to the quantiles. Tail values are appended to the existing priority readback only with PER enabled, preserving the pack prefix, clip counts, Replay update order, and absence of new wait boundaries. It is `NaN` when PER is disabled, batch size is below 2, either rank sequence is constant, or `K < 2`. Policy values are also `NaN` when the required full distribution is absent or `K < 2`. Crossing-depth p90 is dimensionless after range normalization, but with TBO it is calculated in h-space like other tail diagnostics, without inverse transformation to real space. All values use float32 and are detached from the training graph.

Current snapshot metrics are registered in `metrics.scalar.@full` in [metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt), not in baseline. See [Observability](140_observability.en.md) for general Event, step-axis, and target contracts.

### 9.2 Performance

- Major boundaries are Actor forward, Replay sampling and H2D, online/target forward, loss, backward, optimizer, and PER priority readback.
- Shared Actors need no additional Network but contend with the Learner's unique lock. Clone Actors separate forwards at the cost of additional memory and synchronization copies.
- PipelineTrainRunner and Replay prefetch provide different one-deep overlaps. Profile them separately to identify whether Runner, Replay, H2D, or GPU learning work was hidden.
- Compare AMP/BF16, fused optimizer, and prefetch with identical settings/seeds, including device support and reproducibility.
- In IQN, intermediate Tensors from fusion onward and in the Head scale with tau count K. Profile Policy K and Learner N/M separately; do not add an `E[Z]` forward.

### 9.3 Error Boundaries

- If a shared Actor's device differs from the Agent device, enable cloning or specify the same device.
- Validate action count, Observation shape, and sample tensor shape/dtype/device at Agent, Actor, and Learner boundaries.
- `actor_approx` hints must be `float32[B,5]`; schema violations fail fast. All columns are checked for finite values. Nonfinite values fail fast in Debug builds and fall back to max initialization in `NDEBUG` builds.
- Unknown Policies, invalid PER modes, nonfinite or out-of-range configuration, and incompatible checkpoints do not allow processing to continue.
- DefaultDQN rejects unknown `quantile_mode`, invalid QR quantile counts, invalid IQN tau counts or tau placement modes, and nonfinite or out-of-range tau lower bounds used by IQN+UQE/spatial Thompson at construction. DefaultDQN and Rainbow validate that `learner.quantile_huber_kappa` is finite and positive at construction, regardless of `quantile_mode`.
- Rainbow requires `num_quantiles>1` when `use_qr=true`; it does not reinterpret invalid counts as ordinary Q.
- Normalize validates `running.post_process_type` at Perception construction and accepts values 0 through 3.
- `model.soft_update_tau` validates finiteness and `[0, 1]` for every active value regardless of configuration. If online or target contains SN and soft updates are configured (`model.hard_update_interval<=0`), every active endpoint must be at most 0.1, except a root constant equal to 1. Hard updates do not use τ for updates, but the profile declaration itself is still validated.

Known issue: Actor normalization runs outside the Agent mutex, while Normalize statistics are updated inside the unique lock of `DefaultDQNAgent::UpdateFromBatch`. The current shipped configuration uses `perception.block.[norm].mode=none` and does not update statistics.

### 9.4 Plasticity Metrics

DQN has two channels. Actual captures a specified branch such as `main_feature` from the train-mode/autocast forwards used for online/target TD calculation, placing features from before target updates in the same `BatchUpdateResult`. Probe takes a uniform sample without replacement from ReplayBuffer, applies existing observation normalization, executes `ForwardOnlineUpTo` in NoGrad/eval mode with the same autocast as the learner, and exposes the Agent's latest values.

Online actual, target actual, and probe enablement and capture cadence are independently determined by the minimum interval of their plasticity scalar subscription rows. Each row's interval is also evaluated using the Observer's bucket rule; only the union of metrics due at that learn step is calculated. This allows a coarser srank cadence while retaining the cadence of dormant and other metrics, and avoids SVD on steps that do not need srank metrics. At the same step, δ=0.01 / 0.05 / 0.20 share one SVD. `final_feature_branch_key` is required and checked for branch existence only when subscribed. With no subscriptions, configuration values are still read and their local ranges validated at construction, while no capture/sample/statistics work occurs. Baseline configuration supplies `main_feature`, while the DTO keeps an omitted value empty rather than filling it implicitly. A known key not measured at that learn step returns `NaN`; an unknown key returns `nullopt`. Probe never reuses old values on non-capture steps or when samples are insufficient. Set the probe size with `learner.plasticity.probe.batch_size`. It must be at least 1. The code defaults to 512, and the shipped `@baseline` sets it to 4096. See Section 4.7 of the [Run Analysis User Guide](030_user_guide_analysis.en.md#47-reading-plasticity-metrics) for interpreting each channel.

For parameters, the online network is partitioned into feature/readout groups by the dependency closure of `final_feature_branch_key`, producing two raw weight norms, two effective weight norms after SN, and two group maximum sigma values. These are measured before applying the update, at a subscription cadence independent of activation capture, and placed in the same `BatchUpdateResult` as a fixed-length eight-element pack with online/target SN validity sentinels. Only the first access to any of the six public values transfers the entire pack to CPU and caches it within the event. Only an abnormal sentinel triggers another Network walk and fail-fast with online/target identification and full layer names. Groups without SN layers have `NaN` sigma and effective norms equal to raw norms. Without subscriptions, neither parameter enumeration nor D2H occurs.

### 9.5 Policy Churn Metrics

DefaultDQN measures changes in online expected Q and greedy actions caused by one learner update on a uniform ReplayBuffer probe without replacement. Together with online/target differences after the target update, it exposes seven scalars under `35_agent_churn`. Measurement resides in the common `dqn::Learner`, but configuration, subscriptions, and baseline publication are DefaultDQN-only; Rainbow and ImageCls remain outside scope. DefaultDQN with NoisyNet compares before / after / target under the same default μ-only condition.

The measurement order is fixed:

1. Only when a Q-derived key fires at that `learn_step`, obtain one complete probe batch with the caller-owned `policy_churn_probe` RNG and apply existing Observation normalization. Set the batch size with `learner.policy_churn.probe.batch_size` (default 1024).
2. Complete normal training forward, backward, and gradient clipping.
3. Obtain `online-before` immediately before the actual optimizer step and `online-after` immediately after it.
4. Execute the normal hard copy or soft update.
5. Obtain `target-after` if target-related keys are needed. In either case, finalize the fixed-length pack of seven float32 values on the CPU in `BatchUpdateResult`.

Churn forwards use `NoGrad`, eval mode, and FP32 with autocast explicitly disabled; the precision contract remains unchanged even when the outer Learner uses BF16/FP16. TD/QR use the Network's `q`. IQN expands `learner.policy_churn.iqn.num_taus` values of `(i+0.5)/K` across the probe batch, shares the same Tensor across before/after/target, and treats the resulting `q` as expected Q. Differences remain in Network output space without TBO inverse transformation.

The four online metrics are action churn rate, mean absolute Q difference over all states/actions, and the maximum/minimum across actions of state-averaged signed Q differences. The two target metrics are greedy disagreement rate and mean absolute Q difference after target update. `target_sync_age` is `learn_step % hard_update_interval` after a hard update, and `NaN` for soft updates. At hard-sync steps, online/target metrics are exactly 0.

Subscriptions interpret only train-scope `@learn $learn_step $update_result` and use a per-key `IntervalGate`. The online group needs before+after, the target group after+target, and age alone needs no sample/forward. Combined subscriptions share the probe and after result. With no subscriptions, no samples, forwards, aggregation, or payloads are produced. If a complete probe batch is unavailable, do not shrink it; set all six Q-derived values to `NaN`. All seven keys are always known: not due or unavailable means `NaN`, and only unknown keys return `nullopt`.

All seven baseline rows use interval 503. For hard-update interval `C` and metrics interval `I`, if `C / gcd(C, I) == 1`, the observation phase is fixed at `target_sync_age=0`, so warn once per interval. Two or more phases and soft updates are allowed without warnings.

### 9.6 Replay Fit Diagnostics

Explicitly selecting `metrics.scalar.@replay_fit` observes 13 metrics under `46_agent_replay_fit` every 503 learner updates by default. It is not included in default profiles. Per-row IntervalGates combine requests for the current update, distinguishing requests for population counts only, one group only, TD only, loss only, or actual PER only. With PER disabled, actual-PER means and selection ratios are NaN, and requests only for those values do not evaluate groups.

Measurement occurs after existing plasticity/policy churn probes and before `UpdateFromSamples`. Both Networks are evaluated in eval/NoGrad/FP32 mode, restoring modes even on exceptions. It does not touch training capture, normalization statistics, optimizer, or PER updates. IQN uses fixed midpoints; hard UQE tail/point selection follows Policy-owned risk State. Policy diagnostic options also control internal autocast, auxiliary full queries, and policy diagnostics.

Target construction shares `MakeTarget` and per-sample errors share `ComputeElementError` with training. IQN tau generators are called at their original positions, preserving normal RNG consumption order. Diagnostic batch dimensions come from input shapes. TD uses the absolute signed residual; loss uses the method-specific value before IS weighting. TD clipping applies only to TD losses. QR/IQN sum/mean and kappa conventions match training.

Each group's count is configured by `learner.replay_fit.probe.batch_size=1024`, and IQN fixed quantile count by `learner.replay_fit.iqn.num_taus=32`; both must be positive integers. Results are stored in each update's `BatchUpdateResult`. Unsubscribed, non-measurement, insufficient-count, and zero-denominator cases return NaN; only unknown keys return nullopt. Uniform TD is population-weighted, and ratios are ratios of means. Empty groups contribute nothing to the weighted sum; a nonempty group with insufficient samples makes the overall mean NaN.

If learning is enabled and the resolved target Policy is ThompsonSampling, subscription configuration fails fast. With learning disabled, no measurement occurs. See [ADR 0039](../adr/0039-replay-fit-sampling-history-groups-not-holdout.md) and [RFD0073](../memo/done/0073_replay_fit_metrics_10rfd.md) for the rationale and complete metric table.

### 9.7 Noisy Diagnostics

`metrics.scalar.@noisy`, group `47_agent_noisy`, measures eight feature/readout × weight/bias σ mean-abs / L2-ratio statistics and three probe metrics, `noisy_q_abs_diff`, `noisy_action_disagreement_ratio`, and `noisy_action_entropy`, before updates. The subscription interval defaults to 503 updates. Empty feature populations legitimately produce NaN. The denominator of each L2 ratio uses only the corresponding μ. Known unmeasured, insufficient, or inapplicable keys return NaN. Only unknown keys return nullopt.

Probe defaults are `learner.noisy_probe.probe.batch_size=128`, `num_draws=32`, and `iqn.num_taus=32`. A dedicated RNG samples B states uniformly without replacement. Evaluation uses FP32, eval, and NoGrad, with fixed midpoint τ for IQN. The μ-only evaluation uses one default Forward pass. The sample side uses a dedicated prepared executor for R evaluations with sample/call/batch. All states share ε within a draw. Draws are independent. All three metrics use the same inference results to accumulate the mean absolute Q difference, the argmax disagreement rate, and the mean entropy of per-state action frequencies in nats.

Statistics-only subscriptions do not execute probes. Dedicated boxes, clocks, RNGs, and mode/precision guards leave ordinary ε, RNGs, and persistent SN buffers unchanged. Existing probes use default μ-only, while actual metrics use ordinary forward outputs. No additional μ-only Q statistics are published.

### 9.8 Gradient Noise Scale

TD / QR / IQN pass the length-B weighted element loss computed under autocast and its mean, the existing loss, to `Optimize(primary_loss, weighted_element_loss, skip_loss)`. Before zero_grad, measurement obtains gradients for k microbatches from the same graph through autograd::grad (retain_graph, allow_unused, create_graph=false). It adds no forwards or random draws and changes neither training .grad nor optimizer state. Shared calculations reside in nn_util; Learner owns subscriptions and EMA State. The scope is a single loss with AdamW. With skip enabled, GNS still uses only Q's weighted_element_loss, excluding skip_loss.

From mean squared microbatch gradients s and squared mean gradient b, estimate signal `(k*b-s)/(k-1)` and variance `(s-b)*B/(k-1)`. The Adam version uses the fixed preconditioner `1/(sqrt(v_hat)+eps)` from pre-update exp_avg_sq and step, the parameter group's beta2, and learner.adam_eps. Only gradients obtained in this measurement determine whether a parameter is used: exclude parameters unused by every microbatch and treat partially unused gradients as zero contributions. Missing state for a used parameter makes only its group and all unavailable. Feature dependency-closure/readout classification matches weight norms, but also includes used Noisy sigma parameters.

Train-scope @learn / $update_result subscriptions use per-key IntervalGates. Measurement occurs once at the union of firing points evaluated against learn_step before incrementing it. Subscribed versions/groups share measurement points, updating each available signal/variance EMA pair once. Finite negative signals are retained; nonpositive EMA signal produces NaN scale/ratio. Unavailable measurements neither update EMA nor publish previous values. Empty groups have NaN raw values and scale and contribute zero to all. Each key publishes only when its own gate fires; known unsubscribed, unfired, or unavailable keys return NaN, and only unknown keys return nullopt. EMA is not saved in checkpoints.

The 15 metrics under 49_agent_gradnoise require explicit subscription through metrics.scalar.@gradnoise (all rows use interval 503). `learner.grad_noise.num_micro_batches` defaults to 8 and must be at least 2 and divide B evenly. `learner.grad_noise.ema_alpha` defaults to 0.05 and must be finite in (0,1]. Validate the local range of `learner.grad_noise.num_micro_batches` and `learner.grad_noise.ema_alpha` during construction even without subscriptions. When subscribed, check that B is a multiple of the number of micro-batches. Reject FP16 before learning. FP32 / BF16 are supported, including BF16 rounding in the measurement. Validate final_feature_branch_key only for group-specific subscriptions. Different intervals are allowed with one startup WARN. Values are conditional on shared Noisy epsilon. Cross-sample coupling such as BatchNorm does not guarantee an independent-sampling interpretation.

### 9.9 Attention Entropy Diagnostics

Let n be the number of active tokens in each sample. The entropy of the distribution, excluding empty keys, is divided by ln n. Samples with n below 2 and queries at empty positions are excluded, and the remaining queries are averaged with equal weight across heads and samples. If none remain, the value is NaN. Without a mask, n is the sequence length.

The shared DefaultDQN TD/QR/IQN Learner takes the union of updates due from `attention_entropy.[n]` subscriptions using `@learn $update_result` and measures only before parameter updates. `learner.attention_entropy.probe.batch_size` defaults to 256 and must be at least 1. A Learner-owned dedicated RNG (named seed `attention_entropy_probe`) samples ReplayBuffer uniformly without replacement; insufficient samples leave that update unmeasured. Normalization is applied without updating statistics. A partial forward pass to `learner.final_feature_branch_key` uses eval, NoGrad, the Learner's autocast, and the default Context. IQN taus are unnecessary. Training RNG, PER statistics, normalization statistics, and network buffers remain unchanged, and execution modes are restored even on exceptions.

Capture requests `TransformerEncoder/attention_entropy/`. Layer-count-length Tensors from each executed module are concatenated in execution order and transferred to CPU once for all layers. Results enter `BatchUpdateResult` with zero-based global indices, without further averaging or normalization. Unmeasured updates and insufficient samples return NaN through `GetScalar` without carrying values forward. Noninteger or negative indices fail fast during subscription; out-of-range indices fail at the first measurement with the key, layer count, valid range, and layer count for each populated capture key. A dependency closure without a Transformer stops because the capture prefix is unfulfilled. With no subscriptions, no sampling, extra forward, or entropy calculation occurs.

Each value averages over a layer's heads, queries, and samples and normalizes by `ln n` to lie in 0–1: 1 means uniform attention and 0 concentration on one token. It supports comparing layer-average concentration over time with performance, without identifying individual concentrated heads or establishing causality for performance decline. `metrics.scalar.@attention` (outside baseline) publishes four layers under `48_agent_attention` at interval 503. See [RFD0093 validation](../../src/core/base/testdata/rfd0093/README.md).

### 9.10 Value decomposition

[214 Value Decomposition](214_value_decomposition.en.md) defines the Heads and how to combine them, the targets, losses, and PER for the two components, merge/split behavior, the intrinsic scaler, Actor diagnostics, and the Trace contract for `intrinsic.value_mode=decomposed`. The optional `77_agent_value` group selected by `metrics.scalar.@value_decomposition` publishes per-Head loss, Q, gradient norms, intrinsic-Q share and scaler multiplier, training-Actor lane means, and eval/eval_target session aggregates. Default subscriptions do not include it.

### 9.11 Q Network Updates

Both agents support optional `metrics.scalar.@q_update` subscriptions (interval 503). `@learn $learn_step $update_result` uses the learning step before increment. `q_param_update_norm` is the L2 norm of the change in online Q parameters from before the first update to after all updates. `q_param_update_ratio` divides it by the initial L2 norm. Count shared parameters and NoisyNet σ once. Exclude the target, skip-only network and RND. Both metrics work with PER disabled.

A zero denominator makes only the ratio NaN. Unsubscribed metrics and steps outside their intervals return NaN, as do paused learning and nonfinite parameters before or after the update. When neither metric is due, the Learner skips the snapshot and difference calculation.

## 10. Tests and Extension Checklist

Use `[rfd0232]` and `[q_update]` to verify the configuration and the magnitudes of Q parameter updates for both agents. Check that changing subscription intervals preserves the learning result and next draw.

Use the [RFD0211 verification resources](../../src/core/base/testdata/rfd0211/README.md) to check reward scaler outputs and clipping statistics.

Use the [RFD0182 validation assets](../../src/core/base/testdata/rfd0182/README.md) to confirm that definitions and test bodies match before and after the file split, and that Runner learning results match.

When changing value decomposition or reward scalers, use [RFD0121 validation assets](../../src/core/base/testdata/rfd0121/README.md) for numerical checks, the checkpoint decision table, before/after comparison of five default configurations, and Atari performance measurements.

When changing construction, configuration reading, intrinsic reward, or diagnostic responsibilities, use the [RFD0128 validation assets](../../src/core/base/testdata/rfd0128/README.md) for before/after comparisons across 34 configurations, continuation from an old checkpoint, Release performance, and metric-order mutation checks.

When changing the TD/QR/IQN update flow, Munchausen evaluation, or Bellman target assembly, use the [RFD0125 validation assets](../../src/core/base/testdata/rfd0125/README.md) for baseline capture, before-and-after comparisons for 31 configurations and BF16, numerical checks of the target formulas, and Release performance comparisons.

See [RFD0116 validation](../../src/core/base/testdata/rfd0116/README.md) for the intrinsic reward multiplier, auxiliary learning, checkpoint saving and restoration, equivalence when disabled, configuration groups, and smoke tests. Measure performance separately without competition from other Runs.

See [RFD0106 validation assets](../../src/core/base/testdata/rfd0106/README.md) for Actor skip NN execution settings, exact equality across seven defaults, all-key comparisons of four Envs with default/skip configurations, and isolation through qbert evaluation.

- [RFD0104 validation](../../src/core/base/testdata/rfd0104/README.md): Actor length ranges, auxiliary windows, six default-equivalence cases, and stage 0/1 execution and aggregation.

When changing the skip update mode, weights, session metrics, or groups of network architectures, check the numerical results, checkpoints, configurations, and Run comparisons in the [RFD0103 validation assets](../../src/core/base/testdata/rfd0103/README.md).

See [RFD0101 validation assets](../../src/core/base/testdata/rfd0101/README.md) for comparisons and actual-Run procedures.

Changes to TempoRL windows, Actor, Learner, checkpoints, or metrics require the contract tests, disabled-skip equivalence across four Envs, smoke checks, and Atari performance comparisons in [RFD0098 validation assets](../../src/core/base/testdata/rfd0098/README.md). Record long-learning acceptance separately from short validation.

Main DQN tests reside in `dqn_*_test.cpp` for individual roles and concrete Agents and in [dqn_test.cpp](../../src/algo/dqn/src/dqn_test.cpp). [dqn_actor_test.cpp](../../src/algo/dqn/src/dqn_actor_test.cpp) covers the exploration ladder. DQN validation also uses [intrinsic_test.cpp](../../src/core/base/src/intrinsic_test.cpp) and [tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp). Shared Replay tests reside in [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp).

When adding or modifying a DQN Agent, check at least the following:

1. Explicitly place each responsibility in the outer Agent, common DQN component, or ReplayBuffer layer.
2. If the outer Agent returns itself from `CreateLearner()`, keep mutex acquisition and pre/postprocessing outside the inner Learner call.
3. Test each Actor catalog entry's Policy, source Network, shared/clone behavior, and `Sync()` contract.
4. Validate enabled/disabled combinations of TD/QR/IQN, Dueling, Double DQN, N-step, and PER through both Config and shapes. For IQN, also check N≠M, N=1, and non-mutation of input Observations.
5. Use generation-aware `item_keys` from sampling for PER updates; do not substitute physical indices.
6. Keep the `actor_approx` schema within the DQN layer; do not introduce Q-value semantics into common ReplayBuffer.
7. List saved and unsaved State and test compatible and incompatible checkpoints.
8. Define each added metric's source, step axis, and `nullopt` or `NaN` conditions for unsupported Agents.
9. When modifying policy churn, check zero updates, online differences, hard/soft targets, the FP32 autocast boundary, IQN fixed taus, subscription gates, and non-interference from caller-owned probe RNGs.

10. When changing gradient noise measurement, verify that the mean of `Optimize`'s second argument matches loss, the estimation formulas, per-group availability, subscription unions/shared EMA, and ON/OFF non-interference in a deterministic environment. See [RFD0092 validation assets](../../src/core/base/testdata/rfd0092/README.md) for mainline BF16 smoke, wall time/additional memory, and unavailable-value rates.

11. When changing attention diagnostics, verify subscription unions, pre-update layer averages, capture positional order, unmeasured NaN, and non-interference with RNG/statistics/buffers/modes. See [RFD0093 validation assets](../../src/core/base/testdata/rfd0093/README.md) for both smoke runs and GPU/performance acceptance.

## 11. Related Documents

### 11.1 Design Documents

- [Framework Overview](010_framework_overview.en.md)
- [Runtime and Configuration](100_runtime_and_configuration.en.md)
- [Agents and Learning](110_agents_and_learning.en.md)
- [Neural Networks](130_neural_networks.en.md)
- [Observability](140_observability.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [Applications and Tools](160_applications_and_tools.en.md)
- [Agent Implementation Ownership Guidelines](../ownership_guideline.md)

### 11.2 ADRs

- [DefaultDQN TBO scope ADR](../adr/0001-default-dqn-tbo-scope.md) (§2.1.10, §7.1)
- [Actor initial-priority approximation ADR](../adr/0010-actor-priority-mean-q-approx.md) (§2.5)
- [Replay initial-priority hint responsibilities ADR](../adr/0012-replay-initial-priority-hint-completion.md) (§2.5)
- [Actor Network ownership ADR](../adr/0013-actor-network-resource-policy.md) (§6.1, §8.1)
- [IQN bind product DAG ADR](../adr/0018-iqn-via-bind-product-dag.md) (§2.1.4)
- [IQN+UQE action scores ADR](../adr/0019-iqn-uqe-score-without-extra-forward.md) (§2.4, §2.5)
- [Plasticity metric channels ADR](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md) (§9.4)
- [Spectral normalization ADR](../adr/0032-spectral-norm-self-impl-buffer-semantics.md) (§8.2, §9.3)
- [Measuring policy churn ADR](../adr/0033-policy-churn-fixed-probe-and-target-lag.md) (§9.5)
- [Computing Munchausen targets ADR](../adr/0035-munchausen-target-learner-local-real-space.md) (§2.1.7, §6.3)
- [Actor Q hints for Munchausen ADR](../adr/0036-actor-q-hint-three-columns-munchausen.md) (§2.5, §9.3)
- [Named Actor catalog ADR](../adr/0038-actor-config-catalog-without-runmode.md) (§2.4, §6.1, §6.4)
- [Replay fit diagnostics ADR](../adr/0039-replay-fit-sampling-history-groups-not-holdout.md) (§9.6)
- [NoisyNet execution state and configuration keys ADR](../adr/0048-noisynet-epsilon-in-caller-execution-state-and-nn-forward-key.md) (§7.3)
- [Optimizer settings when loading a checkpoint ADR](../adr/0053-checkpoint-load-applies-current-config-to-optimizer-options.md) (§8.2)
- [Measuring gradient noise scale ADR](../adr/0054-gradient-noise-scale-in-band-microbatch-split-includes-bf16.md) (§9.8)
- [Approximate priority in step traces ADR](../adr/0058-approx-priority-column-computed-by-agent-step-diagnostics.md) (§6.2)
- [Roles of the auxiliary Network and target ADR](../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md) (§6.5, §8.2)
- [Variable-length Replay windows ADR](../adr/0063-replay-slot-keeps-per-step-reward-and-end-and-samples-variable-windows.md) (§6.5)
- [ProfiledValue constant syntax ADR](../adr/0064-profiledvalue-bare-scalar-reads-as-value-field.md) (§2.4)
- [Time-varying discount factors ADR](../adr/0065-scheduled-gamma-recomputes-return-at-sample.md) (§2.5)
- [Five-column Actor Q hints ADR](../adr/0075-actor-q-hint-five-columns-carry-per-head-values.md) (§2.5, §9.3)

### 11.3 Reference Papers

Dates indicate the publication month for DQN and the first arXiv submission month for the other papers.

- [DQN, 2015/02] Mnih et al. "Human-level control through deep reinforcement learning." Nature 518, 529–533. [Paper][paper-dqn]
- [Double DQN, 2015/09] van Hasselt, Guez, Silver. "Deep Reinforcement Learning with Double Q-learning." AAAI 2016. [Paper][paper-double-dqn]
- [PER, 2015/11] Schaul et al. "Prioritized Experience Replay." ICLR 2016. [Paper][paper-per]
- [Dueling, 2015/11] Wang et al. "Dueling Network Architectures for Deep Reinforcement Learning." ICML 2016. [Paper][paper-dueling]
- [NoisyNet, 2017/06] Fortunato et al. "Noisy Networks for Exploration." ICLR 2018. [Paper][paper-noisy]
- [Thompson Sampling, 2017/07] Russo, Van Roy, Kazerouni, Osband, Wen. "A Tutorial on Thompson Sampling." Foundations and Trends in Machine Learning 11(1), 1–96, 2018. [Tutorial][paper-thompson]
- [Rainbow, 2017/10] Hessel et al. "Rainbow: Combining Improvements in Deep Reinforcement Learning." AAAI 2018. [Paper][paper-rainbow]
- [QR-DQN, 2017/10] Dabney, Rowland, Bellemare, Munos. "Distributional Reinforcement Learning with Quantile Regression." AAAI 2018. [Paper][paper-qr]
- [Ape-X, 2018/03] Horgan et al. "Distributed Prioritized Experience Replay." ICLR 2018. [Paper][paper-apex]
- [IQN, 2018/06] Dabney, Ostrovski, Silver, Munos. "Implicit Quantile Networks for Distributional Reinforcement Learning." ICML 2018. [Paper][paper-iqn]
- [TBO, 2018/05] Pohlen et al. "Observe and Look Further: Achieving Consistent Performance on Atari." arXiv:1805.11593. [Paper][paper-tbo]
- [RND, 2018/10] Burda, Edwards, Storkey, Klimov. "Exploration by Random Network Distillation." arXiv:1810.12894. [Paper][paper-rnd]
- [Munchausen, 2020/07] Vieillard, Pietquin, Geist. "Munchausen Reinforcement Learning." NeurIPS 2020. [Paper][paper-munchausen]
- [TempoRL, 2021/06] Biedenkapp, Rajan, Hutter, Lindauer. "TempoRL: Learning When to Act." ICML 2021. [Paper][paper-temporl]

[paper-dqn]: https://doi.org/10.1038/nature14236
[paper-double-dqn]: https://arxiv.org/abs/1509.06461
[paper-per]: https://arxiv.org/abs/1511.05952
[paper-dueling]: https://arxiv.org/abs/1511.06581
[paper-noisy]: https://arxiv.org/abs/1706.10295
[paper-thompson]: https://arxiv.org/abs/1707.02038
[paper-rainbow]: https://arxiv.org/abs/1710.02298
[paper-qr]: https://arxiv.org/abs/1710.10044
[paper-apex]: https://arxiv.org/abs/1803.00933
[paper-iqn]: https://arxiv.org/abs/1806.06923
[paper-tbo]: https://arxiv.org/abs/1805.11593
[paper-rnd]: https://arxiv.org/abs/1810.12894
[paper-munchausen]: https://arxiv.org/abs/2007.14430
[paper-temporl]: https://arxiv.org/abs/2106.05262
