<!-- translated-from: 020_user_guide_run.jp.md blob:14218cd74bd90bf44e1c7e331058417a65ef1133 date:2027-01-01 progress:done -->
# Run Execution User Guide

> Primary perspective: workflow (configuration, startup, operation, shutdown, and artifact inspection)

## 1. Introduction

### 1.1 Purpose

This guide explains the basic steps from configuring a Run in ANET RL Runner through operating the training and evaluation screens to inspecting artifacts after shutdown.

### 1.2 Audience

- Users configuring existing Envs and Agents to execute Runs
- Users learning basic operations of Train, Eval, and visualization panels
- Users inspecting logs, metrics, and checkpoints saved in a Run directory

### 1.3 Scope

This guide covers the current `AnetRLRunner`, `apps/runner/config` and its configuration syntax, standard GUI operations, and Run artifacts.
Implementing new Envs, Agents, or Observers is outside its scope; see the respective design documents.

> [!NOTE]
> The execution paths in this guide have been verified with Windows x64 and NVIDIA CUDA. For CPU-only, operation has been confirmed only for the LunarLander `LunarLander_cpu.txt` configuration (the initial `_default`). Other CPU-only configurations, Linux, macOS, and other GPU backends are unverified and are not guaranteed to produce the same results.

## 2. Preparation

### 2.1 Requirements

This guide assumes that `apps/runner/bin/Release/AnetRLRunner.exe` has been built and that the DLLs and configuration required by the runner are installed. The verified configuration uses Windows x64, an NVIDIA driver/CUDA runtime, and CUDA-enabled libtorch.

See [Development Environment](040_development_environment.en.md) for development setup, dependencies, CMake presets, and build instructions.

### 2.2 Choosing Configuration Files

When started without arguments, the runner displays a workspace selection dialog and selects the Env from the chosen workspace's `config/_main.txt`. The shared `apps/runner/config/_main.txt` loads only Agent, Network, metrics, and similar settings; Env selection is kept in the workspace. For a new workspace, or missing workspace configuration when first selecting an existing directory, `apps/runner/config/_workspace_template.txt` is copied to `config/_main.txt`. The template's default Env is `LunarLander_cpu.txt`, which loads `LunarLander.txt` and then selects `run.@cpu` (QR, no BF16), which is light enough for the CPU. For GPU configurations, select `LunarLander.txt` directly.

```text
# data/workspaces/<workspace>/config/_main.txt
#$include <LunarLander.txt>
$include <DropMerge.txt>
```

Enable only the intended Env configuration for a Run. See [3. Writing Configuration Files](#3-writing-configuration-files) for selection chains such as `app.$`, `DefaultDQNAgent.$`, and `metrics.scalar.$` within each Env configuration, the distinction between `=` and `?=`, and the effects of command-line `key=value` assignments.

### 2.3 Initial Settings to Check

| Key | Role |
|---|---|
| `app.run_name` | Run name. `{t}` expands to the startup time |
| `app.runs_dir` | In workspace mode, Runner derives this as `<workspace>/runs`. Configuration and CLI changes are prohibited |
| `app.train_auto_start` | `true` starts training after GUI initialization. `false` waits for a manual start |
| `app.show_error_dialog` | `true` (default) shows errors in the log and in a dialog. `false` records them only in the log |
| `app.save_agent_on_close` | Whether to save `agent_close.anet` automatically on shutdown. Defaults to `true`. Manual Save Checkpoint remains available when `false` |
| `app.drain_timeout_sec` | Overall upper limit, in seconds, for waiting for background Observers to finish on shutdown. Defaults to 3600. Accepts only positive integers |
| `app.eval_panel.auto_start` | `true` starts EvalPanel evaluation immediately after startup. `false` waits for a manual start |
| `run.seed` | Base seed for the Run |
| `run.train.num_envs` | Number of lanes in the training BatchEnv |
| `run.train.actor` | Catalog name of the training Actor. Defaults to `train` |
| `run.eval.[tag].actor` | Catalog name of the evaluation Actor. Defaults to the evaluation tag name |
| `agent.class_id` | Registered Agent class name. `DefaultDQNAgent` selects DQN, `RainbowAgent` selects Rainbow, `PPOAgent` selects PPO, `ImageClsAgent` selects image classification, and `MuZeroAgent` selects the MuZero prototype |
| `agent.device` | Agent device, default `auto` |
| `env.worker_type` / `env.worker_threads` | When running single Envs together, set `worker_type` to `0` (auto), `1` (sequential), or `2` (thread pool). A single lane runs sequentially for any value. For `worker_threads` values, see [Env shared settings](120_environments.en.md#71-shared-settings) |
| `env.device` | Env device, default `cpu` |
| `run.eval_device` | Device for configured eval, default `auto` |
| `backend.deterministic_algorithms` | `true` requires deterministic algorithms. `false` removes that constraint |

Device values are `auto`, `cpu`, `cuda`, and `cuda:N`. `auto` selects the current GPU when CUDA is available and CPU otherwise. `cpu` selects the CPU, `cuda` the current GPU, and `cuda:N` GPU number N. The requested device settings are recorded in `config/config_data.txt`. The effective devices are recorded in `json/agent.json`, `json/env.json`, and `json/run.json` as `effective_device` or `effective_eval_device`. When Env runs on the CPU and Agent and Eval on CUDA, include device transfer costs when assessing performance.

### 2.4 Choosing an Evaluation Slot's Policy

Evaluation slots refer to `<Agent>.actor.[key]` by name. Policy type, epsilon, network, and cloning are specified in the Agent catalog. For example, to evaluate DefaultDQN's online network with epsilon 0.1:

```properties
DefaultDQNAgent.actor.[explore].$ = DefaultDQNAgent.actor.[eval]
DefaultDQNAgent.actor.[explore].policy.policy_type = EpsilonGreedy
DefaultDQNAgent.actor.[explore].policy.epsilon.type = constant
DefaultDQNAgent.actor.[explore].policy.epsilon = 0.1
DefaultDQNAgent.actor.[explore].network = online
DefaultDQNAgent.actor.[explore].clone_model = true
run.eval.[explore].actor = explore
run.eval.[explore].eval_batch_size = 2
run.eval.[explore].eval_episodes = 2
run.eval_schedule.[explore].interval = 100
run.eval_schedule.[explore].offset = 0
run.eval_schedule.[explore].warmup_count = 1
run.eval_schedule.[explore].use_background = false
run.eval_schedule.[explore].wait_on_exit = true
metrics.scalar.[explore/epsilon] = $eval.[explore] $actor epsilon @session_end
```

For constant exploration, specify both `policy.epsilon.type = constant` and the bare value `policy.epsilon = 0.1`. For time-varying exploration, use `type = linear|cosine|cosine_restart|exponential|phased` and the corresponding fields.

> [!NOTE]
> A bare value written where a nonconstant type is inherited is retained but not evaluated. To switch to constant, specify both the type and the bare value. Only constants inside a phase use `phase.[name].value`.

The shared slots are `eval_target` and `eval`, referring to target and online respectively. Existing metrics output tags are retained. Undefined Actor references fail at startup, but definitions without schedules and slots with `interval=0` do not create Actors. Shared Actors use the same device as the Agent. MuZero does not support cloning; specify `clone_model=false`.

### 2.5 Learning Extrinsic and Intrinsic Values Separately

Configure the RND target/predictor, select `run.@rnd` in a DefaultDQN configuration, and set `DefaultDQNAgent.intrinsic.value_mode = decomposed`. Avoid combining it with skip.

To change intrinsic gamma, specify both `learner.intrinsic.discount_mode = separate` and `learner.intrinsic.gamma`. To use only extrinsic value in an evaluation Actor, specify `actor.[eval].intrinsic.action_beta_mode = fixed` and `actor.[eval].intrinsic.action_beta = 0` for that Actor. Prefix all these keys with `DefaultDQNAgent.`.

To divide intrinsic reward by the standard deviation of per-lane discounted sums, set `use_dynamic_scaling = true`, `dynamic_mode = return_std`, and `use_auto_post_scale = false` under `intrinsic.reward_scaler`. Check Logs for the values reported while learning is disabled and for notices about unused nondefault settings. See [Value Decomposition](214_value_decomposition.en.md) for details.

> [!NOTE]
> The default `combined` mode uses one Q, while `decomposed` separates extrinsic and intrinsic Heads. Decomposed mode shares Body features and gamma by default. Dedicated gamma has no default. The intrinsic reward scaler defaults to an identity transform.

## 3. Writing Configuration Files

This chapter explains only the syntax and precedence needed to read and write files in `apps/runner/config`. [CONTEXT.md](../../CONTEXT.md) is the canonical terminology reference. Section 2.1 of [Runtime Infrastructure and Configuration](100_runtime_and_configuration.en.md) covers detailed contracts and resolver internals.

### 3.1 Basic Policy

1. Build configuration as a base plus differences. Shared files and profiles provide the base, selection chains joined with `>` provide differences, and values written directly in Env-specific files provide the final explicit assignments.
2. `X.$ = …` specifies the base for configuration X. `X.key = v` is an explicit assignment that overrides the base; `X.key ?= v` is a default value (default key) overridden by the base.
3. The order of lines with different keys does not affect the result. If the same key is written twice, the later value wins; if `=` and `?=` are mixed, `=` wins regardless of order. Reassigning the same `X.$` replaces its entire chain.
4. Run profiles and command-line assignments override ordinary configuration. Their precedence applies only to the specified key, not to every configuration key inherited from that key.
5. Choose operators according to the file's role. Use `?=` for base definitions in shared files (`common.txt`, `agent.txt`, `nn*.txt`, `metrics_*.txt`). In Env-specific files (`<Env>.txt`), use `?=` only in the default-settings block and `=` elsewhere. Selection declarations `.$`, Run profiles, and CLI assignments always use `=`.

### 3.2 Terminology

| Term | Meaning | Example |
|---|---|---|
| Profile | A named configuration component containing a segment beginning with `@`. It does not contribute values until selected | `backend.@deterministic`, `DefaultDQNAgent.@baseline` |
| Selection chain | A declaration such as `X.$ = A > B` that merges each term's final values from left to right as differences to build X's base | `DefaultDQNAgent.$ = @baseline > @iqn > @heavy > A1 > @bf16 > A2` |
| Final selection values | The set of values and keys after applying the selection source's own base, partial selections, explicit assignments, Run, and CLI settings. Each chain term contributes this set | The final values of `@iqn` include the configuration keys in `@iqn` and the result of the `.$` selection for `@iqn` |
| Catalog | A set of component definitions identified by `[key]` and referenced by name | `net.block.[Linear_120]`, `run.eval.[test1]`, `metrics.scalar.@baseline.[21_eval/01_target_reward]` |
| Override layer | An ordinary prefix for differences placed at the end of a chain in an Env-specific file. A1/A2/A3 target Agent, E1 targets Env, M1/M2 target Metrics, and P1 targets app; larger numbers indicate more temporary settings | `A2.learner.per.alpha = 0.2` |
| Run profile | A named set of selections and values characterizing a Run, declared as `run.@<name>` and selected with `run.$` | `run.@repro` |
| Explicit assignment | Value assigned directly to the key with `=`. Overrides the base | `E1.enable_wind = true` |
| Default key | A default written with `?=`, overridden only when that configuration's base supplies the same key | `AtariEnv.game ?= pong` |

### 3.3 Syntax Reference

| Syntax | Example | Meaning |
|---|---|---|
| `key = value` | `E1.enable_wind = true` | Explicit assignment. Overrides the base and the default key |
| `key ?= value` | `AtariEnv.game ?= pong` | Default key. Remains unless the configuration's `.$` supplies the same key |
| `Owner.@name : key = v` | `LunarLanderEnv.@trunk : wind_power = 3.0`, `DefaultDQNAgent.@qr  : quantile_mode = qr` | Profile definition. Separate the boundary with `:` and do not continue it with `.`. `:` means the same as `.` and is used only at a profile boundary |
| `@vars : key = v` | `@vars : max_exp_step  = 100,000,000` | Value slot, referenced with `${@vars.max_exp_step}` |
| `Owner.$ = A > B > C` | `DefaultDQNAgent.$ = @baseline > @iqn > @heavy > A1 > @bf16 > A2` | Selection chain. Short `@name` refers to `Owner.@name` |
| Fully qualified term | `LunarLanderEnv.$ = LunarLanderEnv.@trunk > E1` | Refers to the prefix exactly as written. Definitions owned by another owner can also be selected |
| `Owner.sub.$ = …` | `run.eval.[test1].env.$ = LunarLanderEnv.@test1` | Partial selection: a base for only part of the subtree |
| `[key].leaf`, `[key].$` | `net.block.[Linear_120].type ?= Linear`, `net.block.[MLP_FC1].$ = net.block.[Linear_120] > net.block.FC1` | Definition of a catalog item and its base |
| Metrics definition and selection | `metrics.scalar.@baseline : [21_eval/01_target_reward] ?= mean.episode_return $runner @session_end $eval.[eval_target]`, `metrics.scalar.$ = metrics.scalar.@baseline > metrics.scalar.@iqn_search_p0 > M1` | Catalog whose `[key]` is a tag; selection uses a chain |
| Override layer | `A2.learner.per.alpha = 0.2`, `app.$ = app.online > P1` | Differences in an Env-specific file, placed at the end of the chain |
| `run.@name : key = v` | `run.@iqn32_stratified : A2.learner.per.alpha = 0.2` | Run profile configuration key |
| `run.@name : Owner.$ = …` | `run.@repro : backend.$ = backend.@deterministic` | Chain replacement by a Run profile |
| `run.$ = …` | `#run.$ = run.@repro` (file), `run.$=run.@v5_iqn_impala_x2>run.@a5>run.@a5_apex>run.@va_base` (bat/CLI) | Run selection |
| `$include <file>` | `$include <common.txt>` | Include. The `"path"` form is also supported |
| CLI `key=value` | `E1.game=breakout`, `A3.auto_load_file=<path>` | Startup argument. The specified key has highest precedence |
| `${full.key}` | `app.run_name = run_{t}_atari_${E1.game}` | One-level reference to a resolved final value |
| `#`, `//` | `DropMergeEnv.grid_cols ?= 40              # Grid columns (horizontal)` | The rest of the line is a comment |
| `{t}` | `app.run_name ?= run_{t}` | Expands to the startup time |

### 3.4 Syntax Details

#### 3.4.1 Configuration Value Assignment with `=` and `?=`

`key = value` declares an explicit assignment; `key ?= value` declares a default key.

- An explicit assignment overrides values supplied by the same configuration's `.$`. This also applies within a profile: combining `X.@fast : $ = @baseline` with `X.@fast : lr = 0.01` makes `@fast` equal to `@baseline` with only `lr` changed.
- A default key is overridden if that configuration's `.$` (whole or partial) supplies the same key; otherwise it remains. Replacing a chain does not remove default keys.
- For repeated assignments to a key with the same operator, later values win, including across `$include` and additional files. If `=` and `?=` are mixed, `=` wins regardless of order; a later default key never cancels an explicit assignment.
- `?=` is allowed only on configuration keys. Using it on `.$`, a Run profile (`run.@x : …`), or the CLI causes a load error.
- Pitfall: separating `?` and `=` as in `key ? = v` is an error. A `?=` within a profile yields only to that profile's own `.$`; it reaches the outer configuration as an ordinary base value.

```properties
backend.cudnn_benchmark ?= false                   # 既定キー
backend.torch_num_threads ?= 1                     # 既定キー
backend.@non-deterministic : cudnn_benchmark = true
backend.$ = backend.@non-deterministic             # ベースが cudnn_benchmark を供給する → true
                                                   # torch_num_threads はベースに無い → 1 のまま
```

#### 3.4.2 Profiles `@name`

Define a profile with `Owner.@name : key = v`. Separate the boundary with `:` and do not continue it with `.` (the canonical rule is Configuration File Profile Boundaries in the Configuration Files rules of [Implementation Review Viewpoints](../quality/impl.md#%E8%A8%AD%E5%AE%9A%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB)). `:` means the same as `.` and is used only at a profile boundary.

- A definition alone does not contribute values. Only the portion selected by a chain or partial selection enters the final values.
- Short `@name` resolves in the namespace where it is written (the definition site). `Env.$ = @a` refers to `Env.@a`, and `Env.@a : $ = @b` refers to `Env.@b`. Even when used elsewhere as `Other.$ = Env.@a`, the `@b` inside `@a` still refers to `Env.@b`.
- In a Run profile, `@a` in `run.@x : Env.$ = @a` refers to `Env.@a` (the expansion destination's namespace).
- Profiles can have their own `.$` (`X.@fast : $ = @baseline`). Normally use only one `@` on the left-hand side.
- Names such as `@vars` serve as value slots, referenced with `${@vars.key}`.

```properties
DefaultDQNAgent.@qr  : quantile_mode = qr
DefaultDQNAgent.@qr  : net.$ = net.@qr
DefaultDQNAgent.@iqn : quantile_mode = iqn
DefaultDQNAgent.@iqn : net.$ = net.@iqn
```

#### 3.4.3 Selection Chains `.$` and `>`

Write `Owner.$ = A > B > C`. A term can be a profile (`@name`, `Owner.@name`), catalog item (`net.block.[X]`), or ordinary prefix (`A2`, `app.online`).

- Each term contributes its own final values, overlaid from left to right. Keys present on the right override earlier values; keys absent on the right remain from the left (differential composition).
- A term's internal `.$` builds that term's base and is not rerun at the copy destination.
- Reassigning the same `Owner.$` replaces the whole chain. Writing `Env.$ = A3` after `Env.$ = A2` selects only A3. To combine them, write a single chain.
- Ordinary prefixes without `.$` are allowed, even when nothing is defined under `A3`. Selecting an undefined `@` profile or catalog item is an error.
- Selections can nest up to depth 10.

```properties
DefaultDQNAgent.$ = @baseline > @iqn > @heavy > A1 > @bf16 > A2
```

The differences from `@iqn`, `@heavy`, A1 (permanent Env-specific adjustments), `@bf16`, and A2 (experimental values) are overlaid on `@baseline` in that order. Keys absent from A2 remain from the left.

#### 3.4.4 Partial Selection

`Owner.sub.$ = …` specifies a base for only part of the subtree. A nested partial `.$` overrides the whole `.$`, regardless of line order. A partial `.$` inside a profile reaches the outer configuration as part of that profile's final values; a partial `.$` written at the same location at the root takes precedence over it.

```properties
run.eval.[test1].env.$ = LunarLanderEnv.@test1
DefaultDQNAgent.@qr : net.$ = net.@qr
```

#### 3.4.5 Catalogs `[key]`

`[key]` is the identity of a catalog item. Current examples include NN blocks (`net.block.[Linear_120]`), metrics tags (`metrics.scalar.@baseline.[21_eval/01_target_reward]`), and eval tags (`run.eval.[test1]`). Define items with `[key].leaf = v` and their bases with `[key].$ = …`. Inheritance between items also uses chains. Referencing an undefined item is an error.

```properties
net.block.[Linear_120].type ?= Linear
net.block.[Linear_120].linear.out_features ?= 120
net.block.[MLP_FC1].$ = net.block.[Linear_120] > net.block.FC1
```

#### 3.4.6 Override Layers

Override layers hold experimental values and Env-specific differences in Env-specific files. A1/A2/A3 target Agent, E1 targets Env, M1/M2 target Metrics, and P1 targets app. Larger numbers indicate more temporary settings by convention; to the resolver these are ordinary prefixes, without special handling based on names. Putting them at the end of a chain makes them the last differences applied.

```properties
A2.learner.iqn.current_taus.num_taus = 32
DefaultDQNAgent.$ = @baseline > @iqn > @heavy > A1 > @bf16 > A2
```

Pitfall: an override layer's values still yield to explicit assignments assigned with `=` at the root of that configuration. If the root specifies `DefaultDQNAgent.learner.iqn.current_taus.num_taus = 8`, it overrides A2's value of 32.

#### 3.4.7 Run Profiles `run.@name` and `run.$`

Use `run.@name : Owner.key = v` for configuration keys, `run.@name : Owner.$ = …` for chain replacements, and `run.$ = run.@a > run.@b` to select them.

- `run.$` expands before ordinary selections. Terms apply from left to right with later values winning; if multiple terms assign the same key, the rightmost value wins.
- Run profile configuration keys occupy a separate precedence level above ordinary `=` assignments and below only the CLI. Assigning `Owner.$` in a Run profile replaces the chain.
- `?=` is prohibited in Run profiles. Nesting that supplies another `run.$` is also prohibited.
- In files, use comments such as `#run.$ = run.@repro` to switch selections; in bat files or the CLI, use `run.$=run.@a>run.@b`. Keep seed outside Run profiles and specify it separately with `run.seed`, allowing multiple seeds with the same profile to be compared.

```properties
run.@repro : backend.$ = backend.@deterministic
run.@repro : DefaultDQNAgent.$ = @baseline > @iqn > @heavy > A1 > @bf16 > A2
run.@repro : LunarLanderEnv.$ = LunarLanderEnv.@trunk > E1
#run.$ = run.@repro
```

#### 3.4.8 Command-Line `key=value`

The syntax matches files. Write assignments without spaces, as in `E1.game=breakout`, or quote them. Their effect depends on the type of key specified.

| Assignment | Target and effect |
|---|---|
| `AtariEnv.game=breakout` | The effective configuration key itself. Always overrides file, inherited, and Run profile values |
| `E1.game=breakout` | A configuration key in override layer E1. The value breakout reaches the destination through `AtariEnv.$ = … > E1`, but an explicit root assignment `AtariEnv.game = pong` still wins |
| `AtariEnv.$=AtariEnv.@classic>E1` | Changes only the selection key and replaces the entire chain. Replacing the chain does not remove explicit assignments or default keys |
| `run.$=run.@a>run.@b` | Replaces the Run selection itself |

`?=` is prohibited on the CLI.

#### 3.4.9 `$include`, `${full.key}`, and Comments

- `$include <name>` searches the including file's directory first, then the config search dirs. The `"path"` form is also supported. Maximum depth is 10. Startup stops if the file is missing or cannot be opened, the filename is empty, or a bracket is not closed. Correct the path in the error and rerun.
- See [4.1 Standard Startup](#41-standard-startup) for startup overlay order: shared main config, derived `app.runs_dir`, workspace `config/_main.txt`, then command line.
- `${full.key}` refers to a resolved final value at one level only. A missing target or a target containing another `${}` is an error.
- Text after `#` or `//` is a comment. Lines without `=` are skipped. Spaces in keys are removed, and only one `:` is allowed. `{t}` expands to the startup time.

### 3.5 Precedence Summary

```text
X.key ?= v              既定キー。X.$ に負ける
 < X.$ = A > B          全体のベース(チェーン。項同士は右勝ち)
 < X.sub.$ = C          部分のベース(全体より強い)
 < X.key = v            個別指定
 < run.@p : X.key = v   Run プロファイルの設定キー
 < CLI X.key=v          そのキーだけ最優先
```

- This precedence applies recursively per configuration (owner). Each chain term resolves its final values under its own precedence before merging; thus even a configuration key assigned with `=` inside A3 is a base value from the outer configuration X's perspective.
- Reassigning the same key uses the later value; mixed `=` and `?=` use `=`; reassigning `X.$` replaces the chain (item 3 in Section 3.1).
- The highest precedence of Run profiles and CLI assignments applies only to the specified key (see the table in Section 3.4.8).

### 3.6 What to Write in Each File

| File | Role | Operator |
|---|---|---|
| `_main.txt` | List of `$include` directives for shared files | - |
| `common.txt` | Shared defaults for trainer, agent, env, gui, backend, and app | `?=`. Switching profiles such as `backend.@deterministic` use `=` |
| `agent.txt` | Each Agent's `@baseline`, switching profiles (`@qr`, `@iqn`, `@bf16`, etc.), and `<Agent>.$ = @baseline` | `?=` for `@baseline`; `=` for switching profiles and chains |
| `nn.txt`, `nn_cnx.txt` | Shared NN components (`net.block.[…]`, `net.body.@…`) | `?=` |
| `metrics_scalar.txt`, `metrics_image.txt` | Metrics catalogs such as `metrics.scalar.@baseline.[tag]` | `?=` |
| `<Env>.txt` | Env and algorithm configuration: chains, profiles, override layers, Run profiles, NN wiring, metrics differences | `=`. Only the Env default-settings block uses `?=`. Explain any configuration key requiring `?=` outside that block in a comment |
| Workspace `config/_main.txt` | `$include` directives for the `<Env>.txt` files to enable | - |
| bat, CLI | `run.$` selection and configuration key overrides | `=` |

The convention is **`?=` for base definitions in shared files; in Env-specific files, `?=` only for defaults and generally `=` everywhere else** (the canonical rule is Configuration File Assignment Operators in the Configuration Files rules of [Implementation Review Viewpoints](../quality/impl.md#%E8%A8%AD%E5%AE%9A%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB)). Do not use `?=` merely because a value might be overridden later. Group only the configuration keys that require `?=` to preserve existing effective values into defaults, with reasons. Block headings and comment styles are unrestricted (`DropMerge.txt` has a DropMergeEnv default-settings heading; `LunarLander.txt` has none). This is an editing and auditing convention; the resolver does not change behavior by file name or location. After adding or changing configuration, run the static check for `=` remaining in shared/default settings and `?=` mixed into Env-specific explicit assignments.

```bash
.\.venv\Scripts\python.exe src/core/base/testdata/rfd0072/check_default_leaves.py
```

`rg` (ripgrep) must be on PATH. Defaults intentionally written with `=`, such as seeds in `DropMerge_optuna.txt`, must have their classification reasons registered in the checker.

### 3.7 Examples

**Backend default keys and switching**

```properties
# common.txt
backend.cudnn_benchmark ?= false
backend.cudnn_deterministic ?= false
backend.deterministic_algorithms ?= true
backend.deterministic_warn_only ?= false
backend.@non-deterministic : cudnn_benchmark = true
backend.@non-deterministic : cudnn_deterministic = false
backend.@non-deterministic : deterministic_algorithms = false

# LunarLander.txt
backend.$ = backend.@non-deterministic
run.@repro : backend.$ = backend.@deterministic
```

In a normal Run, `cudnn_benchmark`, `cudnn_deterministic`, and `deterministic_algorithms` take the values from `@non-deterministic`; other default keys such as `deterministic_warn_only` remain unchanged. Starting with `run.$=run.@repro` replaces the chain with `@deterministic`, without affecting the default keys.

**Previous actions in LunarLander**

With the default `LunarLander.txt`, the Q Network receives four observations and their four corresponding previous actions. For another configuration, add a module of type `PrevAction` to the Agent's `perception.structure` and set `bind` on the Network branch to `prev_action`. To match the number of stacked frames, set the module's `count` to that number. For the values in the bundle, see [Forwarder and Perception](135_forwarder_and_perception.en.md#71-configuration-keys).

**DropMergeEnv defaults and selection chain**

```properties
# DropMerge.txt
DropMergeEnv.$ = DropMergeEnv.@baseline > DropMergeEnv.@G5846 > DropMergeEnv.@heavy > E1

# --- DropMergeEnv デフォルト設定
DropMergeEnv.grid_cols ?= 40              # グリッド列数（横方向）
DropMergeEnv.grid_rows ?= 64              # グリッド行数（縦方向）
DropMergeEnv.action_mode ?= move_fast     # move move_fast direct direct_noop
```

`grid_cols` takes the value from the rightmost term supplying it among `@baseline`, `@G5846`, `@heavy`, and E1 (currently, `@G5846` supplies 58). Keys supplied by none of the terms retain their default-key values.

**`?=` outside the default-settings block**

```properties
# Atari.txt
DefaultDQNAgent.net.branch.[value_stream].structure ?= AtariHeadFC512 > SiLU # NatureDQNのReLU選択とIQNの出力先を維持するために?=
DefaultDQNAgent.net.branch.[adv_stream].structure ?= AtariHeadFC512 > SiLU   # NatureDQNのReLU選択とIQNの出力先を維持するために?=
DefaultDQNAgent.net.body.output.[features] ?= main_feature # NatureDQNのReLU選択とIQNの出力先を維持するために?=
```

These configuration keys use `?=` with explanatory comments to retain defaults even in configurations selecting `@nature` (ReLU) in the chain or changing the `[features]` output destination through IQN wiring. Only configuration keys with such reasons use `?=` in Env-specific files.

**Changing a value for this Run only**

```powershell
apps\runner\bin\Release\AnetRLRunner.exe --workspace atari-03 E1.game=breakout
apps\runner\bin\Release\AnetRLRunner.exe --workspace atari-03 AtariEnv.game=breakout
```

`E1.game=breakout` changes a configuration key in override layer E1 and reaches the destination through `AtariEnv.$ = … > E1`. This normally suffices. `AtariEnv.game=breakout` targets the effective configuration key itself and wins even if the file explicitly specifies `AtariEnv.game = pong`. Group repeatedly used combinations into a Run profile and select it with `run.$=run.@breakout`.

```properties
run.@breakout : E1.game = breakout
run.@breakout : app.run_name = run_{t}_breakout
```

For PER in DQN agents, use matching versions of Runner and its configuration files. Update CLI and personal settings to `learner.per.*`. For example, enable PER with `DefaultDQNAgent.learner.per.enabled=true` and set `DefaultDQNAgent.learner.per.is_weight_norm_mode=mean` for a mean of one. Keep the default `max` to divide by the maximum as before. To fix β at 0.4, specify `DefaultDQNAgent.learner.per.beta.type=constant` and `DefaultDQNAgent.learner.per.beta=0.4`.

### 3.8 Verification and Common Errors

- `config/config_data.txt` contains the resolved effective configuration. It also includes definitions of override layers (`A1`–`A3`, `E1`, `M1`/`M2`, `P1`) and ordinary selection-source prefixes such as `app.online`, but excludes `@` profiles and `.$`. This file does not reveal which profiles were selected.
- `json/config_resolution.json` contains selection records (`selections`, with `run.$` first and `key` identifying the declaration site), value references (`references`), and configuration keys changed by Run profiles (`overrides`). See Sections 6.6 and 6.7 of the [Analysis User Guide](030_user_guide_analysis.en.md) for interpretation.
- Check for omitted operators with the static check in Section 3.6.

| Message prefix | Cause | Action |
|---|---|---|
| `Properties: invalid assignment operator` | `?` and `=` are separated as in `key ? = v`, or `?` remains in the key | Write `?=` together |
| `Properties: default assignment is only allowed for ordinary leaves` | `?=` was used on `.$` or in a Run profile | Use `=` |
| `ConfigManager: default assignment is not allowed on command line` | `?=` was used on the CLI | Use `=` |
| `ConfigResolver: material selection target not found` | An undefined `@` profile was selected (`material` means profile) | Check the definition namespace and spelling |
| `ConfigResolver: catalog selection target not found` | An undefined `[key]` was selected | Same as above |
| `ConfigResolver: selection self-supply detected`, `selection cycle detected` | A selection refers to itself or its descendants, or selections form a cycle | Review chain references |
| `ConfigResolver: selection depth limit exceeded` | Selection nesting exceeds 10 levels | Reduce intermediate profiles |
| `ConfigResolver: value reference target not found`, `chained value reference is not supported` | The `${}` target is missing or contains another `${}` | Refer to a key containing a final value |
| `ConfigResolver: named trunk must not select another trunk` | `run.$` was written inside a Run profile | Write `run.$` only once at the startup side |
| `Workspace config changed app.runs_dir` | Workspace configuration or CLI changed `app.runs_dir` | Do not change it in workspace mode |
| ERROR `Properties: Failed to open include file` | An `$include` target is missing or cannot be opened | Check the path and config search dirs |
| `Unread config keys in` | A catalog item being constructed contains a key its reader does not accept | Check the item name, key, value, and list of accepted keys in the error, then correct the configuration. Startup stops |
| `Unread config keys: N. These keys were not read by any component.` | The effective configuration contains keys read by no component | Check the following `key = value` lines and correct the spelling or destination. Startup continues |

The list of unread config keys appears once at WARN after image registration and panel initialization, before the first step. If there are no such keys, no list appears. The list excludes inventory such as unused shared catalogs and ordinary prefixes declared as selection sources. An intentionally suspended feature reports its configuration prefix and reason at INFO. Check that normal Runs produce no WARN messages. Review any keys listed after you change the configuration.

### Training and displaying the state value

To train DefaultDQNAgent to estimate the state value V from the environment's extrinsic rewards, use a constant discount factor and either FP32 or BF16. Apply the settings below. If you already have a scalar selection chain, append `> metrics.scalar.@state_value` to it.

```ini
DefaultDQNAgent.state_value.enabled = true
metrics.scalar.$ = metrics.scalar.@baseline > M1 > metrics.scalar.@state_value
app.eval_trace_panel.columns.[411] = $agent_step state_value label:V
```

To freeze the trained Q weights, set `DefaultDQNAgent.learner.learning_rate = 0` in addition to the usual `DefaultDQNAgent.auto_load_file` setting. See [Choosing the target range and reward scale](200_dqn_agents.en.md#state-value-v-from-extrinsic-rewards).

> [!NOTE]
> The target network continues to synchronize and observation statistics continue to update, so Q outputs can still change.

For example, if you have an older set of weights without V saved as `agent.bin` in your working directory, use the following settings.

```ini
DefaultDQNAgent.auto_load_file = agent.bin
DefaultDQNAgent.state_value.enabled = true
DefaultDQNAgent.learner.learning_rate = 0
DefaultDQNAgent.learner.state_value.learning_rate = 1e-4
```

When rerunning an older effective configuration, change the Trace column for the state value derived from Q to `q_state_value`. For individual Heads, use `extrinsic_q_state_value` and `intrinsic_q_state_value`.

> [!NOTE]
> The old single key now displays V and is blank when V is disabled. The old Head-specific keys cause an error the first time Trace reads them after opening.

## 4. Starting a Run

### 4.1 Standard Startup

Run the following from `apps/runner`.

```powershell
10_run.bat
```

On first launch with an empty history, the selection dialog opens with `_default` prefilled as a new name, even when bundled per-ENV workspaces exist. Choose from history, all directories directly under `workspaces/`, an arbitrary path, or a new name. Existing directories without `config/_main.txt`, such as folders containing only relocated past Runs, are also listed; selecting one fills in only the missing configuration. New names are validated as entered, and OK remains disabled while a reason for invalidity appears below the input. Use `--workspace dm_long` to specify a relative workspace directly, or `--select-workspace` to show the dialog regardless of the skip preference. Relative paths are based on `data/workspaces/`; absolute paths are also supported. Leading and trailing whitespace is trimmed, and `#`, `//`, trailing `;`, and UNC paths are rejected.

Alternatively, specify the executable and main config from the repository root.

```powershell
apps\runner\bin\Release\AnetRLRunner.exe `
  --config apps\runner\config\_main.txt `
  app.run_name=run_{t}_trial `
  run.seed=12345
```

`--config` is a fully self-contained mode that never consults workspaces, history, or `last_workspace.txt`. Combining it with `--workspace` or `--select-workspace` is a startup error.

When the window appears, check the startup logs in Logs. You can move and resize the window during initialization. The status bar shows `Initializing run...` until initialization finishes, then changes to `Training started` (`Run initialized` with `app.train_auto_start=false`). If initialization fails, it shows `Run initialization failed`.

> [!NOTE]
> Normal startup initializes in this order:
>
> 1. Resolve the workspace, then shared main config, derived `app.runs_dir`, workspace config, and command-line overrides in that order.
> 2. Prepare the Run directory, `metrics.jsonl`, and standard output logs.
> 3. Initialize the libtorch backend and registered Envs.
> 4. Show the window and Logs, then construct Env, Agent, Train Runner, and configured Evals through `RunManager` in the background.
> 5. If construction succeeds and no shutdown has been requested, register images and connect the Train, Eval, and Evaluation Actions panels on the main thread.
> 6. Report unread config keys once if any remain, then start `RunnerThread`. With `app.train_auto_start=false`, it waits paused.
>
> See “Runner Startup” in [Applications and Tools](160_applications_and_tools.en.md#51-runner-startup) for details.

If startup fails, inspect the error log. Online configurations display an error dialog in addition to logging. Batchrun configurations do not display modal dialogs: errors go to the parent process's stderr before the Run directory exists, the Run's `stderr.log` after `StandardStreamLogger` starts, and `<run_name>.log` after the regular logger is constructed. A process that handles a fatal error exits with a nonzero status.

### 4.2 Automatic Exit and Pause

`app.train_exit_step` and `app.exp_exit_step` terminate the Run when their limits are reached. `app.train_pause_step` and `app.exp_pause_step` pause automatically once.
For batch experiments, `app.$=app.batchrun` selects a batchrun configuration combining low-FPS display, `exp_exit_step`, and `app.show_error_dialog=false`. For human-operated online runs, `app.$=app.online` selects `app.show_error_dialog=true`. These are separate concepts from Train/Eval `RunMode`.

`apps/11_batch_run.bat` and `apps/12_batch_run.bat` record each Run's exit code. A failed Run displays `[ERROR] RUN FAILED exit_code=<code> args=<args>`, then execution continues with subsequent Runs. After all Runs and the final `pause`, the script returns 1 if any failed, or 0 if all succeeded.

## 5. Application Screen

### 5.1 Basic Layout

The Runner screen consists of wxAUI panes.

Four task-specific toolbars span the full window width at the top, including above the right-hand column. Drag their grippers to dock, float, or redock them. `View > Reset Layout` restores the default single row at the top. Floating toolbar windows display their names (`Run Control`, `Steps`, `Run Operations`, `Panels`) as window titles.

- `Run Control`: provides Train pause/resume and, after a separator, Eval pause/resume and single-step execution. A running tool appears pressed, and its icon changes to a pause symbol representing the next action; while stopped, it returns to a play symbol. Resuming or stepping a hidden Eval also shows `Evaluation View`. Right-click resume behaves the same way; only the keyboard paths (`Space` / `Ctrl`) operate independently of visibility.
- `Steps`: displays Train `exp_step` and the total number of episodes.
- `Run Operations`: provides checkpoint saving to an arbitrary path and opening the Run folder.
- `Panels`: toggles `Logs`, `Train View`, `Eval View`, `Actions`, and `Trace`, synchronized with the corresponding `View` menu entries and pane state.

Each pane caption has a pin button; press it to open the pane as a floating window. The last main View has neither a pin nor a close button.
The central View's caption includes `[Centre]`.

- `Train View`: use Panels > `Train View` or `View > Train View` to display Train Runner's Env-specific View. Use the same control or the pane's close button to hide it. Training continues while hidden.
- `Evaluation View`: by default, only this View appears in the center. Advances an Eval Env separate from Train, manually or by timer. When both main Views are shown, one central and the other alone in a left or right column, they equally divide the width remaining after other vertical columns are excluded. When stacked vertically with the partner alone in a band as wide as the central View, their heights are divided equally. A band shared with Logs or auxiliary panes is not split. A band dropped at the window edge and extending beneath side columns is not split. Equal splitting also applies just after docking. The central View stays in place when its caption is dragged. Press its caption's pin button to float it. A side View can be floated by dragging or by pressing its pin button. Floating Train expands Eval into the center. Drop the floating Train at the left edge to keep it in that side column while Eval remains central. The last main View has neither a pin nor a close button, cannot be moved, and keeps its visibility toggle checked and disabled.
- `Evaluation Actions`: displays Eval Actor output and allows manual Action selection. The table columns are Action, Mean, Max, Min, and Std. The pane cannot be narrower than its default width, which fits the table and heatmap. A floating window can shrink to the width needed to show the table and the height of one row. Reset the heatmap range with `Reset Range` at the left of the control row. When sharing a column with Trace or another pane, or occupying a top or bottom band alone, it opens at the header plus up to ten rows. Drag the divider to shrink it to the header plus four rows, or fewer if there are fewer actions. Scroll vertically to see additional rows. The adjusted height survives changes in legal actions and closing and reopening the pane. Use `Reset Layout` to restore the default. The pane fills a column when alone. `Legal Only` is on by default. When the observation contains `action_mask`, the table and heatmap show legal actions plus the highlighted action (the action chosen by the Agent in Live or the executed action in Trace). Turn it off to see all actions. Illegal rows in the table are shaded gray unless highlighted. Without a mask, the checkbox is disabled and all actions appear.
- `Logs`: displays runtime logs. Switch between Error, Warn, Info, and Verbose. Set the startup level with `app.log_panel.level` and the control bar's Auto-scroll, Wrap, and Indent defaults with `app.log_panel.auto_scroll`, `app.log_panel.wrap`, and `app.log_panel.indent` (all default to `true`).
- `HeatMap` / `Conv2d`: auxiliary panes opened from the `View` menu.

![DropMerge Train View and Evaluation View](assets/020_runner_dropmerge_train_eval.png)

![LunarLander runtime screen and visualization panes](assets/020_runner_lunarlander_visualization.png)

Closing panes or displaying a View before initialization may leave few items to render, as below. Train View and Evaluation View cannot both be hidden. Use `View > Reset Layout` to restore the startup layout.

![Runner screen with no rendering targets](assets/020_runner_empty_view.png)

## 6. Operations

### 6.1 Pausing and Resuming Training

Select `Train` on the Run Control toolbar to pause/resume Train. Left-clicking the Train/Eval View or pressing `Shift` performs the same operation. These also start training when launched with `app.train_auto_start=false`. Pausing explicitly flushes metrics, stdout/stderr, and text logs. The tool is disabled once Train has stopped and cannot resume.

### 6.2 Evaluation and Screen Operations

| Operation | Behavior |
|---|---|
| `Eval` on the Run Control toolbar | Pauses/resumes EvalPanel. Shows the pane on resume if hidden |
| `Step` on the Run Control toolbar | Automatically executes one Eval step. Shows the pane if hidden |
| Right-click | Pauses/resumes EvalPanel. Shows the pane on resume if hidden |
| `Space` | Pauses/resumes EvalPanel without changing pane visibility |
| `Ctrl` | Automatically executes one Eval step |
| Arrow keys | In Live, advance Eval one step with forced Actions `0` through `3` for LunarLander. In Trace, ↑↓ forwarded from Views and similar panes move between table rows; ←→ do nothing |
| Numpad `0` through `9` | Select the corresponding Action and advance Eval one step |
| `View > Train View` | Toggles the Train pane; the last main pane cannot be hidden |
| `View > Evaluation View` | Toggles the Eval pane; the last main pane cannot be hidden |
| `View > Evaluation Actions` | Toggles the Evaluation Actions pane |
| `View > Log Level` | Changes the log level displayed in the GUI |
| `View > Reset Layout` | Restores the configured startup pane layout without changing frame size |
| `Save Checkpoint` on the Run Operations toolbar | Pauses Train first if running, then saves the Agent to an arbitrary path, defaulting to the Run directory and `agent_<exp_step>.anet` |
| `Open Run Folder` on the Run Operations toolbar | Opens the current Run directory in Explorer |

The number of Actions varies by Env. Check the valid range in the Evaluation Actions pane or the Env's ActionSpec. An out-of-range discrete Action displays the requested value and valid range in the status bar without advancing Eval or changing the selected Trace history. If a mask is present, clear `Legal Only` to see the full action range. With it checked, only legal actions and the highlighted action appear.

Executing a forced action with an arrow key, a numpad key, or a click on an Evaluation Actions row displays its number and name in status field 0, for example `Forced action: 2:UP`. `Ctrl` and the toolbar's Step do not display this notification.

If you see a message such as `Action 2 is not legal now.`, choose another action that is legal in the current state. You can continue evaluation from the same step.

EvalPanel's shared default is `app.eval_panel.eval_config_tag = eval_panel`, referencing a dedicated Actor through `run.eval.[eval_panel].actor = eval_panel`. DQN Agents use Greedy on the target net (Rainbow uses ε=0); MuZero uses temperature 0 without search noise; ImageCls selects the highest-scoring Action. Periodic evaluation's ε and UQE settings remain available. Override `<Agent>.actor.[eval_panel].*` to change the display policy, or set `app.eval_panel.eval_config_tag` to display a different evaluation configuration.

`app.eval_panel.model_sync.mode` synchronizes periodically by `frame`, `time`, or `episode`. The referenced `<Agent>.actor.[key].clone_model` determines whether to clone the model. Even shared models update the source counts at synchronization, and synchronization also occurs on resume. The displayed Eval may not always match Train's latest parameters. Record the Actor name, clone setting, mode, and interval when comparing.

### 6.3 Display FPS and Progress

Select the startup main Views with `app.main_view`: `train` (Train only, default), `eval` (Eval only), or `both`. For example, a Run profile can use `run.@evalview : app.main_view = eval`. `View > Reset Layout` returns to this selection. Use `app.eval_panel.auto_start` to choose whether Eval advances automatically.

`View > Train View FPS` changes only Train View's rendering frequency. `0 (Off)` or hiding Train View stops its rendering timer while training continues. FPS changes made while hidden apply when the View is shown again. `View > Eval View FPS` changes EvalPanel's timer period, affecting Eval progress speed as well as rendering. Both menus offer sub-1 FPS values: `0.1` (once every 10 seconds) and `0.5` (once every 2 seconds). Both `Config (N)` entries restore their startup config values. These are runtime UI operations; selections are not written back to the Run's config dump.

Use `View > Eval Steps per Frame` to change the number of automatic evaluation steps per display update. Select `1`, `2`, `4`, `10`, `20`, `50`, or `100`, or choose `Custom...` to enter an integer from 1 to 2,147,483,647; the input starts with the current value. After confirmation, `Custom (N)...` shows the entered value. Cancel preserves both the value and selection. `Config (N)` restores the startup value. Changes apply from the next automatic evaluation update and are not saved to the config dump. Changing this value does not resume evaluation or leave Trace mode; manual Step still advances exactly one step. Evaluation Trace playback at 1x follows the product of the current FPS and current steps per frame.

Changing `View > Eval View FPS` or `View > Eval Steps per Frame` writes the new FPS and step count to an INFO log as `Evaluation speed changed fps=<F> step_per_frame=<S>`. If the status bar still shows the resume message `Evaluation resumed fps=<F> step_per_frame=<S>`, it is also updated to the new values. The status bar remains unchanged while another message is displayed or Eval is paused. Selecting a value in `View > Train View FPS` writes the selected FPS to an INFO log as `Train view FPS changed fps=<F>` (`0 (Off)` logs `fps=0`).

The Steps toolbar displays the Train step count as `exp` and the total number of episodes as `episode`, in separate read-only text fields. `episode` is the total number of episodes finished across all Train lanes and excludes evaluation episodes. Values can be selected and copied, and a standard separator divides the `exp` and `episode` fields. The right side of the status bar shows `eval <N> steps/s    exp <N> steps/s    train <N> steps/s` and elapsed time. The `eval` rate counts the combined `exp_step` transitions from all scheduled evaluations and live or manual EvalPanel steps. The `exp` rate includes all training and evaluation environment transitions. The `train` rate counts training steps. Trace history playback adds no transitions. Each rate averages the last three seconds. The display uses integers for `eval` and `exp` and two decimal places for `train`. A field shows `-` until its first step. When you pause training, `eval` and `exp` show the current rate followed by the rate at pause in parentheses. The `train` field shows the rate at pause in parentheses. For example, if only background evaluation continues at 3,200 transitions per second, once the training transitions leave the three-second window the bar can read `eval 3,200 (3,200) steps/s    exp 3,200 (16,000) steps/s    train (100.00) steps/s`. A measured current rate falls to zero after three seconds without progress. A field that was unmeasured at pause omits its parentheses. Resuming clears all parentheses. Before the first Train snapshot, both toolbar fields show `-` and elapsed time shows `--:--:--`. Elapsed time continues as wall-clock time during pauses.

> [!NOTE]
> `episode` increases each time the Env reports the end of an episode. With `AtariEnv.episodic_life=true`, it increases by one on every life loss even while the game continues, so it does not match the number of games.

### 6.4 Stopping, Saving, and Checkpoint Restoration

Close the window or select `File > Exit` to stop the Run. Shutdown stops and joins Train, saves `agent_close.anet`, drains background Observers, flushes Run output, and destroys the GUI in that order. With `app.save_agent_on_close=false`, only the save is skipped; the rest of the sequence remains unchanged. Forcing the process to terminate during saving or draining may leave the checkpoint, metrics, or video tails incomplete, so wait for the window to close.

To close during initialization, select Close once, confirm the shutdown request in the log, and wait for the window to close. There is no need to select it again. Also wait for termination when requesting logoff or shutdown during initialization. If Windows lists the application as preventing shutdown, forcing termination may lose the end of the Run log.

> [!NOTE]
> A Close during initialization is handled after `RunManager` construction finishes, skipping display Eval preparation and training startup. If saving is enabled, the Agent is saved before training; saving is skipped for Runs whose `RunManager` could not initialize. A logoff or shutdown query waits synchronously for construction to finish, so rendering stops during that wait. See [Applications and Tools](160_applications_and_tools.en.md#71-runner) for startup and shutdown behavior.

`run.eval_schedule.[tag].wait_on_exit` specifies whether to wait at shutdown for in-progress background evaluation to run to completion. The default is `true`, and all slots share a single deadline of `app.drain_timeout_sec`. With `false`, when Cancel is chosen at a manual shutdown, or when the deadline is exceeded, the session is cooperatively cancelled at the next Env Step boundary. A cancelled session emits no session scalars; it retains the traces of completed episodes and the `eval.[<tag>].session_cancelled` JSON.

If a background evaluation still requires a wait after Train stops and joins, a manual Close or `File > Exit` offers three choices. Select `Wait and close`, `Cancel and close`, or `Keep running`. `Keep running` restarts the same Train thread and restores its previous state (running or paused). When `app.train_exit_step` or `app.exp_exit_step` ends the Run, the configuration and deadline apply without a prompt.

`Save Checkpoint` first pauses Train if it is running. This prevents steps from advancing during the dialog and causing the default filename to diverge from the saved contents. Train does not resume automatically after either saving or canceling; use `Train` on the Run Control toolbar or `Shift`. Saving itself is safe even while Train runs. `DefaultDQNAgent` protects the entire serialization with the Agent's shared lock, excluding Learner updates. Failures caused by permissions, disk space, file locks, or similar issues log the target path and reason and display a dialog in online configurations. This is non-fatal and does not affect the Run or process exit status. The failed file may be incomplete and is not deleted automatically; inspect its contents before handling it. Saving can be retried with a valid path.

If saving `agent_close.anet` on close fails, the same notification policy applies, and log shutdown and GUI cleanup continue until the window closes. In that case, `agent_close.anet` may not be a valid checkpoint. If the Agent does not implement Save, a zero-byte file remains and a WARN includes the target path. Even successfully saved checkpoints should be loaded into a new Run only after checking that Agent, Network, and archive contracts match.

To load a checkpoint into a new Run, specify the Agent-specific `auto_load_file` in a compatible configuration for a new Run. Current examples are `A3.auto_load_file`, an override for `DefaultDQNAgent.auto_load_file`, and `ImageClsAgent.auto_load_file`. Checkpoints with different Network structures or archive contracts cannot be loaded. Saved contents vary by Agent; current DQN Agents do not restore ReplayBuffer contents or sampling state. Loading creates a new Run directory and step series; it does not append to the old Run's `metrics.jsonl`. For DefaultDQN, optimizer settings such as the learning rate come from the new Run configuration, and values that differ from the checkpoint produce INFO logs. See [DQN Agents](200_dqn_agents.en.md) for what DQN saves.

Use `run.eval_schedule.[tag].offset` (default 0) to shift evaluation firings in learn steps. Set `warmup_count` (default 1) to the number of initial firings that should not run evaluations. Both must be non-negative integers. For evaluation-only Runs that require evaluation immediately after learning, set `warmup_count = 0` for each scheduled tag. Also set `offset = 0` when an inherited offset is unwanted.

> [!NOTE]
> `warmup_count` is separate from Learner `update_warmup_steps` (the period for collecting experience before learning starts); it counts firings from the beginning of the evaluation sequence. With offset 500, interval 1000, warmup_count 1, and increments of 1, the first evaluation is at learn step 1500. Both values are validated even for dormant schedules with `interval = 0`.

> [!NOTE]
> DefaultDQN also restores the statistics of its dynamic extrinsic and intrinsic reward scalers. Changing only the lane count with return_std retains statistics, resets per-lane discounted sums to zero, and logs one WARN message. Checkpoints with different decomposition modes, `learner.intrinsic.feature_gradient`, or scaler kinds cannot be loaded. Dynamic-scaler checkpoints made by the previous executable lack statistics and produce an ERROR on load. Old combined-mode checkpoints with constant scalers remain usable.

### 6.5 Inspecting Transitions with Evaluation Trace

Show Evaluation Trace from the View menu to stream Eval actions and results into a table, newest first. Selecting a row pauses Eval and displays that row's screen, Q values, and activations for Conv2d panes that were open at the time. Steps recorded before a pane was opened show `no data for this step`.

The top icons, from left to right, are play/pause (right triangle or two bars), stop (square), step back (left triangle with a bar on its right), step forward (bar followed by a right triangle), slow down (double left triangle) and speed up (double right triangle). The first button pauses during playback and plays otherwise. English tooltips identify each control. The speed indicator shows `x0.125`, `x0.25`, `x0.5`, `x1`, `x2`, `x4` or `x8`. Playback from Live moves up from the bottom row and stops at the top. In Trace it continues from the selected row. Playing while stopped at the top restarts at the bottom. Stop or Esc in the table returns to Live. Eval Resume, Step (including Step via Ctrl) and accepted forced actions also return to Live. Returning to Live alone does not resume Eval. Stepping through Trace selects a record. Eval Step advances the actual game.

Stepping backward from Live selects the second row from the top; with only one row, it stays on that row. Stepping forward from Live selects the top row. In Trace, step forward moves one row up and step backward moves one row down; the slider also moves from the bottom of the table to the top. A red border around the entire control bar indicates Trace mode. It remains while paused and disappears on returning to Live.

Click a column header to sort that column in descending order; click it again for ascending order. Empty cells always appear at the bottom, and ties use descending step order. The current sort column shows a downward triangle for descending order or an upward triangle for ascending order. Its color follows the system selection highlight color. The default step column also shows a descending triangle. To restore newest-first order, sort step in descending order. Sorting in Trace preserves the selected row. Reopening restores the default order.

In Trace, use ↑ or ↓ in the table, Env View or EvalActionPanel to move one row in table order. Forwarded ← and → from a View have no effect. In the table they scroll horizontally. Arrow keys in the log area and sliders operate those controls. The same applies when a maximized pane hides Trace. Use the numeric keypad or click an Evaluation Actions row to force an action. A legal action returns to Live. An illegal action keeps the current Trace position.

Double-click a row to select it and dump its notification contents to the log. One INFO line beginning `Trace dump step=... lane=...:` contains column values and a notification summary; one VERBOSE entry contains all Tensor elements, including observations and Q values. Select verbose in `View > Log Level` to inspect the details in the log pane. The same row can be dumped repeatedly.

Columns expand to fit their headers and values. Once a column is resized manually, it is no longer adjusted automatically while the panel remains open. Close and reopen the panel to restore initial widths; this also clears the history. The panel's minimum width fits the entire control bar and the columns from the left edge through the first action column. Scroll horizontally to inspect the remaining columns. The leftmost column (step by default) stays visible while scrolling horizontally. Normal and selection colors follow the system theme; reward rows are marked light green and terminal rows light orange. Selecting a row does not change the column header colors.

Specify columns as follows. Numbers must be at least 1, gaps are allowed, and columns are laid out from left to right in ascending order. Assign numbers by the following table.

| Number | Category | Default columns |
|---|---|---|
| 100–199 | Free (columns to show left of step) | — |
| 200–299 | Action and outcome | 200 step, 210 ep_step, 220 action, 230 reward, 235 rnd_bonus (run.@rnd), 240 decision, 250 skip, 260 forced |
| 300–349 | Main Env-specific values | Atari has 300 `game_score` and 310 `lives`. Add `life_loss_count` and `since_reward_steps` as needed through `$env_step`. Append `run.@montezuma_columns` to the chain to display 330 `room` and 340 `x` |
| 350–399 | Episode end | 350 done, 360 trunc |
| 400–499 | Values | 400 Q_sa, 410 V_q, 420–429 skip Q values q1–q10 |
| 500–599 | Priority | 500 prio, 510 prio_pct |
| 600–699 | Intrinsic reward error | run.@rnd: 600 rnd_err, 610 rnd_norm |
| 700–999 | Free (use the 900s for experimental columns) | — |

For Runs with `run.@rnd`, inspect `rnd_bonus` (bonus in training-reward units) immediately after `reward`, and `rnd_err` (RND error) and `rnd_norm` (normalized error) to the right of `prio_pct`. Add this column to view error percentiles:

```text
app.eval_trace_panel.columns.[605] = $agent_step intrinsic.error display:pct label:rnd_err_pct
```

> [!NOTE]
> Evaluation-only Runs can show the bonus without starting learning. The bonus is 0 immediately after a new Run starts and during warm-up.
>
> The default next_state setting scores the resulting screen shown in the row. The state setting (Taiga style) scores the previous screen, where the action was chosen. An Actor with a copy uses the predictor, statistics, and β from its last synchronization. If no copy exists when you open Trace, the Actor synchronizes immediately. In variance_feedback mode, the calculation of rnd_norm uses variance as the divisor, so the units differ from those in whiten mode. Do not compare rnd_norm across these modes.

The tens digit orders columns within a category, and the ones digit stays 0 to leave room for later insertions. Only columns ordered by an index (skip Q values q1–qJ, with j−1 in the ones digit) use the ones digit. decision, skip, and q1–qJ appear only in Runs with skip enabled.

```text
app.eval_trace_panel.max_rows = 1000
app.eval_trace_panel.pct_window = 10000
app.eval_trace_panel.columns.[300] = $env_step game_score
app.eval_trace_panel.columns.[310] = $env_step lives
app.eval_trace_panel.columns.[900] = $agent_step approx_priority display:pct label:priority_pct
```

The default column order is `step → ep_step → action → reward → forced → done → trunc → Q_sa → V_q → prio → prio_pct`. `forced` is 1 for a human-specified action and 0 for an action chosen by the Actor. The truncation flag is headed `trunc` while its source key remains `truncated`. The default headers are `Q_sa` for the action value and `V_q` for the state value derived from Q. Their source keys are `q_sa` and `q_state_value`. `label:` specifies a header without spaces. Numeric columns support `value` or `pct`, and the discrete-action `action` column supports `value`, `name`, or `value_name`. Defaults are value for numbers and value_name for actions. For continuous actions, override columns by dimension, such as `action.[0]`, and use value.

To inspect Q values from the same online network used for training, use:

```text
DefaultDQNAgent.@baseline : actor.[eval_panel].network = online
```

To inspect each Head, add `$agent_step` keys `extrinsic_q_sa`, `intrinsic_q_sa`, `extrinsic_q_state_value`, and `intrinsic_q_state_value` as columns. For example, place them at 440, 450, 460, and 470 in the value category.

> [!NOTE]
> In decomposed mode, default `Q_sa` and `V_q` still show combined values. The four Head-specific keys are blank in combined mode. `rnd_bonus` includes done handling, intrinsic scaling, and beta weighting, computed without updating scaler statistics.

Playback cannot start when FPS is 0. If FPS is changed to 0 during playback, the first pause button still works. Restoring FPS continues from the same position if playback was active. No records are created while the panel is closed; reopening starts empty. Recording continues while another pane is maximized and hides this panel.

> [!NOTE]
> The screen shows the result of the action; Q values and activations are from the time that action was chosen. Percentiles use the midrank among recent finite values; all-equal values yield 50%. Approximate priority is filled once the n-step information is available. Windows containing truncation and unsupported Agents leave it blank. The default eval_panel Q values come from the target network. See [Applications and Tools](160_applications_and_tools.en.md#34-evaluation-trace) for timing and playback behavior.

## 7. Artifacts

With workspace `dm_long` and `app.run_name=run_{t}`, artifacts are saved under `data/workspaces/dm_long/runs/<run_name>/`. An absolute-path workspace likewise stores them under its own `runs/` directory.

When launched with a configuration file specified directly, a relative `app.runs_dir` is resolved against `data/`. The default output location is `data/runs/`.

| Artifact | Contents |
|---|---|
| `metrics.jsonl` | Primary metrics file, appending scalars, JSON metadata, and video metadata |
| `config/config_data.txt` | Resolved effective configuration, retaining requested device values such as `auto` and excluding `@` profiles and `.$` ([3.8](#38-verification-and-common-errors)) |
| `config/*.txt`, `json/*.json` | Per-component injected configuration and metadata dumps. Env uses `config/env.<Env name>.txt` |
| `json/run.json`, `json/env.json`, `json/agent.json` | Effective devices for evaluation, the Env, and the Agent, recorded in `effective_eval_device` or `effective_device` |
| `<run_name>.log` | Runner text log with timestamps and levels |
| `stdout.log` / `stderr.log` | Process standard output and standard error |
| `agent_close.anet` | Agent checkpoint saved on normal window close. Not created with `app.save_agent_on_close=false` |
| `videos/*.mkv` | Videos generated by image Observers |
| `images/<tag>/*.png` | Individual frames when `app.metrics_logger.use_png_dump=true` |
| `dot/**/*.dot` | GraphViz Observer output |

For comparison or reproduction, treat `config/config_data.txt` in the Run directory as authoritative, rather than the local configuration before edits. See the [Analysis User Guide](030_user_guide_analysis.en.md) for graph analysis.

## 8. Common Checks

- Train does not advance immediately after startup: check `app.train_auto_start` and resume with a left-click or `Shift`.
- Eval does not advance: show `Evaluation View` and check `app.eval_panel.auto_start` or `Space`.
- Toolbar checked state does not match the operation: wait up to 200 ms for synchronization with actual state. Use `View > Reset Layout` if the layout is disrupted.
- Only Train View fails to update: check that `View > Train View FPS` is not `0 (Off)`.
- Save fails: check the target path and failure stage in the error log (also shown in a dialog in online configurations). Resolve permissions, disk space, or file locks, or choose another path and retry. The Run continues, but the failed output file may be incomplete.
- Save produces zero bytes: check the WARN with the target path in `<run_name>.log`. The Agent may not implement Save.
- Run folder does not open: check the target path and OS folder association in the error log (also shown in a dialog in online configurations). The Run continues after the failure.
- CUDA initialization fails: check the libtorch/CUDA/driver combination, `agent.device`, and `run.eval_device`.
- The Env differs from the intended one: check enabled Env includes in the selected workspace's `config/_main.txt` and the Run's `config/config_data.txt`.
- To choose a workspace again: launch with `--select-workspace`. Delete `GetAppDataDir()/history.txt` to reset history or `prefs.txt` to reset dialog preferences independently.
- View is empty: check the Env class ID, View factory, and initialization errors in the Log pane; also try `Reset Layout`.

## 9. Related Documents

- [CONTEXT.md](../../CONTEXT.md) (canonical configuration terminology)
- [Implementation Review Viewpoints](../quality/impl.md#%E8%A8%AD%E5%AE%9A%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB), Configuration Files rules (Configuration File Assignment Operators) (operator usage rules)
- [Analysis User Guide](030_user_guide_analysis.en.md)
- [Development Environment](040_development_environment.en.md)
- [Runtime Infrastructure and Configuration](100_runtime_and_configuration.en.md)
- [Agents and Learning](110_agents_and_learning.en.md)
- [Environments](120_environments.en.md)
- [Observability](140_observability.en.md)
- [ReplayBuffer](150_replay_buffer.en.md)
- [DQN Agents](200_dqn_agents.en.md)
- [Applications and Tools](160_applications_and_tools.en.md)
