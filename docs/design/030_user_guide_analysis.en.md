<!-- translated-from: 030_user_guide_analysis.jp.md blob:bf898ae512c492ebd4ea16b73272fe0503bd37d2 date:2026-12-16 progress:done -->
# Run Analysis User Guide

> Primary perspective: workflow (artifact inspection, visualization, comparison, and interpretation)

## 1. Introduction

### 1.1 Purpose

This guide explains how to visualize a Run's `metrics.jsonl` in Metrics Viewer, compare multiple Runs under the same conditions, and inspect Optuna multi-seed aggregates when needed.

### 1.2 Audience

- Users comparing learning curves, evaluation results, losses, and performance metrics
- Users assessing Runs over matching step ranges without overstating differences
- Users distinguishing DropMerge Optuna seed runs from summary studies

### 1.3 Scope

This guide covers the current Java/Spring Metrics Viewer, its Plotly interface, Run artifacts, and browsing DropMerge Optuna results.
For implementing new metrics or modifying Optuna search spaces, see the design documents and the [DropMerge Optuna Guide](optuna.md).

## 2. Starting Metrics Viewer

This guide assumes that the Metrics Viewer jar has been built. See [Development Environment](040_development_environment.en.md) for Java, Maven, and jar build instructions.

To view ordinary Runs, launch the following from `apps`.

```powershell
22_metrics_viewer_java.bat
```

- URL: `http://localhost:8082`
- Workspace directory: `data/workspaces`

Use the `Workspace` selector at the top to switch between workspaces containing `runs/` or `config/`.
The browser saves the last selection and restores it on the next startup if that workspace still exists.
If the saved workspace is missing, it falls back to the server's current workspace.

To read a custom collection of workspaces, pass `--metricsviewer.workspaces-dir=<path>` to the jar and optionally specify the startup workspace with `--metricsviewer.initial-workspace=<name>`. The Viewer recognizes only directories directly under the selected workspace's `runs/` containing `metrics.jsonl` or `metrics.jsonl.gz` as Runs. If both exist, it uses `metrics.jsonl`.

Viewer inspects unopened workspaces at startup and approximately every ten seconds, preparing missing or outdated caches in the background. Selected Runs receive priority while background work continues. Switching workspaces preserves committed gzip conversion progress.

English `Metrics cache detected / started / progress / completed` logs identify the `workspace`, `run`, and `generation`. Line and point counts use `scope=since_start`, meaning committed counts since this operation began. Progress is logged after a commit, at least thirty seconds apart. Gzip percentages are approximate; completion is never reported before EOF validation and the final commit. `elapsedMs` includes waiting, while `processingMs` measures actual work.

When gzip stream slots are full, `Metrics cache waiting` states the reason. Read or DB-write failures stop that Run and produce ERROR logs; other Runs and browsing continue. Process-held I/O and DB-write failures permit another attempt after source/cache attributes change, removal and reintroduction, or Viewer restart. Persisted invalid-input errors require a source change or cache rebuild. If an unexpected internal exception stops the writer, inspect the logs and restart Viewer.

**Do not move a Run folder during gzip conversion.** This also applies to background conversion in unopened workspaces. Stop Viewer before moving folders to release handles. Raw ingestion connections close after each block.

### 2.1 Compressing Metrics from Completed Runs

`apps/70_compress_workspace_metrics.bat` migrates `metrics.jsonl` to `metrics.jsonl.gz` for every Run directly under the selected workspace's `runs/`. With no arguments, it lists workspaces containing `runs/` in name order; enter a number to select one. Select `[0] EXIT` to close the launcher. A workspace name or absolute path can also be supplied as the first argument.

After preflight, enter one of the following at `Execute compression? [YES/NO/DRY-RUN]:`.

- `YES`: create and verify gzip, then delete the original `metrics.jsonl` after finalization.
- `NO`: cancel processing for that workspace without changing files.
- `DRY-RUN`: display targets, skip reasons, and required capacity without changing files.

Runs whose nonempty files lack a terminating newline, and Runs currently being written by Runner, are skipped unchanged.
After compression, Metrics Viewer, TensorBoard bridge, MLflow bridge, and Optuna aggregation still prefer raw files and transparently read gzip when raw is absent.
When launched without a workspace argument, the launcher pauses after displaying the result of `YES`, `NO`, or `DRY-RUN`, then returns to workspace selection after a keypress. `--no-pause` skips the pause. Multiple workspaces can be processed before selecting `[0] EXIT`. With a workspace argument, it processes once only.

## 3. Basic Interface Operations

![Metrics Viewer with multiple Runs selected](assets/030_metrics_viewer_run_comparison.png)

| UI | Behavior |
|---|---|
| `Workspace` | Switches to a workspace listed by the server and resets Run selection, colors, viewport, and legend state |
| `Runs` | Clicking a row toggles it immediately. Clicking the same row again within 350 ms selects only that Run. Empty selection is allowed |
| `Filter runs` / `Filter tags` | Type words contained in names into the input box directly above each list to narrow it. Rows that contain all of the space-separated words remain. Upper- and lowercase input give the same result. The text remains when you switch workspaces |
| `Select All` / `Select Latest` (Runs) | `Select All` adds the matching Runs to the selection. `Select Latest` selects the single latest matching Run. Clearing the text makes all Runs eligible |
| `Select All` / `Clear All` (Tags) | Adds the tags matching the text filter to the selection or removes them from it |
| `Recolor` | Redistributes maximally distinguishable colors among selected Runs. Colors follow a fixed sequence in selection order, so the same Run count produces the same color set |
| `Auto Recolor` | Automatically assigns each newly selected Run (including the Run selected on initial display) the color most distinguishable from the other selected Runs. Colors of Runs that were already selected are left unchanged. ON by default |
| `Tags` | Selects metric tags to display |
| `Tag Set ▾` | Open and click a name to replace the entire selection, including hidden tags, with that set's contents. If the set still has unsaved changes, they replace the selection instead of the saved contents. Clicking the selected set leaves the selection unchanged. Each row shows tags visible in the list / total saved tags |
| `Save` / `Revert` | `*` marks differences from the saved set. Unsaved changes survive switching to another set, and that set's name in the list also shows `*`. Save overwrites the set with the entire selection; Revert fetches and applies the latest server contents. Both are disabled without changes |
| `+ Save current selection as…` | Enter a name below the list and save. Check the total and hidden tag counts beside the input |
| `✎` / `×` | Rename inline or confirm deletion. `Deselect tag set` clears the selected set name while keeping tag selection |
| `Selected Only` (Runs / Tags) | Header toggle that keeps only selected Runs or tags in the list. Bulk operations such as `Select All` turn it off. When you reopen the Viewer, the Runs toggle starts off |
| Run row background and `%` | Per-Run progress importing the selected Metrics master into SQLite |
| Hover over or right-click a Run row (press and hold on a touchscreen) | Opens the Run information panel. It shows the Run name, import status, maximum step, total and quarantined tag counts, total data points, and any import or tag issues. Click the Run name once to select it for copying, or use `Copy Name` to copy it to the clipboard. Click outside the panel or press Esc to close it |
| `Graphs` / `Config` | Switches between graphs and the configuration table. Opening Config shows the selected Runs as columns. The graph controls at the upper right are used in Graphs |
| `Filter keys` / `Diff Only` | Finds rows by configuration key, or shows only the rows whose values or key presence differ between Runs. Both can be used at the same time. The search box and buttons stay visible when you scroll the table horizontally |
| Hover over, click, or right-click a graph's tag name (tap on a touchscreen) | Shows per-Run statistics and `All runs`. Read the whole-period statistics under `All`. While the horizontal axis shows only part of the whole period, read the statistics for the visible range under `Viewing (start-end)`. `Copy Name` copies the tag name |
| `Reload` | Rereads the Run list, tags, graph data, and the configuration table's settings. Double-clicking (double-tapping on a touchscreen) the side panel's blank space or a heading does the same |
| `Auto Reload` | Refreshes metadata every 30 seconds and updates only graphs currently displaying the latest data |
| `Height` | Use the upper-right slider to set the height of all graphs from 150 to 800 px in 50 px increments. The graphs redraw when you release the slider. Screens up to 900 px wide and screenshot mode use the saved height and hide the slider |
| `LOD: MinMax / Mean / Band` | Selects the aggregated display for all graphs. `MinMax` connects each interval's minimum, maximum, and last values in order of occurrence. `Mean` connects interval means. `Band` overlays the mean line on a band from minimum to maximum. Changing it requires no refetch |
| Graph `Log` | Toggles signed-log display supporting positive, negative, and zero values |
| Graph `p0–` / `–p100` | Narrows the Y-axis lower and upper limits to percentiles of the finite values currently displayed for each Run. Each press cycles the lower limit through `p0–` → `p1–` → `p5–` → `p0–` and the upper limit through `–p100` → `–p99` → `–p95` → `–p100`, and the two are chosen separately (for example, `p5–` with `–p100` trims only the bottom). `p0–` and `–p100` mean no limit |
| `Scroll Lock` | Suppresses graph interaction and uses drag/swipe for vertical scrolling |
| Screenshot button | Hides the side panel and tabs and shows the contents of the open tab. While active, drag/swipe over graphs scrolls vertically as with Scroll Lock. A spinner appears in the upper-left corner while data is loading |

The Plotly modebar provides zoom, pan, image saving, and `Reset axes`. The redundant `Autoscale` button is hidden. Double-clicking the graph preserves Plotly's axis reset while also triggering the Viewer's Reload.

Only the initial display automatically selects the latest Run. Thereafter, manual empty selections and selections emptied by disappearing Runs are preserved.
Reload preserves known OFF tags and automatically enables only newly discovered visible tags.
The browser saves the selected workspace, the open tab, the selected tags, LOD mode, Scroll Lock, `Auto Recolor`, the Tags `Selected Only` toggle, graph height, and each tag’s Log setting and percentile limits in `localStorage`. The Viewer reassigns Run colors on reload and when you switch workspaces. Log and the percentile lower and upper limits apply to same-named tags across workspaces.

The selected tag set name and per-set unsaved changes also persist in localStorage. Reloading retains unsaved tag selection. Unsaved changes stay in this browser only and do not appear in other browsers or devices. To return to the saved contents, call the set and press `Revert`. Saving a set under another name with `Save As` discards the original set's unsaved changes. Tag sets are shared across workspaces. Use ↑↓ and Enter in the menu, and Esc or an outside click to close it. Esc inside an input cancels only that edit.

> [!NOTE]
> The working file defaults to `metrics_viewer_tag_sets.json` directly under `metricsviewer.workspaces-dir`. Viewer creates missing parents and copies the bundled initial file only when the working file is absent. Override `--metricsviewer.tag-sets-file` to choose another location. External edits, including git changes, remain unseen until restart and are overwritten by UI saves. Restart Viewer after external editing before saving through the UI.

Percentiles are computed independently for each Run from LOD rendering values in the current X range, excluding Runs hidden in the legend. The Y axis spans from the smallest of the Runs' lower-limit percentiles to the largest of their upper-limit percentiles. p0 and p100 are the minimum and maximum, respectively. Only the Y-axis display range is narrowed and the lines are unchanged, so points outside the range extend beyond the Y axis and are clipped. There is no minimum point count; the tooltip shows in-range and input counts. When combined with Log, percentiles are computed from raw values before transformation to signed-log coordinates. Manual Y zoom is preserved; `Reset View` or Plotly's axis reset returns to the percentile range.

LOD `MinMax` connects each bucket's min, max, and last in their original step order. `Mean` displays bucket averages; `Band` overlays a mean line on a min/max band. When there are few enough points for L0, every mode displays the raw line.

Runs in the same graph use common Step intervals for the visible range. At the same range and screen width, selecting up to four Runs does not reduce resolution. Zooming or resizing updates all Runs to the same resolution; panning keeps the grid anchored. Missing observations are not filled in.

Compact overviews appear first for all selected graphs. Detail data is prefetched nearest-first within the cache capacity and retained across scrolling. If detail loading has not caught up, overview lines remain visible until details are ready. Overviews show the same axes, legends, and control header as details; transitions retain the graph frame and scroll position. Overviews are static, while hover and zoom/pan are available on detailed plots. Screenshot mode loads all selected graphs sequentially; wait for loading to finish before capturing. After a cache format change, the first load automatically rebuilds caches; wait for Run ingestion to complete.

Run lists and committed graphs remain interactive during ingestion. Run-level errors and tags quarantined for backward steps display `⚠` with a tooltip; their committed portions remain visible.

## 4. Comparing Runs

### 4.1 Check Comparison Conditions

Before overlaying graphs, select the Runs to compare and open `Config`. Use `Diff Only` to narrow the table to rows with differences, and `Filter keys` to find the items you want to check. `(none)` indicates that the Run does not have the key. Check the following items in the configuration table and the Run folder.

- `config/config_data.txt`: complete configuration after resolving includes and CLI overrides
- `config/*.txt`: per-component injected configuration; Env uses `config/env.<Env name>.txt`
- Seed, Agent/Env, Network structure, batch size, and replay conditions
- CPU/GPU, device index, and determinism settings
- Configured eval interval, RunMode, and clone settings
- Why the Run stopped and the step it reached

Similar names do not imply identical settings. Treat Run artifacts, rather than Run names, as authoritative.

### 4.2 Select the Same Tag and Step Axis

A scalar record in `metrics.jsonl` contains `type`, `tag`, `step`, and `value`, but does not itself store whether `step` means `train_step`, `learn_step`, `episode_step`, `exp_step`, or another axis. The Run's metrics configuration determines the axis.

When comparing, verify both matching tag names and matching step-axis selection in `metrics.scalar.[tag]`. In current configuration, `@learn`, `@episode_end`, and `@session_end` default to `exp_step`, while `@train` defaults to `train_step`. Explicit selections such as `$exp_step` take precedence.

### 4.3 Compare Matched `exp_step` Ranges

Do not directly compare the final points of Runs that reached different steps. Choose a shared `exp_step` range containing data from both, and evaluate the same window.

Example:

```text
Run A: 0 - 100M exp_step
Run B: 0 - 70M exp_step

比較window: 50M - 70M exp_step
```

Zoom the graph's horizontal axis to the shared range and open the information panel from the tag name. Check the step range shown in `Viewing (start-end)`, and read each Run's `Count`, `Max`, `Mean`, `Min`, `Std`, and `Last`. Within the same window, distinguish:

- Level: window mean/median or evaluation EMA
- Stability: fluctuations, sudden drops, and range/std across seeds
- Trend: differences between the first and second halves of the window, and slope
- Speed: differences in `90_perf/90_elapse_hour` under identical hardware and parallelism conditions; use `exp_step_per_sec` as supporting information

Do not conclude that one configuration is faster or better from a single long Run. If stopping points differ, first align matched windows.

### 4.4 Avoid Misreading Display Conditions

- Curves with different EMA `ema_alpha` values have different smoothness; do not directly compare their variance.
- Different `interval` or evaluation frequencies change point density. Do not interpret smoother lines as better performance.
- Signed-log expands the region around zero. Do not interpret visual distances between lines as the same ratios as on a linear scale.
- Configured eval and EvalPanel are separate Runners. Check each tag's runner scope.
- `exp_step_per_sec` is affected by other processes, video output, profiling, and parallel Optuna jobs.
- `90_perf/12_exp_step_per_sec` is a time-weighted EMA with τ=10 seconds. Weighting by window duration includes stalls such as evaluation, but it is not instantaneous and should not define interval boundaries. Compute true throughput from differences in `90_perf/90_elapse_hour` and `exp_step`. `90_perf/22_exp_step_per_sec_ema` is a longer-term curve further smoothed by `ema_alpha`.
- In Runs predating the time-weighted EMA, the same tag underestimates stalls (one measurement displayed 1,830 steps/s versus a true 478 steps/s). Do not directly compare its values with past Runs.
- A difference from one seed includes seed variability. Reevaluate candidates across multiple seeds after selection.

### 4.5 Reading IQN Exploration P0 Diagnostics

For IQN exploration, use the `resolution` command in §6.7 to check that `metrics.scalar.@iqn_search_p0` was selected. In the resolved `config/config_data.txt`, check the tau placement modes and counts (`K/N/M`) for the Policy and Learner. Before choosing a configuration, assess DropMerge Double Suika counts and achievement rates, rewards, PER health, and throughput separately over the same `exp_step` window alongside the diagnostics.

- `iqn_policy_margin_mc_ratio` normalizes the gap between the top two UQE actions by the finite risk-quantile sample scale. With `random`, interpret it as Monte Carlo mean stability; with `fixed` or `stratified`, as a proxy for integration resolution rather than random variation between forwards. Point UQE produces no points for this metric.
- Read `iqn_current_mc_scale` and `iqn_target_mc_scale` separately for `N` and `M`. `iqn_priority_mc_ratio` measures the size of the current mean-TD priority signal relative to the finite-tau scales on both sides.
- `iqn_first_pair_abs_td` and `iqn_first_cancellation_ratio` cover only rows receiving their first Learner priority update. When `per_sample_initial_count=0`, `iqn_first_*` is `NaN`; do not interpret this as improvement or deterioration to zero.
- With TBO enabled, Learner diagnostics are in h-space, matching current priorities, rather than real space. Do not directly compare absolute values between TBO-enabled and disabled Runs.
- `iqn_uqe_full_q_argmax_disagreement` and `action_full_q_margin.[i]` are defined only for Policies with full-distribution queries. Do not interpret missing-data `NaN` as agreement or zero margin.
- Compare P0 group OFF/ON overhead serially with the same binary, seed, and execution conditions, using throughput computed from matched-window differences in `90_perf/90_elapse_hour`. Reject measurements affected by other processes or parallel Optuna jobs.

### 4.6 Reading Quantile-Tail Exploration Diagnostics

Quantile-tail diagnostics are six scalars observing existing QR/IQN return distributions, rather than signals changing Policy or priority. First check the resolved `config/config_data.txt` to confirm that five Policy metrics are registered under `eval2` and one Learner metric under `@learn`. Record the Policy's fixed full-distribution count `K` and the Learner's PER and TBO status.

- `policy_upper_truncated_std` and `policy_lower_truncated_std` measure spread above and below the median for the final executed action, in the same units as Q values. Their difference reveals tail asymmetry, but a single network's spread does not establish parametric uncertainty or the effectiveness of an exploration bonus.
- `lower_risk_full_q_argmax_disagreement` measures how often full-Q argmax changes under a hypothetical lower-tail penalty with coefficient 1. Its purpose differs from `iqn_uqe_full_q_argmax_disagreement`; it does not show that a risk-averse Policy is effective in practice.
- `quantile_crossing_ratio` is the fraction of adjacent quantiles, ordered by tau, that decrease. Where it is high, interpreting upper/lower tails as regions of a quantile function is less reliable, so check ordering before comparing tail widths. Equal values do not count as crossings.
- `policy_selected_crossing_depth_p90_ratio` is dimensionless: normalize positive crossing depths within the final executed action by the distribution range, compute lane-wise nearest-rank p90 within the action event, then average over the batch. Combine it with `quantile_crossing_ratio`, which measures frequency over all actions. Flat frequency with declining p90 may indicate shallower local inversions; declining frequency with rising p90 may indicate a few deep inversions remaining. It is not p90 pooled across crossing samples from the entire Run.
- `upper_tail_priority_spearman` is the rank correlation between upper-tail width and raw priority after clipping, restricted to a minibatch already biased by PER sampling. High positive correlation may mean both emphasize similar experiences, but does not prove redundancy over the whole ReplayBuffer. Low or negative correlation does not prove a new signal's usefulness either.
- Corresponding values are `NaN` when PER is disabled, the batch is insufficient, rank sequences are constant, the Policy full distribution is missing, or `K < 2`. Do not reinterpret this as agreement with zero or zero correlation. Crossing-depth p90 is normally `0` when valid inputs have no positive crossings or have zero range. With TBO, values are in the same h-space as current Policy scores/priorities rather than real space; do not directly compare absolute values between TBO-enabled and disabled Runs.

### 4.7 Reading Plasticity Metrics

The `34_agent_plasticity` group directly measures the health of NN representations in three ways: **activation distributions** (how many units fire: `dormant_ratio` / `dead_ratio`; feature-vector magnitude: `feature_norm`), **direction distributions** (the effective number of directions used by features: `srank` / `srank_ratio`), and **parameter magnitude** (`weight_norm_feature` / `weight_norm_readout`). See the plasticity and representation statistics section in `CONTEXT.md` for definitions.

The tens digit identifies the channel; the units digit identifies the statistic.

| Decade | Channel | Default |
|---|---|---|
| `0x` | actual (features produced by the training forward; measured on the current update batch selected by PER) | ON |
| `2x` | target (features produced by the target network for TD computation in the same update) | OFF |
| `4x` | probe (uniform sampling without replacement from the entire ReplayBuffer, followed by a partial forward in NoGrad and eval mode) | ON |
| `6x` | weight norm / spectral sigma (parameter-side, independent of data and therefore without a channel) | Only 61/62 ON |

The units digit is shared across the three channels: `x1` dormant, `x2` dead, `x3` feature_norm, `x4` srank, `x5` srank_ratio, and `x6`–`x9` srank with different δ values (OFF by default). Comparing `02` / `22` / `42`, for example, compares the same statistic across channels. Channels are enabled independently by the presence of subscription rows, so first check `learner.final_feature_branch_key` and those rows in resolved `config/config_data.txt`. All rows use the `$learn_step` axis.

**Use probe as the reference.** Uniform sampling avoids PER bias, and srank avoids its ceiling when `probe.batch_size` exceeds the feature dimension. Use probe for comparisons between Runs or `replay_ratio` settings. Its difference from actual directly reflects the distribution bias presented by PER: actual dormant values above probe suggest PER is concentrating learning on states where the representation is struggling.

**The trough in `42_probe_dead_ratio` marks a turning point.** It falls during early learning before turning upward, with that turn occurring in the same window as peak performance. `61_weight_norm_feature` also stops falling and begins rising in that window; display both to check their agreement.

**`feature_norm` cannot be interpreted alone.** Since the Head has the form Q = w·φ, flat `q_max` with rising `43_probe_feature_norm` cannot distinguish shrinking w from growth of φ in directions that do not contribute to Q. Attribution becomes possible only when viewed with `61` / `62`. Declining `62` indicates scale transfer with readout shrinkage; flat `62` with rising `61` indicates backbone scale growth; both rising indicates scale growth across the Network.

With SN enabled, `61` / `62` are L2 norms of raw parameters held by the optimizer, while `63_weight_norm_feature_effective` / `64_weight_norm_readout_effective` are L2 norms after applying SN to the weights actually used in forward. Biases, normalization affine parameters, and non-SN parameters contribute equally to both, so differences come only from SN weights. `65_spectral_sigma_feature` / `66_spectral_sigma_readout` are the maximum sigma in each group; a group without corresponding SN layers reports `NaN`. Metrics 63–66 default to OFF; enable their subscription rows for experiments.

With `spectral`, weights are always normalized according to sigma, so do not equate growth in 61/62 with growth in 63/64. With `spectral_cap`, weights with sigma at most 1 remain unchanged, and the cap applies only in groups whose 65/66 exceeds 1. Sigma is a group maximum rather than a per-layer series; use it to diagnose cap activation and scale trends, not to identify an anomalous layer.

Three constraints apply to comparisons.

- **Do not compare absolute `srank_ratio` across channels.** The ratio is srank / min(N, D), but N is the Learner batch size for actual and `probe.batch_size` for probe. Compare only temporal shape: onset and rate of decline, and recovery.
- **Do not compare `dead_ratio` levels across Runs with different `probe.batch_size`.** Smaller samples make infrequently firing units appear dead, so the value itself depends on batch size. Interpret changes over time within the same configuration.
- **Weight norm depends on parameter count.** Compare only time series within one structure or Runs with identical structures.

Additional interpretation notes:

- `dead_ratio` (τ=0) is a subset of `dormant_ratio` (τ=0.025) and normally follows it. Divergence provides independent information: irreversible death rather than shallow dormancy is increasing. Dead typically has larger amplitude.
- Srank measures directional distribution, while dormant/dead measures lost units, so they are nearly orthogonal. When damage mainly consists of unit death, srank may remain flat at a fraction of `min(N, D)`. Unchanged srank does not imply health.
- Different δ variants (`x6`–`x9`) use the same singular-value vector and do not add SVD calls. Enable them only to inspect energy concentration in leading directions.
- The target channel observes the online network with a `soft_update_tau` lag and is usually redundant, hence OFF by default. Enable it when examining collapse mechanisms; the online-to-target propagation lag helps distinguish a still-healthy target pulling the network back from self-sustaining collapse involving both.
- To align with exp-axis tags, convert using exp_step = learn_step × batch size / `replay_ratio` (with batch 256: RR8=×32, RR4=×64, RR1=×256). See Sections 4.2 and 6.3 for general step-axis cautions, and Section 9.4 of [DQN Agents](200_dqn_agents.en.md) for metric definitions and measurement contracts.

### 4.8 Reading Munchausen Diagnostics

`metrics.scalar.@munchausen` adds up to seven tags under `36_agent_munchausen`. **By default, `07_soft_gap` is commented out, leaving six enabled tags.** First check enabled, mode, and Double DQN OFF in the resolved configuration, and the score source in initialization logs. `target_policy=UQE` uses risk scores from empirical quantiles; interpret these separately from configurations using mean Q.

| Tag | Interpretation |
|---|---|
| `01_scaled_logp_mean` / `02_scaled_logp_mean_ema` | Mean and EMA of the executed action's scaled log-policy before clipping. At most 0 |
| `03_clip_ratio` | Frequency of bonus lower-bound clipping. Between 0 and 1 |
| `04_bonus_mean` / `05_bonus_mean_ema` | Mean and EMA of the bonus added once to the target. Between `alpha * clip_value_min` and 0 |
| `06_next_entropy` | Next-policy entropy. Between 0 and `ln(number of actions)` |
| `07_soft_gap` (OFF by default) | Difference between soft state value and maximum mean Q. Between 0 and `entropy_tau * ln(number of actions)` for mean scores; may be negative for risk scores |

`07_soft_gap` is another functional of the same Q distribution as `06_next_entropy`. Measured correlations over Breakout 50M were r=0.979 / 0.978 in two replicates. Since the diagnostic group accounts for 15.5% of scalar rows, only `06` is output by default. **However, for D15 (`use_optimistic_target=true`) risk-biased scores, `07` is the only metric that can become negative, so uncomment it in `metrics_scalar.txt` for the optimistic-target arm.**

`04_bonus_mean` is not simply `alpha` times `01_scaled_logp_mean`. Lower-bound clipping reduces its magnitude, so **the deviation of their ratio from `alpha` measures clipping's effective impact**. In Breakout 50M, `03_clip_ratio` was only 0.6%, yet the ratio was 0.78, 13% below `alpha=0.9`. Rare but deeply negative outliers explain this; a small `03` does not mean `clip_value_min` is ineffective.

The five raw diagnostics (`01` / `03` / `04` / `06` / `07`) are computed in FP32 real space even with TBO and are collected with PER OFF too. **Only metric output for `07` is disabled by default; computation and readback still run for all five.** Known keys for disabled or unavailable values return `NaN`; do not reinterpret it as zero. Readback transfers priority and clip counts, IQN diagnostics, Munchausen diagnostics, and upper-tail statistics together in that order. Actor `actor_approx` uses existing action scores and should be treated as a different approximation from Learner's empirical-quantile approximation.

Compare overhead between modes using `forward_target`, `forward_munchausen_online`, `munchausen_target`, and elapsed-time differences over the same exp-step interval. Diagnostics or one seed's score alone do not establish improvement.

### 4.9 Reading the Gradient Noise Scale

1. Select `metrics.scalar.@gradnoise`. For DropMerge, append `run.@gradnoise` to the selection chain. Defaults are 8 small batches, EMA coefficient 0.05, interval 503 for all 15 rows, and the learn_step axis. Use FP32 or BF16.
2. Choose indicators from the table, primarily `01_scale_adam`.

| tag | Purpose |
|---|---|
| 01_scale_adam | Overall gradient noise scale in Adam coordinates; primary indicator |
| 02_scale_adam_feature / 03_scale_adam_readout | The same quantity for the feature dependency closure / readout |
| 05_ratio_adam | 01 divided by B; compare with 1 within a Run |
| 11_scale | Overall reference independent of Adam preconditioning |
| 21_signal_adam / 22_variance_adam | Smoothed overall signal / variance |
| 31_signal_adam_raw / 32_variance_adam_raw | One estimate of the overall Adam signal / variance |
| 33_signal_raw / 34_variance_raw | One estimate of the unpreconditioned signal / variance |
| 35_signal_adam_feature_raw / 36_variance_adam_feature_raw | One estimate of the feature Adam signal / variance |
| 37_signal_adam_readout_raw / 38_variance_adam_readout_raw | One estimate of the readout Adam signal / variance |

3. Follow this table for unavailable values, reaggregation, and comparisons between Runs.

| Check | Procedure / interpretation |
|---|---|
| scale or ratio is unavailable | If 21 is finite and nonpositive, the signal is nonpositive. If 21 is also unavailable, check for insufficient state, nonfinite values, or similar causes. Do not replace missing values with 0 |
| scale is frequently unavailable | Smooth raw signal and variance again over a longer window |
| 05 exceeds 1 | Read it as a within-Run diagnostic, not a guarantee that changing B improves results |
| Reproducing the internal EMA | Use raw values from every measurement point included in that EMA. If raw subscriptions at different intervals were added, also check the measurement points |
| Comparing Runs with different B or RR | For intervals matched by experience count, divide the mean raw signal by the mean raw variance and report the measurement count. Do not directly compare only 01 or 05 at the window end |
| Unavailable-value rate | For normally completed Runs, calculate the fraction of each key's own scheduled firing points without a recorded finite value. Exclude ordinary unmeasured steps. An empty group has 0 scheduled points and an undefined rate. Report the interval, subscription interval, scheduled-point count, finite-value count, and log completeness |

> [!NOTE]
> - Signal and variance are EMA-smoothed separately before division. Finite negative signal estimates are retained, so scale and ratio are unavailable while the smoothed signal is nonpositive. The recording path omits nonfinite values; not every tag necessarily appears in the file, and the reason for missing data cannot always be recovered uniquely.
> - Adam values are primary because they use the optimizer's coordinates. They are not the SNR of the actual update including momentum, clipping, and weight decay. Values are conditional on the same single NoisyNet epsilon draw as the update. Do not interpret them as independent-sample noise when BatchNorm or similar components couple samples.
> - The EMA updates at the union of subscription firing points. Adding raw subscriptions at different intervals also changes how quickly scale responds. All 15 default rows use the same interval and therefore share measurement points.
> - Signal estimates become less precise as noise dominates. Increasing k mainly helps variance estimation and has little effect on signal precision.

### 4.10 Reading Attention Entropy

> [!NOTE]
> Let n be the number of active tokens in each sample. The entropy of the distribution, excluding empty keys, is divided by ln n. Samples with n below 2 and queries at empty positions are excluded, and the remaining queries are averaged with equal weight across heads and samples. If none remain, the value is NaN. Without a mask, n is the sequence length.

`48_agent_attention/01_entropy_layer0` through `04_entropy_layer3` average each layer's attention-distribution entropy over heads, queries, and samples, normalized to 0–1. A value of 1 means uniform attention, and 0 means concentration on one token. This is not an average across layers.

In DropMerge or Atari, append `run.@attention` to the Run chain to record four layers on the `learn_step` axis at interval 503. Measurements use a dedicated sample passed through the online network in eval mode before the update, rather than the training forward itself. Values are unavailable when not measured, when samples are insufficient, or when sequence length is less than 2. The default endpoint is `learner.final_feature_branch_key`.

Compare periods of sustained decline in each layer's value with periods when results plateau or decline. Do not classify values as normal or abnormal using a fixed threshold. Layer averages can hide concentration in individual heads, so a high value does not guarantee that every head is healthy. Coinciding timing does not establish causality.

> [!NOTE]
> Do not compare these values with TQL's target of 0.8; the aggregation methods differ.

### 4.11 Reading Extrinsic and Intrinsic Values

Append `metrics.scalar.@value_decomposition` to the existing metrics selection chain to record optional group `77_agent_value`. Keep existing terms so replacing the chain does not drop other metrics. It is not selected by default. First check resolved intrinsic.value_mode, learning and Actor beta, gamma, terminal mode, bootstrap, loss_weight, priority_lambda, feature_gradient, and the intrinsic scaler.

| Tag suffix | Interpretation |
|---|---|
| `01_ext_loss`, `02_int_loss` | Per-Head losses after IS weighting. Intrinsic loss excludes loss_weight. Total loss is extrinsic + loss_weight × intrinsic |
| `03_ext_q`, `04_int_q` | Selected-action Q in learning samples; Head output space when TBO is enabled |
| `05_int_share` | Sample mean of the real-space share of abs(β Q_int); samples with both values zero contribute zero. Separate from intake-reward bonus_share |
| `06_reward_scale` | Current intrinsic reward-scaler multiplier; check when dynamic scaling changes its scale |
| `07_ext_head_grad`, `08_int_head_grad` | Head gradient norms before clipping; intrinsic uses the weighted loss |
| `09_ext_grad`, `10_int_grad` | Full gradient norms per loss before clipping in split mode; unavailable in merge mode |
| `11_disagree_rate`, `12_regret` | Training-Actor disagreement between extrinsic-only and combined argmax, and extrinsic value forgone by the combined selection |
| `13_ext_gap`, `14_int_gap` | Top-two-action gaps for extrinsic and beta-weighted intrinsic values |
| `21`–`24`, `31`–`34` | eval/eval_target session aggregates: disagreement, forgone extrinsic value, extrinsic gap, intrinsic gap |

> [!NOTE]
> The four Actor diagnostics use real-space mean Q, separately from UQE scores or actions after epsilon exploration. Forced-action replacement does not change them. With one action, top-two gaps are unavailable, while disagreement and forgone value are zero. Sessions sum lane × step values before dividing, so their results need not equal a simple mean of step averages.

Do not replace unavailable values from empty sessions, combined mode, or before learning with zero.

`01`, `02`, `07`, `08` and `11` through `14` have EMA tags ending in `_ema`. Each uses the original axis. Loss, gradients and Q use learn_step, the four training Actor metrics use train_step, and eval session values use training exp_step. Check axes even within a tag group before comparing values. For per-Head Evaluation Trace columns, see the [Run User Guide](020_user_guide_run.en.md#65-inspecting-transitions-with-evaluation-trace).

## 5. Analyzing Optuna Results

### 5.1 Metrics Viewer and Dashboard Roles

| Target | Interface | Authoritative source |
|---|---|---|
| Seed-run time series | Metrics Viewer | `<study>_<trial>_s<seed>/metrics.jsonl` |
| Multi-seed results for one trial | Optuna Dashboard / artifacts | `multiseed_summary.json` and `seed_runs.json` in the representative folder |
| Reevaluation of the same parameter group | Summary study | `group_summary.json` and mean/range/std objective |
| Runner/configuration failure investigation | Run artifacts | `manifest.json`, `process.json`, `stdout.log`, `stderr.log` |

The representative folder `<study_name>_<trial_name>` has no `metrics.jsonl` and does not appear in Metrics Viewer. Compare time series only for seed runs suffixed `_s<seed>`. A summary study is for Dashboard browsing, not a Metrics Viewer Run.

Launch Optuna Dashboard from the repository root as follows.

```powershell
apps\23_optuna_dashboard.bat dm_opt
```

Specify a workspace name or absolute path as the argument. The URL is `http://127.0.0.1:8088`, storage is `<workspace>/optuna/optuna.db`, and the artifact store is `<workspace>/optuna/artifacts`. The launcher creates none of these; it fails fast if the workspace, DB, or artifact store is missing.

### 5.2 Reading Scores

A DropMerge trial value aggregates per-seed scores. Check `score_aggregate`; do not confuse `mean`, `median`, `mean-minus-std`, and `min`.

The current primary score averages the means of these two tags within the specified window.

```text
21_eval/03_target_reward_ema
21_eval/04_policy_reward_ema
```

Late-window `score_60_80`, `score_80_100`, and `late_slope` are supporting indicators of growth or saturation, not the trial value itself. For final candidates, inspect per-seed scores, range/std, and matched `exp_step` time series alongside the aggregate score.

`run-study --n-jobs > 1` can launch parallel runners on the same GPU, but duration and step/sec are affected by interference. Do not directly compare that throughput with a standalone Run.

## 6. Inspecting and Extracting Runs with `inspect_run.py`

Metrics Viewer is a visualization interface for people. Use `inspect_run.py` to extract structured results from the shell, especially when requesting Run analysis from an AI agent. This read-only CLI never modifies Run artifacts and is safe to use on running Runs.

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py <subcommand> [RUN ...] [options]
```

| Subcommand | Role |
|---|---|
| `runs` | Run discovery and artifact, Metrics master, and Metrics cache status |
| `tags` | Metric tag list, definitions (step coordinate system and source key), and reached steps |
| `config` | Effective configuration extraction and differences between Runs |
| `metrics` | Scalar extraction, range aggregation, and Run comparison |
| `trace-csv` | Extracts individual trace-channel rows as CSV |

All subcommands except `trace-csv` support `--format json|md` and `--output PATH`. JSON is the default; `--output` replaces the destination atomically through a temporary file. `trace-csv` always outputs CSV and has no `--format`.

### 6.1 Finding Runs

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py runs --workspace dm-iqn
```

`runs` without arguments lists Runs across all workspaces. Passing `RUN` returns details only for that Run. `RUN` accepts a Run name or an existing relative/absolute directory path. Run-name discovery is restricted to directories directly under `data/workspaces/*/runs/`. If the same name exists in multiple workspaces, the tool lists candidate paths and exits with status 2, without implicitly selecting a workspace. Legacy layouts under `apps/runner/runs_*` remain readable when explicitly specified by directory path.

`runs` does not open the Metrics master. It returns artifact paths, sizes, and modification times; SHA-256 of `config/config_data.txt`; selected Metrics master; Metrics cache status and reasons; and lists of `*.log` and `agent_close.anet`. Presence and modification time of `agent_close.anet` offer clues about whether a Run completed or stopped early. However, Runs with `app.save_agent_on_close=false` do not create it even on normal shutdown, so absence alone does not prove abnormal termination.

### 6.2 Seeing What Is Available

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py tags run_A --format md
```

For each tag, `tags` returns resolved definitions (`step_axis`, `runner`, `scope`, `eval_name`, `eval_episodes`, `num_envs`, `event`, `target`, `source_key`, `ema_alpha`, `interval`, `clip`) and observed ranges (`count`, `min_step`, `max_step`) in JSON or Markdown. These show valid `--metric` selectors and how far each tag has progressed; choose ranges after inspecting them.

`runner` identifies the step-counter owner; `scope` / `eval_name` identify the subscription destination. Session aggregates from eval1 and eval2 can both have `runner: "train"` while remaining distinguishable by `eval_name`. `eval_episodes` is the planned number of adopted episodes per session, and `num_envs` is the lane count of the constructed eval Env; neither guarantees session completion or the number of parallel episodes. Eval information in train scope and unspecified `clip` are `null`.

Both master and cache paths retain additional definition metadata. Fields absent from historical Run definitions are unknown (`null`) and are not inferred from tags or configuration. The existing configuration-derived path used when definitions are absent, including `tags --no-observed` without a cache, restores the subscription destination and clip but leaves `eval_episodes` / `num_envs` as `null` rather than guessing post-construction conditions. Historical artifacts are not rewritten.

`source_key` is the metric key selected on the right-hand side of `metrics.scalar.[tag]`. Search the code for this string to understand the value's meaning.

`--no-observed` returns only declared definitions without observed ranges. It never opens the Metrics master, even when a Run has no usable Metrics cache, so it always returns immediately.

### 6.3 Beware of Step Coordinate Systems

The `runner` column in `tags` identifies which Runner's counter provides the tag's steps. **Even the same `exp_step` belongs to a different coordinate system when `runner` differs.**

```text
51_eval1/13_double_suika_created_mean   runner=train   max_step 19,993,856
51_eval1/41_noop_uqe_win_rate           runner=eval1   max_step    151,185
```

Both definitions in `config/config_data.txt` contain `$eval.[eval1] ... $exp_step`, but `@session_end` uses train-runner steps while `@train $action_info` uses the eval runner's own steps. Applying a training-side range to an evaluation-side tag returns an empty result without error. Their ratio changes as learning advances, so conversion is not possible either.

`inspect_run.py` resolves relative ranges (percentages, tail-relative ranges, and `common`) independently for each coordinate system, so both tags can be specified in one call and still receive appropriate ranges.

### 6.4 Extracting Metrics

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py metrics run_A run_B --metric "42_env/*" --range -4M:
```

`--metric` accepts an exact tag or glob. Only `*` and `?` are glob metacharacters; `[` and `]` are literal, so keys using `[tag]` notation, such as `51_eval1/41_noop_uqe_win_rate`, can be written directly.

**Bundle metrics into one call.** Scanning the Metrics master takes one pass per Run, independent of tag count. Separate calls for each tag multiply scan time.

`--range` specifies two endpoints. Both are inclusive, so boundary points in overlapping ranges count in both.

| Form | Meaning |
|---|---|
| `10M:20M` | Absolute steps; supports `K`/`M`/`G` suffixes |
| `10%:20%` | Percentages of the maximum observed step in that coordinate system |
| `:20M` | Omitted lower endpoint (from 0) |
| `10M:` | Omitted upper endpoint (through the maximum observed step) |
| `-4M:` | Last 4M steps |
| `-10%:` | Last 10 percent (equivalent to `90%:100%`) |

`--range-mode common` uses the intersection of observed ranges across all Runs with the same coordinate system. This is the standard way to compare Runs with different reached steps on equal terms, automating the matched window in [4.3](#43-compare-matched-exp_step-ranges).

```text
run_A: 0 - 20,000,000 exp_step
run_B: 0 - 16,200,000 exp_step

--range-mode common  ->  両方とも 0:16,200,000
--range -4M:         ->  A は 16.0M:20.0M、B は 12.2M:16.2M（幅は同じ4M）
```

`common` means examining the same location; `-4M:` means examining the present over the same width. Choose according to the purpose.

Each Run × tag × range returns `count`, `mean`, `population_std`, `min`/`max`, `first`/`last`, and step range. The tag's full observed range before filtering is also reported, making coordinate-system mismatches apparent.

### 6.5 Comparing Runs

For each range, `metrics` returns a comparison table with tags as rows and Runs as columns. Cell statistics default to `mean`; select another with options such as `--stat last`.

- Two Runs add `delta` and `delta_ratio`.
- Three or more Runs add `mean`, `population_std`, and `range`. Passing repeated Runs with identical settings provides an immediate measure of variability.

Markdown includes both comparison and detail tables. Add `--series` only when curve shape is needed; it adds a `step:value` series thinned to at most 128 points. Thinning is deterministic and identical between Metrics cache and Metrics master paths.

### 6.6 Checking Effective Configuration

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py config run_A run_B --diff
```

`config` reads `config/config_data.txt`. This file contains effective values alongside definitions of override layers (`A1`–`A3`, `E1`, `M1`/`M2`, `P1`) and ordinary selection-source prefixes (`app.online`, `app.batchrun`, etc.). It excludes `@` profiles and `.$` selection lines, so **the selected profiles cannot be reconstructed from this file alone.** Inspect selection records with `resolution` in Section 6.7. See Chapter 3 of the [Run Execution User Guide](020_user_guide_run.en.md) for syntax and precedence.

Each key therefore includes `effective`: `true` if the same key occurs in `config/<module>.txt`, or `null` (unknown) otherwise. Some areas, such as `net.*`, have no module dump, so unconfirmed keys are not marked `false`. `--effective-only` selects only keys marked `true`.

```text
--config-key "*replay_batch_size*"                  9件（定義namespaceを含む）
--config-key "*replay_batch_size*" --effective-only  1件（DefaultDQNAgent.learner.replay_batch_size）
```

`--diff` returns only keys whose values or presence differ between Runs. Missing keys use `present: false`, distinct from a `null` value. Use it to confirm that only seeds differ or that repeated Runs truly have identical settings.

### 6.7 Checking Configuration Resolution

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py resolution run_A run_B --format md
```

`resolution` displays selection records and `${}` value references per Run. If the first selection is `run.$`, it summarizes the Run profile selection first, then displays each selection's `key` / `term` / `resolved` and each reference's `source` / `target` / `value`. Runs without Run profiles omit that summary.

Reading prefers the `type=json` / `tag=config_resolution` envelope in `json/config_resolution.json`; if absent, it reads the bare payload in `config/config_resolution.json` from transitional Runs. Pre-PH0 Runs with neither return `status: missing` successfully. Unknown resolution `schema_version` values are displayed best-effort with a warning. A corrupt preferred source returns `status: source_error` and exit status 1 rather than silently falling back to a lower-priority source.

This subcommand reads only mirrors and never opens `metrics.jsonl`, `metrics.jsonl.gz`, or `metrics_cache.db`. With multiple Runs, one Run's missing or corrupt resolution does not prevent displaying the others.

### 6.8 Relationship to the Metrics Cache

`metrics_cache.db` is used read-only only when fully current; otherwise the tool automatically falls back to the Metrics master. The decision and reason (`current` / `absent` / `invalid` / `partial` / `stale` / `error`) appear in `runs` and `metrics` results. The tool never creates, updates, repairs, or deletes caches.

Metrics Viewer prepares caches across every workspace in its configured directory at startup and during periodic inspection. Opening that workspace in the browser is unnecessary after compression. While a cache is `stale: source_kind_changed` or `partial`, the tool scans the Metrics master; after conversion completes, it uses the read-only fast path.

Running Runs are readable too. Raw files are read only up to their size at the start of the command, excluding an unterminated final line. If the master changes while reading, `provisional` and `source_changed_during_read` are set.

### 6.9 Extracting Individual Trace Rows as CSV

```powershell
.\.venv\Scripts\python.exe apps\tools\inspect_run.py trace-csv run_A --tag "51_eval1/*"
```

`metrics` handles scalars: statistics after aggregation. One evaluation session is collapsed into one scalar point, so quantiles, threshold-exceedance rates, and the joint score × length distribution cannot be reconstructed. `trace-csv` exports trace-channel rows, one adopted episode per row, for further aggregation in Excel or pandas.

The output is one CSV with header `row_no,run,tag,step,lane,<key...>`. Each row is one episode, with no aggregation. Multiple rows sharing `(tag, step)` are normal and represent the lane-level breakdown of an evaluation session. `lane` is the event's `env_index`, or `-1` for SHARED configurations.

| Target | Rule |
|---|---|
| Tag selection | Without `--tag`, all declared trace tags. `--tag` accepts globs (`*` and `?` only) and can be repeated |
| `row_no` | One-based sequence per output. Restores original order after spreadsheet sorting; not a record identity. Changing `--tag` can assign the same row a different number |
| Column order | `keys` in `metrics.trace.defs` (configuration declaration order) is authoritative. Do not use JSONL `data` key order, which is alphabetical rather than declaration order |
| Multiple Runs/tags | Combined into one CSV and distinguished by `run` and `tag`. Columns form a union in first-seen order; undeclared keys are empty cells |
| Empty cells | Either a `null` value (NaN / ±Inf) or a column belonging to another tag. Numbers retain their JSON values without rounding |
| Destination | stdout by default. `--output PATH` writes one file; `--output-dir DIR` splits by tag, replacing `/` in tag names with `_` rather than creating subdirectories. Each split file has contiguous `row_no` starting at 1 |

`--output` and `--output-dir` are mutually exclusive. `--output` requires an existing parent directory; `--output-dir` creates its directory if absent. Both stream CSV into files and replace destinations atomically on completion.

The read path matches other subcommands: use `json_lines` when the Metrics cache is current; otherwise scan the Metrics master once and emit a warning. If a Run's definition record is unreadable, column order cannot be established, so the tool reads all rows before outputting a header in sorted observed-key order, with a warning.

### 6.10 Exit Status

| Value | Meaning |
|---|---|
| `0` | Success. Tags/keys missing from only some Runs appear as `missing` in results |
| `1` | Source read/query failure, or a metric/config selector matches nothing across all Runs (for `trace-csv`, no trace tags across all Runs) |
| `2` | Argument/range syntax error, missing or ambiguous Run, missing parent directory for `--output`, or combined `--output` and `--output-dir` / filename collisions in `trace-csv` |

## 7. Minimal Analysis Checklist

1. Saved `config/config_data.txt` for the compared Runs.
2. Confirmed matching tags, step axes, and eval definitions.
3. Selected a common `exp_step` window.
4. Interpreted scores and throughput separately.
5. Aligned display conditions such as EMA, interval, and signed-log.
6. Avoided a final decision based on only one seed.
7. For Optuna, checked aggregation method, per-seed distribution, and trial state.

## 8. Related Documents

- [Run Execution User Guide](020_user_guide_run.en.md)
- [Development Environment](040_development_environment.en.md)
- [Observability](140_observability.en.md)
- [Applications and Tools](160_applications_and_tools.en.md)
- [DropMerge Optuna Guide](optuna.md)
