<!-- translated-from: 220_atari_env.jp.md blob:59e599b5e402cbb85a4260c8fd190b36d41edee0 date:2026-12-13 progress:done -->
# Atari Env (ALE Integration)

> Primary perspective: concrete implementation specification (AtariEnv, including external ALE contracts, configuration keys, and View)

## 1. Introduction

### 1.1 Purpose

This document describes `AtariEnv`, which integrates ALE (Arcade Learning Environment) directly in C++. As a concrete specification built on the common Env contract ([Environments](120_environments.en.md)), it records ALE configuration-key contracts, the preprocessing chain, termination semantics, and AtariView.

See ADR 0025 (external-reference builds and licensing) and ADR 0026 (Single seam and preprocessing ownership) for adoption decisions, and `docs/memo/0051_atari_ale_env_10rfd.md` for the implementation plan. `CONTEXT.md` is authoritative for terminology (sticky actions / flavor / raw score / protocol preset).

### 1.2 Intended Audience

- Developers implementing or modifying AtariEnv
- Developers checking the impact of ALE configuration-key or version changes
- Users checking Atari experimental protocols (presets)

### 1.3 Scope

AtariEnv / AtariEnvFactory / AtariView / preprocessing functions, ALE v0.12.0 configuration-key contracts, and build gating. Section 3 gives the established ALE build configuration; `reports/survey/atari_env_survey_2026-08-13.md` covers experimental protocol background.

## 2. Overview

```
BatchEnvBuilder (env.class_id = AtariEnv)
  └─ AtariEnvFactory (SingleDiscreteEnvFactory)
       └─ AtariEnv × N lanes（並列実行とStep内の自動リセットは共通 wrapper）
            ├─ ale::ALEInterface（1対1、ALE 側 frame_skip=1 固定）
            └─ 前処理: 自前 skip ループ → grayscale 2フレーム max-pool → selected resize → uint8 [1,S,S]
```

- The Env returns individual frames. Configure the frame count and keys in `perception.block.[stack]`. The Actor and ReplayBuffer each have a series store and stack frames for the ranges requested by the Forwarder. See [Forwarder and Perception](135_forwarder_and_perception.en.md).
- RB stores individual uint8 frames; stacks are expanded during sampling (ADR 0026).
- Responsibility: **AtariEnv drives one ALE instance and performs standard preprocessing**. Existing framework mechanisms handle parallelism, stacking, automatic reset of terminal lanes inside Step, and seed distribution.

## 3. External Dependency (ALE v0.12.0)

### 3.1 Established Build Configuration

| Item | Value |
|---|---|
| Version | Pinned to tag `v0.12.0`; vcpkg dependencies pinned by the manifest's builtin-baseline |
| Location | Outside the repository, referenced through `ALE_ROOT`; do not use `third_party/`, which is reserved for bundled components |
| Configure | `-DBUILD_PYTHON_LIB=OFF -DSDL_SUPPORT=ON -DSDL_DYNLOAD=ON -DVCPKG_TARGET_TRIPLET=x64-windows-static-md` |
| Build | Both Release and Debug; mixed linking is unsupported because MSVC IDL/CRT must match |
| Consumer linking | `%ALE_ROOT%/build/src/ale/<Config>/ale.lib` (all-in-one static library) + zlib (add `build/vcpkg_installed/x64-windows-static-md` to `CMAKE_PREFIX_PATH` and use `find_package(ZLIB)`) |
| Include | `%ALE_ROOT%/src` + `%ALE_ROOT%/src/ale` + `%ALE_ROOT%/build/src/ale` (generated `version.hpp`) |
| SDL | `SDL_DYNLOAD=ON` is required on Windows: ALE's `common/SDL2.hpp` declares SDL functions dllimport under `WIN32 && !SDL_DYNLOAD`, preventing static SDL linking. There is no link-time SDL dependency; `SDL2.dll` loads at runtime only when `display_screen`/`sound` is enabled. Placing the DLL in `third_party/runtime_dlls/` deploys it to runner bin during builds (see that README; available from sources such as ale-py wheels, under the zlib license) |
| Install | Unused: upstream install rules are guarded by `if(UNIX ...)` and do nothing on Windows. Direct build-tree references are standard |

### 3.2 ALE Configuration-Key Contract (Verified on v0.12.0)

ALE is configured through `setBool/setInt/setFloat/setString`; **unregistered keys throw and fail fast** (`verifyVariableExistence` in `emucore/Settings.cxx`). The complete set of configurable keys is defined by `Settings::setDefaultSettings()` (external) and the constructor (internal, inherited from Stella). The following lists all v0.12.0 keys and their treatment in AtariEnv.

**External keys (registered by `setDefaultSettings()`)**

| Key | Type | ALE default | Meaning | AtariEnv handling |
|---|---|---|---|---|
| `random_seed` | int | -1 | Env RNG (sticky actions, etc.); -1 uses time automatically | **Set from lane seed** (§4.6; mapped to a range avoiding the -1 sentinel) |
| `repeat_action_probability` | float | 0.25 | Sticky actions | **Passed through from config** (`AtariEnv.repeat_action_probability`) |
| `frame_skip` | int | 1 | ALE built-in skipping (simple repetition without max-pooling) | **Fixed at 1**; custom skipping needs intermediate frames for max-pooling |
| `max_num_frames_per_episode` | int | 0 | ALE episode frame limit (mixes truncation into game_over) | **Fixed at 0**; custom truncation counting strictly separates it from done |
| `max_num_frames` | int | 0 | Total frame limit across all episodes | Untouched (remains 0) |
| `truncate_on_loss_of_life` | bool | false | Truncate an episode on life loss | **Fixed at false**; custom `episodic_life` uses done + soft-reset, with different semantics: ALE truncation versus classic terminal behavior |
| `color_averaging` | bool | false | Average the latest two frames (older alternative to max-pooling) | Fixed at false; custom max-pooling handles flicker |
| `reward_min` / `reward_max` | int | INT_MIN / INT_MAX | ALE reward clamping | Untouched; sign clipping is custom, and clamp differs from sign |
| `display_screen` | bool | false | SDL spectator window | **Passed through from config** |
| `sound_obs` | bool | false | Audio observations (enables `getAudio()`, no SDL required) | Unused; future extension: audio observation key |
| `cpu` | string | "low" | Stella CPU emulation fidelity (low prioritizes speed) | Default retained |
| `system_random_seed` | int | 4753849 | Internal Stella System RNG; fixed default means deterministic | Untouched |
| `paddle_min` / `paddle_max` | int | -1 | Physical paddle range for continuous actions | Unused; continuous actions are outside scope |
| `restricted_action_set` | bool | false | Legacy FIFO interface setting | Unused; minimal set obtained through `getMinimalActionSet()` |
| `run_length_encoding` | bool | true | FIFO controller setting | Irrelevant |
| `send_rgb` | bool | false | FIFO setting | Irrelevant |
| `rom_file` | string | "" | Set internally by `loadROM()` | Not modified directly |
| `record_screen_dir` | string | "" | Automatic sequential PNG screen recording | Unused; future spectator recording |
| `record_sound_filename` | string | "" | Audio recording | Unused |
| `fragsize` | int | 64 | Fragment size for audio synchronization | Default retained |

**Internal keys (from Stella, registered in the constructor)**

| Key | Type | Default | Meaning | AtariEnv handling |
|---|---|---|---|---|
| `sound` | bool | false | SDL audio output | **Passed through from config** (`AtariEnv.sound`, independent of `display_screen`) |
| `palette` | string | "standard" | Color palette (standard/z26/user) | Default retained |
| `freq` / `tiafreq` | int | 31400 | Audio sampling | Default retained |
| `volume` | int | 100 | Volume | Default retained |
| `clipvol` | bool | true | Volume clipping | Default retained |

Contract notes:

- AtariEnv does not set untouched keys. Changes to ALE defaults must be reviewed when updating the tag; this table is the v0.12.0 baseline.
- Set values such as `setInt("random_seed", ...)` **before** loading the ROM: `loadROM()` applies settings when constructing the environment.
- Sticky actions are decided every frame inside the skip loop (the act loop in `environment/stella_environment.cpp`). Custom skipping—calling act() k times with frame_skip=1—still evaluates per act(), hence per frame, preserving the original semantics of Machado et al. 2018.

### 3.3 ROMs

- ROMs (.bin) are not bundled; users supply them. Filenames use snake_case (`pong.bin`).
- Resolution order: nonempty `AtariEnv.rom_dir`, then environment variable `ATARI_ROM_DIR`. If `<rom_dir>/<game>.bin` does not exist, Env construction fails fast, including search paths and configuration methods in the error.
- `loadROM()` identifies supported games by ROM md5, so ALE also detects unsupported/corrupt ROMs.

### 3.4 Licensing (ADR 0025)

ALE is GPL-2.0. The main project's Apache-2.0 license is maintained through (1) no bundling, using external references; (2) optional builds; (3) exclusion from release packages (`ANET_ENABLE_ATARI=OFF` for release builds); and (4) a GPL notice in `src/env/atari/NOTICE.md`.

## 4. AtariEnv Specification

### 4.1 Module Structure

```
src/env/atari/include/anet/env/Atari.hpp   … void InitAtari();
src/env/atari/src/Atari.cpp                … factory + view creator 登録
src/env/atari/src/AtariEnv.hpp/.cpp        … AtariEnvConfig / AtariEnv / AtariEnvFactory
src/env/atari/src/AtariPreprocess.hpp/.cpp … 前処理関数とGrayscaleResizer（named namespace、ALE非依存）
src/env/atari/src/AtariView.hpp/.cpp       … AtariView（§5）
src/env/atari/src/AtariEnv_test.cpp
src/env/atari/src/pch.hpp
src/env/atari/NOTICE.md
```

The class_id is `AtariEnv`. `AtariEnv : public SingleDiscreteEnvBase, public anet::RandomHolder`.

### 4.2 Configuration Keys (Prefix `AtariEnv`)

| Key | Type | Default | Meaning |
|---|---|---|---|
| `game` | string | Required | ROM name (snake_case, without extension) |
| `rom_dir` | string | `""` | Takes precedence over `ATARI_ROM_DIR` when nonempty |
| `screen_size` | int | 84 | Output resolution S (square) |
| `resize_mode` | string | adaptive_average | `adaptive_average` averages integer pixel windows of the input with equal weights. `pixel_area` weights by the area overlapping each output pixel and finally rounds ties to even (S is 1 to 160) |
| `frame_skip` | int | 4 | Emulator frames per step (custom skip loop) |
| `max_pool` | bool | true | `true` uses the pixelwise maximum of the last two frames in the skip window. `false` uses the last frame |
| `repeat_action_probability` | float | 0.25 | Sticky actions, passed through to ALE |
| `noop_max` | int | 0 | Insert a random 1..noop_max NOOPs on Reset; 0 disables |
| `fire_reset` | bool | false | `true` executes FIRE once immediately after Reset. `false` does not. No effect for games without FIRE |
| `episodic_life` | bool | false | `true` also makes life loss a training terminal. `false` continues the game when a life is lost (§4.5) |
| `reward.mode` | string | clip | `clip` uses the sign of the raw reward and `raw` uses the raw reward |
| `reward.raw.life_loss` | float | 0 | Finite amount added on a step that loses a life, in raw points |
| `reward.clip.life_loss` | float | 0 | Amount added after taking the sign on a step that loses a life (−1 to 1) |
| `full_action_space` | bool | false | `false` uses the ROM's minimal action set. `true` uses all 18 ALE actions |
| `mode` / `difficulty` | int | -1 | `-1` uses the ROM default. A nonnegative integer selects the game variation with `mode` and the difficulty with `difficulty`. Valid numbers and their meanings differ by ROM. Specifying an unsupported number lists candidates in the error's `available` |
| `max_episode_frames` | int | 108000 | Custom truncation threshold; 0 disables |
| `retain_rgb_frame` | bool | true | `true` retains each step's RGB and puts its reference in the result aux. `false` omits this record. `GetTensor("rgb_frame")` exposes the current screen (§5) |
| `display_screen` | bool | false | `true` shows the SDL spectator window. `false` does not |
| `sound` | bool | false | `true` enables SDL audio output. `false` disables it. Independent of screen display |
| `ram_metric.[game].[label]` / `ram_metric.[game].metrics` | string | No definitions | Per-game RAM definitions and numbering (§4.9) |

Protocol presets (defined in `Atari.txt`, selected through the `AtariEnv.$` selection chain; default = `v5_noop0`):

- `AtariEnv.v5_noop0`: sticky 0.25 / noop_max **0** / episodic_life false / fire_reset false (raw ALE v5 behavior; sticky actions are the only source of stochasticity)
- `AtariEnv.v5_noop30`: sticky 0.25 / noop_max **30** / episodic_life false / fire_reset false (v5 + Gymnasium `AtariPreprocessing` defaults)
  - **There is deliberately no standalone `v5` preset.** v5 identifies an env ID generation, not whether NOOP starts are enabled; allowing selection by this name alone could silently mismatch comparison conditions. The only difference is the `noop_max` line; see the implementation-lineage discussion below.
- `AtariEnv.classic`: sticky 0.0 / noop_max 30 / episodic_life true / fire_reset true
- `AtariEnv.100k`: sticky 0.0 / noop_max 30 / episodic_life true / fire_reset false (Atari-100k benchmark; specify the budget of 100k steps = 400k frames in Run configuration. The only common invariants of 100k are no sticky actions and 400k frames; this preset follows the torch-majority SPR/EfficientZero conditions. Dopamine-based DrQ(ε)/DER(ε)/BBF instead use noop 0 and episodic_life false, so always check the comparison implementation's lineage.)

Standard-conformance notes (audited on 2026-08-18 against SB3 `atari_wrappers.py`, Gymnasium `AtariPreprocessing`, ale-py v5 registration, and rlpyt):

- There are two standard lineages: **baselines** (OpenAI Baselines 2017 → SB3 → CleanRL, plus rlpyt, the basis of SPR/EfficientZero; uses episodic_life=true) and **Dopamine** (Dopamine → Gymnasium `AtariPreprocessing` → dqn_zoo; uses terminal_on_life_loss=False). This env matches their wrapper behavior: NOOP random ranges and placement, FIRE sequences, max-pooling inputs, sign clipping, direct ALE grayscale and episodic_life decisions. Resize behavior is selected independently as described in §4.3. Where the lineages differ, follow the one that actually uses that branch; for example, the episodic_life `lives > 0` guard follows baselines (§4.5).
- **v5 differs from Machado et al. 2018 recommendations in one respect**: Machado recommends the full 18-action set, while ale-py v5 defaults to `full_action_space=False` (minimal). This env's v5 presets follow ale-py (false).
- **NOOP 0 in v5 depends on lineage**: raw ale-py v5 has no NOOP starts (Dopamine/Machado lineage), whereas Gymnasium's `AtariPreprocessing` wrapper defaults to `noop_max=30`. Even v5 examples using standard Gymnasium preprocessing run with NOOP 30; check the comparison wrapper configuration.
- Classic `max_episode_frames=108000` differs by 8% from historical v4 (gym registration TimeLimit=100,000 frames). SB3 `AtariWrapper` itself has no limit, so 108,000 is used to match v5.
- Two known standard quirks are not followed: max-pooling when termination occurs midway through a skip window (standard implementations pool against zero/old frames; this env uses only executed frames, affecting only the single observation immediately after done), and rewards during soft-reset (SB3 discards them entirely; this env adds them to `game_score`, yielding a more accurate raw score).

Configuration contract notes:

- A single square `screen_size` follows standard preprocessing (84×84), rather than a technical limitation. Intentionally distorting the aspect ratio from 210×160 to 84×84 is conventional; letterboxing to preserve it would be nonstandard. If rectangular output becomes necessary, split into `screen_height`/`screen_width` as a compatible change confined to the env.
- **SDL audio on Windows requires the DirectSound backend.** ALE's `SoundSDL` uses legacy `SDL_OpenAudio(desired, obtained)` assuming AUDIO_U8, but this API with non-NULL `obtained` returns the hardware format **without format conversion**. Default WASAPI always returns float32/stereo, causing U8 samples to be interpreted as float32 and resulting in **near silence** (an upstream ALE v0.12.0 bug, measured with the sandbox beep test: WASAPI → silent at `format=0x8120`; directsound → normal at `format=0x8`). Therefore, **when `sound=true` and `SDL_AUDIODRIVER` is unset, AtariEnv automatically sets it to `directsound` before SDL initialization** (`EnsureSdlAudioDriverDefault`, once per process). Explicit environment settings are respected, allowing WASAPI testing through overrides. The proper upstream fix is passing `obtained=NULL` for SDL automatic conversion, a PR candidate. **SDL audio also assumes real-time operation at 60 emulator frames/s**; faster operation accumulates audio register queues and triggers pruning in `SoundSDL::processFragment`, producing distortion. EvalPanel runs at real speed with `app.online.eval_panel.fps = 15` × `frame_skip=4`. The TIA source itself is harsh lo-fi—for example, Space Invaders marching sounds are buzzes—and this is expected. Diagnostic modes in the sandbox (`C:/dev/ale-sandbox`) include `beep` for SDL output format/rate checks and `wav`/`wavnoop` for pure TIASound synthesis to WAV without SDL.
- `display_screen` is for **sandbox and one-off debugging** (assuming `num_envs=1` + `env.worker_type=SINGLE_THREAD`). SDL windows are created per ALEInterface instance (`ScreenSDL` creation in `OSystem.cxx`), so N lanes open N windows. SDL video/events are also not thread-safe; SDL calls from ThreadPool workers are unsupported. AtariView (§5) is the proper Runner spectator interface. The env emits one log.warn when `display_screen=true`. It does not restrict windows to lane 0, because identifying the lane would require name parsing, violating the `CONTEXT.md` rule against using Env names to determine behavior.

### 4.3 Observations and Preprocessing Chain

Observations contain only the grid key: `TensorSpec{ Grid, {1, S, S}, kUInt8, num_classes=0, min=0, max=255 }`. As continuous uint8 data, they are automatically converted to float with /255 at the NN boundary (`NetworkBoundaryPreprocessor::Format`). No vector / action_mask keys are emitted.

```
Step(action_index):
  a = action_set[action_index]
  reward_raw = Σ ale.act(a)                         # sticky は ALE 内で毎フレーム判定
      （当該Step内でrolling 2-slotに画面を取得し、real game overだけ早期終了）
  frame = max_pool ? 当該Stepで実行できた最後の最大2フレームのmax : 最終フレーム
  grid  = resizer.Resize(frame)                       # area 補間 → round/clamp → uint8 [1,S,S]
```

Preprocessing uses the functions and `GrayscaleResizer` in `AtariPreprocess` (a named namespace, independent of ALE). Synthetic inputs and fixed reference images validate the results.

- `PixelwiseMax(a, b, out)` computes the elementwise maximum of two 210×160 grayscale images.
- `GrayscaleResizer(src_h, src_w, S, mode).Resize(src)`: `mode` is the `atari::ResizeMode` (`AdaptiveAverage` / `PixelArea`) converted from a string when the configuration is read. Each Env owns the resizer's settings and weights. Both Reset and Step call `Resize(src)` on the CPU, then transfer the observation to the configured device.
- `pixel_area` allocates its workspace at construction and reuses it across Resize calls. Do not call Resize concurrently on the same resizer. Each AtariEnv owns its resizer, and Reset/Step for that Env run serially. Each output Tensor retains independent ownership.
- `adaptive_average` preserves float32 `interpolate(mode=area)` followed by `round().clamp(0,255).to(kUInt8)`. Integer-window adaptive averaging can differ from OpenCV INTER_AREA for fractional ratios.
- `pixel_area` averages the source pixels by their overlap with each output region. Axis weights are prepared once at construction. Horizontal and vertical accumulation has no intermediate integer rounding; the final result uses ties-to-even rounding and returns uint8 `[1,S,S]`. Square S=1..160 is supported; enlargement is rejected. This does not reproduce the rounding of every OpenCV execution path.

The default is `AtariEnv.resize_mode ?= adaptive_average`. Add `run.@pixel_area` to the Run selection chain to use `run.@pixel_area : AtariEnv.resize_mode = pixel_area`. An explicit `run.eval.[tag].env.resize_mode` overrides the common value for that evaluation and an EvalPanel using the same tag. Effective dumps and one verbose construction log per Env record the mode. The default info view hides these construction messages; verbose output and file logs retain each Env record. Unknown or empty modes and invalid sizes fail at construction, identifying the key, supplied value and expected values.

### 4.4 Actions

- Defaults to `getMinimalActionSet()`, obtained after ROM loading. `full_action_space=true` selects `getLegalActionSet()` (always 18).
- The action passed to `Step(action)` is an **index into the selected set**, not an ALE Action enum value.
- `ActionSpec.value_labels` uses action names from `ale::action_to_string` (NOOP/FIRE/RIGHT/LEFT/...).
- ALE has no per-step legal-action set: all actions are always accepted, and ineffective actions behave as no-ops.

### 4.5 Rewards and Termination

- A life is lost when the remaining count at the end of frame skip is lower than on the previous step. Count a game-over step only if exactly one life remained before it. Exclude auxiliary NOOP and reset FIRE actions.
- Only on a life-loss step, add the mode-specific value to the raw reward for `reward.mode=raw` or to its sign for `clip`. `clip` bounds the result to −1 through 1. Training and evaluation use the same calculation. The Env accumulates raw score and finalizes it as `game_score` on actual game over or truncation (see `CONTEXT.md` for raw score versus training reward). The prefix is `game_` instead of `episode_` because `episodic_life=true` separates RL episode boundaries (individual lives) from score finalization (one game).
- `done = ale.game_over(false)` is a pure terminal condition because ALE truncation is disabled. Only real game over ends the skip window early.
- `truncated` means `ale.getEpisodeFrameNumber()` has reached `max_episode_frames`, with done taking precedence. There is no separate frame counter; NOOP/FIRE during Reset also count as ALE frames.
- With `episodic_life=true`, compare lives once after completing the skip window and return done=true for **life loss with remaining lives > 0**. The `lives > 0` guard comes from baselines and matches SB3 / CleanRL / rlpyt. Qbert-like games report lives=0 several frames before game over; without this guard, a false life-loss done would occur just before real termination. Gymnasium `AtariPreprocessing` lacks the guard, but defaults to `terminal_on_life_loss=False`, so the branch is effectively unused; every lineage that actually uses episodic_life=true includes the guard. Remaining repetitions and rewards after life loss belong to the same Step. After finalizing the training observation, RGB, and aux, Step advances one NOOP frame. Its reward is added to game_score and, if nonzero, updates last_reward_steps. The training transition that Step returns is finalized before the auxiliary NOOP. If this NOOP causes real game over, completion values are finalized within the same Step. `Reset()` within the same Batch Step performs a **soft-reset** unless real game over occurred: no `ale.reset_game()`, retaining game_score and ALE episode frames. **If `fire_reset=true`, follow with the FIRE sequence (§4.5.1)**, which takes two frames, adds its rewards to game_score, and updates last_reward_steps if they are nonzero. In Breakout-like games, losing a life removes the ball until FIRE is pressed; without this sequence, rewardless steps continue until the agent selects FIRE itself. This matches standard wrappers placing `FireResetEnv` outside `EpisodicLifeEnv`, thus applying FIRE after life-loss resets too. `noop_max` is not applied during soft-reset; its `NoopResetEnv` equivalent affects real resets only. BatchEnv's contract of resetting terminal lanes inside Step and this soft-reset jointly support life-based learning episodes and real-game-based metrics. `game_score` / `game_steps` / `game_frames` finalize only at real game over / truncation. Configured `eval1` / `eval2` and EvalPanel's `eval_panel` explicitly set `env.episodic_life=false`, aligning evaluation-session episode boundaries with real game over / truncation.

#### 4.5.1 FIRE Sequence (`fire_reset`)

With `fire_reset=true`, Reset performs these two actions in order, matching stable-baselines3 `FireResetEnv` (`step(1)` followed by `step(2)`):

1. `PLAYER_A_FIRE`
2. **The third action in the action set** (index 2)

After each, call `reset_game()` if game over has occurred. The second action accommodates games that do not start with FIRE alone; it is **selected by index regardless of meaning** (RIGHT in Breakout, UP in Seaquest).

Two applicability conditions correspond to upstream `assert` checks:

- The action set contains at least three elements.
- Action-set index 1 is `PLAYER_A_FIRE`.

ALE action sets follow `Action` enum order (NOOP=0, FIRE=1, UP=2, RIGHT=3, ...), so games containing FIRE always have it at index 1. Games failing these conditions, such as Freeway's minimal set without FIRE, **receive no actions**. This is equivalent to upstream applying the wrapper only when `if "FIRE" in get_action_meanings()` holds.

**This safeguard does not work with `full_action_space=true`.** All games then have the fixed 18 actions including FIRE, so Reset applies the FIRE sequence even to games that do not normally use FIRE. Understand this side effect before enabling both `full_action_space` and `fire_reset`.

The sequence is called from hard-reset (at the end of `ApplyResetActions()`, after the `noop_max` draw) and soft-reset (§4.5). Reward handling differs: hard-reset discards it by zeroing `game_score` immediately afterward; soft-reset adds it to `game_score` because the game continues.

### 4.6 Seeds and Reproducibility

- Pass the uint64 lane seed from `SeedMaker::MakeIndexedSeed(i)` to ALE using `setInt("random_seed", static_cast<int>(seed & 0x7FFFFFFF))`, mapping to a nonnegative range that avoids the -1 auto sentinel. Set it before loading the ROM.
- Env randomness (only the noop_max count draw) uses `RandomHolder` initialized with the lane seed, separately from ALE's internal sticky-action RNG.
- Reproducibility contract: same seed + same action sequence → identical observation, reward, and termination sequences, including sticky actions and NoOp resets.

### 4.7 Env Accessors (Module Interface)

| API | Key | Finalization time | Value |
|---|---|---|---|
| Step result.GetScalar | `game_score` / `game_steps` / `game_frames` | Ordinary Step: intermediate value; life-only termination: NaN; real game over/truncation: finalized | Total raw reward, number of Env Steps, ALE frame number |
| Step result.GetScalar | `last_reward_steps` / `since_reward_steps` | Same availability as `game_steps`. At the end of a real game, includes the auxiliary NOOP's reward | Step count at the last nonzero raw reward, and the number of steps since then |
| Step result.GetScalar | `life_loss_count` | Same availability as `game_steps` | Count of steps losing a life since game start. A life-only termination returns NaN and carries the count into the next episode |
| Step result.GetScalar | `game_score.ge.[N]` / `hns57` / `hns49` | Same availability as game_score | Threshold comparison or HNS reference-table calculation; N is a float and may be negative |
| Step result.GetScalar | `ram_metric.[n]` | Ordinary Step: intermediate value; real termination: finalized | NaN for life-only termination, for a current game without n, and before the first reach. Unknown if no game uses the number |
| Step result.GetScalar | `lives` | Every Step, before auxiliary NOOP | Lives corresponding to the returned transition |
| Env.GetScalar | `lives` | Always | Current ALE lives; the game-statistics keys above are unknown |
| Env.GetTensor | `rgb_frame` | Always | Current screen; View uses the Step result's aux.rgb_frame |

Step results retain values from their creation and remain unchanged after Reset or notification. The env itself does not carry completion values forward and treats the transferred statistics keys as unknown. The result's `lives` is from before the auxiliary NOOP; the env's `lives` is the current ALE value.

Batch aggregation (prefixes such as `mean.`) and NaN handling follow common wrapper conventions. `GetConfigData()` returns effective configuration, dumped to the Run's `config/env.*.txt`.

If raw rewards sum to a nonzero value in a Step window, `last_reward_steps` updates to the step number including that Step. A post-life NOOP and the FIRE sequence on soft reset use the number of Steps completed so far. Exclude NOOP and FIRE sequences after hard reset. With no reward, `last_reward_steps` is 0 and `since_reward_steps = game_steps - last_reward_steps` equals the game length. Per-game records include both values. Graphs show `since_reward_steps`. Configure individual Evaluation Trace columns for `since_reward_steps` and `life_loss_count`.

**Use common episode length for graphs.** Read the cross-Env episode length ([140_observability.en.md](140_observability.en.md) §7.2) in place of separate `game_steps` and `game_frames` graphs. Atari records `[greedy_single]` evaluation under `21_eval/13_greedy_single_ep_steps` and `14_greedy_single_ep_steps_max`. During training with `episodic_life=true`, losing each life ends an episode, so the common length covers a single life. Read `game_steps` in the per-game record (`42_env/episode`) for the entire game.

**Verbose game completion log.** `Game over.` or `Game truncated by max_episode_frames.` is followed by `game_score=...`, `game_steps=...`, `game_frames=...`, `episode_count=...`, `last_reward_steps=...`, `since_reward_steps=...` and `life_loss_count=...`. When RAM values are available for display, append ` ram_metric: room_last=1 ...` in numerical order. Omit zero counts and values before the first visit, but include reached values even when zero. The prefix is the lane name (e.g. `env.[train].[0]:` or `env.[EvalPanel].[0]:`). The Run log always retains these lines. `app.log_panel.level` filters only LogPanel. EvalPanel games without metrics or trace can also be followed here with millisecond timestamps.

**Watch the aggregation denominator.** Game-level keys return NaN for life-only termination, so only real game over/truncation contributes at episode_end; batch aggregation excludes NaNs from its denominator (`src/core/base/src/util.cpp`; if all envs are NaN, the result is NaN). Thus, the denominator of `mean.game_score` is **the number of envs that actually finished a game at that step**, not num_envs. It averages multiple games only when multiple envs finish simultaneously. The simultaneous-completion rate is λ = num_envs / mean game length. In Breakout (128 envs / about 1,900 steps, λ ≈ 0.07), measurements showed 97% single completions, so the `mean.` series is effectively a sequence of individual game scores. Shorter games experience more averaging and flattened peaks; compare games with `max.` alongside it. Only `lives` is always finalized, so its denominator is num_envs and it is a true batch mean.

`game_score.ge.[N]` is a 0/1 metric sharing this denominator with `game_score`. Its `mean.` is the fraction of envs finishing at that step whose scores were at least N. Window averaging yields a **per-game proportion**, rather than a per-firing-event proportion, avoiding both the flattening of `mean.` and saturation of `max.` when inspecting threshold-crossing frequency: `mean.` flattens the ends of a bimodal distribution, while `max.` saturates as evaluation-session episode count increases. Game-dependent thresholds, such as one Breakout screen = 432, are key parameters rather than entries in the HNS tables of §4.8. This allows multiple simultaneous thresholds in one Run and reflects that thresholds are analytical criteria, not physical game constants.

#### Episode numbers and life-loss logs

Each lane counts every returned termination or truncation once. In VERBOSE logs, the first completion has `episode_count=1`. With `episodic_life=true`, a life loss followed by continued play records `Life lost.`. Game over, including during the extra NOOP, records one game completion. Truncation records the frame limit. Match the training Env name and this count to the Learner's `source_lane` and `episode_count`. RAM metrics follow the episode number.

### 4.8 Human-Normalized Score (HNS)

This metric normalizes raw score relative to human players. It makes achievement intuitive even for one game (100 = human) and supports aggregation across games. The formula matches reference implementations (DeepMind `dqn_zoo`, Dopamine, IQN, Agent57); **the denominator is not made absolute**:

```
hns = 100 * (game_score - random) / (human - random)
```

**Maintain two reference tables and always expose both.** Values differ materially even for the same game, so mixing them invalidates literature comparisons:

| Key | Table | Source | Game count |
|---|---|---|---|
| `hns57` | 57-game table | Wang et al. 2016 (Dueling) lineage; identical to `_ATARI_DATA` in DeepMind `dqn_zoo/atari_data.py` | 57 |
| `hns49` | 49-game table | Mnih et al. 2015 (Nature), Extended Data Table 2 | 49 |

For example, Pong's human baseline is 14.6 in the 57-game table and 9.3 in the 49-game table. The same raw score of +7 yields HNS 78.5% versus 92.3%. Breakout uses 30.5 / 31.8. Rainbow, IQN, Agent57, and BBF all use the 57-game table, so use `hns57` for modern-paper comparisons. Use `hns49` when comparing with Nature DQN figures, such as Breakout 401.2 = 1327.2%.

Contract:

- Availability and timing match the Step result's `game_score`: ordinary Steps provide provisional values before NOOP, life-only termination returns NaN, and real game over/truncation provides finalized values.
- **Games absent from the reference table return NaN**, not `std::nullopt`, because `nullopt` terminates aggregation for the entire batch in `DiscreteBatchEnvBase`. ALE has 104 games, while the standard tables cover only 57 / 49. The eight games appearing only in the 57-game table—berzerk / defender / phoenix / pitfall / skiing / solaris / surround / yars_revenge—return NaN for `hns49`.
- Input is raw score, not reward-clipped training reward.
- The 49-game table was checked against the "Normalized DQN (% Human)" column of Extended Data Table 2 (`[atari][hns]` in `AtariEnv_test.cpp`).

The env does not expose CHNS (capped HNS, Agent57) or human gap (IQN Table 1, `gap = min(max(1 - HNS, 0), 1)`). They satisfy `gap = 1 - CHNS` and saturate in single-game time series, becoming uninformative (Breakout stays at 100% / 0). Capping is useful for suppressing outliers when aggregating games, so these are derived from HNS in postprocessing.

### 4.9 RAM Metrics

`AtariEnv.ram_metric.[game].[label] = <0x80..0xFF> <reducer>` declares a RAM bus address and a meaningful name, and `.metrics = 1:label 2:label ...` for the same game binds them to generic numbers. Declarations for all games are validated before the ROM is loaded. Definitions without a number are retained as RAM knowledge but are not evaluated. Overrides of eval envs through `run.eval.[tag].env.ram_metric.*` are not read. Lines written that way stop the Run at startup as unread configuration keys.

Game names are limited to lowercase snake_case, and an empty `.metrics` line fails fast. Accepted definitions and `.metrics` lines, including definitions without numbers, are recorded in the Module Config's effective configuration.
In an eval env's configuration dump (such as `config/env.eval.txt`), they appear in the form `run.eval.[tag].env.ram_metric.*`. This is a record of effective values; writing the same form as input does not override anything. Lines written that way stop the Run at startup as unread configuration keys.

There are 12 reducers. Aggregation uses one real game as its unit, continues across episodic-life soft resets, and restarts at each `reset_game()`.

| Reducer | Value |
|---|---|
| `max_seen` / `min_seen` / `distinct_seen` / `last_seen` | Maximum, minimum, and number of distinct values, each including the first value, and the last value read |
| `inc_count` / `dec_count` / `reach_count:N` | Number of increases and decreases from the previous frame, and number of times the value entered N |
| `bit_rise_count:MASK` / `bit_fall_count:MASK` | Number of bits within the mask that went 0→1 and 1→0 |
| `change_count:A:B` | Number of changes from A in the previous frame to B. A and B must be different values |
| `stay_steps:N` | Number of Steps whose last frame had the value N |
| `first_seen_steps:N` | Step count when N was first read. 0 if the initial value is N; NaN if it is never read |

N, A, and B are decimal values from 0 to 255. Transition counts compare each frame with the previous one. First reach returns the Step's number inside a Step, and the number of Steps completed so far for a NOOP or FIRE outside a Step. Stays do not count frames outside Steps.

Counting and stay reducers accept at most one `when <0x80..0xFF> <comparison> <0..255>`. Comparisons are `==`, `!=`, `<`, `<=`, `>`, and `>=`. Counts check the condition at the frame where the transition was read, and stays check it at the Step's last frame.

`distinct_seen` ranges from 1 to 256; a game whose value never moved from its starting value gives 1. The two bit reducers start at 0, do not count bits already 1 at the start, and add 2 when two bits change in the same frame. The mask is given either as a decimal of digits only from 1 to 255 (leading zeros allowed) or as `0x` with two hex digits (`0x01` to `0xFF`, case-insensitive); 0, out-of-range values, and any other form fail fast when the configuration is read. The meaning of each bit belongs to the consumer's RAM definition. When `distinct_seen` is used for Montezuma's room number, the same room numbers recur across levels, so rooms on different levels are not distinguished.

The Step result's `ram_metric.[n]` returns an ordinary-Step snapshot or a finalized real-game completion value, and NaN for life-only termination. If any game uses n, it is a known key, so NaN is returned even when the current game has no n. Numbers keep a broad meaning shared across all games: 1 = stage clears, 2 = boss kills, 3 = boss hits. Games to which a meaning does not apply get no number. Number 4 has no common meaning and is used for game-specific counters; do not compare its columns across games. Numbers 5 and above likewise have no common meaning. The bundled `Atari.txt` places scalar tags only for 1 to 4, so read 5 and above from the trace and the `Game over` log line. The trace uses `@episode_end`, and the scalar's `mean.` takes values only from completed lanes. For games without numbers, the trace is `null` and no scalar row is emitted. Look up the concrete label of each number in the Run's `config/config_data.txt`.

| Game | Numbered definitions | Unnumbered reference definitions |
|---|---|---|
| kung_fu_master | `1:floor_clear` = `0x9F inc_count`, `2:boss_kill` = `0xCC reach_count:0`, `3:boss_hit` = `0xCC dec_count`, `4:player_hp_dec` = `0xCB dec_count` | `floor_max` = `0x9F max_seen`, `boss_hp_min` = `0xCC min_seen` |
| qbert | `1:round_clear` = `0xE3 inc_count` | `side_color` = `0x82 min_seen` |
| phoenix | `1:wave_clear` = `0xCA inc_count`, `2:boss_kill` = `0xFC inc_count` | None |
| breakout | `1:wall_clear` = `0x9E inc_count` | `score_ge600` = `0xCC reach_count:6` |
| beam_rider | `1:sector_clear` = `0x80 inc_count`, `2:boss_kill` = `0x94 reach_count:141`, `4:torpedo_fired` = `0xD3 dec_count` | None |
| freeway | `4:car_hit` = `0xEA reach_count:91` | None |
| montezuma_revenge | `1:room_max` = `0x83 max_seen`, `2:rooms_visited` = `0x83 distinct_seen`, `3:key_get` = `0xC1 bit_rise_count:30`, `4:sword_kill` = `0xC1 bit_fall_count:32`, `5:sword_get` = `0xC1 bit_rise_count:32`, `6:door_open` = `0xC1 bit_fall_count:30`, `7:lives_lost` = `0xBA dec_count`, `8:torch_get` = `0xC1 bit_rise_count:128`, `9:amulet_get` = `0xC1 bit_rise_count:1`, `10:sword2_get` = `0xC1 bit_rise_count:64`, `11:sword2_kill` = `0xC1 bit_fall_count:64`, `12:lives_gain` = `0xBA inc_count`, `13:level_max` = `0xB9 max_seen`, `100:room00_in` to `123:room23_in` = `0x83 reach_count:0` to `0x83 reach_count:23` | `x_min` = `0xAA min_seen`, `room_up` = `0x83 inc_count` |

kung_fu_master's number 4, `player_hp_dec`, is the number of frames in which the player's health (`0xCB`, 39 when full) decreased, used as a rough measure of damage taken. While remaining health is converted into points at a floor exit, it also decreases by one unit every four frames, so games with `floor_clear` of 1 or more include that conversion. To compare damage alone, compare games with `floor_clear` of 0.

Montezuma's stays and events are read from the following numbers. N is the room number from 0 to 23.

| Number | Label and value |
|---|---|
| 14, 15 | `room_last` and `x_last`. The last room and x coordinate read |
| 200+N | `roomNN_stay`. Number of Steps completed in that room |
| 300+N | `roomNN_lost`. Number of times remaining lives decreased in that room |
| 400+N | `roomNN_kill`. Number of times sword bit 32 dropped in that room |
| 500+N | `roomNN_first`. Step count when that room was first read |
| 600 to 602 | `room22_from14`, `room22_from21`, `room22_from23`. Number of times room 22 was entered from the upper ladder (room 14), the left (room 21), and the right (room 23) (`0x83 change_count:14:22` and so on) |
| 603 | `room21_from22`. Number of times room 22 was exited to the left (room 21) (`0x83 change_count:22:21`) |

For the last life of a game ending in game over, use `room_last` to locate the loss because the address for remaining lives does not decrease. Append `run.@montezuma_columns` to the Run profile for current `room` and `x` columns in Evaluation Trace.

For games with numbered definitions, Reset and Step auxiliary data carry one float32 Tensor named `ram_metric`, and its element labels are declared in `EnvSpec.aux_spec` in number order. Elements omitted from display by the same rules as the completion log are NaN. The Evaluation Trace INFO dump outputs non-NaN elements as `step_result.aux.ram_metric.<label>=value`. Read complete aggregate values from `ram_metric.[n]`.

montezuma_revenge has no stage boundaries, so number 1 uses the highest room number reached. It is a room number, not a count, and the starting room is 1, so a game that went nowhere also gives 1. Room numbers tend to grow as play advances, but the room left of the start is 0, so read progress only from increases of the maximum. There is no boss, so 2 and 3 also leave the common meanings. Number 2, `rooms_visited`, is the number of rooms visited, including the starting room, so a game that went nowhere gives 1. Moving back and forth between rooms does not increase it, but a game that entered room 0 through the left door and a game that entered room 2 through the right door both give 2. `room_up` is the number of times the room number increased; it also increases when moving back and forth, so it has no number. `x_min` is the minimum x coordinate: the start is 77 and the key in room 1 is near x=12. Entering another room switches to that room's coordinates, so it can be read as progress toward the key only while in room 1.

Entries 3–6 track inventory. `0xC1` holds inventory bits. A key uses 2 and the sword in room 6 uses 32 (OC_Atari annotations give keys 2, 4, 8 and 16 and swords 32 and 64). Entry 3, `key_get`, counts key bits (mask 30) rising from 0 to 1 as pickups. Entry 6, `door_open`, counts those bits falling from 1 to 0 as keys used at doors. Entry 5, `sword_get`, counts sword bit 32 rising from 0 to 1 as pickups. Entry 4, `sword_kill`, counts the reverse as enemies defeated. Defeating an enemy consumes the sword and awards 2,000 or 3,000 points depending on the enemy. Points through room 14 (100 per key, 300 per door, 100 per sword and defeated enemies) are explained by `key_get`, `door_open`, `sword_get` and `sword_kill`. Counting each bit separately handles simultaneous possession of keys and swords. Sword bit 64 is excluded. Entry 7, `lives_lost`, counts decreases in remaining lives (`0xBA`, initially 5). A game ending in game over gives 5 (no decrease on losing the final life). Remaining lives are also graphed via `30_lives_mean`, so read 7 in trace and log lines like 5 and 6.

Entries 8–13 cover situations not yet reached. Entry 8, `torch_get`, counts torch pickups (inventory bit 128). A torch reveals walls, floors, ladders and enemies in dark rooms. Setting the bit changed rendering in testing, but actual pickup was not verified. Entry 9, `amulet_get` (bit 1), and 10–11, `sword2_get` and `sword2_kill` (bit 64 rising and falling), come from unverified OC_Atari annotations. Entry 12, `lives_gain`, counts gains in remaining lives and stayed at 0 across 60 random games with 300 lives lost. Entry 13, `level_max`, is the maximum of `0xB9` and stayed at 0 throughout level 1. Whether `0xB9` represents the level is unverified. Read all of these in trace and log lines.

Entries 100–123 count entries into room N (0–23) at index 100 plus the room number. Read 114 for room 14. `reach_count` excludes the starting value, so starting room 1 counts only on reentry from another room. Returning to the same room after losing a life leaves the room number unchanged and does not count. Moving back and forth counts each entry. Identical room numbers across levels are combined. These counters also show room 0 and backtracking, which entry 1's `room_max` misses. The supplied `Atari.txt` places 100–123 only in trace columns and defines no scalar tags for them.

See [RFD0082](../memo/done/0082_atari_ram_progress_metrics_10rfd.md), [ADR 0046](../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md), and [ADR 0104](../adr/0104-atari-ram-metrics-add-step-unit-reducers-conditions-and-absent-values.md) for the background of RAM definitions and aggregation. The auxiliary data declaration follows [ADR 0105](../adr/0105-aux-data-element-labels-are-declared-in-envspec.md).

## 5. AtariView

Uses `ViewBase<AtariData, AtariPanel>`, the same structure as ImageClsView. `GetTargetClassId() == "AtariEnv"`.

### 5.1 Display Contents

- **Primary display: raw RGB screen**, 210×160, from `rgb_frame` in `event.step_result->GetAuxDataList(0)`. Main view for human spectating and debugging.
- **Secondary display: preprocessed observation**, S×S grayscale, using lane 0 grid from TrainEvent's step_result. Shows what the agent sees and helps detect resize/max-pooling errors by comparison with the raw screen.
- **The default is the raw RGB screen (color) only**. Middle-click cycles through raw image only → agent image (preprocessed observation) only → both → raw image only. Clicking the canvas, text overlay, or Panel advances exactly one mode and immediately redraws, including while paused.
- A single image is centered using the full canvas. When both are shown, RGB occupies the left two-thirds and the preprocessed observation the right one-third. Preserve the existing margins and integer scaling with GL_NEAREST for pixel-art clarity. Areas without image data retain the background color.
- Each Panel retains its own display mode across data updates and episode changes. Recreating the Panel restores the default.
- **Overlay (text line)** displays game_score (provisional cumulative raw score), lives, in-game step and frame, previous action name (value_label) and reward returned by the previous Step. If auxiliary data provides RAM values, append them to `RAM:` in numerical order. Omit zero counts and values before the first visit.

### 5.2 Data Path and Constraints

- Display is **fixed to lane 0**. All lanes share the same game and configuration, so one representative lane suffices for behavior inspection; a lane-selection UI is a future extension.
- The env obtains RGB through `getScreenRGB` each Step and retains its Tensor reference in the Step result aux (`retain_rgb_frame`, default true). Retention costs about 100 KB memcpy/step/lane, taking tens of microseconds. Set false for headless operation or performance measurements.
- Updates follow the standard View contract: `UIDataStore`, default `force_update_interval_ms=200`, approximately 5 Hz. Rendering does not occur on every TrainEvent.
- **Rendering uses wxGLCanvas**, reusing the existing GL pane pattern from HeatMapPanel / Conv2dPanel: two textures and GL_NEAREST integer scaling. The rationale is consistency with existing patterns and preparation for a future smooth spectator mode (shorter update intervals for 30–60 fps, a practical SDL-window alternative), **not performance**. At the default 5 Hz and 210×160 size, GDI (wxBitmap-style rendering) has been confirmed not to pose a structural performance problem. wx draws the text overlay. Smooth spectator mode itself, including configurable intervals, is outside this specification and remains a future extension.
- Independent of the SDL spectator window (`display_screen`); both may be used together. View integrates into Runner panes; SDL provides native ALE display with audio.

## 6. Build Integration

- Three-valued cache variable `ANET_ENABLE_ATARI` = `AUTO` (default) / `ON` / `OFF`. AUTO checks `ALE_ROOT` and the existence of `src/ale/ale_interface.hpp`. ON with missing prerequisites produces a configure error. Log the decision at STATUS.
- Only when enabled: `add_subdirectory(src/env/atari)`, link `AtariEnv` to runner and define `ANET_HAS_ATARI`, then call `InitAtari()` under `#ifdef ANET_HAS_ATARI` in `RunnerApp.cpp`.
- Select ale.lib using `$<IF:$<CONFIG:Debug>,Debug,Release>`; RelWithDebInfo uses Release, matching IDL/CRT.
- Tests build with the module. Ordinary ROM-dependent cases use Catch2 `SKIP()` if `ATARI_ROM_DIR` cannot be resolved. Mandatory RFD0097 acceptance cases tagged `[rfd0097_atari]` use `REQUIRE` to check Asterix ROM availability; an unresolved ROM is neither a pass nor a skip. Preprocessing golden tests always run.

### 6.1 Tests and Extension Checks

After changing life-loss rewards, follow the [RFD0221 validation procedure](../../src/core/base/testdata/rfd0221/README.md) to check configuration differences across seven environments, training and evaluation counts, and Evaluation Trace columns.

For resize changes, follow the [RFD0099 validation procedure](../../src/core/base/testdata/rfd0099/README.md). Each of 24 fixed images must have absolute error at most 1 and at least 99.9% exact pixels. Preserve the default learning-series checksum. Performance acceptance requires a median speed ratio of at least 0.98 at 84×84 with 64 envs; defer judgment if baseline-versus-baseline controls do not stay within 1%.

When changing RAM definition numbers or reducers, check the ROM-independent and ROM-dependent tests in the [RFD0082 validation instructions](../../src/core/base/testdata/rfd0082/README.md). Unnumbered definitions are only validated and do not appear in AuxData, logs, or `GetScalar`. The per-group alignment of RAM metrics and the protocol preset values in the shipped `Atari.txt` are checked by `[shipped_config][atari]` in anet-core-base-test (`config_baseline_test.cpp`).

## 7. Related Documents

- [Environments](120_environments.en.md) — Common Env contract and extension checklist (§8)
- ADR 0025 / ADR 0026 — Adoption decisions
- `docs/memo/0051_atari_ale_env_10rfd.md` — Implementation plan (PH1 scope and acceptance criteria)
- `reports/survey/atari_env_survey_2026-08-13.md` — ALE survey (protocols and benchmark trends)
- `CONTEXT.md` — Terminology (sticky actions / flavor / raw score / protocol preset)

Transition observations, RGB, and aux are created before the auxiliary NOOP after life loss. If the NOOP ends the game, the Step result's finalized game values include its score and frames, but the returned reward/next_state/RGB/lives are not replaced. AtariView displays the result's rgb_frame, avoiding a shift to the screen after automatic Reset. Results are independent of later Steps and Resets, and the env carries no completion values forward. See [RFD0097 validation](../../src/core/base/testdata/rfd0097/README.md) for Asterix RAM acceptance conditions and public-API tests.
