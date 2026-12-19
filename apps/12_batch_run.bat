@echo off
title %~nx0

cd /d "%~dp0runner"
for %%I in ("%~dp0..\data\workspaces") do SET "DATA_WORKSPACES=%%~fI"

SET "QUEUE=mz_r1kl"
if not "%~1"=="" SET "QUEUE=%~1"
if /I "%QUEUE%"=="ll_rnd" goto :skipwait

REM 2026-11-01: DropMerge x TempoRL phase 1 (q47). From scratch to 100M with the main-line recipe (B256/RR1),
REM TempoRL sep-merge first, then the TempoRL-off control, each followed by its eval-only run.
REM Every run carries the Greedy sessions [greedy] (53_evalg, full) and [greedy_single] (54_evalgs, decide every step).
REM 2026-11-01 evening: 47a/47b are done and skipped. 47c repeats the 47b control with seed 2 to 50M to measure the
REM run-to-run spread (47b ran 12-20% below the old-build runs; the 10/15 and 11/01 exes learn identically).
REM 47c uses the exact exe of 47b (11/01 01:31), not the current build.
REM 2026-11-02 night: 47c is done and skipped. 47b and 47c (new build) both ran below the old-build runs from 30M on,
REM although the 10/15 and 11/01 exes learn identically in deterministic mode. Two checks, 50M each:
REM   47d: the 10/15 exe with the resolved config of 40_s2 (old keys), seed 1, rerun on today's machine.
REM   47e: the 47b recipe with the UQE epsilon ladder at the old effective value (1e-4 on all lanes; RFD0101 D14 made it 0).
REM Queue order (>= 16 h): 47d, 47f (TempoRL auxiliary-only, RFD0104), 47e, 47g (control seed 3, spread of the new build).
REM 2026-11-02 morning: 47d (10/15 exe, run today) came back in the old-build band, so 47f was stopped at about 10M and the
REM queue now starts with the long deterministic pair: the 10/15 exe and the 11/01 exe on the regression-hunt configs
REM (backend deterministic, evals off, seed 1, the new exe with the UQE epsilon ladder at 1e-4) to 30M each, into the
REM regression-hunt runs folder. A watcher stops rg_e7L at the first learning series that differs from rg_e0L.
REM Then 47e, 47g and 47f (from scratch).
REM 2026-11-04: the deterministic pair is done. Queue: 47f and its eval-only, 47h (auxiliary-only, seed 2) and its eval-only, 47g, 47e.

:waitprev
tasklist /FI "IMAGENAME eq AnetRLRunner*" 2>nul | find /I "AnetRLRunner" >nul
if not errorlevel 1 (
  ping -n 31 127.0.0.1 >nul
  goto :waitprev
)
REM Another bat may start its next stage within a second; confirm that no runner appears for 15 s.
ping -n 16 127.0.0.1 >nul
tasklist /FI "IMAGENAME eq AnetRLRunner*" 2>nul | find /I "AnetRLRunner" >nul
if not errorlevel 1 goto :waitprev

:skipwait
SET "BUILD=Release"
SET "SRC_EXE=%~dp0..\.scratch\dm-regression-20261101\bin\AnetRLRunner_ab12_20261101.exe"
if not exist "%SRC_EXE%" goto :no_exe
copy /Y "%SRC_EXE%" "bin\%BUILD%\AnetRLRunner_ab12.exe" >nul
if errorlevel 1 goto :no_exe
if not exist "bin\%BUILD%\AnetRLRunner_ab12.exe" goto :no_exe

SET RUNNER="bin\%BUILD%\AnetRLRunner_ab12.exe"
REM 47d runs the 10/15 exe on the resolved config dump of 40_s2 (the old exe does not read the current config files).
SET "OLD_EXE_SRC=%~dp0..\.scratch\prd093\before\apps\runner\bin\Release\AnetRLRunner.exe"
if not exist "%OLD_EXE_SRC%" goto :no_exe
copy /Y "%OLD_EXE_SRC%" "bin\%BUILD%\AnetRLRunner_ab12old.exe" >nul
if errorlevel 1 goto :no_exe
SET RUNNER_OLD="bin\%BUILD%\AnetRLRunner_ab12old.exe"
SET "CFG_OLD=%~dp0..\.scratch\dm-regression-20261101\cfg_old.txt"
if not exist "%CFG_OLD%" goto :no_exe
for %%i in ("%~dp0..\.scratch\dm-regression-20261101") do SET "RG=%%~fi"
SET "CFG_NEW=%RG%\cfg_new.txt"
if not exist "%CFG_NEW%" goto :no_exe

SET /A SUCCEEDED_RUNS=0
SET /A FAILED_RUNS=0
SET "RUN_EXIT_CODE=0"

SET "BASE=run.$=run.@iqn32_stratified"
SET "SKBASE=run.$=run.@iqn32_stratified>run.@skip"
SET "BATCH=app.$=app.batchrun>P1"
SET "B100M=app.batchrun.exp_exit_step=100000000"
SET "B50M=app.batchrun.exp_exit_step=50000000"
SET "MUNCH=A3.learner.munchausen.enabled=true A3.learner.use_double_dqn=false"
SET "NZGMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>metrics.scalar.@munchausen>M1>M2>metrics.scalar.@noisy>metrics.scalar.@gradnoise>metrics.scalar.@attention"
SET "SKMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>metrics.scalar.@munchausen>M1>M2>metrics.scalar.@noisy>metrics.scalar.@gradnoise>metrics.scalar.@attention>metrics.scalar.@skip"
SET "MERGE=DefaultDQNAgent.learner.skip.feature_gradient=merge"
SET "MTAU3=A3.learner.munchausen.entropy_tau=0.03 A3.learner.munchausen.clip_value_min=-1"
SET "GEV=run.eval.[eval_target_greedy].actor=eval_panel run.eval.[eval_target_greedy].eval_batch_size=1 run.eval.[eval_target_greedy].eval_episodes=1 run.eval_schedule.[eval_target_greedy].interval=200 run.eval_schedule.[eval_target_greedy].use_background=true"
SET "GMET="M2.[21_eval/11_greedy_reward]=mean.episode_return $runner @session_end $eval.[eval_target_greedy]" "M2.[21_eval/13_greedy_reward_ema]=mean.episode_return $runner @session_end $eval.[eval_target_greedy] $ema ema_alpha:0.02" "M2.[21_eval/15_greedy_ep_steps]=$runner mean.episode_steps @session_end $eval.[eval_target_greedy]" "M2.[53_eval3/00_ep_step_mean_ema]=$eval.[eval_target_greedy] @session_end $env mean.ep_step $ema ema_alpha:0.02" "M2.[53_eval3/01_ep_maxrank_max]=$eval.[eval_target_greedy] @session_end $env max.ep_max_rank" "M2.[53_eval3/13_double_suika_created_mean]=$eval.[eval_target_greedy] @session_end $env $exp_step mean.ep_double_suika_created" "M2.[53_eval3/61_ep_maxrank_mean_ema]=$eval.[eval_target_greedy] @session_end $env mean.ep_max_rank $ema ema_alpha:0.02" "M2.[53_eval3/73_tr_blk_mean]=$eval.[eval_target_greedy] @session_end $env mean.term_reason_spawn_blocked" "M2.[53_eval3/74_tr_timeout_mean]=$eval.[eval_target_greedy] @session_end $env mean.term_reason_no_drop_timeout" "M2.[53_eval3/84_tr_timeout_mean_ema]=$eval.[eval_target_greedy] @session_end $env mean.term_reason_no_drop_timeout $ema ema_alpha:0.02""
SET "SGMET="M2.[36_agent_munchausen/07_soft_gap]=munchausen_soft_gap @learn $update_result""
SET "NDT20=E1.reward.no_drop_timeout=-20"
SET "NZNET=net.block.[HeadFC1024].noisy.enabled=true net.block.[HeadFC1024].noisy.sigma0=0.5 A3.head.projection.noisy.enabled=true A3.head.projection.noisy.sigma0=0.5"
SET "NZACT=A3.nn_forward.[act_lane].noisy.mode=sample A3.nn_forward.[act_lane].noisy.hold=call A3.nn_forward.[act_lane].noisy.share=sample A3.actor.[train].nn_forward_key=act_lane"
SET "NZREP=A3.actor.[train].policy.uqe.epsilon=0 A3.actor.[train].policy.uqe.epsilon.start=0 A3.actor.[train].policy.spatial.uqe.epsilon.first=0"
REM Long deterministic pair: the arguments of the regression hunt (.scratch/dm-regression-20261101/rg.py) with 30M exp steps.
SET "DET=app.exp_exit_step=30000000 app.batchrun.exp_exit_step=30000000 app.save_agent_on_close=false app.show_error_dialog=false app.train_auto_start=true run.seed=1 backend.cudnn_benchmark=false backend.cudnn_deterministic=true backend.deterministic_algorithms=true backend.deterministic_warn_only=false run.eval_schedule.[eval_target].interval=0 run.eval_schedule.[eval].interval=0 run.eval_schedule.[eval_target_greedy].interval=0"
SET "DETNEW=run.eval_schedule.[greedy].interval=0 run.eval_schedule.[greedy_single].interval=0 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first=0.0001 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.last=0.0001"
SET "EPS4=A3.actor.[train].policy.spatial.uqe.epsilon.first=0.0001 A3.actor.[train].policy.spatial.uqe.epsilon.last=0.0001"
REM TempoRL auxiliary-only (RFD0104 run.@skip_aux): no action is held while training or in the in-training evals;
REM the skip loss only adds its gradient to the shared features. RFD0104 rejects any holding Actor with this window,
REM so [greedy] (copied from [eval_target]) is single too and 53_evalg equals 54_evalgs, as in the TempoRL-off runs.
SET "AUX=DefaultDQNAgent.learner.skip.target_window=action_change DefaultDQNAgent.actor.[train].skip.max_length_mode=single DefaultDQNAgent.actor.[eval].skip.max_length_mode=single DefaultDQNAgent.actor.[eval_target].skip.max_length_mode=single DefaultDQNAgent.actor.[eval_panel].skip.max_length_mode=single"
SET "B1024RR1=A3.learner.replay_batch_size=1024 A3.learner.replay_ratio=1 A3.model.soft_update_tau=0.02 run.eval_schedule.[eval_target].interval=25 run.eval_schedule.[eval].interval=25 run.eval_schedule.[eval_target_greedy].interval=50"
SET "GSES1K=run.eval_schedule.[greedy].interval=4883 run.eval_schedule.[greedy_single].interval=4883"
SET "B60M=app.batchrun.exp_exit_step=60000000"
SET "EV8=run.eval.[eval_target].eval_batch_size=8 run.eval.[eval_target].eval_episodes=8 run.eval.[eval_target_greedy].eval_batch_size=8 run.eval.[eval_target_greedy].eval_episodes=8"
REM Greedy sessions on the target network: [greedy] keeps the skip length (full), [greedy_single] decides every step.
REM In a run without TempoRL the two are the same policy; they are always placed so that 53_evalg and 54_evalgs line up across runs.
REM GSEL has a '>' and is passed quoted, like BASE.
SET "GSEL=DefaultDQNAgent.actor.[greedy].$=DefaultDQNAgent.actor.[eval_target]>DefaultDQNAgent.actor.@greedy"
SET "GACT=DefaultDQNAgent.actor.[greedy_single].$=DefaultDQNAgent.actor.[greedy] DefaultDQNAgent.actor.[greedy_single].skip.max_length_mode=single run.eval.[greedy].actor=greedy run.eval.[greedy_single].actor=greedy_single run.eval_schedule.[greedy].use_background=true run.eval_schedule.[greedy_single].use_background=true"
REM 19531 learn steps = 5.0M exp steps at B256/RR1: 20 sessions of 128 episodes in 100M.
SET "GSES=run.eval.[greedy].eval_batch_size=32 run.eval.[greedy].eval_episodes=128 run.eval.[greedy_single].eval_batch_size=32 run.eval.[greedy_single].eval_episodes=128 run.eval_schedule.[greedy].interval=19531 run.eval_schedule.[greedy_single].interval=19531"
SET "GMETG="M2.[53_evalg/00_ep_step_mean]=$eval.[greedy] @session_end $env mean.ep_step" "M2.[53_evalg/01_ep_maxrank_max]=$eval.[greedy] @session_end $env max.ep_max_rank" "M2.[53_evalg/02_ep_maxrank_mean]=$eval.[greedy] @session_end $env mean.ep_max_rank" "M2.[53_evalg/10_reward_mean]=mean.episode_return $runner @session_end $eval.[greedy]" "M2.[53_evalg/16_reward_max]=max.episode_return $runner @session_end $eval.[greedy]" "M2.[53_evalg/13_double_suika_created_mean]=$eval.[greedy] @session_end $env $exp_step mean.ep_double_suika_created" "M2.[53_evalg/73_tr_blk_mean]=$eval.[greedy] @session_end $env mean.term_reason_spawn_blocked" "M2.[53_evalg/74_tr_timeout_mean]=$eval.[greedy] @session_end $env mean.term_reason_no_drop_timeout" "M2.[53_evalg/75_tr_nolg_mean]=$eval.[greedy] @session_end $env mean.term_reason_no_legal_drop" "M2.[53_evalg/81_same_drop_col_ratio_mean]=$eval.[greedy] @session_end $env mean.ep_same_drop_col_ratio""
SET "GMETS="M2.[54_evalgs/00_ep_step_mean]=$eval.[greedy_single] @session_end $env mean.ep_step" "M2.[54_evalgs/01_ep_maxrank_max]=$eval.[greedy_single] @session_end $env max.ep_max_rank" "M2.[54_evalgs/02_ep_maxrank_mean]=$eval.[greedy_single] @session_end $env mean.ep_max_rank" "M2.[54_evalgs/10_reward_mean]=mean.episode_return $runner @session_end $eval.[greedy_single]" "M2.[54_evalgs/16_reward_max]=max.episode_return $runner @session_end $eval.[greedy_single]" "M2.[54_evalgs/13_double_suika_created_mean]=$eval.[greedy_single] @session_end $env $exp_step mean.ep_double_suika_created" "M2.[54_evalgs/73_tr_blk_mean]=$eval.[greedy_single] @session_end $env mean.term_reason_spawn_blocked" "M2.[54_evalgs/74_tr_timeout_mean]=$eval.[greedy_single] @session_end $env mean.term_reason_no_drop_timeout" "M2.[54_evalgs/75_tr_nolg_mean]=$eval.[greedy_single] @session_end $env mean.term_reason_no_legal_drop" "M2.[54_evalgs/81_same_drop_col_ratio_mean]=$eval.[greedy_single] @session_end $env mean.ep_same_drop_col_ratio""
REM Eval-only: 4 sessions x 1250 episodes on each of the five slots.
SET "EVONLY=A3.learner.enabled=false app.save_agent_on_close=false run.train.num_envs=1 A3.actor.[train].policy.spatial.enabled=false run.eval.[eval_target].eval_batch_size=16 run.eval.[eval_target].eval_episodes=100 run.eval.[eval].eval_batch_size=16 run.eval.[eval].eval_episodes=100 run.eval_schedule.[eval_target].interval=10 run.eval_schedule.[eval].interval=10 app.batchrun.exp_exit_step=40 run.eval_schedule.[eval_target].warmup_count=0 run.eval_schedule.[eval].warmup_count=0"
SET "GEVONLY=run.eval.[eval_target_greedy].actor=eval_panel run.eval.[eval_target_greedy].eval_batch_size=16 run.eval.[eval_target_greedy].eval_episodes=100 run.eval_schedule.[eval_target_greedy].interval=10 run.eval_schedule.[eval_target_greedy].use_background=true run.eval_schedule.[eval_target_greedy].warmup_count=0"
SET "EVBIG=run.eval.[eval_target].eval_episodes=1250 run.eval.[eval].eval_episodes=1250 run.eval.[eval_target_greedy].eval_episodes=1250 run.eval.[eval_target].eval_batch_size=64 run.eval.[eval].eval_batch_size=64 run.eval.[eval_target_greedy].eval_batch_size=64"
SET "GSESBIG=run.eval.[greedy].eval_batch_size=64 run.eval.[greedy].eval_episodes=1250 run.eval.[greedy_single].eval_batch_size=64 run.eval.[greedy_single].eval_episodes=1250 run.eval_schedule.[greedy].interval=10 run.eval_schedule.[greedy_single].interval=10 run.eval_schedule.[greedy].warmup_count=0 run.eval_schedule.[greedy_single].warmup_count=0 run.eval_schedule.[greedy].offset=0 run.eval_schedule.[greedy_single].offset=0"

call :use_ws DropMerge-03 DropMerge.txt
REM 47a (closed by hand at 61M), 47b to 47j and the deterministic pair are done; skip them.
goto :%QUEUE%

call :wait_disk
echo === 47a. from scratch to 100M: TempoRL sep-merge, J=10, B256/RR1, in-training eval x8, Greedy full/single every 5M ===
call :find_done dmfb_47a_scr_skmrg
if not defined DONE_DIR call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%SKMET%" %MERGE% %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47a_scr_skmrg"

call :wait_disk
echo === ev only 5000 x 5: 47a final (100M), Greedy full and single ===
call :find_ckpt "run_*_dmfb_47a_scr_skmrg"
if defined CKPT call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %MERGE% %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47a_ev_skmrg"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47b. from scratch to 100M: TempoRL off (control, 21_nzrep recipe), B256/RR1, in-training eval x8, Greedy full/single every 5M ===
call :find_done dmfb_47b_scr_ctl
if not defined DONE_DIR call :run_exe "%BASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47b_scr_ctl"

call :wait_disk
echo === ev only 5000 x 5: 47b final (100M) ===
call :find_ckpt "run_*_dmfb_47b_scr_ctl"
if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47b_ev_ctl"

:q47c
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47c. from scratch to 50M: TempoRL off control, seed 2 (spread of 47b), same exe as 47b ===
call :find_done dmfb_47c_scr_ctl_s2
if not defined DONE_DIR call :run_exe "%BASE%" "%BATCH%" run.seed=2 %B50M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47c_scr_ctl_s2"

call :wait_disk
REM Eval-only keeps run.seed=1 so that its episodes match the 47a/47b eval-only runs.
echo === ev only 5000 x 5: 47c final (50M) ===
call :find_ckpt "run_*_dmfb_47c_scr_ctl_s2"
if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47c_ev_ctl_s2"

:q47det
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === rg_e0L. 10/15 exe, regression-hunt config, deterministic, evals off, seed 1, to 30M ===
SET "RC_EXE=bin\%BUILD%\AnetRLRunner_ab12old.exe"
SET "RC_CFG=%CFG_OLD%"
call :run_cfg %DET% "app.runs_dir=%RG%\runs" "app.run_name=run_{t}_rg_e0L"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === rg_e7L. 11/01 exe (47b), regression-hunt config, deterministic, evals off, UQE epsilon 1e-4, seed 1, to 30M ===
SET "RC_EXE=bin\%BUILD%\AnetRLRunner_ab12.exe"
SET "RC_CFG=%CFG_NEW%"
call :run_cfg %DET% %DETNEW% "app.runs_dir=%RG%\runs" "app.run_name=run_{t}_rg_e7L"

:q47de
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47d. 10/15 exe with the 40_s2 resolved config, seed 1, to 50M, in-training eval x8 ===
call :find_done dmfb_47d_ctl_old
if not defined DONE_DIR call :run_old run.seed=1 app.exp_exit_step=50000000 app.batchrun.exp_exit_step=50000000 %EV8% "app.runs_dir=%RUNS%" "app.run_name=run_{t}_dmfb_47d_ctl_old"

:q47aux
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47f. TempoRL auxiliary-only (sep-merge, train and in-training evals single), seed 1, to 50M ===
call :find_done dmfb_47f_aux_mrg
if not defined DONE_DIR call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %B50M% %MUNCH% "%SKMET%" %MERGE% %AUX% %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47f_aux_mrg"

call :wait_disk
echo === ev only 5000 x 5: 47f final (50M) ===
call :find_done dmfb_47f_ev_aux
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_47f_aux_mrg"
if not defined DONE_DIR if defined CKPT call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %MERGE% %AUX% %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47f_ev_aux"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47h. TempoRL auxiliary-only (sep-merge, train and in-training evals single), seed 2, to 50M ===
call :find_done dmfb_47h_aux_mrg_s2
if not defined DONE_DIR call :run_exe "%SKBASE%" "%BATCH%" run.seed=2 %B50M% %MUNCH% "%SKMET%" %MERGE% %AUX% %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47h_aux_mrg_s2"

call :wait_disk
echo === ev only 5000 x 5: 47h final (50M) ===
call :find_done dmfb_47h_ev_aux_s2
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_47h_aux_mrg_s2"
if not defined DONE_DIR if defined CKPT call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %MERGE% %AUX% %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47h_ev_aux_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47g. 47b recipe, seed 3, to 50M (run-to-run spread of the new build) ===
call :find_done dmfb_47g_scr_ctl_s3
if not defined DONE_DIR call :run_exe "%BASE%" "%BATCH%" run.seed=3 %B50M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47g_scr_ctl_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47e. 47b recipe with the UQE epsilon ladder at 1e-4 on all lanes, seed 1, to 50M ===
call :find_done dmfb_47e_ctl_eps1e4
if not defined DONE_DIR call :run_exe "%BASE%" "%BATCH%" run.seed=1 %B50M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47e_ctl_eps1e4"

:q47ij
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47i. TempoRL auxiliary-only with the UQE epsilon ladder at 1e-4 on all lanes, seed 1, to 50M ===
call :find_done dmfb_47i_aux_eps1e4
if not defined DONE_DIR call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %B50M% %MUNCH% "%SKMET%" %MERGE% %AUX% %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47i_aux_eps1e4"

call :wait_disk
echo === ev only 5000 x 5: 47i final (50M) ===
call :find_done dmfb_47i_ev_aux_e4
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_47i_aux_eps1e4"
if not defined DONE_DIR if defined CKPT call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %MERGE% %AUX% %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47i_ev_aux_e4"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47j. 47b recipe with the UQE epsilon ladder at 1e-4 on all lanes, seed 2, to 50M ===
call :find_done dmfb_47j_ctl_1e4_s2
if not defined DONE_DIR call :run_exe "%BASE%" "%BATCH%" run.seed=2 %B50M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_47j_ctl_1e4_s2"

:q48
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ev only 5000 x 5: 46a (350M) with this exe, Greedy full and single ===
call :find_done dmfb_46a_ev2_ctl
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_46a_45a_ctl"
if not defined DONE_DIR if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_46a_ev2_ctl"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 48a. +60M from 46a (350M to 410M): B1024/RR1 unchanged, UQE epsilon 1e-4, in-training eval x8, Greedy every 5M ===
call :find_done dmfb_48a_46a_ctl
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_46a_45a_ctl"
if not defined DONE_DIR if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% "A3.auto_load_file=%CKPT%" %B1024RR1% %B60M% %EV8% "%GSEL%" %GACT% %GSES% %GSES1K% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_48a_46a_ctl"

call :wait_disk
echo === ev only 5000 x 5: 48a final (410M) ===
call :find_done dmfb_48a_ev_ctl
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_48a_46a_ctl"
if not defined DONE_DIR if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_48a_ev_ctl"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 48b. +60M from 46a (350M to 410M): 48a plus TempoRL auxiliary-only ===
call :find_done dmfb_48b_46a_aux
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_46a_45a_ctl"
if not defined DONE_DIR if defined CKPT call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%SKMET%" %MERGE% %AUX% %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% "A3.auto_load_file=%CKPT%" %B1024RR1% %B60M% %EV8% "%GSEL%" %GACT% %GSES% %GSES1K% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_48b_46a_aux"

call :wait_disk
echo === ev only 5000 x 5: 48b final (410M) ===
call :find_done dmfb_48b_ev_aux
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_48b_46a_aux"
if not defined DONE_DIR if defined CKPT call :run_exe "%SKBASE%" "%BATCH%" run.seed=1 %MERGE% %AUX% %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_48b_ev_aux"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 49a. +60M from 48a (410M to 470M): B1024/RR1 unchanged ===
call :find_done dmfb_49a_48a_ctl
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_48a_46a_ctl"
if not defined DONE_DIR if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% "A3.auto_load_file=%CKPT%" %B1024RR1% %B60M% %EV8% "%GSEL%" %GACT% %GSES% %GSES1K% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_49a_48a_ctl"

call :wait_disk
echo === ev only 5000 x 5: 49a final (470M) ===
call :find_done dmfb_49a_ev_ctl
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_49a_48a_ctl"
if not defined DONE_DIR if defined CKPT call :run_exe "%BASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_49a_ev_ctl"

:summary
if "%FAILED_RUNS%"=="0" goto :all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED, %FAILED_RUNS% FAILED ===
goto :beep_forever

:all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED ===
goto :beep_forever

:ll_rnd
copy /Y "bin\%BUILD%\AnetRLRunner.exe" "bin\%BUILD%\AnetRLRunner_ab12.exe" >nul
if errorlevel 1 goto :no_exe
call :use_ws LunarLander-01 LunarLander.txt
SET "LLRND=run.$=run.@munch>run.@skip>run.@rnd"
SET "LLAPP=app.$=app.batchrun>P1"
SET "LL2M=app.batchrun.exp_exit_step=2000000"
SET "TWSES=DefaultDQNAgent.actor.[greedy_single].$=DefaultDQNAgent.actor.[greedy] DefaultDQNAgent.actor.[greedy_single].skip.max_length_mode=single run.eval.[greedy_single].actor=greedy_single run.eval.[greedy_single].eval_batch_size=1 run.eval.[greedy_single].eval_episodes=1 run.eval_schedule.[greedy_single].interval=1000 run.eval_schedule.[greedy_single].offset=50 run.eval_schedule.[greedy_single].use_background=true DefaultDQNAgent.actor.[eval_single].$=DefaultDQNAgent.actor.[eval] DefaultDQNAgent.actor.[eval_single].skip.max_length_mode=single run.eval.[eval_single].actor=eval_single run.eval.[eval_single].eval_batch_size=1 run.eval.[eval_single].eval_episodes=1 run.eval_schedule.[eval_single].interval=200 run.eval_schedule.[eval_single].use_background=true"
SET "MGS="metrics.scalar.[21_eval/31_greedy_s_reward]=mean.episode_return $runner @session_end $eval.[greedy_single]" "metrics.scalar.[21_eval/32_greedy_s_steps]=mean.episode_steps $runner @session_end $eval.[greedy_single]""
SET "MUS="metrics.scalar.[21_eval/33_eval_s_reward]=mean.episode_return $runner @session_end $eval.[eval_single]" "metrics.scalar.[21_eval/34_eval_s_steps]=mean.episode_steps $runner @session_end $eval.[eval_single]""
SET "MSK="metrics.scalar.[50_agent_skip/31_eval_decision_rate]=skip_session_decision_rate $eval.[eval] $actor @session_end" "metrics.scalar.[50_agent_skip/32_eval_length_mean]=skip_session_length_mean $eval.[eval] $actor @session_end""
SET "TWMET="metrics.scalar.[50_agent_skip/07_max_length]=$actor skip_max_length @learn $exp_step""

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_rnd s1. LunarLander munch+skip with run.@rnd (beta 0.1, whiten, clipped), seed 1, 2M ===
call :find_done ll_rnd_s1
if not defined DONE_DIR call :run_exe "%LLRND%" "%LLAPP%" run.seed=1 %LL2M% %TWSES% %MGS% %MUS% %MSK% %TWMET% "app.run_name=run_{t}_ll_rnd_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_rnd s2. LunarLander munch+skip with run.@rnd (beta 0.1, whiten, clipped), seed 2, 2M ===
call :find_done ll_rnd_s2
if not defined DONE_DIR call :run_exe "%LLRND%" "%LLAPP%" run.seed=2 %LL2M% %TWSES% %MGS% %MUS% %MSK% %TWMET% "app.run_name=run_{t}_ll_rnd_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_rnd s3. LunarLander munch+skip with run.@rnd (beta 0.1, whiten, clipped), seed 3, 2M ===
call :find_done ll_rnd_s3
if not defined DONE_DIR call :run_exe "%LLRND%" "%LLAPP%" run.seed=3 %LL2M% %TWSES% %MGS% %MUS% %MSK% %TWMET% "app.run_name=run_{t}_ll_rnd_s3"
goto :summary


:mz_tg
SET "SRC_EXE=bin\%BUILD%\AnetRLRunner.exe"
if not exist "%SRC_EXE%" goto :no_exe
copy /Y "%SRC_EXE%" "bin\%BUILD%\AnetRLRunner_ab12.exe" >nul
if errorlevel 1 goto :no_exe
call :use_ws AtariRnd-01 Atari.txt
SET "A5=run.@v5_iqn_impala_x2>run.@a5>run.@a5_apex>run.@va_base"
SET "RR4=run.@hard500>run.@rr4>run.@munch"
SET "RF=run.@rfit>run.@a5_metrics"
SET "TGCH=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@to_30m>run.@rnd>run.@batch"
SET "K32=DefaultDQNAgent.actor.[train].policy.tau_rule.num_taus=32 DefaultDQNAgent.actor.[eval].policy.tau_rule.num_taus=32"
SET "ALNINIT=net.block.[AtariImpalaConv32].init.mode=default net.block.[AtariImpalaConv64].init.mode=default net.block.[AtariImpalaRes32SN].init1.mode=default net.block.[AtariImpalaRes32SN].init2.mode=default net.block.[AtariImpalaRes64SN].init1.mode=default net.block.[AtariImpalaRes64SN].init2.mode=default net.block.[AtariIQNTauProj2304].init.mode=default"
SET "TGQ=DefaultDQNAgent.learner.replay_ratio=8 DefaultDQNAgent.model.hard_update_interval=250 DefaultDQNAgent.learner.per.alpha=0.5 DefaultDQNAgent.learner.per.beta.start=0.5 DefaultDQNAgent.learner.per.beta.end=0.5"
SET "TGEV=run.eval_schedule.[eval].interval=62528 run.eval_schedule.[greedy].interval=31250 run.eval_schedule.[greedy_single].interval=31250"
SET "MZT=E1.game=montezuma_revenge run.seed=1 run.eval.[greedy].eval_episodes=16"
SET "TGRND=DefaultDQNAgent.intrinsic.learn.intake.ratio=1 DefaultDQNAgent.intrinsic.learn.intake.batch_size=128"
SET "TR18K=AtariEnv.max_episode_frames=18000 run.eval.[eval].env.max_episode_frames=108000 run.eval.[greedy].env.max_episode_frames=108000 run.eval.[greedy_single].env.max_episode_frames=108000"
SET "MZT2=E1.game=montezuma_revenge run.seed=2 run.eval.[greedy].eval_episodes=16"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 17. montezuma_revenge 30m seed 1: same as mz_tg_rnd_s1 (Munchausen on, Double DQN off) but beta 0.01 ===
call :find_done mz_tg_rnd_b001_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% DefaultDQNAgent.intrinsic.beta=0.01 app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_rnd_b001_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 18. montezuma_revenge 30m seed 2: same as mz_tg_nmdd_b001_s1 (beta 0.01, Munchausen off, Double DQN on) ===
call :find_done mz_tg_nmdd_b001_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% DefaultDQNAgent.intrinsic.beta=0.01 DefaultDQNAgent.learner.munchausen.enabled=false DefaultDQNAgent.learner.use_double_dqn=true app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_nmdd_b001_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 19. montezuma_revenge 30m seed 1: Munchausen off, Double DQN on, beta 0.03 ===
call :find_done mz_tg_nmdd_b003_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% DefaultDQNAgent.intrinsic.beta=0.03 DefaultDQNAgent.learner.munchausen.enabled=false DefaultDQNAgent.learner.use_double_dqn=true app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_nmdd_b003_s1"


SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 20. montezuma_revenge 30m seed 1: same as mz_tg_nmdd_b001_s1 (beta 0.01, Munchausen off, Double DQN on) but train episodes cut at 18000 frames, evals stay 108000 ===
call :find_done mz_tg_b001_tr18k_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% DefaultDQNAgent.intrinsic.beta=0.01 DefaultDQNAgent.learner.munchausen.enabled=false DefaultDQNAgent.learner.use_double_dqn=true %TR18K% app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_b001_tr18k_s1"
goto :summary


:mz_b512
:mz_rr4
:mz_g99
:mz_lrpl
:mz_sil
SET "MZSRC=bin\%BUILD%\AnetRLRunner.exe"
goto :mz_copy
:mz_ext50
SET "MZSRC=bin\%BUILD%\AnetRLRunner_ext50.exe"
goto :mz_copy
:mz_sail
SET "MZSRC=bin\%BUILD%\AnetRLRunner_sail.exe"
goto :mz_copy
:mz_r1kl
REM 2026-12-13: s142 is the Release exe of 12/13 01:52 (RFD0142 previous action; the Runner matches HEAD be8ac2a8 for Atari,
REM which has no action mask). The stages up to 143 ran on s221 and are skipped as finished.
SET "MZSRC=bin\%BUILD%\AnetRLRunner_s142.exe"
goto :mz_copy
:mz_n10b
:mz_tbo
SET "MZSRC=bin\%BUILD%\AnetRLRunner_ab11.exe"
:mz_copy
copy /Y "%MZSRC%" "bin\%BUILD%\AnetRLRunner_ab12.exe" >nul
if errorlevel 1 goto :no_exe
for %%F in ("%MZSRC%") do echo %DATE% %TIME% EXE %%~fF built %%~tF
call :use_ws AtariRnd-01 Atari.txt
SET "A5=run.@v5_iqn_impala_x2>run.@a5>run.@a5_apex>run.@va_base"
SET "RR4=run.@hard500>run.@rr4>run.@munch"
SET "RF=run.@rfit>run.@a5_metrics"
SET "K32=DefaultDQNAgent.actor.[train].policy.tau_rule.num_taus=32 DefaultDQNAgent.actor.[eval].policy.tau_rule.num_taus=32"
SET "ALNINIT=net.block.[AtariImpalaConv32].init.mode=default net.block.[AtariImpalaConv64].init.mode=default net.block.[AtariImpalaRes32SN].init1.mode=default net.block.[AtariImpalaRes32SN].init2.mode=default net.block.[AtariImpalaRes64SN].init1.mode=default net.block.[AtariImpalaRes64SN].init2.mode=default net.block.[AtariIQNTauProj2304].init.mode=default"
SET "TGCH=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@to_30m>run.@rnd>run.@batch"
SET "TGQ=DefaultDQNAgent.learner.replay_ratio=8 DefaultDQNAgent.model.hard_update_interval=250 DefaultDQNAgent.learner.per.alpha=0.5 DefaultDQNAgent.learner.per.beta.start=0.5 DefaultDQNAgent.learner.per.beta.end=0.5"
SET "TGEV=run.eval_schedule.[eval].interval=62528 run.eval_schedule.[greedy].interval=31250 run.eval_schedule.[greedy_single].interval=31250"
SET "TGRND=DefaultDQNAgent.intrinsic.learn.intake.ratio=1 DefaultDQNAgent.intrinsic.learn.intake.batch_size=128"
SET "MZT=E1.game=montezuma_revenge run.seed=1 run.eval.[greedy].eval_episodes=16"
SET "MZT2=E1.game=montezuma_revenge run.seed=2 run.eval.[greedy].eval_episodes=16"
SET "NMDD=DefaultDQNAgent.learner.munchausen.enabled=false DefaultDQNAgent.learner.use_double_dqn=true"
SET "R123=DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000"
SET "VD=DefaultDQNAgent.intrinsic.value_mode=decomposed DefaultDQNAgent.intrinsic.reward_scaler.constant_scale=0.01 DefaultDQNAgent.intrinsic.beta=1"
SET "VDMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@munchausen>metrics.scalar.@replay_fit>M1>M2>metrics.scalar.@value_decomposition"
SET "VDG1=metrics.scalar.[77_agent_value/41_greedy_disagree]=extrinsic_q_session_argmax_disagreement_rate $eval.[greedy] $actor @session_end"
SET "VDG2=metrics.scalar.[77_agent_value/42_greedy_regret]=extrinsic_q_session_regret_mean $eval.[greedy] $actor @session_end"
SET "VDG3=metrics.scalar.[77_agent_value/43_greedy_ext_gap]=extrinsic_q_session_gap_mean $eval.[greedy] $actor @session_end"
SET "VDG4=metrics.scalar.[77_agent_value/44_greedy_int_gap]=intrinsic_q_session_gap_mean $eval.[greedy] $actor @session_end"
SET "G99NE=DefaultDQNAgent.learner.intrinsic.discount_mode=separate DefaultDQNAgent.learner.intrinsic.gamma=0.99 DefaultDQNAgent.learner.intrinsic.terminal_mode=non_episodic"
SET "FGS=DefaultDQNAgent.learner.intrinsic.feature_gradient=split"
SET "PL1=metrics.scalar.[34_agent_plasticity/41_probe_dormant_ratio]=$agent plasticity_probe_dormant_ratio @learn $learn_step interval:5000"
SET "PL2=metrics.scalar.[34_agent_plasticity/42_probe_dead_ratio]=$agent plasticity_probe_dead_ratio @learn $learn_step interval:5000"
SET "PL3=metrics.scalar.[34_agent_plasticity/43_probe_feature_norm]=$agent plasticity_probe_feature_norm @learn $learn_step interval:5000"
SET "PL4=metrics.scalar.[34_agent_plasticity/44_probe_srank]=$agent plasticity_probe_srank @learn $learn_step interval:5000"
SET "PL5=metrics.scalar.[34_agent_plasticity/45_probe_srank_ratio]=$agent plasticity_probe_srank_ratio @learn $learn_step interval:5000"
SET "CAP4M=A2.learner.replay_capacity=4194304"
SET "TGQ4=DefaultDQNAgent.learner.replay_ratio=4 DefaultDQNAgent.model.hard_update_interval=125 DefaultDQNAgent.learner.per.alpha=0.5 DefaultDQNAgent.learner.per.beta.start=0.5 DefaultDQNAgent.learner.per.beta.end=0.5"
SET "TGEV4=run.eval_schedule.[eval].interval=31264 run.eval_schedule.[greedy].interval=15625 run.eval_schedule.[greedy_single].interval=0"
SET "PL1R4=metrics.scalar.[34_agent_plasticity/41_probe_dormant_ratio]=$agent plasticity_probe_dormant_ratio @learn $learn_step interval:2500"
SET "PL2R4=metrics.scalar.[34_agent_plasticity/42_probe_dead_ratio]=$agent plasticity_probe_dead_ratio @learn $learn_step interval:2500"
SET "PL3R4=metrics.scalar.[34_agent_plasticity/43_probe_feature_norm]=$agent plasticity_probe_feature_norm @learn $learn_step interval:2500"
SET "PL4R4=metrics.scalar.[34_agent_plasticity/44_probe_srank]=$agent plasticity_probe_srank @learn $learn_step interval:2500"
SET "PL5R4=metrics.scalar.[34_agent_plasticity/45_probe_srank_ratio]=$agent plasticity_probe_srank_ratio @learn $learn_step interval:2500"
SET "TGQ8B=DefaultDQNAgent.learner.replay_ratio=8 DefaultDQNAgent.learner.replay_batch_size=512 DefaultDQNAgent.model.hard_update_interval=125 DefaultDQNAgent.learner.per.alpha=0.5 DefaultDQNAgent.learner.per.beta.start=0.5 DefaultDQNAgent.learner.per.beta.end=0.5"
SET "G99ONLY=DefaultDQNAgent.learner.intrinsic.discount_mode=separate DefaultDQNAgent.learner.intrinsic.gamma=0.99"
SET "EVCHK=DefaultDQNAgent.learner.enabled=false app.save_agent_on_close=false run.train.num_envs=1 DefaultDQNAgent.actor.[train].policy.spatial.enabled=false run.eval.[greedy].eval_batch_size=16 run.eval.[greedy].eval_episodes=64 run.eval_schedule.[greedy].interval=10 run.eval_schedule.[greedy].warmup_count=0 run.eval_schedule.[eval].interval=0 run.eval_schedule.[greedy_single].interval=0 run.eval_schedule.[eval_target].interval=0 app.batchrun.exp_exit_step=12"
SET "EV18K=run.eval.[greedy].env.max_episode_frames=18000"
SET "AB0=DefaultDQNAgent.actor.[greedy].intrinsic.action_beta_mode=fixed DefaultDQNAgent.actor.[greedy].intrinsic.action_beta=0"
SET "LR25=DefaultDQNAgent.intrinsic.learn.intake.ratio=0.25 DefaultDQNAgent.intrinsic.learn.intake.batch_size=128"
SET "PL01=DefaultDQNAgent.learner.intrinsic.priority_lambda=0.1"
SET "N10=DefaultDQNAgent.learner.n_step=10"
SET "N20=DefaultDQNAgent.learner.n_step=20"
SET "G999=DefaultDQNAgent.learner.gamma=0.999"
SET "SEMA=DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.average_mode=ema"
SET "BURDA=DefaultDQNAgent.intrinsic.rnd.error_norm.mode=none DefaultDQNAgent.intrinsic.rnd.error_norm.none.warmup_steps=200000 DefaultDQNAgent.intrinsic.use_done_mask=false DefaultDQNAgent.intrinsic.reward_scaler.use_dynamic_scaling=true DefaultDQNAgent.intrinsic.reward_scaler.dynamic_mode=return_std DefaultDQNAgent.intrinsic.beta=0.5"
SET "ROLL1K=DefaultDQNAgent.intrinsic.learn.mode=rollout DefaultDQNAgent.intrinsic.learn.rollout.length=128 DefaultDQNAgent.intrinsic.learn.rollout.epochs=4 DefaultDQNAgent.intrinsic.learn.rollout.ratio=1.0 DefaultDQNAgent.intrinsic.learn.rollout.batch_size=1024"
if /I "%QUEUE%"=="mz_rr4" goto :mz_rr4_stages
if /I "%QUEUE%"=="mz_b512" goto :mz_b512_stages
if /I "%QUEUE%"=="mz_lrpl" goto :mz_lrpl_stages
if /I "%QUEUE%"=="mz_n10b" goto :mz_n10b_stages
if /I "%QUEUE%"=="mz_tbo" goto :mz_tbo_stages
if /I "%QUEUE%"=="mz_sil" goto :mz_sil_stages
if /I "%QUEUE%"=="mz_ext50" goto :mz_ext50_stages
if /I "%QUEUE%"=="mz_sail" goto :mz_sail_stages
if /I "%QUEUE%"=="mz_r1kl" goto :mz_r1kl_stages

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 31. montezuma_revenge 30m seed 2: same as mz_tg_r121_g99ne_s1 (g99ne, extrinsic and intrinsic losses merged) ===
call :find_done mz_tg_r121_g99ne_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1%" "%PL2%" "%PL3%" "%PL4%" "%PL5%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_r121_g99ne_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 32. montezuma_revenge 30m seed 2: same as mz_tg_g99ne_split_s1 (g99ne, extrinsic and intrinsic losses split) ===
call :find_done mz_tg_g99ne_split_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% %NMDD% %R123% %VD% %G99NE% %FGS% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1%" "%PL2%" "%PL3%" "%PL4%" "%PL5%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99ne_split_s2"

SET "RUN_EXIT_CODE=0"
echo === 33. montezuma_revenge 30m seed 1: same as mz_tg_r121_g99ne_s1 but replay capacity 4,194,304 (lane window 32,768 instead of 16,384), needs about 34 GB of RAM ===
call :find_done mz_tg_g99ne_cap4m_s1
if defined DONE_DIR goto :summary
call :wait_disk
call :check_ram
if %AVAIL_MB% LSS 40000 goto :ram_short
call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1%" "%PL2%" "%PL3%" "%PL4%" "%PL5%" %CAP4M% app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99ne_cap4m_s1"
goto :summary

:mz_rr4_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 34. montezuma_revenge 30m seed 1: same as mz_tg_r121_g99ne_s1 but replay ratio 4 with the target every 125 learn steps (8,000 exp steps), eval every 2M and Greedy every 1M exp steps, no greedy_single, probes every 2,500 learn steps ===
call :find_done mz_tg_g99ne_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99ne_rr4_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 35. montezuma_revenge 30m seed 2: same as 34 ===
call :find_done mz_tg_g99ne_rr4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99ne_rr4_s2"
goto :summary

:mz_b512_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 36. montezuma_revenge 30m seed 1: same as mz_tg_r121_g99ne_s1 but replay batch 512 at replay ratio 8 (half the learn steps, the same reuse per transition), target every 125 learn steps (8,000 exp steps), eval every 2M and Greedy every 1M exp steps, no greedy_single, probes every 2,500 learn steps ===
call :find_done mz_tg_g99ne_b512_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ8B% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99ne_b512_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 37. montezuma_revenge 30m seed 1: same as mz_tg_r121_vd_s1 (no separate intrinsic discount, intrinsic value cut at game over) but replay ratio 4 as in stage 34 ===
call :find_done mz_tg_vd_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_vd_rr4_s1"
goto :summary

:mz_lrpl_stages
REM 2026-11-20 night: queued behind stage 39 (12 bat). First the Greedy of g99ne weights with the intrinsic beta at 0
REM (action_beta fixed 0) against beta 1 on the same weights, then two RR4 arms on the G99NE recipe of stage 34 (seed 1).
SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_g99ne_rr4_s2 (stage 35) with the intrinsic beta at 0, 64 games capped at 18,000 frames (beta 1 is mz_rr4s2_ev18k) ===
call :find_done mz_rr4s2_ev18k_b0
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_g99ne_rr4_s2"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% %EV18K% %AB0% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_rr4s2_ev18k_b0"

SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_r121_g99ne_s1 (RR8 merge) with the intrinsic beta at 0, 64 games capped at 18,000 frames (beta 1 is mz_r8s1_ev18k) ===
call :find_done mz_r8s1_ev18k_b0
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_r121_g99ne_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% %EV18K% %AB0% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_r8s1_ev18k_b0"

SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_g99_rr4_s1 (stage 38), 64 games capped at 18,000 frames ===
call :find_done mz_g99r4s1_ev18k
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_g99_rr4_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99ONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% %EV18K% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_g99r4s1_ev18k"

SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_g99_rr4_s1 (stage 38) with the intrinsic beta at 0, 64 games capped at 18,000 frames ===
call :find_done mz_g99r4s1_ev18k_b0
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_g99_rr4_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99ONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% %EV18K% %AB0% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_g99r4s1_ev18k_b0"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 40. montezuma_revenge 30m seed 1: same as mz_tg_g99ne_rr4_s1 (stage 34) but the RND predictor learns on 25%% of the experience (intrinsic.learn.intake.ratio 0.25: one batch of 128 every 4 exp steps instead of every step), so novelty fades about 4 times slower ===
call :find_done mz_g99ne_lr25_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %LR25% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_g99ne_lr25_rr4_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 41. montezuma_revenge 30m seed 1: same as mz_tg_g99ne_rr4_s1 (stage 34) but the PER priority leans to the extrinsic TD error (learner.intrinsic.priority_lambda 0.1: abs(delta_ext) + 0.1 abs(delta_int) instead of 1) ===
call :find_done mz_g99ne_pl01_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %PL01% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_g99ne_pl01_rr4_s1"
goto :summary

:mz_n10b_stages
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 56. montezuma_revenge 30m seed 1: same as 44 (mz_g99ne_n10_rr4_s1) but the RND error statistics are an EMA (error_norm.standardize.average_mode ema) ===
call :find_done mz_n10_sema_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %SEMA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_sema_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 57. montezuma_revenge 30m seed 1: same as 44 but the extrinsic discount is 0.999 (learner.gamma) ===
call :find_done mz_n10_g999_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %G999% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_g999_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 58. montezuma_revenge 30m seed 1: same as 44 but n-step 20 ===
call :find_done mz_n10_n20_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N20% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_n20_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 55. montezuma_revenge 30m seed 2: same as 50 (both 48 and 49), moved here from the 12 bat ===
call :find_done mz_n10_burdarl_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %ROLL1K% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burdarl_s2"
goto :summary

:mz_tbo_stages
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "MZT4=E1.game=montezuma_revenge run.seed=4 run.eval.[greedy].eval_episodes=16"
SET "SEMA=DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.average_mode=ema"
SET "TBO=DefaultDQNAgent.learner.use_tbo=true"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 81. montezuma_revenge 30m seed 1: same as 80 (the game score not clipped) but the Q values compressed by the transformed Bellman operator (learner.use_tbo) ===
call :find_done mz_noclip_tbo_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% AtariEnv.reward.mode=raw %TBO% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_noclip_tbo_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 82. montezuma_revenge 30m seed 1: same as 81 but the intrinsic weight beta 1000, so that the two heads keep the ratio of 44 in real values ===
call :find_done mz_noclip_tbo_b1k_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% AtariEnv.reward.mode=raw %TBO% DefaultDQNAgent.intrinsic.beta=1000 "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_noclip_tbo_b1k_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 83. montezuma_revenge 30m seed 1: same as 80 but the game score scaled by 1/1000 (reward_scaler.constant_scale 0.001, no TBO) ===
call :find_done mz_noclip_r1k_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001 "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_noclip_r1k_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 78. montezuma_revenge 30m seed 3: same as 44 and 45 (n-step 10, the base of 46 to 59) ===
call :find_done mz_g99ne_n10_rr4_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_g99ne_n10_rr4_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 79. montezuma_revenge 30m seed 4: same as 76 (RND error statistics are an EMA) ===
call :find_done mz_n10_sema_s4
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT4% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %SEMA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_sema_s4"
goto :summary

:mz_sil_stages
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "SILLB=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 90. montezuma_revenge 30m seed 1: same as 48, 51 and 77 (n-step 10, the intrinsic reward of Burda et al.) plus the top episode memory with the lower bound loss (RFD0201: 16 episodes, 16,384 steps each, truncated games kept as terminal, 32 rows per batch, weight 1) ===
call :find_done mz_burda_sillb_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_sillb_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 91. montezuma_revenge 30m seed 2: same as 90 ===
call :find_done mz_burda_sillb_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_sillb_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 92. montezuma_revenge 30m seed 3: same as 90 ===
call :find_done mz_burda_sillb_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_sillb_s3"
goto :summary

:mz_ext50_stages
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "SILLB=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
SET "R1K=AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 101. montezuma_revenge 20m more from the 30m weights of 93 (seed 1, the game score not clipped, scaled by 1/1000, the top episode memory with the lower bound loss); the replay and the memory start empty ===
call :find_done mz_r1k_sillb_s1_c50m
call :find_ckpt run_*_mz_r1k_sillb_s1
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_r1k_sillb_s1_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 94. montezuma_revenge 30m seed 2: same as 93 ===
call :find_done mz_r1k_sillb_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_sillb_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 95. montezuma_revenge 30m seed 3: same as 93 ===
call :find_done mz_r1k_sillb_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_sillb_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 96. montezuma_revenge 30m seed 3: same as 84 and 86 (the game score not clipped, scaled by 1/1000, the intrinsic reward of Burda et al.), without the top episode memory ===
call :find_done mz_r1k_burda_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_burda_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 97. montezuma_revenge 20m more from the 30m weights of 90 (seed 1, the top episode memory with the lower bound loss); the replay and the memory start empty ===
call :find_done mz_sillb_s1_c50m
call :find_ckpt run_*_mz_burda_sillb_s1
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_sillb_s1_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 98. montezuma_revenge 20m more from the 30m weights of 91 (seed 2, as 97) ===
call :find_done mz_sillb_s2_c50m
call :find_ckpt run_*_mz_burda_sillb_s2
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_sillb_s2_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 99. montezuma_revenge 20m more from the 30m weights of 92 (seed 3, as 97) ===
call :find_done mz_sillb_s3_c50m
call :find_ckpt run_*_mz_burda_sillb_s3
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_sillb_s3_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 100. montezuma_revenge 20m more from the 30m weights of 51 (seed 2, the intrinsic reward of Burda et al., no top episode memory); the replay starts empty ===
call :find_done mz_burda_s2_c50m
call :find_ckpt run_*_mz_n10_burda_s2
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_burda_s2_c50m"
goto :summary

:mz_sail_stages
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "SILLB=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "TOPM=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "TDN=DefaultDQNAgent.learner.top_episode.td.mode=none"
SET "TDP=DefaultDQNAgent.learner.top_episode.td.mode=plain"
SET "TDS=DefaultDQNAgent.learner.top_episode.td.mode=sail"
SET "LBON=DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true"
SET "MGON=DefaultDQNAgent.learner.top_episode.margin.enabled=true"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
SET "R1K=AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 102. montezuma_revenge 30m seed 1: same as 90 but the top episode rows get the SAIL term in the TD target instead of the lower bound loss ===
call :find_done mz_burda_sail_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %TOPM% %TDS% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_sail_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 103. montezuma_revenge 30m seed 1: same as 90 (the lower bound loss) plus the margin loss on the top episode rows ===
call :find_done mz_burda_lbmg_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %TOPM% %TDN% %LBON% %MGON% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_lbmg_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 104. montezuma_revenge 30m seed 1: same as 90 but the top episode rows get the plain TD loss and the margin loss ===
call :find_done mz_burda_tdmg_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %TOPM% %TDP% %MGON% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_tdmg_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 105. montezuma_revenge 30m seed 1: same as 90 but the top episode rows get the SAIL term in the TD target and the margin loss ===
call :find_done mz_burda_sailmg_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %TOPM% %TDS% %MGON% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_burda_sailmg_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 95b. montezuma_revenge 30m seed 3: same as 93 (the game score not clipped, scaled by 1/1000, the top episode memory with the lower bound loss); 95 ran without the memory ===
call :find_done mz_r1k_sillb_s3b
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_sillb_s3b"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 97. montezuma_revenge 20m more from the 30m weights of 90 (seed 1, the top episode memory with the lower bound loss); the replay and the memory start empty ===
call :find_done mz_sillb_s1_c50m
call :find_ckpt run_*_mz_burda_sillb_s1
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_sillb_s1_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 98. montezuma_revenge 20m more from the 30m weights of 91 (seed 2, as 97) ===
call :find_done mz_sillb_s2_c50m
call :find_ckpt run_*_mz_burda_sillb_s2
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_sillb_s2_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 99. montezuma_revenge 20m more from the 30m weights of 92 (seed 3, as 97) ===
call :find_done mz_sillb_s3_c50m
call :find_ckpt run_*_mz_burda_sillb_s3
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_sillb_s3_c50m"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 100. montezuma_revenge 20m more from the 30m weights of 51 (seed 2, the intrinsic reward of Burda et al., no top episode memory); the replay starts empty ===
call :find_done mz_burda_s2_c50m
call :find_ckpt run_*_mz_n10_burda_s2
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" "DefaultDQNAgent.auto_load_file=%CKPT%" app.batchrun.exp_exit_step=20000000 "app.run_name=run_{t}_mz_burda_s2_c50m"
goto :summary

:mz_r1kl_stages
call :use_ws AtariRnd-02 Atari.txt
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "VDMETSA=%VDMET%>metrics.scalar.@sail"
SET "R1K=AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001"
SET "ELIFE=E1.episodic_life=true"
SET "SAILALL=DefaultDQNAgent.learner.sail.enabled=true DefaultDQNAgent.learner.sail.truncation_mode=terminal"
SET "MEMLBTD=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "VDMETSAT=%VDMETSA%>metrics.scalar.@top_episode"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
REM 2026-12-04 night: the life-loss episode end (E1.episodic_life) is dropped from the base (it hurt the eval side beyond the run-to-run spread).
REM 113 (12 bat, SAIL term on every replay row, no life-loss end) settled in room 23 at 32-35M, the first run of the r1k base to do so.
REM This queue takes over from the 12 bat after 113: SAIL seeds 2 and 3 against the plain base (114 as planned, 117 new), alternating.
REM 109, 106, 110 and 111 (with the life-loss end) were removed from this list; their runs are in AtariRnd-02.
REM 2026-12-04 20:15: 118 goes first. In 113 the third jewel of room 23 was taken in only 2 of about 6,650 room-23 games (35.3M, 39.3M),
REM both 13-16k steps long and already overwritten in the replay (16,384 steps per lane). 118 is 113 plus the top episode memory
REM (lower bound and TD on memory rows, 16,384 steps, truncated episodes as terminal), seed 1, so such rare games stay in memory.
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 118. montezuma_revenge 50m seed 1: same as 113 plus the top episode memory (lower bound and TD on memory rows, 16,384 steps, truncated episodes as terminal) ===
call :find_done 118_mz_r1k_sail_memlbtd_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %MEMLBTD% "%VDMETSAT%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_118_mz_r1k_sail_memlbtd_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 115. montezuma_revenge 50m seed 2: same as 113 (the SAIL term on every replay row, no life-loss end) ===
call :find_done 115_mz_r1k_sail_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_115_mz_r1k_sail_s2"

SET "TGCHMZ=%TGCH%>run.@montezuma_columns"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 119. montezuma_revenge 50m seed 1: same as 118 plus the RFD0218 tie rule fresh_shorter ===
call :find_done 119_mz_memfresh_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %MEMLBTD% DefaultDQNAgent.learner.top_episode.tie.mode=fresh_shorter "%VDMETSAT%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_119_mz_memfresh_s1"

SET "TOPM=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "TDS=DefaultDQNAgent.learner.top_episode.td.mode=sail"
SET "FRESH=DefaultDQNAgent.learner.top_episode.tie.mode=fresh_shorter"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
SET "UQETR=DefaultDQNAgent.actor.[train].policy.policy_type=UQE"
SET "OPTT=DefaultDQNAgent.use_optimistic_target=true DefaultDQNAgent.target_policy.uqe.tau.type=constant DefaultDQNAgent.target_policy.uqe.tau=0.8"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 123. montezuma_revenge 50m seed 1: same as 112 plus the top episode memory with the SAIL term on memory rows only (RFD0216), tie rule fresh_shorter ===
call :find_done 123_mz_memsail_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %TOPM% %TDS% %FRESH% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_123_mz_memsail_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 124. montezuma_revenge 50m seed 1: same as 122 plus the optimistic target (the TD target also picks the next action by UQE) ===
call :find_done 124_mz_uqe_opt_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% %OPTT% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_124_mz_uqe_opt_s1"

REM 2026-12-11: 128 to 130 finished in the 12 bat. Settled in room 23 (train lanes 0-63, up to 30M): 128 (epsilon 0.01-0.4) not by 30M,
REM 129 (epsilon annealed to 0-0.1) at 25M; uniform epsilon 0.05: 122 at 24M, 126 at 23M, 130 at 18M, 125 at 28M by the skeleton route.
REM 131 is the fifth seed of the 122 recipe (122 s1, 125 s2, 126 s3, 130 s4), 30M.
SET "MZT5=E1.game=montezuma_revenge run.seed=5 run.eval.[greedy].eval_episodes=16"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 131. montezuma_revenge 30m seed 5: same as 122 (113 plus UQE on the train actor) ===
call :find_done 131_mz_uqe_s5
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT5% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_131_mz_uqe_s5"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 132. montezuma_revenge 10m seed 1: same as 122 plus the reward -10 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 132_mz_ll10_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-10 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_132_mz_ll10_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 133. montezuma_revenge 10m seed 1: same as 122 plus the reward -20 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 133_mz_ll20_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-20 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_133_mz_ll20_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 134. montezuma_revenge 10m seed 1: same as 122 plus the reward -50 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 134_mz_ll50_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-50 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_134_mz_ll50_s1"

SET "MZT4=E1.game=montezuma_revenge run.seed=4 run.eval.[greedy].eval_episodes=16"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 135. montezuma_revenge 10m seed 2: same as 122 plus the reward -10 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 135_mz_ll10_s2
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-10 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_135_mz_ll10_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 136. montezuma_revenge 10m seed 2: same as 122 plus the reward -20 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 136_mz_ll20_s2
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-20 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_136_mz_ll20_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 137. montezuma_revenge 10m seed 2: same as 122 plus the reward -50 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 137_mz_ll50_s2
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-50 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_137_mz_ll50_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 138. montezuma_revenge 10m seed 3: same as 122 plus the reward -10 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 138_mz_ll10_s3
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-10 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_138_mz_ll10_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 139. montezuma_revenge 10m seed 3: same as 122 plus the reward -20 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 139_mz_ll20_s3
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-20 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_139_mz_ll20_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 140. montezuma_revenge 10m seed 3: same as 122 plus the reward -50 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 140_mz_ll50_s3
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-50 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_140_mz_ll50_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 141. montezuma_revenge 10m seed 4: same as 122 plus the reward -50 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 141_mz_ll50_s4
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT4% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-50 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_141_mz_ll50_s4"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 142. montezuma_revenge 10m seed 5: same as 122 plus the reward -50 on a step where a Life is lost (RFD0221, raw points) ===
call :find_done 142_mz_ll50_s5
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT5% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-50 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=10000000 "app.run_name=run_{t}_142_mz_ll50_s5"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 143. montezuma_revenge 30m seed 2: same as 122 plus the reward -50 on a step where a Life is lost (RFD0221, raw points), to 30M ===
call :find_done 143_mz_ll50_s2
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% AtariEnv.reward.raw.life_loss=-50 "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_143_mz_ll50_s2"

REM 2026-12-13: 143 (-50, seed 2, 30M) stayed at 500-600 points with no room 23, so -50 is dropped; the planned 144 (-50, seed 3) never ran.
REM 144 and 145 add the previous action (RFD0142, one action joined to iqn_fusion at the value and advantage streams, run.@prev_action)
REM to the 122 recipe, seeds 1 and 2, 30M. Compare with the five runs of the recipe (122, 125, 126, 130, 131).
SET "TGCHMZP=%TGCHMZ%>run.@prev_action"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 144. montezuma_revenge 30m seed 1: same as 122 plus the previous action ===
call :find_done 144_mz_prev1_s1
if not defined DONE_DIR call :run_exe "%TGCHMZP%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_144_mz_prev1_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 145. montezuma_revenge 30m seed 2: same as 122 plus the previous action ===
call :find_done 145_mz_prev1_s2
if not defined DONE_DIR call :run_exe "%TGCHMZP%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_145_mz_prev1_s2"

goto :summary


:ram_short
echo %DATE% %TIME% stage 33 needs about 34 GB of RAM but only %AVAIL_MB% MB is available. Reboot, then run this bat again: finished runs are skipped.
goto :beep_forever

:check_ram
SET "AVAIL_MB=0"
for /f %%m in ('powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes)"') do SET "AVAIL_MB=%%m"
exit /b 0

:qrnd
REM 2026-11-14: DropMerge x RND (RFD0116/RFD0123), a short trial. From scratch to 100M; judge at 50M whether to go on.
REM Recipe of 47e (nzrep, seed 1, UQE epsilon 1e-4): nzrep, 47d and 47e (same seed and epsilon) agree within 40 points
REM of Greedy up to 40M. 50a feeds RND the board only (run.@rnd); 50b adds the vector (run.@rnd_vec) to see whether
REM no_drop_timeout_ratio and the previous action make waiting look novel (NoDropTimeout first).
REM The exe is the Atari frame's r125 (HEAD 16449ea8 + RFD0125, = fcaa39b5).
REM A run closed by hand has no 'Stop training requested' and would start again; to go on with 50b, run with qrnd_vec.
call :use_rnd_exe

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 50a. RND on the board only (beta 0.01) from scratch to 100M, 47e recipe (seed 1, UQE epsilon 1e-4) ===
call :find_done dmfb_50a_rnd_grid
if not defined DONE_DIR call :run_exe "%RNDBASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_50a_rnd_grid"

call :wait_disk
echo === ev only 5000 x 5: 50a final ===
call :find_done dmfb_50a_ev_rnd_grid
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_50a_rnd_grid"
if not defined DONE_DIR if defined CKPT call :run_exe "%RNDBASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_50a_ev_rnd_grid"

:qrnd_vec
if not defined RNDVBASE call :use_rnd_exe

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 50b. RND on the board and the vector (beta 0.01) from scratch to 100M, 47e recipe ===
call :find_done dmfb_50b_rnd_vec
if not defined DONE_DIR call :run_exe "%RNDVBASE%" "%BATCH%" run.seed=1 %B100M% %MUNCH% "%NZGMET%" %MTAU3% %GEV% %GMET% %SGMET% %NDT20% %NZNET% %NZACT% %NZREP% %EPS4% %EV8% "%GSEL%" %GACT% %GSES% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_50b_rnd_vec"

call :wait_disk
echo === ev only 5000 x 5: 50b final ===
call :find_done dmfb_50b_ev_rnd_vec
if not defined DONE_DIR call :find_ckpt "run_*_dmfb_50b_rnd_vec"
if not defined DONE_DIR if defined CKPT call :run_exe "%RNDVBASE%" "%BATCH%" run.seed=1 %EVONLY% %GEVONLY% %GMET% %NDT20% %NZNET% "A3.auto_load_file=%CKPT%" %EVBIG% "%GSEL%" %GACT% %GSESBIG% %GMETG% %GMETS% "app.run_name=run_{t}_dmfb_50b_ev_rnd_vec"

goto :summary

:use_rnd_exe
SET "SRC_EXE=bin\%BUILD%\AnetRLRunner.exe"
if not exist "%SRC_EXE%" goto :no_exe
copy /Y "%SRC_EXE%" "bin\%BUILD%\AnetRLRunner_ab12.exe" >nul
if errorlevel 1 goto :no_exe
SET "RNDBASE=run.$=run.@iqn32_stratified>run.@rnd"
SET "RNDVBASE=run.$=run.@iqn32_stratified>run.@rnd>run.@rnd_vec"
exit /b 0


:use_ws
SET "WORKSPACE_ROOT=%DATA_WORKSPACES%\%~1"
SET "WS=--workspace "%WORKSPACE_ROOT%""
SET "RUNS=%WORKSPACE_ROOT%\runs"
if exist "%WORKSPACE_ROOT%\config\_main.txt" exit /b 0
mkdir "%WORKSPACE_ROOT%\config" 2>nul
>"%WORKSPACE_ROOT%\config\_main.txt" echo $include ^<%~2^>
exit /b 0

REM A 100M run writes about 3 GB; wait while C: has less than 6 GB free.
:wait_disk
SET "FREE_GB=0"
for /f %%f in ('powershell -NoProfile -Command "[math]::Floor((Get-PSDrive C).Free/1GB)"') do SET "FREE_GB=%%f"
if %FREE_GB% LSS 6 (
  echo %DATE% %TIME% waiting for disk space: C: has %FREE_GB% GB free, need 6 GB
  ping -n 301 127.0.0.1 >nul
  goto :wait_disk
)
exit /b 0

:find_done
SET "DONE_DIR="
for /f "delims=" %%d in ('dir /b /ad "%RUNS%\run_*_%~1" 2^>nul') do (
  findstr /m /c:"Stop training requested" "%RUNS%\%%d\*.log" >nul 2>&1 && SET "DONE_DIR=%%d"
)
if defined DONE_DIR echo %DATE% %TIME% SKIP %~1 already finished in %DONE_DIR%
exit /b 0

:find_ckpt
SET "CKPT="
SET "CKPT_DIR="
if not "%RUN_EXIT_CODE%"=="0" exit /b 0
for /f "delims=" %%d in ('dir /b /ad /o-n "%RUNS%\%~1" 2^>nul') do if not defined CKPT_DIR SET "CKPT_DIR=%%d"
if not defined CKPT_DIR goto :find_ckpt_missing
if exist "%RUNS%\%CKPT_DIR%\agent_close.anet" SET "CKPT=%RUNS:\=/%/%CKPT_DIR%/agent_close.anet"
if defined CKPT exit /b 0
:find_ckpt_missing
echo %DATE% %TIME% [ERROR] agent_close.anet not found: %RUNS%\%~1 newest=%CKPT_DIR%
SET /A FAILED_RUNS+=1
exit /b 0

:run_exe
echo %DATE% %TIME% START %WS% %*
%RUNNER% %WS% %*
SET "RUN_EXIT_CODE=%ERRORLEVEL%"
if "%RUN_EXIT_CODE%"=="0" goto :run_succeeded
echo %DATE% %TIME% [ERROR] RUN FAILED exit_code=%RUN_EXIT_CODE% args=%*
SET /A FAILED_RUNS+=1
exit /b 0

:run_old
echo %DATE% %TIME% START old %*
%RUNNER_OLD% --config "%CFG_OLD%" %*
SET "RUN_EXIT_CODE=%ERRORLEVEL%"
if "%RUN_EXIT_CODE%"=="0" goto :run_succeeded
echo %DATE% %TIME% [ERROR] RUN FAILED exit_code=%RUN_EXIT_CODE% args=%*
SET /A FAILED_RUNS+=1
exit /b 0

:run_cfg
echo %DATE% %TIME% START "%RC_EXE%" --config "%RC_CFG%" %*
"%RC_EXE%" --config "%RC_CFG%" %*
SET "RUN_EXIT_CODE=%ERRORLEVEL%"
if "%RUN_EXIT_CODE%"=="0" goto :run_succeeded
echo %DATE% %TIME% [ERROR] RUN FAILED exit_code=%RUN_EXIT_CODE% args=%*
SET /A FAILED_RUNS+=1
exit /b 0

:run_succeeded
SET /A SUCCEEDED_RUNS+=1
echo   %DATE% %TIME% END   %*
exit /b 0

:no_exe
echo *** bin\%BUILD%\AnetRLRunner.exe not found or copy failed. Nothing was run.
goto :beep_forever

:beep_forever
powershell -NoProfile -Command "[console]::Beep(1000,800)" >nul 2>&1
ping -n 301 127.0.0.1 >nul
goto :beep_forever
