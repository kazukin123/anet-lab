@echo off
title %~nx0

cd /d "%~dp0runner"
for %%I in ("%~dp0..\data\workspaces") do SET "DATA_WORKSPACES=%%~fI"

SET "QUEUE=mz_r1kl"
if not "%~1"=="" SET "QUEUE=%~1"
if /I "%QUEUE%"=="ll_rnd" goto :skipwait
if /I "%QUEUE%"=="ll_silx" goto :skipwait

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


:ll_silx
copy /Y "bin\%BUILD%\AnetRLRunner.exe" "bin\%BUILD%\AnetRLRunner_ab12ll.exe" >nul
if errorlevel 1 goto :no_exe
SET RUNNER="bin\%BUILD%\AnetRLRunner_ab12ll.exe"
call :use_ws LunarLander-01 LunarLander.txt
SET "LLAPP=app.$=app.batchrun>P1"
SET "LL2M=app.batchrun.exp_exit_step=2000000"
SET "SXMD=run.$=run.@munch>run.@skip"
SET "SXMS=run.$=run.@munch>run.@skip>run.@sil"
SET "SXS=run.$=run.@skip>run.@sil"
SET "SXMMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>metrics.scalar.@munchausen>M1>metrics.scalar.@skip>metrics.scalar.@top_episode"
SET "SXNONE=DefaultDQNAgent.learner.top_episode.enabled=false"
SET "SXTD=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=false"
SET "SXLB=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true"
SET "SXLBTD=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx A s1. LunarLander Munchausen + TempoRL, dynamic reward scale, no top episodes (default), seed 1, 2M ===
call :find_done silx_mh_dyn_s1
if not defined DONE_DIR call :run_exe "%SXMD%" "%LLAPP%" run.seed=1 %LL2M% "app.run_name=run_{t}_silx_mh_dyn_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx B s1. LunarLander Munchausen + TempoRL, fixed reward scale, no top episodes, seed 1, 2M ===
call :find_done silx_mh_fix_s1
if not defined DONE_DIR call :run_exe "%SXMS%" "%LLAPP%" run.seed=1 %LL2M% %SXNONE% "%SXMMET%" "app.run_name=run_{t}_silx_mh_fix_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx C s1. LunarLander Munchausen + TempoRL, fixed reward scale, top episodes with TD, seed 1, 2M ===
call :find_done silx_mh_td_s1
if not defined DONE_DIR call :run_exe "%SXMS%" "%LLAPP%" run.seed=1 %LL2M% %SXTD% "%SXMMET%" "app.run_name=run_{t}_silx_mh_td_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx D s1. LunarLander TempoRL, fixed reward scale, no top episodes, seed 1, 2M ===
call :find_done silx_fix_s1
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=1 %LL2M% %SXNONE% "app.run_name=run_{t}_silx_fix_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx E s1. LunarLander TempoRL, fixed reward scale, top episodes with lower bound, seed 1, 2M ===
call :find_done silx_lb_s1
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=1 %LL2M% %SXLB% "app.run_name=run_{t}_silx_lb_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx F s1. LunarLander TempoRL, fixed reward scale, top episodes with lower bound and TD, seed 1, 2M ===
call :find_done silx_lbtd_s1
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=1 %LL2M% %SXLBTD% "app.run_name=run_{t}_silx_lbtd_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx G s1. LunarLander TempoRL, fixed reward scale, top episodes with TD, seed 1, 2M ===
call :find_done silx_td_s1
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=1 %LL2M% %SXTD% "app.run_name=run_{t}_silx_td_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx A s2. LunarLander Munchausen + TempoRL, dynamic reward scale, no top episodes (default), seed 2, 2M ===
call :find_done silx_mh_dyn_s2
if not defined DONE_DIR call :run_exe "%SXMD%" "%LLAPP%" run.seed=2 %LL2M% "app.run_name=run_{t}_silx_mh_dyn_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx B s2. LunarLander Munchausen + TempoRL, fixed reward scale, no top episodes, seed 2, 2M ===
call :find_done silx_mh_fix_s2
if not defined DONE_DIR call :run_exe "%SXMS%" "%LLAPP%" run.seed=2 %LL2M% %SXNONE% "%SXMMET%" "app.run_name=run_{t}_silx_mh_fix_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx C s2. LunarLander Munchausen + TempoRL, fixed reward scale, top episodes with TD, seed 2, 2M ===
call :find_done silx_mh_td_s2
if not defined DONE_DIR call :run_exe "%SXMS%" "%LLAPP%" run.seed=2 %LL2M% %SXTD% "%SXMMET%" "app.run_name=run_{t}_silx_mh_td_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx D s2. LunarLander TempoRL, fixed reward scale, no top episodes, seed 2, 2M ===
call :find_done silx_fix_s2
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=2 %LL2M% %SXNONE% "app.run_name=run_{t}_silx_fix_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx E s2. LunarLander TempoRL, fixed reward scale, top episodes with lower bound, seed 2, 2M ===
call :find_done silx_lb_s2
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=2 %LL2M% %SXLB% "app.run_name=run_{t}_silx_lb_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx F s2. LunarLander TempoRL, fixed reward scale, top episodes with lower bound and TD, seed 2, 2M ===
call :find_done silx_lbtd_s2
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=2 %LL2M% %SXLBTD% "app.run_name=run_{t}_silx_lbtd_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx G s2. LunarLander TempoRL, fixed reward scale, top episodes with TD, seed 2, 2M ===
call :find_done silx_td_s2
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=2 %LL2M% %SXTD% "app.run_name=run_{t}_silx_td_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx A s3. LunarLander Munchausen + TempoRL, dynamic reward scale, no top episodes (default), seed 3, 2M ===
call :find_done silx_mh_dyn_s3
if not defined DONE_DIR call :run_exe "%SXMD%" "%LLAPP%" run.seed=3 %LL2M% "app.run_name=run_{t}_silx_mh_dyn_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx B s3. LunarLander Munchausen + TempoRL, fixed reward scale, no top episodes, seed 3, 2M ===
call :find_done silx_mh_fix_s3
if not defined DONE_DIR call :run_exe "%SXMS%" "%LLAPP%" run.seed=3 %LL2M% %SXNONE% "%SXMMET%" "app.run_name=run_{t}_silx_mh_fix_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx C s3. LunarLander Munchausen + TempoRL, fixed reward scale, top episodes with TD, seed 3, 2M ===
call :find_done silx_mh_td_s3
if not defined DONE_DIR call :run_exe "%SXMS%" "%LLAPP%" run.seed=3 %LL2M% %SXTD% "%SXMMET%" "app.run_name=run_{t}_silx_mh_td_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx D s3. LunarLander TempoRL, fixed reward scale, no top episodes, seed 3, 2M ===
call :find_done silx_fix_s3
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=3 %LL2M% %SXNONE% "app.run_name=run_{t}_silx_fix_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx E s3. LunarLander TempoRL, fixed reward scale, top episodes with lower bound, seed 3, 2M ===
call :find_done silx_lb_s3
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=3 %LL2M% %SXLB% "app.run_name=run_{t}_silx_lb_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx F s3. LunarLander TempoRL, fixed reward scale, top episodes with lower bound and TD, seed 3, 2M ===
call :find_done silx_lbtd_s3
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=3 %LL2M% %SXLBTD% "app.run_name=run_{t}_silx_lbtd_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === ll_silx G s3. LunarLander TempoRL, fixed reward scale, top episodes with TD, seed 3, 2M ===
call :find_done silx_td_s3
if not defined DONE_DIR call :run_exe "%SXS%" "%LLAPP%" run.seed=3 %LL2M% %SXTD% "app.run_name=run_{t}_silx_td_s3"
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
SET "TGQ=DefaultDQNAgent.learner.replay_ratio=8 DefaultDQNAgent.model.hard_update_interval=250 DefaultDQNAgent.learner.per_alpha=0.5 DefaultDQNAgent.learner.per_beta.start=0.5 DefaultDQNAgent.learner.per_beta.end=0.5"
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


:mz_g99dec
:mz_rr4
:mz_g99
:mz_seed2
:mz_n10
:mz_rfd0191
:mz_r1ksil
SET "MZSRC=bin\%BUILD%\AnetRLRunner.exe"
goto :mz_copy
:mz_r1kl
SET "MZSRC=bin\%BUILD%\AnetRLRunner_s220.exe"
goto :mz_copy
:mz_seed3
:mz_n10c
:mz_r1k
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
SET "TGQ=DefaultDQNAgent.learner.replay_ratio=8 DefaultDQNAgent.model.hard_update_interval=250 DefaultDQNAgent.learner.per_alpha=0.5 DefaultDQNAgent.learner.per_beta.start=0.5 DefaultDQNAgent.learner.per_beta.end=0.5"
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
SET "TGQ4=DefaultDQNAgent.learner.replay_ratio=4 DefaultDQNAgent.model.hard_update_interval=125 DefaultDQNAgent.learner.per_alpha=0.5 DefaultDQNAgent.learner.per_beta.start=0.5 DefaultDQNAgent.learner.per_beta.end=0.5"
SET "TGEV4=run.eval_schedule.[eval].interval=31264 run.eval_schedule.[greedy].interval=15625 run.eval_schedule.[greedy_single].interval=0"
SET "PL1R4=metrics.scalar.[34_agent_plasticity/41_probe_dormant_ratio]=$agent plasticity_probe_dormant_ratio @learn $learn_step interval:2500"
SET "PL2R4=metrics.scalar.[34_agent_plasticity/42_probe_dead_ratio]=$agent plasticity_probe_dead_ratio @learn $learn_step interval:2500"
SET "PL3R4=metrics.scalar.[34_agent_plasticity/43_probe_feature_norm]=$agent plasticity_probe_feature_norm @learn $learn_step interval:2500"
SET "PL4R4=metrics.scalar.[34_agent_plasticity/44_probe_srank]=$agent plasticity_probe_srank @learn $learn_step interval:2500"
SET "PL5R4=metrics.scalar.[34_agent_plasticity/45_probe_srank_ratio]=$agent plasticity_probe_srank_ratio @learn $learn_step interval:2500"
SET "G99ONLY=DefaultDQNAgent.learner.intrinsic.discount_mode=separate DefaultDQNAgent.learner.intrinsic.gamma=0.99"
SET "NEONLY=DefaultDQNAgent.learner.intrinsic.terminal_mode=non_episodic"
SET "EVCHK=DefaultDQNAgent.learner.enabled=false app.save_agent_on_close=false run.train.num_envs=1 DefaultDQNAgent.actor.[train].policy.spatial.enabled=false run.eval.[greedy].eval_batch_size=16 run.eval.[greedy].eval_episodes=64 run.eval_schedule.[greedy].interval=10 run.eval_schedule.[greedy].warmup_count=0 run.eval_schedule.[eval].interval=0 run.eval_schedule.[greedy_single].interval=0 run.eval_schedule.[eval_target].interval=0 app.batchrun.exp_exit_step=12"
SET "EV18K=run.eval.[greedy].env.max_episode_frames=18000"
SET "N10=DefaultDQNAgent.learner.n_step=10"
SET "REUSE4=DefaultDQNAgent.intrinsic.learn.mode=rollout DefaultDQNAgent.intrinsic.learn.rollout.length=128 DefaultDQNAgent.intrinsic.learn.rollout.epochs=4 DefaultDQNAgent.intrinsic.learn.rollout.ratio=4 DefaultDQNAgent.intrinsic.learn.rollout.batch_size=128"
SET "LR3E4=DefaultDQNAgent.intrinsic.rnd.learning_rate=3e-4"
SET "BURDA=DefaultDQNAgent.intrinsic.rnd.error_norm.mode=none DefaultDQNAgent.intrinsic.rnd.error_norm.none.warmup_steps=200000 DefaultDQNAgent.intrinsic.use_done_mask=false DefaultDQNAgent.intrinsic.reward_scaler.use_dynamic_scaling=true DefaultDQNAgent.intrinsic.reward_scaler.dynamic_mode=return_std DefaultDQNAgent.intrinsic.beta=0.5"
SET "SEMA=DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.average_mode=ema"
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "ROLL1K=DefaultDQNAgent.intrinsic.learn.mode=rollout DefaultDQNAgent.intrinsic.learn.rollout.length=128 DefaultDQNAgent.intrinsic.learn.rollout.epochs=4 DefaultDQNAgent.intrinsic.learn.rollout.ratio=1.0 DefaultDQNAgent.intrinsic.learn.rollout.batch_size=1024"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "MZT4=E1.game=montezuma_revenge run.seed=4 run.eval.[greedy].eval_episodes=16"
if /I "%QUEUE%"=="mz_rr4" goto :mz_rr4_stages
if /I "%QUEUE%"=="mz_g99dec" goto :mz_g99dec_stages
if /I "%QUEUE%"=="mz_seed2" goto :mz_seed2_stages
if /I "%QUEUE%"=="mz_n10" goto :mz_n10_stages
if /I "%QUEUE%"=="mz_rfd0191" goto :mz_rfd0191_stages
if /I "%QUEUE%"=="mz_n10c" goto :mz_n10c_stages
if /I "%QUEUE%"=="mz_seed3" goto :mz_seed3_stages
if /I "%QUEUE%"=="mz_r1k" goto :mz_r1k_stages
if /I "%QUEUE%"=="mz_r1ksil" goto :mz_r1ksil_stages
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

:mz_g99dec_stages
SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_g99ne_rr4_s2 (stage 35), 64 games capped at 108,000 frames ===
call :find_done mz_rr4s2_ev108k
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_g99ne_rr4_s2"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_rr4s2_ev108k"

SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_g99ne_rr4_s2 (stage 35), 64 games capped at 18,000 frames ===
call :find_done mz_rr4s2_ev18k
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_g99ne_rr4_s2"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% %EV18K% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_rr4s2_ev18k"

SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_r121_g99ne_s1 (RR8 merge), 64 games capped at 108,000 frames ===
call :find_done mz_r8s1_ev108k
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_r121_g99ne_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_r8s1_ev108k"

SET "RUN_EXIT_CODE=0"
echo === ev only: Greedy of the final weights of mz_tg_r121_g99ne_s1 (RR8 merge), 64 games capped at 18,000 frames ===
call :find_done mz_r8s1_ev18k
if not defined DONE_DIR call :find_ckpt "run_*_mz_tg_r121_g99ne_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" %EVCHK% %EV18K% "DefaultDQNAgent.auto_load_file=%CKPT%" "app.run_name=run_{t}_mz_r8s1_ev18k"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 38. montezuma_revenge 30m seed 1: same as mz_tg_vd_rr4_s1 but a separate intrinsic discount 0.99, the intrinsic value still cut at game over (the discount half of G99NE) ===
call :find_done mz_tg_g99_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99ONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99_rr4_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 39. montezuma_revenge 30m seed 1: same as mz_tg_vd_rr4_s1 but the intrinsic value not cut at game over, the intrinsic discount shared (the terminal half of G99NE) ===
call :find_done mz_tg_ne_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %NEONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_ne_rr4_s1"
goto :summary

:mz_seed2_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 42. montezuma_revenge 30m seed 2: same as mz_tg_ne_rr4_s1 (stage 39) ===
call :find_done mz_tg_ne_rr4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %NEONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_ne_rr4_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 43. montezuma_revenge 30m seed 2: same as mz_tg_g99_rr4_s1 (stage 38) ===
call :find_done mz_tg_g99_rr4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99ONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99_rr4_s2"
goto :summary

:mz_n10_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 44. montezuma_revenge 30m seed 1: same as mz_tg_g99ne_rr4_s1 (stage 34) but n-step 10 ===
call :find_done mz_g99ne_n10_rr4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_g99ne_n10_rr4_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 45. montezuma_revenge 30m seed 2: same as 44 (stage 35 with n-step 10) ===
call :find_done mz_g99ne_n10_rr4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_g99ne_n10_rr4_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 43. montezuma_revenge 30m seed 2: same as mz_tg_g99_rr4_s1 (stage 38) ===
call :find_done mz_tg_g99_rr4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99ONLY% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_g99_rr4_s2"
goto :summary

:mz_rfd0191_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 46. montezuma_revenge 30m seed 1: same as 44 (n-step 10) but the RND predictor learns from rollouts of 128 intakes, 4 epochs, each observation 4 times in batches of 128 ===
call :find_done mz_n10_reuse4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %REUSE4% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_reuse4_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 47. montezuma_revenge 30m seed 1: same as 44 but the RND predictor learning rate 3e-4 ===
call :find_done mz_n10_lr3e4_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %LR3E4% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_lr3e4_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 48. montezuma_revenge 30m seed 1: same as 44 but the intrinsic reward of Burda et al.: the error not divided by its statistics, divided by the std of the intrinsic return, not zeroed at done, beta 0.5 ===
call :find_done mz_n10_burda_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burda_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 49. montezuma_revenge 30m seed 1: same as 44 but the RND predictor learns as Burda et al.: rollouts of 128 intakes, 4 epochs, each observation once in batches of 1,024 ===
call :find_done mz_n10_rl1024_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %ROLL1K% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_rl1024_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 50. montezuma_revenge 30m seed 1: same as 44 but both 48 and 49 (the Burda et al. form) ===
call :find_done mz_n10_burdarl_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %ROLL1K% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burdarl_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 51. montezuma_revenge 30m seed 2: same as 48 (the intrinsic reward of Burda et al.) ===
call :find_done mz_n10_burda_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burda_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 52. montezuma_revenge 30m seed 2: same as 46 (the RND predictor learns from rollouts, each observation 4 times) ===
call :find_done mz_n10_reuse4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %REUSE4% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_reuse4_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 53. montezuma_revenge 30m seed 2: same as 47 (the RND predictor learning rate 3e-4) ===
call :find_done mz_n10_lr3e4_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %LR3E4% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_lr3e4_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 54. montezuma_revenge 30m seed 2: same as 49 (the RND predictor learns as Burda et al.) ===
call :find_done mz_n10_rl1024_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %ROLL1K% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_rl1024_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 55. montezuma_revenge 30m seed 2: same as 50 (both 48 and 49) ===
call :find_done mz_n10_burdarl_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %ROLL1K% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burdarl_s2"
goto :summary

:mz_n10c_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 59. montezuma_revenge 30m seed 2: same as 56 (RND error statistics are an EMA) ===
call :find_done mz_n10_sema_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %SEMA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_sema_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 55. montezuma_revenge 30m seed 2: same as 50 (both 48 and 49) ===
call :find_done mz_n10_burdarl_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %ROLL1K% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burdarl_s2"
goto :summary

:mz_seed3_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 80. montezuma_revenge 30m seed 1: same as 44 (n-step 10) but the game score not clipped (2,000 for the skull and 3,000 for the enemy past room 7 are no longer both 1) ===
call :find_done mz_n10_noclip_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% AtariEnv.reward.mode=raw "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_noclip_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 76. montezuma_revenge 30m seed 3: same as 56 and 59 (RND error statistics are an EMA) ===
call :find_done mz_n10_sema_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %SEMA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_sema_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 77. montezuma_revenge 30m seed 3: same as 48 and 51 (the intrinsic reward of Burda et al.) ===
call :find_done mz_n10_burda_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_n10_burda_s3"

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

:mz_r1k_stages
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 84. montezuma_revenge 30m seed 1: same as 83 (the game score not clipped, scaled by 1/1000) plus the intrinsic reward of Burda et al. as in 48, 51 and 77 ===
call :find_done mz_r1k_burda_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001 "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_burda_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 85. montezuma_revenge 30m seed 2: same as 83 (the game score not clipped, scaled by 1/1000) ===
call :find_done mz_noclip_r1k_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001 "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_noclip_r1k_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 86. montezuma_revenge 30m seed 2: same as 84 (83 plus the intrinsic reward of Burda et al.) ===
call :find_done mz_r1k_burda_s2
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001 "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_burda_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 87. montezuma_revenge 30m seed 3: same as 83 (the game score not clipped, scaled by 1/1000) ===
call :find_done mz_noclip_r1k_s3
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %STK% AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001 "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_noclip_r1k_s3"

goto :summary

:mz_r1ksil_stages
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "R1K=AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001"
SET "SILLB=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 93. montezuma_revenge 30m seed 1: same as 84 (the game score not clipped, scaled by 1/1000, the intrinsic reward of Burda et al.) plus the top episode memory with the lower bound loss as in 90 ===
call :find_done mz_r1k_sillb_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SILLB% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_r1k_sillb_s1"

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
goto :summary

:mz_r1kl_stages
call :use_ws AtariRnd-02 Atari.txt
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "VDMETSA=%VDMET%>metrics.scalar.@sail"
SET "R1K=AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001"
SET "ELIFE=E1.episodic_life=true"
SET "SAILALL=DefaultDQNAgent.learner.sail.enabled=true DefaultDQNAgent.learner.sail.truncation_mode=terminal"
SET "MZT3=E1.game=montezuma_revenge run.seed=3 run.eval.[greedy].eval_episodes=16"
SET "TGCHMZ=%TGCH%>run.@montezuma_columns"
SET "MEMLBTD=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "TOPM=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "TDS=DefaultDQNAgent.learner.top_episode.td.mode=sail"
SET "MGON=DefaultDQNAgent.learner.top_episode.margin.enabled=true"
SET "FRESH=DefaultDQNAgent.learner.top_episode.tie.mode=fresh_shorter"
SET "EXTB=DefaultDQNAgent.learner.intrinsic.extrinsic_bootstrap_mode=extrinsic"
SET "UQETR=DefaultDQNAgent.actor.[train].policy.policy_type=UQE"
SET "VDMETSAT=%VDMETSA%>metrics.scalar.@top_episode"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
SET "EPS05=DefaultDQNAgent.actor.[train].policy.spatial.epsilon.first=0.05 DefaultDQNAgent.actor.[train].policy.spatial.epsilon.last=0.05"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 125. montezuma_revenge 50m seed 2: same as 122 (the train actor chooses actions by UQE) ===
call :find_done 125_mz_uqe_s2
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT2% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_125_mz_uqe_s2"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 126. montezuma_revenge 50m seed 3: same as 122 (the train actor chooses actions by UQE) ===
call :find_done 126_mz_uqe_s3
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT3% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_126_mz_uqe_s3"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 127. montezuma_revenge 50m seed 1: same as 113 but the train actor uses epsilon 0.05 on every lane ===
call :find_done 127_mz_eps05_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %EPS05% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_127_mz_eps05_s1"

SET "MZT4=E1.game=montezuma_revenge run.seed=4 run.eval.[greedy].eval_episodes=16"
SET "UQELAD=DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first=0.4 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.last=0.01"
SET "UQEANN=DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.type=phased DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[spread].type=linear DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[spread].start=1.0 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[spread].end=0.4 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[spread].steps=1000000 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[lower].type=linear DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[lower].start=0.4 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[lower].end=0.1 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phase.[lower].steps=9000000 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.last.type=linear DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.last.start=1.0 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.last.end=0 DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.last.steps=1000000"
SET "UQEANNP=DefaultDQNAgent.actor.[train].policy.spatial.uqe.epsilon.first.phases=spread lower"
SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 128. montezuma_revenge 30m seed 1: same as 122 but the UQE epsilon is a 0.01-0.4 ladder over the lanes ===
call :find_done 128_mz_uqe_lad_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% %UQELAD% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_128_mz_uqe_lad_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 129. montezuma_revenge 30m seed 1: same as 122 but the UQE epsilon ladder goes from 1.0 to 0-0.4 in 1M and to 0-0.1 by 10M ===
call :find_done 129_mz_uqe_anneal_s1
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% %UQEANN% "%UQEANNP%" "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_129_mz_uqe_anneal_s1"

SET "RUN_EXIT_CODE=0"
call :wait_disk
echo === 130. montezuma_revenge 30m seed 4: same as 122 ===
call :find_done 130_mz_uqe_s4
if not defined DONE_DIR call :run_exe "%TGCHMZ%" %MZT4% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %SAILALL% %UQETR% "%VDMETSA%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_130_mz_uqe_s4"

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
