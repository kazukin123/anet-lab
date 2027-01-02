@echo off
title %~nx0

cd /d "%~dp0runner"
for %%I in ("%~dp0..\data\workspaces") do SET "DATA_WORKSPACES=%%~fI"

SET "BUILD=Release"

:waitprev
tasklist /FI "IMAGENAME eq AnetRLRunner*" 2>nul | find /I "AnetRLRunner" >nul
if not errorlevel 1 (
  ping -n 31 127.0.0.1 >nul
  goto :waitprev
)
ping -n 16 127.0.0.1 >nul
tasklist /FI "IMAGENAME eq AnetRLRunner*" 2>nul | find /I "AnetRLRunner" >nul
if not errorlevel 1 goto :waitprev

if not exist "bin\%BUILD%\AnetRLRunner.exe" goto :no_exe
copy /Y "bin\%BUILD%\AnetRLRunner.exe" "bin\%BUILD%\AnetRLRunner_ab.exe" >nul
if errorlevel 1 goto :no_exe
if not exist "bin\%BUILD%\AnetRLRunner_ab.exe" goto :no_exe

SET RUNNER="bin\%BUILD%\AnetRLRunner_ab.exe"

SET /A SUCCEEDED_RUNS=0
SET /A FAILED_RUNS=0

SET "A5=run.@v5_iqn_impala_x2>run.@a5>run.@a5_apex>run.@va_base"
SET "RR1=run.@hard125>run.@munch"
SET "RR4=run.@hard500>run.@rr4>run.@munch"
SET "RF=run.@rfit>run.@a5_metrics"
SET "RT=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@to_100m>run.@batch"
SET "RT50=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@eval2ch_r1_50m>run.@batch"
SET "SE=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@batch"

SET "RT50NZ=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@eval2ch_r1_50m>run.@nz_learning>run.@batch"
SET "EPS0=A2.actor.[train].policy.spatial.enabled=false A2.actor.[train].policy.epsilon=0 A2.actor.[train].policy.epsilon.start=0 A2.actor.[train].policy.spatial.epsilon.first=0 A2.actor.[train].policy.epsilon.end=0 A2.actor.[train].policy.spatial.epsilon.last=0"
SET "NZSIG=net.block.[AtariHeadFC512].noisy.sigma0=0.87 A2.head.projection.noisy.sigma0=1.2"
SET "BOMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@breakout>metrics.scalar.@munchausen>metrics.scalar.@replay_fit>M1>M2>metrics.scalar.@noisy"
SET "BOMET0=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@breakout>metrics.scalar.@munchausen>metrics.scalar.@replay_fit>M1>M2"
SET "NOCLIP=E1.reward.mode=raw A3.reward_scaler.constant_scale=0.005"
SET "ELIFE=E1.episodic_life=true"
SET "STICKY0=E1.repeat_action_probability=0"
SET "UQE=A2.actor.[train].policy.policy_type=UQE"
SET "RT30=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@eval2ch_r1_50m>run.@to_30m>run.@batch"
SET "LOWEPS=A2.actor.[train].policy.epsilon=0.05 A2.actor.[train].policy.epsilon.start=0.05 A2.actor.[train].policy.spatial.epsilon.first=0.05 A2.actor.[train].policy.epsilon.end=0.0001 A2.actor.[train].policy.spatial.epsilon.last=0.0001 A2.actor.[train].policy.uqe.epsilon.end=0.0001 A2.actor.[train].policy.spatial.uqe.epsilon.last=0.0001"
SET "PERHI=A2.learner.per.alpha=0.6 A2.learner.per.beta.start=0.4 A2.learner.per.beta.end=1.0"
SET "BOSS=%STICKY0% %LOWEPS% %NOCLIP% %PERHI%"
SET "N10=A2.learner.n_step=10"
SET "G999=A2.learner.gamma=0.999"
SET "UQB=%STICKY0% %NOCLIP% %PERHI% %UQE%"
SET "UQHI=A2.actor.[train].policy.uqe.epsilon=0.4 A2.actor.[train].policy.uqe.epsilon.start=0.4 A2.actor.[train].policy.spatial.uqe.epsilon.first=0.4 A2.actor.[train].policy.uqe.epsilon.end=0.01 A2.actor.[train].policy.spatial.uqe.epsilon.last=0.01"
SET "UQLO=A2.actor.[train].policy.uqe.epsilon=0.05 A2.actor.[train].policy.uqe.epsilon.start=0.05 A2.actor.[train].policy.spatial.uqe.epsilon.first=0.05 A2.actor.[train].policy.uqe.epsilon.end=0.0001 A2.actor.[train].policy.spatial.uqe.epsilon.last=0.0001"
SET "UQ99=A2.actor.[train].policy.uqe.tau=0.99 A2.actor.[train].policy.uqe.tau.start=0.99 A2.actor.[train].policy.spatial.uqe.tau.first=0.99 A2.actor.[train].policy.uqe.tau.end=0.9 A2.actor.[train].policy.spatial.uqe.tau.last=0.9"
SET "OPT=A3.use_optimistic_target=true"
SET "RT10=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@eval2ch_r1_50m>run.@to_10m>run.@batch"
SET "RT10RND=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@eval2ch_r1_50m>run.@to_10m>run.@rnd>run.@batch"
SET "EVFIX=DefaultDQNAgent.actor.[eval].policy.tau_rule.sample_mode=fixed"
SET "R123=DefaultDQNAgent.intrinsic.beta=0.1 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000"
SET "R123EMA=%R123% DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.average_mode=ema"
SET "R123CE=DefaultDQNAgent.intrinsic.beta=0.1 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=0 DefaultDQNAgent.intrinsic.rnd.predictor.warmup_steps=12800"
SET "R123NC=DefaultDQNAgent.intrinsic.beta=0.01 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.use_centering=false"
SET "R123B003=DefaultDQNAgent.intrinsic.beta=0.03 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000"
SET "B003W1M=DefaultDQNAgent.intrinsic.beta=0.03 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=1000000"
SET "B1K=A2.learner.replay_batch_size=1024"
SET "RT10V=run.$=%A5%>%RR1%>%RF%>run.@cap2m>run.@eval2ch_r1>run.@eval2ch_r1_50m>run.@to_10m>run.@vitva>run.@batch"
SET "SENZ=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@nz_learning>run.@batch"
SET "NZSIGSE=net.block.[AtariHeadFC512].noisy.sigma0=1.1 A2.head.projection.noisy.sigma0=1.2"
SET "BTRENV=run.train.num_envs=64 A2.learner.replay_capacity=1048576 A2.actor.[train].sync_interval=1"
SET "BTREPS=A2.actor.[train].policy.spatial.enabled=false A2.actor.[train].policy.epsilon=1.0 A2.actor.[train].policy.epsilon.start=1.0 A2.actor.[train].policy.spatial.epsilon.first=1.0 A2.actor.[train].policy.epsilon.end=0.01 A2.actor.[train].policy.spatial.epsilon.last=0.01 A2.actor.[train].policy.epsilon.type=linear A2.actor.[train].policy.epsilon.steps=4000000"
SET "BTRNZ=net.block.[AtariHeadFC512].init.mode=default net.block.[AtariHeadFC512].noisy.sigma0=0.5 A2.head.init.mode=default A2.head.projection.noisy.sigma0=0.5"
SET "SENZPA=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@nz_learning>run.@pixel_area>run.@batch"
SET "ALNINIT=net.block.[AtariImpalaConv32].init.mode=default net.block.[AtariImpalaConv64].init.mode=default net.block.[AtariImpalaRes32SN].init1.mode=default net.block.[AtariImpalaRes32SN].init2.mode=default net.block.[AtariImpalaRes64SN].init1.mode=default net.block.[AtariImpalaRes64SN].init2.mode=default net.block.[AtariIQNTauProj2304].init.mode=default"
SET "ALNM=A2.learner.munchausen.log_policy_mode=online"
SET "WLAD=A2.actor.[train].policy.spatial.enabled=true A2.actor.[train].policy.spatial.epsilon.first=0.4 A2.actor.[train].policy.spatial.epsilon.last=0"
SET "LADEXP=A2.actor.[train].policy.spatial.enabled=true A2.actor.[train].policy.spatial.epsilon.first.type=exponential A2.actor.[train].policy.spatial.epsilon.first.start=0.4 A2.actor.[train].policy.spatial.epsilon.first.end=0 A2.actor.[train].policy.spatial.epsilon.first.time_constant=5000000 A2.actor.[train].policy.spatial.epsilon.last=0"
SET "BTREPSPH=A2.actor.[train].policy.spatial.enabled=false A2.actor.[train].policy.epsilon.type=phased "A2.actor.[train].policy.epsilon.phases=decay off" A2.actor.[train].policy.epsilon.phase.[decay].type=exponential A2.actor.[train].policy.epsilon.phase.[decay].start=1.0 A2.actor.[train].policy.epsilon.phase.[decay].end=0.01 A2.actor.[train].policy.epsilon.phase.[decay].time_constant=2000000 A2.actor.[train].policy.epsilon.phase.[decay].steps=25000000 A2.actor.[train].policy.epsilon.phase.[off].type=constant A2.actor.[train].policy.epsilon.phase.[off].value=0 A2.actor.[train].policy.epsilon.phase.[off].steps=1"
SET "SENZPASK=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@nz_learning>run.@pixel_area>run.@skip>run.@batch"
SET "SKIPMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@munchausen>metrics.scalar.@replay_fit>M1>M2>metrics.scalar.@noisy>metrics.scalar.@skip"
SET "MERGE=DefaultDQNAgent.learner.skip.feature_gradient=merge"
SET "FW10=app.batchrun.exp_exit_step=10000000 run.eval_schedule.[greedy].interval=15781"
SET "EVTAU=DefaultDQNAgent.learner.enabled=false app.save_agent_on_close=false run.train.num_envs=1 app.batchrun.exp_exit_step=5 run.eval_schedule.[eval].interval=10 run.eval_schedule.[greedy].interval=10 run.eval_schedule.[greedy_single].interval=10 run.eval.[eval].eval_batch_size=16 run.eval.[eval].eval_episodes=100 run.eval.[greedy].eval_batch_size=16 run.eval.[greedy].eval_episodes=100 run.eval.[greedy_single].eval_batch_size=16 run.eval.[greedy_single].eval_episodes=100 DefaultDQNAgent.actor.[eval].policy.tau_rule.sample_mode=random DefaultDQNAgent.actor.[greedy].policy.tau_rule.sample_mode=random DefaultDQNAgent.actor.[greedy_single].policy.tau_rule.sample_mode=fixed run.eval_schedule.[eval].warmup_count=0 run.eval_schedule.[greedy].warmup_count=0 run.eval_schedule.[greedy_single].warmup_count=0"

SET "VD003=DefaultDQNAgent.intrinsic.value_mode=decomposed DefaultDQNAgent.intrinsic.reward_scaler.constant_scale=0.03 DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000"
SET "VDMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@munchausen>metrics.scalar.@replay_fit>M1>M2>metrics.scalar.@value_decomposition"
SET "VDG1=metrics.scalar.[77_agent_value/41_greedy_disagree]=extrinsic_q_session_argmax_disagreement_rate $eval.[greedy] $actor @session_end"
SET "VDG2=metrics.scalar.[77_agent_value/42_greedy_regret]=extrinsic_q_session_regret_mean $eval.[greedy] $actor @session_end"
SET "VDG3=metrics.scalar.[77_agent_value/43_greedy_ext_gap]=extrinsic_q_session_gap_mean $eval.[greedy] $actor @session_end"
SET "VDG4=metrics.scalar.[77_agent_value/44_greedy_int_gap]=intrinsic_q_session_gap_mean $eval.[greedy] $actor @session_end"
SET "K32=DefaultDQNAgent.actor.[train].policy.tau_rule.num_taus=32 DefaultDQNAgent.actor.[eval].policy.tau_rule.num_taus=32"
SET "TGCH=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@to_30m>run.@rnd>run.@batch"
SET "TGQ=DefaultDQNAgent.learner.replay_ratio=8 DefaultDQNAgent.model.hard_update_interval=250 DefaultDQNAgent.learner.per.alpha=0.5 DefaultDQNAgent.learner.per.beta.start=0.5 DefaultDQNAgent.learner.per.beta.end=0.5"
SET "TGEV=run.eval_schedule.[eval].interval=62528 run.eval_schedule.[greedy].interval=31250 run.eval_schedule.[greedy_single].interval=31250"
SET "TGRND=DefaultDQNAgent.intrinsic.learn.intake.ratio=1 DefaultDQNAgent.intrinsic.learn.intake.batch_size=128"
SET "MZT=E1.game=montezuma_revenge run.seed=1 run.eval.[greedy].eval_episodes=16"
SET "NMDD=DefaultDQNAgent.learner.munchausen.enabled=false DefaultDQNAgent.learner.use_double_dqn=true"
SET "VD=DefaultDQNAgent.intrinsic.value_mode=decomposed DefaultDQNAgent.intrinsic.reward_scaler.constant_scale=0.01 DefaultDQNAgent.intrinsic.beta=1"
SET "G99NE=DefaultDQNAgent.learner.intrinsic.discount_mode=separate DefaultDQNAgent.learner.intrinsic.gamma=0.99 DefaultDQNAgent.learner.intrinsic.terminal_mode=non_episodic"
SET "FGS=DefaultDQNAgent.learner.intrinsic.feature_gradient=split"
SET "PL1=metrics.scalar.[34_agent_plasticity/41_probe_dormant_ratio]=$agent plasticity_probe_dormant_ratio @learn $learn_step interval:5000"
SET "PL2=metrics.scalar.[34_agent_plasticity/42_probe_dead_ratio]=$agent plasticity_probe_dead_ratio @learn $learn_step interval:5000"
SET "PL3=metrics.scalar.[34_agent_plasticity/43_probe_feature_norm]=$agent plasticity_probe_feature_norm @learn $learn_step interval:5000"
SET "PL4=metrics.scalar.[34_agent_plasticity/44_probe_srank]=$agent plasticity_probe_srank @learn $learn_step interval:5000"
SET "PL5=metrics.scalar.[34_agent_plasticity/45_probe_srank_ratio]=$agent plasticity_probe_srank_ratio @learn $learn_step interval:5000"
SET "MZW=DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000"
SET "RBWTG=run.$=%A5%>run.@hard125>run.@munch>%RF%>run.@cap2m>run.@eval2ch_r1>run.@to_100m>run.@rainbow_like>run.@rnd>run.@rnd_taiga>run.@batch"
SET "FP32=DefaultDQNAgent.learner.use_amp=false DefaultDQNAgent.learner.use_amp_bf16=false"
SET "EPSH=DefaultDQNAgent.actor.[train].policy.epsilon.type=phased DefaultDQNAgent.actor.[train].policy.epsilon.phase.[hold].value=1.0 DefaultDQNAgent.actor.[train].policy.epsilon.phase.[hold].steps=20000 DefaultDQNAgent.actor.[train].policy.epsilon.phase.[decay].type=linear DefaultDQNAgent.actor.[train].policy.epsilon.phase.[decay].start=1.0 DefaultDQNAgent.actor.[train].policy.epsilon.phase.[decay].end=0.01 DefaultDQNAgent.actor.[train].policy.epsilon.phase.[decay].steps=250000"
SET "EPSHP=DefaultDQNAgent.actor.[train].policy.epsilon.phases=hold decay"
SET "ASYNC1=A2.actor.[train].sync_interval=1"
SET "MZR2=E1.game=montezuma_revenge run.seed=2 run.train.num_envs=4"
SET "E64=run.train.num_envs=64 A2.actor.[train].sync_interval=800"
SET "RBW=run.$=%A5%>run.@hard125>run.@munch>%RF%>run.@cap2m>run.@eval2ch_r1>run.@to_100m>run.@rainbow_like>run.@batch"
SET "DQIQN=DefaultDQNAgent.learner.per.enabled=false DefaultDQNAgent.learner.learning_rate=5e-5 DefaultDQNAgent.learner.adam_eps=3.125e-4 DefaultDQNAgent.learner.iqn.current_taus.num_taus=64 DefaultDQNAgent.learner.iqn.target_taus.num_taus=64 DefaultDQNAgent.actor.[train].policy.tau_rule.num_taus=32 DefaultDQNAgent.actor.[eval].policy.tau_rule.num_taus=32 DefaultDQNAgent.actor.[greedy].policy.tau_rule.num_taus=32"
SET "NOGS=run.eval_schedule.[greedy_single].interval=0"
SET "BO1=E1.game=breakout run.seed=1 run.train.num_envs=4"
SET "BO2=E1.game=breakout run.seed=2 run.train.num_envs=4"
SET "QB1=E1.game=qbert run.seed=1 run.train.num_envs=4"
SET "PAD221=net.block.[AtariConv32].conv.padding=2 net.block.[AtariConv64].conv.padding=2 net.block.[AtariConv64Final].conv.padding=1"
SET "INITDEF=net.block.[AtariConv32].init.mode=default net.block.[AtariConv64].init.mode=default net.block.[AtariConv64Final].init.mode=default net.block.[AtariLinear512].init.mode=default net.block.[AtariIQNTauProj512].init.mode=default DefaultDQNAgent.head.init.mode=default"
SET "INITVS=net.block.[AtariConv32].init.mode=variance_scaling net.block.[AtariConv32].init.variance_scale=0.5773502691896258 net.block.[AtariConv64].init.mode=variance_scaling net.block.[AtariConv64].init.variance_scale=0.5773502691896258 net.block.[AtariConv64Final].init.mode=variance_scaling net.block.[AtariConv64Final].init.variance_scale=0.5773502691896258 net.block.[AtariLinear512].init.mode=variance_scaling net.block.[AtariLinear512].init.variance_scale=0.5773502691896258 net.block.[AtariIQNTauProj512].init.mode=variance_scaling net.block.[AtariIQNTauProj512].init.variance_scale=0.5773502691896258 DefaultDQNAgent.head.init.mode=variance_scaling DefaultDQNAgent.head.init.variance_scale=0.5773502691896258"
SET "DQ7744=DefaultDQNAgent.$=@baseline>@iqn7744>A1>@bf16>A2>A3"
SET "NATFLAT=DefaultDQNAgent.net.branch.[main_feature].$=net.branch.@AtariNatureFlat"
SET "POSTFC=DefaultDQNAgent.net.body.output.[features]=value_stream"
SET "INITVS7744=net.block.[AtariConv32].init.mode=variance_scaling net.block.[AtariConv32].init.variance_scale=0.5773502691896258 net.block.[AtariConv64].init.mode=variance_scaling net.block.[AtariConv64].init.variance_scale=0.5773502691896258 net.block.[AtariConv64Final].init.mode=variance_scaling net.block.[AtariConv64Final].init.variance_scale=0.5773502691896258 net.block.[AtariIQNTauProj7744].init.mode=variance_scaling net.block.[AtariIQNTauProj7744].init.variance_scale=0.5773502691896258 net.block.[AtariHeadFC512].init.mode=variance_scaling net.block.[AtariHeadFC512].init.variance_scale=0.5773502691896258 DefaultDQNAgent.head.init.mode=variance_scaling DefaultDQNAgent.head.init.variance_scale=0.5773502691896258"
SET "NOTF32=backend.use_tf32_cublas=false backend.use_tf32_cudnn=false"
SET "TGTRND=DefaultDQNAgent.target_policy.tau_rule.sample_mode=random"
SET "RBWRND=run.$=%A5%>run.@hard125>run.@munch>%RF%>run.@cap2m>run.@eval2ch_r1>run.@to_100m>run.@rainbow_like>run.@rnd>run.@batch"
SET "RNDKG=DefaultDQNAgent.intrinsic.beta=0.01 DefaultDQNAgent.intrinsic.learn.mode=rollout DefaultDQNAgent.intrinsic.learn.rollout.epochs=1 DefaultDQNAgent.intrinsic.learn.rollout.batch_size=128"
SET "RNDRL=DefaultDQNAgent.intrinsic.learn.mode=rollout DefaultDQNAgent.intrinsic.learn.rollout.epochs=1 DefaultDQNAgent.intrinsic.learn.rollout.batch_size=128"
SET "TGRW=DefaultDQNAgent.intrinsic.beta=0.00005 DefaultDQNAgent.intrinsic.rnd.statistics.mode=variance_feedback DefaultDQNAgent.intrinsic.rnd.statistics.variance_feedback.use_clipping=false"
SET "TGLN=DefaultDQNAgent.intrinsic.observation=state DefaultDQNAgent.intrinsic.learn.intake.ratio=1 DefaultDQNAgent.intrinsic.learn.intake.batch_size=1 DefaultDQNAgent.intrinsic.rnd.adam_eps=1e-5"

SET "QUEUE=dm_d04"
if not "%~1"=="" SET "QUEUE=%~1"
if /I "%QUEUE%"=="mz_r1kl" goto :mz_r1kl_stages
if /I "%QUEUE%"=="ll_sail" goto :ll_sail_stages
if /I "%QUEUE%"=="dm_sail" goto :dm_sail_stages
if /I "%QUEUE%"=="dm_d04" goto :dm_sail_stages

call :use_ws AtariSub-01 Atari.txt

echo === 50. breakout 5m seed 1: rainbow_like aligned to Dopamine IQN (uniform replay, Adam 5e-5 eps 3.125e-4, taus 64/64/32), no RND, 4 env ===
call :find_done bo_dqiqn_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_s1"

echo === 51. qbert 5m seed 1: same as 50 ===
call :find_done qb_dqiqn_s1
if not defined DONE_DIR call :run_exe "%RBW%" %QB1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_qb_dqiqn_s1"

echo === 52. breakout 5m seed 1: same Q side as mz_rbw_rndtg (rainbow_like with PER, taus 8) without RND, 4 env ===
call :find_done bo_rbw_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %NOGS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_rbw_s1"

echo === 53. qbert 5m seed 1: same as 52 ===
call :find_done qb_rbw_s1
if not defined DONE_DIR call :run_exe "%RBW%" %QB1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %NOGS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_qb_rbw_s1"

echo === 54. montezuma_revenge 30m seed 1: same as mz_tg_g99ne_split_s1 but 64 env (replay lane window 32,768 instead of 16,384 with the same total capacity), train actor sync every 800 train steps (same exp-step interval) and RND learn batch 64 (all lanes every step, as 128 with 128 env) ===
call :find_done mz_tg_split_e64_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ% %TGRND% %TGEV% %NMDD% %MZW% %VD% %G99NE% %FGS% "%VDMET%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1%" "%PL2%" "%PL3%" "%PL4%" "%PL5%" %E64% DefaultDQNAgent.intrinsic.learn.intake.batch_size=64 app.batchrun.exp_exit_step=30000000 "app.run_name=run_{t}_mz_tg_split_e64_s1"

echo === 55. breakout 5m seed 1: same as 50 plus conv padding 2/2/1 on the Nature trunk (11x11x64 = 7744 features, as SAME padding in Dopamine) ===
call :find_done bo_dqiqn_pad_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_pad_s1"

echo === 56. breakout 5m seed 1: same as 55 but taus mixed right after the flatten as in Dopamine IQN (no Linear 512 before the mix, tau projection 64 to 7744 with ReLU, then Linear 512) ===
call :find_done bo_dqiqn_pad_tf_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_pad_tf_s1"

echo === 57. breakout 5m seed 2: same as 50 ===
call :find_done bo_dqiqn_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_s2"

echo === 58. breakout 5m seed 2: same as 55 ===
call :find_done bo_dqiqn_pad_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_pad_s2"

echo === 59. breakout 5m seed 2: same as 57 but every layer (conv, Linear 512, tau projection, output) starts from the torch default (uniform, variance 1/(3 fan_in)), the fan_in uniform shape of Dopamine IQN (1/sqrt(3) fan_in, variance 0.577/fan_in) instead of he/xavier ===
call :find_done bo_dqiqn_initdef_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %INITDEF% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_initdef_s2"

echo === 60. breakout 5m seed 1: same as 50 but every layer starts from the torch default (the init of 59 on seed 1) ===
call :find_done bo_dqiqn_initdef_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %INITDEF% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_initdef_s1"

echo === 61. breakout 5m seed 1: same as 52 (the Q side of mz_rbw_rndtg: PER, taus 8) but every layer starts from the torch default ===
call :find_done bo_rbw_initdef_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %NOGS% %INITDEF% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_rbw_initdef_s1"

echo === 62. breakout 5m seed 2: same as 57 but every layer (conv, Linear 512, tau projection, output) starts from the init of Dopamine IQN (variance_scaling, uniform, variance 0.577/fan_in, bias 0) ===
call :find_done bo_dqiqn_initvs_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %INITVS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_initvs_s2"

echo === 63. breakout 5m seed 1: same as 50 but every layer starts from the init of 62 ===
call :find_done bo_dqiqn_initvs_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %INITVS% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_initvs_s1"

echo === 64. breakout 5m seed 2: every configurable difference from Dopamine IQN aligned at once (padding of 55, taus mixed right after the flatten with the 64 to 7744 projection and ReLU, then Linear 512 and ReLU before the output, init of 62 on every layer, TF32 off, random taus to pick the target action) ===
call :find_done bo_dqiqn_dopall_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% %TGTRND% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_dopall_s2"

echo === 65. breakout 5m seed 1: same as 64 ===
call :find_done bo_dqiqn_dopall_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% %TGTRND% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_dopall_s1"

echo === 66. breakout 5m seed 2: same as 57 but Linear 512 and ReLU after the tau mix, as in Dopamine IQN (no other change) ===
call :find_done bo_dqiqn_postfc_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %POSTFC% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dqiqn_postfc_s2"

echo === 67. breakout 5m seed 1: same as 52 (the Q side of mz_rbw_rndtg) but Linear 512 and ReLU after the tau mix ===
call :find_done bo_rbw_postfc_s1
if not defined DONE_DIR call :run_exe "%RBW%" %BO1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %NOGS% %POSTFC% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_rbw_postfc_s1"

echo === 68. qbert 5m seed 1: same as 64 on qbert (compare with 51) ===
call :find_done qb_dqiqn_dopall_s1
if not defined DONE_DIR call :run_exe "%RBW%" %QB1% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% %TGTRND% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_qb_dqiqn_dopall_s1"

echo === 69. breakout 5m seed 2: same as 57 but the network shape of Dopamine IQN only (padding of 55, taus mixed right after the flatten with the 64 to 7744 projection and ReLU, then Linear 512 and ReLU before the output); init, TF32 and the taus to pick the target action as in 57 ===
call :find_done bo_dopshape_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dopshape_s2"

echo === 70. breakout 5m seed 2: same as 69 plus the init of 62 on every layer ===
call :find_done bo_dopshape_vs_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dopshape_vs_s2"

echo === 71. breakout 5m seed 2: same as 70 plus random taus to pick the target action (= 64 with TF32 left on) ===
call :find_done bo_dopall_tf32_s2
if not defined DONE_DIR call :run_exe "%RBW%" %BO2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %DQIQN% %NOGS% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %TGTRND% app.batchrun.exp_exit_step=5000000 "app.run_name=run_{t}_bo_dopall_tf32_s2"

echo === 72. montezuma 22.5m seed 2: same as mz_rbw_rndtg_s2 (rainbow_like with PER and taus 8, the RND of Taiga et al., 4 env) but the network of Dopamine as in 69 (padding of 55, taus mixed right after the flatten with the 64 to 7744 projection and ReLU, then Linear 512 and ReLU before the output), the init of 62 on every layer, and TF32 off ===
call :find_done mz_rbwtg_shape_s2
if not defined DONE_DIR call :run_exe "%RBWTG%" %MZR2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% app.batchrun.exp_exit_step=22500000 "app.run_name=run_{t}_mz_rbwtg_shape_s2"

echo === 73. montezuma 22.5m seed 2: same as 72 but the RND that reached 2,500 on the main line (r123: whiten, error standardized by the cumulative statistics, beta 0.01, next_state, error statistics start after 200,000 steps, each observation learned once in batches of 128) instead of the RND of Taiga et al. ===
call :find_done mz_rbwrnd_shape_s2
if not defined DONE_DIR call :run_exe "%RBWRND%" %MZR2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% %RNDKG% app.batchrun.exp_exit_step=22500000 "app.run_name=run_{t}_mz_rbwrnd_shape_s2"

echo === 74. montezuma 16m seed 2: same as 73 (the predictor learns from rollouts, each observation once in batches of 128, from next_state) but the bonus of Taiga et al. (beta 0.00005, the error normalized by variance feedback) ===
call :find_done mz_rbw_tgrw_s2
if not defined DONE_DIR call :run_exe "%RBWRND%" %MZR2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% %RNDRL% %TGRW% app.batchrun.exp_exit_step=16000000 "app.run_name=run_{t}_mz_rbw_tgrw_s2"

echo === 75. montezuma 16m seed 2: same as 73 (beta 0.01, the error whitened) but the predictor learns as Taiga et al. (from state, every step on one observation, Adam eps 1e-5) ===
call :find_done mz_rbw_tgln_s2
if not defined DONE_DIR call :run_exe "%RBWRND%" %MZR2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% DefaultDQNAgent.intrinsic.beta=0.01 %TGLN% app.batchrun.exp_exit_step=16000000 "app.run_name=run_{t}_mz_rbw_tgln_s2"

echo === 88. montezuma 16m seed 2: same as 74 (the bonus of Taiga et al.) but the multiplier of the variance feedback clipped to 1..5 as the whitened error of 73, so the bonus stays positive ===
call :find_done mz_rbw_tgrw_clip_s2
if not defined DONE_DIR call :run_exe "%RBWRND%" %MZR2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% %RNDRL% %TGRW% DefaultDQNAgent.intrinsic.rnd.statistics.variance_feedback.use_clipping=true app.batchrun.exp_exit_step=16000000 "app.run_name=run_{t}_mz_rbw_tgrw_clip_s2"

echo === 89. montezuma 16m seed 2: same as 72 (the RND of Taiga et al. as is) but 16m and the multiplier of the variance feedback clipped to 1..5 as in 88 ===
call :find_done mz_rbwtg_clip_s2
if not defined DONE_DIR call :run_exe "%RBWTG%" %MZR2% %FP32% %EPSH% "%EPSHP%" %ASYNC1% %PAD221% "%DQ7744%" %NATFLAT% %POSTFC% %INITVS7744% %NOTF32% DefaultDQNAgent.intrinsic.rnd.statistics.variance_feedback.use_clipping=true app.batchrun.exp_exit_step=16000000 "app.run_name=run_{t}_mz_rbwtg_clip_s2"
if "%FAILED_RUNS%"=="0" goto :all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED, %FAILED_RUNS% FAILED ===
goto :beep_forever

:mz_r1kl_stages
call :use_ws AtariRnd-02 Atari.txt
SET "K32=DefaultDQNAgent.actor.[train].policy.tau_rule.num_taus=32 DefaultDQNAgent.actor.[eval].policy.tau_rule.num_taus=32"
SET "ALNINIT=net.block.[AtariImpalaConv32].init.mode=default net.block.[AtariImpalaConv64].init.mode=default net.block.[AtariImpalaRes32SN].init1.mode=default net.block.[AtariImpalaRes32SN].init2.mode=default net.block.[AtariImpalaRes64SN].init1.mode=default net.block.[AtariImpalaRes64SN].init2.mode=default net.block.[AtariIQNTauProj2304].init.mode=default"
SET "TGCH=run.$=%A5%>%RR4%>%RF%>run.@btrnet>run.@btrsn12>run.@cap2m>run.@eval2ch>run.@to_30m>run.@rnd>run.@batch"
SET "TGRND=DefaultDQNAgent.intrinsic.learn.intake.ratio=1 DefaultDQNAgent.intrinsic.learn.intake.batch_size=128"
SET "MZT=E1.game=montezuma_revenge run.seed=1 run.eval.[greedy].eval_episodes=16"
SET "NMDD=DefaultDQNAgent.learner.munchausen.enabled=false DefaultDQNAgent.learner.use_double_dqn=true"
SET "R123=DefaultDQNAgent.intrinsic.rnd.error_norm.standardize.warmup_steps=200000"
SET "VD=DefaultDQNAgent.intrinsic.value_mode=decomposed DefaultDQNAgent.intrinsic.reward_scaler.constant_scale=0.01 DefaultDQNAgent.intrinsic.beta=1"
SET "VDMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@munchausen>metrics.scalar.@replay_fit>M1>M2>metrics.scalar.@value_decomposition"
SET "VDG1=metrics.scalar.[77_agent_value/41_greedy_disagree]=extrinsic_q_session_argmax_disagreement_rate $eval.[greedy] $actor @session_end"
SET "VDG2=metrics.scalar.[77_agent_value/42_greedy_regret]=extrinsic_q_session_regret_mean $eval.[greedy] $actor @session_end"
SET "VDG3=metrics.scalar.[77_agent_value/43_greedy_ext_gap]=extrinsic_q_session_gap_mean $eval.[greedy] $actor @session_end"
SET "VDG4=metrics.scalar.[77_agent_value/44_greedy_int_gap]=intrinsic_q_session_gap_mean $eval.[greedy] $actor @session_end"
SET "G99NE=DefaultDQNAgent.learner.intrinsic.discount_mode=separate DefaultDQNAgent.learner.intrinsic.gamma=0.99 DefaultDQNAgent.learner.intrinsic.terminal_mode=non_episodic"
SET "TGQ4=DefaultDQNAgent.learner.replay_ratio=4 DefaultDQNAgent.model.hard_update_interval=125 DefaultDQNAgent.learner.per.alpha=0.5 DefaultDQNAgent.learner.per.beta.start=0.5 DefaultDQNAgent.learner.per.beta.end=0.5"
SET "TGEV4=run.eval_schedule.[eval].interval=31264 run.eval_schedule.[greedy].interval=15625 run.eval_schedule.[greedy_single].interval=0"
SET "PL1R4=metrics.scalar.[34_agent_plasticity/41_probe_dormant_ratio]=$agent plasticity_probe_dormant_ratio @learn $learn_step interval:2500"
SET "PL2R4=metrics.scalar.[34_agent_plasticity/42_probe_dead_ratio]=$agent plasticity_probe_dead_ratio @learn $learn_step interval:2500"
SET "PL3R4=metrics.scalar.[34_agent_plasticity/43_probe_feature_norm]=$agent plasticity_probe_feature_norm @learn $learn_step interval:2500"
SET "PL4R4=metrics.scalar.[34_agent_plasticity/44_probe_srank]=$agent plasticity_probe_srank @learn $learn_step interval:2500"
SET "PL5R4=metrics.scalar.[34_agent_plasticity/45_probe_srank_ratio]=$agent plasticity_probe_srank_ratio @learn $learn_step interval:2500"
SET "N10=DefaultDQNAgent.learner.n_step=10"
SET "BURDA=DefaultDQNAgent.intrinsic.rnd.error_norm.mode=none DefaultDQNAgent.intrinsic.rnd.error_norm.none.warmup_steps=200000 DefaultDQNAgent.intrinsic.use_done_mask=false DefaultDQNAgent.intrinsic.reward_scaler.use_dynamic_scaling=true DefaultDQNAgent.intrinsic.reward_scaler.dynamic_mode=return_std DefaultDQNAgent.intrinsic.beta=0.5"
SET "STK=DefaultDQNAgent.perception.block.[stack].count=4 DefaultDQNAgent.perception.block.[stack].keys.mode=all"
SET "R1K=AtariEnv.reward.mode=raw DefaultDQNAgent.reward_scaler.constant_scale=0.001"
SET "ELIFE=E1.episodic_life=true"
SET "TOPM=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.max_episode_length=16384 DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"
SET "TDN=DefaultDQNAgent.learner.top_episode.td.mode=none"
SET "LBON=DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true"
SET "MGON=DefaultDQNAgent.learner.top_episode.margin.enabled=true"
SET "VDMETTE=%VDMET%>metrics.scalar.@top_episode"
echo === 107. montezuma_revenge 50m seed 1 in AtariRnd-02: the game score not clipped and scaled by 1/1000, the train env ends the episode at each life loss, the intrinsic reward of Burda et al., plus the top episode memory with the lower bound loss ===
call :find_done 107_mz_r1kl_lb_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %ELIFE% %TOPM% %TDN% %LBON% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_107_mz_r1kl_lb_s1"

echo === 108. montezuma_revenge 50m seed 1 in AtariRnd-02: same as 107 plus the margin loss on the top episode rows ===
call :find_done 108_mz_r1kl_lbmg_s1
if not defined DONE_DIR call :run_exe "%TGCH%" %MZT% %K32% %ALNINIT% %TGQ4% %TGRND% %TGEV4% %NMDD% %R123% %VD% %G99NE% %N10% %BURDA% %STK% %R1K% %ELIFE% %TOPM% %TDN% %LBON% %MGON% "%VDMETTE%" "%VDG1%" "%VDG2%" "%VDG3%" "%VDG4%" "%PL1R4%" "%PL2R4%" "%PL3R4%" "%PL4R4%" "%PL5R4%" app.batchrun.exp_exit_step=50000000 "app.run_name=run_{t}_108_mz_r1kl_lbmg_s1"
if "%FAILED_RUNS%"=="0" goto :all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED, %FAILED_RUNS% FAILED ===
goto :beep_forever

:ll_sail_stages
call :use_ws LunarLander-01 LunarLander.txt
SET "LLAPP=app.$=app.batchrun>P1"
SET "LL2M=app.batchrun.exp_exit_step=2000000"
SET "LSX=run.$=run.@skip>run.@sil"
SET "LSXM=run.$=run.@munch>run.@skip>run.@sil"
SET "LMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>M1>metrics.scalar.@skip>metrics.scalar.@top_episode>metrics.scalar.@sail"
SET "LMETM=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>metrics.scalar.@munchausen>M1>metrics.scalar.@skip>metrics.scalar.@top_episode>metrics.scalar.@sail"
SET "LNONE=DefaultDQNAgent.learner.top_episode.enabled=false"
SET "LLB=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.margin.enabled=false"
SET "LTD=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=false DefaultDQNAgent.learner.top_episode.margin.enabled=false"
SET "LSAIL=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=sail DefaultDQNAgent.learner.top_episode.lower_bound.enabled=false DefaultDQNAgent.learner.top_episode.margin.enabled=false"
SET "LTDMG=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=false DefaultDQNAgent.learner.top_episode.margin.enabled=true"
SET "LLBTD=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.margin.enabled=false"
SET "LLBMG=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=none DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.margin.enabled=true"
SET "LMG01=DefaultDQNAgent.learner.top_episode.margin.width=0.01"
SET "LALL=DefaultDQNAgent.learner.sail.enabled=true"
SET "LALL0=DefaultDQNAgent.learner.sail.clip_min=0"
SET "LNX=run.$=run.@sil"
SET "LNXR=run.$=run.@sil>run.@rnd"
SET "LSXR=run.$=run.@skip>run.@sil>run.@rnd"
SET "LMETN=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>M1>metrics.scalar.@top_episode>metrics.scalar.@sail"
SET "LGRA=DefaultDQNAgent.actor.[greedy].$=DefaultDQNAgent.actor.[eval]>DefaultDQNAgent.actor.@greedy"
SET "LGRS=run.eval.[greedy].actor=greedy run.eval.[greedy].eval_batch_size=1 run.eval.[greedy].eval_episodes=1 run.eval_schedule.[greedy].interval=1000 run.eval_schedule.[greedy].offset=50 run.eval_schedule.[greedy].use_background=true"
SET "LGR09=metrics.scalar.[21_eval/09_greedy_reward]=mean.episode_return $runner @session_end $eval.[greedy]"
SET "LGR10=metrics.scalar.[21_eval/10_greedy_reward_ema]=mean.episode_return $runner @session_end $eval.[greedy] $ema ema_alpha:0.1"
SET "LGR11=metrics.scalar.[21_eval/11_greedy_ep_steps]=mean.episode_steps $runner @session_end $eval.[greedy]"
SET "LGR12=metrics.scalar.[21_eval/12_greedy_ep_steps_max]=max.episode_steps $runner @session_end $eval.[greedy]"
SET "LTB16=DefaultDQNAgent.learner.top_episode.batch_size=16"
SET "LTB64=DefaultDQNAgent.learner.top_episode.batch_size=64"
SET "LTLW03=DefaultDQNAgent.learner.top_episode.lower_bound.loss_weight=0.3"
SET "LTE4=DefaultDQNAgent.learner.top_episode.episodes=4"
SET "LTE64=DefaultDQNAgent.learner.top_episode.episodes=64"

echo === L01. lunarlander 2m seed 1, group D: TempoRL, fixed reward scale 0.015, no top episode memory ===
call :find_done L01_ll_d_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LNONE% "app.run_name=run_{t}_L01_ll_d_s1"

echo === L02. lunarlander 2m seed 1, group E: TempoRL, fixed reward scale 0.015, memory rows with the lower bound only ===
call :find_done L02_ll_e_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLB% "app.run_name=run_{t}_L02_ll_e_s1"

echo === L03. lunarlander 2m seed 1, group G: TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L03_ll_g_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LTD% "app.run_name=run_{t}_L03_ll_g_s1"

echo === L04. lunarlander 2m seed 1, group S: TempoRL, fixed reward scale 0.015, memory rows with the SAIL term in TD ===
call :find_done L04_ll_s_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LSAIL% "app.run_name=run_{t}_L04_ll_s_s1"

echo === L05. lunarlander 2m seed 1, group K: TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.1) ===
call :find_done L05_ll_k_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LTDMG% "app.run_name=run_{t}_L05_ll_k_s1"

echo === L06. lunarlander 2m seed 1, group W: TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L06_ll_w_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LNONE% %LALL% "app.run_name=run_{t}_L06_ll_w_s1"

echo === L07. lunarlander 2m seed 1, group B: Munchausen + TempoRL, fixed reward scale 0.015, no top episode memory ===
call :find_done L07_ll_b_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LNONE% "app.run_name=run_{t}_L07_ll_b_s1"

echo === L08. lunarlander 2m seed 1, group C: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L08_ll_c_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LTD% "app.run_name=run_{t}_L08_ll_c_s1"

echo === L09. lunarlander 2m seed 1, group Em: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound only ===
call :find_done L09_ll_em_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LLB% "app.run_name=run_{t}_L09_ll_em_s1"

echo === L10. lunarlander 2m seed 1, group Sm: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the SAIL term in TD ===
call :find_done L10_ll_sm_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LSAIL% "app.run_name=run_{t}_L10_ll_sm_s1"

echo === L11. lunarlander 2m seed 1, group Km: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.1) ===
call :find_done L11_ll_km_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LTDMG% "app.run_name=run_{t}_L11_ll_km_s1"

echo === L12. lunarlander 2m seed 1, group Wm: Munchausen + TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L12_ll_wm_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LNONE% %LALL% "app.run_name=run_{t}_L12_ll_wm_s1"

echo === L13. lunarlander 2m seed 2, group D: TempoRL, fixed reward scale 0.015, no top episode memory ===
call :find_done L13_ll_d_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LNONE% "app.run_name=run_{t}_L13_ll_d_s2"

echo === L14. lunarlander 2m seed 2, group E: TempoRL, fixed reward scale 0.015, memory rows with the lower bound only ===
call :find_done L14_ll_e_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLB% "app.run_name=run_{t}_L14_ll_e_s2"

echo === L15. lunarlander 2m seed 2, group G: TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L15_ll_g_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LTD% "app.run_name=run_{t}_L15_ll_g_s2"

echo === L16. lunarlander 2m seed 2, group S: TempoRL, fixed reward scale 0.015, memory rows with the SAIL term in TD ===
call :find_done L16_ll_s_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LSAIL% "app.run_name=run_{t}_L16_ll_s_s2"

echo === L17. lunarlander 2m seed 2, group K: TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.1) ===
call :find_done L17_ll_k_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LTDMG% "app.run_name=run_{t}_L17_ll_k_s2"

echo === L18. lunarlander 2m seed 2, group W: TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L18_ll_w_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LNONE% %LALL% "app.run_name=run_{t}_L18_ll_w_s2"

echo === L19. lunarlander 2m seed 2, group B: Munchausen + TempoRL, fixed reward scale 0.015, no top episode memory ===
call :find_done L19_ll_b_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LNONE% "app.run_name=run_{t}_L19_ll_b_s2"

echo === L20. lunarlander 2m seed 2, group C: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L20_ll_c_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LTD% "app.run_name=run_{t}_L20_ll_c_s2"

echo === L21. lunarlander 2m seed 2, group Em: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound only ===
call :find_done L21_ll_em_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LLB% "app.run_name=run_{t}_L21_ll_em_s2"

echo === L22. lunarlander 2m seed 2, group Sm: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the SAIL term in TD ===
call :find_done L22_ll_sm_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LSAIL% "app.run_name=run_{t}_L22_ll_sm_s2"

echo === L23. lunarlander 2m seed 2, group Km: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.1) ===
call :find_done L23_ll_km_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LTDMG% "app.run_name=run_{t}_L23_ll_km_s2"

echo === L24. lunarlander 2m seed 2, group Wm: Munchausen + TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L24_ll_wm_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LNONE% %LALL% "app.run_name=run_{t}_L24_ll_wm_s2"

echo === L25. lunarlander 2m seed 3, group D: TempoRL, fixed reward scale 0.015, no top episode memory ===
call :find_done L25_ll_d_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LNONE% "app.run_name=run_{t}_L25_ll_d_s3"

echo === L26. lunarlander 2m seed 3, group E: TempoRL, fixed reward scale 0.015, memory rows with the lower bound only ===
call :find_done L26_ll_e_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLB% "app.run_name=run_{t}_L26_ll_e_s3"

echo === L27. lunarlander 2m seed 3, group G: TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L27_ll_g_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LTD% "app.run_name=run_{t}_L27_ll_g_s3"

echo === L28. lunarlander 2m seed 3, group S: TempoRL, fixed reward scale 0.015, memory rows with the SAIL term in TD ===
call :find_done L28_ll_s_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LSAIL% "app.run_name=run_{t}_L28_ll_s_s3"

echo === L29. lunarlander 2m seed 3, group K: TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.1) ===
call :find_done L29_ll_k_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LTDMG% "app.run_name=run_{t}_L29_ll_k_s3"

echo === L30. lunarlander 2m seed 3, group W: TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L30_ll_w_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LNONE% %LALL% "app.run_name=run_{t}_L30_ll_w_s3"

echo === L31. lunarlander 2m seed 3, group B: Munchausen + TempoRL, fixed reward scale 0.015, no top episode memory ===
call :find_done L31_ll_b_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LNONE% "app.run_name=run_{t}_L31_ll_b_s3"

echo === L32. lunarlander 2m seed 3, group C: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L32_ll_c_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LTD% "app.run_name=run_{t}_L32_ll_c_s3"

echo === L33. lunarlander 2m seed 3, group Em: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound only ===
call :find_done L33_ll_em_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LLB% "app.run_name=run_{t}_L33_ll_em_s3"

echo === L34. lunarlander 2m seed 3, group Sm: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the SAIL term in TD ===
call :find_done L34_ll_sm_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LSAIL% "app.run_name=run_{t}_L34_ll_sm_s3"

echo === L35. lunarlander 2m seed 3, group Km: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.1) ===
call :find_done L35_ll_km_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LTDMG% "app.run_name=run_{t}_L35_ll_km_s3"

echo === L36. lunarlander 2m seed 3, group Wm: Munchausen + TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L36_ll_wm_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LNONE% %LALL% "app.run_name=run_{t}_L36_ll_wm_s3"

echo === L37. lunarlander 2m seed 1, group F: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD ===
call :find_done L37_ll_f_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% "app.run_name=run_{t}_L37_ll_f_s1"

echo === L38. lunarlander 2m seed 1, group Fm: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD ===
call :find_done L38_ll_fm_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LLBTD% "app.run_name=run_{t}_L38_ll_fm_s1"

echo === L39. lunarlander 2m seed 1, group WF: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row ===
call :find_done L39_ll_wf_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% %LALL% "app.run_name=run_{t}_L39_ll_wf_s1"

echo === L40. lunarlander 2m seed 1, group EK: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and the margin loss (width 0.1) ===
call :find_done L40_ll_ek_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBMG% "app.run_name=run_{t}_L40_ll_ek_s1"

echo === L41. lunarlander 2m seed 1, group K01: TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.01) ===
call :find_done L41_ll_k01_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LTDMG% %LMG01% "app.run_name=run_{t}_L41_ll_k01_s1"

echo === L42. lunarlander 2m seed 2, group F: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD ===
call :find_done L42_ll_f_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% "app.run_name=run_{t}_L42_ll_f_s2"

echo === L43. lunarlander 2m seed 2, group Fm: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD ===
call :find_done L43_ll_fm_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LLBTD% "app.run_name=run_{t}_L43_ll_fm_s2"

echo === L44. lunarlander 2m seed 2, group WF: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row ===
call :find_done L44_ll_wf_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% %LALL% "app.run_name=run_{t}_L44_ll_wf_s2"

echo === L45. lunarlander 2m seed 2, group EK: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and the margin loss (width 0.1) ===
call :find_done L45_ll_ek_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBMG% "app.run_name=run_{t}_L45_ll_ek_s2"

echo === L46. lunarlander 2m seed 2, group K01: TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.01) ===
call :find_done L46_ll_k01_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LTDMG% %LMG01% "app.run_name=run_{t}_L46_ll_k01_s2"

echo === L47. lunarlander 2m seed 3, group F: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD ===
call :find_done L47_ll_f_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% "app.run_name=run_{t}_L47_ll_f_s3"

echo === L48. lunarlander 2m seed 3, group Fm: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD ===
call :find_done L48_ll_fm_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LLBTD% "app.run_name=run_{t}_L48_ll_fm_s3"

echo === L49. lunarlander 2m seed 3, group WF: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row ===
call :find_done L49_ll_wf_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% %LALL% "app.run_name=run_{t}_L49_ll_wf_s3"

echo === L50. lunarlander 2m seed 3, group EK: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and the margin loss (width 0.1) ===
call :find_done L50_ll_ek_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBMG% "app.run_name=run_{t}_L50_ll_ek_s3"

echo === L51. lunarlander 2m seed 3, group K01: TempoRL, fixed reward scale 0.015, memory rows with TD and the margin loss (width 0.01) ===
call :find_done L51_ll_k01_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LTDMG% %LMG01% "app.run_name=run_{t}_L51_ll_k01_s3"

echo === L52. lunarlander 2m seed 1, group WE: TempoRL, fixed reward scale 0.015, memory rows with the lower bound only, the SAIL term on every replay row ===
call :find_done L52_ll_we_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLB% %LALL% "app.run_name=run_{t}_L52_ll_we_s1"

echo === L53. lunarlander 2m seed 1, group WG: TempoRL, fixed reward scale 0.015, memory rows with TD, the SAIL term on every replay row ===
call :find_done L53_ll_wg_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LTD% %LALL% "app.run_name=run_{t}_L53_ll_wg_s1"

echo === L54. lunarlander 2m seed 2, group WE: TempoRL, fixed reward scale 0.015, memory rows with the lower bound only, the SAIL term on every replay row ===
call :find_done L54_ll_we_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLB% %LALL% "app.run_name=run_{t}_L54_ll_we_s2"

echo === L55. lunarlander 2m seed 2, group WG: TempoRL, fixed reward scale 0.015, memory rows with TD, the SAIL term on every replay row ===
call :find_done L55_ll_wg_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LTD% %LALL% "app.run_name=run_{t}_L55_ll_wg_s2"

echo === L56. lunarlander 2m seed 3, group WE: TempoRL, fixed reward scale 0.015, memory rows with the lower bound only, the SAIL term on every replay row ===
call :find_done L56_ll_we_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLB% %LALL% "app.run_name=run_{t}_L56_ll_we_s3"

echo === L57. lunarlander 2m seed 3, group WG: TempoRL, fixed reward scale 0.015, memory rows with TD, the SAIL term on every replay row ===
call :find_done L57_ll_wg_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LTD% %LALL% "app.run_name=run_{t}_L57_ll_wg_s3"

echo === L58. lunarlander 2m seed 1, group Wm0: Munchausen + TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row with clip_min 0 ===
call :find_done L58_ll_wm0_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LNONE% %LALL% %LALL0% "app.run_name=run_{t}_L58_ll_wm0_s1"

echo === L59. lunarlander 2m seed 2, group Wm0: Munchausen + TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row with clip_min 0 ===
call :find_done L59_ll_wm0_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LNONE% %LALL% %LALL0% "app.run_name=run_{t}_L59_ll_wm0_s2"

echo === L60. lunarlander 2m seed 3, group Wm0: Munchausen + TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row with clip_min 0 ===
call :find_done L60_ll_wm0_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LNONE% %LALL% %LALL0% "app.run_name=run_{t}_L60_ll_wm0_s3"

echo === L61. lunarlander 2m seed 1, group WFm0: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row with clip_min 0 ===
call :find_done L61_ll_wfm0_s1
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=1 %LL2M% "%LMETM%" %LLBTD% %LALL% %LALL0% "app.run_name=run_{t}_L61_ll_wfm0_s1"

echo === L62. lunarlander 2m seed 2, group WFm0: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row with clip_min 0 ===
call :find_done L62_ll_wfm0_s2
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=2 %LL2M% "%LMETM%" %LLBTD% %LALL% %LALL0% "app.run_name=run_{t}_L62_ll_wfm0_s2"

echo === L63. lunarlander 2m seed 3, group WFm0: Munchausen + TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row with clip_min 0 ===
call :find_done L63_ll_wfm0_s3
if not defined DONE_DIR call :run_exe "%LSXM%" "%LLAPP%" run.seed=3 %LL2M% "%LMETM%" %LLBTD% %LALL% %LALL0% "app.run_name=run_{t}_L63_ll_wfm0_s3"

echo === L64. lunarlander 2m seed 4, group WF: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row ===
call :find_done L64_ll_wf_s4
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=4 %LL2M% "%LMET%" %LLBTD% %LALL% "app.run_name=run_{t}_L64_ll_wf_s4"

echo === L65. lunarlander 2m seed 4, group W: TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L65_ll_w_s4
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=4 %LL2M% "%LMET%" %LNONE% %LALL% "app.run_name=run_{t}_L65_ll_w_s4"

echo === L66. lunarlander 2m seed 4, group G: TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L66_ll_g_s4
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=4 %LL2M% "%LMET%" %LTD% "app.run_name=run_{t}_L66_ll_g_s4"

echo === L67. lunarlander 2m seed 5, group WF: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row ===
call :find_done L67_ll_wf_s5
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=5 %LL2M% "%LMET%" %LLBTD% %LALL% "app.run_name=run_{t}_L67_ll_wf_s5"

echo === L68. lunarlander 2m seed 5, group W: TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L68_ll_w_s5
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=5 %LL2M% "%LMET%" %LNONE% %LALL% "app.run_name=run_{t}_L68_ll_w_s5"

echo === L69. lunarlander 2m seed 5, group G: TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L69_ll_g_s5
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=5 %LL2M% "%LMET%" %LTD% "app.run_name=run_{t}_L69_ll_g_s5"

echo === L70. lunarlander 2m seed 6, group WF: TempoRL, fixed reward scale 0.015, memory rows with the lower bound and TD, the SAIL term on every replay row ===
call :find_done L70_ll_wf_s6
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=6 %LL2M% "%LMET%" %LLBTD% %LALL% "app.run_name=run_{t}_L70_ll_wf_s6"

echo === L71. lunarlander 2m seed 6, group W: TempoRL, fixed reward scale 0.015, no memory, the SAIL term on every replay row ===
call :find_done L71_ll_w_s6
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=6 %LL2M% "%LMET%" %LNONE% %LALL% "app.run_name=run_{t}_L71_ll_w_s6"

echo === L72. lunarlander 2m seed 6, group G: TempoRL, fixed reward scale 0.015, memory rows with TD ===
call :find_done L72_ll_g_s6
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=6 %LL2M% "%LMET%" %LTD% "app.run_name=run_{t}_L72_ll_g_s6"

echo === L73. lunarlander 2m seed 1, group N: no TempoRL, fixed reward scale 0.015, no memory, greedy eval every 1000 steps ===
call :find_done L73_ll_n_s1
if not defined DONE_DIR call :run_exe "%LNX%" "%LLAPP%" run.seed=1 %LL2M% "%LMETN%" %LNONE% "%LGRA%" %LGRS% "%LGR09%" "%LGR10%" "%LGR11%" "%LGR12%" "app.run_name=run_{t}_L73_ll_n_s1"

echo === L74. lunarlander 2m seed 1, group NR: no TempoRL, RND, fixed reward scale 0.015, no memory, greedy eval every 1000 steps ===
call :find_done L74_ll_nr_s1
if not defined DONE_DIR call :run_exe "%LNXR%" "%LLAPP%" run.seed=1 %LL2M% "%LMETN%" %LNONE% "%LGRA%" %LGRS% "%LGR09%" "%LGR10%" "%LGR11%" "%LGR12%" "app.run_name=run_{t}_L74_ll_nr_s1"

echo === L75. lunarlander 2m seed 1, group DR: TempoRL, RND, fixed reward scale 0.015, no memory ===
call :find_done L75_ll_dr_s1
if not defined DONE_DIR call :run_exe "%LSXR%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LNONE% "app.run_name=run_{t}_L75_ll_dr_s1"

echo === L76. lunarlander 2m seed 2, group N: no TempoRL, fixed reward scale 0.015, no memory, greedy eval every 1000 steps ===
call :find_done L76_ll_n_s2
if not defined DONE_DIR call :run_exe "%LNX%" "%LLAPP%" run.seed=2 %LL2M% "%LMETN%" %LNONE% "%LGRA%" %LGRS% "%LGR09%" "%LGR10%" "%LGR11%" "%LGR12%" "app.run_name=run_{t}_L76_ll_n_s2"

echo === L77. lunarlander 2m seed 2, group NR: no TempoRL, RND, fixed reward scale 0.015, no memory, greedy eval every 1000 steps ===
call :find_done L77_ll_nr_s2
if not defined DONE_DIR call :run_exe "%LNXR%" "%LLAPP%" run.seed=2 %LL2M% "%LMETN%" %LNONE% "%LGRA%" %LGRS% "%LGR09%" "%LGR10%" "%LGR11%" "%LGR12%" "app.run_name=run_{t}_L77_ll_nr_s2"

echo === L78. lunarlander 2m seed 2, group DR: TempoRL, RND, fixed reward scale 0.015, no memory ===
call :find_done L78_ll_dr_s2
if not defined DONE_DIR call :run_exe "%LSXR%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LNONE% "app.run_name=run_{t}_L78_ll_dr_s2"

echo === L79. lunarlander 2m seed 3, group N: no TempoRL, fixed reward scale 0.015, no memory, greedy eval every 1000 steps ===
call :find_done L79_ll_n_s3
if not defined DONE_DIR call :run_exe "%LNX%" "%LLAPP%" run.seed=3 %LL2M% "%LMETN%" %LNONE% "%LGRA%" %LGRS% "%LGR09%" "%LGR10%" "%LGR11%" "%LGR12%" "app.run_name=run_{t}_L79_ll_n_s3"

echo === L80. lunarlander 2m seed 3, group NR: no TempoRL, RND, fixed reward scale 0.015, no memory, greedy eval every 1000 steps ===
call :find_done L80_ll_nr_s3
if not defined DONE_DIR call :run_exe "%LNXR%" "%LLAPP%" run.seed=3 %LL2M% "%LMETN%" %LNONE% "%LGRA%" %LGRS% "%LGR09%" "%LGR10%" "%LGR11%" "%LGR12%" "app.run_name=run_{t}_L80_ll_nr_s3"

echo === L81. lunarlander 2m seed 3, group DR: TempoRL, RND, fixed reward scale 0.015, no memory ===
call :find_done L81_ll_dr_s3
if not defined DONE_DIR call :run_exe "%LSXR%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LNONE% "app.run_name=run_{t}_L81_ll_dr_s3"

echo === L82. lunarlander 2m seed 1, group WF-b16: WF with 16 memory rows per update ===
call :find_done L82_ll_wf_b16_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% %LALL% %LTB16% "app.run_name=run_{t}_L82_ll_wf_b16_s1"

echo === L83. lunarlander 2m seed 1, group WF-b64: WF with 64 memory rows per update ===
call :find_done L83_ll_wf_b64_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% %LALL% %LTB64% "app.run_name=run_{t}_L83_ll_wf_b64_s1"

echo === L84. lunarlander 2m seed 1, group WF-lw03: WF with the lower bound loss weight 0.3 ===
call :find_done L84_ll_wf_lw03_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% %LALL% %LTLW03% "app.run_name=run_{t}_L84_ll_wf_lw03_s1"

echo === L85. lunarlander 2m seed 1, group WF-e4: WF with 4 memory episodes ===
call :find_done L85_ll_wf_e4_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% %LALL% %LTE4% "app.run_name=run_{t}_L85_ll_wf_e4_s1"

echo === L86. lunarlander 2m seed 1, group WF-e64: WF with 64 memory episodes ===
call :find_done L86_ll_wf_e64_s1
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=1 %LL2M% "%LMET%" %LLBTD% %LALL% %LTE64% "app.run_name=run_{t}_L86_ll_wf_e64_s1"

echo === L87. lunarlander 2m seed 2, group WF-b16: WF with 16 memory rows per update ===
call :find_done L87_ll_wf_b16_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% %LALL% %LTB16% "app.run_name=run_{t}_L87_ll_wf_b16_s2"

echo === L88. lunarlander 2m seed 2, group WF-b64: WF with 64 memory rows per update ===
call :find_done L88_ll_wf_b64_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% %LALL% %LTB64% "app.run_name=run_{t}_L88_ll_wf_b64_s2"

echo === L89. lunarlander 2m seed 2, group WF-lw03: WF with the lower bound loss weight 0.3 ===
call :find_done L89_ll_wf_lw03_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% %LALL% %LTLW03% "app.run_name=run_{t}_L89_ll_wf_lw03_s2"

echo === L90. lunarlander 2m seed 2, group WF-e4: WF with 4 memory episodes ===
call :find_done L90_ll_wf_e4_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% %LALL% %LTE4% "app.run_name=run_{t}_L90_ll_wf_e4_s2"

echo === L91. lunarlander 2m seed 2, group WF-e64: WF with 64 memory episodes ===
call :find_done L91_ll_wf_e64_s2
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=2 %LL2M% "%LMET%" %LLBTD% %LALL% %LTE64% "app.run_name=run_{t}_L91_ll_wf_e64_s2"

echo === L92. lunarlander 2m seed 3, group WF-b16: WF with 16 memory rows per update ===
call :find_done L92_ll_wf_b16_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% %LALL% %LTB16% "app.run_name=run_{t}_L92_ll_wf_b16_s3"

echo === L93. lunarlander 2m seed 3, group WF-b64: WF with 64 memory rows per update ===
call :find_done L93_ll_wf_b64_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% %LALL% %LTB64% "app.run_name=run_{t}_L93_ll_wf_b64_s3"

echo === L94. lunarlander 2m seed 3, group WF-lw03: WF with the lower bound loss weight 0.3 ===
call :find_done L94_ll_wf_lw03_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% %LALL% %LTLW03% "app.run_name=run_{t}_L94_ll_wf_lw03_s3"

echo === L95. lunarlander 2m seed 3, group WF-e4: WF with 4 memory episodes ===
call :find_done L95_ll_wf_e4_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% %LALL% %LTE4% "app.run_name=run_{t}_L95_ll_wf_e4_s3"

echo === L96. lunarlander 2m seed 3, group WF-e64: WF with 64 memory episodes ===
call :find_done L96_ll_wf_e64_s3
if not defined DONE_DIR call :run_exe "%LSX%" "%LLAPP%" run.seed=3 %LL2M% "%LMET%" %LLBTD% %LALL% %LTE64% "app.run_name=run_{t}_L96_ll_wf_e64_s3"
if "%FAILED_RUNS%"=="0" goto :all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED, %FAILED_RUNS% FAILED ===
goto :beep_forever

:dm_sail_stages
REM 2026-12-07: DropMerge x top episode memory / SAIL (RFD0201, RFD0216, RFD0217) on the sub machine.
REM The 47e recipe of 12 bat (IQN32 stratified, Munchausen tau 0.03, NoisyNet, UQE epsilon 1e-4, NoDropTimeout -20,
REM seed 1, 50M) plus one arm each, in the order of promise. Each stage is followed by its eval-only run (5000 x 5).
REM Controls are the existing 47e, 47d and nzrep of DropMerge-03 on the main machine; none is rerun here.
REM Munchausen is on, so the SAIL term on every row uses clip_min 0 (clip_min -1 collapsed with Munchausen in LunarLander).
call :use_ws DropMergeSub-01 DropMerge.txt
SET "DMBASE=run.$=run.@iqn32_stratified"
SET "DMBATCH=app.$=app.batchrun>P1"
SET "DMB50M=app.batchrun.exp_exit_step=50000000"
SET "DMMUNCH=A3.learner.munchausen.enabled=true A3.learner.use_double_dqn=false"
SET "DMMET=metrics.scalar.$=metrics.scalar.@baseline>metrics.scalar.@iqn_search_p0>metrics.scalar.@munchausen>M1>M2>metrics.scalar.@noisy>metrics.scalar.@gradnoise>metrics.scalar.@attention>metrics.scalar.@top_episode>metrics.scalar.@sail"
SET "DMMTAU3=A3.learner.munchausen.entropy_tau=0.03 A3.learner.munchausen.clip_value_min=-1"
SET "DMGEV=run.eval.[eval_target_greedy].actor=eval_panel run.eval.[eval_target_greedy].eval_batch_size=1 run.eval.[eval_target_greedy].eval_episodes=1 run.eval_schedule.[eval_target_greedy].interval=200 run.eval_schedule.[eval_target_greedy].use_background=true"
SET "DMGMET="M2.[21_eval/11_greedy_reward]=mean.episode_return $runner @session_end $eval.[eval_target_greedy]" "M2.[21_eval/13_greedy_reward_ema]=mean.episode_return $runner @session_end $eval.[eval_target_greedy] $ema ema_alpha:0.02" "M2.[21_eval/15_greedy_ep_steps]=$runner mean.episode_steps @session_end $eval.[eval_target_greedy]" "M2.[53_eval3/00_ep_step_mean_ema]=$eval.[eval_target_greedy] @session_end $env mean.ep_step $ema ema_alpha:0.02" "M2.[53_eval3/01_ep_maxrank_max]=$eval.[eval_target_greedy] @session_end $env max.ep_max_rank" "M2.[53_eval3/13_double_suika_created_mean]=$eval.[eval_target_greedy] @session_end $env $exp_step mean.ep_double_suika_created" "M2.[53_eval3/61_ep_maxrank_mean_ema]=$eval.[eval_target_greedy] @session_end $env mean.ep_max_rank $ema ema_alpha:0.02" "M2.[53_eval3/73_tr_blk_mean]=$eval.[eval_target_greedy] @session_end $env mean.term_reason_spawn_blocked" "M2.[53_eval3/74_tr_timeout_mean]=$eval.[eval_target_greedy] @session_end $env mean.term_reason_no_drop_timeout" "M2.[53_eval3/84_tr_timeout_mean_ema]=$eval.[eval_target_greedy] @session_end $env mean.term_reason_no_drop_timeout $ema ema_alpha:0.02""
SET "DMSGMET="M2.[36_agent_munchausen/07_soft_gap]=munchausen_soft_gap @learn $update_result""
SET "DMNDT20=E1.reward.no_drop_timeout=-20"
SET "DMNZNET=net.block.[HeadFC1024].noisy.enabled=true net.block.[HeadFC1024].noisy.sigma0=0.5 A3.head.projection.noisy.enabled=true A3.head.projection.noisy.sigma0=0.5"
SET "DMNZACT=A3.nn_forward.[act_lane].noisy.mode=sample A3.nn_forward.[act_lane].noisy.hold=call A3.nn_forward.[act_lane].noisy.share=sample A3.actor.[train].nn_forward_key=act_lane"
SET "DMNZREP=A3.actor.[train].policy.uqe.epsilon=0 A3.actor.[train].policy.uqe.epsilon.start=0 A3.actor.[train].policy.spatial.uqe.epsilon.first=0"
SET "DMEPS4=A3.actor.[train].policy.spatial.uqe.epsilon.first=0.0001 A3.actor.[train].policy.spatial.uqe.epsilon.last=0.0001"
SET "DMEV8=run.eval.[eval_target].eval_batch_size=8 run.eval.[eval_target].eval_episodes=8 run.eval.[eval_target_greedy].eval_batch_size=8 run.eval.[eval_target_greedy].eval_episodes=8"
SET "DMGSEL=DefaultDQNAgent.actor.[greedy].$=DefaultDQNAgent.actor.[eval_target]>DefaultDQNAgent.actor.@greedy"
SET "DMGACT=DefaultDQNAgent.actor.[greedy_single].$=DefaultDQNAgent.actor.[greedy] DefaultDQNAgent.actor.[greedy_single].skip.max_length_mode=single run.eval.[greedy].actor=greedy run.eval.[greedy_single].actor=greedy_single run.eval_schedule.[greedy].use_background=true run.eval_schedule.[greedy_single].use_background=true"
SET "DMGSES=run.eval.[greedy].eval_batch_size=32 run.eval.[greedy].eval_episodes=128 run.eval.[greedy_single].eval_batch_size=32 run.eval.[greedy_single].eval_episodes=128 run.eval_schedule.[greedy].interval=19531 run.eval_schedule.[greedy_single].interval=19531"
SET "DMGMETG="M2.[53_evalg/00_ep_step_mean]=$eval.[greedy] @session_end $env mean.ep_step" "M2.[53_evalg/01_ep_maxrank_max]=$eval.[greedy] @session_end $env max.ep_max_rank" "M2.[53_evalg/02_ep_maxrank_mean]=$eval.[greedy] @session_end $env mean.ep_max_rank" "M2.[53_evalg/10_reward_mean]=mean.episode_return $runner @session_end $eval.[greedy]" "M2.[53_evalg/16_reward_max]=max.episode_return $runner @session_end $eval.[greedy]" "M2.[53_evalg/13_double_suika_created_mean]=$eval.[greedy] @session_end $env $exp_step mean.ep_double_suika_created" "M2.[53_evalg/73_tr_blk_mean]=$eval.[greedy] @session_end $env mean.term_reason_spawn_blocked" "M2.[53_evalg/74_tr_timeout_mean]=$eval.[greedy] @session_end $env mean.term_reason_no_drop_timeout" "M2.[53_evalg/75_tr_nolg_mean]=$eval.[greedy] @session_end $env mean.term_reason_no_legal_drop" "M2.[53_evalg/81_same_drop_col_ratio_mean]=$eval.[greedy] @session_end $env mean.ep_same_drop_col_ratio""
SET "DMGMETS="M2.[54_evalgs/00_ep_step_mean]=$eval.[greedy_single] @session_end $env mean.ep_step" "M2.[54_evalgs/01_ep_maxrank_max]=$eval.[greedy_single] @session_end $env max.ep_max_rank" "M2.[54_evalgs/02_ep_maxrank_mean]=$eval.[greedy_single] @session_end $env mean.ep_max_rank" "M2.[54_evalgs/10_reward_mean]=mean.episode_return $runner @session_end $eval.[greedy_single]" "M2.[54_evalgs/16_reward_max]=max.episode_return $runner @session_end $eval.[greedy_single]" "M2.[54_evalgs/13_double_suika_created_mean]=$eval.[greedy_single] @session_end $env $exp_step mean.ep_double_suika_created" "M2.[54_evalgs/73_tr_blk_mean]=$eval.[greedy_single] @session_end $env mean.term_reason_spawn_blocked" "M2.[54_evalgs/74_tr_timeout_mean]=$eval.[greedy_single] @session_end $env mean.term_reason_no_drop_timeout" "M2.[54_evalgs/75_tr_nolg_mean]=$eval.[greedy_single] @session_end $env mean.term_reason_no_legal_drop" "M2.[54_evalgs/81_same_drop_col_ratio_mean]=$eval.[greedy_single] @session_end $env mean.ep_same_drop_col_ratio""
SET "DMEVONLY=A3.learner.enabled=false app.save_agent_on_close=false run.train.num_envs=1 A3.actor.[train].policy.spatial.enabled=false run.eval.[eval_target].eval_batch_size=16 run.eval.[eval_target].eval_episodes=100 run.eval.[eval].eval_batch_size=16 run.eval.[eval].eval_episodes=100 run.eval_schedule.[eval_target].interval=10 run.eval_schedule.[eval].interval=10 app.batchrun.exp_exit_step=40 run.eval_schedule.[eval_target].warmup_count=0 run.eval_schedule.[eval].warmup_count=0"
SET "DMGEVONLY=run.eval.[eval_target_greedy].actor=eval_panel run.eval.[eval_target_greedy].eval_batch_size=16 run.eval.[eval_target_greedy].eval_episodes=100 run.eval_schedule.[eval_target_greedy].interval=10 run.eval_schedule.[eval_target_greedy].use_background=true run.eval_schedule.[eval_target_greedy].warmup_count=0"
SET "DMEVBIG=run.eval.[eval_target].eval_episodes=1250 run.eval.[eval].eval_episodes=1250 run.eval.[eval_target_greedy].eval_episodes=1250 run.eval.[eval_target].eval_batch_size=64 run.eval.[eval].eval_batch_size=64 run.eval.[eval_target_greedy].eval_batch_size=64"
SET "DMGSESBIG=run.eval.[greedy].eval_batch_size=64 run.eval.[greedy].eval_episodes=1250 run.eval.[greedy_single].eval_batch_size=64 run.eval.[greedy_single].eval_episodes=1250 run.eval_schedule.[greedy].interval=10 run.eval_schedule.[greedy_single].interval=10 run.eval_schedule.[greedy].warmup_count=0 run.eval_schedule.[greedy_single].warmup_count=0 run.eval_schedule.[greedy].offset=0 run.eval_schedule.[greedy_single].offset=0"
SET "DMWF0=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true DefaultDQNAgent.learner.top_episode.margin.enabled=false DefaultDQNAgent.learner.sail.enabled=true DefaultDQNAgent.learner.sail.clip_min=0"
SET "DMW0=DefaultDQNAgent.learner.top_episode.enabled=false DefaultDQNAgent.learner.sail.enabled=true DefaultDQNAgent.learner.sail.clip_min=0"
SET "DMG=DefaultDQNAgent.learner.top_episode.enabled=true DefaultDQNAgent.learner.top_episode.td.mode=plain DefaultDQNAgent.learner.top_episode.lower_bound.enabled=false DefaultDQNAgent.learner.top_episode.margin.enabled=false"
REM The plasticity, policy churn and replay fit probes are metrics only (NoGrad); their batch sizes are cut from
REM 4096/1024/1024 to 512/256/256 so that the probe forward fits the 8GB GPU of the sub machine (learning is unchanged).
SET "DMPROBE=DefaultDQNAgent.learner.plasticity.probe.batch_size=512 DefaultDQNAgent.learner.policy_churn.probe.batch_size=256 DefaultDQNAgent.learner.replay_fit.probe.batch_size=256"
SET "RUN_EXIT_CODE=0"
if /I "%QUEUE%"=="dm_d04" goto :dm_d04_stages

echo === D01. dropmerge 50m seed 1, 47e recipe + top episode memory with TD and the lower bound, plus the SAIL term on every replay row with clip_min 0 (LunarLander WFm0) ===
call :find_done D01_dm_wfm0_s1
if not defined DONE_DIR call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMB50M% %DMMUNCH% "%DMMET%" %DMMTAU3% %DMGEV% %DMGMET% %DMSGMET% %DMNDT20% %DMNZNET% %DMNZACT% %DMNZREP% %DMEPS4% %DMEV8% "%DMGSEL%" %DMGACT% %DMGSES% %DMGMETG% %DMGMETS% %DMPROBE% %DMWF0% "app.run_name=run_{t}_D01_dm_wfm0_s1"

echo === D01e. dropmerge eval-only 5000 x 5: D01 final ===
call :find_done D01e_dm_ev_wfm0
if not defined DONE_DIR call :find_ckpt "run_*_D01_dm_wfm0_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMEVONLY% %DMGEVONLY% %DMGMET% %DMNDT20% %DMNZNET% "A3.auto_load_file=%CKPT%" %DMEVBIG% "%DMGSEL%" %DMGACT% %DMGSESBIG% %DMGMETG% %DMGMETS% "app.run_name=run_{t}_D01e_dm_ev_wfm0"

echo === D02. dropmerge 50m seed 1, 47e recipe + no memory, the SAIL term on every replay row with clip_min 0 (LunarLander Wm0) ===
call :find_done D02_dm_wm0_s1
if not defined DONE_DIR call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMB50M% %DMMUNCH% "%DMMET%" %DMMTAU3% %DMGEV% %DMGMET% %DMSGMET% %DMNDT20% %DMNZNET% %DMNZACT% %DMNZREP% %DMEPS4% %DMEV8% "%DMGSEL%" %DMGACT% %DMGSES% %DMGMETG% %DMGMETS% %DMPROBE% %DMW0% "app.run_name=run_{t}_D02_dm_wm0_s1"

echo === D02e. dropmerge eval-only 5000 x 5: D02 final ===
call :find_done D02e_dm_ev_wm0
if not defined DONE_DIR call :find_ckpt "run_*_D02_dm_wm0_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMEVONLY% %DMGEVONLY% %DMGMET% %DMNDT20% %DMNZNET% "A3.auto_load_file=%CKPT%" %DMEVBIG% "%DMGSEL%" %DMGACT% %DMGSESBIG% %DMGMETG% %DMGMETS% "app.run_name=run_{t}_D02e_dm_ev_wm0"

echo === D03. dropmerge 50m seed 1, 47e recipe + top episode memory with TD only, no lower bound and no SAIL term (LunarLander C) ===
call :find_done D03_dm_gm_s1
if not defined DONE_DIR call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMB50M% %DMMUNCH% "%DMMET%" %DMMTAU3% %DMGEV% %DMGMET% %DMSGMET% %DMNDT20% %DMNZNET% %DMNZACT% %DMNZREP% %DMEPS4% %DMEV8% "%DMGSEL%" %DMGACT% %DMGSES% %DMGMETG% %DMGMETS% %DMPROBE% %DMG% "app.run_name=run_{t}_D03_dm_gm_s1"

echo === D03e. dropmerge eval-only 5000 x 5: D03 final ===
call :find_done D03e_dm_ev_gm
if not defined DONE_DIR call :find_ckpt "run_*_D03_dm_gm_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMEVONLY% %DMGEVONLY% %DMGMET% %DMNDT20% %DMNZNET% "A3.auto_load_file=%CKPT%" %DMEVBIG% "%DMGSEL%" %DMGACT% %DMGSESBIG% %DMGMETG% %DMGMETS% "app.run_name=run_{t}_D03e_dm_ev_gm"
if "%FAILED_RUNS%"=="0" goto :all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED, %FAILED_RUNS% FAILED ===
goto :beep_forever

:dm_d04_stages
SET "DMG8=%DMG% DefaultDQNAgent.learner.top_episode.batch_size=8"
SET "DMINIT=net.block.[DMImpalaConv64].init.mode=default net.block.[DMImpalaConv128].init.mode=default net.block.[DMImpalaRes64].init1.mode=default net.block.[DMImpalaRes64].init2.mode=default net.block.[DMImpalaRes128].init1.mode=default net.block.[DMImpalaRes128].init2.mode=default net.block.[IQNTauProj2048].init.mode=default"
SET "DMRNDBASE=run.$=run.@iqn32_stratified>run.@rnd"
SET "DMVD=DefaultDQNAgent.intrinsic.value_mode=decomposed DefaultDQNAgent.intrinsic.reward_scaler.constant_scale=0.01 DefaultDQNAgent.intrinsic.beta=1"
SET "DMMETVD=%DMMET%>metrics.scalar.@value_decomposition"

echo === D04. dropmerge 50m seed 1, 47e recipe + top episode memory with TD only (D03), 8 memory rows per batch instead of 32 ===
call :find_done D04_dm_gm8_s1
if not defined DONE_DIR call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMB50M% %DMMUNCH% "%DMMET%" %DMMTAU3% %DMGEV% %DMGMET% %DMSGMET% %DMNDT20% %DMNZNET% %DMNZACT% %DMNZREP% %DMEPS4% %DMEV8% "%DMGSEL%" %DMGACT% %DMGSES% %DMGMETG% %DMGMETS% %DMPROBE% %DMG8% "app.run_name=run_{t}_D04_dm_gm8_s1"

echo === D04e. dropmerge eval-only 5000 x 5: D04 final ===
call :find_done D04e_dm_ev_gm8
if not defined DONE_DIR call :find_ckpt "run_*_D04_dm_gm8_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMEVONLY% %DMGEVONLY% %DMGMET% %DMNDT20% %DMNZNET% "A3.auto_load_file=%CKPT%" %DMEVBIG% "%DMGSEL%" %DMGACT% %DMGSESBIG% %DMGMETG% %DMGMETS% "app.run_name=run_{t}_D04e_dm_ev_gm8"

echo === D05. dropmerge 50m seed 1, 47e recipe with torch default init for the conv, residual and tau projection blocks ===
call :find_done D05_dm_initdef_s1
if not defined DONE_DIR call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMB50M% %DMMUNCH% "%DMMET%" %DMMTAU3% %DMGEV% %DMGMET% %DMSGMET% %DMNDT20% %DMNZNET% %DMNZACT% %DMNZREP% %DMEPS4% %DMEV8% "%DMGSEL%" %DMGACT% %DMGSES% %DMGMETG% %DMGMETS% %DMPROBE% %DMINIT% "app.run_name=run_{t}_D05_dm_initdef_s1"

echo === D05e. dropmerge eval-only 5000 x 5: D05 final ===
call :find_done D05e_dm_ev_initdef
if not defined DONE_DIR call :find_ckpt "run_*_D05_dm_initdef_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%DMBASE%" "%DMBATCH%" run.seed=1 %DMEVONLY% %DMGEVONLY% %DMGMET% %DMNDT20% %DMNZNET% "A3.auto_load_file=%CKPT%" %DMEVBIG% "%DMGSEL%" %DMGACT% %DMGSESBIG% %DMGMETG% %DMGMETS% "app.run_name=run_{t}_D05e_dm_ev_initdef"

echo === D06. dropmerge 50m seed 1, 47e recipe + RND on the grid (run.@rnd) with the value decomposition ===
call :find_done D06_dm_rnddec_s1
if not defined DONE_DIR call :run_exe "%DMRNDBASE%" "%DMBATCH%" run.seed=1 %DMB50M% %DMMUNCH% "%DMMETVD%" %DMMTAU3% %DMGEV% %DMGMET% %DMSGMET% %DMNDT20% %DMNZNET% %DMNZACT% %DMNZREP% %DMEPS4% %DMEV8% "%DMGSEL%" %DMGACT% %DMGSES% %DMGMETG% %DMGMETS% %DMPROBE% %DMVD% "app.run_name=run_{t}_D06_dm_rnddec_s1"

echo === D06e. dropmerge eval-only 5000 x 5: D06 final ===
call :find_done D06e_dm_ev_rnddec
if not defined DONE_DIR call :find_ckpt "run_*_D06_dm_rnddec_s1"
if not defined DONE_DIR if defined CKPT call :run_exe "%DMRNDBASE%" "%DMBATCH%" run.seed=1 %DMEVONLY% %DMGEVONLY% %DMGMET% %DMNDT20% %DMNZNET% "A3.auto_load_file=%CKPT%" %DMEVBIG% "%DMGSEL%" %DMGACT% %DMGSESBIG% %DMGMETG% %DMGMETS% %DMVD% "app.run_name=run_{t}_D06e_dm_ev_rnddec"
if "%FAILED_RUNS%"=="0" goto :all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED, %FAILED_RUNS% FAILED ===
goto :beep_forever

:all_succeeded
echo === ALL DONE: %SUCCEEDED_RUNS% SUCCEEDED ===
goto :beep_forever


:use_ws
SET "WORKSPACE_ROOT=%DATA_WORKSPACES%\%~1"
SET "WS=--workspace "%WORKSPACE_ROOT%""
SET "RUNS=%WORKSPACE_ROOT%\runs"
if exist "%WORKSPACE_ROOT%\config\_main.txt" exit /b 0
mkdir "%WORKSPACE_ROOT%\config" 2>nul
>"%WORKSPACE_ROOT%\config\_main.txt" echo $include ^<%~2^>
exit /b 0

:find_done
SET "DONE_DIR="
for /f "delims=" %%d in ('dir /b /ad "%RUNS%\run_*_%~1" 2^>nul') do (
  findstr /m /c:"Stop training requested" "%RUNS%\%%d\*.log" >nul 2>&1 && SET "DONE_DIR=%%d"
)
if defined DONE_DIR echo %DATE% %TIME% SKIP %~1 already finished in %DONE_DIR%
exit /b 0

:run_exe
echo %DATE% %TIME% START %WS% %*
%RUNNER% %WS% %*
SET "RUN_EXIT_CODE=%ERRORLEVEL%"
if "%RUN_EXIT_CODE%"=="0" goto :run_succeeded
echo %DATE% %TIME% [ERROR] RUN FAILED exit_code=%RUN_EXIT_CODE% args=%*
SET /A FAILED_RUNS+=1
exit /b 0

:run_succeeded
SET /A SUCCEEDED_RUNS+=1
echo   %DATE% %TIME% END   %*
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

:no_exe
echo *** bin\%BUILD%\AnetRLRunner.exe not found or copy failed. Nothing was run.
goto :beep_forever

:beep_forever
powershell -NoProfile -Command "[console]::Beep(1000,800)" >nul 2>&1
ping -n 301 127.0.0.1 >nul
goto :beep_forever
