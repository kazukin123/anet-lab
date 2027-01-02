#include <limits>
#include <format>
#include <unordered_set>
#include "anet/trainer.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/profile.hpp"
#include "anet/observers.hpp"
#include "anet/tensor_util.hpp"
#include "anet/log.hpp"
#include "anet/env.hpp"
#include "anet/agent.hpp"


using namespace anet::rl;
namespace LOG = anet::log;

// 評価 session の途中経過を残す間隔。これより短い session は開始行と終了行だけになる。
constexpr std::chrono::seconds kSessionProgressInterval{30};

// ======================================================
// RunnerBase
// ======================================================

RunnerBase::RunnerBase(
    std::shared_ptr<anet::rl::BatchEnv> env, std::shared_ptr<anet::rl::Agent> agent, std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request, std::string name)
    : name_(std::move(name))
    , actor_key_(request.actor_key)
    , env_(env)
    , agent_(agent)
    , notifier_(notifier)
    , reward_ema_(0.001)
{
    InitializeMetrics();
    status_ = anet::rl::RunnerStatus::RUNNING;
    // 参照元のRunner名を付け、カタログ診断を利用者の設定へ結び付ける。
    try {
        actor_ = agent_->CreateActor(request);
    } catch (const std::exception& error) {
        ANET_SYSTEM_ERROR("Actor creation failed for Runner '" << name_ << "', actor_key='"
            << request.actor_key << "': " << error.what());
    }
}

// 行動選択と学習結果の受け取りだけに文脈を添え、Runner 自身の検査とは区別する。
template<class Function>
auto RunnerBase::RunAgentCall(Function call) const
{
    try {
        return call();
    } catch (const std::exception& error) {
        ANET_SYSTEM_ERROR("Runner '" << name_ << "', Env '" << env_->GetName()
            << "', actor_key='" << actor_key_ << "': " << error.what());
    }
}

void RunnerBase::InitializeMetrics()
{
    ANET_CHECK(env_ != nullptr);

    auto batch_env_spec = env_->GetBatchSpec();

    // メトリクス初期化
    episode_stats_accumulator_ = std::make_unique<EpisodeStatsAccumulator>(batch_env_spec);
    completed_episode_returns_.Reset();
    completed_episode_steps_.Reset();
    last_step_had_episode_end_ = false;
    last_completed_episodes_.clear();
}

void RunnerBase::UpdateMetrics(std::shared_ptr<const BatchStepResult> result)
{
    // 平均報酬更新
    float step_reward_mean = result->reward.mean().item<float>();
    last_reward_ = step_reward_mean;
    reward_ema_.Update(last_reward_);

}

bool RunnerBase::AccumulateAndNotifyEpisodeEnd(
    std::shared_ptr<const Runner> self, std::shared_ptr<const BatchStepResult> result, const StepCounts& event_counts)
{
    ANET_PROFILE_FUNC();

    ANET_CHECK(self != nullptr);
    ANET_CHECK(result != nullptr);

    const auto batch_env_spec = env_->GetBatchSpec();
    ValidateEpisodeStructure(env_->GetName(), batch_env_spec, *result);
    last_completed_episodes_ = episode_stats_accumulator_->Add(*result);
    const auto& completed = last_completed_episodes_;
    completed_episode_returns_.Reset();
    completed_episode_steps_.Reset();
    last_step_had_episode_end_ = !completed.empty();

    // 完了 group を昇順で通知し、直近 Step の return と steps を保持する。
    for (const auto& episode : completed) {
        completed_episode_returns_.Add(episode.episode_return);
        completed_episode_steps_.Add(static_cast<float>(episode.episode_steps));
        const int env_index = static_cast<int>(batch_env_spec.EnvIndexOfGroup(episode.group_index));
        EpisodeEndEvent event{ self, event_counts, agent_, env_, env_index, result };
        notifier_->Notify(event);
    }

    return last_step_had_episode_end_;
}

void RunnerBase::SetCompletedEpisodes(
    const std::vector<float>& returns, const std::vector<int64_t>& steps)
{
    // 対応が崩れた結果は公開せず、両集約を同じ採用 episode 群で確定する。
    ANET_CHECK_MSG(returns.size() == steps.size(),
        "Completed episode size mismatch. runner='" << name_
        << "' returns=" << returns.size() << " steps=" << steps.size()
        << " expected=equal sizes.");
    completed_episode_returns_.Reset();
    completed_episode_steps_.Reset();
    for (size_t i = 0; i < returns.size(); ++i) {
        completed_episode_returns_.Add(returns[i]);
        completed_episode_steps_.Add(static_cast<float>(steps[i]));
    }
}

StepCounts RunnerBase::DoUpdateFrame(int max_steps, ControlFunction pre_step_func, ControlFunction post_step_func, const MakeActionOptions& options)
{
    ANET_PROFILE_FUNC();

    int frame_step = 0;
    //StepCounts step_counts_;

    // --- 学習ステップを複数回回す ---
    while (max_steps < 0 || frame_step < max_steps) {
        ANET_PROFILE_SCOPE(step);

        // ステップ前制御
        if (pre_step_func != nullptr) {
            auto control_signal_pre = pre_step_func(step_counts_);
            if (control_signal_pre == anet::rl::ControlSignal::STOP) {
                status_ = anet::rl::RunnerStatus::COMPLETED;
                break;
            }
            if (control_signal_pre == anet::rl::ControlSignal::BREAK) {
                break;
            }
        }

        // Step実行
        step_counts_ = DoStep(options);

        // ステップ後処理
        if (post_step_func != nullptr) {
            auto control_signal_post = post_step_func(step_counts_);
            if (control_signal_post == anet::rl::ControlSignal::STOP) {
                status_ = anet::rl::RunnerStatus::COMPLETED;
                break;
            }
            if (control_signal_post == anet::rl::ControlSignal::BREAK) {
                break;
            }
        }

        // Stepカウント
        frame_step++;
    }

    // ログflush
    anet::MetricsLogger::Instance()->Flush();

    return step_counts_;
}

std::optional<float> RunnerBase::GetScalar(const std::string& key, int64_t index) const
{
    if (key == TRAIN_STEP) return static_cast<float>(step_counts_.train_step);
    if (key == EXP_STEP) return static_cast<float>(step_counts_.exp_step);
    if (key == LEARN_STEP) return static_cast<float>(step_counts_.learn_step);
    if (key == EPISODE_COUNT) return static_cast<float>(step_counts_.episode_count);
    if (key == SIM_STEP) return static_cast<float>(step_counts_.sim_step);

    if (key == "step_in_episode") {
        // 終端では完了結果の長さ、それ以外では既存accumulatorの現在値を返す。
        const auto spec = env_->GetBatchSpec();
        const int64_t group = spec.GroupOfLane(index);
        if (group < 0) return std::numeric_limits<float>::quiet_NaN();
        for (const auto& completed : last_completed_episodes_) {
            if (completed.group_index == group) return static_cast<float>(completed.episode_steps);
        }
        return static_cast<float>(episode_stats_accumulator_->GetCurrentSteps(index));
    }
    if (key == REWARD) return last_reward_;
    if (key == REWARD_EMA) return reward_ema_.Value();
    const auto aggregation_key = anet::ParseScalarAggregationKey(key);
    if (aggregation_key.has_value() && aggregation_key->base_key == "episode_return") {
        return completed_episode_returns_.Get(aggregation_key->aggregation);
    }
    if (aggregation_key.has_value() && aggregation_key->base_key == "episode_steps") {
        return completed_episode_steps_.Get(aggregation_key->aggregation);
    }


    return std::nullopt;
}


// ======================================================
// EvalRunner
// ======================================================

EvalRunner::EvalRunner(
    std::shared_ptr<anet::rl::BatchEnv> env,
    std::shared_ptr<anet::rl::Agent> agent,
    std::shared_ptr<anet::rl::Notifier> notifier,
    const ActorRequest& request,
    std::string name)
    : RunnerBase(env, agent, notifier, request, std::move(name))
    , action_spec_(env_->GetSpec().action_spec)
    , last_forced_(static_cast<size_t>(env_->GetBatchSpec().num_envs), false)
{
}

EvalRunner::EvalRunner(
    std::shared_ptr<anet::rl::EvalSessionEnv> env,
    std::shared_ptr<anet::rl::Agent> agent,
    std::shared_ptr<anet::rl::Notifier> notifier,
    const ActorRequest& request,
    std::string name)
    : EvalRunner(std::static_pointer_cast<BatchEnv>(env), std::move(agent), std::move(notifier), request, std::move(name))
{
    session_env_ = std::move(env);
}

std::optional<CompletedEpisodeResult> EvalRunner::GetCompletedEpisode(int64_t lane) const
{
    const auto spec = env_->GetBatchSpec();
    ANET_CHECK_MSG(lane >= 0 && lane < spec.num_envs, "Invalid episode lane=" << lane << " expected=[0," << spec.num_envs << ").");
    // 共有エピソードでは、どの lane も同じ完了結果を参照する。
    const auto group = spec.GroupOfLane(lane);
    for (const auto& episode : last_completed_episodes_) {
        if (episode.group_index == group) return episode;
    }
    return std::nullopt;
}

std::optional<float> EvalRunner::GetScalar(const std::string& key, int64_t index) const
{
    // 強制の有無はlane単位の遷移の事実で、集約値は持たない。
    if (key != kKeyForced) return RunnerBase::GetScalar(key, index);
    if (index < 0) return std::nullopt;
    if (index >= static_cast<int64_t>(last_forced_.size())) {
        ANET_SYSTEM_ERROR("Invalid EvalRunner scalar lane. key='" << kKeyForced << "' lane=" << index
            << " expected=[0, " << static_cast<int64_t>(last_forced_.size()) - 1 << "].");
    }
    return last_forced_[static_cast<size_t>(index)] ? 1.0f : 0.0f;
}

void EvalRunner::Sync(const StepCounts& source_counts)
{
    // 同期したnetworkと方策時計を同じセッションの学習座標に固定する。
    actor_->Sync();
    source_counts_ = source_counts;
}

struct EvalRunner::Transition {
    BatchExperience experience;
    StepCounts counts;
    std::shared_ptr<const BatchStepResult> result;
};

std::optional<bool> EvalRunner::IsActionLegal(int64_t lane, int64_t action) const
{
    const auto lanes = static_cast<int64_t>(last_forced_.size());
    const auto count = action_spec_.GetNumActions();
    if (lane < 0 || lane >= lanes || action < 0 || action >= count) {
        ANET_SYSTEM_ERROR("Invalid action query. lane=" << lane << " action=" << action
            << " expected lane=[0, " << lanes - 1 << "] action=[0, " << count - 1 << "].");
    }
    if (!env_initialized_) return std::nullopt;
    const auto mask = ReadActionMask(state_.obs, count);
    if (!mask) return std::nullopt;
    ANET_CHECK_MSG(mask->size(0) == lanes, ObsKeys::kActionMask << " batch=" << mask->size(0) << " expected " << lanes);
    return (*mask)[lane][action].item<bool>();
}

void EvalRunner::EnsureEnvReset()
{
    if (!env_initialized_) {
        // 環境初期化
        auto reset_result = env_->Reset();
        ValidateEpisodeStructure(env_->GetName(), env_->GetBatchSpec(), *reset_result);
        state_ = reset_result->state;
        env_initialized_ = true;
        ANET_LOG_DEBUG("env_->Reset() done. state=" << state_.ToString());
    }
}

EvalRunner::Transition EvalRunner::Advance(const MakeActionOptions& options)
{
    ANET_PROFILE_FUNC();
    // 範囲外なら Reset 前、局面で禁じられた行動なら Reset 後かつ Actor の前に拒否する。
    if (options.forced_actions) options.forced_actions->Validate(action_spec_, last_forced_.size());
    EnsureEnvReset();
    if (options.forced_actions) {
        if (const auto mask = ReadActionMask(state_.obs, action_spec_.GetNumActions())) {
            ANET_CHECK_MSG(mask->size(0) == static_cast<int64_t>(last_forced_.size()),
                ObsKeys::kActionMask << " batch=" << mask->size(0) << " expected " << last_forced_.size());
            options.forced_actions->ValidateLegal(*mask);
        }
    }

    // ステップ前情報
    auto train_step = step_counts_.train_step;
    ANET_LOG_DEBUG("step=" << train_step << " state=" << state_.ToString());

    // 行動選択
    const auto action_info = RunAgentCall([&] { return actor_->MakeAction(source_counts_, state_, options); });

    // 環境ステップ実行
    auto result = env_->Step(action_info);    // next_state, reward, done, truncated
    ANET_LOG_DEBUG("step=" << train_step << " action=" << action_info->ToString());
    ANET_LOG_DEBUG("step=" << train_step << " next_state=" << result->next_state.ToString());
    ANET_LOG_DEBUG("step=" << train_step << " continue_state=" << result->continue_state.ToString());
    ANET_LOG_DEBUG("step=" << train_step << " reward=" << anet::ToString(result->reward));
    ANET_ASSERT_DEVICE(result->next_state.obs, torch::kCPU);
    ANET_ASSERT_DEVICE(result->next_state.done, torch::kCPU);
    ANET_ASSERT_DEVICE(result->next_state.truncated, torch::kCPU);
    ANET_ASSERT_DEVICE(result->reward, torch::kCPU);
    ANET_ASSERT_DEVICE(result->continue_state.obs, torch::kCPU);
    ANET_ASSERT_DEVICE(result->continue_state.done, torch::kCPU);
    ANET_ASSERT_DEVICE(result->continue_state.truncated, torch::kCPU);

    // 同じ遷移の強制の有無と報酬を、読み手へ通知する前に確定する。
    if (options.forced_actions) {
        const auto mask = options.forced_actions->MakeMask(last_forced_.size(), torch::kCPU).contiguous();
        std::copy_n(mask.const_data_ptr<bool>(), last_forced_.size(), last_forced_.begin());
    } else {
        std::fill(last_forced_.begin(), last_forced_.end(), false);
    }
    UpdateMetrics(result);

    // カウント更新
    step_counts_.train_step++;
    step_counts_.exp_step += result->n_transitions;
    step_counts_.episode_count += result->n_episode_end;

    return {.experience = BatchExperience(state_, action_info, result->reward, result->next_state),
        .counts = step_counts_, .result = result};
}

void EvalRunner::NotifyTransition(const Transition& step)
{
    ANET_PROFILE_FUNC();
    TrainEvent event{{.experience = step.experience, .runner = shared_from_this(), .counts = step.counts,
        .agent = agent_}, env_, step.result, step.experience.action};
    notifier_->Notify(event);
    state_ = step.result->continue_state;
}

StepCounts EvalRunner::DoStep(const StepCounts& event_counts, const MakeActionOptions& options)
{
    torch::NoGradGuard grad_guard;
    const auto step = Advance(options);
    // 終了値を先に確定し、Train の購読側から同じ遷移の集計を読めるようにする。
    AccumulateAndNotifyEpisodeEnd(shared_from_this(), step.result, event_counts);
    NotifyTransition(step);
    return step_counts_;
}

StepCounts EvalRunner::DoStep(const StepCounts& event_counts)
{
    return DoStep(event_counts, {});
}

StepCounts EvalRunner::DoStep(const MakeActionOptions& options)
{
    torch::NoGradGuard grad_guard;
    const auto step = Advance(options);
    AccumulateAndNotifyEpisodeEnd(shared_from_this(), step.result, step.counts);
    NotifyTransition(step);
    return step_counts_;
}

void EvalRunner::RunSession(const StepCounts& event_counts, std::stop_token stop)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(session_env_ != nullptr,
        "EvalRunner::RunSession is only available for configured Eval. runner='" << name_ << "'.");

    // 同期・Reset・通知まで含むセッション全体を、train 側の開始座標に対応づける。
    // 開始行は発火時点で scheduler 側が出すため、ここでは所要時間の起点だけを取る。
    const auto session_start = std::chrono::high_resolution_clock::now();
    detail::SessionProgressLog progress(name_, session_env_->GetEvalEpisodes(), event_counts,
        detail::SessionProgressLog::Clock::now(), kSessionProgressInterval);

    Sync(event_counts);
    const auto reset_result = session_env_->Reset();
    ValidateEpisodeStructure(session_env_->GetName(), session_env_->GetBatchSpec(), *reset_result);
    state_ = reset_result->state;
    env_initialized_ = true;

    // 通常の完了通知を抑制し、採用 episode の確定値が有効な Step 直後にだけ通知する。
    size_t completed = 0;
    while (!stop.stop_requested() && !session_env_->GetSessionResult().has_value()) {
        std::shared_ptr<const BatchStepResult> step;
        {
            torch::NoGradGuard grad_guard;
            const auto transition = Advance({});
            last_step_had_episode_end_ = false;
            NotifyTransition(transition);
            step = transition.result;
        }
        for (const int64_t group : session_env_->LastAdoptedGroups()) {
            const int env_index = static_cast<int>(session_env_->GetBatchSpec().EnvIndexOfGroup(group));
            notifier_->Notify(EpisodeEndEvent{
                .runner = shared_from_this(), .counts = event_counts,
                .agent = agent_, .env = session_env_, .env_index = env_index, .step_result = step });
            ++completed;
        }
        // 長い session だけ、間隔ごとに進み具合を残す（前景では学習側の表示が止まるため）。
        if (const auto line = progress.Update(static_cast<int>(completed), detail::SessionProgressLog::Clock::now())) {
            LOG::info() << *line;
        }
    }

    // 協調停止では部分 episode trace だけを残し、session 確定通知と scalar は出さない。
    if (!session_env_->GetSessionResult().has_value()) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - session_start).count();
        LOG::info() << std::format(
            "run.eval.[{}]: session cancelled learn_step={} exp_step={} elapsed={:.2f}s completed={}",
            name_, event_counts.learn_step, event_counts.exp_step, elapsed, completed);
        if (const auto logger = anet::MetricsLogger::Instance()) {
            logger->Log("eval.[" + name_ + "].session_cancelled", anet::json{
                {"learn_step", event_counts.learn_step},
                {"exp_step", event_counts.exp_step},
                {"elapsed_sec", elapsed},
                {"completed", completed},
            });
        }
        return;
    }

    // Runner の return と steps は全採用 episode の完了後に確定し、セッションを一度だけ通知する。
    const auto session_result = session_env_->GetSessionResult();
    ANET_CHECK(session_result.has_value());
    SetCompletedEpisodes(session_result->episode_returns, session_result->episode_steps);
    last_step_had_episode_end_ = true;
    SessionEndEvent event{
    	.runner = shared_from_this(),
    	.counts = event_counts,
        .agent = agent_,
        .env = session_env_ };
    notifier_->Notify(event);

    // 正常な通知完了後に、metrics と同じ確定値で所要時間を記録する。
    const double elapsed = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - session_start).count();
    LOG::verbose() << std::format(
        "run.eval.[{}]: session end learn_step={} exp_step={} elapsed={:.2f}s"
        " mean.episode_return={} max.episode_return={} mean.episode_steps={} max.episode_steps={}",
        name_, event_counts.learn_step, event_counts.exp_step, elapsed,
        GetScalar("mean.episode_return").value(), GetScalar("max.episode_return").value(),
        GetScalar("mean.episode_steps").value(), GetScalar("max.episode_steps").value());
}


anet::rl::detail::SessionProgressLog::SessionProgressLog(std::string name, int total_episodes,
    const StepCounts& counts, Clock::time_point start, Clock::duration interval)
    : name_(std::move(name)), total_episodes_(total_episodes), counts_(counts)
    , start_(start), last_(start), interval_(interval)
{
}

std::optional<std::string> anet::rl::detail::SessionProgressLog::Update(int completed, Clock::time_point now)
{
    // 全 episode の完了は終了行が伝えるので、途中の間だけ間隔ごとに 1 行にする。
    if (completed >= total_episodes_ || now - last_ < interval_) return std::nullopt;
    last_ = now;
    const double elapsed = std::chrono::duration<double>(now - start_).count();
    const auto eta = completed > 0
        ? std::format("{:.2f}s", elapsed * (total_episodes_ - completed) / completed) : std::string("n/a");
    return std::format("run.eval.[{}]: session progress completed={}/{} elapsed={:.2f}s eta={} learn_step={} exp_step={}",
        name_, completed, total_episodes_, elapsed, eta, counts_.learn_step, counts_.exp_step);
}


// ======================================================
// TrainRunner
// ======================================================

TrainRunner::TrainRunner(
    //const ConfigData& config_data,
    std::shared_ptr<anet::rl::BatchEnv> env, std::shared_ptr<anet::rl::Agent> agent, std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request)
    : RunnerBase(env, agent, notifier, request, "train")
{
    this->learner_ = agent_->CreateLearner();
}

std::optional<float> TrainRunner::GetScalar(const std::string& key, int64_t index) const
{
    if (key == TRAIN_REWARD) return last_reward_;
    if (key == TRAIN_REWARD_EMA) return reward_ema_.Value();

    if (key == TRAIN_STEP_PER_SEC) {
        return train_step_per_sec_ema_.IsInitialized()
            ? train_step_per_sec_ema_.Value()
            : std::numeric_limits<float>::quiet_NaN();
    }
    if (key == EXP_STEP_PER_SEC) {
        return exp_step_per_sec_ema_.IsInitialized()
            ? exp_step_per_sec_ema_.Value()
            : std::numeric_limits<float>::quiet_NaN();
    }

    if (key == ELAPSE_HOUR) {
        std::chrono::high_resolution_clock::time_point now = std::chrono::high_resolution_clock::now();
        auto elapse_msec = static_cast<float>(std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count());
        auto elapse_hour = elapse_msec / 1000.0f / 60.0f / 60.0f;
        return elapse_hour;
    }

    return RunnerBase::GetScalar(key, index);
}

void TrainRunner::Shutdown()
{
    env_->Shutdown();
    notifier_->Clear();
}

void TrainRunner::CalcPerformanceMetrics()
{
    // メトリクス算出（処理性能系）
    auto train_step = step_counts_.train_step;
    auto exp_step = step_counts_.exp_step;
    auto train_step_delta = train_step - last_train_step_;
    auto exp_step_delta = exp_step - last_exp_step_;
    auto now = std::chrono::high_resolution_clock::now();
    auto usec_diff = std::chrono::duration_cast<std::chrono::microseconds>(now - last_time_).count();

    // 閾値未満は last_time_ を進めず次回へ繰り越す（時間を捨てない）
    if (usec_diff < kPerfMinUsec) return;

    // 窓の長さで重み付けするため、レートと経過時間を組で EMA へ渡す
    const float dt = static_cast<float>(usec_diff) / 1000000.0f;
    train_step_per_sec_ema_.Update(static_cast<float>(train_step_delta) / dt, dt);
    exp_step_per_sec_ema_.Update(static_cast<float>(exp_step_delta) / dt, dt);

    last_time_ = now;
    last_train_step_ = train_step;
    last_exp_step_ = exp_step;
}


// ======================================================
// SerialTrainRunner
// ======================================================

SerialTrainRunner::SerialTrainRunner(
    std::shared_ptr<anet::rl::BatchEnv> env, std::shared_ptr<anet::rl::Agent> agent, std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request)
    : TrainRunner(env, agent, notifier, request)
{
    ;
}

StepCounts SerialTrainRunner::DoStep(const MakeActionOptions& options)
{
    ANET_PROFILE_FUNC();

    ANET_ASSERT(status_ == anet::rl::RunnerStatus::RUNNING);

    // EnvSpec取得
    auto env_spec = env_->GetSpec();
    auto batch_env_spec = env_->GetBatchSpec();

    if (!env_initialized_) {
        ANET_PROFILE_SCOPE(initialize);

        // 環境初期化
        auto reset_result = env_->Reset();
        ValidateEpisodeStructure(env_->GetName(), env_->GetBatchSpec(), *reset_result);
        state_ = reset_result->state;
        env_initialized_ = true;
        ANET_LOG_DEBUG("env_->Reset() done. state=" << state_.ToString());
        ANET_ASSERT_DEVICE_CPU_MSG(state_.obs, "Initial state");
#if ANET_ENABLE_ASSERT
        env_spec.state_spec.AssertObservation(state_.obs);
#endif

        // 時間計測開始
        start_time_ = std::chrono::high_resolution_clock::now();
        last_time_ = start_time_;
    }

    ANET_PROFILE_SCOPE(make_action);

    // --- 学習ステップを回す ---
    float frame_total_reward = 0.0f;
    int frame_step = 0;

    // ステップ前情報
    auto train_step = step_counts_.train_step;

    // Stateチェック
    ANET_LOG_DEBUG("step=" << train_step);// << " state=" << state_.ToString());
    ANET_ASSERT_MSG(state_.obs.IsValid(), "state_.obs is invalid.");
//    ANET_ASSERT(env_spec.state_spec.MatchesRange(state_.obs));
    const int N = state_.obs.Size(0);

    // 行動選択
    auto action_info = RunAgentCall([&] { return actor_->MakeAction(step_counts_, state_, options); });
    //ANET_LOG_DEBUG("step=" << train_step << " action=" << action_info->ToString());
    ANET_ASSERT_SHAPE(action_info->GetAction(), {N});

    ANET_PROFILE_SCOPE_NEXT(env_step);

    // 環境ステップ実行
    auto result = env_->Step(action_info);    // next_state, reward, done, truncated
    //ANET_LOG_DEBUG("step=" << train_step << " reward=" << anet::ToString(result->reward));
    //ANET_LOG_DEBUG("step=" << train_step << " next_state=" << result->next_state.ToString());
    ANET_ASSERT_DEVICE(result->next_state.obs, torch::kCPU);
    ANET_ASSERT_DEVICE(result->next_state.done, torch::kCPU);
    ANET_ASSERT_DEVICE(result->next_state.truncated, torch::kCPU);
    ANET_ASSERT_DEVICE(result->reward, torch::kCPU);
    ANET_ASSERT_DEVICE(result->continue_state.obs, torch::kCPU);
    ANET_ASSERT_DEVICE(result->continue_state.done, torch::kCPU);
    ANET_ASSERT_DEVICE(result->continue_state.truncated, torch::kCPU);
    ANET_ASSERT_SHAPE(result->next_state.done, { N });
    ANET_ASSERT_SHAPE(result->next_state.truncated, { N });
    ANET_ASSERT_SHAPE(result->reward, { N });
    ANET_ASSERT_SHAPE(result->continue_state.done, { N });
    ANET_ASSERT_SHAPE(result->continue_state.truncated, { N });

    auto self = this->shared_from_this();

    ANET_PROFILE_SCOPE_NEXT(env_step_post);

    //メトリクス更新
    UpdateMetrics(result);
    AccumulateAndNotifyEpisodeEnd(self, result, step_counts_);

    // Agent更新
    ANET_PROFILE_SCOPE_NEXT(update_agent);
    anet::rl::BatchExperience exp({
        state_.Clone(),
        action_info,                   // ActionはAgent内で新規アロケートされているため安全
        result->reward.clone(),
        result->next_state.Clone()
        });
    auto update_results = RunAgentCall([&] { return learner_->UpdateFromBatch(step_counts_, exp); });

    // LearnEvent
    ANET_PROFILE_SCOPE_NEXT(learn_event);
    if (!update_results.empty()) {
        torch::NoGradGuard grad_guard;

        anet::rl::LearnEvent event{  exp, self, step_counts_, agent_, update_results };
        notifier_->Notify(event);
    }

    // TrainEvent
    ANET_PROFILE_SCOPE_NEXT(train_event);
    {
        torch::NoGradGuard grad_guard;

        anet::rl::TrainEvent train_event{ exp, self, step_counts_, agent_, update_results, env_, result, action_info };
        notifier_->Notify(train_event);
        state_ = result->continue_state;
    }

    // カウント更新(通知した後に次のSTEPに備えて更新する、の方針）
    step_counts_.train_step++;
    step_counts_.update_step++;
    step_counts_.learn_step += update_results.size();
    step_counts_.exp_step += result->n_transitions;
    step_counts_.episode_count += result->n_episode_end;

    // 性能関連メトリクスを更新
    CalcPerformanceMetrics();

    return step_counts_;
}


// ======================================================
// PipelineTrainRunner
// ======================================================

PipelineTrainRunner::PipelineTrainRunner(
    std::shared_ptr<anet::rl::BatchEnv> env, std::shared_ptr<anet::rl::Agent> agent, std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request)
    : TrainRunner(env, agent, notifier, request)
{
    // 専用の学習用バックグラウンドスレッドを1つだけ生成
    learn_pool_ = std::make_unique<anet::PinnedThreadPool>(1, "LearnThread");
}

void PipelineTrainRunner::Shutdown()
{
    ANET_PROFILE_FUNC();
    // 最後の学習も待ち、次のDoStepが無くてもworkerの例外を呼出元へ届ける。
    if (learn_pool_) {
        learn_pool_->WaitAll();
        learn_pool_->Stop();
    }
    if (learn_future_.valid()) RunAgentCall([&] { return learn_future_.get(); });
    TrainRunner::Shutdown();
}

StepCounts PipelineTrainRunner::DoStep(const MakeActionOptions& options)
{
    ANET_PROFILE_FUNC();

    // ==========================================================
    // 初期化処理
    // ==========================================================
    if (!env_initialized_) {
        ANET_PROFILE_SCOPE(initialize);

        // EnvSpec取得
        auto env_spec = env_->GetSpec();

        // 環境初期化
        auto reset_result = env_->Reset();
        ValidateEpisodeStructure(env_->GetName(), env_->GetBatchSpec(), *reset_result);
        state_ = reset_result->state;
        env_initialized_ = true;
        //ANET_LOG_DEBUG("env_->Reset() done. state=" << state_.ToString());
        ANET_ASSERT_DEVICE_CPU_MSG(state_.obs, "Initial state");
#if ANET_ENABLE_ASSERT
        env_spec.state_spec.AssertObservation(state_.obs);
#endif

        // 時間計測開始
        start_time_ = std::chrono::high_resolution_clock::now();
        last_time_ = start_time_;
    }

    // ==========================================================
    // 待ち合わせ (前回の学習完了を確実に待つ)
    // ==========================================================
    if (learn_future_.valid()) {
    	// Learn完了待ち＆結果取得
        auto result_list = RunAgentCall([&] { return learn_future_.get(); });

        // LearnEvent
        if (!result_list.empty()) {
            torch::NoGradGuard grad_guard;
            anet::rl::LearnEvent learn_event{ prev_exp_, shared_from_this(), prev_counts_, agent_, result_list };
            notifier_->Notify(learn_event);
        }

        // TrainEvent
        {
            torch::NoGradGuard grad_guard;
            anet::rl::TrainEvent train_event{
                prev_exp_, shared_from_this(), prev_counts_, agent_, result_list, env_, prev_result_, prev_action_info_
            };
            notifier_->Notify(train_event);
        }

        step_counts_.update_step++;
        step_counts_.learn_step += result_list.size();
    }

    // ==========================================================
    // 推論 (GPUが空なので最速で終わる)
    // ==========================================================
    auto action_info = RunAgentCall([&] { return actor_->MakeAction(step_counts_, state_, options); });

    // ==========================================================
    // 非同期学習の投入
    // ==========================================================
    if (has_prev_data_) {
        auto learner = learner_;
        auto exp = prev_exp_;
        auto counts = prev_counts_;

        learn_future_ = learn_pool_->EnqueueFuture(0, [learner, counts, exp]() {
            return learner->UpdateFromBatch(counts, exp);
            });
    }

    // ==========================================================
    // ENVを動かす(LearnerがGPUを全力で回している裏で重いEnv処理をCPUで回す)
    // ==========================================================
    auto result = env_->Step(action_info);
    UpdateMetrics(result);
    AccumulateAndNotifyEpisodeEnd(shared_from_this(), result, step_counts_);

    // ==========================================================
    // 後片付け
    // ==========================================================

    // 次ステップ向けのデータ保存
    prev_exp_ = anet::rl::BatchExperience({
        state_.Clone(),
        action_info,                   // ActionはAgent内で新規アロケートされているため安全
        result->reward.clone(),
        result->next_state.Clone()
        });
    prev_result_ = result;
    prev_action_info_ = action_info;
    prev_counts_ = step_counts_;
    has_prev_data_ = true;

	// 次ステップ向けにStepを更新
    state_ = result->continue_state;

    // カウンタ更新
    step_counts_.train_step++;
    step_counts_.exp_step += result->n_transitions;
    step_counts_.episode_count += result->n_episode_end;

    // 性能関連メトリクスを更新
    CalcPerformanceMetrics();

    return step_counts_;
}


// ======================================================
// RunnerFactory
// ======================================================

static void ValidateMainRunnerType(const std::string& type)
{
    const auto normalized = anet::ToLower(type);
    if (normalized != "serial" && normalized != "pipeline") {
        ANET_SYSTEM_ERROR("Invalid run.train.runner_type='" << type << "'; expected serial or pipeline (case-insensitive).");
    }
}

std::shared_ptr<TrainRunner> RunnerFactory::CreateMainRunner(
    const std::string& type, std::shared_ptr<anet::rl::BatchEnv> env,
    std::shared_ptr<anet::rl::Agent> agent, std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request)
{
    ValidateMainRunnerType(type);
    if (anet::ToLower(type) == "pipeline") {
        return std::make_shared<PipelineTrainRunner>(env, agent, notifier, request);
    } else {
        return std::make_shared<SerialTrainRunner>(env, agent, notifier, request);
    }
}


// ======================================================
// RunManager
// ======================================================

struct RunManager::Config : public anet::Config
{
    uint64_t seed = 0;
    int num_envs = 1;
    std::string main_runner_type = "serial";
    std::string actor = "train";

    std::string eval_device = "auto";
    torch::Device effective_eval_device = torch::kCPU;

    Config(const anet::ConfigData& config_data, const std::string& config_prefix = "run")
        : anet::Config(config_data, config_prefix)
    {
        ANET_READ_CONFIG(config_data, seed);
        ReadConfig(config_data, "train.num_envs", num_envs);
        if (num_envs <= 0) {
            ANET_SYSTEM_ERROR("Invalid " << GetFullKey("train.num_envs") << "=" << num_envs
                << ". Expected a positive value.");
        }
        ReadConfig(config_data, "train.runner_type", main_runner_type);
        ValidateMainRunnerType(main_runner_type);
        ReadConfig(config_data, "train.actor", actor);
        ANET_READ_CONFIG(config_data, eval_device);
        effective_eval_device = anet::ParseDevice(eval_device, "run.eval_device");
        my_config_json_["effective_eval_device"] = effective_eval_device.str();
    }

    torch::Device GetEvalDevice() const
    {
        return effective_eval_device;
    }
};

static void CheckEnvName(const std::unordered_map<std::string, std::string>& owners,
    const std::string& name, const std::string& requested_owner)
{
    if (name.empty()) {
        ANET_SYSTEM_ERROR("Env name must not be empty. requested_owner='" << requested_owner
            << "'. Env names must be unique within a Run.");
    }
    const auto it = owners.find(name);
    if (it != owners.end()) {
        ANET_SYSTEM_ERROR("Duplicate Env name '" << name << "' within Run: existing_owner='"
            << it->second << "', requested_owner='" << requested_owner
            << "'. Env names must be unique within a Run.");
    }
}

using EvalConfigs = std::unordered_map<std::string, anet::ConfigData>;

struct RunManager::EvalScheduleConfig {
    static std::unordered_map<std::string, EvalScheduleConfig> Read(
        const EvalConfigs& eval_configs, const EvalConfigs& schedule_configs);

    int interval;
    int offset;
    int warmup_count;
    bool use_background;
    bool wait_on_exit;
};

static void ValidatePlannedNames(const EvalConfigs& eval_configs, const std::vector<std::string>& reserved_env_names)
{
    std::unordered_map<std::string, std::string> planned_name_owners;
    const auto validate_planned_name = [&](const std::string& name, const std::string& owner) {
        CheckEnvName(planned_name_owners, name, owner);
        planned_name_owners.emplace(name, owner);
    };
    validate_planned_name("train", "main Train");
    for (const auto& name : reserved_env_names) {
        validate_planned_name(name, name);
    }
    for (const auto& [tag, eval_config] : eval_configs) {
        (void)eval_config;
        validate_planned_name(tag, "configured Eval tag '" + tag + "'");
    }
}

std::unordered_map<std::string, RunManager::EvalScheduleConfig> RunManager::EvalScheduleConfig::Read(
    const EvalConfigs& eval_configs, const EvalConfigs& eval_schedule_configs)
{
    std::unordered_map<std::string, EvalScheduleConfig> resolved_eval_schedules;
    for (const auto& [tag, schedule_config] : eval_schedule_configs) {
        if (!eval_configs.contains(tag)) {
            ANET_SYSTEM_ERROR("Unknown run.eval_schedule tag '" << tag
                << "'. Define run.eval.[" << tag << "] before scheduling it.");
        }
        if (!schedule_config.Has("interval")) {
            ANET_SYSTEM_ERROR("Missing required run.eval_schedule.[" << tag
                << "].interval. Expected a non-negative integer (0 disables the schedule).");
        }
        int interval = 0;
        schedule_config.Read("interval", interval, interval);
        if (interval < 0) {
            ANET_SYSTEM_ERROR("Invalid run.eval_schedule.[" << tag << "].interval=" << interval
                << ". Expected a non-negative value.");
        }
        // 休止かどうかを決める前に、発火列を指定する値も検証する。
        int offset = 0;
        schedule_config.Read("offset", offset, offset);
        if (offset < 0) {
            ANET_SYSTEM_ERROR("Invalid run.eval_schedule.[" << tag << "].offset=" << offset
                << ". Expected a non-negative value.");
        }
        int warmup_count = 1;
        schedule_config.Read("warmup_count", warmup_count, warmup_count);
        if (warmup_count < 0) {
            ANET_SYSTEM_ERROR("Invalid run.eval_schedule.[" << tag << "].warmup_count=" << warmup_count
                << ". Expected a non-negative value.");
        }
        bool use_background = true;
        schedule_config.Read("use_background", use_background, use_background);
        bool wait_on_exit = true;
        schedule_config.Read("wait_on_exit", wait_on_exit, wait_on_exit);
        schedule_config.RequireAllKeysRead();
        resolved_eval_schedules.emplace(tag, EvalScheduleConfig{
            .interval = interval,
            .offset = offset,
            .warmup_count = warmup_count,
            .use_background = use_background,
            .wait_on_exit = wait_on_exit,
        });
    }
    return resolved_eval_schedules;
}

static std::shared_ptr<const Runner> ResolveRunner(RunnerScope scope, const std::string& eval_name,
    const std::shared_ptr<TrainRunner>& train_runner,
    const std::unordered_map<std::string, std::shared_ptr<EvalRunner>>& eval_runners,
    const std::unordered_set<std::string>& dormant_eval_tags)
{
    // 定義済みの休止tagは一度だけ通知し、未知tagは構築時に止める。
    if (scope == RunnerScope::TRAIN) return train_runner;
    auto it = eval_runners.find(eval_name);
    if (it == eval_runners.end()) {
        if (dormant_eval_tags.contains(eval_name)) {
            LOG::info_once(eval_name) << "Skipping metrics for unscheduled eval tag. tag='" << eval_name
                << "'. The tag is defined in run.eval but has no active "
                << "run.eval_schedule entry.";
            return nullptr;
        }
        ANET_SYSTEM_ERROR("Unknown eval name '" << eval_name << "' in metrics config.");
    }
    return it->second;
}

template<class ScopedObserver, class Definitions, class Resolve>
static void AttachObservers(const Definitions& definitions, Notifier& notifier, const Resolve& resolve)
{
    // eventごとのwrapperで同じ順序を保ち、休止tagの購読は作らない。
    for (const auto& definition : definitions) {
        auto runner = resolve(definition.scope, definition.eval_name);
        if (!runner) continue;
        notifier.Attach(std::make_shared<ScopedObserver>(definition.obs, runner));
    }
}

template<class Definition, class Resolve>
static std::vector<Definition> CompleteDefinitions(const std::vector<Definition>& definitions,
    const std::unordered_map<std::string, int>& eval_episode_counts, const Resolve& resolve)
{
    // dormant evalは除外し、実際の購読先からeval条件を確定する。
    std::vector<Definition> attached;
    for (auto definition : definitions) {
        const auto runner = resolve(definition.scope, definition.eval_name);
        if (!runner) continue;
        if (definition.scope == RunnerScope::EVAL) {
            definition.eval_episodes = eval_episode_counts.at(definition.eval_name);
            definition.num_envs = runner->GetBatchEnv()->GetBatchSpec().num_envs;
        }
        attached.push_back(std::move(definition));
    }
    return attached;
}

static void WriteDefinitions(const std::string& tag, const anet::json& definitions)
{
    // 解決済み定義を1レコードに残す正本(ADR 0029)。既存json recordの契約を保つ。
    // traceはscalarと別チャネルであり、scalar購読ヒントにも混ぜない。
    if (!definitions.empty()) anet::MetricsLogger::Instance()->Log(tag, definitions);
}

static void ConfigureSubscriptions(Agent& agent, const std::vector<ObserverFactory::ScalarMetricDef>& definitions)
{
    // 実際にattachしたscalar定義だけを、学習開始前の静的な購読情報として渡す。
    std::vector<ScalarMetricSubscription> subscriptions;
    subscriptions.reserve(definitions.size());
    for (const auto& definition : definitions) subscriptions.push_back(definition.ToSubscription());
    agent.ConfigureScalarMetricSubscriptions(subscriptions);
}

static void WireMetrics(ObserverFactory& factory, std::shared_ptr<TrainRunner> train_runner,
    const std::unordered_map<std::string, std::shared_ptr<EvalRunner>>& eval_runners,
    const std::unordered_set<std::string>& dormant_eval_tags,
    const std::unordered_map<std::string, int>& eval_episode_counts,
    std::shared_ptr<Notifier> notifier, std::shared_ptr<Agent> agent)
{
    // 同じ構築境界で既存の順序のまま配線し、通知開始前に定義を確定する。
    const auto resolve_runner = [&](RunnerScope scope, const std::string& eval_name) {
        return ResolveRunner(scope, eval_name, train_runner, eval_runners, dormant_eval_tags);
    };
    const auto train_obs = factory.GetUpdateObservers();
    const auto learn_obs = factory.GetLearnObservers();
    const auto episode_end_obs = factory.GetEpisodeEndObservers();
    AttachObservers<RunnerScopedTrainObserver>(train_obs, *notifier, resolve_runner);
    AttachObservers<RunnerScopedLearnObserver>(learn_obs, *notifier, resolve_runner);
    AttachObservers<RunnerScopedEpisodeEndObserver>(episode_end_obs, *notifier, resolve_runner);
    AttachObservers<RunnerScopedSessionEndObserver>(factory.GetSessionEndObservers(), *notifier, resolve_runner);
    const auto attached_defs = CompleteDefinitions(factory.GetScalarMetricDefs(), eval_episode_counts, resolve_runner);
    WriteDefinitions("metrics.scalar.defs", ScalarMetricDefsToJson(attached_defs));
    const auto attached_trace_defs = CompleteDefinitions(factory.GetTraceMetricDefs(), eval_episode_counts, resolve_runner);
    WriteDefinitions("metrics.trace.defs", TraceMetricDefsToJson(attached_trace_defs));
    ConfigureSubscriptions(*agent, attached_defs);
}

RunManager::RunManager(const ConfigData& source_config_data, std::vector<std::string> reserved_env_names)
{
    // 部品を複製しても通知は Run ごとに数え、次の Run では記録を持ち越さない。
    LOG::ResetNotifications();
    const auto config_data = source_config_data.CreateReadScope();
    // Config
    config_ = std::make_unique<Config>(config_data);
    LOG::info() << "RunManager effective_eval_device=" << config_->GetEvalDevice();

    const auto eval_configs = config_data.MakeSubConfigData("run.eval");
    const auto eval_schedule_configs = config_data.MakeSubConfigData("run.eval_schedule");
    ValidatePlannedNames(eval_configs, reserved_env_names);
    const auto schedules = EvalScheduleConfig::Read(eval_configs, eval_schedule_configs);
    if (!TryCreateTrainRunner(config_data)) return;

    ObserverFactory factory(config_data);
    std::unordered_set<std::string> dormant_eval_tags;
    std::unordered_map<std::string, int> eval_episode_counts;
    for (const auto& [tag, data] : eval_configs) {
        const auto found = schedules.find(tag);
        const auto scheduled = found != schedules.end() && found->second.interval > 0;
        const auto episodes = ConfigureEval(tag, data, scheduled ? &eval_schedule_configs.at(tag) : nullptr,
            scheduled ? &found->second : nullptr, factory);
        if (episodes) eval_episode_counts.emplace(tag, *episodes);
        else dormant_eval_tags.insert(tag);
    }
    WireMetrics(factory, train_runner_, eval_runners, dormant_eval_tags, eval_episode_counts, notifier_, agent_);
    status_ = anet::rl::RunnerStatus::RUNNING;
}

bool RunManager::TryCreateTrainRunner(const ConfigData& config_data)
{
    // Env種別を解決し、以後の生成は共通builder/factory契約だけで扱う。
    anet::rl::BatchEnvBuilderConfig env_config(config_data);

    // seed
    if (config_->seed == 0) {
        master_seed_ = std::make_unique<anet::MasterSeedManager>();
    } else {
        master_seed_ = std::make_unique<anet::MasterSeedManager>(config_->seed);
    }

    // seed値生成
    auto global_seed = master_seed_->GetMasterSeed();
    auto train_env_seed = master_seed_->GetGroupSeed("env");
    auto agent_seed = master_seed_->GetGroupSeed("agent");
    LOG::info() << "global_seed=" << global_seed << " train_env_seed="
        << train_env_seed << " agent_seed=" << agent_seed;

    // パラメータ記録
    anet::MetricsLogger::Instance()->Log("train/seed",
        { "global_seed", global_seed, "agent_seed", agent_seed, "train_env_seed", train_env_seed });
    anet::MetricsLogger::Instance()->Log(*config_);
    anet::MetricsLogger::Instance()->Flush();

    // Notifier生成
    notifier_ = std::make_shared<Notifier>();

    // BatchEnv生成
    LOG::info() << "env_config=" << env_config.ToString();
    env_factory_ = std::make_unique<anet::rl::BatchEnvBuilder>(env_config, config_data, config_->num_envs);
    env_class_id_ = env_config.class_id;
    EnsureEnvNameAvailable("train", "main Train");
    env_ = env_factory_->CreateBatchEnv("train", train_env_seed, -1, anet::rl::RunMode::Train);
    if (env_ == nullptr) {
        LOG::error() << "Failed to create env. " << env_config.GetFullKey("class_id") << "=\"" << env_class_id_
            << "\". Check that the selected workspace config includes an environment config.";
        return false;
    }
    LogEnvConfig(*env_);

    // BatchEnvログ
    auto batch_env_spec = env_->GetBatchSpec();
    auto env_spec = env_->GetSpec();
    LOG::info() << "batch_env_spec=" << batch_env_spec.ToString();
    LOG::info() << "env_spec=" << env_spec.ToString();
    anet::MetricsLogger::Instance()->Log("env/batch_env_spec", batch_env_spec.ToJson());
    anet::MetricsLogger::Instance()->Log("env/env_spec", env_spec.ToJson());
    anet::MetricsLogger::Instance()->Flush();

    // Agent生成
    anet::rl::DefaultAgentFactoryConfig agent_factory_config(config_data);
    auto agent_factory = anet::rl::DefaultAgentFactory(
        agent_factory_config, env_spec, batch_env_spec, config_data, agent_seed);
    auto agent_device = agent_factory.GetDevice();
    agent_ = agent_factory.CreateAgent(notifier_);
    if (agent_ == nullptr) {
        LOG::error() << "Failed to create agent.";
        return false;
    }

    // TrainRunner生成
    EnvRepository::Instance().MarkUnusedConfigInventory(config_data, env_config.class_id);
    AgentRepository::Instance().MarkUnusedConfigInventory(config_data, agent_factory_config.class_id);
    const ActorRequest train_request{.batch_env_spec = batch_env_spec, .env_spec = env_spec,
        .device = agent_device, .seed = master_seed_->GetGroupSeed("actor/train"), .actor_key = config_->actor};
    train_runner_ = anet::rl::RunnerFactory::CreateMainRunner(config_->main_runner_type, env_, agent_, notifier_, train_request);
    RegisterEnvName("train", "main Train");
    return true;
}

std::optional<int> RunManager::ConfigureEval(const std::string& tag, const ConfigData& eval_config_data,
    const ConfigData* schedule_data, const EvalScheduleConfig* schedule, const ObserverFactory& factory)
{
    std::string config_prefix = "run.eval.[" + tag + "].env";

    // Eval設定ログ
    anet::MetricsLogger::Instance()->Log(config_prefix, eval_config_data.ToJson());

    // RunMode取得
    std::string run_mode_str = "eval";
    eval_config_data.Read("run_mode", run_mode_str, run_mode_str);
    anet::rl::RunMode run_mode = anet::rl::RunModeFromString(run_mode_str);
    configured_eval_run_modes_.emplace(tag, run_mode);
    std::string actor_key = tag;
    eval_config_data.Read("actor", actor_key, actor_key);
    configured_actor_keys_.emplace(tag, actor_key);

    int eval_batch_size = 1;
    eval_config_data.Read("eval_batch_size", eval_batch_size, eval_batch_size);
    if (eval_batch_size <= 0) {
        ANET_SYSTEM_ERROR("Invalid " << eval_config_data.GetFullKey("eval_batch_size") << "="
            << eval_batch_size << ". Expected a positive value.");
    }

    int eval_episodes = 1;
    eval_config_data.Read("eval_episodes", eval_episodes, eval_episodes);
    if (eval_episodes <= 0) {
        ANET_SYSTEM_ERROR("Invalid run.eval.[" << tag << "].eval_episodes="
            << eval_episodes << ". Expected a positive value.");
    }


    // 休止する評価も宣言時schemaだけは検証し、Env/manifest/actorは生成しない。
    env_factory_->ValidateConfig(run_mode, config_prefix);
    eval_config_data.RequireAllKeysRead();
    if (!schedule) {
        LOG::info() << "run.eval.[" << tag << "]: definition-only";
        RegisterEnvName(tag, "dormant configured Eval tag '" + tag + "'");
        return std::nullopt;
    }
    LOG::info() << "run.eval.[" << tag << "]: scheduled (" << schedule_data->GetFullKey("interval") << '=' << schedule->interval
        << ", " << schedule_data->GetFullKey("offset") << '=' << schedule->offset
        << ", " << schedule_data->GetFullKey("warmup_count") << '=' << schedule->warmup_count
        << ", " << schedule_data->GetFullKey("use_background") << '=' << (schedule->use_background ? "true" : "false")
        << ", " << schedule_data->GetFullKey("wait_on_exit") << '=' << (schedule->wait_on_exit ? "true" : "false")
        << ", " << eval_config_data.GetFullKey("eval_episodes") << '=' << eval_episodes
        << ", " << eval_config_data.GetFullKey("eval_batch_size") << '=' << eval_batch_size << ")";

    // この active Eval の session-end ENV metrics だけを decorator の購読対象にする。
    std::vector<std::string> subscribed_env_keys;
    std::unordered_set<std::string> subscribed_env_key_set;
    for (const auto& def : factory.GetScalarMetricDefs()) {
        const auto subscription = def.ToSubscription();
        if (def.scope != RunnerScope::EVAL || def.eval_name != tag
            || subscription.event != EventType::SESSION_END
            || subscription.target != EventField::ENV) {
            continue;
        }
        if (eval_episodes > 1 && !anet::ParseScalarAggregationKey(def.source_key).has_value()) {
            ANET_SYSTEM_ERROR("Multi-episode Eval ENV scalar requires an aggregation prefix. "
                "eval_tag='" << tag << "' eval_episodes=" << eval_episodes
                << " source_key='" << def.source_key << "' expected=mean|max|min|std.");
        }
        if (subscribed_env_key_set.insert(def.source_key).second) {
            subscribed_env_keys.push_back(def.source_key);
        }
    }

    // EvalRunner生成&登録
    const auto owner = "configured Eval tag '" + tag + "'";
    EnsureEnvNameAvailable(tag, owner);
    auto eval_runner = BuildEvalRunner(tag, tag, owner, "eval_env/" + tag, eval_batch_size, eval_episodes,
        std::move(subscribed_env_keys));
    notifier_->AttachScoped<anet::rl::EpisodeEvalObserver>(train_runner_, eval_runner,
        schedule->interval, schedule->offset, schedule->warmup_count, schedule->use_background, schedule->wait_on_exit);
    return eval_episodes;
}

RunManager::~RunManager()
{
    this->env_.reset();
    this->agent_.reset();
}

void RunManager::EnsureEnvNameAvailable(const std::string& name, const std::string& owner) const
{
    CheckEnvName(env_name_owners_, name, owner);
}

void RunManager::RegisterEnvName(const std::string& name, const std::string& owner)
{
    EnsureEnvNameAvailable(name, owner);
    env_name_owners_.emplace(name, owner);
}

void RunManager::LogEnvConfig(const BatchEnv& env)
{
    const auto config_data = env.GetConfigData();
    if (!config_data.has_value()) {
        LOG::warn_once(env.GetName()) << "Skipping Env config dump because GetConfigData is unsupported. env_name='"
            << env.GetName() << "'";
        return;
    }

    // 実際のファイル名で所有者を管理し、sanitize 後に同じパスへ上書きされることを防ぐ。
    const auto filename = anet::MetricsLogger::ConfigDumpFileName("env." + env.GetName());
    const auto [it, inserted] = env_config_file_owners_.emplace(filename, env.GetName());
    ANET_CHECK_MSG(inserted || it->second == env.GetName(),
        "Env config filename collision. filename='" << filename
        << "' existing_env_name='" << it->second
        << "' requested_env_name='" << env.GetName() << "'");

    anet::MetricsLogger::Instance()->Log("env." + env.GetName(), *config_data);
}

std::shared_ptr<EvalRunner> RunManager::CreateEvalRunner(
    const std::string& name, const std::string& config_tag)
{
    ANET_ASSERT(status_ == anet::rl::RunnerStatus::RUNNING);
    const auto owner = "CreateEvalRunner '" + name + "'";
    EnsureEnvNameAvailable(name, owner);
    const auto selected_tag = config_tag.empty() ? name : config_tag;
    const auto it = configured_eval_run_modes_.find(selected_tag);
    if (it == configured_eval_run_modes_.end()) {
        ANET_SYSTEM_ERROR("Unknown Eval config tag='" << selected_tag << "'. Expected a declared run.eval.[tag].");
    }
    return BuildEvalRunner(name, selected_tag, owner, "eval_panel/" + selected_tag, 1, std::nullopt, {});
}

std::shared_ptr<EvalRunner> RunManager::BuildEvalRunner(const std::string& name, const std::string& tag,
    const std::string& owner, const std::string& seed_group, int lanes, std::optional<int> eval_episodes,
    std::vector<std::string> subscribed_env_keys)
{
    const auto seed = master_seed_->GetGroupSeed(seed_group.c_str());
    auto eval_env = env_factory_->CreateBatchEnv(name, seed, lanes, configured_eval_run_modes_.at(tag),
        "run.eval.[" + tag + "].env");
    std::shared_ptr<EvalSessionEnv> session;
    if (eval_episodes) {
        const auto batch_spec = eval_env->GetBatchSpec();
        const int64_t group_count = batch_spec.GroupCount();
        if (*eval_episodes < group_count) {
            LOG::warn_once(name) << "Eval session has fewer adopted episodes than episode groups. "
                << "eval_tag='" << name << "' eval_episodes=" << *eval_episodes
                << " group_count=" << group_count << ".";
        }
        session = std::make_shared<EvalSessionEnv>(
            eval_env, *eval_episodes, std::move(subscribed_env_keys));
    }
    std::shared_ptr<BatchEnv> env = session ? session : eval_env;
    LogEnvConfig(*env);
    const ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = config_->GetEvalDevice(), .seed = master_seed_->GetGroupSeed(("actor/" + name).c_str()),
        .actor_key = configured_actor_keys_.at(tag)};
    auto runner = session ? std::make_shared<EvalRunner>(session, agent_, notifier_, request, name)
        : std::make_shared<EvalRunner>(env, agent_, notifier_, request, name);
    eval_runners.emplace(name, runner);
    RegisterEnvName(name, owner);
    return runner;
}


// ======================================================
// RunnerThread
// ======================================================

RunnerThread::RunnerThread(
    const std::string& name,
    std::shared_ptr<anet::rl::Runner> runner,
    anet::rl::Runner::ControlFunction pre_func,
    anet::rl::Runner::ControlFunction post_func,
    ExceptionFunction exception_func, const MakeActionOptions& options)
    : anet::ThreadBase(name)
    , runner_(runner)
    , pre_func_(pre_func)
    , post_func_(post_func)
    , exception_func_(exception_func)
    , options_(options)
{
}

RunnerThread::~RunnerThread()
{
    Stop();
}

bool RunnerThread::ProcessStep()
{
    // 1フレーム実行 (既存のコールバック機構をそのまま利用)
    runner_->DoUpdateFrame(1, pre_func_, post_func_, options_);

    // 完了ステータスになったら false を返してスレッドループを抜ける
    if (runner_->GetStatus() == anet::rl::RunnerStatus::COMPLETED) {
        return false;
    }
    return true;
}

void RunnerThread::OnException()
{
    if (exception_func_ != nullptr) {
        exception_func_();
    }
}
