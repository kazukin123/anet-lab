// anet/trainer.hpp
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <chrono>
#include <limits>
#include <stop_token>
#include "anet/util.hpp"
#include "anet/thread.hpp"
#include "anet/env.hpp"
#include "anet/rl.hpp"

namespace anet::rl {

    class ObserverFactory;


    // ======================================================
    // RunnerBase
    // ======================================================

    class RunnerBase : public Runner {
    public:
        RunnerBase(
            std::shared_ptr<anet::rl::BatchEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier,
            const ActorRequest& request,
            std::string name);

        virtual StepCounts DoStep(const MakeActionOptions& options = {}) = 0;

        StepCounts DoUpdateFrame(
            int max_steps, ControlFunction pre_step_func = nullptr, ControlFunction post_step_func = nullptr, const MakeActionOptions& options = {}) override;

        virtual ~RunnerBase() = default;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index = -1) const override { return std::nullopt; }
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index = -1) const override { return std::nullopt; }
    public:
        bool LastStepHadEpisodeEnd() const { return last_step_had_episode_end_; }
    public:
        RunnerStatus GetStatus() const override { return status_; }
        StepCounts GetCounts() const override { return step_counts_; }
        const std::string& GetName() const override { return name_; }
    public:
        std::shared_ptr<anet::rl::BatchEnv> GetBatchEnv() const override { return env_; }
        std::shared_ptr<anet::rl::Agent> GetAgent() const override { return agent_; }
        std::shared_ptr<Actor> GetActor() const override { return actor_; }
        std::shared_ptr<anet::rl::Notifier> GetNotifier() const override { return notifier_; }
    protected:
        template<class Function>
        auto RunAgentCall(Function call) const;
        void InitializeMetrics();
        void UpdateMetrics(std::shared_ptr<const BatchStepResult> result);
    protected:
        bool AccumulateAndNotifyEpisodeEnd(
            std::shared_ptr<const Runner> self,
            std::shared_ptr<const BatchStepResult> result,
            const StepCounts& event_counts);
        void SetCompletedEpisodes(
            const std::vector<float>& returns, const std::vector<int64_t>& steps);
    protected:
        // 内部状態
        std::string name_;
        std::string actor_key_;
        RunnerStatus status_ = RunnerStatus::NOT_INITIALIZED;
        bool env_initialized_ = false;

        // 強化学習関連
        anet::rl::StepCounts step_counts_;
        std::shared_ptr<anet::rl::BatchEnv> env_;
        std::shared_ptr<anet::rl::Agent> agent_;
        std::shared_ptr<anet::rl::Notifier> notifier_;
        anet::rl::BatchState state_;
        std::shared_ptr<Actor> actor_ = nullptr;

        // メトリクス
        //std::chrono::high_resolution_clock::time_point start_time_;
        //std::chrono::high_resolution_clock::time_point last_time_;
        float last_reward_ = 0.0f;
        anet::EmaFilter<float> reward_ema_;
        std::unique_ptr<EpisodeStatsAccumulator> episode_stats_accumulator_;
        anet::ScalarSampleAccumulator completed_episode_returns_;
        anet::ScalarSampleAccumulator completed_episode_steps_;
        bool last_step_had_episode_end_ = false;
        std::vector<CompletedEpisodeResult> last_completed_episodes_;
    };


    namespace detail {

        // ======================================================
        // SessionProgressLog
        // ======================================================

        /// 評価 session の途中経過を、一定の実時間ごとに 1 行の文言にする。
        class SessionProgressLog {
        public:
            using Clock = std::chrono::steady_clock;
        public:
            SessionProgressLog(std::string name, int total_episodes, const StepCounts& counts,
                Clock::time_point start, Clock::duration interval);
            /// 前の行（無ければ開始）から interval 以上たち、まだ全 episode が終わっていないときだけ行を返す。
            std::optional<std::string> Update(int completed, Clock::time_point now);
        private:
            std::string name_;
            int total_episodes_;
            StepCounts counts_;
            Clock::time_point start_;
            Clock::time_point last_;
            Clock::duration interval_;
        };

    } // namespace detail


    // ======================================================
    // EvalRunner (評価用Runner）
    // ======================================================

    class EvalRunner final : public RunnerBase, public std::enable_shared_from_this<EvalRunner> {
    public:
        static constexpr const char* kKeyForced = "forced";
    public:
        EvalRunner(
            std::shared_ptr<anet::rl::BatchEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier,
            const ActorRequest& request,
            std::string name = "eval");
        EvalRunner(
            std::shared_ptr<anet::rl::EvalSessionEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier,
            const ActorRequest& request,
            std::string name = "eval");
    public:
        void Sync(const StepCounts& source_counts);
        /// Reset 前と mask の無い観測では nullopt。Env を進めず DoStep と同じスレッドで調べる。
        std::optional<bool> IsActionLegal(int64_t lane, int64_t action) const;
        /// DoStep と同じスレッドで初回の Reset だけを済ませる。
        void EnsureEnvReset();
        /// 直近の DoStep で、指定 lane の属するエピソードが完了した場合の集計値。
        std::optional<CompletedEpisodeResult> GetCompletedEpisode(int64_t lane) const;
        void Shutdown() override { }
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
    public:
        //RunnerStatus Initialize(const ConfigData& config_data);
        StepCounts DoStep(const StepCounts& event_counts);
        StepCounts DoStep(const StepCounts& event_counts, const MakeActionOptions& options);
        StepCounts DoStep(const MakeActionOptions& options = {}) override;
        void RunSession(const StepCounts& event_counts, std::stop_token stop = {});
    private:
        struct Transition;
        Transition Advance(const MakeActionOptions& options);
        void NotifyTransition(const Transition& step);
    private:
        const ActionSpec action_spec_;
        std::vector<bool> last_forced_;
        std::shared_ptr<EvalSessionEnv> session_env_;
        StepCounts source_counts_;
    };


    // ======================================================
    // TrainRunner (Train系Runnerの基底クラス)
    // ======================================================

    class TrainRunner : public RunnerBase, public std::enable_shared_from_this<TrainRunner> {
    public:
        TrainRunner(
            std::shared_ptr<anet::rl::BatchEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request);

        virtual StepCounts DoStep(const MakeActionOptions& options = {}) override = 0;
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
    public:
        std::string GetEnvClassId() const { return env_class_id_; }
        void Shutdown() override;
        virtual ~TrainRunner() = default;
    protected:
        void CalcPerformanceMetrics();
    protected:
        /// perf メトリクスの時間重み EMA 時定数（秒）
        static constexpr float kPerfEmaTauSec = 10.0f;
        /// perf メトリクスの繰り越し閾値（未満なら last_time_ を進めず次回へまとめる）
        static constexpr int64_t kPerfMinUsec = 1000;
    protected:
        // Learner
        std::shared_ptr<Learner> learner_ = nullptr;

        // Trainer情報
        std::string env_class_id_;

        // メトリクス
        std::chrono::high_resolution_clock::time_point start_time_;
        std::chrono::high_resolution_clock::time_point last_time_;
        anet::rl::step_t last_train_step_ = 0;
        anet::rl::step_t last_exp_step_ = 0;
        anet::EmaFilter<float> train_step_per_sec_ema_
            = anet::EmaFilter<float>::TimeWeighted(kPerfEmaTauSec);
        anet::EmaFilter<float> exp_step_per_sec_ema_
            = anet::EmaFilter<float>::TimeWeighted(kPerfEmaTauSec);
    };


    // ======================================================
    // SerialTrainRunner (直列実行)
    // ======================================================

    class SerialTrainRunner final : public TrainRunner {
    public:
        SerialTrainRunner(
            std::shared_ptr<anet::rl::BatchEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request);

        StepCounts DoStep(const MakeActionOptions& options = {}) override;
    };


    // ======================================================
    // PipelineTrainRunner (並列実行)
    // ======================================================

    class PipelineTrainRunner final : public TrainRunner {
    public:
        PipelineTrainRunner(
            std::shared_ptr<anet::rl::BatchEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request);

        StepCounts DoStep(const MakeActionOptions& options = {}) override;
        void Shutdown() override;
    private:
        std::unique_ptr<anet::PinnedThreadPool> learn_pool_;
        std::future<anet::rl::BatchUpdateResultList> learn_future_;

        // 1ステップ遅れで学習を投げるための状態保持
        bool has_prev_data_ = false;
        anet::rl::BatchExperience prev_exp_;
        std::shared_ptr<const BatchStepResult> prev_result_;
        std::shared_ptr<const anet::rl::BatchActionInfo> prev_action_info_;
        anet::rl::StepCounts prev_counts_;
    };


    // ======================================================
    // RunnerFactory
    // ======================================================

    class RunnerFactory {
    public:
        static std::shared_ptr<TrainRunner> CreateMainRunner(
            const std::string& type,
            std::shared_ptr<anet::rl::BatchEnv> env,
            std::shared_ptr<anet::rl::Agent> agent,
            std::shared_ptr<anet::rl::Notifier> notifier, const ActorRequest& request);
    };


    // ======================================================
    // RunManager
    // ======================================================

    class RunManager {
    public:
        /// アプリが後で作る評価 Runner の Env name も、初期構築前の重複検証に含める。
        RunManager(const ConfigData& config_data, std::vector<std::string> reserved_env_names = {});
        ~RunManager();
    public:
        std::shared_ptr<EvalRunner> CreateEvalRunner(
            const std::string& name,
            const std::string& config_tag = "");
        // アクセサ
        //std::shared_ptr<anet::rl::BatchEnv> GetBatchEnv() const { return env_; }  // EnvはRunnerインスタンス別なので隠蔽
        std::string GetEnvClassId() const { return env_class_id_; }
    public:
        std::shared_ptr<anet::rl::Agent> GetAgent() const { return agent_; }
        std::shared_ptr<anet::rl::Notifier> GetNotifier() const { return notifier_; }
        std::shared_ptr<TrainRunner> GetTrainRunner() { return train_runner_; }
        std::shared_ptr<EvalRunner> GetEvalRunner(const std::string& name) { return eval_runners.at(name); }
    public:
        anet::rl::RunnerStatus GetStatus() { return status_; }
    private:
        struct EvalScheduleConfig;
    private:
        bool TryCreateTrainRunner(const ConfigData& config_data);
        std::optional<int> ConfigureEval(const std::string& tag, const ConfigData& data,
            const ConfigData* schedule_data, const EvalScheduleConfig* schedule, const ObserverFactory& factory);
        std::shared_ptr<EvalRunner> BuildEvalRunner(const std::string& name, const std::string& tag,
            const std::string& owner, const std::string& seed_group, int lanes, std::optional<int> eval_episodes,
            std::vector<std::string> subscribed_env_keys);
        void EnsureEnvNameAvailable(const std::string& name, const std::string& requested_owner) const;
        void RegisterEnvName(const std::string& name, const std::string& owner);
        void LogEnvConfig(const BatchEnv& env);
    private:
        // パラメータ
        struct Config;
    private:
        std::unique_ptr<Config> config_;
        std::string env_class_id_;

        // インスタンス(管理系)
        anet::rl::RunnerStatus status_ = RunnerStatus::NOT_INITIALIZED;
        std::unique_ptr<anet::rl::BatchEnvBuilder> env_factory_;
        std::unique_ptr<anet::MasterSeedManager> master_seed_;
        std::shared_ptr<TrainRunner> train_runner_;
        std::unordered_map<std::string, std::shared_ptr<EvalRunner>> eval_runners;
        std::unordered_map<std::string, std::string> env_name_owners_;
        std::unordered_map<std::string, RunMode> configured_eval_run_modes_;
        std::unordered_map<std::string, std::string> configured_actor_keys_;
        std::unordered_map<std::string, std::string> env_config_file_owners_;

        // インスタンス(共有)
        std::shared_ptr<anet::rl::BatchEnv> env_;
        std::shared_ptr<anet::rl::Agent> agent_;
        std::shared_ptr<anet::rl::Notifier> notifier_;
    };


    // ======================================================
    // RunnerThread
    // ======================================================

    class RunnerThread : public anet::ThreadBase {
    public:
        using ExceptionFunction = std::function<void()>;
    public:
        static void noop(void) {}
    public:
        explicit RunnerThread(
            const std::string& name,std::shared_ptr<anet::rl::Runner> runner,
            anet::rl::Runner::ControlFunction pre_func = nullptr, anet::rl::Runner::ControlFunction post_func = nullptr, ExceptionFunction exception_func = nullptr, const MakeActionOptions& options = {});

        ~RunnerThread() override;
    protected:
        bool ProcessStep() override;
        void OnException() override;
    private:
        std::shared_ptr<anet::rl::Runner> runner_;
        anet::rl::Runner::ControlFunction pre_func_;
        anet::rl::Runner::ControlFunction post_func_;
        ExceptionFunction exception_func_;
        const MakeActionOptions options_;
    };

} // namespace anet::rl
