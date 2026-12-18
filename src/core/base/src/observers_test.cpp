#include "anet/test/catch.hpp"

#include "anet/env.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/observers.hpp"
#include "anet/test/util.hpp"
#include "anet/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <tuple>
#include <vector>
#include <wx/cmdline.h>

namespace {

namespace rl = anet::rl;


// ======================================================
// Observer のテスト環境
// ======================================================

constexpr const char* kVectorKey = rl::ObsKeys::kVector;

bool ContainsText(const std::string& text, const std::string& pattern)
{
    return text.find(pattern) != std::string::npos;
}

torch::Tensor BoolTensor(const std::vector<bool>& values)
{
    auto tensor = torch::empty({ static_cast<int64_t>(values.size()) }, torch::TensorOptions().dtype(torch::kBool));
    for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
        tensor[i].fill_(values[static_cast<size_t>(i)]);
    }
    return tensor;
}

torch::Tensor FloatTensor(const std::vector<float>& values)
{
    return torch::tensor(values, torch::TensorOptions().dtype(torch::kFloat32));
}

torch::Tensor FloatTensor(const std::vector<float>& values, const std::vector<int64_t>& shape)
{
    return torch::tensor(values, torch::TensorOptions().dtype(torch::kFloat32)).reshape(shape);
}

anet::TensorDict MakeObs(int64_t num_envs)
{
    return anet::TensorDict{ { kVectorKey, torch::zeros({ num_envs, 1 }, torch::kFloat32) } };
}

rl::BatchState MakeState(
    const std::vector<bool>& done,
    const std::vector<bool>& truncated,
    std::optional<std::vector<bool>> episode_start = std::nullopt)
{
    const int64_t num_envs = static_cast<int64_t>(done.size());
    return rl::BatchState{
        MakeObs(num_envs),
        BoolTensor(done),
        BoolTensor(truncated),
        BoolTensor(episode_start.value_or(
            std::vector<bool>(static_cast<size_t>(num_envs), false)))
    };
}

rl::EnvSpec MakeEnvSpec()
{
    anet::TensorSpec vector_spec;
    vector_spec.type = anet::SpaceType::Vector;
    vector_spec.shape = { 1 };
    vector_spec.dtype = torch::kFloat32;

    rl::EnvSpec spec;
    spec.state_spec.obs_spec[kVectorKey] = vector_spec;
    spec.action_spec.is_discrete = true;
    spec.action_spec.value_labels = { "noop" };
    spec.reward_range = { -100.0f, 100.0f };
    return spec;
}

class TestStepResult final : public rl::BatchStepResult {
public:
    TestStepResult(
        const std::vector<float>& rewards,
        const std::vector<bool>& done,
        const std::vector<bool>& truncated)
        : rl::BatchStepResult(
            FloatTensor(rewards),
            MakeState(done, truncated),
            MakeState(
                std::vector<bool>(done.size(), false),
                std::vector<bool>(done.size(), false),
                [&]() {
                    std::vector<bool> starts(done.size());
                    for (size_t i = 0; i < done.size(); ++i) starts[i] = done[i] || truncated[i];
                    return starts;
                }()),
            static_cast<uint32_t>(rewards.size()),
            CountEpisodeEnds(done, truncated))
        , num_envs_(static_cast<int>(rewards.size()))
    {
    }
    std::vector<rl::AuxData> GetAuxDataList(int env_index = -1) const override
    {
        if (env_index >= 0) return { rl::AuxData{} };
        return std::vector<rl::AuxData>(static_cast<size_t>(num_envs_));
    }
private:
    static uint32_t CountEpisodeEnds(const std::vector<bool>& done, const std::vector<bool>& truncated)
    {
        uint32_t count = 0;
        for (size_t i = 0; i < done.size(); ++i) {
            if (done[i] || truncated[i]) count++;
        }
        return count;
    }
private:
    int num_envs_ = 0;
};

class TestResetResult final : public rl::BatchResetResult {
public:
    explicit TestResetResult(int64_t num_envs)
        : rl::BatchResetResult(MakeState(
            std::vector<bool>(static_cast<size_t>(num_envs), false),
            std::vector<bool>(static_cast<size_t>(num_envs), false),
            std::vector<bool>(static_cast<size_t>(num_envs), true)))
        , num_envs_(static_cast<int>(num_envs))
    {
    }
    std::vector<rl::AuxData> GetAuxDataList(int env_index = -1) const override
    {
        if (env_index >= 0) return { rl::AuxData{} };
        return std::vector<rl::AuxData>(static_cast<size_t>(num_envs_));
    }
private:
    int num_envs_ = 0;
};

class TestBatchEnv : public rl::BatchEnvBase {
public:
    TestBatchEnv(const std::string& name, int num_envs, float env_score = 0.0f)
        : rl::BatchEnvBase(name, num_envs)
        , batch_spec_{ num_envs, 1 }
        , env_score_(env_score)
    {
    }

    rl::EnvSpec GetSpec() const override { return MakeEnvSpec(); }
    rl::BatchEnvSpec GetBatchSpec() const override { return batch_spec_; }
    torch::Device GetDevice() const override { return torch::Device(torch::kCPU); }

    std::shared_ptr<const rl::BatchResetResult> Reset() override
    {
        return std::make_shared<TestResetResult>(batch_spec_.num_envs);
    }

    std::shared_ptr<const rl::BatchStepResult> Step(std::shared_ptr<rl::BatchActionInfo> action_info) override
    {
        last_action_ = action_info->GetAction().clone();
        return std::make_shared<TestStepResult>(
            std::vector<float>(static_cast<size_t>(batch_spec_.num_envs), 0.0f),
            std::vector<bool>(static_cast<size_t>(batch_spec_.num_envs), false),
            std::vector<bool>(static_cast<size_t>(batch_spec_.num_envs), false));
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t = -1) const override
    {
        scalar_query_count_++;
        if (key == "mean.env_score") return env_score_;
        return std::nullopt;
    }
public:
    int GetScalarQueryCount() const { return scalar_query_count_; }
public:
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override { return std::nullopt; }
private:
    rl::BatchEnvSpec batch_spec_;
    float env_score_ = 0.0f;
    torch::Tensor last_action_;
    mutable int scalar_query_count_ = 0;
};

class TestActionInfo final : public rl::BatchActionInfo {
public:
    TestActionInfo(torch::Tensor action, const anet::TensorDict& info, const rl::AuxData& aux, float score)
        : rl::BatchActionInfo(std::move(action), info, aux)
        , score_(score)
    {
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override
    {
        if (key == "action_info_score") return score_;
        return BatchActionInfo::GetScalar(key, index);
    }
private:
    float score_ = 0.0f;
};

class TestActor final : public rl::Actor {
public:
    TestActor(
        int64_t num_envs,
        bool use_action_info_scalar = false,
        float action_info_score = 0.0f,
        std::string failure_message = {})
        : num_envs_(num_envs)
        , use_action_info_scalar_(use_action_info_scalar)
        , action_info_score_(action_info_score)
        , failure_message_(std::move(failure_message))
    {
    }

    std::shared_ptr<rl::BatchActionInfo> MakeAction(const rl::StepCounts&, const rl::BatchState&, const anet::rl::MakeActionOptions& options = {}) const override
    {
        if (!failure_message_.empty()) {
            throw std::runtime_error(failure_message_);
        }

        auto action = torch::zeros({ num_envs_ }, torch::kInt64);
        if (use_action_info_scalar_) {
            return std::make_shared<TestActionInfo>(action, anet::TensorDict{}, rl::AuxData{}, action_info_score_);
        }
        return std::make_shared<rl::BatchActionInfo>(action);
    }

    void Sync() override {}
private:
    int64_t num_envs_ = 1;
    bool use_action_info_scalar_ = false;
    float action_info_score_ = 0.0f;
    std::string failure_message_;
};

class TestLearner final : public rl::Learner {
public:
    rl::BatchUpdateResultList UpdateFromBatch(const rl::StepCounts&, const rl::BatchExperience&) override
    {
        return {};
    }
};

class TestBatchUpdateResult final : public rl::BatchUpdateResult {
public:
    explicit TestBatchUpdateResult(std::unordered_map<std::string, float> scalars = {})
        : scalars_(std::move(scalars))
    {
    }

    std::optional<float> GetScalar(const std::string& key, int64_t = -1) const override
    {
        scalar_query_count_++;
        const auto it = scalars_.find(key);
        return it == scalars_.end() ? std::nullopt : std::optional<float>(it->second);
    }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t = -1) const override { return std::nullopt; }
public:
    int GetScalarQueryCount() const { return scalar_query_count_; }
private:
    std::unordered_map<std::string, float> scalars_;
    mutable int scalar_query_count_ = 0;
};

class TestAgent final : public rl::Agent {
public:
    TestAgent(
        float agent_score = 0.0f,
        bool use_action_info_scalar = false,
        float action_info_score = 0.0f,
        std::string actor_failure_message = {})
        : agent_score_(agent_score)
        , use_action_info_scalar_(use_action_info_scalar)
        , action_info_score_(action_info_score)
        , actor_failure_message_(std::move(actor_failure_message))
    {
    }

    std::shared_ptr<rl::Actor> CreateActor(const rl::ActorRequest& request) const override
    {
        const auto& batch_env_spec = request.batch_env_spec;
        return std::make_shared<TestActor>(
            batch_env_spec.num_envs,
            use_action_info_scalar_,
            action_info_score_,
            actor_failure_message_);
    }

    std::shared_ptr<rl::Learner> CreateLearner() override
    {
        return std::make_shared<TestLearner>();
    }

    torch::Device GetDevice() const override { return torch::Device(torch::kCPU); }

    void SetAgentScore(float value) { agent_score_ = value; }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t = -1) const override
    {
        scalar_query_count_++;
        if (key == "agent_score") return agent_score_;
        return std::nullopt;
    }
public:
    int GetScalarQueryCount() const { return scalar_query_count_; }
public:
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override { return std::nullopt; }
private:
    float agent_score_ = 0.0f;
    bool use_action_info_scalar_ = false;
    float action_info_score_ = 0.0f;
    std::string actor_failure_message_;
    mutable int scalar_query_count_ = 0;
};

class TestRunner final : public rl::RunnerBase, public std::enable_shared_from_this<TestRunner> {
public:
    TestRunner(
        std::shared_ptr<rl::BatchEnv> env,
        std::shared_ptr<rl::Agent> agent,
        std::shared_ptr<rl::Notifier> notifier,
        std::string name = "test")
        : rl::RunnerBase(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"}, std::move(name))
    {
    }

    rl::StepCounts DoStep(const anet::rl::MakeActionOptions& options = {}) override { return step_counts_; }
    void Shutdown() override {}
    void SetScalar(std::string key, float value)
    {
        scalar_key_ = std::move(key);
        scalar_value_ = value;
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override
    {
        scalar_query_count_++;
        if (key == scalar_key_) return scalar_value_;
        return RunnerBase::GetScalar(key, index);
    }
public:
    int GetScalarQueryCount() const { return scalar_query_count_; }
    bool FireEpisodeEnd(
        std::shared_ptr<const rl::BatchStepResult> result,
        const rl::StepCounts& event_counts)
    {
        return AccumulateAndNotifyEpisodeEnd(shared_from_this(), result, event_counts);
    }
private:
    std::string scalar_key_;
    float scalar_value_ = 0.0f;
    mutable int scalar_query_count_ = 0;
};


// ======================================================
// エピソード通知の検査
// ======================================================

class CountingEpisodeEndObserver final : public rl::EpisodeEndObserver {
public:
    void OnEpisodeEnd(const rl::EpisodeEndEvent& event) override
    {
        events.push_back(event);
    }
    std::string ToString() const override
    {
        return "CountingEpisodeEndObserver";
    }
public:
    std::vector<rl::EpisodeEndEvent> events;
};

class CapturingBackend final : public anet::IBackend {
public:
    void Open(const std::filesystem::path&, const std::string&) override {}
    void WriteJsonl(const anet::json& obj) override { records.push_back(obj); }
    void Flush() override {}
public:
    std::vector<anet::json> records;
};

class NoopMetricsBackend final : public anet::IBackend {
public:
    void Open(const std::filesystem::path&, const std::string&) override {}
    void WriteJsonl(const anet::json&) override {}
    void Flush() override {}
};

class FixedSweepInputGenerator final : public rl::ISweepInputGenerator {
public:
    void ApplyGridSize(int width, int height) override
    {
        grid_w_ = width;
        grid_h_ = height;
    }

    std::pair<int, int> GetGridSize() const override
    {
        return { grid_w_, grid_h_ };
    }

    anet::TensorDict BuildInputTensor() override
    {
        anet::TensorDict input;
        input.Set(kVectorKey, torch::zeros({ grid_w_ * grid_h_, 2 }, torch::kFloat32));
        return input;
    }

private:
    int grid_w_ = 2;
    int grid_h_ = 2;
};

class RecordingSweepOutputExtractor final : public rl::ISweepOutputExtractor {
public:
    void ApplyGridSize(int width, int height) override
    {
        grid_w_ = width;
        grid_h_ = height;
    }
    std::pair<int, int> GetGridSize() const override
    {
        return { grid_w_, grid_h_ };
    }
    rl::ExtractResult Extract(
        const torch::Tensor& output,
        const std::unordered_set<std::string>&) override
    {
        last_output = output.detach().cpu().clone();

        rl::ExtractResult result;
        result.grid = output.reshape({ -1 }).to(torch::kFloat32);
        return result;
    }
public:
    torch::Tensor last_output;
private:
    int grid_w_ = 2;
    int grid_h_ = 2;
};

bool HasScalarRecord(const CapturingBackend& backend, const std::string& tag, int64_t step, double value)
{
    for (const auto& record : backend.records) {
        if (!record.contains("type") || record["type"] != "scalar") continue;
        if (record["tag"] != tag) continue;
        if (record["step"] != step) continue;
        if (std::abs(record["value"].get<double>() - value) > 1e-5) continue;
        return true;
    }
    return false;
}

bool HasScalarTag(const CapturingBackend& backend, const std::string& tag)
{
    for (const auto& record : backend.records) {
        if (!record.contains("type") || record["type"] != "scalar") continue;
        if (record["tag"] != tag) continue;
        return true;
    }
    return false;
}

bool HasScalarRecordAtStep(const CapturingBackend& backend, const std::string& tag, int64_t step)
{
    for (const auto& record : backend.records) {
        if (!record.contains("type") || record["type"] != "scalar") continue;
        if (record["tag"] == tag && record["step"] == step) return true;
    }
    return false;
}

void RequireFlatApprox(const torch::Tensor& tensor, const std::vector<float>& expected)
{
    auto flat = tensor.detach().cpu().reshape({ -1 }).contiguous();
    REQUIRE(flat.numel() == static_cast<int64_t>(expected.size()));
    auto acc = flat.accessor<float, 1>();
    for (int64_t i = 0; i < static_cast<int64_t>(expected.size()); ++i) {
        REQUIRE(acc[i] == Catch::Approx(expected[static_cast<size_t>(i)]).margin(1.0e-5f));
    }
}

anet::ConfigData MakeScalarConfig(const std::string& value)
{
    anet::ConfigData config;
    config.Set("metrics.scalar.[test]", value);
    return config;
}

} // namespace

TEST_CASE("Scalar metric tags retain an indexed source name inside the tag", "[observers][rfd0098][skip_metric_tag]")
{
    // tag内の添字の閉じ括弧を、設定keyの終端と取り違えない。
    anet::ConfigData config;
    config.Set("metrics.scalar.[50_agent_skip/03_skip_length_rate.[01]]", "skip_length_rate.[1] @train $action_info");
    rl::ObserverFactory factory(config);
    const auto definitions = factory.GetScalarMetricDefs();
    REQUIRE(definitions.size() == 1);
    CHECK(definitions.front().tag == "50_agent_skip/03_skip_length_rate.[01]");
    CHECK(definitions.front().source_key == "skip_length_rate.[1]");
}

TEST_CASE("RunnerScopedEpisodeEndObserver only forwards target runner events", "[episode_end][observers]")
{
    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>();
    auto env = std::make_shared<TestBatchEnv>("observer-basic", 1);
    auto target_runner = std::make_shared<TestRunner>(env, agent, notifier, "target");
    auto other_runner = std::make_shared<TestRunner>(env, agent, notifier, "other");
    auto real_observer = std::make_shared<CountingEpisodeEndObserver>();
    rl::RunnerScopedEpisodeEndObserver scoped(real_observer, target_runner);

    CHECK(target_runner->GetName() == "target");
    CHECK(other_runner->GetName() == "other");

    rl::StepCounts counts;
    rl::EpisodeEndEvent target_event{ target_runner, counts, agent, env, 0 };
    rl::EpisodeEndEvent other_event{ other_runner, counts, agent, env, 0 };

    scoped.OnEpisodeEnd(other_event);
    CHECK(real_observer->events.empty());

    scoped.OnEpisodeEnd(target_event);
    REQUIRE(real_observer->events.size() == 1);
}

TEST_CASE("MetricsLogEpisodeEndObserver logs runner and env scalars", "[episode_end][metrics][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "episode_end_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>();
    auto env = std::make_shared<TestBatchEnv>("observer-scalar", 1, 42.0f);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);

    notifier->Attach(std::make_shared<rl::MetricsLogEpisodeEndObserver>(
        "runner_reward", "mean.episode_return", rl::StepAxis::TRAIN,
        rl::EventField::RUNNER, 1, false, 0.01f, std::nullopt));
    notifier->Attach(std::make_shared<rl::MetricsLogEpisodeEndObserver>(
        "env_score", "mean.env_score", rl::StepAxis::TRAIN,
        rl::EventField::ENV, 1, false, 0.01f, std::nullopt));

    rl::StepCounts event_counts;
    event_counts.train_step = 77;
    auto result = std::make_shared<TestStepResult>(
        std::vector<float>{ 9.0f },
        std::vector<bool>{ true },
        std::vector<bool>{ false });

    runner->FireEpisodeEnd(result, event_counts);

    CHECK(HasScalarRecord(*backend_raw, "runner_reward", 77, 9.0));
    CHECK(HasScalarRecord(*backend_raw, "env_score", 77, 42.0));
    anet::MetricsLogger::Reset();
}

TEST_CASE("MetricsLogTrainObserver skips undefined action-info scalar", "[metrics][action_info][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "action_info_metrics_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>();
    auto env = std::make_shared<TestBatchEnv>("observer-event", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    auto observer = std::make_shared<rl::MetricsLogTrainObserver>(
        "noop_uqe_win_rate",
        "action_uqe_win_rate.[0]",
        rl::StepAxis::TRAIN,
        rl::EventField::ACTION_INFO,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.train_step = 7;
    auto action_info = std::make_shared<rl::BatchActionInfo>(
        torch::zeros({ 1 }, torch::TensorOptions().dtype(torch::kInt64)));
    auto state = MakeState({ false }, { false });
    auto result = std::make_shared<TestStepResult>(
        std::vector<float>{ 0.0f },
        std::vector<bool>{ false },
        std::vector<bool>{ false });
    rl::BatchExperience exp(state, action_info, FloatTensor({ 0.0f }), state);
    rl::TrainEvent event{ exp, runner, counts, agent, rl::BatchUpdateResultList(), env, result, action_info };

    observer->OnTrain(event);

    CHECK_FALSE(HasScalarTag(*backend_raw, "noop_uqe_win_rate"));
    anet::MetricsLogger::Reset();
}

TEST_CASE("ObserverFactory parses episode-end scopes and rejects unsupported combinations", "[episode_end][observer_factory][observers]")
{
    anet::ConfigData valid_config;
    valid_config.Set("metrics.scalar.[train_eps]", "mean.episode_return $runner @episode_end $train");
    valid_config.Set("metrics.scalar.[eval_eps]", "mean.episode_return $runner @session_end $eval.[eval1]");
    valid_config.Set("metrics.scalar.[eval_action]", "action_uqe_win_rate.[0] $action_info @train $eval.[eval1]");
    valid_config.Set("metrics.scalar.[eval_action_margin]", "action_uqe_margin.[0] $action_info @train $eval.[eval1]");

    rl::ObserverFactory factory(valid_config);
    auto episode_end_obs = factory.GetEpisodeEndObservers();
    REQUIRE(episode_end_obs.size() == 1);
    CHECK(episode_end_obs[0].scope == rl::RunnerScope::TRAIN);
    const auto session_end_obs = factory.GetSessionEndObservers();
    REQUIRE(session_end_obs.size() == 1);
    CHECK(session_end_obs[0].scope == rl::RunnerScope::EVAL);
    CHECK(session_end_obs[0].eval_name == "eval1");
    auto train_obs = factory.GetUpdateObservers();
    REQUIRE(train_obs.size() == 2);
    CHECK(train_obs[0].scope == rl::RunnerScope::EVAL);
    CHECK(train_obs[0].eval_name == "eval1");
    CHECK(train_obs[1].scope == rl::RunnerScope::EVAL);
    CHECK(train_obs[1].eval_name == "eval1");

    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("mean.episode_return $runner @train $eval.[eval1]")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("mean.episode_return $runner @learn $eval.[eval1]")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("action_uqe_win_rate.[0] $action_info @learn $train")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("action_uqe_win_rate.[0] $action_info @episode_end $train")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("action_uqe_margin.[0] $action_info @learn $train")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("action_uqe_margin.[0] $action_info @episode_end $train")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("mean.episode_return $exp @episode_end $train")));
    CHECK_THROWS(rl::ObserverFactory(MakeScalarConfig("mean.episode_return $update_result @episode_end $train")));
}

TEST_CASE("ObserverFactory records the resolved step coordinate space per scalar metric", "[observer_factory][metrics_defs][observers]")
{
    anet::ConfigData config;
    config.Set("metrics.scalar.[eval_episode]",
        "$eval.[eval1] @session_end $env $exp_step mean.ep_double_suika_created");
    config.Set("metrics.scalar.[eval_action]",
        "$eval.[eval1] @train $exp_step action_uqe_win_rate.[0] $action_info $ema ema_alpha:0.01 interval:100");
    config.Set("metrics.scalar.[train_plain]", "mean.ep_step $env @train");
    config.Set("metrics.scalar.[learn_td]", "td_mean @learn");
    config.Set("metrics.scalar.[learn_td_update]", "td_mean @learn $update_result");

    rl::ObserverFactory factory(config);
    const auto& defs = factory.GetScalarMetricDefs();
    const auto json_defs = rl::ScalarMetricDefsToJson(defs);
    constexpr char kRunnerField[] = "runner";
    constexpr char kTrainName[] = "train";
    constexpr char kEvalName[] = "eval1";
    REQUIRE(defs.size() == 5);

    std::unordered_map<std::string, rl::ObserverFactory::ScalarMetricDef> by_tag;
    for (const auto& def : defs) by_tag.emplace(def.tag, def);

    // 同じ $eval.[eval1] かつ $exp_step でも、counts を載せる Runner は @event で変わる。
    // @session_end は呼び出し元 (train runner) の counts、@train は eval runner 自身の counts。
    const auto& eval_episode = by_tag.at("eval_episode");
    CHECK(eval_episode.step_axis == anet::rl::StepAxis::EXP);
    CHECK(json_defs.at(eval_episode.tag).at(kRunnerField) == kTrainName);
    CHECK(eval_episode.event == anet::rl::EventType::SESSION_END);
    CHECK(eval_episode.target == anet::rl::EventField::ENV);
    CHECK(eval_episode.source_key == "mean.ep_double_suika_created");

    const auto& eval_action = by_tag.at("eval_action");
    CHECK(eval_action.step_axis == anet::rl::StepAxis::EXP);
    CHECK(json_defs.at(eval_action.tag).at(kRunnerField) == kEvalName);
    CHECK(eval_action.event == anet::rl::EventType::TRAIN);
    CHECK(eval_action.target == anet::rl::EventField::ACTION_INFO);
    CHECK(eval_action.source_key == "action_uqe_win_rate.[0]");
    CHECK(eval_action.has_ema);
    CHECK(eval_action.ema_alpha == Catch::Approx(0.01));
    CHECK(eval_action.interval == 100);
    CHECK(eval_action.ToSubscription().source_key == "action_uqe_win_rate.[0]");
    CHECK(eval_action.ToSubscription().event == rl::EventType::TRAIN);
    REQUIRE(eval_action.ToSubscription().target.has_value());
    CHECK(*eval_action.ToSubscription().target == rl::EventField::ACTION_INFO);
    CHECK(eval_action.ToSubscription().interval == 100);
    CHECK(eval_action.ToSubscription().scope == rl::RunnerScope::EVAL);
    CHECK(eval_action.ToSubscription().eval_name == kEvalName);

    // step 軸を省略した場合の既定は event で決まる。
    const auto& train_plain = by_tag.at("train_plain");
    CHECK(train_plain.step_axis == anet::rl::StepAxis::TRAIN);
    CHECK(json_defs.at(train_plain.tag).at(kRunnerField) == kTrainName);
    CHECK(train_plain.interval == 1);
    CHECK_FALSE(train_plain.has_ema);

    const auto& learn_td = by_tag.at("learn_td");
    CHECK(learn_td.step_axis == anet::rl::StepAxis::EXP);
    CHECK(json_defs.at(learn_td.tag).at(kRunnerField) == kTrainName);
    CHECK(learn_td.event == anet::rl::EventType::LEARN);
    CHECK_FALSE(learn_td.target.has_value());

    const auto& learn_td_update = by_tag.at("learn_td_update");
    CHECK(learn_td_update.target == anet::rl::EventField::UPDATE_RESULT);
    REQUIRE(learn_td_update.ToSubscription().target.has_value());
    CHECK(*learn_td_update.ToSubscription().target == rl::EventField::UPDATE_RESULT);
}

TEST_CASE("ObserverFactory preserves weight norm UpdateResult subscriptions", "[observer_factory][metrics_defs][plasticity][weight_norm]")
{
    anet::ConfigData config;
    config.Set("metrics.scalar.[34_agent_plasticity/61_weight_norm_feature]",
        "plasticity_weight_norm_feature @learn $learn_step $update_result interval:100");
    config.Set("metrics.scalar.[34_agent_plasticity/62_weight_norm_readout]",
        "plasticity_weight_norm_readout @learn $learn_step $update_result interval:100");

    rl::ObserverFactory factory(config);
    const auto defs = factory.GetScalarMetricDefs();

    REQUIRE(defs.size() == 2);
    for (const auto& def : defs) {
        CHECK(def.step_axis == anet::rl::StepAxis::LEARN);
        CHECK(def.target == anet::rl::EventField::UPDATE_RESULT);
        CHECK(def.interval == 100);
        CHECK(def.ToSubscription().event == rl::EventType::LEARN);
        REQUIRE(def.ToSubscription().target.has_value());
        CHECK(*def.ToSubscription().target == rl::EventField::UPDATE_RESULT);
        CHECK(def.ToSubscription().interval == 100);
        CHECK(def.ToSubscription().source_key == def.source_key);
    }
}

TEST_CASE("ObserverFactory attaches replay fit only through its independent profile", "[observer_factory][replay_fit][profile][shipped_config]")
{
    const auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path().parent_path();
    const auto config_dir = root / "apps" / "runner" / "config";
    anet::ConfigManagerOptions options;
    options.config_search_dirs = std::vector<std::filesystem::path>{ config_dir };
    options.injected_config.Set("metrics.scalar.$", "metrics.scalar.@replay_fit");
    const anet::ConfigManager manager((config_dir / "_main.txt").string(), nullptr, options);
    const auto defs = rl::ObserverFactory(manager.GetConfigData()).GetScalarMetricDefs();
    int count = 0;
    for (const auto& def : defs) {
        if (!def.tag.starts_with("46_agent_replay_fit/")) continue;
        ++count;
        CHECK(def.source_key.starts_with("replay_fit_"));
        CHECK(def.step_axis == anet::rl::StepAxis::LEARN);
        CHECK(rl::ScalarMetricDefsToJson({def}).at(def.tag).at("runner") == "train");
        CHECK(def.event == anet::rl::EventType::LEARN);
        CHECK(def.target == anet::rl::EventField::UPDATE_RESULT);
        CHECK(def.interval == 503);
        CHECK_FALSE(def.has_ema);
    }
    CHECK(count == 13);
    // 同じ材料profileが読まれていても、選択されなければ購読は生まれない。
    options.injected_config.Set("metrics.scalar.$", "metrics.scalar.@baseline");
    const anet::ConfigManager baseline((config_dir / "_main.txt").string(), nullptr, options);
    const rl::ObserverFactory baseline_factory(baseline.GetConfigData());
    for (const auto& def : baseline_factory.GetScalarMetricDefs()) {
        CHECK_FALSE(def.source_key.starts_with("replay_fit_"));
    }
}

TEST_CASE("ObserverFactory preserves policy churn baseline subscriptions", "[observer_factory][metrics_defs][policy_churn]")
{
    const std::array<std::pair<const char*, const char*>, 7> metrics = { {
        { "35_agent_churn/01_action_churn_ratio", "policy_churn_action_ratio" },
        { "35_agent_churn/02_q_delta_abs_mean", "policy_churn_q_delta_abs_mean" },
        { "35_agent_churn/03_q_delta_signed_max", "policy_churn_q_delta_signed_max" },
        { "35_agent_churn/04_q_delta_signed_min", "policy_churn_q_delta_signed_min" },
        { "35_agent_churn/11_target_policy_disagreement", "policy_churn_target_policy_disagreement" },
        { "35_agent_churn/12_target_q_delta_abs_mean", "policy_churn_target_q_delta_abs_mean" },
        { "35_agent_churn/13_target_sync_age", "policy_churn_target_sync_age" },
    } };
    anet::ConfigData config;
    for (const auto& [tag, source_key] : metrics) {
        config.Set(
            std::string("metrics.scalar.[") + tag + "]",
            std::string(source_key) + " @learn $learn_step $update_result interval:503");
    }

    rl::ObserverFactory factory(config);
    const auto defs = factory.GetScalarMetricDefs();
    REQUIRE(defs.size() == metrics.size());
    for (const auto& [tag, source_key] : metrics) {
        const auto found = std::ranges::find_if(defs, [&](const auto& def) { return def.tag == tag; });
        REQUIRE(found != defs.end());
        CHECK(found->source_key == source_key);
        CHECK(found->step_axis == anet::rl::StepAxis::LEARN);
        CHECK(found->event == anet::rl::EventType::LEARN);
        CHECK(found->target == anet::rl::EventField::UPDATE_RESULT);
        CHECK(found->interval == 503);
        CHECK(found->ToSubscription().scope == rl::RunnerScope::TRAIN);
        CHECK(found->ToSubscription().event == rl::EventType::LEARN);
        REQUIRE(found->ToSubscription().target.has_value());
        CHECK(*found->ToSubscription().target == rl::EventField::UPDATE_RESULT);
    }
}

TEST_CASE("ObserverFactory preserves delta-specific plasticity subscriptions", "[observer_factory][metrics_defs][plasticity][demand]")
{
    anet::ConfigData config;
    config.Set("metrics.scalar.[34_agent_plasticity/06_srank_delta_005]",
        "plasticity_srank_delta_005 @learn $learn_step $update_result interval:1000");
    config.Set("metrics.scalar.[34_agent_plasticity/49_probe_srank_ratio_delta_020]",
        "$agent plasticity_probe_srank_ratio_delta_020 @learn $learn_step interval:100");

    rl::ObserverFactory factory(config);
    const auto defs = factory.GetScalarMetricDefs();

    REQUIRE(defs.size() == 2);
    const auto actual = std::ranges::find_if(defs, [](const auto& def) {
        return def.source_key == "plasticity_srank_delta_005";
    });
    REQUIRE(actual != defs.end());
    CHECK(actual->step_axis == anet::rl::StepAxis::LEARN);
    CHECK(actual->target == anet::rl::EventField::UPDATE_RESULT);
    CHECK(actual->ToSubscription().interval == 1000);
    REQUIRE(actual->ToSubscription().target.has_value());
    CHECK(*actual->ToSubscription().target == rl::EventField::UPDATE_RESULT);

    const auto probe = std::ranges::find_if(defs, [](const auto& def) {
        return def.source_key == "plasticity_probe_srank_ratio_delta_020";
    });
    REQUIRE(probe != defs.end());
    CHECK(probe->step_axis == anet::rl::StepAxis::LEARN);
    CHECK(probe->target == anet::rl::EventField::AGENT);
    CHECK(probe->ToSubscription().interval == 100);
    REQUIRE(probe->ToSubscription().target.has_value());
    CHECK(*probe->ToSubscription().target == rl::EventField::AGENT);
}

TEST_CASE("Scalar EMA ignores nonfinite gaps and resumes from the last finite value", "[metrics][nan][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "nan_ema_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto agent = std::make_shared<TestAgent>(std::numeric_limits<float>::quiet_NaN());
    rl::MetricsLogLearnObserver observer(
        "agent_score_ema",
        "agent_score",
        rl::StepAxis::LEARN,
        rl::EventField::AGENT,
        1,
        true,
        0.5f,
        std::nullopt);
    rl::BatchExperience experience;

    auto fire = [&](int64_t step, float value) {
        agent->SetAgentScore(value);
        rl::StepCounts counts;
        counts.learn_step = step;
        rl::LearnEvent event{ experience, nullptr, counts, agent, rl::BatchUpdateResultList{} };
        observer.OnLearn(event);
    };
    fire(1, std::numeric_limits<float>::quiet_NaN());
    fire(2, 2.0f);
    fire(3, std::numeric_limits<float>::infinity());
    fire(4, 4.0f);

    CHECK_FALSE(HasScalarRecord(*backend_raw, "agent_score_ema", 1, 0.0));
    CHECK(HasScalarRecord(*backend_raw, "agent_score_ema", 2, 2.0));
    CHECK_FALSE(HasScalarRecord(*backend_raw, "agent_score_ema", 3, 0.0));
    CHECK(HasScalarRecord(*backend_raw, "agent_score_ema", 4, 10.0 / 3.0));
    anet::MetricsLogger::Reset();
}

TEST_CASE("Automatic UpdateResult lookup keeps recognized NaN from falling through", "[metrics][nan][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "nan_update_result_lookup_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>();
    auto env = std::make_shared<TestBatchEnv>("observer-update-result", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    auto update_result = std::make_shared<TestBatchUpdateResult>(
        std::unordered_map<std::string, float>{
            { "q_max_real_mean", std::numeric_limits<float>::quiet_NaN() },
        });
    rl::MetricsLogLearnObserver observer(
        "q_max_real_mean",
        "q_max_real_mean",
        rl::StepAxis::EXP,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.exp_step = 100;
    rl::BatchExperience experience;
    rl::LearnEvent event{
        experience,
        runner,
        counts,
        agent,
        rl::BatchUpdateResultList{ update_result },
    };
    observer.OnLearn(event);

    CHECK(update_result->GetScalarQueryCount() == 1);
    CHECK(agent->GetScalarQueryCount() == 0);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    CHECK_FALSE(HasScalarTag(*backend_raw, "q_max_real_mean"));
    anet::MetricsLogger::Reset();
}

TEST_CASE("Automatic UpdateResult lookup averages only finite values", "[metrics][nan][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "finite_update_result_average_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(99.0f);
    auto env = std::make_shared<TestBatchEnv>("observer-update-result-average", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    rl::BatchUpdateResultList update_results{
        std::make_shared<TestBatchUpdateResult>(std::unordered_map<std::string, float>{
            { "agent_score", std::numeric_limits<float>::quiet_NaN() },
        }),
        std::make_shared<TestBatchUpdateResult>(std::unordered_map<std::string, float>{
            { "agent_score", 2.0f },
        }),
        std::make_shared<TestBatchUpdateResult>(std::unordered_map<std::string, float>{
            { "agent_score", std::numeric_limits<float>::infinity() },
        }),
        std::make_shared<TestBatchUpdateResult>(std::unordered_map<std::string, float>{
            { "agent_score", 4.0f },
        }),
    };
    rl::MetricsLogLearnObserver observer(
        "finite_update_result_average",
        "agent_score",
        rl::StepAxis::EXP,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.exp_step = 200;
    rl::BatchExperience experience;
    rl::LearnEvent event{ experience, runner, counts, agent, update_results };
    observer.OnLearn(event);

    CHECK(HasScalarRecord(*backend_raw, "finite_update_result_average", 200, 3.0));
    CHECK(agent->GetScalarQueryCount() == 0);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    anet::MetricsLogger::Reset();
}

TEST_CASE("Automatic UpdateResult lookup falls through for an unknown key", "[metrics][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "unknown_update_result_lookup_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(7.5f);
    auto env = std::make_shared<TestBatchEnv>("observer-update-result-unknown", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    auto update_result1 = std::make_shared<TestBatchUpdateResult>();
    auto update_result2 = std::make_shared<TestBatchUpdateResult>();
    rl::MetricsLogLearnObserver observer(
        "unknown_update_result_fallback",
        "agent_score",
        rl::StepAxis::EXP,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.exp_step = 300;
    rl::BatchExperience experience;
    rl::LearnEvent event{
        experience,
        runner,
        counts,
        agent,
        rl::BatchUpdateResultList{ update_result1, update_result2 },
    };
    observer.OnLearn(event);

    CHECK(update_result1->GetScalarQueryCount() == 1);
    CHECK(update_result2->GetScalarQueryCount() == 1);
    CHECK(agent->GetScalarQueryCount() == 1);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    CHECK(HasScalarRecord(*backend_raw, "unknown_update_result_fallback", 300, 7.5));
    anet::MetricsLogger::Reset();
}

TEST_CASE("Learn-axis UpdateResult lookup distinguishes unknown from unavailable", "[metrics][nan][observers]")
{
    SECTION("unknown key falls through to Agent")
    {
        anet::MetricsLogger::Reset();
        auto backend = std::make_unique<CapturingBackend>();
        auto* backend_raw = backend.get();
        anet::MetricsLoggerConfig logger_config;
        logger_config.run_name_tmpl = "learn_unknown_update_result_test";
        anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

        auto notifier = std::make_shared<rl::Notifier>();
        auto agent = std::make_shared<TestAgent>(8.0f);
        auto env = std::make_shared<TestBatchEnv>("observer-learn-unknown", 1);
        auto runner = std::make_shared<TestRunner>(env, agent, notifier);
        auto update_result = std::make_shared<TestBatchUpdateResult>();
        rl::MetricsLogLearnObserver observer(
            "learn_unknown_update_result",
            "agent_score",
            rl::StepAxis::LEARN,
            std::nullopt,
            1,
            false,
            0.01f,
            std::nullopt);

        rl::StepCounts counts;
        counts.learn_step = 40;
        rl::BatchExperience experience;
        rl::LearnEvent event{
            experience,
            runner,
            counts,
            agent,
            rl::BatchUpdateResultList{ update_result },
        };
        observer.OnLearn(event);

        CHECK(update_result->GetScalarQueryCount() == 1);
        CHECK(agent->GetScalarQueryCount() == 1);
        CHECK(runner->GetScalarQueryCount() == 0);
        CHECK(env->GetScalarQueryCount() == 0);
        CHECK(HasScalarRecord(*backend_raw, "learn_unknown_update_result", 40, 8.0));
        anet::MetricsLogger::Reset();
    }

    SECTION("known NaN stops lookup without logging")
    {
        anet::MetricsLogger::Reset();
        auto backend = std::make_unique<CapturingBackend>();
        auto* backend_raw = backend.get();
        anet::MetricsLoggerConfig logger_config;
        logger_config.run_name_tmpl = "learn_nan_update_result_test";
        anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

        auto notifier = std::make_shared<rl::Notifier>();
        auto agent = std::make_shared<TestAgent>(8.0f);
        auto env = std::make_shared<TestBatchEnv>("observer-learn-nan", 1);
        auto runner = std::make_shared<TestRunner>(env, agent, notifier);
        auto update_result = std::make_shared<TestBatchUpdateResult>(
            std::unordered_map<std::string, float>{
                { "agent_score", std::numeric_limits<float>::quiet_NaN() },
            });
        rl::MetricsLogLearnObserver observer(
            "learn_nan_update_result",
            "agent_score",
            rl::StepAxis::LEARN,
            std::nullopt,
            1,
            false,
            0.01f,
            std::nullopt);

        rl::StepCounts counts;
        counts.learn_step = 50;
        rl::BatchExperience experience;
        rl::LearnEvent event{
            experience,
            runner,
            counts,
            agent,
            rl::BatchUpdateResultList{ update_result },
        };
        observer.OnLearn(event);

        CHECK(update_result->GetScalarQueryCount() == 1);
        CHECK(agent->GetScalarQueryCount() == 0);
        CHECK(runner->GetScalarQueryCount() == 0);
        CHECK(env->GetScalarQueryCount() == 0);
        CHECK_FALSE(HasScalarTag(*backend_raw, "learn_nan_update_result"));
        anet::MetricsLogger::Reset();
    }
}

TEST_CASE("Learn-axis UpdateResult lookup preserves per-result step alignment", "[metrics][nan][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "learn_update_result_steps_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(99.0f);
    auto env = std::make_shared<TestBatchEnv>("observer-learn-steps", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    rl::BatchUpdateResultList update_results{
        std::make_shared<TestBatchUpdateResult>(
            std::unordered_map<std::string, float>{ { "agent_score", 1.0f } }),
        std::make_shared<TestBatchUpdateResult>(std::unordered_map<std::string, float>{
            { "agent_score", std::numeric_limits<float>::quiet_NaN() },
        }),
        std::make_shared<TestBatchUpdateResult>(
            std::unordered_map<std::string, float>{ { "agent_score", 3.0f } }),
    };
    rl::MetricsLogLearnObserver observer(
        "learn_update_result_steps",
        "agent_score",
        rl::StepAxis::LEARN,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.learn_step = 1000;
    rl::BatchExperience experience;
    rl::LearnEvent event{ experience, runner, counts, agent, update_results };
    observer.OnLearn(event);

    CHECK(HasScalarRecord(*backend_raw, "learn_update_result_steps", 1000, 1.0));
    CHECK_FALSE(HasScalarRecordAtStep(*backend_raw, "learn_update_result_steps", 1001));
    CHECK(HasScalarRecord(*backend_raw, "learn_update_result_steps", 1002, 3.0));
    CHECK(agent->GetScalarQueryCount() == 0);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    anet::MetricsLogger::Reset();
}

TEST_CASE("Explicit UpdateResult target never queries fallback sources", "[metrics][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "explicit_update_result_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(9.0f);
    auto env = std::make_shared<TestBatchEnv>("observer-explicit-update-result", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    auto update_result = std::make_shared<TestBatchUpdateResult>();
    rl::MetricsLogLearnObserver observer(
        "explicit_update_result",
        "agent_score",
        rl::StepAxis::EXP,
        rl::EventField::UPDATE_RESULT,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.exp_step = 400;
    rl::BatchExperience experience;
    rl::LearnEvent event{
        experience,
        runner,
        counts,
        agent,
        rl::BatchUpdateResultList{ update_result },
    };
    observer.OnLearn(event);

    CHECK(update_result->GetScalarQueryCount() == 1);
    CHECK(agent->GetScalarQueryCount() == 0);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    CHECK_FALSE(HasScalarTag(*backend_raw, "explicit_update_result"));
    anet::MetricsLogger::Reset();
}

TEST_CASE("Automatic UpdateResult lookup has priority over later sources", "[metrics][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "update_result_priority_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(9.0f);
    auto env = std::make_shared<TestBatchEnv>("observer-update-result-priority", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    runner->SetScalar("agent_score", 10.0f);
    auto update_result = std::make_shared<TestBatchUpdateResult>(
        std::unordered_map<std::string, float>{ { "agent_score", 2.0f } });
    rl::MetricsLogLearnObserver observer(
        "update_result_priority",
        "agent_score",
        rl::StepAxis::EXP,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.exp_step = 500;
    rl::BatchExperience experience;
    rl::LearnEvent event{
        experience,
        runner,
        counts,
        agent,
        rl::BatchUpdateResultList{ update_result },
    };
    observer.OnLearn(event);

    CHECK(HasScalarRecord(*backend_raw, "update_result_priority", 500, 2.0));
    CHECK(update_result->GetScalarQueryCount() == 1);
    CHECK(agent->GetScalarQueryCount() == 0);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    anet::MetricsLogger::Reset();
}

TEST_CASE("Empty UpdateResult list falls through to Agent", "[metrics][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "empty_update_result_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(11.0f);
    auto env = std::make_shared<TestBatchEnv>("observer-empty-update-result", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    rl::MetricsLogLearnObserver observer(
        "empty_update_result",
        "agent_score",
        rl::StepAxis::EXP,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.exp_step = 600;
    rl::BatchExperience experience;
    rl::LearnEvent event{ experience, runner, counts, agent, rl::BatchUpdateResultList{} };
    observer.OnLearn(event);

    CHECK(HasScalarRecord(*backend_raw, "empty_update_result", 600, 11.0));
    CHECK(agent->GetScalarQueryCount() == 1);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    anet::MetricsLogger::Reset();
}

TEST_CASE("Automatic scalar lookup preserves Runner and Env fallback order", "[metrics][observers]")
{
    SECTION("Runner is selected before Env")
    {
        anet::MetricsLogger::Reset();
        auto backend = std::make_unique<CapturingBackend>();
        auto* backend_raw = backend.get();
        anet::MetricsLoggerConfig logger_config;
        logger_config.run_name_tmpl = "runner_fallback_test";
        anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

        auto notifier = std::make_shared<rl::Notifier>();
        auto agent = std::make_shared<TestAgent>();
        auto env = std::make_shared<TestBatchEnv>("observer-runner-fallback", 1, 12.0f);
        auto runner = std::make_shared<TestRunner>(env, agent, notifier);
        runner->SetScalar("runner_score", 13.0f);
        auto update_result = std::make_shared<TestBatchUpdateResult>();
        rl::MetricsLogLearnObserver observer(
            "runner_fallback",
            "runner_score",
            rl::StepAxis::EXP,
            std::nullopt,
            1,
            false,
            0.01f,
            std::nullopt);

        rl::StepCounts counts;
        counts.exp_step = 700;
        rl::BatchExperience experience;
        rl::LearnEvent event{
            experience,
            runner,
            counts,
            agent,
            rl::BatchUpdateResultList{ update_result },
        };
        observer.OnLearn(event);

        CHECK(HasScalarRecord(*backend_raw, "runner_fallback", 700, 13.0));
        CHECK(update_result->GetScalarQueryCount() == 1);
        CHECK(agent->GetScalarQueryCount() == 1);
        CHECK(runner->GetScalarQueryCount() == 1);
        CHECK(env->GetScalarQueryCount() == 0);
        anet::MetricsLogger::Reset();
    }

    SECTION("Env is selected after earlier sources return unknown")
    {
        anet::MetricsLogger::Reset();
        auto backend = std::make_unique<CapturingBackend>();
        auto* backend_raw = backend.get();
        anet::MetricsLoggerConfig logger_config;
        logger_config.run_name_tmpl = "env_fallback_test";
        anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

        auto notifier = std::make_shared<rl::Notifier>();
        auto agent = std::make_shared<TestAgent>();
        auto env = std::make_shared<TestBatchEnv>("observer-env-fallback", 1, 14.0f);
        auto runner = std::make_shared<TestRunner>(env, agent, notifier);
        auto update_result = std::make_shared<TestBatchUpdateResult>();
        rl::MetricsLogLearnObserver observer(
            "env_fallback",
            "mean.env_score",
            rl::StepAxis::EXP,
            std::nullopt,
            1,
            false,
            0.01f,
            std::nullopt);

        rl::StepCounts counts;
        counts.exp_step = 800;
        rl::BatchExperience experience;
        rl::LearnEvent event{
            experience,
            runner,
            counts,
            agent,
            rl::BatchUpdateResultList{ update_result },
        };
        observer.OnLearn(event);

        CHECK(HasScalarRecord(*backend_raw, "env_fallback", 800, 14.0));
        CHECK(update_result->GetScalarQueryCount() == 1);
        CHECK(agent->GetScalarQueryCount() == 1);
        CHECK(runner->GetScalarQueryCount() == 1);
        CHECK(env->GetScalarQueryCount() == 1);
        anet::MetricsLogger::Reset();
    }
}

TEST_CASE("Train event keeps recognized nonfinite UpdateResult from falling through", "[metrics][nan][observers]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* backend_raw = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "train_nan_update_result_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, "C:/tmp");

    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(15.0f);
    auto env = std::make_shared<TestBatchEnv>("observer-train-update-result", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    auto update_result = std::make_shared<TestBatchUpdateResult>(
        std::unordered_map<std::string, float>{
            { "agent_score", std::numeric_limits<float>::infinity() },
        });
    rl::MetricsLogTrainObserver observer(
        "train_nan_update_result",
        "agent_score",
        rl::StepAxis::TRAIN,
        std::nullopt,
        1,
        false,
        0.01f,
        std::nullopt);

    rl::StepCounts counts;
    counts.train_step = 900;
    auto action_info = std::make_shared<rl::BatchActionInfo>(
        torch::zeros({ 1 }, torch::TensorOptions().dtype(torch::kInt64)));
    auto state = MakeState({ false }, { false });
    auto step_result = std::make_shared<TestStepResult>(
        std::vector<float>{ 0.0f },
        std::vector<bool>{ false },
        std::vector<bool>{ false });
    rl::BatchExperience experience(state, action_info, FloatTensor({ 0.0f }), state);
    rl::TrainEvent event{
        experience,
        runner,
        counts,
        agent,
        rl::BatchUpdateResultList{ update_result },
        env,
        step_result,
        action_info,
    };
    observer.OnTrain(event);

    CHECK(update_result->GetScalarQueryCount() == 1);
    CHECK(agent->GetScalarQueryCount() == 0);
    CHECK(runner->GetScalarQueryCount() == 0);
    CHECK(env->GetScalarQueryCount() == 0);
    CHECK_FALSE(HasScalarTag(*backend_raw, "train_nan_update_result"));
    anet::MetricsLogger::Reset();
}

TEST_CASE("ScalarMetricDefsToJson emits the metrics.scalar.defs payload", "[observer_factory][metrics_defs][observers]")
{
    anet::ConfigData config;
    config.Set("metrics.scalar.[eval_action]",
        "$eval.[eval1] @train $exp_step action_uqe_win_rate.[0] $action_info $ema ema_alpha:0.01 interval:100 clip:2 clip:3");
    config.Set("metrics.scalar.[train_plain]", "mean.ep_step $env @train $eval.[ignored] $train");

    rl::ObserverFactory factory(config);
    auto payload = rl::ScalarMetricDefsToJson(factory.GetScalarMetricDefs());

    REQUIRE(payload.is_object());
    REQUIRE(payload.size() == 2);

    const auto& eval_action = payload.at("eval_action");
    CHECK(eval_action.at("step_axis").get<std::string>() == "exp_step");
    CHECK(eval_action.at("runner").get<std::string>() == "eval1");
    CHECK(eval_action.at("event").get<std::string>() == "train");
    CHECK(eval_action.at("target").get<std::string>() == "action_info");
    CHECK(eval_action.at("source_key").get<std::string>() == "action_uqe_win_rate.[0]");
    CHECK(eval_action.at("ema_alpha").get<double>() == Catch::Approx(0.01));
    CHECK(eval_action.at("interval").get<int>() == 100);
    CHECK(eval_action.at("scope") == "eval");
    CHECK(eval_action.at("eval_name") == "eval1");
    CHECK(eval_action.at("clip") == 3.0f);
    // Factory だけでは構築後の eval 条件は分からない。
    CHECK(eval_action.at("eval_episodes").is_null());
    CHECK(eval_action.at("num_envs").is_null());

    // EMA を使わない metric は ema_alpha を null にし、既定値を混ぜない。
    const auto& train_plain = payload.at("train_plain");
    CHECK(train_plain.at("ema_alpha").is_null());
    CHECK(train_plain.at("interval").get<int>() == 1);
    CHECK(train_plain.at("target").get<std::string>() == "env");
    // scalar の後勝ちで train に戻った場合も eval 名を漏らさない。
    CHECK(train_plain.at("scope") == "train");
    CHECK(train_plain.at("eval_name").is_null());
    CHECK(train_plain.at("eval_episodes").is_null());
    CHECK(train_plain.at("num_envs").is_null());
    CHECK(train_plain.at("clip").is_null());

    // target 未指定は null。空文字と区別する。
    anet::ConfigData learn_config;
    learn_config.Set("metrics.scalar.[learn_td]", "td_mean @learn");
    learn_config.Set("metrics.scalar.[learn_td_update]", "td_mean @learn $update_result");
    rl::ObserverFactory learn_factory(learn_config);
    auto learn_payload = rl::ScalarMetricDefsToJson(learn_factory.GetScalarMetricDefs());
    CHECK(learn_payload.at("learn_td").at("target").is_null());
    CHECK(learn_payload.at("learn_td_update").at("target").get<std::string>() == "update_result");
}

TEST_CASE("Graph declarations preserve keys, sources and intervals", "[rfd0210][graph]")
{
    class RecordingAction final : public rl::BatchActionInfo {
    public:
        std::unique_ptr<anet::graphviz::GraphViz> CreateGraph(const std::string& key, int64_t) const override
        {
            keys.push_back(key);
            return nullptr;
        }
    public:
        mutable std::vector<std::string> keys;
    };
    struct Example {
        std::string declaration;
        std::string key;
        int step;
        int episode;
        bool action;
    };
    constexpr char kChosenKey[] = "chosen";
    const Example examples[] = {
        {.declaration = "key:first key:chosen $action interval:4", .key = kChosenKey, .step = 4, .episode = -1, .action = true},
        {.declaration = "chosen $action_info step_interval:4", .key = kChosenKey, .step = 4, .episode = -1, .action = true},
        {.declaration = "chosen target:action episode_interval:2", .key = kChosenKey, .step = -1, .episode = 2, .action = true},
        {.declaration = "old chosen target:action_info eps_interval:2", .key = kChosenKey, .step = -1, .episode = 2, .action = true},
        {.declaration = "key:chosen @train $actor $train_step", .key = kChosenKey, .step = 1000, .episode = -1, .action = false},
        {.declaration = "$action key:chosen @train $actor $train_step", .key = kChosenKey, .step = 1000, .episode = -1, .action = true},
        {.declaration = "key: $action interval:0 episode_interval:0", .key = "key:", .step = 1000, .episode = 0, .action = true}};
    for (const auto& input : examples) {
        CAPTURE(input.declaration);
        anet::test::LogCaptureGuard logs(wxLOG_Info);
        anet::ConfigData config;
        config.Set("metrics.graph.[characterization]", input.declaration);
        rl::ObserverFactory factory(config);
        const auto observers = factory.GetUpdateObservers();
        REQUIRE(observers.size() == 1);
        logs.Flush();
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"GraphVizObserver() tag=characterization", "step_interval:" + std::to_string(input.step),
                "episode_interval:" + std::to_string(input.episode)}));
        const auto state = MakeState({false}, {false}, std::vector<bool>{true});
        auto action = std::make_shared<RecordingAction>();
        const rl::BatchExperience experience(state, action, torch::zeros({1}), state);
        const rl::TrainEvent event{{.experience = experience, .counts = {.train_step = 0}}};
        observers[0].obs->OnTrain(event);
        if (input.action) CHECK(action->keys == std::vector<std::string>{input.key});
        else CHECK(action->keys.empty());
    }
}

TEST_CASE("Graph declarations preserve invalid target, attribute and missing key errors", "[rfd0210][graph]")
{
    const auto input = GENERATE(values<std::pair<std::string, std::string>>({
        {"k target:bad", "Unknown target value for graph."},
        {"k step:exp", "Unknown attribute key for graph."},
        {"k event:train", "Unknown attribute key for graph."},
        {"@train $actor", "ObserverFactory: graph key not found."}}));
    anet::ConfigData config;
    config.Set("metrics.graph.[invalid]", input.first);
    CHECK_THROWS_WITH(rl::ObserverFactory(config), Catch::Matchers::ContainsSubstring(input.second));
}

TEST_CASE("Image observers suppress repeated mismatch and unexpected episode starts", "[observers][rfd0117][notification_repetition]")
{
    // 同じ不一致を2回、未終了のepisode開始を続けて3回渡し、各対象の通知を数える。
    const auto state = MakeState({false}, {false}, std::vector<bool>{true});
    const auto next = MakeState({false}, {false});
    const rl::BatchExperience experience(state, nullptr, torch::zeros({1}), next);
    const rl::TrainEvent event{{.experience=experience, .counts={.train_step=1}}};
    rl::HeatMapObserverConfig config;
    config.log_interval = 1;
    auto x = std::make_shared<rl::TensorVectorProbe>(rl::TensorVectorProbe::Source::EXPERIENCE, rl::BatchExperience::STATE_OBS, -1);
    auto y = std::make_shared<rl::TensorVectorProbe>(rl::TensorVectorProbe::Source::EXPERIENCE, rl::BatchExperience::REWARD, -1);
    // 観測を2列にしてrewardの1列とのサイズ差を作る。
    auto heat_experience = experience;
    heat_experience.state.obs.Set(kVectorKey, torch::zeros({1, 2}));
    const rl::TrainEvent heat_event{{.experience=heat_experience, .counts={.train_step=1}}};
    rl::HeatMapVectorObserver heat("test.mismatch", config, x, y, y);
    rl::Conv2dVisualizationObserver conv("test.unexpected.conv", 1, {});
    rl::GraphVizObserver graph("test.unexpected.graph", -1, 1, "unused", std::nullopt,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("interval"));
    anet::test::LogCaptureGuard logs;
    heat.OnTrain(heat_event);
    heat.OnTrain(heat_event);
    for (int i = 0; i < 3; ++i) {
        conv.OnTrain(event);
        graph.OnTrain(event);
    }
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 3);
    for (const auto* message : {"HeatMapVectorObserver: size mismatch", "Conv2dVisualizationObserver: force-ended",
        "GraphVizObserver: force-ended"}) {
        CHECK(std::count_if(logs.Records().begin(), logs.Records().end(), [&](const auto& record) {
            return record.level == wxLOG_Warning && ContainsText(record.message, message);
        }) == 1);
    }
}

TEST_CASE("SweepedHeatMapObserver passes configured output_key tensor to extractor", "[probe][sweep][observers]")
{
    anet::MetricsLogger::Reset();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "sweep_output_key_test";
    anet::MetricsLogger::Init(std::make_unique<NoopMetricsBackend>(), logger_config, "out/test-tmp");

    rl::SweepedHeatMapObserverConfig config;
    config.log_interval = 1;
    config.grid_width = 2;
    config.grid_height = 2;
    config.output_key = "score";

    auto input_gen = std::make_shared<FixedSweepInputGenerator>();
    auto output_ext = std::make_shared<RecordingSweepOutputExtractor>();
    anet::TensorDictFunction tensor_fn = [](const anet::TensorDict&) {
        anet::TensorDict output;
        output.Set("q", torch::zeros({ 4, 1 }, torch::kFloat32));
        output.Set("score", FloatTensor({ 1.0f, 2.0f, 3.0f, 4.0f }, { 4, 1 }));
        return output;
    };

    rl::SweepedHeatMapObserver observer("test.sweep", config, input_gen, tensor_fn, output_ext);
    rl::BatchExperience experience;
    rl::StepCounts counts;
    counts.learn_step = 1;
    rl::LearnEvent event{ experience, nullptr, counts, nullptr, rl::BatchUpdateResultList{} };
    observer.OnLearn(event);

    RequireFlatApprox(output_ext->last_output, { 1.0f, 2.0f, 3.0f, 4.0f });
    anet::MetricsLogger::Reset();
}

TEST_CASE("SweepedHeatMapObserver rejects missing output_key", "[probe][sweep][observers]")
{
    rl::SweepedHeatMapObserverConfig config;
    config.log_interval = 1;
    config.grid_width = 2;
    config.grid_height = 2;
    config.output_key = "missing";

    auto input_gen = std::make_shared<FixedSweepInputGenerator>();
    auto output_ext = std::make_shared<RecordingSweepOutputExtractor>();
    anet::TensorDictFunction tensor_fn = [](const anet::TensorDict&) {
        anet::TensorDict output;
        output.Set("q", torch::zeros({ 4, 1 }, torch::kFloat32));
        return output;
    };

    rl::SweepedHeatMapObserver observer("test.sweep", config, input_gen, tensor_fn, output_ext);
    rl::BatchExperience experience;
    rl::StepCounts counts;
    counts.learn_step = 1;
    rl::LearnEvent event{ experience, nullptr, counts, nullptr, rl::BatchUpdateResultList{} };

    CHECK_THROWS(observer.OnLearn(event));
}

TEST_CASE("EpisodeEvalObserver rethrows background eval failure on next learn", "[observers][eval_runner]")
{
    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(0.0f, false, 0.0f, "forced eval failure");
    auto inner_env = std::make_shared<TestBatchEnv>("observer-scope", 1);
    auto env = std::make_shared<rl::EvalSessionEnv>(inner_env, 1, std::vector<std::string>{});
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "eval"}, "eval1");
    rl::EpisodeEvalObserver observer(runner, 1, 0, 0, true, true);

    rl::BatchExperience experience;
    rl::StepCounts first_counts;
    first_counts.learn_step = 1;
    rl::LearnEvent first_event{ experience, nullptr, first_counts, agent, rl::BatchUpdateResultList{} };
    observer.OnLearn(first_event);

    rl::StepCounts second_counts;
    second_counts.learn_step = 2;
    rl::LearnEvent second_event{ experience, nullptr, second_counts, agent, rl::BatchUpdateResultList{} };

    bool rethrown = false;
    try {
        observer.OnLearn(second_event);
    } catch (const std::exception& e) {
        rethrown = true;
        CHECK(ContainsText(e.what(), "forced eval failure"));
    }
    CHECK(rethrown);
}

TEST_CASE("EpisodeEvalObserver shutdown rethrows a background failure", "[rfd0076][observers][eval_runner]")
{
    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(0.0f, false, 0.0f, "forced shutdown failure");
    auto inner_env = std::make_shared<TestBatchEnv>("observer-shutdown", 1);
    auto env = std::make_shared<rl::EvalSessionEnv>(inner_env, 1, std::vector<std::string>{});
    auto runner = std::make_shared<rl::EvalRunner>(
        env, agent, notifier,
        rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
            .device = agent->GetDevice(), .seed = 123, .actor_key = "eval"},
        "eval1");
    rl::EpisodeEvalObserver observer(runner, 1, 0, 0, true, true);

    rl::BatchExperience experience;
    rl::StepCounts counts;
    counts.learn_step = 1;
    observer.OnLearn(rl::LearnEvent{experience, nullptr, counts, agent, {}});

    CHECK_THROWS_WITH(
        observer.Shutdown(
            std::chrono::steady_clock::now() + std::chrono::seconds(2),
            rl::ShutdownMode::WAIT),
        Catch::Matchers::ContainsSubstring("forced shutdown failure"));
}

TEST_CASE("EpisodeEvalObserver destructor catches a background failure", "[rfd0076][observers][eval_runner]")
{
    anet::test::LogCaptureGuard logs;
    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>(0.0f, false, 0.0f, "forced destructor failure");
    auto inner_env = std::make_shared<TestBatchEnv>("observer-destructor", 1);
    auto env = std::make_shared<rl::EvalSessionEnv>(inner_env, 1, std::vector<std::string>{});
    auto runner = std::make_shared<rl::EvalRunner>(
        env, agent, notifier,
        rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
            .device = agent->GetDevice(), .seed = 123, .actor_key = "eval"},
        "eval1");
    {
        rl::EpisodeEvalObserver observer(runner, 1, 0, 0, true, true);
        rl::BatchExperience experience;
        rl::StepCounts counts;
        counts.learn_step = 1;
        observer.OnLearn(rl::LearnEvent{experience, nullptr, counts, agent, {}});
        // worker が失敗を future へ格納してからデストラクタ安全網を通す。
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    logs.Flush();
    CHECK(std::ranges::any_of(logs.Records(), [](const auto& record) {
        return ContainsText(record.message, "EpisodeEvalObserver[eval1] shutdown failed in destructor:")
            && ContainsText(record.message, "Runner 'eval1'")
            && ContainsText(record.message, "actor_key='eval': forced destructor failure");
    }));
}

TEST_CASE("Trace DSL rejects missing duplicate unknown and forbidden declarations", "[trace][observer_factory]")
{
    const std::vector<std::string> invalid = {
        "$env score", "@episode_end score", "@episode_end $env",
        "@train $env score", "@learn $env score", "@session_end $env score",
        "event:train $env score", "event:learn $env score", "event:session_end $env score",
        "@episode_end $exp score", "@episode_end $update_result score", "@episode_end $action_info score",
        "@episode_end $env mean.score", "@episode_end $env max.score",
        "@episode_end $env min.score", "@episode_end $env std.score",
        "@episode_end $env score score", "@episode_end $env $ema score",
        "@episode_end $env ema_alpha:0.1 score", "@episode_end $env clip:1 score",
        "@episode_end $env interval:1 score", "@episode_end $env key:score",
        "@episode_end @episode_end $env score", "@episode_end event:episode_end $env score",
        "@train @episode_end $env score", "@episode_end @train $env score",
        "@episode_end $env $env score", "@episode_end $env target:env score",
        "@episode_end $agent $env score", "@episode_end $exp $env score",
        "@episode_end $env $train $train score", "@episode_end $env $eval.[x] $eval.[x] score",
        "@episode_end $env $train $eval.[x] score", "@episode_end $env $eval.[x] $train score",
        "@episode_end $env $exp_step step:exp score", "@episode_end $env step:exp step_axis:exp score",
        "@episode_end $env $exp_step $learn_step score", "@episode_end $env $unknown score",
        "@unknown @episode_end $env score", "event:unknown @episode_end $env score",
        "target:unknown @episode_end $env score", "@episode_end $env step:unknown $exp_step score",
        "@episode_end $env unknown:value score", "@episode_end $env interval:no interval:1 score",
        "@episode_end $env event: score", "@episode_end $env target:env:extra score",
        "@episode_end $env $eval.[] score", "@episode_end $env $eval.[x]extra score"
    };
    for (const auto& definition : invalid) {
        CAPTURE(definition);
        anet::ConfigData config;
        config.Set("metrics.trace.[test]", definition);
        CHECK_THROWS_WITH(rl::ObserverFactory(config), Catch::Matchers::ContainsSubstring("metrics.trace.[test]"));
    }
}

TEST_CASE("Scalar and trace enforce the scope event target matrix", "[trace][observer_factory]")
{
    for (const bool eval : { false, true }) {
        for (const auto& event : { "train", "learn", "episode_end", "session_end" }) {
            for (const auto& target : { "", "$env", "$agent", "$actor", "$runner", "$exp", "$update_result", "$action_info" }) {
                const std::string event_name(event), target_name(target);
                const std::string definition = std::string(eval ? "$eval.[x] " : "$train ")
                    + "@" + event_name + " " + target_name + " score";
                CAPTURE(definition);
                const bool end_target = target_name != "$exp" && target_name != "$update_result" && target_name != "$action_info";
                const bool scalar_ok = eval
                    ? ((event_name == "train" && target_name == "$action_info") || (event_name == "session_end" && end_target))
                    : (event_name == "train" || (event_name == "learn" && target_name != "$action_info")
                        || (event_name == "episode_end" && end_target));
                anet::ConfigData scalar;
                scalar.Set("metrics.scalar.[test]", definition);
                if (scalar_ok) CHECK_NOTHROW(rl::ObserverFactory(scalar));
                else CHECK_THROWS(rl::ObserverFactory(scalar));
                anet::ConfigData trace;
                trace.Set("metrics.trace.[test]", definition);
                const bool trace_ok = event_name == "episode_end"
                    && (target_name == "$env" || target_name == "$agent" || target_name == "$actor" || target_name == "$runner");
                if (trace_ok) CHECK_NOTHROW(rl::ObserverFactory(trace));
                else CHECK_THROWS(rl::ObserverFactory(trace));
            }
        }
    }
}

TEST_CASE("Shared metric token classification preserves scalar last assignment and defaults", "[observer_factory][trace]")
{
    anet::ConfigData config;
    config.Set("metrics.scalar.[legacy]", "first key:second third $agent target:env @learn event:train $learn_step step:exp");
    rl::ObserverFactory factory(config);
    const auto& def = factory.GetScalarMetricDefs().at(0);
    CHECK(def.source_key == "third");
    CHECK(def.target == anet::rl::EventField::ENV);
    CHECK(def.event == anet::rl::EventType::TRAIN);
    CHECK(def.step_axis == anet::rl::StepAxis::EXP);
    CHECK(def.interval == 1);
}

TEST_CASE("ObserverFactory rejects unknown controls and missing keys at construction", "[observer_factory][observers][rfd0117]")
{
    const auto input = GENERATE(Catch::Generators::values<std::pair<std::string, std::string>>({
        {"scalar", "score $runner event:unknown"},
        {"scalar", "score $runner @train step:unknown"},
        {"scalar", "score @train target:unknown"},
        {"scalar", "score $runner @train unknown:value"},
        {"scalar", "@train $runner"},
        {"graph", "key:network target:unknown interval:10"},
        {"graph", "key:network target:action_info unknown:value"},
        {"graph", "target:action_info interval:10"},
    }));
    const auto& [channel, expression] = input;
    const auto key = "metrics." + channel + ".[test]";
    CAPTURE(key, expression);
    anet::ConfigData data;
    data.Set(key, expression);
    CHECK_THROWS_WITH(rl::ObserverFactory(data), Catch::Matchers::ContainsSubstring(key)
        && Catch::Matchers::ContainsSubstring(expression));
}

TEST_CASE("Metric catalogs reject fields below a flat definition", "[rfd0117][observers][metric_catalog]")
{
    const auto input = GENERATE(Catch::Generators::values<std::pair<std::string, std::string>>({
        {"scalar", "score $runner @train"},
        {"trace", "score $runner @episode_end"},
        {"graph", "key:network target:action_info interval:10"},
    }));
    const auto suffix = GENERATE(std::string(".typo"), std::string(".nested.[bad]"));
    const auto key = "metrics." + input.first + ".[test]" + suffix;
    CAPTURE(key);
    anet::ConfigData data;
    data.Set(key, input.second);
    (void)data.Get(key);
    CHECK_THROWS_WITH(rl::ObserverFactory(data),
        Catch::Matchers::ContainsSubstring(key) && Catch::Matchers::ContainsSubstring("expected"));
}

TEST_CASE("Metric catalogs read complete nested tags and consume their declarations", "[rfd0117][observers][metric_catalog]")
{
    anet::ConfigData data;
    data.Set("metrics.scalar.[rate.[01]]", "score $runner @train");
    data.Set("metrics.trace.[episode.[01]]", "score $runner @episode_end");
    data.Set("metrics.graph.[network.[01]]", "key:network target:action_info interval:10");
    data.Set("some.setting", 9);
    rl::ObserverFactory factory(data);
    REQUIRE(factory.GetScalarMetricDefs().size() == 1);
    CHECK(factory.GetScalarMetricDefs()[0].tag == "rate.[01]");
    REQUIRE(factory.GetTraceMetricDefs().size() == 1);
    CHECK(factory.GetTraceMetricDefs()[0].tag == "episode.[01]");
    const auto unread = data.GetUnreadKeys();
    REQUIRE(unread.size() == 1);
    CHECK(unread[0].first == "some.setting");
}

TEST_CASE("Train trace reads keys in declaration order and preserves nonfinite fields", "[trace][observers]")
{
    class ProbeEnv final : public TestBatchEnv {
    public:
        ProbeEnv() : TestBatchEnv("probe", 2) {}
    public:
        mutable std::vector<std::pair<std::string, int64_t>> queries;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t lane = -1) const override
        {
            queries.emplace_back(key, lane);
            if (key == "z") return std::numeric_limits<float>::quiet_NaN();
            if (key == "a") return std::numeric_limits<float>::infinity();
            if (key == "m") return 42.0f;
            return std::nullopt;
        }
    };
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* captured = backend.get();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "trace_probe";
    anet::MetricsLogger::Init(std::move(backend), logger_config,
        std::filesystem::current_path() / "out" / "test-tmp" / "rfd0069");
    struct LoggerReset { ~LoggerReset() { anet::MetricsLogger::Reset(); } } logger_reset;
    auto env = std::make_shared<ProbeEnv>();
    auto agent = std::make_shared<TestAgent>();
    auto notifier = std::make_shared<rl::Notifier>();
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    anet::ConfigData config;
    config.Set("metrics.trace.[ordered]", "$train @episode_end $env z a m $learn_step");
    rl::ObserverFactory factory(config);
    notifier->AttachScoped(factory.GetEpisodeEndObservers()[0].obs, runner);
    rl::StepCounts counts;
    counts.learn_step = 123;
    auto result = std::make_shared<TestStepResult>(
        std::vector<float>{ 1, 2 }, std::vector<bool>{ false, true }, std::vector<bool>{ false, false });
    runner->FireEpisodeEnd(result, counts);
    REQUIRE(env->queries == std::vector<std::pair<std::string, int64_t>>{ { "z", 1 }, { "a", 1 }, { "m", 1 } });
    std::vector<anet::json> traces;
    for (const auto& record : captured->records) {
        if (record.value("type", "") == "trace") traces.push_back(record);
    }
    REQUIRE(traces.size() == 1);
    // 本番 backend と同じ JSON シリアライズで NaN/Inf の null 化を確認する。
    const auto row = anet::json::parse(traces[0].dump());
    CHECK(row.at("data").size() == 3);
    CHECK(row.at("data").at("z").is_null());
    CHECK(row.at("data").at("a").is_null());
    CHECK(row.at("data").at("m") == 42.0f);
    CHECK(row.at("step") == 123);
    CHECK(row.at("lane") == 1);
}

// 出荷している共通の一覧を 1 つ選び、購読先・座標・加工の有無まで解決した定義を返す。
static anet::json ResolveCommonScalarDefs(const std::string& profile)
{
    const wxCmdLineEntryDesc description[] = {
        { wxCMD_LINE_PARAM, nullptr, nullptr, "key=value", wxCMD_LINE_VAL_STRING,
            wxCMD_LINE_PARAM_OPTIONAL | wxCMD_LINE_PARAM_MULTIPLE },
        { wxCMD_LINE_NONE },
    };
    wxCmdLineParser cli(description, wxString::FromUTF8("metrics.scalar.$=metrics.scalar.@" + profile));
    REQUIRE(cli.Parse(false) == 0);

    // 実際の共通設定を解決し、購読先・座標・加工の有無まで確認する。
    const anet::ConfigManager manager(
        std::filesystem::current_path() / "apps/runner/config/metrics_scalar.txt", &cli);
    const rl::ObserverFactory factory(manager.GetConfigData());
    return rl::ScalarMetricDefsToJson(factory.GetScalarMetricDefs());
}

// EMA の tag が、元の tag と同じ値を同じ座標・同じ購読先で読み、EMA だけを足していることを確かめる。
// 係数の値は出荷設定の慣例なので見ない。係数の解決は合成の設定のテストが見る。
static void CheckEmaPair(const anet::json& definitions, const std::string& tag)
{
    INFO(tag);
    REQUIRE(definitions.contains(tag));
    REQUIRE(definitions.contains(tag + "_ema"));
    auto plain = definitions.at(tag);
    auto smoothed = definitions.at(tag + "_ema");
    CHECK(plain.at("ema_alpha").is_null());
    CHECK_FALSE(smoothed.at("ema_alpha").is_null());
    plain.erase("ema_alpha");
    smoothed.erase("ema_alpha");
    CHECK(plain == smoothed);
}

TEST_CASE("Episode steps presets resolve to Runner session metrics", "[observer_factory][episode_steps_config][shipped_config]")
{
    const std::string profile = GENERATE(std::string("baseline"), std::string("full"));
    const auto definitions = ResolveCommonScalarDefs(profile);
    for (const auto& [tag, key, eval] : std::vector<std::tuple<std::string, std::string, std::string>>{
        { "05_target_ep_steps", "mean.episode_steps", "eval_target" },
        { "06_policy_ep_steps", "mean.episode_steps", "eval" },
        { "07_target_ep_steps_max", "max.episode_steps", "eval_target" },
        { "08_policy_ep_steps_max", "max.episode_steps", "eval" } }) {
        INFO(profile << " " << tag);
        REQUIRE(definitions.contains("21_eval/" + tag));
        const auto& definition = definitions.at("21_eval/" + tag);
        CHECK(definition.at("source_key") == key);
        CHECK(definition.at("target") == "runner");
        CHECK(definition.at("event") == "session_end");
        CHECK(definition.at("runner") == "train");
        CHECK(definition.at("eval_name") == eval);
        CHECK(definition.at("ema_alpha").is_null());
        CHECK(definition.at("clip").is_null());
    }
    INFO(profile);
    CheckEmaPair(definitions, "21_eval/05_target_ep_steps");
    CheckEmaPair(definitions, "21_eval/06_policy_ep_steps");
}

TEST_CASE("Train episode steps resolve to the same Runner metrics in every common preset",
    "[observer_factory][episode_steps_config][shipped_config]")
{
    const std::string profile = GENERATE(std::string("baseline"), std::string("full"), std::string("ppo"));
    const auto definitions = ResolveCommonScalarDefs(profile);
    for (const auto& [tag, key] : std::vector<std::tuple<std::string, std::string>>{
        { "16_train_ep_steps", "mean.episode_steps" },
        { "17_train_ep_steps_max", "max.episode_steps" } }) {
        INFO(profile << " " << tag);
        REQUIRE(definitions.contains("20_eps/" + tag));
        const auto& definition = definitions.at("20_eps/" + tag);
        CHECK(definition.at("source_key") == key);
        CHECK(definition.at("target") == "runner");
        CHECK(definition.at("event") == "train");
        CHECK(definition.at("step_axis") == "exp_step");
        CHECK(definition.at("scope") == "train");
        CHECK(definition.at("ema_alpha").is_null());
        CheckEmaPair(definitions, "20_eps/" + tag);
    }
}

TEST_CASE("env_step aggregates ended lanes and updates EMA once per Step", "[observers][rfd0097_step_metrics]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* captured = backend.get();
    anet::MetricsLoggerConfig logger;
    logger.run_name_tmpl = "rfd0097_step_metrics";
    anet::MetricsLogger::Init(std::move(backend), logger, "C:/tmp");
    struct Cleanup { ~Cleanup() { anet::MetricsLogger::Reset(); } } cleanup;
    auto env = std::make_shared<TestBatchEnv>("step-metrics", 3);
    auto agent = std::make_shared<TestAgent>();
    auto notifier = std::make_shared<rl::Notifier>();
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    anet::ConfigData config;
    config.Set("metrics.scalar.[ended]", "$env_step mean.reward @episode_end $exp_step ema_alpha:0.5");
    config.Set("metrics.scalar.[all]", "$env_step mean.reward @train $exp_step");
    rl::ObserverFactory factory(config);
    for (const auto& scoped : factory.GetEpisodeEndObservers()) notifier->Attach(scoped.obs);
    const auto first = std::make_shared<TestStepResult>(
        std::vector<float>{2,10,90}, std::vector<bool>{true,true,false}, std::vector<bool>{false,false,false});
    rl::StepCounts counts; counts.exp_step = 20;
    CHECK(runner->FireEpisodeEnd(first, counts));
    CHECK(HasScalarRecord(*captured, "ended", 20, 6.0));
    const auto second = std::make_shared<TestStepResult>(
        std::vector<float>{6,14,90}, std::vector<bool>{true,false,false}, std::vector<bool>{false,true,false});
    counts.exp_step = 23;
    CHECK(runner->FireEpisodeEnd(second, counts));
    CHECK(HasScalarRecord(*captured, "ended", 23, 26.0 / 3.0));
    rl::BatchExperience exp;
    const rl::TrainEvent event{exp, runner, counts, agent, {}, env, first, nullptr};
    factory.GetUpdateObservers().front().obs->OnTrain(event);
    CHECK(HasScalarRecord(*captured, "all", 23, 34.0));
}

TEST_CASE("env_step trace reads each completed lane from its Step result", "[observers][rfd0097_step_trace]")
{
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* captured = backend.get();
    anet::MetricsLoggerConfig logger; logger.run_name_tmpl = "rfd0097_step_trace";
    anet::MetricsLogger::Init(std::move(backend), logger, "C:/tmp");
    struct Cleanup { ~Cleanup() { anet::MetricsLogger::Reset(); } } cleanup;
    anet::ConfigData config;
    config.Set("metrics.trace.[transition]", "$env_step reward done truncated @episode_end");
    rl::ObserverFactory factory(config);
    auto env = std::make_shared<TestBatchEnv>("step-trace", 3);
    auto agent = std::make_shared<TestAgent>();
    auto notifier = std::make_shared<rl::Notifier>();
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    notifier->Attach(factory.GetEpisodeEndObservers().front().obs);
    auto step = std::make_shared<TestStepResult>(std::vector<float>{2,10,90},
        std::vector<bool>{true,false,false}, std::vector<bool>{false,true,false});
    rl::StepCounts counts; counts.exp_step = 45;
    runner->FireEpisodeEnd(step, counts);
    std::vector<anet::json> traces;
    for (const auto& row : captured->records) if (row.value("type", "") == "trace") traces.push_back(row);
    REQUIRE(traces.size() == 2);
    CHECK(traces[0].at("lane") == 0);
    CHECK(traces[0].at("data").at("reward") == 2.0f);
    CHECK(traces[1].at("lane") == 1);
    CHECK(traces[1].at("data").at("truncated") == 1.0f);
    CHECK(traces[1].at("step") == 45);
    CHECK(factory.GetTraceMetricDefs().front().target == anet::rl::EventField::ENV_STEP);
}

TEST_CASE("env_step rejects events that have no Step result at construction", "[observers][rfd0097_step_invalid]")
{
    const std::string declaration = GENERATE(std::string("$env_step mean.reward @learn"),
        std::string("$eval.[eval] $env_step mean.reward @session_end"));
    CHECK_THROWS_WITH(rl::ObserverFactory(MakeScalarConfig(declaration)),
        Catch::Matchers::ContainsSubstring("$env_step"));
}

TEST_CASE("env_step fails at the first unknown or nonscalar read", "[observers][rfd0097_unknown_result]")
{
    const bool trace = GENERATE(false, true);
    anet::ConfigData config;
    config.Set(trace ? "metrics.trace.[invalid]" : "metrics.scalar.[invalid]",
        trace ? "$env_step missing @episode_end" : "$env_step mean.missing @episode_end");
    rl::ObserverFactory factory(config);
    auto env = std::make_shared<TestBatchEnv>("unknown-result", 2);
    auto agent = std::make_shared<TestAgent>();
    auto notifier = std::make_shared<rl::Notifier>();
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    notifier->Attach(factory.GetEpisodeEndObservers().front().obs);
    const auto result = std::make_shared<TestStepResult>(std::vector<float>{1, 2},
        std::vector<bool>{true, false}, std::vector<bool>{false, false});
    CHECK_THROWS_WITH(runner->FireEpisodeEnd(result, {}), Catch::Matchers::ContainsSubstring("missing"));
}

TEST_CASE("Scalar action-info action keys keep the scalar-provider contract", "[metrics][observers][rfd0094][scalar_action_contract]")
{
    const std::string key = GENERATE("action", "action.[x]", "action.[0]");
    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    auto* captured = backend.get();
    anet::MetricsLoggerConfig config;
    config.run_name_tmpl = "rfd0094_scalar_action";
    anet::MetricsLogger::Init(std::move(backend), config, "C:/tmp");
    auto notifier = std::make_shared<rl::Notifier>();
    auto agent = std::make_shared<TestAgent>();
    auto env = std::make_shared<TestBatchEnv>("scalar-action", 1);
    auto runner = std::make_shared<TestRunner>(env, agent, notifier);
    auto info = std::make_shared<TestActionInfo>(torch::tensor({0}, torch::kInt64), anet::TensorDict{}, rl::AuxData{}, 12.5f);
    const auto state = MakeState({false}, {false});
    const rl::BatchExperience experience{state, info, FloatTensor({0.0f}), state};
    const rl::TrainEvent event{{experience, runner, {.exp_step=1}, agent, {}}, env, nullptr, info};
    rl::MetricsLogTrainObserver observer("unknown_action", key, rl::StepAxis::EXP,
        rl::EventField::ACTION_INFO, 1, false, 0.01f, std::nullopt);
    // 未知のscalar鍵は出力なし。lane別のcarrier読取りへ入ってはいけない。
    CHECK_NOTHROW(observer.OnTrain(event));
    CHECK_FALSE(HasScalarRecord(*captured, "unknown_action", 1, 0.0));
    CHECK(std::none_of(captured->records.begin(), captured->records.end(), [](const auto& row) {
        return row.value("type", "") == "scalar" && row.value("tag", "") == "unknown_action";
    }));
    anet::MetricsLogger::Reset();
}

TEST_CASE("Unknown non-DQN action scalar follows the standard missing-value warning", "[rfd0094][observers][action_info_module]")
{
    anet::MetricsLogger::Reset();
    anet::MetricsLoggerConfig config;
    config.run_name_tmpl = "rfd0094_action_module";
    anet::MetricsLogger::Init(std::make_unique<CapturingBackend>(), config, "C:/tmp");
    anet::test::LogCaptureGuard logs;
    auto info = std::make_shared<rl::BatchActionInfo>(torch::tensor({0}, torch::kInt64));
    const auto state = MakeState({false}, {false});
    const rl::BatchExperience experience{state, info, FloatTensor({0.0f}), state};
    const rl::TrainEvent event{{experience, nullptr, {.exp_step=1}, nullptr, {}}, nullptr, nullptr, info};
    rl::MetricsLogTrainObserver observer("missing_action_scalar", "not_provided", rl::StepAxis::EXP,
        rl::EventField::ACTION_INFO, 1, false, 0.01f, std::nullopt);
    // 非対応の特別扱いではなく、通常の未知キーとして既存WARNへ到達する。
    observer.OnTrain(event);
    rl::MetricsLogTrainObserver same_tag("missing_action_scalar", "not_provided", rl::StepAxis::EXP,
        rl::EventField::ACTION_INFO, 1, false, 0.01f, std::nullopt);
    same_tag.OnTrain(event);
    logs.Flush();
    CHECK(std::ranges::count_if(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Warning
            && ContainsText(record.message, "value not found")
            && ContainsText(record.message, "tag=missing_action_scalar");
    }) == 1);
    CHECK(std::ranges::any_of(logs.Records(), [](const auto& record) {
        return ContainsText(record.message, "value not found")
            && ContainsText(record.message, "tag=missing_action_scalar")
            && ContainsText(record.message, "key=not_provided");
    }));
    anet::MetricsLogger::Reset();
}

TEST_CASE("Base ActionInfo exposes lane actions without scalar aggregation", "[rfd0094][action_info_lane]")
{
    const rl::BatchActionInfo discrete(torch::tensor({1, 2}, torch::kInt64));
    const anet::Module& module = discrete;
    CHECK(module.GetScalar("action", 0) == 1.0f);
    CHECK(module.GetScalar("action", 1) == 2.0f);
    CHECK_FALSE(module.GetScalar("action", -1));
    CHECK_FALSE(module.GetScalar("unknown", 0));
    const rl::BatchActionInfo continuous(torch::tensor({{0.25f, -0.5f}, {0.75f, 0.5f}}));
    CHECK(continuous.GetScalar("action.[1]", 0) == -0.5f);
    CHECK(continuous.GetScalar("action.[0]", 1) == 0.75f);
    CHECK_FALSE(continuous.GetScalar("action.[0]", -1));
    // scalarの問い合わせはlaneの共通値を作らず、厳密な次元検証はlane指定時だけ行う。
    CHECK_FALSE(continuous.GetScalar("action.[x]", -1));
    CHECK_THROWS(continuous.GetScalar("action", 0));
    CHECK_THROWS(discrete.GetScalar("action", 2));
    const std::string key = GENERATE("action.[0x]", "action.[x]", "action.[-1]", "action.[0",
        "action.[2147483648]", "action.[]", "action.[0]junk", "action.[2]");
    CHECK_THROWS_WITH(continuous.GetScalar(key, 0), Catch::Matchers::ContainsSubstring("expected=action.[integer dimension]"));
}

TEST_CASE("ObserverFactory reads entire numeric scalar and graph attributes", "[rfd0206][metric_numbers]")
{
    static constexpr char kIntervalAttribute[] = "interval";
    static constexpr char kEpisodeIntervalAttribute[] = "episode_interval";
    static constexpr char kStepIntervalAttribute[] = "step_interval";
    static constexpr char kEpsIntervalAttribute[] = "eps_interval";
    static constexpr char kEmaAlphaAttribute[] = "ema_alpha";
    static constexpr char kClipAttribute[] = "clip";

    SECTION("scalar")
    {
        constexpr char kConfigKey[] = "metrics.scalar.[test]";
        const auto input = GENERATE(Catch::Generators::table<std::string, std::string, std::string>({
            {kIntervalAttribute, "1O0", "integer"}, {kIntervalAttribute, "2.5", "integer"},
            {kIntervalAttribute, "99999999999", "integer"}, {kEmaAlphaAttribute, "0.1x", "number"},
            {kClipAttribute, "abc", "number"}, {kIntervalAttribute, "", "integer"},
            {kIntervalAttribute, "1:2", "integer"}, {kIntervalAttribute, ":1", "integer"}}));
        const auto& [attribute, value, expected] = input;
        CAPTURE(attribute, value);
        const auto definition = "reward $env " + attribute + ":" + value;
        anet::ConfigData config;
        config.Set(kConfigKey, definition);
        CHECK_THROWS_WITH(rl::ObserverFactory(config), Catch::Matchers::ContainsSubstring(kConfigKey)
            && Catch::Matchers::ContainsSubstring("config_value=" + definition)
            && Catch::Matchers::ContainsSubstring("attr_key=" + attribute + " attr_val=" + value + " expected=" + expected));
    }

    SECTION("graph")
    {
        constexpr char kConfigKey[] = "metrics.graph.[test]";
        const auto input = GENERATE(Catch::Generators::table<std::string, std::string>({
            {kIntervalAttribute, "1O0"}, {kEpisodeIntervalAttribute, "x"}, {kIntervalAttribute, ""},
            {kEpisodeIntervalAttribute, "1:2"}, {kIntervalAttribute, ":1"}}));
        const auto& [attribute, value] = input;
        CAPTURE(attribute, value);
        const auto definition = "key:network " + attribute + ":" + value;
        anet::ConfigData config;
        config.Set(kConfigKey, definition);
        CHECK_THROWS_WITH(rl::ObserverFactory(config), Catch::Matchers::ContainsSubstring(kConfigKey)
            && Catch::Matchers::ContainsSubstring("config_value=" + definition)
            && Catch::Matchers::ContainsSubstring("attr_key=" + attribute + " attr_val=" + value + " expected=integer"));
    }

    SECTION("complete numeric values")
    {
        anet::ConfigData config;
        const std::string scalar_prefix = std::string("reward $env ") + kIntervalAttribute;
        const std::string alpha_attribute = std::string(" ") + kEmaAlphaAttribute;
        const std::string clip_attribute = std::string(" ") + kClipAttribute + ":1";
        config.Set("metrics.scalar.[test]", scalar_prefix + ":100" + alpha_attribute + ":0.01" + clip_attribute);
        config.Set("metrics.scalar.[signed]", scalar_prefix + "\t:+100" + alpha_attribute + ":1e-2" + clip_attribute);
        config.Set("metrics.graph.[test]", std::string("key:network ") + kStepIntervalAttribute
            + "\t:+100 " + kEpsIntervalAttribute + ":10");
        rl::ObserverFactory factory(config);
        const auto definitions = factory.GetScalarMetricDefs();
        REQUIRE(definitions.size() == 2);
        for (const auto& definition : definitions) {
            CHECK(definition.interval == 100);
            CHECK(definition.ema_alpha == Catch::Approx(0.01));
            REQUIRE(definition.clip.has_value());
            CHECK(*definition.clip == Catch::Approx(1.0));
        }
    }
}

TEST_CASE("BatchActionInfo reuses the implicit CUDA device", "[rfd0206][action_device]")
{
    if (!torch::cuda::is_available()) SKIP("CUDA is unavailable");

    const auto actions = torch::tensor({1, 2}, torch::kInt64);
    const rl::BatchActionInfo info(actions);
    const torch::Device cuda(torch::kCUDA);
    const torch::Device cuda0(torch::kCUDA, 0);
    const auto first = info.GetAction(cuda);
    CHECK(first.device() == cuda0);
    CHECK(torch::equal(first.cpu(), actions));
    CHECK(torch::equal(info.GetAction(cuda), first));
    CHECK(torch::equal(info.GetAction(cuda0), first));
}
