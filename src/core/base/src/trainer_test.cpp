#include "anet/test/catch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "anet/agent.hpp"
#include "anet/env.hpp"
#include "anet/init.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/observers.hpp"
#include "anet/test/util.hpp"
#include "anet/trainer.hpp"
#include "anet/metrics.hpp"
#include "anet/gui.hpp"
#include "nn_impl.hpp"

TEST_CASE("Pane open state survives temporary maximize hiding", "[gui][rfd0094][pane_open]")
{
    wxWindow window;
    wxAuiPaneInfo pane;
    pane.Window(&window).Show();
    CHECK(anet::rl::gui::IsPaneOpen(pane, false));
    pane.Hide();
    CHECK_FALSE(anet::rl::gui::IsPaneOpen(pane, false));
    // 最大化で隠されたdock paneは、退避した開閉状態で判定する。
    pane.SetFlag(wxAuiPaneInfo::savedHiddenState, false);
    CHECK(anet::rl::gui::IsPaneOpen(pane, true));
    // 明示的な開閉を退避状態にも反映すれば、復元後も一致する。
    for (const bool closed : {true, false}) {
        pane.SetFlag(wxAuiPaneInfo::savedHiddenState, closed);
        CHECK(anet::rl::gui::IsPaneOpen(pane, true) == !closed);
        pane.Show(!pane.HasFlag(wxAuiPaneInfo::savedHiddenState));
        CHECK(anet::rl::gui::IsPaneOpen(pane, false) == !closed);
        pane.Hide();
    }
    pane.Float();
    CHECK_FALSE(anet::rl::gui::IsPaneOpen(pane, true));
    pane.Dock().ToolbarPane().Hide();
    CHECK_FALSE(anet::rl::gui::IsPaneOpen(pane, true));
    CHECK_FALSE(anet::rl::gui::IsPaneOpen(wxAuiPaneInfo(), true));
}

constexpr char kLeftActionLabel[] = "left";
constexpr char kRightActionLabel[] = "right";
constexpr char kForcedActionsKey[] = "forced";
constexpr char kEvalActorKey[] = "eval";

constexpr char kRfd0170TraceInput[] = "nn_trace/main/00_Input";

namespace {

namespace rl = anet::rl;

bool ContainsText(const std::string& text, const std::string& pattern)
{
    return text.find(pattern) != std::string::npos;
}

std::string ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream ifs(path);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

torch::Tensor BoolTensor(const std::vector<bool>& values)
{
    auto tensor = torch::empty({ static_cast<int64_t>(values.size()) }, torch::TensorOptions().dtype(torch::kBool));
    for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
        tensor[i].fill_(values[static_cast<size_t>(i)]);
    }
    return tensor;
}

anet::TensorDict MakeObs(int64_t num_envs)
{
    return anet::TensorDict{ { rl::ObsKeys::kVector, torch::zeros({ num_envs, 1 }, torch::kFloat32) } };
}

rl::BatchState MakeState(int64_t num_envs)
{
    const std::vector<bool> flags(static_cast<size_t>(num_envs), false);
    return rl::BatchState{ MakeObs(num_envs), BoolTensor(flags), BoolTensor(flags), BoolTensor(flags) };
}

rl::BatchState MakeResetState(int64_t num_envs)
{
    const std::vector<bool> flags(static_cast<size_t>(num_envs), false);
    const std::vector<bool> starts(static_cast<size_t>(num_envs), true);
    return rl::BatchState{ MakeObs(num_envs), BoolTensor(flags), BoolTensor(flags), BoolTensor(starts) };
}

rl::EnvSpec MakeEnvSpec()
{
    anet::TensorSpec vector_spec;
    vector_spec.type = anet::SpaceType::Vector;
    vector_spec.shape = { 1 };
    vector_spec.dtype = torch::kFloat32;

    rl::EnvSpec spec;
    spec.state_spec.obs_spec[rl::ObsKeys::kVector] = vector_spec;
    spec.action_spec.is_discrete = true;
    spec.action_spec.value_labels = { "noop" };
    spec.reward_range = { -1.0f, 1.0f };
    return spec;
}

rl::MakeActionOptions ForceFirstLane(int64_t action, bool nn_trace = false)
{
    return {.nn_trace = nn_trace, .forced_actions = rl::ForcedActions::ByLane(0, action)};
}

class ThrowingRunner final : public rl::Runner {
public:
    rl::StepCounts DoStep(const anet::rl::MakeActionOptions& options = {}) override
    {
        throw std::runtime_error("runner failure");
    }

    rl::StepCounts DoUpdateFrame(int, ControlFunction, ControlFunction, const anet::rl::MakeActionOptions& options = {}) override
    {
        throw std::runtime_error("runner failure");
    }

    rl::RunnerStatus GetStatus() const override { return rl::RunnerStatus::RUNNING; }
    void Shutdown() override {}
    rl::StepCounts GetCounts() const override { return {}; }
    const std::string& GetName() const override { return name_; }
    std::shared_ptr<rl::BatchEnv> GetBatchEnv() const override { return nullptr; }
    std::shared_ptr<rl::Agent> GetAgent() const override { return nullptr; }
    std::shared_ptr<rl::Actor> GetActor() const override { return nullptr; }
    std::shared_ptr<rl::Notifier> GetNotifier() const override { return nullptr; }
public:
    std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t) const override { return std::nullopt; }
private:
    std::string name_ = "ThrowingRunner";
};

class TestResetResult final : public rl::BatchResetResult {
public:
    explicit TestResetResult(int64_t num_envs)
        : rl::BatchResetResult(MakeResetState(num_envs))
        , num_envs_(num_envs)
    {
    }
    std::vector<rl::AuxData> GetAuxDataList(int env_index = -1) const override
    {
        if (env_index >= 0) return { rl::AuxData{} };
        return std::vector<rl::AuxData>(static_cast<size_t>(num_envs_));
    }
private:
    int64_t num_envs_ = 0;
};

class TestStepResult final : public rl::BatchStepResult {
public:
    explicit TestStepResult(int64_t num_envs)
        : rl::BatchStepResult(
            torch::zeros({ num_envs }, torch::kFloat32),
            MakeState(num_envs),
            MakeState(num_envs),
            static_cast<uint32_t>(num_envs),
            0)
        , num_envs_(num_envs)
    {
    }
    std::vector<rl::AuxData> GetAuxDataList(int env_index = -1) const override
    {
        if (env_index >= 0) return { rl::AuxData{} };
        return std::vector<rl::AuxData>(static_cast<size_t>(num_envs_));
    }
private:
    int64_t num_envs_ = 0;
};

class TestBatchEnv final : public rl::BatchEnvBase {
public:
    TestBatchEnv(
        const std::string& name,
        int num_envs,
        torch::Device device,
        rl::RunMode run_mode = rl::RunMode::Train,
        rl::EpisodeScope episode_scope = rl::EpisodeScope::PER_LANE)
        : rl::BatchEnvBase(name, num_envs, run_mode)
        , batch_spec_{
            .num_envs = num_envs,
            .num_threads = 1,
            .episode_scope = episode_scope,
        }
        , device_(std::move(device))
    {
    }
    rl::EnvSpec GetSpec() const override { ++spec_read_count; return spec; }
public:
    // 公開Runner経路で、拒否した入力の副作用と仕様の再取得を観測する。
    rl::EnvSpec spec = MakeEnvSpec();
    mutable int spec_read_count = 0;
    int reset_count = 0;
    torch::Tensor reset_mask;
    std::vector<int64_t> actions;
    torch::Tensor last_actions;
public:
    rl::BatchEnvSpec GetBatchSpec() const override { return batch_spec_; }
    torch::Device GetDevice() const override { return device_; }

    std::shared_ptr<const rl::BatchResetResult> Reset() override
    {
        ++reset_count;
        auto reset = std::make_shared<TestResetResult>(batch_spec_.num_envs);
        if (reset_mask.defined()) reset->state.obs.Set(rl::ObsKeys::kActionMask, reset_mask);
        return reset;
    }

    std::shared_ptr<const rl::BatchStepResult> Step(std::shared_ptr<rl::BatchActionInfo> action_info) override
    {
        last_actions = action_info->GetAction().clone();
        actions.push_back(action_info->GetAction()[0].item<int64_t>());
        return std::make_shared<TestStepResult>(batch_spec_.num_envs);
    }
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override { return std::nullopt; }
private:
    rl::BatchEnvSpec batch_spec_;
    torch::Device device_;
};

class TestActor final : public rl::Actor {
public:
    explicit TestActor(int64_t num_envs, int64_t num_actions)
        : num_envs_(num_envs)
        , num_actions_(num_actions)
    {
    }

    bool fail = false;
    std::shared_ptr<rl::BatchActionInfo> MakeAction(const rl::StepCounts& counts, const rl::BatchState& state, const anet::rl::MakeActionOptions& options = {}) const override
    {
        if (fail) throw std::runtime_error("probe failure");
        // 次の判断へ渡された観測を公開経路の試験で確かめる。
        observed_states_.push_back(state.obs.At(rl::ObsKeys::kVector)[0][0].item<float>());
        last_counts_ = counts;
        auto payload = torch::arange(
            1, num_envs_ * 3 + 1, torch::TensorOptions().dtype(torch::kFloat32)).reshape({ num_envs_, 3 });
        rl::AuxData aux;
        if (options.nn_trace) aux[kRfd0170TraceInput] = torch::ones({1, 1});
        auto actions = torch::zeros({ num_envs_ }, torch::kInt64);
        if (options.forced_actions) actions = options.forced_actions->Apply(actions, num_actions_);
        return std::make_shared<rl::BatchActionInfo>(
            std::move(actions),
            anet::TensorDict{},
            std::move(aux),
            rl::ReplayInitialPriorityHint(std::move(payload)));
    }

    void Sync() override { ++sync_count_; }

    int GetSyncCount() const { return sync_count_; }
    rl::StepCounts GetLastCounts() const { return last_counts_; }
    const std::vector<float>& GetObservedStates() const { return observed_states_; }
private:
    int64_t num_envs_ = 1;
    int64_t num_actions_;
    int sync_count_ = 0;
    mutable rl::StepCounts last_counts_;
    mutable std::vector<float> observed_states_;
};

class HintRecordingReplayBuffer final : public rl::ReplayBuffer {
public:
    rl::SamplingHistoryProbeResult ProbeSamplingHistory(
        const rl::SamplingHistoryProbeRequest&, anet::RandomGenerator*, std::span<const float> gammas) const override { return {}; }
    void Push(const rl::BatchExperience& batch_exp, std::span<const float> gammas) override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& hint = batch_exp.action->GetReplayInitialPriorityHint();
        if (hint.has_value()) {
            payload_ = hint->GetPayload().clone();
        }
        ++push_count_;
    }

    void Sample(rl::ExperienceSamples&, int64_t, float, std::span<const float> gammas) const override {}
    bool SampleUniqueUniform(
        rl::ExperienceSamples&, int64_t, anet::RandomGenerator&, std::span<const float>) const override { return false; }
    const anet::TensorSpecMap& GetSampleObsSpecs() const override { return sample_obs_specs; }
    int64_t Size() const override { return 0; }
    rl::ReplayPriorityUpdateResult UpdatePriorities(
        const std::vector<int64_t>&, const std::vector<float>&) override
    {
        return {};
    }
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t = -1) const override
    {
        return std::nullopt;
    }
public:
    torch::Tensor GetPayload() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return payload_.defined() ? payload_.clone() : torch::Tensor();
    }
    int GetPushCount() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return push_count_;
    }
public:
    anet::TensorSpecMap sample_obs_specs;
private:
    mutable std::mutex mutex_;
    torch::Tensor payload_;
    int push_count_ = 0;
};

/// LEARNイベントの発火は件数だけで決まるので、値を持たない最小の結果で足りる。
class TestBatchUpdateResult final : public rl::BatchUpdateResult {
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override
    {
        return std::nullopt;
    }
};

class TestLearner final : public rl::Learner {
public:
    TestLearner(std::shared_ptr<rl::ReplayBuffer> replay_buffer, int result_count, bool fail = false)
        : replay_buffer_(std::move(replay_buffer))
        , result_count_(result_count), fail_(fail)
    {
    }
    rl::BatchUpdateResultList UpdateFromBatch(
        const rl::StepCounts&, const rl::BatchExperience& batch_exp) override
    {
        if (fail_) throw std::runtime_error("last learner failure");
        replay_buffer_->Push(batch_exp, std::array{0.99f});
        rl::BatchUpdateResultList results;
        for (int i = 0; i < result_count_; ++i) {
            results.push_back(std::make_shared<TestBatchUpdateResult>());
        }
        return results;
    }
private:
    std::shared_ptr<rl::ReplayBuffer> replay_buffer_;
    int result_count_ = 0;
    bool fail_ = false;
};

class TestAgent final : public rl::Agent {
public:
    explicit TestAgent(torch::Device device)
        : device_(std::move(device))
        , replay_buffer_(std::make_shared<HintRecordingReplayBuffer>())
    {
    }

    std::shared_ptr<rl::Actor> CreateActor(const rl::ActorRequest& request) const override
    {
        const auto& batch_env_spec = request.batch_env_spec;
        last_actor_key_ = request.actor_key;
        requests_.push_back(request);
        last_actor_ = std::make_shared<TestActor>(batch_env_spec.num_envs, request.env_spec.action_spec.GetNumActions());
        last_actor_->fail = fail_actor;
        return last_actor_;
    }

    bool fail_actor = false;
    const std::string& GetLastActorKey() const { return last_actor_key_; }
    const std::vector<rl::ActorRequest>& GetRequests() const { return requests_; }

    std::shared_ptr<const TestActor> GetLastActor() const { return last_actor_; }

    std::shared_ptr<rl::Learner> CreateLearner() override
    {
        return std::make_shared<TestLearner>(replay_buffer_, learner_result_count_, learner_fail_);
    }

    void SetLearnerResultCount(int count) { learner_result_count_ = count; }
    void SetLearnerFailure(bool fail) { learner_fail_ = fail; }

    std::shared_ptr<const HintRecordingReplayBuffer> GetReplayBuffer() const { return replay_buffer_; }

    torch::Device GetDevice() const override { return device_; }
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override { return std::nullopt; }
private:
    torch::Device device_;
    mutable std::string last_actor_key_;
    mutable std::vector<rl::ActorRequest> requests_;
    mutable std::shared_ptr<TestActor> last_actor_;
    std::shared_ptr<HintRecordingReplayBuffer> replay_buffer_;
    int learner_result_count_ = 0;
    bool learner_fail_ = false;
};

// 通知時点のEnvと、次の判断へ渡す観測を同じ値で見分ける。
class NotificationSingleEnv final : public rl::SingleDiscreteEnvBase {
public:
    explicit NotificationSingleEnv(const std::string& name)
        : rl::SingleDiscreteEnvBase(name) {}

    rl::EnvSpec GetSpec() const override { return MakeEnvSpec(); }
    std::shared_ptr<const rl::SingleResetResult> Reset() override
    {
        // 新しいエピソードは0、終端の遷移は1とする。
        value_ = 0.0f;
        return std::make_shared<rl::SingleResetResult>(State(true, false));
    }
    std::shared_ptr<const rl::SingleStepResult> Step(int64_t) override
    {
        value_ = 1.0f;
        class Result final : public rl::SingleStepResult {
        public:
            explicit Result(rl::SingleState state) : SingleStepResult(1.0f, std::move(state)) {}
        public:
            std::optional<float> GetScalar(const std::string& key) const override
            { return key == "value" ? std::optional(1.0f) : std::nullopt; }
        };
        return std::make_shared<Result>(State(false, true));
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t) const override
    {
        return key == "value" ? std::optional(value_) : std::nullopt;
    }
    std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t) const override
    {
        if (key == "value") return torch::tensor({value_});
        return std::nullopt;
    }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t) const override { return std::nullopt; }
private:
    rl::SingleState State(bool start, bool done) const
    {
        return rl::SingleState{
            .obs = {rl::ObsKeys::kVector, torch::tensor({value_})},
            .done = done, .truncated = false, .episode_start = start};
    }
private:
    float value_ = 0.0f;
};

class NotificationSingleEnvFactory final : public rl::SingleDiscreteEnvFactory {
public:
    std::shared_ptr<rl::SingleDiscreteEnv> CreateSingleEnv(
        const anet::ConfigData&, const torch::Device&, const std::string& name,
        std::optional<anet::seed_t>, rl::RunMode, const std::string&) override
    {
        return std::make_shared<NotificationSingleEnv>(name);
    }
    std::string GetTargetEnvClassId() const override { return "NotificationSingleEnv"; }
};

class NotificationEpisodeObserver final : public rl::EpisodeEndObserver {
public:
    void OnEpisodeEnd(const rl::EpisodeEndEvent& event) override
    {
        // 完了の通知自身からEnvの今の値を読む。
        values.push_back(*event.step_result->GetScalar("value", event.env_index));
        tensors.push_back(event.step_result->next_state.obs.At(rl::ObsKeys::kVector).item<float>());
    }
    std::string ToString() const override { return "NotificationEpisodeObserver"; }
public:
    std::vector<float> values;
    std::vector<float> tensors;
};

class RunManagerTestSingleEnv final : public rl::SingleDiscreteEnvBase {
public:
    explicit RunManagerTestSingleEnv(
        const std::string& name,
        rl::RunMode run_mode = rl::RunMode::Train,
        std::optional<anet::ConfigData> config_data = std::nullopt)
        : rl::SingleDiscreteEnvBase(name, run_mode, std::move(config_data))
    {
    }

    rl::EnvSpec GetSpec() const override { return MakeEnvSpec(); }

    std::shared_ptr<const rl::SingleResetResult> Reset() override
    {
        return std::make_shared<rl::SingleResetResult>(rl::SingleState{
            .obs = { rl::ObsKeys::kVector, torch::zeros({ 1 }, torch::kFloat32) },
            .done = false,
            .truncated = false,
            .episode_start = true,
        });
    }

    std::shared_ptr<const rl::SingleStepResult> Step(int64_t) override
    {
        return std::make_shared<rl::SingleStepResult>(0.0f, rl::SingleState{
            .obs = { rl::ObsKeys::kVector, torch::zeros({ 1 }, torch::kFloat32) },
            .done = false,
            .truncated = false,
            .episode_start = false,
        });
    }
public:
    std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t) const override
    {
        return std::nullopt;
    }
};

struct RunManagerEnvFactoryState {
    int creation_count = 0;
    std::optional<std::string> failing_name;
    std::vector<std::string> config_prefixes;
};

class RunManagerTestEnvFactory final : public rl::SingleDiscreteEnvFactory {
public:
    explicit RunManagerTestEnvFactory(std::shared_ptr<RunManagerEnvFactoryState> state)
        : state_(std::move(state))
    {
    }

    void ValidateConfig(const anet::ConfigData& data, rl::RunMode, const std::string& prefix) const override
    {
        (void)Config(data, prefix);
    }

    std::shared_ptr<rl::SingleDiscreteEnv> CreateSingleEnv(
        const anet::ConfigData& data, const torch::Device&, const std::string& name,
        std::optional<anet::seed_t>, rl::RunMode run_mode, const std::string& config_prefix) override
    {
        const Config config(data, config_prefix);
        ++state_->creation_count;
        state_->config_prefixes.push_back(config_prefix);
        if (state_->failing_name == name) {
            throw std::runtime_error("Requested RunManager test Env failure: " + name);
        }
        anet::ConfigData config_snapshot;
        config_snapshot.Set("RunManagerNameTestEnv.value", config.value);
        return std::make_shared<RunManagerTestSingleEnv>(name, run_mode, config_snapshot);
    }

    std::string GetTargetEnvClassId() const override { return "RunManagerNameTestEnv"; }
private:
    struct Config final : anet::Config {
        int value = 1;
        Config(const anet::ConfigData& data, const std::string& prefix)
            : anet::Config(data, "RunManagerNameTestEnv", prefix)
        {
            ANET_READ_CONFIG(data, value);
        }
    };
private:
    std::shared_ptr<RunManagerEnvFactoryState> state_;
};

class RunManagerSharedBatchEnvFactory final : public rl::BatchEnvFactory {
public:
    std::shared_ptr<rl::BatchEnv> CreateBatchEnv(
        const anet::ConfigData&,
        const torch::Device& device,
        const std::string& name,
        std::optional<anet::seed_t>,
        int num_envs,
        rl::RunMode run_mode,
        const std::string&) override
    {
        const auto episode_scope = run_mode == rl::RunMode::Train
            ? rl::EpisodeScope::PER_LANE : rl::EpisodeScope::SHARED;
        return std::make_shared<TestBatchEnv>(
            name, num_envs, device, run_mode, episode_scope);
    }
    std::string GetTargetEnvClassId() const override
    {
        return "RunManagerSharedBatchEnv";
    }
};

class RunManagerTestAgentFactory final : public rl::AgentFactory {
public:
    std::shared_ptr<rl::Agent> CreateAgent(
        const rl::EnvSpec&, const rl::BatchEnvSpec&, const torch::Device& device,
        const anet::ConfigData&, std::shared_ptr<rl::Notifier>, std::optional<anet::seed_t>) const override
    {
        return std::make_shared<TestAgent>(device);
    }
    std::string GetTargetAgentClassId() const override { return "RunManagerNameTestAgent"; }
};

class RunManagerNoopMetricsBackend final : public anet::IBackend {
public:
    void Open(const std::filesystem::path&, const std::string&) override {}
    void WriteJsonl(const anet::json&) override {}
    void Flush() override {}
};

class ScopedRunManagerMetricsLogger final {
public:
    ScopedRunManagerMetricsLogger()
    {
        anet::MetricsLogger::Reset();
        anet::MetricsLoggerConfig logger_config;
        logger_config.run_name_tmpl = "run_manager_env_name_test";
        anet::MetricsLogger::Init(
            std::make_unique<RunManagerNoopMetricsBackend>(), logger_config, "C:/tmp");
    }
    ~ScopedRunManagerMetricsLogger()
    {
        anet::MetricsLogger::Reset();
    }
};

anet::ConfigData MakeRunManagerNameTestConfig(bool include_device_settings = true)
{
    anet::ConfigData config;
    config.Set("env.class_id", "RunManagerNameTestEnv");
    config.Set("env.worker_type", "1");
    config.Set("agent.class_id", "RunManagerNameTestAgent");
    if (include_device_settings) {
        config.Set("env.device", "cpu");
        config.Set("agent.device", "cpu");
        config.Set("run.eval_device", "cpu");
    }
    config.Set("run.seed", "123");
    config.Set("run.train.num_envs", "1");
    config.Set("run.train.runner_type", "serial");
    config.Set("run.eval.[panel].run_mode", "eval");
    return config;
}

std::shared_ptr<RunManagerEnvFactoryState> RegisterRunManagerNameTestFactories()
{
    static auto state = std::make_shared<RunManagerEnvFactoryState>();
    static std::once_flag register_once;
    std::call_once(register_once, [&] {
        rl::EnvRepository::Instance().Regist(std::make_shared<RunManagerTestEnvFactory>(state));
        rl::EnvRepository::Instance().Regist(std::make_shared<RunManagerSharedBatchEnvFactory>());
        rl::AgentRepository::Instance().Register(std::make_shared<RunManagerTestAgentFactory>());
    });
    state->creation_count = 0;
    state->failing_name.reset();
    state->config_prefixes.clear();
    return state;
}

} // namespace

TEST_CASE("RFD0070 records adopted devices in owner JSON without changing configuration", "[device][rfd0070]")
{
    // 指定値と実効deviceの記録をRunManagerの公開生成経路から確認する。
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "rfd0070-device";
    anet::MetricsLogger::Reset();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "device_test";
    anet::MetricsLogger::Init(std::make_unique<RunManagerNoopMetricsBackend>(), logger_config, root);
    struct LoggerReset { ~LoggerReset() { anet::MetricsLogger::Reset(); } } logger_reset;

    RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig(false);
    config.Set("run.eval_device", "auto");
    anet::rl::InitRL(anet::rl::BackendConfig(config), config);
    anet::MetricsLogger::Instance()->Log("config_data", config.ToJson());
    anet::MetricsLogger::Instance()->Log("config_data", config);
    auto manager = std::make_shared<rl::RunManager>(config);
    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);

    const auto run_dir = root / "runs" / "device_test";
    const auto read_json = [&](const char* name) {
        std::ifstream input(run_dir / "json" / name);
        REQUIRE(input.good());
        return anet::json::parse(input).at("data");
    };
    const auto config_dump = read_json("config_data.json");
    CHECK(config_dump.at("run.eval_device") == "auto");
    CHECK_FALSE(config_dump.contains("agent.device"));
    CHECK_FALSE(config_dump.contains("env.device"));
    CHECK(ContainsText(ReadTextFile(run_dir / "config" / "config_data.txt"), "run.eval_device = auto"));
    CHECK(ContainsText(ReadTextFile(run_dir / "config" / "run.txt"), "run.eval_device = auto"));
    const auto run = read_json("run.json");
    CHECK(run.at("eval_device") == "auto");
    CHECK(run.at("effective_eval_device") == (torch::cuda::is_available() ? "cuda" : "cpu"));
    CHECK(read_json("env.json").at("device") == "cpu");
    CHECK(read_json("env.json").at("effective_device") == "cpu");
    CHECK(read_json("agent.json").at("device") == "auto");
    CHECK(read_json("agent.json").at("effective_device") == (torch::cuda::is_available() ? "cuda" : "cpu"));
}

TEST_CASE("Serial runner carries terminal results after the Env has automatically reset", "[trainer][rfd0097]")
{
    // 実際の逐次BatchEnvを通し、終端の通知がリセット前に届くことを確かめる。
    auto env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(
        anet::ConfigData{}, std::make_shared<NotificationSingleEnvFactory>(),
        "notification", 1, torch::Device(torch::kCPU), 1);
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    auto episodes = std::make_shared<NotificationEpisodeObserver>();
    notifier->Attach(episodes);
    std::vector<float> train_values;
    std::vector<float> train_tensors;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        train_values.push_back(*event.step_result->GetScalar("value", 0));
        CHECK(*event.env->GetScalar("mean.value") == 0.0f);
        train_tensors.push_back(event.step_result->next_state.obs.At(rl::ObsKeys::kVector).item<float>());
        CHECK(event.step_result->next_state.obs.At(rl::ObsKeys::kVector).item<float>() == 1.0f);
    }));
    auto runner = std::make_shared<rl::SerialTrainRunner>(env, agent, notifier, rl::ActorRequest{
        .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 1, .actor_key = "train"});
    runner->DoStep();
    runner->DoStep();
    runner->Shutdown();

    // 通知では終端の1を読み、次の行動の入力は新しいエピソードの0になる。
    CHECK(train_values == std::vector<float>{1.0f, 1.0f});
    CHECK(train_tensors == std::vector<float>{1.0f, 1.0f});
    CHECK(episodes->values == std::vector<float>{1.0f, 1.0f});
    CHECK(episodes->tensors == std::vector<float>{1.0f, 1.0f});
    CHECK(agent->GetLastActor()->GetObservedStates() == std::vector<float>{0.0f, 0.0f});
}

TEST_CASE("TrainRunner delegates clone policy to Agent", "[trainer][actor]")
{
    auto env = std::make_shared<TestBatchEnv>("serial-train", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));

    auto runner = std::make_shared<rl::SerialTrainRunner>(env, agent, nullptr, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"});

    CHECK_FALSE(agent->GetLastActorKey().empty());
}

TEST_CASE("PipelineTrainRunner does not force actor synchronization every step", "[trainer][actor][pipeline]")
{
    auto env = std::make_shared<TestBatchEnv>("pipeline-train", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    auto runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"});

    runner->DoStep();

    REQUIRE(agent->GetLastActor());
    CHECK(agent->GetLastActor()->GetSyncCount() == 0);
    runner->Shutdown();
}

TEST_CASE("Train runners preserve opaque K3 replay priority hints to the replay boundary", "[trainer][replay_hint]")
{
    auto run_and_get_payload = [](bool pipeline) {
        auto env = std::make_shared<TestBatchEnv>("replay-hint", 2, torch::Device(torch::kCPU));
        auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
        auto notifier = std::make_shared<rl::Notifier>();

        if (pipeline) {
            auto runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"});
            // 1step目の経験を保存し、2step目で非同期Learnerへ渡す。
            runner->DoStep();
            runner->DoStep();
            runner->Shutdown();
        } else {
            auto runner = std::make_shared<rl::SerialTrainRunner>(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"});
            runner->DoStep();
            runner->Shutdown();
        }

        REQUIRE(agent->GetReplayBuffer()->GetPushCount() == 1);
        return agent->GetReplayBuffer()->GetPayload();
    };

    const auto expected = torch::tensor({ { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f } });

    SECTION("Serial")
    {
        auto payload = run_and_get_payload(false);
        REQUIRE(payload.defined());
        CHECK(torch::equal(payload, expected));
    }

    SECTION("Pipeline")
    {
        auto payload = run_and_get_payload(true);
        REQUIRE(payload.defined());
        CHECK(torch::equal(payload, expected));
    }
}

TEST_CASE("Notifier calls observers in registration order when one detaches itself", "[notifier][contract]")
{
    rl::Notifier notifier;
    const rl::BatchExperience experience;
    const rl::TrainEvent event{{experience, {}, {}, {}, {}}, {}, {}, {}};
    std::vector<int> calls;
    std::shared_ptr<rl::TrainObserver> first;
    first = notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
        calls.push_back(1);
        notifier.Detach(first);
    });
    notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
        calls.push_back(2);
    });

    notifier.Notify(event);
    CHECK(calls == std::vector<int>{1, 2});
    notifier.Notify(event);
    CHECK(calls == std::vector<int>{1, 2, 2});
}

TEST_CASE("Notifier calls a newly attached observer from the next notification", "[notifier][contract]")
{
    rl::Notifier notifier;
    const rl::BatchExperience experience;
    const rl::TrainEvent event{{experience, {}, {}, {}, {}}, {}, {}, {}};
    int added_calls = 0;
    const auto original = notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
        notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
            ++added_calls;
        });
    });

    notifier.Notify(event);
    CHECK(added_calls == 0);
    notifier.Detach(original);
    notifier.Notify(event);
    CHECK(added_calls == 1);
}

TEST_CASE("Notifier keeps a detached observer alive through the current notification", "[notifier][contract]")
{
    rl::Notifier notifier;
    const rl::BatchExperience experience;
    const rl::TrainEvent event{{experience, {}, {}, {}, {}}, {}, {}, {}};
    std::latch entered(1);
    std::latch detached(1);
    std::latch entered_next(1);
    std::latch inspected(1);
    bool completed = false;
    auto observer = notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
        entered.count_down();
        detached.wait();
        completed = true;
    });
    const std::weak_ptr weak = observer;
    notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
        entered_next.count_down();
        inspected.wait();
    });
    std::jthread notifying([&] { notifier.Notify(event); });

    entered.wait();
    auto detach = std::async(std::launch::async, [&, observer = std::move(observer)]() mutable {
        notifier.Detach(observer);
        observer.reset();
    });
    const bool detached_during_callback =
        detach.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    const bool alive_during_callback = !weak.expired();
    detached.count_down();
    entered_next.wait();
    const bool alive_after_callback = !weak.expired();
    inspected.count_down();
    notifying.join();
    detach.get();

    CHECK(detached_during_callback);
    CHECK(alive_during_callback);
    CHECK(completed);
    CHECK(alive_after_callback);
    CHECK(weak.expired());
}

template<class Observer, class Event>
static void CheckConcurrentNotifier(const Event& event, int num_notifications)
{
    rl::Notifier notifier;
    std::barrier start(3);
    int calls = 0;
    notifier.Attach<Observer>([&](const Event&) { ++calls; });
    const auto update_observers = [&] {
        start.arrive_and_wait();
        for (int i = 0; i < num_notifications; ++i) {
            const auto observer = notifier.Attach<Observer>([](const Event&) {});
            notifier.Detach(observer);
        }
    };
    std::jthread first(update_observers);
    std::jthread second(update_observers);
    start.arrive_and_wait();
    for (int i = 0; i < num_notifications; ++i) {
        notifier.Notify(event);
    }
    first.join();
    second.join();
    CHECK(calls == num_notifications);
}

static void CheckConcurrentTrainAndLearnNotifications(int num_notifications)
{
    const rl::BatchExperience experience;
    CheckConcurrentNotifier<rl::FunctionTrainObserver>(
        rl::TrainEvent{{experience, {}, {}, {}, {}}, {}, {}, {}}, num_notifications);
    CheckConcurrentNotifier<rl::FunctionLearnObserver>(
        rl::LearnEvent{{experience, {}, {}, {}, {}}}, num_notifications);
}

TEST_CASE("Notifier retains its permanent observers during concurrent registration", "[notifier][concurrency]")
{
    CheckConcurrentTrainAndLearnNotifications(2'000);
}

TEST_CASE("Notifier retains its permanent observers under sustained concurrent registration", "[.][notifier_stress]")
{
    CheckConcurrentTrainAndLearnNotifications(2'000'000);
}

TEST_CASE("A parent prepares experience only for children requesting this intake", "[trainer][rfd0236]")
{
    struct Child : rl::Learner {
        rl::BatchUpdateResultList UpdateFromBatch(const rl::StepCounts& step, const rl::BatchExperience& batch) override
        {
            received.push_back(batch);
            steps.push_back(step);
            return empty_first && received.size() == 1 ? rl::BatchUpdateResultList{} : results;
        }

        bool empty_first = false;
        std::vector<rl::BatchExperience> received;
        std::vector<rl::StepCounts> steps;
        rl::BatchUpdateResultList results{std::make_shared<TestBatchUpdateResult>()};
    };
    struct SelectiveChild final : Child {
        bool NeedsExperience(bool uses_results) const override
        {
            ++queries;
            if (fail) throw std::runtime_error("child query failed");
            CHECK(uses_results == expects_results);
            return needed || uses_results;
        }

        bool expects_results = false;
        bool needed = true;
        bool fail = false;
        mutable int queries = 0;
    };

    TestAgent agent(torch::kCPU);
    CHECK(agent.NeedsObservation("observation"));
    Child regular;
    CHECK(regular.NeedsExperience(false));
    CHECK(regular.NeedsExperience(true));
    SelectiveChild always;
    always.fail = true;
    SelectiveChild accumulating;
    SelectiveChild optional;
    accumulating.empty_first = true;
    optional.needed = false;
    std::vector<Child*> children{&regular, &accumulating, &optional, &always};
    SECTION("All needed") { optional.needed = true; }
    SECTION("None needed") {
        accumulating.needed = false;
        children = {&accumulating, &optional};
    }
    SECTION("Mixed and changing") {}
    SECTION("A query error is not permission to skip") {
        optional.fail = true;
        CHECK_THROWS_AS(static_cast<const rl::Learner&>(optional).NeedsExperience(false), std::runtime_error);
        return;
    }

    // 各回の比較元は全員分の経験を作る。使わない結果は比較に含めない。
    const bool none = !accumulating.needed;
    for (int round = 0; round < 2; ++round) {
        const auto intake = static_cast<rl::step_t>(round + 1);
        const rl::StepCounts step{.train_step = intake, .exp_step = 2 * intake};
        rl::BatchExperience parent;
        parent.reward = torch::tensor({1.f, 2.f}) + round;
        parent.state.active = torch::tensor({true, round == 0});
        const auto expected_reward = parent.reward.clone();
        const auto expected_active = parent.state.active.clone();
        optional.expects_results = round == 1 && !none;
        accumulating.expects_results = !none;
        rl::Notifier notifier;
        int notifications = 0;
        notifier.Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
            ++notifications;
            CHECK(torch::equal(event.experience.reward, expected_reward));
            CHECK(torch::equal(event.experience.state.active, expected_active));
        });
        const auto prepare = [&] {
            auto copy = parent;
            copy.reward = parent.reward.clone();
            copy.state.active = parent.state.active.clone();
            return copy;
        };
        rl::BatchUpdateResultList expected;
        rl::BatchUpdateResultList actual;
        int prepared = 0;
        int expected_count = 0;
        for (auto* child : children) {
            const bool uses_results = child == &optional ? optional.expects_results : !none;
            const bool required = uses_results || (child == &optional && optional.needed);
            const auto reference = prepare();
            if (required) {
                ++expected_count;
                if (uses_results && (child != &accumulating || round != 0))
                    expected.insert(expected.end(), child->results.begin(), child->results.end());
            }

            // 配布側は全 lane をまとめて 1 回問い合わせ、必要な子にだけ経験を用意する。
            const auto previous = child->received.size();
            if (child == &always || child->NeedsExperience(uses_results)) {
                if (child == &accumulating) CHECK(accumulating.queries == round + 1);
                if (child == &optional) CHECK(optional.queries == round + 1);
                ++prepared;
                const auto batch = prepare();
                const auto results = child->UpdateFromBatch(step, batch);
                if (uses_results) actual.insert(actual.end(), results.begin(), results.end());
            }
            REQUIRE(child->received.size() == previous + required);
            if (!required) continue;
            CHECK(torch::equal(child->received.back().reward, reference.reward));
            CHECK(torch::equal(child->received.back().state.active, reference.state.active));
            CHECK(child->steps.back().train_step == step.train_step);
            CHECK(child->steps.back().exp_step == step.exp_step);
        }
        CHECK(always.queries == 0);
        CHECK(prepared == expected_count);
        CHECK(accumulating.queries == round + 1);
        CHECK(optional.queries == round + 1);
        CHECK(actual == expected);
        notifier.Notify(rl::TrainEvent{{parent, {}, step, {}, actual}, {}, {}, {}});
        CHECK(notifications == 1);
    }
}

TEST_CASE("Train runners fire LearnEvent only for a non-empty update result list", "[trainer][learn_event]")
{
    // 評価は EpisodeEvalObserver::OnLearn からしか駆動されないため、update結果が空だと
    // 学習を止めたRunで評価が1回も走らない。learner.enabled=false が空listではなく
    // 1件返す設計の根拠になっている契約なので、両Runnerで固定する。
    const auto run_case = [](bool pipeline, int result_count) {
        auto env = std::make_shared<TestBatchEnv>("learn-event", 1, torch::Device(torch::kCPU));
        auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
        agent->SetLearnerResultCount(result_count);
        auto notifier = std::make_shared<rl::Notifier>();

        int learn_event_count = 0;
        int train_event_count = 0;
        const auto check_experience = [&](const rl::UpdateEvent& event) {
            CHECK(event.update_result_list.size() == static_cast<size_t>(result_count));
            CHECK(torch::equal(event.experience.reward, torch::zeros({1})));
            REQUIRE(event.experience.action);
        };
        notifier->Attach<rl::FunctionLearnObserver>([&](const rl::LearnEvent& event) {
            ++learn_event_count;
            check_experience(event);
        });
        notifier->Attach<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
            ++train_event_count;
            check_experience(event);
        });

        rl::StepCounts counts;
        if (pipeline) {
            auto runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"});
            // 1step目は前ステップの経験が無く、2step目で学習を投入し、3step目で結果を回収する。
            runner->DoStep();
            runner->DoStep();
            counts = runner->DoStep();
            runner->Shutdown();
        } else {
            auto runner = std::make_shared<rl::SerialTrainRunner>(env, agent, notifier, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = agent->GetDevice(), .seed = 123, .actor_key = "train"});
            counts = runner->DoStep();
            runner->Shutdown();
        }
        CHECK(train_event_count == 1);
        return std::pair<int, rl::step_t>{ learn_event_count, counts.learn_step };
    };

    SECTION("Serial")
    {
        const auto empty = run_case(false, 0);
        CHECK(empty.first == 0);
        CHECK(empty.second == 0);

        const auto single = run_case(false, 1);
        CHECK(single.first == 1);
        CHECK(single.second == 1);
    }

    SECTION("Pipeline")
    {
        const auto empty = run_case(true, 0);
        CHECK(empty.first == 0);
        CHECK(empty.second == 0);

        const auto single = run_case(true, 1);
        CHECK(single.first == 1);
        CHECK(single.second == 1);
    }
}

TEST_CASE("ReadActionMask validates discrete observations before forced selection", "[trainer][rfd0222]")
{
    using Catch::Matchers::ContainsSubstring;
    constexpr auto key = rl::ObsKeys::kActionMask;
    CHECK_FALSE(rl::ReadActionMask({}, 4));
    CHECK_THROWS_WITH(rl::ReadActionMask({}, 0), ContainsSubstring("action_count"));
    auto legal = torch::tensor({{false, true, false}, {true, false, false}});
    CHECK(torch::equal(*rl::ReadActionMask(anet::TensorDict{{key, legal}}, 3), legal));
    auto bytes = torch::tensor({{0, 1, 2, -1}}, torch::kInt8);
    const auto mask = rl::ReadActionMask(anet::TensorDict{{key, bytes}}, 4);
    REQUIRE(mask);
    CHECK(mask->scalar_type() == torch::kBool);
    CHECK(torch::equal(*mask, torch::tensor({{false, true, true, true}})));
    for (auto shape : std::vector<std::vector<int64_t>>{{2, 5}, {4}, {2, 3, 4}, {1, 2, 3, 4}, {0, 4}}) {
        auto obs = anet::TensorDict{{key, torch::ones(shape, torch::kBool)}};
        CHECK_THROWS_WITH(rl::ReadActionMask(obs, 4), ContainsSubstring(rl::ObsKeys::kActionMask)
            && ContainsSubstring("shape") && ContainsSubstring("action_count=4"));
    }
    auto invalid = anet::TensorDict{{key, torch::ones({2, 4})}};
    CHECK_THROWS_WITH(rl::ReadActionMask(invalid, 4), ContainsSubstring(rl::ObsKeys::kActionMask) && ContainsSubstring("dtype"));
    auto lanes = torch::tensor({false, true});
    CHECK_NOTHROW(rl::ForcedActions::ByMask(lanes, torch::tensor({-1, 0}, torch::kLong)).ValidateLegal(legal));
    CHECK_THROWS_WITH(rl::ForcedActions::ByMask(lanes, torch::tensor({-1, 1}, torch::kLong)).ValidateLegal(legal),
        ContainsSubstring("lane=1 action=1 is not legal"));
}

TEST_CASE("EvalRunner checks the first forced action after a single reset", "[trainer][rfd0222]")
{
    auto env = std::make_shared<TestBatchEnv>("masked-env", 1, torch::kCPU);
    env->spec.action_spec.value_labels = {"A", "B", "C"};
    env->reset_mask = torch::tensor({{1, 1, 0}}, torch::kInt8);
    auto agent = std::make_shared<TestAgent>(torch::kCPU);
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval"};
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, std::make_shared<rl::Notifier>(), request);

    CHECK_FALSE(runner->IsActionLegal(0, 2).has_value());
    const auto check_bounds = [&] {
        for (auto [lane, action] : {std::pair{1, 1}, std::pair{0, -1}, std::pair{0, 3}}) {
            CHECK_THROWS_WITH(runner->IsActionLegal(lane, action), Catch::Matchers::ContainsSubstring(
                "lane=" + std::to_string(lane) + " action=" + std::to_string(action)
                + " expected lane=[0, 0] action=[0, 2]"));
        }
    };
    check_bounds();
    CHECK(env->reset_count == 0);
    CHECK_THROWS_WITH(runner->DoStep(ForceFirstLane(2)),
        Catch::Matchers::ContainsSubstring("Invalid forced action. lane=0 action=2 is not legal in action_mask.")
        && !Catch::Matchers::ContainsSubstring("actor_key="));
    runner->EnsureEnvReset();
    runner->EnsureEnvReset();
    CHECK(runner->IsActionLegal(0, 2) == false);
    CHECK(runner->IsActionLegal(0, 1) == true);
    check_bounds();
    CHECK(env->actions.empty());
    CHECK(agent->GetLastActor()->GetObservedStates().empty());
    CHECK(runner->GetCounts().exp_step == 0);
    runner->DoStep(ForceFirstLane(1));
    CHECK(env->actions == std::vector<int64_t>{1});
    CHECK(env->reset_count == 1);
    CHECK(runner->GetScalar(rl::EvalRunner::kKeyForced, 0) == 1.0f);
    CHECK_FALSE(runner->IsActionLegal(0, 2).has_value());
    runner->DoStep(ForceFirstLane(2));
    CHECK(env->actions.back() == 2);
}

TEST_CASE("Runner error context covers arbitrary action selection failures", "[trainer][rfd0222]")
{
    const int mode = GENERATE(0, 1, 2);
    auto env = std::make_shared<TestBatchEnv>("test-env", 1, torch::kCPU);
    auto agent = std::make_shared<TestAgent>(torch::kCPU);
    agent->fail_actor = true;
    auto notifier = std::make_shared<rl::Notifier>();
    rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "probe"};
    std::shared_ptr<rl::RunnerBase> runner;
    if (mode == 0) runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request);
    if (mode == 1) runner = std::make_shared<rl::SerialTrainRunner>(env, agent, notifier, request);
    if (mode == 2) runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, notifier, request);
    CHECK_THROWS_WITH(runner->DoStep({}), Catch::Matchers::ContainsSubstring("Env 'test-env', actor_key='probe': probe failure"));
    CHECK(env->actions.empty());
    runner->Shutdown();
}

TEST_CASE("EvalRunner rejects unavailable forced actions before side effects", "[trainer][eval_runner][manual_action]")
{
    const bool configured_session = GENERATE(false, true);
    const bool already_started = GENERATE(false, true);
    auto env = std::make_shared<TestBatchEnv>("manual-env", 1, torch::Device(torch::kCPU));
    env->spec.action_spec.value_labels = { "Up", "Left", "Down", "Right" };
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{ .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval" };
    std::shared_ptr<rl::EvalRunner> runner;
    if (configured_session) {
        auto session = std::make_shared<rl::EvalSessionEnv>(env, 1, std::vector<std::string>{});
        runner = std::make_shared<rl::EvalRunner>(session, agent, notifier, request, "manual-eval");
    } else {
        runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request, "manual-eval");
    }
    int notifications = 0;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent&) {
        ++notifications;
    }));
    if (already_started) runner->DoStep(ForceFirstLane(0));

    // 初回も継続中も、拒否だけではReset・Actor・Step・通知・時計を動かさない。
    const auto before = runner->GetCounts();
    const int spec_reads = env->spec_read_count;
    const int steps = already_started ? 1 : 0;
    CHECK_THROWS_WITH(runner->DoStep(ForceFirstLane(4)),
        Catch::Matchers::ContainsSubstring("lane=0 action=4 expected lane=[0, 0] action=[0, 3]"));
    CHECK_THROWS_WITH(runner->DoStep({}, ForceFirstLane(9)),
        Catch::Matchers::ContainsSubstring("lane=0 action=9 expected lane=[0, 0] action=[0, 3]"));
    CHECK(env->reset_count == steps);
    CHECK(env->actions.size() == steps);
    CHECK(agent->GetLastActor()->GetObservedStates().size() == steps);
    CHECK(notifications == steps);
    CHECK(runner->GetCounts().train_step == before.train_step);
    CHECK(runner->GetCounts().exp_step == before.exp_step);
    CHECK(runner->GetCounts().episode_count == before.episode_count);
    CHECK(env->spec_read_count == spec_reads);

    // 拒否後にも有効な操作を続けられる。
    runner->DoStep(ForceFirstLane(3));
    CHECK(env->actions.back() == 3);
    CHECK(notifications == steps + 1);
}

TEST_CASE("EvalRunner accepts action boundaries and actor selection", "[trainer][eval_runner][manual_action]")
{
    const int64_t action = GENERATE(0, 3);
    const bool force = GENERATE(false, true);
    auto env = std::make_shared<TestBatchEnv>("manual-env", 1, torch::Device(torch::kCPU));
    env->spec.action_spec.value_labels = { "Up", "Left", "Down", "Right" };
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{ .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval" };
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request, "manual-eval");
    const int spec_reads = env->spec_read_count;
    int notifications = 0;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        CHECK(event.action_info->GetAction()[0].item<int64_t>() == (force ? action : 0));
        ++notifications;
    }));

    runner->DoStep(force ? ForceFirstLane(action) : rl::MakeActionOptions{});
    CHECK(env->reset_count == 1);
    REQUIRE(env->actions.size() == 1);
    CHECK(env->actions[0] == (force ? action : 0));
    CHECK(agent->GetLastActor()->GetObservedStates().size() == 1);
    CHECK(notifications == 1);
    CHECK(runner->GetCounts().train_step == 1);
    CHECK(runner->GetCounts().exp_step == 1);
    CHECK(env->spec_read_count == spec_reads);
}

TEST_CASE("EvalRunner allows shared actor when actor device matches agent device", "[trainer][eval_runner]")
{
    auto env = std::make_shared<TestBatchEnv>("eval-cpu", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));

    REQUIRE_NOTHROW(std::make_shared<rl::EvalRunner>(env, agent, nullptr, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = torch::Device(torch::kCPU), .seed = 123, .actor_key = "eval"}, "eval_cpu"));
}

TEST_CASE("EvalRunner allows cloned actor on different device", "[trainer][eval_runner]")
{
    auto env = std::make_shared<TestBatchEnv>("eval-cuda", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));

    REQUIRE_NOTHROW(std::make_shared<rl::EvalRunner>(env, agent, nullptr, rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = torch::Device(torch::kCUDA, 0), .seed = 123, .actor_key = "eval"}, "eval_cuda"));
}

TEST_CASE("EvalRunner delegates Actor device validation to its Agent", "[trainer][eval_runner]")
{
    auto env = std::make_shared<TestBatchEnv>("eval", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::Device(torch::kCUDA, 0), .seed = 123, .actor_key = "explicit"};
    REQUIRE_NOTHROW(std::make_shared<rl::EvalRunner>(env, agent, nullptr, request, "eval"));
    CHECK(agent->GetLastActorKey() == "explicit");
}

TEST_CASE("RunManager validates train runner types before constructing Env", "[trainer][run_manager][rfd0117]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto state = RegisterRunManagerNameTestFactories();
    const std::string type = GENERATE("serial", "SERIAL", "pipeline", "PiPeLiNe", "pipline", "unknown", "");
    CAPTURE(type);
    auto data = MakeRunManagerNameTestConfig();
    data.Set("run.train.runner_type", type);
    if (type == "pipline" || type == "unknown" || type.empty()) {
        CHECK_THROWS_WITH(std::make_shared<rl::RunManager>(data),
            Catch::Matchers::ContainsSubstring("run.train.runner_type")
            && Catch::Matchers::ContainsSubstring(type)
            && Catch::Matchers::ContainsSubstring("serial")
            && Catch::Matchers::ContainsSubstring("pipeline"));
        CHECK(state->creation_count == 0);
    } else {
        const auto manager = std::make_shared<rl::RunManager>(data);
        CHECK(manager->GetStatus() == rl::RunnerStatus::RUNNING);
        CHECK(state->creation_count == 1);
    }
}

TEST_CASE("RunManager rejects reserved configured Eval names before constructing Env", "[env_name][run_manager][rfd0206][reserved_names]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    SECTION("train") {
        auto factory_state = RegisterRunManagerNameTestFactories();
        auto config = MakeRunManagerNameTestConfig();
        config.Set("run.eval.[train].run_mode", "eval1");

        CHECK_THROWS_WITH(
            std::make_shared<rl::RunManager>(config),
            Catch::Matchers::ContainsSubstring("Duplicate Env name 'train' within Run"));
        CHECK(factory_state->creation_count == 0);
    }

    SECTION("no app reservation") {
        auto factory_state = RegisterRunManagerNameTestFactories();
        auto config = MakeRunManagerNameTestConfig();
        config.Set("run.eval.[EvalPanel].run_mode", "eval1");

        CHECK_NOTHROW(std::make_shared<rl::RunManager>(config));
        CHECK(factory_state->creation_count == 1);
    }

    SECTION("explicit app reservation") {
        auto factory_state = RegisterRunManagerNameTestFactories();
        auto config = MakeRunManagerNameTestConfig();
        config.Set("run.eval.[EvalPanel].run_mode", "eval1");

        CHECK_THROWS_WITH(
            std::make_shared<rl::RunManager>(config, std::vector<std::string>{"EvalPanel"}),
            Catch::Matchers::ContainsSubstring("Duplicate Env name 'EvalPanel' within Run: existing_owner='EvalPanel'"));
        CHECK(factory_state->creation_count == 0);
    }
}

TEST_CASE("RunManager propagates distinct Env names without interpreting them", "[env_name][run_manager]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[eval_a].run_mode", "eval1");
    config.Set("run.eval.[Train].run_mode", "eval1");
    config.Set("run.eval_schedule.[eval_a].interval", "100");
    config.Set("run.eval_schedule.[Train].interval", "100");

    auto manager = std::make_shared<rl::RunManager>(config);

    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(manager->GetTrainRunner()->GetBatchEnv()->GetName() == "train");
    CHECK(manager->GetEvalRunner("eval_a")->GetBatchEnv()->GetName() == "eval_a");
    CHECK(manager->GetEvalRunner("Train")->GetBatchEnv()->GetName() == "Train");
    CHECK(factory_state->creation_count == 3);

    const auto eval_panel = manager->CreateEvalRunner("EvalPanel", "panel");
    CHECK(eval_panel->GetBatchEnv()->GetName() == "EvalPanel");
    CHECK(factory_state->creation_count == 4);
    CHECK(factory_state->config_prefixes.back() == "run.eval.[panel].env");
    CHECK(std::ranges::find(
        factory_state->config_prefixes, "run.eval.[eval_a].env")
        != factory_state->config_prefixes.end());
}

TEST_CASE("RunManager writes each Env effective config to its own file", "[trainer][env_config]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    RegisterRunManagerNameTestFactories();
    const auto config_path = anet::MetricsLogger::Instance()->GetRunDir() /
        "config" / "env.train.txt";
    std::filesystem::remove(config_path);

    auto manager = std::make_shared<rl::RunManager>(MakeRunManagerNameTestConfig());

    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    REQUIRE(std::filesystem::exists(config_path));
    CHECK(ContainsText(ReadTextFile(config_path), "env.class_id = RunManagerNameTestEnv"));
    CHECK(ContainsText(ReadTextFile(config_path), "RunManagerNameTestEnv.value = 1"));
}

TEST_CASE("RunManager rejects distinct Env names that map to one config filename", "[trainer][env_config]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[eval/a].run_mode", "eval1");
    config.Set("run.eval.[eval-a].run_mode", "eval1");
    config.Set("run.eval_schedule.[eval/a].interval", "100");
    config.Set("run.eval_schedule.[eval-a].interval", "100");

    CHECK_THROWS_WITH(
        std::make_shared<rl::RunManager>(config),
        Catch::Matchers::ContainsSubstring("Env config filename collision"));
}

TEST_CASE("RunManager reserves dormant Eval tags without constructing an Env", "[trainer][dormant_eval]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[sleep].run_mode", "eval1");
    config.Set("run.eval_schedule.[sleep].interval", "0");
    config.Set(
        "metrics.scalar.[sleep_reward]",
        "mean.episode_return $runner @session_end $eval.[sleep]");
    config.Set("metrics.scalar.[sleep_reward_second]",
        "mean.episode_return $runner @session_end $eval.[sleep]");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();
    CHECK(std::ranges::count_if(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Message
            && ContainsText(record.message, "Skipping metrics for unscheduled eval tag. tag='sleep'.");
    }) == 1);
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 0);
    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(factory_state->creation_count == 1);
    CHECK_THROWS_WITH(
        manager->CreateEvalRunner("sleep"),
        Catch::Matchers::ContainsSubstring("Duplicate Env name 'sleep' within Run"));
    CHECK(factory_state->creation_count == 1);
}

TEST_CASE("RunManager keeps definition-only Eval tags dormant", "[trainer][eval_schedule]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[sleep].run_mode", "eval1");
    config.Set(
        "metrics.scalar.[sleep_reward_a]",
        "mean.episode_return $runner @session_end $eval.[sleep]");
    config.Set(
        "metrics.scalar.[sleep_reward_b]",
        "mean.episode_return $runner @session_end $eval.[sleep]");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();

    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(factory_state->creation_count == 1);
    CHECK_THROWS_AS(manager->GetEvalRunner("sleep"), std::out_of_range);
    CHECK(anet::test::HasRecordContaining(
        logs.Records(), wxLOG_Message, { "eval.[sleep]: definition-only" }));
    CHECK(std::ranges::count_if(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Message
            && ContainsText(record.message, "Skipping metrics for unscheduled eval tag. tag='sleep'.");
    }) == 1);
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 0);
}

TEST_CASE("RunManager rejects schedules for undefined Eval tags", "[trainer][eval_schedule]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval_schedule.[ghost].interval", "10");

    CHECK_THROWS_WITH(
        std::make_shared<rl::RunManager>(config),
        Catch::Matchers::ContainsSubstring("run.eval.[ghost]"));
    CHECK(factory_state->creation_count == 0);
}

TEST_CASE("RunManager validates Eval session cardinality and ENV scalar prefixes", "[trainer][eval_session]")
{
    ScopedRunManagerMetricsLogger metrics_logger;

    SECTION("eval_episodes must be positive even for a definition-only tag") {
        auto factory_state = RegisterRunManagerNameTestFactories();
        auto config = MakeRunManagerNameTestConfig();
        config.Set("run.eval.[sleep].run_mode", "eval1");
        config.Set("run.eval.[sleep].eval_episodes", "0");
        CHECK_THROWS_WITH(
            std::make_shared<rl::RunManager>(config),
            Catch::Matchers::ContainsSubstring("run.eval.[sleep].eval_episodes=0"));
        CHECK(factory_state->creation_count == 1);
    }

    SECTION("multi-episode ENV metrics require an aggregation prefix") {
        auto factory_state = RegisterRunManagerNameTestFactories();
        auto config = MakeRunManagerNameTestConfig();
        config.Set("run.eval.[eval1].run_mode", "eval1");
        config.Set("run.eval.[eval1].eval_episodes", "2");
        config.Set("run.eval_schedule.[eval1].interval", "100");
        config.Set("metrics.scalar.[eval_score]", "score $env @session_end $eval.[eval1]");
        CHECK_THROWS_WITH(
            std::make_shared<rl::RunManager>(config),
            Catch::Matchers::ContainsSubstring("requires an aggregation prefix"));
        CHECK(factory_state->creation_count == 1);
    }
}

TEST_CASE("RunManager decorates configured Eval but leaves EvalPanel step-driven", "[trainer][eval_session]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[eval1].run_mode", "eval1");
    config.Set("run.eval.[eval1].eval_batch_size", "2");
    config.Set("run.eval.[eval1].eval_episodes", "1");
    config.Set("run.eval_schedule.[eval1].interval", "100");
    config.Set("metrics.scalar.[eval_score]", "mean.score $env @session_end $eval.[eval1]");
    config.Set("run.eval.[eval2].run_mode", "eval2");
    config.Set("run.eval.[eval2].eval_batch_size", "2");
    config.Set("run.eval.[eval2].eval_episodes", "1");
    config.Set("run.eval_schedule.[eval2].interval", "100");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();
    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(dynamic_cast<rl::EvalSessionEnv*>(
        manager->GetEvalRunner("eval1")->GetBatchEnv().get()) != nullptr);
    CHECK(std::ranges::count_if(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Warning
            && ContainsText(record.message, "eval_tag='eval1'")
            && ContainsText(record.message, "eval_episodes=1")
            && ContainsText(record.message, "group_count=2");
    }) == 1);
    CHECK(std::ranges::count_if(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Warning
            && ContainsText(record.message, "eval_tag='eval2'")
            && ContainsText(record.message, "eval_episodes=1")
            && ContainsText(record.message, "group_count=2");
    }) == 1);

    const int creation_count_before_panel = factory_state->creation_count;
    const auto eval_panel = manager->CreateEvalRunner("EvalPanel", "panel");
    CHECK(dynamic_cast<rl::EvalSessionEnv*>(eval_panel->GetBatchEnv().get()) == nullptr);
    CHECK(factory_state->creation_count == creation_count_before_panel + 1);
}

TEST_CASE("RunManager does not warn when shared Eval adopts its only group", "[trainer][eval_session]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("env.class_id", "RunManagerSharedBatchEnv");
    config.Set("run.eval.[shared].run_mode", "eval1");
    config.Set("run.eval.[shared].eval_batch_size", "2");
    config.Set("run.eval.[shared].eval_episodes", "1");
    config.Set("run.eval_schedule.[shared].interval", "100");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();

    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(std::ranges::none_of(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Warning
            && ContainsText(record.message, "eval_tag='shared'")
            && ContainsText(record.message, "fewer adopted episodes");
    }));
    // このEnvは設定dumpを実装しない。一意な生成対象名ごとにWARNが1件出る。
    for (const auto* name : {"train", "shared"}) {
        CHECK(std::ranges::count_if(logs.Records(), [&](const auto& record) {
            return record.level == wxLOG_Warning
                && ContainsText(record.message, "Skipping Env config dump because GetConfigData is unsupported")
                && ContainsText(record.message, std::string("env_name='") + name + "'");
        }) == 1);
    }
}

TEST_CASE("RunManager requires an interval for every Eval schedule", "[trainer][eval_schedule]")
{
    const std::string field = GENERATE("use_background", "offset", "warmup_count");
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[scheduled].run_mode", "eval1");
    config.Set("run.eval_schedule.[scheduled]." + field, field == "use_background" ? "false" : "1");

    CHECK_THROWS_WITH(
        std::make_shared<rl::RunManager>(config),
        Catch::Matchers::ContainsSubstring("run.eval_schedule.[scheduled].interval"));
    CHECK(factory_state->creation_count == 0);
}

TEST_CASE("RunManager rejects negative Eval schedule intervals before constructing Env", "[trainer][eval_schedule]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[scheduled].run_mode", "eval1");
    config.Set("run.eval_schedule.[scheduled].interval", "-1");

    CHECK_THROWS_WITH(
        std::make_shared<rl::RunManager>(config),
        Catch::Matchers::ContainsSubstring(
            "Invalid run.eval_schedule.[scheduled].interval=-1"));
    CHECK(factory_state->creation_count == 0);
}

TEST_CASE("RunManager validates Eval offset and warmup before constructing Env", "[rfd0158][trainer][eval_schedule]")
{
    const std::string field = GENERATE("offset", "warmup_count");
    const int interval = GENERATE(0, 100);
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[scheduled].run_mode", "eval1");
    config.Set("run.eval_schedule.[scheduled].interval", interval);
    const auto key = "run.eval_schedule.[scheduled]." + field;
    config.Set(key, -7);
    CAPTURE(field, interval);
    CHECK_THROWS_WITH(std::make_shared<rl::RunManager>(config),
        Catch::Matchers::ContainsSubstring(key + "=-7")
        && Catch::Matchers::ContainsSubstring("non-negative"));
    CHECK(factory_state->creation_count == 0);
}

TEST_CASE("Eval declarations reject unknown fields regardless of scheduling", "[rfd0117][trainer][eval_catalog]")
{
    const auto interval = GENERATE(Catch::Generators::values<std::optional<int>>({std::nullopt, 0, 100}));
    const std::string field = GENERATE("typo", "env.typo");
    ScopedRunManagerMetricsLogger metrics_logger;
    RegisterRunManagerNameTestFactories();
    auto data = MakeRunManagerNameTestConfig();
    data.Set("run.eval.[probe].run_mode", "eval");
    if (interval) data.Set("run.eval_schedule.[probe].interval", *interval);
    const auto key = "run.eval.[probe]." + field;
    data.Set(key, 9);
    (void)data.Get(key);
    CAPTURE(interval, field);
    CHECK_THROWS_WITH(std::make_shared<rl::RunManager>(data),
        Catch::Matchers::ContainsSubstring("run.eval.[probe]")
        && Catch::Matchers::ContainsSubstring(field) && Catch::Matchers::ContainsSubstring("9"));
}

TEST_CASE("Eval schedules reject unknown fields even when disabled", "[rfd0117][trainer][eval_catalog]")
{
    const int interval = GENERATE(0, 100);
    ScopedRunManagerMetricsLogger metrics_logger;
    RegisterRunManagerNameTestFactories();
    auto data = MakeRunManagerNameTestConfig();
    data.Set("run.eval.[probe].run_mode", "eval");
    data.Set("run.eval_schedule.[probe].interval", interval);
    const std::string key = "run.eval_schedule.[probe].warmup_cout";
    data.Set(key, 9);
    (void)data.Get(key);
    CHECK_THROWS_WITH(std::make_shared<rl::RunManager>(data),
        Catch::Matchers::ContainsSubstring("run.eval_schedule.[probe]")
        && Catch::Matchers::ContainsSubstring("warmup_cout") && Catch::Matchers::ContainsSubstring("9"));
}

TEST_CASE("Dormant Eval Env values use the Env configuration reader", "[rfd0117][trainer][eval_catalog]")
{
    const auto interval = GENERATE(Catch::Generators::values<std::optional<int>>({std::nullopt, 0}));
    ScopedRunManagerMetricsLogger metrics_logger;
    RegisterRunManagerNameTestFactories();
    auto data = MakeRunManagerNameTestConfig();
    data.Set("run.eval.[probe].run_mode", "eval");
    if (interval) data.Set("run.eval_schedule.[probe].interval", *interval);
    const std::string key = "run.eval.[probe].env.value";
    data.Set(key, "invalid");
    CHECK_THROWS_WITH(std::make_shared<rl::RunManager>(data),
        Catch::Matchers::ContainsSubstring(key) && Catch::Matchers::ContainsSubstring("expected=int"));
}

TEST_CASE("Validated Eval Env overlays are read without constructing dormant Envs", "[rfd0117][trainer][eval_catalog]")
{
    const auto interval = GENERATE(Catch::Generators::values<std::optional<int>>({std::nullopt, 0, 100}));
    ScopedRunManagerMetricsLogger metrics_logger;
    const auto state = RegisterRunManagerNameTestFactories();
    auto data = MakeRunManagerNameTestConfig();
    data.Set("run.eval.[probe].run_mode", "eval");
    data.Set("run.eval.[probe].env.value", 17);
    if (interval) data.Set("run.eval_schedule.[probe].interval", *interval);
    const auto manager = std::make_shared<rl::RunManager>(data);
    CHECK(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(state->creation_count == (interval && *interval > 0 ? 2 : 1));
    const auto unread = data.GetUnreadKeys();
    CHECK(std::none_of(unread.begin(), unread.end(), [](const auto& item) {
        return item.first.starts_with("run.eval.[probe].") || item.first.starts_with("run.eval_schedule.[probe].");
    }));
}

TEST_CASE("RunManager treats a zero interval Eval schedule as definition-only", "[trainer][eval_schedule]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[sleep].run_mode", "eval1");
    config.Set("run.eval_schedule.[sleep].interval", "0");
    config.Set("run.eval_schedule.[sleep].offset", "2500");
    config.Set("run.eval_schedule.[sleep].warmup_count", "3");
    config.Set("run.eval_schedule.[sleep].use_background", "false");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();

    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(factory_state->creation_count == 1);
    CHECK_THROWS_AS(manager->GetEvalRunner("sleep"), std::out_of_range);
    CHECK(anet::test::HasRecordContaining(
        logs.Records(), wxLOG_Message, { "eval.[sleep]: definition-only" }));
}


TEST_CASE("RunManager reads the run root and train child", "[trainer][rfd0061][run_root][rfd0076]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.seed", "123");
    config.Set("run.train.num_envs", "3");
    config.Set("run.train.runner_type", "serial");
    config.Set("run.eval.[probe].run_mode", "eval");
    config.Set("run.eval.[probe].eval_batch_size", "2");
    config.Set("run.eval.[probe].eval_episodes", "4");
    config.Set("run.eval_schedule.[probe].interval", "7");
    config.Set("run.eval_schedule.[probe].use_background", "false");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();
    CHECK(manager->GetTrainRunner()->GetBatchEnv()->GetBatchSpec().num_envs == 3);
    REQUIRE_NOTHROW(manager->GetEvalRunner("probe"));
    CHECK(manager->GetEvalRunner("probe")->GetBatchEnv()->GetBatchSpec().num_envs == 2);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message, {
        "run.eval.[probe]: scheduled (run.eval_schedule.[probe].interval=7, run.eval_schedule.[probe].offset=0, "
        "run.eval_schedule.[probe].warmup_count=1, run.eval_schedule.[probe].use_background=false, "
        "run.eval_schedule.[probe].wait_on_exit=true, run.eval.[probe].eval_episodes=4, run.eval.[probe].eval_batch_size=2)"
    }));
}

TEST_CASE("RunManager creates Eval runners only for active schedules", "[trainer][eval_schedule][rfd0076]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[scheduled].run_mode", "eval1");
    config.Set("run.eval_schedule.[scheduled].interval", "7");
    config.Set("run.eval.[scheduled].eval_episodes", "5");
    config.Set("run.eval.[scheduled].eval_batch_size", "2");
    config.Set("run.eval_schedule.[scheduled].use_background", "false");
    config.Set("run.eval_schedule.[scheduled].wait_on_exit", "false");
    config.Set("run.eval_schedule.[scheduled].offset", "17");
    config.Set("run.eval_schedule.[scheduled].warmup_count", "3");

    auto manager = std::make_shared<rl::RunManager>(config);
    logs.Flush();

    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);
    REQUIRE(manager->GetEvalRunner("scheduled") != nullptr);
    CHECK(manager->GetEvalRunner("scheduled")->GetBatchEnv()->GetName() == "scheduled");
    CHECK(factory_state->creation_count == 3);
    CHECK(std::ranges::find(
        factory_state->config_prefixes, "run.eval.[scheduled].env")
        != factory_state->config_prefixes.end());
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message, {
        "run.eval.[scheduled]: scheduled (run.eval_schedule.[scheduled].interval=7, run.eval_schedule.[scheduled].offset=17, "
        "run.eval_schedule.[scheduled].warmup_count=3, run.eval_schedule.[scheduled].use_background=false, "
        "run.eval_schedule.[scheduled].wait_on_exit=false, run.eval.[scheduled].eval_episodes=5, "
        "run.eval.[scheduled].eval_batch_size=2)"
    }));
}

TEST_CASE("RunManager rejects dynamic duplicate Env names before construction", "[env_name][run_manager]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    config.Set("run.eval.[configured].run_mode", "eval1");
    auto manager = std::make_shared<rl::RunManager>(config);
    REQUIRE(manager->GetStatus() == rl::RunnerStatus::RUNNING);

    const int initial_creation_count = factory_state->creation_count;
    CHECK_THROWS_WITH(
        manager->CreateEvalRunner("train"),
        Catch::Matchers::ContainsSubstring("Duplicate Env name 'train' within Run"));
    CHECK_THROWS_WITH(
        manager->CreateEvalRunner("configured"),
        Catch::Matchers::ContainsSubstring("Duplicate Env name 'configured' within Run"));
    CHECK_THROWS_WITH(
        manager->CreateEvalRunner(""),
        Catch::Matchers::ContainsSubstring("Env name must not be empty"));
    CHECK(factory_state->creation_count == initial_creation_count);

    const auto first = manager->CreateEvalRunner("dynamic", "panel");
    const int after_first_creation = factory_state->creation_count;
    CHECK_THROWS_WITH(
        manager->CreateEvalRunner("dynamic", "panel"),
        Catch::Matchers::ContainsSubstring("Duplicate Env name 'dynamic' within Run"));
    CHECK(factory_state->creation_count == after_first_creation);
    CHECK(manager->GetEvalRunner("dynamic") == first);

    const auto first_eval_panel = manager->CreateEvalRunner("EvalPanel", "panel");
    const int after_eval_panel_creation = factory_state->creation_count;
    CHECK_THROWS_WITH(
        manager->CreateEvalRunner("EvalPanel", "panel"),
        Catch::Matchers::ContainsSubstring("Duplicate Env name 'EvalPanel' within Run"));
    CHECK(factory_state->creation_count == after_eval_panel_creation);
    CHECK(manager->GetEvalRunner("EvalPanel") == first_eval_panel);
}

TEST_CASE("RunManager reserves Env names only after successful construction", "[env_name][run_manager]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto factory_state = RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    auto first_manager = std::make_shared<rl::RunManager>(config);
    REQUIRE(first_manager->GetStatus() == rl::RunnerStatus::RUNNING);

    factory_state->failing_name = "env.[retry].[0]";
    CHECK_THROWS_WITH(
        first_manager->CreateEvalRunner("retry", "panel"),
        Catch::Matchers::ContainsSubstring("Requested RunManager test Env failure: env.[retry].[0]"));
    factory_state->failing_name.reset();
    CHECK(first_manager->CreateEvalRunner("retry", "panel")->GetBatchEnv()->GetName() == "retry");

    // registryはRunManagerローカルなので、別Runでは同じnameを再利用できる。
    auto second_manager = std::make_shared<rl::RunManager>(config);
    REQUIRE(second_manager->GetStatus() == rl::RunnerStatus::RUNNING);
    CHECK(second_manager->CreateEvalRunner("retry", "panel")->GetBatchEnv()->GetName() == "retry");
}

TEST_CASE("RunnerThread forwards a worker exception once and stops", "[trainer][thread]")
{
    auto runner = std::make_shared<ThrowingRunner>();
    std::atomic<int> callback_count = 0;
    std::exception_ptr callback_exception;
    std::promise<void> callback_called;
    auto callback_future = callback_called.get_future();

    rl::RunnerThread thread(
        "ThrowingRunnerThread",
        runner,
        nullptr,
        nullptr,
        [&] {
            // worker の catch 節にある現在例外を、main thread 側で検証できる形に保存する。
            callback_exception = std::current_exception();
            callback_count.fetch_add(1);
            callback_called.set_value();
        });

    // callback の通知を待ってから join し、停止状態と転送された例外を確認する。
    thread.Start();
    REQUIRE(callback_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    thread.Stop();

    CHECK(callback_count.load() == 1);
    CHECK_FALSE(thread.IsRunning());
    REQUIRE(callback_exception != nullptr);
    CHECK_THROWS_WITH(std::rethrow_exception(callback_exception), "runner failure");
}

TEST_CASE("RunManager writes attached scalar and trace definitions separately", "[trace][metrics_defs][trainer]")
{
    const bool active_trace = GENERATE(false, true);
    const bool shared = GENERATE(false, true);
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "rfd0069-defs";
    const auto run_dir = root / "runs" / "defs_test";
    anet::MetricsLogger::Reset();
    std::filesystem::remove(run_dir / "metrics.jsonl");
    std::filesystem::remove(run_dir / "json" / "metrics.scalar.defs.json");
    std::filesystem::remove(run_dir / "json" / "metrics.trace.defs.json");
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "defs_test";
    anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(), logger_config, root);
    struct LoggerReset { ~LoggerReset() { anet::MetricsLogger::Reset(); } } logger_reset;
    RegisterRunManagerNameTestFactories();
    auto config = MakeRunManagerNameTestConfig();
    if (shared) config.Set("env.class_id", "RunManagerSharedBatchEnv");
    config.Set("run.eval.[active].run_mode", "eval1");
    config.Set("run.eval.[active].eval_episodes", "3");
    config.Set("run.eval.[active].eval_batch_size", "2");
    config.Set("run.eval_schedule.[active].interval", "1");
    config.Set("run.eval_schedule.[active].use_background", "false");
    config.Set("run.eval.[sleep].run_mode", "eval2");
    config.Set("run.eval.[alternate].run_mode", "eval2");
    config.Set("run.eval.[alternate].eval_episodes", "1");
    config.Set("run.eval.[alternate].eval_batch_size", "4");
    config.Set("run.eval_schedule.[alternate].interval", "1");
    config.Set("run.eval_schedule.[alternate].use_background", "false");
    config.Set("metrics.scalar.[same]", "$eval.[active] @session_end $env mean.score clip:7");
    config.Set("metrics.scalar.[action]", "$eval.[alternate] @train $action_info score");
    config.Set("metrics.scalar.[training]", "$train @episode_end $runner reward");
    config.Set("metrics.scalar.[sleep]", "$eval.[sleep] @session_end $env mean.score");
    if (active_trace) config.Set("metrics.trace.[same]", "$eval.[active] @episode_end $env second first");
    if (active_trace) config.Set("metrics.trace.[other]", "$eval.[alternate] @episode_end $env score");
    config.Set("metrics.trace.[sleep]", "$eval.[sleep] @episode_end $env score");
    if (active_trace) config.Set("metrics.trace.[training]", "$train @episode_end $runner reward");
    auto manager = std::make_shared<rl::RunManager>(config);
    anet::MetricsLogger::Instance()->Flush();

    REQUIRE(std::filesystem::exists(run_dir / "json" / "metrics.scalar.defs.json"));
    if (!active_trace) {
        CHECK_FALSE(std::filesystem::exists(run_dir / "json" / "metrics.trace.defs.json"));
        std::ifstream master(run_dir / "metrics.jsonl");
        for (std::string line; std::getline(master, line);) {
            CHECK(anet::json::parse(line).value("tag", "") != "metrics.trace.defs");
        }
        return;
    }
    REQUIRE(std::filesystem::exists(run_dir / "json" / "metrics.trace.defs.json"));
    std::ifstream scalar_file(run_dir / "json" / "metrics.scalar.defs.json");
    std::ifstream trace_file(run_dir / "json" / "metrics.trace.defs.json");
    const auto scalar = anet::json::parse(scalar_file).at("data");
    const auto trace = anet::json::parse(trace_file).at("data");
    REQUIRE(scalar.size() == 3);
    CHECK_FALSE(scalar.contains("sleep"));
    CHECK(scalar.at("same").at("event") == "session_end");
    CHECK(scalar.at("same").at("runner") == "train");
    CHECK(scalar.at("same").at("clip") == 7.0f);
    CHECK(scalar.at("action").at("runner") == "alternate");
    CHECK(scalar.at("action").at("clip").is_null());
    REQUIRE(trace.size() == 3);
    CHECK_FALSE(trace.contains("sleep"));
    CHECK(trace.at("same").at("keys") == anet::json::array({ "second", "first" }));
    CHECK(trace.at("same").at("runner") == "train");
    CHECK(trace.at("same").at("step_axis") == "exp_step");
    CHECK(trace.at("same").at("event") == "episode_end");
    CHECK(trace.at("same").at("target") == "env");
    CHECK(trace.at("same").size() == 9);
    CHECK(trace.at("training").at("target") == "runner");
    // tag や step 所有者に依存せず、各チャネルに実際の購読先と eval 条件を残す。
    for (const auto* def : { &scalar.at("same"), &trace.at("same") }) {
        CHECK(def->at("scope") == "eval");
        CHECK(def->at("eval_name") == "active");
        CHECK(def->at("eval_episodes") == 3);
        CHECK(def->at("num_envs") == 2);
    }
    for (const auto* def : { &scalar.at("action"), &trace.at("other") }) {
        CHECK(def->at("scope") == "eval");
        CHECK(def->at("eval_name") == "alternate");
        CHECK(def->at("eval_episodes") == 1);
        CHECK(def->at("num_envs") == 4);
    }
    for (const auto* def : { &scalar.at("training"), &trace.at("training") }) {
        CHECK(def->at("scope") == "train");
        CHECK(def->at("eval_name").is_null());
        CHECK(def->at("eval_episodes").is_null());
        CHECK(def->at("num_envs").is_null());
    }
    CHECK(manager->GetEvalRunner("active")->GetBatchEnv()->GetBatchSpec().episode_scope
        == (shared ? rl::EpisodeScope::SHARED : rl::EpisodeScope::PER_LANE));
    std::ifstream master(run_dir / "metrics.jsonl");
    int scalar_defs = 0, trace_defs = 0;
    for (std::string line; std::getline(master, line);) {
        const auto record = anet::json::parse(line);
        const auto tag = record.value("tag", "");
        CHECK(tag != "metrics.defs");
        if (tag == "metrics.scalar.defs") {
            scalar_defs++;
            CHECK(record.at("data") == scalar);
        }
        if (tag == "metrics.trace.defs") {
            trace_defs++;
            CHECK(record.at("data") == trace);
        }
    }
    CHECK(scalar_defs == 1);
    CHECK(trace_defs == 1);
}

TEST_CASE("EvalRunner uses synchronized learning counts while keeping evaluation counts", "[trainer][rfd0061][actor_clock]")
{
    auto env = std::make_shared<TestBatchEnv>("eval", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval"};
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, std::make_shared<rl::Notifier>(), request, "eval");
    rl::StepCounts source;
    source.exp_step = 900;
    runner->Sync(source);
    runner->DoStep();
    CHECK(agent->GetLastActor()->GetLastCounts().exp_step == 900);
    CHECK(runner->GetCounts().exp_step == 1);
    runner->DoStep();
    CHECK(agent->GetLastActor()->GetLastCounts().exp_step == 900);
    CHECK(runner->GetCounts().exp_step == 2);
    source.exp_step = 1200;
    runner->Sync(source);
    runner->DoStep();
    CHECK(agent->GetLastActor()->GetLastCounts().exp_step == 1200);
}

TEST_CASE("RunManager resolves Actor names only for active Runners and seeds by Runner name", "[trainer][rfd0061][actor_request]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    RegisterRunManagerNameTestFactories();
    auto data = MakeRunManagerNameTestConfig();
    data.Set("run.eval.[probe].eval_episodes", 1);
    data.Set("run.eval_schedule.[probe].interval", 10);
    data.Set("run.eval.[explicit].actor", "selected");
    data.Set("run.eval_schedule.[explicit].interval", 10);
    data.Set("run.eval.[sleeping].actor", "undefined");
    data.Set("run.eval_schedule.[sleeping].interval", 0);
    data.Set("run.eval.[panel].actor", "panel_policy");
    const auto inspect = [&] {
        auto manager = std::make_shared<rl::RunManager>(data);
        auto agent = std::dynamic_pointer_cast<TestAgent>(manager->GetAgent());
        REQUIRE(agent != nullptr);
        REQUIRE(agent->GetRequests().size() == 3);
        CHECK(agent->GetRequests().front().actor_key == "train");
        manager->CreateEvalRunner("EvalPanel", "panel");
        CHECK(agent->GetRequests().back().actor_key == "panel_policy");
        return agent->GetRequests();
    };
    const auto first = inspect();
    const auto repeated = inspect();
    REQUIRE(first.size() == repeated.size());
    for (size_t i = 0; i < first.size(); ++i) {
        CHECK(first[i].actor_key == repeated[i].actor_key);
        CHECK(first[i].seed == repeated[i].seed);
        CHECK(first[i].actor_key != "undefined");
        for (size_t j = 0; j < i; ++j) CHECK(first[i].seed != first[j].seed);
    }
    CHECK(std::any_of(first.begin(), first.end(), [](const auto& request) { return request.actor_key == "probe"; }));
    CHECK(std::any_of(first.begin(), first.end(), [](const auto& request) { return request.actor_key == "selected"; }));
}

TEST_CASE("Runners retain transition results through evaluation cancellation and shutdown", "[trainer][rfd0097_runner]")
{
    const int mode = GENERATE(0, 1, 2, 3);
    auto env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(
        anet::EmptyConfigData, std::make_shared<NotificationSingleEnvFactory>(),
        "notification-lifecycle", 1, torch::Device(torch::kCPU), 1);
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    agent->SetLearnerResultCount(1);
    auto notifier = std::make_shared<rl::Notifier>();
    auto episodes = std::make_shared<NotificationEpisodeObserver>();
    notifier->Attach(episodes);
    std::vector<float> train_values;
    std::vector<float> learn_values;
    std::stop_source cancellation;
    bool cancel_next_step = mode == 3;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        train_values.push_back(*event.step_result->GetScalar("value", 0));
        CHECK(event.step_result->next_state.obs.At(rl::ObsKeys::kVector).item<float>() == 1.0f);
        CHECK(event.env->GetTensor("value", 0)->item<float>() == 0.0f);
        if (cancel_next_step) cancellation.request_stop();
    }));
    notifier->Attach(std::make_shared<rl::FunctionLearnObserver>([&](const rl::LearnEvent&) {
        learn_values.push_back(*env->GetScalar("mean.value"));
    }));
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 1, .actor_key = "train"};
    int expected_train = 3;
    int expected_episodes = 3;
    if (mode == 0) {
        // 最初の2回の通知回数を維持し、終了は学習待機だけで完了する。
        auto runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, notifier, request);
        runner->DoStep();
        CHECK(train_values.empty());
        runner->DoStep();
        CHECK(train_values.empty());
        runner->DoStep();
        CHECK(train_values.size() == 1);
        CHECK(*env->GetScalar("mean.value") == 0.0f);
        runner->Shutdown();
        CHECK_NOTHROW(runner->Shutdown());
        expected_train = 1;
        CHECK(learn_values == std::vector<float>{0.0f});
    } else if (mode == 1) {
        // 通常評価も結果は遷移の時点、次の行動は自動Reset後の状態を使う。
        auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request);
        for (int i = 0; i < 3; ++i) runner->DoStep();
    } else {
        auto session = std::make_shared<rl::EvalSessionEnv>(env, 3, std::vector<std::string>{"mean.value"});
        auto runner = std::make_shared<rl::EvalRunner>(session, agent, notifier, request);
        if (mode == 3) {
            // 通知中にキャンセルしても、先読み済みの開始状態から次セッションへ進める。
            runner->RunSession({}, cancellation.get_token());
            CHECK_FALSE(session->GetSessionResult().has_value());
            CHECK(*env->GetScalar("mean.value") == 0.0f);
            CHECK(train_values.size() == 1);
            cancel_next_step = false;
            expected_train = expected_episodes = 4;
        }
        runner->RunSession({});
        REQUIRE(session->GetSessionResult().has_value());
        CHECK(session->GetSessionResult()->episode_steps == std::vector<int64_t>{1,1,1});
    }
    CHECK(train_values == std::vector<float>(expected_train, 1.0f));
    CHECK(episodes->values == std::vector<float>(expected_episodes, 1.0f));
    CHECK(episodes->tensors == std::vector<float>(expected_episodes, 1.0f));
    CHECK(*env->GetScalar("mean.value") == 0.0f);
    CHECK(agent->GetLastActor()->GetObservedStates() == std::vector<float>(mode == 3 ? 4 : 3, 0.0f));
}

TEST_CASE("Pipeline shutdown propagates its last learner failure without another Step", "[trainer][rfd0222][rfd0097_shutdown]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto env = std::make_shared<TestBatchEnv>("shutdown-failure", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    agent->SetLearnerFailure(true);
    auto runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, std::make_shared<rl::Notifier>(), rl::ActorRequest{
        .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 1, .actor_key = "train"});
    runner->DoStep();
    runner->DoStep();
    CHECK_THROWS_WITH(runner->Shutdown(), Catch::Matchers::ContainsSubstring("Runner 'train'")
        && Catch::Matchers::ContainsSubstring("shutdown-failure")
        && Catch::Matchers::ContainsSubstring("actor_key='train'")
        && Catch::Matchers::ContainsSubstring("last learner failure"));
    CHECK_NOTHROW(runner->Shutdown());
}

TEST_CASE("EvalRunner publishes a transition reward as a step trace", "[trainer][rfd0094][step_trace]")
{
    // 実Runnerの通知から列を読む経路を最小の1行で通す。
    auto env = std::make_shared<TestBatchEnv>("eval", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{ .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval" };
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request, "eval");
    anet::ConfigData config;
    config.Set("app.eval_trace_panel.columns.[1]", "$env_step reward");
    rl::StepTraceBuilder builder(config, env->GetSpec(), agent, 1, nullptr);
    std::vector<std::shared_ptr<rl::StepTrace>> rows;
    builder.SetHandlers([&](const auto& row, const rl::TrainEvent&) { rows.push_back(row); }, {});
    auto observer = std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        builder.OnTrain(event);
    });
    notifier->Attach(observer);
    runner->DoStep();
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0]->values.size() == 1);
    CHECK(rows[0]->values[0] == 0.0f);
    CHECK(rows[0]->step == 1);
}

TEST_CASE("EvalRunner executes and reports a forced action for only the selected lane", "[trainer][forced_action]")
{
    const bool by_mask = GENERATE(false, true);
    auto env = std::make_shared<TestBatchEnv>("forced-lane", 2, torch::Device(torch::kCPU));
    env->spec.action_spec.value_labels = {kLeftActionLabel, kRightActionLabel};
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = kEvalActorKey};
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request);

    rl::MakeActionOptions options;
    options.forced_actions = by_mask
        ? rl::ForcedActions::ByMask(torch::tensor({true, false}, torch::kBool), torch::tensor({1, -1}, torch::kInt64))
        : rl::ForcedActions::ByLane(0, 1);
    runner->DoStep(rl::StepCounts{}, options);

    REQUIRE(env->last_actions.sizes() == torch::IntArrayRef{2});
    CHECK(torch::equal(env->last_actions, torch::tensor({1, 0}, torch::kInt64)));
    CHECK(runner->GetScalar(kForcedActionsKey, 0) == 1.0f);
    CHECK(runner->GetScalar(kForcedActionsKey, 1) == 0.0f);
}

TEST_CASE("Forced Eval step publishes its flag through the transition notification", "[trainer][rfd0105][forced_trace]")
{
    // 実Runnerから同期通知で読む列までを、一つの強制stepで通す。
    auto env = std::make_shared<TestBatchEnv>("forced-trace", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval"};
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request, "forced-trace");
    anet::ConfigData config;
    config.Set("app.eval_trace_panel.columns.[260]", "$runner forced label:forced");
    rl::StepTraceBuilder builder(config, env->GetSpec(), agent, 1, nullptr);
    std::vector<std::shared_ptr<rl::StepTrace>> rows;
    builder.SetHandlers([&](const auto& row, const rl::TrainEvent&) { rows.push_back(row); }, {});
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        builder.OnTrain(event);
    }));
    CHECK(runner->GetScalar("forced", 0) == 0.0f);
    CHECK_FALSE(runner->GetScalar("forced").has_value());
    CHECK_THROWS_WITH(runner->GetScalar("forced", 1), Catch::Matchers::ContainsSubstring("lane=1"));
    runner->DoStep(ForceFirstLane(0));
    REQUIRE(rows.size() == 1);
    REQUIRE(rows.front()->values.size() == 1);
    CHECK(rows.front()->values.front() == 1.0f);
    CHECK(runner->GetScalar("forced", 0) == 1.0f);
    runner->DoStep();
    REQUIRE(rows.size() == 2);
    CHECK(rows.back()->values.front() == 0.0f);
    CHECK(runner->GetScalar("forced", 0) == 0.0f);
    CHECK(rows.front()->values.front() == 1.0f);
}

TEST_CASE("EvalRunner rejects invalid forced actions before resetting the Env", "[trainer][forced_action]")
{
    auto env = std::make_shared<TestBatchEnv>("invalid-force", 2, torch::kCPU);
    env->spec.action_spec.value_labels = {kLeftActionLabel, kRightActionLabel};
    SECTION("continuous action space") {
        env->spec.action_spec.is_discrete = false;
        env->spec.action_spec.dims.resize(1);
        auto agent = std::make_shared<TestAgent>(torch::kCPU);
        auto runner = std::make_shared<rl::EvalRunner>(env, agent, std::make_shared<rl::Notifier>(),
            rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
                .device = torch::kCPU, .seed = 123, .actor_key = kEvalActorKey});
        CHECK_THROWS_WITH(runner->DoStep(rl::MakeActionOptions{.forced_actions = rl::ForcedActions::ByLane(0, 1)}),
            Catch::Matchers::ContainsSubstring("requires a discrete action space"));
        CHECK(env->reset_count == 0);
    }
    SECTION("invalid lane, action or mask") {
        auto agent = std::make_shared<TestAgent>(torch::kCPU);
        auto runner = std::make_shared<rl::EvalRunner>(env, agent, std::make_shared<rl::Notifier>(),
            rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
                .device = torch::kCPU, .seed = 123, .actor_key = kEvalActorKey});
        const auto reject = [&](rl::ForcedActions actions, const char* message) {
            CHECK_THROWS_WITH(runner->DoStep(rl::MakeActionOptions{.forced_actions = std::move(actions)}),
                Catch::Matchers::ContainsSubstring(message));
        };
        reject(rl::ForcedActions::ByLane(2, 1), "lane=2 action=1");
        reject(rl::ForcedActions::ByLane(0, -1), "lane=0 action=-1");
        const auto mask = torch::tensor({false, true}, torch::kBool);
        const auto actions = torch::tensor({0, 1}, torch::kInt64);
        reject(rl::ForcedActions::ByMask(mask, torch::tensor({0, 2}, torch::kInt64)), "lane=1 action=2");
        reject(rl::ForcedActions::ByMask(mask.slice(0, 0, 1), actions), "expected bool mask and int64 actions");
        reject(rl::ForcedActions::ByMask(mask.to(torch::kInt64), actions), "expected bool mask and int64 actions");
        reject(rl::ForcedActions::ByMask(mask, actions.to(torch::kFloat32)), "expected bool mask and int64 actions");
        reject(rl::ForcedActions::ByMask(torch::Tensor(), actions), "expected bool mask and int64 actions");
        CHECK(env->reset_count == 0);
        CHECK(agent->GetLastActor()->GetObservedStates().empty());
        CHECK(env->actions.empty());
    }
}

TEST_CASE("Forced flag is EvalRunner lane data and is unknown to TrainRunner", "[trainer][rfd0105][forced_scope]")
{
    // 複数laneの初期状態と、別種のRunnerへの鍵の漏れを公開APIで確かめる。
    auto env = std::make_shared<TestBatchEnv>("forced-scope", 2, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    const rl::ActorRequest request{.batch_env_spec=env->GetBatchSpec(), .env_spec=env->GetSpec(),
        .device=torch::kCPU, .seed=123, .actor_key="eval"};
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, nullptr, request);
    CHECK(runner->GetScalar("forced", 0) == 0.0f);
    CHECK(runner->GetScalar("forced", 1) == 0.0f);
    CHECK_FALSE(runner->GetScalar("forced"));
    CHECK_THROWS_WITH(runner->GetScalar("forced", 2), Catch::Matchers::ContainsSubstring("lane=2"));
    CHECK(runner->GetScalar("exp_step", 0) == 0.0f);
    auto train_request = request;
    train_request.actor_key = "train";
    auto train = std::make_shared<rl::SerialTrainRunner>(env, agent, nullptr, train_request);
    CHECK_FALSE(train->GetScalar("forced", 0));
}

TEST_CASE("Step trace reads one transition across Runner counters and terminal results", "[trainer][rfd0094][trace_timing]")
{
    const bool terminal = GENERATE(false, true);
    std::shared_ptr<rl::BatchEnv> env;
    if (terminal) {
        env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(anet::EmptyConfigData,
            std::make_shared<NotificationSingleEnvFactory>(), "trace-timing", 1, torch::kCPU, 1);
    } else {
        env = std::make_shared<TestBatchEnv>("trace-timing", 1, torch::Device(torch::kCPU));
    }
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{ .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval" };
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request);
    anet::ConfigData config;
    config.Set("app.eval_trace_panel.columns.[1]", "$runner reward");
    config.Set("app.eval_trace_panel.columns.[2]", "$runner step_in_episode");
    config.Set("app.eval_trace_panel.columns.[3]", "$runner mean.episode_steps");
    config.Set("app.eval_trace_panel.columns.[4]", terminal ? "$env_step value" : "$env_step reward");
    config.Set("app.eval_trace_panel.columns.[5]", "$action_info action");
    config.Set("app.eval_trace_panel.columns.[6]", "$agent_step q_sa");
    config.Set("app.eval_trace_panel.columns.[7]", "$runner exp_step");
    rl::StepTraceBuilder builder(config, env->GetSpec(), agent, 1, nullptr);
    std::vector<std::shared_ptr<rl::StepTrace>> rows;
    builder.SetHandlers([&](const auto& row, const rl::TrainEvent&) { rows.push_back(row); }, {});
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        builder.OnTrain(event);
    }));
    runner->DoStep(ForceFirstLane(0));
    runner->DoStep(ForceFirstLane(0));
    REQUIRE(rows.size() == 2);
    for (int i = 0; i < 2; ++i) {
        CHECK(rows[i]->values[0] == (terminal ? 1.0f : 0.0f));
        CHECK(rows[i]->values[1] == (terminal ? 1.0f : static_cast<float>(i + 1)));
        if (terminal) CHECK(rows[i]->values[2] == 1.0f);
        else CHECK(std::isnan(rows[i]->values[2]));
        CHECK(rows[i]->values[3] == (terminal ? 1.0f : 0.0f));
        CHECK(rows[i]->values[4] == 0.0f);
        CHECK(std::isnan(rows[i]->values[5]));
        CHECK(rows[i]->values[6] == i + 1);
        CHECK(rows[i]->complete);
    }
}

TEST_CASE("View snapshots freeze one transition and return to the latest live data", "[rfd0094][trace_snapshot]")
{
    // native windowを作らず、Viewの公開snapshot/描画経路だけを検証する。
    class Window final : public wxWindow {
    public:
        int displayed = -1;
        bool shown = true;
    public:
        void ApplyData(const int& data) { displayed = data; }
        bool Show(bool value = true) override { shown = value; return true; }
    };
    class View final : public rl::gui::ViewBase<int, Window> {
    public:
        View() : ViewBase(nullptr) { window_ = &output; }
    public:
        mutable int created = 0;
        Window output;
    public:
        int CreateViewData(const rl::TrainEvent& event) const override
        {
            ++created;
            return static_cast<int>(event.counts.exp_step);
        }
    };
    auto view = std::make_shared<View>();
    auto env = std::make_shared<TestBatchEnv>("snapshot", 1, torch::Device(torch::kCPU));
    auto agent = std::make_shared<TestAgent>(torch::Device(torch::kCPU));
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{ .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 123, .actor_key = "eval" };
    auto runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request);
    std::vector<std::shared_ptr<const rl::gui::TraceSnapshot>> snapshots;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        view->UpdateViewData(event, true);
        snapshots.push_back(view->CreateTraceSnapshot(event));
    }));
    runner->DoStep();
    view->CaptureViewData();
    CHECK(view->output.displayed == 1);
    runner->DoStep();
    view->ShowTraceSnapshot(snapshots.front());
    CHECK(view->output.displayed == 1);
    runner->DoStep();
    view->CaptureViewData();
    CHECK(view->output.displayed == 1);
    CHECK(view->created == 3);
    view->ReturnToLive();
    CHECK(view->output.displayed == 3);
    view->ShowTraceSnapshot(nullptr);
    view->CaptureViewData();
    CHECK_FALSE(view->output.shown);
    view->ReturnToLive();
    CHECK(view->output.shown);
    CHECK(view->output.displayed == 3);
    const auto orphan = snapshots.front();
    view.reset();
    CHECK_NOTHROW(orphan->show());
}

TEST_CASE("Runner forwards per-step nn_trace to every action and notification", "[rfd0170][runner]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    const int kind = GENERATE(0, 1, 2);
    auto env = std::make_shared<TestBatchEnv>("nn-trace", 1, torch::kCPU);
    auto agent = std::make_shared<TestAgent>(torch::kCPU);
    auto notifier = std::make_shared<rl::Notifier>();
    const rl::ActorRequest request{.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
        .device = torch::kCPU, .seed = 170, .actor_key = "train"};
    std::shared_ptr<rl::Runner> runner;
    if (kind == 0) runner = std::make_shared<rl::EvalRunner>(env, agent, notifier, request);
    else if (kind == 1) runner = std::make_shared<rl::SerialTrainRunner>(env, agent, notifier, request);
    else runner = std::make_shared<rl::PipelineTrainRunner>(env, agent, notifier, request);
    std::vector<bool> trace;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        const auto& aux = event.action_info->GetAuxData();
        trace.push_back(aux.contains(kRfd0170TraceInput));
    }));
    // Pipeline の通知は遅れるので、公開経路で3 step進めて同じ入力の通知を得る。
    for (int i = 0; i < 3; ++i) runner->DoStep();
    REQUIRE_FALSE(trace.empty());
    CHECK_FALSE(trace.back());
    for (int i = 0; i < 3; ++i) runner->DoStep({.nn_trace = true});
    CHECK(trace.back());
    trace.clear();
    runner->DoUpdateFrame(3, nullptr, nullptr, {.nn_trace = true});
    CHECK(trace == std::vector<bool>{true, true, true});
    for (int i = 0; i < 3; ++i) runner->DoStep();
    CHECK_FALSE(trace.back());
    if (const auto eval = std::dynamic_pointer_cast<rl::EvalRunner>(runner)) {
        eval->DoStep({}, ForceFirstLane(0, true));
        CHECK(trace.back());
        eval->DoStep({}, ForceFirstLane(0));
        CHECK_FALSE(trace.back());
    }
    runner->Shutdown();
}

TEST_CASE("Configured evaluation sessions never request nn_trace", "[rfd0170][session]")
{
    ScopedRunManagerMetricsLogger metrics_logger;
    auto env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(anet::ConfigData{},
        std::make_shared<NotificationSingleEnvFactory>(), "nn-trace-session", 1, torch::kCPU, 170);
    auto session = std::make_shared<rl::EvalSessionEnv>(env, 3, std::vector<std::string>{});
    auto agent = std::make_shared<TestAgent>(torch::kCPU);
    auto notifier = std::make_shared<rl::Notifier>();
    int notifications = 0;
    notifier->Attach(std::make_shared<rl::FunctionTrainObserver>([&](const rl::TrainEvent& event) {
        ++notifications;
        const auto& aux = event.action_info->GetAuxData();
        CHECK(std::none_of(aux.begin(), aux.end(), [](const auto& entry) {
            return entry.first.starts_with("nn_trace/");
        }));
    }));
    auto runner = std::make_shared<rl::EvalRunner>(session, agent, notifier, rl::ActorRequest{
        .batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(), .device = torch::kCPU,
        .seed = 170, .actor_key = "eval"});
    runner->RunSession({});
    CHECK(notifications == 3);
}
