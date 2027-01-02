#include "anet/test/catch.hpp"

#include "anet/env.hpp"
#include "anet/rl.hpp"
#include "anet/test/util.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include <ATen/record_function.h>
#include <c10/util/ThreadLocalDebugInfo.h>

#include "anet/replay_buffer.hpp"

namespace {

namespace rl = anet::rl;

static_assert(std::is_abstract_v<rl::SingleDiscreteEnv>);
static_assert(std::is_abstract_v<rl::BatchEnv>);
static_assert(std::is_base_of_v<rl::SingleDiscreteEnv, rl::SingleDiscreteEnvBase>);
static_assert(std::is_base_of_v<rl::BatchEnv, rl::BatchEnvBase>);


// ======================================================
// 環境名と Factory
// ======================================================

rl::EnvSpec MakeNameTestEnvSpec()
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

} // namespace

constexpr char kProbeName[] = "probe";
constexpr char kCopyKey[] = "a";
constexpr char kExtraObservation[] = "unexpected_observation";
constexpr char kExpectedObservation[] = "expected shape=[2] dtype=Float";
constexpr char kTimingName[] = "timing";
constexpr char kWorkersName[] = "workers";
constexpr char kSerialName[] = "serial";
constexpr char kCountInfo[] = "first";
constexpr char kRowObservationPrefix[] = "obs";
constexpr char kRowClass[] = "RowWriteEnv";
constexpr char kProbeClass[] = "ObservationProbeEnv";

static rl::EnvSpec MakeRowWriteSpec(int keys)
{
    auto spec = MakeNameTestEnvSpec();
    auto& observations = spec.state_spec.obs_spec;
    auto entry = observations.at(rl::ObsKeys::kVector);
    observations.clear();
    if (keys == 1) {
        entry.type = anet::SpaceType::Grid;
        entry.shape = {84, 84};
    }
    else entry.shape = {32};
    entry.dtype = keys == 1 ? torch::kUInt8 : torch::kInt16;
    for (int i = 0; i < keys; ++i) observations.emplace(std::string(kRowObservationPrefix) + std::to_string(i), entry);
    return spec;
}

static anet::TensorDict MakeRowWriteObservations(const rl::EnvSpec& spec, int lanes)
{
    anet::TensorDict obs;
    for (const auto& [key, entry] : spec.state_spec.obs_spec) {
        auto shape = entry.shape;
        if (lanes) shape.insert(shape.begin(), lanes);
        obs.Set(key, torch::ones(shape, entry.dtype));
    }
    return obs;
}

// 通知はスレッドごとに登録し、測定対象の呼び出しだけを数える。
namespace {
    struct WorkerOperations {
        std::atomic<int> started{0};
        std::atomic<int64_t> count{0};
    };

    struct RowOperationState final : c10::DebugInfoBase {
        int64_t operations = 0;
        std::shared_ptr<WorkerOperations> workers;
    };

    class RowOperationCounter {
    public:
        explicit RowOperationCounter(std::shared_ptr<WorkerOperations> workers = {})
            : state_(std::make_shared<RowOperationState>()), guard_(c10::DebugInfoKind::TEST_INFO, state_)
        {
            state_->workers = std::move(workers);
            handle_ = at::addThreadLocalCallback(at::RecordFunctionCallback(
                [](const at::RecordFunction&) -> std::unique_ptr<at::ObserverContext> {
                    auto* state = static_cast<RowOperationState*>(c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::TEST_INFO));
                    ++state->operations;
                    if (state->workers) state->workers->count.fetch_add(1, std::memory_order_relaxed);
                    return nullptr;
                }));
            (void)torch::ones({1});
            if (!Take()) {
                at::removeCallback(handle_);
                throw std::runtime_error("Missing tensor operation callback");
            }
            if (state_->workers) ++state_->workers->started;
        }
        ~RowOperationCounter() { at::removeCallback(handle_); }
        int64_t Take() { return std::exchange(state_->operations, 0); }
    private:
        std::shared_ptr<RowOperationState> state_;
        c10::DebugInfoGuard guard_;
        at::CallbackHandle handle_;
    };

    class RowPriorityEstimator final : public rl::InitialPriorityEstimator {
    public:
        bool ValidateHint(std::span<const float> hint) const override { return hint.size() == 1; }
        std::optional<float> Estimate(const rl::InitialPriorityEstimateInput& input) const override
        {
            return input.start_hint.front();
        }
    };
} // namespace

TEST_CASE("Replay Push operation counts are independent of lane count", "[rfd0228][op_count]")
{
    const auto keys = GENERATE(1, 42);
    const auto components = GENERATE(1, 2);
    const bool per = GENERATE(false, true);
    const auto count = [&](int lanes) {
        rl::ReplayBufferConfig config;
        config.capacity = lanes * 16;
        config.n_step = 3;
        config.reward_component_count = components;
        config.needs_return_recompute.assign(components, false);
        config.sampler_type = per ? rl::ReplaySamplerType::PRIORITIZED : rl::ReplaySamplerType::UNIFORM;
        if (per) config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
        const auto spec = MakeRowWriteSpec(keys);
        auto replay = rl::CreateReplayBuffer(config, spec, lanes, torch::kCPU, false, 123,
            per ? std::make_unique<RowPriorityEstimator>() : nullptr);
        const auto flags = torch::zeros({lanes}, torch::kBool);
        const auto half = torch::arange(lanes).remainder(2).eq(0);
        rl::BatchState state(MakeRowWriteObservations(spec, lanes), flags, flags, flags);
        auto actions = std::make_shared<rl::BatchActionInfo>(torch::zeros({lanes}, torch::kLong),
            anet::TensorDict{{kCountInfo, torch::ones({lanes})}}, rl::AuxData(),
            per ? std::optional(rl::ReplayInitialPriorityHint(torch::ones({lanes, 1}))) : std::nullopt);
        rl::BatchExperience batch(state, actions,
            components == 1 ? torch::ones({lanes}) : torch::ones({lanes, components}), state);
        const std::vector<float> gammas(components, 0.99f);
        for (int i = 0; i < 4; ++i) {
            batch.state.episode_start = i ? flags : torch::ones_like(flags);
            replay->Push(batch, gammas);
        }
        std::array<int64_t, 4> counts{};
        RowOperationCounter counter;
        for (int i = 0; i < 4; ++i) {
            batch.state.active = i == 1 ? half : torch::Tensor();
            batch.next_state.truncated = i == 2 ? half : flags;
            batch.state.episode_start = i == 3 ? half : flags;
            replay->Push(batch, gammas);
            counts[i] = counter.Take();
        }
        return counts;
    };
    const auto small = count(8);
    const auto large = count(64);
    CAPTURE(keys, components, per);
    CHECK(small == large);
}

namespace {
    class RowWriteEnv final : public rl::SingleDiscreteEnvBase {
    public:
        RowWriteEnv(const std::string& name, int keys, bool done, std::shared_ptr<WorkerOperations> workers)
            : SingleDiscreteEnvBase(name), spec_(MakeRowWriteSpec(keys)), workers_(workers)
        {
            auto obs = MakeRowWriteObservations(spec_, 0);
            reset_ = std::make_shared<rl::SingleResetResult>(rl::SingleState{.obs = obs, .episode_start = true});
            step_ = std::make_shared<rl::SingleStepResult>(1.f, rl::SingleState{.obs = obs, .done = done});
        }

        rl::EnvSpec GetSpec() const override { return spec_; }
        std::shared_ptr<const rl::SingleResetResult> Reset() override { return reset_; }
        std::shared_ptr<const rl::SingleStepResult> Step(int64_t) override
        {
            if (workers_) {
                // 専用プールの worker ごとに最初の Step からスレッド終了まで登録する。
                thread_local const RowOperationCounter counter(workers_);
            }
            return step_;
        }
    public:
        std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
        std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t) const override { return std::nullopt; }
    private:
        rl::EnvSpec spec_;
        std::shared_ptr<WorkerOperations> workers_;
        std::shared_ptr<rl::SingleResetResult> reset_;
        std::shared_ptr<rl::SingleStepResult> step_;
    };

    class RowWriteFactory final : public rl::SingleDiscreteEnvFactory {
    public:
        explicit RowWriteFactory(int keys, bool mixed = false, bool count = false)
            : keys_(keys), mixed_(mixed), count_(count) {}
        std::string GetTargetEnvClassId() const override { return kRowClass; }
        std::shared_ptr<rl::SingleDiscreteEnv> CreateSingleEnv(const anet::ConfigData&, const torch::Device&,
            const std::string& name, std::optional<anet::seed_t>, rl::RunMode, const std::string&) override
        {
            return std::make_shared<RowWriteEnv>(name, keys_, mixed_ && lane_++ % 2 == 0, count_ ? workers : nullptr);
        }
    public:
        std::shared_ptr<WorkerOperations> workers = std::make_shared<WorkerOperations>();
    private:
        int keys_;
        bool mixed_;
        bool count_;
        int lane_ = 0;
    };
} // namespace

TEST_CASE("CPU row write median latency", "[.][rfd0228-timing]")
{
    const bool push = GENERATE(false, true);
    const int lanes = GENERATE(128, 1024);
    const int keys = lanes == 128 ? 1 : (push ? 42 : 47);
    const auto measure = [&](auto operation) {
        using Clock = std::chrono::steady_clock;
        std::array<double, 200> times{};
        for (int i = 0; i < 20; ++i) operation();
        for (auto& elapsed : times) {
            const auto start = Clock::now();
            operation();
            elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        std::sort(times.begin(), times.end());
        std::printf("RFD0228 %s lanes=%d keys=%d median_ms=%.9f\n",
            push ? "Push" : "Step", lanes, keys, (times[99] + times[100]) / 2);
    };
    auto actions = std::make_shared<rl::BatchActionInfo>(torch::zeros({lanes}, torch::kLong));
    if (push) {
        const auto spec = MakeRowWriteSpec(keys);
        rl::ReplayBufferConfig config;
        config.capacity = lanes * 8;
        config.n_step = 3;
        config.sampler_type = rl::ReplaySamplerType::UNIFORM;
        auto replay = rl::CreateReplayBuffer(config, spec, lanes, torch::kCPU, false, 123, nullptr);
        auto flags = torch::zeros({lanes}, torch::kBool);
        rl::BatchState state(MakeRowWriteObservations(spec, lanes), flags, flags, flags);
        rl::BatchExperience batch(state, actions, torch::ones({lanes}), state);
        const std::array<float, 1> gammas{0.99f};
        batch.state.episode_start = torch::ones_like(flags);
        replay->Push(batch, gammas);
        batch.state.episode_start = flags;
        measure([&] { replay->Push(batch, gammas); });
        REQUIRE(replay->Size() > 0);
    } else {
        rl::ThreadPoolDiscreteEnv env(anet::EmptyConfigData, std::make_shared<RowWriteFactory>(keys),
            kTimingName, lanes, torch::Device(torch::kCPU), std::make_shared<anet::PinnedThreadPool>(14, kTimingName), 1);
        REQUIRE(env.Reset());
        measure([&] { env.Step(actions); });
    }
}

// lane 1 だけが指定した時機に異なる観測を返す。ほかの lane は同じ宣言を守る。
namespace {
    class ObservationProbeEnv final : public rl::SingleDiscreteEnvBase {
    public:
        ObservationProbeEnv(const std::string& name, int lane, int fault, int phase, torch::Device device)
            : SingleDiscreteEnvBase(name), lane_(lane), fault_(lane == 1 ? fault : -1), phase_(phase), device_(device) {}

        rl::EnvSpec GetSpec() const override
        {
            auto spec = MakeNameTestEnvSpec();
            spec.state_spec.obs_spec.at(rl::ObsKeys::kVector).shape = {fault_ == 8 ? 3 : 2};
            return spec;
        }
        std::shared_ptr<const rl::SingleResetResult> Reset() override
        {
            return std::make_shared<rl::SingleResetResult>(MakeState(resets_++ ? 2 : 0));
        }
        std::shared_ptr<const rl::SingleStepResult> Step(int64_t) override
        {
            return std::make_shared<rl::SingleStepResult>(lane_ + 0.5f, MakeState(1));
        }
    public:
        std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
        std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t) const override { return std::nullopt; }
    private:
        rl::SingleState MakeState(int phase) const
        {
            const int fault = phase == phase_ ? fault_ : -1;
            const int width = fault == 4 ? 1 : (fault == 5 || fault == 7 || fault == 8 ? 3 : 2);
            auto value = torch::full({width}, 10 * phase + lane_,
                torch::TensorOptions().device(device_).dtype(fault == 6 || fault == 7 ? torch::kFloat64 : torch::kFloat32));
            anet::TensorDict obs;
            if (fault != 0 && fault != 2) obs.Set(rl::ObsKeys::kVector, fault == 3 ? value.to_sparse() : value);
            if (fault == 1 || fault == 2) obs.Set(kExtraObservation, value);
            return {.obs = obs, .done = phase == 1 && lane_ == 1, .truncated = phase == 1 && lane_ == 2,
                .episode_start = phase != 1};
        }
    private:
        int lane_;
        int fault_;
        int phase_;
        torch::Device device_;
        int resets_ = 0;
    };

    class ObservationProbeFactory final : public rl::SingleDiscreteEnvFactory {
    public:
        ObservationProbeFactory(int fault, int phase) : fault_(fault), phase_(phase) {}
        std::string GetTargetEnvClassId() const override { return kProbeClass; }
        std::shared_ptr<rl::SingleDiscreteEnv> CreateSingleEnv(const anet::ConfigData&, const torch::Device& device,
            const std::string& name, std::optional<anet::seed_t>, rl::RunMode, const std::string&) override
        {
            return std::make_shared<ObservationProbeEnv>(name, lane_++, fault_, phase_, device);
        }
    private:
        int fault_;
        int phase_;
        int lane_ = 0;
    };
} // namespace

static std::shared_ptr<rl::BatchEnv> MakeObservationBatch(bool threaded, int fault, int phase, torch::Device device)
{
    auto factory = std::make_shared<ObservationProbeFactory>(fault, phase);
    if (threaded)
        return std::make_shared<rl::ThreadPoolDiscreteEnv>(anet::EmptyConfigData, factory,
            kProbeName, 3, device, std::make_shared<anet::PinnedThreadPool>(2, kProbeName), 1);
    return std::make_shared<rl::VectorizedDiscreteBatchEnv>(anet::EmptyConfigData, factory, kProbeName, 3, device, 1);
}

TEST_CASE("Batch actions require a lane axis", "[rfd0228][env]")
{
    const bool threaded = GENERATE(false, true);
    auto env = MakeObservationBatch(threaded, -1, 0, torch::kCPU);
    env->Reset();
    auto action = std::make_shared<rl::BatchActionInfo>(torch::zeros({1, 3}, torch::kLong));
    CHECK_THROWS(env->Step(action));
}

TEST_CASE("Batch observation errors identify lane and declared shape", "[rfd0228][env]")
{
    const bool threaded = GENERATE(false, true);
    const int fault = GENERATE(0, 1, 2, 3, 4, 5, 6, 7, 8);
    const int phase = fault == 8 ? 0 : GENERATE(0, 1, 2);
    CAPTURE(threaded, fault, phase);
    auto env = MakeObservationBatch(threaded, fault, phase, torch::kCPU);
    if (phase) env->Reset();
    try {
        if (phase) env->Step(std::make_shared<rl::BatchActionInfo>(torch::zeros({3}, torch::kLong)));
        else env->Reset();
    } catch (const std::exception& error) {
        const std::string message = error.what();
        INFO(message);
        CHECK(message.find(env->GetEnvName(1)) != std::string::npos);
        CHECK(message.find("BatchEnv") != std::string::npos);
        if (fault != 1) CHECK(message.find(rl::ObsKeys::kVector) != std::string::npos);
        if (fault == 1 || fault == 2) CHECK(message.find(kExtraObservation) != std::string::npos);
        if (fault >= 3) CHECK(message.find(kExpectedObservation) != std::string::npos);
        if (fault == 3) CHECK(message.find("sparse") != std::string::npos);
        if (fault >= 4) {
            const std::string width = fault == 4 ? "1" : (fault == 6 ? "2" : "3");
            const auto type = fault == 6 || fault == 7 ? "Double" : "Float";
            CHECK(message.find("actual shape=[" + width + "] dtype=" + type) != std::string::npos);
        }
        return;
    }
    FAIL("Expected invalid observation to stop the batch");
}

TEST_CASE("Batch Step tensor operations do not scale with lanes", "[rfd0228][op_count]")
{
    const bool threaded = GENERATE(false, true);
    const int keys = GENERATE(1, 47);
    const auto measure = [&](int lanes) {
        auto factory = std::make_shared<RowWriteFactory>(keys, true, threaded);
        std::shared_ptr<rl::BatchEnv> env;
        if (threaded)
            env = std::make_shared<rl::ThreadPoolDiscreteEnv>(anet::EmptyConfigData, factory, kWorkersName,
                lanes, torch::kCPU, std::make_shared<anet::PinnedThreadPool>(2, kWorkersName), 1);
        else
            env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(anet::EmptyConfigData, factory, kSerialName,
                lanes, torch::kCPU, 1);
        const auto actions = std::make_shared<rl::BatchActionInfo>(torch::zeros({lanes}, torch::kLong));
        env->Reset();
        RowOperationCounter caller;
        env->Step(actions);
        caller.Take();
        if (threaded) REQUIRE(factory->workers->started.load() == 2);
        factory->workers->count = 0;
        for (int i = 0; i < 10; ++i) env->Step(actions);
        return std::pair{caller.Take(), factory->workers->count.load()};
    };
    const auto small = measure(8);
    const auto large = measure(64);
    CAPTURE(threaded, keys);
    CHECK(small.first == large.first);
    CHECK(small.second == large.second);
}

TEST_CASE("Valid observations and flags reach both batch states", "[rfd0228][env]")
{
    const bool threaded = GENERATE(false, true);
    const bool cuda = GENERATE(false, true);
    if (cuda && !torch::cuda::is_available()) SKIP("CUDA unavailable");
    const torch::Device device(cuda ? torch::kCUDA : torch::kCPU);
    auto env = MakeObservationBatch(threaded, -1, 0, device);
    const auto check = [&](const rl::BatchState& state, int lane, int phase) {
        CHECK(state.obs.At(rl::ObsKeys::kVector)[lane].eq(10 * phase + lane).all().item<bool>());
        CHECK(state.done[lane].item<bool>() == (phase == 1 && lane == 1));
        CHECK(state.truncated[lane].item<bool>() == (phase == 1 && lane == 2));
        CHECK(state.episode_start[lane].item<bool>() == (phase != 1));
    };
    const auto reset = env->Reset();
    for (int lane = 0; lane < 3; ++lane) check(reset->state, lane, 0);
    const auto step = env->Step(std::make_shared<rl::BatchActionInfo>(torch::zeros({3}, torch::kLong)));
    for (int lane = 0; lane < 3; ++lane) {
        check(step->next_state, lane, 1);
        check(step->continue_state, lane, lane ? 2 : 1);
        CHECK(step->reward[lane].item<float>() == lane + 0.5f);
    }
}

TEST_CASE("Observation copy describes undefined rows and supports cross-device copy", "[rfd0228][env]")
{
    anet::TensorDict dest{{kCopyKey, torch::zeros({2, 2})}};
    CHECK_THROWS_WITH(dest.CopyBatchItem(1, {{kCopyKey, torch::Tensor()}}, kProbeName),
        Catch::Matchers::ContainsSubstring(kProbeName) && Catch::Matchers::ContainsSubstring("key=a")
        && Catch::Matchers::ContainsSubstring(kExpectedObservation)
        && Catch::Matchers::ContainsSubstring("undefined"));
    if (torch::cuda::is_available()) {
        auto gpu = dest.To(torch::kCUDA);
        gpu.CopyBatchItem(1, {{kCopyKey, torch::ones({2})}}, kProbeName);
        CHECK(gpu.At(kCopyKey).cpu().equal(torch::tensor({{0.f, 0.f}, {1.f, 1.f}})));
    }
}

namespace {


class NameTestSingleEnv final : public rl::SingleDiscreteEnvBase {
public:
    explicit NameTestSingleEnv(
        const std::string& name,
        rl::RunMode run_mode = rl::RunMode::Train,
        std::optional<anet::ConfigData> config_data = std::nullopt)
        : rl::SingleDiscreteEnvBase(name, run_mode, std::move(config_data))
    {
    }

    rl::EnvSpec GetSpec() const override { return MakeNameTestEnvSpec(); }
    std::shared_ptr<const rl::SingleResetResult> Reset() override { return nullptr; }
    std::shared_ptr<const rl::SingleStepResult> Step(int64_t) override { return nullptr; }
public:
    std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t) const override
    {
        return std::nullopt;
    }
public:
    void LogInfo(const std::string& body) { log.info() << body; }
    void LogInfoFromConst(const std::string& body) const { log.info() << body; }
};

class NameTestEnvConfig final : public anet::Config {
public:
    int limit_step = 0;
public:
    NameTestEnvConfig(const anet::ConfigData& config_data, const std::string& config_prefix)
        : Config(config_data, "NameTestSingleEnv", config_prefix)
    {
        ANET_READ_CONFIG(config_data, limit_step);
    }
};

class RecordingSingleEnvFactory final : public rl::SingleDiscreteEnvFactory {
public:
    std::shared_ptr<rl::SingleDiscreteEnv> CreateSingleEnv(
        const anet::ConfigData& config_data, const torch::Device&, const std::string& name,
        std::optional<anet::seed_t>, rl::RunMode run_mode, const std::string& config_prefix) override
    {
        names_.push_back(name);
        const NameTestEnvConfig config(config_data, config_prefix);
        return std::make_shared<NameTestSingleEnv>(name, run_mode, config.GetScopedConfigData());
    }
    std::string GetTargetEnvClassId() const override { return "NameTestSingleEnv"; }
    const std::vector<std::string>& GetNames() const { return names_; }
private:
    std::vector<std::string> names_;
};

class NameTestBatchEnv final : public rl::BatchEnvBase {
public:
    NameTestBatchEnv(
        std::string name, int num_envs, rl::RunMode run_mode = rl::RunMode::Train)
        : rl::BatchEnvBase(std::move(name), num_envs, run_mode)
        , batch_spec_{ num_envs, 1 }
    {
    }

    rl::EnvSpec GetSpec() const override { return {}; }
    rl::BatchEnvSpec GetBatchSpec() const override { return batch_spec_; }
    torch::Device GetDevice() const override { return torch::Device(torch::kCPU); }

    std::shared_ptr<const rl::BatchResetResult> Reset() override { return nullptr; }
    std::shared_ptr<const rl::BatchStepResult> Step(
        std::shared_ptr<rl::BatchActionInfo>) override
    {
        return nullptr;
    }
public:
    std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t) const override
    {
        return std::nullopt;
    }
public:
    void LogInfo(const std::string& body) { log.info() << body; }
private:
    rl::BatchEnvSpec batch_spec_;
};

class RecordingBatchEnvFactory final : public rl::BatchEnvFactory {
public:
    std::shared_ptr<rl::BatchEnv> CreateBatchEnv(
        const anet::ConfigData&, const torch::Device&, const std::string& name,
        std::optional<anet::seed_t>, int num_envs, rl::RunMode run_mode,
        const std::string&) override
    {
        return std::make_shared<NameTestBatchEnv>(name, num_envs, run_mode);
    }
    std::string GetTargetEnvClassId() const override { return "NameTestNativeBatchEnv"; }
};


// ======================================================
// エピソードの集計
// ======================================================

rl::BatchState MakeEpisodeState(
    const std::vector<bool>& done,
    const std::vector<bool>& truncated,
    const std::vector<bool>& episode_start);
rl::PlainBatchStepResult MakeEpisodeStep(
    const std::vector<float>& rewards,
    const std::vector<bool>& done,
    const std::vector<bool>& truncated,
    const std::vector<bool>& continue_episode_start,
    uint32_t n_episode_end);


// ======================================================
// 評価セッション
// ======================================================

struct SessionStep {
    std::vector<float> rewards;
    std::vector<bool> done;
    std::vector<bool> truncated;
    std::vector<float> scores;
};

class ScriptedSessionEnv final : public rl::BatchEnvBase {
public:
    ScriptedSessionEnv(int num_envs, rl::EpisodeScope episode_scope, std::vector<SessionStep> steps)
        : rl::BatchEnvBase("session", num_envs, rl::RunMode::Eval)
        , batch_spec_{
            .num_envs = num_envs,
            .num_threads = 1,
            .episode_scope = episode_scope,
        }
        , steps_(std::move(steps))
    {
    }

    rl::EnvSpec GetSpec() const override { return MakeNameTestEnvSpec(); }
    rl::BatchEnvSpec GetBatchSpec() const override { return batch_spec_; }
    torch::Device GetDevice() const override { return torch::Device(torch::kCPU); }

    std::shared_ptr<const rl::BatchResetResult> Reset() override
    {
        reset_count_++;
        return std::make_shared<rl::PlainBatchResetResult>(
            MakeEpisodeState(
                std::vector<bool>(static_cast<size_t>(batch_spec_.num_envs), false),
                std::vector<bool>(static_cast<size_t>(batch_spec_.num_envs), false),
                std::vector<bool>(static_cast<size_t>(batch_spec_.num_envs), true)),
            std::vector<rl::AuxData>(static_cast<size_t>(batch_spec_.num_envs)));
    }

    std::shared_ptr<const rl::BatchStepResult> Step(std::shared_ptr<rl::BatchActionInfo>) override
    {
        REQUIRE(step_index_ < steps_.size());
        const auto& step = steps_[step_index_++];
        current_scores_ = step.scores;
        uint32_t completed = 0;
        if (batch_spec_.episode_scope == rl::EpisodeScope::PER_LANE) {
            for (size_t lane = 0; lane < step.done.size(); ++lane) {
                if (step.done[lane] || step.truncated[lane]) completed++;
            }
        } else if (step.done[0] || step.truncated[0]) {
            completed = 1;
        }
        std::vector<bool> episode_start(step.done.size());
        for (size_t lane = 0; lane < step.done.size(); ++lane) {
            episode_start[lane] = step.done[lane] || step.truncated[lane];
        }
        class Result final : public rl::BatchStepResult {
        public:
            Result(const rl::PlainBatchStepResult& source, std::vector<float> scores)
                : BatchStepResult(source.reward, source.next_state, source.continue_state,
                    source.n_transitions, source.n_episode_end), scores_(std::move(scores)) {}
        public:
            std::optional<float> GetScalar(const std::string& key, int64_t lane) const override
            {
                if (key == "raw") return 42.0f + static_cast<float>(lane);
                if (key != "score") return BatchStepResult::GetScalar(key, lane);
                if (lane >= 0) return scores_.at(static_cast<size_t>(lane));
                float sum = 0.0f;
                for (float score : scores_) sum += score;
                return sum / static_cast<float>(scores_.size());
            }
        public:
            std::vector<rl::AuxData> GetAuxDataList(int lane = -1) const override
            { return std::vector<rl::AuxData>(lane < 0 ? static_cast<size_t>(reward.size(0)) : 1); }
        private:
            std::vector<float> scores_;
        };
        auto result = std::make_shared<Result>(MakeEpisodeStep(
            step.rewards, step.done, step.truncated, episode_start, completed), step.scores);
        // Step内の自動Resetで、envの今の値が結果と違うことを再現する。
        current_scores_.assign(step.scores.size(), -1000.0f);
        return result;
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override
    {
        if (key == "score") {
            if (index < 0) {
                if (current_scores_.empty()) return std::nullopt;
                float sum = 0.0f;
                for (const float score : current_scores_) sum += score;
                return sum / static_cast<float>(current_scores_.size());
            }
            return current_scores_.at(static_cast<size_t>(index));
        }
        if (key == "raw") return 42.0f + static_cast<float>(index);
        return std::nullopt;
    }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override
    {
        return std::nullopt;
    }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(
        const std::string&, int64_t = -1) const override
    {
        return std::nullopt;
    }
public:
    int GetResetCount() const { return reset_count_; }
private:
    rl::BatchEnvSpec batch_spec_;
    std::vector<SessionStep> steps_;
    size_t step_index_ = 0;
    std::vector<float> current_scores_;
    int reset_count_ = 0;
};

rl::BatchState MakeEpisodeState(
    const std::vector<bool>& done,
    const std::vector<bool>& truncated,
    const std::vector<bool>& episode_start)
{
    const auto num_envs = static_cast<int64_t>(done.size());
    auto make_bool_tensor = [](const std::vector<bool>& values) {
        auto tensor = torch::empty(
            { static_cast<int64_t>(values.size()) }, torch::TensorOptions().dtype(torch::kBool));
        for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
            tensor[i].fill_(values[static_cast<size_t>(i)]);
        }
        return tensor;
    };
    return {
        anet::TensorDict{ { rl::ObsKeys::kVector, torch::zeros({ num_envs, 1 }) } },
        make_bool_tensor(done),
        make_bool_tensor(truncated),
        make_bool_tensor(episode_start)
    };
}

rl::PlainBatchStepResult MakeEpisodeStep(
    const std::vector<float>& rewards,
    const std::vector<bool>& done,
    const std::vector<bool>& truncated,
    const std::vector<bool>& continue_episode_start,
    uint32_t n_episode_end)
{
    const auto num_envs = static_cast<int64_t>(rewards.size());
    return {
        torch::tensor(rewards, torch::TensorOptions().dtype(torch::kFloat32)),
        MakeEpisodeState(done, truncated, std::vector<bool>(rewards.size(), false)),
        MakeEpisodeState(
            std::vector<bool>(rewards.size(), false),
            std::vector<bool>(rewards.size(), false),
            continue_episode_start),
        static_cast<uint32_t>(num_envs),
        n_episode_end,
        std::vector<rl::AuxData>(rewards.size())
    };
}


// ======================================================
// リセットの検査
// ======================================================

// Single Envの操作失敗と、自動Resetをまたぐ結果所有を公開APIで確かめる。
class ResetProbeEnv final : public rl::SingleDiscreteEnvBase,
    public std::enable_shared_from_this<ResetProbeEnv> {
public:
    ResetProbeEnv(const std::string& name, int lane, int mode, std::string failure)
        : SingleDiscreteEnvBase(name), lane_(lane), mode_(mode), failure_(std::move(failure)) {}
    rl::EnvSpec GetSpec() const override { return MakeNameTestEnvSpec(); }
public:
    class ResetResult final : public rl::SingleResetResult {
    public:
        ResetResult(rl::SingleState state, int lane, bool fail_aux)
            : SingleResetResult(std::move(state)), lane_(lane), fail_aux_(fail_aux) {}
        rl::AuxData GetAuxData() const override
        {
            if (fail_aux_) throw std::runtime_error("probe reset aux failure");
            return {{ "counter", torch::tensor(0) }, { "lane", torch::tensor(lane_) }};
        }
    private:
        int lane_;
        bool fail_aux_;
    };
    class StepResult final : public rl::SingleStepResult {
    public:
        StepResult(rl::SingleState state, int counter, int lane)
            : SingleEnvResult({{"counter", torch::tensor(counter)}, {"lane", torch::tensor(lane)}}),
              SingleStepResult(1.0f, std::move(state)) {}
    };
public:
    std::shared_ptr<const rl::SingleResetResult> Reset() override
    {
        if (failure_ == "peer") std::this_thread::sleep_for(std::chrono::milliseconds(10));
        counter_ = 0;
        const int resets = ++reset_count_;
        if (failure_ == "reset" || (failure_ == "ended_reset" && resets > 1))
            throw std::runtime_error("probe reset failure");
        const auto result = std::make_shared<ResetResult>(State(false, false, true), lane_,
            failure_ == "reset_aux" || (failure_ == "ended_aux" && resets > 1));
        ++completed_resets_;
        return result;
    }
    std::shared_ptr<const rl::SingleStepResult> Step(int64_t) override
    {
        if (failure_ == "peer") std::this_thread::sleep_for(std::chrono::milliseconds(10));
        ++counter_;
        if (failure_ == "step") throw std::runtime_error("probe step failure");
        const auto result = std::make_shared<StepResult>(State(mode_ == 0, mode_ == 1 && counter_ == 2, false), counter_, lane_);
        ++completed_steps_;
        return result;
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t = -1) const override
    {
        if (key == "counter") return static_cast<float>(counter_);
        if (key == "completed_resets") return static_cast<float>(completed_resets_.load());
        if (key == "completed_steps") return static_cast<float>(completed_steps_.load());
        return std::nullopt;
    }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override { return std::nullopt; }
private:
    rl::SingleState State(bool done, bool truncated, bool start) const
    {
        return { .obs = anet::TensorDict{{rl::ObsKeys::kVector, torch::tensor({static_cast<float>(counter_)})}},
            .done = done, .truncated = truncated, .episode_start = start };
    }
private:
    int lane_;
    int mode_;
    int counter_ = 0;
    std::string failure_;
    std::atomic<int> reset_count_{0};
    std::atomic<int> completed_resets_{0};
    std::atomic<int> completed_steps_{0};
};

class ResetProbeFactory final : public rl::SingleDiscreteEnvFactory {
public:
    explicit ResetProbeFactory(std::vector<int> modes, std::string failure = {})
        : modes_(std::move(modes)), failure_(std::move(failure)) {}
    std::string GetTargetEnvClassId() const override { return "ResetProbeEnv"; }
    std::shared_ptr<rl::SingleDiscreteEnv> CreateSingleEnv(
        const anet::ConfigData&, const torch::Device&, const std::string& name,
        std::optional<anet::seed_t>, rl::RunMode, const std::string&) override
    {
        const int lane = next_lane_++;
        return std::make_shared<ResetProbeEnv>(name, lane, modes_.at(lane), lane == 0 ? failure_ : (failure_.empty() ? "" : "peer"));
    }
private:
    std::vector<int> modes_;
    std::string failure_;
    int next_lane_ = 0;
};

} // namespace

TEST_CASE("TensorSpec serializes scale and stack axis", "[forwarder]")
{
    const anet::TensorSpec spec{ .shape = { 3 } };
    const auto json = spec.ToJson();
    REQUIRE(json.contains(anet::TensorSpec::kScaleField));
    CHECK(json.at(anet::TensorSpec::kScaleField) == "Scaled");
    REQUIRE(json.contains(anet::TensorSpec::kStackAxisField));
    CHECK(json.at(anet::TensorSpec::kStackAxisField) == false);

    const anet::TensorSpec stacked_spec{
        .shape = { 4, 3 },
        .scale = anet::ValueScale::Unscaled,
        .has_stack_axis = true,
    };
    const auto stacked_json = stacked_spec.ToJson();
    CHECK(stacked_json.at(anet::TensorSpec::kScaleField) == "Unscaled");
    CHECK(stacked_json.at(anet::TensorSpec::kStackAxisField) == true);
}

TEST_CASE("StateSpec rejects integral or discrete unscaled observations", "[forwarder]")
{
    rl::StateSpec state;
    auto& spec = state.obs_spec[rl::ObsKeys::kVector];
    spec.shape = { 2 };
    spec.scale = anet::ValueScale::Unscaled;
    CHECK_NOTHROW(state.AssertSanity());

    SECTION("Integral dtype") {
        spec.dtype = torch::kInt64;
        CHECK_THROWS_WITH(state.AssertSanity(), Catch::Matchers::ContainsSubstring("Unscaled"));
    }
    SECTION("Discrete key") {
        spec.num_classes = 2;
        CHECK_THROWS_WITH(state.AssertSanity(), Catch::Matchers::ContainsSubstring("Unscaled"));
    }
}

TEST_CASE("BatchEnvSpec maps lanes and episode groups", "[env][rfd0210]")
{
    const int lanes = GENERATE(1, 4);
    const auto scope = GENERATE(rl::EpisodeScope::PER_LANE, rl::EpisodeScope::SHARED);
    const rl::BatchEnvSpec spec{ .num_envs = lanes, .num_threads = 1, .episode_scope = scope };
    const bool shared = scope == rl::EpisodeScope::SHARED;
    const int groups = shared ? 1 : lanes;
    REQUIRE(spec.GroupCount() == groups);
    for (int lane = 0; lane < lanes; ++lane) {
        CHECK(spec.GroupOfLane(lane) == (shared ? 0 : lane));
    }
    for (int group = 0; group < groups; ++group) {
        CHECK(spec.LaneOfGroup(group) == group);
        CHECK(spec.EnvIndexOfGroup(group) == (shared ? -1 : group));
    }
}

TEST_CASE("BatchEnvSpec serializes episode scope", "[env][episode_scope]")
{
    CHECK(rl::BatchEnvSpec{ .num_envs = 2, .num_threads = 1 }.ToJson()["episode_scope"] == "per_lane");
    CHECK(rl::BatchEnvSpec{
        .num_envs = 2,
        .num_threads = 1,
        .episode_scope = rl::EpisodeScope::SHARED
    }.ToJson()["episode_scope"] == "shared");
}

TEST_CASE("Episode structure validation distinguishes per-lane and shared groups", "[env][episode_scope]")
{
    NameTestBatchEnv env("episode", 2);
    const rl::BatchEnvSpec per_lane{ .num_envs = 2, .num_threads = 1 };
    const rl::BatchEnvSpec shared{
        .num_envs = 2,
        .num_threads = 1,
        .episode_scope = rl::EpisodeScope::SHARED
    };

    auto both_flags = MakeEpisodeStep({ 1.0f, 2.0f }, { true, false }, { true, false }, { true, false }, 1);
    CHECK(rl::ValidateEpisodeStructure(env.GetName(), per_lane, both_flags) == std::vector<int64_t>{ 0 });

    auto shared_end = MakeEpisodeStep({ 1.0f, 2.0f }, { true, true }, { false, false }, { true, true }, 1);
    CHECK(rl::ValidateEpisodeStructure(env.GetName(), shared, shared_end) == std::vector<int64_t>{ 0 });

    auto both_terminal_flags = MakeEpisodeStep(
        { 1.0f, 2.0f }, { true, true }, { true, true }, { true, true }, 1);
    CHECK(rl::ValidateEpisodeStructure(env.GetName(), shared, both_terminal_flags)
        == std::vector<int64_t>{ 0 });

    rl::PlainBatchResetResult stale_reset(
        MakeEpisodeState({ false, false }, { false, false }, { true, false }),
        std::vector<rl::AuxData>(2));
    CHECK_THROWS_WITH(
        rl::ValidateEpisodeStructure(env.GetName(), per_lane, stale_reset),
        Catch::Matchers::ContainsSubstring("Reset must return a fresh episode group"));

    auto mismatched_mask = MakeEpisodeStep({ 1.0f, 2.0f }, { true, false }, { false, false }, { true, false }, 1);
    CHECK_THROWS_WITH(
        rl::ValidateEpisodeStructure(env.GetName(), shared, mismatched_mask),
        Catch::Matchers::ContainsSubstring("mask=done"));

    auto mismatched_continue = MakeEpisodeStep({ 1.0f, 2.0f }, { true, true }, { false, false }, { true, false }, 1);
    CHECK_THROWS_WITH(
        rl::ValidateEpisodeStructure(env.GetName(), shared, mismatched_continue),
        Catch::Matchers::ContainsSubstring("mask=continue_state.episode_start"));

    auto mismatched_per_lane_continue = MakeEpisodeStep(
        { 1.0f, 2.0f }, { false, true }, { false, false }, { false, false }, 1);
    CHECK_THROWS_WITH(
        rl::ValidateEpisodeStructure(env.GetName(), per_lane, mismatched_per_lane_continue),
        Catch::Matchers::ContainsSubstring("Episode continuation structure mismatch")
        && Catch::Matchers::ContainsSubstring("env='episode'")
        && Catch::Matchers::ContainsSubstring("group=1")
        && Catch::Matchers::ContainsSubstring("lane=1")
        && Catch::Matchers::ContainsSubstring("mask=continue_state.episode_start")
        && Catch::Matchers::ContainsSubstring("expected=1")
        && Catch::Matchers::ContainsSubstring("actual=0"));

    auto wrong_count = MakeEpisodeStep({ 1.0f, 2.0f }, { true, true }, { false, false }, { true, true }, 2);
    CHECK_THROWS_WITH(
        rl::ValidateEpisodeStructure(env.GetName(), shared, wrong_count),
        Catch::Matchers::ContainsSubstring("n_episode_end"));
}

TEST_CASE("EpisodeStatsAccumulator aggregates by episode group", "[env][episode_return]")
{
    rl::EpisodeStatsAccumulator per_lane({ .num_envs = 2, .num_threads = 1 });
    auto first = MakeEpisodeStep({ 1.0f, 10.0f }, { false, false }, { false, false }, { false, false }, 0);
    CHECK(per_lane.Add(first).empty());
    auto second = MakeEpisodeStep({ 2.0f, 20.0f }, { true, false }, { false, false }, { true, false }, 1);
    const auto completed = per_lane.Add(second);
    REQUIRE(completed.size() == 1);
    CHECK(completed[0].group_index == 0);
    CHECK(completed[0].episode_return == 3.0f);
    CHECK(completed[0].episode_steps == 2);

    // 完了した lane は再計数し、未完了 lane は truncated まで累積を続ける。
    auto third = MakeEpisodeStep({ 4.0f, 30.0f }, { true, false }, { false, true }, { true, true }, 2);
    const auto next = per_lane.Add(third);
    REQUIRE(next.size() == 2);
    CHECK(next[0] == rl::CompletedEpisodeResult{ .group_index = 0, .episode_return = 4.0f, .episode_steps = 1 });
    CHECK(next[1] == rl::CompletedEpisodeResult{ .group_index = 1, .episode_return = 60.0f, .episode_steps = 3 });
    CHECK(per_lane.Add(first).empty());
    per_lane.Reset();
    CHECK(per_lane.Add(second)[0].episode_steps == 1);

    rl::EpisodeStatsAccumulator shared({
        .num_envs = 2,
        .num_threads = 1,
        .episode_scope = rl::EpisodeScope::SHARED
    });
    auto shared_step = MakeEpisodeStep({ 3.0f, 4.0f }, { true, true }, { false, false }, { true, true }, 1);
    const auto shared_completed = shared.Add(shared_step);
    REQUIRE(shared_completed.size() == 1);
    CHECK(shared_completed[0].group_index == 0);
    CHECK(shared_completed[0].episode_return == 7.0f);
    CHECK(shared_completed[0].episode_steps == 1);
    CHECK(shared.Add(first).empty());
    const auto shared_next = shared.Add(shared_step);
    CHECK(shared_next[0].episode_steps == 2);
    shared.Reset();
    CHECK(shared.Add(shared_step)[0].episode_steps == 1);
}

TEST_CASE("EvalSessionEnv dynamically grants exactly N per-lane episodes", "[env][eval_session]")
{
    auto inner = std::make_shared<ScriptedSessionEnv>(
        2,
        rl::EpisodeScope::PER_LANE,
        std::vector<SessionStep>{
            { { 1.0f, 10.0f }, { true, true }, { false, false }, { 2.0f, 4.0f } },
            { { 2.0f, 20.0f }, { true, true }, { false, false }, { 6.0f, 8.0f } },
        });
    rl::EvalSessionEnv env(inner, 3, { "mean.score" });

    CHECK_FALSE(env.GetSessionResult().has_value());
    const auto reset = env.Reset();
    CHECK(inner->GetResetCount() == 1);
    CHECK_FALSE(env.GetSessionResult().has_value());
    env.Step(nullptr);
    CHECK(env.LastAdoptedGroups() == std::vector<int64_t>{ 0, 1 });
    CHECK_FALSE(env.GetSessionResult().has_value());
    env.Step(nullptr);
    CHECK(env.LastAdoptedGroups() == std::vector<int64_t>{ 0 });

    const auto result = env.GetSessionResult();
    REQUIRE(result.has_value());
    CHECK(result->episode_returns == std::vector<float>{ 1.0f, 10.0f, 2.0f });
    CHECK(result->episode_steps == std::vector<int64_t>{ 1, 1, 1 });
    CHECK(env.GetScalar("mean.score") == 4.0f);
    CHECK(env.GetScalar("raw", 1) == 43.0f);

    // 全 group が fresh なら cached continue_state を空 AuxData とともに再利用する。
    const auto reused = env.Reset();
    CHECK(env.LastAdoptedGroups().empty());
    CHECK(inner->GetResetCount() == 1);
    CHECK(reused->GetAuxDataList().size() == 2);
    CHECK(reused->GetAuxDataList()[0].empty());
    CHECK(torch::equal(reused->state.episode_start, torch::tensor({ true, true })));
    CHECK_FALSE(env.GetSessionResult().has_value());
}

TEST_CASE("EvalSessionEnv supports shared episodes and resets a partially fresh batch", "[env][eval_session]")
{
    auto shared_inner = std::make_shared<ScriptedSessionEnv>(
        2,
        rl::EpisodeScope::SHARED,
        std::vector<SessionStep>{
            { { 1.0f, 2.0f }, { true, true }, { false, false }, { 0.25f, 0.75f } },
            { { 3.0f, 4.0f }, { true, true }, { false, false }, { 0.5f, 1.5f } },
        });
    rl::EvalSessionEnv shared(shared_inner, 2, { "mean.score" });
    shared.Reset();
    shared.Step(nullptr);
    CHECK(shared.LastAdoptedGroups() == std::vector<int64_t>{ 0 });
    shared.Step(nullptr);
    CHECK(shared.LastAdoptedGroups() == std::vector<int64_t>{ 0 });
    REQUIRE(shared.GetSessionResult().has_value());
    CHECK(shared.GetSessionResult()->episode_returns == std::vector<float>{ 3.0f, 7.0f });
    CHECK(shared.GetSessionResult()->episode_steps == std::vector<int64_t>{ 1, 1 });
    CHECK(shared.GetScalar("mean.score") == 0.75f);

    auto partial_inner = std::make_shared<ScriptedSessionEnv>(
        4,
        rl::EpisodeScope::PER_LANE,
        std::vector<SessionStep>{
            { { 1.0f, 2.0f, 3.0f, 4.0f },
              { true, true, false, false },
              { false, false, false, false },
              { 1.0f, 2.0f, 3.0f, 4.0f } },
        });
    rl::EvalSessionEnv partial(partial_inner, 2, {});
    partial.Reset();
    partial.Step(nullptr);
    REQUIRE(partial.GetSessionResult().has_value());
    partial.Reset();
    CHECK(partial_inner->GetResetCount() == 2);
}

TEST_CASE("EvalSessionEnv waits for every adopted per-lane episode", "[env][eval_session]")
{
    auto inner = std::make_shared<ScriptedSessionEnv>(
        4,
        rl::EpisodeScope::PER_LANE,
        std::vector<SessionStep>{
            { { 1.0f, 10.0f, 100.0f, 1000.0f },
              { true, false, true, false },
              { false, false, false, false },
              { 1.0f, 10.0f, 100.0f, 1000.0f } },
            { { 2.0f, 20.0f, 200.0f, 2000.0f },
              { false, false, false, true },
              { false, false, false, false },
              { 2.0f, 20.0f, 200.0f, 2000.0f } },
            { { 3.0f, 30.0f, 300.0f, 3000.0f },
              { false, true, false, false },
              { false, false, false, false },
              { 3.0f, 30.0f, 300.0f, 3000.0f } },
            { { 1.0f, 10.0f, 100.0f, 1000.0f },
              { true, false, true, false },
              { false, false, false, false },
              { 1.0f, 10.0f, 100.0f, 1000.0f } },
            { { 2.0f, 20.0f, 200.0f, 2000.0f },
              { false, false, false, true },
              { false, false, false, false },
              { 2.0f, 20.0f, 200.0f, 2000.0f } },
            { { 3.0f, 30.0f, 300.0f, 3000.0f },
              { false, true, false, false },
              { false, false, false, false },
              { 3.0f, 30.0f, 300.0f, 3000.0f } },
        });
    rl::EvalSessionEnv env(inner, 2, {});

    env.Reset();
    env.Step(nullptr);
    CHECK(env.LastAdoptedGroups() == std::vector<int64_t>{ 0 });
    CHECK_FALSE(env.GetSessionResult().has_value());
    env.Step(nullptr);
    CHECK(env.LastAdoptedGroups().empty());
    CHECK_FALSE(env.GetSessionResult().has_value());
    env.Step(nullptr);
    CHECK(env.LastAdoptedGroups() == std::vector<int64_t>{ 1 });

    REQUIRE(env.GetSessionResult().has_value());
    CHECK(env.GetSessionResult()->episode_returns == std::vector<float>{ 1.0f, 60.0f });
    CHECK(env.GetSessionResult()->episode_steps == std::vector<int64_t>{ 1, 3 });

    // 部分的に進んだ batch は Reset し、前セッションの steps を混ぜない。
    env.Reset();
    CHECK_FALSE(env.GetSessionResult().has_value());
    env.Step(nullptr);
    env.Step(nullptr);
    env.Step(nullptr);
    REQUIRE(env.GetSessionResult().has_value());
    CHECK(env.GetSessionResult()->episode_steps == std::vector<int64_t>{ 1, 3 });
}

TEST_CASE("EvalSessionEnv keeps the N=1 single-lane trace and scalar identity", "[env][eval_session]")
{
    auto inner = std::make_shared<ScriptedSessionEnv>(
        1,
        rl::EpisodeScope::PER_LANE,
        std::vector<SessionStep>{
            { { 2.5f }, { true }, { false }, { 9.0f } },
        });
    rl::EvalSessionEnv env(inner, 1, { "score" });

    const auto reset = env.Reset();
    CHECK(inner->GetResetCount() == 1);
    CHECK(reset->state.obs.At(rl::ObsKeys::kVector).item<float>() == 0.0f);

    const auto step = env.Step(nullptr);
    CHECK(env.LastAdoptedGroups() == std::vector<int64_t>{ 0 });
    CHECK(step->reward.item<float>() == 2.5f);
    CHECK(step->next_state.done.item<bool>());
    CHECK_FALSE(step->next_state.truncated.item<bool>());
    CHECK(step->continue_state.episode_start.item<bool>());
    REQUIRE(env.GetSessionResult().has_value());
    CHECK(env.GetSessionResult()->episode_returns == std::vector<float>{ 2.5f });
    CHECK(env.GetScalar("score") == 9.0f);
}

TEST_CASE("BatchEnv exposes immutable human-readable lane names", "[env_name]")
{
    NameTestBatchEnv env("train", 3);

    CHECK(env.GetName() == "train");
    CHECK(env.GetEnvName(0) == "env.[train].[0]");
    CHECK(env.GetEnvName(1) == "env.[train].[1]");
    CHECK(env.GetEnvName(2) == "env.[train].[2]");

    CHECK_THROWS_WITH(env.GetEnvName(-1), Catch::Matchers::ContainsSubstring("lane_index=-1"));
    CHECK_THROWS_WITH(env.GetEnvName(3), Catch::Matchers::ContainsSubstring("lane_index=3"));
}

TEST_CASE("Env name and BatchEnv size fail fast when invalid", "[env_name]")
{
    CHECK_THROWS_WITH(NameTestBatchEnv("", 1), Catch::Matchers::ContainsSubstring("must not be empty"));
    CHECK_THROWS_WITH(NameTestBatchEnv("invalid", 0), Catch::Matchers::ContainsSubstring("num_envs=0"));
}

TEST_CASE("Batch wrappers pass stable lane names to every single Env", "[env_name]")
{
    const std::vector<std::string> expected_names = { "env.[batch].[0]", "env.[batch].[1]", "env.[batch].[2]" };

    auto vectorized_factory = std::make_shared<RecordingSingleEnvFactory>();
    rl::VectorizedDiscreteBatchEnv vectorized(
        anet::EmptyConfigData, vectorized_factory, "batch", 3, torch::Device(torch::kCPU), 1);
    CHECK(vectorized.GetName() == "batch");
    CHECK(vectorized_factory->GetNames() == expected_names);

    auto single_worker_factory = std::make_shared<RecordingSingleEnvFactory>();
    rl::ThreadPoolDiscreteEnv single_worker(
        anet::EmptyConfigData,
        single_worker_factory,
        "batch",
        3,
        torch::Device(torch::kCPU),
        std::make_shared<anet::PinnedThreadPool>(1, "env-name-single-worker"),
        1);
    CHECK(single_worker_factory->GetNames() == expected_names);

    auto multi_worker_factory = std::make_shared<RecordingSingleEnvFactory>();
    rl::ThreadPoolDiscreteEnv multi_worker(
        anet::EmptyConfigData,
        multi_worker_factory,
        "batch",
        3,
        torch::Device(torch::kCPU),
        std::make_shared<anet::PinnedThreadPool>(2, "env-name-multi-worker"),
        1);
    CHECK(multi_worker_factory->GetNames() == expected_names);
}

TEST_CASE("Env bases bind immutable names to protected loggers", "[env_name][logger]")
{
    NameTestSingleEnv single("env.[train].[2]");
    const NameTestSingleEnv& const_single = single;
    NameTestBatchEnv batch("eval", 2);
    // 先行テストの背景評価で保留された通知を、このテストの捕捉前に流す。
    wxLog::FlushActive();
    anet::test::LogCaptureGuard logs;

    single.LogInfo("single-body");
    const_single.LogInfoFromConst("const-body");
    batch.LogInfo("batch-body");
    logs.Flush();

    REQUIRE(logs.Records().size() == 3);
    CHECK(logs.Records()[0].message == "env.[train].[2]: single-body");
    CHECK(logs.Records()[1].message == "env.[train].[2]: const-body");
    CHECK(logs.Records()[2].message == "env.[eval]: batch-body");
}

TEST_CASE("Env exposes its immutable injected config snapshot", "[env][config]")
{
    anet::ConfigData injected_config;
    injected_config.Set("NameTestSingleEnv.limit_step", 123);
    NameTestSingleEnv env("env.[train].[0]", rl::RunMode::Train, injected_config);

    const auto actual = env.GetConfigData();
    REQUIRE(actual.has_value());
    CHECK(actual->Get("NameTestSingleEnv.limit_step") == "123");
}

TEST_CASE("Batch wrapper exposes children-inclusive effective config", "[env][config]")
{
    anet::ConfigData config_data;
    config_data.Set("NameTestSingleEnv.limit_step", 10);
    config_data.Set("run.eval.[eval1].env.limit_step", 20);

    auto factory = std::make_shared<RecordingSingleEnvFactory>();
    rl::VectorizedDiscreteBatchEnv env(
        config_data, factory, "eval1", 2, torch::Device(torch::kCPU), 1,
        rl::RunMode::Eval1, "run.eval.[eval1].env");

    const auto actual = env.GetConfigData();
    REQUIRE(actual.has_value());
    CHECK(actual->Get<int>("run.eval.[eval1].env.limit_step") == 20);
    CHECK_FALSE(actual->Has("NameTestSingleEnv.limit_step"));
}

TEST_CASE("EnvSpec checks state and action contracts while ignoring reference info", "[env][spec]")
{
    auto expected = MakeNameTestEnvSpec();
    auto compatible = expected;
    expected.info["dataset"] = "train";
    expected.state_spec.info["note"] = "expected";
    expected.action_spec.info["note"] = "expected";
    compatible.info["dataset"] = "eval";
    compatible.state_spec.info["note"] = "compatible";
    compatible.action_spec.info["note"] = "compatible";
    compatible.reward_range = { -100.0f, 100.0f };

    CHECK_NOTHROW(expected.CheckSameStateActionSpec(compatible));

    auto incompatible_state = compatible;
    incompatible_state.state_spec.obs_spec.at(rl::ObsKeys::kVector).num_classes = 2;
    CHECK_THROWS(expected.CheckSameStateActionSpec(incompatible_state));

    auto incompatible_action = compatible;
    incompatible_action.action_spec.value_labels = { "left", "right" };
    CHECK_THROWS(expected.CheckSameStateActionSpec(incompatible_action));
}

TEST_CASE("EnvSpec serializes auxiliary declarations apart from state and action", "[env][spec][rfd0220]")
{
    constexpr char kAuxSpecField[] = "aux_spec";
    constexpr char kSampleKey[] = "sample";
    const auto expected = MakeNameTestEnvSpec();
    const auto empty = expected.ToJson().at(kAuxSpecField);
    CHECK(empty.is_object());
    CHECK(empty.empty());

    auto declared = expected;
    declared.aux_spec.emplace(kSampleKey, anet::TensorSpec{.shape = {2}, .labels = {"a", "b"}});
    const auto serialized = declared.ToJson().at(kAuxSpecField).at(kSampleKey);
    CHECK(serialized.at("shape") == anet::json::array({2}));
    CHECK(serialized.at("labels") == anet::json::array({"a", "b"}));
    CHECK_NOTHROW(expected.CheckSameStateActionSpec(declared));
}

TEST_CASE("EnvRepository dispatches a per-class native batch factory variant", "[env][factory_variant]")
{
    rl::EnvRepository::Instance().Regist(std::make_shared<RecordingBatchEnvFactory>());
    auto factory = rl::EnvRepository::Instance().GetBatchEnvFactory("NameTestNativeBatchEnv");
    REQUIRE(factory != nullptr);
    auto env = factory->CreateBatchEnv(
        anet::EmptyConfigData, torch::Device(torch::kCPU), "native",
        /*seed=*/1, /*num_envs=*/3, rl::RunMode::Eval1, "eval.override");
    REQUIRE(env != nullptr);
    CHECK(env->GetName() == "native");
    CHECK(env->GetBatchSpec().num_envs == 3);
    CHECK(env->GetRunMode() == rl::RunMode::Eval1);
    CHECK(rl::EnvRepository::Instance().GetSingleDiscreteEnvFactory("NameTestNativeBatchEnv") == nullptr);
}

TEST_CASE("Evaluation sessions accumulate adopted Step results after automatic reset", "[env][rfd0097_session_result]")
{
    const bool shared = GENERATE(false, true);
    auto inner = std::make_shared<ScriptedSessionEnv>(2,
        shared ? rl::EpisodeScope::SHARED : rl::EpisodeScope::PER_LANE,
        std::vector<SessionStep>{{{1,2},{true,true},{false,false},{10,20}}});
    rl::EvalSessionEnv session(inner, shared ? 1 : 2, {"mean.score"});
    session.Reset();
    const auto result = session.Step(std::make_shared<rl::BatchActionInfo>(torch::zeros({2}, torch::kInt64)));
    CHECK(inner->GetScalar("score", 0) == -1000.0f);
    REQUIRE(session.GetSessionResult().has_value());
    CHECK(session.GetScalar("mean.score") == 15.0f);
    CHECK(result->GetScalar("score", shared ? -1 : 0) == (shared ? 15.0f : 10.0f));
}

TEST_CASE("Single results own scalar aux and distinguish unavailable and non-scalar keys", "[env][rfd0097_single_result]")
{
    rl::SingleEnvResult result(rl::AuxData{
        {"score", torch::tensor(7.0f)},
        {"pending", torch::tensor(std::numeric_limits<float>::quiet_NaN())},
        {"image", torch::zeros({2,2})}});
    CHECK(result.GetScalar("score") == 7.0f);
    REQUIRE(result.GetScalar("pending").has_value());
    CHECK(std::isnan(*result.GetScalar("pending")));
    CHECK_FALSE(result.GetScalar("image").has_value());
    CHECK_FALSE(result.GetScalar("unknown").has_value());
    auto copy = result.GetAuxData();
    copy.clear();
    CHECK(result.GetScalar("score") == 7.0f);
}

TEST_CASE("BatchEnv operation failures propagate to the caller", "[env][rfd0097_worker_failure]")
{
    const bool threaded = GENERATE(false, true);
    const std::string failure = GENERATE("reset", "step", "ended_reset");
    auto factory = std::make_shared<ResetProbeFactory>(std::vector<int>{0, 0}, failure);
    std::shared_ptr<rl::BatchEnv> env;
    if (threaded) env = std::make_shared<rl::ThreadPoolDiscreteEnv>(anet::EmptyConfigData, factory,
        "failure-probe", 2, torch::Device(torch::kCPU), std::make_shared<anet::PinnedThreadPool>(2, "failure-probe"), 1);
    else env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(anet::EmptyConfigData, factory,
        "failure-probe", 2, torch::Device(torch::kCPU), 1);
    const auto action = std::make_shared<rl::BatchActionInfo>(torch::zeros({2}, torch::kInt64));
    if (failure == "reset") {
        CHECK_THROWS_WITH(env->Reset(), Catch::Matchers::ContainsSubstring("probe reset"));
        if (threaded) CHECK(env->GetScalar("completed_resets", 1) == 1.0f);
    } else {
        env->Reset();
        CHECK_THROWS_WITH(env->Step(action), Catch::Matchers::ContainsSubstring(failure == "step" ? "probe step" : "probe reset"));
        if (threaded) CHECK(env->GetScalar("completed_steps", 1) == 1.0f);
    }
    env->Shutdown();
}

TEST_CASE("BatchEnv snapshots mixed terminal lanes and empty aux slots", "[env][rfd0097_result_ownership]")
{
    const bool threaded = GENERATE(false, true);
    auto factory = std::make_shared<ResetProbeFactory>(std::vector<int>{0, 1, 2});
    std::shared_ptr<rl::BatchEnv> env;
    if (threaded) env = std::make_shared<rl::ThreadPoolDiscreteEnv>(anet::EmptyConfigData, factory,
        "ownership-probe", 3, torch::Device(torch::kCPU), std::make_shared<anet::PinnedThreadPool>(2, "ownership-probe"), 1);
    else env = std::make_shared<rl::VectorizedDiscreteBatchEnv>(anet::EmptyConfigData, factory,
        "ownership-probe", 3, torch::Device(torch::kCPU), 1);
    env->Reset();
    const auto action = std::make_shared<rl::BatchActionInfo>(torch::zeros({3}, torch::kInt64));
    const auto first = env->Step(action);
    CHECK(first->n_episode_end == 1);
    CHECK(first->GetScalar("counter", 0) == 1.0f);
    CHECK(env->GetScalar("counter", 0) == 0.0f);
    CHECK(first->GetAuxDataList().size() == 3);
    CHECK(first->GetAuxDataList()[2].at("lane").item<int>() == 2);
    const auto second = env->Step(action);
    CHECK(second->n_episode_end == 2);
    CHECK(second->GetScalar("truncated", 1) == 1.0f);
    env->Reset();
    CHECK(first->GetScalar("counter", 1) == 1.0f);
    CHECK(second->GetScalar("counter", 1) == 2.0f);
    CHECK(first->next_state.obs.At(rl::ObsKeys::kVector)[0].item<float>() == 1.0f);
    env->Shutdown();
}
