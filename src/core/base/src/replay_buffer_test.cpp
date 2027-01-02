#include "anet/test/catch.hpp"

#include "anet/log.hpp"
#include "anet/forwarder.hpp"
#include "anet/replay_buffer.hpp"
#include "anet/transfer.hpp"
#include "anet/test/util.hpp"
#include "replay_buffer_impl.hpp"

#include <torch/cuda.h>

#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>


// ======================================================
// ExperienceSamples
// ======================================================

TEST_CASE("ExperienceSamples transfers and visits every populated field in order", "[rfd0128][replay_buffer]")
{
    const bool cuda = GENERATE(false, true);
    if (cuda && !torch::cuda::is_available()) {
        WARN("CUDA unavailable; CPU transfer remains covered.");
        return;
    }
    // 異なる値を全フィールドへ入れ、欠落と並びの変化の両方を検出する。
    constexpr const char* kObservationKey = "observation";
    anet::rl::ExperienceSamples samples;
    samples.obs.Set(kObservationKey, torch::tensor({1.0f}));
    samples.actions = torch::tensor({2.0f});
    samples.target_returns = torch::tensor({3.0f});
    samples.next_state.next_obs.Set(kObservationKey, torch::tensor({4.0f}));
    samples.next_state.terminals = torch::tensor({5.0f});
    samples.n_steps = torch::tensor({6.0f});
    samples.window.lengths = torch::tensor({7.0f});
    samples.window.max_lengths = torch::tensor({8.0f});
    samples.window.returns = torch::tensor({9.0f});
    samples.window.terminals = torch::tensor({10.0f});
    samples.window.truncated = torch::tensor({11.0f});
    samples.window.next_obs.Set(kObservationKey, torch::tensor({12.0f}));
    samples.replay_item_keys = torch::tensor({13}, torch::kInt64);
    samples.replay_index = torch::tensor({19}, torch::kInt64);
    samples.is_weights = torch::tensor({14.0f});
    samples.per_priority_sources = torch::tensor({15}, torch::kInt8);
    samples.info.Set("auxiliary", torch::tensor({16.0f}));
    samples.sampled_rewards = torch::tensor({17.0f});
    samples.sampled_window_rewards = torch::tensor({18.0f});

    const torch::Device device = cuda ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU);
    auto transferred = samples.To(device, false);
    std::vector<float> values;
    transferred.ForEachTensor([&](const torch::Tensor& tensor) {
        values.push_back(tensor.item<float>());
        const bool metadata = values.size() == 13 || values.size() == 14 || values.size() == 16;
        CHECK(tensor.device() == (metadata ? torch::Device(torch::kCPU) : device));
    });
    CHECK(values == (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 19, 14, 15, 16, 17, 18}));
    CHECK(transferred.replay_index.scalar_type() == torch::kInt64);
    CHECK(transferred.replay_item_keys.scalar_type() == torch::kInt64);
    CHECK(transferred.per_priority_sources.scalar_type() == torch::kInt8);
    CHECK(transferred.ToString().find("target_returns") != std::string::npos);
}

TEST_CASE("ExperienceSamples string describes every field including undefined fields", "[rfd0128][replay_buffer]")
{
    const anet::rl::ExperienceSamples samples;
    const auto text = samples.ToString();
    for (const auto* field : {"obs", "actions", "target_returns", "next_state.next_obs", "next_state.terminals",
        "n_steps", "window.lengths", "window.max_lengths", "window.returns", "window.terminals", "window.truncated",
        "window.next_obs", "replay_item_keys", "replay_index", "is_weights", "per_priority_sources", "info",
        "sampled_rewards", "sampled_window_rewards"}) {
        CAPTURE(field);
        CHECK(text.find(field) != std::string::npos);
    }
}

TEST_CASE("ExperienceSamples retains undefined core tensors on CPU and CUDA", "[rfd0128][replay_buffer]")
{
    const int missing = GENERATE(0, 1, 2);
    const bool cuda = GENERATE(false, true);
    if (cuda && !torch::cuda::is_available()) {
        WARN("CUDA unavailable; CPU transfer remains covered.");
        return;
    }
    anet::rl::ExperienceSamples samples;
    samples.actions = torch::zeros({1});
    samples.target_returns = torch::zeros({1});
    samples.next_state.terminals = torch::zeros({1}, torch::kBool);
    if (missing == 0) samples.actions = torch::Tensor{};
    if (missing == 1) samples.target_returns = torch::Tensor{};
    if (missing == 2) samples.next_state.terminals = torch::Tensor{};
    // D7: 転送先によらず未定義を保持する。必須性の判断は利用側へ残す。
    const auto transferred = samples.To(cuda ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU), false);
    CHECK(transferred.actions.defined() == (missing != 0));
    CHECK(transferred.target_returns.defined() == (missing != 1));
    CHECK(transferred.next_state.terminals.defined() == (missing != 2));
}

// ============================================================================
// ReplayBuffer API test coverage model
//
// このファイルの [replay_buffer] テストは、内部 storage 表現ではなく public API
// Push / Sample / Size / UpdatePriorities / visualization accessors の契約を検証する。
// テストを追加するときは、以下の「観点」「条件」「確認事項」の組み合わせを確認し、
// 全直積ではなく、仕様上リスクの高い相互作用を代表シナリオで覆う。
//
// テスト観点:
// - Core transition alignment: Sample が同一 env/time の obs, action, return,
//   next_obs, terminal, n_steps, indices を一貫して返す。
// - Temporal horizons: n_step return と bootstrap next_obs が正しい時点を指す。
// - Episode boundaries: done, truncated, episode_start, unwritten slot, ring wrap を
//   sampleable range と frame stack 境界として正しく扱う。
// - Frame stacking: stack_count と stack_keys に従って過去フレームを積み、境界では
//   crossing せず padding する。
// - Isolation and capacity: multi-env 間で境界や時系列が混ざらず、capacity / wrap 後も
//   有効 index だけを sample する。
// - Priority and decorators: PER metadata / UpdatePriorities / prefetch / transfer が
//   ReplayBuffer の sample 契約を壊さない。
//
// テスト条件:
// - env: single-env / multi-env
// - horizon: n_step=1 / n_step>1 / unroll_steps=0 / unroll_steps>0
// - stack: stack_count=1 / stack_count>1 / stack_keys 指定あり
// - sampler: uniform / PER / fixed-index sampling
// - boundary: 通常遷移 / done / truncated / episode_start / unwritten slot / ring wrap
// - execution: direct buffer / prefetch / CPU transfer / CUDA transfer where available
//
// 確認事項:
// - values: obs, action, target_returns, next_obs, terminal, n_steps に関する 入出力と時系列の整合
// - shapes: stack/unroll/squeeze/TensorDict key ごとの shape 契約
// - sampleability: Size, sampled indices, overwritten slot を sample しないこと
// - boundaries: padding, no-crossing, bootstrap 可否, env 間 isolation
// - metadata: is_weights, per_is_initial_priority, priority visualization/accessors
//
// 運用:
// - TEST_CASE 名と tags は主条件を表す。例: [frame_stack][n_step][done]
// - fixed-index sampling を使える仕様テストでは、乱択ではなく IndexOf で対象 transition を固定する。
// - 1つの代表シナリオで複数の確認事項を assert し、時系列整合をまとめて検証する。
// ============================================================================

namespace {

namespace rl = anet::rl;

constexpr const char* kVectorKey = rl::ObsKeys::kVector;
constexpr const char* kMaskKey = rl::ObsKeys::kActionMask;
constexpr const char* kPolicyInfoKey = "policy_info";

// γはcallerのfixtureが所有し、productionのReplayBufferConfigには渡さない。
struct TestReplayConfig : rl::ReplayBufferConfig {
    float gamma = 0.99f;
    bool stack_mask = true;
};

struct TestBuffer {
    std::shared_ptr<rl::ReplayBuffer> rb;
    TestReplayConfig config;
    int64_t num_envs;
    int64_t capacity_per_env;
};

float StateValue(int64_t env_idx, int64_t time_idx)
{
    return static_cast<float>(env_idx * 100 + time_idx);
}

float TerminalStateValue(int64_t env_idx, int64_t time_idx)
{
    return static_cast<float>(env_idx * 100 + 1000 + time_idx);
}

float RewardValue(int64_t env_idx, int64_t time_idx)
{
    return static_cast<float>((env_idx + 1) * 10 + time_idx);
}

float PolicyInfoValue(int64_t env_idx, int64_t time_idx)
{
    return static_cast<float>(env_idx * 100 + 500 + time_idx);
}

std::vector<float> StateValues(int64_t num_envs, int64_t time_idx)
{
    std::vector<float> values;
    values.reserve(static_cast<size_t>(num_envs));
    for (int64_t env = 0; env < num_envs; ++env) {
        values.push_back(StateValue(env, time_idx));
    }
    return values;
}

std::vector<float> TerminalStateValues(int64_t num_envs, int64_t time_idx)
{
    std::vector<float> values;
    values.reserve(static_cast<size_t>(num_envs));
    for (int64_t env = 0; env < num_envs; ++env) {
        values.push_back(TerminalStateValue(env, time_idx));
    }
    return values;
}

std::vector<float> RewardValues(int64_t num_envs, int64_t time_idx)
{
    std::vector<float> rewards;
    rewards.reserve(static_cast<size_t>(num_envs));
    for (int64_t env = 0; env < num_envs; ++env) {
        rewards.push_back(RewardValue(env, time_idx));
    }
    return rewards;
}

std::vector<float> PolicyInfoValues(int64_t num_envs, int64_t time_idx)
{
    std::vector<float> values;
    values.reserve(static_cast<size_t>(num_envs));
    for (int64_t env = 0; env < num_envs; ++env) {
        values.push_back(PolicyInfoValue(env, time_idx));
    }
    return values;
}

std::vector<bool> BoolValues(int64_t num_envs, bool value)
{
    return std::vector<bool>(static_cast<size_t>(num_envs), value);
}

torch::Tensor FloatVector(const std::vector<float>& values)
{
    return torch::tensor(values, torch::TensorOptions().dtype(torch::kFloat32));
}

torch::Tensor FloatColumn(const std::vector<float>& values)
{
    return FloatVector(values).reshape({ static_cast<int64_t>(values.size()), 1 });
}

torch::Tensor MaskTensor(const std::vector<float>& values)
{
    auto mask = torch::empty({ static_cast<int64_t>(values.size()), 2 }, torch::TensorOptions().dtype(torch::kFloat32));
    auto acc = mask.accessor<float, 2>();
    for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
        acc[i][0] = values[static_cast<size_t>(i)];
        acc[i][1] = values[static_cast<size_t>(i)] + 0.25f;
    }
    return mask;
}

torch::Tensor BoolTensor(const std::vector<bool>& values)
{
    auto tensor = torch::empty({ static_cast<int64_t>(values.size()) }, torch::TensorOptions().dtype(torch::kBool));
    auto acc = tensor.accessor<bool, 1>();
    for (int64_t i = 0; i < static_cast<int64_t>(values.size()); ++i) {
        acc[i] = values[static_cast<size_t>(i)];
    }
    return tensor;
}

anet::TensorDict MakeObs(const std::vector<float>& values, bool include_mask = false)
{
    anet::TensorDict obs;
    obs.Set(kVectorKey, FloatColumn(values));
    if (include_mask) {
        obs.Set(kMaskKey, MaskTensor(values));
    }
    return obs;
}

rl::EnvSpec MakeEnvSpec(bool include_mask = false)
{
    anet::TensorSpec vector_spec;
    vector_spec.type = anet::SpaceType::Vector;
    vector_spec.shape = { 1 };
    vector_spec.dtype = torch::kFloat32;

    rl::EnvSpec spec;
    spec.state_spec.obs_spec[kVectorKey] = vector_spec;

    if (include_mask) {
        anet::TensorSpec mask_spec;
        mask_spec.type = anet::SpaceType::Vector;
        mask_spec.shape = { 2 };
        mask_spec.dtype = torch::kFloat32;
        spec.state_spec.obs_spec[kMaskKey] = mask_spec;
    }

    spec.action_spec.is_discrete = true;
    spec.action_spec.value_labels = { "a0", "a1" };
    spec.reward_range = { -1000.0f, 1000.0f };
    return spec;
}

rl::BatchExperience MakeBatch(
    const std::vector<float>& state_values,
    const std::vector<float>& next_values,
    const std::vector<float>& rewards,
    const std::vector<bool>& next_done,
    const std::vector<bool>& next_truncated,
    const std::vector<bool>& episode_start,
    bool include_mask = false,
    anet::TensorDict action_info_dict = anet::TensorDict(),
    std::optional<rl::ReplayInitialPriorityHint> replay_initial_priority_hint = std::nullopt)
{
    const int64_t num_envs = static_cast<int64_t>(state_values.size());

    rl::BatchState state(
        MakeObs(state_values, include_mask),
        BoolTensor(BoolValues(num_envs, false)),
        BoolTensor(BoolValues(num_envs, false)),
        BoolTensor(episode_start));

    rl::BatchState next_state(
        MakeObs(next_values, include_mask),
        BoolTensor(next_done),
        BoolTensor(next_truncated),
        BoolTensor(BoolValues(num_envs, false)));

    auto actions = torch::zeros({ num_envs }, torch::TensorOptions().dtype(torch::kInt64));
    auto action_info = std::make_shared<rl::BatchActionInfo>(
        actions, action_info_dict, rl::AuxData(), std::move(replay_initial_priority_hint));

    return rl::BatchExperience(state, action_info, FloatVector(rewards), next_state);
}

TestReplayConfig MakeConfig(
    int64_t capacity,
    int n_step = 1,
    float gamma = 0.99f,
    int stack_count = 1,
    rl::ReplaySamplerType sampler_type = rl::ReplaySamplerType::PRIORITIZED)
{
    TestReplayConfig config;
    config.capacity = capacity;
    config.n_step = n_step;
    config.gamma = gamma;
    if (stack_count > 1)
        config.series_ranges.push_back({.key = kVectorKey, .name = kVectorKey, .first = 1 - stack_count});
    config.sampler_type = sampler_type;
    config.per.initial_priority.fixed.value = 1.0f;
    return config;
}

std::shared_ptr<rl::EpisodeReplayBuffer> MakeEpisodeReplay(
    const TestReplayConfig& config, int64_t num_envs, bool include_mask = false, uint64_t seed = 123,
    std::unique_ptr<rl::InitialPriorityEstimator> initial_priority_estimator = nullptr)
{
    auto replay_config = config;
    if (include_mask && config.stack_mask && config.series_ranges.size() == 1) {
        replay_config.series_ranges.push_back({.key = kMaskKey, .name = kMaskKey,
            .first = config.series_ranges.front().first});
    }
    return rl::CreateReplayBuffer(replay_config, MakeEnvSpec(include_mask), num_envs, torch::kCPU, false,
        seed, std::move(initial_priority_estimator));
}

TestBuffer MakeBuffer(
    const TestReplayConfig& config,
    int64_t num_envs,
    bool include_mask = false,
    uint64_t seed = 123,
    std::unique_ptr<rl::InitialPriorityEstimator> initial_priority_estimator = nullptr)
{
    TestBuffer out;
    out.config = config;
    out.num_envs = num_envs;
    out.capacity_per_env = config.capacity / num_envs;
    out.rb = MakeEpisodeReplay(config, num_envs, include_mask, seed, std::move(initial_priority_estimator));
    return out;
}

} // namespace

constexpr char kFirstInfo[] = "first";
constexpr char kLateInfo[] = "late";
constexpr char kTestDataFolder[] = "testdata";
constexpr char kReplaySnapshotPrefix[] = "rfd0228/replay-";
constexpr char kReplaySnapshotExtension[] = ".txt";

// 乱数を消費せずに、未確定の行と終端専用の行も含めて読み出す。
namespace {
    class EmptyReplaySampler final : public rl::ReplayExperienceSampler {
    public:
        rl::IndexSampleResult SampleIndices(int64_t, const torch::Tensor&, float) override
        {
            return {.flat_slot_indices = torch::empty({0}, torch::kLong)};
        }
        torch::Tensor SampleWindowLengths(const torch::Tensor&) override { return {}; }
    };

    struct ReplaySnapshot {
        std::vector<int64_t> exact;
        std::vector<float> values;
    };

    class ReplaySnapshotExtractor final : public rl::ExperienceSampleExtractor {
    public:
        ReplaySnapshotExtractor(int lanes, int components) : lanes_(lanes), components_(components) {}
        void ExtractSamples(rl::ExperienceSamples&, const rl::ReplayExperienceStorage& storage,
            const rl::IndexSampleResult&, int, rl::ReplayExperienceSampler&, std::span<const float>) const override
        {
            snapshots.assign(lanes_, {});
            for (int lane = 0; lane < lanes_; ++lane) {
                auto& [exact, values] = snapshots[lane];
                for (int slot = 0; slot < 8; ++slot) {
                    const auto time = storage.GetTimeForSlot(lane, slot);
                    exact.push_back(time);
                    if (time < 0) continue;
                    const std::array<anet::LaneTimeIndex, 1> rows{{{.lane = lane, .time = time}}};
                    exact.push_back(storage.GatherObservations(rows).At(kVectorKey).item<int64_t>());
                    exact.push_back(storage.GatherActions(rows).item<int64_t>());
                    auto info = storage.GatherInfo(rows);
                    exact.push_back(info.size());
                    for (const auto key : {kFirstInfo, kLateInfo})
                        if (info.Contains(key)) exact.push_back(info.At(key).item<int64_t>());
                    exact.push_back(storage.IsHistoryStart(lane, slot));
                    exact.push_back(storage.GetStepFlags(lane, slot));
                    exact.push_back(storage.GetTerminals()[lane][slot].item<bool>());
                    exact.push_back(storage.GetActualNSteps()[lane][slot].item<int64_t>());
                    storage.SampleEpisodeDiscountedReturns(info, torch::tensor({lane * 8 + slot}, torch::kLong), 0);
                    exact.push_back(info.At(rl::kEpisodeDiscountedReturnKnownKey).item<bool>());
                    values.push_back(info.At(rl::kEpisodeDiscountedReturnKey).item<float>());
                    for (int c = 0; c < components_; ++c) {
                        values.push_back(storage.GetStepReward(lane, slot, c));
                        values.push_back(storage.GetTargetReturns()[lane][slot].reshape({-1})[c].item<float>());
                    }
                }
            }
        }
    public:
        mutable std::vector<ReplaySnapshot> snapshots;
    private:
        int lanes_;
        int components_;
    };

    struct ReplaySnapshotFixture {
        ReplaySnapshotFixture(int lanes, const TestReplayConfig& config)
            : extractor(std::make_shared<ReplaySnapshotExtractor>(lanes, config.reward_component_count)),
              replay(config, MakeEnvSpec(), lanes, rl::CreateNStepQueueController(3),
                  rl::CreateDefaultExperienceBuilder(), std::make_shared<EmptyReplaySampler>(), nullptr,
                  extractor, nullptr, torch::kCPU, false) {}

        const std::vector<ReplaySnapshot>& Read(std::span<const float> gammas)
        {
            rl::ExperienceSamples samples;
            replay.Sample(samples, 0, 0, gammas);
            return extractor->snapshots;
        }

        std::shared_ptr<ReplaySnapshotExtractor> extractor;
        rl::DefaultReplayBuffer replay;
    };
} // namespace

TEST_CASE("Replay preserves all written rows across inactive lanes and wrapping truncations", "[rfd0228][replay_buffer]")
{
    const int components = GENERATE(1, 2);
    auto config = MakeConfig(32, 3, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.reward_component_count = components;
    config.needs_return_recompute.assign(components, false);
    config.episode_discounted_returns = {{.include_truncated = true}};
    const std::vector<float> gammas(components, 0.5f);
    ReplaySnapshotFixture all(4, config);
    auto single_config = config;
    single_config.capacity = 8;
    std::vector<std::unique_ptr<ReplaySnapshotFixture>> singles;
    for (int i = 0; i < 4; ++i) singles.push_back(std::make_unique<ReplaySnapshotFixture>(1, single_config));
    const auto uniform = MakeEpisodeReplay(config, 4);
    config.sampler_type = rl::ReplaySamplerType::PRIORITIZED;
    const auto prioritized = MakeEpisodeReplay(config, 4);
    std::ifstream baseline(std::filesystem::path(__FILE__).parent_path().parent_path() / kTestDataFolder /
        (kReplaySnapshotPrefix + std::to_string(components) + kReplaySnapshotExtension));
    REQUIRE(baseline.good());
    const auto check_integer = [&](int64_t value) {
        int64_t expected = 0;
        REQUIRE(static_cast<bool>(baseline >> expected));
        REQUIRE(value == expected);
    };
    const auto check_float = [&](float value) {
        float expected = 0;
        REQUIRE(static_cast<bool>(baseline >> expected));
        REQUIRE(std::abs(value - expected) <= 1e-5f);
    };
    std::array<bool, 4> start{true, true, true, true};
    for (int step = 0; step < 40; ++step) {
        CAPTURE(step, components);
        // lane 0 は 8 回目で先頭を終端行で上書きする。その回は lane 1 を休ませる。
        auto make = [&](int first, int count) {
            std::vector<float> obs, next, rewards, extra;
            std::vector<bool> done, truncated, starts, active;
            for (int lane = first; lane < first + count; ++lane) {
                const int value = step * 4 + lane + 1;
                obs.push_back(static_cast<float>(value));
                next.push_back(static_cast<float>(value + 500));
                rewards.push_back(value / 256.f);
                extra.push_back(-value / 256.f);
                starts.push_back(start[lane]);
                active.push_back(!(lane == 1 && step == 7) && !(lane == 2 && step % 5 == 3));
                truncated.push_back(lane == 0 ? step == 7 || step == 30 : (step + lane) % 9 == 0);
                done.push_back(!truncated.back() && step % 13 == 12 - lane);
            }
            anet::TensorDict info{{kFirstInfo, FloatVector(obs)}};
            if (step >= 6) info.Set(kLateInfo, FloatVector(next));
            auto batch = MakeBatch(obs, next, rewards, done, truncated, starts, false, info);
            batch.action->GetAction().copy_(FloatVector(obs).to(torch::kLong).remainder(2));
            batch.state.active = BoolTensor(active);
            if (components == 2) batch.reward = torch::stack({batch.reward, FloatVector(extra)}, 1);
            return batch;
        };
        auto batch = make(0, 4);
        all.replay.Push(batch, gammas);
        uniform->Push(batch, gammas);
        prioritized->Push(batch, gammas);
        const auto& rows = all.Read(gammas);
        for (int lane = 0; lane < 4; ++lane) {
            CAPTURE(lane);
            auto one = make(lane, 1);
            singles[lane]->replay.Push(one, gammas);
            const auto& reference = singles[lane]->Read(gammas).front();
            REQUIRE(rows[lane].exact == reference.exact);
            REQUIRE(rows[lane].values == reference.values);
            for (auto v : rows[lane].exact) check_integer(v);
            for (auto v : rows[lane].values) check_float(v);
            if (one.state.active.item<bool>())
                start[lane] = one.next_state.done.item<bool>() || one.next_state.truncated.item<bool>();
        }
    }
    for (auto& replay : {uniform, prioritized}) {
        for (int draw = 0; draw < 5; ++draw) {
            rl::ExperienceSamples samples;
            replay->Sample(samples, 4, 0.6f, gammas);
            for (int i = 0; i < 4; ++i) {
                check_integer(samples.replay_item_keys[i].item<int64_t>());
                check_float(samples.is_weights[i].item<float>());
                for (int c = 0; c < components; ++c)
                    check_float(samples.target_returns.reshape({4, components})[i][c].item<float>());
            }
        }
    }
    baseline >> std::ws;
    CHECK(baseline.eof());
}

TEST_CASE("Replay validates active rows before extending any column", "[rfd0228][replay_buffer]")
{
    const int scenario = GENERATE(0, 1, 2, 3, 4, 5, 6, 7, 8);
    auto config = MakeConfig(32, 3, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.episode_discounted_returns.emplace_back();
    ReplaySnapshotFixture fixture(4, config);
    const std::array gammas{0.5f};
    auto make = [](bool first) {
        return MakeBatch({1, 2, 3, 4}, {5, 6, 7, 8}, {1, 1, 1, 1}, BoolValues(4, false),
            BoolValues(4, false), BoolValues(4, first), false,
            {{first ? kFirstInfo : kLateInfo, torch::ones({4})}});
    };
    if (scenario == 5) {
        config.reward_component_count = 2;
        config.needs_return_recompute.assign(2, false);
        ReplaySnapshotFixture multi(4, config);
        auto invalid = make(true);
        invalid.reward = torch::ones({2, 4});
        const std::array<float, 2> discounts{0.5f, 0.5f};
        REQUIRE_THROWS(multi.replay.Push(invalid, discounts));
    }
    fixture.replay.Push(make(true), gammas);
    const auto before = fixture.Read(gammas);
    auto batch = make(false);
    if (scenario == 0 || scenario == 2) batch.state.obs.Set(kVectorKey, torch::zeros({4, 2}));
    if (scenario == 1) batch.state.episode_start[3].fill_(true);
    if (scenario == 2) batch.state.active = torch::zeros({4}, torch::kBool);
    if (scenario == 5) batch.reward = batch.reward.view({2, 2});
    if (scenario == 6) batch.state.episode_start = batch.state.episode_start.view({2, 2});
    if (scenario == 7) batch.next_state.done = batch.next_state.done.view({2, 2});
    if (scenario == 8) batch.next_state.truncated = batch.next_state.truncated.view({2, 2});
    if (scenario == 3 || scenario == 4) {
        batch.next_state.truncated[3].fill_(true);
        batch.next_state.obs.Set(kVectorKey, torch::zeros({4, 2}));
        if (scenario == 3) batch.state.active = torch::tensor({true, true, true, false});
    }
    if (scenario == 2 || scenario == 3) REQUIRE_NOTHROW(fixture.replay.Push(batch, gammas));
    else REQUIRE_THROWS(fixture.replay.Push(batch, gammas));
    const auto& after = fixture.Read(gammas);
    for (int lane = 0; lane < 4; ++lane) {
        CAPTURE(scenario, lane);
        if (scenario == 3) {
            CHECK(after[lane].values.size() == (lane == 3 ? 1 : 2) * before[lane].values.size());
        } else {
            CHECK(after[lane].exact == before[lane].exact);
            CHECK(after[lane].values == before[lane].values);
        }
    }
}

static int64_t PushStorageRow(rl::ReplayExperienceStorage& storage, const anet::TensorDict& obs,
    const torch::Tensor& action, const anet::TensorDict& info, bool start)
{
    return storage.PushRows(std::array<int64_t, 1>{0}, obs.Unsqueeze(0), action.unsqueeze(0),
        info.Unsqueeze(0), std::array<uint8_t, 1>{static_cast<uint8_t>(start)}, {}, 0).front();
}

namespace {

class AbsoluteActorPriorityEstimator final : public rl::InitialPriorityEstimator {
public:
    bool ValidateHint(std::span<const float> hint) const override
    {
        if (hint.size() != 3) {
            ANET_SYSTEM_ERROR("AbsoluteActorPriorityEstimator expected a three-column test hint. actual=" << hint.size());
        }
        return std::ranges::all_of(hint, [](float value) { return std::isfinite(value); });
    }
    std::optional<float> Estimate(const rl::InitialPriorityEstimateInput& input) const override
    {
        if (input.terminal && !input.bootstrap_hint.empty()) {
            ANET_SYSTEM_ERROR("Terminal priority estimation must receive an empty bootstrap hint.");
        }
        if (!input.terminal && input.bootstrap_hint.empty()) {
            ANET_SYSTEM_ERROR("Non-terminal priority estimation requires a bootstrap hint.");
        }
        const float target = input.target_return
            + (input.terminal ? 0.0f : input.discount * input.bootstrap_hint[1]);
        return std::abs(input.start_hint[0] - target);
    }
};

class ConstantInitialPriorityEstimator final : public rl::InitialPriorityEstimator {
public:
    explicit ConstantInitialPriorityEstimator(std::optional<float> result, std::shared_ptr<int> calls = {})
        : result_(result), calls_(std::move(calls))
    {
    }

    bool ValidateHint(std::span<const float> hint) const override
    {
        if (hint.size() != 1) {
            ANET_SYSTEM_ERROR("ConstantInitialPriorityEstimator expected a one-column test hint. actual=" << hint.size());
        }
        return std::isfinite(hint[0]);
    }
    std::optional<float> Estimate(const rl::InitialPriorityEstimateInput&) const override
    {
        if (calls_) ++*calls_;
        return result_;
    }
private:
    std::optional<float> result_;
    std::shared_ptr<int> calls_;
};

class RecordingPriorityStore final : public rl::ReplayPriorityStore {
public:
    struct InitialWrite {
        int64_t flat_slot_index = 0;
        std::optional<float> raw_priority;
        rl::ReplayPrioritySource source = rl::ReplayPrioritySource::NONE;
    };
public:
    void InvalidateSlot(int64_t flat_slot_index) override
    {
        invalidated_slots.push_back(flat_slot_index);
    }

    void SetRawInitialPriority(
        int64_t flat_slot_index, float raw_priority, rl::ReplayPrioritySource source) override
    {
        initial_writes.push_back(InitialWrite{
            .flat_slot_index = flat_slot_index,
            .raw_priority = raw_priority,
            .source = source,
        });
    }

    void SetMaxInitialPriority(int64_t flat_slot_index) override
    {
        initial_writes.push_back(InitialWrite{
            .flat_slot_index = flat_slot_index,
            .raw_priority = std::nullopt,
            .source = rl::ReplayPrioritySource::MAX_INITIAL,
        });
    }

    rl::ReplayPriorityUpdateResult ApplyLearnerPriorities(
        const std::vector<int64_t>&, const std::vector<float>&) override
    {
        return {};
    }
public:
    std::optional<float> GetScalar(const std::string&) const override { return std::nullopt; }
public:
    std::optional<torch::Tensor> GetPriorityTensor(int64_t) const override { return std::nullopt; }
    torch::Tensor GatherPriorityRows(const torch::Tensor&) const override { return torch::Tensor(); }
public:
    std::vector<int64_t> invalidated_slots;
    std::vector<InitialWrite> initial_writes;
};

std::vector<int64_t> TensorToInt64Vector(const torch::Tensor& tensor)
{
    auto cpu = tensor.cpu().contiguous();
    auto ptr = cpu.data_ptr<int64_t>();
    return std::vector<int64_t>(ptr, ptr + cpu.numel());
}

std::vector<float> TensorToFloatVector(const torch::Tensor& tensor)
{
    auto cpu = tensor.detach().cpu().to(torch::kFloat32).reshape({ -1 }).contiguous();
    auto ptr = cpu.data_ptr<float>();
    return std::vector<float>(ptr, ptr + cpu.numel());
}

rl::ReplayInitialPriorityHintRow MakeHintRow(std::initializer_list<float> values)
{
    rl::ReplayInitialPriorityHintRow row;
    row.reserve(values.size());
    for (float value : values) row.push_back(value);
    return row;
}

void MarkLogicalZeroSampleable(rl::ValidIndexManager* manager)
{
    manager->MarkWritten(0, 0);
    manager->AdvanceWriteCursor(0);
    manager->MarkWritten(0, 1);
    manager->AdvanceWriteCursor(0);
    manager->MarkValid(0);
}

bool WaitForFlag(const std::atomic<bool>& flag, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!flag.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return flag.load();
}

template<class Base>
class BlockingReplayBufferBase : public Base {
public:
    explicit BlockingReplayBufferBase(bool block_first_sample = false, bool block_second_sample = true)
        : block_first_sample(block_first_sample)
        , block_second_sample(block_second_sample)
    {
    }

    void Push(const rl::BatchExperience& batch_exp, std::span<const float> gammas) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        push_called_before_first_sample_finished = first_sample_started && !first_sample_finished;
        push_called_before_second_sample_finished = second_sample_started && !second_sample_finished;
        last_pushed_gammas.assign(gammas.begin(), gammas.end());
        last_pushed_reward = batch_exp.reward.defined() ? batch_exp.reward.clone() : torch::Tensor();
        last_pushed_state_obs = batch_exp.state.obs.Contains(kVectorKey)
            ? batch_exp.state.obs.At(kVectorKey).clone()
            : torch::Tensor();
        ++push_count;
        cv.notify_all();
    }

    void Sample(rl::ExperienceSamples& out_samples, int64_t minibatch_size, float, std::span<const float> gammas) const override
    {
        int call_index = 0;
        {
            std::unique_lock<std::mutex> lock(mutex);
            call_index = ++sample_count;
            push_count_at_sample_start.push_back(push_count);
            cv.notify_all();
            if (call_index == 1 && block_first_sample) {
                first_sample_started = true;
                cv.notify_all();
                cv.wait(lock, [&] { return release_first_sample; });
                first_sample_finished = true;
                cv.notify_all();
            }
            if (call_index == 2 && block_second_sample) {
                second_sample_started = true;
                cv.notify_all();
                cv.wait(lock, [&] { return release_second_sample; });
                second_sample_finished = true;
                cv.notify_all();
            }
            sampled_gammas.emplace_back(gammas.begin(), gammas.end());
        }

        anet::TensorDict obs;
        obs.Set(kVectorKey, torch::zeros({ minibatch_size, 1 }, torch::TensorOptions().dtype(torch::kFloat32)));
        out_samples.obs = obs;
        out_samples.actions = torch::zeros({ minibatch_size }, torch::TensorOptions().dtype(torch::kInt64));
        out_samples.target_returns = torch::zeros({ minibatch_size }, torch::TensorOptions().dtype(torch::kFloat32));
        out_samples.next_state.next_obs = obs;
        out_samples.next_state.terminals = torch::zeros({ minibatch_size }, torch::TensorOptions().dtype(torch::kBool));
        out_samples.n_steps = torch::ones({ minibatch_size }, torch::TensorOptions().dtype(torch::kInt64));
        out_samples.replay_item_keys = torch::full({ minibatch_size }, call_index, torch::TensorOptions().dtype(torch::kInt64));
        out_samples.is_weights = torch::ones({ minibatch_size }, torch::TensorOptions().dtype(torch::kFloat32));
    }

    bool SampleUniqueUniform(
        rl::ExperienceSamples& out_samples, int64_t batch_size, anet::RandomGenerator&, std::span<const float> gammas) const override
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++unique_sample_count;
        push_count_at_unique_sample = push_count;
        out_samples.replay_item_keys = torch::full(
            { batch_size }, 100 + push_count, torch::TensorOptions().dtype(torch::kInt64));
        out_samples.is_weights = torch::ones(
            { batch_size }, torch::TensorOptions().dtype(torch::kFloat32));
        cv.notify_all();
        return true;
    }

    rl::SamplingHistoryProbeResult ProbeSamplingHistory(
        const rl::SamplingHistoryProbeRequest& request, anet::RandomGenerator* random, std::span<const float> gammas) const override
    {
        rl::SamplingHistoryProbeResult result;
        if (request.unsampled_batch_size) {
            rl::ExperienceSamples samples;
            SampleUniqueUniform(samples, *request.unsampled_batch_size, *random, gammas);
            result.unsampled = std::move(samples);
        }
        return result;
    }

    const anet::TensorSpecMap& GetSampleObsSpecs() const override { return sample_obs_specs; }
    int64_t Size() const override
    {
        return size_value;
    }

    rl::ReplayPriorityUpdateResult UpdatePriorities(
        const std::vector<int64_t>&, const std::vector<float>&) override
    {
        std::lock_guard<std::mutex> lock(mutex);
        update_called_before_second_sample_finished = second_sample_started && !second_sample_finished;
        ++update_count;
        cv.notify_all();
        return priority_update_result;
    }
public:
    std::optional<float> GetScalar(const std::string& key, int64_t) const override
    {
        if (key == rl::ReplayBuffer::PER_TOTAL) return scalar_value;
        return std::nullopt;
    }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override
    {
        return tensor_value;
    }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t) const override
    {
        return std::vector<torch::Tensor>{ tensor_value };
    }
public:
    void WaitForFirstSampleStarted() const
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return first_sample_started; });
    }

    void WaitForSecondSampleStarted() const
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return second_sample_started; });
    }

    void WaitForSampleCount(int expected_count) const
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return sample_count >= expected_count; });
    }

    void WaitForPushCount(int expected_count) const
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return push_count >= expected_count; });
    }

    bool WaitForPushCount(int expected_count, std::chrono::milliseconds timeout) const
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&] { return push_count >= expected_count; });
    }

    void ReleaseFirstSample() const
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            release_first_sample = true;
        }
        cv.notify_all();
    }

    void ReleaseSecondSample() const
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            release_second_sample = true;
        }
        cv.notify_all();
    }

    int UpdateCount() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return update_count;
    }

    int PushCount() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return push_count;
    }

    int UniqueSampleCount() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return unique_sample_count;
    }

    int PushCountAtUniqueSample() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return push_count_at_unique_sample;
    }

    int PushCountAtSampleStart(int sample_index) const
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (sample_index <= 0 || sample_index > static_cast<int>(push_count_at_sample_start.size())) {
            return -1;
        }
        return push_count_at_sample_start[static_cast<size_t>(sample_index - 1)];
    }

    std::vector<float> GetSampledGammas(int sample_index) const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return sampled_gammas.at(static_cast<size_t>(sample_index - 1));
    }

    std::vector<float> GetLastPushedGammas() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return last_pushed_gammas;
    }

    torch::Tensor LastPushedReward() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return last_pushed_reward.defined() ? last_pushed_reward.clone() : torch::Tensor();
    }

    torch::Tensor LastPushedStateObs() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return last_pushed_state_obs.defined() ? last_pushed_state_obs.clone() : torch::Tensor();
    }

    bool UpdateWasCalledBeforeSecondSampleFinished() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return update_called_before_second_sample_finished;
    }

    bool PushWasCalledBeforeFirstSampleFinished() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return push_called_before_first_sample_finished;
    }

    bool PushWasCalledBeforeSecondSampleFinished() const
    {
        std::lock_guard<std::mutex> lock(mutex);
        return push_called_before_second_sample_finished;
    }
public:
    anet::TensorSpecMap sample_obs_specs;
    bool block_first_sample = false;
    bool block_second_sample = true;
    mutable std::mutex mutex;
    mutable std::condition_variable cv;
    mutable int sample_count = 0;
    mutable int unique_sample_count = 0;
    mutable int push_count_at_unique_sample = -1;
    mutable std::vector<int> push_count_at_sample_start;
    mutable std::vector<std::vector<float>> sampled_gammas;
    std::vector<float> last_pushed_gammas;
    mutable bool first_sample_started = false;
    mutable bool release_first_sample = false;
    mutable bool first_sample_finished = false;
    mutable bool second_sample_started = false;
    mutable bool release_second_sample = false;
    mutable bool second_sample_finished = false;
    mutable int update_count = 0;
    mutable bool update_called_before_second_sample_finished = false;
    mutable int push_count = 0;
    mutable bool push_called_before_first_sample_finished = false;
    mutable bool push_called_before_second_sample_finished = false;
    torch::Tensor last_pushed_reward;
    torch::Tensor last_pushed_state_obs;
    int64_t size_value = 7;
    float scalar_value = 3.5f;
    torch::Tensor tensor_value = torch::tensor({ 2.0f }, torch::TensorOptions().dtype(torch::kFloat32));
    rl::ReplayPriorityUpdateResult priority_update_result;
};

using BlockingReplayBuffer = BlockingReplayBufferBase<rl::ReplayBuffer>;

void PushTime(
    const TestBuffer& buffer,
    int64_t time_idx,
    std::vector<bool> next_done = {},
    std::vector<bool> next_truncated = {},
    std::vector<bool> episode_start = {},
    std::vector<float> next_values = {},
    bool include_mask = false)
{
    if (next_done.empty()) {
        next_done = BoolValues(buffer.num_envs, false);
    }
    if (next_truncated.empty()) {
        next_truncated = BoolValues(buffer.num_envs, false);
    }
    if (episode_start.empty()) {
        episode_start = BoolValues(buffer.num_envs, false);
    }
    if (next_values.empty()) {
        next_values = StateValues(buffer.num_envs, time_idx + 1);
    }

    buffer.rb->Push(MakeBatch(
        StateValues(buffer.num_envs, time_idx),
        next_values,
        RewardValues(buffer.num_envs, time_idx),
        next_done,
        next_truncated,
        episode_start,
        include_mask), std::array{buffer.config.gamma});
}

void PushTimeWithActionInfo(
    const TestBuffer& buffer,
    int64_t time_idx,
    const anet::TensorDict& action_info,
    std::vector<bool> episode_start = {})
{
    if (episode_start.empty()) {
        episode_start = BoolValues(buffer.num_envs, false);
    }

    buffer.rb->Push(MakeBatch(
        StateValues(buffer.num_envs, time_idx),
        StateValues(buffer.num_envs, time_idx + 1),
        RewardValues(buffer.num_envs, time_idx),
        BoolValues(buffer.num_envs, false),
        BoolValues(buffer.num_envs, false),
        episode_start,
        false,
        action_info), std::array{buffer.config.gamma});
}

rl::ExperienceSamples MakeTransferSamples()
{
    return rl::ExperienceSamples{
        .obs = MakeObs({ 1.0f, 2.0f }),
        .actions = torch::tensor({ 1, 2 }, torch::TensorOptions().dtype(torch::kInt64)),
        .target_returns = FloatVector({ 3.0f, 4.0f }),
        .next_state = {
            .next_obs = MakeObs({ 5.0f, 6.0f }),
            .terminals = BoolTensor({ false, true }),
        },
        .n_steps = torch::tensor({ 1, 2 }, torch::TensorOptions().dtype(torch::kInt64)),
        .replay_item_keys = torch::tensor({ 7, 8 }, torch::TensorOptions().dtype(torch::kInt64)),
        .is_weights = FloatVector({ 0.5f, 0.25f }),
        .per_priority_sources = torch::tensor({ 1, 4 }, torch::TensorOptions().dtype(torch::kInt8)),
        .info = anet::TensorDict("info", FloatVector({ 9.0f, 10.0f }))
    };
}

int64_t IndexOf(const TestBuffer& buffer, int64_t env_idx, int64_t physical_time_idx)
{
    return env_idx * buffer.capacity_per_env + physical_time_idx;
}

void RequireShape(const torch::Tensor& tensor, const std::vector<int64_t>& expected)
{
    REQUIRE(tensor.sizes().vec() == expected);
}

void RequireFlatApprox(const torch::Tensor& tensor, const std::vector<float>& expected)
{
    auto flat = tensor.detach().cpu().to(torch::kFloat32).reshape({ -1 }).contiguous();
    REQUIRE(flat.numel() == static_cast<int64_t>(expected.size()));
    auto acc = flat.accessor<float, 1>();
    for (int64_t i = 0; i < static_cast<int64_t>(expected.size()); ++i) {
        REQUIRE(acc[i] == Catch::Approx(expected[static_cast<size_t>(i)]).margin(1.0e-5));
    }
}

void RequireFlatApproxUnordered(const torch::Tensor& tensor, std::vector<float> expected)
{
    auto actual = TensorToFloatVector(tensor);
    REQUIRE(actual.size() == expected.size());

    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());

    for (size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(actual[i] == Catch::Approx(expected[i]).margin(1.0e-5));
    }
}

void RequireSlotsIn(
    const torch::Tensor& tensor,
    int64_t actual_capacity,
    const std::vector<int64_t>& allowed)
{
    auto indices = TensorToInt64Vector(tensor);
    for (const int64_t key : indices) {
        const int64_t slot = key % actual_capacity;
        CAPTURE(key, slot);
        REQUIRE(std::find(allowed.begin(), allowed.end(), slot) != allowed.end());
    }
}


// ======================================================
// サンプリング窓とリターン
// ======================================================

TEST_CASE("Replay windows stop at the next decision and return discounted transitions", "[replay_buffer][rfd0098]")
{
    const int execution = GENERATE(0, 1, 2);
    if (execution == 2 && !torch::cuda::is_available()) return;
    auto config = MakeConfig(32, 1, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 4);
    auto buffer = MakeBuffer(config, 1);
    if (execution) buffer.rb = std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb,
        execution == 2 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU));
    // 同じ行動でも、3 stepごとの判断を跨いだ窓にはしない。
    for (int t = 0; t < 12; ++t) {
        anet::TensorDict info;
        info.Set("decision", torch::tensor({ t % 3 == 0 }, torch::kBool));
        buffer.rb->Push(MakeBatch({ float(t) }, { float(t + 1) }, { 1.0f },
            { false }, { false }, { t == 0 }, false, info), std::array{buffer.config.gamma});
    }
    REQUIRE(buffer.rb->Size() == 8);
    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 8, 0.0f, std::array{buffer.config.gamma});
    REQUIRE(samples.window.lengths.numel() == 8);
    for (int64_t i = 0; i < 8; ++i) {
        const int start = static_cast<int>(samples.obs.At(kVectorKey)[i].item<float>());
        const int length = samples.window.lengths[i].item<int>();
        REQUIRE(samples.window.max_lengths[i].item<int>() == 3 - start % 3);
        REQUIRE(length >= 1);
        REQUIRE(length <= 3 - start % 3);
        REQUIRE(samples.window.returns[i].item<float>() == Catch::Approx(2.0f * (1.0f - std::pow(0.5f, length))));
        REQUIRE_FALSE(samples.window.terminals[i].item<bool>());
        REQUIRE(samples.window.next_obs.At(kVectorKey)[i].item<float>() == Catch::Approx(start + length));
    }
    if (execution == 2) CHECK(samples.window.next_obs.device().is_cuda());
    // Probeもwindowと同じ候補範囲を使い、通常Sampleとは独立したcaller RNGで窓を得る。
    anet::RandomGenerator random(98);
    const auto history = buffer.rb->ProbeSamplingHistory({.counts = true, .sampled_batch_size = 1}, &random, std::array{buffer.config.gamma});
    CHECK(history.unsampled_count + history.sampled_count == 8);
    REQUIRE(history.sampled);
    REQUIRE(history.sampled->window.lengths.defined());
    CHECK(history.sampled->window.lengths.item<int>() >= 1);
    CHECK(history.sampled->window.next_obs.device().is_cpu());
}

TEST_CASE("Decision window margin does not delay PER initial-priority completion", "[replay_buffer][rfd0098]")
{
    // J=4のsampleableは8件だが、n_step=2の優先度は10件完成している。
    auto config = MakeConfig(32, 2, 0.5f, 1, rl::ReplaySamplerType::PRIORITIZED);
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 4);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    const auto calls = std::make_shared<int>(0);
    const auto buffer = MakeBuffer(config, 1, false, 98, std::make_unique<ConstantInitialPriorityEstimator>(1.0f, calls));
    for (int step = 0; step < 12; ++step) {
        buffer.rb->Push(MakeBatch({float(step)}, {float(step + 1)}, {1}, {false}, {false}, {step == 0}, false,
            anet::TensorDict{{"decision", torch::tensor({step % 3 == 0}, torch::kBool)}},
            rl::ReplayInitialPriorityHint(torch::ones({1, 1}))), std::array{buffer.config.gamma});
    }
    CHECK(*calls == 10);
    CHECK(buffer.rb->Size() == 8);
}

TEST_CASE("Replay connects successive active rows within each lane", "[rfd0225][active_rows][replay]")
{
    const int n = GENERATE(1, 3);
    const auto config = MakeConfig(48, n, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    const std::array gammas{ config.gamma };
    const auto sample = [&](bool skip, bool defined, bool cut, bool mismatch) {
        auto replay = MakeEpisodeReplay(config, 3);
        for (int t = 1; t <= n + 3; ++t) {
            const bool gap = skip && t == 2;
            const float v = static_cast<float>(t);
            auto batch = MakeBatch({ v, gap ? 0.f : 10 + v, 20 + v }, { v + 1, 11 + v, 21 + v },
                { v, gap ? 99.f : v, v }, { false, false, false }, { false, gap && cut, false },
                { t == 1, t == 1 || gap || (mismatch && t == 3), t == 1 });
            if (defined) batch.state.active = torch::tensor({ true, !gap, true });
            replay->Push(batch, gammas);
        }
        anet::RandomGenerator random(225);
        rl::ExperienceSamples result;
        REQUIRE(replay->SampleUniqueUniform(result, replay->Size(), random, gammas));
        return result;
    };
    using Catch::Matchers::ContainsSubstring;
    CHECK_THROWS_WITH(sample(true, true, false, true), ContainsSubstring("episode_start mismatch") && ContainsSubstring("lane=1"));
    for (bool cut : { false, true }) {
        const auto result = sample(true, true, cut, false);
        bool found = false;
        for (int64_t i = 0; i < result.actions.size(0); ++i) {
            const auto obs = result.obs.At(kVectorKey)[i].item<int>();
            const auto next = result.next_state.next_obs.At(kVectorKey)[i].item<int>();
            const auto reward = result.target_returns[i].item<float>();
            CHECK(obs != 0);
            CHECK(next != 0);
            CHECK(reward < 20);
            if (obs != 11) continue;
            found = true;
            CHECK(next == (n == 1 ? 13 : 15));
            CHECK(reward == (n == 1 ? 1.f : 3.5f));
        }
        CHECK(found);
    }
    const auto expected = sample(false, false, false, false);
    const auto actual = sample(false, true, false, false);
    CHECK(torch::equal(actual.obs.At(kVectorKey), expected.obs.At(kVectorKey)));
    CHECK(torch::equal(actual.next_state.next_obs.At(kVectorKey), expected.next_state.next_obs.At(kVectorKey)));
    CHECK(torch::equal(actual.actions, expected.actions));
    CHECK(torch::equal(actual.target_returns, expected.target_returns));
    CHECK(torch::equal(actual.next_state.terminals, expected.next_state.terminals));
    CHECK(torch::equal(actual.next_state.truncated, expected.next_state.truncated));
}


constexpr char kRawReturn[] = "raw_return";
constexpr char kRawKnown[] = "raw_return_known";

TEST_CASE("Extra reward columns train independent episode returns without changing n-step targets", "[replay_buffer][rfd0235]")
{
    constexpr auto key = kRawReturn;
    const int horizon = GENERATE(1, 3);
    const bool negative = GENERATE(false, true);
    const std::array input = negative ? std::array{0.f, 0.f, -1.f} : std::array{1.f, 2.f, 4.f};
    const std::array expected = negative ? std::array{-1.f, -1.f, -1.f} : std::array{3.f, 4.f, 4.f};
    auto config = MakeConfig(16, horizon, negative ? 1.f : 0.5f);
    const bool sail = GENERATE(false, true);
    if (sail) config.episode_discounted_returns.emplace_back();
    const auto control = MakeEpisodeReplay(config, 1);
    config.episode_only_reward_count = 1;
    config.episode_discounted_returns.push_back({.key = key, .reward_column = 1});
    const auto replay = MakeEpisodeReplay(config, 1);
    const std::array gammas{config.gamma};
    // 成分だけの対照と同じ遷移を、末尾に環境の報酬を加えて渡す。
    for (int t = 0; t < 6; ++t) {
        const auto reward = input[t % 3];
        auto batch = MakeBatch({float(t)}, {float(t + 1)}, {reward * 0.1f}, {t % 3 == 2}, {false}, {t % 3 == 0});
        control->Push(batch, gammas);
        batch.reward = torch::stack({batch.reward, torch::tensor({reward})}, 1);
        replay->Push(batch, gammas);
    }
    anet::RandomGenerator a(235), b(235);
    rl::ExperienceSamples actual, reference;
    REQUIRE(replay->SampleUniqueUniform(actual, replay->Size(), a, gammas));
    REQUIRE(control->SampleUniqueUniform(reference, control->Size(), b, gammas));
    CHECK(actual.target_returns.equal(reference.target_returns));
    if (sail) {
        CHECK(actual.info.At(rl::kEpisodeDiscountedReturnKnownKey).equal(reference.info.At(rl::kEpisodeDiscountedReturnKnownKey)));
        CHECK(actual.info.At(rl::kEpisodeDiscountedReturnKey).equal(reference.info.At(rl::kEpisodeDiscountedReturnKey)));
        CHECK(torch::allclose(actual.info.At(rl::kEpisodeDiscountedReturnKey), actual.info.At(key) * 0.1f));
    }
    REQUIRE(actual.info.At(kRawKnown).all().item<bool>());
    REQUIRE(actual.actions.size(0) >= 3);
    for (int64_t row = 0; row < actual.actions.size(0); ++row) {
        const int step = actual.obs.At(kVectorKey)[row].item<int>();
        CHECK(actual.info.At(key)[row].item<float>() == expected[step % 3]);
    }
}

TEST_CASE("Episode-only columns stay in their own lane across overwrites", "[replay_buffer][rfd0235]")
{
    auto config = MakeConfig(12, 1, 1.f);
    config.episode_only_reward_count = 1;
    config.episode_discounted_returns = {{.key = kRawReturn, .reward_column = 1}};
    const auto replay = MakeEpisodeReplay(config, 2);
    const std::array rates{1.f};
    anet::RandomGenerator random(235);
    // 先に終わる lane 0 の収益は lane 1 の終端で変わらない。両方とも一周以上書く。
    for (int t = 0; t <= 13; ++t) {
        auto batch = MakeBatch({float(t), float(100 + t)}, {float(t + 1), float(101 + t)}, {0.f, 0.f},
            {t == 8, t == 10}, {false, false}, {t == 0 || t == 9, t == 0 || t == 11});
        batch.reward = torch::tensor({{0.f, 1.f}, {0.f, 10.f}});
        replay->Push(batch, rates);
        if (t != 9 && t != 11 && t != 13) continue;
        rl::ExperienceSamples samples;
        REQUIRE(replay->SampleUniqueUniform(samples, replay->Size(), random, rates));
        std::array<int, 2> seen{};
        for (int64_t i = 0; i < samples.actions.size(0); ++i) {
            const int obs = samples.obs.At(kVectorKey)[i].item<int>();
            const int lane = obs / 100;
            ++seen.at(lane);
            const int step = obs % 100;
            const int end = lane ? 10 : 8;
            const bool known = t >= end && step <= end;
            CHECK(samples.info.At(kRawKnown)[i].item<bool>() == known);
            CHECK(samples.info.At(kRawReturn)[i].item<float>() == (known ? (end - step + 1) * (lane ? 10.f : 1.f) : 0.f));
        }
        CHECK(seen[0] > 0);
        CHECK(seen[1] > 0);
    }
}

TEST_CASE("Replay checks named return columns before storing rewards", "[replay_buffer][rfd0235]")
{
    constexpr auto key = "episode_score";
    auto config = MakeConfig(16, 1);
    config.episode_only_reward_count = 1;
    config.episode_discounted_returns = {{.key = key, .reward_column = 1}};
    // 値だけでなく自動で付く既知フラグとの衝突も拒否する。
    for (const auto* duplicate : {"", key, "episode_score_known", rl::BatchActionInfo::kKeyDecision, kVectorKey}) {
        config.episode_discounted_returns.push_back({.key = duplicate});
        CHECK_THROWS(MakeEpisodeReplay(config, 1));
        config.episode_discounted_returns.pop_back();
    }
    for (int column : {-1, 2}) {
        config.episode_discounted_returns.front().reward_column = column;
        CHECK_THROWS(MakeEpisodeReplay(config, 1));
    }
    config.episode_discounted_returns.clear();
    const auto replay = MakeEpisodeReplay(config, 1);
    auto batch = MakeBatch({0.f}, {1.f}, {1.f}, {false}, {false}, {true});
    const std::array gammas{config.gamma};
    CHECK_THROWS(replay->Push(batch, gammas));
    for (int width : {1, 3}) {
        batch.reward = torch::ones({1, width});
        CHECK_THROWS(replay->Push(batch, gammas));
    }
    batch.reward = torch::ones({1, 2});
    CHECK_NOTHROW(replay->Push(batch, gammas));
    config.episode_only_reward_count = 0;
    batch.reward = torch::ones({1, 1});
    CHECK_THROWS(MakeEpisodeReplay(config, 1)->Push(batch, gammas));
    config.episode_only_reward_count = -1;
    CHECK_THROWS(MakeEpisodeReplay(config, 1));
}

TEST_CASE("Return fields distinguish timeouts while sharing a sampling window", "[replay_buffer][rfd0235]")
{
    constexpr auto key = "raw_score";
    const bool terminal = GENERATE(false, true);
    auto config = MakeConfig(32, 1, 0.5f);
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::EPISODE_END, 3);
    config.episode_only_reward_count = 1;
    config.episode_discounted_returns = {{}, {.key = key, .reward_column = 1, .include_truncated = true}};
    const auto replay = MakeEpisodeReplay(config, 1);
    const std::array gammas{config.gamma};
    const std::array expected{3.f, 4.f, 4.f};
    for (int t = 0; t < 9; ++t) {
        auto batch = MakeBatch({float(t)}, {float(t + 1)}, {0.1f}, {terminal && t == 2}, {t == 2}, {t == 0 || t == 3});
        batch.reward = torch::stack({batch.reward, torch::tensor({float(1 << t)})}, 1);
        replay->Push(batch, gammas);
    }
    anet::RandomGenerator random(235);
    rl::ExperienceSamples samples;
    REQUIRE(replay->SampleUniqueUniform(samples, replay->Size(), random, gammas));
    REQUIRE(samples.window.returns.defined());
    REQUIRE(samples.actions.size(0) > 3);
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const auto t = samples.obs.At(kVectorKey)[row].item<int>();
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKnownKey)[row].item<bool>() == (terminal && t < 3));
        CHECK(samples.info.At("raw_score_known")[row].item<bool>() == (t < 3));
        CHECK(samples.info.At(key)[row].item<float>() == (t < 3 ? expected[t] : 0.f));
    }
}

TEST_CASE("Replay samples the discounted return through the end of its episode", "[replay_buffer][episode_discounted_return]")
{
    // 終端の前後の遷移を同じ束に引き、未終了行の 0 と既知の収益を区別する。
    auto config = MakeConfig(16, 1, 0.9f);
    config.episode_discounted_returns.emplace_back();
    const auto replay = MakeEpisodeReplay(config, 1);
    const std::array gammas{config.gamma};
    for (int step = 0; step < 6; ++step) {
        replay->Push(MakeBatch({float(step)}, {float(step + 1)}, {float(step + 1)},
            {step == 2}, {false}, {step == 0 || step == 3}), gammas);
    }
    anet::RandomGenerator random(217);
    rl::ExperienceSamples samples;
    REQUIRE(replay->SampleUniqueUniform(samples, replay->Size(), random, gammas));
    REQUIRE(samples.actions.size(0) >= 4);
    const std::array expected{5.23f, 4.7f, 3.f};
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const auto step = samples.obs.At(kVectorKey)[row].item<int>();
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKnownKey)[row].item<bool>() == (step < 3));
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKey)[row].item<float>() == Catch::Approx(step < 3 ? expected[step] : 0.f));
    }
}

TEST_CASE("Episode returns follow lane boundaries, components and surviving ring slots", "[replay_buffer][episode_discounted_return]")
{
    const int ending = GENERATE(0, 1, 2); // 真の終端、打ち切り、両方。
    const bool include_cut = GENERATE(false, true);
    const int n_step = GENERATE(1, 3);
    const auto [components, component] = GENERATE(std::pair{1, 0}, std::pair{2, 0}, std::pair{2, 1});
    auto config = MakeConfig(12, n_step);
    config.reward_component_count = components;
    config.needs_return_recompute.assign(components, false);
    config.episode_discounted_returns = {{.reward_column = component, .gamma_component = component, .include_truncated = include_cut}};
    const auto replay = MakeEpisodeReplay(config, 1);
    const std::array rates{0.9f, 0.5f};
    const auto gammas = std::span<const float>(rates).first(components);
    // 先に短いエピソードを完了し、その既知の slot を次の長いエピソードで一周上書きする。
    for (int t = 0; t < 26; ++t) {
        const bool end = t == 19;
        auto batch = MakeBatch({float(t)}, {float(t + 1)}, {float(t + 1)},
            {t == 1 || (end && ending != 1)}, {end && ending != 0}, {t == 0 || t == 2 || t == 20});
        if (components == 2) batch.reward = torch::tensor({{float(t + 1), float(2 * t + 3)}});
        replay->Push(batch, gammas);
    }
    anet::RandomGenerator random(217);
    rl::ExperienceSamples samples;
    REQUIRE(replay->SampleUniqueUniform(samples, replay->Size(), random, gammas));
    bool saw_finished = false, saw_unfinished = false;
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const int t = samples.obs.At(kVectorKey)[row].item<int>();
        saw_finished |= t <= 19;
        saw_unfinished |= t > 19;
        const bool known = t <= 19 && (ending != 1 || include_cut);
        double expected = 0;
        if (known) for (int i = 19; i >= t; --i)
            expected = (component == 0 ? i + 1 : 2 * i + 3) + gammas[component] * expected;
        CAPTURE(t, ending, include_cut, n_step, components, component);
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKnownKey)[row].item<bool>() == known);
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKey)[row].item<float>() == Catch::Approx(expected));
    }
    CHECK(saw_finished);
    CHECK(saw_unfinished);
}

TEST_CASE("Episode return storage preserves sampled rows and priorities", "[replay_buffer][episode_discounted_return]")
{
    const auto sampler = GENERATE(rl::ReplaySamplerType::UNIFORM, rl::ReplaySamplerType::PRIORITIZED);
    auto config = MakeConfig(24, 3, 0.9f, 1, sampler);
    const auto control = MakeEpisodeReplay(config, 1);
    config.episode_discounted_returns.emplace_back();
    const auto replay = MakeEpisodeReplay(config, 1);
    const std::array gammas{config.gamma};
    for (int t = 0; t < 18; ++t) {
        auto batch = MakeBatch({float(t)}, {float(t + 1)}, {float(t)}, {t % 5 == 4}, {false}, {t % 5 == 0});
        control->Push(batch, gammas);
        replay->Push(batch, gammas);
    }
    for (int i = 0; i < 4; ++i) {
        rl::ExperienceSamples a, b;
        control->Sample(a, 8, 0.4f, gammas);
        replay->Sample(b, 8, 0.4f, gammas);
        REQUIRE(a.info.empty());
        REQUIRE(b.info.size() == 2);
        b.info = {};
        std::vector<torch::Tensor> left, right;
        a.ForEachTensor([&](const torch::Tensor& value) { left.push_back(value); });
        b.ForEachTensor([&](const torch::Tensor& value) { right.push_back(value); });
        REQUIRE(left.size() == right.size());
        for (size_t field = 0; field < left.size(); ++field) CHECK(left[field].equal(right[field]));
    }
    config.episode_discounted_returns.front().gamma_component = GENERATE(-1, 1);
    CHECK_THROWS_WITH(MakeEpisodeReplay(config, 1), Catch::Matchers::ContainsSubstring("component"));
    config.episode_discounted_returns.clear();
    CHECK_NOTHROW(MakeEpisodeReplay(config, 1));
}

TEST_CASE("Mixed replay keeps independent episode returns on both sources", "[replay_buffer][episode_discounted_return]")
{
    const bool cut = GENERATE(false, true);
    const bool with_value = GENERATE(false, true);
    auto config = MakeConfig(32, 1, 0.9f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto stored = MakeEpisodeReplay(config, 1);
    config.episode_discounted_returns = {{.include_truncated = true}};
    if (with_value) {
        config.episode_only_reward_count = 1;
        config.episode_discounted_returns.push_back({.key = kRawReturn, .reward_column = 1});
    }
    const auto primary = MakeEpisodeReplay(config, 1);
    const auto control = MakeEpisodeReplay(config, 1);
    auto memory = std::make_shared<rl::TopEpisodeMemory>(stored, 1, 0,
        rl::TopEpisodeMemory::TieConfig{.mode = rl::TopEpisodeMemory::TieMode::Newer, .fresh_shorter = {}}, nullptr);
    auto capture = rl::CreateEpisodeCapturingReplayBuffer(primary, memory, 1, 32, 12, 0, true);
    auto mixed = rl::CreateMixedReplayBuffer({{.replay = capture, .count = 4, .receives_push = true},
        {.replay = stored, .count = 4, .receives_push = false}});
    const std::array gammas{config.gamma};
    for (int t = 0; t < 12; ++t) {
        auto batch = MakeBatch({float(t)}, {float(t + 1)}, {float(t + 1)},
            {t == 5 && !cut}, {t == 5 && cut}, {t == 0 || t == 6});
        if (with_value) batch.reward = torch::stack({batch.reward, 10.f * batch.reward}, 1);
        mixed->Push(batch, gammas);
        control->Push(batch, gammas);
    }
    rl::ExperienceSamples samples, reference;
    mixed->Sample(samples, 8, 0.4f, gammas);
    anet::RandomGenerator random(217);
    REQUIRE(control->SampleUniqueUniform(reference, control->Size(), random, gammas));
    REQUIRE(samples.info.size() == (with_value ? 4 : 2));
    for (int64_t row = 0; row < 8; ++row) {
        CHECK(samples.replay_index[row].item<int>() == (row < 4 ? 0 : 1));
        const int t = samples.obs.At(kVectorKey)[row].item<int>();
        const auto index = reference.obs.At(kVectorKey).flatten().eq(t).nonzero().item<int64_t>();
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKnownKey)[row].item<bool>() == (t <= 5));
        if (row >= 4) REQUIRE(t <= 5);
        CHECK(samples.info.At(rl::kEpisodeDiscountedReturnKey)[row].equal(reference.info.At(rl::kEpisodeDiscountedReturnKey)[index]));
        if (with_value) {
            const bool known = row < 4 && !cut && t <= 5;
            CHECK(samples.info.At(kRawKnown)[row].item<bool>() == known);
            const float expected = known ? reference.info.At(kRawReturn)[index].item<float>() : 0.f;
            CHECK(samples.info.At(kRawReturn)[row].item<float>() == expected);
        }
    }
    CHECK_THROWS_WITH(primary->ReplaceLane(0, {}, {}), Catch::Matchers::ContainsSubstring("episode_discounted_return"));
}

TEST_CASE("Replay requires one return recompute flag per component", "[rfd0121][replay_buffer][rb_flag_count]")
{
    // 未指定の空配列も含め、成分数と違う長さを構築時に拒否する。
    const int components = GENERATE(1, 2, 3);
    const int flags = GENERATE(0, 1, 2, 3, 4);
    auto config = MakeConfig(8);
    config.reward_component_count = components;
    config.needs_return_recompute.assign(flags, false);
    CAPTURE(components, flags);
    if (flags == components) {
        CHECK_NOTHROW(MakeBuffer(config, 1));
    } else {
        CHECK_THROWS_WITH(MakeBuffer(config, 1),
            Catch::Matchers::ContainsSubstring("count=" + std::to_string(flags))
            && Catch::Matchers::ContainsSubstring("expected " + std::to_string(components)));
    }
}

TEST_CASE("Replay recomputes only the scheduled reward component", "[rfd0121][replay_buffer]")
{
    // 公開のPushと抽選を通し、定数の成分とscheduleの成分を同じ標本で比べる。
    const int components = GENERATE(2, 3);
    const int boundary = GENERATE(0, 1, 2, 3); // 通常、done、truncated、両方。
    const bool prefetch = GENERATE(false, true);
    auto config = MakeConfig(16, 2, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.reward_component_count = components;
    config.needs_return_recompute = components == 2 ? std::vector<bool>{false, true} : std::vector<bool>{false, true, false};
    auto buffer = MakeBuffer(config, 1);
    if (prefetch) buffer.rb = std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb, torch::kCPU);
    const std::vector<float> push_gammas = components == 2 ? std::vector<float>{0.5f, 0.5f} : std::vector<float>{0.5f, 0.5f, 0.75f};
    const std::vector<float> sample_gammas = components == 2 ? std::vector<float>{0.1f, 0.25f} : std::vector<float>{0.1f, 0.25f, 0.1f};
    for (int step = 0; step < 5; ++step) {
        auto batch = MakeBatch({float(step)}, {step == 1 && boundary >= 2 ? -2.0f : float(step + 1)}, {1.0f},
            {step == 1 && (boundary == 1 || boundary == 3)}, {step == 1 && boundary >= 2},
            {step == 0 || (step == 2 && boundary != 0)});
        batch.reward = torch::arange(1, components + 1, torch::kFloat32).unsqueeze(0) * (step + 1);
        buffer.rb->Push(batch, push_gammas);
    }
    anet::RandomGenerator random(121);
    rl::ExperienceSamples samples;
    const auto check = [&] {
        REQUIRE(samples.target_returns.sizes() == torch::IntArrayRef({samples.actions.size(0), components}));
        for (int64_t row = 0; row < samples.actions.size(0); ++row) {
            const auto step = samples.obs.At(kVectorKey)[row][0].item<float>();
            const int length = boundary != 0 && step == 1 ? 1 : 2;
            const bool ends = boundary != 0 && step <= 1;
            CAPTURE(components, boundary, prefetch, step);
            CHECK(samples.n_steps[row].item<int>() == length);
            CHECK(samples.next_state.terminals[row].item<bool>() == (ends && (boundary == 1 || boundary == 3)));
            CHECK(samples.next_state.truncated[row].item<bool>() == (ends && boundary >= 2));
            for (int component = 0; component < components; ++component) {
                const float gamma = component == 1 ? sample_gammas[component] : push_gammas[component];
                const float expected = (component + 1) * (step + 1 + (length == 1 ? 0 : gamma * (step + 2)));
                CHECK(samples.target_returns[row][component].item<float>() == Catch::Approx(expected));
            }
        }
    };
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, sample_gammas));
    check();
    for (int request = 0; request < 2; ++request) {
        buffer.rb->Sample(samples, buffer.rb->Size(), 0, sample_gammas);
        check();
    }
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 2);
    CHECK_THROWS_WITH(MakeBuffer(config, 1), Catch::Matchers::ContainsSubstring("component"));
    config.window_rule.reset();
    config.reward_component_count = 0;
    CHECK_THROWS_WITH(MakeBuffer(config, 1), Catch::Matchers::ContainsSubstring("component"));
}


// ======================================================
// MixedReplayBuffer とエピソードの取り込み
// ======================================================

TEST_CASE("Mixed replay checks return shape after both child samplers succeed", "[rfd0201][replay_buffer]")
{
    struct TwoReturns final : BlockingReplayBuffer {
        void Sample(rl::ExperienceSamples& out, int64_t count, float beta, std::span<const float> gammas) const override
        {
            BlockingReplayBuffer::Sample(out, count, beta, gammas);
            out.target_returns = torch::zeros({count, 2});
        }
    };
    auto one = std::make_shared<BlockingReplayBuffer>();
    auto two = std::make_shared<TwoReturns>();
    auto mixed = rl::CreateMixedReplayBuffer({{.replay = one, .count = 1, .receives_push = true},
        {.replay = two, .count = 1, .receives_push = false}});
    rl::ExperienceSamples samples;
    CHECK_THROWS_WITH(mixed->Sample(samples, 2, 0, std::array{0.99f}),
        Catch::Matchers::ContainsSubstring("part=1") && Catch::Matchers::ContainsSubstring("target_returns"));
}

TEST_CASE("Mixed replay routes diagnostic keys and validates every priority group before applying updates", "[rfd0201][replay_buffer]")
{
    auto first = MakeBuffer(MakeConfig(24), 1);
    auto second = MakeBuffer(MakeConfig(24), 1);
    auto mixed = rl::CreateMixedReplayBuffer({{.replay = first.rb, .count = 1, .receives_push = false},
        {.replay = second.rb, .count = 1, .receives_push = true}});
    const std::array gammas{0.99f};
    for (int t = 0; t < 12; ++t) {
        auto batch = MakeBatch({float(t)}, {float(t + 1)}, {1}, {false}, {false}, {t == 0});
        first.rb->Push(batch, gammas);
        mixed->Push(batch, gammas);
    }
    rl::ExperienceSamples samples;
    mixed->Sample(samples, 2, 0.4f, gammas);
    const auto left = samples.replay_item_keys[0].item<int64_t>();
    const auto right = samples.replay_item_keys[1].item<int64_t>();
    auto before = first.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL);
    CHECK_THROWS(mixed->UpdatePriorities({left, right + 2 * 24}, {100, 64}));
    CHECK(first.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL) == before);
    CHECK(mixed->UpdatePriorities({left, right}, {100, 64}).applied_count == 2);
    before = first.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL);
    anet::RandomGenerator random(201);
    REQUIRE(mixed->SampleUniqueUniform(samples, 1, random, gammas));
    const auto check_primary = [&](const rl::ExperienceSamples& diagnostic) {
        CHECK(diagnostic.replay_index[0].item<int64_t>() == 1);
        const auto key = diagnostic.replay_item_keys[0].item<int64_t>();
        REQUIRE(key % 2 == 1);
        CHECK(mixed->UpdatePriorities({key}, {128}).applied_count == 1);
        CHECK(first.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL) == before);
    };
    check_primary(samples);
    const auto probe = mixed->ProbeSamplingHistory({.unsampled_batch_size = 1, .sampled_batch_size = 1}, &random, gammas);
    REQUIRE(probe.unsampled);
    REQUIRE(probe.sampled);
    check_primary(*probe.unsampled);
    check_primary(*probe.sampled);
}

TEST_CASE("Priority preflight follows capture and nested replay wrappers", "[rfd0201][replay_buffer]")
{
    struct OpaqueReplay final : BlockingReplayBufferBase<rl::EpisodeReplayBuffer> {
        rl::EpisodeExperience ExportLastEpisode(int64_t, int64_t) const override { FAIL("unexpected export"); return {}; }
        void ReplaceLane(int64_t, const rl::EpisodeExperience&, const anet::TensorDict&) override { FAIL("unexpected replacement"); }
        rl::ReplayPriorityUpdateResult UpdatePriorities(const std::vector<int64_t>& keys, const std::vector<float>&) override
        {
            for (auto key : keys) if (key != 1) throw std::invalid_argument("invalid opaque key");
            committed += keys.size();
            return {.applied_count = static_cast<int64_t>(keys.size())};
        }

        size_t committed = 0;
    };
    const bool nested = GENERATE(false, true);
    auto native = MakeEpisodeReplay(MakeConfig(24), 1);
    const auto memory = std::make_shared<rl::TopEpisodeMemory>(native, 1, 0,
        rl::TopEpisodeMemory::TieConfig{.mode = rl::TopEpisodeMemory::TieMode::Newer, .fresh_shorter = {}}, nullptr);
    auto custom = std::make_shared<OpaqueReplay>();
    custom->sample_obs_specs = native->GetSampleObsSpecs();
    std::shared_ptr<rl::ReplayBuffer> wrapped = rl::CreateEpisodeCapturingReplayBuffer(custom, memory, 1, 24, 8, 0, false);
    if (nested) wrapped = rl::CreateMixedReplayBuffer({{.replay = wrapped, .count = 1, .receives_push = true}});
    const auto mixed = rl::CreateMixedReplayBuffer({{.replay = native, .count = 1, .receives_push = true},
        {.replay = wrapped, .count = 1, .receives_push = false}});
    const std::array gammas{0.99f};
    for (int t = 0; t < 8; ++t) mixed->Push(MakeBatch({float(t)}, {float(t + 1)}, {1}, {false}, {false}, {t == 0}), gammas);
    // 独自の子は自身の Update 内で検査する。通常の非復元抽選から、もう一方の有効キーを得る。
    rl::ExperienceSamples diagnostic;
    anet::RandomGenerator random(201);
    REQUIRE(mixed->SampleUniqueUniform(diagnostic, 1, random, gammas));
    const auto native_key = diagnostic.replay_item_keys[0].item<int64_t>();
    const auto before = native->GetScalar(rl::ReplayBuffer::PER_TOTAL);
    CHECK_THROWS(mixed->UpdatePriorities({native_key, 5}, {64, 32}));
    CHECK(native->GetScalar(rl::ReplayBuffer::PER_TOTAL) == before);
    CHECK_THROWS(mixed->UpdatePriorities({native_key + 48, 3}, {64, 32}));
    CHECK(custom->committed == 0);
    CHECK(mixed->UpdatePriorities({native_key, 3}, {64, 32}).applied_count == 2);
    CHECK(custom->committed == 1);
    CHECK(native->GetScalar(rl::ReplayBuffer::PER_TOTAL) > before);
}

TEST_CASE("Mixed replay preflights custom replays through their priority interface", "[rfd0201][replay_buffer][mixed_replay]")
{
    struct CheckedReplay final : BlockingReplayBuffer {
        bool TryValidatePriorityKeys(std::span<const int64_t> keys) const override
        {
            for (auto key : keys) if (key != 1) throw std::invalid_argument("invalid priority key");
            return true;
        }
    };
    const bool second_can_validate = GENERATE(false, true);
    const bool nested = GENERATE(false, true);
    auto first = std::make_shared<BlockingReplayBuffer>();
    std::shared_ptr<BlockingReplayBuffer> second = second_can_validate
        ? std::make_shared<CheckedReplay>() : std::make_shared<BlockingReplayBuffer>();
    CAPTURE(second_can_validate, nested);
    std::shared_ptr<rl::ReplayBuffer> source = second;
    if (nested) source = rl::CreateMixedReplayBuffer({{.replay = second, .count = 1, .receives_push = true}});
    const auto mixed = rl::CreateMixedReplayBuffer({{.replay = first, .count = 1, .receives_push = true},
        {.replay = source, .count = 1, .receives_push = false}});
    // 2 と 3 は両組のキー 1、5 は2組目の不正キー 2。
    CHECK_THROWS(mixed->UpdatePriorities({2, 5}, {64, 32}));
    CHECK(first->UpdateCount() == 0);
    CHECK(second->UpdateCount() == 0);
    if (second_can_validate) {
        mixed->UpdatePriorities({2, 3}, {64, 32});
        CHECK(first->UpdateCount() == 1);
        CHECK(second->UpdateCount() == 1);
    } else {
        CHECK_THROWS(mixed->UpdatePriorities({2, 3}, {64, 32}));
        CHECK(first->UpdateCount() == 0);
        CHECK(second->UpdateCount() == 0);
    }
}

TEST_CASE("Mixed replay rejects incompatible sampled return and info fields", "[rfd0201][replay_buffer][mixed_replay]")
{
    constexpr char kInfoKey[] = "example";
    const int mismatch = GENERATE(0, 1, 2);
    auto config = MakeConfig(16, 2, 0.9f, 1, rl::ReplaySamplerType::UNIFORM);
    config.reward_component_count = mismatch == 0 ? 1 : 2;
    config.needs_return_recompute = mismatch == 0 ? std::vector<bool>{false} : std::vector<bool>{false, true};
    const auto left = MakeBuffer(config, 1);
    config.reward_component_count = 2;
    config.needs_return_recompute = mismatch == 1 ? std::vector<bool>{true, false} : std::vector<bool>{false, true};
    const auto right = MakeBuffer(config, 1);
    auto mixed = rl::CreateMixedReplayBuffer({{.replay = left.rb, .count = 1, .receives_push = true}, {.replay = right.rb, .count = 1, .receives_push = false}});
    const std::array gamma{0.9f, 0.8f};
    for (int t = 0; t < 6; ++t) {
        auto experience = MakeBatch({float(t)}, {float(t + 1)}, {1}, {false}, {false}, {t == 0},
            false, anet::TensorDict{{kInfoKey, torch::ones({1, 1})}});
        if (mismatch != 0) experience.reward = torch::ones({1, 2});
        left.rb->Push(experience, std::span(gamma).first(mismatch == 0 ? 1 : 2));
        experience.reward = torch::ones({1, 2});
        if (mismatch == 2) experience.action = std::make_shared<rl::BatchActionInfo>(
            torch::zeros({1}, torch::kInt64), anet::TensorDict{{kInfoKey, torch::ones({1, 2})}});
        right.rb->Push(experience, gamma);
    }
    rl::ExperienceSamples samples;
    const auto field = mismatch == 0 ? "gammas" : (mismatch == 1 ? "needs_return_recompute" : "info.example");
    CHECK_THROWS_WITH(mixed->Sample(samples, 2, 0, std::span(gamma).first(mismatch == 0 ? 1 : 2)),
        Catch::Matchers::ContainsSubstring("part=1") && Catch::Matchers::ContainsSubstring(field));
}

namespace {
    using TopMemory = rl::TopEpisodeMemory;

    struct EpisodeAdmissionFixture {
        EpisodeAdmissionFixture(int64_t slots, TopMemory::TieConfig tie)
            : config(MakeConfig(16 * slots, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM)),
              destination(MakeEpisodeReplay(config, slots)), memory(destination, slots, 0, tie, nullptr)
        {
            const auto source = MakeEpisodeReplay(config, 1);
            source->Push(MakeBatch({0}, {1}, {1}, {true}, {false}, {true}), std::array{0.997f});
            copied = source->ExportLastEpisode(0, 1);
        }

        std::optional<TopMemory::Admission> Admit(double score, int64_t length, int64_t end_step)
        {
            auto result = memory.Select({.source_lane = 0, .episode_count = ++episode_count,
                .episode_reward_sum = score, .suffix_reward_sum = score, .episode_length = length, .end_step = end_step});
            if (result) memory.Store(*result, copied, 0.997f);
            return result;
        }

        TestReplayConfig config;
        std::shared_ptr<rl::EpisodeReplayBuffer> destination;
        TopMemory memory;
        rl::EpisodeExperience copied;
        int64_t episode_count = 0;
    };
}

constexpr TopMemory::TieConfig kNewerTie{.mode = TopMemory::TieMode::Newer, .fresh_shorter = {}};

TEST_CASE("Episode admission ranks copied rewards and replaces the oldest minimum", "[rfd0201][replay_buffer][top_episode]")
{
    const auto destination = MakeEpisodeReplay(MakeConfig(24, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM), 2);
    const auto source = MakeEpisodeReplay(MakeConfig(16), 1);
    std::vector<rl::TopEpisodeMemory::Admission> events;
    auto memory = std::make_shared<rl::TopEpisodeMemory>(destination, 2, 0, kNewerTie, [&](const auto& e) { events.push_back(e); });
    auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 1, 16, 2, 0, false);
    const auto push = [&](const std::vector<float>& rewards, bool truncated = false) {
        for (size_t i = 0; i < rewards.size(); ++i) {
            const bool last = i + 1 == rewards.size();
            capture->Push(MakeBatch({float(i)}, {float(i + 1)}, {rewards[i]},
                {last && !truncated}, {last && truncated}, {i == 0}), std::array{0.997f});
        }
    };
    push({0});
    push({-1});
    push({9}, true);
    REQUIRE(events.empty());
    push({5});
    push({5});
    push({10, -1, -1});
    REQUIRE(events.size() == 2);
    CHECK(memory->GetStats().rank_lost == 1);
    push({5});
    REQUIRE(events.size() == 3);
    const auto& last = events.back();
    CHECK(last.slot == 0);
    REQUIRE(last.replaced);
    CHECK(last.entry.episode_count == 7);
    CHECK(last.replaced->episode_count == 4);
    CHECK(memory->GetStats().replaced == 1);
    CHECK(memory->GetStats().count == 2);
}

TEST_CASE("Episode admission treats equivalent rounded rewards as ties", "[rfd0218][replay_buffer][top_episode]")
{
    const auto config = MakeConfig(24, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto destination = MakeEpisodeReplay(config, 2);
    const auto source = MakeEpisodeReplay(config, 1);
    std::vector<rl::TopEpisodeMemory::Admission> events;
    auto memory = std::make_shared<rl::TopEpisodeMemory>(destination, 2, 0, kNewerTie, [&](const auto& event) {
        events.push_back(event);
    });
    auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 1, 24, 6, 0, false);
    const auto push = [&](std::initializer_list<float> rewards) {
        int64_t step = 0;
        for (const float reward : rewards) {
            capture->Push(MakeBatch({float(step)}, {float(step + 1)}, {reward},
                {step + 1 == std::ssize(rewards)}, {false}, {step == 0}), std::array{0.997f});
            ++step;
        }
    };

    push({0.3f});
    push({0.3f});
    REQUIRE(events.size() == 2);
    push({0.1f, 0.1f, 0.1f});
    REQUIRE(events.size() == 3);
    REQUIRE(events.back().replaced);
    CHECK(events.back().replaced->episode_count == 1);
    CHECK(events.back().entry.suffix_reward_sum == 3 * static_cast<double>(0.1f));
    CHECK(memory->GetStats().min_return == events.back().entry.suffix_reward_sum);
    CHECK(memory->GetStats().max_return == static_cast<double>(0.3f));
    CHECK(memory->GetStats().length_lost == 0);
    CHECK(memory->GetStats().expired_replaced == 0);
    CHECK(memory->GetStats().expired_count == 0);

    push({0.29f});
    CHECK(events.size() == 3);

    push({1e-8f, 0.1f, 0.1f, 0.1f, 0, 0, 0});
    REQUIRE(events.size() == 4);
    CHECK(events.back().entry.episode_reward_sum > events.back().entry.suffix_reward_sum);
    CHECK(memory->GetStats().rank_lost == 0);
}

TEST_CASE("Shorter top episodes win rounded score ties", "[rfd0218][replay_buffer][top_episode]")
{
    constexpr TopMemory::TieConfig tie{.mode = TopMemory::TieMode::Shorter, .fresh_shorter = {}};
    SECTION("Full memory ranks by score and length, with admission order breaking exact ties") {
        EpisodeAdmissionFixture fixture(3, tie);
        const auto empty = fixture.memory.GetStats();
        CHECK(std::isnan(empty.min_length));
        CHECK(std::isnan(empty.mean_length));
        CHECK(std::isnan(empty.max_length));
        CHECK_FALSE(fixture.Admit(0, 1, 1));
        CHECK_FALSE(fixture.Admit(-1, 1, 2));
        REQUIRE(fixture.Admit(6.5, 1100, 1200));
        REQUIRE(fixture.Admit(6.5, 1100, 2400));
        REQUIRE(fixture.Admit(6.5, 800, 3300));
        CHECK_FALSE(fixture.Admit(6.5, 3000, 6500));
        CHECK_FALSE(fixture.Admit(0, 1, 6501));
        CHECK_FALSE(fixture.Admit(-1, 1, 6502));
        CHECK_FALSE(fixture.Admit(3.5, 1, 6503));
        const auto same_length = fixture.Admit(6.5, 1100, 7700);
        REQUIRE(same_length);
        REQUIRE(same_length->replaced);
        CHECK(same_length->replaced->episode_count == 3);
        const auto shorter = fixture.Admit(6.5, 900, 8700);
        REQUIRE(shorter);
        REQUIRE(shorter->replaced);
        CHECK(shorter->replaced->episode_count == 4);
        const auto higher = fixture.Admit(7.5, 20000, 29000);
        REQUIRE(higher);
        REQUIRE(higher->replaced);
        CHECK(higher->replaced->episode_length == 1100);
        const auto stats = fixture.memory.GetStats();
        CHECK(stats.min_length == 800);
        CHECK(stats.mean_length == Catch::Approx((800.0 + 900 + 20000) / 3));
        CHECK(stats.max_length == 20000);
        CHECK(stats.length_lost == 1);
        CHECK(stats.expired_replaced == 0);
        CHECK(stats.expired_count == 0);
    }
    SECTION("Rounded scores compare equal in either order") {
        EpisodeAdmissionFixture fixture(1, tie);
        constexpr double single = 0.3f;
        constexpr double split = 3 * static_cast<double>(0.1f);
        REQUIRE(fixture.Admit(single, 5, 5));
        const auto shorter = fixture.Admit(split, 3, 8);
        REQUIRE(shorter);
        REQUIRE(shorter->replaced);
        CHECK(shorter->replaced->episode_length == 5);
        CHECK_FALSE(fixture.Admit(single, 5, 13));
        CHECK(fixture.memory.GetStats().length_lost == 1);
    }
}

TEST_CASE("Expired top episodes yield only within the lowest score", "[rfd0218][replay_buffer][top_episode]")
{
    constexpr TopMemory::TieConfig tie{.mode = TopMemory::TieMode::FreshShorter, .fresh_shorter = {.lifetime_steps = 100}};
    SECTION("Each candidate follows the same score table with and without an expired slot") {
        const auto [score, length, admit_when_fresh, admit_when_expired] = GENERATE(
            std::tuple{6.5, 900, true, true},
            std::tuple{6.5, 3000, false, true},
            std::tuple{6.5, 1100, true, true},
            std::tuple{7.5, 20000, true, true},
            std::tuple{3.5, 900, false, false});
        const auto expired = GENERATE(false, true);
        CAPTURE(score, length, expired);
        EpisodeAdmissionFixture fixture(3, tie);
        REQUIRE(fixture.Admit(6.5, 800, 1));
        REQUIRE(fixture.Admit(6.5, 1100, 10));
        REQUIRE(fixture.Admit(6.5, 1100, 11));
        const auto candidate = fixture.Admit(score, length, expired ? 101 : 100);
        REQUIRE(candidate.has_value() == (expired ? admit_when_expired : admit_when_fresh));
        if (candidate) {
            REQUIRE(candidate->replaced);
            CHECK(candidate->replaced->episode_count == (expired ? 1 : 2));
            CHECK(candidate->replaced_expired == expired);
        }
    }
    SECTION("The lifetime boundary changes eligibility and counts only the expired entries still present") {
        EpisodeAdmissionFixture fixture(3, tie);
        REQUIRE(fixture.Admit(6.5, 800, 1));
        REQUIRE(fixture.Admit(6.5, 1100, 2));
        REQUIRE(fixture.Admit(6.5, 1100, 3));
        CHECK_FALSE(fixture.Admit(6.5, 3000, 100));
        CHECK(fixture.memory.GetStats().length_lost == 1);
        CHECK(fixture.memory.GetStats().expired_count == 0);
        const auto at_boundary = fixture.Admit(6.5, 3000, 101);
        REQUIRE(at_boundary);
        REQUIRE(at_boundary->replaced);
        CHECK(at_boundary->replaced->episode_count == 1);
        CHECK(at_boundary->replaced_expired);
        CHECK(fixture.memory.GetStats().expired_count == 0);
        CHECK_FALSE(fixture.Admit(0, 1, 103));
        CHECK(fixture.memory.GetStats().expired_count == 2);
        CHECK(fixture.memory.GetStats().expired_replaced == 1);
        CHECK_FALSE(fixture.Admit(3.5, 1, 104));
        const auto higher = fixture.Admit(7.5, 20000, 105);
        REQUIRE(higher);
        REQUIRE(higher->replaced);
        CHECK(higher->replaced->episode_count == 2);
        CHECK(higher->replaced_expired);
        const auto stats = fixture.memory.GetStats();
        CHECK(stats.expired_count == 1);
        CHECK(stats.expired_replaced == 2);
        CHECK(stats.length_lost == 1);
        CHECK(stats.min_length == 1100);
        CHECK(stats.mean_length == Catch::Approx((1100.0 + 3000 + 20000) / 3));
        CHECK(stats.max_length == 20000);
    }
    SECTION("The shortest fresh candidate takes the lowest slot while a higher expired score remains") {
        EpisodeAdmissionFixture fixture(3, tie);
        REQUIRE(fixture.Admit(7.5, 800, 1));
        REQUIRE(fixture.Admit(6.5, 1100, 10));
        REQUIRE(fixture.Admit(6.5, 900, 11));
        const auto shorter = fixture.Admit(6.5, 850, 101);
        REQUIRE(shorter);
        REQUIRE(shorter->replaced);
        CHECK(shorter->replaced->episode_count == 2);
        CHECK_FALSE(shorter->replaced_expired);
        CHECK(fixture.memory.GetStats().expired_count == 1);
        const auto tied_length = fixture.Admit(6.5, 900, 102);
        REQUIRE(tied_length);
        REQUIRE(tied_length->replaced);
        CHECK(tied_length->replaced->episode_count == 3);
        CHECK_FALSE(tied_length->replaced_expired);
        CHECK(fixture.memory.GetStats().max_return == 7.5);
    }
    SECTION("Expired entries of a lower score rank first for replacement") {
        EpisodeAdmissionFixture fixture(3, tie);
        REQUIRE(fixture.Admit(7.5, 800, 1));
        REQUIRE(fixture.Admit(6.5, 800, 2));
        REQUIRE(fixture.Admit(6.5, 1100, 5));
        const auto same = fixture.Admit(6.5, 3000, 102);
        REQUIRE(same);
        REQUIRE(same->replaced);
        CHECK(same->replaced->episode_count == 2);
        CHECK(same->replaced_expired);
        CHECK(fixture.memory.GetStats().max_return == 7.5);
        CHECK(fixture.memory.GetStats().expired_count == 1);
    }
}

TEST_CASE("Episode capture ignores inactive rewards and ends", "[rfd0225][active_rows][top_episode]")
{
    const auto config = MakeConfig(48, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto source = MakeEpisodeReplay(config, 2);
    const auto destination = MakeEpisodeReplay(config, 6);
    std::vector<TopMemory::Admission> events;
    const auto memory = std::make_shared<TopMemory>(destination, 6, 0, kNewerTie,
        [&](const auto& event) { events.push_back(event); });
    const auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 2, 24, 2, 0, true);
    const std::array gammas{ config.gamma };
    capture->Push(MakeBatch({1, 2}, {2, 3}, {1, 4}, {false, false}, {false, false}, {true, true}), gammas);
    auto gap = MakeBatch({2, 0}, {3, 0}, {1, 99}, {false, true}, {false, false}, {false, false});
    gap.state.active = torch::tensor({true, false});
    capture->Push(gap, gammas);
    REQUIRE(events.empty());
    capture->Push(MakeBatch({3, 3}, {4, 4}, {1, 2}, {false, true}, {false, false}, {false, false}), gammas);
    REQUIRE(events.size() == 1);
    CHECK(events.front().entry.episode_length == 2);
    CHECK(events.front().entry.suffix_reward_sum == 6);
    CHECK(events.front().entry.end_step == 5);
}

TEST_CASE("An inactive batch leaves every stored episode transition unchanged", "[rfd0225][active_rows][top_episode]")
{
    const auto config = MakeConfig(48, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM);
    const std::array gammas{ config.gamma };
    const auto sample = [&](bool gap) {
        const auto source = MakeEpisodeReplay(config, 3);
        const auto destination = MakeEpisodeReplay(config, 6);
        const auto memory = std::make_shared<TopMemory>(destination, 6, 0, kNewerTie, [](const auto&) {});
        const auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 3, 16, 2, 0, true);
        const std::vector<bool> yes(3, true), no(3, false);
        capture->Push(MakeBatch({1, 3, 5}, {3, 5, 7}, {1, 2, 3}, no, no, yes), gammas);
        if (gap) {
            auto skipped = MakeBatch({1000, 1000, 1000}, {1000, 1000, 1000}, {99, 99, 99}, yes, yes, no);
            skipped.state.active = torch::zeros({3}, torch::kBool);
            capture->Push(skipped, gammas);
        }
        capture->Push(MakeBatch({3, 5, 7}, {4, 6, 8}, {1, 2, 3}, yes, no, no), gammas);
        REQUIRE(destination->Size() == 6);
        anet::RandomGenerator random(225);
        rl::ExperienceSamples result;
        REQUIRE(destination->SampleUniqueUniform(result, destination->Size(), random, gammas));
        return result;
    };
    const auto expected = sample(false);
    const auto actual = sample(true);
    CHECK(torch::equal(actual.obs.At(kVectorKey), expected.obs.At(kVectorKey)));
    CHECK(torch::equal(actual.next_state.next_obs.At(kVectorKey), expected.next_state.next_obs.At(kVectorKey)));
    CHECK(torch::equal(actual.actions, expected.actions));
    CHECK(torch::equal(actual.target_returns, expected.target_returns));
    CHECK(torch::equal(actual.next_state.terminals, expected.next_state.terminals));
    CHECK(torch::equal(actual.next_state.truncated, expected.next_state.truncated));
}

TEST_CASE("Episode capture counts full lengths and the steps of all lanes", "[rfd0218][replay_buffer][top_episode]")
{
    const auto config = MakeConfig(48, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto source = MakeEpisodeReplay(config, 2);
    std::vector<TopMemory::Admission> events;
    const auto report = [&](const auto& event) { events.push_back(event); };
    SECTION("Terminations and truncations both reset the length of only the ending lane") {
        const auto include_truncated = GENERATE(false, true);
        const auto destination = MakeEpisodeReplay(config, 6);
        const auto memory = std::make_shared<TopMemory>(destination, 6, 0, kNewerTie, report);
        const auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 2, 24, 2, 0, include_truncated);
        capture->Push(MakeBatch({0, 0}, {1, 1}, {1, 4}, {false, false}, {false, true}, {true, true}), std::array{0.997f});
        if (include_truncated) {
            REQUIRE(events.size() == 1);
            CHECK(events.back().entry.episode_length == 1);
            CHECK(events.back().entry.end_step == 2);
        } else {
            CHECK(events.empty());
        }
        capture->Push(MakeBatch({1, 0}, {2, 1}, {2, 1}, {false, true}, {false, false}, {false, true}), std::array{0.997f});
        REQUIRE(events.size() == (include_truncated ? 2 : 1));
        CHECK(events.back().entry.episode_count == 2);
        CHECK(events.back().entry.source_lane == 1);
        CHECK(events.back().entry.episode_length == 1);
        CHECK(events.back().entry.end_step == 4);
        capture->Push(MakeBatch({2, 0}, {3, 1}, {3, 0}, {true, true}, {false, false}, {false, true}), std::array{0.997f});
        REQUIRE(events.size() == (include_truncated ? 3 : 2));
        CHECK(events.back().entry.source_lane == 0);
        CHECK(events.back().entry.episode_length == 3);
        CHECK(events.back().entry.end_step == 6);
        CHECK(events.back().entry.suffix_reward_sum == 5);
        capture->Push(MakeBatch({0, 0}, {1, 1}, {1, 0}, {true, true}, {false, false}, {true, true}), std::array{0.997f});
        REQUIRE(events.size() == (include_truncated ? 4 : 3));
        CHECK(events.back().entry.episode_length == 1);
        CHECK(events.back().entry.end_step == 8);
    }
    SECTION("Same-push admissions share a time and expire in admission order") {
        const auto destination = MakeEpisodeReplay(config, 2);
        const TopMemory::TieConfig tie{.mode = TopMemory::TieMode::FreshShorter, .fresh_shorter = {.lifetime_steps = 2}};
        const auto memory = std::make_shared<TopMemory>(destination, 2, 0, tie, report);
        const auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 2, 24, 2, 0, false);
        capture->Push(MakeBatch({0, 0}, {1, 1}, {3, 3}, {true, true}, {false, false}, {true, true}), std::array{0.997f});
        REQUIRE(events.size() == 2);
        CHECK(events[0].entry.source_lane == 0);
        CHECK(events[1].entry.source_lane == 1);
        CHECK(events[0].entry.end_step == 2);
        CHECK(events[1].entry.end_step == 2);
        capture->Push(MakeBatch({0, 0}, {1, 1}, {3, 0}, {true, true}, {false, false}, {true, true}), std::array{0.997f});
        REQUIRE(events.size() == 3);
        REQUIRE(events.back().replaced);
        CHECK(events.back().replaced->source_lane == 0);
        CHECK(events.back().replaced_expired);
        CHECK(memory->GetStats().expired_count == 1);
    }
}

TEST_CASE("Episode capture warns once when positive rewards meet the copy length limit", "[rfd0218][replay_buffer][top_episode]")
{
    struct Scenario {
        std::vector<float> rewards;
        int64_t max_length;
        bool truncated;
        bool include_truncated;
        int64_t expected_limit;
        int expected_warnings;
    };
    const auto scenario = GENERATE(
        (Scenario{.rewards = {1, 1, 1}, .max_length = 2, .truncated = false, .include_truncated = false,
            .expected_limit = 2, .expected_warnings = 1}),
        (Scenario{.rewards = {5, -1, -1}, .max_length = 2, .truncated = false, .include_truncated = false,
            .expected_limit = 2, .expected_warnings = 1}),
        (Scenario{.rewards = {-5, 1, 1}, .max_length = 2, .truncated = false, .include_truncated = false,
            .expected_limit = 2, .expected_warnings = 1}),
        (Scenario{.rewards = {1, 1}, .max_length = 2, .truncated = false, .include_truncated = false,
            .expected_limit = 2, .expected_warnings = 0}),
        (Scenario{.rewards = {-1, 0, 0}, .max_length = 2, .truncated = false, .include_truncated = false,
            .expected_limit = 2, .expected_warnings = 0}),
        (Scenario{.rewards = {1, 1, 1, 1}, .max_length = 4, .truncated = true, .include_truncated = true,
            .expected_limit = 3, .expected_warnings = 1}),
        (Scenario{.rewards = {1, 1, 1, 1}, .max_length = 4, .truncated = true, .include_truncated = false,
            .expected_limit = 3, .expected_warnings = 0}));
    CAPTURE(scenario.rewards, scenario.max_length, scenario.truncated, scenario.include_truncated);
    anet::log::ResetNotifications();
    anet::test::LogCaptureGuard logs;
    const auto destination = MakeEpisodeReplay(MakeConfig(8, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM), 1);
    const auto source = MakeEpisodeReplay(MakeConfig(4), 1);
    const auto memory = std::make_shared<TopMemory>(destination, 1, 0, kNewerTie, nullptr);
    const auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 1, 4, scenario.max_length, 0, scenario.include_truncated);
    for (int episode = 0; episode < 2; ++episode) {
        for (size_t step = 0; step < scenario.rewards.size(); ++step) {
            const bool last = step + 1 == scenario.rewards.size();
            capture->Push(MakeBatch({float(step)}, {float(step + 1)}, {scenario.rewards[step]},
                {last && !scenario.truncated}, {last && scenario.truncated}, {step == 0}), std::array{0.997f});
        }
    }
    logs.Flush();
    std::vector<std::string> warnings;
    for (const auto& record : logs.Records()) {
        if (record.message.starts_with("Top episode memory:")) {
            CHECK(record.level == wxLOG_Warning);
            warnings.push_back(record.message);
        }
    }
    REQUIRE(warnings.size() == scenario.expected_warnings);
    if (!warnings.empty()) {
        CHECK(warnings.front() == "Top episode memory: episode length " + std::to_string(scenario.rewards.size())
            + " exceeds the copyable length " + std::to_string(scenario.expected_limit)
            + " (source_lane=0 episode_count=1 max_episode_length=" + std::to_string(scenario.max_length)
            + " source_lane_capacity=4). Ranking and copy use its last " + std::to_string(scenario.expected_limit)
            + " steps.");
    }
}

TEST_CASE("Episode capture exports only admissions and numbers each training lane", "[rfd0201][replay_buffer][top_episode]")
{
    struct CountingSource : BlockingReplayBufferBase<rl::EpisodeReplayBuffer> {
        explicit CountingSource(std::shared_ptr<rl::EpisodeReplayBuffer> real)
            : replay(std::move(real)) {}

        void Push(const rl::BatchExperience& batch, std::span<const float> gammas) override {
            replay->Push(batch, gammas);
        }
        rl::EpisodeExperience ExportLastEpisode(int64_t lane, int64_t limit) const override {
            ++exports;
            return replay->ExportLastEpisode(lane, limit);
        }
        void ReplaceLane(int64_t lane, const rl::EpisodeExperience& episode, const anet::TensorDict& info) override {
            replay->ReplaceLane(lane, episode, info);
        }

        std::shared_ptr<rl::EpisodeReplayBuffer> replay;
        mutable int exports = 0;
    };
    const auto config = MakeConfig(32, 1, 0.997f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto source = std::make_shared<CountingSource>(MakeEpisodeReplay(config, 2));
    const auto destination = MakeEpisodeReplay(config, 1);
    std::vector<rl::TopEpisodeMemory::Admission> events;
    auto memory = std::make_shared<rl::TopEpisodeMemory>(
        destination, 1, 0, kNewerTie, [&](const auto& entry) {
            CHECK(destination->Size() > 0);
            events.push_back(entry);
        });
    auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 2, 16, 2, 0, false);
    const auto push = [&](std::vector<float> rewards, std::vector<bool> ends, std::vector<bool> cuts,
                          std::vector<bool> starts) {
        capture->Push(MakeBatch({1, 2}, {3, 4}, rewards, ends, cuts, starts), std::array{0.997f});
    };
    push({5, 0}, {true, true}, {false, false}, {true, true});
    REQUIRE(source->exports == 1);
    REQUIRE(events.size() == 1);
    CHECK(events[0].entry.source_lane == 0);
    CHECK(events[0].entry.episode_count == 1);
    CHECK(events[0].slot == 0);
    push({10, 20}, {false, false}, {false, true}, {true, true});
    push({-1, 0}, {false, true}, {false, false}, {false, true});
    push({-1, 0}, {true, true}, {false, false}, {false, true});
    CHECK(memory->GetStats().rank_lost == 1);
    CHECK(source->exports == 1);
    push({0, 6}, {true, true}, {false, false}, {true, true});
    REQUIRE(source->exports == 2);
    REQUIRE(events.size() == 2);
    const auto& admitted = events.back();
    CHECK(admitted.slot == 0);
    CHECK(admitted.entry.source_lane == 1);
    CHECK(admitted.entry.episode_count == 5);
    CHECK(admitted.entry.episode_reward_sum == 6);
    CHECK(admitted.entry.suffix_reward_sum == 6);
    REQUIRE(admitted.replaced);
    CHECK(admitted.replaced->source_lane == 0);
    CHECK(admitted.replaced->episode_count == 1);
}

TEST_CASE("Mixed replay delegates shortage and priorities to their source", "[rfd0201][replay_buffer][mixed_replay]")
{
    const auto primary = MakeBuffer(MakeConfig(24), 1);
    const auto secondary = MakeBuffer(MakeConfig(24, 1, 0.99f, 1, rl::ReplaySamplerType::UNIFORM), 1);
    // 受け先を2番目に置いて、組順と優先度更新の取り違えを検出する。
    auto mixed = rl::CreateMixedReplayBuffer({{.replay = secondary.rb, .count = 2, .receives_push = false}, {.replay = primary.rb, .count = 2, .receives_push = true}});
    const std::array gamma{0.99f};
    for (int t = 0; t < 8; ++t) mixed->Push(MakeBatch({float(t)}, {float(t + 1)}, {1}, {false}, {false}, {t == 0}), gamma);
    REQUIRE(mixed->Size() == primary.rb->Size());
    REQUIRE(secondary.rb->Size() == 0);
    rl::ExperienceSamples samples;
    mixed->Sample(samples, 4, 0.4f, gamma);
    CHECK(torch::equal(samples.replay_index, torch::ones({4}, torch::kInt64)));
    for (int t = 0; t < 5; ++t) secondary.rb->Push(MakeBatch({float(20 + t)}, {float(21 + t)}, {1}, {false}, {false}, {t == 0}), gamma);
    mixed->Sample(samples, 4, 0.4f, gamma);
    CHECK(torch::equal(samples.replay_index, torch::tensor({0, 0, 1, 1}, torch::kInt64)));
    CHECK(samples.obs.At(kVectorKey)[0].item<float>() >= 20);
    CHECK(samples.obs.At(kVectorKey)[2].item<float>() < 20);
    CHECK(samples.is_weights[0].item<float>() == 1);
    const auto total = primary.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL).value();
    CHECK(mixed->UpdatePriorities({samples.replay_item_keys[0].item<int64_t>()}, {144}).applied_count == 0);
    CHECK(primary.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL).value() == total);
    CHECK(mixed->UpdatePriorities({samples.replay_item_keys[2].item<int64_t>()}, {144}).applied_count == 1);
    CHECK(primary.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL).value() > total);
    mixed->SetSampleCounts(std::array<int64_t, 2>{0, 4});
    mixed->Sample(samples, 4, 0.4f, gamma);
    CHECK(torch::equal(samples.replay_index, torch::ones({4}, torch::kInt64)));
    CHECK_THROWS(mixed->SetSampleCounts(std::array<int64_t, 1>{4}));
    CHECK_THROWS(mixed->SetSampleCounts(std::array<int64_t, 2>{-1, 5}));
    CHECK_THROWS(mixed->Sample(samples, 3, 0.4f, gamma));
    CHECK_THROWS(rl::CreateMixedReplayBuffer({}));
    CHECK_THROWS(rl::CreateMixedReplayBuffer({{.replay = nullptr, .count = 1, .receives_push = true}}));
    CHECK_THROWS(rl::CreateMixedReplayBuffer({{.replay = primary.rb, .count = -1, .receives_push = true}}));
    CHECK_THROWS(rl::CreateMixedReplayBuffer({{.replay = primary.rb, .count = 1, .receives_push = false}}));
    CHECK_THROWS(rl::CreateMixedReplayBuffer({{.replay = primary.rb, .count = 1, .receives_push = true}, {.replay = secondary.rb, .count = 1, .receives_push = true}}));
    const auto stacked = MakeBuffer(MakeConfig(24, 1, 0.99f, 3), 1);
    CHECK_THROWS(rl::CreateMixedReplayBuffer({{.replay = primary.rb, .count = 1, .receives_push = true}, {.replay = stacked.rb, .count = 1, .receives_push = false}}));
}

TEST_CASE("Copied episode rows match replay through true terminals and truncations", "[rfd0201][replay_buffer][top_episode]")
{
    const int ending = GENERATE(0, 1, 2); // 真の終端、打ち切り、両方。
    const int max_length = GENERATE(5, 4);
    auto config = MakeConfig(24, 3, 0.997f, 2, rl::ReplaySamplerType::UNIFORM);
    config.reward_component_count = 2;
    config.needs_return_recompute = {false, true};
    const auto destination = MakeEpisodeReplay(config, 1);
    std::vector<rl::TopEpisodeMemory::Admission> accepted;
    auto memory = std::make_shared<rl::TopEpisodeMemory>(destination, 1, 0, kNewerTie,
        [&](const auto& admission) { accepted.push_back(admission); });
    const std::array gammas{0.997f, 0.75f};
    anet::RandomGenerator random(201);
    for (int episode = 1; episode <= 2; ++episode) {
        const auto source = MakeEpisodeReplay(config, 1);
        auto capture = rl::CreateEpisodeCapturingReplayBuffer(source, memory, 1, 24, max_length, 0, true);
        // 現在観測を固定し、リセット前の次観測と報酬を入れ替えの前後で変える。
        for (int t = 0; t < 5; ++t) {
            const bool last = t == 4;
            auto batch = MakeBatch({float(t)}, {last ? float(700 * episode) : float(t + 1)}, {0},
                {last && ending != 1}, {last && ending != 0}, {t == 0});
            batch.action->GetAction().fill_((t + episode) % 2);
            batch.reward = torch::tensor({{float(episode * (t + 1)), float(-t)}});
            capture->Push(batch, gammas);
        }
        REQUIRE(accepted.size() == episode);
        CHECK(accepted.back().entry.suffix_reward_sum == (max_length == 5 ? 15 : 14) * episode);
        // Replay 本体でも最後の遷移が抽選可能になるまで、別エピソードの観測で進める。
        for (int t = 0; t < 4; ++t) {
            auto batch = MakeBatch({float(100 + t)}, {float(101 + t)}, {0}, {false}, {false}, {t == 0});
            batch.reward = torch::zeros({1, 2});
            source->Push(batch, gammas);
        }
        rl::ExperienceSamples original, copied;
        REQUIRE(source->SampleUniqueUniform(original, source->Size(), random, gammas));
        REQUIRE(destination->SampleUniqueUniform(copied, destination->Size(), random, gammas));
        const int first = max_length == 5 ? 0 : 2;
        REQUIRE(copied.actions.size(0) == 5 - first);
        std::set<int> seen;
        for (int64_t row = 0; row < copied.actions.size(0); ++row) {
            const int t = copied.obs.At(kVectorKey)[row].flatten()[-1].item<int>();
            CAPTURE(ending, episode, max_length, t);
            REQUIRE(t >= first);
            REQUIRE(t < 5);
            REQUIRE(seen.insert(t).second);
            const auto matches = original.obs.At(kVectorKey).flatten(1).select(1, -1).eq(t).nonzero();
            REQUIRE(matches.numel() == 1);
            const auto from = matches.item<int64_t>();
            CHECK(torch::equal(original.obs.At(kVectorKey)[from], copied.obs.At(kVectorKey)[row]));
            CHECK(torch::equal(original.actions[from], copied.actions[row]));
            CHECK(torch::equal(original.target_returns[from], copied.target_returns[row]));
            CHECK(torch::equal(original.n_steps[from], copied.n_steps[row]));
            CHECK(torch::equal(original.next_state.terminals[from], copied.next_state.terminals[row]));
            CHECK(torch::equal(original.next_state.truncated[from], copied.next_state.truncated[row]));
            if (!original.next_state.terminals[from].item<bool>()) {
                const auto next = copied.next_state.next_obs.At(kVectorKey)[row];
                CHECK(torch::equal(original.next_state.next_obs.At(kVectorKey)[from], next));
                if (original.next_state.truncated[from].item<bool>()) CHECK(next.flatten()[-1].item<int>() == 700 * episode);
            }
            double discounted = 0;
            for (int i = t; i < 5; ++i) discounted += std::pow(double(gammas[0]), i - t) * episode * (i + 1);
            CHECK(copied.info.At(rl::kEpisodeDiscountedReturnKey)[row].item<float>() == Catch::Approx(discounted));
        }
        CHECK(seen.count(4) == 1);
    }
    CHECK(memory->GetStats().replaced == 1);
}


// ======================================================
// サンプリング窓の境界
// ======================================================

TEST_CASE("Replay windows retain episode boundaries through ring wrap and transfer", "[replay_buffer][rfd0098]")
{
    auto config = MakeConfig(16, 2, 0.5f, 3, rl::ReplaySamplerType::UNIFORM);
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 4);
    const auto buffer = MakeBuffer(config, 1);
    bool episode_start = true;
    for (int t = 0; t < 60; ++t) {
        const bool done = t % 11 == 8;
        const bool truncated = t % 11 == 10;
        anet::TensorDict info;
        info.Set("decision", torch::tensor({ episode_start || t % 3 == 0 }, torch::kBool));
        buffer.rb->Push(MakeBatch({ float(t) }, { truncated ? -float(t + 1) : float(t + 1) },
            { float(t + 1) }, { done }, { truncated }, { episode_start }, false, info), std::array{buffer.config.gamma});
        episode_start = done || truncated;
    }
    anet::RandomGenerator random(98);
    rl::ExperienceSamples samples;
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, std::array{buffer.config.gamma}));
    samples = samples.To(torch::kCPU);
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const int start = static_cast<int>(samples.obs.At(kVectorKey)[row][-1].item<float>());
        const int length = samples.window.lengths[row].item<int>();
        int maximum = 0;
        for (int offset = 0; offset < 4; ++offset) {
            const int time = start + offset;
            if (offset && time % 3 == 0) break;
            ++maximum;
            if (time % 11 == 8 || time % 11 == 10) break;
        }
        REQUIRE(samples.window.max_lengths[row].item<int>() == maximum);
        REQUIRE(length <= maximum);
        float expected = 0.0f;
        for (int offset = 0; offset < length; ++offset) expected += std::pow(0.5f, offset) * (start + offset + 1);
        REQUIRE(samples.window.returns[row].item<float>() == Catch::Approx(expected));
        const int last = start + length - 1;
        REQUIRE(samples.window.terminals[row].item<bool>() == (last % 11 == 8));
        REQUIRE(samples.window.truncated[row].item<bool>() == (last % 11 == 10));
        if (last % 11 != 8) {
            const float next = last % 11 == 10 ? -float(last + 1) : float(last + 1);
            REQUIRE(samples.window.next_obs.At(kVectorKey)[row][-1].item<float>() == Catch::Approx(next));
        }
    }
}

TEST_CASE("Perception round trips actor observations through replay and decision windows", "[replay_buffer][perception]")
{
    const int stack_count = GENERATE(1, 4);
    constexpr char kOlder[] = "older_vector";
    constexpr char kPrevious[] = "prev_action";
    const auto env = MakeEnvSpec(true);
    anet::ConfigData data;
    data.Set("perception.structure", "stack > older > prev");
    data.Set("perception.block.[stack].type", "FrameStack");
    data.Set("perception.block.[stack].count", stack_count);
    data.Set("perception.block.[stack].keys.mode", "listed");
    data.Set("perception.block.[stack].keys.listed.names", kVectorKey);
    data.Set("perception.block.[older].type", "Series");
    data.Set("perception.block.[older].input_key", kVectorKey);
    data.Set("perception.block.[older].output_key", kOlder);
    data.Set("perception.block.[older].first", -7);
    data.Set("perception.block.[older].last", -4);
    data.Set("perception.block.[older].fill.mode", "repeat_first");
    data.Set("perception.block.[prev].type", "PrevAction");
    const anet::ForwarderBuilder builder(data, "perception", 161);
    const auto& frame_specs = env.state_spec.obs_spec;
    const auto action_specs = rl::MakeActionSeriesSpecs(env.action_spec);
    const auto actor = builder.BuildForwarder(rl::MakePerceptionFromSeriesRequest(), frame_specs, action_specs);
    const auto ranges = actor->GetRequiredSeries();
    auto replay_config = MakeConfig(32, 4, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    replay_config.series_ranges = ranges;
    replay_config.stack_mask = false;
    replay_config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 3);
    const auto replay = MakeBuffer(replay_config, 1, true);
    const auto store = builder.BuildForwarder(rl::MakeFrameWithStatsUpdateRequest(), frame_specs);
    data.Set("perception.structure", "prev > older > stack");
    const anet::ForwarderBuilder reversed(data, "perception", 161);
    const auto recover = reversed.BuildForwarder(rl::MakePerceptionFromSeriesRequest(), frame_specs, action_specs);
    const std::array frame_keys{std::string(kVectorKey), std::string(kMaskKey)};
    anet::LaneTimeTensorStore history(8, true, 1);
    const auto act = [&](anet::TensorDict frame, const torch::Tensor& starts, const torch::Tensor& executed_action) {
        const std::array<uint8_t, 1> marks{starts.item<bool>()};
        frame.Set(rl::kActionSeriesKey, executed_action);
        history.Append(frame, marks);
        const std::array base{anet::LaneTimeIndex{.lane = 0, .time = history.GetLatestTime(0)}};
        const auto bundle = history.Take(base, frame_keys, ranges);
        const auto output = actor->Forward(bundle);
        if (frame.At(kVectorKey).item<float>() == 15.f) {
            RequireFlatApprox(bundle.At(kOlder), {8.f, 9.f, 10.f, 11.f});
            RequireFlatApprox(output.At(kOlder), {8.f, 9.f, 10.f, 11.f});
            if (stack_count == 4) {
                RequireFlatApprox(bundle.At(kVectorKey), {12.f, 13.f, 14.f, 15.f});
                RequireFlatApprox(output.At(kVectorKey), {12.f, 13.f, 14.f, 15.f});
            }
        }
        return output;
    };
    std::vector<anet::TensorDict> actor_inputs;
    anet::TensorDict truncated_input;
    constexpr int kTruncation = 2;
    constexpr int kTerminal = 6;
    const std::array gammas{replay_config.gamma};
    for (int step = 0; step < 20; ++step) {
        const bool episode_start = step == 0 || step == kTruncation + 1 || step == kTerminal + 1;
        const bool truncated = step == kTruncation;
        anet::TensorDict info;
        info.Set(rl::BatchActionInfo::kKeyDecision, BoolTensor({episode_start}));
        auto experience = MakeBatch({float(step)}, {truncated ? -1.0f : float(step + 1)}, {1.0f},
            {step == kTerminal}, {truncated}, {episode_start}, true, info);
        // 次の判断まではエピソード開始時に選んだ行動を繰り返す。
        experience.action->GetAction().fill_(step > kTruncation && step <= kTerminal ? 1 : 0);
        actor_inputs.push_back(act(experience.state.obs, experience.state.episode_start, experience.action->GetAction()));
        if (truncated) {
            truncated_input = act(experience.next_state.obs, BoolTensor({false}), torch::full({1}, -1, torch::kLong));
        }
        experience.state.obs = store->Forward(experience.state.obs);
        experience.next_state.obs = store->Forward(experience.next_state.obs);
        replay.rb->Push(experience, gammas);
    }

    anet::RandomGenerator random(161);
    rl::ExperienceSamples samples;
    REQUIRE(replay.rb->SampleUniqueUniform(samples, replay.rb->Size(), random, gammas));
    const auto current = recover->Forward(samples.obs);
    const auto next = recover->Forward(samples.next_state.next_obs);
    const auto window = recover->Forward(samples.window.next_obs);
    bool saw_first = false;
    bool saw_truncation = false;
    bool saw_short_terminal = false;
    bool saw_truncated_window = false;
    for (int64_t row = 0; row < current.At(kVectorKey).size(0); ++row) {
        const int start = current.At(kMaskKey)[row][0].item<int>();
        const int n = samples.n_steps[row].item<int>();
        const int length = samples.window.lengths[row].item<int>();
        CAPTURE(stack_count, row, start, n, length);
        saw_first |= start == 0;
        const bool truncated = samples.next_state.truncated[row].item<bool>();
        const bool window_truncated = samples.window.truncated[row].item<bool>();
        saw_truncation |= truncated;
        saw_short_terminal |= n < replay_config.n_step && samples.next_state.terminals[row].item<bool>();
        saw_truncated_window |= window_truncated;
        for (const auto* key : {kVectorKey, kOlder, kPrevious}) {
            CAPTURE(key);
            CHECK(torch::equal(current.At(key)[row], actor_inputs.at(start).At(key)[0]));
            CHECK(torch::equal(next.At(key)[row], (truncated ? truncated_input : actor_inputs.at(start + n)).At(key)[0]));
            CHECK(torch::equal(window.At(key)[row],
                (window_truncated ? truncated_input : actor_inputs.at(start + length)).At(key)[0]));
        }
    }
    CHECK(saw_first);
    CHECK(saw_truncation);
    CHECK(saw_short_terminal);
    CHECK(saw_truncated_window);
    REQUIRE(current.At(kMaskKey).select(1, 0).eq(15).any().item<bool>());
    CHECK(torch::equal(samples.obs.At(kOlder), current.At(kOlder)));
    CHECK(torch::equal(samples.obs.At(kVectorKey), current.At(kVectorKey)));
}

TEST_CASE("Replay decision windows preserve margins and sample lengths uniformly", "[replay_buffer][rfd0098]")
{
    auto config = MakeConfig(32, 1, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto ordinary = MakeBuffer(config, 1);
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 4);
    const auto windowed = MakeBuffer(config, 1);
    for (int step = 0; step < 16; ++step) {
        anet::TensorDict info{{"decision", torch::tensor({step == 0}, torch::kBool)}};
        const auto batch = MakeBatch({float(step)}, {float(step + 1)}, {1.0f}, {false}, {false}, {step == 0}, false, info);
        ordinary.rb->Push(batch, std::array{ordinary.config.gamma});
        windowed.rb->Push(batch, std::array{windowed.config.gamma});
    }
    CHECK(ordinary.rb->Size() - windowed.rb->Size() == 3);
    anet::RandomGenerator random(98);
    std::array<int, 4> count{};
    rl::ExperienceSamples sample;
    for (int draw = 0; draw < 4000; ++draw) {
        REQUIRE(windowed.rb->SampleUniqueUniform(sample, 1, random, std::array{windowed.config.gamma}));
        REQUIRE(sample.window.max_lengths.item<int>() == 4);
        const int length = sample.window.lengths.item<int>();
        REQUIRE(length >= 1);
        REQUIRE(length <= 4);
        ++count[length - 1];
    }
    for (const int observed : count) { CHECK(observed > 800); CHECK(observed < 1200); }
    REQUIRE(ordinary.rb->SampleUniqueUniform(sample, 1, random, std::array{ordinary.config.gamma}));
    CHECK_FALSE(sample.window.lengths.defined());
    config.capacity = 4;
    CHECK_THROWS(MakeBuffer(config, 1));
}

TEST_CASE("Replay rejects action changes inside a decision window", "[replay_buffer][rfd0098]")
{
    auto config = MakeConfig(16, 1, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 3);
    const bool continuous = GENERATE(false, true);
    auto env = MakeEnvSpec();
    env.action_spec.is_discrete = !continuous;
    if (continuous) env.action_spec.dims.resize(1);
    const auto buffer = rl::CreateReplayBuffer(config, env, 1, torch::kCPU, false, 98);
    for (int step = 0; step < 10; ++step) {
        auto batch = MakeBatch({float(step)}, {float(step + 1)}, {1.0f}, {false}, {false}, {step == 0}, false,
            anet::TensorDict{{"decision", torch::tensor({step == 0}, torch::kBool)}});
        const auto action = continuous ? torch::full({1, 1}, float(step % 2)) : torch::tensor({step % 2}, torch::kInt64);
        batch.action = std::make_shared<rl::BatchActionInfo>(
            action, batch.action->GetInfo(), batch.action->GetAuxData(), batch.action->GetReplayInitialPriorityHint());
        buffer->Push(batch, std::array{config.gamma});
    }
    rl::ExperienceSamples sample;
    anet::RandomGenerator random(98);
    CHECK_THROWS_WITH(buffer->SampleUniqueUniform(sample, 1, random, std::array{config.gamma}), Catch::Matchers::ContainsSubstring("Invalid window action"));
}

TEST_CASE("Auxiliary windows preserve remaining runs terminals stacks and ring wrap", "[replay_buffer][rfd0104][rfd0104-windows]")
{
    const bool action_change = GENERATE(false, true);
    const bool prefetch = GENERATE(false, true);
    auto config = MakeConfig(16, 2, 0.5f, 3, rl::ReplaySamplerType::UNIFORM);
    config.window_rule = action_change ? rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::ACTION_CHANGE, 4) : rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::EPISODE_END, 4);
    auto buffer = MakeBuffer(config, 1);
    if (prefetch) buffer.rb = std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb, torch::kCPU);
    bool episode_start = true;
    // 判断は毎step、行動は6stepの連続区間。終了と打ち切りを挟んでringを周回する。
    for (int t = 0; t < 60; ++t) {
        const bool done = t % 11 == 8, truncated = t % 11 == 10;
        auto batch = MakeBatch({float(t)}, {truncated ? -float(t + 1) : float(t + 1)},
            {float(t + 1)}, {done}, {truncated}, {episode_start}, false,
            anet::TensorDict{{"decision", torch::ones({1}, torch::kBool)}});
        batch.action = std::make_shared<rl::BatchActionInfo>(
            torch::tensor({(t / 6) % 2}, torch::kLong), batch.action->GetInfo(), batch.action->GetAuxData(),
            batch.action->GetReplayInitialPriorityHint());
        buffer.rb->Push(batch, std::array{config.gamma});
        episode_start = done || truncated;
    }
    rl::ExperienceSamples samples;
    anet::RandomGenerator random(104);
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, std::array{config.gamma}));
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const int start = static_cast<int>(samples.obs.At(kVectorKey)[row][-1].item<float>());
        const int length = samples.window.lengths[row].item<int>();
        int maximum = 0;
        for (int offset = 0; offset < 4; ++offset) {
            const int time = start + offset;
            if (action_change && (time / 6) % 2 != (start / 6) % 2) break;
            ++maximum;
            if (time % 11 == 8 || time % 11 == 10) break;
        }
        CHECK(samples.window.max_lengths[row].item<int>() == maximum);
        CHECK(length >= 1);
        CHECK(length <= maximum);
        float expected_return = 0;
        for (int offset = 0; offset < length; ++offset) expected_return += std::pow(0.5f, offset) * (start + offset + 1);
        CHECK(samples.window.returns[row].item<float>() == Catch::Approx(expected_return));
        const int last = start + length - 1;
        CHECK(samples.window.terminals[row].item<bool>() == (last % 11 == 8));
        CHECK(samples.window.truncated[row].item<bool>() == (last % 11 == 10));
        if (last % 11 != 8) {
            const float expected_next = last % 11 == 10 ? -float(last + 1) : float(last + 1);
            CHECK(samples.window.next_obs.At(kVectorKey)[row][-1].item<float>() == Catch::Approx(expected_next));
        }
    }
    // 通常のSampleも2回通し、prefetchの受け渡しが窓を運ぶことを確認する。
    for (int sample = 0; sample < 2; ++sample) {
        rl::ExperienceSamples actual;
        buffer.rb->Sample(actual, 4, 0.0f, std::array{config.gamma});
        CHECK(actual.window.lengths.numel() == 4);
        CHECK(actual.window.lengths.ge(1).all().item<bool>());
        CHECK(actual.window.lengths.le(actual.window.max_lengths).all().item<bool>());
    }
}

TEST_CASE("Auxiliary window rules reject dummy slots inside a window", "[replay_buffer][rfd0104][rfd0104-windows]")
{
    const bool action_change = GENERATE(false, true);
    auto config = MakeConfig(8, 1, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    const auto make = [&](int limit) {
        return action_change ? rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::ACTION_CHANGE, limit) : rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::EPISODE_END, limit);
    };
    CHECK_THROWS(make(0));
    CHECK_THROWS(make(-1));
    rl::ReplayExperienceStorage storage(1, 8, MakeEnvSpec(), config, torch::kCPU, false);
    const anet::TensorDict obs{{kVectorKey, torch::zeros({1})}};
    const auto slot = PushStorageRow(storage, obs, torch::tensor(0, torch::kLong), {}, true);
    storage.RecordStep(0, slot, 1.0f, false, false, true);
    // 終了の旗を付けないままdummyを置き、規則の不正データ経路を公開操作で作る。
    storage.PushTerminalRows(std::array<int64_t, 1>{0}, obs.Unsqueeze(0));
    CHECK_THROWS_WITH(make(2)->GetMaxLength(storage, 0, slot), Catch::Matchers::ContainsSubstring("dummy slot"));
}


// ======================================================
// SumTree
// ======================================================

TEST_CASE("SumTree supports explicit floating-point value types", "[replay_buffer][per][precision]")
{
    // float / double のどちらでも基本的な更新と重み付き探索が成立することを確認する。
    auto verify = []<typename Value>() {
        rl::SumTree<Value> tree(4);
        tree.Update(0, static_cast<Value>(1.0));
        tree.Update(1, static_cast<Value>(2.0));
        tree.Update(2, static_cast<Value>(3.0));
        tree.Update(3, static_cast<Value>(4.0));

        REQUIRE(tree.GetTotalPriority() == Catch::Approx(10.0).margin(1.0e-6));
        REQUIRE(tree.GetPriority(2) == Catch::Approx(3.0).margin(1.0e-6));
        REQUIRE(tree.Retrieve(static_cast<Value>(0.5)) == 0);
        REQUIRE(tree.Retrieve(static_cast<Value>(1.5)) == 1);
        REQUIRE(tree.Retrieve(static_cast<Value>(4.0)) == 2);
        REQUIRE(tree.Retrieve(static_cast<Value>(9.5)) == 3);
    };

    verify.operator()<float>();
    verify.operator()<double>();
}

TEST_CASE("SumTree double aggregation preserves small priority updates", "[replay_buffer][per][precision]")
{
    constexpr int64_t capacity = 65536;
    const float initial_priority = std::pow(0.3f, 0.2f);
    const float updated_priority = initial_priority + 0.001f;
    rl::SumTree<double> tree(capacity);

    // total が大きくなった後も、各 leaf の小さな差分を失わず集計できることを確認する。
    for (int64_t index = 0; index < capacity; ++index) {
        tree.Update(index, static_cast<double>(initial_priority));
    }
    for (int64_t index = 0; index < capacity; ++index) {
        tree.Update(index, static_cast<double>(updated_priority));
    }

    const double expected_total = static_cast<double>(capacity) * static_cast<double>(updated_priority);
    REQUIRE(tree.GetTotalPriority() == Catch::Approx(expected_total).margin(1.0e-6));
}


// ======================================================
// ExperienceSamples とデバイス転送
// ======================================================

TEST_CASE("ExperienceSamples ForEachTensor visits defined tensors", "[transfer]")
{
    auto samples = MakeTransferSamples();
    samples.info.Set("undefined", torch::Tensor());

    int visit_count = 0;
    samples.ForEachTensor([&](torch::Tensor& tensor) {
        ++visit_count;
        if (tensor.dtype() == torch::kFloat32) {
            tensor = tensor + 1.0f;
        }
    });

    CHECK(visit_count == 10);
    RequireFlatApprox(samples.obs.At(kVectorKey), { 2.0f, 3.0f });
    RequireFlatApprox(samples.target_returns, { 4.0f, 5.0f });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey), { 6.0f, 7.0f });
    RequireFlatApprox(samples.is_weights, { 1.5f, 1.25f });
    RequireFlatApprox(samples.per_priority_sources, { 1.0f, 4.0f });
    RequireFlatApprox(samples.info.At("info"), { 10.0f, 11.0f });
    CHECK_FALSE(samples.info.At("undefined").defined());
}

TEST_CASE("DeviceTransfer CPU constructor keeps transfer synchronous", "[transfer]")
{
    anet::transfer::DeviceTransfer<rl::ExperienceSamples> transfer(MakeTransferSamples(), torch::kCPU);

    CHECK_FALSE(transfer.ready_event.has_value());
    CHECK(transfer.device_samples.actions.device().is_cpu());
    CHECK(transfer.device_samples.replay_item_keys.device().is_cpu());
    CHECK(transfer.device_samples.per_priority_sources.device().is_cpu());
    CHECK_FALSE(transfer.retained_source.actions.defined());
    RequireFlatApprox(transfer.device_samples.target_returns, { 3.0f, 4.0f });
}

TEST_CASE("HostReadback CPU constructor keeps tensor immediately readable", "[transfer]")
{
    anet::transfer::HostReadback readback(FloatVector({ 1.5f, 2.5f }));

    CHECK_FALSE(readback.source_ready_event.has_value());
    CHECK_FALSE(readback.ready_event.has_value());
    CHECK(readback.pinned_result.device().is_cpu());
    RequireFlatApprox(readback.pinned_result, { 1.5f, 2.5f });
}

TEST_CASE("EventRecycler reuses completed unrecorded events", "[transfer]")
{
    anet::transfer::EventRecycler<torch::Tensor> event_recycler;

    auto event = event_recycler.Acquire();
    CHECK(event_recycler.PendingCount() == 0);
    CHECK(event_recycler.FreeCount() == 0);

    event_recycler.Retire(std::move(event), torch::ones({ 1 }, torch::TensorOptions().dtype(torch::kFloat32)));
    CHECK(event_recycler.PendingCount() == 1);
    CHECK(event_recycler.FreeCount() == 0);

    event_recycler.Poll();
    CHECK(event_recycler.PendingCount() == 0);
    CHECK(event_recycler.FreeCount() == 1);

    auto reused_event = event_recycler.Acquire();
    CHECK(event_recycler.PendingCount() == 0);
    CHECK(event_recycler.FreeCount() == 0);

    event_recycler.Retire(std::move(reused_event), torch::ones({ 1 }, torch::TensorOptions().dtype(torch::kFloat32)));
    event_recycler.Drain();
    CHECK(event_recycler.PendingCount() == 0);
    CHECK(event_recycler.FreeCount() == 1);
}

TEST_CASE("DeviceTransfer CUDA constructor copies and records stream when available", "[transfer][cuda]")
{
    if (!torch::cuda::is_available()) {
        SUCCEED("CUDA is not available.");
        return;
    }

    auto samples = MakeTransferSamples();
    auto strided = torch::arange(12, torch::TensorOptions().dtype(torch::kFloat32)).reshape({ 3, 4 }).transpose(0, 1);
    const auto strided_sizes = strided.sizes().vec();
    const auto strided_strides = strided.strides().vec();
    samples.info.Set("strided", strided);

    anet::transfer::EventRecycler<rl::ExperienceSamples> event_recycler;
    auto copy_stream = at::cuda::getStreamFromPool(false);
    anet::transfer::DeviceTransfer<rl::ExperienceSamples> transfer(
        std::move(samples),
        torch::Device(torch::kCUDA),
        copy_stream,
        event_recycler);

    REQUIRE(transfer.ready_event.has_value());
    auto consumer_stream = at::cuda::getCurrentCUDAStream();
    transfer.ready_event->block(consumer_stream);
    anet::transfer::RecordStreamOn(transfer.device_samples, consumer_stream);

    CHECK(transfer.device_samples.actions.is_cuda());
    CHECK(transfer.device_samples.obs.At(kVectorKey).is_cuda());
    CHECK(transfer.device_samples.replay_item_keys.device().is_cpu());
    CHECK(transfer.device_samples.per_priority_sources.device().is_cpu());
    RequireFlatApprox(transfer.device_samples.per_priority_sources, { 1.0f, 4.0f });
    const auto expected_indices = std::vector<int64_t>{ 7, 8 };
    CHECK(TensorToInt64Vector(transfer.device_samples.replay_item_keys) == expected_indices);
    RequireFlatApprox(transfer.device_samples.target_returns, { 3.0f, 4.0f });

    const auto& retained_strided = transfer.retained_source.info.At("strided");
    CHECK(retained_strided.is_pinned());
    CHECK(retained_strided.sizes().vec() == strided_sizes);
    CHECK(retained_strided.strides().vec() == strided_strides);
    CHECK_FALSE(retained_strided.is_contiguous());

    const auto& device_strided = transfer.device_samples.info.At("strided");
    CHECK(device_strided.is_cuda());
    CHECK(device_strided.sizes().vec() == strided_sizes);
    CHECK(device_strided.strides().vec() == strided_strides);
    RequireFlatApprox(device_strided, { 0.0f, 4.0f, 8.0f, 1.0f, 5.0f, 9.0f, 2.0f, 6.0f, 10.0f, 3.0f, 7.0f, 11.0f });

    event_recycler.Retire(std::move(*transfer.ready_event), std::move(transfer.retained_source));
    event_recycler.Drain();
    CHECK(event_recycler.PendingCount() == 0);
    CHECK(event_recycler.FreeCount() == 1);
}

TEST_CASE("ExperienceSamples To CUDA keeps sampled indices on CPU", "[transfer][cuda]")
{
    if (!torch::cuda::is_available()) {
        SUCCEED("CUDA is not available.");
        return;
    }

    auto samples = MakeTransferSamples();
    auto device_samples = samples.To(torch::Device(torch::kCUDA));

    CHECK(device_samples.actions.is_cuda());
    CHECK(device_samples.obs.At(kVectorKey).is_cuda());
    CHECK(device_samples.target_returns.is_cuda());
    CHECK(device_samples.next_state.terminals.is_cuda());
    CHECK(device_samples.n_steps.is_cuda());
    CHECK(device_samples.is_weights.is_cuda());
    CHECK(device_samples.info.At("info").is_cuda());
    CHECK(device_samples.replay_item_keys.device().is_cpu());
    const auto expected_indices = std::vector<int64_t>{ 7, 8 };
    CHECK(TensorToInt64Vector(device_samples.replay_item_keys) == expected_indices);
}

TEST_CASE("HostReadback CUDA constructor copies device tensor to pinned CPU", "[transfer][cuda]")
{
    if (!torch::cuda::is_available()) {
        SUCCEED("CUDA is not available.");
        return;
    }

    anet::transfer::EventRecycler<torch::Tensor> event_recycler;
    auto copy_stream = at::cuda::getStreamFromPool(false);
    auto producer_stream = at::cuda::getCurrentCUDAStream();
    auto source = torch::tensor({ 4.0f, 5.0f }, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));

    anet::transfer::HostReadback readback(source, copy_stream, producer_stream, event_recycler);
    REQUIRE(readback.source_ready_event.has_value());
    REQUIRE(readback.ready_event.has_value());

    readback.Wait();
    CHECK(readback.pinned_result.device().is_cpu());
    CHECK(readback.pinned_result.is_pinned());
    RequireFlatApprox(readback.pinned_result, { 4.0f, 5.0f });

    readback.RetireEvents(event_recycler);
    event_recycler.Drain();
    CHECK(event_recycler.PendingCount() == 0);
    CHECK(event_recycler.FreeCount() == 2);
}

torch::Tensor RequireSingleTensorVector(const std::optional<std::vector<torch::Tensor>>& opt_vec)
{
    REQUIRE(opt_vec.has_value());
    REQUIRE(opt_vec->size() == 1);
    REQUIRE((*opt_vec)[0].defined());
    return (*opt_vec)[0];
}

void RequireSampleIndex(const rl::ExperienceSamples& samples, int64_t expected_index)
{
    RequireShape(samples.replay_item_keys, { 1 });
    REQUIRE(samples.replay_item_keys.scalar_type() == torch::kInt64);
}

void RequireSampleMeta(
    const rl::ExperienceSamples& samples,
    int64_t expected_index,
    float expected_return,
    bool expected_terminal,
    int64_t expected_n_steps)
{
    RequireSampleIndex(samples, expected_index);
    RequireShape(samples.target_returns, { 1 });
    RequireShape(samples.next_state.terminals, { 1 });
    RequireShape(samples.n_steps, { 1 });
    RequireShape(samples.is_weights, { 1 });

    REQUIRE(samples.target_returns[0].item<float>() == Catch::Approx(expected_return).margin(1.0e-5));
    REQUIRE(samples.next_state.terminals[0].item<bool>() == expected_terminal);
    REQUIRE(samples.n_steps[0].item<int64_t>() == expected_n_steps);
    REQUIRE(samples.is_weights[0].item<float>() == Catch::Approx(1.0f).margin(1.0e-5));
}

rl::ExperienceSamples SampleOnlyIndex(const TestBuffer& buffer, int64_t target_index)
{
    const int64_t actual_capacity = buffer.capacity_per_env * buffer.num_envs;
    for (int attempt = 0; attempt < 4096; ++attempt) {
        rl::ExperienceSamples samples;
        buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
        const int64_t key = samples.replay_item_keys[0].item<int64_t>();
        if (key % actual_capacity == target_index) {
            RequireSampleIndex(samples, target_index);
            return samples;
        }
    }
    FAIL("Target replay slot was not sampled.");
    return {};
}

int64_t FindCurrentKey(const TestBuffer& buffer, int64_t target_index)
{
    return SampleOnlyIndex(buffer, target_index).replay_item_keys[0].item<int64_t>();
}

float DiscountedReturn(int64_t env_idx, int64_t start_time, int n_step, float gamma)
{
    float result = 0.0f;
    float scale = 1.0f;
    for (int i = 0; i < n_step; ++i) {
        result += scale * RewardValue(env_idx, start_time + i);
        scale *= gamma;
    }
    return result;
}

void RequireOneStepSample(const rl::ExperienceSamples& samples, const TestBuffer& buffer, int64_t env_idx, int64_t time_idx)
{
    const int64_t index = IndexOf(buffer, env_idx, time_idx);
    RequireSampleMeta(samples, index, RewardValue(env_idx, time_idx), false, 1);
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], { StateValue(env_idx, time_idx) });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { StateValue(env_idx, time_idx + 1) });
}

} // namespace


// ======================================================
// 容量とサンプリング可能位置
// ======================================================

TEST_CASE("ReplayBufferConfig has default values", "[replay_buffer][config]")
{
    TestReplayConfig config;

    REQUIRE(config.capacity == 100000);
    REQUIRE(config.sampler_type == rl::ReplaySamplerType::UNIFORM);
    REQUIRE(config.n_step == 1);
    REQUIRE(config.gamma == Catch::Approx(0.99f));
    REQUIRE(config.series_ranges.empty());
    REQUIRE(config.muzero.unroll_steps == 0);
}

TEST_CASE("ReplayBuffer capacity includes frame stack history margin", "[replay_buffer][config][capacity][frame_stack]")
{
    constexpr int n_step = 2;
    constexpr int stack_count = 3;
    constexpr int64_t required_capacity_per_env = n_step + 1 + (stack_count - 1);

    // sample可能transitionを必ず1件持てる境界の直前は、構築時に拒否する。
    CHECK_THROWS(MakeBuffer(
        MakeConfig(required_capacity_per_env - 1, n_step, 0.99f, stack_count), 1));

    // history marginを含む必要量を満たす境界値は、そのまま受け入れる。
    CHECK_NOTHROW(MakeBuffer(
        MakeConfig(required_capacity_per_env, n_step, 0.99f, stack_count), 1));
}

TEST_CASE("ReplayBuffer sampled indices are valid sampleable storage indices", "[replay_buffer][indices]")
{
    constexpr int64_t num_envs = 2;
    constexpr int n_step = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(
        MakeConfig(40, n_step, gamma, 2, rl::ReplaySamplerType::UNIFORM),
        num_envs);

    for (int64_t t = 0; t <= 5; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 6);

    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, buffer.rb->Size(), 0.4f, std::array{buffer.config.gamma});

    RequireShape(samples.replay_item_keys, { buffer.rb->Size() });
    REQUIRE(samples.replay_item_keys.scalar_type() == torch::kInt64);

    auto idx_acc = samples.replay_item_keys.accessor<int64_t, 1>();
    for (int64_t b = 0; b < samples.replay_item_keys.size(0); ++b) {
        const int64_t key = idx_acc[b];
        const int64_t idx = key % (buffer.capacity_per_env * num_envs);
        const int64_t env_idx = idx / buffer.capacity_per_env;
        const int64_t time_idx = idx % buffer.capacity_per_env;

        CAPTURE(key, idx, env_idx, time_idx);
        REQUIRE(idx >= 0);
        REQUIRE(idx < buffer.capacity_per_env * num_envs);
        REQUIRE(env_idx >= 0);
        REQUIRE(env_idx < num_envs);
        REQUIRE(time_idx >= 0);
        REQUIRE(time_idx <= 2);

        REQUIRE(samples.n_steps[b].item<int64_t>() == n_step);
        REQUIRE(samples.target_returns[b].item<float>() == Catch::Approx(DiscountedReturn(env_idx, time_idx, n_step, gamma)).margin(1.0e-5));
        REQUIRE(samples.next_state.terminals[b].item<bool>() == false);
        RequireFlatApprox(samples.obs.At(kVectorKey)[b], {
            StateValue(env_idx, time_idx - 1 < 0 ? time_idx : time_idx - 1),
            StateValue(env_idx, time_idx)
        });
    }
}


// ======================================================
// サンプリング履歴の診断
// ======================================================

TEST_CASE("ReplayBuffer reads a caller-random unique uniform probe batch without replacement", "[replay_buffer][probe][unique_uniform]")
{
    auto buffer = MakeBuffer(
        MakeConfig(20, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED),
        1,
        false,
        777);
    for (int64_t t = 0; t <= 6; ++t) {
        PushTime(buffer, t, {}, {}, BoolValues(1, t == 0));
    }
    REQUIRE(buffer.rb->Size() == 6);

    rl::ExperienceSamples samples;
    anet::RandomGenerator probe_random(777);
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, 5, probe_random, std::array{buffer.config.gamma}));

    const auto keys = TensorToInt64Vector(samples.replay_item_keys);
    CHECK(std::set<int64_t>(keys.begin(), keys.end()).size() == 5);
    CHECK(torch::equal(samples.is_weights, torch::ones_like(samples.is_weights)));
    CHECK(samples.replay_item_keys.device().is_cpu());
}

TEST_CASE("ReplayBuffer sampling history returns requested disjoint groups from one snapshot", "[replay_buffer][replay_fit]")
{
    auto buffer = MakeBuffer(MakeConfig(20, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED), 1, false, 73001);
    for (int64_t t = 0; t <= 6; ++t) PushTime(buffer, t, {}, {}, BoolValues(1, t == 0));
    rl::ExperienceSamples normal;
    buffer.rb->Sample(normal, 1, 0.4f, std::array{buffer.config.gamma});
    const auto selected_key = normal.replay_item_keys.item<int64_t>();
    anet::RandomGenerator random(73002);
    anet::RandomGenerator control(73002);

    // 全件抽出でも群は混ぜず、通常Sampleの履歴とcaller RNGをそのまま保つ。
    const auto result = buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{
        .counts = true, .unsampled_batch_size = 5, .sampled_batch_size = 1 }, &random, std::array{buffer.config.gamma});
    CHECK(result.unsampled_count == 5);
    CHECK(result.sampled_count == 1);
    REQUIRE(result.unsampled.has_value());
    REQUIRE(result.sampled.has_value());
    const auto unsampled_keys = TensorToInt64Vector(result.unsampled->replay_item_keys);
    CHECK(std::set<int64_t>(unsampled_keys.begin(), unsampled_keys.end()).size() == 5);
    CHECK(std::ranges::find(unsampled_keys, selected_key) == unsampled_keys.end());
    CHECK(result.sampled->replay_item_keys.item<int64_t>() == selected_key);
    CHECK(torch::equal(result.unsampled->is_weights, torch::ones({ 5 })));
    CHECK(random.RandUint64() == control.RandUint64());
    const auto sampled_age = 7 - selected_key % 20;
    CHECK(result.sampled_age_mean == Catch::Approx(static_cast<float>(sampled_age)));
    CHECK(result.unsampled_age_mean == Catch::Approx((27.0f - sampled_age) / 5.0f));
    const auto after = buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{ .counts = true }, nullptr, std::array{buffer.config.gamma});
    CHECK(after.unsampled_count == 5);
    CHECK(after.sampled_count == 1);
}

TEST_CASE("ReplayBuffer history probes preserve ring generations and sample reconstruction", "[replay_buffer][replay_fit][history]")
{
    const int n_step = GENERATE(1, 3);
    const int stack = GENERATE(1, 3);
    auto buffer = MakeBuffer(MakeConfig(24, n_step, 0.5f, stack, rl::ReplaySamplerType::PRIORITIZED), 2, false, 73021);
    anet::RandomGenerator random(73022);
    CHECK_THROWS(buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{ .unsampled_batch_size = 0 }, &random, std::array{buffer.config.gamma}));
    CHECK_THROWS(buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{ .sampled_batch_size = 1 }, nullptr, std::array{buffer.config.gamma}));
    const auto empty = buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{ .counts = true }, nullptr, std::array{buffer.config.gamma});
    CHECK(empty.unsampled_count == 0);
    CHECK(empty.sampled_count == 0);
    CHECK(std::isnan(empty.unsampled_age_mean));
    for (int64_t t = 0; t < 10; ++t) PushTime(buffer, t, {}, {}, BoolValues(2, t == 0));
    rl::ExperienceSamples ordinary;
    buffer.rb->Sample(ordinary, 2, 0.4f, std::array{buffer.config.gamma});
    // 全slotを上書きした後は旧世代の抽選履歴が残らない。
    for (int64_t t = 10; t < 30; ++t) PushTime(buffer, t);
    const auto before = buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{ .counts = true }, nullptr, std::array{buffer.config.gamma});
    CHECK(before.sampled_count == 0);
    CHECK(before.unsampled_count == buffer.rb->Size());
    const auto total = buffer.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL);
    const auto result = buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{
        .counts = true, .unsampled_batch_size = buffer.rb->Size(), .sampled_batch_size = 1 }, &random, std::array{buffer.config.gamma});
    REQUIRE(result.unsampled);
    CHECK_FALSE(result.sampled);
    rl::ExperienceSamples control;
    REQUIRE(buffer.rb->SampleUniqueUniform(control, buffer.rb->Size(), random, std::array{buffer.config.gamma}));
    CHECK(torch::equal(result.unsampled->replay_item_keys, control.replay_item_keys));
    CHECK(torch::equal(result.unsampled->target_returns, control.target_returns));
    CHECK(torch::equal(result.unsampled->n_steps, control.n_steps));
    CHECK(torch::equal(result.unsampled->obs.At(kVectorKey), control.obs.At(kVectorKey)));
    CHECK(torch::equal(result.unsampled->next_state.next_obs.At(kVectorKey), control.next_state.next_obs.At(kVectorKey)));
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL) == total);
    const auto insufficient = buffer.rb->ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{
        .counts = true, .unsampled_batch_size = buffer.rb->Size() + 1 }, &random, std::array{buffer.config.gamma});
    CHECK_FALSE(insufficient.unsampled);
    CHECK(insufficient.unsampled_count == before.unsampled_count);
}

TEST_CASE("ReplayBuffer probe does not mark samples or change PER statistics", "[replay_buffer][probe][unique_uniform][per]")
{
    auto buffer = MakeBuffer(
        MakeConfig(4, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED),
        1,
        false,
        4321);
    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);
    PushTime(buffer, 3);

    const auto per_total_before = buffer.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL);
    const auto initial_mass_before = buffer.rb->GetScalar(rl::ReplayBuffer::PER_INITIAL_MASS_RATIO);
    const auto eviction_ratio_before = buffer.rb->GetScalar(
        rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(per_total_before.has_value());
    REQUIRE(initial_mass_before.has_value());
    REQUIRE(eviction_ratio_before.has_value());

    rl::ExperienceSamples probe;
    anet::RandomGenerator probe_random(4321);
    REQUIRE(buffer.rb->SampleUniqueUniform(probe, buffer.rb->Size(), probe_random, std::array{buffer.config.gamma}));

    CHECK(*buffer.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL) == Catch::Approx(*per_total_before));
    CHECK(*buffer.rb->GetScalar(rl::ReplayBuffer::PER_INITIAL_MASS_RATIO)
        == Catch::Approx(*initial_mass_before));
    CHECK(std::isnan(*eviction_ratio_before));
    CHECK(std::isnan(*buffer.rb->GetScalar(
        rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO)));

    // probe が MarkSampledOnce に触れていなければ、最古のsampleable slotは未sampleのまま追い出される。
    PushTime(buffer, 4);
    const auto eviction_ratio_after = buffer.rb->GetScalar(
        rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(eviction_ratio_after.has_value());
    CHECK(*eviction_ratio_after == Catch::Approx(1.0f));
}

TEST_CASE("ReplayBuffer caller-owned probe RNG is deterministic and isolated", "[replay_buffer][probe][unique_uniform]")
{
    auto make_populated = [] {
        auto buffer = MakeBuffer(
            MakeConfig(20, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED),
            1,
            false,
            1234);
        for (int64_t t = 0; t <= 6; ++t) PushTime(buffer, t, {}, {}, BoolValues(1, t == 0));
        return buffer;
    };
    auto probed = make_populated();
    auto probe_sequence_control = make_populated();
    auto normal_sample_control = make_populated();
    anet::RandomGenerator probed_random(1234);
    anet::RandomGenerator control_random(1234);

    rl::ExperienceSamples unchanged;
    unchanged.replay_item_keys = torch::tensor({ 999 }, torch::TensorOptions().dtype(torch::kInt64));
    CHECK_FALSE(probed.rb->SampleUniqueUniform(unchanged, 7, probed_random, std::array{probed.config.gamma}));
    CHECK(unchanged.replay_item_keys.item<int64_t>() == 999);

    rl::ExperienceSamples all_items;
    REQUIRE(probed.rb->SampleUniqueUniform(all_items, 6, probed_random, std::array{probed.config.gamma}));
    rl::ExperienceSamples probe_after_all;
    rl::ExperienceSamples control_probe;
    REQUIRE(probed.rb->SampleUniqueUniform(probe_after_all, 5, probed_random, std::array{probed.config.gamma}));
    REQUIRE(probe_sequence_control.rb->SampleUniqueUniform(control_probe, 5, control_random, std::array{probe_sequence_control.config.gamma}));
    CHECK(torch::equal(probe_after_all.replay_item_keys, control_probe.replay_item_keys));

    // 一方の probe consumer が乱数を消費しても、別 caller 所有 RNG の系列は変わらない。
    anet::RandomGenerator plasticity_random(11);
    anet::RandomGenerator churn_random(22);
    anet::RandomGenerator churn_control_random(22);
    rl::ExperienceSamples plasticity_probe;
    rl::ExperienceSamples churn_probe;
    rl::ExperienceSamples churn_control_probe;
    REQUIRE(probed.rb->SampleUniqueUniform(plasticity_probe, 5, plasticity_random, std::array{probed.config.gamma}));
    REQUIRE(probed.rb->SampleUniqueUniform(churn_probe, 5, churn_random, std::array{probed.config.gamma}));
    REQUIRE(probe_sequence_control.rb->SampleUniqueUniform(
        churn_control_probe, 5, churn_control_random, std::array{probe_sequence_control.config.gamma}));
    CHECK(torch::equal(churn_probe.replay_item_keys, churn_control_probe.replay_item_keys));

    rl::ExperienceSamples normal_after_probe;
    rl::ExperienceSamples normal_control;
    probed.rb->Sample(normal_after_probe, 5, 0.4f, std::array{probed.config.gamma});
    normal_sample_control.rb->Sample(normal_control, 5, 0.4f, std::array{normal_sample_control.config.gamma});
    CHECK(torch::equal(normal_after_probe.replay_item_keys, normal_control.replay_item_keys));
}


// ======================================================
// 遷移の保存と可視化
// ======================================================

TEST_CASE("ReplayBuffer samples one-step transitions for each env", "[replay_buffer][basic][multi_env]")
{
    auto buffer = MakeBuffer(MakeConfig(20), 2);

    PushTime(buffer, 0, {}, {}, BoolValues(2, true));
    PushTime(buffer, 1);

    REQUIRE(buffer.rb->Size() == 2);

    RequireOneStepSample(SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0)), buffer, 0, 0);
    RequireOneStepSample(SampleOnlyIndex(buffer, IndexOf(buffer, 1, 0)), buffer, 1, 0);
}

TEST_CASE("ReplayExperienceStorage initializes unwritten slot metadata", "[replay_buffer][storage][frame_stack]")
{
    constexpr int64_t num_envs = 2;
    constexpr int64_t capacity_per_env = 5;

    auto config = MakeConfig(num_envs * capacity_per_env, 1, 0.99f, 3);
    rl::ReplayExperienceStorage storage(
        num_envs,
        capacity_per_env,
        MakeEnvSpec(),
        config,
        torch::kCPU,
        false);

    RequireShape(storage.GetTargetReturns(), { num_envs, capacity_per_env });
    RequireShape(storage.GetTerminals(), { num_envs, capacity_per_env });
    RequireShape(storage.GetActualNSteps(), { num_envs, capacity_per_env });

    REQUIRE(storage.GetTargetReturns().eq(0.0f).all().item<bool>());
    REQUIRE(storage.GetTerminals().all().item<bool>());
    REQUIRE(storage.GetActualNSteps().eq(0).all().item<bool>());
    for (int64_t env_idx = 0; env_idx < num_envs; ++env_idx) {
        for (int64_t physical_idx = 0; physical_idx < capacity_per_env; ++physical_idx) {
            CHECK_FALSE(storage.IsHistoryStart(env_idx, physical_idx));
        }
    }
}

TEST_CASE("Replay selects previous actions at ordinary and terminal bootstrap positions", "[rfd0142][replay_buffer]")
{
    constexpr char kPrevious[] = "prev_action";
    const int n_step = GENERATE(1, 3);
    const bool truncated = GENERATE(false, true);
    auto config = MakeConfig(24, n_step, 0.99f, 1, rl::ReplaySamplerType::UNIFORM);
    config.series_ranges = {{.key = rl::kActionSeriesKey, .name = kPrevious, .first = -2, .last = -1,
        .fill = {.constant = -1}}};
    const auto source = MakeEpisodeReplay(config, 1);
    CHECK(source->GetSampleObsSpecs().at(kPrevious).min_values == std::vector<double>{-1});
    const std::array gammas{config.gamma};
    constexpr int kEnd = 4;
    for (int t = 0; t <= kEnd; ++t) {
        const bool last = t == kEnd;
        auto experience = MakeBatch({float(t)}, {last ? 100.f : float(t + 1)}, {1.f},
            {last && !truncated}, {last && truncated}, {t == 0});
        experience.action->GetAction().fill_(t % 2);
        source->Push(experience, gammas);
    }
    const auto episode = source->ExportLastEpisode(0, 8);
    const auto copy = MakeEpisodeReplay(config, 1);
    copy->ReplaceLane(0, episode, {});
    for (int t = kEnd + 1; t <= kEnd + n_step + 1; ++t) {
        source->Push(MakeBatch({float(t)}, {float(t + 1)}, {1.f}, {false}, {false}, {t == kEnd + 1}), gammas);
    }

    const auto history = [](int time) {
        return torch::tensor({time < 2 ? -1 : (time - 2) % 2, time < 1 ? -1 : (time - 1) % 2}, torch::kLong);
    };
    for (const auto& replay : {source, copy}) {
        anet::RandomGenerator random(42);
        rl::ExperienceSamples sample;
        REQUIRE(replay->SampleUniqueUniform(sample, replay->Size(), random, gammas));
        std::set<int> seen;
        for (int64_t row = 0; row < sample.actions.size(0); ++row) {
            const auto t = sample.obs.At(kVectorKey)[row].item<int>();
            if (t > kEnd) continue;
            CAPTURE(n_step, truncated, t, replay == copy);
            CHECK(seen.insert(t).second);
            CHECK(torch::equal(sample.obs.At(kPrevious)[row], history(t)));
            const int base = std::min(t + n_step, kEnd + 1);
            const bool start_of_next_episode = base == kEnd + 1 && replay == source && !truncated;
            CHECK(torch::equal(sample.next_state.next_obs.At(kPrevious)[row], history(start_of_next_episode ? 0 : base)));
        }
        CHECK(seen == std::set<int>{0, 1, 2, 3, 4});
    }
}

TEST_CASE("Replay samples previous actions only within retained episode rows", "[rfd0142][replay_buffer]")
{
    constexpr char kPrevious[] = "prev_action";
    auto config = MakeConfig(8, 1, 0.99f, 1, rl::ReplaySamplerType::UNIFORM);
    config.series_ranges = {{.key = rl::kActionSeriesKey, .name = kPrevious, .first = -2, .last = -1,
        .fill = {.constant = -1}}};
    const auto replay = MakeEpisodeReplay(config, 1);
    const std::array gammas{config.gamma};
    const bool wrapped = GENERATE(false, true);
    const int end = wrapped ? 11 : 5;
    for (int t = 0; t <= end; ++t) {
        auto experience = MakeBatch({float(t)}, {float(t + 1)}, {1.f},
            {!wrapped && t == end}, {false}, {t == 0});
        experience.action->GetAction().fill_(t % 2);
        replay->Push(experience, gammas);
    }
    std::set<int> expected;
    auto sampled_replay = replay;
    if (wrapped) {
        expected = {6, 7, 8, 9, 10};
    } else {
        auto cropped = replay->ExportLastEpisode(0, 3);
        REQUIRE_FALSE(cropped.starts_at_episode_start);
        sampled_replay = MakeEpisodeReplay(config, 1);
        sampled_replay->ReplaceLane(0, cropped, {});
        expected = {5};
    }
    REQUIRE(sampled_replay->Size() == static_cast<int64_t>(expected.size()));
    anet::RandomGenerator random(42);
    rl::ExperienceSamples sample;
    REQUIRE(sampled_replay->SampleUniqueUniform(sample, sampled_replay->Size(), random, gammas));
    for (int64_t row = 0; row < sample.actions.size(0); ++row) {
        const int t = sample.obs.At(kVectorKey)[row].item<int>();
        CAPTURE(wrapped, t);
        CHECK(expected.erase(t) == 1);
        CHECK(torch::equal(sample.obs.At(kPrevious)[row], torch::tensor({(t - 2) % 2, (t - 1) % 2}, torch::kLong)));
    }
    CHECK(expected.empty());
}

TEST_CASE("Replay exports late and omitted info columns with zero fill", "[rfd0142][replay_buffer][storage]")
{
    constexpr char kEarly[] = "early_info";
    constexpr char kLate[] = "late_info";
    const auto config = MakeConfig(8, 1, 0.99f, 1, rl::ReplaySamplerType::UNIFORM);
    rl::ReplayExperienceStorage storage(1, 8, MakeEnvSpec(), config, torch::kCPU, false);
    const auto first = PushStorageRow(storage, {{kVectorKey, torch::tensor({1.f})}}, torch::tensor(0, torch::kLong),
        {{kEarly, torch::tensor(3, torch::kLong)}}, true);
    storage.RecordStep(0, first, 0.f, false, false, false);
    const auto last = PushStorageRow(storage, {{kVectorKey, torch::tensor({2.f})}}, torch::tensor(1, torch::kLong),
        {{kLate, torch::tensor(4, torch::kLong)}}, false);
    storage.RecordStep(0, last, 0.f, true, false, false);

    const auto episode = storage.ExportEpisode(0, 8);
    CHECK(torch::equal(episode.info.At(kEarly), torch::tensor({3, 0}, torch::kLong)));
    CHECK(torch::equal(episode.info.At(kLate), torch::tensor({0, 4}, torch::kLong)));
    CHECK(torch::equal(episode.actions, torch::tensor({0, 1}, torch::kLong)));
    REQUIRE(episode.obs.size() == 1);
    CHECK(torch::equal(episode.obs.At(kVectorKey), torch::tensor({{1.f}, {2.f}})));
    CHECK(episode.starts_at_episode_start);

    constexpr char kRejected[] = "rejected_info";
    CHECK_THROWS(PushStorageRow(storage, {{kVectorKey, torch::tensor({3.f})}}, torch::tensor(1, torch::kLong),
        {{kEarly, torch::tensor(true)}, {kRejected, torch::tensor(5, torch::kLong)}}, true));
    const auto after_rejection = storage.ExportEpisode(0, 8);
    CHECK_FALSE(after_rejection.info.Contains(kRejected));
    CHECK(torch::equal(after_rejection.info.At(kEarly), episode.info.At(kEarly)));

    constexpr char kAction[] = "action";
    CHECK_THROWS(PushStorageRow(storage, {{kVectorKey, torch::tensor({3.f})}}, torch::tensor(1, torch::kLong),
        {{kVectorKey, torch::tensor(5, torch::kLong)}}, true));
    CHECK_THROWS(PushStorageRow(storage, {{kVectorKey, torch::tensor({3.f})}}, torch::tensor(1, torch::kLong),
        {{kAction, torch::tensor(5, torch::kLong)}}, true));
    auto bad_spec = MakeEnvSpec();
    bad_spec.state_spec.obs_spec.emplace(kAction, anet::TensorSpec{});
    CHECK_THROWS(rl::ReplayExperienceStorage(1, 8, bad_spec, config, torch::kCPU, false));

    auto replacement = episode;
    replacement.info.Set(kRejected, torch::tensor({8, 9}, torch::kLong));
    CHECK_THROWS(storage.ReplaceEpisode(0, replacement, {{kAction, torch::tensor({8, 9}, torch::kLong)}}));
    CHECK_FALSE(storage.ExportEpisode(0, 8).info.Contains(kRejected));

    constexpr char kReplacement[] = "replacement_info";
    auto buffer = MakeBuffer(config, 1);
    const auto memory = std::dynamic_pointer_cast<rl::EpisodeReplayBuffer>(buffer.rb);
    REQUIRE(memory);
    auto sample_episode = episode;
    sample_episode.n_steps = torch::ones_like(episode.n_steps);
    memory->ReplaceLane(0, sample_episode, {{kReplacement, torch::tensor({8, 9}, torch::kLong)}});
    const auto sample = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 1));
    CHECK(sample.info.At(kReplacement).item<int64_t>() == 9);
    CHECK(sample.info.At(kEarly).item<int64_t>() == 0);
    storage.PushTerminalRows(std::array<int64_t, 1>{0}, {{kVectorKey, torch::tensor({{3.f}})}});
    const std::array terminal{anet::LaneTimeIndex{.lane = 0, .time = 2}};
    const auto terminal_info = storage.GatherInfo(terminal);
    CHECK(terminal_info.At(kEarly).item<int64_t>() == 0);
    CHECK(terminal_info.At(kLate).item<int64_t>() == 0);
}

TEST_CASE("Replay ignores old start marks beyond the rows of a replacement lane", "[rfd0142][replay_buffer][storage]")
{
    const auto config = MakeConfig(8);
    rl::ReplayExperienceStorage storage(1, 8, MakeEnvSpec(), config, torch::kCPU, false);
    const auto dumped_rows = [&storage] {
        anet::test::LogCaptureGuard logs;
        storage.DumpToLog();
        logs.Flush();
        std::vector<std::string> rows;
        for (const auto& record : logs.Records()) {
            if (record.message.find("[idx=") != std::string::npos) rows.push_back(record.message);
        }
        return rows;
    };
    CHECK(dumped_rows().empty());
    for (int64_t time = 0; time < 8; ++time) {
        const auto slot = PushStorageRow(storage, {{kVectorKey, torch::tensor({static_cast<float>(time)})}},
            torch::tensor(0, torch::kLong), {}, time == 0 || time == 5);
        storage.RecordStep(0, slot, 0.f, time == 4 || time == 7, false, false);
    }
    REQUIRE(storage.IsHistoryStart(0, 5));
    const auto episode = storage.ExportEpisode(0, 8);
    REQUIRE(episode.actions.size(0) == 3);
    REQUIRE(episode.starts_at_episode_start);
    CHECK_FALSE(storage.ExportEpisode(0, 2).starts_at_episode_start);

    storage.ReplaceEpisode(0, episode, {});
    CHECK(storage.IsHistoryStart(0, 0));
    for (int64_t slot = 1; slot < 8; ++slot) CHECK_FALSE(storage.IsHistoryStart(0, slot));
    const auto rows = dumped_rows();
    REQUIRE(rows.size() == 4);
    for (size_t slot = 0; slot < rows.size(); ++slot)
        CHECK_THAT(rows[slot], Catch::Matchers::ContainsSubstring("[idx=" + std::to_string(slot) + "]"));

    for (int64_t offset = 0; offset < 8; ++offset) {
        const auto slot = PushStorageRow(storage, {{kVectorKey, torch::tensor({3.f})}}, torch::tensor(0, torch::kLong), {}, false);
        storage.RecordStep(0, slot, 0.f, offset == 7, false, false);
    }
    CHECK_FALSE(storage.ExportEpisode(0, 8).starts_at_episode_start);
}

TEST_CASE("ReplayBuffer visualization accessors expose V1-compatible storage keys", "[replay_buffer][visualization]")
{
    constexpr int64_t num_envs = 2;
    constexpr int n_step = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(40, n_step, gamma), num_envs);

    for (int64_t t = 0; t <= 3; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == num_envs);

    auto state = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::STATE_OBS));
    RequireShape(state, { num_envs, 1 });
    RequireFlatApprox(state, { StateValue(0, 0), StateValue(1, 0) });

    auto next_state = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::NEXT_STATE_OBS));
    RequireShape(next_state, { num_envs, 1 });
    RequireFlatApprox(next_state, { StateValue(0, 3), StateValue(1, 3) });

    auto action = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::ACTION));
    RequireShape(action, { num_envs, 1 });
    RequireFlatApprox(action, { 0.0f, 0.0f });

    auto reward = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::TARGET_RETURN));
    RequireShape(reward, { num_envs, 1 });
    RequireFlatApprox(reward, {
        DiscountedReturn(0, 0, n_step, gamma),
        DiscountedReturn(1, 0, n_step, gamma)
    });

    auto terminal = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::NEXT_STATE_TERMINAL));
    RequireShape(terminal, { num_envs, 1 });
    RequireFlatApprox(terminal, { 0.0f, 0.0f });

    auto n_steps = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::N_STEP));
    RequireShape(n_steps, { num_envs, 1 });
    RequireFlatApprox(n_steps, { static_cast<float>(n_step), static_cast<float>(n_step) });

    auto reward_tensor = buffer.rb->GetTensor(rl::ReplayBuffer::TARGET_RETURN);
    REQUIRE(reward_tensor.has_value());
    RequireShape(*reward_tensor, { num_envs, 1 });
    RequireFlatApprox(*reward_tensor, {
        DiscountedReturn(0, 0, n_step, gamma),
        DiscountedReturn(1, 0, n_step, gamma)
    });
}

TEST_CASE("ReplayBuffer visualization accessors expose single frames when samples use frame stack", "[replay_buffer][visualization][frame_stack]")
{
    constexpr int64_t num_envs = 1;
    constexpr int stack_count = 4;

    auto buffer = MakeBuffer(MakeConfig(20, 1, 0.99f, stack_count), num_envs);

    for (int64_t t = 0; t <= 4; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 4);

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 3));
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], {
        StateValue(0, 0),
        StateValue(0, 1),
        StateValue(0, 2),
        StateValue(0, 3)
    });

    auto state = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::STATE_OBS));
    RequireShape(state, { 4, 1 });
    RequireFlatApprox(state, {
        StateValue(0, 0),
        StateValue(0, 1),
        StateValue(0, 2),
        StateValue(0, 3)
    });

    auto next_state = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::NEXT_STATE_OBS));
    RequireShape(next_state, { 4, 1 });
    RequireFlatApprox(next_state, {
        StateValue(0, 1),
        StateValue(0, 2),
        StateValue(0, 3),
        StateValue(0, 4)
    });
}

TEST_CASE("ReplayBuffer visualization accessors expose observation subkeys", "[replay_buffer][visualization][rfd0210]")
{
    constexpr int64_t num_envs = 1;
    auto buffer = MakeBuffer(MakeConfig(20), num_envs, true);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true), {}, true);
    PushTime(buffer, 1, {}, {}, {}, {}, true);

    REQUIRE(buffer.rb->Size() == 1);

    CHECK_THROWS_WITH(buffer.rb->GetTensorVector("replaybuffer.storage.state."),
        Catch::Matchers::ContainsSubstring("ReplayBuffer observation key requires a subkey after 'replaybuffer.storage.state.'."));

    const std::string next_vector_key = std::string(rl::ReplayBuffer::NEXT_STATE_OBS) + ".vector";
    auto next_vector = RequireSingleTensorVector(buffer.rb->GetTensorVector(next_vector_key));
    RequireShape(next_vector, { 1, 1 });
    RequireFlatApprox(next_vector, { StateValue(0, 1) });

    const std::string next_mask_key = std::string(rl::ReplayBuffer::NEXT_STATE_OBS) + ".action_mask";
    auto next_mask = RequireSingleTensorVector(buffer.rb->GetTensorVector(next_mask_key));
    RequireShape(next_mask, { 1, 2 });
    RequireFlatApprox(next_mask, { StateValue(0, 1), StateValue(0, 1) + 0.25f });

    const std::string missing_key = std::string(rl::ReplayBuffer::NEXT_STATE_OBS) + ".missing";
    REQUIRE_THROWS(buffer.rb->GetTensorVector(missing_key));
}

TEST_CASE("ReplayBuffer visualization accessors expose PER priorities", "[replay_buffer][visualization][per]")
{
    constexpr int64_t num_envs = 2;
    auto buffer = MakeBuffer(MakeConfig(40), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1);

    REQUIRE(buffer.rb->Size() == num_envs);

    auto initial_ratio_before = buffer.rb->GetScalar(rl::ReplayBuffer::PER_INITIAL_MASS_RATIO);
    REQUIRE(initial_ratio_before.has_value());
    CHECK(*initial_ratio_before == Catch::Approx(1.0f).margin(1.0e-5));

    const int64_t env0_index = IndexOf(buffer, 0, 0);
    const int64_t env1_index = IndexOf(buffer, 1, 0);
    buffer.rb->UpdatePriorities(
        { FindCurrentKey(buffer, env0_index), FindCurrentKey(buffer, env1_index) },
        { 4.0f, 9.0f });

    const float env0_priority = std::sqrt(4.0f);
    const float env1_priority = std::sqrt(9.0f);

    auto total = buffer.rb->GetScalar(rl::ReplayBuffer::PER_TOTAL);
    REQUIRE(total.has_value());
    REQUIRE(*total == Catch::Approx(env0_priority + env1_priority).margin(1.0e-5));

    auto initial_ratio = buffer.rb->GetScalar(rl::ReplayBuffer::PER_INITIAL_MASS_RATIO);
    REQUIRE(initial_ratio.has_value());
    CHECK(*initial_ratio == Catch::Approx(0.0f).margin(1.0e-5));

    auto values = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::PER_VALUES));
    RequireShape(values, { num_envs, 1 });
    RequireFlatApprox(values, { env0_priority, env1_priority });

    // PER_DIST は正規化サンプリング確率 p/total を返す。
    const float per_total = env0_priority + env1_priority;
    auto distribution = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::PER_DIST));
    RequireShape(distribution, { num_envs, 1 });
    RequireFlatApprox(distribution, { env0_priority / per_total, env1_priority / per_total });

    auto env0_value = buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, env0_index);
    REQUIRE(env0_value.has_value());
    RequireFlatApprox(*env0_value, { env0_priority });
}


// ======================================================
// PER の初期優先度
// ======================================================

TEST_CASE("Replay checks all PER settings before choosing the sampler", "[replay_buffer][per][rfd0232]")
{
    using Sampler = rl::ReplaySamplerType;
    using Mode = rl::ReplayImportanceWeightNormMode;
    using Initial = rl::ReplayInitialPriorityMode;
    using Catch::Matchers::ContainsSubstring;
    auto config = MakeConfig(8);
    CHECK(config.per.alpha == 0.5f);
    CHECK(config.per.is_weight_norm_mode == Mode::MAX);
    config.sampler_type = static_cast<Sampler>(99);
    CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("sampler_type") && ContainsSubstring("=99; expected UNIFORM or PRIORITIZED"));
    for (const auto sampler : {Sampler::UNIFORM, Sampler::PRIORITIZED}) {
        config.sampler_type = sampler;
        config.per = {};
        for (const auto mode : {Mode::MAX, Mode::MEAN, Mode::NONE}) {
            config.per.is_weight_norm_mode = mode;
            REQUIRE_NOTHROW(MakeBuffer(config, 1));
        }
        config.per.is_weight_norm_mode = static_cast<Mode>(99);
        CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("per.is_weight_norm_mode") && ContainsSubstring("=99; expected MAX, MEAN or NONE"));
        config.per.is_weight_norm_mode = Mode::MAX;
        config.per.initial_priority.mode = static_cast<Initial>(99);
        CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("per.initial_priority.mode") && ContainsSubstring("=99; expected FIXED, MAX or ACTOR_APPROX"));
        config.per.initial_priority.mode = Initial::ACTOR_APPROX;
        CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("per.initial_priority.mode")
            && ContainsSubstring(sampler == Sampler::UNIFORM ? "=actor_approx; expected fixed" : "=actor_approx requires InitialPriorityEstimator"));
        config.per.initial_priority.mode = Initial::MAX;
        if (sampler == Sampler::UNIFORM) CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("=max; expected fixed"));
        else CHECK_NOTHROW(MakeBuffer(config, 1));
        config.per.initial_priority.mode = Initial::FIXED;
        for (const auto value : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            config.per.alpha = value;
            std::ostringstream actual;
            actual << "=" << value;
            constexpr char kExpectedRange[] = "expected finite value >= 0";
            CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("per.alpha") && ContainsSubstring(actual.str()) && ContainsSubstring(kExpectedRange));
            config.per.alpha = 0;
            config.per.initial_priority.fixed.value = value;
            CHECK_THROWS_WITH(MakeBuffer(config, 1), ContainsSubstring("per.initial_priority.fixed.value") && ContainsSubstring(actual.str()) && ContainsSubstring(kExpectedRange));
            config.per.initial_priority.fixed.value = 0;
        }
    }
}

TEST_CASE("Uniform replay ignores importance weight normalization", "[replay_buffer][per][rfd0232]")
{
    using Mode = rl::ReplayImportanceWeightNormMode;
    const bool prefetch = GENERATE(false, true);
    std::array<torch::Tensor, 3> reference;
    for (const auto mode : {Mode::MAX, Mode::MEAN, Mode::NONE}) {
        auto config = MakeConfig(16);
        config.sampler_type = rl::ReplaySamplerType::UNIFORM;
        config.per.is_weight_norm_mode = mode;
        auto buffer = MakeBuffer(config, 1);
        for (int i = 0; i < 9; ++i) PushTime(buffer, i, {}, {}, BoolValues(1, i == 0));
        if (prefetch) buffer.rb = std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb, torch::kCPU);
        for (auto& keys : reference) {
            rl::ExperienceSamples samples;
            buffer.rb->Sample(samples, 8, 1, std::array{config.gamma});
            if (!keys.defined()) keys = samples.replay_item_keys.clone();
            CHECK(samples.replay_item_keys.equal(keys));
            CHECK(samples.is_weights.equal(torch::ones({8})));
        }
    }
}

TEST_CASE("PER normalizes importance weights over the sampled rows", "[replay_buffer][per][rfd0232]")
{
    using Mode = rl::ReplayImportanceWeightNormMode;
    const float beta = GENERATE(0.0f, 0.4f, 1.0f);
    const float alpha = GENERATE(0.0f, 1.0f);
    const bool prefetch = GENERATE(false, true);
    const int batch = GENERATE(1, 8);
    CAPTURE(alpha, beta, batch, prefetch);
    std::array<rl::ExperienceSamples, 3> baseline;
    for (int variant = 0; variant < 4; ++variant) {
        auto config = MakeConfig(16);
        config.per.alpha = alpha;
        if (variant > 0) config.per.is_weight_norm_mode = std::array{Mode::MAX, Mode::MEAN, Mode::NONE}[variant - 1];
        auto buffer = MakeBuffer(config, 1);
        for (int i = 0; i < 9; ++i) PushTime(buffer, i, {}, {}, BoolValues(1, i == 0));
        const auto first = FindCurrentKey(buffer, IndexOf(buffer, 0, 0));
        REQUIRE(buffer.rb->UpdatePriorities({first}, {7.0f}).applied_count == 1);
        const double count = static_cast<double>(buffer.rb->Size());
        const double high = std::pow(7.0, alpha);
        const auto dist = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::PER_DIST));
        CHECK(dist.flatten()[0].item<float>() == Catch::Approx(high / (count + high - 1)));
        if (prefetch) buffer.rb = std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb, torch::kCPU);
        for (auto& reference : baseline) {
            rl::ExperienceSamples samples;
            buffer.rb->Sample(samples, batch, beta, std::array{config.gamma});
            if (variant == 0) reference = samples;
            CHECK(samples.replay_item_keys.equal(reference.replay_item_keys));
            CHECK(samples.per_priority_sources.equal(reference.per_priority_sources));
            if (variant == 1) CHECK(samples.is_weights.equal(reference.is_weights));

            // 更新した 1 行だけ質量が異なる。重複も一行ずつ数える。
            const auto mass = torch::where(samples.replay_item_keys.eq(first), high, 1.0).to(torch::kDouble);
            const auto raw = (mass * (count / (count + high - 1))).pow(-beta);
            const auto expected = variant < 2 ? raw / raw.max() : variant == 2 ? raw / raw.mean() : raw;
            CHECK(torch::allclose(samples.is_weights.to(torch::kDouble), expected, 1e-5, 1e-6));
        }
    }
}

TEST_CASE("PER falls back once when repeated rejection draws cannot select a positive priority", "[replay_buffer][per][rfd0117_rejection]")
{
    using Mode = rl::ReplayImportanceWeightNormMode;
    // 0は有効な明示priorityである。全slotを0にし、乱数に依存せず拒否上限へ到達させる。
    auto config = MakeConfig(8);
    config.per.alpha = 1.0f;
    config.per.initial_priority.fixed.value = 0.0f;
    config.per.is_weight_norm_mode = GENERATE(Mode::MAX, Mode::MEAN, Mode::NONE);
    const auto buffer = MakeBuffer(config, 1);
    for (int64_t step = 0; step < 4; ++step) {
        PushTime(buffer, step, {}, {}, step == 0 ? BoolValues(1, true) : std::vector<bool>{});
    }
    REQUIRE(buffer.rb->Size() > 0);
    anet::test::LogCaptureGuard logs;
    for (int attempt = 0; attempt < 2; ++attempt) {
        rl::ExperienceSamples samples;
        REQUIRE_NOTHROW(buffer.rb->Sample(samples, 1, 0.4f, std::array{config.gamma}));
        REQUIRE(samples.is_weights.numel() == 1);
        CHECK(samples.is_weights.item<float>() == 1.0f);
        CHECK(samples.replay_item_keys.numel() == 1);
    }
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning,
        {"PER Rejection Sampling failed", "filled=0", "requested=1"}));
}

TEST_CASE("PER retains the ratio of accepted and fallback rows in a partially filled batch", "[replay_buffer][per][rfd0232]")
{
    using Mode = rl::ReplayImportanceWeightNormMode;
    const auto mode = GENERATE(Mode::MAX, Mode::MEAN, Mode::NONE);
    auto config = MakeConfig(32, 1, 0.99f, 2);
    config.per.alpha = 1;
    config.per.initial_priority.fixed.value = 0;
    config.per.is_weight_norm_mode = mode;
    auto buffer = MakeBuffer(config, 1, false, 11);
    for (int i = 0; i <= 32; ++i) PushTime(buffer, i, {}, {}, BoolValues(1, i == 0));

    // 先頭を上書きして履歴が足りないスロット 1 に質量を残す。抽選可能な 2 行の
    // 質量を 3 と 1、総質量を 3N にして β=1 の重みが順に 1 と 3 になるようにする。
    const auto count = buffer.rb->Size();
    const auto update = buffer.rb->UpdatePriorities({33, 34, 35}, {3.0f * count - 4, 3, 1});
    REQUIRE(update.applied_count == 3);
    const float divisor = mode == Mode::MAX ? 3.0f : mode == Mode::MEAN ? 1.5f : 1.0f;
    anet::test::LogCaptureGuard logs;
    rl::ExperienceSamples rows;
    buffer.rb->Sample(rows, 4, 1.0f, std::array{config.gamma});
    logs.Flush();
    REQUIRE(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {"filled=2", "requested=4"}));
    const auto keys = TensorToInt64Vector(rows.replay_item_keys);
    REQUIRE(keys[0] == 34);
    REQUIRE(keys[1] == 35);
    RequireFlatApprox(rows.is_weights, {1 / divisor, 3 / divisor, 1 / divisor, 1 / divisor});
}

TEST_CASE("Mixed replay keeps the primary weights and assigns unit weights to memory", "[replay_buffer][per][rfd0232]")
{
    using Mode = rl::ReplayImportanceWeightNormMode;
    auto config = MakeConfig(16);
    config.per.is_weight_norm_mode = GENERATE(Mode::MAX, Mode::MEAN, Mode::NONE);
    const auto primary = MakeBuffer(config, 1);
    const auto control = MakeBuffer(config, 1);
    config.sampler_type = rl::ReplaySamplerType::UNIFORM;
    const auto memory = MakeBuffer(config, 1);
    for (const auto* buffer : {&primary, &control, &memory}) {
        for (int i = 0; i < 9; ++i) PushTime(*buffer, i, {}, {}, BoolValues(1, i == 0));
    }
    for (const auto* buffer : {&primary, &control}) {
        const auto key = FindCurrentKey(*buffer, IndexOf(*buffer, 0, 0));
        REQUIRE(buffer->rb->UpdatePriorities({key}, {49}).applied_count == 1);
    }
    auto mixed = rl::CreateMixedReplayBuffer({{.replay = primary.rb, .count = 8, .receives_push = true},
        {.replay = memory.rb, .count = 2, .receives_push = false}});
    rl::ExperienceSamples combined;
    rl::ExperienceSamples normal;
    control.rb->Sample(normal, 8, 1, std::array{config.gamma});
    mixed->Sample(combined, 10, 1, std::array{config.gamma});
    CHECK(combined.is_weights.slice(0, 0, 8).equal(normal.is_weights));
    CHECK(combined.is_weights.slice(0, 8).equal(torch::ones({2})));
    CHECK(mixed->UpdatePriorities({combined.replay_item_keys[0].item<int64_t>(),
        combined.replay_item_keys[8].item<int64_t>()}, {9, 25}).applied_count == 1);
}

TEST_CASE("ReplayBuffer PER initial mass ratio remains accurate with many slots", "[replay_buffer][per][precision]")
{
    constexpr int64_t capacity = 2048;
    constexpr int64_t updated_count = capacity / 2;
    auto config = MakeConfig(capacity);
    config.per.alpha = 1.0f;
    config.per.initial_priority.fixed.value = 0.3f;
    auto buffer = MakeBuffer(config, 1);

    // 全 slot を初期優先度で埋め、半数だけ Learner 優先度へ置き換える。
    for (int64_t time_idx = 0; time_idx < capacity; ++time_idx) {
        PushTime(buffer, time_idx, {}, {}, time_idx == 0 ? BoolValues(1, true) : std::vector<bool>());
    }

    rl::ExperienceSamples all_samples;
    buffer.rb->Sample(all_samples, buffer.rb->Size(), 0.4f, std::array{buffer.config.gamma});
    auto all_item_keys = TensorToInt64Vector(all_samples.replay_item_keys);
    std::sort(all_item_keys.begin(), all_item_keys.end());
    all_item_keys.erase(std::unique(all_item_keys.begin(), all_item_keys.end()), all_item_keys.end());
    while (all_item_keys.size() < static_cast<size_t>(updated_count)) {
        rl::ExperienceSamples extra;
        buffer.rb->Sample(extra, buffer.rb->Size(), 0.4f, std::array{buffer.config.gamma});
        auto extra_keys = TensorToInt64Vector(extra.replay_item_keys);
        all_item_keys.insert(all_item_keys.end(), extra_keys.begin(), extra_keys.end());
        std::sort(all_item_keys.begin(), all_item_keys.end());
        all_item_keys.erase(std::unique(all_item_keys.begin(), all_item_keys.end()), all_item_keys.end());
    }
    std::vector<int64_t> item_keys(all_item_keys.begin(), all_item_keys.begin() + updated_count);
    buffer.rb->UpdatePriorities(item_keys, std::vector<float>(static_cast<size_t>(updated_count), 0.02f));

    auto initial_mass_ratio = buffer.rb->GetScalar(rl::ReplayBuffer::PER_INITIAL_MASS_RATIO);
    REQUIRE(initial_mass_ratio.has_value());
    const float remaining_initial_mass = 0.3f * static_cast<float>(buffer.rb->Size() - updated_count);
    const float learner_mass = 0.02f * static_cast<float>(updated_count);
    REQUIRE(*initial_mass_ratio == Catch::Approx(
        remaining_initial_mass / (remaining_initial_mass + learner_mass)).margin(1.0e-6));
}

TEST_CASE("Initial priority completer is created only for prioritized replay", "[replay_buffer][per][initial_priority_completer]")
{
    auto uniform_config = MakeConfig(8, 1, 0.99f, 1, rl::ReplaySamplerType::UNIFORM);
    auto uniform_completer = rl::CreateInitialPriorityCompleter(uniform_config, 1, nullptr);
    CHECK(uniform_completer == nullptr);

    auto per_config = MakeConfig(8);
    for (const auto mode : {
        rl::ReplayInitialPriorityMode::FIXED,
        rl::ReplayInitialPriorityMode::MAX,
        rl::ReplayInitialPriorityMode::ACTOR_APPROX }) {
        per_config.per.initial_priority.mode = mode;
        auto per_completer = rl::CreateInitialPriorityCompleter(per_config, 1, nullptr);
        CHECK(per_completer != nullptr);
    }
}

TEST_CASE("Initial priority completer waits for sampleability before fixed initialization", "[replay_buffer][per][initial_priority_completer]")
{
    auto config = MakeConfig(8, 1, 0.99f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::FIXED;
    config.per.initial_priority.fixed.value = 0.25f;
    auto completer = rl::CreateInitialPriorityCompleter(config, 1, nullptr);
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 3,
        .target_return = 4.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = false,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = std::nullopt,
    });

    // 最初の書き込みだけでは未来観測が無いため、priorityを適用しない。
    index_manager.MarkWritten(0, 0);
    index_manager.AdvanceWriteCursor(0);
    completer->CompleteReady(0, std::nullopt, 0, index_manager, priority_store);
    CHECK(priority_store.initial_writes.empty());

    // 次step到着とtarget return確定後にsampleableとなり、FIFO先頭を1回だけ完成させる。
    index_manager.MarkWritten(0, 1);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkValid(0);
    completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store);
    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].flat_slot_index == 3);
    CHECK(priority_store.initial_writes[0].raw_priority == Catch::Approx(0.25f));
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::FIXED_INITIAL);

    completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store);
    CHECK(priority_store.initial_writes.size() == 1);
    CHECK(completer->GetStats().attempt_count == 0);
}

TEST_CASE("Initial priority completer applies max initialization with max source", "[replay_buffer][per][initial_priority_completer]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::MAX;
    auto completer = rl::CreateInitialPriorityCompleter(config, 1, nullptr);
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    MarkLogicalZeroSampleable(&index_manager);
    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 6,
        .target_return = 0.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = false,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = std::nullopt,
    });

    completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store);

    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].flat_slot_index == 6);
    CHECK_FALSE(priority_store.initial_writes[0].raw_priority.has_value());
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::MAX_INITIAL);
    CHECK(completer->GetStats().attempt_count == 0);
}

TEST_CASE("Initial priority completer estimates a non-terminal actor priority at the matching bootstrap step", "[replay_buffer][per][initial_priority_completer][actor_initial]")
{
    auto config = MakeConfig(8, 1, 0.5f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<AbsoluteActorPriorityEstimator>());
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    index_manager.MarkWritten(0, 0);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkWritten(0, 1);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkValid(0);

    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 2,
        .target_return = 1.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = false,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 4.0f, 5.0f, 123.0f }),
    });
    const auto bootstrap_hint = MakeHintRow({ 9.0f, 2.0f, 456.0f });
    completer->CompleteReady(0, bootstrap_hint, 1, index_manager, priority_store);

    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].flat_slot_index == 2);
    CHECK(priority_store.initial_writes[0].raw_priority == Catch::Approx(2.0f));
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::ACTOR_INITIAL);
    const auto stats = completer->GetStats();
    CHECK(stats.attempt_count == 1);
    CHECK(stats.success_count == 1);
    CHECK(stats.truncation_fallback_count == 0);
    CHECK(stats.nonfinite_fallback_count == 0);
}

TEST_CASE("Initial priority completer completes a true terminal without a bootstrap hint", "[replay_buffer][per][initial_priority_completer][terminal]")
{
    auto config = MakeConfig(8, 1, 0.5f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<AbsoluteActorPriorityEstimator>());
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    index_manager.MarkWritten(0, 0);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkWritten(0, 1);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkValid(0);

    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 4,
        .target_return = 2.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = true,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 4.0f, 5.0f, 123.0f }),
    });
    const auto unrelated_next_hint = MakeHintRow({
        std::numeric_limits<float>::quiet_NaN(), 7.0f, 456.0f });
    completer->CompleteReady(0, unrelated_next_hint, 99, index_manager, priority_store);

    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].raw_priority == Catch::Approx(2.0f));
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::ACTOR_INITIAL);
    CHECK(completer->GetStats().success_count == 1);
}

TEST_CASE("Initial priority completer falls back to max for a finite truncated transition", "[replay_buffer][per][initial_priority_completer][truncated]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<AbsoluteActorPriorityEstimator>());
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    index_manager.MarkWritten(0, 0);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkWritten(0, 1);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkValid(0);

    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 5,
        .target_return = 2.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = false,
        .truncated = true,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 4.0f, 5.0f, 123.0f }),
    });
    completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store);

    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK_FALSE(priority_store.initial_writes[0].raw_priority.has_value());
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::MAX_INITIAL);
    const auto stats = completer->GetStats();
    CHECK(stats.attempt_count == 1);
    CHECK(stats.success_count == 0);
    CHECK(stats.truncation_fallback_count == 1);
    CHECK(stats.nonfinite_fallback_count == 0);
}

TEST_CASE("Initial priority completer handles a non-finite start hint by build type", "[replay_buffer][per][initial_priority_completer][nonfinite]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<AbsoluteActorPriorityEstimator>());
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    index_manager.MarkWritten(0, 0);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkWritten(0, 1);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkValid(0);

    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 6,
        .target_return = 2.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = true,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({
            std::numeric_limits<float>::quiet_NaN(), 5.0f, 123.0f }),
    });

#ifdef NDEBUG
    REQUIRE_NOTHROW(completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store));
    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::MAX_INITIAL);
    CHECK(completer->GetStats().nonfinite_fallback_count == 1);
#else
    REQUIRE_THROWS(completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store));
    CHECK(priority_store.initial_writes.empty());
#endif
}

TEST_CASE("Initial priority completer handles a non-finite bootstrap hint by build type", "[replay_buffer][per][initial_priority_completer][nonfinite]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<AbsoluteActorPriorityEstimator>());
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    index_manager.MarkWritten(0, 0);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkWritten(0, 1);
    index_manager.AdvanceWriteCursor(0);
    index_manager.MarkValid(0);

    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 7,
        .target_return = 2.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = false,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 4.0f, 5.0f, 123.0f }),
    });
    const auto bootstrap_hint = MakeHintRow({
        9.0f, std::numeric_limits<float>::infinity(), 456.0f });

#ifdef NDEBUG
    REQUIRE_NOTHROW(completer->CompleteReady(0, bootstrap_hint, 1, index_manager, priority_store));
    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::MAX_INITIAL);
    CHECK(completer->GetStats().nonfinite_fallback_count == 1);
#else
    REQUIRE_THROWS(completer->CompleteReady(0, bootstrap_hint, 1, index_manager, priority_store));
    CHECK(priority_store.initial_writes.empty());
#endif
}

TEST_CASE("Initial priority completer handles invalid estimator results by build type", "[replay_buffer][per][initial_priority_completer][nonfinite]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    const std::vector<std::optional<float>> invalid_results{
        std::nullopt,
        std::numeric_limits<float>::quiet_NaN(),
    };
    for (const auto result : invalid_results) {
        auto completer = rl::CreateInitialPriorityCompleter(
            config, 1, std::make_unique<ConstantInitialPriorityEstimator>(result));
        REQUIRE(completer != nullptr);

        rl::ValidIndexManager index_manager(1, 8);
        MarkLogicalZeroSampleable(&index_manager);
        RecordingPriorityStore priority_store;
        completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
            .logical_time_idx = 0,
            .flat_slot_index = 0,
            .target_return = 1.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
            .terminal = true,
            .truncated = false,
            .actual_n_steps = 1,
            .start_hint = MakeHintRow({ 1.0f }),
        });

#ifdef NDEBUG
        REQUIRE_NOTHROW(completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store));
        REQUIRE(priority_store.initial_writes.size() == 1);
        CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::MAX_INITIAL);
        CHECK(completer->GetStats().nonfinite_fallback_count == 1);
#else
        REQUIRE_THROWS(completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store));
        CHECK(priority_store.initial_writes.empty());
#endif
    }
}

TEST_CASE("Initial priority completer rejects a negative estimator result", "[replay_buffer][per][initial_priority_completer][contract]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<ConstantInitialPriorityEstimator>(-0.1f));
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    MarkLogicalZeroSampleable(&index_manager);
    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 0,
        .target_return = 1.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = true,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 1.0f }),
    });

    REQUIRE_THROWS(completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store));
    CHECK(priority_store.initial_writes.empty());
}

TEST_CASE("Initial priority completer preserves zero as an actor initial priority", "[replay_buffer][per][initial_priority_completer][contract]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<ConstantInitialPriorityEstimator>(0.0f));
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    MarkLogicalZeroSampleable(&index_manager);
    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 0,
        .target_return = 1.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = true,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 1.0f }),
    });

    completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store);
    REQUIRE(priority_store.initial_writes.size() == 1);
    CHECK(priority_store.initial_writes[0].raw_priority == Catch::Approx(0.0f));
    CHECK(priority_store.initial_writes[0].source == rl::ReplayPrioritySource::ACTOR_INITIAL);
    CHECK(completer->GetStats().success_count == 1);
}

TEST_CASE("Initial priority completer rejects a missing start hint", "[replay_buffer][per][initial_priority_completer][contract]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<ConstantInitialPriorityEstimator>(1.0f));
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    MarkLogicalZeroSampleable(&index_manager);
    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 0,
        .target_return = 1.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = true,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = std::nullopt,
    });

    REQUIRE_THROWS(completer->CompleteReady(0, std::nullopt, 1, index_manager, priority_store));
    CHECK(priority_store.initial_writes.empty());
}

TEST_CASE("Initial priority completer rejects a bootstrap logical time mismatch", "[replay_buffer][per][initial_priority_completer][contract]")
{
    auto config = MakeConfig(8);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto completer = rl::CreateInitialPriorityCompleter(
        config, 1, std::make_unique<ConstantInitialPriorityEstimator>(1.0f));
    REQUIRE(completer != nullptr);

    rl::ValidIndexManager index_manager(1, 8);
    MarkLogicalZeroSampleable(&index_manager);
    RecordingPriorityStore priority_store;
    completer->Enqueue(0, rl::InitialPriorityCompleter::PendingEntry{
        .logical_time_idx = 0,
        .flat_slot_index = 0,
        .target_return = 1.0f,
        .discount = static_cast<float>(std::pow(config.gamma, 1)),
        .terminal = false,
        .truncated = false,
        .actual_n_steps = 1,
        .start_hint = MakeHintRow({ 1.0f }),
    });
    const auto bootstrap_hint = MakeHintRow({ 2.0f });

    REQUIRE_THROWS(completer->CompleteReady(0, bootstrap_hint, 2, index_manager, priority_store));
    CHECK(priority_store.initial_writes.empty());
}


// ======================================================
// ValidIndexManager
// ======================================================

TEST_CASE("ValidIndexManager reuses sampleable index storage", "[replay_buffer][valid_index][rfd0077]")
{
    rl::ValidIndexManager manager(1, 8);
    // 非空の候補列を作り、最初のTensorを保持してallocatorの偶然の再利用を防ぐ。
    for (int64_t index = 0; index < 3; ++index) {
        manager.MarkWritten(0, index);
        manager.AdvanceWriteCursor(0);
        if (index > 0) manager.MarkValid(0);
    }
    const auto first = manager.GetValidIndices1D(0, 0, 1);
    REQUIRE(first.numel() > 0);
    const auto second = manager.GetValidIndices1D(0, 0, 1);
    CHECK(first.data_ptr<int64_t>() == second.data_ptr<int64_t>());
}

TEST_CASE("ValidIndexManager cloned indices survive subsequent enumeration", "[replay_buffer][valid_index][rfd0077]")
{
    rl::ValidIndexManager manager(1, 8);
    // 同一状態での列挙結果と、次回呼び出しを跨ぐ所有snapshotを確認する。
    for (int64_t index = 0; index < 3; ++index) {
        manager.MarkWritten(0, index);
        manager.AdvanceWriteCursor(0);
        if (index > 0) manager.MarkValid(0);
    }
    const auto snapshot = manager.GetValidIndices1D(0, 0, 1).clone();
    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(0, 0, 1)) == TensorToInt64Vector(snapshot));

    // 候補数を増やしてもclone済みの内容は変わらない。旧ビューの内容は検査しない。
    manager.MarkWritten(0, 3);
    manager.AdvanceWriteCursor(0);
    manager.MarkValid(0);
    const auto next = manager.GetValidIndices1D(0, 0, 1);
    REQUIRE(next.numel() > snapshot.numel());
    CHECK(TensorToInt64Vector(snapshot) == std::vector<int64_t>{ 0, 1 });
}

TEST_CASE("ValidIndexManager returns an empty index tensor before any samples are ready", "[replay_buffer][valid_index][rfd0077]")
{
    // 未書き込み状態でも、呼び出し側の空集合判定に使える1D Tensorを返す。
    const rl::ValidIndexManager manager(1, 8);
    const auto indices = manager.GetValidIndices1D(0, 0, 1);
    REQUIRE(indices.dim() == 1);
    CHECK(indices.size(0) == 0);
    CHECK(indices.numel() == 0);
    CHECK(indices.scalar_type() == torch::kInt64);
    CHECK(indices.device().is_cpu());
}

TEST_CASE("ValidIndexManager sampleability consumers agree before and after wrap", "[replay_buffer][sampleability][valid_index]")
{
    rl::ValidIndexManager manager(1, 4);

    // n-step=1でlogical 0がsampleableになるまで、2step書き込みと1件の確定を進める。
    manager.MarkWritten(0, 0);
    manager.AdvanceWriteCursor(0);
    manager.MarkWritten(0, 1);
    manager.AdvanceWriteCursor(0);
    manager.MarkValid(0);

    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(0, 0, 1)) == std::vector<int64_t>{ 0 });
    CHECK(manager.GetSampleableCount(0, 0, 1) == 1);
    CHECK(manager.IsLogicalReady(0, 0, 0, 1));
    CHECK_FALSE(manager.IsLogicalReady(0, 1, 0, 1));
    CHECK_FALSE(manager.IsOverwritingReady(0, 2, 0, 1));

    // capacity到達時は、列挙中の最古slotだけが上書き対象として判定される。
    manager.MarkWritten(0, 2);
    manager.AdvanceWriteCursor(0);
    manager.MarkValid(0);
    manager.MarkWritten(0, 3);
    manager.AdvanceWriteCursor(0);
    manager.MarkValid(0);
    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(0, 0, 1)) == std::vector<int64_t>{ 0, 1, 2 });
    CHECK(manager.IsOverwritingReady(0, 0, 0, 1));
    CHECK_FALSE(manager.IsOverwritingReady(0, 1, 0, 1));

    // wrap後もlogical範囲と物理index列挙を一致させる。
    manager.MarkWritten(0, 0);
    manager.AdvanceWriteCursor(0);
    manager.MarkValid(0);
    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(0, 0, 1)) == std::vector<int64_t>{ 1, 2, 3 });
    CHECK(manager.GetSampleableCount(0, 0, 1) == 3);
    CHECK_FALSE(manager.IsLogicalReady(0, 0, 0, 1));
    CHECK(manager.IsLogicalReady(0, 1, 0, 1));
    CHECK(manager.IsLogicalReady(0, 3, 0, 1));
    CHECK_FALSE(manager.IsLogicalReady(0, 4, 0, 1));
    CHECK(manager.IsOverwritingReady(0, 1, 0, 1));
}

TEST_CASE("ValidIndexManager keeps dummy filtering outside the shared logical range", "[replay_buffer][sampleability][valid_index]")
{
    rl::ValidIndexManager manager(1, 8);
    for (int64_t logical_idx = 0; logical_idx < 6; ++logical_idx) {
        manager.MarkWritten(0, logical_idx);
        manager.AdvanceWriteCursor(0);
    }
    for (int i = 0; i < 5; ++i) manager.MarkValid(0);
    manager.MarkDummy(0, 2);

    // n-step=2、unroll=1ではlogical 0..3が範囲内だが、列挙だけはdummy slotを除外する。
    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(0, 1, 2)) == std::vector<int64_t>{ 0, 1, 3 });
    CHECK(manager.GetSampleableCount(0, 1, 2) == 3);
    CHECK(manager.IsLogicalReady(0, 2, 1, 2));
    CHECK_FALSE(manager.IsLogicalReady(0, 4, 1, 2));
}

TEST_CASE("ValidIndexManager applies frame stack history margin per env lane", "[replay_buffer][sampleability][valid_index][multi_env]")
{
    rl::ValidIndexManager manager(2, 4);

    // lane 0だけをwrapさせ、logical 1..3のready rangeを作る。
    for (int64_t logical_idx = 0; logical_idx < 5; ++logical_idx) {
        manager.MarkWritten(0, logical_idx % 4);
        manager.AdvanceWriteCursor(0);
        if (logical_idx < 4) manager.MarkValid(0);
    }

    // lane 1はwrap前のlogical 0..1をready rangeにする。
    for (int64_t logical_idx = 0; logical_idx < 3; ++logical_idx) {
        manager.MarkWritten(1, logical_idx);
        manager.AdvanceWriteCursor(1);
        if (logical_idx < 2) manager.MarkValid(1);
    }

    // stack=3のmarginはwrap済みlane 0だけに適用され、lane 1の初期paddingは維持される。
    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(2, 0, 1))
        == std::vector<int64_t>{ 3, 4, 5 });
    CHECK(manager.GetSampleableCount(2, 0, 1) == 3);
}

TEST_CASE("ValidIndexManager filters dummy slots after applying frame stack history margin", "[replay_buffer][sampleability][valid_index][dummy]")
{
    rl::ValidIndexManager manager(1, 6);
    for (int64_t logical_idx = 0; logical_idx < 8; ++logical_idx) {
        manager.MarkWritten(0, logical_idx % 6);
        manager.AdvanceWriteCursor(0);
        if (logical_idx < 7) manager.MarkValid(0);
    }
    manager.MarkDummy(0, 4);

    // ready range 2..6へstack=3のmarginを適用した4..6から、dummyのlogical 4だけを除外する。
    CHECK(manager.IsLogicalReady(0, 4, 0, 1));
    CHECK(TensorToInt64Vector(manager.GetValidIndices1D(2, 0, 1))
        == std::vector<int64_t>{ 0, 5 });
    CHECK(manager.GetSampleableCount(2, 0, 1) == 2);
}


// ======================================================
// 初期優先度のヒント
// ======================================================

TEST_CASE("ReplayInitialPriorityHint validates and caches a packed payload", "[replay_buffer][per][actor_initial][hint]")
{
    auto source = torch::arange(6, torch::TensorOptions().dtype(torch::kFloat32))
        .reshape({ 3, 2 })
        .transpose(0, 1)
        .set_requires_grad(true);
    REQUIRE_FALSE(source.is_contiguous());

    rl::ReplayInitialPriorityHint hint(source);
    CHECK(hint.GetPayload().sizes() == torch::IntArrayRef({ 2, 3 }));
    CHECK(hint.GetPayload().is_contiguous());
    CHECK_FALSE(hint.GetPayload().requires_grad());

    const auto& first_cpu = hint.GetPayloadCpu();
    const auto& second_cpu = hint.GetPayloadCpu();
    CHECK(first_cpu.unsafeGetTensorImpl() == second_cpu.unsafeGetTensorImpl());

    CHECK_THROWS(rl::ReplayInitialPriorityHint(torch::Tensor()));
    CHECK_THROWS(rl::ReplayInitialPriorityHint(torch::zeros({ 2, 3 }, torch::kFloat64)));
    CHECK_THROWS(rl::ReplayInitialPriorityHint(torch::zeros({ 2 }, torch::kFloat32)));
    CHECK_THROWS(rl::ReplayInitialPriorityHint(torch::zeros({ 0, 2 }, torch::kFloat32)));
    CHECK_THROWS(rl::ReplayInitialPriorityHint(torch::zeros({ 2, 0 }, torch::kFloat32)));

    if (torch::cuda::is_available()) {
        rl::ReplayInitialPriorityHint cuda_hint(torch::tensor(
            { { 1.0f, 2.0f, 3.0f } },
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0)));
        const auto& first_cuda_cpu = cuda_hint.GetPayloadCpu();
        const auto& second_cuda_cpu = cuda_hint.GetPayloadCpu();
        CHECK(first_cuda_cpu.device().is_cpu());
        CHECK(first_cuda_cpu.unsafeGetTensorImpl() == second_cuda_cpu.unsafeGetTensorImpl());
    }
}

TEST_CASE("ReplayBuffer transports an opaque three-column hint until initial priority completion", "[replay_buffer][per][actor_initial]")
{
    auto config = MakeConfig(8, 1, 0.0f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto buffer = MakeBuffer(
        config,
        1,
        false,
        777,
        std::make_unique<AbsoluteActorPriorityEstimator>());

    auto make_hint = [](float q_sa, float state_value) {
        return rl::ReplayInitialPriorityHint(torch::tensor(
            { { q_sa, state_value, 123.0f } }, torch::TensorOptions().dtype(torch::kFloat32)));
    };

    buffer.rb->Push(MakeBatch(
        { 0.0f }, { 1.0f }, { 1.0f }, { false }, { false }, { true }, false, {}, make_hint(4.0f, 5.0f)), std::array{buffer.config.gamma});
    REQUIRE(buffer.rb->Size() == 0);

    buffer.rb->Push(MakeBatch(
        { 1.0f }, { 2.0f }, { 0.0f }, { false }, { false }, { false }, false, {}, make_hint(6.0f, 2.0f)), std::array{buffer.config.gamma});
    REQUIRE(buffer.rb->Size() == 1);

    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
    REQUIRE(samples.per_priority_sources.device().is_cpu());
    REQUIRE(samples.per_priority_sources.scalar_type() == torch::kInt8);
    REQUIRE(samples.per_priority_sources[0].item<int8_t>()
        == static_cast<int8_t>(rl::ReplayPrioritySource::ACTOR_INITIAL));
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_COMPLETION_ATTEMPT_COUNT).value() == 1.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_COMPLETION_SUCCESS_COUNT).value() == 1.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_COMPLETION_SUCCESS_RATIO).value() == 1.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_TRUNCATION_FALLBACK_RATIO).value() == 0.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_NONFINITE_FALLBACK_RATIO).value() == 0.0f);
}

TEST_CASE("ReplayBuffer completes a true terminal from the start hint only", "[replay_buffer][per][actor_initial][terminal]")
{
    auto config = MakeConfig(8, 1, 0.0f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto buffer = MakeBuffer(
        config,
        1,
        false,
        777,
        std::make_unique<AbsoluteActorPriorityEstimator>());

    auto hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { 4.0f, 5.0f, 123.0f } }, torch::TensorOptions().dtype(torch::kFloat32)));
    buffer.rb->Push(MakeBatch(
        { 0.0f }, { 1.0f }, { 2.0f }, { true }, { false }, { true }, false, {}, std::move(hint)), std::array{buffer.config.gamma});
    REQUIRE(buffer.rb->Size() == 0);

    // sampleable境界へ進める次stepのhintはbootstrapとして読まれないことも同時に確認する。
    auto next_episode_hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { std::numeric_limits<float>::quiet_NaN(), 7.0f, 456.0f } },
        torch::TensorOptions().dtype(torch::kFloat32)));
    buffer.rb->Push(MakeBatch(
        { 1.0f }, { 2.0f }, { 0.0f }, { false }, { false }, { true }, false, {},
        std::move(next_episode_hint)), std::array{buffer.config.gamma});

    REQUIRE(buffer.rb->Size() == 1);
    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
    REQUIRE(samples.per_priority_sources[0].item<int8_t>()
        == static_cast<int8_t>(rl::ReplayPrioritySource::ACTOR_INITIAL));
}

TEST_CASE("ReplayBuffer uses max initial priority for a finite truncated hint", "[replay_buffer][per][actor_initial][truncated]")
{
    auto config = MakeConfig(8, 1, 0.0f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto buffer = MakeBuffer(
        config,
        1,
        false,
        777,
        std::make_unique<AbsoluteActorPriorityEstimator>());

    auto hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { 4.0f, 5.0f, 123.0f } }, torch::TensorOptions().dtype(torch::kFloat32)));
    buffer.rb->Push(MakeBatch(
        { 0.0f }, { 1.0f }, { 2.0f }, { false }, { true }, { true }, false, {}, std::move(hint)), std::array{buffer.config.gamma});

    REQUIRE(buffer.rb->Size() == 1);
    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
    CHECK(samples.per_priority_sources[0].item<int8_t>()
        == static_cast<int8_t>(rl::ReplayPrioritySource::MAX_INITIAL));
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_TRUNCATION_FALLBACK_COUNT).value() == 1.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_TRUNCATION_FALLBACK_RATIO).value() == 1.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_NONFINITE_FALLBACK_COUNT).value() == 0.0f);
}

TEST_CASE("ReplayBuffer validates a truncated start hint before fallback", "[replay_buffer][per][actor_initial][truncated][nonfinite]")
{
    auto config = MakeConfig(8, 1, 0.0f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto buffer = MakeBuffer(
        config,
        1,
        false,
        777,
        std::make_unique<AbsoluteActorPriorityEstimator>());

    auto hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { std::numeric_limits<float>::quiet_NaN(), 5.0f, 123.0f } },
        torch::TensorOptions().dtype(torch::kFloat32)));
    auto batch = MakeBatch(
        { 0.0f }, { 1.0f }, { 2.0f }, { false }, { true }, { true }, false, {}, std::move(hint));

#ifdef NDEBUG
    REQUIRE_NOTHROW(buffer.rb->Push(batch, std::array{buffer.config.gamma}));
    REQUIRE(buffer.rb->Size() == 1);
    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
    CHECK(samples.per_priority_sources[0].item<int8_t>()
        == static_cast<int8_t>(rl::ReplayPrioritySource::MAX_INITIAL));
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_NONFINITE_FALLBACK_COUNT).value() == 1.0f);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_ACTOR_TRUNCATION_FALLBACK_COUNT).value() == 0.0f);
#else
    REQUIRE_THROWS(buffer.rb->Push(batch, std::array{buffer.config.gamma}));
#endif
}

TEST_CASE("ReplayBuffer rejects a hint batch mismatch before mutation", "[replay_buffer][per][actor_initial][hint]")
{
    auto config = MakeConfig(8, 1, 0.0f);
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto buffer = MakeBuffer(
        config,
        1,
        false,
        777,
        std::make_unique<AbsoluteActorPriorityEstimator>());

    auto mismatched_hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { 1.0f, 2.0f, 3.0f }, { 4.0f, 5.0f, 6.0f } },
        torch::TensorOptions().dtype(torch::kFloat32)));
    REQUIRE_THROWS(buffer.rb->Push(MakeBatch(
        { 0.0f, 1.0f },
        { 1.0f, 2.0f },
        { 0.0f, 0.0f },
        { false, false },
        { false, false },
        { true, true },
        false,
        {},
        std::move(mismatched_hint)), std::array{buffer.config.gamma}));
    CHECK(buffer.rb->Size() == 0);
}


// ======================================================
// 優先度更新と Replay item key
// ======================================================

TEST_CASE("ReplayBuffer drops stale replay item keys after slot overwrite", "[replay_buffer][per][generation]")
{
    auto buffer = MakeBuffer(MakeConfig(4), 1);
    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);

    const int64_t stale_key = FindCurrentKey(buffer, IndexOf(buffer, 0, 0));
    PushTime(buffer, 2);
    PushTime(buffer, 3);
    PushTime(buffer, 4);

    const auto result = buffer.rb->UpdatePriorities({ stale_key }, { 7.0f });
    CHECK(result.applied_count == 0);
    CHECK(result.stale_count == 1);
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_PRIORITY_UPDATE_STALE_DROP_COUNT).value() == 1.0f);
}

TEST_CASE("Replay item key codec validates generation slot and overflow boundaries", "[replay_buffer][per][generation][key]")
{
    constexpr int64_t capacity = 8;
    const int64_t key = rl::EncodeReplayItemKeyChecked(1, 3, capacity);
    CHECK(key == 11);
    const auto decoded = rl::DecodeReplayItemKeyChecked(key, capacity);
    CHECK(decoded.generation == 1);
    CHECK(decoded.flat_slot_index == 3);

    CHECK_THROWS(rl::DecodeReplayItemKeyChecked(-1, capacity));
    CHECK_THROWS(rl::DecodeReplayItemKeyChecked(0, capacity));
    CHECK_THROWS(rl::DecodeReplayItemKeyChecked(capacity - 1, capacity));
    CHECK_THROWS(rl::EncodeReplayItemKeyChecked(0, 0, capacity));
    CHECK_THROWS(rl::EncodeReplayItemKeyChecked(1, -1, capacity));
    CHECK_THROWS(rl::EncodeReplayItemKeyChecked(1, capacity, capacity));
    CHECK_THROWS(rl::EncodeReplayItemKeyChecked(1, 0, 0));

    const int64_t max_generation = std::numeric_limits<int64_t>::max() / capacity;
    CHECK_NOTHROW(rl::EncodeReplayItemKeyChecked(max_generation, 0, capacity));
    CHECK_THROWS(rl::EncodeReplayItemKeyChecked(max_generation + 1, 0, capacity));
}

TEST_CASE("Replay priority comparison reports positive ratios and tied Spearman ranks", "[replay_buffer][per][actor_comparison]")
{
    rl::ReplayPriorityUpdateResult result;
    rl::FillActorLearnerComparison({
        { 2.0f, 1.0f },
        { 8.0f, 2.0f },
        { 0.0f, 1.0f },
        { 4.0f, 0.0f },
    }, &result);

    CHECK(result.actor_learner_pair_count == 4);
    CHECK(result.actor_learner_positive_pair_ratio == Catch::Approx(0.5f));
    CHECK(result.actor_learner_ratio_median == Catch::Approx(3.0f));
    CHECK(result.actor_learner_log_ratio_mean == Catch::Approx(
        (std::log(2.0f) + std::log(4.0f)) * 0.5f));
    CHECK(result.actor_learner_spearman == Catch::Approx(0.31622776f).margin(1.0e-6f));

    rl::ReplayPriorityUpdateResult single;
    rl::FillActorLearnerComparison({ { 3.0f, 2.0f } }, &single);
    CHECK(single.actor_learner_pair_count == 1);
    CHECK(single.actor_learner_ratio_median == Catch::Approx(1.5f));
    CHECK(std::isnan(single.actor_learner_spearman));

    rl::ReplayPriorityUpdateResult tied;
    rl::FillActorLearnerComparison({ { 1.0f, 2.0f }, { 1.0f, 3.0f } }, &tied);
    CHECK(std::isnan(tied.actor_learner_spearman));

    rl::ReplayPriorityUpdateResult empty;
    rl::FillActorLearnerComparison({}, &empty);
    CHECK(empty.actor_learner_pair_count == 0);
    CHECK(std::isnan(empty.actor_learner_positive_pair_ratio));
    CHECK(std::isnan(empty.actor_learner_ratio_median));
    CHECK(std::isnan(empty.actor_learner_log_ratio_mean));
    CHECK(std::isnan(empty.actor_learner_spearman));
}

TEST_CASE("ReplayBuffer priority update validates the whole batch before mutation", "[replay_buffer][per][generation]")
{
    auto buffer = MakeBuffer(MakeConfig(8), 1);
    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);

    const int64_t first_key = FindCurrentKey(buffer, IndexOf(buffer, 0, 0));
    const int64_t second_key = FindCurrentKey(buffer, IndexOf(buffer, 0, 1));
    const int64_t future_key = second_key + buffer.capacity_per_env * buffer.num_envs;
    REQUIRE_THROWS(buffer.rb->UpdatePriorities({ first_key, future_key }, { 9.0f, 4.0f }));

    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, buffer.rb->Size(), 0.4f, std::array{buffer.config.gamma});
    auto sources_tensor = samples.per_priority_sources.contiguous();
    auto sources = sources_tensor.accessor<int8_t, 1>();
    for (int64_t i = 0; i < samples.per_priority_sources.size(0); ++i) {
        CHECK(sources[i] == static_cast<int8_t>(rl::ReplayPrioritySource::FIXED_INITIAL));
    }
}

TEST_CASE("ReplayBuffer priority update rejects all invalid inputs before mutation", "[replay_buffer][per][generation]")
{
    auto buffer = MakeBuffer(MakeConfig(8), 1);
    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);

    const int64_t first_index = IndexOf(buffer, 0, 0);
    const int64_t second_index = IndexOf(buffer, 0, 1);
    const int64_t first_key = FindCurrentKey(buffer, first_index);
    const int64_t second_key = FindCurrentKey(buffer, second_index);
    const float first_before = buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, first_index)->item<float>();
    const float second_before = buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, second_index)->item<float>();

    CHECK_THROWS(buffer.rb->UpdatePriorities({ first_key }, {}));
    CHECK_THROWS(buffer.rb->UpdatePriorities({ -1 }, { 2.0f }));
    CHECK_THROWS(buffer.rb->UpdatePriorities({ first_index }, { 2.0f }));
    CHECK_THROWS(buffer.rb->UpdatePriorities({ first_key, second_key }, { 2.0f, -1.0f }));
    CHECK_THROWS(buffer.rb->UpdatePriorities(
        { first_key, second_key }, { 2.0f, std::numeric_limits<float>::quiet_NaN() }));
    CHECK_THROWS(buffer.rb->UpdatePriorities(
        { first_key, second_key }, { 2.0f, std::numeric_limits<float>::infinity() }));

    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, first_index)->item<float>()
        == Catch::Approx(first_before));
    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, second_index)->item<float>()
        == Catch::Approx(second_before));
}

TEST_CASE("ReplayBuffer priority update applies current keys while dropping stale peers", "[replay_buffer][per][generation]")
{
    auto config = MakeConfig(4);
    config.per.alpha = 1.0f;
    auto buffer = MakeBuffer(config, 1);
    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);

    const int64_t stale_key = FindCurrentKey(buffer, IndexOf(buffer, 0, 0));
    const int64_t current_key = FindCurrentKey(buffer, IndexOf(buffer, 0, 1));
    PushTime(buffer, 3);
    PushTime(buffer, 4);

    const auto result = buffer.rb->UpdatePriorities({ stale_key, current_key }, { 9.0f, 4.0f });
    CHECK(result.applied_count == 1);
    CHECK(result.stale_count == 1);
    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, IndexOf(buffer, 0, 0))->item<float>() == 0.0f);
    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, IndexOf(buffer, 0, 1))->item<float>()
        == Catch::Approx(4.0f));
    CHECK(buffer.rb->GetScalar(rl::ReplayBuffer::PER_PRIORITY_UPDATE_STALE_DROP_COUNT).value() == 1.0f);
}

TEST_CASE("ReplayBuffer duplicate priority updates are last-wins with one actor comparison", "[replay_buffer][per][generation][actor_comparison]")
{
    auto config = MakeConfig(8, 1, 0.0f);
    config.per.alpha = 1.0f;
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto buffer = MakeBuffer(
        config, 1, false, 777, std::make_unique<AbsoluteActorPriorityEstimator>());

    auto start_hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { 4.0f, 5.0f, 123.0f } }, torch::TensorOptions().dtype(torch::kFloat32)));
    buffer.rb->Push(MakeBatch(
        { 0.0f }, { 1.0f }, { 2.0f }, { true }, { false }, { true }, false, {}, std::move(start_hint)), std::array{buffer.config.gamma});
    auto next_hint = rl::ReplayInitialPriorityHint(torch::tensor(
        { { 1.0f, 1.0f, 456.0f } }, torch::TensorOptions().dtype(torch::kFloat32)));
    buffer.rb->Push(MakeBatch(
        { 1.0f }, { 2.0f }, { 0.0f }, { false }, { false }, { true }, false, {}, std::move(next_hint)), std::array{buffer.config.gamma});

    const int64_t slot = IndexOf(buffer, 0, 0);
    const int64_t key = FindCurrentKey(buffer, slot);
    const auto result = buffer.rb->UpdatePriorities({ key, key }, { 3.0f, 7.0f });

    CHECK(result.applied_count == 2);
    CHECK(result.stale_count == 0);
    CHECK(result.actor_learner_pair_count == 1);
    CHECK(result.actor_learner_positive_pair_ratio == 1.0f);
    CHECK(result.actor_learner_ratio_median == Catch::Approx(2.0f / 3.0f));
    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, slot)->item<float>() == Catch::Approx(7.0f));

    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
    CHECK(samples.per_priority_sources[0].item<int8_t>()
        == static_cast<int8_t>(rl::ReplayPrioritySource::LEARNER_UPDATED));
}

TEST_CASE("ReplayBuffer duplicate priority updates preserve the largest applied priority for max initialization", "[replay_buffer][per][generation]")
{
    auto config = MakeConfig(8);
    config.per.alpha = 1.0f;
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::MAX;
    auto buffer = MakeBuffer(config, 1);
    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);

    const int64_t first_slot = IndexOf(buffer, 0, 0);
    const int64_t key = FindCurrentKey(buffer, first_slot);
    const auto result = buffer.rb->UpdatePriorities({ key, key }, { 7.0f, 3.0f });
    CHECK(result.applied_count == 2);
    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, first_slot)->item<float>() == Catch::Approx(3.0f));

    // leafはlast-winsの3だが、後続itemのmax初期値にはbatch中最大の7を使う。
    PushTime(buffer, 2);
    const int64_t second_slot = IndexOf(buffer, 0, 1);
    CHECK(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, second_slot)->item<float>() == Catch::Approx(7.0f));
}


// ======================================================
// PER のサンプリングと診断
// ======================================================

TEST_CASE("ReplayBuffer uses adjusted actual capacity as replay item key radix", "[replay_buffer][per][generation]")
{
    constexpr int64_t configured_capacity = 10;
    constexpr int64_t num_envs = 3;
    constexpr int64_t actual_capacity = 9;
    auto buffer = MakeBuffer(MakeConfig(configured_capacity), num_envs);
    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1);

    for (int64_t env_idx = 0; env_idx < num_envs; ++env_idx) {
        const int64_t slot = IndexOf(buffer, env_idx, 0);
        const int64_t key = FindCurrentKey(buffer, slot);
        CHECK(key == actual_capacity + slot);
    }
}

TEST_CASE("ReplayBuffer PER samples expose initial-priority flags", "[replay_buffer][per]")
{
    auto buffer = MakeBuffer(MakeConfig(20), 1, false, 777);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);

    REQUIRE(buffer.rb->Size() == 1);

    rl::ExperienceSamples first;
    buffer.rb->Sample(first, 1, 0.4f, std::array{buffer.config.gamma});
    RequireShape(first.per_priority_sources, { 1 });
    CHECK(first.per_priority_sources[0].item<int8_t>()
        != static_cast<int8_t>(rl::ReplayPrioritySource::LEARNER_UPDATED));

    auto sampled_indices = TensorToInt64Vector(first.replay_item_keys);
    buffer.rb->UpdatePriorities(sampled_indices, { 2.0f });

    rl::ExperienceSamples second;
    buffer.rb->Sample(second, 1, 0.4f, std::array{buffer.config.gamma});
    RequireShape(second.per_priority_sources, { 1 });
    CHECK(second.per_priority_sources[0].item<int8_t>()
        == static_cast<int8_t>(rl::ReplayPrioritySource::LEARNER_UPDATED));
}

TEST_CASE("ReplayBuffer PER normalizes IS weights from priority probabilities", "[replay_buffer][per][is_weight]")
{
    auto config = MakeConfig(20);
    config.per.alpha = 1.0f;
    auto buffer = MakeBuffer(config, 1, false, 777);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);

    REQUIRE(buffer.rb->Size() == 2);

    const int64_t low_priority_index = IndexOf(buffer, 0, 0);
    const int64_t high_priority_index = IndexOf(buffer, 0, 1);
    buffer.rb->UpdatePriorities(
        { FindCurrentKey(buffer, low_priority_index), FindCurrentKey(buffer, high_priority_index) },
        { 1.0f, 4.0f });

    bool checked_mixed_batch = false;
    for (int attempt = 0; attempt < 128 && !checked_mixed_batch; ++attempt) {
        rl::ExperienceSamples samples;
        buffer.rb->Sample(samples, 2, 0.5f, std::array{buffer.config.gamma});
        RequireShape(samples.replay_item_keys, { 2 });
        RequireShape(samples.is_weights, { 2 });

        auto indices = TensorToInt64Vector(samples.replay_item_keys);
        auto weights = TensorToFloatVector(samples.is_weights);

        const int64_t actual_capacity = buffer.capacity_per_env * buffer.num_envs;
        for (int64_t& key : indices) {
            key %= actual_capacity;
        }
        const bool saw_low = std::find(indices.begin(), indices.end(), low_priority_index) != indices.end();
        const bool saw_high = std::find(indices.begin(), indices.end(), high_priority_index) != indices.end();
        if (!saw_low || !saw_high) continue;

        checked_mixed_batch = true;
        for (size_t i = 0; i < indices.size(); ++i) {
            CAPTURE(indices[i], weights[i]);
            if (indices[i] == low_priority_index) {
                REQUIRE(weights[i] == Catch::Approx(1.0f).margin(1.0e-5));
            } else if (indices[i] == high_priority_index) {
                REQUIRE(weights[i] == Catch::Approx(0.5f).margin(1.0e-5));
            } else {
                FAIL("PER sampled an index outside the two sampleable priorities.");
            }
        }
    }
    REQUIRE(checked_mixed_batch);
}

TEST_CASE("ReplayBuffer PER initializes new samples from max priority when configured", "[replay_buffer][per]")
{
    auto config = MakeConfig(20);
    config.per.alpha = 0.5f;
    config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::MAX;
    auto buffer = MakeBuffer(config, 1);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);

    const int64_t first_index = IndexOf(buffer, 0, 0);
    buffer.rb->UpdatePriorities({ FindCurrentKey(buffer, first_index) }, { 9.0f });

    PushTime(buffer, 2);

    const int64_t second_index = IndexOf(buffer, 0, 1);
    auto first_priority = buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, first_index);
    auto second_priority = buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, second_index);
    REQUIRE(first_priority.has_value());
    REQUIRE(second_priority.has_value());
    RequireFlatApprox(*first_priority, { 3.0f });
    RequireFlatApprox(*second_priority, { 3.0f });
}

TEST_CASE("ReplayBuffer PER tracks last evicted sampleable slots that were never sampled", "[replay_buffer][per]")
{
    auto buffer = MakeBuffer(MakeConfig(4), 1);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);
    PushTime(buffer, 3);

    auto ratio_before_overwrite = buffer.rb->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(ratio_before_overwrite.has_value());
    CHECK(std::isnan(*ratio_before_overwrite));

    SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));

    PushTime(buffer, 4);
    auto sampled_eviction_ratio = buffer.rb->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(sampled_eviction_ratio.has_value());
    CHECK(*sampled_eviction_ratio == Catch::Approx(0.0f).margin(1.0e-5));

    PushTime(buffer, 5);
    auto never_sampled_eviction_ratio = buffer.rb->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(never_sampled_eviction_ratio.has_value());
    CHECK(*never_sampled_eviction_ratio == Catch::Approx(1.0f).margin(1.0e-5));
}

TEST_CASE("ReplayBuffer PER keeps eviction statistics alive with frame stack history margin", "[replay_buffer][per][frame_stack][eviction]")
{
    auto buffer = MakeBuffer(MakeConfig(4, 1, 0.99f, 3), 1);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);
    PushTime(buffer, 3);

    // wrap前にsampleしたslotと未sampleのslotを順に追い出し、ready基準の統計を固定する。
    SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));

    PushTime(buffer, 4);
    auto sampled_eviction_ratio = buffer.rb->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(sampled_eviction_ratio.has_value());
    CHECK(*sampled_eviction_ratio == Catch::Approx(0.0f).margin(1.0e-5));

    PushTime(buffer, 5);
    auto never_sampled_eviction_ratio = buffer.rb->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
    REQUIRE(never_sampled_eviction_ratio.has_value());
    CHECK(*never_sampled_eviction_ratio == Catch::Approx(1.0f).margin(1.0e-5));
}

TEST_CASE("ReplayBuffer PER scalar keys report no data for uniform sampling", "[replay_buffer][visualization][per]")
{
    auto buffer = MakeBuffer(MakeConfig(20, 1, 0.99f, 1, rl::ReplaySamplerType::UNIFORM), 1);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);

    REQUIRE(buffer.rb->Size() == 1);

    // GetScalar が nullopt を返すのは未知キーのときだけ。既知の PER キーは PER 無効でも
    // 「データなし」= NaN を返し、PER を切るためだけの metrics 定義切り替えを不要にする。
    for (const auto* key : {
        rl::ReplayBuffer::PER_TOTAL,
        rl::ReplayBuffer::PER_INITIAL_MASS_RATIO,
        rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO,
        rl::ReplayBuffer::PER_ACTOR_COMPLETION_SUCCESS_RATIO,
        rl::ReplayBuffer::PER_PRIORITY_UPDATE_STALE_DROP_COUNT }) {
        CAPTURE(key);
        const auto value = buffer.rb->GetScalar(key);
        REQUIRE(value.has_value());
        CHECK(std::isnan(*value));
    }
    CHECK_FALSE(buffer.rb->GetScalar("replaybuffer.per.unknown_key").has_value());

    // tensor 系は従来どおり nullopt(GetScalar の契約とは別)。
    REQUIRE_FALSE(buffer.rb->GetTensor(rl::ReplayBuffer::PER_VALUES, 0).has_value());
    REQUIRE_FALSE(buffer.rb->GetTensorVector(rl::ReplayBuffer::PER_VALUES).has_value());
    REQUIRE_FALSE(buffer.rb->GetTensorVector(rl::ReplayBuffer::PER_DIST).has_value());
}


// ======================================================
// 並行アクセスとバッチサイズ
// ======================================================

TEST_CASE("ReplayBuffer samples while push and priority update run concurrently", "[replay_buffer][thread]")
{
    auto buffer = MakeBuffer(MakeConfig(32, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED), 2);

    for (int64_t t = 0; t < 10; ++t) {
        PushTime(buffer, t, {}, {}, BoolValues(2, t == 0));
    }

    std::exception_ptr worker_error;
    std::thread worker([&]() {
        try {
            for (int i = 0; i < 100; ++i) {
                rl::ExperienceSamples samples;
                buffer.rb->Sample(samples, 4, 0.4f, std::array{buffer.config.gamma});

                if (samples.replay_item_keys.sizes().vec() != std::vector<int64_t>{ 4 }) {
                    throw std::runtime_error("Unexpected sample index shape.");
                }
                if (samples.actions.sizes().vec() != std::vector<int64_t>{ 4 }) {
                    throw std::runtime_error("Unexpected sample action shape.");
                }

                auto indices_cpu = samples.replay_item_keys.cpu().contiguous();
                auto indices_ptr = indices_cpu.data_ptr<int64_t>();
                std::vector<int64_t> indices(indices_ptr, indices_ptr + indices_cpu.size(0));
                std::vector<float> priorities(indices.size(), 1.0f + static_cast<float>(i % 7));
                buffer.rb->UpdatePriorities(indices, priorities);
            }
        } catch (...) {
            worker_error = std::current_exception();
        }
    });

    for (int64_t t = 10; t < 80; ++t) {
        PushTime(buffer, t);
    }

    worker.join();
    if (worker_error) {
        std::rethrow_exception(worker_error);
    }

    rl::ExperienceSamples samples;
    buffer.rb->Sample(samples, 4, 0.4f, std::array{buffer.config.gamma});
    RequireShape(samples.replay_item_keys, { 4 });
    RequireShape(samples.actions, { 4 });
}

TEST_CASE("ReplayBuffer rejects a nonpositive n_step during construction", "[rfd0206][replay_n_step]")
{
    const int n_step = GENERATE(-1, 0, 1);
    CAPTURE(n_step);
    auto config = MakeConfig(16, n_step, 0.99f, 1, rl::ReplaySamplerType::UNIFORM);
    constexpr char kFullKey[] = "DefaultDQNAgent.learner.n_step";
    config.full_keys.Set("n_step", kFullKey);
    const auto make_replay = [&] {
        return rl::CreateReplayBuffer(config, MakeEnvSpec(), 1, torch::kCPU, false, 1);
    };

    if (n_step > 0) {
        CHECK(make_replay() != nullptr);
    } else {
        CHECK_THROWS_WITH(make_replay(), Catch::Matchers::ContainsSubstring(kFullKey)
            && Catch::Matchers::ContainsSubstring("value=" + std::to_string(n_step))
            && Catch::Matchers::ContainsSubstring(">= 1"));
    }
}


// ======================================================
// PrefetchingReplayBuffer
// ======================================================

TEST_CASE("PrefetchingReplayBuffer consumes a failed delayed Push once", "[rfd0206][prefetch_push]")
{
    const bool prune_on_sample = GENERATE(false, true);
    CAPTURE(prune_on_sample);
    auto buffer = MakeBuffer(MakeConfig(16, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED), 1, false, 777);
    for (int64_t time = 0; time < 5; ++time) {
        PushTime(buffer, time, {}, {}, BoolValues(1, time == 0));
    }
    rl::PrefetchingReplayBuffer replay(buffer.rb, torch::kCPU);
    rl::ExperienceSamples samples;
    const std::array gammas{buffer.config.gamma};
    replay.Sample(samples, 1, 0.0f, gammas);
    replay.Push(rl::BatchExperience{}, {});

    const auto wait_for_push = [&] { replay.UpdatePriorities({}, {}); };
    const auto prune_push = [&] {
        // 2 回目の Sample は、失敗した Push の後ろに投入された先読みを待つ。
        replay.Sample(samples, 1, 0.0f, gammas);
        replay.Sample(samples, 1, 0.0f, gammas);
    };

    if (prune_on_sample) {
        CHECK_THROWS_WITH(prune_push(), Catch::Matchers::ContainsSubstring("Replay Push gammas count=0"));
    } else {
        CHECK_THROWS_WITH(wait_for_push(), Catch::Matchers::ContainsSubstring("Replay Push gammas count=0"));
    }
    CHECK_NOTHROW(replay.Size());
    CHECK_NOTHROW(wait_for_push());
    CHECK_NOTHROW(replay.Sample(samples, 1, 0.0f, gammas));
}

TEST_CASE("PrefetchingReplayBuffer samples deterministically on CPU", "[replay_buffer][prefetch]")
{
    auto MakePrefetchingBuffer = [] {
        auto buffer = MakeBuffer(MakeConfig(32, 1, 0.99f, 1, rl::ReplaySamplerType::PRIORITIZED), 2, false, 777);
        for (int64_t t = 0; t < 10; ++t) {
            PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(buffer.num_envs, true) : BoolValues(buffer.num_envs, false));
        }
        return std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb, torch::kCPU);
    };

    auto CollectIndices = [](const std::shared_ptr<rl::ReplayBuffer>& rb) {
        std::vector<int64_t> out;
        for (int i = 0; i < 4; ++i) {
            rl::ExperienceSamples samples;
            rb->Sample(samples, 4, 0.4f, std::array{0.99f});
            RequireShape(samples.replay_item_keys, { 4 });
            RequireShape(samples.actions, { 4 });
            CHECK(samples.actions.device().is_cpu());

            auto indices = TensorToInt64Vector(samples.replay_item_keys);
            out.insert(out.end(), indices.begin(), indices.end());
            rb->UpdatePriorities(indices, std::vector<float>(indices.size(), 1.0f + static_cast<float>(i)));
        }
        return out;
    };

    auto lhs = CollectIndices(MakePrefetchingBuffer());
    auto rhs = CollectIndices(MakePrefetchingBuffer());

    CHECK(lhs == rhs);
}

TEST_CASE("PrefetchingReplayBuffer forwards ReplayBuffer accessors on CPU", "[replay_buffer][prefetch]")
{
    auto inner_state = std::make_shared<BlockingReplayBuffer>();
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    rb.Push(rl::BatchExperience{}, std::array{0.99f});
    CHECK(inner_state->PushCount() == 1);
    CHECK(rb.Size() == inner_state->size_value);

    auto scalar = rb.GetScalar(rl::ReplayBuffer::PER_TOTAL);
    REQUIRE(scalar.has_value());
    CHECK(*scalar == Catch::Approx(inner_state->scalar_value));

    auto tensor = rb.GetTensor(rl::ReplayBuffer::PER_VALUES);
    REQUIRE(tensor.has_value());
    RequireFlatApprox(*tensor, { 2.0f });

    auto tensor_vector = rb.GetTensorVector(rl::ReplayBuffer::PER_VALUES);
    REQUIRE(tensor_vector.has_value());
    REQUIRE(tensor_vector->size() == 1);
    RequireFlatApprox((*tensor_vector)[0], { 2.0f });
}

TEST_CASE("PrefetchingReplayBuffer forwards the complete priority update result", "[replay_buffer][prefetch][priority_update]")
{
    auto inner_state = std::make_shared<BlockingReplayBuffer>();
    inner_state->priority_update_result = {
        .applied_count = 5,
        .stale_count = 2,
        .actor_learner_pair_count = 3,
        .actor_learner_positive_pair_ratio = 0.75f,
        .actor_learner_ratio_median = 1.25f,
        .actor_learner_log_ratio_mean = -0.5f,
        .actor_learner_spearman = 0.6f,
    };
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    const auto result = rb.UpdatePriorities({ 1, 2 }, { 0.5f, 1.5f });

    CHECK(result.applied_count == 5);
    CHECK(result.stale_count == 2);
    CHECK(result.actor_learner_pair_count == 3);
    CHECK(result.actor_learner_positive_pair_ratio == Catch::Approx(0.75f));
    CHECK(result.actor_learner_ratio_median == Catch::Approx(1.25f));
    CHECK(result.actor_learner_log_ratio_mean == Catch::Approx(-0.5f));
    CHECK(result.actor_learner_spearman == Catch::Approx(0.6f));
}

TEST_CASE("PrefetchingReplayBuffer waits for in-flight sample before priority update", "[replay_buffer][prefetch][thread]")
{
    auto inner_state = std::make_shared<BlockingReplayBuffer>();
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    rl::ExperienceSamples samples;
    rb.Sample(samples, 1, 0.0f, std::array{0.99f});
    CHECK(TensorToInt64Vector(samples.replay_item_keys) == std::vector<int64_t>{ 1 });

    inner_state->WaitForSecondSampleStarted();

    std::thread updater([&] {
        rb.UpdatePriorities({ 0 }, { 1.0f });
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(inner_state->UpdateCount() == 0);

    inner_state->ReleaseSecondSample();
    updater.join();

    CHECK(inner_state->UpdateCount() == 1);
    CHECK_FALSE(inner_state->UpdateWasCalledBeforeSecondSampleFinished());
}

TEST_CASE("PrefetchingReplayBuffer waits for cold sample before push", "[replay_buffer][prefetch][thread]")
{
    const bool block_first_sample = true;
    const bool block_second_sample = false;
    auto inner_state = std::make_shared<BlockingReplayBuffer>(block_first_sample, block_second_sample);
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    rl::ExperienceSamples samples;
    std::thread sampler([&] {
        rb.Sample(samples, 1, 0.0f, std::array{0.99f});
    });

    inner_state->WaitForFirstSampleStarted();

    std::thread pusher([&] {
        rb.Push(rl::BatchExperience{}, std::array{0.99f});
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(inner_state->PushCount() == 0);

    inner_state->ReleaseFirstSample();
    sampler.join();
    pusher.join();

    CHECK(TensorToInt64Vector(samples.replay_item_keys) == std::vector<int64_t>{ 1 });
    REQUIRE(inner_state->WaitForPushCount(1, std::chrono::milliseconds(1000)));
    CHECK(inner_state->PushCount() == 1);
    CHECK_FALSE(inner_state->PushWasCalledBeforeFirstSampleFinished());
}

TEST_CASE("PrefetchingReplayBuffer owns gammas across worker boundaries", "[rfd0121][replay_buffer][prefetch][rb_gamma_ownership]")
{
    auto inner = std::make_shared<BlockingReplayBuffer>();
    rl::PrefetchingReplayBuffer rb(inner, torch::kCPU);
    rl::ExperienceSamples samples;
    std::array sample_gammas{0.75f};
    rb.Sample(samples, 1, 0.0f, sample_gammas);
    inner->WaitForSecondSampleStarted();

    // workerを止めた間に元の配列を変え、投入時の値が使われることを確かめる。
    sample_gammas[0] = 0.125f;
    std::array push_gammas{0.5f};
    rb.Push(rl::BatchExperience{}, push_gammas);
    push_gammas[0] = 0.25f;
    inner->ReleaseSecondSample();
    rb.Sample(samples, 1, 0.0f, std::array{0.9f});
    inner->WaitForPushCount(1);
    CHECK(inner->GetSampledGammas(2) == std::vector<float>{0.75f});
    CHECK(inner->GetLastPushedGammas() == std::vector<float>{0.5f});
}

TEST_CASE("PrefetchingReplayBuffer delays armed push on worker FIFO", "[replay_buffer][prefetch][thread]")
{
    auto inner_state = std::make_shared<BlockingReplayBuffer>();
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    rl::ExperienceSamples samples;
    rb.Sample(samples, 1, 0.0f, std::array{0.99f});
    CHECK(TensorToInt64Vector(samples.replay_item_keys) == std::vector<int64_t>{ 1 });

    inner_state->WaitForSecondSampleStarted();

    std::atomic<bool> push_returned = false;
    std::thread pusher([&] {
        rb.Push(rl::BatchExperience{}, std::array{0.99f});
        push_returned = true;
    });

    const bool returned_before_release = WaitForFlag(push_returned, std::chrono::milliseconds(1000));
    if (!returned_before_release) {
        inner_state->ReleaseSecondSample();
    }
    pusher.join();
    REQUIRE(returned_before_release);
    CHECK(inner_state->PushCount() == 0);

    inner_state->ReleaseSecondSample();

    rl::ExperienceSamples second_samples;
    rb.Sample(second_samples, 1, 0.0f, std::array{0.99f});
    CHECK(TensorToInt64Vector(second_samples.replay_item_keys) == std::vector<int64_t>{ 2 });
    inner_state->WaitForSampleCount(3);

    CHECK(inner_state->PushCount() == 1);
    CHECK_FALSE(inner_state->PushWasCalledBeforeSecondSampleFinished());
    CHECK(inner_state->PushCountAtSampleStart(3) == 1);
}

TEST_CASE("PrefetchingReplayBuffer settles FIFO work before a unique probe without consuming the prefetched batch", "[replay_buffer][probe][prefetch]")
{
    const bool history = GENERATE(false, true);
    auto inner_state = std::make_shared<BlockingReplayBuffer>();
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    rl::ExperienceSamples first_samples;
    rb.Sample(first_samples, 1, 0.0f, std::array{0.99f});
    CHECK(TensorToInt64Vector(first_samples.replay_item_keys) == std::vector<int64_t>{ 1 });
    inner_state->WaitForSecondSampleStarted();

    std::thread pusher([&] { rb.Push(rl::BatchExperience{}, std::array{0.99f}); });
    pusher.join();
    CHECK(inner_state->PushCount() == 0);

    rl::ExperienceSamples probe_samples;
    std::atomic<bool> probe_ok = false;
    anet::RandomGenerator probe_random(2802);
    std::thread probe([&] {
        if (history) {
            const auto result = rb.ProbeSamplingHistory(rl::SamplingHistoryProbeRequest{ .unsampled_batch_size = 1 }, &probe_random, std::array{0.99f});
            probe_ok = result.unsampled.has_value();
            if (result.unsampled) probe_samples = *result.unsampled;
        } else probe_ok = rb.SampleUniqueUniform(probe_samples, 1, probe_random, std::array{0.99f});
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(inner_state->UniqueSampleCount() == 0);

    inner_state->ReleaseSecondSample();
    probe.join();
    CHECK(probe_ok.load());
    CHECK(inner_state->PushCountAtUniqueSample() == 1);
    CHECK(TensorToInt64Vector(probe_samples.replay_item_keys) == std::vector<int64_t>{ 101 });

    rl::ExperienceSamples second_samples;
    rb.Sample(second_samples, 1, 0.0f, std::array{0.99f});
    CHECK(TensorToInt64Vector(second_samples.replay_item_keys) == std::vector<int64_t>{ 2 });
}

TEST_CASE("PrefetchingReplayBuffer keeps shallow armed push alive after caller scope", "[replay_buffer][prefetch][thread]")
{
    auto inner_state = std::make_shared<BlockingReplayBuffer>();
    rl::PrefetchingReplayBuffer rb(inner_state, torch::kCPU);

    rl::ExperienceSamples samples;
    rb.Sample(samples, 1, 0.0f, std::array{0.99f});
    CHECK(TensorToInt64Vector(samples.replay_item_keys) == std::vector<int64_t>{ 1 });

    inner_state->WaitForSecondSampleStarted();

    std::atomic<bool> push_returned = false;
    {
        auto batch = MakeBatch(
            { 1.0f },
            { 2.0f },
            { 3.0f },
            { false },
            { false },
            { false });

        std::thread pusher([&] {
            rb.Push(batch, std::array{0.99f});
            push_returned = true;
        });

        const bool returned_before_release = WaitForFlag(push_returned, std::chrono::milliseconds(1000));
        if (!returned_before_release) {
            inner_state->ReleaseSecondSample();
        }
        pusher.join();
        REQUIRE(returned_before_release);
    }

    CHECK(inner_state->PushCount() == 0);

    inner_state->ReleaseSecondSample();
    rb.UpdatePriorities({}, {});
    inner_state->WaitForPushCount(1);

    RequireFlatApprox(inner_state->LastPushedReward(), { 3.0f });
    RequireFlatApprox(inner_state->LastPushedStateObs(), { 1.0f });
}


// ======================================================
// n-step とフレーム履歴
// ======================================================

TEST_CASE("ReplayBuffer computes n-step returns independently for each env", "[replay_buffer][n_step][multi_env]")
{
    constexpr int64_t num_envs = 2;
    constexpr int n_step = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(40, n_step, gamma), num_envs);

    for (int64_t t = 0; t <= 3; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 2);

    for (int64_t env = 0; env < num_envs; ++env) {
        auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, env, 0));
        RequireSampleMeta(samples, IndexOf(buffer, env, 0), DiscountedReturn(env, 0, n_step, gamma), false, n_step);
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { StateValue(env, 0) });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { StateValue(env, 3) });
    }
}

TEST_CASE("ReplayBuffer unroll samples aligned future transition fields", "[replay_buffer][unroll][n_step]")
{
    constexpr int64_t num_envs = 1;
    constexpr int n_step = 2;
    constexpr int unroll_steps = 3;
    constexpr float gamma = 0.5f;

    auto config = MakeConfig(40, n_step, gamma);
    config.muzero.unroll_steps = unroll_steps;
    auto buffer = MakeBuffer(config, num_envs);

    for (int64_t t = 0; t <= 6; ++t) {
        PushTimeWithActionInfo(
            buffer,
            t,
            anet::TensorDict(kPolicyInfoKey, FloatColumn(PolicyInfoValues(num_envs, t))),
            t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 3);

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 1));
    RequireSampleIndex(samples, IndexOf(buffer, 0, 1));

    RequireShape(samples.actions, { 1, unroll_steps });
    RequireShape(samples.target_returns, { 1, unroll_steps });
    RequireShape(samples.next_state.terminals, { 1, unroll_steps });
    RequireShape(samples.n_steps, { 1 });
    RequireShape(samples.info.At(kPolicyInfoKey), { 1, unroll_steps, 1 });

    RequireFlatApprox(samples.actions, { 0.0f, 0.0f, 0.0f });
    RequireFlatApprox(samples.target_returns, {
        DiscountedReturn(0, 1, n_step, gamma),
        DiscountedReturn(0, 2, n_step, gamma),
        DiscountedReturn(0, 3, n_step, gamma)
    });
    RequireFlatApprox(samples.next_state.terminals, { 0.0f, 0.0f, 0.0f });
    RequireFlatApprox(samples.info.At(kPolicyInfoKey), {
        PolicyInfoValue(0, 1),
        PolicyInfoValue(0, 2),
        PolicyInfoValue(0, 3)
    });
    REQUIRE(samples.n_steps[0].item<int64_t>() == n_step);
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], { StateValue(0, 1) });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { StateValue(0, 3) });
}

TEST_CASE("ReplayBuffer flushes n-step returns at done terminals", "[replay_buffer][n_step][done][multi_env]")
{
    constexpr int64_t num_envs = 2;
    constexpr int n_step = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(40, n_step, gamma), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1, BoolValues(num_envs, true));
    PushTime(buffer, 2, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 3);
    PushTime(buffer, 4);

    REQUIRE(buffer.rb->Size() == 4);

    for (int64_t env = 0; env < num_envs; ++env) {
        auto first = SampleOnlyIndex(buffer, IndexOf(buffer, env, 0));
        RequireSampleMeta(
            first,
            IndexOf(buffer, env, 0),
            RewardValue(env, 0) + gamma * RewardValue(env, 1),
            true,
            2);

        auto terminal = SampleOnlyIndex(buffer, IndexOf(buffer, env, 1));
        RequireSampleMeta(terminal, IndexOf(buffer, env, 1), RewardValue(env, 1), true, 1);
    }
}

TEST_CASE("ReplayBuffer rejects a first push without episode_start before writing",
    "[replay_buffer][frame_stack][history_start][contract]")
{
    constexpr int64_t num_envs = 1;
    auto buffer = MakeBuffer(MakeConfig(8), num_envs);

    // 契約違反はstorageへ触る前に検出し、同じlogical indexへ正しい入力を再試行できる。
    CHECK_THROWS_WITH(
        PushTime(buffer, 0),
        Catch::Matchers::ContainsSubstring("ReplayBuffer::Push episode_start mismatch")
            && Catch::Matchers::ContainsSubstring("lane=0")
            && Catch::Matchers::ContainsSubstring("logical_index=0")
            && Catch::Matchers::ContainsSubstring("expected=1")
            && Catch::Matchers::ContainsSubstring("actual=0"));
    CHECK(buffer.rb->Size() == 0);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1);
    CHECK(buffer.rb->Size() == 1);
}

TEST_CASE("ReplayBuffer frame stacking keeps pre-terminal frames with n-step done flush", "[replay_buffer][frame_stack][n_step][done]")
{
    constexpr int64_t num_envs = 1;
    constexpr int n_step = 3;
    constexpr int stack_count = 4;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(20, n_step, gamma, stack_count), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);
    PushTime(buffer, 3);
    PushTime(buffer, 4);
    PushTime(buffer, 5, BoolValues(num_envs, true));
    PushTime(buffer, 6, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 7);
    PushTime(buffer, 8);

    REQUIRE(buffer.rb->Size() == 6);

    auto bootstrap = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 2));
    RequireSampleMeta(bootstrap, IndexOf(buffer, 0, 2), DiscountedReturn(0, 2, n_step, gamma), false, n_step);
    RequireFlatApprox(bootstrap.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 2),
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5)
    });

    auto terminal = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 5));
    RequireSampleMeta(terminal, IndexOf(buffer, 0, 5), RewardValue(0, 5), true, 1);
    RequireFlatApprox(terminal.obs.At(kVectorKey)[0], {
        StateValue(0, 2),
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5)
    });
}

TEST_CASE("ReplayBuffer frame stacking keeps truncated n-step boundary aligned", "[replay_buffer][frame_stack][n_step][truncated]")
{
    constexpr int64_t num_envs = 1;
    constexpr int n_step = 3;
    constexpr int stack_count = 4;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(20, n_step, gamma, stack_count), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1);
    PushTime(buffer, 2);
    PushTime(buffer, 3);
    PushTime(buffer, 4);
    PushTime(
        buffer,
        5,
        BoolValues(num_envs, false),
        BoolValues(num_envs, true),
        BoolValues(num_envs, false),
        TerminalStateValues(num_envs, 5));
    PushTime(buffer, 6, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 7);

    REQUIRE(buffer.rb->Size() == 6);

    auto bootstrap = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 2));
    RequireSampleMeta(bootstrap, IndexOf(buffer, 0, 2), DiscountedReturn(0, 2, n_step, gamma), false, n_step);
    RequireFlatApprox(bootstrap.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 2),
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5)
    });

    auto truncated = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 5));
    RequireSampleMeta(truncated, IndexOf(buffer, 0, 5), RewardValue(0, 5), false, 1);
    RequireFlatApprox(truncated.obs.At(kVectorKey)[0], {
        StateValue(0, 2),
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5)
    });
    RequireFlatApprox(truncated.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5),
        TerminalStateValue(0, 5)
    });
}

TEST_CASE("ReplayBuffer frame stacking and n-step next_obs survive ring wrap",
    "[replay_buffer][frame_stack][history_start][n_step][wrap]")
{
    constexpr int64_t num_envs = 1;
    constexpr int64_t capacity = 8;
    constexpr int n_step = 2;
    constexpr int stack_count = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(capacity, n_step, gamma, stack_count), num_envs);

    for (int64_t t = 0; t <= 10; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));
    RequireSampleMeta(
        samples,
        IndexOf(buffer, 0, 0),
        RewardValue(0, 8) + gamma * RewardValue(0, 9),
        false,
        n_step);
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], {
        StateValue(0, 6),
        StateValue(0, 7),
        StateValue(0, 8)
    });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 8),
        StateValue(0, 9),
        StateValue(0, 10)
    });
}

TEST_CASE("ReplayBuffer excludes wrapped samples whose frame stack would read overwritten frames", "[replay_buffer][frame_stack][wrap][sampleability]")
{
    constexpr int64_t num_envs = 1;
    constexpr int64_t capacity = 8;
    constexpr int n_step = 2;
    constexpr int stack_count = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(capacity, n_step, gamma, stack_count), num_envs);

    for (int64_t t = 0; t <= 10; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 4);

    auto state = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::STATE_OBS));
    RequireShape(state, { 4, 1 });
    RequireFlatApproxUnordered(state, {
        StateValue(0, 5),
        StateValue(0, 6),
        StateValue(0, 7),
        StateValue(0, 8)
    });

    auto oldest_safe = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 5));
    RequireSampleMeta(
        oldest_safe,
        IndexOf(buffer, 0, 5),
        RewardValue(0, 5) + gamma * RewardValue(0, 6),
        false,
        n_step);
    RequireFlatApprox(oldest_safe.obs.At(kVectorKey)[0], {
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5)
    });
    RequireFlatApprox(oldest_safe.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 5),
        StateValue(0, 6),
        StateValue(0, 7)
    });
}

TEST_CASE("ReplayBuffer keeps wrapped oldest samples sampleable when frame stack is disabled", "[replay_buffer][wrap][sampleability]")
{
    constexpr int64_t num_envs = 1;
    constexpr int64_t capacity = 8;
    constexpr int n_step = 2;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(capacity, n_step, gamma), num_envs);

    for (int64_t t = 0; t <= 10; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 6);

    auto oldest = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 3));
    RequireSampleMeta(
        oldest,
        IndexOf(buffer, 0, 3),
        RewardValue(0, 3) + gamma * RewardValue(0, 4),
        false,
        n_step);
    RequireFlatApprox(oldest.obs.At(kVectorKey)[0], { StateValue(0, 3) });
    RequireFlatApprox(oldest.next_state.next_obs.At(kVectorKey)[0], { StateValue(0, 5) });
}

TEST_CASE("ReplayBuffer PER samples only safe wrapped frame-stack indices", "[replay_buffer][per][frame_stack][wrap][sampleability]")
{
    constexpr int64_t num_envs = 1;
    constexpr int64_t capacity = 8;
    constexpr int n_step = 2;
    constexpr int stack_count = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(capacity, n_step, gamma, stack_count), num_envs, false, 777);

    for (int64_t t = 0; t <= 10; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    rl::ExperienceSamples all_samples;
    buffer.rb->Sample(all_samples, buffer.rb->Size(), 0.4f, std::array{buffer.config.gamma});
    auto all_item_keys = TensorToInt64Vector(all_samples.replay_item_keys);
    buffer.rb->UpdatePriorities(all_item_keys, std::vector<float>(all_item_keys.size(), 0.0f));
    REQUIRE(all_item_keys.size() >= 2);
    buffer.rb->UpdatePriorities({ all_item_keys[0], all_item_keys[1] }, { 10.0f, 10.0f });

    for (int attempt = 0; attempt < 16; ++attempt) {
        rl::ExperienceSamples samples;
        buffer.rb->Sample(samples, 1, 0.4f, std::array{buffer.config.gamma});
        RequireShape(samples.replay_item_keys, { 1 });
        RequireSlotsIn(samples.replay_item_keys, buffer.capacity_per_env * buffer.num_envs, {
            IndexOf(buffer, 0, 5),
            IndexOf(buffer, 0, 6),
            IndexOf(buffer, 0, 7),
            IndexOf(buffer, 0, 0)
        });
    }
}

TEST_CASE("ReplayBuffer wrapped sampleability honors both frame stack and unroll horizons", "[replay_buffer][frame_stack][wrap][unroll][sampleability]")
{
    constexpr int64_t num_envs = 1;
    constexpr int64_t capacity = 10;
    constexpr int n_step = 2;
    constexpr int stack_count = 3;
    constexpr int unroll_steps = 2;
    constexpr float gamma = 0.5f;

    auto config = MakeConfig(capacity, n_step, gamma, stack_count);
    config.muzero.unroll_steps = unroll_steps;
    auto buffer = MakeBuffer(config, num_envs);

    for (int64_t t = 0; t <= 12; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(num_envs, true) : BoolValues(num_envs, false));
    }

    REQUIRE(buffer.rb->Size() == 5);

    auto state = RequireSingleTensorVector(buffer.rb->GetTensorVector(rl::ReplayBuffer::STATE_OBS));
    RequireShape(state, { 5, 1 });
    RequireFlatApproxUnordered(state, {
        StateValue(0, 5),
        StateValue(0, 6),
        StateValue(0, 7),
        StateValue(0, 8),
        StateValue(0, 9)
    });

    auto oldest_safe = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 5));
    RequireSampleIndex(oldest_safe, IndexOf(buffer, 0, 5));
    RequireShape(oldest_safe.actions, { 1, unroll_steps });
    RequireShape(oldest_safe.target_returns, { 1, unroll_steps });
    RequireShape(oldest_safe.next_state.terminals, { 1, unroll_steps });
    RequireFlatApprox(oldest_safe.target_returns, {
        RewardValue(0, 5) + gamma * RewardValue(0, 6),
        RewardValue(0, 6) + gamma * RewardValue(0, 7)
    });
    RequireFlatApprox(oldest_safe.next_state.terminals, { 0.0f, 0.0f });
    RequireFlatApprox(oldest_safe.obs.At(kVectorKey)[0], {
        StateValue(0, 3),
        StateValue(0, 4),
        StateValue(0, 5)
    });
    RequireFlatApprox(oldest_safe.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 5),
        StateValue(0, 6),
        StateValue(0, 7)
    });
}

TEST_CASE("ReplayBuffer treats truncated transitions as bootstrapable n-step boundaries", "[replay_buffer][n_step][truncated][multi_env]")
{
    constexpr int64_t num_envs = 2;
    constexpr int n_step = 3;
    constexpr float gamma = 0.5f;

    auto buffer = MakeBuffer(MakeConfig(40, n_step, gamma), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(
        buffer,
        1,
        BoolValues(num_envs, false),
        BoolValues(num_envs, true),
        BoolValues(num_envs, false),
        TerminalStateValues(num_envs, 1));
    PushTime(buffer, 2, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 3);
    PushTime(buffer, 4);

    REQUIRE(buffer.rb->Size() == 4);

    for (int64_t env = 0; env < num_envs; ++env) {
        auto first = SampleOnlyIndex(buffer, IndexOf(buffer, env, 0));
        RequireSampleMeta(
            first,
            IndexOf(buffer, env, 0),
            RewardValue(env, 0) + gamma * RewardValue(env, 1),
            false,
            2);
        RequireFlatApprox(first.next_state.next_obs.At(kVectorKey)[0], { TerminalStateValue(env, 1) });

        auto truncated = SampleOnlyIndex(buffer, IndexOf(buffer, env, 1));
        RequireSampleMeta(truncated, IndexOf(buffer, env, 1), RewardValue(env, 1), false, 1);
        RequireFlatApprox(truncated.next_state.next_obs.At(kVectorKey)[0], { TerminalStateValue(env, 1) });
    }
}

TEST_CASE("ReplayBuffer frame-stacked truncated next_obs keeps the truncation frame",
    "[replay_buffer][frame_stack][history_start][truncated]")
{
    constexpr int64_t num_envs = 1;
    constexpr int stack_count = 4;

    auto buffer = MakeBuffer(MakeConfig(20, 1, 0.99f, stack_count), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(
        buffer,
        1,
        BoolValues(num_envs, false),
        BoolValues(num_envs, true),
        BoolValues(num_envs, false),
        TerminalStateValues(num_envs, 1));
    PushTime(buffer, 2, {}, {}, BoolValues(num_envs, true));

    REQUIRE(buffer.rb->Size() == 2);

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 1));
    RequireSampleMeta(samples, IndexOf(buffer, 0, 1), RewardValue(0, 1), false, 1);
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], {
        StateValue(0, 0),
        StateValue(0, 0),
        StateValue(0, 0),
        StateValue(0, 1)
    });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], {
        StateValue(0, 0),
        StateValue(0, 0),
        StateValue(0, 1),
        TerminalStateValue(0, 1)
    });
}

TEST_CASE("ReplayBuffer rejects episode_start transitions that disagree with the previous end",
    "[replay_buffer][frame_stack][history_start][contract]")
{
    SECTION("missing start after an ended episode is rejected before any lane is written") {
        constexpr int64_t num_envs = 2;
        auto buffer = MakeBuffer(MakeConfig(16), num_envs);

        PushTime(buffer, 0, BoolValues(num_envs, false), {}, BoolValues(num_envs, true));
        // lane 1だけを終端にし、次のbatchではlane 0を通過後にlane 1で違反させる。
        auto next_done = BoolValues(num_envs, false);
        next_done[1] = true;
        auto ended = MakeBatch(
            StateValues(num_envs, 1), StateValues(num_envs, 2), RewardValues(num_envs, 1),
            next_done, BoolValues(num_envs, false), BoolValues(num_envs, false));
        buffer.rb->Push(ended, std::array{buffer.config.gamma});
        const int64_t size_before = buffer.rb->Size();

        CHECK_THROWS_WITH(
            PushTime(buffer, 2),
            Catch::Matchers::ContainsSubstring("lane=1")
                && Catch::Matchers::ContainsSubstring("logical_index=2")
                && Catch::Matchers::ContainsSubstring("expected=1")
                && Catch::Matchers::ContainsSubstring("actual=0"));
        CHECK(buffer.rb->Size() == size_before);

        auto starts = BoolValues(num_envs, false);
        starts[1] = true;
        PushTime(buffer, 2, {}, {}, starts);
        CHECK(buffer.rb->Size() == size_before + 2);
    }

    SECTION("start without a preceding end is rejected") {
        auto buffer = MakeBuffer(MakeConfig(8), 1);
        PushTime(buffer, 0, {}, {}, BoolValues(1, true));
        PushTime(buffer, 1);
        const int64_t size_before = buffer.rb->Size();

        CHECK_THROWS_WITH(
            PushTime(buffer, 2, {}, {}, BoolValues(1, true)),
            Catch::Matchers::ContainsSubstring("lane=0")
                && Catch::Matchers::ContainsSubstring("logical_index=2")
                && Catch::Matchers::ContainsSubstring("expected=0")
                && Catch::Matchers::ContainsSubstring("actual=1"));
        CHECK(buffer.rb->Size() == size_before);
    }
}

TEST_CASE("ReplayBuffer frame stacking pads the beginning of an episode", "[replay_buffer][frame_stack][episode_boundary]")
{
    auto buffer = MakeBuffer(MakeConfig(20, 1, 0.99f, 3), 1);

    PushTime(buffer, 0, {}, {}, BoolValues(1, true));
    PushTime(buffer, 1);

    REQUIRE(buffer.rb->Size() == 1);

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));
    RequireSampleMeta(samples, IndexOf(buffer, 0, 0), RewardValue(0, 0), false, 1);
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], { StateValue(0, 0), StateValue(0, 0), StateValue(0, 0) });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { StateValue(0, 0), StateValue(0, 0), StateValue(0, 1) });
}

TEST_CASE("ReplayBuffer frame stacking pads the initial sample for nonzero env values", "[replay_buffer][frame_stack][episode_boundary][multi_env]")
{
    constexpr int64_t num_envs = 2;

    auto buffer = MakeBuffer(MakeConfig(40, 1, 0.99f, 3), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1);

    REQUIRE(buffer.rb->Size() == num_envs);

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 1, 0));
    RequireSampleMeta(samples, IndexOf(buffer, 1, 0), RewardValue(1, 0), false, 1);
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], { StateValue(1, 0), StateValue(1, 0), StateValue(1, 0) });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { StateValue(1, 0), StateValue(1, 0), StateValue(1, 1) });
}

TEST_CASE("ReplayBuffer frame stacking does not cross done boundaries per env", "[replay_buffer][frame_stack][done][multi_env]")
{
    constexpr int64_t num_envs = 2;

    auto buffer = MakeBuffer(MakeConfig(40, 1, 0.99f, 3), num_envs);

    PushTime(buffer, 0, {}, {}, BoolValues(num_envs, true));
    PushTime(buffer, 1, { true, false });
    PushTime(buffer, 2, {}, {}, { true, false });
    PushTime(buffer, 3);

    REQUIRE(buffer.rb->Size() == 6);

    auto env0 = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 2));
    RequireSampleMeta(env0, IndexOf(buffer, 0, 2), RewardValue(0, 2), false, 1);
    RequireFlatApprox(env0.obs.At(kVectorKey)[0], { StateValue(0, 2), StateValue(0, 2), StateValue(0, 2) });
    RequireFlatApprox(env0.next_state.next_obs.At(kVectorKey)[0], { StateValue(0, 2), StateValue(0, 2), StateValue(0, 3) });

    auto env1 = SampleOnlyIndex(buffer, IndexOf(buffer, 1, 2));
    RequireSampleMeta(env1, IndexOf(buffer, 1, 2), RewardValue(1, 2), false, 1);
    RequireFlatApprox(env1.obs.At(kVectorKey)[0], { StateValue(1, 0), StateValue(1, 1), StateValue(1, 2) });
    RequireFlatApprox(env1.next_state.next_obs.At(kVectorKey)[0], { StateValue(1, 1), StateValue(1, 2), StateValue(1, 3) });
}

TEST_CASE("ReplayBuffer reports the specs of sampled observations", "[replay_buffer][perception]")
{
    const int count = GENERATE(1, 4);
    auto config = MakeConfig(20, 1, 0.99f, count);
    config.stack_mask = false;
    auto buffer = MakeBuffer(config, 1, true);
    for (int64_t step = 0; step <= count; ++step) {
        PushTime(buffer, step, {}, {}, BoolValues(1, step == 0), {}, true);
    }

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, count - 1));
    const auto& specs = buffer.rb->GetSampleObsSpecs();
    REQUIRE(specs.size() == samples.obs.size());
    CHECK(specs.at(kVectorKey).has_stack_axis == (count > 1));
    CHECK_FALSE(specs.at(kMaskKey).has_stack_axis);
    if (count > 1) CHECK(specs.at(kVectorKey).shape.front() == count);
    for (const auto& [key, tensor] : samples.obs) {
        CAPTURE(key);
        CHECK(specs.at(key).shape == tensor.sizes().slice(1).vec());
        CHECK(specs.at(key).dtype == tensor.scalar_type());
    }
}

TEST_CASE("ReplayBuffer stack_keys leaves non-stacked observations at latest frame", "[replay_buffer][frame_stack][stack_keys]")
{
    auto config = MakeConfig(20, 1, 0.99f, 3);
    config.stack_mask = false;
    auto buffer = MakeBuffer(config, 1, true);

    for (int64_t t = 0; t <= 3; ++t) {
        PushTime(buffer, t, {}, {}, t == 0 ? BoolValues(1, true) : BoolValues(1, false), {}, true);
    }

    REQUIRE(buffer.rb->Size() == 3);

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 2));
    RequireSampleMeta(samples, IndexOf(buffer, 0, 2), RewardValue(0, 2), false, 1);

    RequireFlatApprox(samples.obs.At(kVectorKey)[0], { StateValue(0, 0), StateValue(0, 1), StateValue(0, 2) });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { StateValue(0, 1), StateValue(0, 2), StateValue(0, 3) });

    RequireShape(samples.obs.At(kMaskKey), { 1, 2 });
    RequireShape(samples.next_state.next_obs.At(kMaskKey), { 1, 2 });
    RequireFlatApprox(samples.obs.At(kMaskKey)[0], { StateValue(0, 2), StateValue(0, 2) + 0.25f });
    RequireFlatApprox(samples.next_state.next_obs.At(kMaskKey)[0], { StateValue(0, 3), StateValue(0, 3) + 0.25f });
}

TEST_CASE("ReplayBuffer preserves history at the first capacity boundary",
    "[replay_buffer][frame_stack][history_start][capacity_boundary]")
{
    const int pushed = GENERATE(7, 8, 9);
    CAPTURE(pushed);
    auto buffer = MakeBuffer(MakeConfig(8, 1, 0.5f, 4, rl::ReplaySamplerType::UNIFORM), 1, false, 78001);
    for (int step = 0; step < pushed; ++step) {
        PushTime(buffer, step, {}, {}, BoolValues(1, step == 0));
    }

    const int64_t expected_size = pushed < 9 ? pushed - 1 : 4;
    REQUIRE(buffer.rb->Size() == expected_size);
    anet::RandomGenerator random(78002);
    rl::ExperienceSamples samples;
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, expected_size, random, std::array{buffer.config.gamma}));
    const auto keys = TensorToInt64Vector(samples.replay_item_keys);

    if (pushed < 9) {
        const auto first = std::find(keys.begin(), keys.end(), int64_t{ 8 });
        REQUIRE(first != keys.end());
        const auto row = static_cast<int64_t>(std::distance(keys.begin(), first));
        RequireFlatApprox(samples.obs.At(kVectorKey)[row], { 0.0f, 0.0f, 0.0f, 0.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[row], { 0.0f, 0.0f, 0.0f, 1.0f });
    } else {
        CHECK(std::ranges::find(keys, int64_t{ 8 }) == keys.end());
        const auto oldest = std::find(keys.begin(), keys.end(), int64_t{ 12 });
        REQUIRE(oldest != keys.end());
        const auto row = static_cast<int64_t>(std::distance(keys.begin(), oldest));
        RequireFlatApprox(samples.obs.At(kVectorKey)[row], { 1.0f, 2.0f, 3.0f, 4.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[row], { 2.0f, 3.0f, 4.0f, 5.0f });
    }
}

TEST_CASE("ReplayBuffer preserves history around first capacity when a dummy shifts writes",
    "[replay_buffer][frame_stack][history_start][capacity_boundary][dummy]")
{
    const int pushed = GENERATE(6, 7, 8);
    CAPTURE(pushed);
    auto buffer = MakeBuffer(MakeConfig(8, 1, 0.5f, 4, rl::ReplaySamplerType::UNIFORM), 1, false, 78003);

    // step 1のtruncationがslot 2へdummyを書くため、7回の入力で容量8に到達する。
    for (int step = 0; step < pushed; ++step) {
        if (step == 1) {
            PushTime(buffer, step, {}, BoolValues(1, true), BoolValues(1, false),
                TerminalStateValues(1, step));
        } else {
            PushTime(buffer, step, {}, {}, BoolValues(1, step == 0 || step == 2));
        }
    }

    // dummyの次の実観測はslot 3にあり、容量到達前後でも履歴開始を維持する。
    // wrap直後は既存history marginがslot 3を除外するため、次のsampleable slotで同じ履歴を見る。
    const int64_t physical_idx = pushed < 8 ? 3 : 4;
    const int64_t input_step = pushed < 8 ? 2 : 3;
    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, physical_idx));
    RequireSampleMeta(
        samples, IndexOf(buffer, 0, physical_idx), RewardValue(0, input_step), false, 1);
    if (pushed < 8) {
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 2.0f, 2.0f, 2.0f, 2.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { 2.0f, 2.0f, 2.0f, 3.0f });
    } else {
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 2.0f, 2.0f, 2.0f, 3.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { 2.0f, 2.0f, 3.0f, 4.0f });
    }
}

TEST_CASE("ReplayBuffer n-step two bootstrap history does not depend on pending metadata",
    "[replay_buffer][frame_stack][history_start][pending_metadata]")
{
    const int stack_count = GENERATE(2, 3);
    CAPTURE(stack_count);
    auto buffer = MakeBuffer(MakeConfig(16, 2, 0.5f, stack_count), 1);
    for (int step = 0; step <= 2; ++step) {
        PushTime(buffer, step, {}, {}, BoolValues(1, step == 0));
    }

    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));
    REQUIRE(samples.n_steps.item<int64_t>() == 2);
    REQUIRE_FALSE(samples.next_state.terminals.item<bool>());
    if (stack_count == 2) {
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 0.0f, 0.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { 1.0f, 2.0f });
    } else {
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 0.0f, 0.0f, 0.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { 0.0f, 1.0f, 2.0f });
    }
}

TEST_CASE("ReplayBuffer ignores previous-generation normal and dummy metadata in bootstrap history",
    "[replay_buffer][frame_stack][history_start][wrapped_metadata]")
{
    const bool old_slot_is_dummy = GENERATE(false, true);
    CAPTURE(old_slot_is_dummy);
    auto buffer = MakeBuffer(MakeConfig(8, 3, 0.5f, 4), 1);
    for (int step = 0; step < 12; ++step) {
        if (old_slot_is_dummy && step == 2) {
            PushTime(buffer, step, BoolValues(1, false), BoolValues(1, true), BoolValues(1, false),
                TerminalStateValues(1, step));
        } else {
            PushTime(buffer, step, {}, {}, BoolValues(1, step == 0 || (old_slot_is_dummy && step == 3)));
        }
    }

    const int64_t physical_idx = old_slot_is_dummy ? 1 : 0;
    auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, physical_idx));
    REQUIRE(samples.n_steps.item<int64_t>() == 3);
    REQUIRE_FALSE(samples.next_state.terminals.item<bool>());
    RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 5.0f, 6.0f, 7.0f, 8.0f });
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { 8.0f, 9.0f, 10.0f, 11.0f });
}

TEST_CASE("ReplayBuffer accepts one-step done and truncated episodes with independent history starts",
    "[replay_buffer][frame_stack][history_start][single_step_episode]")
{
    SECTION("done") {
        auto buffer = MakeBuffer(MakeConfig(12, 1, 0.5f, 4), 1);
        PushTime(buffer, 0, BoolValues(1, true), {}, BoolValues(1, true));
        PushTime(buffer, 1, {}, {}, BoolValues(1, true));
        PushTime(buffer, 2);

        auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));
        RequireSampleMeta(samples, IndexOf(buffer, 0, 0), RewardValue(0, 0), true, 1);
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 0.0f, 0.0f, 0.0f, 0.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], { 1.0f, 1.0f, 1.0f, 1.0f });
    }

    SECTION("truncated") {
        auto buffer = MakeBuffer(MakeConfig(12, 1, 0.5f, 4), 1);
        PushTime(buffer, 0, {}, BoolValues(1, true), BoolValues(1, true), TerminalStateValues(1, 0));
        PushTime(buffer, 1, {}, {}, BoolValues(1, true));
        PushTime(buffer, 2);

        auto samples = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));
        RequireSampleMeta(samples, IndexOf(buffer, 0, 0), RewardValue(0, 0), false, 1);
        RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 0.0f, 0.0f, 0.0f, 0.0f });
        RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], {
            0.0f, 0.0f, 0.0f, TerminalStateValue(0, 0)
        });
    }
}

TEST_CASE("ReplayBuffer frame history is stable when later n-step metadata becomes ready",
    "[replay_buffer][frame_stack][history_start][pending_metadata]")
{
    auto buffer = MakeBuffer(MakeConfig(32, 3, 0.5f, 4), 1);
    for (int step = 0; step <= 3; ++step) {
        PushTime(buffer, step, {}, {}, BoolValues(1, step == 0));
    }
    const auto before = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));

    PushTime(buffer, 4);
    PushTime(buffer, 5);
    const auto after = SampleOnlyIndex(buffer, IndexOf(buffer, 0, 0));

    CHECK(torch::equal(before.replay_item_keys, after.replay_item_keys));
    CHECK(torch::equal(before.obs.At(kVectorKey), after.obs.At(kVectorKey)));
    CHECK(torch::equal(before.next_state.next_obs.At(kVectorKey), after.next_state.next_obs.At(kVectorKey)));
}

namespace replay_integrity_assay {

constexpr int64_t kFrameBytes = 6;
constexpr uint64_t kFixedSeed = 20260919;
constexpr float kGamma = 0.5f;

struct Transition {
    int64_t logical;
    int first;
    int last;
    bool done_episode;
};

using History = std::vector<std::vector<Transition>>;

std::array<uint8_t, kFrameBytes> Frame(int lane, int step, bool terminal_observation = false)
{
    // lane と時刻を別のバイトへ格納し、reset観測とtruncation観測を区別する。
    const auto time = static_cast<uint32_t>(step);
    return { static_cast<uint8_t>(lane), static_cast<uint8_t>(time),
        static_cast<uint8_t>(time >> 8), static_cast<uint8_t>(time >> 16),
        static_cast<uint8_t>(time >> 24), static_cast<uint8_t>(terminal_observation) };
}

float Reward(int lane, int step)
{
    return static_cast<float>((lane * 7 + step * 3) % 23 - 11) / 8.0f;
}

History MakeHistory(int lanes, int steps)
{
    // 正解は全入力履歴を保持する。ring、queue、productionの復元処理は使わない。
    constexpr std::array<int, 6> lengths{ 1, 2, 3, 4, 5, 7 };
    History history(lanes);
    for (int lane = 0; lane < lanes; ++lane) {
        int first = 0;
        int episode = lane;
        int64_t logical = 0;
        while (first < steps) {
            const int last = first + lengths[episode % lengths.size()] - 1;
            const bool done = episode % 2 == 0;
            for (int step = first; step <= last && step < steps; ++step) {
                history[lane].push_back(Transition{
                    .logical = logical++, .first = first, .last = last, .done_episode = done });
                // truncationの終端観測は独立slotを占め、後続入力の位置だけを1つ進める。
                if (step == last && !done) ++logical;
            }
            first = last + 1;
            ++episode;
        }
    }
    return history;
}

int64_t Cursor(const std::vector<Transition>& lane, int pushed)
{
    if (pushed == 0) return 0;
    const auto& tail = lane[pushed - 1];
    return tail.logical + 1 + (tail.last == pushed - 1 && !tail.done_episode ? 1 : 0);
}

int64_t Key(const Transition& row, int lane, int lanes, int capacity)
{
    // generationは初回書込みが1。時刻ではなくdummyを含む書込み位置を使う。
    return (row.logical / capacity + 1) * (lanes * capacity)
        + lane * capacity + row.logical % capacity;
}

std::set<int64_t> ExpectedKeys(const History& history, int pushed, int capacity, int stack, int n_step)
{
    // 公開契約の保持履歴と未来観測の条件を、入力レコード単位で判定する。
    std::set<int64_t> keys;
    const int lanes = static_cast<int>(history.size());
    for (int lane = 0; lane < lanes; ++lane) {
        const int64_t cursor = Cursor(history[lane], pushed);
        for (int step = 0; step < pushed; ++step) {
            const auto& row = history[lane][step];
            const int actual_n = std::min(n_step, row.last - step + 1);
            if (step + actual_n > pushed) continue;
            if (row.logical + n_step >= cursor) continue;
            if (cursor > capacity && row.logical - (stack - 1) < cursor - capacity) continue;
            keys.insert(Key(row, lane, lanes, capacity));
        }
    }
    return keys;
}

rl::BatchExperience Input(const History& history, int step)
{
    const int lanes = static_cast<int>(history.size());
    // 各Pushが独立したTensor storageを所有し、write-behind中の入力寿命も検査する。
    auto obs = torch::empty({ lanes, kFrameBytes }, torch::kUInt8);
    auto next = torch::empty_like(obs);
    std::vector<float> rewards;
    std::vector<bool> done, truncated, starts;
    for (int lane = 0; lane < lanes; ++lane) {
        const auto& row = history[lane][step];
        const bool end = step == row.last;
        const auto frame = Frame(lane, step);
        const auto next_frame = Frame(lane, step + 1, end);
        std::copy(frame.begin(), frame.end(), obs.data_ptr<uint8_t>() + lane * kFrameBytes);
        std::copy(next_frame.begin(), next_frame.end(), next.data_ptr<uint8_t>() + lane * kFrameBytes);
        rewards.push_back(Reward(lane, step));
        done.push_back(end && row.done_episode);
        truncated.push_back(end && !row.done_episode);
        starts.push_back(step == row.first);
    }
    return rl::BatchExperience(
        rl::BatchState(anet::TensorDict(kVectorKey, obs), BoolTensor(BoolValues(lanes, false)),
            BoolTensor(BoolValues(lanes, false)), BoolTensor(starts)),
        std::make_shared<rl::BatchActionInfo>(torch::zeros({ lanes }, torch::kInt64)),
        FloatVector(rewards),
        rl::BatchState(anet::TensorDict(kVectorKey, next), BoolTensor(done), BoolTensor(truncated),
            BoolTensor(BoolValues(lanes, false))));
}

void RequireFrame(const uint8_t* actual, int lane, int step, bool terminal_observation, int64_t key)
{
    // 通常はフレーム単位で比較し、不一致時だけバイトごとの期待値と実値を表示する。
    const auto expected = Frame(lane, step, terminal_observation);
    if (!std::equal(expected.begin(), expected.end(), actual)) {
        CAPTURE(key, lane, step, terminal_observation);
        for (int byte = 0; byte < kFrameBytes; ++byte) {
            CAPTURE(byte);
            REQUIRE(static_cast<int>(actual[byte]) == static_cast<int>(expected[byte]));
        }
    }
}

std::set<int64_t> Verify(const rl::ExperienceSamples& samples, const History& history,
    const std::set<int64_t>& expected_keys, int pushed, int capacity, int stack, int n_step)
{
    // Tensorはバッチごとに一度だけ連続化し、以降はCPU配列として照合する。
    const auto keys = samples.replay_item_keys.contiguous();
    const int64_t count = keys.numel();
    const auto obs = samples.obs.At(kVectorKey).contiguous();
    const auto next = samples.next_state.next_obs.At(kVectorKey).contiguous();
    const auto returns = samples.target_returns.contiguous();
    const auto lengths = samples.n_steps.contiguous();
    const auto terminals = samples.next_state.terminals.contiguous();
    const auto actions = samples.actions.contiguous();
    const std::vector<int64_t> shape = stack == 1
        ? std::vector<int64_t>{ count, kFrameBytes }
        : std::vector<int64_t>{ count, stack, kFrameBytes };
    REQUIRE(obs.sizes().vec() == shape);
    REQUIRE(next.sizes().vec() == shape);
    REQUIRE(returns.numel() == count);
    REQUIRE(lengths.numel() == count);
    REQUIRE(terminals.numel() == count);
    REQUIRE(actions.numel() == count);
    const auto* frames = obs.data_ptr<uint8_t>();
    const auto* next_frames = next.data_ptr<uint8_t>();
    const int lanes = static_cast<int>(history.size());
    std::set<int64_t> seen;
    for (int64_t i = 0; i < count; ++i) {
        const auto key = keys.data_ptr<int64_t>()[i];
        if (!expected_keys.contains(key)) {
            CAPTURE(pushed, i, key);
            FAIL("Sampled key is outside the expected snapshot.");
        }
        const auto* latest = frames + (i * stack + stack - 1) * kFrameBytes;
        const int lane = latest[0];
        const uint32_t step = static_cast<uint32_t>(latest[1])
            | (static_cast<uint32_t>(latest[2]) << 8)
            | (static_cast<uint32_t>(latest[3]) << 16)
            | (static_cast<uint32_t>(latest[4]) << 24);
        if (lane >= lanes || step >= static_cast<uint32_t>(pushed)) {
            CAPTURE(pushed, i, key, lane, step);
            FAIL("Observation identity is outside the input history.");
        }
        const auto& row = history[lane][step];
        const int first_step = static_cast<int>(step);
        const int actual_n = std::min(n_step, row.last - first_step + 1);
        const bool reaches_end = first_step + actual_n - 1 == row.last;
        const bool terminal = reaches_end && row.done_episode;
        if (key != Key(row, lane, lanes, capacity)
            || lengths.data_ptr<int64_t>()[i] != actual_n
            || terminals.data_ptr<bool>()[i] != terminal || actions.data_ptr<int64_t>()[i] != 0) {
            CAPTURE(pushed, i, key, lane, step);
            REQUIRE(key == Key(row, lane, lanes, capacity));
            REQUIRE(lengths.data_ptr<int64_t>()[i] == actual_n);
            REQUIRE(terminals.data_ptr<bool>()[i] == terminal);
            REQUIRE(actions.data_ptr<int64_t>()[i] == 0);
        }

        // 報酬は元の入力列から前向きの割引和として求める。
        double expected_return = 0.0;
        double discount = 1.0;
        for (int offset = 0; offset < actual_n; ++offset) {
            expected_return += discount * Reward(lane, first_step + offset);
            discount *= kGamma;
        }
        if (!(returns.data_ptr<float>()[i] == Catch::Approx(expected_return).margin(1.0e-6))) {
            CAPTURE(pushed, i, key, lane, step);
            REQUIRE(returns.data_ptr<float>()[i] == Catch::Approx(expected_return).margin(1.0e-6));
        }
        for (int frame = 0; frame < stack; ++frame) {
            RequireFrame(frames + (i * stack + frame) * kFrameBytes, lane,
                std::max(row.first, first_step - stack + 1 + frame), false, key);
            // true terminalのnext_obsはbootstrapに使わないため値の保証対象外。
            if (!terminal) {
                const int next_step = std::max(row.first, first_step + actual_n - stack + 1 + frame);
                RequireFrame(next_frames + (i * stack + frame) * kFrameBytes, lane, next_step,
                    reaches_end && frame == stack - 1, key);
            }
        }
        seen.insert(key);
    }
    return seen;
}

struct Counts {
    int64_t snapshots = 0;
    int64_t covered_keys = 0;
    int64_t checked_samples = 0;
};

void Run(
    int stack,
    int n_step,
    int lanes,
    int capacity,
    bool per,
    bool prefetch,
    uint64_t seed,
    Counts& counts)
{
    CAPTURE(seed, stack, n_step, lanes, capacity, per, prefetch);
    // 長時間の実行でも停止箇所を追えるよう、条件と処理境界をflushして残す。
    std::cout << "Replay integrity case: stack=" << stack << " n_step=" << n_step
        << " lanes=" << lanes << " lane_capacity=" << capacity
        << " per=" << per << " prefetch=" << prefetch << " seed=" << seed << std::endl;
    const int steps = 5 * capacity;
    const auto history = MakeHistory(lanes, steps);
    auto spec = MakeEnvSpec();
    spec.state_spec.obs_spec[kVectorKey].shape = { kFrameBytes };
    spec.state_spec.obs_spec[kVectorKey].dtype = torch::kUInt8;
    const auto config = MakeConfig(lanes * capacity, n_step, kGamma, stack,
        per ? rl::ReplaySamplerType::PRIORITIZED : rl::ReplaySamplerType::UNIFORM);
    std::shared_ptr<rl::ReplayBuffer> buffer = rl::CreateReplayBuffer(config, spec, lanes, torch::kCPU, false, seed);
    if (prefetch) buffer = std::make_shared<rl::PrefetchingReplayBuffer>(buffer, torch::kCPU);

    // 初期充填、lane 0の実slot初回wrap前後、各周回後、最終入力を検査する。
    std::set<int> checkpoints{ n_step + 1, steps };
    for (int pushed = 1; pushed <= steps; ++pushed) {
        const auto before = Cursor(history[0], pushed - 1);
        const auto after = Cursor(history[0], pushed);
        if (before / capacity != after / capacity) {
            checkpoints.insert(pushed);
            if (before < capacity) {
                checkpoints.insert(pushed - 1);
                checkpoints.insert(pushed + 1);
            }
        }
    }
    anet::RandomGenerator probe_random(seed);
    int previous_snapshot = 0;
    std::set<int64_t> previous_keys;
    for (int pushed = 1; pushed <= steps; ++pushed) {
        buffer->Push(Input(history, pushed - 1), std::array{config.gamma});
        if (!checkpoints.contains(pushed)) continue;
        CAPTURE(pushed);
        const auto expected = ExpectedKeys(history, pushed, capacity, stack, n_step);
        REQUIRE_FALSE(expected.empty());
        const int64_t batch_size = std::min<int64_t>(256, static_cast<int64_t>(expected.size()));
        std::cout << "Replay integrity snapshot: pushed=" << pushed
            << " expected=" << expected.size() << std::endl;

        // 全件probeがwrite-behindの同期境界になる。SizeだけではFIFO完了を保証しない。
        rl::ExperienceSamples samples;
        REQUIRE(buffer->SampleUniqueUniform(samples, static_cast<int64_t>(expected.size()), probe_random, std::array{config.gamma}));
        REQUIRE(buffer->Size() == static_cast<int64_t>(expected.size()));
        const auto probed = Verify(samples, history, expected, pushed, capacity, stack, n_step);
        REQUIRE(probed == expected);
        counts.checked_samples += samples.replay_item_keys.numel();

        // 先読み済み1バッチは古いsnapshotで検証し、現snapshotの被覆へ混ぜない。
        if (prefetch && previous_snapshot != 0) {
            buffer->Sample(samples, batch_size, 0.4f, std::array{config.gamma});
            Verify(samples, history, previous_keys, previous_snapshot, capacity, stack, n_step);
            counts.checked_samples += samples.replay_item_keys.numel();
        }
        auto missing = expected;
        const int64_t max_batches = (32 * static_cast<int64_t>(expected.size()) + batch_size - 1) / batch_size;
        for (int64_t batch = 0; batch < max_batches && !missing.empty(); ++batch) {
            buffer->Sample(samples, batch_size, 0.4f, std::array{config.gamma});
            const auto seen = Verify(samples, history, expected, pushed, capacity, stack, n_step);
            for (const auto key : seen) missing.erase(key);
            counts.checked_samples += samples.replay_item_keys.numel();
        }
        INFO("Uncovered keys: " << missing.size() << "; sample batch limit: " << max_batches);
        INFO("First uncovered key: " << (missing.empty() ? -1 : *missing.begin()));
        REQUIRE(missing.empty());
        ++counts.snapshots;
        counts.covered_keys += static_cast<int64_t>(expected.size());
        previous_keys = expected;
        previous_snapshot = pushed;
        std::cout << "Replay integrity snapshot complete: pushed=" << pushed << std::endl;
    }
    std::cout << "Replay integrity teardown begin" << std::endl;
    buffer.reset();
    std::cout << "Replay integrity teardown complete" << std::endl;
}

} // namespace replay_integrity_assay

TEST_CASE("ReplayBuffer pads initial frame history when the ring first becomes full",
    "[replay_buffer][frame_stack][history_start][initial_fill]")
{
    // 初回の満杯時点ではlogical 0はまだ有効だが、負の履歴に相当するslotも書込み済みになる。
    // 起動時のpaddingが末尾の新しいframeへ化けないことを、公開probe経路で検査する。
    auto buffer = MakeBuffer(MakeConfig(8, 1, 0.5f, 4, rl::ReplaySamplerType::UNIFORM),
        1, false, replay_integrity_assay::kFixedSeed);
    for (int step = 0; step < 8; ++step) {
        PushTime(buffer, step, {}, {}, BoolValues(1, step == 0));
    }
    REQUIRE(buffer.rb->Size() == 7);
    anet::RandomGenerator random(replay_integrity_assay::kFixedSeed);
    rl::ExperienceSamples samples;
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, std::array{buffer.config.gamma}));
    const auto keys = TensorToInt64Vector(samples.replay_item_keys);
    const auto first = std::find(keys.begin(), keys.end(), int64_t{ 8 });
    REQUIRE(first != keys.end());
    const auto row = static_cast<int64_t>(std::distance(keys.begin(), first));
    INFO("Initial frame stack: " << samples.obs.At(kVectorKey)[row]);
    RequireFlatApprox(samples.obs.At(kVectorKey)[row], { 0.0f, 0.0f, 0.0f, 0.0f });
}

TEST_CASE("ReplayBuffer preserves bootstrap frame history while n-step metadata is pending",
    "[replay_buffer][frame_stack][history_start][pending_metadata]")
{
    for (const int n_step : { 3, 5 }) {
        DYNAMIC_SECTION("n_step " << n_step) {
            // wrapもepisode終端もない入力で、未確定slotを境界と誤認しないことを確認する。
            auto buffer = MakeBuffer(MakeConfig(32, n_step, 0.5f, 4, rl::ReplaySamplerType::UNIFORM),
                1, false, replay_integrity_assay::kFixedSeed);
            for (int step = 0; step <= n_step; ++step) {
                PushTime(buffer, step, {}, {}, BoolValues(1, step == 0));
            }
            REQUIRE(buffer.rb->Size() == 1);
            anet::RandomGenerator random(replay_integrity_assay::kFixedSeed);
            rl::ExperienceSamples samples;
            REQUIRE(buffer.rb->SampleUniqueUniform(samples, 1, random, std::array{buffer.config.gamma}));
            REQUIRE(samples.n_steps.item<int64_t>() == n_step);
            REQUIRE_FALSE(samples.next_state.terminals.item<bool>());
            RequireFlatApprox(samples.obs.At(kVectorKey)[0], { 0.0f, 0.0f, 0.0f, 0.0f });
            INFO("Bootstrap frame stack: " << samples.next_state.next_obs.At(kVectorKey)[0]);
            RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[0], {
                static_cast<float>(n_step - 3), static_cast<float>(n_step - 2),
                static_cast<float>(n_step - 1), static_cast<float>(n_step) });
        }
    }
}

TEST_CASE("ReplayBuffer ignores previous-generation terminal metadata in bootstrap frame history",
    "[replay_buffer][frame_stack][history_start][pending_metadata][wrapped_metadata]")
{
    // 旧世代の終端slotを未確定の通常遷移で上書きし、定常的なwrap後にも検査する。
    auto buffer = MakeBuffer(MakeConfig(8, 3, 0.5f, 4, rl::ReplaySamplerType::UNIFORM),
        1, false, replay_integrity_assay::kFixedSeed);
    for (int step = 0; step < 12; ++step) {
        PushTime(buffer, step, BoolValues(1, step == 2), {}, BoolValues(1, step == 0 || step == 3));
    }
    anet::RandomGenerator random(replay_integrity_assay::kFixedSeed);
    rl::ExperienceSamples samples;
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, std::array{buffer.config.gamma}));
    const auto keys = TensorToInt64Vector(samples.replay_item_keys);
    const auto target = std::find(keys.begin(), keys.end(), int64_t{ 16 });
    REQUIRE(target != keys.end());
    const auto row = static_cast<int64_t>(std::distance(keys.begin(), target));
    REQUIRE(samples.n_steps[row].item<int64_t>() == 3);
    REQUIRE_FALSE(samples.next_state.terminals[row].item<bool>());
    RequireFlatApprox(samples.obs.At(kVectorKey)[row], { 5.0f, 6.0f, 7.0f, 8.0f });
    INFO("Bootstrap frame stack after wrap: " << samples.next_state.next_obs.At(kVectorKey)[row]);
    RequireFlatApprox(samples.next_state.next_obs.At(kVectorKey)[row], { 8.0f, 9.0f, 10.0f, 11.0f });
}

TEST_CASE("ReplayBuffer integrity assay matches independent input histories across wraps",
    "[.][integrity_assay]")
{
    // 条件を独立sectionにし、1条件の失敗後も残りを検査する。case番号で再開・再現もできる。
    int case_index = 0;
    for (const int stack : { 1, 2, 4 })
        for (const int n_step : { 1, 2, 3, 5 })
            for (const int lanes : { 1, 4, 16, 128 })
                for (const int capacity : { 17, 31 })
                    for (const bool per : { false, true })
                        for (const bool prefetch : { false, true }) {
                            const int case_number = ++case_index;
                            DYNAMIC_SECTION("case " << case_number) {
                                const auto started = std::chrono::steady_clock::now();
                                const uint64_t seed = Catch::getSeed();
                                replay_integrity_assay::Counts counts;
                                std::cout << "Replay integrity section: case=" << case_number
                                    << " seed=" << seed << std::endl;
                                replay_integrity_assay::Run(
                                    stack, n_step, lanes, capacity, per, prefetch, seed, counts);
                                const double seconds = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - started).count();
                                std::cout << "Replay integrity passed: case=" << case_number
                                    << " seed=" << seed
                                    << " snapshots=" << counts.snapshots << " covered_keys=" << counts.covered_keys
                                    << " checked_samples=" << counts.checked_samples << " seconds=" << seconds << std::endl;
                            }
                        }
}


// ======================================================
// サンプリング時の gamma
// ======================================================

TEST_CASE("RFD0101 scheduled gamma rebuilds sampled returns after the push boundary", "[rfd0101][replay_buffer]")
{
    auto config = MakeConfig(32, 3, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.needs_return_recompute = {true};
    auto buffer = MakeBuffer(config, 1);
    for (int step = 0; step < 5; ++step) {
        buffer.rb->Push(MakeBatch({float(step)}, {float(step + 1)}, {float(step + 1)},
            {false}, {false}, {step == 0}), std::array{0.5f});
    }
    anet::RandomGenerator random(101);
    rl::ExperienceSamples samples;
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, std::array{0.9f}));
    bool found = false;
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        if (samples.obs.At(kVectorKey)[row][0].item<float>() != 0.0f) continue;
        found = true;
        CHECK(samples.n_steps[row].item<int64_t>() == 3);
        CHECK(samples.target_returns[row].item<float>() == Catch::Approx(1.0f + 0.9f * (2.0f + 0.9f * 3.0f)));
    }
    REQUIRE(found);
}

TEST_CASE("RFD0101 prefetch keeps reward snapshots through wrap and episode boundaries", "[rfd0101][replay_buffer][prefetch]")
{
    const bool cuda = GENERATE(false, true);
    const bool windows = GENERATE(false, true);
    const int boundary = GENERATE(0, 1, 2);
    CAPTURE(cuda, windows, boundary);
    if (cuda && !torch::cuda::is_available()) {
        SUCCEED("CUDA is unavailable; CPU coverage remains active.");
        return;
    }
    auto config = MakeConfig(16, 3, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.needs_return_recompute = {true};
    if (windows) config.window_rule = rl::CreateSampleWindowRule(rl::SampleWindowRuleKind::DECISION, 4);
    auto buffer = MakeBuffer(config, 1);
    auto replay = std::make_shared<rl::PrefetchingReplayBuffer>(buffer.rb,
        torch::Device(cuda ? torch::kCUDA : torch::kCPU));
    bool episode_start = true;
    const auto push = [&](int step) {
        const bool ended = step % 7 == 4;
        const bool done = boundary == 1 && ended;
        const bool truncated = boundary == 2 && ended;
        anet::TensorDict info{{"decision", torch::tensor({episode_start || step % 3 == 0}, torch::kBool)}};
        replay->Push(MakeBatch({float(step)}, {float(step + 1)}, {float(step + 1)},
            {done}, {truncated}, {episode_start}, false, info), std::array{0.5f});
        episode_start = done || truncated;
    };
    for (int step = 0; step < 12; ++step) push(step);
    rl::ExperienceSamples warm;
    replay->Sample(warm, 4, 0.0f, std::array{0.5f});
    // 起動済み抽選の後に全slotを上書きし、消費側は元の報酬列だけから確定する。
    for (int step = 12; step < 36; ++step) push(step);
    rl::ExperienceSamples result;
    replay->Sample(result, 4, 0.0f, std::array{0.9f});
    REQUIRE(result.target_returns.device().is_cuda() == cuda);
    result = result.To(torch::kCPU, false);
    REQUIRE(result.sampled_rewards.defined());
    for (int64_t row = 0; row < result.actions.size(0); ++row) {
        const int start = static_cast<int>(result.obs.At(kVectorKey)[row].flatten()[-1].item<float>());
        REQUIRE(start < 12);
        const auto expected = [start](int length) {
            float value = 0;
            for (int offset = length; offset-- > 0;) value = float(start + offset + 1) + 0.9f * value;
            return value;
        };
        CHECK(result.target_returns[row].item<float>() == Catch::Approx(expected(result.n_steps[row].item<int>())));
        if (windows) {
            REQUIRE(result.sampled_window_rewards.defined());
            CHECK(result.window.returns[row].item<float>() == Catch::Approx(expected(result.window.lengths[row].item<int>())));
        }
    }
}

TEST_CASE("RFD0101 constant gamma retains saved returns without reward snapshots", "[rfd0101][replay_buffer]")
{
    auto buffer = MakeBuffer(MakeConfig(16, 3, 0.5f, 1, rl::ReplaySamplerType::UNIFORM), 1);
    for (int step = 0; step < 5; ++step) {
        buffer.rb->Push(MakeBatch({float(step)}, {float(step + 1)}, {float(step + 1)},
            {false}, {false}, {step == 0}), std::array{0.5f});
    }
    anet::RandomGenerator random(101);
    rl::ExperienceSamples samples;
    REQUIRE(buffer.rb->SampleUniqueUniform(samples, buffer.rb->Size(), random, std::array{0.9f}));
    CHECK_FALSE(samples.sampled_rewards.defined());
    CHECK_FALSE(samples.sampled_window_rewards.defined());
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const auto start = samples.obs.At(kVectorKey)[row][0].item<float>();
        const float expected = (start + 1.0f) + 0.5f * ((start + 2.0f) + 0.5f * (start + 3.0f));
        CHECK(samples.target_returns[row].item<float>() == expected);
    }
}

TEST_CASE("RFD0101 sampling-history diagnostics receive their own current gamma", "[rfd0101][replay_buffer]")
{
    auto config = MakeConfig(16, 3, 0.5f, 1, rl::ReplaySamplerType::UNIFORM);
    config.needs_return_recompute = {true};
    auto buffer = MakeBuffer(config, 1);
    for (int step = 0; step < 5; ++step) {
        buffer.rb->Push(MakeBatch({float(step)}, {float(step + 1)}, {float(step + 1)},
            {false}, {false}, {step == 0}), std::array{0.5f});
    }
    anet::RandomGenerator random(101);
    const auto result = buffer.rb->ProbeSamplingHistory({.counts = true, .unsampled_batch_size = 2}, &random, std::array{0.7f});
    REQUIRE(result.unsampled.has_value());
    const auto& samples = *result.unsampled;
    for (int64_t row = 0; row < samples.actions.size(0); ++row) {
        const auto start = samples.obs.At(kVectorKey)[row][0].item<float>();
        const float expected = (start + 1.0f) + 0.7f * ((start + 2.0f) + 0.7f * (start + 3.0f));
        CHECK(samples.target_returns[row].item<float>() == Catch::Approx(expected));
    }
}


// ======================================================
// 優先度ストアと初期優先度の構築
// ======================================================

TEST_CASE("Replay constructor requires priority store and completer together", "[rfd0122][replay_buffer][per]")
{
    // ファクトリが作らない片方だけの構成も、公開コンストラクタの境界で拒否する。
    const bool store_present = GENERATE(false, true);
    const bool completer_present = GENERATE(false, true);
    const auto config = MakeConfig(8);
    auto construct = [&] {
        return std::make_unique<rl::DefaultReplayBuffer>(config, MakeEnvSpec(), 1,
            nullptr, nullptr, nullptr,
            store_present ? std::make_shared<RecordingPriorityStore>() : nullptr, nullptr,
            completer_present ? rl::CreateInitialPriorityCompleter(config, 1, nullptr) : nullptr,
            torch::Device(torch::kCPU), false);
    };
    if (store_present != completer_present) {
        CHECK_THROWS_WITH(construct(), Catch::Matchers::ContainsSubstring("must be configured together"));
    } else {
        // 成立する2通りは、PER/uniformそれぞれの完全な構成をfactoryから作る。
        const auto complete_config = MakeConfig(8, 1, 0.99f, 1,
            store_present ? rl::ReplaySamplerType::PRIORITIZED : rl::ReplaySamplerType::UNIFORM);
        CHECK_NOTHROW(MakeBuffer(complete_config, 1));
    }
}

TEST_CASE("Replay priority scalar inventory preserves empty and populated results", "[rfd0212][replay_buffer][per]")
{
    using rb = rl::ReplayBuffer;
    const auto uniform = MakeBuffer(MakeConfig(20, 1, 0.99f, 1, rl::ReplaySamplerType::UNIFORM), 1);
    auto empty = MakeBuffer(MakeConfig(20), 1);
    auto actor_config = MakeConfig(20);
    actor_config.per.initial_priority.mode = rl::ReplayInitialPriorityMode::ACTOR_APPROX;
    auto positive = MakeBuffer(actor_config, 1, false, 777,
        std::make_unique<ConstantInitialPriorityEstimator>(1.0f));
    positive.rb->Push(MakeBatch(
        {0.0f}, {1.0f}, {1.0f}, {false}, {false}, {true}, false, {},
        rl::ReplayInitialPriorityHint(torch::ones({1, 1}))), std::array{positive.config.gamma});
    positive.rb->Push(MakeBatch(
        {1.0f}, {2.0f}, {0.0f}, {false}, {false}, {false}, false, {},
        rl::ReplayInitialPriorityHint(torch::ones({1, 1}))), std::array{positive.config.gamma});
    REQUIRE(positive.rb->Size() == 1);
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    struct Scalar {
        const char* key;
        float empty;
        float positive;
    };
    const Scalar metrics[]{
        {.key = rb::PER_TOTAL, .empty = 0.0f, .positive = 1.0f},
        {.key = rb::PER_INITIAL_MASS_RATIO, .empty = nan, .positive = 1.0f},
        {.key = rb::PER_FIXED_INITIAL_MASS_RATIO, .empty = nan, .positive = 0.0f},
        {.key = rb::PER_MAX_INITIAL_MASS_RATIO, .empty = nan, .positive = 0.0f},
        {.key = rb::PER_ACTOR_INITIAL_MASS_RATIO, .empty = nan, .positive = 1.0f},
        {.key = rb::PER_ACTOR_COMPLETION_ATTEMPT_COUNT, .empty = 0.0f, .positive = 1.0f},
        {.key = rb::PER_ACTOR_COMPLETION_SUCCESS_COUNT, .empty = 0.0f, .positive = 1.0f},
        {.key = rb::PER_ACTOR_COMPLETION_SUCCESS_RATIO, .empty = nan, .positive = 1.0f},
        {.key = rb::PER_ACTOR_TRUNCATION_FALLBACK_COUNT, .empty = 0.0f, .positive = 0.0f},
        {.key = rb::PER_ACTOR_TRUNCATION_FALLBACK_RATIO, .empty = nan, .positive = 0.0f},
        {.key = rb::PER_ACTOR_NONFINITE_FALLBACK_COUNT, .empty = 0.0f, .positive = 0.0f},
        {.key = rb::PER_ACTOR_NONFINITE_FALLBACK_RATIO, .empty = nan, .positive = 0.0f},
        {.key = rb::PER_PRIORITY_UPDATE_STALE_DROP_COUNT, .empty = 0.0f, .positive = 0.0f},
        {.key = rb::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO, .empty = nan, .positive = nan},
    };
    const auto check = [](std::optional<float> actual, float expected) {
        REQUIRE(actual.has_value());
        if (std::isnan(expected)) CHECK(std::isnan(*actual));
        else CHECK(*actual == expected);
    };
    for (const auto& metric : metrics) {
        CAPTURE(metric.key);
        check(uniform.rb->GetScalar(metric.key), nan);
        check(empty.rb->GetScalar(metric.key), metric.empty);
        check(positive.rb->GetScalar(metric.key), metric.positive);
    }
    constexpr char kUnknown[] = "replaybuffer.per.unknown_key";
    CHECK_FALSE(uniform.rb->GetScalar(kUnknown).has_value());
    check(empty.rb->GetScalar(kUnknown), nan);
    CHECK_FALSE(positive.rb->GetScalar(kUnknown).has_value());
}

TEST_CASE("Replay window factory validates the limit before the kind", "[rfd0212][replay_buffer][rfd0104]")
{
    const auto unknown = static_cast<rl::SampleWindowRuleKind>(-1);
    CHECK_THROWS_WITH(rl::CreateSampleWindowRule(unknown, 0),
        Catch::Matchers::ContainsSubstring("Invalid window limit: value=0 expected >= 1"));
    CHECK_THROWS_WITH(rl::CreateSampleWindowRule(unknown, 1),
        Catch::Matchers::ContainsSubstring("Unknown sample window rule kind: value=-1"));
}
