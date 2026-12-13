#include "anet/test/catch.hpp"
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include "anet/agent.hpp"
#include "muzero_based_agent.hpp"
#include "muzero_proto_agent.hpp"
#include "muzero_actor_test.hpp"

using namespace anet::rl::muzero_proto;
namespace rl = anet::rl;

// ======================================================
// MuZero 設定の値域
// ======================================================

constexpr char kUnrollKey[] = "MuZeroAgent.buffer.unroll_steps";
constexpr char kSimulationsKey[] = "MuZeroAgent.mcts.num_simulations";
constexpr char kTargetPolicy[] = "target_policy";
constexpr char kRootValue[] = "root_value";
constexpr rl::BatchEnvSpec kTwoLaneSpec{.num_envs = 2, .num_threads = 1};
constexpr char kTotalLoss[] = "loss.total";
constexpr char kValueLoss[] = "loss.value";

TEST_CASE_METHOD(anet::test::MuZeroTestContext, "MuZero rejects inactive rows", "[rfd0225][active_rows][muzero]")
{
    data.Set("MuZeroAgent.actor.[train].add_exploration_noise", false);
    data.Set(kSimulationsKey, 1);
    auto agent = MuZeroAgentFactory{}.CreateAgent(env_spec, kTwoLaneSpec, torch::kCPU, data, nullptr, 215);
    auto actor = agent->CreateActor({ .batch_env_spec = kTwoLaneSpec, .env_spec = env_spec,
        .device = torch::kCPU, .seed = 216, .actor_key = "train" });
    auto learner = agent->CreateLearner();
    auto state = MakeState(2, false);
    rl::BatchExperience exp{ state, actor->MakeAction({}, state), torch::ones({ 2 }), MakeState(2, true) };
    using Catch::Matchers::ContainsSubstring;
    exp.state.active = torch::tensor({ true, false });
    CHECK_THROWS_WITH(actor->MakeAction({}, exp.state), ContainsSubstring("MuZeroActor::MakeAction") && ContainsSubstring("lane=1"));
    CHECK_THROWS_WITH(learner->UpdateFromBatch({}, exp), ContainsSubstring("MuZeroLearner::UpdateFromBatch") && ContainsSubstring("lane=1"));
    exp.state.active = GENERATE(true, false) ? torch::ones({ 2 }, torch::kBool) : torch::Tensor();
    CHECK_NOTHROW(actor->MakeAction({}, exp.state));
    CHECK_NOTHROW(learner->UpdateFromBatch({}, exp));
}

static std::shared_ptr<rl::BatchActionInfo> MakeReplayAction(int lanes)
{
    anet::TensorDict info;
    info.Set(kTargetPolicy, torch::full({lanes, 2}, 0.5f));
    info.Set(kRootValue, torch::zeros({lanes}));
    return std::make_shared<rl::BatchActionInfo>(torch::zeros({lanes}, torch::kInt64), info, rl::AuxData());
}


TEST_CASE_METHOD(anet::test::MuZeroTestContext, "MuZero refuses nonpositive unroll steps at construction", "[rfd0215][muzero][config_range]")
{
    const int value = GENERATE(0, -1);
    data.Set(kUnrollKey, value);
    // Factory の通常の構築経路から、設定キーと入力値が分かる診断を検査する。
    const auto make_agent = [&] {
        return MuZeroAgentFactory{}.CreateAgent(env_spec, kTwoLaneSpec, torch::kCPU, data, nullptr, 215);
    };
    CHECK_THROWS_WITH(make_agent(), Catch::Matchers::ContainsSubstring(std::string(kUnrollKey) + "=" + std::to_string(value))
        && Catch::Matchers::ContainsSubstring("expected >= 1"));
}

TEST_CASE_METHOD(anet::test::MuZeroTestContext, "MuZero refuses nonpositive simulation counts at construction", "[rfd0215][muzero][config_range]")
{
    const int value = GENERATE(0, -1);
    data.Set(kSimulationsKey, value);
    const auto make_agent = [&] {
        return MuZeroAgentFactory{}.CreateAgent(env_spec, kTwoLaneSpec, torch::kCPU, data, nullptr, 215);
    };
    CHECK_THROWS_WITH(make_agent(), Catch::Matchers::ContainsSubstring(std::string(kSimulationsKey) + "=" + std::to_string(value))
        && Catch::Matchers::ContainsSubstring("expected >= 1"));
}

TEST_CASE_METHOD(anet::test::MuZeroTestContext, "One simulation and one unroll step produce a policy and a finite loss", "[rfd0215][muzero][config_range]")
{
    // 下限の設定で実 Actor を動かし、各 lane の確率を検査する。
    data.Set(kUnrollKey, 1);
    data.Set(kSimulationsKey, 1);
    data.Set("MuZeroAgent.buffer.n_step", 1);
    data.Set("MuZeroAgent.learner.batch_size", 2);
    data.Set("MuZeroAgent.actor.[train].add_exploration_noise", false);
    auto agent = MuZeroAgentFactory{}.CreateAgent(env_spec, kTwoLaneSpec, torch::kCPU, data, nullptr, 215);
    auto actor = agent->CreateActor({.batch_env_spec = kTwoLaneSpec, .env_spec = env_spec,
        .device = torch::kCPU, .seed = 216, .actor_key = "train"});
    const auto state = MakeState(2, false);
    const auto action = actor->MakeAction({}, state);
    const auto policy = action->GetInfo().At(kTargetPolicy);
    REQUIRE(torch::isfinite(policy).all().item<bool>());
    REQUIRE(policy.size(0) == 2);
    for (int lane = 0; lane < 2; ++lane) {
        CHECK(policy[lane].sum().item<float>() == Catch::Approx(1.0f).epsilon(0.0).margin(1e-6));
    }

    // 2 lane とも終端なので、最初の呼び出しで最初の batch がそろう。
    const auto results = agent->CreateLearner()->UpdateFromBatch({}, {
        state, action, torch::ones({2}), MakeState(2, true)});
    REQUIRE(results.size() == 1);
    const auto loss = results.front()->GetScalar(kTotalLoss);
    REQUIRE(loss.has_value());
    CHECK(std::isfinite(*loss));
}


// ======================================================
// 訪問回数からの行動選択
// ======================================================

static VisitPolicy SelectTestVisitPolicy(std::initializer_list<int> visits, float temperature, float sample)
{
    std::vector<std::shared_ptr<Edge>> edges;
    for (int count : visits) {
        auto edge = std::make_shared<Edge>(static_cast<int64_t>(edges.size()), 0.0f);
        edge->visit_count = count;
        edges.push_back(std::move(edge));
    }
    return SelectVisitPolicy(edges, temperature, sample);
}

TEST_CASE("Visit policy preserves finite sampling and handles overflow", "[rfd0215][muzero][visit_policy]")
{
    SECTION("an individual power overflows") {
        for (float draw : {0.0f, 0.5f, 0.999f}) {
            const auto result = SelectTestVisitPolicy({3, 1, 0}, 0.01f, draw);
            REQUIRE(result.probabilities.size() == 3);
            CHECK(std::all_of(result.probabilities.begin(), result.probabilities.end(), [](float p) { return std::isfinite(p); }));
            CHECK(std::accumulate(result.probabilities.begin(), result.probabilities.end(), 0.0f) == Catch::Approx(1.0f).epsilon(0.0).margin(1e-6));
            CHECK(result.probabilities[2] == 0.0f);
            CHECK(result.action == 0);
        }
    }
    SECTION("only the sum overflows and both visited actions remain selectable") {
        const float temperature = 1.0f / 127.5f;
        const float weight = std::pow(2.0f, 1.0f / temperature);
        REQUIRE(std::isfinite(weight));
        REQUIRE_FALSE(std::isfinite(weight + weight));
        const auto low = SelectTestVisitPolicy({2, 2, 0}, temperature, 0.25f);
        const auto high = SelectTestVisitPolicy({2, 2, 0}, temperature, 0.75f);
        const std::vector<float> expected{0.5f, 0.5f, 0.0f};
        CHECK(low.probabilities == expected);
        CHECK(high.probabilities == expected);
        CHECK(low.action == 0);
        CHECK(high.action == 1);
        CHECK(SelectTestVisitPolicy({0, 2, 2}, temperature, 0.0f).action == 1);
    }
    SECTION("finite weights retain the original float arithmetic and draw") {
        const std::vector<float> unit{0.75f, 0.25f, 0.0f};
        CHECK(SelectTestVisitPolicy({3, 1, 0}, 1.0f, 0.5f).probabilities == unit);
        // 50・30の両方が選択される乱数を含め、有限な累乗の丸めをそのまま照合する。
        const float first = std::pow(50.0f, 20.0f);
        const float second = std::pow(30.0f, 20.0f);
        const float sum = first + second + 1.0f;
        const std::vector<float> expected{first / sum, second / sum, 1.0f / sum, 0.0f};
        for (float draw : {0.0f, 0.5f, 0.99999f}) {
            const auto result = SelectTestVisitPolicy({50, 30, 1, 0}, 0.05f, draw);
            CHECK(result.probabilities == expected);
            CHECK(result.action == (draw * sum <= first ? 0 : 1));
        }
    }
    SECTION("zero temperature takes the first maximum") {
        const auto result = SelectTestVisitPolicy({1, 3, 3}, 0.0f, 0.5f);
        const std::vector<float> expected{0.0f, 1.0f, 0.0f};
        CHECK(result.probabilities == expected);
        CHECK(result.action == 1);
    }
}


// ======================================================
// 定数の Network での探索・学習
// ======================================================

constexpr char kValue[] = "value";
constexpr char kHiddenState[] = "hidden_state";
constexpr char kPolicyLogits[] = "policy_logits";
constexpr char kPolicyEntropy[] = "metric.policy_entropy";
constexpr char kTargetValueMean[] = "metric.target_value_mean";
constexpr char kValueMae[] = "metric.value_mae";
constexpr char kRewardMae[] = "metric.reward_mae";

constexpr float kPredictedValue = 2.0f;
constexpr float kPredictedReward = 0.5f;

static std::shared_ptr<MuZeroNetworkModel> MakeConstantModel(anet::ConfigData data, const rl::EnvSpec& env_spec)
{
    // Body の特徴量をゼロに揃え、Head の bias だけで報酬・価値・等確率の方策を決める。
    data.Set("net.block.[Tiny].init.mode", "constant");
    data.Set("net.block.[Tiny].init.constant_val", 0.0f);
    MuZeroAgentConfig config(data);
    config.model.head_init_weight.value.constant_val = kPredictedValue;
    config.model.head_init_weight.reward.constant_val = kPredictedReward;
    return std::make_shared<MuZeroNetworkModel>(config.model, data, env_spec.state_spec, env_spec.action_spec, 215);
}

TEST_CASE_METHOD(anet::test::MuZeroTestContext, "Three MCTS simulations back up discounted values and visits", "[rfd0215][muzero][mcts_backprop]")
{
    torch::NoGradGuard no_grad;
    auto model = MakeConstantModel(data, env_spec);
    MCTSConfig config;
    config.num_simulations = 3;
    config.discount = 0.5f;
    MCTSEngine engine(config, model, env_spec.action_spec, 215);
    const auto initial = model->InitialInference(MakeState(1, false).obs);
    const float value = initial.At(kValue).item<float>();
    REQUIRE(value == kPredictedValue);
    const auto tree = engine.Search(initial.At(kHiddenState), initial.At(kPolicyLogits), value, false);
    const auto root = tree->GetRoot();

    // 3回の探索は、行動0、行動1、行動0の下の行動0の順に新しい子を作る。
    REQUIRE(root->edges.size() == 2);
    const auto& first = root->edges[0];
    const auto& second = root->edges[1];
    REQUIRE(first->child);
    REQUIRE(second->child);
    REQUIRE(first->child->edges.size() == 2);
    const auto& grandchild = first->child->edges[0];
    CHECK(root->visit_count == 3);
    CHECK(first->visit_count == 2);
    CHECK(second->visit_count == 1);
    CHECK(first->visit_count + second->visit_count == root->visit_count);
    CHECK(first->child->visit_count == 2);
    CHECK(second->child->visit_count == 1);
    CHECK(grandchild->visit_count == 1);
    CHECK(first->q_value == 1.375f);
    CHECK(second->q_value == 1.5f);
    CHECK(grandchild->q_value == 1.5f);
}



TEST_CASE_METHOD(anet::test::MuZeroTestContext, "Learning diagnostics give equal weight to each valid time step", "[rfd0215][muzero][learn_diagnostics]")
{
    enum class Series { Terminal, Continuing, Mixed };
    const auto series = GENERATE(Series::Terminal, Series::Continuing, Series::Mixed);
    constexpr int kSteps = 3;
    constexpr int kBatch = 16;
    constexpr int kRecords = 48;
    constexpr float kConstantReward = 1.25f;
    constexpr float kDiscount = 0.0f;

    ReplayBufferConfig buffer_config;
    buffer_config.capacity = 64;
    buffer_config.n_step = 1;
    buffer_config.unroll_steps = kSteps;
    auto replay = std::make_shared<MuZeroReplayBuffer>(buffer_config, 1, 2, 215);
    MuZeroReplayBuffer reference(buffer_config, 1, 2, 215);
    const auto state = MakeState(1, false);
    const auto action = MakeReplayAction(1);
    const auto experience = [&](int i) {
        const bool terminal = series == Series::Terminal || (series == Series::Mixed && i % 5 == 0);
        const float reward = series == Series::Mixed ? static_cast<float>(i + 1) : kConstantReward;
        return rl::BatchExperience(state, action, torch::tensor({reward}), MakeState(1, terminal));
    };

    // Learner は末尾の1記録を自分で Push する。同じ seed・同じ内容の別バッファで抽出結果を再現する。
    for (int i = 0; i < kRecords - 1; ++i) {
        const auto entry = experience(i);
        replay->Push(entry, kDiscount);
        reference.Push(entry, kDiscount);
    }
    const auto last = experience(kRecords - 1);
    reference.Push(last, kDiscount);
    const auto sample = reference.Sample(kBatch, torch::kCPU, kDiscount);

    // 各時点の有効標本を1件ずつ数える。時点平均の和と、全標本をまとめた平均を別々に作る。
    int value_times = 0;
    int reward_times = 0;
    int total_samples = 0;
    int min_count = kBatch;
    int max_count = 0;
    double target_sum = 0.0;
    double value_error_sum = 0.0;
    double reward_error_sum = 0.0;
    double pooled_sum = 0.0;
    for (int k = 0; k <= kSteps; ++k) {
        int count = 0;
        double targets = 0.0;
        double value_errors = 0.0;
        double reward_errors = 0.0;
        for (int row = 0; row < kBatch; ++row) {
            if (sample.masks[row][k].item<float>() == 0.0f) continue;
            ++count;
            const float target = sample.target_values[row][k].item<float>();
            targets += target;
            value_errors += std::abs(kPredictedValue - target);
            if (k < kSteps) {
                reward_errors += std::abs(kPredictedReward - sample.target_rewards[row][k].item<float>());
            }
        }
        if (count == 0) continue;
        min_count = std::min(min_count, count);
        max_count = std::max(max_count, count);
        ++value_times;
        target_sum += targets / count;
        value_error_sum += value_errors / count;
        total_samples += count;
        pooled_sum += targets;
        if (k < kSteps) {
            ++reward_times;
            reward_error_sum += reward_errors / count;
        }
    }
    const int expected_times = series == Series::Terminal ? 1 : kSteps + 1;
    REQUIRE(value_times == expected_times);
    REQUIRE(reward_times == (series == Series::Terminal ? 1 : kSteps));
    if (series == Series::Mixed) {
        REQUIRE(min_count < max_count);
        REQUIRE(std::abs(target_sum / value_times - pooled_sum / total_samples) > 1e-4);
    }

    // 同じ標本を使う実 Learner の第1回の更新結果を、公開された診断のキーで照合する。
    LearnerConfig learner_config;
    learner_config.batch_size = kBatch;
    auto model = MakeConstantModel(data, env_spec);
    MuZeroLearner learner(learner_config, std::make_shared<std::shared_mutex>(), model, replay, torch::kCPU, kDiscount);
    const auto results = learner.UpdateFromBatch({}, last);
    REQUIRE(results.size() == 1);
    const auto check = [&](const char* key, double expected) {
        CAPTURE(key);
        const auto value = results.front()->GetScalar(key);
        REQUIRE(value.has_value());
        CHECK(std::isfinite(*value));
        CHECK(*value == Catch::Approx(expected).epsilon(0.0).margin(1e-5));
    };
    check(kPolicyEntropy, std::log(2.0));
    check(kTargetValueMean, series == Series::Mixed ? target_sum / value_times : kConstantReward);
    check(kValueMae, series == Series::Mixed ? value_error_sum / value_times : std::abs(kPredictedValue - kConstantReward));
    check(kRewardMae, series == Series::Mixed ? reward_error_sum / reward_times : std::abs(kPredictedReward - kConstantReward));
    if (series != Series::Mixed) {
        const double error = kPredictedValue - kConstantReward;
        check(kValueLoss, value_times * error * error / kSteps);
    }
}
