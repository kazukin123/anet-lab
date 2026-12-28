#include "anet/test/catch.hpp"
#include "default_dqn_agent.hpp"
#include "dqn_heads.hpp"
#include "rainbow_agent.hpp"
#include "dqn_learner.hpp"
#include "anet/test/nn.hpp"
#include "anet/nn_head.hpp"
#include <ATen/autocast_mode.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <shared_mutex>
#include <vector>
#include <wx/cmdline.h>

static constexpr anet::seed_t kTestAgentSeed = 6000;
constexpr char kActionQValuesAuxKey[] = "q_values";

using namespace anet;
using namespace anet::rl;
using namespace anet::rl::dqn;

namespace {

anet::rl::dqn::LearnerConfig WithDefaultLearnerForwardConfig()
{
    // 名前付きカタログを使わない既存の直接構築 fixture は、既定動作を明示する。
    anet::rl::dqn::LearnerConfig config;
    return config;
}


anet::ConfigData WithDefaultForwardConfig(anet::ConfigData data = {})
{
    anet::test::RegisterStandardNetworkModules();
    // 既存テストの実行目的を明示し、新しい必須参照を fixture 側で選択する。
    data.Set("DefaultDQNAgent.nn_forward.[test_default].noisy.mode", "mu_only");
    if (!data.Has("DefaultDQNAgent.learner.current.nn_forward_key"))
        data.Set("DefaultDQNAgent.learner.current.nn_forward_key", "test_default");
    if (!data.Has("DefaultDQNAgent.learner.target.nn_forward_key"))
        data.Set("DefaultDQNAgent.learner.target.nn_forward_key", "test_default");
    for (const auto& [key, entry] : data.MakeSubConfigData("DefaultDQNAgent.actor")) {
        const auto reference = "DefaultDQNAgent.actor.[" + key + "].nn_forward_key";
        if (!data.Has(reference)) data.Set(reference, "test_default");
    }
    return data;
}


struct SoftForward {
    bool training;
    bool grad_enabled;
    torch::Tensor values;
    torch::Tensor taus;
    torch::Tensor features;
};

// 公開Network境界でforwardの入力・mode・出力を記録し、Learner内部へtest専用APIを追加しない。
class SoftOracleHead final : public nn::NetworkHead {
public:
    SoftOracleHead(std::string mode, float scale, bool tbo, std::shared_ptr<std::vector<SoftForward>> records, bool extra_action)
        : mode_(std::move(mode)), scale_(scale), tbo_(tbo), records_(std::move(records)), extra_action_(extra_action)
    {
        bias_ = register_parameter("bias", torch::zeros({ 1 }));
    }
    TensorDict Forward(const TensorDict& features, const anet::nn::NetworkForwardContext& context) override
    {
        const auto input = features.At("feature");
        auto q = scale_ * input + bias_;
        if (is_training()) q = q + torch::tensor({ 0.25f, -0.125f }, q.options());
        torch::Tensor taus;
        torch::Tensor values;
        if (mode_ == "none") {
            values = q;
        } else {
            taus = mode_ == "iqn" ? features.At(dqn::kKey_Taus)
                : torch::tensor({ 0.9f, 0.1f, 0.4f }, q.options()).unsqueeze(0).expand({ q.size(0), 3 });
            values = q.unsqueeze(2) + torch::stack({ 6.0f * taus, 2.0f * (1.0f - taus) }, 1);
            if (extra_action_) values = torch::cat({values, torch::full_like(values.narrow(1, 0, 1), 100.f)}, 1);
        }
        // fixtureは既知の実空間値を出力空間へ写す。oracle側は独立したdouble式で逆変換する。
        if (tbo_) values = values.sign() * ((values.abs() + 1.0f).sqrt() - 1.0f) + 0.001f * values;
        // 通常headはFP32だが、fixtureでは低精度targetも注入し、Learner境界のFP32復帰を検証する。
        if (!is_training() && input.is_cuda()) values = values.to(torch::kBFloat16);
        records_->push_back({ is_training(), torch::GradMode::is_enabled(), values.detach().clone(),
            taus.defined() ? taus.detach().clone() : torch::Tensor(), input.detach().clone() });
        if (mode_ == "none") return TensorDict{ { "q", values } };
        return TensorDict{ { "q", values.mean(2) }, { "q_dist", values } };
    }
public:
    std::optional<TensorDictFunction> GetTensorDictFunction(const std::string&) override { return std::nullopt; }
private:
    std::string mode_;
    float scale_;
    bool tbo_;
    std::shared_ptr<std::vector<SoftForward>> records_;
    torch::Tensor bias_;
    bool extra_action_;
};

class SoftIdentity final : public nn::NetworkModule {
public:
    explicit SoftIdentity(bool stateful = false) {
        if (stateful) norm_ = register_module("norm", torch::nn::BatchNorm1d(2));
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override {
        if (norm_) return anet::test::DropPath(norm_->forward(input), 0.25, is_training());
        // NetworkがheadのAMPを切る前のbody境界で、CUDA BF16が実際に有効なことを確認する。
        if (input.is_cuda()) {
            CHECK(at::autocast::is_autocast_enabled(at::kCUDA));
            CHECK(at::autocast::get_autocast_dtype(at::kCUDA) == torch::kBFloat16);
        }
        return input;
    }
private:
    torch::nn::BatchNorm1d norm_{ nullptr };
};

std::shared_ptr<nn::Network> MakeSoftOracleNetwork(const std::string& mode, float scale, bool tbo,
    const std::shared_ptr<std::vector<SoftForward>>& records, torch::Device device, bool stateful = false, bool extra_action = false)
{
    TensorSpecMap specs{ { ObsKeys::kVector, TensorSpec{ .type = SpaceType::Vector, .shape = { 2 }, .dtype = torch::kFloat32 } } };
    nn::NetworkConfig config;
    config.output_keys["feature"] = "feature";
    if (mode == "iqn") {
        specs[dqn::kKey_Taus] = TensorSpec{ .shape = { 4 }, .dtype = torch::kFloat32 };
        config.output_keys[dqn::kKey_Taus] = dqn::kKey_Taus;
    }
    const anet::test::TestNetworkBranch branch{
        "feature", std::vector<std::vector<std::string>>{ { ObsKeys::kVector } }, 1, "identity", std::make_shared<SoftIdentity>(stateful),
    };
    auto network = anet::test::MakeTestNetwork(config, specs, nullptr,
        std::make_shared<SoftOracleHead>(mode, scale, tbo, records, extra_action), { branch });
    network->to(device);
    network->eval();
    return network;
}

class SoftOracleModel final : public NetworkModel {
public:
    SoftOracleModel(const std::string& mode, bool tbo, torch::Device device,
        const std::shared_ptr<std::vector<SoftForward>>& online,
        const std::shared_ptr<std::vector<SoftForward>>& target, bool stateful = false, bool extra_action = false)
        : NetworkModel(NetworkModelConfig{}, MakeSoftOracleNetwork(mode, 1.0f, tbo, online, device, stateful, extra_action),
            MakeSoftOracleNetwork(mode, 2.0f, tbo, target, device, stateful, extra_action), extra_action ? 3 : 2, mode != "none") {}
};

// hard選択そのものを検証するため、既存protected境界だけをtest側で公開する。
class SoftHardSelector final : public QuantileLearnerBase {
public:
    using QuantileLearnerBase::QuantileLearnerBase;
    using QuantileLearnerBase::SelectHardTargetAction;
    using QuantileLearnerBase::MakeTargetEvaluation;
    using QuantileLearnerBase::MakeTarget;
    std::shared_ptr<anet::rl::dqn::BatchUpdateResult> UpdateFromSamples(const ExperienceSamples&) override { return {}; }
};

EnvSpec SoftEnvSpec()
{
    EnvSpec spec;
    spec.state_spec.obs_spec[ObsKeys::kVector] = TensorSpec{ .type = SpaceType::Vector, .shape = { 2 }, .dtype = torch::kFloat32 };
    spec.action_spec.is_discrete = true;
    spec.action_spec.value_labels = { "a0", "a1" };
    spec.reward_range = { -1000.0f, 1000.0f };
    return spec;
}

ExperienceSamples SoftSamples(torch::Device device)
{
    const auto options = torch::TensorOptions().device(device);
    ExperienceSamples samples;
    samples.obs = TensorDict{ { ObsKeys::kVector, torch::tensor({ { 1.0f, 2.0f }, { 3.0f, 4.0f } }, options) } };
    samples.next_state.next_obs = TensorDict{ { ObsKeys::kVector, torch::tensor({ { 0.5f, 1.0f }, { 1.5f, 2.0f } }, options) } };
    samples.actions = torch::tensor({ 0, 1 }, options.dtype(torch::kInt64));
    samples.target_returns = torch::tensor({ 0.1f, 0.2f }, options);
    samples.next_state.terminals = torch::tensor({ false, true }, options.dtype(torch::kBool));
    samples.n_steps = torch::tensor({ 3, 2 }, options.dtype(torch::kInt64));
    samples.replay_item_keys = torch::arange(2, torch::kInt64);
    samples.is_weights = torch::ones({ 2 }, options);
    return samples;
}

double OracleH(double x) { return std::copysign(std::sqrt(std::abs(x) + 1.0) - 1.0, x) + 0.001 * x; }
double OracleHInv(double x)
{
    const double t = (std::sqrt(1.0 + 0.004 * (std::abs(x) + 1.001)) - 1.0) / 0.002;
    return std::copysign(t * t - 1.0, x);
}

std::array<double, 2> OracleLogPolicy(const std::array<double, 2>& scores, double temperature)
{
    const double maximum = std::max(scores[0], scores[1]);
    const double log_z = std::log(std::exp((scores[0] - maximum) / temperature)
        + std::exp((scores[1] - maximum) / temperature));
    return { scores[0] - maximum - temperature * log_z, scores[1] - maximum - temperature * log_z };
}

} // namespace

TEST_CASE("Atari Munchausen profile resolves algorithm settings and enabled diagnostics", "[dqn][munchausen][munchausen_profile][shipped_config]")
{
    const std::string mode = GENERATE("target", "online", "online_reuse");
    const bool risk = GENERATE(false, true);
    CAPTURE(mode, risk);
    const auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path().parent_path();
    const auto config_dir = root / "apps" / "runner" / "config";
    ConfigManagerOptions options;
    options.config_search_dirs = std::vector<std::filesystem::path>{ config_dir };
    options.overwrite_config_paths = { config_dir / "Atari.txt" };
    options.injected_config.Set("A3.learner.munchausen.log_policy_mode", mode);
    options.injected_config.Set("A3.use_optimistic_target", risk);
    options.injected_config.Set("A3.actor.[train].policy.policy_type", "UQE");
    // Atari.txt は injected_config の後に重なり、自身の既定 run.$ を持つ。幹はそれより強い CLI 層で選ぶ。
    const auto load = [&](const std::string& trunk) {
        const wxCmdLineEntryDesc description[] = {
            { wxCMD_LINE_PARAM, nullptr, nullptr, "key=value", wxCMD_LINE_VAL_STRING,
                wxCMD_LINE_PARAM_OPTIONAL | wxCMD_LINE_PARAM_MULTIPLE }, {wxCMD_LINE_NONE},
        };
        wxCmdLineParser cli(description, wxString::FromUTF8("run.$=" + trunk));
        REQUIRE(cli.Parse(false) == 0);
        return ConfigManager((config_dir / "_main.txt").string(), &cli, options).GetConfigData();
    };
    const auto data = load("run.@v5_iqn_impala_x2>run.@munch");
    const DefaultDQNAgentConfig config(WithDefaultForwardConfig(data));
    CHECK(config.quantile_mode == "iqn");
    CHECK(config.learner.munchausen.enabled);
    CHECK(config.learner.munchausen.log_policy_mode == mode);
    CHECK(config.learner.munchausen.alpha.value == Catch::Approx(0.9));
    CHECK(config.learner.munchausen.entropy_tau.value == Catch::Approx(0.03));
    CHECK(config.learner.munchausen.clip_value_min == Catch::Approx(-1.0));
    CHECK_FALSE(config.learner.use_double_dqn);
    CHECK(config.use_optimistic_target == risk);
    CHECK(config.target_policy.policy_type == (risk ? "UQE" : "Greedy"));
    for (const auto* suffix : { "01_scaled_logp_mean", "02_scaled_logp_mean_ema", "03_clip_ratio", "04_bonus_mean",
        "05_bonus_mean_ema", "06_next_entropy" }) {
        CHECK_FALSE(data.Get(std::string("metrics.scalar.[36_agent_munchausen/") + suffix + "]").empty());
    }
    CHECK(data.Get("metrics.scalar.[36_agent_munchausen/07_soft_gap]").empty());
    // 解決後ConfigDataは材料キーを公開しないため、従来Runの実効設定からOFFを検証する。
    const DefaultDQNAgentConfig baseline(WithDefaultForwardConfig(load("run.@v5_iqn_impala_x2")));
    CHECK_FALSE(baseline.learner.munchausen.enabled);
    CHECK(baseline.learner.use_double_dqn);
}

TEST_CASE("Munchausen Actor uses exactly one existing score forward", "[dqn][munchausen][actor_munchausen]")
{
    const std::string kind = GENERATE("none", "qr", "iqn");
    const bool enabled = GENERATE(false, true);
    const bool tbo = GENERATE(false, true);
    CAPTURE(kind, enabled, tbo);
    const torch::Device device(torch::kCPU);
    auto records = std::make_shared<std::vector<SoftForward>>();
    auto network = MakeSoftOracleNetwork(kind, 1.0f, tbo, records, device);
    ActionPolicyConfig policy_config;
    policy_config.quantile_mode = kind;
    policy_config.tau_rule.num_taus = 4;
    policy_config.tau_rule.sample_mode = "fixed";
    std::shared_ptr<ActionPolicy> policy = kind == "none"
        ? std::shared_ptr<ActionPolicy>(std::make_shared<EpsilonGreedyActionPolicy>(policy_config))
        : std::shared_ptr<ActionPolicy>(std::make_shared<UQEActionPolicy>(policy_config));
    const auto flags = torch::zeros({ 2 }, torch::kBool);
    const BatchState state(SoftSamples(device).obs, flags, flags, flags);
    torch::Tensor reference_hint;
    // 共通configにmodeが含まれても、同じscoreとseedから作るActor hintは変わらない。
    for (const std::string mode : { "target", "online", "online_reuse" }) {
        CAPTURE(mode);
        anet::rl::dqn::Actor actor(policy, nullptr, torch::kCPU, 67021, std::make_shared<std::shared_mutex>(), network, network, anet::nn::NetworkForwardConfig::GetDefault(),
            ActorActionValueConfig{
                .munchausen = MunchausenConfig{ .enabled = enabled, .log_policy_mode = mode, .entropy_tau = {.value = 0.7f} },
                .use_tbo = tbo, .tbo_epsilon = 0.001f }, {.enabled = true});
        records->clear();
        const auto result = actor.MakeAction(StepCounts{}, state);
        REQUIRE(records->size() == 1);
        const auto hint = result->GetReplayInitialPriorityHint();
        REQUIRE(hint.has_value());
        CHECK(hint->GetPayload().sizes() == torch::IntArrayRef({ 2, kActorQHintColumnCount }));
        if (enabled) CHECK(hint->GetPayload().select(1, 2).lt(0).any().item<bool>());
        else CHECK(torch::equal(hint->GetPayload().select(1, 2), torch::zeros({ 2 })));
        if (reference_hint.defined()) CHECK(torch::equal(hint->GetPayload(), reference_hint));
        reference_hint = hint->GetPayload().clone();
    }
}

TEST_CASE("DQN Actor calculates the forced lane hint after choosing the action", "[dqn][forced_action]")
{
    const bool cuda = GENERATE(false, true);
    if (cuda && !torch::cuda::is_available()) { SKIP("CUDA is unavailable"); }
    const torch::Device device(cuda ? torch::kCUDA : torch::kCPU);
    CAPTURE(device);
    auto records = std::make_shared<std::vector<SoftForward>>();
    auto network = MakeSoftOracleNetwork("none", 1.0f, false, records, device);
    ActionPolicyConfig policy_config;
    policy_config.epsilon.value = 1.0f;
    policy_config.use_amp = cuda;
    policy_config.use_amp_bf16 = cuda;
    const auto make_actor = [&] {
        return std::make_unique<anet::rl::dqn::Actor>(
            std::make_shared<EpsilonGreedyActionPolicy>(policy_config), nullptr, device, 67021,
            std::make_shared<std::shared_mutex>(), network, network, anet::nn::NetworkForwardConfig::GetDefault(),
            ActorActionValueConfig{
                .munchausen = MunchausenConfig{.enabled = true, .entropy_tau = {.value = 0.7f}}},
            ActorQHintConfig{.enabled = true});
    };
    auto baseline_actor = make_actor();
    auto forced_actor = make_actor();
    const auto flags = torch::zeros({2}, torch::kBool);
    const BatchState state(SoftSamples(device).obs, flags, flags, flags);
    const auto baseline = baseline_actor->MakeAction(StepCounts{}, state);
    const auto forced_value = 1 - baseline->GetAction()[0].item<int64_t>();
    const auto expected_actions = baseline->GetAction().clone();
    expected_actions[0].fill_(forced_value);
    const auto forced_actions = cuda
        ? ForcedActions::ByMask(torch::tensor({true, false}, torch::kBool), torch::tensor({forced_value, int64_t{-1}}, torch::kInt64))
        : ForcedActions::ByLane(0, forced_value);

    const auto result = forced_actor->MakeAction(StepCounts{}, state,
        {.forced_actions = forced_actions});
    REQUIRE(torch::equal(result->GetAction(), expected_actions));
    REQUIRE(result->GetReplayInitialPriorityHint());
    REQUIRE(baseline->GetReplayInitialPriorityHint());
    const auto expected = DecodeActorQHint(baseline->GetReplayInitialPriorityHint()->GetPayload());
    const auto actual = DecodeActorQHint(result->GetReplayInitialPriorityHint()->GetPayload());
    const auto& q = baseline->GetAuxData().at(kActionQValuesAuxKey);
    CHECK(torch::equal(result->GetAuxData().at(kActionQValuesAuxKey), q));
    CHECK(result->GetAction().device() == q.device());
    CHECK(actual.actor_q_sa.device() == q.device());
    CHECK(torch::equal(actual.actor_q_sa, q.gather(1, expected_actions.unsqueeze(1)).squeeze(1)));
    CHECK(torch::equal(actual.actor_q_state_value, expected.actor_q_state_value));
    CHECK(actual.actor_q_sa[1].item<float>() == expected.actor_q_sa[1].item<float>());
    CHECK(actual.munchausen_term[1].item<float>() == expected.munchausen_term[1].item<float>());
    const auto log_policy = OracleLogPolicy({q[0][0].item<float>(), q[0][1].item<float>()}, 0.7);
    const auto bonus = 0.9 * std::clamp(log_policy[forced_value], -1.0, 0.0);
    CHECK(actual.munchausen_term[0].item<float>() == Catch::Approx(bonus));
    CHECK(torch::equal(forced_actor->MakeAction(StepCounts{}, state)->GetAction(),
        baseline_actor->MakeAction(StepCounts{}, state)->GetAction()));
}

TEST_CASE("Five-column Actor hints carry the selected start bonus into initial priorities", "[dqn][munchausen][hint]")
{
    for (const bool tbo : { false, true }) {
        LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.use_tbo = tbo;
        config.tbo_epsilon = 0.001f;
        config.per.eps = 0.01f;
        config.per.priority_clip.enabled = false;
        const auto estimator = CreateInitialPriorityEstimator(config);
        for (const bool terminal : { false, true }) {
            for (const float bonus : { 0.0f, -0.7f }) {
                const float q_sa = static_cast<float>(tbo ? OracleH(1.4) : 1.4);
                const std::array<float, kActorQHintColumnCount> start{ q_sa, 99.0f, bonus };
                const std::array<float, kActorQHintColumnCount> bootstrap{ 88.0f, static_cast<float>(tbo ? OracleH(3.2) : 3.2), -99.0f };
                REQUIRE(estimator->ValidateHint(start));
                const auto priority = estimator->Estimate(InitialPriorityEstimateInput{
                    .start_hint = start, .bootstrap_hint = bootstrap, .target_return = 1.25f,
                    .discount = 0.81f, .terminal = terminal, .actual_n_steps = 2,
                });
                REQUIRE(priority.has_value());
                const double raw_target = 1.25 + bonus + (terminal ? 0.0 : 0.81 * 3.2);
                CHECK(*priority == Catch::Approx(std::abs((tbo ? OracleH(raw_target) : raw_target) - q_sa) + 0.01).margin(3e-4));
            }
        }
        for (int column = 0; column < kActorQHintColumnCount; ++column) {
            std::array<float, kActorQHintColumnCount> invalid{ 1.0f, 2.0f, 0.0f };
            invalid[column] = std::numeric_limits<float>::quiet_NaN();
            CHECK_FALSE(estimator->ValidateHint(invalid));
            invalid[column] = std::numeric_limits<float>::infinity();
            CHECK_FALSE(estimator->ValidateHint(invalid));
        }
        const std::array<float, 2> old_hint{ 1.0f, 2.0f };
        CHECK_THROWS(estimator->ValidateHint(old_hint));
        CHECK_THROWS(DecodeActorQHint(torch::zeros({ 1, 2 })));
    }
}

TEST_CASE("Masked QR and IQN bootstrap distinguish the legal mean and risk winners", "[dqn][rfd0222]")
{
    const std::string kind = GENERATE(ActionPolicyConfig::kQuantileModeQr, ActionPolicyConfig::kQuantileModeIqn);
    const bool risk = GENERATE(false, true);
    CAPTURE(kind, risk);
    auto records = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(kind, false, torch::kCPU, records, target, false, true);
    auto env = SoftEnvSpec();
    env.action_spec.value_labels.push_back("a2");
    auto config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = kind;
    config.num_quantiles = 3;
    config.iqn.target_taus.num_taus = 3;
    config.use_double_dqn = true;
    config.use_amp = config.per.enabled = config.use_tbo = config.use_fused_optimizer = false;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.gamma.value = 0.5f;
    ActionPolicyConfig selection;
    selection.quantile_mode = kind;
    selection.tau_rule.num_taus = 4;
    selection.tau_rule.sample_mode = "fixed";
    selection.uqe.tau.value = 0.f;
    selection.uqe.use_tail_mean = false;
    std::shared_ptr<ActionPolicy> policy;
    if (risk) policy = std::make_shared<UQEActionPolicy>(selection);
    else policy = std::make_shared<EpsilonGreedyActionPolicy>(selection);
    SoftHardSelector selector(config, model, BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env,
        torch::kCPU, 222, kTestAgentSeed, policy, LearnerForwardResources{}, 223);
    auto samples = SoftSamples(torch::kCPU);
    // online の 0 は 6τ、1 は 1+2(1−τ)。平均なら 0、最小分位なら 1。最大の 2 は使えない。
    auto& next = samples.next_state.next_obs;
    next.Set(ObsKeys::kVector, torch::tensor({{0.f, 1.f}, {0.f, 1.f}}));
    next.Set(ObsKeys::kActionMask, torch::tensor({{true, true, false}, {true, true, false}}));
    const auto evaluation = selector.MakeTargetEvaluation(false);
    const auto action = selector.SelectHardTargetAction(next, evaluation)->GetAction();
    CHECK(torch::equal(action, torch::full({2}, risk ? 1 : 0, torch::kLong)));
    const auto result = selector.MakeTarget(samples, samples.obs, next, {}, evaluation);
    const auto& values = target->back().values;
    REQUIRE(values.size(1) == 3);
    CHECK(torch::allclose(result.primary[0], 0.1f + 0.125f * values[0][risk ? 1 : 0], 1e-5, 1e-6));
    CHECK(torch::allclose(result.primary[1], torch::full_like(result.primary[1], 0.2f)));
}

TEST_CASE("Masked Bellman targets use the legal action and zero empty next states", "[dqn][rfd0222]")
{
    const std::string kind = GENERATE(ActionPolicyConfig::kQuantileModeNone, ActionPolicyConfig::kQuantileModeQr, ActionPolicyConfig::kQuantileModeIqn);
    const bool soft = GENERATE(false, true);
    const bool risk = GENERATE(false, true);
    if (risk && kind == ActionPolicyConfig::kQuantileModeNone) return;
    const bool terminal = GENERATE(false, true);
    const bool use_double = GENERATE(false, true);
    if (soft && use_double) return;
    CAPTURE(kind, soft, risk, terminal, use_double);
    LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = kind;
    config.num_quantiles = 3;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 3;
    config.munchausen.enabled = soft;
    config.munchausen.log_policy_mode = "target";
    config.use_double_dqn = use_double;
    config.use_amp = config.use_tbo = config.per.enabled = config.use_td_clip = config.use_fused_optimizer = false;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.gamma.value = 0.5f;
    auto online = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(kind, false, torch::kCPU, online, target);
    ActionPolicyConfig selection;
    selection.quantile_mode = kind;
    selection.tau_rule.num_taus = 4;
    std::shared_ptr<ActionPolicy> policy;
    if (risk) policy = std::make_shared<UQEActionPolicy>(selection);
    else policy = std::make_shared<EpsilonGreedyActionPolicy>(selection);
    auto samples = SoftSamples(torch::kCPU);
    samples.obs.Set(ObsKeys::kActionMask, torch::eye(2).to(torch::kBool));
    samples.next_state.next_obs.Set(ObsKeys::kVector, torch::tensor({{1.f, 50.f}, {4.f, 60.f}}));
    samples.next_state.next_obs.Set(ObsKeys::kActionMask, torch::tensor({{true, false}, {false, false}}));
    samples.next_state.terminals[1] = terminal;
    samples.next_state.terminals[0] = terminal;
    const auto update = [&]<typename Concrete>() {
        Concrete learner(config, model, nullptr, BatchEnvSpec{.num_envs = 2, .num_threads = 2}, SoftEnvSpec(), torch::kCPU,
            67010, kTestAgentSeed, policy, LearnerForwardResources{}, 67011);
        online->clear();
        target->clear();
        return learner.UpdateFromSamples(samples);
    };
    const auto result = kind == ActionPolicyConfig::kQuantileModeNone ? update.operator()<TDLearner>()
        : kind == ActionPolicyConfig::kQuantileModeQr ? update.operator()<QRLearner>() : update.operator()<IQNLearner>();
    const auto current = online->front().values;
    const auto next = target->back().values;
    const auto q = torch::stack({current[0][0].mean(), current[1][1].mean()});
    const auto expected = samples.target_returns.clone();
    if (!terminal) expected[0] += 0.125f * next[soft ? 2 : 0][0].mean();
    CHECK(torch::allclose(result->td_error, q - expected, 1e-5, 1e-6));
    // 全分位の組の損失を照合し、平均だけ一致する別の分布を見逃さない。
    if (kind != ActionPolicyConfig::kQuantileModeNone && !soft) {
        const bool iqn = kind == ActionPolicyConfig::kQuantileModeIqn;
        double loss = 0;
        for (int b = 0; b < 2; ++b) {
            for (int i = 0; i < current.size(2); ++i) {
                const auto tau = iqn ? online->front().taus[b][i].item<double>() : (i + 0.5) / current.size(2);
                for (int j = 0; j < next.size(2); ++j) {
                    const auto target_value = samples.target_returns[b].item<double>()
                        + (b == 0 && !terminal ? 0.125 * next[b][0][j].item<double>() : 0.);
                    const auto diff = target_value - current[b][b][i].item<double>();
                    const auto huber = std::abs(diff) < 1 ? 0.5 * diff * diff : std::abs(diff) - 0.5;
                    loss += huber * std::abs(tau - (diff < 0 ? 1. : 0.)) / 2 / (iqn ? next.size(2) : current.size(2));
                }
            }
        }
        CHECK(result->loss.item<double>() == Catch::Approx(loss).margin(5e-4));
    }
}

TEST_CASE("Munchausen learners mix the full target distribution in every log policy mode", "[dqn][munchausen][soft_target]")
{
    const std::string kind = GENERATE("none", "qr", "iqn");
    const std::string mode = GENERATE("target", "online", "online_reuse");
    const bool tbo = GENERATE(false, true);
    const int risk_mode = GENERATE(0, 1, 2); // 平均、point UQE、tail-mean UQE
    const int scenario = GENERATE(0, 1, 2, 3); // CPU、CUDA BF16、alpha=0極限、clip下限=0
    if (kind == "none" && risk_mode != 0) return;
    if ((scenario == 1 || scenario == 3) && risk_mode != 0) return;
    if (scenario == 1 && !torch::cuda::is_available()) { SKIP("CUDA is unavailable"); }
    CAPTURE(kind, mode, tbo, risk_mode, scenario);
    const torch::Device device(scenario == 1 ? torch::kCUDA : torch::kCPU);
    torch::Tensor previous_td;
    double previous_loss = 0.0;
    for (int repeat = 0; repeat < 2; ++repeat) {
        LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.quantile_mode = kind;
        config.num_quantiles = 3;
        config.iqn.current_taus.num_taus = 4;
        config.iqn.target_taus.num_taus = 3;
        config.iqn.current_taus.sample_mode = "random";
        config.iqn.target_taus.sample_mode = "random";
        config.munchausen.enabled = true;
        config.munchausen.log_policy_mode = mode;
        config.munchausen.entropy_tau.value = 0.7f;
        config.munchausen.clip_value_min = -2.0f;
        if (scenario == 2) {
            config.munchausen.alpha.value = 0.0f;
            config.munchausen.entropy_tau.value = 1e-5f;
            // 低温極限の検証を、h逆変換の丸めによるclip境界の左右差から分離する。
            config.munchausen.clip_value_min = -1.7f;
        }
        if (scenario == 3) config.munchausen.clip_value_min = 0.0f;
        config.use_amp = scenario == 1;
        config.use_amp_bf16 = scenario == 1;
        config.use_double_dqn = false;
        config.use_tbo = tbo;
        config.tbo_epsilon = 0.001f;
        config.learning_rate.value = 0.0f;
        config.use_fused_optimizer = false;
        config.use_grad_clip = false;
        config.use_td_clip = false;
        config.per.enabled = false;
        config.replay_capacity = 8;
        config.replay_batch_size = 2;
        config.gamma.value = 0.9f;
        auto online = std::make_shared<std::vector<SoftForward>>();
        auto target = std::make_shared<std::vector<SoftForward>>();
        SoftOracleModel model(kind, tbo, device, online, target);
        ActionPolicyConfig policy_config;
        policy_config.quantile_mode = kind;
        policy_config.policy_type = repeat == 0 ? "Greedy" : "EpsilonGreedy";
        policy_config.epsilon.value = 0.0f;
        policy_config.epsilon.start = 0.0f;
        policy_config.spatial.epsilon.first.value = 0.0f;
        policy_config.epsilon.end = 0.0f;
        policy_config.spatial.epsilon.last.value = 0.0f;
        policy_config.uqe.tau.value = 0.9f;
        policy_config.uqe.tau.start = 0.9f;
        policy_config.spatial.uqe.tau.first.value = 0.9f;
        policy_config.uqe.tau.end = 0.4f;
        policy_config.spatial.uqe.tau.last.value = 0.4f;
        policy_config.uqe.tau.type = "linear";
        policy_config.uqe.tau.steps = 100;
        policy_config.uqe.use_tail_mean = risk_mode == 2;
        std::shared_ptr<ActionPolicy> policy = risk_mode == 0
            ? std::shared_ptr<ActionPolicy>(std::make_shared<EpsilonGreedyActionPolicy>(policy_config))
            : std::shared_ptr<ActionPolicy>(std::make_shared<UQEActionPolicy>(policy_config));
        policy->UpdateSchedule(StepCounts{ .exp_step = 50 });
        const auto spec = SoftEnvSpec();
        const auto update = [&]<typename ConcreteLearner>() {
            ConcreteLearner learner(config, model, nullptr, BatchEnvSpec{ 2, 2 }, spec,
                device, 67010, kTestAgentSeed, policy, LearnerForwardResources{}, 67011);
            online->clear();
            target->clear();
            return learner.UpdateFromSamples(SoftSamples(device));
        };
        const auto result = kind == "none" ? update.operator()<TDLearner>()
            : kind == "qr" ? update.operator()<QRLearner>() : update.operator()<IQNLearner>();
        REQUIRE(online->size() == (mode == "online" ? 2 : 1));
        REQUIRE(target->size() == 1);
        CHECK(result->td_error.scalar_type() == torch::kFloat32);
        CHECK(result->munchausen_diagnostics.scalar_type() == torch::kFloat32);
        if (scenario == 1) CHECK(target->at(0).values.scalar_type() == torch::kBFloat16);
        CHECK(online->at(0).training);
        CHECK(online->at(0).grad_enabled);
        CHECK_FALSE(target->at(0).training);
        CHECK_FALSE(target->at(0).grad_enabled);
        CHECK(target->at(0).values.size(0) == (mode == "target" ? 4 : 2));
        if (mode == "online") {
            CHECK_FALSE(online->at(1).training);
            CHECK_FALSE(online->at(1).grad_enabled);
        }
        if (kind == "iqn") {
            // 同じ公開tau生成契約を使い、消費順と余分なpolicy forwardがないことを検証する。
            RandomGenerator expected_rng(67011);
            CHECK(torch::equal(online->at(0).taus, GenerateTaus(2, 4, "random", 0.0f, 1.0f, device, expected_rng)));
            CHECK(torch::equal(target->at(0).taus, GenerateTaus(mode == "target" ? 4 : 2, 3, "random", 0.0f, 1.0f, device, expected_rng)));
            if (mode == "online") CHECK(torch::equal(online->at(1).taus, GenerateTaus(2, 4, "random", 0.0f, 1.0f, device, expected_rng)));
        }
        const auto as_distribution = [](torch::Tensor value) {
            value = value.to(torch::kCPU).to(torch::kFloat64);
            return value.dim() == 2 ? value.unsqueeze(2) : value;
        };
        const auto current = as_distribution(online->at(0).values);
        const auto bonus_values = as_distribution(mode == "target" ? target->at(0).values.narrow(0, 0, 2) : online->back().values);
        const auto next = as_distribution(mode == "target" ? target->at(0).values.narrow(0, 2, 2) : target->at(0).values);
        torch::Tensor hard_actions;
        if (kind == "qr" && risk_mode == 1 && scenario == 2) {
            SoftHardSelector selector(config, model, BatchEnvSpec{ 2, 2 }, spec,
                device, 67010, kTestAgentSeed, policy, LearnerForwardResources{}, 67011);
            hard_actions = selector.SelectHardTargetAction(SoftSamples(device).next_state.next_obs,
                selector.MakeTargetEvaluation(false))->GetAction(device);
        }
        double expected_loss = 0.0;
        std::array<double, 5> expected_diagnostics{};
        for (int b = 0; b < 2; ++b) {
            std::array<double, 2> current_scores{}, next_scores{};
            for (int a = 0; a < 2; ++a) {
                for (int k = 0; k < bonus_values.size(2); ++k) {
                    const double value = bonus_values[b][a][k].item<double>();
                    current_scores[a] += (tbo ? OracleHInv(value) : value) / bonus_values.size(2);
                }
                for (int k = 0; k < next.size(2); ++k) {
                    const double value = next[b][a][k].item<double>();
                    next_scores[a] += (tbo ? OracleHInv(value) : value) / next.size(2);
                }
            }
            // 診断の価値基準は平均Qのまま保持し、方策用スコアだけを経験分位へ差し替える。
            const auto next_means = next_scores;
            if (risk_mode != 0) {
                const auto risk_score = [&](const torch::Tensor& values, int action) {
                    std::vector<double> sorted;
                    for (int k = 0; k < values.size(2); ++k) {
                        const double value = values[b][action][k].item<double>();
                        sorted.push_back(tbo ? OracleHInv(value) : value);
                    }
                    std::sort(sorted.begin(), sorted.end());
                    const size_t index = static_cast<size_t>(0.65 * (sorted.size() - 1));
                    if (risk_mode == 1) return sorted[index];
                    double sum = 0.0;
                    for (size_t k = index; k < sorted.size(); ++k) sum += sorted[k];
                    return sum / (sorted.size() - index);
                };
                for (int a = 0; a < 2; ++a) {
                    current_scores[a] = risk_score(bonus_values, a);
                    next_scores[a] = risk_score(next, a);
                }
            }
            const auto current_log = OracleLogPolicy(current_scores, config.munchausen.entropy_tau.value);
            if (hard_actions.defined()) CHECK(hard_actions[b].item<int64_t>() == (next_scores[0] > next_scores[1] ? 0 : 1));
            const auto next_log = OracleLogPolicy(next_scores, config.munchausen.entropy_tau.value);
            const double selected_log = current_log[b];
            const double bonus = config.munchausen.alpha.value * std::clamp(selected_log, static_cast<double>(config.munchausen.clip_value_min), 0.0);
            expected_diagnostics[0] += selected_log / 2.0;
            expected_diagnostics[1] += (selected_log < config.munchausen.clip_value_min ? 1.0 : 0.0) / 2.0;
            expected_diagnostics[2] += bonus / 2.0;
            double soft_mean = 0.0;
            std::vector<double> targets;
            for (int k = 0; k < next.size(2); ++k) {
                double soft = 0.0;
                for (int a = 0; a < 2; ++a) {
                    const double probability = std::exp(next_log[a] / config.munchausen.entropy_tau.value);
                    const double value = next[b][a][k].item<double>();
                    soft += probability * ((tbo ? OracleHInv(value) : value) - next_log[a]);
                    if (k == 0) expected_diagnostics[3] -= probability * next_log[a] / config.munchausen.entropy_tau.value / 2.0;
                }
                soft_mean += soft / next.size(2);
                if (scenario == 2) {
                    const int hard_action = next_scores[0] > next_scores[1] ? 0 : 1;
                    const double hard_value = next[b][hard_action][k].item<double>();
                    CHECK(soft == Catch::Approx(tbo ? OracleHInv(hard_value) : hard_value).margin(2e-5));
                }
                const double raw_target = (b == 0 ? 0.1 : 0.2) + bonus + (b == 0 ? std::pow(0.9, 3) * soft : 0.0);
                targets.push_back(tbo ? OracleH(raw_target) : raw_target);
            }
            expected_diagnostics[4] += (soft_mean - std::max(next_means[0], next_means[1])) / 2.0;
            if (scenario == 2 && risk_mode == 0) CHECK(soft_mean == Catch::Approx(std::max(next_means[0], next_means[1])).margin(2e-5));
            double target_mean = 0.0;
            for (const double target_value : targets) target_mean += target_value / targets.size();
            CHECK(result->td_error[b].item<float>() == Catch::Approx(current[b][b].mean().item<double>() - target_mean).margin(3e-4));
            for (int i = 0; i < current.size(2); ++i) {
                const double tau = kind == "iqn" ? online->at(0).taus[b][i].item<double>() : (i + 0.5) / current.size(2);
                for (const double target_value : targets) {
                    const double diff = target_value - current[b][b][i].item<double>();
                    const double huber = std::abs(diff) < 1.0 ? 0.5 * diff * diff : std::abs(diff) - 0.5;
                    const double weight = kind == "none" ? 1.0 : std::abs(tau - (diff < 0.0 ? 1.0 : 0.0));
                    expected_loss += huber * weight / 2.0 / (kind == "iqn" ? targets.size() : current.size(2));
                }
            }
        }
        CHECK(result->loss.item<double>() == Catch::Approx(expected_loss).margin(5e-4));
        for (size_t i = 0; i < expected_diagnostics.size(); ++i) {
            const auto value = result->GetScalar(kMunchausenMetricKeys[i]);
            REQUIRE(value.has_value());
            CHECK(*value == Catch::Approx(expected_diagnostics[i]).margin(3e-4));
        }
        if (repeat > 0) {
            CHECK(torch::equal(result->td_error, previous_td));
            CHECK(result->loss.item<double>() == previous_loss);
        }
        previous_td = result->td_error.clone();
        previous_loss = result->loss.item<double>();
    }
}

TEST_CASE("Munchausen config validates dormant values and resolved conflicts", "[dqn][munchausen][config]")
{
    const bool enabled = GENERATE(false, true);
    ConfigData data;
    data.Set("DefaultDQNAgent.quantile_mode", "qr");
    data.Set("DefaultDQNAgent.learner.munchausen.enabled", enabled);
    data.Set("DefaultDQNAgent.learner.use_double_dqn", false);
    for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
        { "log_policy_mode", "invalid" }, { "alpha", "-0.01" }, { "alpha", "1.01" }, { "alpha", "nan" },
        { "entropy_tau", "0" }, { "entropy_tau", "-1" }, { "entropy_tau", "inf" },
        { "clip_value_min", "0.01" }, { "clip_value_min", "nan" } }) {
        auto invalid = data;
        const auto full_key = "DefaultDQNAgent.learner.munchausen." + key;
        invalid.Set(full_key, value);
        CHECK_THROWS_WITH(DefaultDQNAgentConfig(WithDefaultForwardConfig(invalid)), Catch::Matchers::ContainsSubstring("munchausen." + key));
    }
    auto double_data = data;
    double_data.Set("DefaultDQNAgent.learner.use_double_dqn", true);
    if (enabled) {
        CHECK_THROWS_WITH(DefaultDQNAgentConfig(WithDefaultForwardConfig(double_data)), Catch::Matchers::ContainsSubstring("munchausen.enabled=true")
            && Catch::Matchers::ContainsSubstring("use_double_dqn=true") && Catch::Matchers::ContainsSubstring("use_double_dqn=false"));
    } else CHECK_NOTHROW(DefaultDQNAgentConfig(WithDefaultForwardConfig(double_data)));
    for (const bool copied : { false, true }) {
        auto thompson = data;
        thompson.Set("DefaultDQNAgent.use_optimistic_target", copied);
        thompson.Set(copied ? "DefaultDQNAgent.actor.[train].policy.policy_type" : "DefaultDQNAgent.target_policy.policy_type", "ThompsonSampling");
        if (enabled) CHECK_THROWS_WITH(DefaultDQNAgentConfig(WithDefaultForwardConfig(thompson)), Catch::Matchers::ContainsSubstring("munchausen.enabled=true")
            && Catch::Matchers::ContainsSubstring("ThompsonSampling") && Catch::Matchers::ContainsSubstring("expected Greedy"));
        else CHECK_NOTHROW(DefaultDQNAgentConfig(WithDefaultForwardConfig(thompson)));
        if (copied) {
            thompson.Set("DefaultDQNAgent.target_policy.policy_type", "Greedy");
            CHECK_NOTHROW(DefaultDQNAgentConfig(WithDefaultForwardConfig(thompson)));
        }
    }
    data.Set("DefaultDQNAgent.use_optimistic_target", true);
    data.Set("DefaultDQNAgent.actor.[train].policy.policy_type", "UQE");
    CHECK(DefaultDQNAgentConfig(WithDefaultForwardConfig(data)).target_policy.policy_type == "UQE");
    CHECK_FALSE(RainbowAgentConfig(ConfigData{}).learner.munchausen.enabled);
    anet::rl::dqn::BatchUpdateResult empty;
    for (const auto* key : kMunchausenMetricKeys) {
        REQUIRE(empty.GetScalar(key).has_value());
        CHECK(std::isnan(*empty.GetScalar(key)));
    }
    CHECK_FALSE(empty.GetScalar("unknown_munchausen_key").has_value());
}

TEST_CASE("Munchausen target capture exposes only next state rows", "[dqn][munchausen][capture]")
{
    const std::string kind = GENERATE("none", "qr", "iqn");
    const std::string mode = GENERATE("target", "online", "online_reuse");
    const bool per = GENERATE(false, true);
    const bool repeat = GENERATE(false, true);
    CAPTURE(kind, mode, per, repeat);
    const torch::Device device(torch::kCPU);
    auto online = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(kind, false, device, online, target);
    LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = kind;
    config.num_quantiles = 3;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 3;
    config.munchausen.enabled = true;
    config.munchausen.log_policy_mode = mode;
    config.use_double_dqn = false;
    config.per.enabled = per;
    config.use_n_step = false;
    config.use_rb_prefetch = false;
    config.use_fused_optimizer = false;
    config.replay_capacity = 8;
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1;
    config.final_feature_branch_key = "feature";
    ActionPolicyConfig policy_config;
    policy_config.quantile_mode = kind;
    auto policy = std::make_shared<EpsilonGreedyActionPolicy>(policy_config);
    const auto spec = SoftEnvSpec();
    const auto update = [&]<typename ConcreteLearner>() {
        ConcreteLearner learner(config, model, nullptr, BatchEnvSpec{ 2, 2 }, spec,
            device, 67030, kTestAgentSeed, policy, LearnerForwardResources{}, 67031);
        learner.ConfigureScalarMetricSubscriptions({
            ScalarMetricSubscription{ .source_key = "plasticity_feature_norm", .event = EventType::LEARN,
                .interval = 1, .scope = RunnerScope::TRAIN },
            ScalarMetricSubscription{ .source_key = "plasticity_target_feature_norm", .event = EventType::LEARN,
                .interval = 1, .scope = RunnerScope::TRAIN },
        });
        online->clear();
        target->clear();
        const auto samples = SoftSamples(device);
        const auto flags = torch::zeros({ 2 }, torch::kBool);
        const BatchExperience experience(BatchState(samples.obs, flags, flags, torch::ones_like(flags)),
            std::make_shared<BatchActionInfo>(samples.actions), samples.target_returns,
            // truncatedは最終観測をstorageへ確定するため、1回のPushでnext特徴を含めてsample可能になる。
            BatchState(samples.next_state.next_obs, flags, torch::ones_like(flags), flags));
        // 同じ表を使う 2 回目も、取得した特徴はその回の bootstrap 行に限る。
        if (repeat) {
            REQUIRE(learner.UpdateFromBatch(StepCounts{ .exp_step = 2 }, experience).size() == 1);
            online->clear();
            target->clear();
        }
        return learner.UpdateFromBatch(StepCounts{ .exp_step = repeat ? 4u : 2u }, experience);
    };
    const auto results = kind == "none" ? update.operator()<TDLearner>()
        : kind == "qr" ? update.operator()<QRLearner>() : update.operator()<IQNLearner>();
    REQUIRE(results.size() == 1);
    const auto result = std::dynamic_pointer_cast<const anet::rl::dqn::BatchUpdateResult>(results.front());
    REQUIRE(result);
    REQUIRE(target->size() == 1);
    const auto next_features = mode == "target" ? target->at(0).features.narrow(0, 2, 2) : target->at(0).features;
    CHECK(torch::equal(result->plasticity_target_features, next_features));
    CHECK(torch::equal(result->plasticity_features, online->at(0).features));
    CHECK(result->plasticity_target_features.sizes() == torch::IntArrayRef({ 2, 2 }));
    CHECK(std::isfinite(*result->GetScalar("plasticity_target_feature_norm")));
    for (const auto* key : kMunchausenMetricKeys) CHECK(std::isfinite(*result->GetScalar(key)));
    if (per) CHECK(result->per_priorities.numel() == 2);
}

TEST_CASE("DQN masks keep gaps independent of illegal values", "[dqn][rfd0222]")
{
    LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.use_amp = config.use_tbo = config.per.enabled = config.use_fused_optimizer = false;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    auto online = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(ActionPolicyConfig::kQuantileModeNone, false, torch::kCPU, online, target);
    TDLearner learner(config, model, nullptr, BatchEnvSpec{.num_envs = 2, .num_threads = 2}, SoftEnvSpec(), torch::kCPU,
        67010, kTestAgentSeed, std::make_shared<EpsilonGreedyActionPolicy>(ActionPolicyConfig{}), LearnerForwardResources{}, 67011);
    auto samples = SoftSamples(torch::kCPU);
    samples.obs.Set(ObsKeys::kVector, torch::tensor({{1.f, 100.f}, {3.f, 4.f}}));
    samples.obs.Set(ObsKeys::kActionMask, torch::tensor({{true, false}, {true, true}}));
    auto result = learner.UpdateFromSamples(samples);
    constexpr char kGap[] = "q_gap";
    CHECK(*result->GetScalar(kGap) == Catch::Approx(0.625f));
    samples.obs.Set(ObsKeys::kActionMask, torch::eye(2).to(torch::kBool));
    CHECK(std::isnan(*learner.UpdateFromSamples(samples)->GetScalar(kGap)));
    constexpr char maximum[] = "q_max_mean";
    samples.obs.Set(ObsKeys::kActionMask, torch::tensor({{true, false}, {false, false}}));
    const auto partial = learner.UpdateFromSamples(samples);
    CHECK(*partial->GetScalar(maximum) == *partial->GetScalar("q_max_max"));
    samples.obs.Set(ObsKeys::kActionMask, torch::zeros({2, 2}, torch::kBool));
    CHECK(std::isnan(*learner.UpdateFromSamples(samples)->GetScalar(maximum)));
}

TEST_CASE("Munchausen clip ratio counts strictly below the lower boundary", "[dqn][munchausen][clip]")
{
    MunchausenValues config;
    config.entropy_tau = 0.03f;
    config.clip_value_min = -2.0f;
    const auto scores = torch::tensor({ { 0.0f, 2.0f }, { 0.0f, 3.0f }, { 0.0f, 2.0f } });
    const auto actions = torch::tensor({ 0, 0, 1 }, torch::kInt64);
    const auto terms = MakeMunchausenTargetTerms(scores, scores, scores, actions, config);
    CHECK(torch::allclose(terms.bonus, torch::tensor({ -1.8f, -1.8f, 0.0f })));
    CHECK(terms.diagnostics[1].item<float>() == Catch::Approx(1.0 / 3.0));
}


TEST_CASE("Replay fit TD and quantile losses match independent fixed-distribution oracles", "[dqn][replay_fit][oracle]")
{
    const std::string kind = GENERATE("none", "qr", "iqn");
    const bool double_dqn = GENERATE(false, true);
    CAPTURE(kind, double_dqn);
    auto online = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(kind, false, torch::kCPU, online, target);
    LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = kind;
    config.num_quantiles = 3;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 3;
    config.replay_fit.iqn.num_taus = 5;
    config.replay_fit.probe.batch_size = 1;
    config.replay_capacity = 32;
    config.replay_batch_size = 2;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;
    config.update_warmup_steps = 6;
    config.per.enabled = false;
    config.use_n_step = false;
    config.use_td_clip = false;
    config.use_double_dqn = double_dqn;
    config.gamma.value = 0.9f;
    config.quantile_huber_kappa = 2.0f;
    ActionPolicyConfig policy_config;
    policy_config.quantile_mode = kind;
    auto policy = std::make_shared<EpsilonGreedyActionPolicy>(policy_config);
    std::shared_ptr<const anet::rl::BatchUpdateResult> measured;
    const auto run = [&]<typename ConcreteLearner>() {
        ConcreteLearner learner(config, model, nullptr, BatchEnvSpec{ 2, 2 }, SoftEnvSpec(),
            torch::kCPU, 73041, kTestAgentSeed, policy, LearnerForwardResources{}, 73042);
        std::vector<ScalarMetricSubscription> subscriptions;
        for (const auto* key : kReplayFitMetricKeys) subscriptions.push_back(ScalarMetricSubscription{
            .source_key = key, .event = EventType::LEARN, .target = EventField::UPDATE_RESULT,
            .interval = 1, .scope = RunnerScope::TRAIN });
        learner.ConfigureScalarMetricSubscriptions(subscriptions);
        const auto flags = torch::zeros({ 2 }, torch::kBool);
        const TensorDict obs{ { ObsKeys::kVector, torch::tensor({ { 1.0f, 3.0f }, { 1.0f, 3.0f } }) } };
        for (step_t step = 0; step <= 3; ++step) {
            const auto episode_start = step == 0 ? torch::ones_like(flags) : flags;
            const BatchExperience experience(BatchState(obs, flags, flags, episode_start),
                std::make_shared<BatchActionInfo>(torch::zeros({ 2 }, torch::kInt64)),
                torch::full({ 2 }, 0.1f), BatchState(obs, flags, flags, flags));
            const auto results = learner.UpdateFromBatch(StepCounts{ .exp_step = 2 * step }, experience);
            if (!results.empty()) measured = results.front();
        }
    };
    if (kind == "none") run.operator()<TDLearner>();
    else if (kind == "qr") run.operator()<QRLearner>();
    else run.operator()<IQNLearner>();
    REQUIRE(measured);
    // IQNのonline平均は同点なのでDouble DQNはaction 0を選ぶ。他はaction 1。
    // 実装helperを使わず全ペアをdoubleで積算する。
    const std::vector<double> taus = kind == "qr" ? std::vector<double>{ 0.9, 0.1, 0.4 }
        : std::vector<double>{ 0.1, 0.3, 0.5, 0.7, 0.9 };
    double td = 4.5, loss = 4.0;
    if (kind != "none") {
        const auto next_value = [&](double tau) {
            return kind == "iqn" && double_dqn ? 2.0 + 6.0 * tau : 8.0 - 2.0 * tau;
        };
        double current_mean = 0.0, target_mean = 0.0;
        loss = 0.0;
        for (size_t i = 0; i < taus.size(); ++i) {
            const double current = 1.0 + 6.0 * taus[i];
            current_mean += current / taus.size();
            target_mean += (0.1 + 0.9 * next_value(taus[i])) / taus.size();
            const double weight_tau = kind == "qr" ? (i + 0.5) / taus.size() : taus[i];
            for (const double tau : taus) {
                const double delta = 0.1 + 0.9 * next_value(tau) - current;
                const double absolute = std::abs(delta);
                const double huber = absolute < 2.0 ? 0.5 * delta * delta : 2.0 * (absolute - 1.0);
                loss += std::abs(weight_tau - (delta < 0.0 ? 1.0 : 0.0)) * huber / taus.size()
                    / (kind == "iqn" ? 2.0 : 1.0);
            }
        }
        td = std::abs(current_mean - target_mean);
    }
    for (const auto* key : { "replay_fit_unsampled_td_mean", "replay_fit_sampled_td_mean", "replay_fit_uniform_td_mean" })
        CHECK(*measured->GetScalar(key) == Catch::Approx(td).margin(1e-5));
    for (const auto* key : { "replay_fit_unsampled_loss_mean", "replay_fit_sampled_loss_mean" })
        CHECK(*measured->GetScalar(key) == Catch::Approx(loss).margin(1e-5));
    CHECK(*measured->GetScalar("replay_fit_unsampled_td_ratio") == Catch::Approx(1.0));
    CHECK(*measured->GetScalar("replay_fit_unsampled_loss_ratio") == Catch::Approx(1.0));
}

TEST_CASE("Replay fit preserves stochastic training and uses fixed eval distributions", "[dqn][replay_fit][noninterference]")
{
    const std::string kind = GENERATE("none", "qr", "iqn");
    const std::string mode = GENERATE("off", "target", "online", "online_reuse");
    const bool tbo = GENERATE(false, true);
    const bool risk = GENERATE(false, true);
    if (kind == "none" && risk) return;
    CAPTURE(kind, mode, tbo, risk);
    std::vector<torch::Tensor> reference;
    for (const bool enabled : { false, true }) {
        torch::manual_seed(73011);
        auto online = std::make_shared<std::vector<SoftForward>>();
        auto target = std::make_shared<std::vector<SoftForward>>();
        SoftOracleModel model(kind, tbo, torch::kCPU, online, target, true);
        LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.quantile_mode = kind;
        config.num_quantiles = 3;
        config.iqn.current_taus.num_taus = 4;
        config.iqn.target_taus.num_taus = 3;
        config.replay_fit.iqn.num_taus = 5;
        config.replay_fit.probe.batch_size = 1;
        config.replay_capacity = 32;
        config.replay_batch_size = 2;
        config.update_interval = 1;
        config.replay_ratio = -1.0f;
        config.update_warmup_steps = 8;
        config.per.enabled = true;
        config.use_tbo = tbo;
        config.munchausen.enabled = mode != "off";
        config.munchausen.log_policy_mode = mode == "off" ? "target" : mode;
        config.use_double_dqn = mode == "off";
        ActionPolicyConfig policy_config;
        policy_config.quantile_mode = kind;
        policy_config.use_amp = true;
        policy_config.use_amp_bf16 = true;
        policy_config.uqe.tau.value = 0.65f;
        policy_config.uqe.tau.start = 0.65f;
        policy_config.spatial.uqe.tau.first.value = 0.65f;
        policy_config.uqe.tau.end = 0.65f;
        policy_config.spatial.uqe.tau.last.value = 0.65f;
        policy_config.tau_rule.num_taus = 4;
        policy_config.full_distribution_query.enabled = true;
        policy_config.full_distribution_query.tau_rule.num_taus = 3;
        std::shared_ptr<ActionPolicy> policy = risk
            ? std::shared_ptr<ActionPolicy>(std::make_shared<UQEActionPolicy>(policy_config))
            : std::shared_ptr<ActionPolicy>(std::make_shared<EpsilonGreedyActionPolicy>(policy_config));
        std::vector<torch::Tensor> observed;
        const auto keep = [&](const torch::Tensor& value) { observed.push_back(value.detach().clone()); };
        const auto run = [&]<typename ConcreteLearner>() {
            ConcreteLearner learner(config, model, nullptr, BatchEnvSpec{ 2, 2 }, SoftEnvSpec(),
                torch::kCPU, 73012, kTestAgentSeed, policy, LearnerForwardResources{}, 73013);
            std::vector<ScalarMetricSubscription> subscriptions;
            if (enabled) for (const auto* key : kReplayFitMetricKeys) subscriptions.push_back(ScalarMetricSubscription{
                .source_key = key, .event = EventType::LEARN, .target = EventField::UPDATE_RESULT,
                .interval = 1, .scope = RunnerScope::TRAIN });
            learner.ConfigureScalarMetricSubscriptions(subscriptions);
            const auto samples = SoftSamples(torch::kCPU);
            const auto flags = torch::zeros({ 2 }, torch::kBool);
            for (step_t step = 0; step < 9; ++step) {
                online->clear();
                target->clear();
                const auto episode_start = step == 0 ? torch::ones_like(flags) : flags;
                const auto results = learner.UpdateFromBatch(StepCounts{ .exp_step = 2 * step },
                    BatchExperience(BatchState(samples.obs, flags, flags, episode_start),
                        std::make_shared<BatchActionInfo>(samples.actions), samples.target_returns,
                        BatchState(samples.obs, flags, flags, flags)));
                for (const auto& base : results) {
                    const auto result = std::dynamic_pointer_cast<const anet::rl::dqn::BatchUpdateResult>(base);
                    REQUIRE(result);
                    keep(result->td_error);
                    keep(result->loss);
                    keep(result->per_priorities);
                    for (const auto& network : { model.GetOnlineNetwork(), model.GetTargetNetwork() }) {
                        CHECK_FALSE(network->is_training());
                        for (const auto& tensor : network->parameters()) keep(tensor);
                        for (const auto& tensor : network->buffers()) keep(tensor);
                    }
                    if (enabled) {
                        CHECK(std::isfinite(*result->GetScalar("replay_fit_sampled_td_mean")));
                        CHECK(std::isfinite(*result->GetScalar("replay_fit_sampled_loss_mean")));
                        if (kind == "iqn") {
                            // 診断currentはK=5の全範囲midpointを使い、trainのN=4と区別できる。
                            REQUIRE(online->front().taus.size(1) == 5);
                            CHECK_FALSE(online->front().training);
                            CHECK_FALSE(online->front().grad_enabled);
                            CHECK(torch::allclose(online->front().taus[0], torch::tensor({ 0.1f, 0.3f, 0.5f, 0.7f, 0.9f })));
                        }
                    }
                }
                keep(learner.GetRandomGenerator()->GetTorchGenerator(torch::kCPU).get_state());
            }
        };
        if (kind == "none") run.operator()<TDLearner>();
        else if (kind == "qr") run.operator()<QRLearner>();
        else run.operator()<IQNLearner>();
        if (!enabled) reference = std::move(observed);
        else {
            REQUIRE(observed.size() == reference.size());
            for (size_t i = 0; i < observed.size(); ++i) {
                CAPTURE(i);
                CHECK(torch::equal(observed[i], reference[i]));
            }
        }
    }
}

TEST_CASE("DQN target evaluation preserves the RFD0073 pre-change baseline", "[dqn][replay_fit_baseline]")
{
    // 明示指定された検証出力先へ、公開結果とnetwork境界のTensorを損失なく保存する。
    const char* output_dir = std::getenv("ANET_RFD0073_BASELINE_DIR");
    if (output_dir == nullptr) return;
    std::filesystem::create_directories(output_dir);
    const std::string kind = GENERATE("none", "qr", "iqn");
    const std::string mode = GENERATE("off", "target", "online", "online_reuse");
    const bool tbo = GENERATE(false, true);
    const bool per = GENERATE(false, true);
    const bool risk = GENERATE(false, true);
    if (kind == "none" && risk) return;
    CAPTURE(kind, mode, tbo, per, risk);
    const auto name = kind + "_" + mode + "_" + std::to_string(tbo) + "_" + std::to_string(per) + "_" + std::to_string(risk);
    std::ofstream output(std::filesystem::path(output_dir) / (name + ".bin"), std::ios::binary);
    REQUIRE(output.good());
    const auto write_tensor = [&](const torch::Tensor& tensor) {
        const int64_t rank = tensor.defined() ? tensor.dim() : -1;
        output.write(reinterpret_cast<const char*>(&rank), sizeof(rank));
        if (rank < 0) return;
        const auto cpu = tensor.detach().to(torch::kCPU).contiguous();
        const auto dtype = static_cast<int>(cpu.scalar_type());
        output.write(reinterpret_cast<const char*>(&dtype), sizeof(dtype));
        for (const int64_t size : cpu.sizes()) output.write(reinterpret_cast<const char*>(&size), sizeof(size));
        output.write(reinterpret_cast<const char*>(cpu.const_data_ptr()), static_cast<std::streamsize>(cpu.nbytes()));
    };

    // 方式・target・PER・TBOごとに独立seedから同じ更新系列を作る。
    const torch::Device device(torch::kCPU);
    LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = kind;
    config.num_quantiles = 3;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 3;
    config.iqn.current_taus.sample_mode = "random";
    config.iqn.target_taus.sample_mode = "random";
    config.munchausen.enabled = mode != "off";
    config.munchausen.log_policy_mode = mode == "off" ? "target" : mode;
    config.use_double_dqn = mode == "off";
    config.use_tbo = tbo;
    config.use_amp = false;
    config.use_td_clip = true;
    config.td_clip_value = 1.0f;
    config.per.enabled = per;
    config.replay_capacity = 8;
    config.replay_batch_size = 2;
    config.update_warmup_steps = 1000;
    config.gamma.value = 0.9f;
    auto online = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(kind, tbo, device, online, target);
    ActionPolicyConfig policy_config;
    policy_config.quantile_mode = kind;
    policy_config.epsilon.value = 0.0f;
    policy_config.epsilon.start = 0.0f;
    policy_config.spatial.epsilon.first.value = 0.0f;
    policy_config.epsilon.end = 0.0f;
    policy_config.spatial.epsilon.last.value = 0.0f;
    policy_config.uqe.tau.value = 0.65f;
    policy_config.uqe.tau.start = 0.65f;
    policy_config.spatial.uqe.tau.first.value = 0.65f;
    policy_config.uqe.tau.end = 0.65f;
    policy_config.spatial.uqe.tau.last.value = 0.65f;
    policy_config.uqe.use_tail_mean = true;
    policy_config.tau_rule.num_taus = 5;
    policy_config.tau_rule.sample_mode = "random";
    std::shared_ptr<ActionPolicy> policy = risk
        ? std::shared_ptr<ActionPolicy>(std::make_shared<UQEActionPolicy>(policy_config))
        : std::shared_ptr<ActionPolicy>(std::make_shared<EpsilonGreedyActionPolicy>(policy_config));
    const auto run = [&]<typename ConcreteLearner>() {
        ConcreteLearner learner(config, model, nullptr, BatchEnvSpec{ 2, 2 }, SoftEnvSpec(),
            device, 73001, kTestAgentSeed, policy, LearnerForwardResources{}, 73002);
        // PER更新の対象slotを公開収集経路から用意し、実在する第1世代keyを使用する。
        const auto initial = SoftSamples(device);
        const auto flags = torch::zeros({ 2 }, torch::kBool);
        for (step_t step = 0; step < 3; ++step) {
            const auto episode_start = step == 0 ? torch::ones_like(flags) : flags;
            learner.UpdateFromBatch(StepCounts{ .exp_step = step }, BatchExperience(
                BatchState(initial.obs, flags, flags, episode_start),
                std::make_shared<BatchActionInfo>(initial.actions), initial.target_returns,
                BatchState(initial.next_state.next_obs, flags, flags, flags)));
        }
        online->clear();
        target->clear();
        for (int step = 0; step < 4; ++step) {
            auto samples = SoftSamples(device);
            samples.is_weights = torch::tensor({ 0.25f, 1.0f });
            samples.replay_item_keys = torch::tensor({ 8, 12 }, torch::kInt64);
            const auto result = learner.UpdateFromSamples(samples);
            write_tensor(result->td_error);
            write_tensor(result->munchausen_diagnostics);
            for (const char* key : { "loss", "td_mean", "td_std", "q_mean", "q_std" }) {
                const auto scalar = result->GetScalar(key);
                write_tensor(scalar ? torch::tensor(*scalar) : torch::Tensor());
            }
            for (const auto& value : model.GetOnlineNetwork()->parameters()) write_tensor(value);
            for (const auto& value : model.GetTargetNetwork()->parameters()) write_tensor(value);
            for (const auto& value : model.GetOnlineNetwork()->buffers()) write_tensor(value);
            for (const auto& value : model.GetTargetNetwork()->buffers()) write_tensor(value);
        }
        write_tensor(learner.GetRandomGenerator()->GetTorchGenerator(device).get_state());
        // taus の配置も含めてforward順序、値、mode、勾配有効状態を記録する。
        for (const auto& records : { online, target }) {
            const int64_t count = static_cast<int64_t>(records->size());
            output.write(reinterpret_cast<const char*>(&count), sizeof(count));
            for (const auto& record : *records) {
                output.put(record.training ? 1 : 0);
                output.put(record.grad_enabled ? 1 : 0);
                write_tensor(record.values);
                write_tensor(record.taus);
                write_tensor(record.features);
            }
        }
    };
    if (kind == "none") run.operator()<TDLearner>();
    else if (kind == "qr") run.operator()<QRLearner>();
    else run.operator()<IQNLearner>();
    REQUIRE(output.good());
}

TEST_CASE("RFD0125 Bellman target preserves returns, discounts, and terminal bonuses", "[dqn][munchausen][rfd0125]")
{
    // 既存の構築経路を使い、共通の式の入出力だけをテスト側で公開する。
    class BellmanTargetReader final : public anet::rl::dqn::Learner {
    public:
        using anet::rl::dqn::Learner::Learner;
        using anet::rl::dqn::Learner::MakeBellmanTarget;
    };
    constexpr int kBatchSize = 2;
    const bool quantiles = GENERATE(false, true);
    const bool with_bonus = GENERATE(false, true);
    const bool tbo = GENERATE(false, true);
    const bool terminal = GENERATE(false, true);
    CAPTURE(quantiles, with_bonus, tbo, terminal);

    const std::string kind = quantiles ? "qr" : "none";
    auto config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = kind;
    config.replay_batch_size = kBatchSize;
    config.per.enabled = false;
    config.use_tbo = tbo;
    config.tbo_epsilon = 0.001f;
    config.gamma.value = 0.5f;
    auto online = std::make_shared<std::vector<SoftForward>>();
    auto target = std::make_shared<std::vector<SoftForward>>();
    SoftOracleModel model(kind, tbo, torch::kCPU, online, target);
    ActionPolicyConfig policy_config;
    policy_config.quantile_mode = kind;
    const auto policy = std::make_shared<EpsilonGreedyActionPolicy>(policy_config);
    const auto spec = SoftEnvSpec();
    BellmanTargetReader learner(config, model,
        BatchEnvSpec{ .num_envs = kBatchSize, .num_threads = 2 }, spec,
        torch::kCPU, 12501, kTestAgentSeed, policy, LearnerForwardResources{}, 12502);
    auto samples = SoftSamples(torch::kCPU);
    samples.target_returns = torch::tensor({ 1.25f, -2.0f });
    samples.n_steps = torch::tensor({ 1, 3 }, torch::kInt64);
    samples.next_state.terminals = torch::tensor({ terminal, !terminal }, torch::kBool);
    auto bootstrap = quantiles
        ? torch::tensor({ { 4.0f, 8.0f, 12.0f }, { 16.0f, 20.0f, 24.0f } })
        : torch::tensor({ 4.0f, 16.0f });
    bootstrap.set_requires_grad(true);
    const auto bonus = with_bonus ? torch::tensor({ -0.5f, -0.75f }) : torch::Tensor();
    const auto result = learner.MakeBellmanTarget(samples, bootstrap, bonus);
    REQUIRE(result.sizes() == bootstrap.sizes());
    CHECK(result.scalar_type() == torch::kFloat32);
    CHECK_FALSE(result.requires_grad());
    for (int64_t row = 0; row < kBatchSize; ++row) {
        for (int64_t column = 0; column < (quantiles ? 3 : 1); ++column) {
            const double next = (row == 0 ? 4.0 : 16.0) + 4.0 * column;
            double expected = row == 0 ? 1.25 : -2.0;
            if (with_bonus) expected += row == 0 ? -0.5 : -0.75;
            const bool done = row == 0 ? terminal : !terminal;
            if (!done) expected += (row == 0 ? 0.5 : 0.125) * next;
            if (tbo) expected = OracleH(expected);
            const float actual = quantiles ? result[row][column].item<float>() : result[row].item<float>();
            CAPTURE(row, column, expected);
            CHECK(actual == Catch::Approx(expected).margin(5e-6));
        }
    }
}
