#include "anet/test/catch.hpp"
#include <ATen/record_function.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/ThreadLocalDebugInfo.h>
#include "anet/test/nn.hpp"
#include "anet/nn_util.hpp"
#include "anet/tensor_check.hpp"
#include "dqn_fixture_test.hpp"
constexpr char kTopLossKey[] = "top_episode_lb_loss";
constexpr char kTopActiveKey[] = "top_episode_lb_active";
constexpr char kPerWeightMean[] = "per_is_weight_mean";
constexpr char kTdMeanKey[] = "td_mean";
constexpr char kLossKey[] = "loss";
constexpr char kTrueValue[] = "true";
constexpr char kNoneMode[] = "none";
constexpr char kValueNorm[] = "state_value_grad_norm";
constexpr char kValueLinearBlock[] = "Linear";
constexpr char kTopEpisodeQrBias[] = "head.linear.bias";
constexpr rl::BatchEnvSpec kTopEpisodeSingleLane{.num_envs = 1, .num_threads = 1};

namespace {
    enum class ValueCase { Q, Skip, SkipSplit, Combined, Heads, HeadsSplit };

    class ValueLearnerProbe final : public dqn::Learner {
    public:
        using dqn::Learner::Learner;
    public:
        void Prepare(const rl::EnvSpec& env)
        {
            SetupReplayBuffer(kTopEpisodeSingleLane, env, 235);
            SetupOptimizer();
        }
    public:
        std::shared_ptr<dqn::BatchUpdateResult> UpdateFromSamples(const rl::ExperienceSamples& samples) override
        {
            rows = samples.replay_item_keys.clone();
            returns = samples.target_returns;
            info = samples.info;
            return dqn::Learner::UpdateFromSamples(samples);
        }
    public:
        auto& GetPrimary() { return *optimizer_; }
        auto& GetValue() { return *state_value_optimizer_; }
        bool HasValueOptimizer() const { return state_value_optimizer_ != nullptr; }
    public:
        torch::Tensor rows;
        torch::Tensor returns;
        anet::TensorDict info;
    };

    struct ValueTraining {
        explicit ValueTraining(ValueCase mode, bool enabled, dqn::LearnerConfig config, torch::Device device = torch::kCPU)
        {
            torch::manual_seed(235);
            const auto env = MakeLearnerEnvSpec();
            const anet::nn::WeightInitConfig init;
            config.intrinsic.decomposed = mode == ValueCase::Heads || mode == ValueCase::HeadsSplit;
            config.intrinsic.feature_gradient = mode == ValueCase::HeadsSplit
                ? dqn::LearnerConfig::kFeatureGradientSplit : dqn::LearnerConfig::kFeatureGradientMerge;
            config.skip.feature_gradient = mode == ValueCase::SkipSplit
                ? dqn::LearnerConfig::kFeatureGradientSplit : dqn::LearnerConfig::kFeatureGradientMerge;
            config.current = {};
            config.target = {};
            config.use_amp = device.is_cuda() && config.use_amp;
            config.use_fused_optimizer = config.use_n_step = config.use_rb_prefetch = false;
            config.replay_capacity = 64;
            config.update_warmup_steps = 4;
            config.update_interval = 1;
            config.replay_ratio = -1;
            config.final_feature_branch_key = kFixtureMainBranch;
            anet::ConfigData data;
            data.Set("net.block.[Shared].type", kValueLinearBlock);
            data.Set("net.block.[Shared].linear.out_features", 2);
            if (mode == ValueCase::Combined) data.Set("net.block.[Shared].weight_norm.mode", "spectral");
            data.Set("net.block.[Flatten].type", kFixtureFlatten);
            data.Set("net.branch.[main].bind", kVectorKey);
            data.Set("net.branch.[main].structure", "Flatten > Shared");
            data.Set("net.body.output.[features]", kFixtureMainBranch);
            std::shared_ptr<anet::nn::NetworkHeadFactory> head = std::make_shared<dqn::LinearHeadFactory>(1, init);
            if (config.intrinsic.decomposed)
                head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(1, init),
                    std::make_shared<dqn::LinearHeadFactory>(1, init), false, false,
                    anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
            anet::nn::NetworkConfig features;
            features.output_keys[anet::nn::kKey_DefaultOutput] = anet::nn::kKey_DefaultOutput;
            dqn::StateValueNetworkDefinition value{.network_config = features,
                .head_factory = std::make_shared<dqn::StateValueHeadFactory>(init), .seed = 20235};
            dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = features,
                .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, dqn::SkipNetworkMode::ActionOut, kNoneMode, 1, init), .seed = 99};
            model = std::make_unique<dqn::NetworkModel>(dqn::NetworkModelConfig{}, device, anet::nn::NetworkConfig(data),
                env.state_spec.obs_spec, 1, head, false, 235, mode == ValueCase::Skip || mode == ValueCase::SkipSplit ? &skip : nullptr,
                enabled ? &value : nullptr);
            learner = std::make_unique<ValueLearnerProbe>(config, *model, kTopEpisodeSingleLane, env, device, 235,
                kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), dqn::LearnerForwardResources{});
            learner->Prepare(env);
        }
        std::unique_ptr<dqn::NetworkModel> model;
        std::unique_ptr<ValueLearnerProbe> learner;
    };
} // namespace

static void CheckStateValueControl(const std::vector<torch::Tensor>& left, const std::vector<torch::Tensor>& right)
{
    REQUIRE(left.size() == right.size());
    for (size_t i = 0; i < left.size(); ++i) CHECK(left[i].equal(right[i]));
}



TEST_CASE("Stop preserves replay draws, Q optimizer moments and both sets of Q weights", "[dqn][rfd0235][value_control]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(ValueCase::Q, ValueCase::Skip, ValueCase::SkipSplit, ValueCase::Combined, ValueCase::Heads, ValueCase::HeadsSplit);
    CAPTURE(static_cast<int>(mode));
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 4;
    config.per.enabled = true;
    ValueTraining active(mode, true, config), control(mode, false, config);
    REQUIRE(active.learner->HasValueOptimizer());
    REQUIRE_FALSE(control.learner->HasValueOptimizer());
    REQUIRE_FALSE(control.model->GetStateValueNetworks().value);
    int count = 0;
    for (rl::step_t t = 0; t < 48 && count < 20; ++t) {
        auto exp = MakeDeterminismExperience(t, 1);
        const auto raw = exp.reward;
        const auto bonus = torch::full_like(raw, 0.25f);
        if (mode == ValueCase::Combined) exp.reward = raw + bonus;
        if (mode == ValueCase::Heads || mode == ValueCase::HeadsSplit) exp.reward = torch::stack({raw, bonus}, 1);
        const auto b = control.learner->UpdateFromBatch({.exp_step = t}, exp, 0.5f);
        exp.reward = torch::cat({exp.reward.reshape({1, -1}), raw.unsqueeze(1)}, 1);
        const auto a = active.learner->UpdateFromBatch({.exp_step = t}, exp, 0.5f);
        REQUIRE(a.size() == b.size());
        if (a.empty()) continue;
        CHECK(active.learner->rows.equal(control.learner->rows));
        CHECK_FALSE(control.learner->info.Contains(dqn::kStateValueReturn));
        CHECK_FALSE(control.learner->info.Contains(dqn::kStateValueKnown));
        CHECK(active.learner->info.Contains(dqn::kStateValueReturn));
        CHECK(active.learner->info.Contains(dqn::kStateValueKnown));
        const auto components = mode == ValueCase::Heads || mode == ValueCase::HeadsSplit ? 2 : 1;
        CHECK(control.learner->returns.numel() == config.replay_batch_size * components);
        CHECK(active.learner->returns.reshape({config.replay_batch_size, -1}).narrow(1, 0, components)
            .equal(control.learner->returns.reshape({config.replay_batch_size, components})));
        const auto x = std::dynamic_pointer_cast<const dqn::BatchUpdateResult>(a.front());
        const auto y = std::dynamic_pointer_cast<const dqn::BatchUpdateResult>(b.front());
        REQUIRE(x);
        REQUIRE(y);
        CHECK(x->per_priorities.equal(y->per_priorities));
        CheckStateValueControl(active.model->GetOnlineParameters(), control.model->GetOnlineParameters());
        CheckStateValueControl(active.model->GetTargetNetwork()->parameters(), control.model->GetTargetNetwork()->parameters());
        auto& left = active.learner->GetPrimary();
        auto& right = control.learner->GetPrimary();
        REQUIRE(left.state().size() == right.state().size());
        for (size_t g = 0; g < left.param_groups().size(); ++g) {
            const auto& pa = left.param_groups()[g].params();
            const auto& pb = right.param_groups()[g].params();
            REQUIRE(pa.size() == pb.size());
            for (size_t i = 0; i < pa.size(); ++i) {
                const auto u = left.state().find(pa[i].unsafeGetTensorImpl());
                const auto v = right.state().find(pb[i].unsafeGetTensorImpl());
                REQUIRE((u == left.state().end()) == (v == right.state().end()));
                if (u == left.state().end()) continue;
                const auto& first = static_cast<const torch::optim::AdamWParamState&>(*u->second);
                const auto& second = static_cast<const torch::optim::AdamWParamState&>(*v->second);
                CHECK(first.step() == second.step());
                CHECK(first.exp_avg().equal(second.exp_avg()));
                CHECK(first.exp_avg_sq().equal(second.exp_avg_sq()));
            }
        }
        ++count;
    }
    CHECK(count == 20);
}

TEST_CASE("Merged state value gradients reach only the primary backward", "[dqn][rfd0235][value_merge]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(ValueCase::Q, ValueCase::SkipSplit, ValueCase::HeadsSplit);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.per.enabled = config.use_grad_clip = false;
    config.state_value.feature_gradient = dqn::LearnerConfig::kFeatureGradientMerge;
    config.state_value.loss_weight = 2.f;
    ValueTraining active(mode, true, config), control(mode, false, config);
    auto batch = MakeAutocastProbeSamples(torch::kCPU);
    batch.next_state.terminals.fill_(true);
    batch.info.Set(dqn::kStateValueReturn, torch::tensor({2.f, 3.f}));
    batch.info.Set(dqn::kStateValueKnown, torch::ones({2}, torch::kBool));
    if (mode == ValueCase::HeadsSplit)
        batch.target_returns = torch::stack({batch.target_returns, batch.target_returns * 2.f}, 1);
    if (mode == ValueCase::SkipSplit) {
        batch.window.lengths = batch.window.max_lengths = batch.n_steps;
        batch.window.returns = batch.target_returns;
        batch.window.next_obs = batch.next_state.next_obs;
        batch.window.terminals = batch.next_state.terminals;
        batch.window.truncated = torch::zeros_like(batch.window.terminals);
    }
    const auto shared = [](ValueTraining& training) -> torch::Tensor {
        for (const auto& entry : training.model->GetOnlineNetwork()->named_parameters())
            if (!entry.key().starts_with("head.") && entry.value().dim() == 2) return entry.value();
        return {};
    };
    // V だけで計算した共有部の勾配を基準にする。実更新の backward ごとの値はフックで読む。
    const auto& nets = active.model->GetStateValueNetworks();
    const auto primary = nets.primary->Forward(batch.obs);
    const auto v = nets.value->Forward(nets.MakeInput(batch.obs, primary, 2, false)).At(dqn::StateValueHeadFactory::kOutputKey);
    const auto loss = (v.flatten() - batch.info.At(dqn::kStateValueReturn)).square().mean();
    const auto weight = shared(active);
    REQUIRE(weight.defined());
    const auto extra = torch::autograd::grad({loss}, {weight}).front();
    REQUIRE(extra.abs().sum().item<float>() > 0);
    const auto gradients = [&](ValueTraining& training) {
        std::vector<torch::Tensor> result;
        auto param = shared(training);
        const auto handle = param.register_hook([&](torch::Tensor g) { result.push_back(g.detach().clone()); });
        training.learner->UpdateFromSamples(batch);
        param.remove_hook(handle);
        return result;
    };
    const auto reference = gradients(control), actual = gradients(active);
    REQUIRE(actual.size() == (mode == ValueCase::Q ? 1 : 2));
    REQUIRE(actual.size() == reference.size());
    CHECK(torch::allclose(actual[0], reference[0] + config.state_value.loss_weight * extra, 1e-5, 1e-6));
    if (actual.size() == 2) CHECK(actual[1].equal(reference[1]));
}

TEST_CASE("Only primary rows change state value weights and coverage", "[dqn][rfd0235][value_memory]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 6;
    config.per.enabled = false;
    config.top_episode.enabled = true;
    config.top_episode.max_episode_length = 8;
    config.top_episode.batch_size.value = 2;
    config.top_episode.lower_bound.enabled = false;
    ValueTraining first(ValueCase::Q, true, config), second(ValueCase::Q, true, config);
    auto batch = MakeAutocastProbeSamples(torch::kCPU);
    batch.obs.Set(kVectorKey, torch::ones({6, 2}));
    batch.next_state.next_obs.Set(kVectorKey, torch::ones({6, 2}));
    batch.next_state.terminals = torch::ones({6}, torch::kBool);
    batch.actions = torch::zeros({6}, torch::kInt64);
    batch.n_steps = torch::ones_like(batch.actions);
    batch.replay_item_keys = torch::arange(6, torch::kInt64);
    batch.replay_index = torch::tensor({0, 0, 0, 0, 1, 1}, torch::kInt64);
    batch.target_returns = torch::ones({6});
    batch.info.Set(dqn::kStateValueKnown, torch::tensor({true, true, false, true, false, false}));
    batch.info.Set(dqn::kStateValueReturn, torch::tensor({3.f, 4.f, 0.f, 4.f, 0.f, 0.f}));
    const auto a = first.learner->UpdateFromSamples(batch);
    batch.obs.At(kVectorKey).narrow(0, 4, 2).fill_(20);
    batch.target_returns.narrow(0, 4, 2).fill_(-30);
    const auto b = second.learner->UpdateFromSamples(batch);
    CHECK(a->GetScalar(dqn::kStateValueKnown).value() == 0.75f);
    CHECK(b->GetScalar(dqn::kStateValueKnown).value() == 0.75f);
    CHECK(a->state_value_metrics.equal(b->state_value_metrics));
    CheckStateValueControl(first.model->GetStateValueNetworks().value->parameters(), second.model->GetStateValueNetworks().value->parameters());
}

TEST_CASE("Independent learning rates freeze only the selected network", "[dqn][rfd0235][value_rates]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const bool freeze_q = GENERATE(false, true);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.per.enabled = false;
    config.learning_rate.value = freeze_q ? 0.f : 0.001f;
    config.state_value.learning_rate.value = freeze_q ? 0.001f : 0.f;
    ValueTraining active(ValueCase::Q, true, config);
    auto batch = MakeAutocastProbeSamples(torch::kCPU);
    batch.info.Set(dqn::kStateValueReturn, torch::full({2}, 10.f));
    batch.info.Set(dqn::kStateValueKnown, torch::ones({2}, torch::kBool));
    const auto q = active.model->GetOnlineParameters();
    const auto v = active.model->GetStateValueNetworks().value->parameters();
    const auto copy = [](const auto& params) {
        std::vector<torch::Tensor> result;
        for (const auto& p : params) result.push_back(p.detach().clone());
        return result;
    };
    const auto original_q = copy(q), original_v = copy(v);
    active.learner->UpdateFromSamples(batch);
    const auto same = [](const auto& x, const auto& y) { return x.equal(y); };
    CHECK(std::equal(q.begin(), q.end(), original_q.begin(), same) == freeze_q);
    CHECK(std::equal(v.begin(), v.end(), original_v.begin(), same) != freeze_q);
}

TEST_CASE("State value inference uses the features published by online Q", "[dqn][rfd0235][value_online]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    ValueTraining active(ValueCase::Q, true, config);
    torch::NoGradGuard guard;
    for (auto& p : active.model->GetTargetNetwork()->parameters()) p.zero_();
    const auto obs = MakeAutocastProbeSamples(torch::kCPU).obs;
    const auto& networks = active.model->GetStateValueNetworks();
    const auto direct = [&](const auto& net) {
        const auto input = networks.MakeInput(obs, net->Forward(obs), 2, true);
        return networks.value->Forward(input).At(dqn::StateValueHeadFactory::kOutputKey);
    };
    const auto expected = direct(active.model->GetOnlineNetwork());
    CHECK_FALSE(expected.equal(direct(active.model->GetTargetNetwork())));
    const auto predict = active.model->GetTensorDictFunction("state-value-net.forward", torch::kCPU).value();
    CHECK(expected.equal(predict(obs).At(dqn::StateValueHeadFactory::kOutputKey)));
}

TEST_CASE("Value inference resolves a same-name branch and a discrete input published directly", "[dqn][rfd0235][value_inputs]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    torch::NoGradGuard guard;
    constexpr char kChoice[] = "choice";
    constexpr char kDirect[] = "direct";
    anet::TensorSpecMap specs;
    specs[kVectorKey] = {.shape = {2}};
    specs[kChoice] = {.shape = {1}, .dtype = torch::kInt64, .num_classes = 3};
    anet::ConfigData data;
    data.Set("net.block.[Shared].type", kValueLinearBlock);
    data.Set("net.block.[Shared].linear.out_features", 4);
    data.Set("net.branch.[vector].bind", kVectorKey);
    data.Set("net.branch.[vector].structure", "Shared");
    data.Set("net.body.output.[features]", kVectorKey);
    data.Set("net.body.output.[direct]", kChoice);
    anet::ConfigData combined;
    combined.Set("net.branch.[both].bind", "features, direct");
    combined.Set("net.branch.[both].bind_concat_dim", -1);
    combined.Set("net.body.output.[features]", "both");
    const anet::nn::WeightInitConfig init;
    const dqn::StateValueNetworkDefinition value{.network_config = anet::nn::NetworkConfig(combined),
        .head_factory = std::make_shared<dqn::StateValueHeadFactory>(init), .seed = 20235};
    dqn::NetworkModel model(dqn::NetworkModelConfig{}, torch::kCPU, anet::nn::NetworkConfig(data),
        specs, 1, std::make_shared<dqn::LinearHeadFactory>(1, init), false, 235, nullptr, &value);
    const anet::TensorDict obs{{kVectorKey, torch::ones({2, 2})}, {kChoice, torch::tensor({{1}, {2}}, torch::kInt64)}};
    const auto output = model.GetOnlineNetwork()->Forward(obs);
    CHECK_THROWS_WITH(model.GetOnlineNetwork()->ForwardUpTo(obs, kChoice), Catch::Matchers::ContainsSubstring(kChoice));
    CHECK(output.At(anet::nn::kKey_DefaultOutput).sizes() == torch::IntArrayRef({2, 4}));
    CHECK(output.At(kDirect).equal(torch::tensor({{0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}})));
    const auto& nets = model.GetStateValueNetworks();
    const auto expected = nets.value->Forward(nets.MakeInput(obs, output, 2, true));
    const auto key = dqn::StateValueHeadFactory::kOutputKey;
    CHECK(nets.Predict(obs).At(key).equal(expected.At(key)));
}

TEST_CASE("State value uses its own scheduled AdamW and separate clipping", "[dqn][rfd0235][value_optimizer]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.per.enabled = false;
    config.state_value.learning_rate.type = "linear";
    config.state_value.learning_rate.start = 0.f;
    config.state_value.learning_rate.end = 0.01f;
    config.state_value.learning_rate.steps = 10;
    config.use_grad_clip = true;
    config.grad_clip_tau = 10.f;
    config.adam_eps = 0.01f;
    ValueTraining training(ValueCase::Q, true, config);
    ValueTraining control(ValueCase::Q, false, config);
    config.use_grad_clip = false;
    ValueTraining unlimited(ValueCase::Q, true, config);
    const auto params = training.model->GetStateValueNetworks().value->parameters();
    const auto initial = params.front().detach().clone();
    auto batch = MakeAutocastProbeSamples(torch::kCPU);
    batch.info.Set(dqn::kStateValueReturn, torch::full({2}, 10000.f));
    batch.info.Set(dqn::kStateValueKnown, torch::ones({2}, torch::kBool));
    for (rl::step_t t = 0; t < 3; ++t) {
        auto exp = MakeDeterminismExperience(t, 1);
        exp.reward = torch::stack({exp.reward, exp.reward}, 1);
        training.learner->UpdateFromBatch({.exp_step = t}, exp);
        unlimited.learner->UpdateFromBatch({.exp_step = t}, exp);
        exp.reward = exp.reward.select(1, 0);
        control.learner->UpdateFromBatch({.exp_step = t}, exp);
        const auto& options = static_cast<const torch::optim::AdamWOptions&>(training.learner->GetValue().param_groups().front().options());
        CHECK(options.lr() == Catch::Approx(0.001 * t));
        CHECK(options.eps() == config.adam_eps);
        CHECK(options.weight_decay() == config.weight_decay.value);
        const auto result = training.learner->UpdateFromSamples(batch);
        control.learner->UpdateFromSamples(batch);
        unlimited.learner->UpdateFromSamples(batch);
        CheckStateValueControl(training.model->GetOnlineParameters(), control.model->GetOnlineParameters());
        CHECK(anet::ForeachGradNorm(anet::CollectDefinedGrads(training.model->GetOnlineParameters())).item<float>() < config.grad_clip_tau);
        if (t == 1) {
            const auto other = unlimited.model->GetStateValueNetworks().value->parameters().front();
            CHECK((params.front() - initial).norm().item<float>() < (other - initial).norm().item<float>());
        }
        CHECK(result->GetScalar(kValueNorm).value() > config.grad_clip_tau);
        CHECK(anet::ForeachGradNorm(anet::CollectDefinedGrads(params)).item<float>() == Catch::Approx(config.grad_clip_tau));
        CHECK(initial.equal(params.front()) == (t == 0));
    }
}

TEST_CASE("State value restores the next AdamW step using the configured rate", "[dqn][rfd0235][value_resume]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(ValueCase::Q, ValueCase::HeadsSplit, ValueCase::SkipSplit);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.per.enabled = false;
    config.state_value.learning_rate.value = 0.001f;
    ValueTraining source(mode, true, config);
    auto batch = MakeAutocastProbeSamples(torch::kCPU);
    batch.next_state.terminals.fill_(true);
    batch.info.Set(dqn::kStateValueReturn, torch::tensor({2.f, 3.f}));
    batch.info.Set(dqn::kStateValueKnown, torch::ones({2}, torch::kBool));
    if (mode == ValueCase::HeadsSplit)
        batch.target_returns = torch::stack({batch.target_returns, batch.target_returns * 2.f}, 1);
    if (mode == ValueCase::SkipSplit) {
        batch.window.lengths = batch.window.max_lengths = batch.n_steps;
        batch.window.returns = batch.target_returns;
        batch.window.next_obs = batch.next_state.next_obs;
        batch.window.terminals = batch.next_state.terminals;
        batch.window.truncated = torch::zeros_like(batch.window.terminals);
    }
    source.learner->UpdateFromSamples(batch);
    std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(bytes);
    REQUIRE(source.model->Save(output) > 0);
    REQUIRE(source.learner->Save(output) > 0);
    const auto restore = [&](ValueTraining& training) {
        bytes.seekg(0);
        anet::InputArchive input(bytes);
        REQUIRE(training.model->Load(input) > 0);
        REQUIRE(training.learner->Load(input) > 0);
    };
    ValueTraining resumed(mode, true, config);
    restore(resumed);
    const auto a = source.learner->UpdateFromSamples(batch);
    const auto b = resumed.learner->UpdateFromSamples(batch);
    CHECK(torch::allclose(a->state_value_metrics, b->state_value_metrics, 0, 0, true));
    CheckStateValueControl(source.model->GetOnlineParameters(), resumed.model->GetOnlineParameters());
    CheckStateValueControl(source.model->GetStateValueNetworks().value->parameters(),
        resumed.model->GetStateValueNetworks().value->parameters());
    config.state_value.learning_rate.value = 0.f;
    ValueTraining frozen(mode, true, config);
    restore(frozen);
    const auto param = frozen.model->GetStateValueNetworks().value->parameters().front();
    const auto original = param.detach().clone();
    frozen.learner->UpdateFromSamples(batch);
    CHECK(original.equal(param));
}

#if ANET_ENABLE_TENSOR_NAN_CHECK
TEST_CASE("Nonfinite value gradient stops both optimizers before the first step", "[dqn][rfd0235][value_nonfinite]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.per.enabled = false;
    const auto device = GENERATE(torch::Device(torch::kCPU), torch::Device(torch::kCUDA, 0));
    if (device.is_cuda() && !torch::cuda::is_available()) SKIP("CUDA is unavailable");
    config.use_amp = device.is_cuda() && GENERATE(false, true);
    config.use_amp_bf16 = config.use_amp;
    CAPTURE(device, config.use_amp);
    ValueTraining training(ValueCase::Q, true, config, device);
    auto batch = MakeAutocastProbeSamples(device);
    batch.info.Set(dqn::kStateValueReturn, torch::ones({2}, device));
    batch.info.Set(dqn::kStateValueKnown, torch::ones({2}, torch::TensorOptions().device(device).dtype(torch::kBool)));
    auto params = training.model->GetOnlineParameters();
    for (auto& p : training.model->GetStateValueNetworks().value->parameters()) params.push_back(p);
    params.back().detach().fill_(std::numeric_limits<float>::infinity());
    std::vector<torch::Tensor> initial;
    for (const auto& p : params) initial.push_back(p.detach().clone());
    CHECK_THROWS_WITH(training.learner->UpdateFromSamples(batch),
        Catch::Matchers::ContainsSubstring("Nonfinite gradient norms before optimizer step"));
    CheckStateValueControl(initial, params);
    CHECK(training.learner->GetPrimary().state().empty());
    CHECK(training.learner->GetValue().state().empty());
}
#endif

TEST_CASE("State value loss uses importance weights only for the gradient", "[dqn][rfd0235][state_value_loss]")
{
    const auto v = torch::tensor({1.f, 2.f, 3.f, 4.f}).requires_grad_(true);
    const auto returns = torch::tensor({3.f, 4.f, 9.f, 4.f});
    const auto mask = torch::tensor({true, true, false, true});
    const auto weights = torch::tensor({1.f, 0.5f, 1.f, 2.f});
    const auto result = dqn::ComputeStateValueLoss(v, returns, mask, weights, 0.5f);
    CHECK(result.weighted.item<float>() == 2.75f);
    CHECK(std::abs(result.loss.item<float>() - 1.4166667f) < 1e-6f);
    CHECK(result.known.item<float>() == 0.75f);
    CHECK(std::abs(result.mean.item<float>() - 2.3333333f) < 1e-6f);
    CHECK(std::abs(result.target_mean.item<float>() - 1.8333333f) < 1e-6f);
    CHECK(std::abs(result.explained_variance.item<float>() + 20.f) < 2e-4f);
    (2.f * result.weighted).backward();
    CHECK(torch::allclose(v.grad(), torch::tensor({-2.f, 0.f, 0.f, 16.f}) / 3));
    CHECK_THROWS(dqn::ComputeStateValueLoss(v, returns.unsqueeze(1), mask, weights, 1.f));

    const auto empty = dqn::ComputeStateValueLoss(v, returns, torch::zeros_like(mask), {}, 1.f);
    CHECK(empty.weighted.item<float>() == 0.f);
    CHECK(empty.known.item<float>() == 0.f);
    for (const auto& metric : {empty.loss, empty.mean, empty.target_mean, empty.explained_variance})
        CHECK(std::isnan(metric.item<float>()));
    for (const auto& selected : {torch::tensor({false, true, false, false}), torch::tensor({false, true, false, true})}) {
        const auto sparse = dqn::ComputeStateValueLoss(v, returns, selected, {}, 1.f);
        CHECK(std::isnan(sparse.explained_variance.item<float>()));
        CHECK(std::isfinite(sparse.loss.item<float>()));
    }
    dqn::BatchUpdateResult disabled;
    for (const auto* key : {"state_value_loss", "state_value_return_known", "state_value_mean",
        "state_value_target_mean", "state_value_explained_variance", kValueNorm})
        CHECK(std::isnan(disabled.GetScalar(key).value()));
}


TEST_CASE("Rows without value targets still advance AdamW and keep the primary update", "[dqn][rfd0235][value_empty]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.per.enabled = false;
    ValueTraining active(ValueCase::Q, true, config), control(ValueCase::Q, false, config);
    auto batch = MakeAutocastProbeSamples(torch::kCPU);
    batch.info.Set(dqn::kStateValueReturn, torch::zeros({2}));
    batch.info.Set(dqn::kStateValueKnown, torch::zeros({2}, torch::kBool));
    control.learner->UpdateFromSamples(batch);
    const auto result = active.learner->UpdateFromSamples(batch);
    CHECK(result->GetScalar(dqn::kStateValueKnown).value() == 0.f);
    CHECK(result->GetScalar(kValueNorm).value() == 0.f);
    CheckStateValueControl(active.model->GetOnlineParameters(), control.model->GetOnlineParameters());
    const auto& optimizer = active.learner->GetValue();
    REQUIRE_FALSE(optimizer.state().empty());
    for (const auto& [key, entry] : optimizer.state())
        CHECK(static_cast<const torch::optim::AdamWParamState&>(*entry).step() == 1);
}

// ======================================================
// TopEpisodeMemory
// ======================================================

TEST_CASE("Learner includes previous actions in the top episode length limit", "[dqn][top_episode][rfd0142]")
{
    const int length = GENERATE(5, 6);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.td.mode", kNoneMode);
    data.Set("DefaultDQNAgent.learner.top_episode.lower_bound.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.max_episode_length", length);
    data.Set("DefaultDQNAgent.learner.top_episode.batch_size", 1);
    data.Set("DefaultDQNAgent.learner.use_n_step", false);
    data.Set("perception.structure", "prev");
    data.Set("perception.block.[prev].type", "PrevAction");
    data.Set("perception.block.[prev].count", 4);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.replay_capacity = 128;
    config.replay_batch_size = 4;
    const auto spec = MakeLearnerEnvSpec();
    const anet::ForwarderBuilder builder(data, "perception", 161);
    const auto forwarder = builder.BuildForwarder(rl::MakePerceptionFromSeriesRequest(),
        spec.state_spec.obs_spec, rl::MakeActionSeriesSpecs(spec.action_spec));
    const dqn::LearnerPerceptionSetup setup{.builder = builder, .frame_specs = spec.state_spec.obs_spec,
        .expected_specs = forwarder->GetOutputSpecs()};
    const auto head = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(),
        spec.state_spec.obs_spec, 1, head, false, 201);
    TestLearner learner(config, model, kTopEpisodeSingleLane, spec, SelectLearnerForwardResources(data));
    if (length == 5) {
        CHECK_THROWS_WITH(learner.SetupReplayBuffer(kTopEpisodeSingleLane, spec, 201, &setup),
            Catch::Matchers::ContainsSubstring("max_episode_length=5; expected >= 6"));
    } else {
        CHECK_NOTHROW(learner.SetupReplayBuffer(kTopEpisodeSingleLane, spec, 201, &setup));
    }
}

TEST_CASE("A completed positive episode contributes lower bound loss through DQN replay", "[dqn][top_episode]")
{
    const bool prefetch = GENERATE(false, true);
    const bool fresh_shorter = GENERATE(false, true);
    CAPTURE(prefetch, fresh_shorter);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.td.mode", kNoneMode);
    data.Set("DefaultDQNAgent.learner.top_episode.lower_bound.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.episodes", 1);
    data.Set("DefaultDQNAgent.learner.top_episode.max_episode_length", 32);
    data.Set("DefaultDQNAgent.learner.top_episode.batch_size", 1);
    if (fresh_shorter) {
        data.Set("DefaultDQNAgent.learner.top_episode.tie.mode", dqn::LearnerConfig::kTopEpisodeFreshShorter);
        data.Set("DefaultDQNAgent.learner.top_episode.tie.fresh_shorter.lifetime_steps", 1);
    }
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.use_rb_prefetch = prefetch;
    config.use_n_step = false;
    config.use_amp = false;
    config.use_fused_optimizer = false;
    config.update_interval = 1;
    config.update_warmup_steps = 0;
    config.replay_capacity = 128;
    config.replay_batch_size = 4;
    config.learning_rate.value = 0;

    JitterBatchEnv env("top_episode", 2, nullptr);
    const auto spec = env.GetSpec();
    const auto head = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(),
        spec.state_spec.obs_spec, 1, head, false, 201);
    {
        torch::NoGradGuard guard;
        for (const auto& parameter : model.GetOnlineNetwork()->parameters()) parameter.zero_();
        for (const auto& parameter : model.GetTargetNetwork()->parameters()) parameter.zero_();
    }
    const auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{});
    // TD Learner と同じ初期化・更新経路で抽選結果を捕捉する。上位のキーだけを更新し本体の優先度を比較する。
    struct InspectingLearner final : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupOptimizer;
        using Learner::SetupReplayBuffer;

        std::shared_ptr<dqn::BatchUpdateResult> UpdateFromSamples(const rl::ExperienceSamples& samples) override {
            const auto top_keys = samples.replay_item_keys.masked_select(samples.replay_index.eq(1));
            if (!saw_top_rows && top_keys.numel() > 0) {
                const auto before = replay_buffer_->GetScalar(rl::ReplayBuffer::PER_TOTAL);
                REQUIRE(before.has_value());
                const auto update = mixed_replay_->UpdatePriorities({top_keys[0].item<int64_t>()}, {12345.0f});
                CHECK(update.applied_count == 0);
                // 先読み中は別スレッドの Push も合計を更新する。
                if (!config_.use_rb_prefetch) {
                    CHECK(replay_buffer_->GetScalar(rl::ReplayBuffer::PER_TOTAL) == before);
                }
                saw_top_rows = true;
            }
            const auto result = Learner::UpdateFromSamples(samples);
            if (top_keys.numel() > 0) {
                const auto primary = samples.is_weights.masked_select(samples.replay_index.eq(0));
                const auto mean = primary.mean().item<float>();
                CHECK(result->GetScalar(kPerWeightMean).value() == mean);
                if (mean != samples.is_weights.mean().item<float>()) distinguished_mean = true;
            }
            return result;
        }
        bool saw_top_rows = false;
        bool distinguished_mean = false;
    };
    config.per.enabled = true;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    InspectingLearner learner(config, model, env.GetBatchSpec(), spec, torch::kCPU,
        201, kTestAgentSeed, policy, SelectLearnerForwardResources(data));
    learner.SetupReplayBuffer(env.GetBatchSpec(), spec, 201);
    learner.SetupOptimizer();
    constexpr std::array length_keys{"top_episode_length_min", "top_episode_length_mean", "top_episode_length_max"};
    for (const auto* key : length_keys) {
        const auto value = learner.GetScalar(key);
        REQUIRE(value.has_value());
        CHECK(std::isnan(*value));
    }
    auto state = env.Reset()->state;
    const auto action = std::make_shared<rl::BatchActionInfo>(torch::zeros({2}, torch::kLong));
    bool observed_lower_bound = false;
    for (int step = 0; step < 64; ++step) {
        const auto transition = env.Step(action);
        const auto results = learner.UpdateFromBatch({.exp_step = static_cast<rl::step_t>(step * 2)},
            {state, action, transition->reward, transition->next_state});
        for (const auto& result : results) {
            const auto loss = result->GetScalar(kTopLossKey);
            if (loss && *loss > 0.0f) observed_lower_bound = true;
        }
        state = transition->continue_state;
    }
    CHECK(learner.saw_top_rows);
    CHECK(learner.distinguished_mean);
    CHECK(observed_lower_bound);
    logs.Flush();
    std::vector<std::string> admissions;
    for (const auto& record : logs.Records()) {
        if (record.message.starts_with("Top episode admitted:") || record.message.starts_with("Top episode replaced:")) {
            admissions.push_back(record.message);
        }
    }
    CHECK(admissions == (std::vector<std::string>{
        "Top episode admitted: source_lane=1 episode_count=1 slot=0 episode_reward_sum=1.75 suffix_reward_sum=1.75 episode_length=10",
        std::string("Top episode replaced: source_lane=1 episode_count=7 slot=0 episode_reward_sum=2.4 suffix_reward_sum=2.4 episode_length=3 replaced_source_lane=1 replaced_episode_count=1 replaced_episode_length=10 replaced_expired=")
            + (fresh_shorter ? "1" : "0")}));
    for (const auto* key : length_keys) CHECK(learner.GetScalar(key) == 3.0f);
    CHECK(learner.GetScalar("top_episode_length_lost") == 0.0f);
    CHECK(learner.GetScalar("top_episode_expired_replaced") == (fresh_shorter ? 1.0f : 0.0f));
    CHECK(learner.GetScalar("top_episode_expired_count") == (fresh_shorter ? 1.0f : 0.0f));
}

TEST_CASE("Top episode configuration rejects incompatible settings at construction", "[dqn][top_episode][config]")
{
    const auto [field, value] = GENERATE(
        std::pair{"learner.top_episode.episodes", ""}, std::pair{"learner.top_episode.episodes", "1.5"},
        std::pair{"learner.top_episode.td.mode", "sil"}, std::pair{"learner.top_episode.truncation_mode", "bootstrap"},
        std::pair{"learner.top_episode.max_episode_length", "0"}, std::pair{"learner.top_episode.batch_size", "-1"},
        std::pair{"learner.top_episode.lower_bound.loss_weight", "-1"},
        std::pair{"learner.top_episode.lower_bound.loss_weight", kRfd0121Nan},
        std::pair{"reward_scaler.use_dynamic_scaling", kTrueValue}, std::pair{"reward_scaler.use_auto_post_scale", kTrueValue},
        std::pair{"learner.gamma.type", kRfd0121Linear},
        std::pair{"learner.top_episode.max_episode_length", "1"}, std::pair{"learner.top_episode.batch_size", "128"});
    const auto key = std::string("DefaultDQNAgent.") + field;
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.td.mode", kNoneMode);
    data.Set("DefaultDQNAgent.learner.top_episode.lower_bound.enabled", true);
    data.Set("DefaultDQNAgent.learner.replay_batch_size", 128);
    data.Set("DefaultDQNAgent.learner.gamma.start", 0.9);
    data.Set("DefaultDQNAgent.learner.gamma.end", 0.9);
    data.Set("DefaultDQNAgent.learner.gamma.steps", 100);
    data.Set(key, value);
    CAPTURE(key, value);
    const auto expected_key = std::string_view(field) == "learner.gamma.type" ? "DefaultDQNAgent.learner.gamma" : key;
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(expected_key));
}

TEST_CASE("Top episode tie settings are validated even when the memory and lifetime are inactive", "[rfd0218][dqn][top_episode][config]")
{
    static constexpr char mode_key[] = "DefaultDQNAgent.learner.top_episode.tie.mode";
    static constexpr char lifetime_key[] = "DefaultDQNAgent.learner.top_episode.tie.fresh_shorter.lifetime_steps";
    struct InvalidSetting {
        const char* key;
        const char* value;
        bool parse_failure;
    };
    const auto setting = GENERATE(
        (InvalidSetting{.key = mode_key, .value = "", .parse_failure = false}),
        (InvalidSetting{.key = mode_key, .value = "longer", .parse_failure = false}),
        (InvalidSetting{.key = lifetime_key, .value = "0", .parse_failure = false}),
        (InvalidSetting{.key = lifetime_key, .value = "-1", .parse_failure = false}),
        (InvalidSetting{.key = lifetime_key, .value = "1.5", .parse_failure = true}),
        (InvalidSetting{.key = lifetime_key, .value = "", .parse_failure = true}),
        (InvalidSetting{.key = lifetime_key, .value = "9223372036854775808", .parse_failure = true}));
    const bool enabled = GENERATE(false, true);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", enabled);
    data.Set(mode_key, "newer");
    data.Set(setting.key, setting.value);
    CAPTURE(setting.key, setting.value, enabled);
    if (setting.parse_failure) {
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(
            std::string("key=") + setting.key + " value=\"" + setting.value + "\" expected=int64_t"));
    } else {
        const char* expected = std::string_view(setting.key) == mode_key ? "newer, shorter or fresh_shorter" : "integer >= 1";
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(
            std::string("Invalid ") + setting.key + "=" + setting.value + "; expected " + expected + "."));
    }
}

TEST_CASE("Replay SAIL validates modes and numeric domains even when disabled", "[dqn][sail][config]")
{
    const auto [field, value] = GENERATE(
        std::pair{"unknown_return_mode", ""}, std::pair{"unknown_return_mode", "skip"},
        std::pair{"truncation_mode", ""}, std::pair{"truncation_mode", "keep"},
        std::pair{"alpha", "-0.1"}, std::pair{"alpha", kRfd0121Nan},
        std::pair{"clip_min", "0.1"}, std::pair{"clip_min", "-inf"},
        std::pair{"clip_max", "0"}, std::pair{"clip_max", "-1"}, std::pair{"clip_max", kRfd0121Inf});
    auto data = WithDefaultForwardConfig();
    const auto key = std::string("DefaultDQNAgent.learner.sail.") + field;
    data.Set(key, value);
    CAPTURE(key, value);
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(key));
}

TEST_CASE("Top episode concerns validate inactive values and active combinations", "[dqn][top_episode][config]")
{
    auto data = WithDefaultForwardConfig();
    const std::string top = "DefaultDQNAgent.learner.top_episode.";
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    SECTION("finite domains apply even to disabled memory") {
        const auto [field, value] = GENERATE(
            std::pair{"td.sail.alpha", "-0.1"}, std::pair{"td.sail.alpha", kRfd0121Nan},
            std::pair{"td.sail.clip_min", "0.1"}, std::pair{"td.sail.clip_min", "-inf"},
            std::pair{"td.sail.clip_max", "0"}, std::pair{"td.sail.clip_max", "-1"}, std::pair{"td.sail.clip_max", kRfd0121Inf},
            std::pair{"margin.width", "0"}, std::pair{"margin.width", "-1"}, std::pair{"margin.width", kRfd0121Nan},
            std::pair{"margin.loss_weight", "-0.1"}, std::pair{"margin.loss_weight", kRfd0121Inf});
        CAPTURE(field, value);
        data.Set(top + field, value);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(top + field));
    }
    SECTION("active memory requires a loss") {
        data.Set(top + "td.mode", kNoneMode);
        REQUIRE_NOTHROW(dqn::DefaultDQNAgentConfig(data));
        data.Set(top + "enabled", true);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(top + "td.mode")
            && Catch::Matchers::ContainsSubstring(top + "lower_bound.enabled")
            && Catch::Matchers::ContainsSubstring(top + "margin.enabled"));
    }
    SECTION("scheduled discount permits margin and requires fixed returns only for active SAIL") {
        data.Set("DefaultDQNAgent.learner.gamma.type", kRfd0121Linear);
        data.Set("DefaultDQNAgent.learner.gamma.start", 0.9);
        data.Set("DefaultDQNAgent.learner.gamma.end", 0.99);
        data.Set("DefaultDQNAgent.learner.gamma.steps", 100);
        data.Set(top + "td.mode", dqn::LearnerConfig::kTopEpisodeSail);
        REQUIRE_NOTHROW(dqn::DefaultDQNAgentConfig(data));
        data.Set(top + "enabled", true);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring("DefaultDQNAgent.learner.gamma"));
        data.Set(top + "td.mode", dqn::LearnerConfig::kTopEpisodePlain);
        data.Set(top + "margin.enabled", true);
        auto config = dqn::DefaultDQNAgentConfig(data).learner;
        config.current = {};
        config.target = {};
        config.use_rb_prefetch = config.use_fused_optimizer = false;
        TestNetworkModel model;
        CHECK_NOTHROW(dqn::TDLearner(config, model, nullptr, kTopEpisodeSingleLane, MakeLearnerEnvSpec(), torch::kCPU, 201, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {}));
    }
    SECTION("Munchausen can accompany each memory loss") {
        const auto [mode, lower, margin] = GENERATE(
            std::tuple{kNoneMode, true, false}, std::tuple{dqn::LearnerConfig::kTopEpisodePlain, true, false},
            std::tuple{dqn::LearnerConfig::kTopEpisodeSail, false, false}, std::tuple{dqn::LearnerConfig::kTopEpisodePlain, false, true});
        const bool munch = GENERATE(false, true);
        data.Set(top + "enabled", true);
        data.Set(top + "td.mode", mode);
        data.Set(top + "lower_bound.enabled", lower);
        data.Set(top + "margin.enabled", margin);
        data.Set("DefaultDQNAgent.learner.use_double_dqn", false);
        data.Set("DefaultDQNAgent.learner.munchausen.enabled", munch);
        auto config = dqn::DefaultDQNAgentConfig(data).learner;
        config.current = {};
        config.target = {};
        config.use_rb_prefetch = config.use_fused_optimizer = false;
        TestNetworkModel model;
        CHECK_NOTHROW(dqn::TDLearner(config, model, nullptr, kTopEpisodeSingleLane, MakeLearnerEnvSpec(), torch::kCPU, 201, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {}));
    }
}

TEST_CASE("Replay SAIL shifts ordinary scalar targets in real space", "[dqn][sail][rfd0222]")
{
    struct TargetProbe : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupReplayBuffer;
        using Learner::MakeTargetEvaluation;
        using Learner::MakeLearningTargets;
    };
    const auto [g, known, zero, expected] = GENERATE(
        std::tuple{4.5f, true, false, 0.45f}, std::tuple{19.f, true, false, 0.9f},
        std::tuple{4.f, true, false, 0.f}, std::tuple{3.5f, true, false, -0.45f},
        std::tuple{1.f, true, false, -0.9f}, std::tuple{0.f, false, false, -0.9f},
        std::tuple{0.f, false, true, 0.f});
    const bool tbo = GENERATE(false, true);
    const bool munch = GENERATE(false, true);
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"a0", "a1"};
    auto config = WithDefaultLearnerForwardConfig();
    config.use_tbo = tbo;
    config.current = {};
    config.target = {};
    config.use_double_dqn = config.per.enabled = config.use_rb_prefetch = false;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.munchausen.enabled = munch;
    config.sail.unknown_return_mode = zero ? dqn::LearnerConfig::kSailZero : dqn::LearnerConfig::kSailAdvantageOnly;
    TestNetworkModel model(false, 2);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.copy_(torch::eye(2));
        for (const auto& p : model.GetOnlineNetwork()->parameters()) p.zero_();
    }
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    auto real_q = torch::tensor({{0.f, 2.f}, {2.f, 4.f}});
    samples.obs.Set(kVectorKey, tbo ? dqn::TransformH(real_q, config.tbo_epsilon) : real_q);
    samples.next_state.terminals.fill_(true);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({2.f, g}));
    samples.info.Set(rl::kEpisodeDiscountedReturnKnownKey, torch::tensor({true, known}, torch::kBool));
    const auto targets = [&](bool enabled, bool diagnostic) {
        config.sail.enabled = enabled;
        TargetProbe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 217, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 217);
        return learner.MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs, torch::zeros({2, 2}),
            learner.MakeTargetEvaluation(diagnostic)).primary;
    };
    const auto base = targets(false, false);
    const auto corrected = (tbo ? dqn::TransformHInv(base, config.tbo_epsilon) : base) + torch::tensor({0.f, expected});
    CHECK(torch::allclose(targets(true, false), tbo ? dqn::TransformH(corrected, config.tbo_epsilon) : corrected, 1e-4, 1e-4));
    CHECK(targets(true, true).equal(targets(false, true)));
    if (!tbo && !munch && known && g == 4.5f) {
        // 行動 1 の Q=4 が無効なときの基準は、行動 0 の Q=2。
        samples.actions.zero_();
        samples.obs.Set(rl::ObsKeys::kActionMask, torch::tensor({{true, false}, {true, false}}));
        samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({0.f, 2.5f}));
        CHECK(torch::allclose(targets(true, false) - targets(false, false), torch::tensor({0.f, 0.45f})));
    }
}

TEST_CASE("Replay SAIL schedules alpha without memory and emits one Munchausen warning", "[dqn][sail]")
{
    const bool munch = GENERATE(false, true);
    const float floor = GENERATE(-1.f, 0.f);
    auto data = WithDefaultForwardConfig();
    const std::string prefix = "DefaultDQNAgent.";
    data.Set(prefix + "reward_scaler.use_auto_post_scale", false);
    data.Set(prefix + "reward_scaler.use_dynamic_scaling", false);
    data.Set(prefix + "learner.sail.enabled", true);
    data.Set(prefix + "learner.sail.alpha.type", kRfd0121Linear);
    data.Set(prefix + "learner.sail.alpha.start", 0.f);
    data.Set(prefix + "learner.sail.alpha.end", 0.8f);
    data.Set(prefix + "learner.sail.alpha.steps", 2);
    data.Set(prefix + "learner.sail.clip_min", floor);
    data.Set(prefix + "learner.munchausen.enabled", munch);
    data.Set(prefix + "learner.use_double_dqn", false);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.current = {};
    config.target = {};
    config.use_amp = config.use_fused_optimizer = config.use_rb_prefetch = config.per.enabled = false;
    config.use_n_step = config.use_tbo = false;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_batch_size = 1;
    config.replay_capacity = 16;
    config.learning_rate.value = 0;
    TestNetworkModel model;
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.zero_();
        for (const auto& p : model.GetOnlineNetwork()->parameters()) p.zero_();
    }
    anet::test::LogCaptureGuard logs;
    anet::log::ResetNotifications();
    dqn::TDLearner learner(config, model, nullptr, kTopEpisodeSingleLane, MakeLearnerEnvSpec(), torch::kCPU,
        217, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    const rl::BatchState start({kVectorKey, torch::zeros({1, 2})}, torch::zeros({1}, torch::kBool),
        torch::zeros({1}, torch::kBool), torch::ones({1}, torch::kBool));
    auto end = start;
    end.done = torch::ones({1}, torch::kBool);
    const auto action = std::make_shared<rl::BatchActionInfo>(torch::zeros({1}, torch::kLong));
    int updates = 0;
    for (int step = 0; step < 5; ++step) {
        const auto results = learner.UpdateFromBatch({.exp_step = static_cast<rl::step_t>(step)},
            {start, action, torch::full({1}, 3.f), end});
        for (const auto& result : results) {
            ++updates;
            CHECK(result->GetScalar(dqn::kSailUpdateMetricKeys[dqn::SailUpdateMetric::Bonus]).value()
                == Catch::Approx(0.4 * std::min(step, 2)));
        }
    }
    CHECK(updates >= 2);
    logs.Flush();
    int warnings = 0;
    for (const auto& record : logs.Records())
        if (record.level == wxLOG_Warning && record.message.find(prefix + "learner.sail.clip_min") != std::string::npos
            && record.message.find(prefix + "learner.munchausen.enabled") != std::string::npos) ++warnings;
    CHECK(warnings == (munch && floor < 0 ? 1 : 0));
}

TEST_CASE("Replay SAIL reports primary rows and shares plain TD targets with memory", "[dqn][sail]")
{
    struct Probe : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupOptimizer;
        using Learner::SetupReplayBuffer;
        using Learner::MakeLearningTargets;
        using Learner::MakeTargetEvaluation;
    };
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"a0", "a1"};
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.use_tbo = config.use_double_dqn = config.per.enabled = config.use_rb_prefetch = false;
    config.use_amp = config.use_fused_optimizer = config.munchausen.enabled = false;
    config.replay_batch_size = 4;
    config.replay_capacity = 32;
    config.top_episode.enabled = config.top_episode.lower_bound.enabled = true;
    config.top_episode.batch_size.value = 1;
    config.top_episode.max_episode_length = 8;
    config.learning_rate.value = 0;
    const bool plain = GENERATE(true, false);
    config.top_episode.td.mode = plain ? dqn::LearnerConfig::kTopEpisodePlain : dqn::LearnerConfig::kTopEpisodeNone;
    const float alpha = GENERATE(0.9f, 0.f);
    config.sail.alpha.value = alpha;
    TestNetworkModel model(false, 2);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.copy_(torch::eye(2));
        for (const auto& p : model.GetOnlineNetwork()->parameters()) p.zero_();
    }
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    samples.ForEachTensor([](torch::Tensor& t) { t = torch::cat({t, t}, 0); });
    samples.obs.Set(kVectorKey, torch::tensor({{1.f, 0.f}}).repeat({4, 1}));
    samples.actions.fill_(1);
    samples.next_state.terminals.fill_(true);
    samples.replay_index = torch::tensor({0, 0, 0, 1}, torch::kInt64);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({1.5f, 0.5f, 0.f, 8.f}));
    samples.info.Set(rl::kEpisodeDiscountedReturnKnownKey, torch::tensor({true, true, false, true}, torch::kBool));
    const auto evaluate = [&](bool enabled) {
        config.sail.enabled = enabled;
        Probe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 217, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 217);
        learner.SetupOptimizer();
        auto targets = learner.MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs,
            torch::zeros({4, 2}), learner.MakeTargetEvaluation(false));
        return std::pair{targets.primary, learner.UpdateFromSamples(samples)};
    };
    const auto [original, off] = evaluate(false);
    const auto [target, on] = evaluate(true);
    CHECK(torch::allclose(target, original + alpha * torch::tensor({0.5f, -0.5f, -1.f, plain ? 1.f : 0.f})));
    CHECK(on->GetScalar(kTopLossKey).value() == off->GetScalar(kTopLossKey).value());
    const std::array expected{-alpha / 3.f, 1.f / 3, 2.f / 3, 2 * alpha / 3};
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto key = dqn::kSailUpdateMetricKeys[i];
        CHECK(on->GetScalar(key).value() == Catch::Approx(expected[i]));
        CHECK(std::isnan(off->GetScalar(key).value()));
    }
}

TEST_CASE("Replay SAIL validates active combinations and permits compatible memory modes", "[dqn][sail][config]")
{
    auto data = WithDefaultForwardConfig();
    const std::string root = "DefaultDQNAgent.";
    const std::string sail = root + "learner.sail.";
    const std::string memory = root + "learner.top_episode.";
    data.Set(root + "reward_scaler.use_dynamic_scaling", false);
    data.Set(root + "reward_scaler.use_auto_post_scale", false);
    data.Set(sail + "enabled", true);
    SECTION("conflicting target modes") {
        data.Set(memory + "td.mode", dqn::LearnerConfig::kTopEpisodeSail);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
        data.Set(memory + "enabled", true);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(sail + "enabled")
            && Catch::Matchers::ContainsSubstring(memory + "td.mode"));
        data.Set(sail + "enabled", false);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    }
    SECTION("truncation policies") {
        data.Set(memory + "enabled", true);
        data.Set(memory + "lower_bound.enabled", true);
        data.Set(memory + "truncation_mode", dqn::LearnerConfig::kTopEpisodeTerminal);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(memory + "truncation_mode")
            && Catch::Matchers::ContainsSubstring(sail + "truncation_mode"));
        data.Set(sail + "enabled", false);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
        data.Set(sail + "enabled", true);
        data.Set(memory + "td.mode", dqn::LearnerConfig::kTopEpisodeNone);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
        data.Set(memory + "td.mode", dqn::LearnerConfig::kTopEpisodePlain);
        data.Set(memory + "truncation_mode", dqn::LearnerConfig::kTopEpisodeExclude);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
        data.Set(memory + "truncation_mode", dqn::LearnerConfig::kTopEpisodeTerminal);
        data.Set(sail + "truncation_mode", dqn::LearnerConfig::kTopEpisodeTerminal);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    }
    SECTION("scheduled discount") {
        data.Set(root + "learner.gamma.type", kRfd0121Linear);
        data.Set(root + "learner.gamma.start", 0.9);
        data.Set(root + "learner.gamma.end", 0.99);
        data.Set(root + "learner.gamma.steps", 10);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(root + "learner.gamma"));
        data.Set(sail + "enabled", false);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    }
    SECTION("dynamic reward scaling") {
        const std::string key = root + GENERATE(std::string("reward_scaler.use_dynamic_scaling"), std::string("reward_scaler.use_auto_post_scale"));
        data.Set(key, true);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(key));
        data.Set(sail + "enabled", false);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    }
    SECTION("mixed intrinsic reward") {
        data.Set(root + "intrinsic.enabled", true);
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(root + "intrinsic.value_mode"));
        data.Set(sail + "enabled", false);
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    }
}

TEST_CASE("SAIL shifts only memory targets in real space", "[dqn][top_episode]")
{
    struct TargetProbe : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupReplayBuffer;
        using Learner::MakeTargetEvaluation;
        using Learner::MakeLearningTargets;
    };
    const auto [episode_return, clip_min, action, expected] = GENERATE(
        std::tuple{4.5f, 0.0f, 0, 0.45f}, std::tuple{9.0f, 0.0f, 0, 0.9f},
        std::tuple{4.0f, 0.0f, 0, 0.0f}, std::tuple{1.0f, 0.0f, 0, 0.0f},
        std::tuple{1.0f, -1.0f, 1, 0.0f}, std::tuple{3.5f, -1.0f, 0, -0.45f},
        std::tuple{1.0f, -1.0f, 0, -0.9f});
    const auto munch = GENERATE(std::string(kRfd0121Off), std::string(dqn::MunchausenValues::kLogPolicyTarget), std::string(dqn::MunchausenValues::kLogPolicyOnline), std::string(dqn::MunchausenValues::kLogPolicyOnlineReuse));
    const bool tbo = GENERATE(false, true);
    CAPTURE(episode_return, clip_min, action, expected, munch, tbo);
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"a0", "a1"};
    auto config = WithDefaultLearnerForwardConfig();
    config.use_tbo = tbo;
    config.current = {};
    config.target = {};
    config.use_double_dqn = config.per.enabled = config.use_rb_prefetch = false;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.top_episode.enabled = true;
    config.top_episode.batch_size.value = 1;
    config.top_episode.max_episode_length = 8;
    config.top_episode.td.sail.clip_min = clip_min;
    config.munchausen.enabled = munch != kRfd0121Off;
    if (config.munchausen.enabled) config.munchausen.log_policy_mode = munch;
    TestNetworkModel model(false, 2);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.copy_(torch::eye(2));
        for (const auto& p : model.GetOnlineNetwork()->parameters()) p.zero_();
    }
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    const auto real_q = torch::tensor({{0.0f, 2.0f}, {2.0f, 4.0f}});
    samples.obs.Set(kVectorKey, tbo ? dqn::TransformH(real_q, config.tbo_epsilon) : real_q);
    samples.actions = torch::tensor({0, action}, torch::kInt64);
    samples.next_state.terminals.fill_(true);
    samples.replay_index = torch::tensor({0, 1}, torch::kInt64);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({99.0f, episode_return}));
    const auto targets = [&](const char* mode) {
        config.top_episode.td.mode = mode;
        TargetProbe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 201, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 201);
        return learner.MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs, torch::zeros({2, 2}),
            learner.MakeTargetEvaluation(false)).primary;
    };
    const auto plain = targets(dqn::LearnerConfig::kTopEpisodePlain);
    const auto sail = targets(dqn::LearnerConfig::kTopEpisodeSail);
    const auto base = tbo ? dqn::TransformHInv(plain, config.tbo_epsilon) : plain;
    const auto real_target = base + torch::tensor({0.0f, expected});
    CHECK(sail[0].equal(plain[0]));
    CHECK(torch::allclose(sail, tbo ? dqn::TransformH(real_target, config.tbo_epsilon) : real_target, 1e-4, 1e-4));
}

TEST_CASE("Memory margin uses action selection values and updates only extrinsic heads", "[dqn][top_episode]")
{
    const bool split = GENERATE(false, true);
    anet::test::RegisterStandardNetworkModules();
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"recorded", "other"};
    const anet::nn::WeightInitConfig init;
    const auto head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(2, init),
        std::make_shared<dqn::LinearHeadFactory>(2, init), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 2, head, false, 201);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetOnlineNetwork()->parameters()) p.zero_();
        auto params = model.GetOnlineNetwork()->named_parameters();
        params[kRfd0121HeadExtrinsicLinearBias].copy_(torch::tensor({1.850f, 1.852f}));
        params[kRfd0121HeadIntrinsicLinearBias].copy_(torch::tensor({0.10f, 0.30f}));
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.intrinsic.decomposed = true;
    config.intrinsic.feature_gradient = split ? dqn::LearnerConfig::kFeatureGradientSplit : dqn::LearnerConfig::kFeatureGradientMerge;
    config.top_episode.enabled = true;
    config.top_episode.td.mode = kNoneMode;
    config.top_episode.margin.enabled = true;
    config.top_episode.batch_size.value = 1;
    config.top_episode.max_episode_length = 8;
    config.replay_capacity = 32;
    config.replay_batch_size = 2;
    config.per.enabled = config.use_amp = config.use_grad_clip = config.use_fused_optimizer = config.use_rb_prefetch = false;
    config.use_tbo = false;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 201, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    const auto flags = torch::zeros({2}, torch::kBool);
    const rl::BatchState state(samples.obs, flags, flags, torch::ones_like(flags));
    const rl::BatchState next(samples.next_state.next_obs, flags, flags, flags);
    const auto action = std::make_shared<rl::BatchActionInfo>(samples.actions);
    learner.UpdateFromBatch({.exp_step = 0}, {state, action, torch::zeros({2, 2}), next}, 0.5f);
    samples.target_returns = torch::tensor({{1.850f, 0.10f}, {-9.0f, -9.0f}});
    samples.next_state.terminals.fill_(true);
    samples.replay_index = torch::tensor({0, 1}, torch::kInt64);
    // split の第2 backward は外的ヘッドの .grad を解放するため、backward 時点で受け取る。
    torch::Tensor external_gradient;
    auto external_bias = model.GetOnlineNetwork()->named_parameters()[kRfd0121HeadExtrinsicLinearBias];
    const auto hook = external_bias.register_hook([&](torch::Tensor grad) { external_gradient = grad.detach().clone(); });
    const auto result = learner.UpdateFromSamples(samples);
    external_bias.remove_hook(hook);
    REQUIRE(result->GetScalar(dqn::kTopEpisodeUpdateMetricKeys[dqn::TopEpisodeUpdateMetric::MarginLoss]).value_or(-1) == Catch::Approx(0.202f).margin(1e-5));
    CHECK(result->GetScalar(dqn::kTopEpisodeUpdateMetricKeys[dqn::TopEpisodeUpdateMetric::MarginActive]).value() == 1);
    CHECK(result->GetScalar(dqn::kTopEpisodeUpdateMetricKeys[dqn::TopEpisodeUpdateMetric::ActionMatch]).value() == 0);
    const auto params = model.GetOnlineNetwork()->named_parameters();
    REQUIRE(external_gradient.defined());
    CHECK(torch::allclose(external_gradient, torch::tensor({-0.5f, 0.5f})));
    const auto internal = params[kRfd0121HeadIntrinsicLinearBias].grad();
    CHECK((!internal.defined() || internal.count_nonzero().item<int>() == 0));
}

TEST_CASE("SAIL preserves IQN sampling and the skip window targets", "[dqn][top_episode]")
{
    struct QuantileTargets : dqn::QuantileLearnerBase {
        using QuantileLearnerBase::QuantileLearnerBase;
        using Learner::MakeLearningTargets;
        using Learner::MakeTargetEvaluation;
        using Learner::SetupReplayBuffer;
    };
    const bool iqn = GENERATE(false, true);
    const bool munch = GENERATE(false, true);
    CAPTURE(iqn, munch);
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeIqnTracerEnvSpec();
    const auto network = iqn ? anet::nn::NetworkConfig(MakeIqnTracerConfigData(), "DefaultDQNAgent.net")
        : MakeAgentForwardNetworkConfig();
    const anet::nn::WeightInitConfig init;
    const std::string mode = iqn ? dqn::ActionPolicyConfig::kQuantileModeIqn : dqn::ActionPolicyConfig::kQuantileModeQr;
    std::shared_ptr<anet::nn::NetworkHeadFactory> head;
    if (iqn) head = std::make_shared<dqn::IQNHeadFactory>(2, init);
    else head = std::make_shared<dqn::QuantileHeadFactory>(2, 4, init);
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 3}, .network_config = network,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(2, 3, dqn::SkipNetworkMode::ActionOut, mode, 4, init), .seed = 99};
    auto spec = env.state_spec.obs_spec;
    if (iqn) spec[dqn::kKey_Taus] = anet::TensorSpec{.shape = {64}, .dtype = torch::kFloat32};
    dqn::NetworkModel model({}, torch::kCPU, network, spec, 2, head, true, 98, &skip);
    const auto states = torch::tensor({{0.5f, 1.0f, 1.5f, 2.0f}, {1.0f, 2.0f, 3.0f, 4.0f}});
    if (!iqn) {
        torch::NoGradGuard guard;
        for (const auto& parameter : model.GetTargetNetwork()->parameters()) parameter.zero_();
        model.GetTargetNetwork()->named_parameters()[kTopEpisodeQrBias].copy_(
            dqn::TransformH(torch::tensor({-3.f, 1.f, 4.f, 6.f, -1.f, 0.f, 1.f, 0.f}), 0.01f));
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.quantile_mode = mode;
    config.num_quantiles = 4;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.use_tbo = !iqn;
    config.tbo_epsilon = 0.01f;
    config.use_rb_prefetch = config.use_double_dqn = config.per.enabled = false;
    config.munchausen.enabled = munch;
    config.top_episode.enabled = true;
    config.top_episode.max_episode_length = 8;
    config.top_episode.batch_size.value = 1;
    dqn::ActionPolicyConfig policy_config;
    policy_config.quantile_mode = mode;
    const auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy_config);
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    samples.obs.Set(kVectorKey, states);
    samples.next_state.next_obs.Set(kVectorKey, states + 1);
    samples.window.next_obs.Set(kVectorKey, states + 2);
    samples.window.returns = torch::tensor({-1.0f, 2.5f});
    samples.window.lengths = torch::tensor({2, 3}, torch::kInt64);
    samples.window.terminals = samples.next_state.terminals;
    samples.replay_index = torch::tensor({0, 1}, torch::kInt64);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({99.0f, iqn ? 10000.0f : 2.5f}));
    const auto targets = [&](const char* td) {
        config.top_episode.td.mode = td;
        QuantileTargets learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 201, kTestAgentSeed, policy, {}, 701);
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 201);
        std::vector<dqn::LearningTargets> results;
        for (int update = 0; update < 2; ++update)
            results.push_back(learner.MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs,
                torch::zeros({2, 2, 4}), learner.MakeTargetEvaluation(false)));
        return results;
    };
    const auto plain = targets(dqn::LearnerConfig::kTopEpisodePlain);
    const auto sail = targets(dqn::LearnerConfig::kTopEpisodeSail);
    if (iqn) REQUIRE_FALSE(plain[0].primary[0].equal(plain[1].primary[0]));
    for (size_t i = 0; i < plain.size(); ++i) {
        CHECK(plain[i].primary[0].equal(sail[i].primary[0]));
        CHECK(plain[i].window.equal(sail[i].window));
        const auto expected = iqn ? plain[i].primary[1] + 0.9f
            : dqn::TransformH(dqn::TransformHInv(plain[i].primary[1], config.tbo_epsilon) + 0.45f, config.tbo_epsilon);
        CHECK(torch::allclose(sail[i].primary[1], expected, 1e-4, 1e-4));
    }
}

TEST_CASE("Replay SAIL shifts every quantile of both windows by the same real target bonus", "[dqn][sail]")
{
    struct Probe : dqn::QuantileLearnerBase {
        using QuantileLearnerBase::QuantileLearnerBase;
        using Learner::MakeLearningTargets;
        using Learner::MakeTargetEvaluation;
        using Learner::SetupReplayBuffer;
    };
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeIqnTracerEnvSpec();
    const auto network = MakeAgentForwardNetworkConfig();
    const anet::nn::WeightInitConfig init;
    const std::string mode = dqn::ActionPolicyConfig::kQuantileModeQr;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 3}, .network_config = network,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(2, 3, dqn::SkipNetworkMode::ActionOut, mode, 4, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, network, env.state_spec.obs_spec, 2,
        std::make_shared<dqn::QuantileHeadFactory>(2, 4, init), true, 98, &skip);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.zero_();
        model.GetTargetNetwork()->named_parameters()[kTopEpisodeQrBias].copy_(
            dqn::TransformH(torch::tensor({-3.f, 1.f, 4.f, 6.f, -1.f, 0.f, 1.f, 0.f}), 0.01f));
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.quantile_mode = mode;
    config.num_quantiles = 4;
    config.use_tbo = true;
    config.tbo_epsilon = 0.01f;
    config.use_rb_prefetch = config.use_double_dqn = config.per.enabled = false;
    config.munchausen.enabled = GENERATE(false, true);
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    dqn::ActionPolicyConfig policy;
    policy.quantile_mode = mode;
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    const auto states = torch::ones({2, 4});
    samples.obs.Set(kVectorKey, states);
    samples.next_state.next_obs.Set(kVectorKey, states + 1);
    samples.window.next_obs.Set(kVectorKey, states + 2);
    samples.window.returns = torch::tensor({-1.f, 2.5f});
    samples.window.lengths = torch::tensor({2, 3}, torch::kInt64);
    samples.window.terminals = samples.next_state.terminals;
    samples.actions = torch::tensor({0, 1}, torch::kInt64);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({2.5f, 0.f}));
    samples.info.Set(rl::kEpisodeDiscountedReturnKnownKey, torch::tensor({true, false}, torch::kBool));
    const auto targets = [&](bool enabled) {
        config.sail.enabled = enabled;
        Probe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 217, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy), {}, 701);
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 217);
        return learner.MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs,
            torch::zeros({2, 2, 4}), learner.MakeTargetEvaluation(false));
    };
    const auto base = targets(false);
    const auto sail = targets(true);
    const auto shift = torch::tensor({{0.45f}, {-0.9f}});
    for (const auto& [before, after] : {std::pair{base.primary, sail.primary}, std::pair{base.window, sail.window}}) {
        REQUIRE(after.sizes() == torch::IntArrayRef({2, 4}));
        CHECK(torch::allclose(after, dqn::TransformH(dqn::TransformHInv(before, config.tbo_epsilon) + shift, config.tbo_epsilon), 1e-4, 1e-4));
    }
}

TEST_CASE("Hard targets select independently for the next state and the decision window", "[dqn][rfd0222]")
{
    struct Probe : dqn::Learner {
        using Learner::Learner;
        using Learner::MakeLearningTargets;
        using Learner::MakeTargetEvaluation;
        using Learner::SetupReplayBuffer;
    };
    anet::test::RegisterStandardNetworkModules();
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"A", "B", "C"};
    const auto network = MakeAgentForwardNetworkConfig();
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 3}, .network_config = network,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(3, 3, dqn::SkipNetworkMode::ActionOut,
            dqn::ActionPolicyConfig::kQuantileModeNone, 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, network, env.state_spec.obs_spec, 3,
        std::make_shared<dqn::LinearHeadFactory>(3, init), false, 98, &skip);
    {
        torch::NoGradGuard guard;
        for (const auto& net : {model.GetOnlineNetwork(), model.GetTargetNetwork()})
            for (const auto& p : net->parameters()) p.zero_();
        constexpr char bias[] = "head.linear.bias";
        model.GetOnlineNetwork()->named_parameters()[bias].copy_(torch::tensor({2.f, 9.f, 100.f}));
        model.GetTargetNetwork()->named_parameters()[bias].copy_(torch::tensor({10.f, 5.f, 100.f}));
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.use_double_dqn = GENERATE(false, true);
    config.use_tbo = config.per.enabled = config.use_rb_prefetch = false;
    config.gamma.value = 0.5f;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    Probe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 222, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 222);
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    constexpr auto key = rl::ObsKeys::kActionMask;
    samples.obs.Set(key, torch::ones({2, 3}, torch::kBool));
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.target_returns = torch::ones({2});
    samples.next_state.terminals = torch::zeros({2}, torch::kBool);
    samples.next_state.next_obs.Set(key, torch::tensor({{true, true, false}, {false, true, false}}));
    samples.window.next_obs = samples.next_state.next_obs;
    samples.window.next_obs.Set(key, torch::tensor({{true, false, false}, {false, false, false}}));
    samples.window.returns = torch::full({2}, 3.f);
    samples.window.lengths = torch::full({2}, 2, torch::kInt64);
    samples.window.terminals = samples.next_state.terminals;
    const auto targets = learner.MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs,
        torch::zeros({2, 3}), learner.MakeTargetEvaluation(false));
    CHECK(torch::allclose(targets.primary, torch::tensor({config.use_double_dqn ? 3.5f : 6.f, 3.5f})));
    CHECK(torch::allclose(targets.window, torch::tensor({5.5f, 3.f})));
}


TEST_CASE("Replay SAIL selects the bootstrap reference action and caps the recorded action", "[dqn][sail][rfd0222]")
{
    struct Probe : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupReplayBuffer;
        using Learner::MakeDecomposedTargets;
        using Learner::MakeTargetEvaluation;
    };
    anet::test::RegisterStandardNetworkModules();
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"A", "B", "C"};
    const anet::nn::WeightInitConfig init;
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(3, init),
        std::make_shared<dqn::LinearHeadFactory>(3, init), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 3, head, false, 217);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.zero_();
        auto params = model.GetTargetNetwork()->named_parameters();
        params[kRfd0121HeadExtrinsicLinearBias].copy_(torch::tensor({0.30f, 0.28f, 0.20f}));
        params[kRfd0121HeadIntrinsicLinearBias].copy_(torch::tensor({0.f, 0.10f, 0.f}));
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.intrinsic.decomposed = true;
    const bool combined = GENERATE(false, true);
    config.intrinsic.extrinsic_bootstrap_mode = combined ? dqn::LearnerConfig::kBootstrapCombined : dqn::LearnerConfig::kBootstrapExtrinsic;
    config.munchausen.enabled = GENERATE(false, true);
    config.use_tbo = config.use_double_dqn = config.per.enabled = config.use_rb_prefetch = false;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    const int action = GENERATE(0, 1, 2);
    samples.actions = torch::tensor({action, 1}, torch::kInt64);
    samples.target_returns = torch::tensor({{1.f, -1.f}, {2.f, -2.f}});
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({0.1f, 0.4f}));
    samples.info.Set(rl::kEpisodeDiscountedReturnKnownKey, torch::ones({2}, torch::kBool));
    const auto targets = [&](bool enabled) {
        config.sail.enabled = enabled;
        Probe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 217, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 217);
        // 最初の経験を通常の更新入口から渡し、同じ更新で使う β を設定する。
        auto experience = MakeNoisyOptimizerExperience(0, 0.f);
        experience.reward = torch::zeros({1, 2});
        learner.UpdateFromBatch({.exp_step = 0}, experience, 0.5f);
        const dqn::CurrentForwardResult current{.output = model.GetOnlineNetwork()->Forward(samples.obs)};
        return learner.MakeDecomposedTargets(samples, samples.obs, samples.next_state.next_obs, current, learner.MakeTargetEvaluation(false));
    };
    const auto before = targets(false);
    const auto after = targets(true);
    const std::array combined_shift{0.f, 0.f, -0.072f}, extrinsic_shift{0.f, -0.018f, -0.09f};
    CHECK(torch::allclose(after.primary, before.primary + torch::tensor({combined ? combined_shift[action] : extrinsic_shift[action],
        combined ? 0.108f : 0.09f}), 1e-5, 1e-5));
    CHECK(before.intrinsic.equal(after.intrinsic));

    if (action != 1 || config.munchausen.enabled) return;
    // 合成で選ぶと外的 Q は 5、外的だけなら 10。行動 2 の 100 は選べない。
    {
        torch::NoGradGuard guard;
        auto params = model.GetTargetNetwork()->named_parameters();
        params[kRfd0121HeadExtrinsicLinearBias].copy_(torch::tensor({10.f, 5.f, 100.f}));
        params[kRfd0121HeadIntrinsicLinearBias].copy_(torch::tensor({0.f, 20.f, 0.f}));
    }
    samples.obs.Set(rl::ObsKeys::kActionMask, torch::tensor({{true, true, false}, {true, true, false}}));
    samples.next_state.next_obs.Set(rl::ObsKeys::kActionMask, samples.obs.At(rl::ObsKeys::kActionMask));
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({5.5f, 10.5f}));
    const auto masked = targets(false);
    const auto shifted = targets(true);
    CHECK((shifted.primary - masked.primary)[combined ? 0 : 1].item<float>() == Catch::Approx(0.45f).margin(1e-5f));
    const auto [bonus, active] = dqn::ComputeTopEpisodeSailBonus(torch::tensor({{10.f, 5.f, 100.f}, {10.f, 5.f, 100.f}}),
        samples.actions, samples.info.At(rl::kEpisodeDiscountedReturnKey), 0.9f, 0.f, 1.f, samples.obs.At(rl::ObsKeys::kActionMask));
    CHECK(torch::allclose(bonus, torch::tensor({0.f, 0.45f})));
    CHECK(active.equal(torch::tensor({false, true})));
}

TEST_CASE("SAIL compares only the extrinsic target head in decomposed DQN", "[dqn][top_episode]")
{
    struct TargetProbe : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupReplayBuffer;
        using Learner::MakeDecomposedTargets;
        using Learner::intrinsic_beta_;
        using Learner::MakeTargetEvaluation;
    };
    anet::test::RegisterStandardNetworkModules();
    const bool munch = GENERATE(false, true);
    auto env = MakeLearnerEnvSpec();
    const anet::nn::WeightInitConfig init;
    const auto head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(1, init),
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1, head, false, 201);
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.zero_();
        auto params = model.GetTargetNetwork()->named_parameters();
        params[kRfd0121HeadExtrinsicLinearBias].fill_(2);
        params[kRfd0121HeadIntrinsicLinearBias].fill_(20);
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.intrinsic.decomposed = true;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.use_tbo = config.use_rb_prefetch = config.use_double_dqn = config.per.enabled = false;
    config.munchausen.enabled = munch;
    config.top_episode.enabled = true;
    config.top_episode.batch_size.value = 1;
    config.top_episode.max_episode_length = 8;
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    samples.target_returns = torch::tensor({{1.f, -1.f}, {2.f, -2.f}});
    samples.replay_index = torch::tensor({0, 1}, torch::kInt64);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({90.f, 2.5f}));
    const auto targets = [&](const char* td) {
        config.top_episode.td.mode = td;
        TargetProbe learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 201, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 201);
        learner.intrinsic_beta_ = 0.5f;
        const dqn::CurrentForwardResult current{.output = model.GetOnlineNetwork()->Forward(samples.obs)};
        return learner.MakeDecomposedTargets(samples, samples.obs, samples.next_state.next_obs, current,
            learner.MakeTargetEvaluation(false));
    };
    const auto plain = targets(dqn::LearnerConfig::kTopEpisodePlain);
    const auto sail = targets(dqn::LearnerConfig::kTopEpisodeSail);
    CHECK(torch::allclose(sail.primary, plain.primary + torch::tensor({0.f, 0.45f})));
    CHECK(plain.intrinsic.equal(sail.intrinsic));
}

TEST_CASE("Masked action reductions exclude illegal values and retain legal competitors", "[dqn][rfd0222]")
{
    const auto legal = torch::tensor({{true, true, false}, {false, true, false}});
    const auto choices = torch::tensor({1, 1}, torch::kLong);
    const auto q = torch::tensor({{10.f, 5.f, 100.f}, {50.f, 3.f, 9.f}});
    const auto [loss, match] = dqn::ComputeTopEpisodeMargin(q, choices, 0.25f, legal);
    CHECK(torch::equal(loss, torch::tensor({5.25f, 0.f})));
    const auto [shift, active] = dqn::ComputeTopEpisodeSailBonus(q, choices, torch::tensor({11.f, 5.f}),
        1.f, -10.f, 10.f, legal);
    CHECK(torch::equal(shift, torch::tensor({1.f, 2.f})));

    dqn::ActorQHintValues hint;
    hint.legal = legal;
    const auto decode = [&] { return dqn::DecodeActorQHint(dqn::MakeActorQHint(q, choices, hint)); };
    CHECK(torch::equal(decode().actor_q_state_value, torch::tensor({10.f, 3.f})));
    hint.extrinsic_q = q;
    hint.intrinsic_q = torch::tensor({{0.f, 10.f, 50.f}, {20.f, 4.f, 9.f}});
    hint.combined_scores = q + hint.intrinsic_q;
    CHECK(torch::equal(decode().actor_q_state_value, torch::tensor({5.f, 3.f})));
    CHECK(torch::equal(decode().intrinsic_q_state_value, torch::tensor({10.f, 4.f})));
    hint.extrinsic_bootstrap = true;
    CHECK(torch::equal(decode().actor_q_state_value, torch::tensor({10.f, 3.f})));

    const auto probe = torch::tensor({{true, false, false}, {true, true, true}});
    const auto delta = torch::tensor({{2.f, 500.f, -500.f}, {4.f, 6.f, 8.f}});
    const auto noisy = dqn::MeasureNoisyQProbe(q, 2, [&](int) { return q + delta; }, probe);
    CHECK(noisy[0] == Catch::Approx(5.f));
    CHECK(noisy[1] == 0.f);
    CHECK(noisy[2] == 0.f);
}

TEST_CASE("NoisyNet probe ignores the scores of illegal actions on each draw", "[dqn][rfd0222]")
{
    anet::test::RegisterStandardNetworkModules();
    anet::ConfigData projection;
    projection.Set("noisy.enabled", true);
    const auto env = MakeLearnerEnvSpec();
    const anet::nn::WeightInitConfig init;
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 3,
        std::make_shared<dqn::LinearHeadFactory>(3, init, projection), false, 222);
    anet::ConfigData data;
    data.Set("probe.noisy.mode", "sample");
    data.Set("probe.noisy.hold", "call");
    data.Set("probe.noisy.share", "batch");
    constexpr char probe[] = "probe";
    const anet::nn::NetworkForwardConfig config(probe, SelectForwardConfigData(data, probe));
    auto network = model.GetOnlineNetwork();
    auto executor = network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kTransientRows, 222);
    const auto obs = MakeAutocastProbeSamples(torch::kCPU).obs;
    const auto key = dqn::HeadFactoryBase::kQOutputKey;
    const auto mean = network->Forward(obs).At(key);
    const auto legal = torch::tensor({{true, false, false}, {true, true, false}});
    std::vector<torch::Tensor> draws;
    for (int i = 0; i < 4; ++i) {
        const anet::nn::NetworkForwardCallInfo info({.clock = static_cast<uint64_t>(i + 1)});
        draws.push_back(executor->Forward(obs, info).At(key));
    }
    CHECK_FALSE(draws.front().equal(draws.back()));
    const auto measure = [&](float outside) {
        return dqn::MeasureNoisyQProbe(mean.masked_fill(~legal, outside), 4,
            [&](int i) { return draws.at(i).masked_fill(~legal, -outside); }, legal);
    };
    const auto before = measure(-100.f);
    const auto after = measure(100.f);
    for (size_t i = 0; i < before.size(); ++i) {
        REQUIRE(std::isfinite(before[i]));
        CHECK(before[i] == after[i]);
    }
}

TEST_CASE("Munchausen normalizes each state over its own legal choices", "[dqn][rfd0222]")
{
    dqn::MunchausenValues config;
    config.entropy_tau = config.alpha = 1.f;
    config.clip_value_min = -10.f;
    const auto actions = torch::zeros({1}, torch::kLong);
    const auto current = torch::tensor({{true, true, false, false}});
    const auto next = torch::tensor({{true, false, true, false}});
    const auto limit = std::numeric_limits<float>::max();
    const auto scores = torch::tensor({{limit, -limit, 0.f, 0.f}});
    auto extreme_terms = dqn::MakeMunchausenTargetTerms(scores, scores, scores, actions, config, true, -1, current, current);
    CHECK(extreme_terms.next_scaled_log_policy.isfinite().all().item<bool>());
    CHECK(extreme_terms.diagnostics.isfinite().all().item<bool>());
    const auto tied = torch::zeros({2, 4});
    for (bool empty : {false, true}) {
        auto rows = torch::zeros({2, 4}, torch::kBool);
        if (!empty) rows[0].copy_(next[0]);
        auto terms = dqn::MakeMunchausenTargetTerms(tied, tied, tied, actions.repeat({2}), config, true, -1, rows, rows);
        for (auto metric : {dqn::MunchausenMetric::SoftGap, dqn::MunchausenMetric::NextEntropy}) {
            const auto value = terms.diagnostics[metric].item<float>();
            if (empty) CHECK(std::isnan(value));
            else CHECK(value == Catch::Approx(std::log(2.f)));
        }
    }
    for (float extreme : {1.e6f, -1.e6f}) {
        auto q = torch::tensor({{1.f, 2.f, extreme, extreme}});
        auto next_q = torch::tensor({{3.f, extreme, 5.f, extreme}});
        auto terms = dqn::MakeMunchausenTargetTerms(q, next_q, next_q, actions, config, true, -1, current, next);
        const auto value = (terms.next_policy * (next_q - terms.next_scaled_log_policy)).sum();
        CHECK(value.item<float>() == Catch::Approx(5.f + std::log1p(std::exp(-2.f))).epsilon(1e-5));
        CHECK(terms.bonus.item<float>() == Catch::Approx(-std::log1p(std::exp(1.f))).epsilon(1e-5));
        CHECK(terms.diagnostics[dqn::MunchausenMetric::SoftGap].item<float>() == Catch::Approx(std::log1p(std::exp(-2.f))).epsilon(1e-5));
        CHECK(terms.next_scaled_log_policy.isfinite().all().item<bool>());
        dqn::ActorQHintValues hint{.munchausen = config, .legal = next};
        hint.munchausen.enabled = true;
        auto decoded = dqn::DecodeActorQHint(dqn::MakeActorQHint(next_q, actions, hint));
        CHECK(decoded.actor_q_state_value.item<float>() == Catch::Approx(value.item<float>()));
    }
}

TEST_CASE("Memory margins use the quantile mean and stop at the requested gap", "[dqn][top_episode]")
{
    // 分位点を先に平均してから比較する。行動ごとに分位点の順位を変えてある。
    auto values = torch::tensor({{{0.f, 2.f}, {0.f, 1.5f}}, {{0.f, 2.f}, {2.f, 0.f}},
        {{0.f, 2.f}, {2.5f, 0.f}}, {{0.f, 2.f}, {0.f, 0.f}}}, torch::requires_grad());
    const auto q = dqn::DecomposedValueCombiner::ComputeMarginScores(values, torch::zeros_like(values), 0.f, false, 0.01f);
    const auto actions = torch::zeros({4}, torch::kInt64);
    const auto [loss, match] = dqn::ComputeTopEpisodeMargin(q, actions, 0.25f);
    REQUIRE(torch::equal(loss, torch::tensor({0.f, 0.25f, 0.5f, 0.f})));
    CHECK(torch::equal(match, torch::tensor({true, false, false, true})));
    loss.sum().backward();
    CHECK(values.grad()[0].count_nonzero().item<int>() == 0);
    CHECK(values.grad()[3].count_nonzero().item<int>() == 0);
    const auto [single_loss, single_match] = dqn::ComputeTopEpisodeMargin(q.narrow(1, 0, 1), actions, 0.25f);
    CHECK(single_loss.count_nonzero().item<int>() == 0);
    CHECK(single_match.all().item<bool>());
}

TEST_CASE("A decomposed TBO margin uses the greedy score and preserves its gradient at zero", "[dqn][top_episode]")
{
    constexpr float epsilon = 0.01f;
    constexpr float beta = 0.5f;
    // 最初の行は外的と内的がともに0、次の行は符号と大きさが異なる。
    const auto external_real = torch::tensor({{0.f, 0.f}, {2.f, -1.f}});
    const auto internal_real = torch::tensor({{0.f, 0.f}, {-3.f, 5.f}});
    auto external = dqn::TransformH(external_real, epsilon).detach().set_requires_grad(true);
    auto internal = dqn::TransformH(internal_real, epsilon).detach().set_requires_grad(true);
    const auto score = dqn::DecomposedValueCombiner::ComputeMarginScores(external, internal, beta, true, epsilon);
    const auto combined_real = external_real + beta * internal_real;
    CHECK(torch::allclose(score, dqn::TransformH(combined_real, epsilon), 1e-5, 1e-6));
    score.sum().backward();
    const auto expected = (epsilon + 0.5f / torch::sqrt(1 + combined_real.abs()))
        / (epsilon + 0.5f / torch::sqrt(1 + external_real.abs()));
    CHECK(torch::allclose(external.grad(), expected));
    CHECK_FALSE(internal.grad().defined());
}

TEST_CASE("Completed episodes train QR margins and lower bounds with Munchausen", "[dqn][top_episode]")
{
    anet::test::RegisterStandardNetworkModules();
    JitterBatchEnv env("top_episode", 2, nullptr);
    auto spec = env.GetSpec();
    spec.action_spec = MakeIqnTracerEnvSpec().action_spec;
    const auto head = std::make_shared<dqn::QuantileHeadFactory>(2, 2, anet::nn::WeightInitConfig{});
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), spec.state_spec.obs_spec, 2, head, false, 201);
    {
        torch::NoGradGuard guard;
        for (const auto& parameter : model.GetOnlineNetwork()->parameters()) parameter.zero_();
        model.GetOnlineNetwork()->named_parameters()[kTopEpisodeQrBias].copy_(torch::tensor({-2.f, 2.f, 3.f, -2.f}));
    }
    // 学習率を 0 に固定し、どの記憶行を引いても分位点の平均は 0 と 0.5 に保つ。
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.quantile_mode = dqn::ActionPolicyConfig::kQuantileModeQr;
    config.num_quantiles = 2;
    config.learning_rate.value = 0;
    config.use_tbo = config.use_n_step = config.use_double_dqn = config.per.enabled = false;
    config.use_amp = config.use_rb_prefetch = config.use_fused_optimizer = false;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_batch_size = 4;
    config.replay_capacity = 128;
    config.top_episode.enabled = config.top_episode.lower_bound.enabled = config.top_episode.margin.enabled = true;
    config.top_episode.batch_size.value = 1;
    config.top_episode.max_episode_length = 32;
    config.top_episode.episodes = 1;
    config.top_episode.margin.width = 0.25f;
    config.munchausen.enabled = true;
    dqn::ActionPolicyConfig policy;
    policy.quantile_mode = config.quantile_mode;
    dqn::QRLearner learner(config, model, nullptr, env.GetBatchSpec(), spec, torch::kCPU, 201, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy), {});

    // 終了した正のエピソードを実際に保存・抽選した更新で、両方の損失を確かめる。
    const auto action = std::make_shared<rl::BatchActionInfo>(torch::zeros({2}, torch::kLong));
    auto state = env.Reset()->state;
    bool observed = false;
    for (int step = 0; step < 64 && !observed; ++step) {
        const auto transition = env.Step(action);
        const auto results = learner.UpdateFromBatch({.exp_step = static_cast<rl::step_t>(step * 2)},
            {state, action, transition->reward, transition->next_state});
        for (const auto& result : results) {
            if (result->GetScalar(kTopLossKey).value_or(0) > 0) {
                const auto margin = result->GetScalar(dqn::kTopEpisodeUpdateMetricKeys[dqn::TopEpisodeUpdateMetric::MarginLoss]);
                REQUIRE(margin.has_value());
                CHECK(*margin == Catch::Approx(0.75f));
                observed = true;
            }
        }
        state = transition->continue_state;
    }
    CHECK(observed);
}

TEST_CASE("SAIL rejects returns that would broadcast across memory rows", "[dqn][top_episode]")
{
    const auto q = torch::zeros({2, 2});
    const auto actions = torch::zeros({2}, torch::kInt64);
    const auto returns = torch::zeros({2});
    CHECK_THROWS(dqn::ComputeTopEpisodeSailBonus(q, actions, returns.unsqueeze(1), 0.9f, 0.f, 1.f));
    CHECK_THROWS(dqn::ComputeTopEpisodeSailBonus(q, actions.narrow(0, 0, 1), returns, 0.9f, 0.f, 1.f));
    CHECK_THROWS(dqn::ComputeTopEpisodeSailBonus(q.unsqueeze(2), actions, returns, 0.9f, 0.f, 1.f));
}

TEST_CASE("Top episode settings retain the ordinary replay by default", "[dqn][top_episode][config]")
{
    struct ReplayLayout : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupReplayBuffer;
        bool HasOnlyOrdinaryReplay() const {
            return std::dynamic_pointer_cast<rl::EpisodeLaneController>(replay_buffer_) &&
                !mixed_replay_ && !top_episode_memory_ && !top_episode_replay_;
        }
    };
    auto data = WithDefaultForwardConfig();
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    REQUIRE(!config.top_episode.enabled);
    config.use_rb_prefetch = false;
    config.current = {};
    config.target = {};
    TestNetworkModel model;
    auto env = MakeLearnerEnvSpec();
    ReplayLayout learner(config, model, {1, 1}, env, torch::kCPU, 201, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    learner.SetupReplayBuffer({1, 1}, env, 201);
    CHECK(learner.HasOnlyOrdinaryReplay());
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.truncation_mode", "exclude");
    REQUIRE_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    data.Set("DefaultDQNAgent.intrinsic.enabled", true);
    data.Set("DefaultDQNAgent.intrinsic.value_mode", "combined");
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring("DefaultDQNAgent.intrinsic.value_mode"));
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", false);
    data.Set("DefaultDQNAgent.learner.top_episode.lower_bound.loss_weight", -1);
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring("DefaultDQNAgent.learner.top_episode.lower_bound.loss_weight"));
}

TEST_CASE("DQN reports only primary replay rows while optimizing the mixed batch", "[dqn][top_episode]")
{
    const auto mode = GENERATE(
        std::pair{dqn::LearnerConfig::kTopEpisodeNone, true}, std::pair{dqn::LearnerConfig::kTopEpisodePlain, true},
        std::pair{dqn::LearnerConfig::kTopEpisodePlain, false});
    const auto [td_mode, bound_enabled] = mode;
    const bool clip = GENERATE(false, true);
    const float weight = GENERATE(1.0f, 2.0f);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.reward_scaler.use_dynamic_scaling", false);
    data.Set("DefaultDQNAgent.reward_scaler.use_auto_post_scale", false);
    data.Set("DefaultDQNAgent.learner.top_episode.enabled", true);
    data.Set("DefaultDQNAgent.learner.top_episode.td.mode", td_mode);
    data.Set("DefaultDQNAgent.learner.top_episode.lower_bound.enabled", bound_enabled);
    data.Set("DefaultDQNAgent.learner.top_episode.batch_size", 1);
    data.Set("DefaultDQNAgent.learner.top_episode.max_episode_length", 8);
    data.Set("DefaultDQNAgent.learner.top_episode.lower_bound.loss_weight", weight);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.use_n_step = config.use_amp = config.use_fused_optimizer = config.use_rb_prefetch = config.per.enabled = false;
    config.use_td_clip = clip;
    config.td_clip_value = 1;
    config.use_grad_clip = false;
    config.learning_rate.value = 0;
    config.use_tbo = false;
    config.current = {};
    config.target = {};
    TestNetworkModel model;
    {
        torch::NoGradGuard guard;
        for (const auto& p : model.GetOnlineNetwork()->parameters()) p.zero_();
        for (const auto& p : model.GetTargetNetwork()->parameters()) p.zero_();
    }
    const auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{});
    dqn::TDLearner learner(config, model, nullptr, {1, 1}, MakeLearnerEnvSpec(), torch::kCPU,
        201, kTestAgentSeed, policy, {});
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    samples.next_state.terminals.fill_(true);
    samples.target_returns = torch::tensor({0.5f, -3.0f});
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::tensor({0.0f, 3.0f}));
    samples.replay_index = torch::tensor({0, 1}, torch::kInt64);
    const auto result = learner.UpdateFromSamples(samples);
    CAPTURE(mode, clip, weight);
    CHECK(result->GetScalar(kLossKey).value() == Catch::Approx(0.125));
    CHECK(result->GetScalar(kTdMeanKey).value() == Catch::Approx(0.5));
    const auto bound = result->GetScalar(kTopLossKey).value();
    if (!bound_enabled) CHECK(std::isnan(bound));
    else {
        CHECK(bound == Catch::Approx(2.5));
        CHECK(result->GetScalar(kTopActiveKey).value() == Catch::Approx(1));
    }
    // 出力biasは両行に共通。元の2行の平均に対して、各経路の勾配を足す。
    const float expected_bias = (-0.5f + (std::string_view(td_mode) == kNoneMode || clip ? 0.0f : 1.0f)
        - (!bound_enabled ? 0.0f : weight)) / 2;
    for (const auto& p : model.GetOnlineNetwork()->named_parameters()) {
        if (p.key().ends_with("bias")) CHECK(p.value().grad().item<float>() == Catch::Approx(expected_bias).margin(1e-6));
    }

    // 本体から来た同じ1行を、通常のLearnerへ単独で渡して診断値を照合する。
    config.top_episode.enabled = false;
    config.replay_batch_size = 1;
    dqn::TDLearner ordinary(config, model, nullptr, {1, 1}, MakeLearnerEnvSpec(), torch::kCPU,
        201, kTestAgentSeed, policy, {});
    rl::ExperienceSamples primary;
    primary.obs.Set(kVectorKey, samples.obs.At(kVectorKey).narrow(0, 0, 1));
    primary.next_state.next_obs.Set(kVectorKey, samples.next_state.next_obs.At(kVectorKey).narrow(0, 0, 1));
    primary.next_state.terminals = samples.next_state.terminals.narrow(0, 0, 1);
    primary.actions = samples.actions.narrow(0, 0, 1);
    primary.target_returns = samples.target_returns.narrow(0, 0, 1);
    primary.n_steps = samples.n_steps.narrow(0, 0, 1);
    const auto reference = ordinary.UpdateFromSamples(primary);
    for (const auto* key : {kLossKey, kTdMeanKey})
        CHECK(result->GetScalar(key).value() == Catch::Approx(reference->GetScalar(key).value()));
}

TEST_CASE("Top episode Huber differentiates transformed action values on the active side", "[dqn][top_episode]")
{
    CHECK_THROWS_WITH(dqn::ComputeTopEpisodeLowerBound(torch::zeros({3}), torch::zeros({3, 1}), 1.0),
        Catch::Matchers::ContainsSubstring("returns [B]"));
    auto q = torch::tensor({1.0f, 0.0f, -2.5f}, torch::requires_grad());
    const auto target = torch::tensor({0.5f, 0.5f, 0.5f});
    const auto [loss, active] = dqn::ComputeTopEpisodeLowerBound(q, target, 1);
    CHECK(torch::allclose(loss, torch::tensor({0.0f, 0.125f, 2.5f})));
    CHECK(torch::equal(active, torch::tensor({false, true, true})));
    loss.sum().backward();
    CHECK(torch::allclose(q.grad(), torch::tensor({0.0f, -0.5f, -1.0f})));

    const auto quantiles = torch::tensor({{-8.0f, 1.0f, 3.0f, 3.0f}});
    const auto [transformed_loss, transformed_active] = dqn::ComputeTopEpisodeLowerBound(
        dqn::TransformH(quantiles, 0.001f), dqn::TransformH(torch::zeros({1}), 0.001f), 1);
    CHECK(transformed_loss.item<float>() == 0);
    CHECK_FALSE(transformed_active.item<bool>());
}

TEST_CASE("Top episode rows leave intrinsic head gradients zero", "[dqn][top_episode]")
{
    const bool split = GENERATE(false, true);
    const auto env = MakeLearnerEnvSpec();
    const anet::nn::WeightInitConfig init;
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(1, init),
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1, head, false, 201);
    auto config = WithDefaultLearnerForwardConfig();
    config.current = {};
    config.target = {};
    config.intrinsic.decomposed = true;
    config.intrinsic.feature_gradient = split ? dqn::LearnerConfig::kFeatureGradientSplit : dqn::LearnerConfig::kFeatureGradientMerge;
    config.top_episode.enabled = true;
    config.top_episode.td.mode = kNoneMode;
    config.top_episode.lower_bound.enabled = true;
    config.top_episode.batch_size.value = 1;
    config.top_episode.max_episode_length = 8;
    config.replay_capacity = 32;
    config.replay_batch_size = 2;
    config.per.enabled = config.use_amp = config.use_fused_optimizer = config.use_rb_prefetch = false;
    config.use_tbo = false;
    dqn::TDLearner learner(config, model, nullptr, {2, 1}, env, torch::kCPU, 201, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    samples.target_returns = torch::tensor({{1.0f, 5.0f}, {1.0f, 7.0f}});
    samples.next_state.terminals.fill_(true);
    samples.replay_index = torch::ones({2}, torch::kInt64);
    samples.info.Set(rl::kEpisodeDiscountedReturnKey, torch::full({2}, 20.0f));
    const auto result = learner.UpdateFromSamples(samples);
    REQUIRE(result->GetScalar(kTopActiveKey).value() == 1);
    CHECK(std::isnan(result->GetScalar("q_max_max").value()));
    int checked = 0;
    for (const auto& entry : model.GetOnlineNetwork()->named_parameters()) {
        if (entry.key().find("intrinsic") == std::string::npos) continue;
        ++checked;
        const auto grad = entry.value().grad();
        CHECK((!grad.defined() || grad.count_nonzero().item<int>() == 0));
    }
    CHECK(checked > 0);
}


// ======================================================
// 分位点損失
// ======================================================

TEST_CASE("Quantile huber loss matches known QR-DQN inputs", "[dqn][quantile]")
{
    auto current_dist = torch::tensor({ { 1.0f, 3.0f } });
    auto target_dist = torch::tensor({ { 2.0f, 4.0f } });
    auto taus = torch::tensor({ 0.25f, 0.75f }).view({ 1, 2, 1 });

    auto loss = QuantileLearnerBaseAccess::ComputeQuantileHuberLoss(
        current_dist,
        target_dist,
        taus,
        1.0f);

    REQUIRE(ShapeOf(loss) == std::vector<int64_t>{ 1 });
    REQUIRE(loss.item<float>() == Catch::Approx(0.625f).margin(1.0e-6f));
}

TEST_CASE("IQN quantile huber loss sums current samples and averages target samples", "[dqn][iqn][loss]")
{
    auto current_dist = torch::tensor({ { 1.0f, 3.0f } });
    auto target_dist = torch::tensor({ { 2.0f, 3.25f, 4.0f } });
    auto taus = torch::tensor({ 0.25f, 0.75f }).view({ 1, 2, 1 });

    auto result = QuantileLearnerBaseAccess::ComputeIqnQuantileHuberLoss(
        current_dist,
        target_dist,
        taus,
        0.5f);

    REQUIRE(ShapeOf(result.element_loss) == std::vector<int64_t>{ 1 });
    REQUIRE(result.element_loss.item<float>() == Catch::Approx(139.0f / 192.0f).margin(1.0e-6f));
    CHECK(result.pair_abs_td.item<float>() == Catch::Approx(17.0f / 12.0f).margin(1.0e-6f));
    CHECK(result.cancellation_ratio.item<float>() == Catch::Approx(4.0f / 17.0f).margin(1.0e-6f));
}

TEST_CASE("IQN and QR quantile huber losses agree when sample counts and kappa are one", "[dqn][iqn][loss]")
{
    auto current_dist = torch::tensor({ { 1.0f, 3.0f }, { -1.0f, 2.0f } });
    auto target_dist = torch::tensor({ { 2.0f, 4.0f }, { 0.5f, 3.0f } });
    auto taus = torch::tensor({ { 0.25f, 0.75f }, { 0.2f, 0.8f } }).unsqueeze(2);

    auto qr_loss = QuantileLearnerBaseAccess::ComputeQuantileHuberLoss(
        current_dist, target_dist, taus, 1.0f);
    auto iqn_loss = QuantileLearnerBaseAccess::ComputeIqnQuantileHuberLoss(
        current_dist, target_dist, taus, 1.0f);

    REQUIRE(torch::allclose(iqn_loss.element_loss, qr_loss, 1.0e-6, 1.0e-6));
}

TEST_CASE("IQN quantile huber loss is finite for one current sample", "[dqn][iqn][loss]")
{
    auto current_dist = torch::tensor({ { 1.0f } });
    auto target_dist = torch::tensor({ { 0.5f, 2.0f, 4.0f } });
    auto taus = torch::tensor({ 0.5f }).view({ 1, 1, 1 });

    auto loss = QuantileLearnerBaseAccess::ComputeIqnQuantileHuberLoss(
        current_dist, target_dist, taus, 0.5f);

    REQUIRE(ShapeOf(loss.element_loss) == std::vector<int64_t>{ 1 });
    REQUIRE(torch::isfinite(loss.element_loss).all().item<bool>());
}

TEST_CASE("IQN diagnostics preserve cancellation and N-normalized loss contracts", "[dqn][iqn][loss][metrics]")
{
    const auto target_dist = torch::tensor({ { -1.0f, 1.0f } });
    const auto one_current = torch::tensor({ { 0.0f } });
    const auto one_tau = torch::tensor({ 0.5f }).view({ 1, 1, 1 });
    const auto cancelling = QuantileLearnerBaseAccess::ComputeIqnQuantileHuberLoss(
        one_current, target_dist, one_tau, 1.0f);
    CHECK(cancelling.pair_abs_td.item<float>() == Catch::Approx(1.0f));
    CHECK(cancelling.cancellation_ratio.item<float>() == Catch::Approx(1.0f));

    const auto same_sign_target = torch::tensor({ { 1.0f, 1.0f } });
    const auto same_sign = QuantileLearnerBaseAccess::ComputeIqnQuantileHuberLoss(
        one_current, same_sign_target, one_tau, 1.0f);
    CHECK(same_sign.cancellation_ratio.item<float>() == Catch::Approx(0.0f).margin(1.0e-6f));

    // current quantileを同じ値で2本に増やすとsample lossは2倍になるが、/N後は一致する。
    const auto two_current = torch::tensor({ { 0.0f, 0.0f } });
    const auto two_taus = torch::tensor({ 0.5f, 0.5f }).view({ 1, 2, 1 });
    const auto two_samples = QuantileLearnerBaseAccess::ComputeIqnQuantileHuberLoss(
        two_current, same_sign_target, two_taus, 1.0f);
    CHECK(two_samples.element_loss.item<float>() / 2.0f
        == Catch::Approx(same_sign.element_loss.item<float>()).margin(1.0e-6f));
}


// ======================================================
// TBO
// ======================================================

TEST_CASE("DQN TBO scalar transforms match tensor transforms", "[dqn][tbo][per][actor_initial][math]")
{
    const std::array<float, 9> values{
        -1000.0f, -10.0f, -1.0f, -0.0f, 0.0f, 1.0e-6f, 1.0f, 10.0f, 1000.0f,
    };

    for (float epsilon : { 1.0e-2f, 1.0e-3f }) {
        INFO("epsilon=" << epsilon);
        for (float value : values) {
            INFO("value=" << value);
            const float tensor_h = dqn::TransformH(torch::tensor(value), epsilon).item<float>();
            const float tensor_h_inv = dqn::TransformHInv(torch::tensor(value), epsilon).item<float>();
            CHECK(dqn::TransformH(value, epsilon)
                == Catch::Approx(tensor_h).epsilon(1.0e-5f).margin(1.0e-6f));
            CHECK(dqn::TransformHInv(value, epsilon)
                == Catch::Approx(tensor_h_inv).epsilon(1.0e-5f).margin(1.0e-6f));
        }
    }
}

TEST_CASE("TBO real-space q scalars are exposed from batch update result", "[dqn][tbo][metrics]")
{
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.use_tbo = true;
    config.tbo_epsilon = 1.0e-2f;

    auto env_spec = MakeLearnerEnvSpec();
    TestNetworkModel model;
    rl::BatchEnvSpec batch_env_spec{ 1, 1 };
    TestLearner learner(config, model, batch_env_spec, env_spec, dqn::LearnerForwardResources{});

    auto raw_max_q = torch::tensor({ -10.0f, 0.0f, 100.0f });
    auto raw_q_sa = torch::tensor({ -1.0f, 10.0f, 1000.0f });
    auto max_q = learner.TransformH(raw_max_q);
    auto q_sa = learner.TransformH(raw_q_sa);

    dqn::OptimizerStepResult opt_result;
    dqn::PerPriorityUpdateInfo per_info;
    auto result = learner.MakeBatchUpdateResult(
        torch::tensor(0.0f),
        torch::zeros({ 3 }),
        opt_result,
        max_q,
        q_sa,
        per_info);

    auto max_mean = result->GetScalar("q_max_real_mean", -1);
    auto max_max = result->GetScalar("q_max_real_max", -1);
    auto max_std = result->GetScalar("q_max_real_std", -1);
    auto sa_mean = result->GetScalar("q_sa_real_mean", -1);
    REQUIRE(max_mean.has_value());
    REQUIRE(max_max.has_value());
    REQUIRE(max_std.has_value());
    REQUIRE(sa_mean.has_value());
    CHECK(*max_mean == Catch::Approx(raw_max_q.mean().item<float>()).margin(1.0e-4f));
    CHECK(*max_max == Catch::Approx(raw_max_q.max().item<float>()).margin(1.0e-4f));
    CHECK(*max_std == Catch::Approx(raw_max_q.std(false).item<float>()).margin(1.0e-4f));
    CHECK(*sa_mean == Catch::Approx(raw_q_sa.mean().item<float>()).margin(1.0e-4f));

    dqn::LearnerConfig off_config = WithDefaultLearnerForwardConfig();
    TestLearner off_learner(off_config, model, batch_env_spec, env_spec, dqn::LearnerForwardResources{});
    auto off_result = off_learner.MakeBatchUpdateResult(
        torch::tensor(0.0f),
        torch::zeros({ 3 }),
        opt_result,
        raw_max_q,
        raw_q_sa,
        per_info);
    CHECK(off_result->GetScalar("q_max_real_mean", -1).has_value());
    CHECK(off_result->GetScalar("q_sa_real_mean", -1).has_value());
}


// ======================================================
// Learner の更新条件
// ======================================================

TEST_CASE("Learner stops polling replay buffer size after minibatch threshold is reached", "[dqn][replay_buffer][performance]")
{
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;

    auto env_spec = MakeLearnerEnvSpec();
    TestNetworkModel model;
    rl::BatchEnvSpec batch_env_spec{ 1, 1 };
    TestLearner learner(config, model, batch_env_spec, env_spec, dqn::LearnerForwardResources{});
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->SetSizeValues({ 0, config.replay_batch_size, 0 });
    learner.UseReplayBuffer(replay_buffer);

    auto make_counts = [&learner](rl::step_t step) {
        rl::StepCounts counts;
        counts.train_step = step;
        counts.exp_step = step;
        counts.learn_step = learner.GetLearnStep();
        return counts;
    };

    REQUIRE(learner.NeedsExperience(true));
    REQUIRE(learner.NeedsExperience(false));
    auto cold_result = learner.UpdateFromBatch(make_counts(0), MakeDeterminismExperience(0, 1));
    REQUIRE(cold_result.empty());
    CHECK(replay_buffer->push_count == 1);
    CHECK(learner.NeedsExperience(true));
    CHECK(learner.NeedsExperience(false));
    REQUIRE(replay_buffer->size_count == 1);
    REQUIRE(replay_buffer->sample_count == 0);

    auto first_update = learner.UpdateFromBatch(make_counts(1), MakeDeterminismExperience(1, 1));
    REQUIRE(first_update.size() == 1);
    REQUIRE(replay_buffer->size_count == 2);
    REQUIRE(replay_buffer->sample_count == 1);

    auto latched_update = learner.UpdateFromBatch(make_counts(2), MakeDeterminismExperience(2, 1));
    REQUIRE(latched_update.size() == 1);
    REQUIRE(replay_buffer->size_count == 2);
    REQUIRE(replay_buffer->sample_count == 2);
    REQUIRE(replay_buffer->push_count == 3);
}

TEST_CASE("Disabled learner leaves the replay buffer and the network untouched", "[dqn][learner][enabled]")
{
    // 学習停止時はReplayBuffer・forward・parameterのどれも動かさない。
    auto probe_state = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe_state, torch::Device(torch::kCPU));
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.enabled = false;
    config.gamma.type = kRfd0121Linear;
    config.gamma.start = 0.5f;
    config.gamma.end = 1.f;
    config.gamma.steps = 2;
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;

    auto env_spec = MakeLearnerEnvSpec();
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
    // 有効ならUpdateFromSamplesがforwardするので、probeが0のままならupdate自体が起きていない。
    learner.EnablePlasticityForward(false);
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->SetSizeValues({ 1024 });
    // 注入しても一切参照しないことを見る(本番ではRB自体を構築しない)。
    learner.UseReplayBuffer(replay_buffer);

    std::vector<torch::Tensor> before;
    for (const auto& parameter : model.GetOnlineParameters()) {
        before.push_back(parameter.detach().clone());
    }

    for (rl::step_t step = 0; step < 3; ++step) {
        rl::StepCounts counts;
        counts.train_step = step;
        counts.exp_step = step;
        REQUIRE(learner.NeedsExperience(true));
        REQUIRE_FALSE(learner.NeedsExperience(false));
        auto results = learner.UpdateFromBatch(counts, rl::BatchExperience{});
        // 停止中も経験ステップに従って割引率が進む。
        const auto gamma = dqn::kLearnerScheduleMetricKeys[dqn::LearnerScheduleMetric::Gamma];
        CHECK(learner.GetScalar(gamma).value() == 0.5f + step * 0.25f);
        // 空を返すとLearnEventが発火せずevalが駆動されないので、1件返す契約。
        REQUIRE(results.size() == 1);
        REQUIRE(results.front() != nullptr);
    }

    CHECK(replay_buffer->push_count == 0);
    CHECK(replay_buffer->sample_count == 0);
    CHECK(replay_buffer->unique_sample_count == 0);
    CHECK(replay_buffer->size_count == 0);
    CHECK(replay_buffer->update_count == 0);
    CHECK(probe_state->forward_count == 0);
    CHECK(learner.GetLearnStep() == 0);

    const auto after = model.GetOnlineParameters();
    REQUIRE(after.size() == before.size());
    for (size_t i = 0; i < after.size(); ++i) {
        CHECK(after[i].equal(before[i]));
    }
}

TEST_CASE("Disabled learner reports known diagnostic keys as NaN", "[dqn][learner][enabled][nan]")
{
    // 未測定の既知keyはnullopt(未知扱い)でも 0(偽装)でもなくNaNで返す。
    TestNetworkModel model;
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.enabled = false;

    auto env_spec = MakeLearnerEnvSpec();
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
    const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(results.size() == 1);
    const auto& result = results.front();

    for (const char* key : {
        "loss", "td_mean", "td_std", "grad_norm", "grad_clip_ratio",
        "q_std", "q_gap", "q_gap_rel",
        "q_max_mean", "q_max_max", "q_max_std", "q_sa_mean",
        "per_td_error_abs_max", "per_prio_clip_ratio" }) {
        CAPTURE(key);
        const auto value = result->GetScalar(key);
        REQUIRE(value.has_value());
        CHECK(std::isnan(*value));
    }
    CHECK_FALSE(result->GetScalar("no_such_metric_key").has_value());

    // 学習停止中も 6 群の既知キーは未知扱いにせず、未成立値として返す。
    for (const char* key : {"plasticity_dormant_ratio", "policy_churn_action_ratio",
        "replay_fit_unsampled_td_mean", kNoisyQAbsDiffKey, "attention_entropy.[0]", "grad_noise_scale_adam"}) {
        CAPTURE(key);
        const auto value = result->GetScalar(key);
        REQUIRE(value.has_value());
        CHECK(std::isnan(*value));
    }

    // $agent 経由の replaybuffer.* も Learner が所有する既知の名前空間なので、
    // RBを構築しないRunでもNaNで返す。nullopt だと購読側がupdateごとにWARNを出す。
    for (const char* key : {
        "replaybuffer.per.last_evicted_never_sampled_ratio",
        "replaybuffer.per.actor_initial_mass_ratio",
        "replaybuffer.size" }) {
        CAPTURE(key);
        const auto value = learner.GetScalar(key);
        REQUIRE(value.has_value());
        CHECK(std::isnan(*value));
    }
    CHECK_FALSE(learner.GetScalar("no_such_agent_key").has_value());
}

TEST_CASE("LearnerConfig keeps learning enabled by default", "[dqn][learner][enabled][config]")
{
    CHECK(dqn::LearnerConfig{}.enabled);
    CHECK(dqn::DefaultDQNAgentConfig(WithDefaultForwardConfig(anet::ConfigData{})).learner.enabled);
}

TEST_CASE("DefaultDQNAgentConfig warns when learning is disabled without a checkpoint", "[dqn][learner][enabled][config]")
{
    // 初期重みの評価も意図的な構成としてあり得るので、止めずWARNだけ出す。
    anet::ConfigData config_data;
    config_data.Set("DefaultDQNAgent.learner.enabled", "false");

    anet::test::LogCaptureGuard logs;
    const dqn::DefaultDQNAgentConfig config(WithDefaultForwardConfig(config_data));
    CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(WithDefaultForwardConfig(config_data)));
    logs.Flush();

    CHECK_FALSE(config.learner.enabled);
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
    CHECK(anet::test::HasRecordContaining(
        logs.Records(), wxLOG_Warning, { "learner.enabled=false", "auto_load_file" }));

    config_data.Set("DefaultDQNAgent.auto_load_file", "agent_close.anet");
    anet::test::LogCaptureGuard loaded_logs;
    const dqn::DefaultDQNAgentConfig loaded(WithDefaultForwardConfig(config_data));
    loaded_logs.Flush();

    CHECK_FALSE(loaded.learner.enabled);
    CHECK_FALSE(anet::test::HasRecordContaining(
        loaded_logs.Records(), wxLOG_Warning, { "learner.enabled=false" }));
}


// ======================================================
// PER の優先度
// ======================================================

TEST_CASE("PER priority prepare/apply counts only priorities changed by clipping", "[dqn][per][clip]")
{
    const bool with_diagnostics = GENERATE(false, true);
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.per.enabled = true;
    config.per.eps = 0.1f;
    config.per.priority_clip.enabled = true;
    config.per.priority_clip.value = 1.0f;

    auto env_spec = MakeLearnerEnvSpec();
    TestNetworkModel model;
    rl::BatchEnvSpec batch_env_spec{ 1, 1 };
    TestLearner learner(config, model, batch_env_spec, env_spec, dqn::LearnerForwardResources{});
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->priority_update_result = rl::ReplayPriorityUpdateResult{
        .applied_count = 2,
        .stale_count = 1,
        .actor_learner_pair_count = 4,
        .actor_learner_positive_pair_ratio = 0.75f,
        .actor_learner_ratio_median = 1.25f,
        .actor_learner_log_ratio_mean = -0.5f,
        .actor_learner_spearman = 0.6f,
    };
    learner.UseReplayBuffer(replay_buffer);

    rl::ExperienceSamples samples;
    samples.replay_item_keys = torch::tensor({ 3, 4, 5 }, torch::TensorOptions().dtype(torch::kInt64));
    samples.is_weights = torch::tensor({ 0.2f, 0.3f, 0.5f });
    samples.per_priority_sources = torch::tensor(
        { static_cast<int8_t>(rl::ReplayPrioritySource::FIXED_INITIAL),
          static_cast<int8_t>(rl::ReplayPrioritySource::LEARNER_UPDATED),
          static_cast<int8_t>(rl::ReplayPrioritySource::LEARNER_UPDATED) },
        torch::TensorOptions().dtype(torch::kInt8));

    // clip前priorityが上限未満・等値・超過となる3境界を同時に検証する。
    auto td_error = torch::tensor({ -0.2f, 0.9f, 2.0f });
    auto upper_tail_std = torch::tensor({ 1.0f, 2.0f, 3.0f });
    const auto iqn_diagnostics = with_diagnostics ? torch::arange(7, torch::kFloat32) + 10.0f : torch::Tensor();
    const auto munchausen_diagnostics = with_diagnostics ? torch::arange(5, torch::kFloat32) + 20.0f : torch::Tensor();
    auto pending = learner.PreparePerPriorityUpdate(
        samples, td_error, iqn_diagnostics, upper_tail_std, munchausen_diagnostics);

    REQUIRE(pending.enabled);
    const auto expected_indices = std::vector<int64_t>{ 3, 4, 5 };
    CHECK(pending.indices == expected_indices);
    REQUIRE(pending.per_sample_initial_count.defined());
    CHECK(pending.per_sample_initial_count.item<float>() == Catch::Approx(1.0f).margin(1.0e-6f));

    auto result = learner.ApplyPerPriorityUpdate(std::move(pending));
    if (with_diagnostics) {
        CHECK(torch::equal(result.iqn_diagnostics, iqn_diagnostics));
        CHECK(torch::equal(result.munchausen_diagnostics, munchausen_diagnostics));
    }

    CHECK(replay_buffer->update_count == 1);
    CHECK(replay_buffer->last_indices == expected_indices);
    REQUIRE(replay_buffer->last_priorities.size() == 3);
    CHECK(replay_buffer->last_priorities[0] == Catch::Approx(0.3f).margin(1.0e-6f));
    CHECK(replay_buffer->last_priorities[1] == Catch::Approx(1.0f).margin(1.0e-6f));
    CHECK(replay_buffer->last_priorities[2] == Catch::Approx(1.0f).margin(1.0e-6f));

    REQUIRE(result.per_priorities.defined());
    CHECK(result.per_priorities.device().is_cpu());
    CHECK(torch::allclose(result.per_priorities, torch::tensor({ 0.3f, 1.0f, 1.0f })));
    REQUIRE(result.per_clipped_count.defined());
    CHECK(result.per_clipped_count.device().is_cpu());
    CHECK(result.per_clipped_count.item<int64_t>() == 1);
    CHECK(result.per_minibatch_size == 3);
    REQUIRE(result.per_is_weights.defined());
    CHECK(torch::allclose(result.per_is_weights, samples.is_weights));
    REQUIRE(result.per_sample_initial_count.defined());
    CHECK(result.per_sample_initial_count.item<float>() == Catch::Approx(1.0f).margin(1.0e-6f));
    CHECK(result.per_update_result.applied_count == 2);
    CHECK(result.per_update_result.stale_count == 1);
    CHECK(result.per_update_result.actor_learner_pair_count == 4);
    CHECK(result.per_update_result.actor_learner_positive_pair_ratio == Catch::Approx(0.75f));
    CHECK(result.per_update_result.actor_learner_ratio_median == Catch::Approx(1.25f));
    CHECK(result.per_update_result.actor_learner_log_ratio_mean == Catch::Approx(-0.5f));
    CHECK(result.per_update_result.actor_learner_spearman == Catch::Approx(0.6f));

    dqn::OptimizerStepResult opt_result;
    auto batch_result = learner.MakeBatchUpdateResult(
        torch::tensor(0.0f),
        td_error,
        opt_result,
        torch::zeros({ 3 }),
        torch::zeros({ 3 }),
        result);
    auto sample_initial_ratio = batch_result->GetScalar("per_sample_initial_ratio", -1);
    REQUIRE(sample_initial_ratio.has_value());
    CHECK(*sample_initial_ratio == Catch::Approx(1.0f / 3.0f).margin(1.0e-6f));
    CHECK(batch_result->GetScalar("per_priority_update_stale_ratio", -1).value()
        == Catch::Approx(1.0f / 3.0f).margin(1.0e-6f));
    CHECK(batch_result->GetScalar("per_actor_learner_pair_count", -1).value() == Catch::Approx(4.0f));
    CHECK(batch_result->GetScalar("per_actor_learner_positive_pair_ratio", -1).value() == Catch::Approx(0.75f));
    CHECK(batch_result->GetScalar("per_actor_learner_ratio_median", -1).value() == Catch::Approx(1.25f));
    CHECK(batch_result->GetScalar("per_actor_learner_log_ratio_mean", -1).value() == Catch::Approx(-0.5f));
    CHECK(batch_result->GetScalar("per_actor_learner_spearman", -1).value() == Catch::Approx(0.6f));
    const auto upper_tail_spearman = batch_result->GetScalar("upper_tail_priority_spearman", -1);
    REQUIRE(upper_tail_spearman.has_value());
    CHECK(*upper_tail_spearman == Catch::Approx(std::sqrt(3.0f) / 2.0f).margin(1.0e-6f));
}

TEST_CASE("Upper-tail priority Spearman handles rank direction and undefined cases", "[dqn][per][quantile][metrics]")
{
    auto calculate = [](const torch::Tensor& td_error, const torch::Tensor& upper_tail_std, bool use_per) {
        dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.per.enabled = use_per;
        config.per.eps = 0.0f;

        auto env_spec = MakeLearnerEnvSpec();
        TestNetworkModel model;
        TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
        auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
        learner.UseReplayBuffer(replay_buffer);

        const int64_t batch_size = td_error.size(0);
        rl::ExperienceSamples samples;
        samples.replay_item_keys = torch::arange(
            batch_size, torch::TensorOptions().dtype(torch::kInt64));
        auto pending = learner.PreparePerPriorityUpdate(
            samples, td_error, torch::Tensor(), upper_tail_std);
        auto per_result = learner.ApplyPerPriorityUpdate(std::move(pending));
        auto batch_result = learner.MakeBatchUpdateResult(
            torch::tensor(0.0f),
            td_error,
            dqn::OptimizerStepResult{},
            torch::zeros({ batch_size }),
            torch::zeros({ batch_size }),
            per_result);
        return batch_result->GetScalar("upper_tail_priority_spearman", -1).value();
    };

    // raw priorityと同順・逆順なら、それぞれ順位相関は+1・-1になる。
    const auto increasing_priority = torch::tensor({ 1.0f, 2.0f, 3.0f });
    CHECK(calculate(increasing_priority, torch::tensor({ 1.0f, 2.0f, 3.0f }), true)
        == Catch::Approx(1.0f));
    CHECK(calculate(increasing_priority, torch::tensor({ 3.0f, 2.0f, 1.0f }), true)
        == Catch::Approx(-1.0f));

    // 順位分散がない場合、batch不足、PER無効は相関を定義しない。
    CHECK(std::isnan(calculate(torch::tensor({ 1.0f }), torch::tensor({ 2.0f }), true)));
    CHECK(std::isnan(calculate(increasing_priority, torch::ones({ 3 }), true)));
    CHECK(std::isnan(calculate(torch::tensor({ 1.0f, -1.0f, 1.0f }),
        torch::tensor({ 1.0f, 2.0f, 3.0f }), true)));
    CHECK(std::isnan(calculate(increasing_priority, torch::tensor({ 1.0f, 2.0f, 3.0f }), false)));
}

TEST_CASE("PER IQN diagnostics classify only explicit initial priority sources", "[dqn][per][iqn][metrics]")
{
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.per.enabled = true;
    config.per.eps = 0.0f;

    auto env_spec = MakeLearnerEnvSpec();
    TestNetworkModel model;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    learner.UseReplayBuffer(replay_buffer);

    rl::ExperienceSamples samples;
    samples.replay_item_keys = torch::arange(5, torch::TensorOptions().dtype(torch::kInt64));
    samples.is_weights = torch::ones({ 5 });
    samples.per_priority_sources = torch::tensor(
        { static_cast<int8_t>(rl::ReplayPrioritySource::FIXED_INITIAL),
          static_cast<int8_t>(rl::ReplayPrioritySource::MAX_INITIAL),
          static_cast<int8_t>(rl::ReplayPrioritySource::ACTOR_INITIAL),
          static_cast<int8_t>(rl::ReplayPrioritySource::NONE),
          static_cast<int8_t>(rl::ReplayPrioritySource::LEARNER_UPDATED) },
        torch::TensorOptions().dtype(torch::kInt8));
    const auto diagnostics = torch::tensor({ 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f });

    auto pending = learner.PreparePerPriorityUpdate(samples, torch::zeros({ 5 }), diagnostics);
    CHECK(pending.per_sample_initial_count.item<float>() == Catch::Approx(3.0f));
    CHECK(pending.per_sample_fixed_initial_count.item<float>() == Catch::Approx(1.0f));
    CHECK(pending.per_sample_max_initial_count.item<float>() == Catch::Approx(1.0f));
    CHECK(pending.per_sample_actor_initial_count.item<float>() == Catch::Approx(1.0f));

    const auto result = learner.ApplyPerPriorityUpdate(std::move(pending));
    CHECK(replay_buffer->update_count == 1);
    REQUIRE(result.iqn_diagnostics.defined());
    CHECK(torch::equal(result.iqn_diagnostics, diagnostics));
}


// ======================================================
// Optimizer と演算精度
// ======================================================

constexpr char kUpdateNorm[] = "q_param_update_norm";
constexpr char kUpdateRatio[] = "q_param_update_ratio";

static rl::ScalarMetricSubscription MakeUpdateSubscription(const char* key, int interval = 1)
{
    return {.source_key = key, .event = rl::EventType::LEARN, .target = rl::EventField::UPDATE_RESULT,
        .interval = interval, .scope = rl::RunnerScope::TRAIN};
}

static torch::Tensor SnapshotOnlineQ(const dqn::NetworkModel& model)
{
    std::vector<torch::Tensor> rows;
    for (const auto& p : model.GetOnlineParameters()) rows.push_back(p.detach().flatten());
    return torch::cat(rows).to(torch::kDouble);
}

static void CheckOnlineUpdate(const rl::BatchUpdateResult& result, const torch::Tensor& before,
    const dqn::NetworkModel& model, bool norm = true, bool ratio = true)
{
    const auto width = (SnapshotOnlineQ(model) - before).norm().item<double>();
    const auto base = before.norm().item<double>();
    const auto check = [&](const char* key, bool requested, double expected) {
        CAPTURE(key, requested, expected);
        const auto actual = result.GetScalar(key);
        REQUIRE(actual.has_value());
        if (requested && std::isfinite(expected)) {
            CHECK(std::abs(*actual - expected) <= 1e-6 + 1e-5 * std::abs(expected));
        } else {
            CHECK(std::isnan(*actual));
        }
    };
    check(kUpdateNorm, norm, width);
    check(kUpdateRatio, ratio && base > 0, base > 0 ? width / base : 0);
}

TEST_CASE("Online Q update diagnostics measure one actual step only when requested", "[dqn][rfd0232][q_update]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const int selection = GENERATE(0, 1, 2, 3, 4);
    const auto region = GENERATE("Learner::UpdateFromSamples.q_snapshot", "Learner::UpdateFromSamples.q_delta");
    const auto data = MakeNoisyOptimizerTestData();
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.enabled = selection != 4;
    config.use_fused_optimizer = false;
    const auto env = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 921);
    dqn::TDLearner learner(config, model, nullptr, kTopEpisodeSingleLane, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data));
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    if (selection != 0 && selection != 2) subscriptions.push_back(MakeUpdateSubscription(kUpdateNorm, 2));
    if (selection >= 2) subscriptions.push_back(MakeUpdateSubscription(kUpdateRatio, 3));
    learner.ConfigureScalarMetricSubscriptions(subscriptions);

    // ウォームアップと学習休止中を含め、区間ごとに同じ更新列を流して測定回数を数える。
    int step = 0;
    for (rl::step_t t = 0; t < 12 && step < 7; ++t) {
        CAPTURE(selection, step, region);
        const auto before = SnapshotOnlineQ(model);
        const bool norm = (selection == 1 || selection == 3) && step % 2 == 0;
        const bool ratio = (selection == 2 || selection == 3) && step % 3 == 0;
        const int previous_step = step;
        const auto calls = CountProfileOperator([&] {
            const auto updates = learner.UpdateFromBatch({.exp_step = t}, MakeNoisyOptimizerExperience(t, 2));
            REQUIRE(updates.size() <= 1);
            if (!updates.empty()) {
                CheckOnlineUpdate(*updates.front(), before, model, norm, ratio);
                ++step;
            }
        }, region);
        CHECK(calls == ((norm || ratio) && step != previous_step ? 1 : 0));
    }
    CHECK(step == 7);
}

TEST_CASE("Q subscriptions preserve losses parameters and subsequent replay draws", "[dqn][rfd0232][q_update]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const int selection = GENERATE(1, 2, 3);
    const bool per = GENERATE(false, true);
    CAPTURE(selection, per);
    const auto data = MakeNoisyOptimizerTestData();
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.per.enabled = per;
    config.replay_batch_size = 3;
    config.replay_capacity = 32;
    const auto env = MakeLearnerEnvSpec();
    // TD と同じ更新を行い、抽選結果を上書きされる前に控える。
    struct RecordingLearner final : dqn::Learner {
        using Learner::Learner;
        using Learner::SetupOptimizer;
        using Learner::SetupReplayBuffer;

        std::shared_ptr<dqn::BatchUpdateResult> UpdateFromSamples(const rl::ExperienceSamples& samples) override
        {
            keys = samples.replay_item_keys.clone();
            return Learner::UpdateFromSamples(samples);
        }

        torch::Tensor keys;
    };
    struct Step {
        torch::Tensor keys;
        torch::Tensor parameters;
        float loss;
    };
    const auto run = [&](int mask) {
        torch::manual_seed(921);
        dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env.state_spec.obs_spec, 1,
            std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 921);
        RecordingLearner learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 98, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data), 443);
        learner.SetupReplayBuffer(kTopEpisodeSingleLane, env, 98);
        learner.SetupOptimizer();
        std::vector<rl::ScalarMetricSubscription> subscriptions;
        if (mask & 1) subscriptions.push_back(MakeUpdateSubscription(kUpdateNorm, 2));
        if (mask & 2) subscriptions.push_back(MakeUpdateSubscription(kUpdateRatio, 3));
        learner.ConfigureScalarMetricSubscriptions(subscriptions);
        std::vector<Step> trace;
        for (rl::step_t t = 0; t < 16 && trace.size() < 8; ++t) {
            const auto updates = learner.UpdateFromBatch({.exp_step = t}, MakeNoisyOptimizerExperience(t, float(t + 1)));
            REQUIRE(updates.size() <= 1);
            if (updates.empty()) continue;
            trace.push_back({.keys = learner.keys, .parameters = SnapshotOnlineQ(model),
                .loss = updates.front()->GetScalar(kLossKey).value()});
        }
        return trace;
    };
    const auto ordinary = run(0);
    const auto measured = run(selection);
    REQUIRE(ordinary.size() == 8);
    REQUIRE(measured.size() == ordinary.size());
    // step 6 の次に引く行まで順序を含めて比較する。
    for (size_t i = 0; i < ordinary.size(); ++i) {
        CAPTURE(i);
        CHECK(measured[i].keys.equal(ordinary[i].keys));
        CHECK(measured[i].parameters.equal(ordinary[i].parameters));
        CHECK(measured[i].loss == ordinary[i].loss);
    }
}

TEST_CASE("Q diagnostics distinguish a zero base, FP16 overflow and nonfinite parameters", "[dqn][rfd0232][q_update]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    enum class Scenario { Zero, Overflow, Nonfinite };
    const auto scenario = GENERATE(Scenario::Zero, Scenario::Overflow, Scenario::Nonfinite);
    CAPTURE(scenario);
    const bool fp16 = scenario == Scenario::Overflow;
    const bool amp = scenario != Scenario::Zero;
    if (amp && !torch::cuda::is_available()) SKIP("CUDA AMP unavailable");
    const torch::Device device(amp ? torch::kCUDA : torch::kCPU);
    const auto data = MakeNoisyOptimizerTestData();
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.use_fused_optimizer = false;
    config.use_amp = amp;
    config.use_amp_bf16 = scenario == Scenario::Nonfinite;
    const auto env = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, device, anet::nn::NetworkConfig(data), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 921);
    dqn::TDLearner learner(config, model, nullptr, kTopEpisodeSingleLane, env, device, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data));
    learner.ConfigureScalarMetricSubscriptions({MakeUpdateSubscription(kUpdateNorm), MakeUpdateSubscription(kUpdateRatio)});
    for (auto& parameter : model.GetOnlineParameters()) {
        if (scenario == Scenario::Zero) {
            parameter.detach().zero_();
        } else {
            // 勾配だけを非有限にする。FP16 は GradScaler が更新を見送り、BF16 は実際に重みが壊れる。
            parameter.register_hook([](torch::Tensor grad) {
                return torch::full_like(grad, std::numeric_limits<float>::infinity());
            });
        }
    }
    const auto before = SnapshotOnlineQ(model);
    REQUIRE(learner.UpdateFromBatch({}, MakeNoisyOptimizerExperience(0, 2)).empty());
    const auto updates = learner.UpdateFromBatch({.exp_step = 1}, MakeNoisyOptimizerExperience(1, 2));
    REQUIRE(updates.size() == 1);
    CheckOnlineUpdate(*updates.front(), before, model);
    const auto after = SnapshotOnlineQ(model);
    if (fp16) CHECK(after.equal(before));
    else if (scenario == Scenario::Zero) CHECK(after.norm().item<double>() > 0);
    else CHECK_FALSE(after.isfinite().all().item<bool>());
}

TEST_CASE("Optimizer helper keeps QR-DQN FP32 grad clip result contract", "[dqn][optimizer]")
{
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.use_amp = false;
    config.use_amp_bf16 = false;
    config.use_grad_clip = true;
    config.grad_clip_tau = 0.5f;

    auto env_spec = MakeLearnerEnvSpec();
    TestNetworkModel model;
    rl::BatchEnvSpec batch_env_spec{ 1, 1 };
    TestLearner learner(config, model, batch_env_spec, env_spec, dqn::LearnerForwardResources{});
    learner.UseSgd(0.1f);

    auto weight_before = model.GetOnlineParameters()[0].detach().clone().cpu();
    auto obs = anet::TensorDict{ { kVectorKey, torch::tensor({ { 3.0f, 4.0f } }) } };
    auto loss = model.GetOnlineNetwork()->Forward(obs).At("q").sum();
    auto result = learner.Optimize(loss, loss.reshape({1}));

    CHECK_FALSE(result.grad_norm.has_value());
    REQUIRE(result.grad_norm_tensor.defined());
    CHECK(result.grad_norm_tensor.item<float>() == Catch::Approx(5.0f).margin(1.0e-5f));
    CHECK(result.grad_clip_tau == Catch::Approx(0.5f).margin(1.0e-6f));
    CHECK(result.grad_clip_ratio == Catch::Approx(0.0f).margin(1.0e-6f));

    auto weight_delta = model.GetOnlineParameters()[0].detach().cpu() - weight_before;
    CHECK(weight_delta[0][0].item<float>() == Catch::Approx(-0.03f).margin(1.0e-5f));
    CHECK(weight_delta[0][1].item<float>() == Catch::Approx(-0.04f).margin(1.0e-5f));
}

TEST_CASE("DQN learner BF16 autocast follows learner device", "[dqn][learner][amp][bf16]")
{
    std::vector<torch::Device> devices{ torch::Device(torch::kCPU) };
    if (torch::cuda::is_available()) {
        devices.emplace_back(torch::Device(torch::kCUDA, 0));
    }

    for (const auto& device : devices) {
        INFO("device=" << device.str());

        auto probe_state = std::make_shared<AutocastProbeState>();
        AutocastProbeNetworkModel model(probe_state, device);
        auto env_spec = MakeLearnerEnvSpec();
        rl::BatchEnvSpec batch_env_spec{ 2, 1 };

        dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.use_amp = true;
        config.use_amp_bf16 = true;
        config.use_fused_optimizer = false;
        config.use_grad_clip = false;
        config.per.enabled = false;
        config.replay_batch_size = 2;
        config.replay_capacity = 8;

        dqn::ActionPolicyConfig target_policy_config;
        target_policy_config.use_amp = true;
        target_policy_config.use_amp_bf16 = true;
        auto target_policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(
            target_policy_config,
            false,
            0,
            device);

        const auto device_type = device.type();
        const bool original_enabled = at::autocast::is_autocast_enabled(device_type);
        dqn::TDLearner learner(
            config,
            model,
            nullptr,
            batch_env_spec,
            env_spec,
            device,
            123,
            kTestAgentSeed,
            target_policy,
            dqn::LearnerForwardResources{},
            456);

        auto result = learner.UpdateFromSamples(MakeAutocastProbeSamples(device));

        REQUIRE(result != nullptr);
        REQUIRE(probe_state->forward_count > 0);
        CHECK(probe_state->enabled_count == probe_state->forward_count);
        CHECK(probe_state->last_device_type == device_type);
        CHECK(at::autocast::is_autocast_enabled(device_type) == original_enabled);
    }
}


// ======================================================
// Skip 学習
// ======================================================

TEST_CASE("Skip forward mode validates recognized values even when skip is disabled", "[dqn][rfd0106][rfd0106-mode]")
{
    const bool enabled = GENERATE(false, true);
    auto data = MakeRfd0104ConfigData();
    data.Set("DefaultDQNAgent.skip.enabled", enabled);
    data.Set("DefaultDQNAgent.actor.[eval].skip.nn_forward_mode", "unknown");
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(
        "Invalid DefaultDQNAgent.actor.[eval].skip.nn_forward_mode='unknown'; expected shared or dedicated."));
}

TEST_CASE("Explicit skip forward references are validated in every mode", "[dqn][rfd0106][rfd0106-reference]")
{
    const bool enabled = GENERATE(false, true);
    const auto mode = GENERATE(std::string("shared"), std::string("dedicated"));
    auto data = MakeRfd0104ConfigData();
    data.Set("DefaultDQNAgent.skip.enabled", enabled);
    data.Set("DefaultDQNAgent.actor.[eval].skip.nn_forward_mode", mode);
    data.Set("DefaultDQNAgent.actor.[eval].skip.nn_forward_key", "undeclared");
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(
        "Invalid DefaultDQNAgent.actor.[eval].skip.nn_forward_key='undeclared'; expected a declared nn_forward key."));
}

TEST_CASE("Dedicated skip requires keys for all declared Actors only while enabled", "[dqn][rfd0106][rfd0106-required]")
{
    const bool enabled = GENERATE(false, true);
    auto data = MakeRfd0104ConfigData();
    data.Set("DefaultDQNAgent.skip.enabled", enabled);
    data.Set("DefaultDQNAgent.actor.[train].skip.nn_forward_mode", "dedicated");
    data.Set("DefaultDQNAgent.actor.[eval].skip.nn_forward_mode", "dedicated");
    if (enabled) {
        CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data),
            Catch::Matchers::ContainsSubstring("Missing DefaultDQNAgent.actor.[train].skip.nn_forward_key; expected a declared nn_forward key when "
                "DefaultDQNAgent.actor.[train].skip.nn_forward_mode=dedicated and DefaultDQNAgent.skip.enabled=true.")
            && Catch::Matchers::ContainsSubstring("Missing DefaultDQNAgent.actor.[eval].skip.nn_forward_key; expected a declared nn_forward key when "
                "DefaultDQNAgent.actor.[eval].skip.nn_forward_mode=dedicated and DefaultDQNAgent.skip.enabled=true."));
    } else {
        CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    }
}

TEST_CASE("Shared skip warns once per explicit unused key only while enabled", "[dqn][rfd0106][rfd0106-warning]")
{
    const bool enabled = GENERATE(false, true);
    const auto mode = GENERATE(std::string("shared"), std::string("dedicated"));
    auto data = MakeRfd0104ConfigData();
    data.Set("DefaultDQNAgent.skip.enabled", enabled);
    for (const auto* actor : {"train", "eval"}) {
        const auto prefix = std::string("DefaultDQNAgent.actor.[") + actor + "].skip.";
        data.Set(prefix + "nn_forward_mode", mode);
        data.Set(prefix + "nn_forward_key", "test_default");
    }
    anet::test::LogCaptureGuard logs;
    CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
    logs.Flush();
    // 宣言ごとに一度だけ診断し、無効状態と dedicated の明示参照には出さない。
    for (const auto* actor : {"train", "eval"}) {
        const auto prefix = std::string("DefaultDQNAgent.actor.[") + actor + "].skip.";
        const auto expected = prefix + "nn_forward_key='test_default' is unused with " + prefix
            + "nn_forward_mode=shared; expected " + prefix + "nn_forward_mode=dedicated to use this value.";
        int count = 0;
        for (const auto& record : logs.Records()) {
            if (record.level == wxLOG_Warning && record.message == expected) ++count;
        }
        CHECK(count == (enabled && mode == "shared" ? 1 : 0));
    }
}

TEST_CASE("Skip length values are validated even when the Actor or Learner does not use them", "[dqn][rfd0104][config]")
{
    const bool enabled = GENERATE(false, true);
    const bool learning = GENERATE(false, true);
    const auto mode = GENERATE(std::string("full"), std::string("single"), std::string("variable"));
    const auto value = GENERATE(std::string("missing"), std::string("zero"), std::string("negative"),
        std::string("large"), std::string("valid"), std::string("unknown_type"));
    CAPTURE(enabled, learning, mode, value);
    auto data = MakeRfd0104ConfigData();
    data.Set("DefaultDQNAgent.skip.enabled", enabled);
    data.Set("DefaultDQNAgent.learner.enabled", learning);
    data.Set("DefaultDQNAgent.actor.[train].skip.max_length_mode", mode);
    const std::string key = "DefaultDQNAgent.actor.[train].skip.max_length";
    if (value != "missing") data.Set(key, value == "zero" ? 0 : value == "negative" ? -1 : value == "large" ? 4 : 1);
    if (value == "unknown_type") data.Set(key + ".type", "unknown");
    const bool invalid = value == "zero" || value == "negative" || value == "unknown_type"
        || (enabled && value == "large") || (enabled && mode == "variable" && value == "missing");
    anet::test::LogCaptureGuard logs;
    if (invalid) CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring("skip.max_length"));
    else CHECK_NOTHROW(dqn::DefaultDQNAgentConfig(data));
}

TEST_CASE("Skip scalar readback timing", "[.][rfd0098-readback]")
{
    if (!torch::cuda::is_available()) return;
    // 代表のN=64/J=10で、初回取得の集約・同期転送とキャッシュ後の読取を合わせて測る。
    const auto options = torch::TensorOptions().device(torch::kCUDA);
    const auto actions = torch::zeros({64}, options.dtype(torch::kLong));
    const rl::AuxData aux{{"skip_decision", torch::ones({64}, options.dtype(torch::kBool))},
        {"skip_length", torch::ones({64}, options.dtype(torch::kLong))},
        {"skip_q_values", torch::ones({64, 10}, options.dtype(torch::kFloat32))}};
    const auto metrics = torch::ones({5}, options.dtype(torch::kFloat32));
    for (const bool actor : {true, false}) {
        double microseconds = 0;
        for (int index = 0; index < 220; ++index) {
            dqn::DQNActionInfo action(actions, {}, aux);
            dqn::BatchUpdateResult update;
            update.skip_metrics = metrics;
            const auto started = std::chrono::steady_clock::now();
            if (actor) {
                REQUIRE(*action.GetScalar("skip_decision_rate") == 1);
                for (int length = 1; length <= 10; ++length) action.GetScalar("skip_length_rate.[" + std::to_string(length) + "]");
            } else {
                REQUIRE(*update.GetScalar("skip_loss") == 1);
                update.GetScalar("skip_grad_norm");
            }
            if (index >= 20) microseconds += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
        }
        std::cout << "Skip readback " << (actor ? "Actor N=64 J=10" : "Learner 5 scalars")
            << " mean_microseconds=" << microseconds / 200 << std::endl;
    }
}

TEST_CASE("TempoRL exposes only the ordinary bootstrap rows in target capture", "[rfd0212][dqn][plasticity][rfd0098]")
{
    class CaptureLearner final : public dqn::Learner {
    public:
        using dqn::Learner::Learner;
        void PrepareTargetCapture()
        {
            SetupOptimizer();
            plasticity_.target_request.Add(anet::nn::PlasticityMetric::FEATURE_NORM);
        }
    };

    static constexpr char kMunchausenDisabled[] = "off";
    const std::string mode = GENERATE(kMunchausenDisabled, dqn::MunchausenValues::kLogPolicyTarget,
        dqn::MunchausenValues::kLogPolicyOnline, dqn::MunchausenValues::kLogPolicyOnlineReuse);
    CAPTURE(mode);
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeLearnerEnvSpec();
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys[anet::nn::kKey_DefaultOutput] = anet::nn::kKey_DefaultOutput;
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, &skip);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.final_feature_branch_key = kFixtureMainBranch;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_amp = false;
    config.use_fused_optimizer = false;
    config.munchausen.enabled = mode != kMunchausenDisabled;
    if (config.munchausen.enabled) config.munchausen.log_policy_mode = mode;
    CaptureLearner learner(config, model, {2, 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    learner.ConfigureScalarMetricSubscriptions({{.source_key = kRfd0121PlasticityTargetSrank,
        .event = rl::EventType::LEARN, .interval = 1, .scope = rl::RunnerScope::TRAIN}});
    learner.PrepareTargetCapture();

    // Flatten で特徴を作る。current、通常の next、窓の next を値で見分けられるようにする。
    const auto bootstrap = torch::tensor({{5.0f, 6.0f}, {7.0f, 8.0f}});
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict(kVectorKey, torch::ones({2, 2}));
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::ones({2});
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.next_state.next_obs = anet::TensorDict(kVectorKey, bootstrap);
    samples.next_state.terminals = torch::zeros({2}, torch::kBool);
    samples.window.lengths = samples.n_steps;
    samples.window.max_lengths = samples.n_steps;
    samples.window.returns = samples.target_returns;
    samples.window.next_obs = anet::TensorDict(kVectorKey, torch::full({2, 2}, 12.0f));
    samples.window.terminals = samples.next_state.terminals;
    samples.window.truncated = torch::zeros({2}, torch::kBool);

    const auto result = learner.UpdateFromSamples(samples);
    REQUIRE(result->plasticity_target_features.defined());
    CHECK(torch::equal(result->plasticity_target_features, bootstrap));
}

TEST_CASE("DQN checkpoint does not attribute fixed skip-primary decay to config", "[dqn][rfd0194]")
{
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeLearnerEnvSpec();
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, &skip);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.skip.feature_gradient = "split";
    TestLearner learner(config, model, {1, 1}, env, dqn::LearnerForwardResources{});
    learner.SetupAdamW();
    auto& options = static_cast<torch::optim::AdamWOptions&>(learner.SkipPrimaryOptimizer().param_groups().front().options());
    options.weight_decay(0.25);

    std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(bytes);
    REQUIRE(learner.Save(output) > 0);
    bytes.seekg(0);
    anet::InputArchive input(bytes);
    anet::test::LogCaptureGuard logs;
    REQUIRE(learner.Load(input) > 0);
    logs.Flush();
    bool found_difference = false;
    for (const auto& record : logs.Records()) {
        if (record.message.find("role=primary_skip option=weight_decay") == std::string::npos) continue;
        found_difference = true;
        CHECK(record.message.find("checkpoint=0.25 fixed=0") != std::string::npos);
        CHECK(record.message.find("key=") == std::string::npos);
    }
    CHECK(found_difference);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message, {"optimizer options applied", "fixed weight decay 0"}));
}

TEST_CASE("Shared skip baseline and feature seam preserve their gradient contracts", "[dqn][rfd0098]")
{
    for (const bool distributional : {false, true}) {
        const auto options = torch::TensorOptions().requires_grad(true);
        auto primary_q = torch::tensor({{3.0f, 5.0f}}, options);
        auto primary_dist = torch::tensor({{{2.0f, 4.0f}, {4.0f, 6.0f}}}, options);
        auto advantage = torch::arange(distributional ? 12 : 6, torch::kFloat32)
            .reshape(distributional ? std::vector<int64_t>{1, 2, 3, 2} : std::vector<int64_t>{1, 2, 3}).requires_grad_(true);
        anet::TensorDict primary{{"q", primary_q}, {"q_dist", primary_dist}};
        anet::TensorDict output{{distributional ? "skip_q_dist" : "skip_q", advantage}};
        dqn::SkipConfig config;
        config.max_length = 3;
        config.head.use_dueling = true;
        const auto values = dqn::ReadSkipValues(output, primary, torch::tensor({1}, torch::kInt64), config);
        const auto selected = values.At(distributional ? "q_dist" : "q");
        CHECK(torch::equal(selected.select(1, 0), distributional ? primary_dist.select(1, 1) : primary_q.select(1, 1)));
        selected.sum().backward();
        CHECK_FALSE(primary_q.grad().defined());
        CHECK_FALSE(primary_dist.grad().defined());
        REQUIRE(advantage.grad().defined());
        CHECK(advantage.grad().abs().sum().item<float>() > 0.0f);
        for (const bool stop : {false, true}) {
            const auto seam = dqn::MakeSkipInput({}, primary, torch::tensor({1}, torch::kInt64), stop);
            CHECK(seam.At("q").requires_grad() == !stop);
            CHECK(seam.At("q").is_same(primary_q) == !stop);
        }
    }
}

TEST_CASE("Skip updates reject nonfinite gradients before either optimizer applies them", "[dqn][rfd0098][rfd0098-review-nan]")
{
#if ANET_ENABLE_TENSOR_NAN_CHECK
    anet::test::RegisterStandardNetworkModules();
    const bool poison_skip = GENERATE(false, true);
    const bool bf16 = GENERATE(false, true);
    const auto poison = GENERATE(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity());
    const auto env = MakeLearnerEnvSpec();
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, anet::rl::dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, &skip);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_td_clip = false;
    config.use_amp = bf16;
    config.use_amp_bf16 = bf16;
    config.use_fused_optimizer = false;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    const auto network = poison_skip ? model.GetSkipOnlineNetwork() : model.GetOnlineNetwork();
    const auto parameter = network->parameters().front();
    const auto before = parameter.detach().clone();
    // forward値は有限のまま、backwardで選んだNetworkだけを壊す。
    parameter.register_hook([poison](torch::Tensor grad) { return torch::full_like(grad, poison); });
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 2})}};
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::ones({2});
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::ones({2}, torch::kBool);
    samples.window.lengths = samples.n_steps;
    samples.window.max_lengths = samples.n_steps;
    samples.window.returns = samples.target_returns;
    samples.window.next_obs = samples.obs;
    samples.window.terminals = samples.next_state.terminals;
    samples.window.truncated = torch::zeros({2}, torch::kBool);
    CHECK_THROWS_WITH(learner.UpdateFromSamples(samples), Catch::Matchers::ContainsSubstring("Nonfinite gradient norms"));
    CHECK(torch::equal(parameter, before));
#else
    SUCCEED("Gradient NaN checks are disabled in this build");
#endif
}

TEST_CASE("Split skip update adds independent Adam updates from the same parameters", "[dqn][rfd0103][split_numeric]")
{
    const bool fused = GENERATE(false, true);
    const bool clipped = GENERATE(false, true);
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeLearnerEnvSpec();
    anet::ConfigData data;
    data.Set("net.block.[SharedLinear].type", "Linear");
    data.Set("net.block.[SharedLinear].linear.out_features", 2);
    data.Set("net.branch.[shared].bind", "vector");
    data.Set("net.branch.[shared].structure", "SharedLinear");
    data.Set("net.body.output.[features]", "shared");
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data, "net"), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, &skip);
    auto config = WithDefaultLearnerForwardConfig();
    config.skip.feature_gradient = "split";
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.learning_rate.value = 0.01f;
    config.weight_decay.value = 0.2f;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_td_clip = false;
    config.use_amp = false;
    config.use_grad_clip = clipped;
    config.grad_clip_tau = 0.001f;
    config.use_fused_optimizer = fused;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    auto primary_parameters = model.GetOnlineParameters();
    auto skip_parameters = model.GetSkipOnlineNetwork()->parameters();
    {
        torch::NoGradGuard no_grad;
        for (auto& parameter : primary_parameters) parameter.fill_(0.1f);
        for (auto& parameter : skip_parameters) parameter.fill_(0.1f);
    }
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 2})}};
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::full({2}, 3.0f);
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::ones({2}, torch::kBool);
    samples.window.lengths = samples.n_steps;
    samples.window.max_lengths = samples.n_steps;
    samples.window.returns = torch::full({2}, 4.0f);
    samples.window.next_obs = samples.obs;
    samples.window.terminals = samples.next_state.terminals;
    samples.window.truncated = torch::zeros({2}, torch::kBool);

    // 同じ初期値から二つのlossを微分し、初回Adamの式で期待する更新量を作る。
    const auto primary = model.GetOnlineNetwork()->Forward(samples.obs);
    const auto auxiliary = model.GetSkipOnlineNetwork()->Forward(dqn::MakeSkipInput(samples.obs, primary, samples.actions, false));
    const auto primary_loss = torch::nn::functional::smooth_l1_loss(primary.At("q").squeeze(1), samples.target_returns);
    const auto skip_loss = torch::nn::functional::smooth_l1_loss(auxiliary.At("skip_q").reshape({2}), samples.window.returns);
    const auto norm = [](const std::vector<torch::Tensor>& parameters) {
        float squared = 0;
        for (const auto& parameter : parameters) {
            if (parameter.grad().defined()) squared += parameter.grad().square().sum().item<float>();
        }
        return std::sqrt(squared);
    };
    const auto delta = [&](const torch::Tensor& gradient, float global_norm) {
        const float scale = clipped ? std::min(1.0f, config.grad_clip_tau / (global_norm + 1e-6f)) : 1.0f;
        const auto grad = gradient * scale;
        return config.learning_rate.value * grad / (grad.abs() + config.adam_eps);
    };
    primary_loss.backward({}, true);
    const float primary_norm = norm(primary_parameters);
    std::vector<torch::Tensor> expected;
    for (auto& parameter : primary_parameters) {
        const auto grad = parameter.grad();
        expected.push_back(parameter.detach().clone() * (1 - config.learning_rate.value * config.weight_decay.value)
            - delta(grad, primary_norm));
        parameter.mutable_grad() = torch::Tensor();
    }
    skip_loss.backward();
    const float skip_primary_norm = norm(primary_parameters);
    const float skip_network_norm = norm(skip_parameters);
    for (size_t i = 0; i < primary_parameters.size(); ++i) {
        const auto grad = primary_parameters[i].grad();
        if (grad.defined()) expected[i] -= delta(grad, skip_primary_norm);
    }
    for (auto& parameter : skip_parameters) {
        const auto grad = parameter.grad();
        expected.push_back(parameter.detach().clone() * (1 - config.learning_rate.value * config.weight_decay.value)
            - delta(grad, skip_network_norm));
    }

    // 公開の学習更新を1回通し、共有部は二つ、各Headは一つの更新になることを確認する。
    learner.ConfigureScalarMetricSubscriptions({MakeUpdateSubscription(kUpdateNorm), MakeUpdateSubscription(kUpdateRatio)});
    const auto before_q = SnapshotOnlineQ(model);
    const auto result = learner.UpdateFromSamples(samples);
    CheckOnlineUpdate(*result, before_q, model);
    REQUIRE(result->GetScalar("skip_primary_grad_norm").has_value());
    CHECK(*result->GetScalar("skip_primary_grad_norm") == Catch::Approx(skip_primary_norm));
    REQUIRE(result->GetScalar("skip_primary_clip_ratio").has_value());
    CHECK(*result->GetScalar("skip_primary_clip_ratio") == (clipped ? 1.0f : 0.0f));
    auto actual = primary_parameters;
    actual.insert(actual.end(), skip_parameters.begin(), skip_parameters.end());
    for (size_t i = 0; i < actual.size(); ++i) {
        INFO("parameter=" << i);
        CHECK(torch::allclose(actual[i], expected[i], 1e-5, 1e-6));
    }

    // 両方のmomentを復元すると、同じparameterからの次の更新が完全一致する。
    std::stringstream checkpoint(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(checkpoint);
    learner.Save(output);
    checkpoint.seekg(0);
    anet::InputArchive header(checkpoint);
    int64_t role_count = 0;
    header.Read(role_count);
    REQUIRE(role_count == 5);
    std::vector<torch::Tensor> saved_parameters;
    for (const auto& parameter : actual) saved_parameters.push_back(parameter.detach().clone());
    learner.UpdateFromSamples(samples);
    std::vector<torch::Tensor> continued;
    for (const auto& parameter : actual) continued.push_back(parameter.detach().clone());
    {
        torch::NoGradGuard no_grad;
        for (size_t i = 0; i < actual.size(); ++i) actual[i].copy_(saved_parameters[i]);
    }
    checkpoint.seekg(0);
    anet::InputArchive input(checkpoint);
    learner.Load(input);
    learner.UpdateFromSamples(samples);
    for (size_t i = 0; i < actual.size(); ++i) CHECK(torch::equal(actual[i], continued[i]));
}

TEST_CASE("Skip kmax weights multiply IS weights without changing TD", "[dqn][rfd0103][skip_kmax]")
{
    const bool per = GENERATE(false, true);
    const std::string weighting = GENERATE(std::string("uniform"), std::string("kmax"));
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeLearnerEnvSpec();
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 3}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 3, dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, &skip);
    {
        torch::NoGradGuard no_grad;
        for (const auto& net : {model.GetOnlineNetwork(), model.GetSkipOnlineNetwork()}) {
            for (auto& parameter : net->parameters()) parameter.zero_();
        }
    }
    anet::ConfigData data;
    data.Set("DefaultDQNAgent.learner.skip.sample_weight", weighting);
    auto config = WithDefaultLearnerForwardConfig();
    config.skip = dqn::DefaultDQNAgentConfig(WithDefaultForwardConfig(data)).learner.skip;
    config.replay_capacity = 18;
    config.replay_batch_size = 3;
    config.update_warmup_steps = 1000;
    config.learning_rate.value = 0;
    config.per.enabled = per;
    config.use_tbo = false;
    config.use_td_clip = false;
    config.use_amp = false;
    config.use_grad_clip = false;
    config.use_fused_optimizer = false;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 3, .num_threads = 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    // PERの更新先を、warmup中の公開Push経路で実在する世代にする。
    for (rl::step_t step = 0; step < 6; ++step) {
        learner.UpdateFromBatch({.exp_step = step * 3}, MakeDeterminismExperience(step, 3));
    }
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::zeros({3, 2})}};
    samples.actions = torch::zeros({3}, torch::kInt64);
    samples.target_returns = torch::tensor({1.0f, 2.0f, 3.0f});
    samples.n_steps = torch::ones({3}, torch::kInt64);
    samples.is_weights = torch::tensor({1.0f, 0.5f, 0.25f});
    samples.replay_item_keys = torch::arange(3, torch::kInt64) + config.replay_capacity;
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::ones({3}, torch::kBool);
    samples.window.lengths = samples.n_steps;
    samples.window.max_lengths = torch::tensor({1, 2, 3}, torch::kInt64);
    samples.window.returns = samples.target_returns;
    samples.window.next_obs = samples.obs;
    samples.window.terminals = samples.next_state.terminals;
    samples.window.truncated = torch::zeros({3}, torch::kBool);
    learner.ConfigureScalarMetricSubscriptions({MakeUpdateSubscription(kUpdateNorm), MakeUpdateSubscription(kUpdateRatio)});
    const auto before_q = SnapshotOnlineQ(model);
    const auto result = learner.UpdateFromSamples(samples);
    CheckOnlineUpdate(*result, before_q, model);
    auto expected = torch::tensor({0.5f, 1.5f, 2.5f});
    if (per) expected *= samples.is_weights;
    if (weighting == "kmax") expected *= torch::tensor({0.5f, 1.0f, 1.5f});
    CHECK(*result->GetScalar("skip_loss") == Catch::Approx(expected.mean().item<float>()));
    CHECK(*result->GetScalar("skip_td_abs_mean") == 2.0f);
    CHECK(torch::equal(result->td_error, -samples.target_returns));
}

TEST_CASE("Skip target uses window return and duration and masks only terminal bootstrap", "[dqn][rfd0098]")
{
    anet::test::RegisterStandardNetworkModules();
    const bool hard_sync = GENERATE(false, true);
    const auto env = MakeLearnerEnvSpec();
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    const anet::nn::WeightInitConfig init;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 3}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 3, anet::rl::dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    dqn::NetworkModel model({.soft_update_tau = {.value = 0.25f}, .hard_update_interval = hard_sync ? 2 : -1}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, &skip);
    {
        torch::NoGradGuard no_grad;
        for (const auto& net : {model.GetOnlineNetwork(), model.GetTargetNetwork(), model.GetSkipOnlineNetwork(), model.GetSkipTargetNetwork()}) {
            for (auto& parameter : net->parameters()) parameter.zero_();
        }
        model.GetTargetNetwork()->named_parameters()["head.linear.bias"].fill_(4.0f);
        model.GetSkipOnlineNetwork()->named_parameters()["head.linear.bias"].fill_(1.0f);
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.learning_rate.value = 0;
    config.gamma.value = 0.5f;
    config.use_fused_optimizer = false;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_td_clip = false;
    config.use_amp = false;
    config.use_grad_clip = true;
    config.grad_clip_tau = 0.1f;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::zeros({2, 2})}};
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::tensor({2.0f, 2.0f});
    samples.n_steps = torch::full({2}, 2, torch::kInt64);
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::tensor({false, true});
    samples.window.lengths = torch::tensor({3, 1}, torch::kInt64);
    samples.window.max_lengths = torch::full({2}, 3, torch::kInt64);
    samples.window.returns = torch::tensor({3.0f, 5.0f});
    samples.window.next_obs = samples.obs;
    samples.window.terminals = samples.next_state.terminals;
    samples.window.truncated = torch::tensor({true, false});
    const auto result = learner.UpdateFromSamples(samples);
    CHECK(torch::equal(result->td_error, torch::tensor({-3.0f, -2.0f})));
    CHECK(*result->GetScalar("skip_td_abs_mean") == 3.25f);
    CHECK(*result->GetScalar("skip_loss") == 2.75f);
    // 別々にclipされるため、primaryとskipのいずれも閾値へ到達する。
    // 一括clipなら両方が閾値未満になり、この観測で検出できる。
    for (const auto& network : {model.GetOnlineNetwork(), model.GetSkipOnlineNetwork()}) {
        float squared_norm = 0;
        for (const auto& parameter : network->parameters()) {
            if (parameter.grad().defined()) squared_norm += parameter.grad().square().sum().item<float>();
        }
        CHECK(std::sqrt(squared_norm) == Catch::Approx(0.1f).margin(1e-5f));
    }
    // targetを使うActorの2 Networkは、hard/softとも同じ更新境界で揃う。
    model.UpdateTarget(1, 0.25f);
    CHECK(model.GetTargetNetwork()->named_parameters()["head.linear.bias"].item<float>() == Catch::Approx(hard_sync ? 4.0f : 3.0f));
    CHECK(model.GetSkipTargetNetwork()->named_parameters()["head.linear.bias"][0].item<float>() == Catch::Approx(hard_sync ? 0.0f : 0.25f));
    model.UpdateTarget(2, 0.25f);
    CHECK(model.GetTargetNetwork()->named_parameters()["head.linear.bias"].item<float>() == Catch::Approx(hard_sync ? 0.0f : 2.25f));
    CHECK(model.GetSkipTargetNetwork()->named_parameters()["head.linear.bias"][0].item<float>() == Catch::Approx(hard_sync ? 1.0f : 0.4375f));
}

TEST_CASE("Skip Munchausen targets match numeric returns for TD QR IQN and TBO", "[dqn][rfd0098][skip_numeric]")
{
    const auto mode = GENERATE(std::string("none"), std::string("qr"), std::string("iqn"));
    const auto bonus_mode = GENERATE(std::string("target"), std::string("online"), std::string("online_reuse"));
    const bool tbo = GENERATE(false, true);
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeIqnTracerEnvSpec();
    const auto network_config = mode == "iqn"
        ? anet::nn::NetworkConfig(MakeIqnTracerConfigData(), "DefaultDQNAgent.net") : MakeAgentForwardNetworkConfig();
    const anet::nn::WeightInitConfig init;
    std::shared_ptr<anet::nn::NetworkHeadFactory> head;
    if (mode == "none") head = std::make_shared<dqn::LinearHeadFactory>(2, init);
    else if (mode == "qr") head = std::make_shared<dqn::QuantileHeadFactory>(2, 4, init);
    else head = std::make_shared<dqn::IQNHeadFactory>(2, init);
    auto skip_network_config = network_config;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 3}, .network_config = skip_network_config,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(2, 3, anet::rl::dqn::SkipNetworkMode::ActionOut, mode, 4, init), .seed = 99};
    auto input_spec = env.state_spec.obs_spec;
    if (mode == "iqn") input_spec[anet::rl::dqn::kKey_Taus] = anet::TensorSpec{.shape = {64}, .dtype = torch::kFloat32};
    dqn::NetworkModel model({}, torch::kCPU, network_config, input_spec, 2, head, mode != "none", 98, &skip);
    const auto transform = [tbo](float value) { return tbo ? std::sqrt(value + 1.0f) - 1.0f + 0.01f * value : value; };
    {
        torch::NoGradGuard no_grad;
        for (const auto& [network, value] : std::vector<std::pair<std::shared_ptr<anet::nn::Network>, float>>{
            {model.GetOnlineNetwork(), 2}, {model.GetTargetNetwork(), 4}, {model.GetSkipOnlineNetwork(), 1}}) {
            for (const auto& parameter : network->named_parameters()) {
                parameter.value().zero_();
                if (parameter.key().starts_with("head.") && parameter.key().ends_with("bias")) parameter.value().fill_(transform(value));
            }
        }
    }
    auto config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = mode;
    config.num_quantiles = 4;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.learning_rate.value = 0;
    config.gamma.value = 0.5f;
    config.use_fused_optimizer = false;
    config.per.enabled = true;
    config.use_double_dqn = false;
    config.use_tbo = tbo;
    config.tbo_epsilon = 0.01f;
    config.use_td_clip = false;
    config.use_amp = false;
    config.munchausen.enabled = true;
    config.munchausen.log_policy_mode = bonus_mode;
    config.munchausen.alpha.value = 0.9f;
    config.munchausen.entropy_tau.value = 0.03f;
    config.munchausen.clip_value_min = -1;
    config.skip.priority_lambda = 0.4f;
    config.update_warmup_steps = 1000;
    dqn::ActionPolicyConfig policy_config;
    policy_config.quantile_mode = mode;
    const auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy_config);
    std::unique_ptr<dqn::Learner> learner;
    const rl::BatchEnvSpec batch_spec{.num_envs = 2, .num_threads = 1};
    if (mode == "none") learner = std::make_unique<dqn::TDLearner>(config, model, nullptr, batch_spec, env, torch::kCPU, 98, kTestAgentSeed, policy, dqn::LearnerForwardResources{});
    else if (mode == "qr") learner = std::make_unique<dqn::QRLearner>(config, model, nullptr, batch_spec, env, torch::kCPU, 98, kTestAgentSeed, policy, dqn::LearnerForwardResources{});
    else learner = std::make_unique<dqn::IQNLearner>(config, model, nullptr, batch_spec, env, torch::kCPU, 98, kTestAgentSeed, policy, dqn::LearnerForwardResources{});
    // PERの更新先は実在する世代のslotを使う。warmup中の公開Push経路で用意する。
    const auto flags = torch::zeros({2}, torch::kBool);
    for (int index = 0; index < 6; ++index) {
        const rl::BatchState state(anet::TensorDict{{kVectorKey, torch::zeros({2, 4})}}, flags, flags,
            torch::full({2}, index == 0, torch::kBool));
        const rl::BatchState next(anet::TensorDict{{kVectorKey, torch::zeros({2, 4})}}, flags, flags, flags);
        learner->UpdateFromBatch({.exp_step = static_cast<rl::step_t>(index * 2)}, rl::BatchExperience(state,
            std::make_shared<rl::BatchActionInfo>(torch::zeros({2}, torch::kLong)), torch::ones({2}), next));
    }
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::zeros({2, 4})}};
    samples.actions = torch::zeros({2}, torch::kLong);
    samples.target_returns = torch::full({2}, 2.0f);
    samples.n_steps = torch::full({2}, 2, torch::kLong);
    samples.is_weights = torch::tensor({0.25f, 1.0f});
    samples.replay_item_keys = torch::arange(2, torch::kLong) + 16;
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::tensor({false, true});
    samples.window.lengths = torch::tensor({3, 1}, torch::kLong);
    samples.window.max_lengths = torch::full({2}, 3, torch::kLong);
    samples.window.returns = torch::tensor({3.0f, 5.0f});
    samples.window.next_obs = samples.obs;
    samples.window.terminals = samples.next_state.terminals;
    samples.window.truncated = torch::tensor({true, false});
    const auto result = mode == "none" ? static_cast<dqn::TDLearner&>(*learner).UpdateFromSamples(samples)
        : mode == "qr" ? static_cast<dqn::QRLearner&>(*learner).UpdateFromSamples(samples)
        : static_cast<dqn::IQNLearner&>(*learner).UpdateFromSamples(samples);
    // 同じ2 actionのsoft value=4+tau*log2、先頭bonus=-alpha*tau*log2を一度だけ足す。
    const float entropy = 0.03f * std::log(2.0f);
    const float bonus = -0.9f * entropy;
    const float first = transform(3.0f + bonus + 0.125f * (4.0f + entropy));
    const float terminal = transform(5.0f + bonus);
    const float current = transform(1.0f);
    CHECK(*result->GetScalar("skip_td_abs_mean") == Catch::Approx((first + terminal) * 0.5f - current).margin(2e-4f));
    const auto expected_priority = torch::tensor({
        std::abs(transform(2.0f) - transform(2.0f + bonus + 0.25f * (4.0f + entropy))) + 0.4f * (first - current),
        std::abs(transform(2.0f) - transform(2.0f + bonus)) + 0.4f * (terminal - current)});
    CHECK(torch::allclose(result->per_priorities, expected_priority + config.per.eps, 1e-4, 2e-4));
    if (mode == "none") {
        const auto huber = [](float error) { return error < 1 ? 0.5f * error * error : error - 0.5f; };
        CHECK(*result->GetScalar("skip_loss") == Catch::Approx((0.25f * huber(first - current) + huber(terminal - current)) * 0.5f).margin(2e-4f));
    }
}


// ======================================================
// チェックポイント
// ======================================================

TEST_CASE("Primary checkpoint group mismatch reports saved and expected counts when enabling skip", "[dqn][rfd0098][serialize][rfd0098-review-checkpoint]")
{
    anet::test::RegisterStandardNetworkModules();
    const bool saved_noisy = GENERATE(false, true);
    const auto env = MakeLearnerEnvSpec();
    const anet::nn::WeightInitConfig init;
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, anet::rl::dqn::SkipNetworkMode::ActionOut, "none", 1, init), .seed = 99};
    const auto make_model = [&](bool noisy, bool enabled) {
        anet::ConfigData projection;
        projection.Set("noisy.enabled", noisy);
        return std::make_unique<dqn::NetworkModel>(dqn::NetworkModelConfig{}, torch::kCPU,
            MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
            std::make_shared<dqn::LinearHeadFactory>(1, init, projection), false, 98, enabled ? &skip : nullptr);
    };
    auto source = make_model(saved_noisy, false);
    auto destination = make_model(!saved_noisy, true);
    auto config = WithDefaultLearnerForwardConfig();
    config.enabled = false;
    config.use_fused_optimizer = false;
    TestLearner first(config, *source, {.num_envs = 1, .num_threads = 1}, env, {});
    TestLearner second(config, *destination, {.num_envs = 1, .num_threads = 1}, env, {});
    first.SetupAdamW();
    second.SetupAdamW();
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(stream);
    first.Save(output);
    stream.seekg(0);
    anet::InputArchive input(stream);
    // architectureが異なるcheckpointを受け入れず、optimizer境界で両方の数を示す。
    CHECK_THROWS_WITH(second.LoadCheckpoint(input, false),
        Catch::Matchers::ContainsSubstring("checkpoint_groups=" + std::to_string(saved_noisy ? 2 : 1))
        && Catch::Matchers::ContainsSubstring("expected_primary_groups=" + std::to_string(saved_noisy ? 1 : 2)));
}

TEST_CASE("RFD0061 captures fixed checkpoint inference", "[.][rfd0061-inference]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    torch::NoGradGuard no_grad;
    wxString manifest_name;
    REQUIRE(wxGetEnv("ANET_RFD0061_INFERENCE", &manifest_name));
    std::ifstream manifest_file(std::filesystem::path(manifest_name.ToStdWstring()));
    REQUIRE(manifest_file.good());
    const auto manifest = anet::json::parse(manifest_file);
    for (const auto& item : manifest) {
        INFO(item.at("id"));
        const auto root = std::filesystem::path(item.at("run").get<std::string>());
        const auto output = std::filesystem::path(item.at("output").get<std::string>());
        REQUIRE_FALSE(std::filesystem::exists(output));
        std::filesystem::create_directories(output);
        std::ifstream config_file(root / "json/config_data.json");
        std::ifstream spec_file(root / "json/env-env_spec.json");
        REQUIRE(config_file.good());
        REQUIRE(spec_file.good());
        auto config_json = anet::json::parse(config_file).at("data");
        if (item.contains("config_capture")) {
            std::ifstream capture(item.at("config_capture").get<std::string>());
            REQUIRE(capture.good());
            config_json = anet::json::parse(capture).at("values");
        }
        const auto spec_json = anet::json::parse(spec_file).at("data");
        anet::ConfigData config;
        for (const auto& [key, value] : config_json.items()) config.Set(key, value.get<std::string>());
        // 学習資源の容量だけを抑え、保存済みnetworkと決定的な方策で同じ入力を測る。
        const auto checkpoint = item.value("checkpoint", (root / "agent_close.anet").generic_string());
        const bool create_checkpoint = item.value("create_checkpoint", false);
        config.Set("DefaultDQNAgent.auto_load_file", create_checkpoint ? std::string() : checkpoint);
        config.Set("DefaultDQNAgent.learner.enabled", false);
        config.Set("DefaultDQNAgent.learner.replay_capacity", 32);
        config.Set("DefaultDQNAgent.learner.replay_batch_size", 2);
        config.Set("DefaultDQNAgent.learner.use_rb_prefetch", false);
        for (const auto key : {"eval", "eval_target"}) {
            const auto prefix = std::string("DefaultDQNAgent.actor.[") + key + "]";
            config.Set(prefix + ".policy.policy_type", "Greedy");
            config.Set(prefix + ".policy.tau_rule.sample_mode", "fixed");
            config.Set(prefix + ".policy.full_distribution_query.enabled", false);
        }
        rl::EnvSpec env_spec;
        env_spec.action_spec.is_discrete = true;
        env_spec.action_spec.value_labels = spec_json.at("action_spec").at("value_labels").get<std::vector<std::string>>();
        anet::TensorDict observations;
        for (const auto& [key, value] : spec_json.at("state_spec").at("obs_spec").items()) {
            anet::TensorSpec spec;
            spec.type = value.at("type") == "Grid" ? anet::SpaceType::Grid : anet::SpaceType::Vector;
            spec.shape = value.at("shape").get<std::vector<int64_t>>();
            spec.num_classes = value.at("num_classes").get<int64_t>();
            const auto dtype = value.at("dtype").get<std::string>();
            REQUIRE((dtype == "Float" || dtype == "Byte" || dtype == "Char" || dtype == "Long"));
            spec.dtype = dtype == "Byte" ? torch::kUInt8 : dtype == "Char" ? torch::kInt8
                : dtype == "Long" ? torch::kInt64 : torch::kFloat32;
            env_spec.state_spec.obs_spec[key] = spec;
            auto shape = spec.shape;
            shape.insert(shape.begin(), 2);
            auto tensor = torch::zeros(shape, torch::TensorOptions().dtype(spec.dtype));
            observations.Set(key, tensor);
            torch::save(tensor, (output / ("obs-" + key + ".pt")).string());
        }
        dqn::DefaultDQNAgentFactory factory;
        const rl::BatchEnvSpec batch_spec{ 2, 1 };
        // 保存Tensorのdeviceを維持する既存Load契約に合わせてCUDA上で比較する。
        auto agent = factory.CreateAgent(env_spec, batch_spec, torch::kCUDA, WithDefaultForwardConfig(config), nullptr, 123);
        if (create_checkpoint) {
            REQUIRE_FALSE(std::filesystem::exists(checkpoint));
            std::ofstream checkpoint_file(checkpoint, std::ios::binary);
            REQUIRE(checkpoint_file.good());
            anet::OutputArchive archive(checkpoint_file);
            agent->Save(archive);
        }
        const auto flags = torch::zeros({2}, torch::TensorOptions().dtype(torch::kBool));
        const rl::BatchState state(observations, flags, flags, flags);
        for (const auto& [key, name] : std::map<std::string, std::string>{{"eval_target", "target"}, {"eval", "online"}}) {
            const auto actor = agent->CreateActor(rl::ActorRequest{.batch_env_spec = batch_spec, .env_spec = env_spec, .device = torch::Device(torch::kCUDA), .seed = 123, .actor_key = key});
            const auto result = std::dynamic_pointer_cast<dqn::DQNActionInfo>(actor->MakeAction(rl::StepCounts{}, state));
            REQUIRE(result != nullptr);
            torch::save(result->GetAction(), (output / (std::string(name) + "-action.pt")).string());
            torch::save(result->GetAuxData().at("q_values"), (output / (std::string(name) + "-q.pt")).string());
            if (item.contains("baseline")) {
                const auto baseline = std::filesystem::path(item.at("baseline").get<std::string>());
                torch::Tensor expected_action, expected_q;
                torch::load(expected_action, (baseline / (std::string(name) + "-action.pt")).string());
                torch::load(expected_q, (baseline / (std::string(name) + "-q.pt")).string());
                CHECK(torch::equal(result->GetAction(), expected_action));
                CHECK(torch::allclose(result->GetAuxData().at("q_values"), expected_q, 1e-6, 1e-6));
            }
        }
    }
}


// ======================================================
// Head の選択と価値分解
// ======================================================

TEST_CASE("DefaultDQN selects six Head shapes and three Learner kinds", "[rfd0128][dqn][head]")
{
    ScopedNoopMetricsLogger metrics_logger;
    const std::string mode = GENERATE("none", "qr", "iqn");
    const bool dueling = GENERATE(false, true);
    auto data = mode == "iqn" ? MakeIqnTracerConfigData() : anet::ConfigData{};
    if (mode != "iqn") {
        data.Set("DefaultDQNAgent.net.block.[Flatten].type", kFixtureFlatten);
        data.Set("DefaultDQNAgent.net.branch.[main].bind", kVectorKey);
        data.Set("DefaultDQNAgent.net.branch.[main].structure", kFixtureFlatten);
        data.Set("DefaultDQNAgent.net.body.output.[features]", "main");
    }
    data.Set("DefaultDQNAgent.quantile_mode", mode);
    data.Set("DefaultDQNAgent.head.use_dueling", dueling);
    data.Set("DefaultDQNAgent.learner.replay_capacity", 16);
    data.Set("DefaultDQNAgent.learner.replay_batch_size", 2);

    anet::test::LogCaptureGuard logs;
    dqn::DefaultDQNAgentFactory factory;
    const auto agent = factory.CreateAgent(MakeIqnTracerEnvSpec(), rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1},
        torch::kCPU, WithDefaultForwardConfig(data), nullptr, 128);
    REQUIRE(agent != nullptr);
    const auto forward = agent->GetTensorDictFunction(mode == "none" ? kPolicyForwardKey : kPolicyForwardDistributionKey);
    REQUIRE(forward.has_value());
    anet::TensorDict input{{kVectorKey, torch::ones({2, 4})}};
    if (mode == "iqn") input.Set(anet::rl::dqn::kKey_Taus, torch::full({2, 3}, 0.5f));
    const auto output = (*forward)(input);
    const auto values = output.At(mode == "none" ? kQValueKey : kQDistributionKey);
    CHECK(values.size(0) == 2);
    CHECK(values.size(1) == 2);
    if (mode != "none") CHECK(values.size(2) == (mode == "iqn" ? 3 : 51));
    logs.Flush();
    const std::string head = mode == "none" ? (dueling ? "Dueling" : "Plain Linear")
        : mode == "qr" ? (dueling ? "Quantile Dueling" : "Quantile Plain")
        : (dueling ? "IQN Dueling" : "IQN Plain");
    const std::string learner = mode == "none" ? "TDLearner" : mode == "qr" ? "QRLearner" : "IQNLearner";
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message, {"Network Head:", head}));
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message, {"Initialized", learner}));
}

TEST_CASE("QR selected crossing depth aggregates BF16 quantiles in float32", "[dqn][qr][action_policy][metrics][bf16]")
{
    const auto q_quantiles = torch::tensor({ { { 0.0f, 2.0f, 1.0f, 4.0f, 2.0f } } })
        .to(torch::kBFloat16);
    const auto obs = anet::TensorDict{
        { "q", q_quantiles.mean(2) },
        { "q_dist", q_quantiles },
    };

    dqn::ActionPolicyConfig config;
    config.quantile_mode = "qr";
    dqn::EpsilonGreedyActionPolicy policy(config);
    const anet::nn::NetworkForwardCallInfo call_info_4({});
    auto action_info = policy.SelectAction(
        obs, /*greedy_only=*/true, dqn::DqnForwardExecutor{*MakeDefaultExecutor(MakePassthroughNetwork(1, 5))},
        std::make_shared<anet::RandomGenerator>(123), call_info_4, {});

    CHECK(*action_info->GetScalar("policy_selected_crossing_depth_p90_ratio")
        == Catch::Approx(0.5f));
}

TEST_CASE("Decomposed combination preserves tau pairs and exact zero beta values", "[rfd0121][dqn][combine]")
{
    const bool tbo = GENERATE(false, true);
    const float beta = GENERATE(0.0f, 0.3f);
    constexpr double epsilon = 0.01;
    const auto external = torch::tensor({{{0.1f, 0.5f, 1.0f}, {-0.25f, -1.5f, 2.0f}}});
    const auto internal = torch::tensor({{{-0.5f, 0.25f, 1.2f}, {0.2f, 1.0f, -0.8f}}});
    anet::TensorDict output{{kRfd0121ExtrinsicQDist, external}, {kRfd0121IntrinsicQDist, internal}};
    CHECK_FALSE(output.Contains(kRfd0121Q));
    CHECK_FALSE(output.Contains(kRfd0121QDist));
    dqn::DecomposedValueCombiner::Combine(output, beta, tbo, epsilon);
    if (beta == 0) CHECK(torch::equal(output.At(kRfd0121QDist), external));
    const auto h = [](double value) { return std::copysign(std::sqrt(std::abs(value) + 1) - 1, value) + epsilon * value; };
    const auto inverse = [](double value) {
        const double root = (std::sqrt(1 + 4 * epsilon * (std::abs(value) + 1 + epsilon)) - 1) / (2 * epsilon);
        return std::copysign(root * root - 1, value);
    };
    for (int action = 0; action < 2; ++action) {
        for (int tau = 0; tau < 3; ++tau) {
            const double ext = external[0][action][tau].item<float>(), intr = internal[0][action][tau].item<float>();
            const double expected = tbo ? h(inverse(ext) + beta * inverse(intr)) : ext + beta * intr;
            CHECK(output.At(kRfd0121QDist)[0][action][tau].item<float>() == Catch::Approx(expected).epsilon(1e-5).margin(1e-6));
        }
    }
    CHECK(torch::equal(output.At(kRfd0121Q), output.At(kRfd0121QDist).mean(2)));
}

TEST_CASE("Decomposed Heads validate shared and dedicated feature shapes", "[rfd0121][dqn][decomposed_head]")
{
    const auto mode = GENERATE(std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone), std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr), std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeIqn));
    const bool dueling = GENERATE(false, true);
    const bool dedicated = GENERATE(false, true);
    const bool iqn = mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeIqn;
    anet::TensorDict features;
    const auto external = torch::ones(iqn ? std::vector<int64_t>{2, 3, 4} : std::vector<int64_t>{2, 4});
    const auto internal = torch::ones(iqn ? std::vector<int64_t>{2, 3, 5} : std::vector<int64_t>{2, 5});
    features.Set(kRfd0121Features, external);
    features.Set(kRfd0121ValueFeature, external);
    features.Set(kRfd0121AdvFeature, external);
    features.Set(kRfd0121IntrinsicFeatures, internal);
    features.Set(kRfd0121IntrinsicValueFeature, internal);
    features.Set(kRfd0121IntrinsicAdvFeature, internal);
    anet::ConfigData projection;
    projection.Set("noisy.enabled", true);
    const anet::nn::WeightInitConfig init;
    dqn::DecomposedHeadFactory factory(
        dqn::DqnComponentAssembler::CreateHeadFactory(mode, dueling, 2, 3, init, {}),
        dqn::DqnComponentAssembler::CreateHeadFactory(mode, dueling, 2, 3, init, projection), dedicated, dueling,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    const auto forward = [&](const anet::TensorDict& input) {
        const auto head = factory.CreateHead(input);
        REQUIRE_FALSE(head->GetNoisyParameterEntries().empty());
        return head->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    };
    const auto output = forward(features);
    CHECK_FALSE(output.Contains(kRfd0121Q));
    CHECK_FALSE(output.Contains(kRfd0121QDist));
    CHECK(output.At(kRfd0121ExtrinsicQ).sizes() == torch::IntArrayRef({2, 2}));
    CHECK(output.At(kRfd0121IntrinsicQ).sizes() == torch::IntArrayRef({2, 2}));
    if (!dedicated) return;
    anet::TensorDict missing;
    for (const auto& [key, value] : features) if (!key.starts_with(kRfd0121IntrinsicPrefix)) missing.Set(key, value);
    CHECK_THROWS_WITH(forward(missing), Catch::Matchers::ContainsSubstring(
        std::string("net.body.output.[") + kRfd0121IntrinsicFeatures + "]"));
    if (!dueling) {
        anet::TensorDict missing_default;
        for (const auto& [key, value] : features) if (key != kRfd0121IntrinsicFeatures) missing_default.Set(key, value);
        CHECK_THROWS_WITH(forward(missing_default), Catch::Matchers::ContainsSubstring(
            std::string("net.body.output.[") + kRfd0121IntrinsicFeatures + "]"));
    }
    if (dueling) {
        for (const auto* missing_key : {kRfd0121IntrinsicValueFeature, kRfd0121IntrinsicAdvFeature}) {
            anet::TensorDict partial;
            for (const auto& [key, value] : features) if (key != missing_key) partial.Set(key, value);
            CHECK_THROWS_WITH(forward(partial), Catch::Matchers::ContainsSubstring(
                std::string("net.body.output.[") + missing_key + "]"));
        }
    }
    auto wrong_rank = features;
    const auto wrong = torch::ones(iqn ? std::vector<int64_t>{2, 5} : std::vector<int64_t>{2, 3, 5});
    for (const auto* key : {kRfd0121IntrinsicFeatures, kRfd0121IntrinsicValueFeature, kRfd0121IntrinsicAdvFeature}) wrong_rank.Set(key, wrong);
    CHECK_THROWS(forward(wrong_rank));
    if (iqn) {
        auto wrong_taus = features;
        for (const auto* key : {kRfd0121IntrinsicFeatures, kRfd0121IntrinsicValueFeature, kRfd0121IntrinsicAdvFeature})
            wrong_taus.Set(key, torch::ones({2, 4, 5}));
        CHECK_THROWS(forward(wrong_taus));
    }
}

TEST_CASE("Decomposed learners match component Bellman targets and losses", "[rfd0121][dqn][decomposed_numeric]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone), std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr), std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeIqn));
    const bool tbo = GENERATE(false, true);
    const auto munch = GENERATE(std::string(kRfd0121Off), std::string(kRfd0121TargetLogPolicyMode), std::string(kRfd0121OnlineLogPolicyMode), std::string(kRfd0121OnlineReuse));
    const bool separate = GENERATE(false, true);
    const bool continuing = GENERATE(false, true);
    const bool external_policy = GENERATE(false, true);
    const bool double_dqn = GENERATE(false, true);
    const float weight = GENERATE(0.2f, 0.5f, 1.0f);
    CAPTURE(mode, tbo, munch, separate, continuing, external_policy, double_dqn, weight);
    const auto env = MakeIqnTracerEnvSpec();
    auto specs = env.state_spec.obs_spec;
    anet::nn::NetworkConfig net;
    net.output_keys[kRfd0121Features] = kVectorKey;
    if (mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeIqn) {
        net = anet::nn::NetworkConfig(MakeIqnTracerConfigData(), "DefaultDQNAgent.net");
        specs[anet::rl::dqn::kKey_Taus] = {.shape = {4}, .dtype = torch::kFloat32};
    }
    const anet::nn::WeightInitConfig init;
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(
        dqn::DqnComponentAssembler::CreateHeadFactory(mode, false, 2, 3, init, {}),
        dqn::DqnComponentAssembler::CreateHeadFactory(mode, false, 2, 3, init, {}), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, net, specs, 2, head, mode != anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone, 121);
    const auto h = [tbo](double value) {
        return tbo ? std::copysign(std::sqrt(std::abs(value) + 1) - 1, value) + 0.01 * value : value;
    };
    // Headの重みを0にして各行動のbiasを既知の値に固定し、独立したdoubleの式で参照値を作る。
    const std::array<double, 2> online_external{1, 3}, online_internal{8, 1}, target_external{4, 6}, target_internal{1, 2};
    const auto set_values = [&](const std::shared_ptr<anet::nn::Network>& network,
        const auto& external, const auto& internal) {
        torch::NoGradGuard guard;
        for (auto& entry : network->named_parameters()) {
            entry.value().zero_();
            const bool ext = entry.key() == kRfd0121HeadExtrinsicLinearBias;
            const bool intr = entry.key() == kRfd0121HeadIntrinsicLinearBias;
            if (!ext && !intr) continue;
            const auto& values = ext ? external : internal;
            const int64_t width = entry.value().numel() / 2;
            for (int action = 0; action < 2; ++action) entry.value().narrow(0, action * width, width).fill_(h(values[action]));
        }
    };
    set_values(model.GetOnlineNetwork(), online_external, online_internal);
    set_values(model.GetTargetNetwork(), target_external, target_internal);
    auto config = WithDefaultLearnerForwardConfig();
    config.quantile_mode = mode;
    config.num_quantiles = 3;
    config.iqn.current_taus = {.sample_mode = kRfd0121FixedTauMode, .num_taus = 4};
    config.iqn.target_taus = {.sample_mode = kRfd0121FixedTauMode, .num_taus = 3};
    config.intrinsic.decomposed = true;
    config.intrinsic.loss_weight = weight;
    config.intrinsic.priority_lambda = 0.3f;
    config.intrinsic.discount_mode = separate ? anet::rl::dqn::LearnerConfig::kDiscountSeparate : anet::rl::dqn::LearnerConfig::kDiscountShared;
    config.intrinsic.gamma.value = 0.25f;
    config.intrinsic.terminal_mode = continuing ? anet::rl::dqn::LearnerConfig::kTerminalNonEpisodic : anet::rl::dqn::LearnerConfig::kTerminalEpisodic;
    config.intrinsic.extrinsic_bootstrap_mode = external_policy ? anet::rl::dqn::LearnerConfig::kBootstrapExtrinsic : anet::rl::dqn::LearnerConfig::kBootstrapCombined;
    config.gamma.value = 0.5f;
    config.use_tbo = tbo;
    config.tbo_epsilon = 0.01f;
    config.use_double_dqn = double_dqn;
    config.per.enabled = false;
    config.use_td_clip = false;
    config.use_amp = false;
    config.learning_rate.value = 0;
    config.replay_batch_size = 4;
    config.replay_capacity = 64;
    config.use_n_step = false;
    config.update_warmup_steps = 100000;
    config.munchausen.enabled = munch != kRfd0121Off;
    config.munchausen.log_policy_mode = munch == kRfd0121Off ? kRfd0121TargetLogPolicyMode : munch;
    config.munchausen.alpha.value = 0.9f;
    config.munchausen.entropy_tau.value = 0.7f;
    dqn::ActionPolicyConfig policy_config;
    policy_config.policy_type = anet::rl::dqn::kActionPolicyTypeStr_Greedy;
    policy_config.quantile_mode = mode;
    auto policy = dqn::DqnComponentAssembler::CreateActionPolicy(policy_config, mode, false, 4, torch::kCPU);
    std::shared_ptr<dqn::Learner> learner;
    const auto create = [&]<typename T>() {
        return std::make_shared<T>(config, model, nullptr, rl::BatchEnvSpec{4, 1}, env, torch::kCPU, 121, kTestAgentSeed, policy, dqn::LearnerForwardResources{});
    };
    if (mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone) learner = create.operator()<dqn::TDLearner>();
    else if (mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr) learner = create.operator()<dqn::QRLearner>();
    else learner = create.operator()<dqn::IQNLearner>();
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::ones({4, 4})}};
    samples.next_state.next_obs = samples.obs;
    samples.actions = torch::tensor({0, 1, 0, 1}, torch::kInt64);
    samples.target_returns = torch::tensor({{0.2f, 1.0f}, {0.4f, 2.0f}, {0.6f, 3.0f}, {0.8f, 4.0f}});
    samples.n_steps = torch::tensor({1, 2, 3, 4}, torch::kInt64);
    samples.next_state.terminals = torch::tensor({false, true, false, true});
    samples.next_state.truncated = torch::tensor({false, false, true, true});
    const auto flags = torch::zeros({4}, torch::kBool);
    learner->UpdateFromBatch({}, {rl::BatchState(samples.obs, flags, flags, ~flags),
        std::make_shared<rl::BatchActionInfo>(samples.actions), torch::zeros({4, 2}), rl::BatchState(samples.obs, flags, flags, flags)}, 0.5f);
    const auto result = learner->UpdateFromSamples(samples);
    // Headの表示用Qと区別し、割合はTBOを戻した報酬の単位で求める。
    constexpr char kIntrinsicQShareMetric[] = "intrinsic_q_share";
    const auto share = learner->GetScalar(kIntrinsicQShareMetric);
    REQUIRE(share);
    CHECK(*share == Catch::Approx(0.5 * (4.0 / 5.0 + 0.5 / 3.5)).epsilon(1e-5).margin(1e-6));
    const auto log_policy = [](const std::array<double, 2>& q) {
        const double maximum = std::max(q[0], q[1]);
        const double log_z = std::log(std::exp((q[0] - maximum) / 0.7) + std::exp((q[1] - maximum) / 0.7));
        return std::array<double, 2>{q[0] - maximum - 0.7 * log_z, q[1] - maximum - 0.7 * log_z};
    };
    const auto combine = [](const auto& ext, const auto& intr) { return std::array<double, 2>{ext[0] + 0.5 * intr[0], ext[1] + 0.5 * intr[1]}; };
    const auto combined_next_log = log_policy(combine(target_external, target_internal));
    const auto external_next_log = log_policy(external_policy ? target_external : combine(target_external, target_internal));
    const auto& current_ext = munch == kRfd0121TargetLogPolicyMode ? target_external : online_external;
    const auto& current_int = munch == kRfd0121TargetLogPolicyMode ? target_internal : online_internal;
    const auto current_log = log_policy(external_policy ? current_ext : combine(current_ext, current_int));
    const auto& selection_ext = double_dqn ? online_external : target_external;
    const auto& selection_int = double_dqn ? online_internal : target_internal;
    const auto combined_selection = combine(selection_ext, selection_int);
    const int combined_action = combined_selection[0] >= combined_selection[1] ? 0 : 1;
    double expected_external_loss = 0, expected_internal_loss = 0;
    const auto huber = [](double error) { const double value = std::abs(error); return value < 1 ? 0.5 * value * value : value - 0.5; };
    for (int lane = 0; lane < 4; ++lane) {
        const int action = lane % 2;
        double external_bootstrap = target_external[external_policy ? 1 : combined_action];
        double internal_bootstrap = target_internal[combined_action];
        double bonus = 0;
        if (munch != kRfd0121Off) {
            bonus = 0.9 * std::clamp(current_log[action], static_cast<double>(config.munchausen.clip_value_min), 0.0);
            external_bootstrap = internal_bootstrap = 0;
            for (int next_action = 0; next_action < 2; ++next_action) {
                external_bootstrap += std::exp(external_next_log[next_action] / 0.7) * (target_external[next_action] - external_next_log[next_action]);
                internal_bootstrap += std::exp(combined_next_log[next_action] / 0.7) * target_internal[next_action];
            }
        }
        const bool done = lane == 1 || lane == 3;
        const bool internal_done = done && (!continuing || lane == 3);
        const double external_target = 0.2 * (lane + 1) + bonus + (done ? 0 : std::pow(0.5, lane + 1) * external_bootstrap);
        const double internal_target = lane + 1 + (internal_done ? 0 : std::pow(separate ? 0.25 : 0.5, lane + 1) * internal_bootstrap);
        const double external_error = h(online_external[action]) - h(external_target);
        const double internal_error = h(online_internal[action]) - h(internal_target);
        CHECK(result->td_error[lane].item<float>() == Catch::Approx(std::abs(external_error) + 0.3 * std::abs(internal_error)).epsilon(1e-5).margin(1e-6));
        const double loss_factor = mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone ? 1 : mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr ? 1.5 : 2.0;
        expected_external_loss += loss_factor * huber(external_error) / 4;
        expected_internal_loss += loss_factor * huber(internal_error) / 4;
    }
    CHECK(*learner->GetScalar(kRfd0121ExtrinsicLoss) == Catch::Approx(expected_external_loss).epsilon(1e-5).margin(1e-6));
    CHECK(*learner->GetScalar(kRfd0121IntrinsicLoss) == Catch::Approx(expected_internal_loss).epsilon(1e-5).margin(1e-6));
    CHECK(result->loss.item<float>() == Catch::Approx(expected_external_loss + weight * expected_internal_loss).epsilon(1e-5).margin(1e-6));
}

TEST_CASE("Shared episodic component targets reproduce a combined learner target", "[rfd0121][dqn][combined_target_equivalence]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone), std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr), std::string(anet::rl::dqn::ActionPolicyConfig::kQuantileModeIqn));
    const bool tbo = GENERATE(false, true);
    const bool munchausen = GENERATE(false, true);
    const auto env = MakeIqnTracerEnvSpec();
    auto specs = env.state_spec.obs_spec;
    anet::nn::NetworkConfig net;
    net.output_keys[kRfd0121Features] = kVectorKey;
    if (mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeIqn) {
        net = anet::nn::NetworkConfig(MakeIqnTracerConfigData(), "DefaultDQNAgent.net");
        specs[anet::rl::dqn::kKey_Taus] = {.shape = {4}, .dtype = torch::kFloat32};
    }
    const auto h = [tbo](double value) { return tbo ? std::sqrt(value + 1) - 1 + 0.01 * value : value; };
    const auto real = [tbo](double value) {
        const double z = 2 * value / (std::sqrt(1.02 * 1.02 + 0.04 * value) + 1.02);
        return tbo ? z * (z + 2) : value;
    };
    const double loss_factor = mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone ? 1 : mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr ? 1.5 : 2;
    // 現在値0・正の定数分布なので、公開lossからHuberを逆に解いて目標値を観測できる。
    const auto target_from_loss = [&](float value) {
        const double loss = value / loss_factor;
        return real(loss >= 0.5 ? loss + 0.5 : std::sqrt(2 * loss));
    };
    double combined_target = 0, component_target = 0;
    for (const bool decomposed : {false, true}) {
        const anet::nn::WeightInitConfig init;
        const auto factory = [&] { return dqn::DqnComponentAssembler::CreateHeadFactory(mode, false, 2, 3, init, {}); };
        std::shared_ptr<anet::nn::NetworkHeadFactory> head = factory();
        if (decomposed) {
            head = std::make_shared<dqn::DecomposedHeadFactory>(factory(), factory(), false, false,
                anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
        }
        dqn::NetworkModel model({}, torch::kCPU, net, specs, 2, head, mode != anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone, 121);
        {
            torch::NoGradGuard guard;
            for (auto& parameter : model.GetOnlineNetwork()->parameters()) parameter.zero_();
            for (auto& parameter : model.GetTargetNetwork()->parameters()) parameter.zero_();
            for (auto& parameter : model.GetTargetNetwork()->named_parameters()) {
                if (parameter.key() == "head.linear.bias") parameter.value().fill_(h(5));
                if (parameter.key() == kRfd0121HeadExtrinsicLinearBias) parameter.value().fill_(h(4));
                if (parameter.key() == kRfd0121HeadIntrinsicLinearBias) parameter.value().fill_(h(2));
            }
        }
        auto config = WithDefaultLearnerForwardConfig();
        config.quantile_mode = mode;
        config.num_quantiles = 3;
        config.iqn.current_taus = {.sample_mode = kRfd0121FixedTauMode, .num_taus = 4};
        config.iqn.target_taus = {.sample_mode = kRfd0121FixedTauMode, .num_taus = 3};
        config.intrinsic.decomposed = decomposed;
        config.gamma.value = 0.5f;
        config.use_tbo = tbo;
        config.tbo_epsilon = 0.01f;
        config.use_double_dqn = false;
        config.per.enabled = false;
        config.use_td_clip = false;
        config.use_amp = false;
        config.learning_rate.value = 0;
        config.replay_batch_size = 2;
        config.replay_capacity = 16;
        config.use_n_step = false;
        config.update_warmup_steps = 100000;
        config.munchausen.enabled = munchausen;
        config.munchausen.entropy_tau.value = 0.7f;
        dqn::ActionPolicyConfig policy_config;
        policy_config.policy_type = anet::rl::dqn::kActionPolicyTypeStr_Greedy;
        policy_config.quantile_mode = mode;
        auto policy = dqn::DqnComponentAssembler::CreateActionPolicy(policy_config, mode, false, 2, torch::kCPU);
        const auto create = [&]<typename T>() { return std::make_shared<T>(config, model, nullptr,
            rl::BatchEnvSpec{2, 1}, env, torch::kCPU, 121, kTestAgentSeed, policy, dqn::LearnerForwardResources{}); };
        std::shared_ptr<dqn::Learner> learner;
        if (mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone) learner = create.operator()<dqn::TDLearner>();
        else if (mode == anet::rl::dqn::ActionPolicyConfig::kQuantileModeQr) learner = create.operator()<dqn::QRLearner>();
        else learner = create.operator()<dqn::IQNLearner>();
        rl::ExperienceSamples samples;
        samples.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 4})}};
        samples.next_state.next_obs = samples.obs;
        samples.actions = torch::zeros({2}, torch::kInt64);
        samples.target_returns = decomposed ? torch::tensor({{1.0f, 2.0f}, {1.0f, 2.0f}}) : torch::full({2}, 2.0f);
        samples.n_steps = torch::ones({2}, torch::kInt64);
        const auto flags = torch::zeros({2}, torch::kBool);
        samples.next_state.terminals = flags;
        samples.next_state.truncated = flags;
        learner->UpdateFromBatch({}, {rl::BatchState(samples.obs, flags, flags, ~flags),
            std::make_shared<rl::BatchActionInfo>(samples.actions), torch::zeros_like(samples.target_returns),
            rl::BatchState(samples.obs, flags, flags, flags)}, 0.5f);
        const auto result = learner->UpdateFromSamples(samples);
        if (decomposed) component_target = target_from_loss(*learner->GetScalar(kRfd0121ExtrinsicLoss))
            + 0.5 * target_from_loss(*learner->GetScalar(kRfd0121IntrinsicLoss));
        else combined_target = target_from_loss(result->loss.item<float>());
    }
    CAPTURE(mode, tbo, munchausen);
    CHECK(component_target == Catch::Approx(combined_target).epsilon(1e-5).margin(1e-6));
    CHECK(component_target == Catch::Approx(4.5 + (munchausen ? -0.4 * 0.7 * std::log(2.0) : 0)).epsilon(1e-5).margin(1e-6));
}

TEST_CASE("Decomposed updates reject nonfinite gradients before both optimizer steps", "[rfd0121][dqn][rfd0121-review-nan]")
{
#if ANET_ENABLE_TENSOR_NAN_CHECK
    anet::test::RegisterStandardNetworkModules();
    const bool split = GENERATE(false, true);
    const bool poison_intrinsic = GENERATE(false, true);
    const float poison = GENERATE(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity());
    const auto env = MakeLearnerEnvSpec();
    const anet::nn::WeightInitConfig init;
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(1, init),
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1, head, false, 121);
    auto config = WithDefaultLearnerForwardConfig();
    config.intrinsic.decomposed = true;
    config.intrinsic.feature_gradient = split ? dqn::LearnerConfig::kFeatureGradientSplit : dqn::LearnerConfig::kFeatureGradientMerge;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_td_clip = false;
    config.use_amp = false;
    config.use_fused_optimizer = false;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 121, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    const auto parameters = model.GetOnlineParameters();
    std::vector<torch::Tensor> before;
    for (const auto& parameter : parameters) before.push_back(parameter.detach().clone());
    bool hooked = false;
    for (const auto& entry : model.GetOnlineNetwork()->named_parameters()) {
        if (entry.key().find(poison_intrinsic ? kRfd0121Intrinsic : kRfd0121ExtrinsicHead) == std::string::npos) continue;
        // forwardとlossは有限のまま、選んだHeadのbackwardだけを壊す。
        entry.value().register_hook([poison](torch::Tensor grad) { return torch::full_like(grad, poison); });
        hooked = true;
        break;
    }
    REQUIRE(hooked);
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 2})}};
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::ones({2, 2});
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::ones({2}, torch::kBool);
    samples.next_state.truncated = torch::zeros({2}, torch::kBool);
    CHECK_THROWS_WITH(learner.UpdateFromSamples(samples), Catch::Matchers::ContainsSubstring("Nonfinite gradient norms"));
    for (size_t i = 0; i < parameters.size(); ++i) CHECK(torch::equal(parameters[i], before[i]));
#else
    SUCCEED("Gradient NaN checks are disabled in this build");
#endif
}

constexpr auto kFinishedDuelingValue = dqn::HeadFactoryBase::kDuelingValueKey;
constexpr auto kFinishedDuelingAdvantage = dqn::HeadFactoryBase::kDuelingAdvantageKey;
constexpr auto kFinishedIntrinsicDuelingValue = "intrinsic_dueling_value";
constexpr auto kFinishedIntrinsicDuelingAdvantage = "intrinsic_dueling_advantage";
constexpr auto kFinishedValue = "value";
constexpr auto kFinishedInputMode = "input_mode";

TEST_CASE("Split updates dedicated Body outputs with zero Head gradient norms", "[dqn][rfd0234]")
{
    anet::test::RegisterStandardNetworkModules();
    auto env = MakeLearnerEnvSpec();
    env.action_spec.value_labels = {"a0", "a1"};
    anet::ConfigData data;
    for (const std::string key : {kFinishedDuelingValue, kFinishedDuelingAdvantage, kFinishedIntrinsicDuelingValue, kFinishedIntrinsicDuelingAdvantage}) {
        data.Set("net.block.[" + key + "].type", "Linear");
        data.Set("net.block.[" + key + "].linear.out_features", key.ends_with(kFinishedValue) ? 1 : 2);
        data.Set("net.branch.[" + key + "].bind", kVectorKey);
        data.Set("net.branch.[" + key + "].structure", key);
        data.Set("net.body.output.[" + key + "]", key);
    }
    const auto single = std::make_shared<dqn::DuelingHeadFactory>(2, anet::nn::WeightInitConfig{});
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(single, single, true, true, kFinishedInputMode);
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data, "net"), env.state_spec.obs_spec, 2, head, false, 98);
    auto config = WithDefaultLearnerForwardConfig();
    config.intrinsic.decomposed = true;
    config.intrinsic.feature_gradient = "split";
    config.intrinsic.loss_weight = 0.2f;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.learning_rate.value = 0.01f;
    config.weight_decay.value = 0;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_amp = false;
    config.use_fused_optimizer = false;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    constexpr auto external_norm = "extrinsic_head_grad_norm";
    constexpr auto internal_norm = "intrinsic_head_grad_norm";
    learner.ConfigureScalarMetricSubscriptions({MakeUpdateSubscription(external_norm),
        MakeUpdateSubscription(internal_norm)});
    auto params = model.GetOnlineParameters();
    REQUIRE(params.size() == 8);
    {
        torch::NoGradGuard guard;
        for (auto& parameter : params) parameter.fill_(0.1f);
    }
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 2})}};
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::tensor({{3.0f, -2.0f}, {3.0f, -2.0f}});
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::ones({2}, torch::kBool);
    samples.next_state.truncated = torch::zeros({2}, torch::kBool);
    std::map<std::string, torch::Tensor> gradients;
    const auto named = model.GetOnlineNetwork()->named_parameters();
    for (const auto& entry : named) {
        entry.value().register_hook([&, key = entry.key()](torch::Tensor grad) { gradients[key] = grad.detach().clone(); });
    }
    learner.UpdateFromSamples(samples);
    for (const auto& entry : named) {
        CAPTURE(entry.key());
        REQUIRE(gradients.contains(entry.key()));
        CHECK(gradients.at(entry.key()).abs().sum().item<float>() > 0);
        CHECK_FALSE(torch::equal(entry.value(), torch::full_like(entry.value(), 0.1f)));
    }
    CHECK(learner.GetScalar(external_norm).value() == 0);
    CHECK(learner.GetScalar(internal_norm).value() == 0);
}

TEST_CASE("Decomposed split adds independently clipped Adam updates", "[rfd0121][dqn][split_numeric]")
{
    const bool fused = GENERATE(false, true);
    const bool clipped = GENERATE(false, true);
    const float decay = GENERATE(0.0f, 0.1f);
    const bool scheduled = GENERATE(false, true);
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeLearnerEnvSpec();
    anet::ConfigData data;
    data.Set("net.block.[SharedLinear].type", "Linear");
    data.Set("net.block.[SharedLinear].linear.out_features", 2);
    data.Set("net.branch.[shared].bind", kVectorKey);
    data.Set("net.branch.[shared].structure", "SharedLinear");
    data.Set("net.body.output.[features]", kRfd0121SharedBranchKey);
    const anet::nn::WeightInitConfig init;
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(std::make_shared<dqn::LinearHeadFactory>(1, init),
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data, "net"), env.state_spec.obs_spec, 1, head, false, 98);
    auto config = WithDefaultLearnerForwardConfig();
    config.intrinsic.decomposed = true;
    config.intrinsic.feature_gradient = "split";
    config.intrinsic.loss_weight = 0.2f;
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.learning_rate.value = 0.01f;
    config.weight_decay.value = decay;
    config.update_warmup_steps = 100000;
    if (scheduled) {
        config.learning_rate.type = kRfd0121Linear;
        config.learning_rate.start = 0.01f;
        config.learning_rate.end = 0.02f;
        config.learning_rate.steps = 4;
        config.weight_decay.type = kRfd0121Linear;
        config.weight_decay.start = decay;
        config.weight_decay.end = decay + 0.1f;
        config.weight_decay.steps = 4;
    }
    const float effective_lr = scheduled ? 0.02f : 0.01f;
    const float effective_decay = scheduled ? decay + 0.1f : decay;
    config.per.enabled = false;
    config.use_tbo = false;
    config.use_td_clip = false;
    config.use_amp = false;
    config.use_grad_clip = clipped;
    config.grad_clip_tau = 0.5f;
    config.use_fused_optimizer = fused;
    dqn::TDLearner learner(config, model, nullptr, {.num_envs = 2, .num_threads = 1}, env, torch::kCPU, 98, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), {});
    const auto advance_schedule = [&](bool first) {
        const auto flags = torch::zeros({2}, torch::kBool);
        const anet::TensorDict obs{{kVectorKey, torch::ones({2, 2})}};
        learner.UpdateFromBatch({.exp_step = 4}, {rl::BatchState(obs, flags, flags, torch::full({2}, first, torch::kBool)),
            std::make_shared<rl::BatchActionInfo>(torch::zeros({2}, torch::kInt64)),
            torch::zeros({2, 2}), rl::BatchState(obs, flags, flags, flags)}, 0.1f);
    };
    if (scheduled) advance_schedule(true);
    auto parameters = model.GetOnlineParameters();
    {
        torch::NoGradGuard guard;
        for (auto& parameter : parameters) parameter.fill_(0.1f);
    }
    rl::ExperienceSamples samples;
    samples.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 2})}};
    samples.actions = torch::zeros({2}, torch::kInt64);
    samples.target_returns = torch::tensor({{3.0f, -4.0f}, {3.0f, -4.0f}});
    samples.n_steps = torch::ones({2}, torch::kInt64);
    samples.next_state.next_obs = samples.obs;
    samples.next_state.terminals = torch::ones({2}, torch::kBool);
    samples.next_state.truncated = torch::zeros({2}, torch::kBool);
    const auto output = model.GetOnlineNetwork()->Forward(samples.obs);
    const auto external_loss = torch::nn::functional::smooth_l1_loss(output.At(kRfd0121ExtrinsicQ).squeeze(1), samples.target_returns.select(1, 0));
    const auto internal_loss = config.intrinsic.loss_weight * torch::nn::functional::smooth_l1_loss(output.At(kRfd0121IntrinsicQ).squeeze(1), samples.target_returns.select(1, 1));
    const auto norm = [&] {
        float squared = 0;
        for (const auto& parameter : parameters) if (parameter.grad().defined()) squared += parameter.grad().square().sum().item<float>();
        return std::sqrt(squared);
    };
    const auto delta = [&](const torch::Tensor& gradient, float total) {
        const auto grad = gradient * (clipped ? std::min(1.0f, config.grad_clip_tau / (total + 1e-6f)) : 1.0f);
        return effective_lr * grad / (grad.abs() + config.adam_eps);
    };
    std::vector<torch::Tensor> expected;
    std::vector<bool> external_used;
    external_loss.backward({}, true);
    const auto external_norm = norm();
    for (auto& parameter : parameters) {
        auto value = parameter.detach().clone();
        external_used.push_back(parameter.grad().defined());
        if (parameter.grad().defined()) value = value * (1 - effective_lr * effective_decay) - delta(parameter.grad(), external_norm);
        expected.push_back(value);
        parameter.mutable_grad() = torch::Tensor();
    }
    internal_loss.backward();
    const auto internal_norm = norm();
    if (clipped) {
        CHECK(external_norm > config.grad_clip_tau);
        CHECK(internal_norm < config.grad_clip_tau);
    }
    for (size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].grad().defined()) {
            if (!external_used[i]) expected[i] *= 1 - effective_lr * effective_decay;
            expected[i] -= delta(parameters[i].grad(), internal_norm);
        }
        parameters[i].mutable_grad() = torch::Tensor();
    }
    learner.ConfigureScalarMetricSubscriptions({MakeUpdateSubscription(kUpdateNorm), MakeUpdateSubscription(kUpdateRatio)});
    const auto before_q = SnapshotOnlineQ(model);
    const auto result = learner.UpdateFromSamples(samples);
    CheckOnlineUpdate(*result, before_q, model);
    for (size_t i = 0; i < parameters.size(); ++i) {
        CAPTURE(i, fused, clipped);
        CHECK(torch::allclose(parameters[i], expected[i], 1e-5, 1e-6));
    }
    REQUIRE(learner.GetScalar(kRfd0121ExtrinsicGradNorm));
    REQUIRE(learner.GetScalar(kRfd0121IntrinsicGradNorm));
    CHECK(*learner.GetScalar(kRfd0121ExtrinsicGradNorm) == Catch::Approx(external_norm));
    CHECK(*learner.GetScalar(kRfd0121IntrinsicGradNorm) == Catch::Approx(internal_norm));
    std::stringstream checkpoint(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive archive(checkpoint);
    learner.Save(archive);
    std::vector<torch::Tensor> saved, continued;
    for (const auto& parameter : parameters) saved.push_back(parameter.detach().clone());
    learner.UpdateFromSamples(samples);
    for (const auto& parameter : parameters) continued.push_back(parameter.detach().clone());
    {
        torch::NoGradGuard guard;
        for (size_t i = 0; i < parameters.size(); ++i) parameters[i].copy_(saved[i]);
    }
    checkpoint.seekg(0);
    anet::InputArchive input(checkpoint);
    learner.Load(input);
    if (scheduled) advance_schedule(false);
    learner.UpdateFromSamples(samples);
    for (size_t i = 0; i < parameters.size(); ++i) CHECK(torch::equal(parameters[i], continued[i]));
}

TEST_CASE("DQN initial priorities sum independent head errors", "[rfd0121][dqn][per][actor_initial]")
{
    const float weight = GENERATE(1.0f, 0.2f, 0.0f);
    const bool tbo = GENERATE(false, true);
    dqn::LearnerConfig config;
    config.intrinsic.decomposed = true;
    config.intrinsic.priority_lambda = weight;
    config.use_tbo = tbo;
    config.per.eps = 0.01f;
    config.per.priority_clip.enabled = false;
    auto estimator = dqn::CreateInitialPriorityEstimator(config);
    const auto value = [&](float input) { return tbo ? dqn::TransformH(input, config.tbo_epsilon) : input; };
    const std::array<float, 5> start{value(5), 0, 0, value(2), 0};
    const std::array<float, 5> bootstrap{0, value(2), 0, 0, value(4)};
    const std::array<float, 1> returns{7};
    const std::array<float, 1> discounts{0.25f};
    const auto priority = estimator->Estimate({.start_hint = start, .bootstrap_hint = bootstrap,
        .target_return = 1, .discount = 0.5f, .extra_component_returns = returns, .extra_component_discounts = discounts});
    REQUIRE(priority);
    CHECK(*priority == Catch::Approx(std::abs(value(2) - value(5)) + weight * std::abs(value(8) - value(2)) + config.per.eps));
}


// ======================================================
// 空間パラメータと行動選択
// ======================================================

TEST_CASE("ActionPolicy spatial tensor generation handles supported scale types", "[dqn][action_policy][spatial]")
{
    auto device = torch::Device(torch::kCPU);

    auto linear = ActionPolicyAccess::BuildTensor(3, 1.0f, 0.0f, "linear", device);
    CHECK(ShapeOf(linear) == std::vector<int64_t>{ 3 });
    CHECK(torch::allclose(linear, torch::tensor({ 1.0f, 0.5f, 0.0f })));

    auto log = ActionPolicyAccess::BuildTensor(3, 1.0f, 0.01f, "log", device);
    CHECK(torch::allclose(log, torch::tensor({ 1.0f, 0.1f, 0.01f }), 1.0e-5, 1.0e-5));

    auto clamped = ActionPolicyAccess::BuildTensor(2, 0.0f, 0.0f, "log", device);
    CHECK(torch::allclose(clamped, torch::tensor({ 0.0f, 0.0f })));

    auto single = ActionPolicyAccess::BuildTensor(1, 0.25f, 0.75f, "linear", device);
    CHECK(ShapeOf(single) == std::vector<int64_t>{ 1 });
    CHECK(single[0].item<float>() == Catch::Approx(0.25f).margin(1.0e-6f));

    CHECK_THROWS(ActionPolicyAccess::BuildTensor(2, 1.0f, 0.0f, "invalid", device));
}

TEST_CASE("ActionPolicy reverses spatial parameter tuples for env lane assignment", "[dqn][action_policy][spatial]")
{
    auto device = torch::Device(torch::kCPU);

    // 補間結果を厳密に反転し、値の集合を変えずにend側をenv[0]へ割り当てる。
    auto linear = ActionPolicyAccess::BuildTensor(3, 1.0f, 0.0f, "linear", device);
    auto lane_linear = ActionPolicyAccess::BuildLaneTensor(3, 1.0f, 0.0f, "linear", device);
    CHECK(torch::equal(lane_linear, linear.flip({ 0 })));
    CHECK(torch::equal(lane_linear, torch::tensor({ 0.0f, 0.5f, 1.0f })));

    auto log = ActionPolicyAccess::BuildTensor(3, 1.0f, 0.01f, "log", device);
    auto lane_log = ActionPolicyAccess::BuildLaneTensor(3, 1.0f, 0.01f, "log", device);
    CHECK(torch::equal(lane_log, log.flip({ 0 })));

    // epsilonとtauを同じ向きで反転し、パラメータの組の集合を維持する。
    auto original_pairs = torch::stack({
        ActionPolicyAccess::BuildTensor(3, 0.6f, 0.0f, "log", device),
        ActionPolicyAccess::BuildTensor(3, 0.95f, 0.85f, "log", device),
    }, 1);
    auto lane_pairs = torch::stack({
        ActionPolicyAccess::BuildLaneTensor(3, 0.6f, 0.0f, "log", device),
        ActionPolicyAccess::BuildLaneTensor(3, 0.95f, 0.85f, "log", device),
    }, 1);
    CHECK(torch::equal(lane_pairs, original_pairs.flip({ 0 })));
    CHECK(lane_pairs[0][0].item<float>() == Catch::Approx(0.0f).margin(1.0e-7f));
    CHECK(lane_pairs[2][0].item<float>() == Catch::Approx(0.6f).margin(1.0e-6f));

    // laneが1つなら反転はno-opとなり、従来どおりstart値を使う。
    auto single = ActionPolicyAccess::BuildLaneTensor(1, 0.25f, 0.75f, "linear", device);
    CHECK(single[0].item<float>() == Catch::Approx(0.25f).margin(1.0e-6f));
}


// ======================================================
// Replay の先読み
// ======================================================

TEST_CASE("Learner allows sample prefetch on CPU device", "[dqn][prefetch]")
{
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.use_rb_prefetch = true;
    config.replay_batch_size = 1;

    TestNetworkModel model;
    auto env_spec = MakeLearnerEnvSpec();
    rl::BatchEnvSpec batch_env_spec{ 1, 1 };

    CHECK_NOTHROW(TestLearner(config, model, batch_env_spec, env_spec, dqn::LearnerForwardResources{}));
}

TEST_CASE("DQN learner prefetch path is deterministic under fixed jitter", "[dqn][prefetch][determinism]")
{
    constexpr int kTrialPairs = 48;
    constexpr int64_t kNumSteps = 256;
    constexpr int kMaxSleepUs = 300;
    constexpr size_t kSleepStride = 64;
    RequireLearnerDeterminismPairs(kTrialPairs, kNumSteps, kMaxSleepUs, kSleepStride);
}

TEST_CASE("PipelineTrainRunner prefetch path is deterministic under fixed jitter", "[dqn][prefetch][determinism][runner]")
{
    constexpr int kTrialPairs = 12;
    constexpr int64_t kNumSteps = 256;
    constexpr int kMaxSleepUs = 300;
    constexpr size_t kSleepStride = 64;

    for (int trial = 0; trial < kTrialPairs; ++trial) {
        const auto replay_seed = static_cast<anet::seed_t>(30000 + trial * 43);
        const auto jitter_seed = static_cast<uint64_t>(40000 + trial * 109);
        INFO("trial=" << trial << " replay_seed=" << replay_seed << " jitter_seed=" << jitter_seed);

        auto first = RunPipelineDeterminismTrial(replay_seed, jitter_seed, kNumSteps, kMaxSleepUs, kSleepStride);
        auto second = RunPipelineDeterminismTrial(replay_seed, jitter_seed, kNumSteps, kMaxSleepUs, kSleepStride);

        REQUIRE_FALSE(first.learner_trace.empty());
        REQUIRE(first.counts.train_step == second.counts.train_step);
        REQUIRE(first.counts.exp_step == second.counts.exp_step);
        REQUIRE(first.counts.learn_step == second.counts.learn_step);
        REQUIRE(first.learner_trace.size() == second.learner_trace.size());
        REQUIRE(DeterminismTracesEqual(first.learner_trace, second.learner_trace));
    }
}

TEST_CASE("DQN learner prefetch path is deterministic under extended jitter stress", "[.][dqn][prefetch][determinism][stress]")
{
    if (!CurrentCatchFilterMentionsStress()) {
        SUCCEED("Skipping extended stress unless [stress] is explicitly selected.");
        return;
    }

    constexpr int kTrialPairs = 200;
    constexpr int64_t kNumSteps = 512;
    constexpr int kMaxSleepUs = 1000;
    constexpr size_t kSleepStride = 64;
    RequireLearnerDeterminismPairs(kTrialPairs, kNumSteps, kMaxSleepUs, kSleepStride);
}


// ======================================================
// 学習結果と診断
// ======================================================

TEST_CASE("DQN update result exposes captured plasticity metrics lazily", "[dqn][plasticity]")
{
    dqn::BatchUpdateResult result;
    result.plasticity_features = torch::eye(2, torch::TensorOptions().dtype(torch::kFloat32));
    result.plasticity_request = anet::nn::PlasticityMetricRequest::All();
    result.plasticity_weight_norms = torch::tensor({ 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 0.0f, 0.0f });

    REQUIRE(result.GetScalar("plasticity_srank").has_value());
    CHECK(*result.GetScalar("plasticity_srank") == 2.0f);
    CHECK(*result.GetScalar("plasticity_srank_ratio") == Catch::Approx(1.0f));
    CHECK(*result.GetScalar("plasticity_srank_delta_005") == 2.0f);
    CHECK(*result.GetScalar("plasticity_srank_ratio_delta_020") == Catch::Approx(1.0f));
    CHECK(std::isnan(*result.GetScalar("plasticity_target_srank")));
    CHECK_FALSE(result.plasticity_weight_norms_cpu.defined());
    CHECK(*result.GetScalar("plasticity_weight_norm_feature") == Catch::Approx(3.0f));
    REQUIRE(result.plasticity_weight_norms_cpu.defined());
    const auto* cpu_data = result.plasticity_weight_norms_cpu.data_ptr<float>();
    CHECK(*result.GetScalar("plasticity_weight_norm_readout") == Catch::Approx(4.0f));
    CHECK(*result.GetScalar("plasticity_weight_norm_feature_effective") == Catch::Approx(5.0f));
    CHECK(*result.GetScalar("plasticity_weight_norm_readout_effective") == Catch::Approx(6.0f));
    CHECK(*result.GetScalar("plasticity_spectral_sigma_feature") == Catch::Approx(7.0f));
    CHECK(*result.GetScalar("plasticity_spectral_sigma_readout") == Catch::Approx(8.0f));
    CHECK(result.plasticity_weight_norms_cpu.data_ptr<float>() == cpu_data);
    CHECK_FALSE(result.GetScalar("plasticity_unknown").has_value());

    dqn::BatchUpdateResult partial_result;
    partial_result.plasticity_features = result.plasticity_features;
    partial_result.plasticity_request.Add(anet::nn::PlasticityMetric::FEATURE_NORM);
    CHECK(std::isfinite(*partial_result.GetScalar("plasticity_feature_norm")));
    CHECK(std::isnan(*partial_result.GetScalar("plasticity_srank")));
    CHECK(std::isnan(*partial_result.GetScalar("plasticity_srank_delta_005")));
}

TEST_CASE("DQN spectral normalization sentinel reports the invalid network and layer", "[dqn][spectral_norm][plasticity]")
{
    auto online = MakeSpectralLinearNetwork();
    auto target = online->Clone(torch::Device(torch::kCPU));
    {
        torch::NoGradGuard no_grad;
        online->GetSpectralNormEntries().front().u.fill_(
            std::numeric_limits<float>::quiet_NaN());
    }

    dqn::BatchUpdateResult result;
    result.plasticity_weight_norms = torch::tensor({
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f });
    result.plasticity_online_network = online;
    result.plasticity_target_network = target;

    CHECK_THROWS_WITH(
        result.GetScalar("plasticity_weight_norm_feature"),
        Catch::Matchers::ContainsSubstring("network=online")
            && Catch::Matchers::ContainsSubstring("feature.Linear_0.linear"));
}

TEST_CASE("DQN learner reports greedy action churn for one optimizer update", "[dqn][policy_churn][rfd0222]")
{
    // 1 update で action 0 から action 1 へ反転する合成 network と probe を準備する。
    const bool masked = GENERATE(false, true);
    const auto measure = [&](float other) {
        TestNetworkModel model(false, masked ? 3 : 2);
        {
            torch::NoGradGuard no_grad;
            auto weights = torch::zeros({masked ? 3 : 2, 2});
            weights[0][0] = 1.f;
            model.GetOnlineParameters().front().copy_(weights);
            model.GetOnlineNetwork()->CopyTo(*model.GetTargetNetwork());
        }
        dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.replay_batch_size = 1;
        config.update_warmup_steps = 0;
        config.update_interval = 1;
        config.replay_ratio = -1.0f;
        config.per.enabled = false;
        auto env_spec = MakeLearnerEnvSpec();
        env_spec.action_spec.value_labels = { "a0", "a1" };
        if (masked) {
            env_spec.action_spec.value_labels.push_back("a2");
            config.policy_churn.probe.batch_size = 2;
        }
        TestLearner learner(config, model, rl::BatchEnvSpec{.num_envs = 1, .num_threads = 1}, env_spec, dqn::LearnerForwardResources{});
        learner.UseSgd(1.0f);
        learner.EnablePolicyChurnOptimizerUpdate();
        auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
        replay_buffer->SetSizeValues({ 1 });
        replay_buffer->unique_sample_enabled = true;
        replay_buffer->vector_value = 1.0f;
        if (masked) {
            // 1 行目は固定、2 行目だけ行動が変わる。Q の変化は合法な 4 要素のうち 1 要素で +2。
            replay_buffer->probe_other = other;
            replay_buffer->probe_legal = torch::tensor({{true, false, false}, {true, true, true}});
        }
        learner.UseReplayBuffer(replay_buffer);
        std::vector<rl::ScalarMetricSubscription> subscriptions;
        for (const auto* key : std::span(dqn::kPolicyChurnMetricKeys).first(dqn::PolicyChurnMetric::TargetPolicyDisagreement)) {
            subscriptions.push_back(rl::ScalarMetricSubscription{
                .source_key = key,
                .event = rl::EventType::LEARN,
                .target = rl::EventField::UPDATE_RESULT,
                .interval = 1,
                .scope = rl::RunnerScope::TRAIN,
            });
        }
        learner.ConfigureScalarMetricSubscriptions(subscriptions);

        // public update result から、probe 1 件の greedy action が反転した割合を読む。
        const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
        REQUIRE(results.size() == 1);
        const auto churn = results.front()->GetScalar("policy_churn_action_ratio");
        REQUIRE(churn.has_value());
        CHECK(*churn == Catch::Approx(masked ? 0.5f : 1.0f));
        CHECK(*results.front()->GetScalar("policy_churn_q_delta_abs_mean") == Catch::Approx(masked ? 0.5f : 1.0f));
        CHECK(*results.front()->GetScalar("policy_churn_q_delta_signed_max") == Catch::Approx(2.0f));
        CHECK(*results.front()->GetScalar("policy_churn_q_delta_signed_min") == Catch::Approx(0.0f));
        return *churn;
    };
    const auto baseline = measure(1.f);
    // 1 行目の第 2 特徴だけ変える。合法な行動 0 は第 1 特徴しか参照しない。
    if (masked) CHECK(measure(-100.f) == baseline);
}

TEST_CASE("DQN replay fit evaluates the received PER batch before optimization", "[dqn][replay_fit][per_probe]")
{
    // sampleとnetworkを既存の公開境界で固定し、学習後ではなく更新直前の値を確認する。
    const auto probe = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe, torch::kCPU);
    {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model.GetOnlineParameters()) parameter.fill_(1.0f);
        model.GetOnlineNetwork()->CopyTo(*model.GetTargetNetwork());
    }
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;
    config.per.enabled = true;
    config.gamma.value = 0.5f;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
    const auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 2 });
    replay->vector_value = 1.0f;
    learner.UseReplayBuffer(replay);
    learner.UseSgd(1.0f);
    learner.EnablePolicyChurnOptimizerUpdate();
    learner.ConfigureScalarMetricSubscriptions({
        rl::ScalarMetricSubscription{ .source_key = "replay_fit_per_td_mean", .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT, .interval = 1, .scope = rl::RunnerScope::TRAIN },
    });
    const auto results = learner.UpdateFromBatch(rl::StepCounts{ .exp_step = 5 }, MakeDeterminismExperience(5, 1));
    REQUIRE(results.size() == 1);
    const auto value = results.front()->GetScalar("replay_fit_per_td_mean");
    REQUIRE(value.has_value());
    CHECK(*value == Catch::Approx(1.0f));
    CHECK(replay->history_probe_count == 0);
    CHECK(replay->sample_count == 1);
    CHECK(probe->forward_count == 4);
}

TEST_CASE("DQN replay fit populations reach the update result without another forward", "[dqn][replay_fit][tracer]")
{
    // 実ReplayBufferに未抽選遷移を用意し、通常Sample直後の二群を公開結果で観測する。
    const auto env_spec = MakeLearnerEnvSpec();
    rl::ReplayBufferConfig replay_config;
    replay_config.capacity = 32;
    const auto replay = rl::CreateReplayBuffer(replay_config, env_spec, 1, torch::kCPU, false, 73001);
    for (int64_t step = 0; step < 5; ++step) replay->Push(MakeDeterminismExperience(step, 1), std::array{0.99f});
    auto probe = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe, torch::kCPU);
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 1;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;
    config.per.enabled = false;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
    learner.UseReplayBuffer(replay);
    learner.UseSgd(0.01f);
    learner.EnablePolicyChurnOptimizerUpdate();
    learner.ConfigureScalarMetricSubscriptions({
        rl::ScalarMetricSubscription{ .source_key = "replay_fit_unsampled_count", .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT, .interval = 1, .scope = rl::RunnerScope::TRAIN },
        rl::ScalarMetricSubscription{ .source_key = "replay_fit_sampled_count", .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT, .interval = 1, .scope = rl::RunnerScope::TRAIN },
    });
    const auto before = probe->forward_count;
    const auto results = learner.UpdateFromBatch(rl::StepCounts{ .exp_step = 5 }, MakeDeterminismExperience(5, 1));
    REQUIRE(results.size() == 1);
    const auto unsampled = results.front()->GetScalar("replay_fit_unsampled_count");
    const auto sampled = results.front()->GetScalar("replay_fit_sampled_count");
    REQUIRE(unsampled.has_value());
    REQUIRE(sampled.has_value());
    CHECK(*sampled == 1.0f);
    CHECK(*unsampled == static_cast<float>(replay->Size() - 1));
    CHECK(probe->forward_count == before + 1);
}

namespace {
    // この評価で CPU の 1 次元 int64 を反復するのは行対応表だけ。評価単位で新規作成分を取り出す。
    struct MappingBuilds final : c10::DebugInfoBase {
        std::vector<int64_t> groups;
    };

    class MappingLearner final : public dqn::Learner {
    public:
        using dqn::Learner::Learner;
        using dqn::Learner::MakeLearningTargets;
        using dqn::Learner::MakeTargetEvaluation;
        using dqn::Learner::learning_rows_;
    public:
        void UseReplayBuffer(std::shared_ptr<rl::ReplayBuffer> replay) { replay_buffer_ = std::move(replay); }
    public:
        std::shared_ptr<dqn::BatchUpdateResult> UpdateFromSamples(const rl::ExperienceSamples& samples) override
        {
            MakeLearningTargets(samples, samples.obs, samples.next_state.next_obs,
                torch::zeros({samples.actions.size(0), 1}), MakeTargetEvaluation(false));
            return std::make_shared<dqn::BatchUpdateResult>();
        }
        dqn::LearningTargets MakeTarget(const rl::ExperienceSamples& samples, const anet::TensorDict& obs,
            const anet::TensorDict& next_obs, const torch::Tensor& current, const dqn::TargetEvaluation& evaluation) override
        {
            auto targets = Learner::MakeTarget(samples, obs, next_obs, current, evaluation);
            diagnostic.push_back(evaluation.diagnostic);
            rows.push_back(obs.Size(0));
            builds.push_back(std::exchange(counts->groups, {}));
            return targets;
        }
    public:
        std::shared_ptr<MappingBuilds> counts = std::make_shared<MappingBuilds>();
        std::vector<bool> diagnostic;
        std::vector<int64_t> rows;
        std::vector<std::vector<int64_t>> builds;
    };
}

TEST_CASE("Munchausen keeps the last mapping separately for learning and Replay fit", "[dqn][rfd0236][target_mapping]")
{
    const bool per = GENERATE(false, true);
    const bool tempo = GENERATE(false, true);
    CAPTURE(per, tempo);
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;
    config.per.enabled = per;
    config.munchausen.enabled = true;
    config.munchausen.log_policy_mode = dqn::MunchausenValues::kLogPolicyTarget;
    config.replay_fit.probe.batch_size = 3;
    anet::test::RegisterStandardNetworkModules();
    const auto env = MakeLearnerEnvSpec();
    const anet::nn::WeightInitConfig init;
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys[anet::nn::kKey_DefaultOutput] = anet::nn::kKey_DefaultOutput;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, dqn::SkipNetworkMode::ActionOut, kNoneMode, 1, init), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, MakeAgentForwardNetworkConfig(), env.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, init), false, 98, tempo ? &skip : nullptr);
    MappingLearner learner(config, model, kTopEpisodeSingleLane, env, torch::kCPU, 123, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), dqn::LearnerForwardResources{}, 456);
    const auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({6});
    rl::ExperienceSamples group;
    replay->Sample(group, 3, 0.0f, std::array{0.99f});
    replay->history_result = rl::SamplingHistoryProbeResult{
        .unsampled_count = 3, .sampled_count = 3, .unsampled = group, .sampled = group};
    learner.UseReplayBuffer(replay);
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (auto metric : {dqn::ReplayFitMetric::UnsampledTdMean, dqn::ReplayFitMetric::SampledTdMean, dqn::ReplayFitMetric::PerTdMean}) {
        if (!per && metric != dqn::ReplayFitMetric::UnsampledTdMean) continue;
        subscriptions.push_back({.source_key = dqn::kReplayFitMetricKeys[metric], .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT, .interval = 1, .scope = rl::RunnerScope::TRAIN});
    }
    learner.ConfigureScalarMetricSubscriptions(subscriptions);
    c10::DebugInfoGuard guard(c10::DebugInfoKind::TEST_INFO, learner.counts);
    const auto handle = at::addThreadLocalCallback(at::RecordFunctionCallback(
        [](const at::RecordFunction& fn) -> std::unique_ptr<at::ObserverContext> {
            if (std::string_view(fn.name()) != "aten::repeat") return nullptr;
            const auto args = fn.inputs();
            const auto& source = args[0].toTensor();
            if (source.dim() == 1 && source.is_cpu() && source.scalar_type() == torch::kInt64) {
                auto* counts = static_cast<MappingBuilds*>(c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::TEST_INFO));
                counts->groups.push_back(args[1].toIntVector().at(0));
            }
            return nullptr;
        }).needsInputs(true));
    const auto remove = c10::make_scope_exit([&] { at::removeCallback(handle); });
    if (tempo) {
        rl::ExperienceSamples batch;
        replay->Sample(batch, 2, 0.0f, std::array{0.99f});
        batch.window.lengths = batch.n_steps;
        batch.window.returns = batch.target_returns;
        batch.window.terminals = batch.next_state.terminals;
        batch.window.next_obs = batch.obs;
        for (int i = 0; i < 2; ++i) {
            learner.UpdateFromSamples(batch);
            learner.MakeTarget(batch, batch.obs, batch.next_state.next_obs, torch::zeros({2, 1}), learner.MakeTargetEvaluation(true));
        }
        CHECK(learner.builds == std::vector<std::vector<int64_t>>{{3}, {2}, {}, {}});
        // 合計は 4 行のままでも、次が 1 行、窓終端が 3 行なら元の遷移に対応しない。
        batch.next_state.next_obs = anet::TensorDict(kVectorKey, torch::ones({1, 2}));
        batch.window.next_obs = anet::TensorDict(kVectorKey, torch::ones({3, 2}));
        CHECK_THROWS(learner.UpdateFromSamples(batch));
        return;
    }
    for (rl::step_t step : {5, 6})
        REQUIRE(learner.UpdateFromBatch(rl::StepCounts{.exp_step = step}, MakeDeterminismExperience(step, 1)).size() == 1);
    if (per) {
        CHECK(learner.diagnostic == std::vector<bool>{true, true, true, false, true, true, true, false});
        CHECK(learner.rows == std::vector<int64_t>{3, 3, 2, 2, 3, 3, 2, 2});
        CHECK(learner.builds == std::vector<std::vector<int64_t>>{{2}, {}, {2}, {2}, {2}, {}, {2}, {}});
    } else {
        // 件数変更時は固定長の更新入口を通さず、学習用ターゲットだけを評価する。
        for (int rows : {1, 1, 2}) {
            rl::ExperienceSamples batch;
            replay->Sample(batch, rows, 0.0f, std::array{0.99f});
            learner.UpdateFromSamples(batch);
        }
        CHECK(learner.diagnostic == std::vector<bool>{true, false, true, false, false, false, false});
        CHECK(learner.rows == std::vector<int64_t>{3, 2, 3, 2, 1, 1, 2});
        CHECK(learner.builds == std::vector<std::vector<int64_t>>{{2}, {2}, {}, {}, {2}, {}, {2}});
    }
}

TEST_CASE("Munchausen reuses only matching groups and devices", "[dqn][rfd0236][target_mapping]")
{
    dqn::MunchausenRowMapping cache;
    const auto pair = cache.Get(2, false, torch::kCPU);
    CHECK(cache.Matches(2, 4, torch::kCPU));
    CHECK_FALSE(cache.Matches(2, 6, torch::kCPU));
    CHECK_FALSE(cache.Matches(2, 4, torch::Device(torch::kCUDA, 0)));
    const auto triple = cache.Get(2, true, torch::kCPU);
    CHECK_FALSE(cache.Matches(3, 6, torch::kCPU));
    CHECK(torch::equal(pair.GetIndices(), torch::tensor({0, 1, 0, 1}, torch::kInt64)));
    CHECK(torch::equal(triple.GetIndices(), torch::tensor({0, 1, 0, 1, 0, 1}, torch::kInt64)));
    for (bool window : {false, true}) {
        CHECK_THROWS(cache.Get(0, window, torch::kCPU));
        CHECK_THROWS(cache.Get(std::numeric_limits<int64_t>::max() / (window ? 3 : 2) + 1, window, torch::kCPU));
    }
    CHECK(cache.Matches(2, 6, torch::kCPU));
    if (torch::cuda::is_available()) {
        const torch::Device device(torch::kCUDA, 0);
        cache.Get(2, true, device);
        CHECK(cache.Matches(2, 6, device));
        CHECK_FALSE(cache.Matches(2, 6, torch::Device(torch::kCUDA, 1)));
        const at::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromPool(false, 0));
        const auto source = torch::arange(2, torch::TensorOptions().device(device));
        const auto selected = cache.Get(2, true, device).SelectRows(source);
        cache.Get(2, false, device);
        CHECK(torch::equal(selected.cpu(), triple.GetIndices()));
    }
}

TEST_CASE("Munchausen rejects malformed groups before a cached target forward", "[dqn][rfd0236][target_mapping]")
{
    auto config = WithDefaultLearnerForwardConfig();
    config.munchausen.enabled = true;
    config.per.enabled = false;
    TestNetworkModel model;
    MappingLearner learner(config, model, kTopEpisodeSingleLane, MakeLearnerEnvSpec(), torch::kCPU, 123, kTestAgentSeed,
        std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), dqn::LearnerForwardResources{}, 456);
    RecordingReplayBuffer replay;
    rl::ExperienceSamples batch;
    replay.Sample(batch, 2, 0.0f, std::array{0.99f});
    const auto current = torch::zeros({2, 1});
    const auto evaluate = [&](const anet::TensorDict& next, bool window) {
        auto evaluation = learner.MakeTargetEvaluation(false);
        evaluation.has_window = window;
        return learner.MakeTarget(batch, batch.obs, next, current, evaluation).primary;
    };
    const auto next = batch.next_state.next_obs;
    const auto expected = evaluate(next, false);
    CHECK_THROWS(evaluate(next, true));
    for (int rows : {0, 1, 3, 4, 6}) {
        CAPTURE(rows);
        const anet::TensorDict wrong(kVectorKey, torch::ones({rows, 2}));
        CHECK_THROWS(evaluate(wrong, false));
    }
    // 未使用のキーでも組内の行数の違いを見落とさない。
    auto invalid = next;
    constexpr char kExtraKey[] = "extra";
    invalid.Set(kExtraKey, torch::ones({1, 2}));
    CHECK_THROWS(evaluate(invalid, false));
    CHECK(torch::equal(evaluate(next, false), expected));
}

TEST_CASE("Noisy target groups match a fresh mapping on every evaluation", "[dqn][rfd0236][target_mapping][noisynet]")
{
    const bool tempo = GENERATE(false, true);
    const std::string mode = GENERATE(kRfd0121Off, dqn::MunchausenValues::kLogPolicyTarget,
        dqn::MunchausenValues::kLogPolicyOnline, dqn::MunchausenValues::kLogPolicyOnlineReuse);
    CAPTURE(tempo, mode);
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto data = MakeNoisyOptimizerTestData();
    constexpr char kSample[] = "sample";
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.share", kSample);
    data.Set("DefaultDQNAgent.learner.target.nn_forward_key", kSample);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.replay_batch_size = 2;
    config.gamma.value = 0.9f;
    config.use_double_dqn = false;
    config.munchausen.enabled = mode != kRfd0121Off;
    if (config.munchausen.enabled) config.munchausen.log_policy_mode = mode;
    const auto env = MakeLearnerEnvSpec();
    const auto records = std::make_shared<std::vector<ForwardContextRecord>>();
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys[anet::nn::kKey_DefaultOutput] = anet::nn::kKey_DefaultOutput;
    dqn::SkipNetworkDefinition skip{.config = {.enabled = true, .max_length = 1}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 1, dqn::SkipNetworkMode::ActionOut, kNoneMode,
            1, anet::nn::WeightInitConfig{}), .seed = 99};
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env.state_spec.obs_spec, 1,
        std::make_shared<ForwardContextRecordingHeadFactory>(records), false, 98, tempo ? &skip : nullptr);
    const auto make = [&] {
        return std::make_unique<MappingLearner>(config, model, kTopEpisodeSingleLane, env, torch::Device(torch::kCPU),
            123, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}),
            SelectLearnerForwardResources(data), 456);
    };
    const auto fresh = make();
    const auto reused = make();
    rl::ExperienceSamples batch;
    RecordingReplayBuffer replay;
    replay.Sample(batch, 2, 0.0f, std::array{0.99f});
    batch.window.lengths = batch.n_steps;
    batch.window.returns = batch.target_returns;
    batch.window.terminals = batch.next_state.terminals;
    batch.window.next_obs = batch.obs;
    const auto evaluate = [&](MappingLearner& learner, uint64_t clock) {
        records->clear();
        // 直接呼ぶターゲット評価でも、更新ごとに時計を進めて sample の再抽選を発生させる。
        const auto base = learner.MakeTargetEvaluation(false);
        const dqn::TargetEvaluation evaluation{
            .info = anet::nn::NetworkForwardCallInfo({.clock = clock}), .forwards = base.forwards,
            .target_capture = base.target_capture, .current_taus = base.current_taus, .target_taus = base.target_taus};
        return learner.MakeLearningTargets(batch, batch.obs, batch.next_state.next_obs,
            torch::zeros({2, 1}), evaluation);
    };
    const bool target = mode == dqn::MunchausenValues::kLogPolicyTarget;
    const int groups = 1 + int(tempo) + int(target);
    // 比較側は毎回 1 行用に入れ替え、2 行の評価では必ず新しい表を作る。
    torch::Tensor previous;
    for (uint64_t round = 0; round < 3; ++round) {
        if (target) fresh->learning_rows_.Get(1, tempo, torch::kCPU);
        const auto expected = evaluate(*fresh, round);
        const auto reference = *records;
        const auto actual = evaluate(*reused, round);
        CHECK(torch::allclose(actual.primary, expected.primary, 1e-5, 1e-6));
        if (tempo) CHECK(torch::allclose(actual.window, expected.window, 1e-5, 1e-6));
        REQUIRE(records->size() == reference.size());
        REQUIRE_FALSE(records->empty());
        if (previous.defined()) CHECK_FALSE(torch::equal(previous, records->front().features));
        previous = records->front().features;
        int mapped = 0;
        for (size_t i = 0; i < records->size(); ++i) {
            const auto& record = records->at(i);
            CHECK(record.clock == round);
            CHECK(record.clock == reference[i].clock);
            CHECK(torch::allclose(record.features, reference[i].features, 1e-5, 1e-6));
            if (!record.row_mapping.defined()) continue;
            ++mapped;
            CHECK(torch::equal(record.row_mapping, torch::arange(2, torch::kInt64).repeat({groups})));
            REQUIRE(record.features.size(0) == 2 * groups);
            for (int group = 1; group < groups; ++group)
                CHECK(torch::allclose(record.features.narrow(0, 0, 2), record.features.narrow(0, 2 * group, 2), 1e-5, 1e-6));
        }
        CHECK((mapped > 0) == (groups > 1));
    }
}

TEST_CASE("DQN replay fit routes each subscription and retains update-specific values", "[dqn][replay_fit][demand]")
{
    // 各出力を単独購読し、依存する群・forward数・公開する値を同じ数値oracleで確認する。
    const int metric = GENERATE(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
    const bool per = GENERATE(false, true);
    CAPTURE(metric, per);
    const auto probe = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe, torch::kCPU);
    {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model.GetOnlineParameters()) parameter.fill_(1.0f);
        model.GetOnlineNetwork()->CopyTo(*model.GetTargetNetwork());
    }
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = -1.0f;
    config.per.enabled = per;
    config.gamma.value = 0.5f;
    config.use_td_clip = false;
    config.replay_fit.probe.batch_size = 2;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
    const auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 2 });
    rl::ExperienceSamples u, s;
    replay->vector_value = 2.0f;
    replay->Sample(u, 2, 0.0f, std::array{0.99f});
    replay->vector_value = 1.0f;
    replay->Sample(s, 2, 0.0f, std::array{0.99f});
    replay->history_result = rl::SamplingHistoryProbeResult{
        .unsampled_count = 6, .sampled_count = 2, .unsampled_age_mean = 3.0f, .sampled_age_mean = 5.0f,
        .unsampled = u, .sampled = s,
    };
    replay->vector_value = 3.0f;
    replay->sample_count = 0;
    learner.UseReplayBuffer(replay);
    learner.EnablePlasticityForward(false);
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    if (metric < 13) subscriptions.push_back(rl::ScalarMetricSubscription{
        .source_key = dqn::kReplayFitMetricKeys[metric], .event = rl::EventType::LEARN,
        .target = rl::EventField::UPDATE_RESULT, .interval = 2, .scope = rl::RunnerScope::TRAIN });
    learner.ConfigureScalarMetricSubscriptions(subscriptions);
    const auto first = learner.UpdateFromBatch(rl::StepCounts{ .exp_step = 5 }, MakeDeterminismExperience(5, 1));
    REQUIRE(first.size() == 1);
    const bool uniform = metric == 10 || (per && metric == 12);
    const bool need_u = metric == 0 || metric == 2 || metric == 3 || metric == 5 || uniform;
    const bool need_s = metric == 1 || metric == 2 || metric == 4 || metric == 5 || uniform;
    const bool need_per = per && (metric == 11 || metric == 12);
    const bool counts = (metric >= 6 && metric <= 9) || uniform;
    CHECK(replay->history_probe_count == (need_u || need_s || counts ? 1 : 0));
    CHECK(replay->last_history_request.unsampled_batch_size.has_value() == need_u);
    CHECK(replay->last_history_request.sampled_batch_size.has_value() == need_s);
    CHECK(replay->last_history_request.counts == counts);
    CHECK(probe->forward_count == 1 + 3 * (int(need_u) + int(need_s) + int(need_per)));
    CHECK(replay->sample_count == 1);
    const std::array<float, 13> expected{ 2.0f, 1.0f, 2.0f, 1.5f, 0.5f, 3.0f,
        6.0f, 2.0f, 3.0f, 5.0f, 1.75f, 3.0f, 3.0f / 1.75f };
    for (int i = 0; i < 13; ++i) {
        const auto value = first.front()->GetScalar(dqn::kReplayFitMetricKeys[i]);
        REQUIRE(value.has_value());
        if (i == metric && (per || i < 11)) CHECK(*value == Catch::Approx(expected[i]));
        else CHECK(std::isnan(*value));
    }
    CHECK_FALSE(first.front()->GetScalar("replay_fit_unknown").has_value());
    const int forwards = probe->forward_count;
    const int probes = replay->history_probe_count;
    const auto second = learner.UpdateFromBatch(rl::StepCounts{ .exp_step = 6 }, MakeDeterminismExperience(6, 1));
    REQUIRE(second.size() == 1);
    CHECK(probe->forward_count == forwards + 1);
    CHECK(replay->history_probe_count == probes);
    if (metric < 13) {
        CHECK(std::isnan(*second.front()->GetScalar(dqn::kReplayFitMetricKeys[metric])));
        if (per || metric < 11) CHECK(*first.front()->GetScalar(dqn::kReplayFitMetricKeys[metric]) == Catch::Approx(expected[metric]));
    }
}

TEST_CASE("DQN learner reports subscribed parameter norm without activating feature metrics", "[dqn][plasticity][weight_norm]")
{
    auto probe_state = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe_state, torch::Device(torch::kCPU));
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = 2.0f;
    config.final_feature_branch_key = kFeatureKey;
    auto env_spec = MakeLearnerEnvSpec();
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
    learner.EnablePlasticityForward(false);
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->SetSizeValues({ 2 });
    learner.UseReplayBuffer(replay_buffer);
    learner.ConfigureScalarMetricSubscriptions({
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_weight_norm_feature",
            .event = rl::EventType::LEARN,
            .interval = 2,
            .scope = rl::RunnerScope::TRAIN,
        },
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_weight_norm_readout",
            .event = rl::EventType::LEARN,
            .interval = 3,
            .scope = rl::RunnerScope::TRAIN,
        },
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_weight_norm_feature_effective",
            .event = rl::EventType::LEARN,
            .interval = 4,
            .scope = rl::RunnerScope::TRAIN,
        },
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_spectral_sigma_readout",
            .event = rl::EventType::LEARN,
            .interval = 5,
            .scope = rl::RunnerScope::TRAIN,
        },
    });

    const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});

    REQUIRE(results.size() == 1);
    const auto feature_norm = results.front()->GetScalar("plasticity_weight_norm_feature");
    const auto readout_norm = results.front()->GetScalar("plasticity_weight_norm_readout");
    REQUIRE(feature_norm.has_value());
    REQUIRE(readout_norm.has_value());
    CHECK(std::isfinite(*feature_norm));
    CHECK(std::isfinite(*readout_norm));
    CHECK(std::isfinite(*results.front()->GetScalar("plasticity_weight_norm_feature_effective")));
    CHECK(std::isnan(*results.front()->GetScalar("plasticity_spectral_sigma_readout")));
    CHECK(std::isnan(*results.front()->GetScalar("plasticity_srank")));
    CHECK(replay_buffer->unique_sample_count == 0);

    const auto skipped = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(skipped.size() == 1);
    CHECK(std::isnan(*skipped.front()->GetScalar("plasticity_weight_norm_feature")));
    CHECK(std::isnan(*skipped.front()->GetScalar("plasticity_weight_norm_readout")));

    const auto measured_again = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(measured_again.size() == 1);
    CHECK(std::isfinite(*measured_again.front()->GetScalar("plasticity_weight_norm_feature")));
    CHECK(std::isfinite(*measured_again.front()->GetScalar("plasticity_weight_norm_readout")));
}

TEST_CASE("DQN parameter norm records the value before the learner update", "[dqn][plasticity][weight_norm]")
{
    auto probe_state = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe_state, torch::Device(torch::kCPU));
    const float expected_readout = model.GetOnlineNetwork()
        ->ComputeParameterNormSplit(kFeatureKey).readout.item<float>();
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = 2.0f;
    config.final_feature_branch_key = kFeatureKey;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
    learner.EnablePlasticityForward(false);
    learner.MutateOnlineParametersDuringUpdate(1.0f);
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->SetSizeValues({ 2 });
    learner.UseReplayBuffer(replay_buffer);
    learner.ConfigureScalarMetricSubscriptions({ rl::ScalarMetricSubscription{
        .source_key = "plasticity_weight_norm_readout",
        .event = rl::EventType::LEARN,
        .interval = 1,
        .scope = rl::RunnerScope::TRAIN,
    } });

    const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});

    REQUIRE(results.size() == 1);
    CHECK(*results.front()->GetScalar("plasticity_weight_norm_readout")
        == Catch::Approx(expected_readout));
    const float updated_readout = model.GetOnlineNetwork()
        ->ComputeParameterNormSplit(kFeatureKey).readout.item<float>();
    CHECK(updated_readout != Catch::Approx(expected_readout));
}

TEST_CASE("DQN plasticity subscriptions gate actual target and probe work independently", "[dqn][plasticity]")
{
    auto probe_state = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe_state, torch::Device(torch::kCPU));
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = 2.0f;
    config.final_feature_branch_key = kFeatureKey;
    config.plasticity.probe.batch_size = 2;
    auto env_spec = MakeLearnerEnvSpec();
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, dqn::LearnerForwardResources{});
    learner.EnablePlasticityForward(true);
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->SetSizeValues({ 2 });
    replay_buffer->unique_sample_enabled = true;
    learner.UseReplayBuffer(replay_buffer);

    learner.ConfigureScalarMetricSubscriptions({
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_srank",
            .event = rl::EventType::LEARN,
            .interval = 2,
            .scope = rl::RunnerScope::TRAIN,
        },
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_feature_norm",
            .event = rl::EventType::LEARN,
            .interval = 1,
            .scope = rl::RunnerScope::TRAIN,
        },
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_target_srank",
            .event = rl::EventType::LEARN,
            .interval = 3,
            .scope = rl::RunnerScope::TRAIN,
        },
        rl::ScalarMetricSubscription{
            .source_key = "plasticity_probe_srank",
            .event = rl::EventType::LEARN,
            .target = rl::EventField::AGENT,
            .interval = 2,
            .scope = rl::RunnerScope::TRAIN,
        },
    });

    const auto first = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(first.size() == 1);
    CHECK(std::isfinite(*first.front()->GetScalar("plasticity_srank")));
    CHECK(std::isfinite(*first.front()->GetScalar("plasticity_target_srank")));
    CHECK(std::isfinite(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 1);

    const auto second = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(second.size() == 1);
    CHECK(std::isnan(*second.front()->GetScalar("plasticity_srank")));
    CHECK(std::isfinite(*second.front()->GetScalar("plasticity_feature_norm")));
    CHECK(std::isnan(*second.front()->GetScalar("plasticity_target_srank")));
    CHECK(std::isnan(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 1);

    const auto third = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(third.size() == 1);
    CHECK(std::isfinite(*third.front()->GetScalar("plasticity_srank")));
    CHECK(std::isnan(*third.front()->GetScalar("plasticity_target_srank")));
    CHECK(std::isfinite(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 2);

    replay_buffer->unique_sample_enabled = false;
    const auto fourth = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(fourth.size() == 1);
    CHECK(std::isnan(*learner.GetScalar("plasticity_probe_srank")));
    const auto fifth = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(fifth.size() == 1);
    CHECK(std::isnan(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 3);
}

TEST_CASE("DQN plasticity probe survives later updates in the same LearnEvent",
    "[dqn][plasticity][demand]")
{
    auto probe_state = std::make_shared<AutocastProbeState>();
    AutocastProbeNetworkModel model(probe_state, torch::Device(torch::kCPU));
    dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.replay_ratio = 8.0f;
    config.final_feature_branch_key = kFeatureKey;
    config.plasticity.probe.batch_size = 2;
    TestLearner learner(
        config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
    auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
    replay_buffer->SetSizeValues({ 2 });
    replay_buffer->unique_sample_enabled = true;
    learner.UseReplayBuffer(replay_buffer);
    learner.ConfigureScalarMetricSubscriptions({ rl::ScalarMetricSubscription{
        .source_key = "plasticity_probe_srank",
        .event = rl::EventType::LEARN,
        .target = rl::EventField::AGENT,
        .interval = 8,
        .scope = rl::RunnerScope::TRAIN,
    } });

    // 1 event 内の4 updateの先頭だけで測定しても、後続3 update後まで値を保持する。
    const auto first = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(first.size() == 4);
    CHECK(std::isfinite(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 1);

    // 次の event に測定stepが無ければ、前eventの値を再利用しない。
    const auto second = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(second.size() == 4);
    CHECK(std::isnan(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 1);

    const auto third = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
    REQUIRE(third.size() == 4);
    CHECK(std::isfinite(*learner.GetScalar("plasticity_probe_srank")));
    CHECK(replay_buffer->unique_sample_count == 2);
}

TEST_CASE("DQN plasticity srank interval reduces SVD executions independently of capture cadence",
    "[dqn][plasticity][demand]")
{
    const auto count_svd = [](const int srank_interval) {
        auto probe_state = std::make_shared<AutocastProbeState>();
        AutocastProbeNetworkModel model(probe_state, torch::Device(torch::kCPU));
        dqn::LearnerConfig config = WithDefaultLearnerForwardConfig();
        config.replay_batch_size = 2;
        config.update_warmup_steps = 0;
        config.update_interval = 1;
        config.replay_ratio = 2.0f;
        config.final_feature_branch_key = kFeatureKey;
        TestLearner learner(
            config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
        learner.EnablePlasticityForward(true);
        auto replay_buffer = std::make_shared<RecordingReplayBuffer>();
        replay_buffer->SetSizeValues({ 2 });
        learner.UseReplayBuffer(replay_buffer);
        learner.ConfigureScalarMetricSubscriptions({
            rl::ScalarMetricSubscription{
                .source_key = "plasticity_feature_norm",
                .event = rl::EventType::LEARN,
                .interval = 1,
                .scope = rl::RunnerScope::TRAIN,
            },
            rl::ScalarMetricSubscription{
                .source_key = "plasticity_srank",
                .event = rl::EventType::LEARN,
                .interval = srank_interval,
                .scope = rl::RunnerScope::TRAIN,
            },
        });

        return CountProfileOperator([&] {
            for (int step = 0; step < 10; ++step) {
                const auto results = learner.UpdateFromBatch(
                    rl::StepCounts{}, rl::BatchExperience{});
                REQUIRE(results.size() == 1);
                CHECK(std::isfinite(*results.front()->GetScalar("plasticity_feature_norm")));
                const auto srank = results.front()->GetScalar("plasticity_srank");
                REQUIRE(srank.has_value());
                if (step % srank_interval == 0) {
                    CHECK(std::isfinite(*srank));
                } else {
                    CHECK(std::isnan(*srank));
                }
            }
        }, "aten::linalg_svdvals");
    };

    CHECK(count_svd(1) == 10);
    CHECK(count_svd(10) == 1);
}


// ======================================================
// Munchausen とターゲット計算
// ======================================================

TEST_CASE("TD Munchausen target adds one bonus and masks only bootstrap", "[dqn][learner][munchausen][tracer]")
{
    const std::string mode = GENERATE("target", "online", "online_reuse");
    CAPTURE(mode);
    // 設定読取から実Learner更新までを通し、未知キーを無視する旧実装では数値で失敗させる。
    anet::ConfigData data;
    data.Set("DefaultDQNAgent.learner.munchausen.enabled", true);
    data.Set("DefaultDQNAgent.learner.munchausen.entropy_tau", 0.5f);
    data.Set("DefaultDQNAgent.learner.munchausen.log_policy_mode", mode);
    data.Set("DefaultDQNAgent.learner.munchausen.clip_value_min", -10.0f);
    data.Set("DefaultDQNAgent.learner.use_double_dqn", false);
    auto config = dqn::DefaultDQNAgentConfig(WithDefaultForwardConfig(data)).learner;
    config.current.nn_forward_key.clear();
    config.target.nn_forward_key.clear();
    config.learning_rate.value = 0.0f;
    config.use_fused_optimizer = false;
    config.use_grad_clip = false;
    config.use_td_clip = false;
    config.per.enabled = false;
    config.replay_capacity = 8;
    config.replay_batch_size = 2;
    config.gamma.value = 0.9f;
    TestNetworkModel model(false, 2);
    {
        torch::NoGradGuard guard;
        model.GetOnlineNetwork()->parameters().at(0).copy_(torch::eye(2));
        model.GetTargetNetwork()->parameters().at(0).copy_(2.0f * torch::eye(2));
    }
    auto spec = MakeLearnerEnvSpec();
    spec.action_spec.value_labels = { "a0", "a1" };
    auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{});
    dqn::TDLearner learner(config, model, nullptr, rl::BatchEnvSpec{ 2, 2 }, spec,
        torch::kCPU, 67002, kTestAgentSeed, policy, dqn::LearnerForwardResources{},
        67003);
    auto samples = MakeAutocastProbeSamples(torch::kCPU);
    samples.n_steps = torch::tensor({ 3, 2 }, torch::kInt64);
    samples.next_state.terminals = torch::tensor({ false, true });
    const auto result = learner.UpdateFromSamples(samples);
    const double score_gap = mode == "target" ? 2.0 : 1.0;
    const double bonus = 0.9 * (-score_gap - 0.5 * std::log1p(std::exp(-score_gap / 0.5)));
    const double next_soft = 2.0 + 0.5 * std::log1p(std::exp(-2.0));
    CHECK(result->td_error[0].item<float>() == Catch::Approx(1.0 - (0.1 + bonus + std::pow(0.9, 3) * next_soft)).margin(1e-5));
    CHECK(result->td_error[1].item<float>() == Catch::Approx(3.0 - (0.2 + bonus)).margin(1e-5));
    const auto diagnostic = result->GetScalar("munchausen_bonus_mean");
    REQUIRE(diagnostic.has_value());
    CHECK(*diagnostic == Catch::Approx(bonus).margin(1e-5));
}

TEST_CASE("DQN Learner uses selected contexts and separate boxes for current and target", "[dqn][noisynet][learner]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool sample_current = GENERATE(false, true);
    const bool sample_target = GENERATE(false, true);
    const bool munchausen = GENERATE(false, true);
    CAPTURE(sample_current, sample_target, munchausen);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.mode", "sample");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.hold", "call");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.share", "sample");
    data.Set("DefaultDQNAgent.learner.current.nn_forward_key", sample_current ? "sample" : "test_default");
    data.Set("DefaultDQNAgent.learner.target.nn_forward_key", sample_target ? "sample" : "test_default");
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 2);
    data.Set("net.block.[Linear].noisy.enabled", true);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    const auto env_spec = MakeLearnerEnvSpec();
    const auto records = std::make_shared<std::vector<ForwardContextRecord>>();
    const auto factory = std::make_shared<ForwardContextRecordingHeadFactory>(records);
    dqn::NetworkModel model(dqn::NetworkModelConfig{}, torch::kCPU, anet::nn::NetworkConfig(data),
        env_spec.state_spec.obs_spec, 1, factory, false, 301);
    const auto online = model.GetOnlineNetwork();
    const auto target = model.GetTargetNetwork();
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.replay_batch_size = 2;
    config.replay_capacity = 16;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.use_rb_prefetch = false;
    config.use_n_step = false;
    config.per.enabled = false;
    config.use_fused_optimizer = false;
    config.use_amp = false;
    config.use_td_clip = false;
    config.munchausen.enabled = munchausen;
    if (munchausen) config.use_double_dqn = false;
    dqn::TDLearner learner(config, model, nullptr, rl::BatchEnvSpec{2, 1}, env_spec,
        torch::kCPU, 302, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data),
        303);
    std::map<std::string, torch::Tensor> before;
    for (const auto& entry : online->named_parameters()) {
        if (entry.key().find("sigma_") != std::string::npos) before.emplace(entry.key(), entry.value().clone());
    }
    REQUIRE(before.size() == 2);
    size_t updates = 0;
    records->clear();
    for (rl::step_t step = 0; step < 3; ++step) {
        auto experience = MakeDeterminismExperience(step, 2);
        // current/next が同じ観測なら、同じ遷移への epsilon 共有を特徴出力でも確認できる。
        experience.state.obs = anet::TensorDict{{kVectorKey, torch::ones({2, 2})}};
        experience.next_state.obs = experience.state.obs.Clone();
        updates += learner.UpdateFromBatch(rl::StepCounts{.exp_step = step}, experience).size();
    }
    REQUIRE(updates > 0);
    CHECK(learner.GetLearnStep() == updates);
    for (const auto& entry : online->named_parameters()) {
        if (!before.contains(entry.key())) continue;
        CAPTURE(entry.key());
        CHECK(entry.value().grad().defined() == sample_current);
        CHECK(torch::equal(entry.value(), before.at(entry.key())) == !sample_current);
    }
    std::set<const anet::nn::NetworkForwardState*> current_states;
    std::set<const anet::nn::NetworkForwardState*> target_states;
    std::set<uint64_t> current_clocks;
    std::set<uint64_t> target_clocks;
    for (const auto& record : *records) {
        const auto selected = record.training ? config.current.nn_forward_key : config.target.nn_forward_key;
        CHECK(record.key == "DefaultDQNAgent.nn_forward.[" + selected + "]");
        CHECK(record.state != nullptr);
        CHECK(record.clock < updates);
        if (munchausen && !record.training) {
            CHECK(record.row_mapping.defined());
            if (record.row_mapping.defined()) CHECK(torch::equal(record.row_mapping, torch::tensor({0, 1, 0, 1}, torch::kInt64)));
            REQUIRE(record.features.size(0) == 4);
            CHECK(torch::allclose(record.features.narrow(0, 0, 2), record.features.narrow(0, 2, 2)));
        }
        (record.training ? current_states : target_states).insert(record.state);
        (record.training ? current_clocks : target_clocks).insert(record.clock);
    }
    REQUIRE(current_states.size() == 1);
    REQUIRE(target_states.size() == (munchausen ? 1 : 2));
    for (const auto* state : target_states) CHECK(*current_states.begin() != state);
    CHECK(current_clocks.size() == updates);
    CHECK(target_clocks.size() == updates);

    // target に sample を指定しても、NoGrad の target 構築では sigma の勾配を作らない。
    for (const auto& entry : target->named_parameters()) {
        if (before.contains(entry.key())) CHECK_FALSE(entry.value().grad().defined());
    }
}

TEST_CASE("Decomposed target plasticity captures only bootstrap rows", "[rfd0121][dqn][plasticity]")
{
    ScopedNoopMetricsLogger logger;
    anet::test::RegisterStandardNetworkModules();
    auto data = MakeNoisyOptimizerTestData();
    data.Set("net.block.[Linear].noisy.enabled", false);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.intrinsic.decomposed = true;
    config.quantile_mode = anet::rl::dqn::ActionPolicyConfig::kQuantileModeNone;
    config.munchausen.enabled = true;
    config.munchausen.log_policy_mode = kRfd0121TargetLogPolicyMode;
    config.final_feature_branch_key = "feature";
    config.current.nn_forward_key.clear();
    config.target.nn_forward_key.clear();
    const auto env = MakeLearnerEnvSpec();
    const auto factory = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    auto head = std::make_shared<dqn::DecomposedHeadFactory>(factory, factory, false, false,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("input_mode"));
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env.state_spec.obs_spec, 1, head, false, 121);
    auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{});
    dqn::TDLearner learner(config, model, nullptr, rl::BatchEnvSpec{1, 1}, env,
        torch::kCPU, 121, kTestAgentSeed, policy, dqn::LearnerForwardResources{});
    learner.ConfigureScalarMetricSubscriptions({{.source_key = kRfd0121PlasticityTargetSrank,
        .event = rl::EventType::LEARN, .interval = 1, .scope = rl::RunnerScope::TRAIN}});
    bool updated = false;
    for (rl::step_t step = 0; step < 4; ++step) {
        auto experience = MakeNoisyOptimizerExperience(step, 1);
        experience.reward = torch::ones({1, 2});
        for (const auto& base : learner.UpdateFromBatch({.exp_step = step}, experience, 0.5f)) {
            const auto result = std::dynamic_pointer_cast<const dqn::BatchUpdateResult>(base);
            REQUIRE(result);
            REQUIRE(result->plasticity_target_features.defined());
            CHECK(result->plasticity_target_features.size(0) == config.replay_batch_size);
            updated = true;
        }
    }
    CHECK(updated);
}


// ======================================================
// Optimizer の復元と NoisyNet
// ======================================================

TEST_CASE("Learner checkpoint applies current optimizer options and preserves state", "[dqn][learner][serialize][rfd0091]")
{
    ScopedNoopMetricsLogger metrics_logger;
    const bool noisy = GENERATE(false, true);
    const bool source_fused = GENERATE(false, true);
    const bool destination_fused = GENERATE(false, true);
    const bool disabled = GENERATE(false, true);
    auto data = MakeNoisyOptimizerTestData();
    data.Set("net.block.[Linear].noisy.enabled", noisy);
    const auto env_spec = MakeLearnerEnvSpec();
    const auto factory = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    dqn::NetworkModel source({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, factory, false, 491);
    dqn::NetworkModel restored({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, factory, false, 492);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.learning_rate.value = 1e-4f;
    config.weight_decay.value = 0.01f;
    config.adam_eps = 1e-5f;
    config.use_fused_optimizer = source_fused;
    const bool same_options = GENERATE(false, true);
    const bool change_defaults = GENERATE(false, true);
    auto current = config;
    current.learning_rate.value = 5e-5f;
    current.weight_decay.value = 0.02f;
    current.adam_eps = 1e-4f;
    current.noisy_weight_decay = 0.03f;
    if (same_options) current = config;
    const auto expected_learning_rate = current.learning_rate.value;
    const auto expected_weight_decay = current.weight_decay.value;
    std::string lr_key = "DefaultDQNAgent.learner.learning_rate";
    std::string decay_key = "DefaultDQNAgent.learner.weight_decay";
    if (change_defaults) {
        // 引継ぎ先の時間の値は、optimizerに残っていた値と独立したstep 0から始める。
        auto scheduled = data;
        scheduled.Set(lr_key + ".type", "linear");
        scheduled.Set(lr_key + ".start", expected_learning_rate);
        scheduled.Set(lr_key + ".end", 0.0f);
        scheduled.Set(lr_key + ".steps", 8);
        scheduled.Set(decay_key + ".type", "phased");
        scheduled.Set(decay_key + ".phases", "initial final");
        scheduled.Set(decay_key + ".phase.[initial].type", "linear");
        scheduled.Set(decay_key + ".phase.[initial].start", expected_weight_decay);
        scheduled.Set(decay_key + ".phase.[initial].end", 0.0f);
        scheduled.Set(decay_key + ".phase.[initial].steps", 8);
        scheduled.Set(decay_key + ".phase.[final].type", "constant");
        scheduled.Set(decay_key + ".phase.[final].value", 0.0f);
        scheduled.Set(decay_key + ".phase.[final].steps", 8);
        const auto schedule_config = MakeNoisyOptimizerLearnerConfig(scheduled);
        current.learning_rate = schedule_config.learning_rate;
        current.weight_decay = schedule_config.weight_decay;
        lr_key += ".start";
        decay_key += ".phase.[initial].start";
    }
    current.use_fused_optimizer = destination_fused;
    current.enabled = !disabled;
    TestLearner first(config, source, rl::BatchEnvSpec{1, 1}, env_spec, SelectLearnerForwardResources(data));
    TestLearner second(current, restored, rl::BatchEnvSpec{1, 1}, env_spec, SelectLearnerForwardResources(data));
    first.SetupAdamW();
    second.SetupAdamW();

    // 全 parameter に非ゼロ勾配を与え、checkpoint が引き継ぐ moment と step を作る。
    for (auto& group : first.Optimizer().param_groups()) {
        for (auto& parameter : group.params()) parameter.mutable_grad() = torch::ones_like(parameter);
    }
    if (change_defaults) {
        auto& options = static_cast<torch::optim::AdamWOptions&>(first.Optimizer().param_groups()[0].options());
        options.betas(std::make_tuple(0.8, 0.99));
        options.amsgrad(true);
    }
    first.Optimizer().step();
    std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(bytes);
    REQUIRE(first.Save(output) > 0);
    bytes.seekg(0);
    anet::InputArchive input(bytes);
    anet::test::LogCaptureGuard logs;
    CHECK(second.Load(input) > 0);
    logs.Flush();

    // 差のある項目だけを通知し、適用後の値を必ず1行で示す。
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 0);
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Message)
        == (noisy ? 2 : 1) + (same_options ? 0 : (noisy ? 6 : 3)) + (change_defaults ? 2 : 0));
    if (!same_options) {
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"Learner::Load:", "group=0", "option=lr", "key=" + lr_key + " ", "checkpoint=0.0001", "config=5e-05"}));
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"group=0", "option=weight_decay", "key=" + decay_key + " ", "checkpoint=0.01", "config=0.02"}));
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"group=0", "option=eps", "key=DefaultDQNAgent.learner.adam_eps", "checkpoint=1e-05", "config=0.0001"}));
    }
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
        {"Learner::Load: optimizer options applied from config.", "group=0",
            lr_key + (same_options ? "=0.0001" : "=5e-05"),
            decay_key + (same_options ? "=0.01" : "=0.02"),
            same_options ? "DefaultDQNAgent.learner.adam_eps=1e-05" : "DefaultDQNAgent.learner.adam_eps=0.0001"}));
    if (noisy) {
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"optimizer options applied from config.", "group=1",
                same_options ? "DefaultDQNAgent.learner.noisy_weight_decay=0" : "DefaultDQNAgent.learner.noisy_weight_decay=0.03"}));
        if (!same_options) {
            CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
                {"group=1", "option=lr", "key=" + lr_key + " ", "checkpoint=0.0001", "config=5e-05"}));
            CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
                {"group=1", "option=eps", "key=DefaultDQNAgent.learner.adam_eps", "checkpoint=1e-05", "config=0.0001"}));
            CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
                {"group=1", "option=weight_decay", "key=DefaultDQNAgent.learner.noisy_weight_decay", "checkpoint=0", "config=0.03"}));
        }
    }
    if (change_defaults) {
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"group=0", "option=betas", "checkpoint=(0.8,0.99)", "config=(0.9,0.999)"}));
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Message,
            {"group=0", "option=amsgrad", "checkpoint=1", "config=0"}));
        for (const auto& record : logs.Records()) {
            if (record.message.find("option=betas") != std::string::npos
                || record.message.find("option=amsgrad") != std::string::npos) {
                CHECK(record.message.find("key=") == std::string::npos);
            }
        }
    }
    CHECK(bytes.tellg() == static_cast<std::streamoff>(bytes.str().size()));

    // options は現在の設定、state は保存時の値であり、別 parameter へ正しく対応付けられる。
    const auto& saved_groups = first.Optimizer().param_groups();
    const auto& loaded_groups = second.Optimizer().param_groups();
    REQUIRE(loaded_groups.size() == (noisy ? 2 : 1));
    for (size_t group_index = 0; group_index < loaded_groups.size(); ++group_index) {
        const auto& options = static_cast<const torch::optim::AdamWOptions&>(loaded_groups[group_index].options());
        CHECK(options.lr() == static_cast<double>(expected_learning_rate));
        CHECK(options.weight_decay() == static_cast<double>(group_index == 0 ? expected_weight_decay : current.noisy_weight_decay));
        CHECK(options.eps() == static_cast<double>(current.adam_eps));
        CHECK(options.betas() == torch::optim::AdamWOptions{}.betas());
        CHECK_FALSE(options.amsgrad());
        REQUIRE(loaded_groups[group_index].params().size() == saved_groups[group_index].params().size());
        for (size_t i = 0; i < loaded_groups[group_index].params().size(); ++i) {
            const auto& saved = static_cast<const torch::optim::AdamWParamState&>(
                *first.Optimizer().state().at(saved_groups[group_index].params()[i].unsafeGetTensorImpl()));
            const auto& loaded = static_cast<const torch::optim::AdamWParamState&>(
                *second.Optimizer().state().at(loaded_groups[group_index].params()[i].unsafeGetTensorImpl()));
            CHECK(saved.step() == 1);
            CHECK(loaded.step() == saved.step());
            CHECK(saved.exp_avg().abs().sum().item<float>() > 0.0f);
            CHECK(torch::equal(loaded.exp_avg(), saved.exp_avg()));
            CHECK(torch::equal(loaded.exp_avg_sq(), saved.exp_avg_sq()));
            if (change_defaults && group_index == 0) CHECK(torch::equal(loaded.max_exp_avg_sq(), saved.max_exp_avg_sq()));
        }
    }
}

TEST_CASE("Noisy sigma has independent AdamW decay and freezes without a gradient", "[dqn][noisynet][optimizer]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool fused = GENERATE(false, true);
    const float sigma_decay = GENERATE(0.0f, 0.4f);
    auto data = MakeNoisyOptimizerTestData();
    data.Set("DefaultDQNAgent.learner.noisy_weight_decay", sigma_decay);
    const auto env_spec = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 411);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    CHECK(config.noisy_weight_decay == Catch::Approx(sigma_decay));
    config.learning_rate.value = 0.1f;
    config.weight_decay.value = 0.8f;
    config.use_fused_optimizer = fused;
    const auto entries = model.GetOnlineNetwork()->GetNoisyParameterEntries();
    REQUIRE(entries.size() == 2);
    // HeadをゼロにしてQとTD誤差をゼロにする。Bodyのμは非ゼロなので独立decayを観測できる。
    {
        torch::NoGradGuard no_grad;
        for (auto& parameter : model.GetOnlineParameters()) parameter.zero_();
        for (const auto& entry : entries) {
            entry.mean.fill_(0.25f);
            entry.sigma.fill_(0.5f);
        }
    }
    std::vector<torch::Tensor> mean_before, sigma_before;
    for (const auto& entry : entries) {
        mean_before.push_back(entry.mean.detach().clone());
        sigma_before.push_back(entry.sigma.detach().clone());
    }
    dqn::TDLearner learner(config, model, nullptr, rl::BatchEnvSpec{1, 1}, env_spec,
        torch::kCPU, 412, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data),
        413);
    // ReplayBufferの先頭状態を公開経路で投入してから、最初の学習可能な遷移を更新する。
    REQUIRE(learner.UpdateFromBatch(rl::StepCounts{}, MakeNoisyOptimizerExperience(0, 0.0f)).empty());
    const auto results = learner.UpdateFromBatch(rl::StepCounts{.exp_step=1}, MakeNoisyOptimizerExperience(1, 0.0f));
    REQUIRE(results.size() == 1);
    REQUIRE(results.front()->GetScalar("loss").has_value());
    CHECK(*results.front()->GetScalar("loss") == 0.0f);
    for (size_t i = 0; i < entries.size(); ++i) {
        REQUIRE(entries[i].sigma.grad().defined());
        CHECK(entries[i].sigma.grad().abs().sum().item<float>() == 0.0f);
        CHECK(torch::allclose(entries[i].mean, mean_before[i] * (1.0f - config.learning_rate.value * config.weight_decay.value), 1e-6, 1e-7));
        CHECK(torch::allclose(entries[i].sigma, sigma_before[i] * (1.0f - config.learning_rate.value * sigma_decay), 1e-6, 1e-7));
        sigma_before[i] = entries[i].sigma.detach().clone();
    }
    // 公開Save/Loadで直前のoptimizer状態を引き継ぎ、μ-only更新がσの勾配とdecayを止めることを確認する。
    std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(bytes);
    const auto saved_size = learner.Save(output);
    auto mean_data = data;
    mean_data.Set("DefaultDQNAgent.learner.current.nn_forward_key", "test_default");
    auto mean_config = MakeNoisyOptimizerLearnerConfig(mean_data);
    mean_config.learning_rate.value = config.learning_rate.value;
    mean_config.weight_decay.value = config.weight_decay.value;
    mean_config.use_fused_optimizer = fused;
    dqn::TDLearner mean_learner(mean_config, model, nullptr, rl::BatchEnvSpec{1, 1}, env_spec,
        torch::kCPU, 414, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(mean_data),
        415);
    bytes.seekg(0);
    anet::InputArchive input(bytes);
    REQUIRE(saved_size > 0);
    CHECK(mean_learner.Load(input) > 0);
    CHECK(bytes.tellg() == static_cast<std::streamoff>(bytes.str().size()));
    REQUIRE(mean_learner.UpdateFromBatch(rl::StepCounts{}, MakeNoisyOptimizerExperience(0, 1.0f)).empty());
    REQUIRE(mean_learner.UpdateFromBatch(rl::StepCounts{.exp_step=1}, MakeNoisyOptimizerExperience(1, 1.0f)).size() == 1);
    for (size_t i = 0; i < entries.size(); ++i) {
        CHECK_FALSE(entries[i].sigma.grad().defined());
        CHECK(torch::equal(entries[i].sigma, sigma_before[i]));
    }
}

TEST_CASE("Noisy statistics subscriptions capture pre-update values without running a probe", "[dqn][noisynet][statistics][demand]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool enabled = GENERATE(false, true);
    auto data = WithDefaultForwardConfig();
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 2);
    data.Set("net.block.[Linear].noisy.enabled", enabled);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    anet::ConfigData projection;
    projection.Set("noisy.enabled", enabled);
    const auto env_spec = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}, projection), false, 421);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.replay_ratio = 2;
    config.final_feature_branch_key = "feature";
    TestLearner learner(config, model, rl::BatchEnvSpec{1, 1}, env_spec, SelectLearnerForwardResources(data));
    learner.EnablePlasticityForward(false);
    learner.MutateOnlineParametersDuringUpdate(1.0f);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({2});
    learner.UseReplayBuffer(replay);
    const std::array<const char*, 8> keys{
        "noisy_sigma_mean_abs_feature_weight", "noisy_sigma_mean_abs_feature_bias",
        "noisy_sigma_mean_abs_readout_weight", "noisy_sigma_mean_abs_readout_bias",
        "noisy_sigma_l2_ratio_feature_weight", "noisy_sigma_l2_ratio_feature_bias",
        "noisy_sigma_l2_ratio_readout_weight", "noisy_sigma_l2_ratio_readout_bias"};
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (const auto key : keys) {
        const dqn::BatchUpdateResult empty{};
        REQUIRE(empty.GetScalar(key).has_value());
        CHECK(std::isnan(*empty.GetScalar(key)));
        subscriptions.push_back({.source_key=key, .event=rl::EventType::LEARN,
            .target=rl::EventField::UPDATE_RESULT, .interval=2, .scope=rl::RunnerScope::TRAIN});
    }
    learner.ConfigureScalarMetricSubscriptions(subscriptions);
    for (int step = 0; step < 3; ++step) {
        const auto expected = model.GetOnlineNetwork()->ComputeNoisyParameterStatistics("feature").cpu();
        const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
        REQUIRE(results.size() == 1);
        for (int64_t metric = 0; metric < 8; ++metric) {
            const auto value = results.front()->GetScalar(keys[metric]);
            REQUIRE(value.has_value());
            if (step % 2 || std::isnan(expected[metric].item<float>())) CHECK(std::isnan(*value));
            else CHECK(*value == Catch::Approx(expected[metric].item<float>()));
        }
        CHECK(std::isnan(*results.front()->GetScalar("noisy_q_abs_diff")));
        CHECK_FALSE(results.front()->GetScalar("noisy_unknown").has_value());
    }
    CHECK(replay->unique_sample_count == 0);
}

TEST_CASE("Noisy probe uses dedicated contexts with batch sharing and subscription gating", "[dqn][noisynet][probe][demand]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool enabled = GENERATE(false, true);
    const bool sufficient = GENERATE(false, true);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.learner.noisy_probe.probe.batch_size", 2);
    data.Set("DefaultDQNAgent.learner.noisy_probe.num_draws", 4);
    data.Set("DefaultDQNAgent.learner.noisy_probe.iqn.num_taus", 5);
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 2);
    data.Set("net.block.[Linear].noisy.enabled", enabled);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    const auto env_spec = MakeLearnerEnvSpec();
    auto records = std::make_shared<std::vector<ForwardContextRecord>>();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, std::make_shared<ForwardContextRecordingHeadFactory>(records), false, 431);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    CHECK(config.noisy_probe.probe.batch_size == 2);
    CHECK(config.noisy_probe.num_draws == 4);
    CHECK(config.noisy_probe.iqn.num_taus == 5);
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.replay_ratio = 2;
    anet::ConfigData probe_data;
    probe_data.Set("nn_forward.[probe].noisy.mode", "sample");
    probe_data.Set("nn_forward.[probe].noisy.hold", "call");
    probe_data.Set("nn_forward.[probe].noisy.share", "batch");
    const anet::nn::NetworkForwardConfig probe_config("nn_forward.[probe]", SelectForwardConfigData(probe_data, "nn_forward.[probe]"));

    TestLearner learner(config, model, rl::BatchEnvSpec{.num_envs = 1, .num_threads = 1}, env_spec, SelectLearnerForwardResources(data), std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
    learner.EnablePlasticityForward(false);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({2});
    replay->vector_value = 1.0f;
    replay->unique_sample_enabled = sufficient;
    learner.UseReplayBuffer(replay);
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (const auto key : {"noisy_q_abs_diff", "noisy_action_disagreement_ratio", "noisy_action_entropy"}) {
        subscriptions.push_back({.source_key=key, .event=rl::EventType::LEARN,
            .target=rl::EventField::UPDATE_RESULT, .interval=2, .scope=rl::RunnerScope::TRAIN});
    }
    learner.ConfigureScalarMetricSubscriptions(subscriptions);
    for (int step = 0; step < 3; ++step) {
        records->clear();
        const auto result = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
        const bool measured = enabled && sufficient && step % 2 == 0;
        REQUIRE(records->size() == (measured ? 6 : 1));
        for (const auto key : {"noisy_q_abs_diff", "noisy_action_disagreement_ratio", "noisy_action_entropy"}) {
            REQUIRE(result->GetScalar(key).has_value());
            CHECK(std::isfinite(*result->GetScalar(key)) == measured);
        }
        if (measured) {
            CHECK(*result->GetScalar("noisy_q_abs_diff") > 0.0f);
            CHECK(*result->GetScalar("noisy_action_disagreement_ratio") == 0.0f);
            CHECK(*result->GetScalar("noisy_action_entropy") == 0.0f);
            CHECK(records->front().state == nullptr);
            CHECK(records->front().key == "default");
            const auto box = (*records)[1].state;
            REQUIRE(box != nullptr);
            for (size_t draw = 1; draw <= 4; ++draw) {
                const auto& record = (*records)[draw];
                CHECK(record.key == probe_config.key);
                CHECK(record.state == box);
                CHECK_FALSE(record.training);
                CHECK(record.features.scalar_type() == torch::kFloat32);
                CHECK(torch::equal(record.features[0], record.features[1]));
                if (draw > 1) CHECK(record.clock == (*records)[draw-1].clock + 1);
            }
        }
    }
    CHECK(replay->unique_sample_count == (enabled ? 2 : 0));
}

TEST_CASE("Noisy diagnostics preserve TD QR IQN updates and spectral buffers across target modes", "[dqn][noisynet][probe][determinism][target]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(std::string("none"), std::string("qr"), std::string("iqn"));
    const bool dueling = GENERATE(false, true);
    const auto munch = GENERATE(std::string("disabled"), std::string("target"), std::string("online"), std::string("online_reuse"));
    CAPTURE(mode, dueling, munch);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.quantile_mode", mode);
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.mode", "sample");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.hold", "call");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.share", "sample");
    data.Set("DefaultDQNAgent.learner.current.nn_forward_key", "sample");
    data.Set("DefaultDQNAgent.learner.target.nn_forward_key", "sample");
    data.Set("net.block.[Feature].type", "Linear");
    data.Set("net.block.[Feature].linear.out_features", 4);
    data.Set("net.block.[Feature].weight_norm.mode", "spectral");
    data.Set("net.block.[Feature].noisy.enabled", true);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Feature");
    data.Set("net.body.output.[features]", "feature");
    auto specs = MakeLearnerEnvSpec().state_spec.obs_spec;
    if (mode == "iqn") {
        data.Set("net.block.[Cos].type", "CosineEmbedding");
        data.Set("net.block.[Cos].cos.num_basis", 4);
        data.Set("net.block.[Tau].type", "Linear");
        data.Set("net.block.[Tau].linear.out_features", 4);
        data.Set("net.branch.[tau].bind", anet::rl::dqn::kKey_Taus);
        data.Set("net.branch.[tau].structure", "Cos > Tau");
        data.Set("net.branch.[fusion].bind", "feature * tau");
        data.Set("net.body.output.[features]", "fusion");
        specs[anet::rl::dqn::kKey_Taus] = anet::TensorSpec{.type=anet::SpaceType::Vector, .shape={4}, .dtype=torch::kFloat32};
    }
    anet::ConfigData projection;
    projection.Set("noisy.enabled", true);
    std::shared_ptr<anet::nn::NetworkHeadFactory> factory;
    const anet::nn::WeightInitConfig init{};
    if (mode == "none") {
        if (dueling) factory = std::make_shared<dqn::DuelingHeadFactory>(2, init, projection);
        else factory = std::make_shared<dqn::LinearHeadFactory>(2, init, projection);
    } else if (mode == "qr") {
        if (dueling) factory = std::make_shared<dqn::QuantileDuelingHeadFactory>(2, 5, init, projection);
        else factory = std::make_shared<dqn::QuantileHeadFactory>(2, 5, init, projection);
    } else {
        if (dueling) factory = std::make_shared<dqn::IQNDuelingHeadFactory>(2, init, projection);
        else factory = std::make_shared<dqn::IQNHeadFactory>(2, init, projection);
    }
    dqn::NetworkModelConfig model_config{};
    model_config.hard_update_interval = 2;
    torch::manual_seed(441);
    dqn::NetworkModel first(model_config, torch::kCPU, anet::nn::NetworkConfig(data), specs, 2, factory, mode != "none", 441);
    torch::manual_seed(441);
    dqn::NetworkModel second(model_config, torch::kCPU, anet::nn::NetworkConfig(data), specs, 2, factory, mode != "none", 441);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.quantile_mode = mode;
    config.num_quantiles = 5;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 4;
    config.final_feature_branch_key = "feature";
    config.noisy_probe.probe.batch_size = 2;
    config.noisy_probe.num_draws = 3;
    config.noisy_probe.iqn.num_taus = 4;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.per.enabled = false;
    config.use_n_step = false;
    config.use_rb_prefetch = false;
    config.use_fused_optimizer = false;
    config.use_amp = false;
    config.use_grad_clip = true;
    config.grad_clip_tau = 0.7f;
    config.noisy_weight_decay = 0.1f;
    config.munchausen.enabled = munch != "disabled";
    config.munchausen.log_policy_mode = munch == "disabled" ? "target" : munch;
    config.use_double_dqn = !config.munchausen.enabled;
    auto env_spec = MakeLearnerEnvSpec();
    env_spec.action_spec.value_labels = {"a0", "a1"};
    anet::ConfigData probe_data;
    probe_data.Set("probe.noisy.mode", "sample");
    probe_data.Set("probe.noisy.hold", "call");
    probe_data.Set("probe.noisy.share", "batch");
    const anet::nn::NetworkForwardConfig probe_config("probe", SelectForwardConfigData(probe_data, "probe"));

    auto make_learner = [&](dqn::NetworkModel& model) -> std::unique_ptr<dqn::Learner> {
        dqn::ActionPolicyConfig policy_config;
        policy_config.quantile_mode = mode;
        policy_config.tau_rule.num_taus = 4;
        auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy_config);
        if (mode == "none") return std::make_unique<dqn::TDLearner>(config, model, nullptr,
            rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, torch::kCPU, 442, kTestAgentSeed, policy, SelectLearnerForwardResources(data), 443, std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
        if (mode == "qr") return std::make_unique<dqn::QRLearner>(config, model, nullptr,
            rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, torch::kCPU, 442, kTestAgentSeed, policy, SelectLearnerForwardResources(data), 443, std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
        return std::make_unique<dqn::IQNLearner>(config, model, nullptr,
            rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, torch::kCPU, 442, kTestAgentSeed, policy, SelectLearnerForwardResources(data), 443, std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
    };
    auto measured = make_learner(first);
    auto ordinary = make_learner(second);
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (const auto key : dqn::kNoisyMetricKeys) {
        subscriptions.push_back({.source_key=key, .event=rl::EventType::LEARN,
            .target=rl::EventField::UPDATE_RESULT, .interval=1, .scope=rl::RunnerScope::TRAIN});
    }
    measured->ConfigureScalarMetricSubscriptions(subscriptions);
    ordinary->ConfigureScalarMetricSubscriptions({});
    auto compare_networks = [](const auto& lhs, const auto& rhs) {
        const auto other_parameters = rhs->named_parameters();
        for (const auto& entry : lhs->named_parameters()) {
            CAPTURE(entry.key());
            CHECK(torch::equal(entry.value(), other_parameters[entry.key()]));
            if (entry.value().grad().defined()) CHECK(torch::equal(entry.value().grad(), other_parameters[entry.key()].grad()));
        }
        const auto other_buffers = rhs->named_buffers();
        for (const auto& entry : lhs->named_buffers()) CHECK(torch::equal(entry.value(), other_buffers[entry.key()]));
    };
    compare_networks(first.GetOnlineNetwork(), second.GetOnlineNetwork());
    compare_networks(first.GetTargetNetwork(), second.GetTargetNetwork());
    size_t probes = 0;
    for (rl::step_t step = 0; step < 7; ++step) {
        const auto experience = MakeDeterminismExperience(step, 2);
        const auto left = measured->UpdateFromBatch(rl::StepCounts{.exp_step=step}, experience);
        const auto right = ordinary->UpdateFromBatch(rl::StepCounts{.exp_step=step}, experience);
        REQUIRE(left.size() == right.size());
        for (size_t update = 0; update < left.size(); ++update) {
            for (const auto key : {"loss", "grad_norm", "q_sa_mean", "td_mean"}) {
                const auto a = left[update]->GetScalar(key);
                const auto b = right[update]->GetScalar(key);
                REQUIRE(a.has_value() == b.has_value());
                if (a && b) CHECK((*a == *b || (std::isnan(*a) && std::isnan(*b))));
            }
            const auto value = left[update]->GetScalar("noisy_q_abs_diff");
            REQUIRE(value.has_value());
            if (std::isfinite(*value)) ++probes;
            CHECK(std::isnan(*right[update]->GetScalar("noisy_q_abs_diff")));
        }
        CHECK(measured->GetLearnStep() == ordinary->GetLearnStep());
        compare_networks(first.GetOnlineNetwork(), second.GetOnlineNetwork());
        compare_networks(first.GetTargetNetwork(), second.GetTargetNetwork());
    }
    CHECK(probes >= 2);
}

TEST_CASE("Global gradient norm and clipping include every defined Noisy sigma gradient", "[dqn][noisynet][optimizer][clip]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool fused = GENERATE(false, true);
    const auto data = MakeNoisyOptimizerTestData();
    const auto env_spec = MakeLearnerEnvSpec();
    const auto factory = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    dqn::NetworkModel reference({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, factory, false, 451);
    dqn::NetworkModel clipped({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, factory, false, 452);
    // 両更新へ同じ重み・入力・抽選列を渡し、clipの有無だけを比較する。
    {
        torch::NoGradGuard no_grad;
        for (auto& parameter : reference.GetOnlineParameters()) parameter.fill_(1.0f);
    }
    reference.GetOnlineNetwork()->CopyTo(*clipped.GetOnlineNetwork());
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.learning_rate.value = 0.1f;
    config.weight_decay.value = 0.0f;
    config.noisy_weight_decay = 0.0f;
    config.use_fused_optimizer = fused;
    dqn::TDLearner reference_learner(config, reference, nullptr, rl::BatchEnvSpec{1, 1}, env_spec,
        torch::kCPU, 453, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data),
        454);
    config.use_grad_clip = true;
    config.grad_clip_tau = 0.5f;
    dqn::TDLearner clipped_learner(config, clipped, nullptr, rl::BatchEnvSpec{1, 1}, env_spec,
        torch::kCPU, 453, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data),
        454);
    REQUIRE(reference_learner.UpdateFromBatch(rl::StepCounts{}, MakeNoisyOptimizerExperience(0, 100.0f)).empty());
    REQUIRE(clipped_learner.UpdateFromBatch(rl::StepCounts{}, MakeNoisyOptimizerExperience(0, 100.0f)).empty());
    const auto reference_results = reference_learner.UpdateFromBatch(rl::StepCounts{.exp_step=1},
        MakeNoisyOptimizerExperience(1, 100.0f));
    const auto clipped_results = clipped_learner.UpdateFromBatch(rl::StepCounts{.exp_step=1},
        MakeNoisyOptimizerExperience(1, 100.0f));
    REQUIRE(reference_results.size() == 1);
    REQUIRE(clipped_results.size() == 1);
    // 公開parameterの勾配を独立に集計し、更新結果の全体normがσを含むことを確認する。
    float squared = 0.0f;
    for (const auto& parameter : reference.GetOnlineParameters()) {
        REQUIRE(parameter.grad().defined());
        squared += parameter.grad().square().sum().item<float>();
    }
    float sigma_squared = 0.0f;
    const auto entries = reference.GetOnlineNetwork()->GetNoisyParameterEntries();
    REQUIRE(entries.size() == 2);
    for (const auto& entry : entries) {
        REQUIRE(entry.sigma.grad().defined());
        sigma_squared += entry.sigma.grad().square().sum().item<float>();
    }
    REQUIRE(sigma_squared > 0.0f);
    const float norm = std::sqrt(squared);
    REQUIRE(norm > config.grad_clip_tau);
    for (const auto& results : {reference_results, clipped_results}) {
        const auto measured_norm = results.front()->GetScalar("grad_norm");
        REQUIRE(measured_norm.has_value());
        CHECK(*measured_norm == Catch::Approx(norm).epsilon(1e-5));
    }
    // 全勾配へ同じ係数が掛かり、σを含めた実際のnormが上限へ収まることを確認する。
    const auto clipped_parameters = clipped.GetOnlineNetwork()->named_parameters();
    const float coefficient = config.grad_clip_tau / (norm + 1e-6f);
    float clipped_squared = 0.0f;
    for (const auto& entry : reference.GetOnlineNetwork()->named_parameters()) {
        REQUIRE(clipped_parameters.contains(entry.key()));
        const auto gradient = clipped_parameters[entry.key()].grad();
        REQUIRE(gradient.defined());
        CHECK(torch::allclose(gradient, entry.value().grad() * coefficient, 1e-5, 1e-6));
        clipped_squared += gradient.square().sum().item<float>();
    }
    CHECK(std::sqrt(clipped_squared) == Catch::Approx(config.grad_clip_tau).epsilon(1e-5));
}

TEST_CASE("Noisy probe compares a prepared sample against the default Head execution", "[dqn][noisynet][probe][context]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    auto data = WithDefaultForwardConfig();
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 2);
    data.Set("net.block.[Linear].noisy.enabled", true);
    data.Set("net.block.[Linear].noisy.sigma0", 0.0f);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    auto records = std::make_shared<std::vector<ForwardContextRecord>>();
    const auto env_spec = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, std::make_shared<ForwardContextRecordingHeadFactory>(records), false, 461);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.noisy_probe.probe.batch_size = 2;
    config.noisy_probe.num_draws = 3;
    config.replay_batch_size = 2;
    config.update_warmup_steps = 0;
    config.replay_ratio = 2;
    anet::ConfigData probe_data;
    probe_data.Set("probe.noisy.mode", "sample");
    probe_data.Set("probe.noisy.hold", "call");
    probe_data.Set("probe.noisy.share", "batch");
    probe_data.Set("probe.probe_test.scale", 7.0f);
    const anet::nn::NetworkForwardConfig probe_config("probe", SelectForwardConfigData(probe_data, "probe"));

    TestLearner learner(config, model, rl::BatchEnvSpec{.num_envs = 1, .num_threads = 1}, env_spec, SelectLearnerForwardResources(data), std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
    learner.EnablePlasticityForward(false);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({2});
    replay->unique_sample_enabled = true;
    replay->vector_value = 1.0f;
    learner.UseReplayBuffer(replay);
    learner.ConfigureScalarMetricSubscriptions({{.source_key="noisy_q_abs_diff", .event=rl::EventType::LEARN,
        .target=rl::EventField::UPDATE_RESULT, .interval=1, .scope=rl::RunnerScope::TRAIN}});
    const auto result = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
    REQUIRE(result->GetScalar("noisy_q_abs_diff").has_value());
    // 平均側は既定のHeadを使い、sample側だけが選択された独自設定を読む。
    CHECK(*result->GetScalar("noisy_q_abs_diff") > 0.0f);
    CHECK(records->front().key == "default");
    CHECK(records->front().state == nullptr);
    CHECK((*records)[1].key == probe_config.key);
}

TEST_CASE("Noisy optimizer serialization preserves the next update with identical settings", "[dqn][noisynet][optimizer][serialize]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool fused = GENERATE(false, true);
    const auto data = MakeNoisyOptimizerTestData();
    const auto env_spec = MakeLearnerEnvSpec();
    const auto factory = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    dqn::NetworkModel source({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, factory, false, 471);
    dqn::NetworkModel restored({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec,
        1, factory, false, 472);
    source.GetOnlineNetwork()->CopyTo(*restored.GetOnlineNetwork());
    source.GetTargetNetwork()->CopyTo(*restored.GetTargetNetwork());
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.learning_rate.value = 0.1f;
    config.weight_decay.value = 0.8f;
    config.noisy_weight_decay = 0.4f;
    config.use_fused_optimizer = fused;
    dqn::TDLearner first(config, source, nullptr, rl::BatchEnvSpec{1, 1}, env_spec,
        torch::kCPU, 473, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data),
        474);
    dqn::TDLearner second(config, restored, nullptr, rl::BatchEnvSpec{1, 1}, env_spec,
        torch::kCPU, 473, kTestAgentSeed, std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), SelectLearnerForwardResources(data),
        474);
    // 両方を同じ公開更新回数と抽選列へ進め、両groupの非ゼロmomentを作る。
    for (rl::step_t step = 0; step < 3; ++step) {
        const auto experience = MakeNoisyOptimizerExperience(step, step == 2 ? -100.0f : 100.0f);
        const auto expected = step == 0 ? 0 : 1;
        REQUIRE(first.UpdateFromBatch(rl::StepCounts{.exp_step=step}, experience).size() == expected);
        REQUIRE(second.UpdateFromBatch(rl::StepCounts{.exp_step=step}, experience).size() == expected);
    }
    REQUIRE(first.GetLearnStep() == 2);
    REQUIRE(second.GetLearnStep() == first.GetLearnStep());
    for (const auto& entry : source.GetOnlineNetwork()->GetNoisyParameterEntries()) {
        REQUIRE(entry.mean.grad().defined());
        REQUIRE(entry.sigma.grad().defined());
        CHECK(entry.mean.grad().abs().sum().item<float>() > 0.0f);
        CHECK(entry.sigma.grad().abs().sum().item<float>() > 0.0f);
    }
    // NetworkModelとLearnerの公開archive経路でparameterとoptimizerをまとめて復元する。
    std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
    anet::OutputArchive output(bytes);
    REQUIRE(source.Save(output) > 0);
    REQUIRE(first.Save(output) > 0);
    bytes.seekg(0);
    anet::InputArchive input(bytes);
    CHECK(restored.Load(input) > 0);
    CHECK(second.Load(input) > 0);
    CHECK(bytes.tellg() == static_cast<std::streamoff>(bytes.str().size()));
    // 完全なRun再開は検証しない。同一設定の次の遷移で、引き継いだstep・momentの効果を観測する。
    const auto experience = MakeNoisyOptimizerExperience(3, 100.0f);
    REQUIRE(first.UpdateFromBatch(rl::StepCounts{.exp_step=3}, experience).size() == 1);
    REQUIRE(second.UpdateFromBatch(rl::StepCounts{.exp_step=3}, experience).size() == 1);
    const auto parameters = restored.GetOnlineNetwork()->named_parameters();
    for (const auto& entry : source.GetOnlineNetwork()->named_parameters()) {
        REQUIRE(parameters.contains(entry.key()));
        CHECK(torch::equal(entry.value(), parameters[entry.key()]));
    }
}


// ======================================================
// Forward の実行設定
// ======================================================

TEST_CASE("Learner rejects missing forward resources", "[dqn][noisynet][forward-resource]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    TestNetworkModel model;
    auto config = WithDefaultLearnerForwardConfig();
    const auto purpose = GENERATE(std::string("current"), std::string("target"));
    (purpose == "current" ? config.current : config.target).nn_forward_key = "sample";
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.use_rb_prefetch = false;
    config.use_fused_optimizer = false;
    const auto construct = [&] {
        return std::make_unique<dqn::TDLearner>(config, model, nullptr,
            rl::BatchEnvSpec{.num_envs = 1, .num_threads = 1}, MakeLearnerEnvSpec(), torch::kCPU, 801, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}), dqn::LearnerForwardResources{},
            802);
    };
    CHECK_THROWS_WITH(construct(), Catch::Matchers::ContainsSubstring(purpose + ".nn_forward_key (not read from config)"));
}

TEST_CASE("Learner forward resources match selections before preparation",
    "[dqn][noisynet][forward-resource]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    TestNetworkModel model;
    auto config = WithDefaultLearnerForwardConfig();
    config.replay_capacity = 16;
    config.replay_batch_size = 2;
    config.use_rb_prefetch = false;
    config.use_fused_optimizer = false;
    const auto scenario = GENERATE(std::string("named"), std::string("default"),
        std::string("swapped"), std::string("wrong_current"), std::string("wrong_target"),
        std::string("empty_current"), std::string("empty_target"), std::string("disabled"));
    INFO(scenario);
    config.current.nn_forward_key = "current";
    config.target.nn_forward_key = "target";
    std::string current_key = "current";
    std::string target_key = "target";
    std::string mismatch;
    if (scenario == "default") {
        config.current.nn_forward_key.clear();
        config.target.nn_forward_key.clear();
        current_key.clear();
        target_key.clear();
    } else if (scenario == "swapped") {
        std::swap(current_key, target_key);
        mismatch = "current";
    } else if (scenario == "wrong_current") {
        current_key = "other";
        mismatch = "current";
    } else if (scenario == "wrong_target") {
        target_key = "other";
        mismatch = "target";
    } else if (scenario == "empty_current") {
        config.current.nn_forward_key.clear();
        mismatch = "current";
    } else if (scenario == "empty_target") {
        config.target.nn_forward_key.clear();
        mismatch = "target";
    } else if (scenario == "disabled") {
        config.enabled = false;
        current_key = "wrong";
        target_key.clear();
    }
    // 設定内容には触れず、選択キーとResourceの同一用途への対応だけを検証する。
    const auto resource = [](const std::string& key) {
        return key.empty() ? anet::nn::NetworkForwardConfig::GetDefault()
            : anet::nn::NetworkForwardConfig("catalog." + dqn::MakeNetworkForwardConfigKey(key), anet::ConfigData{});
    };
    const dqn::LearnerForwardResources resources{
        .current = resource(current_key), .target = resource(target_key)};
    const auto construct = [&] {
        return std::make_unique<dqn::TDLearner>(config, model, nullptr,
            rl::BatchEnvSpec{.num_envs = 1, .num_threads = 1}, MakeLearnerEnvSpec(), torch::kCPU, 811, kTestAgentSeed,
            std::make_shared<dqn::EpsilonGreedyActionPolicy>(dqn::ActionPolicyConfig{}),
            resources, 812);
    };
    if (mismatch.empty()) {
        CHECK_NOTHROW(construct());
    } else {
        const auto& selection = mismatch == "current" ? config.current : config.target;
        const auto& supplied = mismatch == "current" ? resources.current : resources.target;
        CHECK_THROWS_WITH(construct(),
            Catch::Matchers::ContainsSubstring(mismatch + ".nn_forward_key (not read from config)=" + selection.nn_forward_key)
            && Catch::Matchers::ContainsSubstring("supplied resource=" + supplied.key));
    }
}


// ======================================================
// 勾配ノイズの診断
// ======================================================

TEST_CASE("Gradient noise raw values belong only to subscribed update results", "[dqn][gradnoise]")
{
    REQUIRE(dqn::BatchUpdateResult{}.GetScalar("grad_noise_signal_raw").has_value());
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const auto data = MakeNoisyOptimizerTestData();
    const auto env_spec = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 920);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.replay_batch_size = 8;
    config.replay_ratio = 8;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, SelectLearnerForwardResources(data));
    learner.SetupAdamW();
    learner.EnablePolicyChurnOptimizerUpdate();
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 8 });
    learner.UseReplayBuffer(replay);
    learner.ConfigureScalarMetricSubscriptions({ { .source_key = "grad_noise_signal_raw",
        .event = rl::EventType::LEARN,
        .target = rl::EventField::UPDATE_RESULT,
        .interval = 2,
        .scope = rl::RunnerScope::TRAIN } });
    for (int step = 0; step < 3; ++step) {
        const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
        REQUIRE(results.size() == 1);
        const auto value = results.front()->GetScalar("grad_noise_signal_raw");
        REQUIRE(value.has_value());
        if (step % 2)
            CHECK(std::isnan(*value));
        else
            CHECK(std::isfinite(*value));
        CHECK_FALSE(results.front()->GetScalar("grad_noise_unknown").has_value());
    }
}

TEST_CASE("Gradient noise shares measurement points and publishes all fifteen keys at their own cadence", "[dqn][gradnoise]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const auto data = MakeNoisyOptimizerTestData();
    const auto env_spec = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 921);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.replay_batch_size = 8;
    config.replay_ratio = 8;
    config.final_feature_branch_key = "feature";
    config.grad_noise.num_micro_batches = 2;
    config.grad_noise.ema_alpha = 1;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, SelectLearnerForwardResources(data));
    learner.SetupAdamW();
    learner.EnablePolicyChurnOptimizerUpdate();
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 8 });
    learner.UseReplayBuffer(replay);
    const std::vector<std::string> keys{ "grad_noise_scale_adam", "grad_noise_scale_adam_feature", "grad_noise_scale_adam_readout",
        "grad_noise_ratio_adam", "grad_noise_scale", "grad_noise_signal_adam", "grad_noise_variance_adam", "grad_noise_signal_adam_raw",
        "grad_noise_variance_adam_raw", "grad_noise_signal_raw", "grad_noise_variance_raw", "grad_noise_signal_adam_feature_raw",
        "grad_noise_variance_adam_feature_raw", "grad_noise_signal_adam_readout_raw", "grad_noise_variance_adam_readout_raw" };
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (const auto& key : keys)
        subscriptions.push_back({ .source_key = key,
            .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT,
            .interval = key == "grad_noise_signal_raw" ? 2 : 1,
            .scope = rl::RunnerScope::TRAIN });
    learner.ConfigureScalarMetricSubscriptions(subscriptions);
    for (int step = 0; step < 4; ++step) {
        const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
        REQUIRE(results.size() == 1);
        for (size_t i = 0; i < keys.size(); ++i) {
            CAPTURE(step, keys[i]);
            const auto value = results.front()->GetScalar(keys[i]);
            REQUIRE(value.has_value());
            if ((step == 0 && i != 4 && i != 9 && i != 10) || (step % 2 && i == 9))
                CHECK(std::isnan(*value));
            else
                CHECK(std::isfinite(*value));
        }
        if (step > 0) {
            const auto value = [&](const char* key) { return *results.front()->GetScalar(key); };
            CHECK(value("grad_noise_signal_adam_raw") ==
                  Catch::Approx(value("grad_noise_signal_adam_feature_raw") + value("grad_noise_signal_adam_readout_raw")).margin(1e-4));
            CHECK(value("grad_noise_ratio_adam") == Catch::Approx(value("grad_noise_scale_adam") / 8));
        }
    }
}

TEST_CASE("Gradient noise and Q diagnostics are noninterfering through TD QR IQN FP32 and CUDA BF16 updates", "[dqn][gradnoise][noninterference][rfd0232]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(std::string("none"), std::string("qr"), std::string("iqn"));
    const bool dueling = true;
    const bool fused = GENERATE(false, true);
    const bool bf16 = GENERATE(false, true);
    if (bf16 && !torch::cuda::is_available()) SKIP("CUDA BF16 unavailable");
    const torch::Device device = bf16 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    const auto munch = GENERATE(std::string("disabled"), std::string("online_reuse"));
    CAPTURE(mode, dueling, munch, bf16, fused);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.quantile_mode", mode);
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.mode", "sample");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.hold", "call");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.share", "batch");
    data.Set("DefaultDQNAgent.learner.current.nn_forward_key", "sample");
    data.Set("DefaultDQNAgent.learner.target.nn_forward_key", "sample");
    data.Set("net.block.[Feature].type", "Linear");
    data.Set("net.block.[Feature].linear.out_features", 4);
    data.Set("net.block.[Feature].weight_norm.mode", "spectral");
    data.Set("net.block.[Feature].noisy.enabled", true);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Feature");
    data.Set("net.body.output.[features]", "feature");
    auto specs = MakeLearnerEnvSpec().state_spec.obs_spec;
    if (mode == "iqn") {
        data.Set("net.block.[Cos].type", "CosineEmbedding");
        data.Set("net.block.[Cos].cos.num_basis", 4);
        data.Set("net.block.[Tau].type", "Linear");
        data.Set("net.block.[Tau].linear.out_features", 4);
        data.Set("net.branch.[tau].bind", anet::rl::dqn::kKey_Taus);
        data.Set("net.branch.[tau].structure", "Cos > Tau");
        data.Set("net.branch.[fusion].bind", "feature * tau");
        data.Set("net.body.output.[features]", "fusion");
        specs[anet::rl::dqn::kKey_Taus] = anet::TensorSpec{ .type = anet::SpaceType::Vector, .shape = { 4 }, .dtype = torch::kFloat32 };
    }
    anet::ConfigData projection;
    projection.Set("noisy.enabled", true);
    std::shared_ptr<anet::nn::NetworkHeadFactory> factory;
    const anet::nn::WeightInitConfig init{};
    if (mode == "none") {
        if (dueling)
            factory = std::make_shared<dqn::DuelingHeadFactory>(2, init, projection);
        else
            factory = std::make_shared<dqn::LinearHeadFactory>(2, init, projection);
    } else if (mode == "qr") {
        if (dueling)
            factory = std::make_shared<dqn::QuantileDuelingHeadFactory>(2, 5, init, projection);
        else
            factory = std::make_shared<dqn::QuantileHeadFactory>(2, 5, init, projection);
    } else {
        if (dueling)
            factory = std::make_shared<dqn::IQNDuelingHeadFactory>(2, init, projection);
        else
            factory = std::make_shared<dqn::IQNHeadFactory>(2, init, projection);
    }
    dqn::NetworkModelConfig model_config{};
    model_config.hard_update_interval = 2;
    torch::manual_seed(441);
    dqn::NetworkModel first(model_config, device, anet::nn::NetworkConfig(data), specs, 2, factory, mode != "none", 441);
    torch::manual_seed(441);
    dqn::NetworkModel second(model_config, device, anet::nn::NetworkConfig(data), specs, 2, factory, mode != "none", 441);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.quantile_mode = mode;
    config.num_quantiles = 5;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 4;
    config.final_feature_branch_key = "feature";
    config.noisy_probe.probe.batch_size = 2;
    config.noisy_probe.num_draws = 3;
    config.noisy_probe.iqn.num_taus = 4;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.per.enabled = true;
    const auto normalization = GENERATE("max", "mean", "none");
    CAPTURE(normalization);
    config.per.is_weight_norm_mode = normalization;
    config.use_fused_optimizer = fused;
    config.use_amp = bf16;
    config.use_amp_bf16 = bf16;
    config.grad_noise.num_micro_batches = 2;
    config.use_n_step = false;
    config.use_rb_prefetch = false;
    config.use_grad_clip = true;
    config.grad_clip_tau = 0.7f;
    config.noisy_weight_decay = 0.1f;
    config.munchausen.enabled = munch != "disabled";
    config.munchausen.log_policy_mode = munch == "disabled" ? "target" : munch;
    config.use_double_dqn = !config.munchausen.enabled;
    auto env_spec = MakeLearnerEnvSpec();
    env_spec.action_spec.value_labels = { "a0", "a1" };
    anet::ConfigData probe_data;
    probe_data.Set("probe.noisy.mode", "sample");
    probe_data.Set("probe.noisy.hold", "call");
    probe_data.Set("probe.noisy.share", "batch");
    const anet::nn::NetworkForwardConfig probe_config("probe", SelectForwardConfigData(probe_data, "probe"));

    auto make_learner = [&](dqn::NetworkModel& model) -> std::unique_ptr<dqn::Learner> {
        dqn::ActionPolicyConfig policy_config;
        policy_config.quantile_mode = mode;
        policy_config.tau_rule.num_taus = 4;
        auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy_config);
        if (mode == "none")
            return std::make_unique<dqn::TDLearner>(config, model, nullptr, rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, device, 442, kTestAgentSeed, policy,
                SelectLearnerForwardResources(data), 443, std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
        if (mode == "qr")
            return std::make_unique<dqn::QRLearner>(config, model, nullptr, rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, device, 442, kTestAgentSeed, policy,
                SelectLearnerForwardResources(data), 443, std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
        return std::make_unique<dqn::IQNLearner>(config, model, nullptr, rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, device, 442, kTestAgentSeed, policy,
            SelectLearnerForwardResources(data), 443, std::make_shared<const anet::nn::NetworkForwardConfig>(probe_config));
    };
    auto measured = make_learner(first);
    auto ordinary = make_learner(second);
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (const auto key : dqn::kGradientNoiseMetricKeys) {
        subscriptions.push_back({ .source_key = key,
            .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT,
            .interval = 1,
            .scope = rl::RunnerScope::TRAIN });
    }
    subscriptions.push_back(MakeUpdateSubscription(kUpdateNorm));
    subscriptions.push_back(MakeUpdateSubscription(kUpdateRatio));
    measured->ConfigureScalarMetricSubscriptions(subscriptions);
    ordinary->ConfigureScalarMetricSubscriptions({});
    auto compare_networks = [](const auto& lhs, const auto& rhs) {
        const auto other_parameters = rhs->named_parameters();
        for (const auto& entry : lhs->named_parameters()) {
            CAPTURE(entry.key());
            CHECK(torch::equal(entry.value(), other_parameters[entry.key()]));
            if (entry.value().grad().defined()) CHECK(torch::equal(entry.value().grad(), other_parameters[entry.key()].grad()));
        }
        const auto other_buffers = rhs->named_buffers();
        for (const auto& entry : lhs->named_buffers())
            CHECK(torch::equal(entry.value(), other_buffers[entry.key()]));
    };
    const auto snapshot_optimizer = [](dqn::Learner& learner, dqn::NetworkModel& model) {
        std::unordered_set<const c10::TensorImpl*> sigma;
        for (const auto& entry : model.GetOnlineNetwork()->GetNoisyParameterEntries())
            sigma.insert(entry.sigma.unsafeGetTensorImpl());
        std::vector<torch::Tensor> ordinary, noisy;
        for (const auto& parameter : model.GetOnlineParameters())
            (sigma.contains(parameter.unsafeGetTensorImpl()) ? noisy : ordinary).push_back(parameter);
        std::vector<torch::optim::OptimizerParamGroup> groups;
        groups.emplace_back(ordinary);
        groups.emplace_back(noisy);
        auto optimizer = std::make_unique<torch::optim::AdamW>(groups, torch::optim::AdamWOptions(0.001));
        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        anet::OutputArchive output(stream);
        learner.Save(output);
        stream.seekg(0);
        anet::InputArchive input(stream);
        input.ReadTorchObject(*optimizer);
        return optimizer;
    };
    compare_networks(first.GetOnlineNetwork(), second.GetOnlineNetwork());
    compare_networks(first.GetTargetNetwork(), second.GetTargetNetwork());
    size_t probes = 0;
    for (rl::step_t step = 0; step < 7; ++step) {
        const auto experience = MakeDeterminismExperience(step, 2);
        const auto before = SnapshotOnlineQ(first);
        const auto left = measured->UpdateFromBatch(rl::StepCounts{ .exp_step = step }, experience);
        const auto right = ordinary->UpdateFromBatch(rl::StepCounts{ .exp_step = step }, experience);
        REQUIRE(left.size() == right.size());
        REQUIRE(left.size() <= 1);
        if (!left.empty()) CheckOnlineUpdate(*left.front(), before, first);
        for (size_t update = 0; update < left.size(); ++update) {
            for (const auto key : { "loss", "grad_norm", "q_sa_mean", "td_mean" }) {
                const auto a = left[update]->GetScalar(key);
                const auto b = right[update]->GetScalar(key);
                REQUIRE(a.has_value() == b.has_value());
                if (a && b) CHECK((*a == *b || (std::isnan(*a) && std::isnan(*b))));
            }
            const auto value = left[update]->GetScalar("grad_noise_signal_raw");
            REQUIRE(value.has_value());
            if (std::isfinite(*value)) ++probes;
            CHECK(std::isnan(*right[update]->GetScalar("grad_noise_signal_raw")));
        }
        CHECK(torch::equal(measured->GetRandomGenerator()->GetTorchGenerator(device).get_state(),
            ordinary->GetRandomGenerator()->GetTorchGenerator(device).get_state()));
        CHECK(measured->GetRandomGenerator()->RandUint64() == ordinary->GetRandomGenerator()->RandUint64());
        const auto left_optimizer = snapshot_optimizer(*measured, first);
        const auto right_optimizer = snapshot_optimizer(*ordinary, second);
        REQUIRE(left_optimizer->state().size() == right_optimizer->state().size());
        for (size_t group = 0; group < left_optimizer->param_groups().size(); ++group) {
            const auto& left_parameters = left_optimizer->param_groups()[group].params();
            const auto& right_parameters = right_optimizer->param_groups()[group].params();
            for (size_t i = 0; i < left_parameters.size(); ++i) {
                const auto left_state = left_optimizer->state().find(left_parameters[i].unsafeGetTensorImpl());
                const auto right_state = right_optimizer->state().find(right_parameters[i].unsafeGetTensorImpl());
                REQUIRE((left_state == left_optimizer->state().end()) == (right_state == right_optimizer->state().end()));
                if (left_state == left_optimizer->state().end()) continue;
                const auto& a = static_cast<const torch::optim::AdamWParamState&>(*left_state->second);
                const auto& b = static_cast<const torch::optim::AdamWParamState&>(*right_state->second);
                CHECK(a.step() == b.step());
                CHECK(torch::equal(a.exp_avg(), b.exp_avg()));
                CHECK(torch::equal(a.exp_avg_sq(), b.exp_avg_sq()));
            }
        }
        CHECK(measured->GetLearnStep() == ordinary->GetLearnStep());
        compare_networks(first.GetOnlineNetwork(), second.GetOnlineNetwork());
        compare_networks(first.GetTargetNetwork(), second.GetTargetNetwork());
    }
    CHECK(probes >= 2);
}

TEST_CASE("Gradient noise EMA follows the union once including simultaneous firing", "[dqn][gradnoise][cadence]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const auto data = MakeNoisyOptimizerTestData();
    const auto env_spec = MakeLearnerEnvSpec();
    const auto factory = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    dqn::NetworkModel measured_model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec, 1, factory, false, 930);
    dqn::NetworkModel reference_model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec, 1, factory, false, 930);
    measured_model.GetOnlineNetwork()->CopyTo(*reference_model.GetOnlineNetwork());
    measured_model.GetTargetNetwork()->CopyTo(*reference_model.GetTargetNetwork());
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.replay_batch_size = 8;
    config.replay_ratio = 8;
    config.grad_noise.num_micro_batches = 2;
    config.grad_noise.ema_alpha = 0.5;
    TestLearner measured(config, measured_model, rl::BatchEnvSpec{ 1, 1 }, env_spec, SelectLearnerForwardResources(data));
    TestLearner reference(config, reference_model, rl::BatchEnvSpec{ 1, 1 }, env_spec, SelectLearnerForwardResources(data));
    auto measured_replay = std::make_shared<RecordingReplayBuffer>();
    auto reference_replay = std::make_shared<RecordingReplayBuffer>();
    for (const auto& replay : { measured_replay, reference_replay })
        replay->SetSizeValues({ 8 });
    measured.UseReplayBuffer(measured_replay);
    reference.UseReplayBuffer(reference_replay);
    measured.SetupAdamW();
    reference.SetupAdamW();
    measured.EnablePolicyChurnOptimizerUpdate();
    reference.EnablePolicyChurnOptimizerUpdate();
    const auto subscription = [](const char* key, int interval) {
        return rl::ScalarMetricSubscription{ .source_key = key,
            .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT,
            .interval = interval,
            .scope = rl::RunnerScope::TRAIN };
    };
    measured.ConfigureScalarMetricSubscriptions(
        { subscription("grad_noise_signal_adam", 3), subscription("grad_noise_signal_adam_raw", 2) });
    reference.ConfigureScalarMetricSubscriptions(
        { subscription("grad_noise_signal_adam_raw", 1), subscription("grad_noise_variance_adam_raw", 1) });
    anet::EmaFilter<double> expected(0.5);
    for (int step = 0; step < 8; ++step) {
        measured_replay->vector_value = reference_replay->vector_value = static_cast<float>(step + 1);
        const auto actual = measured.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
        const auto dense = reference.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
        const auto raw = *dense->GetScalar("grad_noise_signal_adam_raw");
        if ((step % 2 == 0 || step % 3 == 0) && std::isfinite(raw)) expected.Update(raw);
        const auto smooth = *actual->GetScalar("grad_noise_signal_adam");
        if (step % 3 == 0 && expected.IsInitialized())
            CHECK(smooth == Catch::Approx(expected.Value()).epsilon(1e-5));
        else
            CHECK(std::isnan(smooth));
        CHECK(std::isnan(*actual->GetScalar("grad_noise_signal_adam_raw")) == (step == 0 || step % 2 != 0));
    }
}

TEST_CASE("Gradient noise publishes NaN scales for a nonpositive smoothed signal", "[dqn][gradnoise]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const bool cancel_micro_batches = GENERATE(true, false);
    CAPTURE(cancel_micro_batches);
    const auto data = MakeNoisyOptimizerTestData();
    const auto env_spec = MakeLearnerEnvSpec();
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), env_spec.state_spec.obs_spec, 1,
        std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{}), false, 931);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.replay_batch_size = 8;
    config.replay_ratio = 8;
    config.grad_noise.num_micro_batches = 2;
    config.grad_noise.ema_alpha = 1;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, env_spec, SelectLearnerForwardResources(data));
    learner.SetupAdamW();
    learner.EnablePolicyChurnOptimizerUpdate();
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 8 });
    learner.UseReplayBuffer(replay);
    // 同一観測の勾配を小batch間で相殺し、全行同符号の対照と区別する。
    auto scale = torch::ones({ 8 });
    if (cancel_micro_batches) scale.narrow(0, 4, 4).fill_(-1);
    learner.SetOptimizerElementLossScale(scale);
    std::vector<rl::ScalarMetricSubscription> subscriptions;
    for (const auto* key : { "grad_noise_scale", "grad_noise_signal_raw", "grad_noise_variance_raw", "grad_noise_scale_adam",
             "grad_noise_ratio_adam", "grad_noise_signal_adam", "grad_noise_variance_adam" }) {
        subscriptions.push_back({ .source_key = key,
            .event = rl::EventType::LEARN,
            .target = rl::EventField::UPDATE_RESULT,
            .interval = 1,
            .scope = rl::RunnerScope::TRAIN });
    }
    learner.ConfigureScalarMetricSubscriptions(subscriptions);
    // 初回更新でAdam stateを形成し、以後は公開されたraw・EMA・scaleを一緒に確認する。
    for (int step = 0; step < 3; ++step) {
        const auto results = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{});
        REQUIRE(results.size() == 1);
        const auto value = [&](const char* key) {
            const auto scalar = results.front()->GetScalar(key);
            REQUIRE(scalar.has_value());
            return *scalar;
        };
        const auto signal = value("grad_noise_signal_raw");
        const auto variance = value("grad_noise_variance_raw");
        REQUIRE(std::isfinite(signal));
        REQUIRE(std::isfinite(variance));
        if (cancel_micro_batches) {
            CHECK(signal < 0);
            CHECK(variance > 0);
            CHECK(variance == Catch::Approx(-8 * signal));
            CHECK(std::isnan(value("grad_noise_scale")));
        } else {
            CHECK(signal > 0);
            CHECK(std::isfinite(value("grad_noise_scale")));
        }
        if (step == 0) continue;
        REQUIRE(std::isfinite(value("grad_noise_signal_adam")));
        REQUIRE(std::isfinite(value("grad_noise_variance_adam")));
        if (cancel_micro_batches) {
            CHECK(value("grad_noise_signal_adam") <= 0);
            CHECK(std::isnan(value("grad_noise_scale_adam")));
            CHECK(std::isnan(value("grad_noise_ratio_adam")));
        } else {
            CHECK(value("grad_noise_signal_adam") > 0);
            CHECK(std::isfinite(value("grad_noise_scale_adam")));
            CHECK(std::isfinite(value("grad_noise_ratio_adam")));
        }
    }
}


// ======================================================
// Attention の診断
// ======================================================

TEST_CASE("Attention update results expose indexed sparse values", "[dqn][attention][rfd0093]")
{
    dqn::BatchUpdateResult result;
    REQUIRE(result.GetScalar("attention_entropy.[0]").has_value());
    CHECK(std::isnan(*result.GetScalar("attention_entropy.[0]")));
    result.attention_entropy = torch::tensor({ 0.25f, 0.75f });
    CHECK(*result.GetScalar("attention_entropy.[0]") == 0.25f);
    CHECK(*result.GetScalar("attention_entropy.[1]") == 0.75f);
    CHECK_FALSE(result.GetScalar("unknown_attention").has_value());
    for (const auto& key : { "attention_entropy.[-1]", "attention_entropy.[x]", "attention_entropy.[1.5]", "attention_entropy.[]", "attention_entropy.[9223372036854775808]" }) {
        CHECK_THROWS_WITH(result.GetScalar(key), Catch::Matchers::ContainsSubstring(key));
    }
}

TEST_CASE("Attention probe uses the union of subscription intervals and returns pre-update values", "[dqn][attention][rfd0093]")
{
    auto online = MakeAttentionProbeTestNetwork(), target = MakeAttentionProbeTestNetwork();
    online->CopyTo(*target);
    AttentionProbeTestNetworkModel model(online, target);
    auto config = WithDefaultLearnerForwardConfig();
    config.final_feature_branch_key = "feature"; config.attention_entropy.probe.batch_size = 2;
    config.replay_batch_size = 2; config.update_warmup_steps = 0; config.update_interval = 1; config.replay_ratio = 2;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
    learner.EnablePlasticityForward(false);
    learner.MutateOnlineParametersDuringUpdate(0.1f);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 2 }); replay->unique_sample_enabled = true; replay->vector_value = 1;
    learner.UseReplayBuffer(replay);
    learner.ConfigureScalarMetricSubscriptions({ AttentionSubscription(0, 3), AttentionSubscription(3, 2) });
    int due_count = 0;
    std::shared_ptr<const rl::BatchUpdateResult> first;
    float first_value = 0;
    for (int step = 0; step < 6; ++step) {
        // 同じ観測と更新前の重みで独立にprobeの期待値を採る。
        torch::Tensor expected;
        {
            torch::NoGradGuard no_grad;
            anet::TrainingModeGuard guard(*online, false);
            const auto prefix = std::string(anet::nn::kTransformerEncoderAttentionEntropyCaptureKey) + "/";
            anet::ForwardCapture capture({ prefix });
            online->ForwardUpTo(anet::TensorDict{ { kVectorKey, torch::ones({ 2, 2 }) } }, "feature", &capture);
            const auto entries = capture.GetAll(prefix);
            expected = torch::cat({ entries[0].second, entries[1].second });
        }
        const auto result = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
        const bool due = step % 3 == 0 || step % 2 == 0;
        if (due) {
            ++due_count;
            CHECK(*result->GetScalar("attention_entropy.[0]") == Catch::Approx(expected[0].item<float>()).margin(1e-6));
            CHECK(*result->GetScalar("attention_entropy.[3]") == Catch::Approx(expected[3].item<float>()).margin(1e-6));
        } else CHECK(std::isnan(*result->GetScalar("attention_entropy.[0]")));
        CHECK(replay->unique_sample_count == due_count);
        if (step == 0) { first = result; first_value = *result->GetScalar("attention_entropy.[0]"); }
    }
    CHECK(*first->GetScalar("attention_entropy.[0]") == first_value);
    replay->unique_sample_enabled = false;
    const auto missing = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
    CHECK(std::isnan(*missing->GetScalar("attention_entropy.[0]")));
    const auto samples = replay->unique_sample_count;
    learner.ConfigureScalarMetricSubscriptions({});
    const auto inactive = learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}).front();
    CHECK(std::isnan(*inactive->GetScalar("attention_entropy.[0]")));
    CHECK(replay->unique_sample_count == samples);
}

TEST_CASE("Attention subscriptions reject malformed indices and unavailable layers at the intended boundary", "[dqn][attention][rfd0093][validation]")
{
    const bool transformer = GENERATE(false, true);
    auto online = MakeAttentionProbeTestNetwork(transformer), target = MakeAttentionProbeTestNetwork(transformer);
    AttentionProbeTestNetworkModel model(online, target);
    auto config = WithDefaultLearnerForwardConfig();
    config.final_feature_branch_key = "feature"; config.attention_entropy.probe.batch_size = 2;
    config.replay_batch_size = 2; config.update_warmup_steps = 0; config.update_interval = 1; config.replay_ratio = 2;
    TestLearner learner(config, model, rl::BatchEnvSpec{ 1, 1 }, MakeLearnerEnvSpec(), dqn::LearnerForwardResources{});
    learner.EnablePlasticityForward(false);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({ 2 }); replay->unique_sample_enabled = true;
    learner.UseReplayBuffer(replay);
    auto invalid = AttentionSubscription(0); invalid.source_key = "attention_entropy.[-1]";
    CHECK_THROWS_WITH(learner.ConfigureScalarMetricSubscriptions({ invalid }), Catch::Matchers::ContainsSubstring(invalid.source_key));
    CHECK_NOTHROW(learner.ConfigureScalarMetricSubscriptions({ AttentionSubscription(4) }));
    CHECK(replay->unique_sample_count == 0);
    const bool training_before = online->is_training();
    std::map<std::string, torch::Tensor> buffers_before;
    for (const auto& entry : online->named_buffers()) buffers_before.emplace(entry.key(), entry.value().clone());
    CHECK_THROWS_WITH(learner.UpdateFromBatch(rl::StepCounts{}, rl::BatchExperience{}),
        Catch::Matchers::ContainsSubstring(transformer ? "layer_count=4" : "unfulfilled"));
    CHECK(online->is_training() == training_before);
    for (const auto& entry : online->named_buffers()) CHECK(torch::equal(entry.value(), buffers_before.at(entry.key())));
}

TEST_CASE("Attention probe preserves TD QR IQN learning RNG and spectral buffers", "[dqn][attention][rfd0093][determinism]")
{
    ScopedNoopMetricsLogger metrics_logger;
    anet::test::RegisterStandardNetworkModules();
    const auto mode = GENERATE(std::string("none"), std::string("qr"), std::string("iqn"));
    const bool dueling = true;
    const bool cuda = GENERATE(false, true);
    if (cuda && !torch::cuda::is_available()) SKIP("CUDA unavailable; attention BF16 acceptance remains unverified");
    const torch::Device device(cuda ? torch::kCUDA : torch::kCPU);
    const auto munch = GENERATE(std::string("disabled"), std::string("target"), std::string("online"), std::string("online_reuse"));
    CAPTURE(mode, dueling, munch);
    auto data = WithDefaultForwardConfig();
    data.Set("DefaultDQNAgent.quantile_mode", mode);
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.mode", "sample");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.hold", "call");
    data.Set("DefaultDQNAgent.nn_forward.[sample].noisy.share", "sample");
    data.Set("DefaultDQNAgent.learner.current.nn_forward_key", "sample");
    data.Set("DefaultDQNAgent.learner.target.nn_forward_key", "sample");
    data.Set("net.block.[Feature].type", "Linear");
    data.Set("net.block.[Feature].linear.out_features", 4);
    data.Set("net.block.[Feature].weight_norm.mode", "spectral");
    data.Set("net.block.[Feature].noisy.enabled", true);
    data.Set("net.branch.[feature].bind", kVectorKey);
    data.Set("net.branch.[feature].structure", "Feature > Tokens > TF > Flatten");
    data.Set("net.block.[Tokens].type", "Reshape"); data.Set("net.block.[Tokens].reshape.dims", "2 2");
    data.Set("net.block.[TF].type", "TransformerEncoder");
    data.Set("net.block.[TF].tf.d_model", 2); data.Set("net.block.[TF].tf.nhead", 1);
    data.Set("net.block.[TF].tf.num_layers", 2); data.Set("net.block.[TF].tf.dim_feedforward", 4);
    data.Set("net.block.[TF].tf.hidden_dropout_rate", 0.1);
    data.Set("net.block.[TF].weight_norm.mode", "spectral");
    data.Set("net.block.[Flatten].type", "Flatten");
    data.Set("net.body.output.[features]", "feature");
    auto specs = MakeLearnerEnvSpec().state_spec.obs_spec;
    if (mode == "iqn") {
        data.Set("net.block.[Cos].type", "CosineEmbedding");
        data.Set("net.block.[Cos].cos.num_basis", 4);
        data.Set("net.block.[Tau].type", "Linear");
        data.Set("net.block.[Tau].linear.out_features", 4);
        data.Set("net.branch.[tau].bind", anet::rl::dqn::kKey_Taus);
        data.Set("net.branch.[tau].structure", "Cos > Tau");
        data.Set("net.branch.[fusion].bind", "feature * tau");
        data.Set("net.body.output.[features]", "fusion");
        specs[anet::rl::dqn::kKey_Taus] = anet::TensorSpec{.type=anet::SpaceType::Vector, .shape={4}, .dtype=torch::kFloat32};
    }
    anet::ConfigData projection;
    projection.Set("noisy.enabled", true);
    std::shared_ptr<anet::nn::NetworkHeadFactory> factory;
    const anet::nn::WeightInitConfig init{};
    if (mode == "none") {
        if (dueling) factory = std::make_shared<dqn::DuelingHeadFactory>(2, init, projection);
        else factory = std::make_shared<dqn::LinearHeadFactory>(2, init, projection);
    } else if (mode == "qr") {
        if (dueling) factory = std::make_shared<dqn::QuantileDuelingHeadFactory>(2, 5, init, projection);
        else factory = std::make_shared<dqn::QuantileHeadFactory>(2, 5, init, projection);
    } else {
        if (dueling) factory = std::make_shared<dqn::IQNDuelingHeadFactory>(2, init, projection);
        else factory = std::make_shared<dqn::IQNHeadFactory>(2, init, projection);
    }
    dqn::NetworkModelConfig model_config{};
    model_config.hard_update_interval = 2;
    torch::manual_seed(441);
    dqn::NetworkModel first(model_config, device, anet::nn::NetworkConfig(data), specs, 2, factory, mode != "none", 441);
    torch::manual_seed(441);
    dqn::NetworkModel second(model_config, device, anet::nn::NetworkConfig(data), specs, 2, factory, mode != "none", 441);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.quantile_mode = mode;
    config.num_quantiles = 5;
    config.iqn.current_taus.num_taus = 4;
    config.iqn.target_taus.num_taus = 4;
    config.final_feature_branch_key = "feature";
    config.attention_entropy.probe.batch_size = 2;
    config.replay_batch_size = 2;
    config.replay_capacity = 32;
    config.update_warmup_steps = 0;
    config.update_interval = 1;
    config.per.enabled = true;
    config.use_n_step = false;
    config.use_rb_prefetch = false;
    config.use_fused_optimizer = false;
    config.use_amp = cuda;
    config.use_amp_bf16 = true;
    config.use_grad_clip = true;
    config.grad_clip_tau = 0.7f;
    config.noisy_weight_decay = 0.1f;
    config.munchausen.enabled = munch != "disabled";
    config.munchausen.log_policy_mode = munch == "disabled" ? "target" : munch;
    config.use_double_dqn = !config.munchausen.enabled;
    auto env_spec = MakeLearnerEnvSpec();
    env_spec.action_spec.value_labels = {"a0", "a1"};
    env_spec.state_spec.obs_spec.at(kVectorKey).scale = anet::ValueScale::Unscaled;
    anet::ConfigData perception_data;
    perception_data.Set("perception.structure", "norm");
    perception_data.Set("perception.block.[norm].type", "Normalize");
    perception_data.Set("perception.block.[norm].running.use_robust_update", false);
    const anet::ForwarderBuilder builder(perception_data, "perception", 441);
    const auto intake = builder.BuildForwarder(rl::MakeFrameWithStatsUpdateRequest(), env_spec.state_spec.obs_spec);
    intake->Forward(anet::TensorDict{ { kVectorKey, torch::ones({ 2, 2 }, torch::TensorOptions().device(device)) } });
    const auto count_before = builder.GetScalar(rl::ObservationNormalizer::kKeyCount);
    auto perception_specs = env_spec.state_spec.obs_spec;
    perception_specs.at(kVectorKey).scale = anet::ValueScale::Scaled;
    const dqn::LearnerPerceptionSetup sample_perception{.builder = builder, .frame_specs = env_spec.state_spec.obs_spec,
        .expected_specs = perception_specs};
    REQUIRE(count_before.has_value());
    auto make_learner = [&](dqn::NetworkModel& model) -> std::unique_ptr<dqn::Learner> {
        dqn::ActionPolicyConfig policy_config;
        policy_config.quantile_mode = mode;
        policy_config.tau_rule.num_taus = 4;
        auto policy = std::make_shared<dqn::EpsilonGreedyActionPolicy>(policy_config);
        if (mode == kNoneMode) return std::make_unique<dqn::TDLearner>(config, model, &sample_perception,
            rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, device, 442, kTestAgentSeed, policy, SelectLearnerForwardResources(data), 443);
        if (mode == "qr") return std::make_unique<dqn::QRLearner>(config, model, &sample_perception,
            rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, device, 442, kTestAgentSeed, policy, SelectLearnerForwardResources(data), 443);
        return std::make_unique<dqn::IQNLearner>(config, model, &sample_perception,
            rl::BatchEnvSpec{.num_envs = 2, .num_threads = 1}, env_spec, device, 442, kTestAgentSeed, policy, SelectLearnerForwardResources(data), 443);
    };
    auto measured = make_learner(first);
    auto ordinary = make_learner(second);
    measured->ConfigureScalarMetricSubscriptions({ AttentionSubscription(0), AttentionSubscription(1) });
    ordinary->ConfigureScalarMetricSubscriptions({});
    auto compare_networks = [](const auto& lhs, const auto& rhs) {
        const auto other_parameters = rhs->named_parameters();
        for (const auto& entry : lhs->named_parameters()) {
            CAPTURE(entry.key());
            CHECK(torch::equal(entry.value(), other_parameters[entry.key()]));
            if (entry.value().grad().defined()) CHECK(torch::equal(entry.value().grad(), other_parameters[entry.key()].grad()));
        }
        const auto other_buffers = rhs->named_buffers();
        for (const auto& entry : lhs->named_buffers()) CHECK(torch::equal(entry.value(), other_buffers[entry.key()]));
    };
    compare_networks(first.GetOnlineNetwork(), second.GetOnlineNetwork());
    compare_networks(first.GetTargetNetwork(), second.GetTargetNetwork());
    size_t probes = 0;
    for (rl::step_t step = 0; step < 20; ++step) {
        const auto experience = MakeDeterminismExperience(step, 2);
        torch::manual_seed(930500 + step);
        const auto left = measured->UpdateFromBatch(rl::StepCounts{.exp_step=step}, experience);
        torch::manual_seed(930500 + step);
        const auto right = ordinary->UpdateFromBatch(rl::StepCounts{.exp_step=step}, experience);
        REQUIRE(left.size() == right.size());
        for (size_t update = 0; update < left.size(); ++update) {
            for (const auto key : {"loss", "grad_norm", "q_sa_mean", "td_mean"}) {
                const auto a = left[update]->GetScalar(key);
                const auto b = right[update]->GetScalar(key);
                REQUIRE(a.has_value() == b.has_value());
                if (a && b) CHECK((*a == *b || (std::isnan(*a) && std::isnan(*b))));
            }
            const auto value = left[update]->GetScalar("attention_entropy.[0]");
            REQUIRE(value.has_value());
            if (std::isfinite(*value)) ++probes;
            CHECK(std::isnan(*right[update]->GetScalar("attention_entropy.[0]")));
        }
        CHECK(measured->GetLearnStep() == ordinary->GetLearnStep());
        CHECK(builder.GetScalar(rl::ObservationNormalizer::kKeyCount) == count_before);
        CHECK(torch::equal(measured->GetRandomGenerator()->GetTorchGenerator(device).get_state(),
            ordinary->GetRandomGenerator()->GetTorchGenerator(device).get_state()));
        CHECK(measured->GetRandomGenerator()->RandUint64() == ordinary->GetRandomGenerator()->RandUint64());
        CHECK(first.GetOnlineNetwork()->is_training() == second.GetOnlineNetwork()->is_training());
        const auto left_eviction = measured->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
        const auto right_eviction = ordinary->GetScalar(rl::ReplayBuffer::PER_LAST_EVICTED_NEVER_SAMPLED_RATIO);
        REQUIRE(left_eviction.has_value() == right_eviction.has_value());
        if (left_eviction) CHECK((*left_eviction == *right_eviction || (std::isnan(*left_eviction) && std::isnan(*right_eviction))));
        compare_networks(first.GetOnlineNetwork(), second.GetOnlineNetwork());
        compare_networks(first.GetTargetNetwork(), second.GetTargetNetwork());
    }
    CHECK(probes >= 2);
}


// ======================================================
// 学習スケジュールと設定検証
// ======================================================

TEST_CASE("RFD0101 learner evaluates learning rate before warmup and switches phases", "[rfd0101][dqn]")
{
    anet::ConfigData data;
    data.Set("DefaultDQNAgent.nn_forward.[mean].noisy.mode", "mu_only");
    data.Set("DefaultDQNAgent.learner.current.nn_forward_key", "mean");
    data.Set("DefaultDQNAgent.learner.target.nn_forward_key", "mean");
    data.Set("DefaultDQNAgent.learner.enabled", false);
    data.Set("DefaultDQNAgent.learner.learning_rate.type", "phased");
    data.Set("DefaultDQNAgent.learner.learning_rate.phases", "high low");
    data.Set("DefaultDQNAgent.learner.learning_rate.phase.[high].value", 0.002f);
    data.Set("DefaultDQNAgent.learner.learning_rate.phase.[high].steps", 8);
    data.Set("DefaultDQNAgent.learner.learning_rate.phase.[low].value", 0.0002f);
    data.Set("DefaultDQNAgent.learner.learning_rate.phase.[low].steps", 16);
    auto config = dqn::DefaultDQNAgentConfig(data).learner;
    config.enabled = true;
    config.current = WithDefaultLearnerForwardConfig().current;
    config.target = WithDefaultLearnerForwardConfig().target;
    config.update_warmup_steps = 100;
    config.use_rb_prefetch = false;
    TestNetworkModel model;
    CapturingLearner learner(config, model, {4, 1}, MakeLearnerEnvSpec(), 101, nullptr);
    REQUIRE(learner.GetScalar("learning_rate").has_value());
    CHECK(learner.GetScalar("learning_rate").value() == Catch::Approx(0.002f));
    rl::StepCounts counts;
    counts.exp_step = 8;
    learner.UpdateFromBatch(counts, MakeDeterminismExperience(0, 4));
    CHECK(learner.GetScalar("learning_rate").value() == Catch::Approx(0.0002f));
}

TEST_CASE("RFD0101 optimizer schedules update every group and retain sigma decay", "[rfd0101][dqn]")
{
    const bool skip = GENERATE(false, true);
    auto data = MakeNoisyOptimizerTestData();
    data.Set("DefaultDQNAgent.learner.weight_decay.type", "linear");
    data.Set("DefaultDQNAgent.learner.weight_decay.start", 0.02f);
    data.Set("DefaultDQNAgent.learner.weight_decay.end", 0.04f);
    data.Set("DefaultDQNAgent.learner.weight_decay.steps", 8);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.update_warmup_steps = 100;
    config.noisy_weight_decay = 0.07f;
    config.learning_rate.type = "linear";
    config.learning_rate.start = 0.002f;
    config.learning_rate.end = 0.001f;
    config.learning_rate.steps = 8;
    const auto spec = MakeLearnerEnvSpec();
    auto factory = std::make_shared<dqn::LinearHeadFactory>(1, anet::nn::WeightInitConfig{});
    anet::nn::NetworkConfig skip_net;
    skip_net.output_keys["features"] = "features";
    dqn::SkipNetworkDefinition skip_definition{.config = {.enabled = true, .max_length = 3}, .network_config = skip_net,
        .head_factory = std::make_shared<dqn::SkipHeadFactory>(1, 3, dqn::SkipNetworkMode::ActionOut, "none", 1, anet::nn::WeightInitConfig{}), .seed = 102};
    dqn::NetworkModel model({}, torch::kCPU, anet::nn::NetworkConfig(data), spec.state_spec.obs_spec,
        1, factory, false, 101, skip ? &skip_definition : nullptr);
    TestLearner learner(config, model, {1, 1}, spec, SelectLearnerForwardResources(data));
    learner.SetupAdamW();
    learner.UseReplayBuffer(std::make_shared<RecordingReplayBuffer>());
    rl::StepCounts counts;
    counts.exp_step = 8;
    learner.UpdateFromBatch(counts, MakeNoisyOptimizerExperience(0, 1.0f));
    auto& groups = learner.Optimizer().param_groups();
    REQUIRE(groups.size() == (skip ? 4 : 2));
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto& options = static_cast<const torch::optim::AdamWOptions&>(groups[i].options());
        CHECK(options.lr() == Catch::Approx(0.001f));
        CHECK(options.weight_decay() == Catch::Approx(i % 2 == 1 ? 0.07f : 0.04f));
    }
}

TEST_CASE("RFD0101 beta begins at zero and schedules the next sampling request", "[rfd0101][dqn]")
{
    auto data = MakeNoisyOptimizerTestData();
    data.Set("DefaultDQNAgent.learner.per.beta.type", "phased");
    data.Set("DefaultDQNAgent.learner.per.beta.phases", "first next");
    data.Set("DefaultDQNAgent.learner.per.beta.phase.[first].value", 0.2f);
    data.Set("DefaultDQNAgent.learner.per.beta.phase.[first].steps", 8);
    data.Set("DefaultDQNAgent.learner.per.beta.phase.[next].value", 0.8f);
    data.Set("DefaultDQNAgent.learner.per.beta.phase.[next].steps", 100);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.current = {};
    config.target = {};
    config.per.enabled = true;
    TestNetworkModel model;
    CapturingLearner learner(config, model, {1, 1}, MakeLearnerEnvSpec(), 101, nullptr);
    CHECK(learner.GetScalar(dqn::Learner::kPerBetaMetricKey).value() == Catch::Approx(0.2f));
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({1});
    learner.UseReplayBuffer(replay);
    rl::StepCounts counts;
    counts.exp_step = 8;
    learner.UpdateFromBatch(counts, MakeDeterminismExperience(0, 1));
    counts.exp_step = 16;
    learner.UpdateFromBatch(counts, MakeDeterminismExperience(1, 1));
    REQUIRE(replay->sampled_betas.size() == 2);
    CHECK(replay->sampled_betas[0] == Catch::Approx(0.2f));
    CHECK(replay->sampled_betas[1] == Catch::Approx(0.8f));
}

TEST_CASE("RFD0101 soft target update uses the current scheduled tau", "[rfd0101][dqn]")
{
    auto data = MakeNoisyOptimizerTestData();
    data.Set("DefaultDQNAgent.model.soft_update_tau.type", "linear");
    data.Set("DefaultDQNAgent.model.soft_update_tau.start", 0.0f);
    data.Set("DefaultDQNAgent.model.soft_update_tau.end", 0.1f);
    data.Set("DefaultDQNAgent.model.soft_update_tau.steps", 8);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.current = {};
    config.target = {};
    TestNetworkModel model(false, 1, dqn::DefaultDQNAgentConfig(data).model);
    {
        torch::NoGradGuard guard;
        for (auto& p : model.GetOnlineNetwork()->parameters()) p.fill_(1.0f);
        for (auto& p : model.GetTargetNetwork()->parameters()) p.zero_();
    }
    CapturingLearner learner(config, model, {1, 1}, MakeLearnerEnvSpec(), 101, nullptr);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({1});
    learner.UseReplayBuffer(replay);
    rl::StepCounts counts;
    counts.exp_step = 8;
    learner.UpdateFromBatch(counts, MakeDeterminismExperience(0, 1));
    for (const auto& p : model.GetTargetNetwork()->parameters()) {
        CHECK(torch::allclose(p, torch::full_like(p, 0.1f)));
    }
}

TEST_CASE("RFD0101 learner passes its current gamma to push and every sample", "[rfd0101][dqn]")
{
    auto data = MakeNoisyOptimizerTestData();
    data.Set("DefaultDQNAgent.learner.gamma.type", "linear");
    data.Set("DefaultDQNAgent.learner.gamma.start", 0.5f);
    data.Set("DefaultDQNAgent.learner.gamma.end", 0.9f);
    data.Set("DefaultDQNAgent.learner.gamma.steps", 8);
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.current = {};
    config.target = {};
    TestNetworkModel model;
    CapturingLearner learner(config, model, {1, 1}, MakeLearnerEnvSpec(), 101, nullptr);
    auto replay = std::make_shared<RecordingReplayBuffer>();
    replay->SetSizeValues({1});
    learner.UseReplayBuffer(replay);
    rl::StepCounts counts;
    counts.exp_step = 8;
    learner.UpdateFromBatch(counts, MakeDeterminismExperience(0, 1));
    REQUIRE(replay->pushed_gammas.size() == 1);
    REQUIRE(replay->sampled_gammas.size() == 1);
    CHECK(replay->pushed_gammas[0] == Catch::Approx(0.9f));
    CHECK(replay->sampled_gammas[0] == Catch::Approx(0.9f));
    REQUIRE(learner.GetScalar("gamma").has_value());
    CHECK(*learner.GetScalar("gamma") == Catch::Approx(0.9f));
}

TEST_CASE("RFD0101 learner exposes the current Munchausen values", "[rfd0101][dqn]")
{
    auto data = MakeNoisyOptimizerTestData();
    for (const auto* name : {"alpha", "entropy_tau"}) {
        const auto root = std::string("DefaultDQNAgent.learner.munchausen.") + name;
        data.Set(root + ".type", "linear");
        data.Set(root + ".start", 0.1f);
        data.Set(root + ".end", name == std::string("alpha") ? 0.4f : 0.7f);
        data.Set(root + ".steps", 8);
    }
    auto config = MakeNoisyOptimizerLearnerConfig(data);
    config.current = {};
    config.target = {};
    config.update_warmup_steps = 100;
    TestNetworkModel model;
    CapturingLearner learner(config, model, {1, 1}, MakeLearnerEnvSpec(), 101, nullptr);
    rl::StepCounts counts;
    counts.exp_step = 8;
    learner.UpdateFromBatch(counts, MakeDeterminismExperience(0, 1));
    REQUIRE(learner.GetScalar("munchausen_alpha").has_value());
    REQUIRE(learner.GetScalar("munchausen_entropy_tau").has_value());
    CHECK(*learner.GetScalar("munchausen_alpha") == Catch::Approx(0.4f));
    CHECK(*learner.GetScalar("munchausen_entropy_tau") == Catch::Approx(0.7f));
}

TEST_CASE("Gradient noise local settings are validated without subscriptions", "[rfd0117][dqn][grad_noise_config]")
{
    anet::test::LogCaptureGuard logs;
    const auto entry = GENERATE(std::pair{"num_micro_batches", "1"},
        std::pair{"ema_alpha", "0"}, std::pair{"ema_alpha", "1.01"}, std::pair{"ema_alpha", "nan"});
    auto data = WithDefaultForwardConfig(anet::ConfigData{});
    const auto key = std::string("DefaultDQNAgent.learner.grad_noise.") + entry.first;
    data.Set(key, entry.second);
    CHECK_THROWS_WITH(dqn::DefaultDQNAgentConfig(data), Catch::Matchers::ContainsSubstring(key));
}

TEST_CASE("Observation post process modes are rejected at construction", "[rfd0117][dqn][obs_config]")
{
    const int mode = GENERATE(-1, 4, 99);
    const bool pass_through = GENERATE(false, true);
    CAPTURE(mode, pass_through);
    anet::ConfigData data;
    const std::string key = "perception.block.[norm].running.post_process_type";
    data.Set("perception.structure", "norm");
    data.Set("perception.block.[norm].type", "Normalize");
    data.Set(key, mode);
    data.Set("perception.block.[norm].mode", pass_through ? kNoneMode : "running");
    CHECK_THROWS_WITH(anet::ForwarderBuilder(data, "perception", 42),
        Catch::Matchers::ContainsSubstring(key) && Catch::Matchers::ContainsSubstring("0..3"));
    rl::ObservationNormalizerConfig config;
    config.post_process_type = mode;
    config.pass_through = pass_through;
    CHECK_THROWS_WITH(rl::ObservationNormalizerFactory(config),
        Catch::Matchers::ContainsSubstring("post_process_type") && Catch::Matchers::ContainsSubstring("0..3"));
}
