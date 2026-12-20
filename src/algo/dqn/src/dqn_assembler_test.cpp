#include "anet/test/catch.hpp"
#include <set>
#include <sstream>
#include "dqn_fixture_test.hpp"
#include "dqn_heads.hpp"

constexpr auto kFinishedDuelingValue = dqn::HeadFactoryBase::kDuelingValueKey;
constexpr auto kFinishedDuelingAdvantage = dqn::HeadFactoryBase::kDuelingAdvantageKey;
constexpr auto kFinishedIntrinsicDuelingValue = "intrinsic_dueling_value";
constexpr auto kFinishedIntrinsicDuelingAdvantage = "intrinsic_dueling_advantage";
constexpr auto kFinishedFeatures = "features";
constexpr auto kFinishedIntrinsicFeatures = "intrinsic_features";
constexpr auto kFinishedValueFeature = "value_feature";
constexpr auto kFinishedAdvFeature = "adv_feature";
constexpr auto kFinishedIntrinsicAdvFeature = "intrinsic_adv_feature";
constexpr auto kFinishedIntrinsicPrefix = "intrinsic_";
constexpr auto kFinishedExtrinsicPrefix = "extrinsic_";
constexpr auto kFinishedQ = "q";
constexpr auto kFinishedQDist = "q_dist";
constexpr auto kFinishedVDist = "v_dist";
constexpr auto kFinishedADist = "a_dist";
constexpr auto kFinishedV = "v";
constexpr auto kFinishedA = "a";
constexpr auto kFinishedTaus = "taus";
constexpr auto kFinishedQr = "qr";
constexpr auto kFinishedNone = "none";
constexpr auto kFinishedIqn = "iqn";
constexpr auto kFinishedValue = "value";
constexpr auto kFinishedAdv = "adv";
constexpr auto kFinishedIntrinsicValueHeadInputMode = "intrinsic.value.head.input_mode";
constexpr auto kFinishedInputMode = "input_mode";
constexpr auto kFinishedExtrinsicQ = "extrinsic_q";
constexpr auto kFinishedIntrinsicQ = "intrinsic_q";

TEST_CASE("Only the selected DQN inputs affect Q", "[rfd0234][dqn]")
{
    const bool qr = GENERATE(false, true);
    const bool enabled = GENERATE(false, true);
    const auto factory = dqn::DqnComponentAssembler::CreateHeadFactory(qr ? kFinishedQr : kFinishedNone, enabled, 3, 2, {}, {});
    const auto v = qr ? torch::tensor({{{2.f, 4.f}}}) : torch::tensor({{2.f}, {-1.f}});
    const auto a = qr ? torch::tensor({{{1.f, 2.f}, {3.f, 8.f}, {8.f, 5.f}}}) : torch::tensor({{1.f, 3.f, 8.f}, {6.f, 0.f, 3.f}});
    anet::TensorDict input{{kFinishedDuelingValue, v}, {kFinishedDuelingAdvantage, a}};
    if (!enabled) {
        CHECK_THROWS(factory->CreateHead(input));
        input.Set(kFinishedFeatures, torch::ones({1, 2, 2}));
        CHECK_THROWS(factory->CreateHead(input));
    }
    input.Set(kFinishedFeatures, torch::ones({v.size(0), 2}));
    auto head = factory->CreateHead(input);
    torch::NoGradGuard guard;
    for (const auto& param : head->named_parameters()) param.value().fill_(param.key().ends_with("bias") ? 9 : 0);
    const auto expected = !enabled ? torch::full({v.size(0), 3}, 9.f) :
        (qr ? torch::tensor({{0.f, 4.f, 5.f}}) : torch::tensor({{-1.f, 1.f, 6.f}, {2.f, -4.f, -1.f}}));
    const auto& context = anet::nn::NetworkForwardContext::GetDefault();
    CHECK(torch::equal(head->Forward(input, context).At(kFinishedQ), expected));
    if (enabled) input.Set(kFinishedFeatures, torch::zeros({v.size(0), 2}));
    else input.Set(kFinishedDuelingValue, v+100);
    CHECK(torch::equal(head->Forward(input, context).At(kFinishedQ), expected));
}

TEST_CASE("Direct Dueling preserves named outputs graph and single action gradients", "[rfd0234][dqn]")
{
    const bool qr = GENERATE(false, true);
    const int actions = GENERATE(1, 3);
    const auto v = qr ? torch::tensor({{{2.f, 4.f}}}) : torch::tensor({{2.f}, {-1.f}});
    const auto raw = qr ? torch::tensor({{{1.f, 2.f}, {3.f, 8.f}, {8.f, 5.f}}}) : torch::tensor({{1.f, 3.f, 8.f}, {6.f, 0.f, 3.f}});
    const auto a = raw.narrow(1, 0, actions).requires_grad_();
    const anet::TensorDict input{{kFinishedDuelingValue, v}, {kFinishedDuelingAdvantage, a}};
    const auto head = dqn::DqnComponentAssembler::CreateHeadFactory(qr ? kFinishedQr : kFinishedNone, true, actions, 2, {}, {})->CreateHead(input);
    CHECK(head->children().empty());
    CHECK(head->parameters().empty());
    CHECK(head->GetNoisyParameterEntries().empty());
    const auto output = head->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    const auto graph = head->GetGraphVizInfo();
    REQUIRE(output.size() == (qr ? 4 : 3));
    REQUIRE(graph.outputs.size() == output.size());
    std::set<std::string> names;
    for (const auto& item : graph.outputs) {
        REQUIRE(names.insert(item.name).second);
        CHECK(output.At(item.name).sizes().slice(1).vec() == item.shape);
    }
    const auto verify = [&](const std::string& name, const std::string& key) {
        const auto function = head->GetTensorDictFunction(name);
        REQUIRE(function.has_value());
        const auto result = (*function)(input);
        REQUIRE(result.size() == 1);
        CHECK(torch::equal(result.At(key), output.At(key)));
    };
    for (const auto name : {"forward", "forward.q", "q_values"}) verify(name, kFinishedQ);
    for (const auto name : {"forward.v", "v_values"}) verify(name, qr ? kFinishedVDist : kFinishedV);
    for (const auto name : {"forward.a", "a_values"}) verify(name, qr ? kFinishedADist : kFinishedA);
    if (qr) for (const auto name : {"forward.dist", "distributions"}) verify(name, kFinishedQDist);
    if (actions == 1) {
        CHECK(torch::equal(output.At(kFinishedQ), qr ? v.mean(2) : v));
        output.At(kFinishedQ).sum().backward();
        CHECK(torch::equal(a.grad(), torch::zeros_like(a)));
    }
}

TEST_CASE("Legacy Dueling weights project features even at finished widths", "[rfd0234][dqn]")
{
    const auto mode = GENERATE(std::string(kFinishedNone), std::string(kFinishedQr), std::string(kFinishedIqn));
    const bool iqn = mode == kFinishedIqn;
    const bool qr = mode == kFinishedQr;
    const int n = qr ? 2 : 1;
    const auto factory = dqn::DqnComponentAssembler::CreateHeadFactory(mode, true, 3, 2, {}, {});
    const auto common = iqn ? torch::tensor({{{1.f}, {2.f}}}) : torch::ones({1, 1});
    const auto branch = iqn ? common.expand({1, 2, 3}) : torch::ones({1, 3});
    anet::TensorDict input{{kFinishedFeatures, common}};
    if (iqn) {
        input.Set(kFinishedDuelingValue, torch::zeros({1, 1}));
        input.Set(kFinishedDuelingAdvantage, torch::zeros({1, 3}));
        input.Set(kFinishedTaus, torch::tensor({{0.25f, 0.75f}}));
    }
    for (int variant = 0; variant < 3; ++variant) {
        if (variant == 1) {
            input.Set(kFinishedValueFeature, common);
            CHECK_THROWS(factory->CreateHead(input));
            input.Set(kFinishedAdvFeature, branch);
        }
        if (variant == 2) input = anet::TensorDict{{kFinishedValueFeature, common}, {kFinishedAdvFeature, branch}};
        auto head = factory->CreateHead(input);
        auto legacy = std::make_shared<torch::nn::Module>();
        auto value = legacy->register_module(kFinishedValue, torch::nn::Linear(1, n));
        auto adv = legacy->register_module(kFinishedAdv, torch::nn::Linear(variant ? 3 : 1, 3*n));
        torch::NoGradGuard guard;
        value->weight.fill_(2);
        value->bias.zero_();
        adv->weight.zero_();
        adv->bias.copy_(torch::arange(3*n, torch::kFloat32));
        std::stringstream archive(std::ios::in | std::ios::out | std::ios::binary);
        torch::save(legacy, archive);
        archive.seekg(0);
        std::shared_ptr<torch::nn::Module> module = head;
        torch::load(module, archive);
        REQUIRE(head->parameters().size() == 4);
        const auto result = head->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        if (iqn) {
            CHECK(torch::equal(result.At(kFinishedQDist), torch::tensor({{{1.f, 3.f}, {2.f, 4.f}, {3.f, 5.f}}})));
            CHECK(torch::equal(result.At(kFinishedQ), torch::tensor({{2.f, 3.f, 4.f}})));
        } else if (qr) {
            CHECK(torch::equal(result.At(kFinishedQDist), torch::tensor({{{0.f, 0.f}, {2.f, 2.f}, {4.f, 4.f}}})));
            CHECK(torch::equal(result.At(kFinishedQ), torch::tensor({{0.f, 2.f, 4.f}})));
        } else CHECK(torch::equal(result.At(kFinishedQ), torch::tensor({{1.f, 2.f, 3.f}})));
    }
}

TEST_CASE("DQN validates declared Body values even when projecting features", "[rfd0234][dqn]")
{
    const bool qr = GENERATE(false, true);
    const bool enabled = GENERATE(false, true);
    const auto factory = [&](anet::ConfigData projection = {}, anet::nn::WeightInitConfig init = {}) {
        return dqn::DqnComponentAssembler::CreateHeadFactory(qr ? kFinishedQr : kFinishedNone, enabled, 3, 2, init, projection);
    };
    const auto values = [qr](int b, int k) { return qr ? torch::ones({b, k, 2}) : torch::ones({b, k}); };
    const auto v = values(1, 1);
    const auto a = values(1, 3);
    const auto features = torch::ones({1, 4});
    const auto head = factory();
    for (const auto key : {kFinishedDuelingValue, kFinishedDuelingAdvantage}) {
        const anet::TensorDict partial{{key, key == std::string(kFinishedDuelingValue) ? v : a}, {kFinishedFeatures, features}};
        CHECK_THROWS_WITH(head->CreateHead(partial), Catch::Matchers::ContainsSubstring("DQN Head requires both dueling_value and dueling_advantage; missing"));
    }
    const anet::TensorDict valid{{kFinishedDuelingValue, v}, {kFinishedDuelingAdvantage, a}, {kFinishedFeatures, features}};
    for (const auto key : {kFinishedValueFeature, kFinishedAdvFeature}) {
        auto bad = valid;
        bad.Set(key, features);
        CHECK_THROWS_WITH(head->CreateHead(bad), Catch::Matchers::ContainsSubstring(std::string("conflict with ") + key));
    }
    for (const auto& wrong : {values(1, 2), values(2, 3), a.squeeze(0), a.unsqueeze(0), a.to(torch::kLong),
        qr ? torch::ones({1, 3, 4}) : torch::ones({1, 1, 3})}) {
        auto bad = valid;
        bad.Set(kFinishedDuelingAdvantage, wrong);
        std::ostringstream message;
        message << "DQN Head expected dueling_advantage floating " << (qr ? "[1,3,2]" : "[1,3]")
            << ", got " << wrong.scalar_type() << " " << wrong.sizes();
        CHECK_THROWS_WITH(head->CreateHead(bad), Catch::Matchers::ContainsSubstring(message.str()));
    }
    auto bad = valid;
    bad.Set(kFinishedDuelingValue, values(1, 2));
    CHECK_THROWS(head->CreateHead(bad));
    if (qr) {
        bad = valid;
        bad.Set(kFinishedDuelingAdvantage, a.flatten(1));
        CHECK_THROWS(head->CreateHead(bad));
    }
    if (enabled) {
        anet::ConfigData noisy;
        noisy.Set("noisy.enabled", true);
        noisy.Set("noisy.sigma0", 0.0);
        CHECK_THROWS_WITH(factory(noisy)->CreateHead(valid), Catch::Matchers::ContainsSubstring("DQN Head: dueling_value and dueling_advantage conflict with noisy.enabled=true"));
        noisy.Set("noisy.enabled", false);
        for (double sigma : {-1.0, std::numeric_limits<double>::infinity()}) {
            noisy.Set("noisy.sigma0", sigma);
            CHECK_THROWS_WITH(factory(noisy)->CreateHead(valid), Catch::Matchers::ContainsSubstring("noisy.sigma0"));
        }
        anet::nn::WeightInitConfig init;
        init.mode = "invalid";
        CHECK_THROWS(factory({}, init)->CreateHead(valid));
    }
    const auto built = head->CreateHead(valid);
    CHECK(built->parameters().empty() == enabled);
}

TEST_CASE("Decomposed DQN separates finished values from shared features", "[dqn][rfd0234]")
{
    const bool qr = GENERATE(false, true);
    const bool external = GENERATE(false, true);
    const bool internal = GENERATE(false, true);
    const auto factory = [qr](bool enabled) {
        anet::nn::WeightInitConfig init;
        init.mode = "constant";
        init.constant_val = 9;
        return dqn::DqnComponentAssembler::CreateHeadFactory(qr ? kFinishedQr : kFinishedNone, enabled, 3, 2, init, {});
    };
    const auto ext = factory(external);
    const auto intr = factory(internal);
    const auto& context = anet::nn::NetworkForwardContext::GetDefault();
    const auto v = qr ? torch::ones({1, 1, 2}) : torch::ones({1, 1});
    const auto a = qr ? torch::ones({1, 3, 2}) : torch::ones({1, 3});
    const anet::TensorDict common{{kFinishedFeatures, torch::zeros({1, 4})}, {kFinishedDuelingValue, v}, {kFinishedDuelingAdvantage, a}};
    const dqn::DecomposedHeadFactory shared(ext, intr, false, internal, kFinishedIntrinsicValueHeadInputMode);
    const anet::TensorDict only_features{{kFinishedFeatures, torch::zeros({1, 4})}};
    const auto projected = shared.CreateHead(only_features)->Forward(only_features, context);
    for (const auto key : {kFinishedExtrinsicQ, kFinishedIntrinsicQ}) CHECK(torch::equal(projected.At(key), torch::full({1, 3}, 9.f)));
    if (external || internal) CHECK_THROWS_WITH(shared.CreateHead(common), Catch::Matchers::ContainsSubstring("intrinsic.value.head.input_mode=shared"));
    else {
        const auto result = shared.CreateHead(common)->Forward(common, context);
        for (const auto key : {kFinishedExtrinsicQ, kFinishedIntrinsicQ}) CHECK(torch::equal(result.At(key), torch::full({1, 3}, 9.f)));
    }
    const dqn::DecomposedHeadFactory dedicated(ext, intr, true, internal, kFinishedIntrinsicValueHeadInputMode);
    auto bad = common;
    bad.Set(kFinishedIntrinsicFeatures, torch::zeros({1, 4}));
    bad.Set(kFinishedIntrinsicDuelingValue, v);
    CHECK_THROWS_WITH(dedicated.CreateHead(bad), Catch::Matchers::ContainsSubstring(kFinishedIntrinsicDuelingAdvantage));
    bad.Set(kFinishedIntrinsicDuelingAdvantage, v);
    CHECK_THROWS_WITH(dedicated.CreateHead(bad), Catch::Matchers::ContainsSubstring(kFinishedIntrinsicDuelingAdvantage));
    bad.Set(kFinishedIntrinsicDuelingAdvantage, a);
    if (internal) {
        anet::ConfigData projection;
        projection.Set("noisy.enabled", true);
        const auto noisy = dqn::DqnComponentAssembler::CreateHeadFactory(qr ? kFinishedQr : kFinishedNone, true, 3, 2, {}, projection);
        const dqn::DecomposedHeadFactory invalid(ext, noisy, true, true, kFinishedInputMode);
        CHECK_THROWS_WITH(invalid.CreateHead(bad), Catch::Matchers::ContainsSubstring("noisy.enabled=true"));
    }
    bad.Set(kFinishedIntrinsicAdvFeature, a);
    CHECK_THROWS_WITH(dedicated.CreateHead(bad), Catch::Matchers::ContainsSubstring(kFinishedIntrinsicAdvFeature));
    for (const bool outer_pair : {false, true}) {
        for (const bool inner_pair : {false, true}) {
            auto inputs = common;
            if (!outer_pair) inputs = anet::TensorDict{{kFinishedFeatures, torch::zeros({1, 4})}};
            auto other = anet::TensorDict{{kFinishedFeatures, torch::zeros({1, 4})}};
            if (inner_pair) {
                other.Set(kFinishedDuelingValue, v*2);
                other.Set(kFinishedDuelingAdvantage, a);
            }
            for (const auto& [name, tensor] : other) inputs.Set(kFinishedIntrinsicPrefix + name, tensor);
            if (inner_pair) CHECK_THROWS(shared.CreateHead(inputs));
            auto combined = dedicated.CreateHead(inputs);
            const auto result = combined->Forward(inputs, context);
            const auto compare = [&](const auto& single, const auto& input, const std::string& prefix) {
                const auto expected = single->CreateHead(input)->Forward(input, context);
                for (const auto& [name, tensor] : expected) CHECK(torch::equal(result.At(prefix+name), tensor));
            };
            compare(ext, inputs, kFinishedExtrinsicPrefix);
            compare(intr, other, kFinishedIntrinsicPrefix);
        }
    }
}

TEST_CASE("QR combines each quantile before averaging", "[rfd0234][dqn]")
{
    auto v = torch::tensor({{{2.f, 4.f}}}).requires_grad_();
    auto a = torch::tensor({{{1.f, 2.f}, {3.f, 8.f}, {8.f, 5.f}}}).requires_grad_();
    const anet::TensorDict input{{kFinishedDuelingValue, v}, {kFinishedDuelingAdvantage, a}};
    const auto head = dqn::QuantileDuelingHeadFactory(3, 2, {}).CreateHead(input);
    const auto out = head->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    REQUIRE(torch::equal(out.At(kFinishedQDist), torch::tensor({{{-1.f, 1.f}, {1.f, 7.f}, {6.f, 4.f}}})));
    REQUIRE(torch::equal(out.At(kFinishedQ), torch::tensor({{0.f, 4.f, 5.f}})));
    CHECK(torch::equal(out.At(kFinishedVDist), v));
    CHECK(torch::equal(out.At(kFinishedADist), a));
    out.At(kFinishedQ)[0][0].backward();
    CHECK(torch::equal(v.grad(), torch::ones_like(v)/2));
    CHECK(torch::allclose(a.grad(), torch::tensor({{{2.f, 2.f}, {-1.f, -1.f}, {-1.f, -1.f}}})/6, 1e-5, 1e-6));
}

TEST_CASE("Dueling combines finished Body values without projection", "[dqn][rfd0234]")
{
    auto v = torch::tensor({{2.f}, {-1.f}}).requires_grad_();
    auto a = torch::tensor({{1.f, 3.f, 8.f}, {6.f, 0.f, 3.f}}).requires_grad_();
    anet::TensorDict input;
    input.Set(kFinishedDuelingValue, v);
    input.Set(kFinishedDuelingAdvantage, a);
    const auto head = dqn::DuelingHeadFactory(3, {}).CreateHead(input);
    const auto out = head->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    REQUIRE(torch::equal(out.At(kFinishedQ), torch::tensor({{-1.f, 1.f, 6.f}, {2.f, -4.f, -1.f}})));
    CHECK(torch::equal(out.At(kFinishedV), v));
    CHECK(torch::equal(out.At(kFinishedA), a));
    out.At(kFinishedQ)[0][0].backward();
    CHECK(torch::equal(v.grad(), torch::tensor({{1.f}, {0.f}})));
    CHECK(torch::allclose(a.grad(), torch::tensor({{2.f, -1.f, -1.f}, {0.f, 0.f, 0.f}})/3, 1e-5, 1e-6));
    CHECK(head->parameters().empty());
}

TEST_CASE("RFD0101 step diagnostics use the carried gamma at bootstrap completion", "[rfd0101][dqn][step_diagnostics]")
{
    auto config = WithDefaultLearnerForwardConfig();
    config.gamma.type = "linear";
    config.gamma.start = 0.5f;
    config.gamma.end = 0.9f;
    config.gamma.steps = 2;
    config.use_n_step = true;
    config.n_step = 2;
    config.per.eps = 0.1f;
    config.use_tbo = false;
    config.munchausen.enabled = false;
    auto diagnostics = dqn::CreateStepDiagnosticsProvider(config, 1, [](const torch::Tensor& reward) { return reward; });
    for (int step = 0; step < 3; ++step) {
        auto action = std::make_shared<dqn::DQNActionInfo>(torch::zeros({1}, torch::kInt64), anet::TensorDict{},
            rl::AuxData{{"q_values", step == 2 ? torch::tensor({{6.0f, 2.0f}}) : torch::tensor({{1.0f, 4.0f}})}});
        action->effective_gamma = step == 2 ? 0.9f : 0.5f;
        action->munchausen_alpha = 0.9f;
        action->munchausen_entropy_tau = 0.03f;
        const auto result = diagnostics->Observe(rl::BatchExperience{
            MakeDeterminismState(step, 1, {false}, {false}, {step == 0}), action,
            torch::tensor({float(step + 1)}), MakeDeterminismState(step + 1, 1, {false}, {false}, {false})});
        if (step < 2) CHECK(result.completed.empty());
        else {
            REQUIRE(result.completed.size() == 1);
            CHECK(*result.completed[0].values->GetScalar("approx_priority", 0) == Catch::Approx(6.76f));
        }
    }
}
