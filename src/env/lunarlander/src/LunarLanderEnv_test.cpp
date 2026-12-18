// LunarLanderEnv_test.cpp

#include "LunarLanderEnv.hpp"

#include <clocale>
#include <exception>
#include <memory>
#include <string>
#include <vector>
#include "anet/test/catch.hpp"
#include "anet/test/util.hpp"
#include "anet/env.hpp"
#include "anet/env/LunarLander.hpp"
#include "anet/gui.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

TEST_CASE("LunarLander initialization keeps its first Env factory and View creator", "[init][idempotent]")
{
    constexpr char kClassId[] = "LunarLanderEnv";
    anet::rl::env::InitLunarLander();
    auto& envs = anet::rl::EnvRepository::Instance();
    auto& views = anet::rl::gui::ViewRepository::Instance();
    const auto factory = envs.GetSingleDiscreteEnvFactory(kClassId);
    const auto creator = views.GetViewCreator(kClassId);
    REQUIRE(factory);
    REQUIRE(creator);

    CHECK_NOTHROW(anet::rl::env::InitLunarLander());
    CHECK(envs.GetSingleDiscreteEnvFactory(kClassId) == factory);
    CHECK(views.GetViewCreator(kClassId) == creator);
}

namespace {

constexpr const char* kVectorKey = anet::rl::ObsKeys::kVector;

void SetupUtf8Console()
{
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::setlocale(LC_CTYPE, ".UTF-8");
}

anet::rl::env::LunarLanderEnvConfig MakeConfig(int limit_step = 1000)
{
    anet::rl::env::LunarLanderEnvConfig config;
    config.limit_step = limit_step;
    config.terrain_point_count = 2;
    config.terrain_noise_height = 0.0f;
    config.init.x_range = 0.0f;
    config.init.y_range = 0.0f;
    config.init.x_velocity_range = 0.0f;
    config.init.y_velocity_range = 0.0f;
    config.init.angle_range = 0.0f;
    config.init.angular_velocity_range = 0.0f;
    return config;
}

anet::ConfigData MakeConfigData(int limit_step = 1000)
{
    anet::ConfigData config_data;
    config_data.Set("LunarLanderEnv.limit_step", std::to_string(limit_step));
    config_data.Set("LunarLanderEnv.terrain_point_count", "2");
    config_data.Set("LunarLanderEnv.terrain_noise_height", "0");
    config_data.Set("LunarLanderEnv.init.x_range", "0");
    config_data.Set("LunarLanderEnv.init.y_range", "0");
    config_data.Set("LunarLanderEnv.init.x_velocity_range", "0");
    config_data.Set("LunarLanderEnv.init.y_velocity_range", "0");
    config_data.Set("LunarLanderEnv.init.angle_range", "0");
    config_data.Set("LunarLanderEnv.init.angular_velocity_range", "0");
    return config_data;
}

std::shared_ptr<anet::rl::env::LunarLanderEnv> MakeEnv(
    int limit_step = 1000, anet::seed_t seed = 1)
{
    return std::make_shared<anet::rl::env::LunarLanderEnv>(
        MakeConfig(limit_step), torch::Device(torch::kCPU), "lunar-test", seed);
}

torch::Tensor VectorObs(const anet::rl::SingleState& state)
{
    return state.obs.At(kVectorKey);
}

} // namespace

TEST_CASE("LunarLanderEnv provides an eight-value observation", "[lunarlander][forwarder]")
{
    auto env = MakeEnv();
    const auto spec = env->GetSpec().state_spec.obs_spec.at(kVectorKey);
    CHECK(spec.scale == anet::ValueScale::Unscaled);
    const std::vector<int64_t> expected_shape{ 8 };
    CHECK(spec.shape == expected_shape);

    const auto reset_result = env->Reset();
    CHECK(VectorObs(reset_result->state).numel() == 8);

    const auto step_result = env->Step(anet::rl::env::kActionNoop);
    CHECK(VectorObs(step_result->next_state).numel() == 8);
}

TEST_CASE("LunarLanderEnv behavior does not depend on its name", "[lunarlander][env_name]")
{
    const auto config = MakeConfig();
    auto first = std::make_shared<anet::rl::env::LunarLanderEnv>(
        config, torch::Device(torch::kCPU), "env.[first-name].[0]", 123);
    auto second = std::make_shared<anet::rl::env::LunarLanderEnv>(
        config, torch::Device(torch::kCPU), "env.[second-name].[0]", 123);

    const auto first_reset = first->Reset();
    const auto second_reset = second->Reset();
    CHECK(torch::equal(VectorObs(first_reset->state), VectorObs(second_reset->state)));

    const std::vector<int64_t> actions = {
        anet::rl::env::kActionNoop,
        anet::rl::env::kActionLeft,
        anet::rl::env::kActionMain,
        anet::rl::env::kActionRight,
        anet::rl::env::kActionNoop,
    };
    for (const auto action : actions) {
        const auto first_step = first->Step(action);
        const auto second_step = second->Step(action);
        CHECK(torch::equal(VectorObs(first_step->next_state), VectorObs(second_step->next_state)));
        CHECK(first_step->reward == second_step->reward);
        CHECK(first_step->next_state.done == second_step->next_state.done);
        CHECK(first_step->next_state.truncated == second_step->next_state.truncated);
    }
}

TEST_CASE("LunarLanderEnv batches its observation with a per-run time limit", "[lunarlander]")
{
    auto config_data = MakeConfigData();
    config_data.Set("run.eval.[test1].env.limit_step", "1");

    auto factory = std::make_shared<anet::rl::env::LunarLanderEnvFactory>();
    anet::rl::VectorizedDiscreteBatchEnv env(
        config_data,
        factory,
        "lunar-batch-test",
        /*num_envs=*/1,
        torch::Device(torch::kCPU),
        /*seed=*/1,
        anet::rl::RunMode::Train,
        /*config_prefix=*/"run.eval.[test1].env");

    const auto spec = env.GetSpec();
    const std::vector<int64_t> expected_single_shape{ 8 };
    const std::vector<int64_t> expected_batch_shape{ 1, 8 };
    CHECK(spec.state_spec.obs_spec.at(kVectorKey).shape == expected_single_shape);

    const auto reset_result = env.Reset();
    CHECK_NOTHROW(spec.state_spec.AssertObservation(reset_result->state.obs, /*is_batched=*/true));
    CHECK(reset_result->state.obs.At(kVectorKey).sizes().vec() == expected_batch_shape);

    auto action_info = std::make_shared<anet::rl::BatchActionInfo>(
        torch::tensor({ anet::rl::env::kActionRight }, torch::TensorOptions().dtype(torch::kInt64)));
    const auto step_result = env.Step(action_info);
    CHECK_NOTHROW(spec.state_spec.AssertObservation(step_result->next_state.obs, /*is_batched=*/true));
    CHECK(step_result->next_state.obs.At(kVectorKey).sizes().vec() == expected_batch_shape);
    CHECK(step_result->next_state.truncated[0].item<bool>() == true);
}

int main(int argc, char* argv[])
{
    SetupUtf8Console();

    anet::test::PreparedTestArgs test_args;
    try {
        test_args = anet::test::PrepareTestArgs(argc, argv);
    } catch (const std::exception& e) {
        return anet::test::ReportTestArgsError(e);
    }
    anet::test::SetupTestFailureDialog(test_args.failure_dialog_enabled);

    Catch::Session session;
    session.configData().showDurations = Catch::ShowDurations::Always;
    return session.run(test_args.Argc(), test_args.Argv());
}

TEST_CASE("LunarLander results retain their drawing data after later Step and Reset", "[lunarlander][rfd0097_lunar_result]")
{
    auto env = MakeEnv();
    env->Reset();
    const auto first = env->Step(0);
    const auto drawing = first->GetAuxData();
    for (const auto& key : {"world", "lander", "legs", "pad", "terrain", "contacts", "joint_angle", "forces", "rewards"}) {
        REQUIRE(drawing.contains(key));
        CHECK(drawing.at(key).scalar_type() == (std::string(key) == "contacts" ? torch::kBool : torch::kFloat32));
        CHECK_FALSE(first->GetScalar(key).has_value());
    }
    const auto second = env->Step(2);
    REQUIRE_FALSE(torch::equal(drawing.at("lander"), second->GetAuxData().at("lander")));
    const auto after_step = first->GetAuxData();
    env->Reset();
    const auto after_reset = first->GetAuxData();
    for (const auto& [key, value] : drawing) {
        CHECK(torch::equal(value, after_step.at(key)));
        CHECK(torch::equal(value, after_reset.at(key)));
    }
}

TEST_CASE("LunarLander results outlive a stack-owned environment", "[lunarlander][rfd0211]")
{
    std::shared_ptr<const anet::rl::SingleResetResult> reset;
    std::shared_ptr<const anet::rl::SingleStepResult> step;
    {
        anet::rl::env::LunarLanderEnv env(MakeConfig(), torch::Device(torch::kCPU), "lunar-stack", 42);
        reset = env.Reset();
        step = env.Step(0);
    }
    REQUIRE(reset);
    REQUIRE(step);
    CHECK(reset->state.obs.At(kVectorKey).numel() > 0);
    CHECK(step->next_state.obs.At(kVectorKey).numel() > 0);
    CHECK_FALSE(step->GetAuxData().empty());
}
