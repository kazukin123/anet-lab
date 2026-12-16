#include "anet/test/catch.hpp"

#include "CartPoleEnv.hpp"

TEST_CASE("CartPole batch observations cross a terminal reset", "[rfd0228][cartpole]")
{
    anet::rl::VectorizedDiscreteBatchEnv env(anet::EmptyConfigData, std::make_shared<CartPoleEnvFactory>(),
        "cartpole", 2, torch::kCPU, 123);
    const auto actions = std::make_shared<anet::rl::BatchActionInfo>(torch::zeros({2}, torch::kLong));
    REQUIRE(env.Reset());
    for (int i = 0; i < 512; ++i) {
        const auto step = env.Step(actions);
        if (!step->next_state.done.any().item<bool>()) continue;
        CHECK(step->continue_state.episode_start.any().item<bool>());
        REQUIRE(env.Step(actions));
        return;
    }
    FAIL("Expected CartPole to terminate under a constant action");
}

TEST_CASE("CartPole declares the vector observation unscaled", "[forwarder]")
{
    const CartPoleEnv env(CartPoleEnvConfig{}, torch::Device(torch::kCPU), "cartpole-scale", 1);
    const auto spec = env.GetSpec();
    CHECK(spec.state_spec.obs_spec.at(anet::rl::ObsKeys::kVector).scale == anet::ValueScale::Unscaled);
}
