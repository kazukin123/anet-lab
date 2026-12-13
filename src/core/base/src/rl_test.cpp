#include "anet/test/catch.hpp"

#include "anet/tensor_util.hpp"
#include "anet/rl.hpp"

using namespace anet::rl;

TEST_CASE("BatchState preserves active lanes across copies", "[rfd0225][active_rows][batch_state]")
{
    const auto flags = torch::zeros({ 3 }, torch::kBool);
    BatchState state{ {}, flags, flags, flags };
    REQUIRE_FALSE(state.active.defined());
    REQUIRE(state.GetSingle(1).active);
    state.active = torch::tensor({ true, false, true }, torch::kBool);
    const auto copy = state.Clone();
    state.active.fill_(true);
    const auto moved = copy.To(torch::kCPU);
    REQUIRE(moved.GetSingle(0).active);
    REQUIRE_FALSE(moved.GetSingle(1).active);
    REQUIRE(moved.GetSingle(2).active);
}

TEST_CASE("BatchState validates active rows before dispatch", "[rfd0225][active_rows][batch_state]")
{
    using Catch::Matchers::ContainsSubstring;
    const auto flags = torch::zeros({ 3 }, torch::kBool);
    constexpr auto caller = "test";
    BatchState state{ {}, flags, flags, flags };
    CHECK_FALSE(state.ReadActiveRows());
    const auto zeros = anet::ToString(flags);
    CHECK(state.ToString() == "BatchState{obs=" + state.obs.ToString() + ", done=" + zeros
        + ", truncated=" + zeros + ", episode_start=" + zeros + "}");
    state.RequireAllRowsActive(caller);
    state.active = torch::ones_like(flags);
    state.RequireAllRowsActive(caller);
    state.active = torch::tensor({ true, false, true });
    CHECK(state.ToString().find("active=") != std::string::npos);
    CHECK(torch::equal(state.ReadActiveRows().value(), state.active));
    CHECK_THROWS_WITH(state.RequireAllRowsActive(caller), ContainsSubstring(caller) && ContainsSubstring("lane=1"));
    state.active = flags;
    CHECK(torch::equal(state.ReadActiveRows().value(), flags));
    for (const auto& bad : { flags.to(torch::kInt64), flags.unsqueeze(1),
            torch::zeros({ 4 }, torch::kBool), torch::zeros({ 0 }, torch::kBool) }) {
        state.active = bad;
        CHECK_THROWS_WITH(state.ReadActiveRows(), ContainsSubstring("BatchState::active") && ContainsSubstring("[3]"));
    }
}
