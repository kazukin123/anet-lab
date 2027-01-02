#include "anet/test/catch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <wx/frame.h>
#include "anet/env.hpp"
#include "EvalActionPanel.hpp"

// 入力8値の平均は-11/8、分散は527/64。Histogramの左端は平均-標準偏差となる。
const float kRawHistogramMinimum = static_cast<float>(-11.0 / 8.0 - std::sqrt(527.0 / 64.0));

const float kRawHistogramGuide = -kRawHistogramMinimum / (4.0f - kRawHistogramMinimum);

TEST_CASE("Q rows retain the selected action without counting illegal values", "[rfd0230][qvalue_rows]")
{
    QValueData data{ .stats = {{}, {}, {}, {}}, .selected_action = 1, .width = 2, .height = 4,
        .vv = {1, 2, 100, 101, 3, 4, -90, -80} };
    auto check = [&](bool only, const QValueRowPlan& expected) {
        const auto rows = PlanQValueRows(data, only);
        CHECK(rows.actions == expected.actions);
        CHECK(rows.shaded == expected.shaded);
        CHECK(rows.counted == expected.counted);
        CHECK(rows.highlight_row == expected.highlight_row);
    };
    for (bool only : {true, false}) check(only, {.actions = {0,1,2,3}, .shaded = {0,0,0,0}, .counted = {1,1,1,1}, .highlight_row = 1});
    data.legal = {1,0,1,0};
    data.selected_action = 2;
    check(true, {.actions = {0,2}, .shaded = {0,0}, .counted = {1,1}, .highlight_row = 1});
    data.selected_action = 1;
    check(true, {.actions = {0,1,2}, .shaded = {0,0,0}, .counted = {1,0,1}, .highlight_row = 1});
    check(false, {.actions = {0,1,2,3}, .shaded = {0,1,0,1}, .counted = {1,1,1,1}, .highlight_row = 1});
    data.legal = {0,0,0,0};
    data.selected_action = 3;
    check(true, {.actions = {3}, .shaded = {0}, .counted = {0}, .highlight_row = 0});
    data.selected_action = -1;
    check(true, {});
    data.selected_action = 4;
    CHECK_THROWS(PlanQValueRows(data, true));
    data.selected_action = -1;
    data.legal.resize(3);
    CHECK_THROWS(PlanQValueRows(data, true));
}

TEST_CASE("A single legal fractional Q keeps the histogram range finite", "[rfd0230][qvalue_single]")
{
    QValueData data{ .stats = {{}, {}}, .selected_action = 0, .width = 1, .height = 2,
        .vv = {0.7f, 2.0f}, .legal = {1,0} };
    auto plan = PlanQValueRows(data, true);
    QValueHeatMapRequest request{ .histogram = true, .advantage = false, .log_scale = false,
        .auto_range = true, .hist_bins = 5, .hist_range_k = 1.0f, .rows = &plan };
    QValueHeatMapRangeState range;
    for (int action : {0, 1}) {
        data.selected_action = action;
        data.legal = {1, static_cast<uint8_t>(action)};
        plan = PlanQValueRows(data, true);
        const auto result = ComputeQValueHeatMap(data, request, range);
        CHECK(std::isfinite(range.minimum));
        CHECK(std::isfinite(range.maximum));
        CHECK(result.height == action + 1);
    }
}

TEST_CASE("Q heatmap counts legal rows in every display mode", "[rfd0230][qvalue_heatmap]")
{
    QValueData data{ .stats = {{}, {}, {}, {}}, .selected_action = 2, .width = 2, .height = 4,
        .vv = {-2, -1, 100, 101, 2, 4, -90, -80}, .legal = {1,0,1,0} };
    const QValueData reduced{ .stats = {{}, {}}, .selected_action = 1, .width = 2, .height = 2,
        .vv = {-2, -1, 2, 4} };
    for (int flags = 0; flags < 16; ++flags) {
        CAPTURE(flags);
        QValueHeatMapRequest request{ .histogram = bool(flags & 1), .advantage = bool(flags & 2),
            .log_scale = bool(flags & 4), .auto_range = bool(flags & 8), .hist_bins = 5, .hist_range_k = 1.0f };
        QValueHeatMapRangeState reference;
        const auto expected = ComputeQValueHeatMap(reduced, request, reference);
        auto compare = [&](const QValueHeatMapResult& result, const QValueHeatMapResult& target,
            const QValueHeatMapRangeState& range, const QValueHeatMapRangeState& target_range) {
            CHECK(result.width == target.width);
            CHECK(result.height == target.height);
            CHECK(result.vv == target.vv);
            CHECK(result.guide_line_ratio == target.guide_line_ratio);
            CHECK(range.minimum == target_range.minimum);
            CHECK(range.maximum == target_range.maximum);
        };
        QValueHeatMapRangeState all_range;
        const auto all = ComputeQValueHeatMap(data, request, all_range);
        REQUIRE(all.height == 4);
        data.selected_action = 2;
        data.legal = {1,0,1,0};
        auto rows = PlanQValueRows(data, true);
        request.rows = &rows;
        QValueHeatMapRangeState range;
        const auto filtered = ComputeQValueHeatMap(data, request, range);
        compare(filtered, expected, range, reference);

        data.selected_action = 1;
        rows = PlanQValueRows(data, true);
        range = {};
        auto selected = ComputeQValueHeatMap(data, request, range);
        REQUIRE(selected.height == 3);
        REQUIRE(selected.vv.size() == 3 * expected.width);
        for (int i = expected.width; i < 2 * expected.width; ++i) {
            CHECK(selected.vv[i] >= 0);
            CHECK(selected.vv[i] <= 1);
        }
        selected.vv.erase(selected.vv.begin() + expected.width, selected.vv.begin() + 2 * expected.width);
        --selected.height;
        compare(selected, expected, range, reference);
        rows = PlanQValueRows(data, false);
        range = {};
        const auto unfiltered = ComputeQValueHeatMap(data, request, range);
        compare(unfiltered, all, range, all_range);

        data.legal = {0,0,0,0};
        data.selected_action = 3;
        rows = PlanQValueRows(data, true);
        CHECK(ComputeQValueHeatMap(data, request, range).height == 0);
        rows = {};
        CHECK(ComputeQValueHeatMap(data, request, range).height == 0);
        for (auto actions : std::vector<std::vector<int>>{{2,0}, {0,4}, {1,1}, {-1,1}}) {
            rows = {.actions = actions, .shaded = {0,0}, .counted = {1,1}};
            CHECK_THROWS(ComputeQValueHeatMap(data, request, range));
        }
        rows = {.actions = {0,2}, .shaded = {0,0}, .counted = {1}};
        CHECK_THROWS(ComputeQValueHeatMap(data, request, range));
        rows = {.actions = {0,2}, .shaded = {0}, .counted = {1,1}};
        CHECK_THROWS(ComputeQValueHeatMap(data, request, range));
    }
}

TEST_CASE("Q rows read lane zero from the decision state", "[rfd0230][qvalue_legal]")
{
    using namespace anet::rl;
    constexpr auto key = ObsKeys::kActionMask;
    const auto flags = torch::zeros({2}, torch::kBool);
    const BatchState next{anet::TensorDict{{key, torch::tensor({{0,1,0,1}, {1,0,0,1}})}}, flags, flags, flags};
    auto action = std::make_shared<BatchActionInfo>(torch::zeros({2}, torch::kInt64));
    auto read = [&](const anet::TensorDict& obs) {
        const BatchState state{obs, flags, flags, flags};
        const BatchExperience experience{state, action, torch::zeros({2}), next};
        auto result = std::make_shared<PlainBatchStepResult>(experience.reward, next, next, 2, 0, std::vector<AuxData>(2));
        const UpdateEvent update{.experience = experience};
        const TrainEvent event{update, {}, result, action};
        return ReadQValueLegalActions(event, 4);
    };
    const std::vector<uint8_t> expected{1,0,1,0};
    CHECK(read(anet::TensorDict{{key, torch::tensor({{1,0,2,0}, {0,1,1,1}})}}) == expected);
    CHECK(read({}).empty());
    for (auto mask : {torch::ones({2,5}, torch::kBool), torch::ones({3,4}, torch::kBool), torch::ones({2,4})}) {
        CHECK_THROWS_WITH(read(anet::TensorDict{{key, mask}}), Catch::Matchers::ContainsSubstring("action_mask"));
    }
}

static QValueData UnitQValueData(const std::vector<float>& values)
{
    return QValueData{ .stats = {}, .selected_action = -1,
        .width = static_cast<int>(values.size() / 2), .height = 2, .vv = values };
}

static QValueHeatMapRequest UnitHeatMapRequest(bool hist, bool adv, bool log, bool auto_range,
    std::span<const float> weights = {})
{
    return QValueHeatMapRequest{ .histogram = hist, .advantage = adv, .log_scale = log,
        .auto_range = auto_range, .hist_bins = 5, .hist_range_k = 1.0f,
        .hist_weights = weights };
}

static void RequireHeatMapResult(const QValueHeatMapResult& actual, int width,
    const std::vector<float>& expected, float guide)
{
    CHECK(actual.width == width);
    CHECK(actual.height == 2);
    CHECK(actual.guide_line_ratio == Catch::Approx(guide).margin(1e-6));
    REQUIRE(actual.vv.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        INFO(i);
        CHECK(actual.vv[i] == Catch::Approx(expected[i]).margin(1e-6));
    }
}

TEST_CASE("EvalActionPanel accepts only positive integer smoothing radii", "[eval_action_smooth]")
{
    constexpr char kRadiusKey[] = "EvalActionPanel.smooth_radius";
    const std::string radius = GENERATE("0", "-1", "1.5", "1", "5");
    const bool smoothing = GENERATE(false, true);
    CAPTURE(radius, smoothing);
    anet::ConfigData config;
    config.Set(kRadiusKey, radius);
    config.Set("EvalActionPanel.use_hist_smooth", smoothing ? "true" : "false");
    wxFrame frame(nullptr, wxID_ANY, "EvalActionPanel smoothing");
    const auto construct = [&] { new EvalActionPanel(&frame, config); };

    const auto key_in_message = Catch::Matchers::ContainsSubstring(kRadiusKey);
    if (radius == "0" || radius == "-1") {
        CHECK_THROWS_WITH(construct(), key_in_message && Catch::Matchers::ContainsSubstring(radius));
    } else if (radius == "1.5") {
        CHECK_THROWS_WITH(construct(), key_in_message);
    } else {
        CHECK_NOTHROW(construct());
    }
}

TEST_CASE("EvalActionPanel accepts only positive histogram bin counts", "[rfd0206][qvalue_hist_bins]")
{
    constexpr char kBinsKey[] = "EvalActionPanel.hist_bins";
    const int bins = GENERATE(-1, 0, 1, 510);
    CAPTURE(bins);
    anet::ConfigData config;
    config.Set(kBinsKey, std::to_string(bins));
    wxFrame frame(nullptr, wxID_ANY, "EvalActionPanel histogram");
    const auto construct = [&] { new EvalActionPanel(&frame, config); };

    if (bins < 1) {
        CHECK_THROWS_WITH(construct(), Catch::Matchers::ContainsSubstring(
            std::string(kBinsKey) + "=" + std::to_string(bins) + " must be an integer >= 1."));
    } else {
        CHECK_NOTHROW(construct());
    }
}

TEST_CASE("Q heat map rejects an even number of smoothing weights", "[eval_action_smooth]")
{
    const auto input = UnitQValueData({2.0f, 2.0f, 2.0f, 2.0f});
    QValueHeatMapRangeState range;
    const std::array<float, 2> weights{1.0f, 1.0f};
    CHECK_THROWS_WITH(ComputeQValueHeatMap(input,
        UnitHeatMapRequest(true, false, false, false, weights), range),
        Catch::Matchers::ContainsSubstring("count=2"));
}

TEST_CASE("Q heat map raw and advantage processing is independent of windows", "[rfd0122][qvalue_heatmap]")
{
    // wxのwindowを作らず、共有snapshotを変更しない配列の加工だけを呼ぶ。
    const bool advantage = GENERATE(false, true);
    const std::vector<float> values{-4.0f, -4.0f, -4.0f, -4.0f, 0.0f, 0.0f, 1.0f, 4.0f};
    const auto input = UnitQValueData(values);
    QValueHeatMapRangeState range;
    const auto actual = ComputeQValueHeatMap(input, UnitHeatMapRequest(false, advantage, false, false), range);
    const std::vector<float> expected = advantage
        ? std::vector<float>{11.0f/43, 11.0f/43, 11.0f/43, 11.0f/43, 27.0f/43, 27.0f/43, 31.0f/43, 1.0f}
        : std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.625f, 1.0f};
    RequireHeatMapResult(actual, 4, expected, -1.0f);
    CHECK(input.vv == values);
}

TEST_CASE("Q heat map histogram mode matrix matches hand counted bins", "[rfd0122][qvalue_heatmap]")
{
    const int mode = GENERATE(0, 1, 2, 3, 4, 5, 6, 7);
    const bool smooth = GENERATE(false, true);
    const bool advantage = (mode & 1) != 0;
    const bool log = (mode & 2) != 0;
    const bool auto_range = (mode & 4) != 0;
    CAPTURE(mode, smooth);
    const float w = std::exp(-2.0f);
    const std::array<float, 3> weights{{w, 1.0f, w}};
    const auto input = UnitQValueData({-4.0f, -4.0f, -4.0f, -4.0f, 0.0f, 0.0f, 1.0f, 4.0f});
    QValueHeatMapRangeState range;
    const auto actual = ComputeQValueHeatMap(input,
        UnitHeatMapRequest(true, advantage, log, auto_range,
            smooth ? std::span<const float>(weights) : std::span<const float>{}), range);

    // 各行のbin件数と中央の最大値は手で数えた値。端の4件を色の基準へ混ぜない。
    std::vector<float> expected;
    float peak;
    if (advantage) {
        expected = smooth ? std::vector<float>{4*w, 4, 4*w, 0, 0, 0, 0, 3*w, 3+w, 1+3*w}
            : std::vector<float>{0, 4, 0, 0, 0, 0, 0, 0, 3, 1};
        peak = 4.0f;
    } else {
        expected = smooth ? std::vector<float>{4, 4*w, 0, 0, 0, 0, 2*w, 2+w, 1+3*w, 1+w}
            : std::vector<float>{4, 0, 0, 0, 0, 0, 0, 2, 1, 1};
        peak = smooth ? 2.0f + w : 2.0f;
    }
    for (auto& value : expected) {
        value = std::clamp(log ? std::log1p(value) / std::log1p(peak) : value / peak, 0.0f, 1.0f);
    }
    RequireHeatMapResult(actual, 5, expected, advantage ? 0.5f : kRawHistogramGuide);
    CHECK(range.minimum == Catch::Approx(advantage ? -5.375f : kRawHistogramMinimum).margin(1e-6));
    CHECK(range.maximum == Catch::Approx(advantage ? 5.375f : 4.0f).margin(1e-6));
}

TEST_CASE("Q heat map handles constant values in raw and histogram modes", "[rfd0122][qvalue_heatmap]")
{
    const bool histogram = GENERATE(false, true);
    const bool advantage = GENERATE(false, true);
    const auto input = UnitQValueData({2.0f, 2.0f, 2.0f, 2.0f});
    QValueHeatMapRangeState range;
    const auto actual = ComputeQValueHeatMap(input,
        UnitHeatMapRequest(histogram, advantage, false, false), range);
    const std::vector<float> expected = histogram ? std::vector<float>{1,0,0,0,0,1,0,0,0,0}
        : std::vector<float>{0.5f,0.5f,0.5f,0.5f};
    RequireHeatMapResult(actual, histogram ? 5 : 2, expected, histogram && advantage ? 0.0f : -1.0f);
}

TEST_CASE("Q heat map accumulated range grows immediately and shrinks only in auto", "[rfd0122][qvalue_heatmap]")
{
    const bool auto_range = GENERATE(false, true);
    const std::vector<float> values{-4.0f, -4.0f, -4.0f, -4.0f, 0.0f, 0.0f, 1.0f, 4.0f};
    const float factors[] = {1.0f, 0.5f, 2.0f};
    QValueHeatMapRangeState range;
    for (int step = 0; step < 3; ++step) {
        CAPTURE(auto_range, step);
        auto input_values = values;
        for (auto& value : input_values) value *= factors[step];
        const auto actual = ComputeQValueHeatMap(UnitQValueData(input_values),
            UnitHeatMapRequest(true, false, false, auto_range), range);
        const std::vector<float> expected = step == 1 ? std::vector<float>{0,1,0,0,0,0,0,0.75f,0.25f,0}
            : std::vector<float>{1,0,0,0,0,0,0,1,0.5f,0.5f};
        RequireHeatMapResult(actual, 5, expected, kRawHistogramGuide);
        const float factor = step == 2 ? 2.0f : step == 1 && auto_range ? 0.975f : 1.0f;
        CHECK(range.minimum == Catch::Approx(kRawHistogramMinimum * factor).margin(1e-6));
        CHECK(range.maximum == Catch::Approx(4.0f * factor).margin(1e-6));
    }
}
