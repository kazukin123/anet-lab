#include "anet/test/catch.hpp"
#include <array>
#include "anet/tensor_store.hpp"

constexpr char kSelectedInput[] = "input";
constexpr char kRowKey[] = "a";
constexpr char kOtherKey[] = "b";
constexpr char kAddedColumn[] = "extra";
constexpr char kIgnoredColumn[] = "ignored";

TEST_CASE("Selected rows advance only their destination lanes", "[rfd0228][tensor_store]")
{
    anet::LaneTimeTensorStore store(2, true, 4);
    const std::array<int64_t, 2> ids{3, 1};
    const std::array<uint8_t, 2> starts{2, 0};
    store.AppendRows({{kSelectedInput, torch::tensor({30, 10})}}, ids, starts);
    const std::array<anet::LaneTimeIndex, 2> at{{{.lane = 1, .time = 0}, {.lane = 3, .time = 0}}};
    CHECK(store.Gather(at).At(kSelectedInput).equal(torch::tensor({10, 30})));
    CHECK_FALSE(store.IsHistoryStart(at[0]));
    CHECK(store.IsHistoryStart(at[1]));
    for (int lane = 0; lane < 4; ++lane) CHECK(store.GetLatestTime(lane) == lane % 2 - 1);
}


TEST_CASE("Selected row validation is atomic before and after schema creation", "[rfd0228][tensor_store]")
{
    const int mode = GENERATE(0, 1, 2);
    if (mode && !torch::cuda::is_available()) SKIP("CUDA unavailable");
    struct RestoreAlgorithms {
        ~RestoreAlgorithms() { at::globalContext().setDeterministicAlgorithms(enabled, warn); }
        bool enabled = at::globalContext().deterministicAlgorithms();
        bool warn = at::globalContext().deterministicAlgorithmsWarnOnly();
    } restore;
    if (mode) at::globalContext().setDeterministicAlgorithms(mode == 2, false);
    const torch::Device device(mode ? torch::kCUDA : torch::kCPU);
    anet::LaneTimeTensorStore store(2, false, 4);
    const std::array<int64_t, 2> ids{2, 0};
    const std::array<uint8_t, 2> marks{2, 0};
    const auto data = torch::arange(8, torch::kFloat32).to(device).view({2, 4}).narrow(1, 0, 2);
    REQUIRE_FALSE(data.is_contiguous());
    const anet::TensorDict rows{{kRowKey, data}};
    const auto bad_rows = [&] {
        CHECK_THROWS(store.AppendRows(rows, ids, {}));
        CHECK_THROWS(store.AppendRows({}, ids, marks));
        CHECK_THROWS(store.AppendRows({{kRowKey, data}, {kOtherKey, data[0].unsqueeze(0)}}, ids, marks));
        CHECK_THROWS(store.AppendRows({{kRowKey, torch::Tensor()}}, ids, marks));
        CHECK_THROWS(store.AppendRows({{kRowKey, torch::tensor(1)}}, ids, marks));
        CHECK_THROWS(store.AppendRows({{kRowKey, data.to_sparse()}}, ids, marks));
        CHECK_THROWS(store.AppendRows(rows, std::array<int64_t, 2>{0, 0}, marks));
        CHECK_THROWS(store.AppendRows(rows, std::array<int64_t, 2>{0, 4}, marks));
        CHECK_THROWS(store.AppendRows(rows, std::array<int64_t, 2>{-1, 0}, marks));
        CHECK_THROWS(store.AppendRows(rows, {}, {}));
        store.AppendRows({{kIgnoredColumn, torch::empty({0, 7}, torch::kLong)}}, {}, {});
        store.AppendRows({}, {}, {});
    };
    anet::LaneTimeTensorStore unknown(2);
    unknown.AppendRows({}, {}, {});
    CHECK_THROWS(unknown.AppendRows(rows, ids, marks));
    bad_rows();
    for (int i = 0; i < 4; ++i) CHECK(store.GetLatestTime(i) == -1);
    store.AddKey(kAddedColumn, torch::zeros({}, data.options()));
    CHECK_THROWS(store.AppendRows({{kRowKey, data}, {kAddedColumn, data}}, ids, marks));
    auto initial = torch::full({4, 2}, -1, data.options());
    store.Append({{kRowKey, initial}, {kAddedColumn, torch::ones({4}, data.options())}});
    bad_rows();
    CHECK_THROWS(store.AppendRows({{kOtherKey, data}}, ids, marks));
    CHECK_THROWS(store.AppendRows({{kRowKey, data.to(torch::kLong)}}, ids, marks));
    CHECK_THROWS(store.AppendRows({{kRowKey, data.flatten().view({2, 1, 2})}}, ids, marks));
    if (mode) CHECK_THROWS(store.AppendRows({{kRowKey, data.cpu()}}, ids, marks));
    REQUIRE(store.GetAll().size() == 2);
    CHECK(store.GetAll().At(kRowKey)[0].equal(initial));
    CHECK(store.GetAll().At(kAddedColumn)[0].eq(1).all().item<bool>());
    for (int i = 0; i < 4; ++i) {
        CHECK(store.GetLatestTime(i) == 0);
        CHECK_FALSE(store.IsHistoryStart({.lane = i, .time = 0}));
    }
    store.AppendRows(rows, ids, marks);
    const std::array<anet::LaneTimeIndex, 4> at{{
        {.lane = 2, .time = 1}, {.lane = 0, .time = 1}, {.lane = 1, .time = 0}, {.lane = 3, .time = 0}}};
    const auto check = [&] {
        auto result = store.Gather(at);
        CHECK(result.At(kRowKey).equal(torch::cat({data, initial.narrow(0, 0, 2)})));
        CHECK(result.At(kAddedColumn).equal(torch::tensor({0.f, 0.f, 1.f, 1.f}).to(device)));
        for (const auto& index : at) {
            CHECK(store.IsHistoryStart(index) == (index.lane == 2));
            CHECK(store.GetLatestTime(index.lane) == index.time);
        }
    };
    check();
    CHECK_THROWS(store.AppendRows(rows, std::array<int64_t, 2>{1, 2}, marks));
    check();

    anet::LaneTimeTensorStore shared(1, true, 2);
    shared.Append({{kRowKey, torch::tensor({10, 20}).to(device)}});
    shared.AppendRows({{kRowKey, shared.GetAll().At(kRowKey)[0]}}, std::array<int64_t, 2>{1, 0}, marks);
    const std::array<anet::LaneTimeIndex, 2> latest{{{.lane = 0, .time = 1}, {.lane = 1, .time = 1}}};
    CHECK(shared.Gather(latest).At(kRowKey).cpu().equal(torch::tensor({20, 10})));

    anet::LaneTimeTensorStore ring(2, true, 4);
    ring.AppendRows(rows, ids, marks);
    ring.AppendRows(rows, std::array<int64_t, 2>{1, 0}, marks);
    CHECK(ring.Gather(std::array<anet::LaneTimeIndex, 2>{{{.lane = 1, .time = 0}, {.lane = 0, .time = 1}}}).At(kRowKey).equal(data));
}


TEST_CASE("Series checks the base and schema before indexing history", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    anet::LaneTimeTensorStore store(4, true);
    const auto input = torch::ones({1});
    const anet::TensorDict rows{{kInput, input}};
    const std::array<uint8_t, 1> starts{1};
    CHECK_THROWS(store.AppendRows(anet::TensorDict{{kInput, input[0]}}.Unsqueeze(0), std::array<int64_t, 1>{0}, std::array<uint8_t, 1>{true}));
    CHECK_THROWS(store.ReplaceLane(0, rows, starts));
    CHECK_THROWS(store.AddKey(kInput, input[0]));
    store.Append(rows, starts);
    CHECK_THROWS(store.Append({{kInput, input}, {"unknown", input}}));
    CHECK_THROWS(store.Append({{kInput, input.to(torch::kLong)}}));
    if (torch::cuda::is_available()) CHECK_THROWS(store.Append({{kInput, input.cuda()}}));
    const std::array keys{std::string(kInput)};
    const std::array ranges{anet::SeriesRange{.key = kInput, .name = kInput, .first = -3}};
    const std::array invalid{anet::LaneTimeIndex{.lane = 0, .time = -1}};
    CHECK_THROWS_WITH(store.Take(invalid, keys, ranges), Catch::Matchers::ContainsSubstring("Invalid tensor store index"));
    CHECK(store.GetLatestTime(0) == 0);
}

TEST_CASE("Lane-time tensor store retains only the latest times when overwriting", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    anet::LaneTimeTensorStore store(2, true);
    store.Append({{kInput, torch::tensor({1, 2})}});
    store.Append({{kInput, torch::tensor({3, 4})}});
    store.Append({{kInput, torch::tensor({5, 6})}});

    const std::array<anet::LaneTimeIndex, 3> retained{{
        {.lane = 1, .time = 2}, {.lane = 0, .time = 1}, {.lane = 0, .time = 2},
    }};
    CHECK(torch::equal(store.Gather(retained).At(kInput), torch::tensor({6, 3, 5})));
    const std::array<anet::LaneTimeIndex, 1> overwritten{{{.lane = 0, .time = 0}}};
    CHECK_THROWS(store.Gather(overwritten));
    CHECK_THROWS(store.GetAll());
    CHECK_THROWS(store.GetTimeCount());
}

TEST_CASE("Lane-time tensor store advances and replaces one lane at a time", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    anet::LaneTimeTensorStore store(3, true, 2);
    store.AppendRows(anet::TensorDict{{kInput, torch::tensor(20)}}.Unsqueeze(0), std::array<int64_t, 1>{1}, std::array<uint8_t, 1>{true});
    store.AppendRows(anet::TensorDict{{kInput, torch::tensor(21)}}.Unsqueeze(0), std::array<int64_t, 1>{1}, std::array<uint8_t, 1>{false});
    CHECK(store.GetLatestTime(0) == -1);
    CHECK(store.GetLatestTime(1) == 1);
    CHECK_THROWS(store.GetTimeCount());
    CHECK(store.IsHistoryStart({.lane = 1, .time = 0}));
    CHECK_FALSE(store.IsHistoryStart({.lane = 1, .time = 1}));

    const std::array<uint8_t, 1> starts{0};
    store.ReplaceLane(1, {{kInput, torch::tensor({30})}}, starts);
    store.Append({{kInput, torch::tensor({10, 31})}});

    const std::array<anet::LaneTimeIndex, 3> rows{{
        {.lane = 0, .time = 0}, {.lane = 1, .time = 0}, {.lane = 1, .time = 1},
    }};
    CHECK(torch::equal(store.Gather(rows).At(kInput), torch::tensor({10, 30, 31})));
    CHECK_FALSE(store.IsHistoryStart({.lane = 1, .time = 0}));
    CHECK_THROWS(store.IsHistoryStart({.lane = 0, .time = 1}));

    CHECK_THROWS(store.Append({{kInput, torch::tensor({12, 32})}}, starts));
    CHECK_THROWS(store.ReplaceLane(1, {{kInput, torch::tensor({30, 31})}}, starts));
    CHECK_THROWS(store.ReplaceLane(1, {{kInput, torch::empty({0}, torch::kInt)}}, {}));
    const std::array<uint8_t, 4> too_many{};
    CHECK_THROWS(store.ReplaceLane(1, {{kInput, torch::tensor({30, 31, 32, 33})}}, too_many));
    CHECK(torch::equal(store.Gather(rows).At(kInput), torch::tensor({10, 30, 31})));
}

TEST_CASE("Lane-time tensor store zero fills late columns on unwritten rows", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    constexpr char kInfo[] = "info";
    const std::array<std::string, 1> keys{kInfo};
    anet::LaneTimeTensorStore store(2, true, 2);
    store.Append({{kInput, torch::tensor({1, 2})}});
    store.AddKey(kInfo, torch::tensor(7));
    CHECK_THROWS(store.AddKey(kInput, torch::tensor(7)));
    store.AppendRows(anet::TensorDict{{kInput, torch::tensor(3)}, {kInfo, torch::tensor(9)}}.Unsqueeze(0), std::array<int64_t, 1>{0}, std::array<uint8_t, 1>{false});
    store.AppendRows(anet::TensorDict{{kInput, torch::tensor(4)}}.Unsqueeze(0), std::array<int64_t, 1>{1}, std::array<uint8_t, 1>{false});

    const std::array<anet::LaneTimeIndex, 4> rows{{
        {.lane = 0, .time = 0}, {.lane = 1, .time = 0}, {.lane = 0, .time = 1}, {.lane = 1, .time = 1},
    }};
    const auto selected = store.Gather(rows, keys);
    REQUIRE(selected.size() == 1);
    CHECK(torch::equal(selected.At(kInfo), torch::tensor({0, 0, 9, 0})));

    const std::array<uint8_t, 1> starts{1};
    store.ReplaceLane(0, {{kInput, torch::tensor({5})}}, starts);
    store.AppendRows(anet::TensorDict{{kInput, torch::tensor(6)}}.Unsqueeze(0), std::array<int64_t, 1>{0}, std::array<uint8_t, 1>{false});
    CHECK(torch::equal(store.Gather(rows, keys).At(kInfo), torch::zeros({4}, torch::kLong)));
    CHECK_THROWS(store.AppendRows(anet::TensorDict{{kInfo, torch::tensor(8)}}.Unsqueeze(0), std::array<int64_t, 1>{0}, std::array<uint8_t, 1>{false}));
}

TEST_CASE("Lane-time tensor store writes a selected column after appending rows", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    constexpr char kAction[] = "action";
    anet::LaneTimeTensorStore store(2);
    store.Append({{kInput, torch::tensor({10, 20})}, {kAction, torch::tensor({-1, -1})}});
    store.Append({{kInput, torch::tensor({11, 21})}, {kAction, torch::tensor({-1, -1})}});
    const std::array<anet::LaneTimeIndex, 2> rows{{{.lane = 0, .time = 1}, {.lane = 1, .time = 0}}};

    store.Write(kAction, rows, torch::tensor({3, 4}));
    const auto observed = store.Gather(rows);
    CHECK(torch::equal(observed.At(kAction), torch::tensor({3, 4})));
    CHECK(torch::equal(observed.At(kInput), torch::tensor({11, 20})));
    CHECK_THROWS(store.Write(kAction, rows, torch::tensor({5})));
    constexpr char kMissing[] = "missing";
    const std::array<std::string, 1> missing{kMissing};
    CHECK_THROWS(store.Write(kMissing, rows, torch::tensor({5, 6})));
    CHECK_THROWS(store.Gather(rows, missing));
    CHECK(torch::equal(store.Gather(rows).At(kAction), observed.At(kAction)));
}

TEST_CASE("Lane-time tensor store takes a named range across an episode start", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    constexpr char kAction[] = "action";
    constexpr char kPast[] = "past";
    constexpr char kPrevious[] = "previous";
    anet::LaneTimeTensorStore store(3, true, 2);
    const std::array<uint8_t, 2> first_starts{1, 1};
    const std::array<uint8_t, 2> next_starts{0, 1};
    store.Append({{kInput, torch::tensor({1, 11})}, {kAction, torch::tensor({2, 3})}}, first_starts);
    store.Append({{kInput, torch::tensor({2, 12})}, {kAction, torch::tensor({-1, -1})}}, next_starts);
    const std::array<anet::LaneTimeIndex, 2> bases{{{.lane = 0, .time = 1}, {.lane = 1, .time = 1}}};
    const std::array<std::string, 1> keys{kInput};
    const std::array<anet::SeriesRange, 2> ranges{{
        {.key = kInput, .name = kPast, .first = -2, .last = 0},
        {.key = kAction, .name = kPrevious, .first = -1, .last = -1, .fill = {.constant = -1}},
    }};

    const auto bundle = store.Take(bases, keys, ranges);
    CHECK(torch::equal(bundle.At(kInput), torch::tensor({2, 12})));
    CHECK(torch::equal(bundle.At(kPast), torch::tensor({{1, 1, 2}, {12, 12, 12}})));
    CHECK(bundle.At(kPrevious).sizes() == torch::IntArrayRef({2, 1}));
    CHECK(torch::equal(bundle.At(kPrevious), torch::tensor({{2}, {-1}})));
    CHECK_FALSE(bundle.Contains(kAction));

    store.Append({{kInput, torch::tensor({3, 13})}, {kAction, torch::tensor({2, 3})}});
    store.Append({{kInput, torch::tensor({4, 14})}, {kAction, torch::tensor({2, 3})}});
    CHECK_THROWS(store.Take(bases, keys, ranges));
    CHECK(torch::equal(store.Take(bases, keys, {}).At(kInput), torch::tensor({2, 12})));
}

TEST_CASE("A start series matches the result of taking the first stored row", "[rfd0142][tensor_store]")
{
    constexpr char kInput[] = "input";
    constexpr char kAction[] = "action";
    constexpr char kPrevious[] = "previous";
    const anet::TensorDict frame{{kInput, torch::tensor({{1.f}, {2.f}})}};
    const anet::TensorSpecMap extra{{kAction, {.dtype = torch::kLong, .num_classes = 4}}};
    const std::array<anet::SeriesRange, 2> ranges{{
        {.key = kInput, .name = kInput, .first = -1, .last = 0},
        {.key = kAction, .name = kPrevious, .first = -1, .last = -1, .fill = {.constant = -1}},
    }};
    auto row = frame;
    row.Set(kAction, torch::tensor({-1, -1}, torch::kLong));
    anet::LaneTimeTensorStore store(2);
    const std::array<uint8_t, 2> starts{1, 1};
    store.Append(row, starts);
    const std::array<anet::LaneTimeIndex, 2> bases{{{.lane = 0, .time = 0}, {.lane = 1, .time = 0}}};
    const std::array<std::string, 1> keys{kInput};
    const auto stored = store.Take(bases, keys, ranges);
    const auto start = anet::MakeStartSeries(frame, extra, ranges);
    CHECK(torch::equal(start.At(kInput), stored.At(kInput)));
    CHECK(torch::equal(start.At(kPrevious), stored.At(kPrevious)));
    CHECK_FALSE(start.Contains(kAction));
}

TEST_CASE("Lane-time tensor store preserves stored observations by lane and time", "[rfd0191][tensor_store]")
{
    const auto device = GENERATE(torch::Device(torch::kCPU), torch::Device(torch::kCUDA, 0));
    if (device.is_cuda() && !torch::cuda::is_available()) SKIP("CUDA is unavailable");
    constexpr char kInput[] = "input";
    constexpr char kLabel[] = "label";
    anet::LaneTimeTensorStore store(2);
    auto input = torch::arange(6, torch::kFloat32).reshape({2, 3}).to(device);
    const auto label = torch::tensor({1, 2}, torch::kInt64).to(device);
    store.Append({{kInput, input}, {kLabel, label}});
    input.add_(10);
    CHECK_THROWS(store.Append({{kInput, input.slice(1, 1)}, {kLabel, label}}));
    CHECK(store.GetTimeCount() == 1);
    store.Append({{kInput, input}, {kLabel, label + 2}});
    input.zero_();

    const std::array<anet::LaneTimeIndex, 2> indices{{{.lane = 0, .time = 1}, {.lane = 1, .time = 0}}};
    const auto selected = store.Gather(indices);
    CHECK(torch::equal(selected.At(kInput), torch::tensor({{10.f, 11.f, 12.f}, {3.f, 4.f, 5.f}}).to(device)));
    CHECK(torch::equal(selected.At(kLabel), torch::tensor({3, 2}, torch::kInt64).to(device)));
    CHECK_THROWS(store.Append({{kInput, input}, {kLabel, label}}));
    const std::array<anet::LaneTimeIndex, 1> invalid_lane{{{.lane = 2, .time = 0}}};
    CHECK_THROWS(store.Gather(invalid_lane));
    store.Clear();
    CHECK(store.GetTimeCount() == 0);
    CHECK_THROWS(store.Gather(indices));
    store.Append({{kInput, input}, {kLabel, label}});
    CHECK(store.GetTimeCount() == 1);
}

TEST_CASE("Lane-time tensor store returns the stored range without copying", "[rfd0209][tensor_store]")
{
    const auto device = GENERATE(torch::Device(torch::kCPU), torch::Device(torch::kCUDA, 0));
    if (device.is_cuda() && !torch::cuda::is_available()) SKIP("CUDA is unavailable");
    constexpr char kInput[] = "input";
    constexpr char kLabel[] = "label";
    anet::LaneTimeTensorStore store(3);
    // 空の器は、読める範囲を持たない。
    CHECK_THROWS(store.GetAll());

    // 容量 3 のうち 2 時刻だけためる。返る形は [ためた時刻の数, lane, ...] になる。
    const auto first = torch::arange(6, torch::kFloat32).reshape({2, 3}).to(device);
    store.Append({{kInput, first}, {kLabel, torch::tensor({1, 2}, torch::kInt64).to(device)}});
    store.Append({{kInput, first + 10}, {kLabel, torch::tensor({3, 4}, torch::kInt64).to(device)}});
    const auto all = store.GetAll();
    REQUIRE(all.At(kInput).sizes() == torch::IntArrayRef({2, 2, 3}));
    REQUIRE(all.At(kLabel).sizes() == torch::IntArrayRef({2, 2}));
    CHECK(all.At(kInput).device() == first.device());
    CHECK(torch::equal(all.At(kInput).select(0, 0), first));
    CHECK(torch::equal(all.At(kInput).select(0, 1), first + 10));
    CHECK(torch::equal(all.At(kLabel).cpu(), torch::tensor({{1, 2}, {3, 4}}, torch::kInt64)));

    // 保存領域を共有するので、次の Append の中身は、取り直した範囲に現れる。
    store.Append({{kInput, first + 20}, {kLabel, torch::tensor({5, 6}, torch::kInt64).to(device)}});
    CHECK(store.GetAll().At(kInput).sizes() == torch::IntArrayRef({3, 2, 3}));
    store.Clear();
    CHECK_THROWS(store.GetAll());
}
