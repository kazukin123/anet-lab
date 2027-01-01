#include "anet/test/catch.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <mutex>
#include <regex>
#include <thread>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/cuda.h>
#include <wx/cmdline.h>
#include <wx/evtloop.h>
#include <wx/stattext.h>
#include <wx/textctrl.h>
#include <wx/weakref.h>
#include "anet/log.hpp"
#include "anet/agent.hpp"
#include "anet/init.hpp"
#include "anet/algo/dqn.hpp"
#include "anet/algo/imagecls.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/test/util.hpp"
#include "anet/env/CartPole.hpp"
#include "anet/env/DropMerge.hpp"
#include "anet/env/GridMaze.hpp"
#include "anet/env/ImageCls.hpp"
#include "anet/env/LunarLander.hpp"
#ifdef ANET_HAS_ATARI
#include "anet/env/Atari.hpp"
#endif
#include "RunnerApp.hpp"
#include "StepStatusObserver.hpp"

constexpr char kRfd0170TraceInput[] = "nn_trace/main/00_Input";

namespace {
using Clock = std::chrono::steady_clock;
constexpr char kViewMenu[] = "View";
constexpr char kHeatMapMenu[] = "HeatMap";
constexpr char kCloseAgentPath[] = "startup/agent_close.anet";
constexpr char kResolvedBeforeDirectory[] = "resolved-before";
constexpr char kSlowInitTestAgentClassId[] = "SlowInitTestAgent";
constexpr char kCloseDrainTestAgentClassId[] = "CloseDrainTestAgent";
constexpr char kCloseDrainEvalTag[] = "close_drain";

class StartupTestActor final : public anet::rl::Actor {
public:
    std::shared_ptr<anet::rl::BatchActionInfo> MakeAction(
        const anet::rl::StepCounts&, const anet::rl::BatchState& state, const anet::rl::MakeActionOptions& options = {}) const override
    {
        auto result = std::make_shared<anet::rl::BatchActionInfo>(torch::zeros({state.done.size(0)}, torch::kInt64));
        if (options.nn_trace) result->GetAuxData()[kRfd0170TraceInput] = torch::ones({1, 1, 2, 2});
        return result;
    }
    void Sync() override {}
};

// 起動直後に学習を始める場合も、更新せずにTrain stepを進められるようにする。
class StartupTestLearner final : public anet::rl::Learner {
public:
    anet::rl::BatchUpdateResultList UpdateFromBatch(const anet::rl::StepCounts&, const anet::rl::BatchExperience&) override
    { return {}; }
};

class SlowInitTestAgent final : public anet::rl::Agent {
private:
    struct Config final : anet::Config {
        int construction_delay_ms = 0;
        bool construction_fails = false;
        explicit Config(const anet::ConfigData& config_data) : anet::Config(config_data, "agent")
        {
            ANET_READ_CONFIG(config_data, construction_delay_ms);
            ANET_READ_CONFIG(config_data, construction_fails);
            if (construction_delay_ms < 0) {
                ANET_SYSTEM_ERROR("Invalid agent.construction_delay_ms: value=" << construction_delay_ms
                    << " (expected: >= 0)");
            }
        }
    };
public:
    explicit SlowInitTestAgent(const anet::ConfigData& config)
    {
        const Config settings(config);
        constexpr auto kLogInterval = std::chrono::milliseconds(200);
        const auto start = Clock::now();
        const auto end = start + std::chrono::milliseconds(settings.construction_delay_ms);
        for (auto next = start + kLogInterval; next <= end; next += kLogInterval) {
            std::this_thread::sleep_until(next);
            anet::log::info() << "SlowInitTestAgent waiting. elapsed_ms="
                << std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        }
        std::this_thread::sleep_until(end);
        if (settings.construction_fails) ANET_SYSTEM_ERROR("SlowInitTestAgent failed by agent.construction_fails.");
    }

    std::shared_ptr<anet::rl::Actor> CreateActor(const anet::rl::ActorRequest&) const override
    { return std::make_shared<StartupTestActor>(); }
    std::shared_ptr<anet::rl::Learner> CreateLearner() override { return std::make_shared<StartupTestLearner>(); }
    torch::Device GetDevice() const override { return torch::kCPU; }
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override
    { return std::nullopt; }
};

class SlowInitTestAgentFactory final : public anet::rl::AgentFactory {
public:
    std::shared_ptr<anet::rl::Agent> CreateAgent(const anet::rl::EnvSpec&, const anet::rl::BatchEnvSpec&,
        const torch::Device&, const anet::ConfigData& config, std::shared_ptr<anet::rl::Notifier>,
        std::optional<anet::seed_t>) const override
    { return std::make_shared<SlowInitTestAgent>(config); }
    std::string GetTargetAgentClassId() const override { return kSlowInitTestAgentClassId; }
};

// 背景評価の worker を TrainEvent の通知の途中で止め、終了時の排水が始まるまで待たせる。
class EvalNotifyHoldProbe final : public anet::rl::TrainObserver {
public:
    void OnTrain(const anet::rl::TrainEvent& event) override
    {
        // 対象の評価の最初の通知だけを止め、学習側と以降の通知は素通しする。
        if (event.runner->GetName() != kCloseDrainEvalTag) return;
        std::unique_lock lock(mutex_);
        if (held_) return;
        held_ = true;
        changed_.notify_all();
        // 排水が probe へ届かない不具合でもテストを止めないよう、GUI test の待機上限で戻る。
        changed_.wait_for(lock, std::chrono::seconds(30), [this] { return released_; });
    }
    void Shutdown(std::chrono::steady_clock::time_point, anet::rl::ShutdownMode) override { Release(); }
    void Release()
    {
        // 試験の合図か排水の開始で、止めていた worker を通知の続きへ戻す。
        std::lock_guard lock(mutex_);
        released_ = true;
        changed_.notify_all();
    }
    std::string ToString() const override { return "EvalNotifyHoldProbe"; }

    bool Held() const { std::lock_guard lock(mutex_); return held_; }
    bool Released() const { std::lock_guard lock(mutex_); return released_; }
private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool held_ = false;
    bool released_ = false;
};

// 終了時の排水テストが観測する probe。CloseDrainTestAgent が構築時に Notifier へ登録する。
std::shared_ptr<EvalNotifyHoldProbe> close_drain_probe;

class EmptyTestUpdateResult final : public anet::rl::BatchUpdateResult {
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override
    { return std::nullopt; }
};

// 学習イベントを最初の 1 回だけ出し、評価 session をちょうど 1 本にする。
class LearnOnceTestLearner final : public anet::rl::Learner {
public:
    anet::rl::BatchUpdateResultList UpdateFromBatch(
        const anet::rl::StepCounts&, const anet::rl::BatchExperience&) override
    {
        if (learned_) return {};
        learned_ = true;
        return {std::make_shared<const EmptyTestUpdateResult>()};
    }
private:
    bool learned_ = false;
};

class CloseDrainTestAgent final : public anet::rl::Agent {
public:
    explicit CloseDrainTestAgent(anet::rl::Notifier& notifier)
    {
        // RunnerFrame の train observer より前に置き、評価 worker の走査を途中で止められるようにする。
        if (!close_drain_probe) ANET_SYSTEM_ERROR("CloseDrainTestAgent requires close_drain_probe.");
        notifier.Attach(close_drain_probe);
    }

    std::shared_ptr<anet::rl::Actor> CreateActor(const anet::rl::ActorRequest&) const override
    { return std::make_shared<StartupTestActor>(); }
    std::shared_ptr<anet::rl::Learner> CreateLearner() override { return std::make_shared<LearnOnceTestLearner>(); }
    torch::Device GetDevice() const override { return torch::kCPU; }
public:
    std::optional<float> GetScalar(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<torch::Tensor> GetTensor(const std::string&, int64_t = -1) const override { return std::nullopt; }
    std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t = -1) const override
    { return std::nullopt; }
};

class CloseDrainTestAgentFactory final : public anet::rl::AgentFactory {
public:
    std::shared_ptr<anet::rl::Agent> CreateAgent(const anet::rl::EnvSpec&, const anet::rl::BatchEnvSpec&,
        const torch::Device&, const anet::ConfigData&, std::shared_ptr<anet::rl::Notifier> notifier,
        std::optional<anet::seed_t>) const override
    { return std::make_shared<CloseDrainTestAgent>(*notifier); }
    std::string GetTargetAgentClassId() const override { return kCloseDrainTestAgentClassId; }
};

struct StartupFixture {
    wxEventLoop loop;
    wxEventLoopActivator activator{&loop};
    const std::filesystem::path output = std::filesystem::temp_directory_path()
        / ("anet-rfd0109-" + std::to_string(wxGetProcessId()));
    wxWeakRef<wxFrame> frame;
    bool exited = false;

    void Start(const std::string& overrides = "")
    {
        std::filesystem::create_directories(output);
        constexpr char kConfigFile[] = "startup.txt";
        const auto path = output / kConfigFile;
        {
            std::ofstream config(path);
            config << "env.class_id = CartPoleEnv\nenv.worker_type = 1\nenv.device = cpu\n"
                "agent.class_id = " << kSlowInitTestAgentClassId << "\nagent.device = cpu\nrun.eval_device = cpu\n"
                "agent.construction_delay_ms = 3000\nrun.seed = 1\nrun.train.num_envs = 1\n"
                "run.train.runner_type = serial\nrun.eval.[panel].run_mode = eval\n"
                "app.eval_panel.eval_config_tag = panel\napp.train_auto_start = false\n"
                "app.save_agent_on_close = true\napp.show_error_dialog = false\n"
                "app.train_panel.fps = 0\napp.eval_panel.fps = 0\napp.eval_panel.auto_start = false\n"
                "backend.torch_num_threads = 1\napp.run_name = startup\napp.runs_dir = "
                << output.generic_string() << "\n" << overrides;
        }
        auto executable = wxTheApp->argv[0].ToStdWstring();
        auto config = path.wstring();
        constexpr auto kConfigOption = L"--config";
        std::wstring option(kConfigOption);
        wchar_t* argv[] = {executable.data(), option.data(), config.data()};
        wxTheApp->argc = 3;
        wxTheApp->argv.Init(3, argv);
        wxTheApp->SetExitOnFrameDelete(false);
        const bool initialized = wxTheApp->OnInit();
        REQUIRE(initialized);
        frame = wxGetApp().GetMainFrame();
        REQUIRE(frame);
    }

    template<class Predicate> bool Wait(Predicate done)
    {
        // timerとCallAfterを配送しながら、承認済み計画の30秒を上限に待つ。
        const auto end = Clock::now() + std::chrono::seconds(30);
        while (!done() && Clock::now() < end) {
            while (loop.Pending()) loop.Dispatch();
            wxTheApp->ProcessPendingEvents();
            loop.ProcessIdle();
            wxMilliSleep(2);
        }
        return done();
    }

    std::string Log() const
    {
        constexpr char kRunLog[] = "startup/startup.log";
        std::ifstream input(output / kRunLog);
        return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    }

    ~StartupFixture()
    {
        if (exited) return;
        if (frame) frame->Close(true);
        wxTheApp->Yield(true);
        wxTheApp->OnExit();
    }
};
}

// GUI test の入口からだけ呼び、製品の AgentRepository へは登録しない。
void RegisterStartupTestAgents()
{
    anet::rl::AgentRepository::Instance().Register(std::make_shared<SlowInitTestAgentFactory>());
    anet::rl::AgentRepository::Instance().Register(std::make_shared<CloseDrainTestAgentFactory>());
}

TEST_CASE("Runner validates values in an unused online mode", "[.][rfd0117_mode_online]")
{
    StartupFixture app;
    CHECK_THROWS_WITH(app.Start("app.online.log_flush_interval_ms = -1\n"),
        Catch::Matchers::ContainsSubstring("app.online.log_flush_interval_ms"));
}

TEST_CASE("Runner names the configured video codec key in a recording error", "[.][rfd0194][rfd0194_codec]")
{
    StartupFixture app;
    app.Start("agent.construction_delay_ms = 0\napp.metrics_logger.video_codec = h264_nvenc\n");

    CHECK_THROWS_WITH(anet::MetricsLogger::Instance()->Log("rfd0194-video", 0, wxImage(128, 128)),
        Catch::Matchers::ContainsSubstring("app.metrics_logger.video_codec=h264_nvenc")
        && Catch::Matchers::ContainsSubstring("Use app.metrics_logger.video_codec=auto"));
}

TEST_CASE("Runner validates values in an unused batchrun mode", "[.][rfd0117_mode_batchrun]")
{
    StartupFixture app;
    CHECK_THROWS_WITH(app.Start("app.batchrun.log_flush_interval_ms = -1\n"),
        Catch::Matchers::ContainsSubstring("app.batchrun.log_flush_interval_ms"));
}

TEST_CASE("Runner reports unread config after app readers and before its first step", "[.][rfd0117_startup]")
{
    StartupFixture app;
    app.Start("agent.construction_delay_ms = 0\napp.save_agent_on_close = false\n"
        "Conv2dPanel.conv2d.margin_x = 3\napp.online.train_auto_start = false\n"
        "app.batchrun.train_auto_start = true\nunread.typo = 17\n"
        "app.metrics_logger.root_dir = ignored\n");
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    wxGetApp().FlushRunOutputs();
    const auto text = app.Log();
    const auto report = text.find("Unread config keys");
    REQUIRE(report != std::string::npos);
    CHECK(text.find("unread.typo = 17", report) != std::string::npos);
    CHECK(text.find("app.metrics_logger.root_dir = ignored", report) != std::string::npos);
    CHECK(text.find("Conv2dPanel.conv2d.margin_x = 3", report) == std::string::npos);
    CHECK(text.find("app.online.train_auto_start = false", report) == std::string::npos);
    CHECK(text.find("app.batchrun.train_auto_start = true", report) == std::string::npos);
    CHECK(text.find("deprecated and ignored") == std::string::npos);
    CHECK(wxGetApp().IsTrainingPaused());
}

TEST_CASE("Runner warns once when the same Agent save produces zero bytes twice", "[.][rfd0117_save_zero]")
{
    StartupFixture app;
    app.Start("agent.construction_delay_ms = 0\napp.save_agent_on_close = false\n");
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    const auto path = app.output / "startup/zero.anet";
    CHECK(wxGetApp().SaveAgent(path) == 0);
    CHECK(wxGetApp().SaveAgent(path) == 0);
    wxGetApp().FlushRunOutputs();
    const auto log = app.Log();
    constexpr char kWarning[] = "Agent save produced zero bytes";
    const auto first = log.find(kWarning);
    REQUIRE(first != std::string::npos);
    CHECK(log.find(": [W]", log.rfind('\n', first)) < first);
    CHECK(log.find(kWarning, first + sizeof(kWarning) - 1) == std::string::npos);
    CHECK(std::filesystem::file_size(path) == 0);
}

TEST_CASE("Runner construction keeps the event loop and logs active", "[.][rfd0109_startup][rfd0109_ready]")
{
    StartupFixture app;
    app.Start();
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK(app.frame->GetStatusBar()->GetStatusText(0) == "Initializing run...");
    const auto returned = Clock::now();
    wxTextCtrl* text = nullptr;
    for (auto* child : app.frame->GetChildren()) {
        if (auto* log = dynamic_cast<LogPanel*>(child)) {
            for (auto* control : log->GetChildren())
                if (auto* candidate = dynamic_cast<wxTextCtrl*>(control)) text = candidate;
        }
    }
    REQUIRE(text);
    int ticks = 0;
    bool logged_before_ready = false;
    wxTimer timer;
    timer.Bind(wxEVT_TIMER, [&](wxTimerEvent&) {
        ++ticks;
        if (!wxGetApp().IsRunInitialized() && text->GetValue().Contains("SlowInitTestAgent waiting."))
            logged_before_ready = true;
    });
    timer.Start(100);
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    timer.Stop();
    CHECK(Clock::now() - returned >= std::chrono::seconds(2));
    CHECK(ticks >= 10);
    CHECK(logged_before_ready);
    // fixtureは自動開始しないため、起動完了だけを表示する。
    CHECK(app.frame->GetStatusBar()->GetStatusText(0) == "Run initialized");
}

TEST_CASE("Runner status bar reports training started after construction", "[.][rfd0109_startup][rfd0109_status]")
{
    StartupFixture app;
    app.Start("app.train_auto_start = true\n");
    CHECK(app.frame->GetStatusBar()->GetStatusText(0) == "Initializing run...");
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    CHECK_FALSE(wxGetApp().IsTrainingPaused());
    CHECK(app.frame->GetStatusBar()->GetStatusText(0) == "Training started");
}

TEST_CASE("Runner startup keeps panes usable and auxiliary views unavailable", "[.][rfd0109_startup][rfd0109_ui]")
{
    StartupFixture app;
    app.Start();
    auto* bar = app.frame->GetMenuBar();
    const int heatmap = bar->FindMenuItem(kViewMenu, kHeatMapMenu);
    REQUIRE(heatmap != wxNOT_FOUND);
    wxUpdateUIEvent update(heatmap);
    app.frame->GetEventHandler()->ProcessEvent(update);
    REQUIRE_FALSE(update.GetEnabled());
    auto* manager = wxAuiManager::GetManager(app.frame);
    REQUIRE(manager);
    const auto count = manager->GetAllPanes().GetCount();
    for (const auto* name : {kHeatMapMenu, "Conv2d"}) {
        wxCommandEvent event(wxEVT_MENU, bar->FindMenuItem(kViewMenu, name));
        app.frame->GetEventHandler()->ProcessEvent(event);
    }
    CHECK(manager->GetAllPanes().GetCount() == count);
    for (const auto* name : {"Log View", "Train View", "Evaluation View", "Evaluation Actions", "Evaluation Trace"}) {
        const int id = bar->FindMenuItem(kViewMenu, name);
        REQUIRE(id != wxNOT_FOUND);
        for (const bool show : {true, false}) {
            wxCommandEvent event(wxEVT_MENU, id);
            event.SetInt(show);
            app.frame->GetEventHandler()->ProcessEvent(event);
        }
    }
    app.frame->SetSize(1000, 650);
    app.frame->SetSize(1100, 700);
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    wxGetApp().FlushRunOutputs();
    const auto log = app.Log();
    const std::regex elapsed(R"(Run initialized\. elapsed_sec=(\d+\.\d{2})(\r?\n))");
    std::smatch match;
    REQUIRE(std::regex_search(log, match, elapsed));
    CHECK(std::stod(match[1]) >= 3.0);
    const auto occurrences = [&log](const std::string& text) {
        size_t count = 0;
        for (size_t at = 0; (at = log.find(text, at)) != std::string::npos; at += text.size()) ++count;
        return count;
    };
    CHECK(occurrences("Initializing run in background.") == 1);
    CHECK(occurrences("Run initialized.") == 1);
}

TEST_CASE("Runner defers repeated close requests until construction completes", "[.][rfd0109_startup][rfd0109_close]")
{
    StartupFixture app;
    app.Start();
    CHECK_FALSE(wxGetApp().PrepareRunClose(true));
    CHECK_FALSE(app.frame->Close());
    CHECK_FALSE(app.frame->Close());
    CHECK(app.frame);
    wxGetApp().FlushRunOutputs();
    const auto requested = app.Log();
    const std::string message = "Close requested during initialization.";
    const auto first = requested.find(message);
    REQUIRE(first != std::string::npos);
    CHECK(requested.find(message, first + message.size()) == std::string::npos);
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK_FALSE(wxGetApp().IsTrainingRunning());
    CHECK_THROWS_AS(wxGetApp().GetRunManager().GetEvalRunner("EvalPanel"), std::out_of_range);
    CHECK(app.Log().find("Run initialized.") == std::string::npos);
    CHECK(std::filesystem::exists(app.output / kCloseAgentPath));
}

TEST_CASE("Runner waits for construction without vetoing session queries", "[.][rfd0109_startup][rfd0109_query]")
{
    StartupFixture app;
    app.Start();
    wxCloseEvent query(wxEVT_QUERY_END_SESSION);
    query.SetCanVeto(true);
    query.SetLoggingOff(true);
    const auto start = Clock::now();
    wxTheApp->ProcessEvent(query);
    CHECK_FALSE(query.GetVeto());
    CHECK(Clock::now() - start >= std::chrono::seconds(2));
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK_FALSE(wxGetApp().IsTrainingRunning());
    CHECK(app.Log().find("Run initialized.") == std::string::npos);
    CHECK(std::filesystem::exists(app.output / kCloseAgentPath));
}

TEST_CASE("Runner waits on forced close before construction finishes", "[.][rfd0109_startup][rfd0109_forced_close]")
{
    StartupFixture app;
    app.Start();
    const auto start = Clock::now();
    CHECK(app.frame->Close(true));
    CHECK(Clock::now() - start >= std::chrono::seconds(2));
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK_FALSE(wxGetApp().IsTrainingRunning());
    CHECK(app.Log().find("Run initialized.") == std::string::npos);
    CHECK(std::filesystem::exists(app.output / kCloseAgentPath));
}

TEST_CASE("Runner reports construction failure and still closes forcibly", "[.][rfd0109_startup][rfd0109_close_failure]")
{
    StartupFixture app;
    app.Start("agent.construction_fails = true\n");
    bool threw = false;
    try { app.frame->Close(true); }
    catch (...) { threw = true; }
    CHECK_FALSE(threw);
    if (threw) {
        app.exited = true;
        wxTheApp->CallOnExit();
        return;
    }
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK(app.Log().find("SlowInitTestAgent failed by agent.construction_fails.") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(app.output / kCloseAgentPath));
    app.exited = true;
    CHECK(wxTheApp->OnExit() == 1);
}

TEST_CASE("Runner can close an incomplete RunManager after construction", "[.][rfd0109_startup][rfd0109_incomplete_after]")
{
    StartupFixture app;
    app.Start("env.class_id = Rfd0109UnregisteredEnv\n");
    REQUIRE(app.Wait([&] { return app.Log().find("Failed to initialize RunManager.") != std::string::npos; }));
    REQUIRE(app.frame);
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK(app.frame->GetStatusBar()->GetStatusText(0) == "Run initialization failed");
    CHECK(app.frame->Close());
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK(app.Log().find("Failed to create env.") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(app.output / kCloseAgentPath));
    wxTheApp->CallAfter([] { wxTheApp->ExitMainLoop(); });
    CHECK(wxTheApp->OnRun() == 0);
    app.exited = true;
    CHECK(wxTheApp->OnExit() == 0);
}

TEST_CASE("Runner joins construction after CallOnExit deletes its windows", "[.][rfd0109_startup][rfd0109_exit]")
{
    StartupFixture app;
    app.Start();
    app.exited = true;
    const auto start = Clock::now();
    CHECK(wxTheApp->CallOnExit() == 0);
    CHECK(Clock::now() - start >= std::chrono::seconds(2));
    CHECK_FALSE(app.frame);
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    const auto log = app.Log();
    const std::regex elapsed(R"(SlowInitTestAgent waiting\. elapsed_ms=(\d+))");
    int last_elapsed = 0;
    for (auto it = std::sregex_iterator(log.begin(), log.end(), elapsed); it != std::sregex_iterator(); ++it)
        last_elapsed = std::stoi((*it)[1]);
    CHECK(last_elapsed >= 3000);
    CHECK(app.Log().find("Run initialized.") == std::string::npos);
    CHECK_FALSE(std::filesystem::exists(app.output / kCloseAgentPath));
    // 遅れて届いた完了通知はGUIへ触れない。
    wxTheApp->ProcessPendingEvents();
}

TEST_CASE("Runner closes an incomplete RunManager requested before delivery", "[.][rfd0109_startup][rfd0109_incomplete_before]")
{
    StartupFixture app;
    app.Start("env.class_id = Rfd0109UnregisteredEnv\n");
    // 完了通知を処理する前なので、構築自体の速さによらず初期化中である。
    CHECK_FALSE(app.frame->Close());
    REQUIRE(app.frame);
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK(app.Log().find("Failed to create env.") != std::string::npos);
    CHECK(app.Log().find("Failed to initialize RunManager.") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(app.output / kCloseAgentPath));
}

TEST_CASE("Runner returns failure after windows are deleted during construction", "[.][rfd0109_startup][rfd0109_exit_failure]")
{
    StartupFixture app;
    app.Start("agent.construction_fails = true\n");
    app.exited = true;
    const auto start = Clock::now();
    CHECK(wxTheApp->CallOnExit() == 1);
    CHECK(Clock::now() - start >= std::chrono::seconds(2));
    CHECK_FALSE(app.frame);
    CHECK_FALSE(wxGetApp().IsRunInitialized());
    CHECK_FALSE(std::filesystem::exists(app.output / kCloseAgentPath));
    wxTheApp->ProcessPendingEvents();
}

TEST_CASE("RFD0109 captures configuration from frozen inputs", "[.][rfd0109_config]")
{
    constexpr char kOutputVariable[] = "RFD0109_CONFIG_OUTPUT";
    const char* output_env = std::getenv(kOutputVariable);
    REQUIRE(output_env);
    const std::filesystem::path output(output_env);
    constexpr char kBaselineConfigDirectory[] = "baseline-config";
    const auto root = output / kBaselineConfigDirectory;
    std::filesystem::create_directories(output / kResolvedBeforeDirectory);
    for (const auto* env : {"GridMaze", "LunarLander", "Atari", "DropMerge"}) {
        const auto config = output / (std::string(env) + "-capture.txt");
        {
            std::ofstream stream(config);
            stream << "$include <" << root.generic_string() << "/_main.txt>\n"
                << "$include <" << root.generic_string() << '/' << env << ".txt>\n";
        }
        const anet::ConfigManager manager(config);
        const auto config_data = manager.GetConfigData();
        anet::json values = anet::json::object();
        for (const auto& [key, value] : config_data.Map()) values[key] = value;
        std::ofstream stream(output / kResolvedBeforeDirectory / (std::string(env) + ".json"));
        stream << values.dump(2) << '\n';
        REQUIRE(stream.good());
    }
}

TEST_CASE("Step rate reports live transitions and zero after the window expires", "[step_rate_window]")
{
    using namespace std::chrono_literals;
    const Clock::time_point start{};
    StepRateWindow rate;
    rate.Add(start, 0);
    CHECK_FALSE(rate.Sample(start));
    rate.Add(start, 90);
    rate.Add(start + 1s, 30);
    CHECK(rate.Sample(start + 1s) == 40.0);
    CHECK(rate.Sample(start + 3s) == 10.0);
    CHECK(rate.Sample(start + 4s) == 0.0);
    rate.Add(start + 5s, 15);
    CHECK(rate.Sample(start + 5s) == 5.0);
}

TEST_CASE("Runner status counts live evaluation transitions across runners", "[.][runner_step_status]")
{
    StartupFixture app;
    constexpr char kForegroundTag[] = "front";
    constexpr char kBackgroundTag[] = "back";
    constexpr int kForegroundLanes = 8;
    constexpr int kBackgroundLanes = 12;
    const auto eval_settings = [](const char* tag, int lanes) {
        return std::format("run.eval.[{0}].run_mode = eval\nrun.eval.[{0}].eval_batch_size = {1}\n"
            "run.eval.[{0}].eval_episodes = {1}\nrun.eval_schedule.[{0}].interval = 1000\n", tag, lanes);
    };
    app.Start("agent.construction_delay_ms = 0\napp.save_agent_on_close = false\n"
        + eval_settings(kForegroundTag, kForegroundLanes) + eval_settings(kBackgroundTag, kBackgroundLanes));
    auto* bar = app.frame->GetStatusBar();
    REQUIRE(bar->GetStatusText(RunnerFrame::kStepRateField) == "eval - steps/s    exp - steps/s    train - steps/s");
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    REQUIRE(wxGetApp().IsTrainingPaused());
    auto& run = wxGetApp().GetRunManager();
    auto train = run.GetTrainRunner();
    auto front = run.GetEvalRunner(kForegroundTag);
    auto back = run.GetEvalRunner(kBackgroundTag);
    auto panel_runner = run.GetEvalRunner(RunnerFrame::kEvalPanelRunnerName);
    auto* panes = wxAuiManager::GetManager(app.frame);
    auto* eval = dynamic_cast<EvalPanel*>(panes->GetPane(RunnerFrame::kEvalPaneName).window);
    auto* trace = dynamic_cast<EvalTracePanel*>(panes->GetPane(RunnerFrame::kEvalTracePaneName).window);
    REQUIRE(eval);
    REQUIRE(trace);
    panes->GetPane(trace).Show();
    panes->Update();

    // 同じ実通知の合計と、ステータスバーの3秒窓を突き合わせる。
    auto observer = std::make_shared<StepStatusObserver>(train);
    run.GetNotifier()->Attach(observer);
    REQUIRE_FALSE(observer->SampleRates().current.eval);
    const auto first_possible_step = Clock::now();
    auto background = std::async(std::launch::async, [&] { back->RunSession({}); });
    front->RunSession({});
    eval->DoStep();
    background.get();
    REQUIRE(panel_runner->GetCounts().exp_step == 1);
    eval->SetFps(60);
    eval->TogglePause();
    REQUIRE(app.Wait([&] { return panel_runner->GetCounts().exp_step >= 4; }));
    eval->TogglePause();
    const auto live_steps = panel_runner->GetCounts().exp_step;
    trace->MoveSelection(1);
    REQUIRE(trace->IsTraceMode());
    trace->MoveSelection(-1);
    CHECK(panel_runner->GetCounts().exp_step == live_steps);
    const auto total = front->GetCounts().exp_step + back->GetCounts().exp_step + live_steps;
    REQUIRE(front->GetCounts().exp_step >= kForegroundLanes);
    REQUIRE(back->GetCounts().exp_step >= kBackgroundLanes);

    app.frame->UpdateWindowUI();
    const auto display = bar->GetStatusText(RunnerFrame::kStepRateField).ToStdString();
    CAPTURE(display);
    CHECK(std::regex_match(display, std::regex(R"(eval ([0-9]{1,3}(,[0-9]{3})*) steps/s    exp \1 steps/s    train - steps/s)")));
    wxRect field;
    REQUIRE(bar->GetFieldRect(RunnerFrame::kStepRateField, field));
    const int typical_width = bar->GetTextExtent("eval 9,999 steps/s    exp 99,999 steps/s    train 999.99 steps/s").x;
    CHECK(field.width >= typical_width);

    // 学習の通知を挟んでも評価の合計だけが残る。表示の間引きによる取りこぼしや、バッチ数との取り違えも検出する。
    auto train_only = std::make_shared<StepStatusObserver>(train);
    run.GetNotifier()->Attach(train_only);
    train->DoStep();
    CHECK_FALSE(train_only->SampleRates().current.eval);
    run.GetNotifier()->Detach(train_only);

    // 手動Pause後に仕掛かり中の1ステップが完了し、次の画面更新より先にResumeする順序。
    anet::rl::RunnerThread trainer("PauseTest", train);
    anet::rl::StepCounts counts{.train_step = 1, .exp_step = 2};
    train_only->OnTrainStepCompleted(counts);
    train_only->SetTrainingPaused(trainer, true);
    const auto held = train_only->SampleRates();
    REQUIRE(held.at_pause);
    CHECK(held.at_pause->train == held.current.train);
    CHECK(held.at_pause->exp == held.current.exp);
    ++counts.train_step;
    counts.exp_step += 2;
    train_only->OnTrainStepCompleted(counts);
    train_only->SetTrainingPaused(trainer, true);
    const auto later = train_only->SampleRates();
    REQUIRE(later.at_pause);
    CHECK(later.at_pause->train == held.at_pause->train);
    CHECK(later.at_pause->exp == held.at_pause->exp);
    train_only->SetTrainingPaused(trainer, false);
    CHECK_FALSE(train_only->SampleRates().at_pause);

    REQUIRE(observer->GetTrainStatus().has_value());
    // 同じ Observer に学習側の完了を渡し、評価の実通知との合計を確かめる。
    observer->OnTrainStepCompleted(counts);
    const auto combined = observer->SampleRates().current;
    const auto rate = combined.eval;
    REQUIRE(combined.exp);
    REQUIRE(rate);
    CHECK(*rate >= 0);
    const double all_steps_per_second = static_cast<double>(total) / 3;
    if (Clock::now() - first_possible_step < std::chrono::seconds(3)) {
        CHECK(*rate == Catch::Approx(all_steps_per_second));
        CHECK(*combined.exp == Catch::Approx(static_cast<double>(total + counts.exp_step) / 3));
    } else {
        CHECK(*rate <= all_steps_per_second);
    }
    run.GetNotifier()->Detach(observer);
}

TEST_CASE("Runner step toolbar shows the total of training episodes", "[.][runner_step_toolbar]")
{
    StartupFixture app;
    app.Start("agent.construction_delay_ms = 0\napp.save_agent_on_close = false\nrun.train.num_envs = 2\n");
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    REQUIRE(wxGetApp().IsTrainingPaused());

    // 実画面の並び順で、見出しと値の欄を取り出す。
    auto* toolbar = wxAuiManager::GetManager(app.frame)->GetPane("StepToolBar").window;
    REQUIRE(toolbar);
    std::vector<std::string> labels;
    std::vector<wxTextCtrl*> values;
    for (auto* child : toolbar->GetChildren()) {
        if (const auto* label = dynamic_cast<wxStaticText*>(child)) labels.push_back(label->GetLabel().ToStdString());
        if (auto* value = dynamic_cast<wxTextCtrl*>(child)) values.push_back(value);
    }
    CHECK(labels == std::vector<std::string>{"exp", "episode"});
    REQUIRE(values.size() == 2);

    // 評価のエピソードが終わっても、学習の通知が届くまでは両欄とも未取得のままにする。
    constexpr int kMaxSteps = 1000;
    auto& run = wxGetApp().GetRunManager();
    auto eval = run.GetEvalRunner(RunnerFrame::kEvalPanelRunnerName);
    for (int i = 0; i < kMaxSteps && eval->GetCounts().episode_count == 0; ++i) eval->DoStep();
    REQUIRE(eval->GetCounts().episode_count > 0);
    app.frame->UpdateWindowUI();
    CHECK(values[0]->GetValue() == "-");
    CHECK(values[1]->GetValue() == "-");

    // 画面が写しを受け取った後の最初の通知が次の表示になり、通知はその step を数える前の値を持つ。
    auto train = run.GetTrainRunner();
    for (int i = 0; i < kMaxSteps && train->GetCounts().episode_count < 3; ++i) train->DoStep();
    app.frame->UpdateWindowUI();
    const auto counts = train->GetCounts();
    train->DoStep();
    app.frame->UpdateWindowUI();
    REQUIRE(counts.episode_count >= 3);
    REQUIRE(counts.train_step != counts.episode_count);
    CHECK(values[0]->GetValue() == std::to_string(counts.exp_step));
    CHECK(values[1]->GetValue() == std::to_string(counts.episode_count));
}

TEST_CASE("Paused training holds total experience while evaluation continues", "[.][paused_step_status]")
{
    close_drain_probe = std::make_shared<EvalNotifyHoldProbe>();
    StartupFixture app;
    constexpr int kPauseStep = 11;
    constexpr int kTrainLanes = 2;
    const auto start = Clock::now();
    app.Start(std::format("agent.class_id = {0}\napp.train_auto_start = true\n"
        "app.train_pause_step = {2}\nrun.train.num_envs = {3}\nrun.train.runner_type = pipeline\n"
        "app.save_agent_on_close = false\nrun.eval.[{1}].run_mode = eval\n"
        "run.eval_schedule.[{1}].interval = 1\nrun.eval_schedule.[{1}].warmup_count = 0\n"
        "run.eval_schedule.[{1}].use_background = true\n", kCloseDrainTestAgentClassId, kCloseDrainEvalTag,
        kPauseStep, kTrainLanes));
    REQUIRE(app.Wait([&] { return close_drain_probe->Held() && wxGetApp().IsTrainingPaused(); }));
    const auto display = [&] {
        app.frame->UpdateWindowUI();
        return app.frame->GetStatusBar()->GetStatusText(RunnerFrame::kStepRateField).ToStdString();
    };
    // 評価未計測で自動 Pause。exp の現在値は背景評価の終了後にゼロへ戻る。
    const std::regex stopped_training(R"(eval - steps/s    exp [0-9,]+( \(([0-9,]+)\) steps/s    train \(([0-9]+\.[0-9]{2})\) steps/s))");
    const std::string paused = display();
    std::smatch match;
    REQUIRE(std::regex_match(paused, match, stopped_training));
    const std::string held = match[1];
    const double train_rate = std::stod(match[3]);
    constexpr double kAllStepsRate = 3.67; // 11 / 3 を小数第2位まで丸めた表示値。
    CHECK(std::stoi(match[2]) <= std::lround(kPauseStep * kTrainLanes / 3.0));
    CHECK(train_rate <= kAllStepsRate);
    if (Clock::now() - start < std::chrono::seconds(3)) CHECK(train_rate == kAllStepsRate);
    const auto shows_rates = [&](const std::regex& live) {
        const auto text = display();
        return text.ends_with(held) && std::regex_match(text.substr(0, text.size() - held.size()), live);
    };
    close_drain_probe->Release();
    const std::regex evaluating(R"(eval [1-9][0-9,]* steps/s    exp [1-9][0-9,]*)");
    REQUIRE(app.Wait([&] { return shows_rates(evaluating); }));
    const std::regex idle(R"(eval 0 steps/s    exp 0)");
    REQUIRE(app.Wait([&] { return shows_rates(idle); }));

    // 次の手動 Pause には評価実績もある。両方の括弧と最新値を実画面で確認する。
    auto panel = wxGetApp().GetRunManager().GetEvalRunner(RunnerFrame::kEvalPanelRunnerName);
    wxGetApp().ToggleTraining();
    const std::regex running(R"(eval [0-9,]+ steps/s    exp [0-9,]+ steps/s    train [0-9,]+\.[0-9]{2} steps/s)");
    REQUIRE(app.Wait([&] { return std::regex_match(display(), running); }));
    auto* bar = app.frame->GetStatusBar();
    const auto message_rect = [&] {
        wxRect rect;
        REQUIRE(bar->GetFieldRect(0, rect));
        return rect;
    };
    for (int i = 0; i < 6; ++i) panel->DoStep();
    app.frame->UpdateWindowUI();
    const wxRect before_pause = message_rect();
    wxGetApp().PauseTraining();
    const std::string manual = display();
    CHECK(message_rect() == before_pause);
    const std::regex both(R"(eval [0-9,]+ (\([0-9,]+\)) steps/s    exp [0-9,]+ (\([0-9,]+\) steps/s    train \([0-9,]+\.[0-9]{2}\) steps/s))");
    REQUIRE(std::regex_match(manual, match, both));
    const std::string idle_display = "eval 0 " + match[1].str() + " steps/s    exp 0 " + match[2].str();
    wxRect field;
    REQUIRE(bar->GetFieldRect(RunnerFrame::kStepRateField, field));
    CHECK(field.width >= bar->GetTextExtent("eval 9,999 (9,999) steps/s    exp 99,999 (99,999) steps/s    train (999.99) steps/s").x);
    panel->DoStep();
    REQUIRE(app.Wait([&] { return display() == idle_display; }));
    const wxRect before_resume = message_rect();
    wxGetApp().ToggleTraining();
    REQUIRE(std::regex_match(display(), running));
    CHECK(message_rect() == before_resume);
    close_drain_probe.reset();
}

TEST_CASE("Runner keeps step status attached until background Eval drains on close", "[.][runner_close_drain]")
{
    // 背景評価の worker は学習と同じ Notifier の train observer 列を走査するので、
    // 終了処理が列を変えるのは排水の後でなければならない。
    close_drain_probe = std::make_shared<EvalNotifyHoldProbe>();
    StartupFixture app;
    app.Start(std::string("agent.class_id = ") + kCloseDrainTestAgentClassId + "\n"
        "app.train_auto_start = true\napp.save_agent_on_close = false\n"
        "run.eval.[" + kCloseDrainEvalTag + "].run_mode = eval\n"
        "run.eval_schedule.[" + kCloseDrainEvalTag + "].interval = 1\n"
        "run.eval_schedule.[" + kCloseDrainEvalTag + "].warmup_count = 0\n"
        "run.eval_schedule.[" + kCloseDrainEvalTag + "].use_background = true\n");
    // worker が通知の途中で止まっている間に、exp_exit と同じ強制 Close で閉じる。
    REQUIRE(app.Wait([] { return close_drain_probe->Held(); }));
    CHECK(app.frame->Close(true));
    CHECK(close_drain_probe->Released());
    REQUIRE(app.Wait([&] { return !app.frame; }));
    CHECK(app.Log().find(std::string("eval.[") + kCloseDrainEvalTag + "]: draining in-flight session on exit")
        != std::string::npos);
    close_drain_probe.reset();
}

TEST_CASE("RunnerApp requests training nn_trace only for active Conv2d recordings", "[.][rfd0170][rfd0170_startup]")
{
    constexpr const char* kRegistrationEnv = "ANET_RFD0170_IMAGE_REGISTRATION";
    const auto* registration_value = std::getenv(kRegistrationEnv);
    const int registration = registration_value ? std::stoi(registration_value) : 0;
    REQUIRE(registration >= 0);
    REQUIRE(registration <= 2);
    StartupFixture app;
    std::string overrides = "agent.construction_delay_ms = 0\napp.save_agent_on_close = false\n";
    if (registration != 0) {
        overrides += "metrics.image.[layers].type = Conv2d\nmetrics.image.[layers].interval = "
            + std::to_string(registration == 2 ? 1 : 0) + "\n";
    }
    app.Start(overrides);
    REQUIRE(app.Wait([] { return wxGetApp().IsRunInitialized(); }));
    auto runner = wxGetApp().GetRunManager().GetTrainRunner();
    auto notifier = runner->GetNotifier();
    auto count = std::make_shared<std::atomic<int>>(0);
    auto correct = std::make_shared<std::atomic<bool>>(true);
    auto observer = std::make_shared<anet::rl::FunctionTrainObserver>([count, correct, registration](const anet::rl::TrainEvent& event) {
        const bool traced = event.action_info->GetAuxData().contains(kRfd0170TraceInput);
        if (traced != (registration == 2)) correct->store(false);
        ++*count;
    });
    notifier->AttachScoped(observer, runner);
    wxGetApp().ToggleTraining();
    REQUIRE(app.Wait([&] { return count->load() >= 3; }));
    wxGetApp().PauseTraining();
    CHECK(correct->load());
    notifier->Detach(observer);
}

TEST_CASE("Shipped DefaultDQN configurations handle the Perception stack axis", "[.][shipped_config][rfd0161]")
{
    const auto repo = std::filesystem::current_path();
    const auto config_dir = repo / "apps/runner/config";
    std::ifstream manifest_file(repo / "src/core/base/testdata/rfd0072/manifest.json");
    REQUIRE(manifest_file.good());
    const auto manifest = anet::json::parse(manifest_file);
    const auto output_dir = repo / "out/test-tmp/rfd0161-shipped-config";
    std::filesystem::create_directories(output_dir);

    anet::rl::algo::InitDqn();
    anet::rl::env::InitCartPole();
    anet::rl::env::InitDropMerge();
    anet::rl::env::InitGridMaze();
    anet::rl::env::InitLunarLander();
#ifdef ANET_HAS_ATARI
    anet::rl::env::InitAtari();
#endif
    constexpr wxCmdLineEntryDesc description[] = {
        {wxCMD_LINE_PARAM, nullptr, nullptr, "key=value", wxCMD_LINE_VAL_STRING,
            wxCMD_LINE_PARAM_OPTIONAL | wxCMD_LINE_PARAM_MULTIPLE},
        {wxCMD_LINE_NONE},
    };
    int dqn_cases = 0;
    for (const auto& input : manifest.at("inputs")) {
        const auto id = input.at("id").get<std::string>();
        const auto env_name = input.at("env").get<std::string>();
        CAPTURE(id, env_name);
#ifndef ANET_HAS_ATARI
        if (env_name == "Atari") continue;
#endif
        const auto config_path = output_dir / (id + ".txt");
        {
            std::ofstream file(config_path);
            REQUIRE(file.good());
            file << "$include <" << (config_dir / "_main.txt").generic_string() << ">\n"
                << "$include <" << (config_dir / (env_name + ".txt")).generic_string() << ">\n";
            // 固定在庫から廃止された Run 名は、現行カタログの同じ Agent・Env・NN で組む。
            if (id == "atari-5") {
                file << "run.@nature_dqn : AtariEnv.$ = @classic > E1\n"
                    << "run.@nature_dqn : DefaultDQNAgent.$ = @baseline > A1 > @bf16 > @nature > A2 > A3\n"
                    << "run.@nature_dqn : DefaultDQNAgent.net.branch.[main_feature].$ = net.branch.@AtariNature\n"
                    << "run.@nature_dqn : DefaultDQNAgent.net.body.output.[skip_context] = main_feature\n";
            } else if (id == "atari-6") {
                file << "run.@classic_iqn_impala_x2 : AtariEnv.$ = @classic > E1\n"
                    << "run.@classic_iqn_impala_x2 : DefaultDQNAgent.$ = @baseline > @iqn > A1 > @bf16 > A2 > A3\n"
                    << "run.@classic_iqn_impala_x2 : DefaultDQNAgent.net.branch.[main_feature].$ = net.branch.@AtariImpalaX2\n";
            }
        }
        wxCmdLineParser command_line(description, wxString::FromUTF8(input.at("cli").get<std::string>()));
        REQUIRE(command_line.Parse(false) == 0);
        auto data = anet::ConfigManager(config_path, &command_line).GetConfigData();
        if (data.Get("agent.class_id") != "DefaultDQNAgent") continue;
        ++dqn_cases;

        // Network の構成はそのままに、構築に必要な Env と未使用の Replay の量を抑える。
        data.Set("DefaultDQNAgent.learner.replay_capacity", "8192");
        anet::MetricsLogger::Reset();
        anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(),
            anet::MetricsLoggerConfig{.runs_dir = output_dir.string(), .run_name_tmpl = id}, output_dir);
        struct MetricsReset {
            ~MetricsReset() { anet::MetricsLogger::Reset(); }
        } metrics_reset;
        anet::test::LogCaptureGuard logs;
        anet::log::ResetNotifications();
        anet::rl::InitRL(anet::rl::BackendConfig(data), data);
        anet::rl::BatchEnvBuilder env_factory(anet::rl::BatchEnvBuilderConfig(data), data);
        auto env = env_factory.CreateBatchEnv("rfd0161", 161);
        REQUIRE(env);
        anet::rl::DefaultAgentFactory agent_factory(
            anet::rl::DefaultAgentFactoryConfig(data), env->GetSpec(), env->GetBatchSpec(), data, 161);
        std::shared_ptr<anet::rl::Agent> agent;
        REQUIRE_NOTHROW(agent = agent_factory.CreateAgent(std::make_shared<anet::rl::Notifier>()));
        REQUIRE(agent);
        env->Shutdown();
        logs.Flush();
        for (const auto& record : logs.Records()) {
            if (record.level != wxLOG_Warning) continue;
            INFO(record.message);
            CHECK(record.message.find("does not declare handling the stack axis") == std::string::npos);
        }
    }
#ifdef ANET_HAS_ATARI
    CHECK(dqn_cases == 13);
#else
    CHECK(dqn_cases == 7);
#endif
}

TEST_CASE("Shipped DQN networks update and predict state values from environment observations", "[.][rfd0235_shipped][shipped_config]")
{
    namespace rl = anet::rl;
    constexpr char kBtr[] = "Atari-btrnet";
    constexpr char kLunar[] = "LunarLander";
    constexpr char kTrain[] = "train";
    const auto repo = std::filesystem::current_path();
    const auto configs = repo / "apps/runner/config";
    const auto output = repo / "out/test-tmp/rfd0235-shipped";
    std::filesystem::create_directories(output);
    rl::algo::InitDqn();
    rl::env::InitCartPole();
    rl::env::InitDropMerge();
    rl::env::InitGridMaze();
    rl::env::InitLunarLander();
#ifdef ANET_HAS_ATARI
    rl::env::InitAtari();
#endif
    for (const std::string id : {"CartPole", "GridMaze", kLunar, "DropMerge", "Atari", kBtr}) {
        DYNAMIC_SECTION(id) {
            const auto path = output / (id + ".txt");
            std::ofstream file(path);
            file << "$include <" << (configs / "_main.txt").generic_string() << ">\n"
                << "$include <" << (configs / (id.substr(0, id.find('-')) + ".txt")).generic_string() << ">\n";
            if (id == kBtr) file << "run.$ = run.@btrnet\n";
            file << "DefaultDQNAgent.state_value.enabled = true\n";
            file.close();
            auto data = anet::ConfigManager(path).GetConfigData();
            REQUIRE(data.Get<bool>("DefaultDQNAgent.state_value.enabled"));
            // 実運用の Network・学習バッチと設定を保ち、確保する Replay と環境数だけを小さくする。
            data.Set("DefaultDQNAgent.learner.replay_capacity", id == kLunar ? "65536" : "8192");
            anet::MetricsLogger::Reset();
            anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(),
                anet::MetricsLoggerConfig{.runs_dir = output.string(), .run_name_tmpl = id}, output);
            struct MetricsReset {
                ~MetricsReset() { anet::MetricsLogger::Reset(); }
            } reset;
            rl::InitRL(rl::BackendConfig(data), data);
            constexpr int lanes = 8;
            rl::BatchEnvBuilder builder(rl::BatchEnvBuilderConfig(data), data, lanes);
            const auto env = builder.CreateBatchEnv(kTrain, 235, lanes, rl::RunMode::Train);
            REQUIRE(env);
            rl::DefaultAgentFactory factory(rl::DefaultAgentFactoryConfig(data), env->GetSpec(), env->GetBatchSpec(), data, 235);
            const auto agent = factory.CreateAgent(std::make_shared<rl::Notifier>());
            const auto predict = agent->GetTensorDictFunction("state-value-net.forward");
            REQUIRE(predict);
            const auto actor = agent->CreateActor({.batch_env_spec = env->GetBatchSpec(), .env_spec = env->GetSpec(),
                .device = agent->GetDevice(), .seed = 235, .actor_key = kTrain});
            const auto learner = agent->CreateLearner();
            auto state = env->Reset()->state;
            rl::StepCounts step{.exp_step = 1000000};
            bool updated = false;
            for (int tick = 0; tick < 160 && !updated; ++tick) {
                const auto action = actor->MakeAction(step, state);
                const auto result = env->Step(action);
                step.exp_step += lanes;
                const auto updates = learner->UpdateFromBatch(step, {state, action, result->reward, result->next_state});
                state = result->continue_state;
                if (updates.empty()) continue;
                const auto known = updates.front()->GetScalar("state_value_return_known");
                REQUIRE(known);
                CHECK(std::isfinite(*known));
                updated = true;
            }
            REQUIRE(updated);
            const auto values = (*predict)(state.obs).At("state_value");
            CHECK(values.sizes() == torch::IntArrayRef({lanes, 1}));
            CHECK(torch::isfinite(values).all().item<bool>());
            env->Shutdown();
        }
    }
}

TEST_CASE("GPU nn_trace allocation is recorded through the evaluation Runner", "[.][rfd0170_memory]")
{
    constexpr const char* kConfigEnv = "ANET_RFD0170_MEMORY_CONFIG";
    constexpr const char* kOutputEnv = "ANET_RFD0170_MEMORY_OUTPUT";
    constexpr const char* kPeakBytes = "allocated_peak_bytes";
    const auto* config_path = std::getenv(kConfigEnv);
    const auto* output_path = std::getenv(kOutputEnv);
    REQUIRE(config_path);
    REQUIRE(output_path);
    REQUIRE(torch::cuda::is_available());
    const auto data = anet::ConfigManager(config_path).GetConfigData();
    const std::filesystem::path destination(output_path);
    anet::MetricsLoggerConfig logger{.runs_dir = (destination.parent_path() / "memory-runs").string(),
        .run_name_tmpl = "run_{t}_p170_memory"};
    anet::MetricsLogger::Reset();
    anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(), logger, destination.parent_path());
    struct MetricsLoggerResetGuard {
        ~MetricsLoggerResetGuard() { anet::MetricsLogger::Reset(); }
    } metrics_reset;
    // 製品と同じ設定・登録・Runnerを使い、学習とGUIの描画は動かさない。
    anet::rl::InitRL(anet::rl::BackendConfig(data), data);
    anet::rl::algo::InitDqn();
    anet::rl::algo::InitImageCls();
    const auto env = data.Get("env.class_id");
    if (env == "ImageClsEnv") anet::rl::env::InitImageCls();
#ifdef ANET_HAS_ATARI
    else if (env == "AtariEnv") anet::rl::env::InitAtari();
#endif
    else FAIL("Expected ImageClsEnv or AtariEnv");
    auto manager = std::make_shared<anet::rl::RunManager>(data);
    auto runner = manager->CreateEvalRunner("rfd0170_memory", data.Get("app.eval_panel.eval_config_tag"));
    const auto device = manager->GetAgent()->GetDevice();
    REQUIRE(device.is_cuda());
    const auto index = device.has_index() ? device.index() : c10::cuda::current_device();
    constexpr auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    const auto measure = [&](bool requested) {
        torch::cuda::synchronize(index);
        c10::cuda::CUDACachingAllocator::resetPeakStats(index);
        for (int step = 0; step < 100; ++step) runner->DoStep({.nn_trace = requested});
        torch::cuda::synchronize(index);
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(index);
        return anet::json{{"allocated_current_bytes", stats.allocated_bytes[aggregate].current},
            {"reserved_current_bytes", stats.reserved_bytes[aggregate].current},
            {kPeakBytes, stats.allocated_bytes[aggregate].peak}};
    };
    const auto before = measure(false);
    const auto after = measure(true);
    const anet::json result{{"environment", env}, {"steps_per_arm", 100},
        {"train_num_envs", manager->GetTrainRunner()->GetBatchEnv()->GetBatchSpec().num_envs},
        {"eval_num_envs", runner->GetBatchEnv()->GetBatchSpec().num_envs}, {"before", before}, {"after", after},
        {"peak_delta_bytes", after.at(kPeakBytes).get<int64_t>() - before.at(kPeakBytes).get<int64_t>()}};
    std::ofstream output(destination);
    REQUIRE(output.good());
    output << result.dump(2) << '\n';
    output.flush();
    REQUIRE(output.good());
    // 読み込みworkerを止め、通知が持つRunnerの参照を外してからRunを破棄する。
    runner->GetBatchEnv()->Shutdown();
    manager->GetTrainRunner()->Shutdown();
}
