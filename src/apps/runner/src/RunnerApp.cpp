// RunnerApp.cpp
#include "RunnerApp.hpp"
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <new>
#include <vector>
#include <wx/cmdline.h>
#include <wx/filename.h>
#include <wx/snglinst.h>
#include <wx/utils.h>
#include "anet/profile.hpp"
#include "anet/str_util.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/init.hpp"
#include "anet/log.hpp"
#include "anet/observers.hpp"
#include "anet/scaler.hpp"
#include "anet/exception.hpp"
#include "anet/env/LunarLander.hpp"
#include "anet/env/CartPole.hpp"
#include "anet/env/DropMerge.hpp"
#include "anet/env/GridMaze.hpp"
#include "anet/env/ImageCls.hpp"
#include "anet/algo/dqn.hpp"
#include "anet/algo/muzero.hpp"
#include "anet/algo/imagecls.hpp"
#include "anet/algo/ppo.hpp"
#ifdef ANET_HAS_ATARI
#include "anet/env/Atari.hpp"
#endif
#ifdef ANET_RUNNER_EXTRA_INIT
#include ANET_RUNNER_EXTRA_INIT_HEADER
#endif
#include "ErrorDialog.hpp"
#include "RunnerFrame.hpp"
#include "TrainPanel.hpp"
#include "EvalPanel.hpp"
#include "WorkspaceDialog.hpp"

namespace LOG = anet::log;

namespace runner_app_detail {

// ======================================================
// Runner の起動とログ
// ======================================================

constexpr int kTextLogFlushTimerId = wxID_HIGHEST + 100;
constexpr char kRunInitThreadName[] = "RunInitThread";
constexpr char kEvalMainView[] = "eval";

std::string PathToUtf8(const std::filesystem::path& path)
{
    const auto value = path.u8string();
    return std::string(reinterpret_cast<const char*>(value.data()), value.size());
}

}  // namespace runner_app_detail

namespace {

    // ======================================================
    // エラーの表示
    // ======================================================

    class NonModalLogTarget final : public wxLogStderr {
    protected:
        void DoLogRecord(wxLogLevel level, const wxString& message, const wxLogRecordInfo& info) override
        {
            if (notification_filter_.Accept(info)) wxLogStderr::DoLogRecord(level, message, info);
        }
    private:
        LOG::NotificationFilter notification_filter_;
    };
}

using namespace runner_app_detail;


wxDEFINE_EVENT(wxEVT_TRAINER_EXIT, wxCommandEvent);
wxDEFINE_EVENT(wxEVT_APP_TRAINER_SHUTDOWN, wxThreadEvent);


// ======================================================
// RunnerApp
// ======================================================

struct RunnerApp::Config : public anet::Config {
    std::string run_name = "run_{t}";
    std::string runs_dir = "runs";
    int log_flush_interval_ms = 500;
    int drain_timeout_sec = 3600;
    bool show_error_dialog = true;
    bool save_agent_on_close = true;
    bool train_auto_start = true;
    std::string main_view = kEvalMainView;
    int train_pause_step = -1;
    int train_exit_step = -1; //110000;
    int exp_pause_step = -1;
    int exp_exit_step = -1;

    anet::MetricsLoggerConfig metrics_logger;
    TrainPanelConfig train_panel;
    EvalPanelConfig eval_panel;

    Config(const anet::ConfigData& config_data, const std::string& prefix = "")
        : anet::Config(config_data, "app", prefix)
    {
        ANET_READ_CONFIG(config_data, run_name);
        ANET_READ_CONFIG(config_data, runs_dir);
        ANET_READ_CONFIG(config_data, log_flush_interval_ms);
        ANET_READ_CONFIG(config_data, drain_timeout_sec);
        ANET_READ_CONFIG(config_data, show_error_dialog);
        ANET_READ_CONFIG(config_data, save_agent_on_close);

        ANET_READ_CONFIG(config_data, train_auto_start);
        ANET_READ_CONFIG(config_data, main_view);
        GetMainView();
        ANET_READ_CONFIG(config_data, train_pause_step);
        ANET_READ_CONFIG(config_data, train_exit_step);
        ANET_READ_CONFIG(config_data, exp_pause_step);
        ANET_READ_CONFIG(config_data, exp_exit_step);

        ValidateRunsDir();
        ValidateLogFlushInterval();
        ValidateDrainTimeout();
        metrics_logger.runs_dir = runs_dir;
        metrics_logger.run_name_tmpl = run_name;
        ANET_READ_CONFIG(config_data, metrics_logger.video_codec);
        ANET_READ_CONFIG(config_data, metrics_logger.video_fps);
        ANET_READ_CONFIG(config_data, metrics_logger.use_png_dump);
        metrics_logger.full_keys = GetFullKeys().Extract("metrics_logger");
        metrics_logger.full_keys.CopyFieldFrom("runs_dir", GetFullKeys(), "runs_dir");
        metrics_logger.full_keys.CopyFieldFrom("run_name_tmpl", GetFullKeys(), "run_name");

        ANET_READ_CONFIG(config_data, train_panel.fps);
        ANET_READ_CONFIG(config_data, eval_panel.fps);
        ANET_READ_CONFIG(config_data, eval_panel.step_per_frame);
        ANET_READ_CONFIG(config_data, eval_panel.auto_start);
        ANET_READ_CONFIG(config_data, eval_panel.episode_end_border);
        ANET_READ_CONFIG(config_data, eval_panel.eval_config_tag);
        ANET_READ_CONFIG(config_data, eval_panel.model_sync.mode);
        ANET_READ_CONFIG(config_data, eval_panel.model_sync.frame_interval);
        ANET_READ_CONFIG(config_data, eval_panel.model_sync.time_interval_ms);
        ANET_READ_CONFIG(config_data, eval_panel.model_sync.episode_interval);
        train_panel.Validate();
        eval_panel.Validate();
        if (prefix.empty()) {
            // 有効側のapp.*を変えず、未選択のモードも同じ型付きの読み口へ通す。
            const Config online(config_data, "app.online");
            const Config batchrun(config_data, "app.batchrun");
        }
    }

    RunnerFrame::MainView GetMainView() const
    {
        // 同じ app の列挙設定と同じ正規化を行い、Frame へは解決済みの値を渡す。
        const auto normalized = anet::ToLower(anet::TrimCopy(main_view));
        if (normalized == "train") return RunnerFrame::MainView::Train;
        if (normalized == kEvalMainView) return RunnerFrame::MainView::Eval;
        if (normalized == "both") return RunnerFrame::MainView::Both;
        ANET_SYSTEM_ERROR("Invalid " << GetValidationKey("main_view") << ": value=" << main_view << " (expected: train, eval, both)");
        return RunnerFrame::MainView::Eval; // ANET_SYSTEM_ERROR が送出するため到達しない。
    }
private:
    std::string GetValidationKey(const std::string& key) const
    {
        return GetOverridePrefix().empty() ? MakeDefaultConfigKey(key) : MakeOverrideConfigKey(key);
    }

    void ValidateRunsDir() const
    {
        if (runs_dir.empty()) {
            ANET_SYSTEM_ERROR("Invalid config key " << GetValidationKey("runs_dir") << ": value must not be empty.");
        }
    }

    void ValidateLogFlushInterval() const
    {
        if (log_flush_interval_ms < 0) {
            ANET_SYSTEM_ERROR(
                "Invalid config key " << GetValidationKey("log_flush_interval_ms") << ": value=" << log_flush_interval_ms
                << " (expected: >= 0; 0 disables periodic flushing).");
        }
    }

    void ValidateDrainTimeout() const
    {
        if (drain_timeout_sec <= 0) {
            ANET_SYSTEM_ERROR(
                "Invalid config key " << GetValidationKey("drain_timeout_sec") << ": value=" << drain_timeout_sec
                << " (expected: positive integer > 0).");
        }
    }
};

RunnerApp::~RunnerApp()
{
    ShutdownNonModalErrorLogging();
}

void RunnerApp::SetupNonModalErrorLogging()
{
    if (non_modal_log_target_ != nullptr) {
        return;
    }

    // 解決済み設定以降の起動失敗を、既定の GUI logger ではなく stderr へ送る。
    auto log_target = std::make_unique<NonModalLogTarget>();
    previous_log_target_ = wxLog::SetActiveTarget(log_target.get());
    non_modal_log_target_ = std::move(log_target);
}

void RunnerApp::ShutdownNonModalErrorLogging()
{
    if (non_modal_log_target_ == nullptr) {
        return;
    }

    // UI logger が先に破棄されて stderr target へ戻った後、安全に元の target を復元する。
    wxLog::FlushActive();
    if (wxLog::GetActiveTarget() == non_modal_log_target_.get()) {
        wxLog* const detached_target = wxLog::SetActiveTarget(previous_log_target_);
        if (detached_target == non_modal_log_target_.get()) {
            non_modal_log_target_.reset();
        }
    } else {
        // 他 target がまだ参照している場合は、dangling を避けて process lifetime まで残す。
        non_modal_log_target_.release();
    }
    previous_log_target_ = nullptr;
}

std::filesystem::path GetConfigFilePath()
{
    return anet::GetExecutableConfigDir() / "_main.txt";
}

std::filesystem::path GetConfigFilePath(const wxCmdLineParser& cmdline)
{
    wxString config_path_arg;
    if (!cmdline.Found("config", &config_path_arg)) {
        return GetConfigFilePath();
    }

    std::filesystem::path config_path(config_path_arg.ToStdWstring());
    if (config_path.empty()) {
        ANET_SYSTEM_ERROR("Invalid command line option --config: value must not be empty.");
    }

    return config_path;
}

static wxCmdLineEntryDesc desc[] = {
    // kind,              short-name, long-name, usage,      type,                  flags
    //{ wxCMD_LINE_SWITCH, "v",         "verbose", "エラー表示を饒舌に" }, // wxCMD_LINE_SWITCH:A boolean argument of the program;    e.g. -v to enable verbose mode.
    //{ wxCMD_LINE_OPTION, "f",         "file",    "設定ファイルのパス" }, // wxCMD_LINE_OPTION:An argument with an associated value; e.g. -o filename
    {
        wxCMD_LINE_OPTION,
        "c",
        "config",
        "main config file path",
        wxCMD_LINE_VAL_STRING,
        0
    },
    {
        wxCMD_LINE_OPTION,
        "w",
        "workspace",
        "workspace path (relative paths use data/workspaces)",
        wxCMD_LINE_VAL_STRING,
        0
    },
    {
        wxCMD_LINE_SWITCH,
        nullptr,
        "select-workspace",
        "always show the workspace selection dialog",
        wxCMD_LINE_VAL_NONE,
        0
    },

    {
        wxCMD_LINE_PARAM,              // 種別：位置パラメータ
        nullptr,                       // 短いオプション名なし
        nullptr,                       // 長いオプション名なし
        "key=value pairs",             // 説明文
        wxCMD_LINE_VAL_STRING,         // 文字列として受け取る
        wxCMD_LINE_PARAM_OPTIONAL | wxCMD_LINE_PARAM_MULTIPLE      // 複数 OK
    },
    //{ wxCMD_LINE_PARAM,  NULL,        NULL,  "引数",     wxCMD_LINE_VAL_STRING, wxCMD_LINE_PARAM_OPTIONAL | wxCMD_LINE_PARAM_MULTIPLE },  // A parameter: a required program argument.
    //{ wxCMD_LINE_USAGE_TEXT, NULL,    NULL,    "AnetRLRunner.exe key1=value1 key2=value2" },     //  Additional usage text.
    { wxCMD_LINE_NONE } // 終了マーク
};

bool RunnerApp::OnInit()
{
    anet::ProfileThreadName th("MainThread");

    // 確保失敗の診断を最初に登録する。
    // bad_alloc は catch した時点で巻き戻り済みなので、失敗スレッド上で要求サイズを残す。
    anet::InstallAllocationFailureLogger();

    // wxWidgets初期化
    wxInitAllImageHandlers();
    // wxMSWのhandlerはvirtualではないため、問い合わせをこのアプリで明示的に受ける。
    Bind(wxEVT_QUERY_END_SESSION, &RunnerApp::OnQueryEndSession, this);

    // DarkModeサポート
    SetAppearance(Appearance::System);

    // 全体ログレベル設定
#if ANET_ENABLE_DEBUGINFO
    wxLog::SetLogLevel(wxLOG_Debug);
#else
    wxLog::SetLogLevel(wxLOG_Info);
#endif

    // メインスレッドでffmpeg実行する準備
    Bind(wxEVT_APP_EXECUTE_START, [&](wxThreadEvent& event) {
        anet::ExecuteStarter* executer = event.GetPayload<anet::ExecuteStarter*>();
        ANET_LOG_DEBUG("Executing command on main thread. command=" << executer->GetCommand());
        executer->OnMainStart();   // wxExecute 内部呼び出し
        });

    // コマンドライン引数解析
    wxCmdLineParser cmdline(desc, argc, (wchar_t**)argv);
    if (cmdline.Parse(true)) {
        return false;
    }

    // 起動入力を排他的に解決し、workspace モードでは config と Run 出力先を同じ箱へ束ねる。
    wxString config_arg;
    wxString workspace_arg;
    const bool has_config = cmdline.Found("config", &config_arg);
    const bool has_workspace = cmdline.Found("workspace", &workspace_arg);
    const bool select_workspace = cmdline.Found("select-workspace");
    const auto config_mode = anet::DetermineAppConfigMode(
        has_config, has_workspace, select_workspace);
    std::string startup_warning;
    std::string startup_info;

    if (config_mode == anet::AppConfigMode::DirectConfig) {
        startup_info = "Workspace resolution bypassed because --config was specified.";
        config_mgr_ = std::make_unique<anet::ConfigManager>(GetConfigFilePath(cmdline), &cmdline);
    } else {
        anet::WorkspaceService workspace_service(
            anet::GetDataRootDir(), anet::GetExecutableConfigDir(), anet::GetAppDataDir());
        std::optional<anet::WorkspacePaths> workspace;

        if (config_mode == anet::AppConfigMode::ExplicitWorkspace) {
            workspace = workspace_service.Resolve(workspace_arg.utf8_string(), true);
        } else if (select_workspace
            || !anet::runner::LoadWorkspaceDialogSkip(workspace_service.AppDataDir())) {
            const auto selection = anet::runner::ShowWorkspaceDialog(nullptr, workspace_service);
            if (!selection.has_value()) {
                return false;
            }
            anet::runner::SaveWorkspaceDialogSkip(
                workspace_service.AppDataDir(), selection->skip_dialog);
            workspace = workspace_service.Resolve(selection->input, true);
        } else {
            const auto history = workspace_service.LoadHistory();
            if (!history.empty()) {
                try {
                    workspace = workspace_service.Resolve(history.front(), false);
                } catch (const std::exception& e) {
                    startup_warning = "Last workspace is unavailable; falling back to _default. path=\""
                        + history.front() + "\" error=" + e.what();
                }
            }
            if (!workspace.has_value()) {
                workspace = workspace_service.Resolve("_default", true);
            }
        }

        workspace_service.RecordHistory(workspace->input);
        workspace_service.SaveLastWorkspace(*workspace);
        config_mgr_ = anet::CreateWorkspaceConfigManager(
            *workspace, anet::GetExecutableConfigDir(), &cmdline);
        const auto workspace_root_text = workspace->root.u8string();
        startup_info = "Workspace selected. input=\"" + workspace->input
            + "\" path="
            + std::string(
                reinterpret_cast<const char*>(workspace_root_text.data()),
                workspace_root_text.size());
    }
    auto config_data = config_mgr_->GetConfigData();

    // 不正値では既定 true のまま例外を送出し、構成名から表示方針を推測しない。
    show_error_dialog_ = config_data.Get<bool>("app.show_error_dialog", true);
    if (!show_error_dialog_) {
        SetupNonModalErrorLogging();
    }

    // RunnerApp設定生成
    config_ = std::make_unique<RunnerApp::Config>(config_data);
    save_agent_on_close_ = config_->save_agent_on_close;

    // MetricsLogger
    anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(), config_->metrics_logger, anet::GetDataRootDir());
    standard_stream_logger_.Start(GetRunDir());
    anet::MetricsLogger::Instance()->Log("config_data", config_data.ToJson());
    anet::MetricsLogger::Instance()->Log("config_data", config_data);
    anet::MetricsLogger::Instance()->Log("config_resolution", config_mgr_->GetResolutionJson());

    // ライブラリ初期化
	anet::rl::BackendConfig backend_config(config_data);
	anet::rl::InitRL(backend_config, config_data);

	// ENV初期化
    anet::rl::env::InitLunarLander();
    anet::rl::env::InitCartPole();
    anet::rl::env::InitDropMerge();
    anet::rl::env::InitGridMaze();
    anet::rl::env::InitImageCls();
    anet::rl::algo::InitDqn();
    anet::rl::algo::InitMuZero();
    anet::rl::algo::InitImageCls();
    anet::rl::algo::InitPpo();
#ifdef ANET_HAS_ATARI
    anet::rl::env::InitAtari();
#endif
#ifdef ANET_RUNNER_EXTRA_INIT
    // 外のビルドが足した Env・Agent を登録する（src/apps/runner/CMakeLists.txt の ANET_RUNNER_EXTRA_*）。
    ANET_RUNNER_EXTRA_INIT();
#endif

    // RunnerFrame生成
    wxString frame_title = anet::MetricsLogger::Instance()->GetRunName() + " - ANET RL Runner";
    frame_ = new RunnerFrame(frame_title, config_->train_panel, config_->eval_panel, config_->GetMainView());

    // ログ初期化
    SetupLogging();

    // workspace 確定中の通知は、wxLogGUI ではなく UI と Run file のログへ送る。
    if (!startup_warning.empty()) {
        LOG::warn_once() << startup_warning;
    }
    if (!startup_info.empty()) {
        LOG::info() << startup_info;
    }
    standard_stream_logger_.LogStatus();

    // RunNameを記録
    //this->WriteLastRunName(anet::MetricsLogger::Instance()->GetRunName());

    // RunnerFrame表示
    frame_->Show();

    // Configをダンプ
    LOG::info() << "RunnerApp config=" << config_->ToString();
    anet::MetricsLogger::Instance()->Log(*config_);

    // 構築中もイベントループを回す。GUIとrun_manager_にはworkerから触れない。
    run_init_started_ = std::chrono::steady_clock::now();
    LOG::info() << "Initializing run in background.";
    frame_->SetStatusText("Initializing run...");
    run_init_thread_ = std::thread([this, config_data] {
        try {
            anet::ProfileThreadName thread_name(kRunInitThreadName);
            ANET_PROFILE_SCOPE_FULL(construction, "RunnerApp::ConstructRunManager");
            constructed_run_manager_ = std::make_shared<anet::rl::RunManager>(
                config_data, std::vector<std::string>{RunnerFrame::kEvalPanelRunnerName});
        } catch (...) {
            StoreCurrentException();
            run_construction_failed_ = true;
        }
        CallAfter([this] { OnRunConstructionComplete(); });
    });
    run_initializing_ = true;
    return true;
}

void RunnerApp::ReceiveRunConstructionResult()
{
    ANET_PROFILE_FUNC();
    // joinをworkerとの同期境界にし、完成した結果だけをmainへ公開する。
    run_init_thread_.join();
    // 通知と強制Closeのどちらが先でも、この受領で初期化中を終える。
    run_initializing_ = false;
    run_manager_ = std::move(constructed_run_manager_);
    if (run_construction_failed_) RethrowStoredException();
    if (run_manager_->GetStatus() != anet::rl::RunnerStatus::RUNNING) {
        LOG::error() << "Failed to initialize RunManager.";
    }
}

void RunnerApp::OnRunConstructionComplete()
{
    // 強制Closeの受領後やOnExit後に届いた通知は、結果やGUIへ触れない。
    if (exiting_ || !run_initializing_) return;
    ReceiveRunConstructionResult();
    // 終了要求があれば表示用Evalの準備も学習開始も行わずに閉じる。
    if (close_requested_) {
        frame_->Close(true);
        return;
    }
    // 強制Close・OnExitの受領ではframeが消えている場合があるため、表示はこの経路だけで更新する。
    if (run_manager_->GetStatus() == anet::rl::RunnerStatus::RUNNING) {
        CompleteRunInitialization();
    } else {
        frame_->SetStatusText("Run initialization failed");
    }
}

bool RunnerApp::PrepareRunClose(bool can_veto)
{
    if (!run_initializing_) return true;
    if (can_veto) {
        if (!close_requested_) {
            close_requested_ = true;
            LOG::info() << "Close requested during initialization. The window will close when RunManager construction finishes.";
            FlushTextLog();
        }
        return false;
    }
    try {
        ReceiveRunConstructionResult();
    } catch (...) {
        // Closeを完遂する前に報告する。後から届く通知には投げ直しを任せない。
        OnUnhandledException();
    }
    return true;
}

void RunnerApp::OnQueryEndSession(wxCloseEvent& event)
{
    // OSの問い合わせを通常のCloseへ渡すとD7のvetoでログオフも止まる。
    // 初期化中だけ拒否できないCloseへ通し、構築を待ってから閉じる。
    if (run_initializing_) {
        frame_->Close(true);
        return;
    }
    wxApp::OnQueryEndSession(event);
}

void RunnerApp::CompleteRunInitialization()
{
    ANET_PROFILE_FUNC();
    const auto config_data = config_mgr_->GetConfigData();

    // DefaultViewFactory
    view_factory_ = std::make_unique<anet::rl::gui::DefaultViewFactory>(config_data);

    // Trainer初期化
    InitTrainer();

    // ImageProviderManager
    auto notifier = run_manager_->GetNotifier();
    auto agent = run_manager_->GetAgent();
    auto env_spec = run_manager_->GetTrainRunner()->GetBatchEnv()->GetSpec();
    auto train_runner = run_manager_->GetTrainRunner();
    img_prov_mgr_ = std::make_unique<anet::rl::ImageProviderManager>(env_spec, notifier);
    img_prov_mgr_->CreateAndRegister(config_data, agent, train_runner);
    // 録画する Conv2d が登録された Run だけ、学習の全 step で中間出力を求める。
    const auto image_entries = img_prov_mgr_->List();
    const anet::rl::MakeActionOptions make_action_options{.nn_trace = std::any_of(
        image_entries.begin(), image_entries.end(), [](const auto& entry) {
            return entry.config.type == anet::rl::kImageType_Conv2d && entry.config.interval >= 1;
        })};

    // Trainer初期化後のUI初期化
    step_status_observer_ = std::make_shared<StepStatusObserver>(train_runner);
    frame_->Initialize(run_manager_, step_status_observer_);

    // ログ
    run_manager_->GetNotifier()->LogObservers();

    // アプリ側の画像登録とpanel接続まで読み終え、最初のstepより前に確定する。
    anet::WarnUnreadConfigKeys(config_data);

    // Trainerスレッド生成
    trainer_thread_ = std::make_unique<anet::rl::RunnerThread>(
        "TrainThread",
        run_manager_->GetTrainRunner(),
        [this](const anet::rl::StepCounts& counts)   // pre_train_step_func
        {
            const auto& train_step = counts.train_step;
            const auto& exp_step = counts.exp_step;

            // Train終了判定
            if ((config_->train_exit_step > 0) && (train_step >= config_->train_exit_step)) {
                wxQueueEvent(wxTheApp->GetTopWindow(), new wxCommandEvent(wxEVT_TRAINER_EXIT)); // Mainスレッドに終了要求
                return anet::rl::ControlSignal::STOP;    // Train終了
            }
            if ((config_->exp_exit_step > 0) && (exp_step >= config_->exp_exit_step)) {
                wxQueueEvent(wxTheApp->GetTopWindow(), new wxCommandEvent(wxEVT_TRAINER_EXIT)); // Mainスレッドに終了要求
                return anet::rl::ControlSignal::STOP;    // Train終了
            }

            // 自動Pause
            if ((config_->train_pause_step > 0) && (train_step >= config_->train_pause_step) && !auto_pause_done_) {
                auto_pause_done_ = true;    // 一回だけ自動
                step_status_observer_->SetTrainingPaused(*trainer_thread_, true);
                LOG::info() << "Training paused automatically";
                wxGetApp().GetMainFrame()->SetStatusText("Training paused automatically");
                wxGetApp().FlushRunOutputs();
                return anet::rl::ControlSignal::BREAK;
            }
            if ((config_->exp_pause_step > 0) && (exp_step >= config_->exp_pause_step) && !auto_pause_done_) {
                auto_pause_done_ = true;    // 一回だけ自動
                step_status_observer_->SetTrainingPaused(*trainer_thread_, true);
                LOG::info() << "Training paused automatically";
                wxGetApp().GetMainFrame()->SetStatusText("Training paused automatically");
                wxGetApp().FlushRunOutputs();
                return anet::rl::ControlSignal::BREAK;
            }

            return anet::rl::ControlSignal::CONTINUE;
        },
        [this](const anet::rl::StepCounts& counts) {
            step_status_observer_->OnTrainStepCompleted(counts);
            return anet::rl::ControlSignal::CONTINUE;
        },
        [this]() {  // exception_func
            wxGetApp().StoreCurrentException();
            wxGetApp().CallAfter([] { wxGetApp().RethrowStoredException(); });
        },
        make_action_options
    );

    // 永続化
    //SaveAgent("agent_init.anet");

    // Train開始！
    if (!config_->train_auto_start) {
        step_status_observer_->SetTrainingPaused(*trainer_thread_, true);
        FlushRunOutputs();
    }
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - run_init_started_).count();
    LOG::info() << "Run initialized. elapsed_sec=" << std::fixed << std::setprecision(2) << elapsed;
    trainer_thread_->Start();
    run_initialized_ = true;
    // 起動中の表示を、学習を始めたか待っているかの表示へ置き換える。
    frame_->SetStatusText(config_->train_auto_start ? "Training started" : "Run initialized");
}

std::filesystem::path RunnerApp::GetRunDir()
{
    return anet::MetricsLogger::Instance()->GetRunDir();
}

void RunnerApp::SetupLogging()
{
    std::filesystem::path run_dir = GetRunDir();
    auto run_name = anet::MetricsLogger::Instance()->GetRunName();
    std::filesystem::create_directories(run_dir); // 念のためディレクトリ作成
    std::filesystem::path log_file_path = run_dir / (run_name + ".log");

    // ファイルを追記モードで開く（パス自体に日本語が含まれても安全なようにwstringを使用）
    FILE* log_file = wxFopen(log_file_path.wstring(),"a");

    if (log_file) {
        // 標準の wxLogStderr ではなく、UTF-8専用ロガーを生成
        wxLog* file_logger = new anet::log::FileLogger(log_file);
        file_logger->SetFormatter(new anet::log::LogFormatter(/*enable_timestamp=*/true));

        // 既存のUIロガー(LogPanel等)を維持したまま、ファイルロガーをチェーンに追加
        run_log_chain_ = new wxLogChain(file_logger);

        // 表示FPSと独立した周期で、RunName.logだけを外部から読める状態へ近づける。
        if (config_->log_flush_interval_ms > 0) {
            text_log_flush_timer_.SetOwner(this, kTextLogFlushTimerId);
            Bind(wxEVT_TIMER, &RunnerApp::OnTextLogFlushTimer, this, kTextLogFlushTimerId);
            text_log_flush_timer_.Start(config_->log_flush_interval_ms);
        }
    }
}

void RunnerApp::FlushRunOutputs()
{
    // 標準出力とメトリクスは、pause/saveなどの明示的な即時境界でのみflushする。
    standard_stream_logger_.Flush();
    anet::MetricsLogger::Instance()->Flush();

    // RunName.logを含むwxLogは、メインスレッドで保留分までまとめて排出する。
    FlushTextLog();
}

void RunnerApp::FlushTextLog()
{
    if (wxThread::IsMain()) {
        wxLog::FlushActive();
        return;
    }

    CallAfter([] {
        wxLog::FlushActive();
    });
}

void RunnerApp::OnTextLogFlushTimer(wxTimerEvent& WXUNUSED(event))
{
    // timerはtext log専用とし、metrics/stdoutのI/O周期を増やさない。
    ANET_PROFILE_SCOPE(text_log_flush);
    FlushTextLog();
}

void RunnerApp::ShutdownRunLogging()
{
    // shutdown開始後に周期イベントがfile loggerへ触れないよう先に停止する。
    text_log_flush_timer_.Stop();

    if (run_log_chain_ == nullptr) {
        return;
    }

    // CallOnExitはLogPanelを先に削除し、以前のtargetへ戻す。残ったchainを
    // file専用にしてから保留ログを排出し、削除済みpanelへは渡さない。
    wxLog* const active_target = wxLog::GetActiveTarget();
    const bool ui_detached = active_target != run_log_chain_;
    if (ui_detached) {
        run_log_chain_->DetachOldLog();
        wxLog::SetActiveTarget(run_log_chain_);
    }
    FlushRunOutputs();

    wxLogChain* const run_log_chain = run_log_chain_;
    run_log_chain_ = nullptr;
    wxLog* const detached_chain = wxLog::SetActiveTarget(run_log_chain->GetOldLog());
    if (detached_chain == run_log_chain) {
        delete detached_chain;
    }
    if (ui_detached) wxLog::SetActiveTarget(active_target);
}

int64_t RunnerApp::SaveAgent(const std::filesystem::path& file_path)
{
    auto log_file_path = file_path.lexically_relative(anet::GetExecutableRootDir());
    if (log_file_path.empty()) {
        log_file_path = file_path;
    }
    const auto log_file_path_str = PathToUtf8(log_file_path);
    const auto archive_name = PathToUtf8(file_path);

    LOG::info() << "Started saving agent: file=" << log_file_path_str;
    FlushTextLog();

    wxBusyCursor busy_cursor;

    // 保存先を開き、serialization・flush・close の各段階を明示的に検証する。
    auto agent = GetRunManager().GetAgent();
    std::ofstream os(file_path, std::ios::binary);
    if (!os) {
        ANET_SYSTEM_ERROR("Failed to open agent save file: file=" << archive_name
            << " stage=open");
    }

    int64_t size;
    try {
        anet::OutputArchive archive(os, archive_name);
        size = agent->Save(archive);
    } catch (const std::exception& e) {
        ANET_SYSTEM_ERROR("Failed to serialize agent save file: file=" << archive_name
            << " stage=serialize error=" << e.what());
    } catch (...) {
        ANET_SYSTEM_ERROR("Failed to serialize agent save file: file=" << archive_name
            << " stage=serialize error=unknown exception");
    }

    os.flush();
    if (!os) {
        ANET_SYSTEM_ERROR("Failed to flush agent save file: file=" << archive_name
            << " stage=flush");
    }
    os.close();
    if (os.fail()) {
        ANET_SYSTEM_ERROR("Failed to close agent save file: file=" << archive_name
            << " stage=close");
    }

    if (size == 0) {
        LOG::warn_once(log_file_path_str) << "Agent save produced zero bytes; Save may be unimplemented: file="
            << log_file_path_str;
    }
    LOG::info() << "Finished saving agent: file=" << log_file_path_str << " size=" << size << " bytes";
    return size;
}

bool RunnerApp::IsTrainingPaused() const
{
    return trainer_thread_ == nullptr || trainer_thread_->IsPaused();
}

bool RunnerApp::IsTrainingRunning() const
{
    return trainer_thread_ != nullptr && trainer_thread_->IsRunning();
}

void RunnerApp::ToggleTraining()
{
    SetTrainingPaused(!trainer_thread_->IsPaused());
}

void RunnerApp::PauseTraining()
{
    // 「止まっていること」を要求する操作 (Save 等) から呼ぶ。既に pause 済みなら何もしない。
    if (trainer_thread_ == nullptr || trainer_thread_->IsPaused()) return;
    SetTrainingPaused(true);
}

void RunnerApp::SetTrainingPaused(bool paused)
{
    // pause/resume はログ・status bar・出力 flush まで含めて 1 つの操作として扱う。
    std::string log_str;
    if (paused) {
        step_status_observer_->SetTrainingPaused(*trainer_thread_, true);
        log_str = "Training paused";
    } else {
        step_status_observer_->SetTrainingPaused(*trainer_thread_, false);
        log_str = "Training resumed";
    }
    LOG::info() << log_str;
    GetMainFrame()->SetStatusText(log_str);
    GetMainFrame()->UpdateWindowUI();
    FlushRunOutputs();
}

void RunnerApp::StopTraining()
{
    if (trainer_thread_ != nullptr) trainer_thread_->Stop();
}

void RunnerApp::RestartTrainingAfterCloseVeto(bool paused)
{
    if (trainer_thread_ == nullptr || trainer_thread_->IsRunning()) return;

    // close 判定前の pause 状態を復元してから、同じ thread object を再始動する。
    step_status_observer_->SetTrainingPaused(*trainer_thread_, paused);
    trainer_thread_->Start();
    const std::string status = paused ? "Training remains paused" : "Training resumed";
    LOG::info() << status;
    GetMainFrame()->SetStatusText(status);
}

bool RunnerApp::WillBlockOnDrain() const
{
    return run_manager_ != nullptr && run_manager_->GetNotifier()->WillBlockOnShutdown();
}

void RunnerApp::DrainBackgroundObservers(anet::rl::ShutdownMode mode)
{
    if (drain_completed_ || run_manager_ == nullptr) return;

    // 全 observer が同じ絶対 deadline を共有し、排水全体の時間を有界にする。
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::seconds(config_->drain_timeout_sec);
    LOG::info() << "Draining background observers: mode="
        << (mode == anet::rl::ShutdownMode::WAIT ? "wait" : "cancel")
        << " timeout=" << config_->drain_timeout_sec << "s";
    run_manager_->GetNotifier()->Shutdown(deadline, mode);
    drain_completed_ = true;
}

int RunnerApp::OnRun()
{
    const int exit_code = wxApp::OnRun();
    try {
        // 最終終了だけで学習threadをjoinし、最後の学習の失敗を終了コードへ反映する。
        // 通常のStop/再開ではRunnerをShutdownせず、既存の再開契約を保つ。
        if (trainer_thread_ != nullptr) trainer_thread_->Stop();
        if (run_manager_ != nullptr && run_manager_->GetStatus() == anet::rl::RunnerStatus::RUNNING) {
            run_manager_->GetTrainRunner()->Shutdown();
        }
    } catch (...) {
        // 終了時のworker失敗も、既存の報告経路と終了コードへ反映する。
        OnUnhandledException();
    }
    if (exit_code != 0) {
        return exit_code;
    }
    return fatal_error_seen_ ? 1 : 0;
}

int RunnerApp::OnExit()
{
    exiting_ = true;
    if (run_init_thread_.joinable()) {
        run_init_thread_.join();
        run_initializing_ = false;
        // 確定終了では表示できるGUIが残っていない。例外は消費して終了値へ反映する。
        if (run_construction_failed_) {
            try { RethrowStoredException(); }
            catch (...) { fatal_error_seen_ = true; }
        }
        constructed_run_manager_.reset();
    }
    if (trainer_thread_ != nullptr) {
        trainer_thread_->Stop();
    }
    DrainBackgroundObservers(anet::rl::ShutdownMode::WAIT);
    ShutdownRunLogging();
    anet::MetricsLogger::Reset();
    standard_stream_logger_.Flush();
    standard_stream_logger_.Stop();
    return fatal_error_seen_ ? 1 : 0;
}

void RunnerApp::showFatalError()
{
    try {
        // 現在発生している例外を再スローして型を特定する
        throw;
    } catch (const anet::AnetException& e1) {
        auto msg = wxString::FromUTF8(e1.what());
        auto detail = wxString::FromUTF8(e1.stack_trace());
        ReportError(msg, detail, show_error_dialog_);
    } catch (const std::bad_alloc& e) {
        // bad_alloc の what() は "bad allocation" だけなので、
        // new handler が失敗時点で記録した要求サイズを detail に添える。
        const auto info = anet::GetAllocationFailureInfo();
        wxString detail;
        if (info.failure_count == 0) {
            detail = "No operator new failure was recorded. "
                "The allocation failed in another allocator.";
        } else {
            detail = wxString::Format(
                "requested_bytes=%llu\nfailure_count=%llu\n"
                "See stderr.log for the allocation stack trace.",
                static_cast<unsigned long long>(info.last_request_bytes),
                static_cast<unsigned long long>(info.failure_count));
        }
        ReportError(wxString::FromUTF8(e.what()), detail, show_error_dialog_);
    } catch (const std::exception& e) {
        auto msg = wxString::FromUTF8(e.what());
        ReportError(msg, wxEmptyString, show_error_dialog_);
    } catch (...) {
        ReportError("Unknown exception.", wxEmptyString, show_error_dialog_);
    }
}

bool RunnerApp::OnExceptionInMainLoop()
{
    fatal_error_seen_ = true;
    showFatalError();
    return false;
}

void RunnerApp::OnUnhandledException()
{
    fatal_error_seen_ = true;
    showFatalError();
}

void RunnerApp::InitTrainer()
{
    // TrainObserver
    run_manager_->GetNotifier()->Attach<anet::rl::FunctionTrainObserver>(
        [](const anet::rl::TrainEvent&)
        {
            ANET_PROFILE_SCOPE_FULL(function_train_observer, "FunctionTrainObserver");

        }, "RunnerApp");

    // LearnObserver
    run_manager_->GetNotifier()->Attach<anet::rl::FunctionLearnObserver>(
        [](const anet::rl::LearnEvent& event)
        {
            // Learnログ
            if (event.counts.learn_step % 100 == 0) {
                auto train_step = event.counts.train_step;
                auto learn_step = event.counts.learn_step;
                auto exp_step = event.counts.exp_step;

                LOG::info() << "train_step=" << train_step << " exp_step=" << exp_step << " learn_step=" << learn_step;

                auto obs_norm_stat_mean = event.agent->GetTensor(anet::rl::ObservationNormalizer::kKeyMean);
                auto obs_norm_stat_std = event.agent->GetTensor(anet::rl::ObservationNormalizer::kKeyStd);

                if (obs_norm_stat_mean.has_value() && obs_norm_stat_mean) {
                    LOG::info() << "obs_norm_stat_mean=" << anet::ToString(*obs_norm_stat_mean);
                }
                if (obs_norm_stat_std.has_value()) {
                    LOG::info() << "obs_norm_stat_std=" << anet::ToString(*obs_norm_stat_std);
                }
            }

        }, "RunnerApp");
}

std::shared_ptr<anet::rl::gui::View> RunnerApp::CreateExperinceView(wxWindow* parent)
{
    auto env_class_id = run_manager_->GetEnvClassId();
    auto notifier = run_manager_->GetNotifier();
    auto view = view_factory_->CreateView(parent, env_class_id, notifier);
    if (view == nullptr) {
        LOG::error() << "Failed to create view. env_class_id=" << env_class_id;
        return nullptr;
    }
    return view;
}

bool RunnerApp::WriteLastRunName(const std::string& run_name) const
{
    // 保存先ディレクトリ（var）のパスを作成・取得
    //wxFileName dir(anet::GetExecutableRootDir().string(), "");
    //LOG::info() << "fn1=" << fn.GetFullPath().c_str();
    //fn.AppendDir("var");
    //LOG::info() << "dir=" << dir.GetFullPath().c_str();

    // ディレクトリがなければ作成
    //if (!dir.DirExists()) {
        //dir.Mkdir(wxPATH_MKDIR_FULL);
    //}

    // ファイル名を設定
    wxFileName fn(wxString(anet::GetAppDataDir().wstring()), "runname.txt");
    wxString file_path = fn.GetFullPath();
    //LOG::info() << "file_path=" << file_path;

    // ファイルごとに固有のロック名を作成
    wxSingleInstanceChecker lock(file_path);

    // 他のプロセスが掴んでいたら待機
    int attempts = 0;
    const int maxAttempts = 50; // 最大5秒待機 (100ms * 50)
    while (lock.IsAnotherRunning()) {
        if (++attempts > maxAttempts) {
			ANET_SYSTEM_ERROR("Failed to acquire lock for writing last run name after multiple attempts.");
            return false;
        }
        wxMilliSleep(100);
    }

    // ファイルを新規作成(無ければ)して開く
    wxFile file;
    if (file.Create(file_path, true)) {
        file.Write(run_name);
        file.Close();
    } else {
        ANET_SYSTEM_ERROR("Failed to create or open file for writing runname.txt.");
        return false;
	}
        
    return true;
}

wxIMPLEMENT_APP(RunnerApp);
