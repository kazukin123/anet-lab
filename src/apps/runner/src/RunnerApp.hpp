// RunnerApp.hpp

#pragma once

#include <memory>
#include <optional>
#include <filesystem>
#include <chrono>
#include <thread>
#include <wx/app.h>
#include <wx/log.h>
#include <wx/timer.h>
#include "anet/config.hpp"
#include "anet/trainer.hpp"
#include "anet/gui.hpp"
#include "anet/image.hpp"

#include "anet/app_util.hpp"
#include "RunnerFrame.hpp"


//bool IsDarkMode() {
//    // 背景色の明るさ(Luminance)を取得して判定
//    wxColour bg = wxSystemSettings::GetColour(wxSYS_COLOUR_WINDOW);
//    // 平均輝度が0.5未満ならダークモードとみなす
//    return ((0.299 * bg.Red() + 0.587 * bg.Green() + 0.114 * bg.Blue()) / 255.0) < 0.5;
//}

wxDECLARE_EVENT(wxEVT_TRAINER_EXIT, wxCommandEvent);
wxDECLARE_EVENT(wxEVT_APP_TRAINER_SHUTDOWN, wxThreadEvent);

class RunnerApp final : public wxApp {
public:
    ~RunnerApp() override;

    bool OnInit() override;
    int OnRun() override;
    int OnExit() override;
public:
    bool OnExceptionInMainLoop() override;
    void OnUnhandledException() override;
    void OnQueryEndSession(wxCloseEvent& event);
public:
    void ToggleTraining();
    void PauseTraining();
    void StopTraining();
    void RestartTrainingAfterCloseVeto(bool paused);
    bool IsTrainingPaused() const;
    bool IsTrainingRunning() const;
    bool IsRunInitialized() const { return run_initialized_; }
public:
    bool PrepareRunClose(bool can_veto);
    bool WillBlockOnDrain() const;
    void DrainBackgroundObservers(anet::rl::ShutdownMode mode);
public:
    anet::ConfigData GetConfigData() const { return config_mgr_->GetConfigData(); }
    anet::rl::RunManager& GetRunManager() { return *run_manager_; }
    std::shared_ptr<anet::rl::gui::View> CreateExperinceView(wxWindow* parent);
	wxFrame* GetMainFrame() { return frame_; }
    
    std::filesystem::path GetRunDir();
public:
    int64_t SaveAgent(const std::filesystem::path& file_path);
    void FlushRunOutputs();
    void ShutdownRunLogging();
public:
    bool ShouldShowErrorDialog() const { return show_error_dialog_; }
    bool ShouldSaveAgentOnClose() const {
        return save_agent_on_close_ && run_manager_ != nullptr
            && run_manager_->GetStatus() == anet::rl::RunnerStatus::RUNNING;
    }
private:
    void SetTrainingPaused(bool paused);
private:
    void InitTrainer();
    void OnRunConstructionComplete();
    void ReceiveRunConstructionResult();
    void CompleteRunInitialization();
    void showFatalError();
    void SetupNonModalErrorLogging();
    void ShutdownNonModalErrorLogging();
    bool WriteLastRunName(const std::string& run_name) const;
private:
    void SetupLogging();
    void FlushTextLog();
    void OnTextLogFlushTimer(wxTimerEvent& event);
private:
    std::unique_ptr<anet::ConfigManager> config_mgr_;
private:
    struct Config;
private:
    std::unique_ptr<Config> config_;
    
    std::shared_ptr<anet::rl::RunManager> run_manager_;
    // worker の結果は join 後だけ main が読み、run_manager_ への公開も main に限る。
    std::thread run_init_thread_;
    std::shared_ptr<anet::rl::RunManager> constructed_run_manager_;
    bool run_construction_failed_ = false;
    bool run_initializing_ = false;
    bool run_initialized_ = false;
    bool close_requested_ = false;
    bool exiting_ = false;
    std::chrono::steady_clock::time_point run_init_started_;
    std::shared_ptr<StepStatusObserver> step_status_observer_;
    std::unique_ptr<anet::rl::RunnerThread> trainer_thread_;
    std::unique_ptr<anet::rl::gui::DefaultViewFactory> view_factory_;
    std::unique_ptr<anet::rl::ImageProviderManager> img_prov_mgr_;
    anet::StandardStreamLogger standard_stream_logger_;
    std::unique_ptr<wxLogStderr> non_modal_log_target_;
    wxLog* previous_log_target_ = nullptr;
    wxTimer text_log_flush_timer_;
    wxLogChain* run_log_chain_ = nullptr;
    bool show_error_dialog_ = true;
    bool save_agent_on_close_ = true;
    bool fatal_error_seen_ = false;
    bool auto_pause_done_ = false;
    bool drain_completed_ = false;
    RunnerFrame* frame_ = nullptr;
};

wxDECLARE_APP(RunnerApp);
