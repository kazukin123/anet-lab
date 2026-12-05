// EvalPanel.hpp

#pragma once

#include <chrono>
#include <optional>
#include <memory>
#include <mutex>
#include <wx/wx.h>
#include "anet/config.hpp"
#include "anet/rl.hpp"
#include "anet/gui.hpp"
#include "anet/trainer.hpp"

enum class EvalPanelModelSyncMode {
	Frame,
	Time,
	Episode,
};

struct EvalPanelModelSyncConfig {
	EvalPanelModelSyncMode GetMode() const;
	void Validate() const;

	std::string mode = "frame";
	int frame_interval = 1;
	int time_interval_ms = 1000;
	int episode_interval = 1;
};

struct EvalPanelConfig {
	void Validate() const;

	float fps = 30.0f;
	int step_per_frame = 3;
	bool auto_start = true;
	bool episode_end_border = true;
	std::string eval_config_tag;
	EvalPanelModelSyncConfig model_sync;
};

struct EvalEpisodeSummary {
    bool operator==(const EvalEpisodeSummary&) const = default;

    bool done;
    bool truncated;
    int64_t steps;
    float episode_return;
};

class EvalPanel final : public wxPanel, public anet::rl::gui::TraceFollower {
public:
	EvalPanel(wxWindow* parent, const EvalPanelConfig& config, std::function<void()> before_live_action,
        std::function<anet::rl::MakeActionOptions()> make_action_options = {});
	~EvalPanel();
	void Initialize(std::shared_ptr<anet::rl::RunManager> run_manager, std::shared_ptr<anet::rl::EvalRunner> runner);
	void DoClose();
public:
	const EvalPanelConfig& GetConfig() const { return config_; }
	bool IsPaused() const { return is_pause_; }
    const std::optional<EvalEpisodeSummary>& GetLastEpisode() const { return last_episode_; }
    bool IsShowingTrace() const { return showing_trace_; }
	void SetFps(float fps);
	int GetStepsPerFrame() const { return current_step_per_frame_; }
	void SetStepsPerFrame(int steps);
	// menuからの速度変更を知らせる。setter自体は起動時やtestからも呼ばれるため、ここへ分ける。
	void ReportSpeedChange();
public:
	void TogglePause();
    void PauseForTrace() { is_pause_ = true; }
    double GetPlaybackRate() const { return static_cast<double>(current_fps_) * current_step_per_frame_; }
public:
    // Traceの再開時にも、通常の同期と同じ処理を使う。
    void SyncModel();
	void DoStep();
	void DoStep(int64_t action);
public:	// TraceFollower
    std::shared_ptr<const anet::rl::gui::TraceSnapshot> CreateTraceSnapshot(const anet::rl::TrainEvent& event) override;
    void ShowTraceSnapshot(std::shared_ptr<const anet::rl::gui::TraceSnapshot> snapshot) override;
    void ReturnToLive() override;
protected:
	void OnTimer(wxTimerEvent& event);
	void OnClose(wxCloseEvent& event);
private:
    class EndObserver;
    void OnEpisodeEnd(const anet::rl::EpisodeEndEvent& event);
    void PaintEpisodeBorder(wxPaintEvent& event);
    anet::rl::MakeActionOptions GetMakeActionOptions() const;
private:
	void SyncBeforeFrame();
	void SyncBeforeManualStep();
	anet::rl::ControlSignal SyncAfterStep(const anet::rl::StepCounts& counts);
private:
	std::string FormatSpeed() const;
private:
	const EvalPanelConfig config_;
	std::shared_ptr<anet::rl::EvalRunner> runner_ = nullptr;
    anet::rl::ActionSpec action_spec_{};
	std::mutex source_counts_mutex_;
	anet::rl::StepCounts source_counts_;
	std::shared_ptr<anet::rl::TrainObserver> source_counts_observer_;
	std::shared_ptr<anet::rl::gui::View> view_ = nullptr;
	std::shared_ptr<anet::rl::TrainObserver> observer_ = nullptr;
	wxWindow* view_window_ = nullptr;
    std::shared_ptr<anet::rl::EpisodeEndObserver> episode_observer_;
    std::optional<EvalEpisodeSummary> last_episode_;
    bool showing_trace_ = false;
    wxTimer border_timer_;
	wxTimer update_timer_;
	int frames_since_model_sync_ = 0;
	int episodes_since_model_sync_ = 0;
	std::chrono::steady_clock::time_point last_model_sync_time_;
    bool is_pause_ = false;
    float current_fps_ = 0;
    int current_step_per_frame_;
    std::function<void()> before_live_action_;
    const std::function<anet::rl::MakeActionOptions()> make_action_options_;
    wxPanel* no_data_panel_ = nullptr;
    std::string resumed_status_;    // 最後にstatus barへ出したresumedの文。pause中は空
};
