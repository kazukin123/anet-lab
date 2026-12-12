// EvalPanel.cpp

#include "EvalPanel.hpp"
#include <algorithm>
#include <cmath>
#include <format>
#include <wx/weakref.h>
#include "anet/profile.hpp"
#include "anet/log.hpp"
#include "anet/config.hpp"
#include "anet/rl.hpp"
#include "anet/metrics.hpp"
#include "anet/observers.hpp"
#include "RunnerApp.hpp"


namespace LOG = anet::log;

namespace eval_panel_detail {

// ======================================================
// 再生速度の設定
// ======================================================

void ValidateEvalFps(float fps, const char* key)
{
	if (!std::isfinite(fps) || fps < 0.0f || fps > 1000.0f) {
		ANET_SYSTEM_ERROR("Invalid " << key << ": value=" << fps
			<< " (expected: finite number in [0, 1000])");
	}
}

void ValidateStepsPerFrame(int steps, const char* key)
{
	if (steps <= 0) {
		ANET_SYSTEM_ERROR("Invalid " << key << ": value=" << steps
			<< " (expected: positive integer)");
	}
}

}  // namespace eval_panel_detail

using namespace eval_panel_detail;

class EvalPanel::EndObserver final : public anet::rl::EpisodeEndObserver {
public:
    explicit EndObserver(EvalPanel* panel) : panel_(panel) {}
    void OnEpisodeEnd(const anet::rl::EpisodeEndEvent& event) override
    {
        if (panel_) panel_->OnEpisodeEnd(event);
    }
    std::string ToString() const override { return "EvalPanelEpisodeEnd"; }
private:
    wxWeakRef<EvalPanel> panel_;
};


EvalPanelModelSyncMode EvalPanelModelSyncConfig::GetMode() const
{
	const auto normalized = anet::ToLower(anet::TrimCopy(mode));
	if (normalized == "frame") return EvalPanelModelSyncMode::Frame;
	if (normalized == "time") return EvalPanelModelSyncMode::Time;
	if (normalized == "episode") return EvalPanelModelSyncMode::Episode;
	ANET_SYSTEM_ERROR("Invalid app.eval_panel.model_sync.mode: " << mode
		<< " (expected: frame, time, episode)");
	return EvalPanelModelSyncMode::Frame;
}

void EvalPanelModelSyncConfig::Validate() const
{
	const auto sync_mode = GetMode();
	if (sync_mode == EvalPanelModelSyncMode::Frame && frame_interval <= 0) {
		ANET_SYSTEM_ERROR("Invalid app.eval_panel.model_sync.frame_interval: " << frame_interval
			<< " (expected: positive integer)");
	}
	if (sync_mode == EvalPanelModelSyncMode::Time && time_interval_ms <= 0) {
		ANET_SYSTEM_ERROR("Invalid app.eval_panel.model_sync.time_interval_ms: " << time_interval_ms
			<< " (expected: positive integer)");
	}
	if (sync_mode == EvalPanelModelSyncMode::Episode && episode_interval <= 0) {
		ANET_SYSTEM_ERROR("Invalid app.eval_panel.model_sync.episode_interval: " << episode_interval
			<< " (expected: positive integer)");
	}
}

void EvalPanelConfig::Validate() const
{
	ValidateEvalFps(fps, "app.eval_panel.fps");
	ValidateStepsPerFrame(step_per_frame, "app.eval_panel.step_per_frame");
	model_sync.Validate();
}


// ======================================================
// EvalPanel
// ======================================================

EvalPanel::EvalPanel(wxWindow* parent, const EvalPanelConfig& config, std::function<void()> before_live_action,
    std::function<anet::rl::MakeActionOptions()> make_action_options)
	: wxPanel(parent), config_(config), border_timer_(this, wxID_ANY), update_timer_(this, wxID_ANY), current_step_per_frame_(config.step_per_frame), before_live_action_(std::move(before_live_action)), make_action_options_(std::move(make_action_options))
{
	config_.Validate();
	is_pause_ = config_.auto_start ? false : true;
}

void EvalPanel::DoClose()
{
	if (update_timer_.IsRunning()) {
		update_timer_.Stop();
	}
    border_timer_.Stop();
    if (episode_observer_) {
        runner_->GetNotifier()->Detach(episode_observer_);
        episode_observer_.reset();
    }
	if (observer_) {
		auto notifier = runner_->GetNotifier();
		if (notifier) {
			notifier->Detach(this->observer_);
		}
		observer_ = nullptr;
	}
	if (source_counts_observer_) {
		auto notifier = runner_->GetNotifier();
		if (notifier) notifier->Detach(source_counts_observer_);
		source_counts_observer_ = nullptr;
	}
}

EvalPanel::~EvalPanel()
{
	DoClose();
}

void EvalPanel::Initialize(std::shared_ptr<anet::rl::RunManager> run_manager, std::shared_ptr<anet::rl::EvalRunner> runner)
{
	// View生成
	view_ = wxGetApp().CreateExperinceView(this);
	view_window_ = view_->AsWindow();

	// レイアウト
	wxBoxSizer* sizer = new wxBoxSizer(wxVERTICAL);
    sizer->Add(view_window_, 1, wxEXPAND | wxALL, 5);
    no_data_panel_ = new wxPanel(this);
    auto* placeholder = new wxBoxSizer(wxVERTICAL);
    placeholder->AddStretchSpacer();
    placeholder->Add(new wxStaticText(no_data_panel_, wxID_ANY, "no data for this step"), 0, wxALIGN_CENTER_HORIZONTAL);
    placeholder->AddStretchSpacer();
    no_data_panel_->SetSizer(placeholder);
    sizer->Add(no_data_panel_, 1, wxEXPAND | wxALL, 5);
    no_data_panel_->Hide();
    Bind(wxEVT_PAINT, &EvalPanel::PaintEpisodeBorder, this);
    Bind(wxEVT_TIMER, [this](wxTimerEvent&) { Refresh(); }, border_timer_.GetId());
	this->SetSizer(sizer);
	this->Layout();

	// EvalRunnerを保存(これで独自の評価エピソードを回す。ENVはTrainと同等の別インスタンス、AGENTはTrainと共用)
    // 入力判定でEnvSpecを毎回構築しないよう、ActionSpecを保持
	runner_ = runner;
    action_spec_ = runner_->GetBatchEnv()->GetSpec().action_spec;

	// Observer生成
	auto notifier = run_manager->GetNotifier();
	// 学習スレッドの可変countsをUIから直読せず、学習イベントで一貫したコピーを受け取る。
	auto counts_observer = std::make_shared<anet::rl::FunctionTrainObserver>(
		[this](const anet::rl::TrainEvent& event) {
			std::lock_guard lock(source_counts_mutex_);
			source_counts_ = event.counts;
		}, "EvalPanelCounts");
	source_counts_observer_ = std::make_shared<anet::rl::RunnerScopedTrainObserver>(
		counts_observer, run_manager->GetTrainRunner());
	// 学習スレッドで step 数を更新する。RunnerFrame は学習停止と背景評価の排水後にこの Panel を閉じる。
	notifier->Attach(source_counts_observer_);
	// この Eval Runner は GUI スレッドで進む。Panel の弱い参照の確認と破棄も同じスレッドで行う。
    auto view_observer = std::make_shared<anet::rl::FunctionTrainObserver>(
        [weak = wxWeakRef<EvalPanel>(this)](const anet::rl::TrainEvent& event) {
            if (weak && weak->view_) weak->view_->UpdateViewData(event, true);
        },
        "EvalPanel");
    observer_ = notifier->Attach(std::make_shared<anet::rl::RunnerScopedTrainObserver>(view_observer, runner));
    // Detach には Notifier に実際に登録した wrapper を渡す。
    episode_observer_ = notifier->Attach(std::make_shared<anet::rl::RunnerScopedEpisodeEndObserver>(
        std::make_shared<EndObserver>(this), runner));

	// Timer開始。Eval FPS は表示だけでなく Eval step の実行周期を表す。
	Bind(wxEVT_TIMER, &EvalPanel::OnTimer, this, update_timer_.GetId());
	SetFps(config_.fps);
}

void EvalPanel::OnEpisodeEnd(const anet::rl::EpisodeEndEvent& event)
{
    ANET_PROFILE_FUNC();
    // 独立の lane は 0 だけ、共有エピソードは共通の完了通知を一度だけ使う。
    constexpr int kViewLane = 0;
    const auto spec = event.env->GetBatchSpec();
    if (event.env_index != spec.EnvIndexOfGroup(spec.GroupOfLane(kViewLane))) return;
    const auto episode = runner_->GetCompletedEpisode(kViewLane);
    ANET_CHECK(episode.has_value());
    const auto& state = event.step_result->next_state;
    last_episode_ = EvalEpisodeSummary{state.done[kViewLane].item<bool>(), state.truncated[kViewLane].item<bool>(),
        episode->episode_steps, episode->episode_return};
    if (config_.episode_end_border && !showing_trace_) {
        border_timer_.StartOnce(500);
        Refresh(false);
    }
}

void EvalPanel::PaintEpisodeBorder(wxPaintEvent& event)
{
    if (!border_timer_.IsRunning() || showing_trace_ || !last_episode_) {
        event.Skip();
        return;
    }
    wxPaintDC dc(this);
    const bool dark = GetBackgroundColour().GetLuminance() < 0.5;
    const wxColour colour = last_episode_->truncated
        ? (dark ? wxColour(255, 191, 80) : wxColour(196, 125, 12))
        : (dark ? wxColour(120, 207, 255) : wxColour(36, 108, 190));
    // 隣接する4辺を余白だけに描く。高DPIでもView内へはみ出さない。
    const wxRect view = view_window_->GetRect();
    const int width = std::min(FromDIP(3), view.x);
    dc.SetPen(*wxTRANSPARENT_PEN);
    dc.SetBrush(wxBrush(colour));
    dc.DrawRectangle(view.x - width, view.y - width, view.width + 2 * width, width);
    dc.DrawRectangle(view.x - width, view.GetBottom() + 1, view.width + 2 * width, width);
    dc.DrawRectangle(view.x - width, view.y, width, view.height);
    dc.DrawRectangle(view.GetRight() + 1, view.y, width, view.height);
}

void EvalPanel::SetFps(float fps)
{
	ValidateEvalFps(fps, "EvalPanel::SetFps fps");
    current_fps_ = fps;

	// 実行時変更では既存 timer を止めてから、新しい周期を確定する。
	update_timer_.Stop();
	if (fps == 0.0f) {
		ANET_LOG_DEBUG("EvalPanel steps disabled");
		return;
	}

	const int interval = std::max(1, static_cast<int>(std::lround(1000.0 / fps)));
	ANET_LOG_DEBUG("interval=" << interval);
	update_timer_.Start(interval);
}

void EvalPanel::SetStepsPerFrame(int steps)
{
	// 起動時設定と実行時の値を分離し、次のtimer更新から新しいstep数を使う。
	ValidateStepsPerFrame(steps, "EvalPanel::SetStepsPerFrame steps");
	current_step_per_frame_ = steps;
}

void EvalPanel::ReportSpeedChange()
{
	LOG::info() << "Evaluation speed changed " << FormatSpeed();
	// 自分が出したresumed表示がそのまま残っている間だけ、値を今の速度へ置き換える。
	auto* frame = wxGetApp().GetMainFrame();
	if (resumed_status_.empty() || frame->GetStatusBar()->GetStatusText(0) != wxString::FromUTF8(resumed_status_)) return;
	resumed_status_ = "Evaluation resumed " + FormatSpeed();
	frame->SetStatusText(wxString::FromUTF8(resumed_status_));
}

std::string EvalPanel::FormatSpeed() const
{
	return std::format("fps={} step_per_frame={}", current_fps_, current_step_per_frame_);
}

anet::rl::MakeActionOptions EvalPanel::GetMakeActionOptions() const
{
    return make_action_options_ ? make_action_options_() : anet::rl::MakeActionOptions{};
}

void EvalPanel::DoStep()
{
    if (before_live_action_) before_live_action_();
	SyncBeforeManualStep();
	runner_->DoStep(GetMakeActionOptions());
	SyncAfterStep(runner_->GetCounts());
	view_->CaptureViewData();
	Refresh();
}

void EvalPanel::DoStep(int64_t action)
{
    // 範囲外入力では、Live復帰やモデル同期も行わず表示履歴を維持する。
    if (action_spec_.is_discrete && (action < 0 || action >= action_spec_.GetNumActions())) {
        wxGetApp().GetMainFrame()->SetStatusText(wxString::Format(
            "Action %lld is unavailable; valid range: 0-%d.",
            static_cast<long long>(action), action_spec_.GetNumActions() - 1), 0);
        return;
    }
    if (action_spec_.is_discrete) {
        runner_->EnsureEnvReset();
        if (runner_->IsActionLegal(0, action) == false) {
            wxGetApp().GetMainFrame()->SetStatusText(wxString::Format(
                "Action %lld is not legal now.", static_cast<long long>(action)), 0);
            return;
        }
    }
    if (before_live_action_) before_live_action_();
	SyncBeforeManualStep();
    auto options = GetMakeActionOptions();
    options.forced_actions = anet::rl::ForcedActions::ByLane(0, action);
	runner_->DoStep(runner_->GetCounts(), options);
	SyncAfterStep(runner_->GetCounts());
	view_->CaptureViewData();
	Refresh();
    // 実行できた強制行動だけを、Traceの行動列と同じ表示名で知らせる。
    if (action_spec_.is_discrete) {
        constexpr const char* kActionKey = "action";
        const anet::rl::StepTraceColumnSpec column{.target=anet::rl::EventField::ACTION_INFO, .key=kActionKey, .display=anet::rl::StepTraceDisplay::VALUE_NAME};
        const auto name = anet::rl::gui::FormatTraceValue(column, static_cast<float>(action), action_spec_);
        wxGetApp().GetMainFrame()->SetStatusText(wxString::FromUTF8("Forced action: " + name), 0);
    }
}

void EvalPanel::TogglePause()
{
    if (is_pause_ && before_live_action_) before_live_action_();
	is_pause_ = !is_pause_;
	if (!is_pause_) {
		SyncModel();
	}
	auto log_str = is_pause_ ? std::string("Evaluation paused") : "Evaluation resumed " + FormatSpeed();
	LOG::info() << log_str;
	wxGetApp().GetMainFrame()->SetStatusText(log_str);
	resumed_status_ = is_pause_ ? std::string() : log_str;
	wxGetApp().FlushRunOutputs();
}

void EvalPanel::SyncModel()
{
	ANET_PROFILE_FUNC();

	if (runner_ == nullptr) return;

	// network同期中に学習イベントを待たせないよう、countsのコピーだけを保護する。
	anet::rl::StepCounts source_counts;
	{
		std::lock_guard lock(source_counts_mutex_);
		source_counts = source_counts_;
	}
	runner_->Sync(source_counts);
	frames_since_model_sync_ = 0;
	episodes_since_model_sync_ = 0;
	last_model_sync_time_ = std::chrono::steady_clock::now();
}

void EvalPanel::SyncBeforeFrame()
{

	const auto sync_mode = config_.model_sync.GetMode();
	if (sync_mode == EvalPanelModelSyncMode::Frame) {
		++frames_since_model_sync_;
		if (frames_since_model_sync_ >= config_.model_sync.frame_interval) {
			SyncModel();
		}
	} else if (sync_mode == EvalPanelModelSyncMode::Time) {
		const auto now = std::chrono::steady_clock::now();
		const auto interval = std::chrono::milliseconds(config_.model_sync.time_interval_ms);
		if (last_model_sync_time_ == std::chrono::steady_clock::time_point{}
			|| now - last_model_sync_time_ >= interval) {
			SyncModel();
		}
	}
}

void EvalPanel::SyncBeforeManualStep()
{

	const auto sync_mode = config_.model_sync.GetMode();
	if (sync_mode == EvalPanelModelSyncMode::Frame || sync_mode == EvalPanelModelSyncMode::Time) {
		SyncBeforeFrame();
	}
}

anet::rl::ControlSignal EvalPanel::SyncAfterStep(const anet::rl::StepCounts&)
{
	ANET_PROFILE_FUNC();

	if (config_.model_sync.GetMode() == EvalPanelModelSyncMode::Episode
		&& runner_ != nullptr
		&& runner_->LastStepHadEpisodeEnd()) {
		++episodes_since_model_sync_;
		if (episodes_since_model_sync_ >= config_.model_sync.episode_interval) {
			SyncModel();
		}
	}
	return anet::rl::ControlSignal::CONTINUE;
}

void EvalPanel::OnTimer(wxTimerEvent& event)
{
	ANET_PROFILE_FUNC();

	if (is_pause_) return;

	// 評価エピソードを回す（Observer経由でeval_canvas更新)
	ANET_PROFILE_SCOPE_FULL(eval_update_frame, "EvalPanel::OnEvalTimer.DoUpdateFrame");
	SyncBeforeFrame();
	runner_->DoUpdateFrame(
		current_step_per_frame_,
		nullptr,
		[this](const anet::rl::StepCounts& counts)
		{
			return SyncAfterStep(counts);
		}, GetMakeActionOptions());

	ANET_PROFILE_SCOPE_END_NAMED(eval_update_frame);
	// データ断面をキャプチャ
	view_->CaptureViewData();

	// 表示反映（リクエスト）
	Refresh();
}

void EvalPanel::OnClose(wxCloseEvent& event)
{
	DoClose();
}

std::shared_ptr<const anet::rl::gui::TraceSnapshot> EvalPanel::CreateTraceSnapshot(const anet::rl::TrainEvent& event)
{
    return view_ ? view_->CreateTraceSnapshot(event) : nullptr;
}

void EvalPanel::ShowTraceSnapshot(std::shared_ptr<const anet::rl::gui::TraceSnapshot> snapshot)
{
    showing_trace_ = true;
    border_timer_.Stop();
    Refresh();
    if (view_) view_->ShowTraceSnapshot(snapshot);
    if (no_data_panel_) no_data_panel_->Show(!snapshot || !snapshot->show);
    Layout();
}

void EvalPanel::ReturnToLive()
{
    showing_trace_ = false;
    if (view_) view_->ReturnToLive();
    if (no_data_panel_) no_data_panel_->Hide();
    Layout();
}
