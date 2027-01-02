// RunnerFrame.hpp

#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>
#include <wx/wx.h>
#include <wx/aui/aui.h>
#include <wx/aui/auibar.h>
#include "anet/rl.hpp"
#include "anet/gui.hpp"
#include "StepStatusObserver.hpp"
#include "LogPanel.hpp"
#include "TrainPanel.hpp"
#include "EvalPanel.hpp"
#include "EvalActionPanel.hpp"
#include "EvalTracePanel.hpp"
#include "Conv2dPanel.hpp"

class RunnerFrame final : public anet::rl::gui::AuiLayoutFrame {
public:
    enum class MainView { Train, Eval, Both };
public:
    static constexpr char kEvalPanelRunnerName[] = "EvalPanel";
    static constexpr char kEvalPaneName[] = "EvalExperiencePanel";
    static constexpr char kEvalTracePaneName[] = "EvalTracePanel";
    static constexpr int kStepRateField = 2;
public:
    RunnerFrame(const wxString& title, const TrainPanelConfig& train_panel_config,
        const EvalPanelConfig& eval_panel_config, MainView main_view);
    void Initialize(std::shared_ptr<anet::rl::RunManager> run_manager, std::shared_ptr<StepStatusObserver> step_status);
protected:
    // アプリ基本イベント
    void OnExit(wxCommandEvent& event);
    void OnAbout(wxCommandEvent& event);
    void OnClose(wxCloseEvent& event);
    void OnSystemColourChanged(wxSysColourChangedEvent& event);
protected:
    // Env への入力転送 (Training トグル・Eval 操作)
    void OnMouse(anet::rl::gui::ForwardedMouseEvent& event);
    void OnKey(anet::rl::gui::ForwardedKeyEvent& event);
protected:
    // メニュー
    void OnHeatMap(wxCommandEvent& event);
    void OnConv2d(wxCommandEvent& event);
    void OnResetLayout(wxCommandEvent& event);
protected:
    void OnToggleTraining(wxCommandEvent& event);
    void OnToggleEval(wxCommandEvent& event);
    void OnEvalStep(wxCommandEvent& event);
    void OnEvalStepsCustom(wxCommandEvent& event);
protected:
    void OnSaveAgent(wxCommandEvent& event);
    void OnOpenRunFolder(wxCommandEvent& event);
    void OnUpdateStepStatus(wxUpdateUIEvent& event);
protected:
    // AuiLayoutFrame フック
    void OnApplyLayoutPolicy() override;
    void OnPaneHiding(wxAuiPaneInfo& pane) override;
    void OnPaneShowing(wxAuiPaneInfo& pane) override;
    bool CanHidePane(const wxAuiPaneInfo& pane) override;
private:
    enum class AlwaysOnTopMode {
        Off,
        Always,
        WhileRunning,
    };
private:
    // 初期構築
    void SetupMenuBar();
    void CreateStatusBar();
    void SetupToolBars();
    void SetupPanes(const TrainPanelConfig& train_panel_config, const EvalPanelConfig& eval_panel_config);
    void SetupEvents();
private:
    void SetAlwaysOnTopMode(AlwaysOnTopMode mode);
    void ApplyAlwaysOnTopMode();
private:
    void UpdateToggleBitmap(wxAuiToolBar* toolbar, int tool_id, bool running, std::optional<bool>& shown_as_running);
    void UpdateToolBarBitmaps();
    void UpdateLogAlertBadge();
private:
    void UpdateStepStatus();
    void UpdateEvalEpisodeStatus();
private:
    bool TrySaveAgent(const std::filesystem::path& file_path);
    void ShowEvalPaneIfHidden();
    void ToggleEvalPause();
private:
    void AttachStepStatusObserver(const std::shared_ptr<anet::rl::RunManager>& run_manager,
        std::shared_ptr<StepStatusObserver> step_status);
    void DetachStepStatusObserver();
private:
    bool ApplyMainPaneLayout(bool train_open, bool eval_open, wxWindow* showing = nullptr);
    void RestoreMainPanePosition(wxAuiPaneInfo& pane);
    bool UpdateMainPaneControls();
private:
    struct PanePlacement {
        bool operator==(const PanePlacement&) const = default;

        int direction;
        int layer;
        int row;
        int position;
        bool floating;
        bool shown;
    };
private:
    static PanePlacement GetPanePlacement(const wxAuiPaneInfo& pane);
    std::array<PanePlacement, 2> GetMainPanePlacements();
    void ScheduleMainPaneUpdate(bool update_layout = true);
    void ApplyMainPaneSizes();
private:
    // 補助 pane 列 (HeatMap/Conv2d の動的追加と幅解決)
    void AddAuxPane(wxWindow* window, const wxAuiPaneInfo& pane_info);
    std::vector<wxAuiPaneInfo*> GetAuxPanes();
    bool IsAuxPane(const wxAuiPaneInfo& pane) const;
    int ResolveAuxDockWidth();
private:
    // 既定レイアウトへの復帰 (Reset Layout)
    void RestoreDefaultPanes();
    void HideAuxPanes();
    void ApplyEvalActionPaneSize(wxAuiPaneInfo& pane) const;
    void ApplyEvalActionPlacement();
    bool IsEvalActionPlacementChanged();
    bool NeedsEvalActionSplit();
    void ApplyEvalActionSplit();
    void ApplyEvalActionBandHeight();
private:
    std::shared_ptr<anet::rl::EvalRunner> eval_runner_;
    std::shared_ptr<anet::rl::Notifier> step_status_notifier_;
    std::shared_ptr<StepStatusObserver> step_status_observer_;
    std::optional<TrainStatusSnapshot> latest_train_status_;
private:
    TrainPanel* train_panel_ = nullptr;
    EvalPanel* eval_panel_ = nullptr;
    LogPanel* log_panel_ = nullptr;
    EvalActionPanel* eval_action_panel_ = nullptr; ///< 親のRunnerFrameが所有する子パネルを借用
    EvalTracePanel* eval_trace_panel_ = nullptr;
private:
    wxAuiToolBar* run_control_toolbar_ = nullptr;
    wxAuiToolBar* step_toolbar_ = nullptr;
    wxAuiToolBar* run_ops_toolbar_ = nullptr;
    wxAuiToolBar* panel_toolbar_ = nullptr;
    wxTextCtrl* exp_step_text_ = nullptr;
    wxTextCtrl* episode_count_text_ = nullptr;
    std::optional<EvalEpisodeSummary> displayed_eval_episode_;
private:
    // toggle bitmap へ反映済みの実行状態 (未反映は nullopt)。再生/一時停止の差し替え判定に使う。
    std::optional<bool> train_toggle_running_;
    std::optional<bool> eval_toggle_running_;
    // Logs ボタンの印へ反映済みの未確認件数 (未反映は nullopt)。
    std::optional<LogPanel::UnviewedAlerts> shown_log_alerts_;
    AlwaysOnTopMode always_on_top_mode_ = AlwaysOnTopMode::Off;
private:
    const Conv2dPanel::Config conv2d_config_;
    const MainView main_view_;
    const float train_config_fps_;
    const float eval_config_fps_;
    const int eval_config_step_per_frame_;
    int eval_steps_selection_ = wxID_NONE;
    bool initialized_ = false;
private:
    struct MainPaneDockPosition {
        int direction;
        int layer;
        int row;
        int position;
    };
private:
    std::optional<MainPaneDockPosition> promoted_dock_position_;
    std::array<PanePlacement, 2> main_pane_placements_{};
    std::optional<PanePlacement> eval_action_placement_; ///< 最後に見た表示中の Evaluation Actions の置き場
    bool eval_action_split_pending_ = true; ///< 最初にほかの pane と列を共有したときだけ高さを配分する
    bool main_pane_update_scheduled_ = false;
    bool main_pane_layout_update_needed_ = false;
    bool had_maximized_pane_ = false; ///< 前回の定期更新で最大化中のpaneがあったか（イベントの無い解除を拾う）
};
