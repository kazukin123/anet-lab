// Conv2dPanel.hpp

#pragma once

#include <memory>
#include <vector>
#include <wx/wx.h>
#include <wx/spinctrl.h>
#include <wx/glcanvas.h>
#include <wx/timer.h>
#include "anet/rl.hpp"
#include "anet/observers.hpp"
#include "anet/trainer.hpp"
#include "anet/gui.hpp"
#include "anet/config.hpp"
#include "anet/image.hpp"

class Conv2dPanel final : public anet::rl::gui::Panel, public anet::rl::gui::TraceFollower {
public:
    struct Config : public anet::Config {
        explicit Config(const anet::ConfigData& config_data);
        anet::rl::Conv2dVisualizerConfig conv2d;
    };
public:
    // observer: ヒートマップ生成ロジックを持つクラスの所有権を受け取る
    Conv2dPanel(
        wxWindow* parent, const wxString& title,
        anet::rl::RunManager& run_manager, std::shared_ptr<anet::rl::Runner> runner,
        const Config& config);
    virtual ~Conv2dPanel();
public:
    // TraceFollower
    std::shared_ptr<const anet::rl::gui::TraceSnapshot> CreateTraceSnapshot(const anet::rl::TrainEvent& event) override;
    void ShowTraceSnapshot(std::shared_ptr<const anet::rl::gui::TraceSnapshot> snapshot) override;
    void ReturnToLive() override;
private:
    // イベントハンドラ
    //void OnTimer(wxTimerEvent& event);
    void OnPaint(wxPaintEvent& event);
    void OnSize(wxSizeEvent& event);
private:
    // 描画処理
    void Render();
    void RenderActivations(anet::rl::step_t step, const anet::TensorDict& activations);
private:
    // 可視化とObserverの設定
    void CreateVisualizer();
    void CreateObserver(anet::rl::RunManager& run_manager, std::shared_ptr<anet::rl::Runner> runner);
    // タイマー間隔の変更
    void UpdateRefreshRate();
private:
    // 設定
    const Config config_;
private:
    // UIコンポーネント
    wxGLCanvas* canvas_ = nullptr;
    wxGLContext* context_ = nullptr;
private:
    // 表示データと描画状態
    std::mutex image_mutex_;
    wxImage current_image_;
    bool closed_ = false;
    bool trace_mode_ = false;
    std::optional<anet::rl::step_t> latest_step_;
    std::shared_ptr<const anet::TensorDict> latest_activations_;
    wxStaticText* no_data_label_ = nullptr;
private:
    // 可視化と通知
    std::unique_ptr<anet::rl::Conv2dVisualizer> visualizer_;
    std::shared_ptr<anet::rl::TrainObserver> observer_;
    std::shared_ptr<anet::rl::Notifier> notifier_;
};
