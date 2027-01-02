// HeatMapPanel.hpp

#pragma once

#include <cstdint>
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

// ======================================================
// ヒートマップの設定
// ======================================================

struct SweepHeatMapSettings {
    static constexpr const char* kStateValueFunction = "state-value-net.forward";
    bool IsOutputCompatible() const;
    int x = 0;
    int y = 0;
    wxString obs_key;
    wxString network_side;
    wxString function_key;
    wxString network_key;
    wxString output_key;
    wxString extractor_name;
    int extractor_index = -1;
    wxString tag;
};

class SweepHeatMapDialog final : public wxDialog {
public:
    SweepHeatMapDialog(wxWindow* parent, const anet::rl::EnvSpec& env_spec, bool has_state_value, int default_x = 0, int default_y = 1);
    // 入力値を構造体として取得
    SweepHeatMapSettings GetSettings() const;
private:
    struct VectorObsChoice {
        wxString key;
        int64_t flatten_dim = 0;
    };
private:
    void UpdateAxisRange();
    void UpdateOutputKeyFromFunction();
    void UpdateControlsEnabled();
    void UpdateTag();
    int64_t GetSelectedObsDim() const;
    wxString BuildNetworkKey() const;
private:
    wxComboBox* obs_key_combo_ = nullptr;
    wxSpinCtrl* spin_x_ = nullptr;
    wxSpinCtrl* spin_y_ = nullptr;
    wxComboBox* network_side_combo_ = nullptr;
    wxComboBox* function_combo_ = nullptr;
    wxComboBox* output_key_combo_ = nullptr;
    wxComboBox* extractor_combo_ = nullptr;
    wxSpinCtrl* extractor_idx_ = nullptr;
    wxTextCtrl* tag_text_ = nullptr;
    wxStaticText* validation_text_ = nullptr;
    std::vector<VectorObsChoice> vector_obs_choices_;
};


// ======================================================
// SweepHeatMapPanel
// ======================================================

class SweepHeatMapPanel final : public anet::rl::gui::Panel
{
public:
    // observer: ヒートマップ生成ロジックを持つクラスの所有権を受け取る
    SweepHeatMapPanel(wxWindow* parent, const wxString& title,
        const SweepHeatMapSettings& settings, std::shared_ptr<anet::rl::Runner> runner);
    virtual ~SweepHeatMapPanel();
private:
    // イベントハンドラ
    void OnTimer(wxTimerEvent& event);
    void OnComboSelect(wxCommandEvent& event);
    void OnPaint(wxPaintEvent& event);
    void OnSize(wxSizeEvent& event);
    void OnRefreshButton(wxCommandEvent& event);

    // 描画処理
    void Render();

    // UI更新処理 (タイマー間隔の変更)
    void UpdateRefreshRate();
private:
    void CreateObserver(
        const SweepHeatMapSettings& settings, std::shared_ptr<anet::rl::Runner> runner, int log_interval);
private:
    // UIコンポーネント
    wxGLCanvas* canvas_ = nullptr;
    wxGLContext* context_ = nullptr;
    wxTextCtrl* step_text_ = nullptr;
    wxComboBox* refresh_combo_ = nullptr;
    wxTimer timer_;

    // ロジック
    std::shared_ptr<anet::rl::SweepedHeatMapObserver> observer_;

    // 描画用バッファ (Observerから受け取った画像データを保持)
    anet::rl::ImageData captured_;
};
