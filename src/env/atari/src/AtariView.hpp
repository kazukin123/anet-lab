#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>
#include <wx/glcanvas.h>
#include <wx/wx.h>

#include "anet/gui.hpp"
#include "anet/rl.hpp"

namespace anet::rl::env {

    struct AtariViewData {
        torch::Tensor rgb_hwc;
        torch::Tensor grid_hwc;
        float game_score = 0.0f;
        int64_t lives = 0;
        int64_t game_steps = 0;
        int64_t game_frames = 0;
        std::string action_name = "-";
        float reward = 0.0f;
        std::vector<std::pair<std::string, float>> ram_metrics;
    };

    class AtariPanel final : public anet::rl::gui::Panel {
    public:
        explicit AtariPanel(wxWindow* parent);
        ~AtariPanel() override;
        void ApplyData(const AtariViewData& data);
    private:
        void OnPaint(wxPaintEvent& event);
        void OnSize(wxSizeEvent& event);
        void OnChildMouse(wxMouseEvent& event);
        void OnMiddleClick(wxMouseEvent& event);
        void Render();
        void DrawTensor(const torch::Tensor& image, int x, int y, int width, int height);
    private:
        wxStaticText* overlay_ = nullptr;
        wxGLCanvas* canvas_ = nullptr;
        wxGLContext* context_ = nullptr;
        AtariViewData data_;
    private:
        // 表示モードはPanelごとに保持し、データ更新では初期化しない。
        enum class ImageDrawMode { kRgbOnly, kGridOnly, kBoth };
    private:
        ImageDrawMode image_draw_mode_ = ImageDrawMode::kRgbOnly;
    };

    class AtariView final : public anet::rl::gui::ViewBase<AtariViewData, AtariPanel> {
    public:
        explicit AtariView(wxWindow* parent);
        AtariViewData CreateViewData(const anet::rl::TrainEvent& event) const override;
    private:
        mutable std::once_flag labels_once_;
        mutable std::vector<std::string> ram_labels_;
        mutable std::vector<std::string> action_labels_;
    };

    class AtariViewCreator final : public anet::rl::gui::ViewCreator {
    public:
        std::shared_ptr<anet::rl::gui::View> CreateView(
            wxWindow* parent,
            const anet::ConfigData& config_data,
            std::shared_ptr<anet::rl::Notifier> notifier) const override;
        std::string GetTargetClassId() const override { return "AtariEnv"; }
    };

} // namespace anet::rl::env
