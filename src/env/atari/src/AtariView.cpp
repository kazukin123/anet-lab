#include "AtariView.hpp"

#include <algorithm>
#include <cmath>

#include <wx/dcclient.h>

#include "anet/profile.hpp"
#include "AtariEnv.hpp"

using namespace anet::rl::env;

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

static float GetAuxFloat(const anet::rl::AuxData& aux, const std::string& key, float fallback)
{
    const auto it = aux.find(key);
    return it == aux.end() ? fallback : it->second.item<float>();
}

static int64_t GetAuxInt64(const anet::rl::AuxData& aux, const std::string& key, int64_t fallback)
{
    const auto it = aux.find(key);
    return it == aux.end() ? fallback : it->second.item<int64_t>();
}

AtariPanel::AtariPanel(wxWindow* parent)
    : Panel(parent, wxID_ANY, wxDefaultPosition, wxSize(760, 520))
{
    // GL描画面の前面へwxのテキスト行を重ねる。
    auto* main_sizer = new wxBoxSizer(wxVERTICAL);
    wxGLAttributes attributes;
    attributes.PlatformDefaults().DoubleBuffer().EndList();
    canvas_ = new wxGLCanvas(
        this, attributes, wxID_ANY, wxDefaultPosition, wxDefaultSize,
        wxFULL_REPAINT_ON_RESIZE);
    context_ = new wxGLContext(canvas_);
    main_sizer->Add(canvas_, 1, wxEXPAND);
    SetSizer(main_sizer);

    overlay_ = new wxStaticText(
        canvas_, wxID_ANY, "Atari: waiting for data", wxPoint(8, 8),
        wxDefaultSize, wxBORDER_SIMPLE);
    overlay_->SetForegroundColour(*wxWHITE);
    overlay_->SetBackgroundColour(*wxBLACK);
    overlay_->SetSize(overlay_->GetBestSize());

    canvas_->Bind(wxEVT_PAINT, &AtariPanel::OnPaint, this);
    canvas_->Bind(wxEVT_SIZE, &AtariPanel::OnSize, this);

    // 中クリックは各windowで消費し、1クリックで表示を1段階だけ切り替える。
    Bind(wxEVT_MIDDLE_DOWN, &AtariPanel::OnMiddleClick, this);
    canvas_->Bind(wxEVT_MIDDLE_DOWN, &AtariPanel::OnMiddleClick, this);
    overlay_->Bind(wxEVT_MIDDLE_DOWN, &AtariPanel::OnMiddleClick, this);

    // 全面を覆う子windowから、Panel共通のRunner操作イベントへmouse入力を戻す。
    canvas_->Bind(wxEVT_LEFT_DOWN, &AtariPanel::OnChildMouse, this);
    canvas_->Bind(wxEVT_RIGHT_DOWN, &AtariPanel::OnChildMouse, this);
    canvas_->Bind(wxEVT_LEFT_DCLICK, &AtariPanel::OnChildMouse, this);
    overlay_->Bind(wxEVT_LEFT_DOWN, &AtariPanel::OnChildMouse, this);
    overlay_->Bind(wxEVT_RIGHT_DOWN, &AtariPanel::OnChildMouse, this);
    overlay_->Bind(wxEVT_LEFT_DCLICK, &AtariPanel::OnChildMouse, this);
}

AtariPanel::~AtariPanel()
{
    delete context_;
}

void AtariPanel::ApplyData(const AtariViewData& data)
{
    data_ = data;
    wxString overlay = wxString::Format(
        "Score(raw): %.0f   Lives: %lld   Game step: %lld   Frame: %lld   Action: %s   Reward: %.1f",
        data_.game_score,
        static_cast<long long>(data_.lives),
        static_cast<long long>(data_.game_steps),
        static_cast<long long>(data_.game_frames),
        data_.action_name.c_str(),
        data_.reward);
    if (!data_.ram_metrics.empty()) {
        overlay += "   RAM:";
        for (const auto& [label, value] : data_.ram_metrics) {
            overlay += wxString::Format(" %s=%lld", label.c_str(), static_cast<long long>(value));
        }
    }
    overlay_->SetLabel(overlay);
    overlay_->SetSize(overlay_->GetBestSize());
    overlay_->Raise();
    canvas_->Refresh(false);
}

void AtariPanel::OnPaint(wxPaintEvent& event)
{
    wxPaintDC dc(canvas_);
    Render();
}

void AtariPanel::OnSize(wxSizeEvent& event)
{
    canvas_->Refresh(false);
    event.Skip();
}

void AtariPanel::OnChildMouse(wxMouseEvent& event)
{
    OnMouse(event);
}

void AtariPanel::OnMiddleClick(wxMouseEvent& event)
{
    // 保存済みの画像を使って切り替え、停止中も次のデータ更新を待たずに再描画する。
    switch (image_draw_mode_) {
    case ImageDrawMode::kRgbOnly:
        image_draw_mode_ = ImageDrawMode::kGridOnly;
        break;
    case ImageDrawMode::kGridOnly:
        image_draw_mode_ = ImageDrawMode::kBoth;
        break;
    case ImageDrawMode::kBoth:
        image_draw_mode_ = ImageDrawMode::kRgbOnly;
        break;
    }
    canvas_->Refresh(false);
}

void AtariPanel::DrawTensor(
    const torch::Tensor& image, int x, int y, int width, int height)
{
    if (!image.defined() || image.dim() != 3 || image.size(2) != 3) return;

    GLuint texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_RGB,
        static_cast<GLsizei>(image.size(1)), static_cast<GLsizei>(image.size(0)),
        0, GL_RGB, GL_UNSIGNED_BYTE, image.data_ptr<uint8_t>());

    const wxSize canvas_size = canvas_->GetSize() * canvas_->GetContentScaleFactor();
    const float left = 2.0f * static_cast<float>(x) / canvas_size.x - 1.0f;
    const float right = 2.0f * static_cast<float>(x + width) / canvas_size.x - 1.0f;
    const float top = 1.0f - 2.0f * static_cast<float>(y) / canvas_size.y;
    const float bottom = 1.0f - 2.0f * static_cast<float>(y + height) / canvas_size.y;

    glEnable(GL_TEXTURE_2D);
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(left, top);
    glTexCoord2f(1.0f, 0.0f); glVertex2f(right, top);
    glTexCoord2f(1.0f, 1.0f); glVertex2f(right, bottom);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(left, bottom);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &texture);
}

void AtariPanel::Render()
{
    ANET_PROFILE_FUNC();
    if (context_ == nullptr || canvas_ == nullptr) return;
    canvas_->SetCurrent(*context_);

    const wxSize size = canvas_->GetSize() * canvas_->GetContentScaleFactor();
    if (size.x <= 0 || size.y <= 0) return;
    glViewport(0, 0, size.x, size.y);
    glClearColor(0.08f, 0.08f, 0.08f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // 単独表示は全幅、両方表示は既存の左右比率で、最大整数倍率に拡大する。
    const int margin = 10;
    const bool show_both = image_draw_mode_ == ImageDrawMode::kBoth;
    const int main_area_width = std::max(1,
        (show_both ? size.x * 2 / 3 : size.x) - margin * 2);
    const int side_area_width = std::max(1,
        (show_both ? size.x - size.x * 2 / 3 : size.x) - margin * 2);
    if (image_draw_mode_ != ImageDrawMode::kGridOnly && data_.rgb_hwc.defined()) {
        const int scale = std::max(1, std::min(
            main_area_width / static_cast<int>(data_.rgb_hwc.size(1)),
            (size.y - margin * 2) / static_cast<int>(data_.rgb_hwc.size(0))));
        const int width = static_cast<int>(data_.rgb_hwc.size(1)) * scale;
        const int height = static_cast<int>(data_.rgb_hwc.size(0)) * scale;
        DrawTensor(data_.rgb_hwc, margin + (main_area_width - width) / 2,
            (size.y - height) / 2, width, height);
    }
    if (image_draw_mode_ != ImageDrawMode::kRgbOnly && data_.grid_hwc.defined()) {
        const int scale = std::max(1, std::min(
            side_area_width / static_cast<int>(data_.grid_hwc.size(1)),
            (size.y - margin * 2) / static_cast<int>(data_.grid_hwc.size(0))));
        const int width = static_cast<int>(data_.grid_hwc.size(1)) * scale;
        const int height = static_cast<int>(data_.grid_hwc.size(0)) * scale;
        const int area_x = (show_both ? size.x * 2 / 3 : 0) + margin;
        DrawTensor(data_.grid_hwc, area_x + (side_area_width - width) / 2,
            (size.y - height) / 2, width, height);
    }

    glFlush();
    canvas_->SwapBuffers();
}

AtariView::AtariView(wxWindow* parent)
    : ViewBaseType(parent)
{
    window_ = new AtariPanel(parent_);
}

AtariViewData AtariView::CreateViewData(const anet::rl::TrainEvent& event) const
{
    ANET_PROFILE_FUNC();
    AtariViewData data;
    constexpr int64_t lane = 0;

    // Run 中に変わらないラベルは最初の通知から一度だけ受け取る。
    if (event.env) {
        std::call_once(labels_once_, [&] {
            auto spec = event.env->GetSpec();
            action_labels_ = std::move(spec.action_spec.value_labels);
            if (auto ram = spec.aux_spec.find(AtariEnv::kRamMetric); ram != spec.aux_spec.end()) {
                ram_labels_ = std::move(ram->second.labels);
            }
        });
    }

    if (event.step_result && event.step_result->next_state.obs.Contains(anet::rl::ObsKeys::kGrid)) {
        auto grid = event.step_result->next_state.obs.At(anet::rl::ObsKeys::kGrid)[lane]
            .detach().to(torch::kCPU);
        data.grid_hwc = grid.squeeze(0).unsqueeze(2).repeat({ 1, 1, 3 }).contiguous();

        const auto aux_list = event.step_result->GetAuxDataList(static_cast<int>(lane));
        if (!aux_list.empty()) {
            // 自動Reset後のenvではなく、この遷移で保存した画面を表示する。
            if (const auto rgb = aux_list[0].find("rgb_frame"); rgb != aux_list[0].end()) {
                data.rgb_hwc = rgb->second.detach().to(torch::kCPU).permute({1, 2, 0}).contiguous();
            }
            data.game_score = GetAuxFloat(aux_list[0], "game_score", 0.0f);
            data.lives = GetAuxInt64(aux_list[0], "lives", 0);
            data.game_steps = GetAuxInt64(aux_list[0], AtariEnv::kGameSteps, 0);
            data.game_frames = GetAuxInt64(aux_list[0], "game_frames", 0);
            // 補助データの表示可能な要素を、仕様と同じ番号順で読む。
            if (const auto ram = aux_list[0].find(AtariEnv::kRamMetric);
                ram != aux_list[0].end() && ram->second.defined()) {
                ANET_CHECK_MSG(ram->second.numel() == static_cast<int64_t>(ram_labels_.size()),
                    "AtariView: " << AtariEnv::kRamMetric << " has " << ram->second.numel()
                    << " elements, expected " << ram_labels_.size() << " labels.");
                ANET_CHECK_MSG(ram->second.device().is_cpu(),
                    "AtariView: " << AtariEnv::kRamMetric << " is on " << ram->second.device() << ", expected CPU.");
                const auto tensor = ram->second.contiguous();
                const auto* values = tensor.data_ptr<float>();
                for (size_t i = 0; i < ram_labels_.size(); ++i) {
                    if (!std::isnan(values[i])) data.ram_metrics.emplace_back(ram_labels_[i], values[i]);
                }
            }
        }
    }

    if (event.experience.reward.defined() && event.experience.reward.numel() > lane) {
        data.reward = event.experience.reward[lane].item<float>();
    }
    if (event.action_info) {
        const auto actions = event.action_info->GetAction(torch::kCPU);
        if (actions.defined() && actions.numel() > lane) {
            const auto action = actions[lane].item<int64_t>();
            if (0 <= action && action < static_cast<int64_t>(action_labels_.size())) {
                data.action_name = action_labels_[static_cast<size_t>(action)];
            }
        }
    }
    return data;
}

std::shared_ptr<anet::rl::gui::View> AtariViewCreator::CreateView(
    wxWindow* parent,
    const anet::ConfigData& config_data,
    std::shared_ptr<anet::rl::Notifier> notifier) const
{
    return std::make_shared<AtariView>(parent);
}
