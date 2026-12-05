#include "anet/gui.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <format>
#include <sstream>
#include <wx/grid.h>
#include <wx/overlay.h>
#include "anet/env.hpp"
#include "anet/metrics.hpp"

namespace anet::rl::gui {
    // イベントIDの実体化
    wxDEFINE_EVENT(EVT_FORWARDED_MOUSE, anet::rl::gui::ForwardedMouseEvent);
    wxDEFINE_EVENT(EVT_FORWARDED_KEY, anet::rl::gui::ForwardedKeyEvent);
}

using namespace anet::rl::gui;
namespace LOG = anet::log;


// ======================================================
// ForwardedMouseEvent
// ======================================================

ForwardedMouseEvent::ForwardedMouseEvent(wxEventType commandType, int id)
    : wxCommandEvent(commandType, id), source_window_(nullptr)
{
    ;
}

ForwardedMouseEvent::ForwardedMouseEvent(const ForwardedMouseEvent& event)
    : wxCommandEvent(event), raw_event_(event.raw_event_), source_window_(event.source_window_)
{
    ;
}

wxEvent* ForwardedMouseEvent::Clone() const
{
    return new ForwardedMouseEvent(*this);
}


// ======================================================
// ForwardedKeyEvent
// ======================================================

ForwardedKeyEvent::ForwardedKeyEvent(wxEventType commandType, int id)
    : wxCommandEvent(commandType, id), source_window_(nullptr)
{
    ;
}

ForwardedKeyEvent::ForwardedKeyEvent(const ForwardedKeyEvent& event)
    : wxCommandEvent(event), raw_event_(event.raw_event_), source_window_(event.source_window_)
{
    ;
}

wxEvent* ForwardedKeyEvent::Clone() const
{
    return new ForwardedKeyEvent(*this);
}


// ======================================================
// Panel
// ======================================================

Panel::Panel(wxWindow* parent, wxWindowID id, const wxPoint& pos, const wxSize& size, long style, const wxString& name)
    // 停止中もサイズで変わる描画の古い位置を消す。明示styleにも同じ保証を適用する。
    : wxPanel(parent, id, pos, size, style | wxFULL_REPAINT_ON_RESIZE, name)
{
    Bind(wxEVT_LEFT_DOWN, &Panel::OnMouse, this);
    Bind(wxEVT_RIGHT_DOWN, &Panel::OnMouse, this);
    Bind(wxEVT_LEFT_DCLICK, &Panel::OnMouse, this);
    Bind(wxEVT_CHAR_HOOK, &Panel::OnKey, this);
}

void Panel::OnMouse(wxMouseEvent& event)
{
    SetFocus();
    ForwardedMouseEvent new_event(EVT_FORWARDED_MOUSE, GetId());
    new_event.SetEventObject(this);
    new_event.SetWindow(this);
    new_event.SetMouseEvent(event);
    ProcessEvent(new_event);
    event.Skip();
}

void Panel::OnKey(wxKeyEvent& event)
{
    //LOG::info() << "Panel::OnKey() type=" << event.GetEventType();
    ANET_LOG_DEBUG("KeyCode=" << event.GetKeyCode() << " EventType=" << event.GetEventType());

    ForwardedKeyEvent new_event(EVT_FORWARDED_KEY, GetId());
    new_event.SetEventObject(this);
    new_event.SetWindow(this);
    new_event.SetKeyEvent(event);
    ProcessEvent(new_event);
    // 標準のキー処理へ渡し、親PanelへのCHAR_HOOKの多重伝播はここで止める。
    event.Skip();
    event.StopPropagation();
}


// =============================================================
// AuiLayoutFrame
// =============================================================

// wxAuiManager::SaveLayout / LoadLayout と AuiLayoutFrame の間を仲介する serializer 実装。
namespace aui_layout_detail {

    // SaveLayout の結果を vector に貯めるだけの serializer。
    // dock_size には wxAUI が内部 dock の実サイズを入れてくれる。
    class LayoutSnapshot final : public wxAuiSerializer {
    public:
        void SavePane(const wxAuiPaneLayoutInfo& pane) override { panes_.push_back(pane); }

        // wxAuiNotebook は不使用のため空実装
        void BeforeSaveNotebook(const wxString&) override {}
        void SaveNotebookTabControl(const wxAuiTabLayoutInfo&) override {}

        std::vector<wxAuiPaneLayoutInfo>& Panes() { return panes_; }
    private:
        std::vector<wxAuiPaneLayoutInfo> panes_;
    };

    // 編集済み snapshot を wxAuiManager::LoadLayout へ流し込む deserializer。
    // AfterLoad の既定実装が Update() を 1 回呼ぶ。
    class LayoutRestorer final : public wxAuiDeserializer {
    public:
        LayoutRestorer(wxAuiManager& manager, std::vector<wxAuiPaneLayoutInfo> panes)
            : wxAuiDeserializer(manager), panes_(std::move(panes)) {}
        std::vector<wxAuiPaneLayoutInfo> LoadPanes() override { return std::move(panes_); }
        std::vector<wxAuiTabLayoutInfo> LoadNotebookTabs(const wxString&) override { return {}; }
    private:
        std::vector<wxAuiPaneLayoutInfo> panes_;
    };

}   // namespace aui_layout_detail

AuiLayoutFrame::AuiLayoutFrame(const wxString& title, const wxSize& size)
    : wxFrame(nullptr, wxID_ANY, title, wxDefaultPosition, size)
{
    // AUI Managerの管理下に置く
    aui_mgr_.SetManagedWindow(this);

    // レイアウト機構が必要とするイベントを購読する (メニューは RegisterPaneMenu で個別に Bind)
    Bind(wxEVT_SIZE, &AuiLayoutFrame::OnFrameSize, this);
    Bind(wxEVT_AUI_PANE_BUTTON, [this](wxAuiManagerEvent& event) {
        // wxより後にBindして先に受け取り、宣言更新前の古いpinも同じ判定で止める。
        const auto* pane = event.GetPane();
        if (event.GetButton() == wxAUI_BUTTON_PIN && pane && !CanHidePane(*pane)) return;
        event.Skip();
    });
    Bind(wxEVT_AUI_PANE_CLOSE, &AuiLayoutFrame::OnAuiPaneClose, this);
    Bind(wxEVT_AUI_PANE_MAXIMIZE, &AuiLayoutFrame::OnAuiPaneMaximize, this);
    Bind(wxEVT_AUI_PANE_RESTORE, &AuiLayoutFrame::OnAuiPaneRestore, this);
}

AuiLayoutFrame::~AuiLayoutFrame()
{
    aui_mgr_.UnInit();
}

void AuiLayoutFrame::RegisterPaneMenu(int menu_id, wxWindow* window)
{
    pane_menu_bindings_.push_back({ .menu_id = menu_id, .window = window });
    Bind(wxEVT_MENU, &AuiLayoutFrame::OnTogglePaneMenu, this, menu_id);
}

bool anet::rl::gui::IsPaneOpen(const wxAuiPaneInfo& pane, bool has_maximized_pane)
{
    // wxAUIが最大化時に退避するのはdockされた非toolbar paneの非表示フラグだけ。
    return pane.IsOk() && (pane.IsShown() || (has_maximized_pane && pane.IsDocked()
        && !pane.IsToolbar() && !pane.HasFlag(wxAuiPaneInfo::savedHiddenState)));
}

void AuiLayoutFrame::UpdatePaneMenuChecks()
{
    for (const auto& binding : pane_menu_bindings_) {
        auto& pane = aui_mgr_.GetPane(binding.window);
        if (pane.IsOk()) {
            CheckPaneMenuItem(binding.menu_id, IsPaneOpen(pane, HasMaximizedPane()));
        }
    }
}

void AuiLayoutFrame::SchedulePolicy()
{
    // リサイズ嵐などでの多重実行を 1 回に集約する
    if (layout_policy_scheduled_) return;

    layout_policy_scheduled_ = true;
    CallAfter([this]() {
        layout_policy_scheduled_ = false;
        ApplyLayoutPolicy();
    });
}

void AuiLayoutFrame::SyncDockSizesToPanes()
{
    // 側面の dock の実サイズを pane.dock_size へ書き戻す。
    // dock が消えても (hide/maximize)、dock 再生成時に pane.dock_size が
    // 読まれるため、サイズが復元される。Centre は伸縮領域の寸法なので、
    // 一時的に Centre に移った pane の側面の記憶幅を上書きしない。
    aui_layout_detail::LayoutSnapshot snapshot;
    aui_mgr_.SaveLayout(snapshot);
    for (const auto& info : snapshot.Panes()) {
        if (info.dock_size <= 0 || info.dock_direction == wxAUI_DOCK_CENTER) continue;
        auto& live = aui_mgr_.GetPane(info.name);
        if (live.IsOk()) live.dock_size = info.dock_size;
    }
}

bool AuiLayoutFrame::HasMaximizedPane() const
{
    const auto& panes = aui_mgr_.GetAllPanes();
    for (size_t i = 0; i < panes.GetCount(); ++i) {
        if (panes.Item(i).IsMaximized()) return true;
    }
    return false;
}

std::vector<wxAuiPaneLayoutInfo> AuiLayoutFrame::TakeLayoutSnapshot()
{
    // SaveLayout は dock に属さない pane (非表示・浮動) の dock_size を 0 にするため、
    // そのまま LoadLayout へ戻すと pane 側の記憶幅が消える。0 の pane と、
    // 伸縮する Centre の pane は live の記憶値 (pane.dock_size) で補完する。
    aui_layout_detail::LayoutSnapshot snapshot;
    aui_mgr_.SaveLayout(snapshot);
    for (auto& info : snapshot.Panes()) {
        if (info.dock_size > 0 && info.dock_direction != wxAUI_DOCK_CENTER) continue;
        auto& live = aui_mgr_.GetPane(info.name);
        if (live.IsOk()) info.dock_size = live.dock_size;
    }
    return std::move(snapshot.Panes());
}

void AuiLayoutFrame::ApplyLayoutSnapshot(std::vector<wxAuiPaneLayoutInfo> panes)
{
    aui_layout_detail::LayoutRestorer restorer(aui_mgr_, std::move(panes));
    aui_mgr_.LoadLayout(restorer);
}

wxAuiPaneLayoutInfo* AuiLayoutFrame::FindPaneLayout(std::vector<wxAuiPaneLayoutInfo>& panes, const wxString& name)
{
    for (auto& info : panes) {
        if (info.name == name) return &info;
    }
    return nullptr;
}

bool AuiLayoutFrame::IsInHomeDock(const wxAuiPaneInfo& pane, int direction, int layer)
{
    return pane.IsOk() && pane.IsShown() && pane.IsDocked()
        && pane.dock_direction == direction
        && pane.dock_layer == layer;
}

wxAuiPaneInfo AuiLayoutFrame::MakeUniquePaneInfo(const wxString& name, const wxString& caption, const wxString& sub_caption)
{
    long long timestamp = wxGetLocalTimeMillis().GetValue();
    wxString unique_name = wxString::Format("%s_%lld", name, timestamp);
    auto new_caption = caption;
    if (!sub_caption.empty()) new_caption += " " + sub_caption;
    return wxAuiPaneInfo().Name(unique_name).Caption(new_caption);
}

void AuiLayoutFrame::OnFrameSize(wxSizeEvent& event)
{
    event.Skip();
    SchedulePolicy();
}

void AuiLayoutFrame::OnTogglePaneMenu(wxCommandEvent& event)
{
    const PaneMenuBinding* binding = FindBindingByMenuId(event.GetId());
    if (!binding) return;

    auto& pane = aui_mgr_.GetPane(binding->window);
    if (!pane.IsOk()) return;
    SetPaneOpen(pane, event.IsChecked());
}

void AuiLayoutFrame::SetPaneOpen(wxAuiPaneInfo& pane, bool open)
{
    // UI の有効状態を経由しない要求も、状態を書き換える前に止める。
    if (!open && !CanHidePane(pane)) return;

    // dock の構成を変える前に最大化を解く。wx も dock 付きの追加や dock への drop では先に解く。
    // 最大化を残すと、開いた pane が最大化した pane の横に並ぶだけで、サッシも等分も効かない。
    if (HasMaximizedPane()) aui_mgr_.RestoreMaximizedPane();

    if (open) {
        OnPaneShowing(pane);
    } else {
        // 非表示化で dock が消える前に、実 dock サイズを pane 側へ退避する
        SyncDockSizesToPanes();
        OnPaneHiding(pane);
    }

    pane.Show(open);
    aui_mgr_.Update();
    ApplyLayoutPolicy();
}

void AuiLayoutFrame::OnAuiPaneClose(wxAuiManagerEvent& event)
{
    wxAuiPaneInfo* pane = event.GetPane();
    if (!pane) {
        event.Skip();
        return;
    }

    // 古い caption の ✕ や直接送られたイベントも同じ契約で拒否する。
    if (!CanHidePane(*pane)) {
        event.Veto();
        return;
    }

    // 実際の hide+Update は wxAUI 側がこの後で行うため、dock が実在するここで退避する
    SyncDockSizesToPanes();

    // メニューのチェックを外す
    if (const PaneMenuBinding* binding = FindBindingByWindow(pane->window)) {
        CheckPaneMenuItem(binding->menu_id, false);
    }
    pane->SetFlag(wxAuiPaneInfo::savedHiddenState, true);
    OnPaneHiding(*pane);

    // wxのfloating frameは遅延破棄される。ClosePaneがframe参照を消す前に、
    // 移動するwindowを旧sizerから外し、次のUpdateでの二重登録を防ぐ。
    if (pane->IsFloating() && pane->frame) {
        if (auto* sizer = pane->window->GetContainingSizer()) sizer->Detach(pane->window);
    }

    // ポリシー適用はクローズ処理の完了後に行う必要があるため遅延させる
    SchedulePolicy();
    event.Skip();
}

void AuiLayoutFrame::OnAuiPaneMaximize(wxAuiManagerEvent& event)
{
    // maximize で他 pane の dock が消える前に、実 dock サイズを退避する
    SyncDockSizesToPanes();
    // wx が実際に他 pane を隠したあとで、表示に依存する処理を同期する。
    SchedulePolicy();
    event.Skip();
}

void AuiLayoutFrame::OnAuiPaneRestore(wxAuiManagerEvent& event)
{
    // restore によるレイアウト再構築の完了後にポリシーを再適用する
    SchedulePolicy();
    event.Skip();
}

const AuiLayoutFrame::PaneMenuBinding* AuiLayoutFrame::FindBindingByMenuId(int menu_id) const
{
    for (const auto& binding : pane_menu_bindings_) {
        if (binding.menu_id == menu_id) return &binding;
    }
    return nullptr;
}

const AuiLayoutFrame::PaneMenuBinding* AuiLayoutFrame::FindBindingByWindow(wxWindow* window) const
{
    for (const auto& binding : pane_menu_bindings_) {
        if (binding.window == window) return &binding;
    }
    return nullptr;
}

void AuiLayoutFrame::CheckPaneMenuItem(int menu_id, bool checked)
{
    wxMenuBar* menu_bar = GetMenuBar();
    if (!menu_bar) return;
    // メニュー項目を持たない pane 登録を許容する
    if (!menu_bar->FindItem(menu_id)) return;
    menu_bar->Check(menu_id, checked);
}


// ======================================================
// ViewRepository
// ======================================================

void ViewRepository::Register(std::shared_ptr<ViewCreator> creator)
{
    std::lock_guard<std::mutex> lock(mtx_);
    auto class_id = creator->GetTargetClassId();
    if (!creators_.try_emplace(class_id, std::move(creator)).second) {
        ANET_SYSTEM_ERROR("View creator is already registered. class_id='" << class_id << "'");
    }
}

std::shared_ptr<ViewCreator> ViewRepository::GetViewCreator(const std::string& class_id) const
{
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = creators_.find(class_id);
    if (it == creators_.end()) return nullptr;
    return it->second;
}


// ======================================================
// DefaultViewFactory
// ======================================================

DefaultViewFactory::DefaultViewFactory(const anet::ConfigData& config_data)
    : config_data_(config_data)
{
    ;
}

std::shared_ptr<View> DefaultViewFactory::CreateView(
    wxWindow* parent, const std::string& class_id, std::shared_ptr<Notifier> notifier) const
{
    auto creator = ViewRepository::Instance().GetViewCreator(class_id);
    if (creator == nullptr)
        return nullptr;

    auto view  = creator->CreateView(parent, config_data_, notifier);

    return view;
}

// =============================================================
// 列見出しのドラッグによる列の移動
// =============================================================

namespace {

    // ======================================================
    // 表の列の移動
    // ======================================================

    // 見出しのドラッグの途中の状態。見出しwindowへBindした処理が共有し、そのwindowと同じ寿命で持つ。
    struct ColumnDragState {
        int column = wxNOT_FOUND; ///< 掴んだ列の番号。掴めない位置で押したときはwxNOT_FOUND
        int press_x = 0;          ///< 押した位置の見出しwindowのx
        bool dragging = false;
        int boundary = 0;         ///< 差し込む境界の表示位置。この位置にある列の前へ入れる
        wxOverlay marker;
    };
}

static int ColumnLeft(const wxGrid& grid, int position)
{
    // wxの列の右端は非公開なので、表示位置の順に公開の幅を足す。列は数十本なので毎回数える。
    int left = 0;
    for (int pos = 0; pos < position; ++pos) left += grid.GetColSize(grid.GetColAt(pos));
    return left;
}

static int LabelToGridX(const wxGrid& grid, int label_x)
{
    // 見出しwindowは固定列の右から始まり、セルと同じだけ横にスクロールする。
    int grid_x = 0;
    grid.CalcUnscrolledPosition(label_x + ColumnLeft(grid, grid.GetNumberFrozenCols()), 0, &grid_x, nullptr);
    return grid_x;
}

static int GridToLabelX(const wxGrid& grid, int grid_x)
{
    int label_x = 0;
    grid.CalcScrolledPosition(grid_x, 0, &label_x, nullptr);
    return label_x - ColumnLeft(grid, grid.GetNumberFrozenCols());
}

static int FindDraggableColumn(const wxGrid& grid, int grid_x)
{
    // 固定列と、wxが列幅の変更に使う境界の帯は掴ませない。
    const int column = grid.XToCol(grid_x);
    if (column == wxNOT_FOUND || grid.GetColPos(column) < grid.GetNumberFrozenCols()) return wxNOT_FOUND;
    const int left = ColumnLeft(grid, grid.GetColPos(column));
    const int edge = grid.FromDIP(WXGRID_LABEL_EDGE_ZONE);
    if (grid_x - left < edge || left + grid.GetColSize(column) - grid_x < edge) return wxNOT_FOUND;
    return column;
}

static int FindDropBoundary(const wxGrid& grid, int grid_x)
{
    // 列の中央より左ならその列の前へ入れる。固定列より前の境界は選ばない。
    const int frozen = grid.GetNumberFrozenCols();
    int left = ColumnLeft(grid, frozen);
    for (int pos = frozen; pos < grid.GetNumberCols(); ++pos) {
        const int width = grid.GetColSize(grid.GetColAt(pos));
        if (grid_x < left + width / 2) return pos;
        left += width;
    }
    return grid.GetNumberCols();
}

static void ScrollTowardPointer(wxGrid& grid, const wxWindow& label, int label_x)
{
    // 見出しの外へ出たら1単位ずつ送り、隠れている列の間へも落とせるようにする。端ではwxが止める。
    int view_x = 0, view_y = 0;
    grid.GetViewStart(&view_x, &view_y);
    if (label_x < 0 && view_x > 0) grid.Scroll(view_x - 1, view_y);
    else if (label_x >= label.GetClientSize().x) grid.Scroll(view_x + 1, view_y);
}

static void DrawDropMarker(wxWindow& label, ColumnDragState& state, int label_x)
{
    // 見出しの描画はwxに任せ、差し込む境界の縦線だけを上に重ねる。
    wxOverlayDC dc(state.marker, &label);
    dc.Clear();
    dc.SetPen(wxPen(wxSystemSettings::GetColour(wxSYS_COLOUR_HIGHLIGHT), label.FromDIP(2)));
    dc.DrawLine(label_x, 0, label_x, label.GetClientSize().y);
}

static void EndColumnDrag(wxWindow& label, ColumnDragState& state)
{
    // 印を消してから取り込んだマウスを返し、次の押下に備えて掴んだ列を忘れる。
    if (state.dragging) {
        {
            wxOverlayDC dc(state.marker, &label);
            dc.Clear();
        }
        state.marker.Reset();
        if (label.HasCapture()) label.ReleaseMouse();
    }
    state.column = wxNOT_FOUND;
    state.dragging = false;
}

void anet::rl::gui::EnableColumnDragMove(wxGrid& grid)
{
    // 固定していない列の見出しwindowだけで掴み、取り込んだマウスで固定列の上や窓の外まで追う。
    // 見出しwindowはgridの子なので、Bindした処理が動く間はgridも生きている。
    auto* label = grid.GetGridColLabelWindow();
    auto state = std::make_shared<ColumnDragState>();
    const auto press = [&grid, label, state](wxMouseEvent& event) {
        EndColumnDrag(*label, *state);
        state->column = FindDraggableColumn(grid, LabelToGridX(grid, event.GetX()));
        state->press_x = event.GetX();
        event.Skip();
    };
    label->Bind(wxEVT_LEFT_DOWN, press);
    label->Bind(wxEVT_LEFT_DCLICK, press);
    label->Bind(wxEVT_MOTION, [&grid, label, state](wxMouseEvent& event) {
        if (state->column == wxNOT_FOUND || !event.LeftIsDown()) {
            event.Skip();
            return;
        }
        // 掴んでいる間の移動はwxへ渡さない。閾値まではクリックのまま、越えたらドラッグとして追う。
        if (!state->dragging) {
            const int threshold = std::max(1, wxSystemSettings::GetMetric(wxSYS_DRAG_X, label));
            if (std::abs(event.GetX() - state->press_x) < threshold) return;
            state->dragging = true;
            if (!label->HasCapture()) label->CaptureMouse();
        }
        ScrollTowardPointer(grid, *label, event.GetX());
        state->boundary = FindDropBoundary(grid, LabelToGridX(grid, event.GetX()));
        DrawDropMarker(*label, *state, GridToLabelX(grid, ColumnLeft(grid, state->boundary)));
    });
    label->Bind(wxEVT_LEFT_UP, [&grid, label, state](wxMouseEvent& event) {
        if (!state->dragging) {
            EndColumnDrag(*label, *state);
            event.Skip();
            return;
        }
        // ドラッグを離したときは並べ替えのクリックにしない。wxの列ドラッグと同じ通知を送ってから動かす。
        const int column = state->column;
        const int current = grid.GetColPos(column);
        const int position = state->boundary > current ? state->boundary - 1 : state->boundary;
        EndColumnDrag(*label, *state);
        if (position == current) return;
        wxGridEvent move(grid.GetId(), wxEVT_GRID_COL_MOVE, &grid, position, column);
        if (grid.GetEventHandler()->ProcessEvent(move) && !move.IsAllowed()) return;
        grid.SetColPos(column, position);
    });
    label->Bind(wxEVT_MOUSE_CAPTURE_LOST, [label, state](wxMouseCaptureLostEvent&) {
        EndColumnDrag(*label, *state);
    });
}

// Evaluation Traceの表示・再生補助
wxBitmapBundle anet::rl::gui::MakePlaybackBitmap(PlaybackIcon icon, const wxColour& colour)
{
    // 形と色を分け、テーマが変わった時だけSVGを再生成できるようにする。
    const std::array<const char*, 7> shapes{
        R"(<path d="M4 2 L13 8 L4 14 Z"/>)",
        R"(<path d="M4 2 H7 V14 H4 Z M9 2 H12 V14 H9 Z"/>)",
        R"(<rect x="3" y="3" width="10" height="10"/>)",
        R"(<path d="M10 2 L2 8 L10 14 Z M12 2 H14 V14 H12 Z"/>)",
        R"(<path d="M2 2 H4 V14 H2 Z M6 2 L14 8 L6 14 Z"/>)",
        R"(<path d="M8 2 L1 8 L8 14 Z M15 2 L8 8 L15 14 Z"/>)",
        R"(<path d="M1 2 L8 8 L1 14 Z M8 2 L15 8 L8 14 Z"/>)"};
    const auto svg = wxString::Format(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 16 16\"><g fill=\"%s\">%s</g></svg>",
        colour.GetAsString(wxC2S_HTML_SYNTAX), wxString::FromUTF8(shapes.at(static_cast<size_t>(icon))));
    return wxBitmapBundle::FromSVG(svg.utf8_str(), wxSize(16, 16));
}


// ======================================================
// Trace 行の並べ替え
// ======================================================

void TraceRowSorter::Reset(std::optional<size_t> step_column)
{
    // 開き直しでは保持値と並べ替えの両方を既定へ戻す。
    rows_.clear();
    step_column_ = step_column;
    column_ = step_column;
    ascending_ = false;
}

bool TraceRowSorter::ComesBefore(const Row& left, const Row& right) const
{
    // step列はfloatの丸めを避け、行が持つ実stepで比較する。
    if (column_ && column_ != step_column_) {
        const float a = left.values.at(*column_);
        const float b = right.values.at(*column_);
        const bool a_finite = std::isfinite(a);
        const bool b_finite = std::isfinite(b);
        if (a_finite != b_finite) return a_finite;
        if (a_finite && a != b) return ascending_ ? a < b : a > b;
    } else if (left.step != right.step) {
        return ascending_ ? left.step < right.step : left.step > right.step;
    }
    // 同値の中は向きにかかわらずstepの新しい順を保つ。
    if (left.step != right.step) return left.step > right.step;
    return left.id > right.id;
}

void TraceRowSorter::ToggleColumn(size_t column)
{
    ANET_PROFILE_FUNC();
    // 別の列は降順から始め、同じ列だけ向きを反転する。
    ascending_ = column_ == column ? !ascending_ : false;
    column_ = column;
    std::sort(rows_.begin(), rows_.end(), [this](const auto& a, const auto& b) { return ComesBefore(a, b); });
}

size_t TraceRowSorter::Upsert(Row row)
{
    ANET_PROFILE_FUNC();
    // 遅延確定した行だけを取り出し、新規行と同じ挿入経路へ戻す。
    const auto previous = std::find_if(rows_.begin(), rows_.end(), [&](const auto& value) { return value.id == row.id; });
    if (previous != rows_.end()) rows_.erase(previous);
    // 既定の新しい行は先頭へ足すだけにし、全行の値や画像を動かさない。
    const auto position = rows_.empty() || ComesBefore(row, rows_.front()) ? rows_.begin()
        : std::lower_bound(rows_.begin(), rows_.end(), row,
            [this](const auto& a, const auto& b) { return ComesBefore(a, b); });
    const auto index = static_cast<size_t>(std::distance(rows_.begin(), position));
    rows_.insert(position, std::move(row));
    return index;
}

std::optional<int64_t> TraceRowSorter::Trim(size_t max_rows)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(max_rows > 0, "Invalid trace row limit. max_rows=" << max_rows << " expected=integer >= 1.");
    if (rows_.size() <= max_rows) return std::nullopt;
    // 表示順と独立に最古を選ぶ。既定のstep降順では末尾だけで決まる。
    const auto oldest = !ascending_ && column_ == step_column_ ? std::prev(rows_.end())
        : std::min_element(rows_.begin(), rows_.end(), [](const auto& a, const auto& b) {
            return a.step != b.step ? a.step < b.step : a.id < b.id;
        });
    const int64_t id = oldest->id;
    rows_.erase(oldest);
    return id;
}

std::vector<int64_t> TraceRowSorter::GetDisplayOrder() const
{
    std::vector<int64_t> ids;
    ids.reserve(rows_.size());
    for (const auto& row : rows_) ids.push_back(row.id);
    return ids;
}

namespace {

// ======================================================
// Trace の出力
// ======================================================

std::string TraceDumpPrefix(const anet::rl::StepTrace& trace)
{
    return "Trace dump step=" + std::to_string(trace.step) + " lane=" + std::to_string(trace.lane) + ":";
}

torch::Tensor TraceDumpCpuTensor(const torch::Tensor& value)
{
    return value.defined() ? value.to(torch::kCPU) : value;
}

anet::TensorDict TraceDumpCpuDict(const anet::TensorDict& values)
{
    anet::TensorDict cpu;
    for (const auto& [key, value] : values) cpu.Set(key, TraceDumpCpuTensor(value));
    return cpu;
}

anet::rl::AuxData TraceDumpCpuAux(const anet::rl::AuxData& values)
{
    anet::rl::AuxData cpu;
    for (const auto& [key, value] : values) cpu.emplace(key, TraceDumpCpuTensor(value));
    return cpu;
}

anet::rl::BatchState TraceDumpCpuState(const anet::rl::BatchState& state)
{
    return {TraceDumpCpuDict(state.obs), TraceDumpCpuTensor(state.done),
        TraceDumpCpuTensor(state.truncated), TraceDumpCpuTensor(state.episode_start)};
}

void AppendTraceTensorSummary(std::ostream& output, const torch::Tensor& value)
{
    // 要素が一つのときだけ値を読む。大きなTensorはdeviceも元のまま知らせる。
    if (!value.defined()) output << "undefined";
    else if (value.numel() == 1) output << TraceDumpCpuTensor(value).item<double>();
    else output << value.sizes() << ' ' << value.scalar_type() << ' ' << value.device();
}

template<class Dictionary>
void AppendTraceTensorFields(std::ostream& output, const char* prefix, const Dictionary& values,
    const anet::TensorSpecMap* specs = nullptr)
{
    // mapの実装によらず、同じ通知の項目は同じ順で読めるようにする。
    std::vector<std::pair<std::string, torch::Tensor>> ordered(values.begin(), values.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [key, value] : ordered) {
        if (specs && value.defined()) {
            const auto spec = specs->find(key);
            if (spec != specs->end() && !spec->second.labels.empty()) {
                const auto& labels = spec->second.labels;
                ANET_CHECK_MSG(value.numel() == static_cast<int64_t>(labels.size()),
                    "Trace dump: " << prefix << key << " has " << value.numel()
                    << " elements, expected " << labels.size() << " labels.");
                // ダンプを求められたときだけ、Tensor をまとめて CPU で読める形にする。
                const auto flat = TraceDumpCpuTensor(value).flatten().to(torch::kFloat64).contiguous();
                const auto* scalars = flat.data_ptr<double>();
                for (size_t i = 0; i < labels.size(); ++i) {
                    if (!std::isnan(scalars[i])) {
                        output << ' ' << prefix << key << '.' << labels[i] << '=' << scalars[i];
                    }
                }
                continue;
            }
        }
        output << ' ' << prefix << key << '=';
        AppendTraceTensorSummary(output, value);
    }
}

} // namespace

std::string TraceDumpFormatter::FormatInfo(const Data& data, const anet::rl::StepTrace& trace,
    std::span<const anet::rl::StepTraceColumnSpec> columns, std::span<const float> displayed_values,
    const anet::rl::EnvSpec& env_spec)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(data.action_info && data.step_result,
        "Trace dump notification is unavailable. step=" << trace.step << " expected=action_info and step_result.");
    ANET_CHECK_MSG(columns.size() == displayed_values.size() && columns.size() <= trace.value_ready.size(),
        "Invalid trace dump columns. step=" << trace.step << " columns=" << columns.size()
        << " values=" << displayed_values.size() << " expected=matching column and value counts.");
    std::ostringstream output;
    output.precision(4);
    output << TraceDumpPrefix(trace);
    const auto& actions = env_spec.action_spec;
    // 列の構成によらない通知項目は、列のあとへ必ず付ける。
    for (size_t i = 0; i < columns.size(); ++i) {
        output << ' ' << columns[i].label << '=';
        if (!trace.value_ready[i]) output << "pending";
        else output << FormatTraceValue(columns[i], displayed_values[i], actions);
    }
    output << " runner=" << data.runner_name << " env=" << data.env_name << " agent=" << data.agent_name
        << " counts.train_step=" << data.counts.train_step << " counts.exp_step=" << data.counts.exp_step
        << " counts.update_step=" << data.counts.update_step << " counts.learn_step=" << data.counts.learn_step
        << " counts.episode_count=" << data.counts.episode_count << " counts.sim_step=" << data.counts.sim_step
        << " action_info.action=";
    const auto action = data.action_info->GetAction();
    if (actions.is_discrete && action.defined() && action.dim() == 1) {
        const auto index = TraceDumpCpuTensor(action)[trace.lane].item<int64_t>();
        output << index << ':' << actions.value_labels.at(static_cast<size_t>(index));
    } else AppendTraceTensorSummary(output, action);
    output << " runner.forced=" << data.forced << " step_result.reward=";
    AppendTraceTensorSummary(output, data.step_result->reward);
    output << " step_result.done=" << trace.done << " step_result.truncated=" << trace.truncated;
    AppendTraceTensorFields(output, "action_info.info.", data.action_info->GetInfo());
    AppendTraceTensorFields(output, "action_info.aux.", data.action_info->GetAuxData());
    for (const auto& aux : data.step_result->GetAuxDataList(static_cast<int>(trace.lane))) {
        AppendTraceTensorFields(output, "step_result.aux.", aux, &env_spec.aux_spec);
    }
    auto text = output.str();
    std::replace(text.begin(), text.end(), '\r', ' ');
    std::replace(text.begin(), text.end(), '\n', ' ');
    return text;
}

std::string TraceDumpFormatter::FormatVerbose(const Data& data, const anet::rl::StepTrace& trace)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(data.action_info && data.step_result,
        "Trace dump notification is unavailable. step=" << trace.step << " expected=action_info and step_result.");
    // 保持中は転送せず、要求されたこの場でCPUの部品を作り、既存の文字列化へ渡す。
    const auto state = TraceDumpCpuState(data.state);
    const auto info = TraceDumpCpuDict(data.action_info->GetInfo());
    const anet::rl::BatchActionInfo action(TraceDumpCpuTensor(data.action_info->GetAction()), info,
        TraceDumpCpuAux(data.action_info->GetAuxData()));
    auto aux = data.step_result->GetAuxDataList();
    for (auto& values : aux) values = TraceDumpCpuAux(values);
    const anet::rl::PlainBatchStepResult result(TraceDumpCpuTensor(data.step_result->reward),
        TraceDumpCpuState(data.step_result->next_state), TraceDumpCpuState(data.step_result->continue_state),
        data.step_result->n_transitions, data.step_result->n_episode_end, std::move(aux));
    std::ostringstream output;
    output << TraceDumpPrefix(trace) << " verbose\nstate=" << state.ToString()
        << "\naction_info=" << action.ToString() << "\naction_info.info=" << info.ToString();
    if (const auto& hint = data.action_info->GetReplayInitialPriorityHint()) {
        output << "\naction_info.replay_initial_priority_hint=" << anet::ToString(TraceDumpCpuTensor(hint->GetPayload()));
    }
    output << "\nstep_result=" << result.ToString();
    return output.str();
}


// ======================================================
// Trace の再生
// ======================================================

void TracePlayer::SetRows(std::vector<int64_t> playback_order)
{
    // 表の下端から上端の再生順を受け、行IDで選択を追跡する。
    rows_ = std::move(playback_order);
    if (rows_.empty()) {
        selected_.reset();
        playing_ = false;
        progress_ = 0;
    } else if (selected_ && std::find(rows_.begin(), rows_.end(), *selected_) == rows_.end()) {
        selected_ = rows_.front();
        progress_ = 0;
    }
}

void TracePlayer::Select(int64_t id, bool keep_playing)
{
    ANET_CHECK_MSG(std::find(rows_.begin(), rows_.end(), id) != rows_.end(),
        "Trace selection is unavailable. id=" << id << " expected=a retained row.");
    selected_ = id;
    if (!keep_playing) playing_ = false;
    progress_ = 0;
}

bool TracePlayer::CanPlay(double base_steps_per_second) const
{
    ANET_CHECK_MSG(std::isfinite(base_steps_per_second) && base_steps_per_second >= 0,
        "Invalid trace playback rate. base_rate=" << base_steps_per_second << " expected=finite nonnegative value.");
    return !rows_.empty() && base_steps_per_second > 0;
}

std::string TracePlayer::Play()
{
    if (rows_.empty()) return {};
    // Liveと上端での再生開始だけを下端へ戻す。
    if (!selected_ || (!playing_ && *selected_ == rows_.back())) selected_ = rows_.front();
    playing_ = true;
    progress_ = 0;
    return "Trace: play";
}

std::string TracePlayer::Pause()
{
    if (rows_.empty()) return {};
    if (!selected_) selected_ = rows_.back();
    playing_ = false;
    progress_ = 0;
    return "Trace: pause";
}

std::string TracePlayer::Stop()
{
    selected_.reset();
    playing_ = false;
    progress_ = 0;
    return "Trace: stop (live)";
}

std::string TracePlayer::StepForward()
{
    if (rows_.empty()) return {};
    // Liveは表の上端を起点とし、通常の端判定へ進める。
    if (!selected_) selected_ = rows_.back();
    playing_ = false;
    progress_ = 0;
    const auto found = std::find(rows_.begin(), rows_.end(), *selected_);
    if (std::next(found) == rows_.end()) return "Trace: end";
    selected_ = *std::next(found);
    return "Trace: step";
}

std::string TracePlayer::StepBack()
{
    if (rows_.empty()) return {};
    // Liveも表の上端から一つ戻し、1件だけならstartになる。
    if (!selected_) selected_ = rows_.back();
    playing_ = false;
    progress_ = 0;
    const auto found = std::find(rows_.begin(), rows_.end(), *selected_);
    if (found == rows_.begin()) return "Trace: start";
    selected_ = *std::prev(found);
    return "Trace: step back";
}

double TracePlayer::GetSpeed() const
{
    return std::ldexp(1.0, speed_index_ - 3);
}

std::string TracePlayer::GetSpeedLabel() const
{
    const std::array<const char*, 7> labels{ "x0.125", "x0.25", "x0.5", "x1", "x2", "x4", "x8" };
    return labels[speed_index_];
}

std::string TracePlayer::Faster()
{
    const bool at_end = speed_index_ == 6;
    if (!at_end) ++speed_index_;
    return "Trace: speed " + GetSpeedLabel() + (at_end ? " (max)" : "");
}

std::string TracePlayer::Slower()
{
    const bool at_end = speed_index_ == 0;
    if (!at_end) --speed_index_;
    return "Trace: speed " + GetSpeedLabel() + (at_end ? " (min)" : "");
}

std::string TracePlayer::Tick(double seconds, double base_steps_per_second)
{
    ANET_CHECK_MSG(std::isfinite(seconds) && seconds >= 0 && std::isfinite(base_steps_per_second)
        && base_steps_per_second >= 0, "Invalid trace playback clock. seconds=" << seconds
        << " base_rate=" << base_steps_per_second << " expected=finite nonnegative values.");
    if (!playing_ || !selected_ || rows_.empty()) return {};
    // 端へ到達した瞬間に止め、実行環境のfps変更にも次のtickから追随する。
    progress_ += seconds * base_steps_per_second * GetSpeed();
    while (progress_ >= 1.0) {
        progress_ -= 1.0;
        auto found = std::find(rows_.begin(), rows_.end(), *selected_);
        if (std::next(found) != rows_.end()) selected_ = *std::next(found);
        if (*selected_ == rows_.back()) {
            playing_ = false;
            progress_ = 0;
            return "Trace: end";
        }
    }
    return {};
}

float anet::rl::gui::AppendTracePercentile(std::deque<float>& values, float value, size_t window_size)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(window_size > 0, "Trace percentile window must be positive. actual=" << window_size);
    // 不成立値は窓を進めず、有限値の直近窓へ自分を含めて中央順位を求める。
    if (!std::isfinite(value)) return std::numeric_limits<float>::quiet_NaN();
    values.push_back(value);
    if (values.size() > window_size) values.pop_front();
    size_t less = 0;
    size_t equal = 0;
    for (const float previous : values) {
        if (previous < value) ++less;
        else if (previous == value) ++equal;
    }
    return static_cast<float>(100.0 * (static_cast<double>(less) + 0.5 * equal) / values.size());
}

std::string anet::rl::gui::FormatTraceValue(const StepTraceColumnSpec& column, float value, const ActionSpec& actions)
{
    // 空欄は非有限値だけに使い、大きな整数を有効数字で丸めない。
    if (!std::isfinite(value)) return {};
    if (column.IsDiscreteActionColumn()) {
        ANET_CHECK_MSG(actions.is_discrete && std::trunc(value) == value && value >= 0
            && value < static_cast<float>(actions.value_labels.size()),
            "Trace action is out of range. column=" << column.number << " value=" << value
                << " expected=[0," << actions.value_labels.size() << ").");
        const auto index = static_cast<size_t>(value);
        if (column.display == anet::rl::StepTraceDisplay::NAME) return actions.value_labels[index];
        if (column.display == anet::rl::StepTraceDisplay::VALUE_NAME) return std::to_string(index) + ":" + actions.value_labels[index];
    }
    return std::trunc(value) == value ? std::format("{:.0f}", value) : std::format("{:.4g}", value);
}
