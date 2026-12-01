// DropMergeEnv.cpp
#include "DropMergeEnv.hpp"
#include <cmath>
#include <array>
#include <algorithm>
#include <iostream>
#include "anet/profile.hpp"
#include "anet/log.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/env.hpp"

using namespace anet::rl::env::drop_merge;
namespace LOG = anet::log;


// ======================================================
// 観測とスポーン位置
// ======================================================

constexpr int kBaseScalarObsDim = 4;
constexpr int kNoDropTimeoutScalarObsDim = 5;
constexpr int kPrevActionScalarObsDim = 3;
constexpr float kSpawnOverlapMargin = 0.95f;


// ======================================================
// Constants & UserData definition
// ======================================================

// Box2DのUserDataに格納する情報の定義
enum class BodyType : uintptr_t {
    Ground = 0,
    Fruit = 1,
    Wall = 2
};

struct FruitUserData {
    BodyType type;
    int rank; // 1 to 10
};

// UserDataポインタを管理するための簡易プール等は省略し b2BodyUserData.pointerに直接キャストした値を埋め込む

static uintptr_t EncodeUserData(BodyType type, int rank = 0)
{
    return (static_cast<uintptr_t>(type) << 16) | static_cast<uintptr_t>(rank);
}

static std::pair<BodyType, int> DecodeUserData(uintptr_t val)
{
    BodyType type = static_cast<BodyType>(val >> 16);
    int rank = static_cast<int>(val & 0xFFFF);
    return { type, rank };
}


// ======================================================
// Result Classes
// ======================================================

class DropMergeEnv::Result : virtual public anet::rl::SingleEnvResult {
public:
    Result(const DropMergeEnv& env, float reward, float raw_reward);
    anet::rl::AuxData GetAuxData() const override;
public:
    std::optional<float> GetScalar(const std::string& key) const override;
private:
    torch::TensorOptions float_opt_;
    std::array<float, 5> dropper_{};
    std::vector<float> fruits_;
    torch::Tensor grid_;
    std::array<float, 3> world_info_{};
    std::array<float, 4> rewards_{};
    std::array<float, 2> steps_{};
    float last_step_ = 0.0f;
    float last_term_reason_ = 0.0f;
    float score_ = 0.0f;
    float last_score_ = 0.0f;
    std::array<float, 2> action_mode_info_{};
};

class DropMergeEnv::ResetResult : public anet::rl::SingleResetResult, public DropMergeEnv::Result {
public:
    ResetResult(const DropMergeEnv& env, const anet::rl::SingleState state)
        : SingleResetResult(std::move(state)), Result(env, 0.0f, 0.0f) {}
};

class DropMergeEnv::StepResult : public anet::rl::SingleStepResult, public DropMergeEnv::Result {
public:
    StepResult(const DropMergeEnv& env, float reward, float raw_reward,
        anet::rl::SingleState state)
        : SingleStepResult(reward, std::move(state)), Result(env, reward, raw_reward)
        , action_mode_(env.action_mode_)
        , blocked_candidate_frames_(env.blocked_candidate_frames_)
        , statistics_(env.statistics_)
        , step_count_(env.step_count_)
    {
        // 確定と速報の規則を結果に固定し、元のenvの更新から独立させる。
        episode_ended_ = next_state.done || next_state.truncated;
    }
public:
    std::optional<float> GetScalar(const std::string& key) const override;
private:
    bool episode_ended_;
    ActionMode action_mode_;
    int blocked_candidate_frames_;
    EpisodeStatistics statistics_;
    int step_count_;
};


// ======================================================
// DropMergeEnv Implementation
// ======================================================

DropMergeEnv::DropMergeEnv(
    const DropMergeEnvConfig& config, const torch::Device& device, const std::string& name,
    const std::optional<anet::seed_t> seed, anet::rl::RunMode run_mode)
    : SingleDiscreteEnvBase(name, run_mode, config.GetScopedConfigData())
    , anet::RandomHolder(std::nullopt)
    , config_(config)
{
    // NoLegal 裁定 horizon は OFF 時も完全な設定値として保持し、不正値を構築時に拒否する。
    if (config_.no_legal_min_blocked_frames < 1) {
        ANET_SYSTEM_ERROR(
            "Invalid NoLegal adjudication config. key=" << config_.GetFullKey("no_legal_min_blocked_frames") << " value="
            << config_.no_legal_min_blocked_frames << " expected integer >= 1");
    }
    if (config_.use_no_legal_adjudication
        && config_.use_no_drop_timeout_gameover
        && config_.no_drop_timeout_steps > 0
        && config_.no_legal_min_blocked_frames >= config_.no_drop_timeout_steps) {
        ANET_SYSTEM_ERROR(
            "Invalid NoLegal adjudication config. key=" << config_.GetFullKey("no_legal_min_blocked_frames") << " value="
            << config_.no_legal_min_blocked_frames
            << " expected < " << config_.GetFullKey("no_drop_timeout_steps") << '=' << config_.no_drop_timeout_steps
            << " when " << config_.GetFullKey("use_no_legal_adjudication")
            << "=true and " << config_.GetFullKey("use_no_drop_timeout_gameover") << "=true");
    }

    // --- Seed Mode の解析 ---
    std::string mode_str = anet::ToLower(config_.seed_mode);
    if (mode_str == "fixed") {
        seed_mode_ = SeedMode::Fixed;
    } else if (mode_str == "global_fixed") {
        seed_mode_ = SeedMode::GlobalFixed;
        anet::json seed_info = {
            {"mode", "global_fixed"},
            {"global_seed", config_.global_seed}
		};
        anet::MetricsLogger::Instance()->Log("DropMergeEnv_seed", seed_info);
    } else {
        seed_mode_ = SeedMode::Normal;
    }

    // --- Initial Seed の決定 ---
    if (seed_mode_ == SeedMode::GlobalFixed) {
        // GlobalFixed: 設定ファイルの値を優先。未設定(-1)ならオート生成だが、
        // 「固定」なのでオート生成した値を保存して使い回す。
        if (config_.global_seed >= 0) {
            initial_seed_ = static_cast<anet::seed_t>(config_.global_seed);
        } else {
            initial_seed_ = anet::SeedMaker::MakeAutoSeed();
        }
    } else {
        // Normal / Fixed: Factoryから渡されたSeedを使用 (なければオート)
        initial_seed_ = seed.value_or(anet::SeedMaker::MakeAutoSeed());
    }

    // RNGの初期化 (RandomHolder::rnd_ はコンストラクタで生成済み)
    // RandomHolderのコンストラクタにnulloptを渡したので、ここでSetSeedする
    SetSeed(initial_seed_);

	// TensorOptionsの初期化
    float_opt_ = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    // Obsバッファ初期化
    int grid_size = config_.grid_rows * config_.grid_cols;
    auto grid_opt = torch::TensorOptions().dtype(torch::kInt8).device(device);
    const int base_scalar_obs_dim =
        config_.use_no_drop_timeout_gameover ? kNoDropTimeoutScalarObsDim : kBaseScalarObsDim;
    const int scalar_obs_dim = base_scalar_obs_dim
        + (config_.obs_include_prev_action ? kPrevActionScalarObsDim : 0);
    vec_buffer_ = torch::empty({ scalar_obs_dim }, float_opt_);
    grid_buffer_ = torch::empty({ grid_size }, grid_opt);

    // ActionMode設定を解釈
    std::string am = anet::ToLower(config_.action_mode);
    if (am == "move") action_mode_ = ActionMode::Move;
    else if (am == "direct") action_mode_ = ActionMode::Direct;
    else if (am == "direct_noop") action_mode_ = ActionMode::DirectNoop;
    else action_mode_ = ActionMode::MoveFast;

    const bool is_direct_action_mode =
        action_mode_ == ActionMode::Direct ||
        action_mode_ == ActionMode::DirectNoop;
    if ((config_.obs_include_prev_action ||
         config_.obs_prev_drop_marker) &&
        !is_direct_action_mode) {
        ANET_SYSTEM_ERROR(
            "DropMergeEnv: " << config_.GetFullKey("obs_include_prev_action")
            << " / " << config_.GetFullKey("obs_prev_drop_marker")
            << " require " << config_.GetFullKey("action_mode") << "=direct or direct_noop. actual="
            << config_.action_mode);
    }

    // DROP座標数を設定から生成
    num_drop_actions_ = (config_.drop_divisions > 0) ? config_.drop_divisions : config_.grid_cols;

    // 世界初期構築
    buildWorld();
}

DropMergeEnv::~DropMergeEnv()
{
    destroyWorld();
}

void DropMergeEnv::bell()
{
    ANET_PROFILE_FUNC();
    /// @todo wxBell()はスレッドセーフじゃないのでwxSoundを使うべき
    //wxBell();
}

anet::rl::EnvSpec DropMergeEnv::GetSpec() const
{
    // Dropper Info (Fixed size)
    //    [0]: dropper_x (normalized -1~1)
    //    [1]: current_rank (normalized 0~1)
    //    [2]: next_rank (normalized 0~1)
    //    [3]: is_busy (0 or 1)
    //    [4]: no_drop_timeout_ratio (optional, 0~1)
    // Grid Info (Variable size: rows * cols)
    //    grid cell value (0.0=Empty, 0.1=Rank1 ... 1.0=Rank10)

    anet::rl::StateSpec state_spec;

    // --- Vector Info (Dropper) ---
    const int base_scalar_obs_dim =
        config_.use_no_drop_timeout_gameover ? kNoDropTimeoutScalarObsDim : kBaseScalarObsDim;
    const int scalar_obs_dim = base_scalar_obs_dim
        + (config_.obs_include_prev_action ? kPrevActionScalarObsDim : 0);
    std::vector<std::string> vector_labels = { "dropper_x", "current_rank", "next_rank", "is_busy" };
    std::vector<double> vector_min_values = { -1.0, 0.0, 0.0, 0.0 };
    std::vector<double> vector_max_values = { 1.0, 1.0, 1.0, 1.0 };
    if (config_.use_no_drop_timeout_gameover) {
        vector_labels.push_back("no_drop_timeout_ratio");
        vector_min_values.push_back(0.0);
        vector_max_values.push_back(1.0);
    }
    if (config_.obs_include_prev_action) {
        vector_labels.insert(vector_labels.end(), { "prev_valid", "prev_noop", "prev_drop_x" });
        vector_min_values.insert(vector_min_values.end(), { 0.0, 0.0, -1.0 });
        vector_max_values.insert(vector_max_values.end(), { 1.0, 1.0, 1.0 });
    }
    state_spec.obs_spec[anet::rl::ObsKeys::kVector] = anet::TensorSpec {
        .type = anet::SpaceType::Vector,
        .shape = { scalar_obs_dim },
        .dtype = torch::kFloat32,
        .num_classes = 0,   // 連続値(正確にはrankやbusyは離散値だけど)
        .labels = vector_labels,
        .min_values = vector_min_values,
        .max_values = vector_max_values
    };


    // --- Grid Info (Board) ---
    auto num_classes = kFruitTypeCount + 2; // 空とDropperで2を足す
    state_spec.obs_spec[anet::rl::ObsKeys::kGrid] = anet::TensorSpec {
        .type = anet::SpaceType::Grid,
        .shape = { 1, config_.grid_rows, config_.grid_cols }, // [C, H, W]
        .dtype = torch::kInt8,
        .num_classes = num_classes, // Gridの値は果物のランクもしくはDropperを表す離散値
        .labels = { "grid" },
        .min_values = { 0.0 },
        .max_values = { static_cast<double>(kFruitTypeCount + 1) } // 最大値: スイカ + ドロッパー
    };

    // 離散アクション
    anet::rl::ActionSpec action_spec {
        .is_discrete = true
    };

    // モードに応じたアクションラベルの動的生成
    if (action_mode_ == ActionMode::Move) {
        action_spec.value_labels = { "NOOP", "LEFT", "DROP", "RIGHT" };
    } else if (action_mode_ == ActionMode::MoveFast) {
        action_spec.value_labels = { "NOOP", "LEFT", "DROP", "RIGHT", "F_LEFT", "F_RIGHT" };
    } else if (action_mode_ == ActionMode::Direct) {
        for (int i = 0; i < num_drop_actions_; ++i) {
            action_spec.value_labels.push_back("DROP_" + std::to_string(i));
        }
    } else if (action_mode_ == ActionMode::DirectNoop) {
        action_spec.value_labels.push_back("NOOP");
        for (int i = 0; i < num_drop_actions_; ++i) {
            action_spec.value_labels.push_back("DROP_" + std::to_string(i));
        }
    }

    anet::rl::EnvSpec env_spec {
        .state_spec = state_spec,
        .action_spec = action_spec,
        .reward_range = { 0.0f, 10000.0f } /// @todo スコア青天井
    };

    return env_spec;
}

void DropMergeEnv::destroyWorld()
{
    if (world_) {
        // UserDataのポインタ管理はしていない（EncodeUserData使用）ので単にWorldを破棄すればOK
        contact_listener_.reset();
        world_.reset();
    }
    bodies_to_destroy_.clear();
    merge_requests_.clear();
}

void DropMergeEnv::buildWorld()
{
    destroyWorld();

    b2Vec2 gravity(0.0f, config_.gravity);
    world_ = std::make_unique<b2World>(gravity);
    //world_->SetContinuousPhysics(true); // 連続衝突判定(CCD)
    world_->SetContinuousPhysics(false); // 連続衝突判定(CCD) → すり抜けが発生するのでtrueに
    world_->SetAllowSleeping(true);     // 動かなくなった果物の物理演算をスキップ(デフォルトで有効のはずだが念の為）

    contact_listener_ = std::make_unique<ContactListener>(*this);
    world_->SetContactListener(contact_listener_.get());

    // --- コンテナ（箱）の作成 ---
    {
        float half_w = config_.box_width * 0.5f;
        float h = config_.box_height;
        float wall_thick = 50.0f;   // 壁抜け防止のため、壁を厚くする

		// 地面＆壁のFixture定義
        b2FixtureDef fd;
        fd.density = 0.0f;
        fd.friction = config_.box_friction < 0 ? config_.friction : config_.box_friction;  // 摩擦係数
        fd.restitution = config_.box_restitution < 0 ? config_.restitution : config_.box_restitution; // 反発係数

        // 地面のBody
        b2BodyDef bd;
        bd.type = b2_staticBody;
        bd.position.Set(0.0f, config_.ground_y);
        ground_body_ = world_->CreateBody(&bd);
        ground_body_->GetUserData().pointer = EncodeUserData(BodyType::Ground);

        // 地面のFixture
        b2PolygonShape shape_bottom;
        shape_bottom.SetAsBox(half_w, wall_thick, b2Vec2(0.0f, -wall_thick), 0.0f);
        fd.shape = &shape_bottom;
        ground_body_->CreateFixture(&fd);

        // 左右の壁 (Wall) のBody
        b2BodyDef wall_bd;
        wall_bd.type = b2_staticBody;
        wall_bd.position.Set(0.0f, config_.ground_y);
        b2Body* wall_body = world_->CreateBody(&wall_bd);
        wall_body->GetUserData().pointer = EncodeUserData(BodyType::Wall); // Wallとして登録

        // 左壁
        b2PolygonShape shape_left;
        shape_left.SetAsBox(wall_thick, h, b2Vec2(-half_w - wall_thick, h), 0.0f);
        fd.shape = &shape_left;
        wall_body->CreateFixture(&fd);

        // 右壁
        b2PolygonShape shape_right;
        shape_right.SetAsBox(wall_thick, h, b2Vec2(half_w + wall_thick, h), 0.0f);
        fd.shape = &shape_right;
        wall_body->CreateFixture(&fd);

        // ゲームオーバー判定ラインより少し上(+2.0f)に蓋を設置して
        // 「一瞬跳ねただけ」ならセーフ、「積み上がって詰まった」ならアウトになる余地を作る
        //float ceiling_y = h + 2.0f;
        //b2PolygonShape shape_top;
        //shape_top.SetAsBox(half_w, wall_thick, b2Vec2(0.0f, ceiling_y), 0.0f);
        //fd.shape = &shape_top;
        //ground_body_->CreateFixture(&fd);
    }
}

int DropMergeEnv::determineNextRank()
{
    const auto& probs = config_.drop_probs;
    if (probs.empty()) return 1;

    // 重みの合計を計算
    float total = 0.0f;
    for (float p : probs) total += p;
    if (total <= 0.0001f) return 1; // 安全策

    // 0 ~ total の乱数
    float r = rnd_->Uniform(0.0f, total);

	// 確率分布に基づいてランク決定(ルーレット法)
    float current = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        current += probs[i];
        if (r < current) {
            return (int)(i + 1); // Rankは1始まり
        }
    }

    return (int)probs.size();
}

std::shared_ptr<const anet::rl::SingleResetResult> DropMergeEnv::Reset()
{
    ANET_PROFILE_FUNC();

    // --- Seed Reset Logic ---
    // Normal: 何もしない (継続性維持)
    // Fixed / GlobalFixed: 毎回同じSeedに戻す (完全再現)
    if (seed_mode_ != SeedMode::Normal) {
        SetSeed(initial_seed_);
    }

    buildWorld();

    step_count_ = 0;
    steps_since_last_drop_ = 0;
    blocked_candidate_frames_ = 0;
    last_action_ = -1;
    game_over_ = false;
    game_over_timer_ = 0;
    episode_score_ = 0.0f;
    episode_reward_ = 0.0f;

    // 新しいエピソードの統計を、最初のStepまで持ち越さずResetで初期化する。
    statistics_ = {};

    // Dropper初期化
    dropper_.x = 0.0f;
    dropper_.current_rank = determineNextRank();
    dropper_.next_rank = determineNextRank();
    dropper_.wait_timer = 0;
    dropper_.is_busy = false;

    auto state = makeState();
    state.episode_start = true;

    return std::make_shared<ResetResult>(*this, std::move(state));
}

float DropMergeEnv::GetFruitRadius(int rank) const
{
    return config_.fruit_radii[rank - 1];
}

float DropMergeEnv::GetSpawnHeight() const
{
    return config_.ground_y + config_.box_height;
}

float DropMergeEnv::ComputeDropLimit(float radius) const
{
    return config_.box_width * 0.5f - radius - 0.01f;
}

float DropMergeEnv::ComputeColumnCenter(int column) const
{
    const float left = -config_.box_width * 0.5f;
    const float right = config_.box_width * 0.5f;
    const float width = (right - left) / static_cast<float>(num_drop_actions_);
    return left + (static_cast<float>(column) + 0.5f) * width;
}

template<class Visitor>
bool DropMergeEnv::DoAllDynamicBodiesPass(Visitor&& visit) const
{
    for (b2Body* body = world_->GetBodyList(); body; body = body->GetNext()) {
        if (body->GetType() == b2_dynamicBody && !visit(body)) return false;
    }
    return true;
}

template<class Visitor>
bool DropMergeEnv::DoAllFruitsPass(Visitor&& visit) const
{
    return DoAllDynamicBodiesPass([&](b2Body* body) {
        const auto [type, rank] = DecodeUserData(body->GetUserData().pointer);
        return type != BodyType::Fruit || visit(body, rank);
    });
}

bool DropMergeEnv::isSpawnAreaClear(float x, float y, float r) const
{
    return DoAllFruitsPass([&](b2Body* body, int rank) {
        if (body == dropper_.pending_body) return true;
        const b2Vec2 pos = body->GetPosition();
        const float r_other = GetFruitRadius(rank);
        const float dist_sq = (pos.x - x) * (pos.x - x) + (pos.y - y) * (pos.y - y);
        const float radius_sum = (r + r_other) * kSpawnOverlapMargin;
        return !(dist_sq < radius_sum * radius_sum);
    });
}

bool anet::rl::env::drop_merge::DoBlockedIntervalsCoverRange(
    std::vector<std::pair<float, float>>& blocked_intervals, float x_min, float x_max)
{
    if (blocked_intervals.empty()) {
        return false;
    }

    std::sort(blocked_intervals.begin(), blocked_intervals.end(),
        [](const auto& lhs, const auto& rhs) {
            return lhs.first < rhs.first;
        });

    float covered_until = x_min;
    for (const auto& interval : blocked_intervals) {
        if (interval.first > covered_until) {
            return false;
        }

        covered_until = std::max(covered_until, interval.second);
        if (covered_until >= x_max) {
            return true;
        }
    }

    return false;
}

bool DropMergeEnv::hasClearSpawnXInRange(float x_min, float x_max, float y, float r) const
{
    ANET_PROFILE_FUNC();

    if (x_min > x_max) std::swap(x_min, x_max);

    // noise=0 などで実質1点の場合は既存の単点判定を使う。
    if (std::abs(x_max - x_min) <= 1.0e-6f) {
        return isSpawnAreaClear(x_min, y, r);
    }

    std::vector<std::pair<float, float>> blocked_intervals;

    DoAllFruitsPass([&](b2Body* b, int rank) {
        if (b == dropper_.pending_body) return true;
        const b2Vec2 pos = b->GetPosition();
        const float r_other = GetFruitRadius(rank);
        const float radius_sum = (r + r_other) * kSpawnOverlapMargin;
        const float dy = pos.y - y;
        const float rem = radius_sum * radius_sum - dy * dy;
        if (rem <= 0.0f) return true;

        const float dx = std::sqrt(rem);
        const float left = std::max(x_min, pos.x - dx);
        const float right = std::min(x_max, pos.x + dx);
        if (left <= right) {
            blocked_intervals.emplace_back(left, right);
        }
        return true;
    });

    // blocked interval の union に gap があれば、配置可能な x が存在する。
    return !DoBlockedIntervalsCoverRange(blocked_intervals, x_min, x_max);
}

bool DropMergeEnv::hasAnyLegalDropForCurrentFruit() const
{
    ANET_PROFILE_FUNC();

    if (dropper_.current_rank < 1 || dropper_.current_rank > kFruitTypeCount) {
        return false;
    }

    const float spawn_y = GetSpawnHeight();
    const float r_drop = GetFruitRadius(dropper_.current_rank);

    const float limit = ComputeDropLimit(r_drop);
    if (limit <= 0.0f) return false; // 果物が箱幅より大きく、配置可能な x が存在しない。
    const float noise = std::max(0.0f, config_.drop_noise);

    for (int col = 0; col < num_drop_actions_; ++col) {
        const float base_x = ComputeColumnCenter(col);

        float x_min = std::clamp(base_x - noise, -limit, limit);
        float x_max = std::clamp(base_x + noise, -limit, limit);
        if (x_min > x_max) std::swap(x_min, x_max);

        if (hasClearSpawnXInRange(x_min, x_max, spawn_y, r_drop)) {
            return true;
        }
    }

    return false;
}

b2Body* DropMergeEnv::spawnFruit(float x, float y, int rank)
{
    if (rank < 1 || rank > kFruitTypeCount) return nullptr;

    b2BodyDef bd;
    bd.type = b2_dynamicBody;
    bd.position.Set(x, y);
    bd.linearDamping = config_.damping;
    bd.angularDamping = config_.damping;
    bd.bullet = true;   // 高速移動によるすり抜け防止
    b2Body* body = world_->CreateBody(&bd);

    // UserData設定
    body->GetUserData().pointer = EncodeUserData(BodyType::Fruit, rank);

    b2CircleShape shape;
    shape.m_radius = GetFruitRadius(rank);

    b2FixtureDef fd;
    fd.shape = &shape;
    fd.density = config_.fruit_densities[rank - 1];
    fd.restitution = config_.restitution;
    fd.friction = config_.friction;

    body->CreateFixture(&fd);

    if (config_.spin_noise > 0.0f) {
        float spin = rnd_->Uniform(-config_.spin_noise, config_.spin_noise);
        body->SetAngularVelocity(spin);
    }
    return body;
}

void DropMergeEnv::processAction(int64_t action, int drop_col)
{
    bool execute_drop = false;

    if (action_mode_ == ActionMode::Direct || action_mode_ == ActionMode::DirectNoop) {
        // --- 座標直接指定モード ---

        if (drop_col >= 0 && drop_col < num_drop_actions_) {
            if (dropper_.is_busy) return; // 落下中なら無視

            // 箱の有効幅の中央へ座標をマッピング
            dropper_.x = ComputeColumnCenter(drop_col);

            execute_drop = true;
        }
    } else {
        // --- 移動モード ---

        if (config_.noop_override && action == kActionNoop) {
            if (dropper_.x > 0.0f) action = kActionLeft;
            else action = kActionRight;
        }

        // 移動範囲の計算準備
        float half_w = config_.box_width * 0.5f;
        int check_rank = (dropper_.current_rank > 0) ? dropper_.current_rank : dropper_.next_rank;
        if (check_rank < 1) check_rank = 1;
        float r = GetFruitRadius(check_rank);
        float margin = 0.05f;
        float base_limit = half_w - r - margin; // 壁にめり込まない範囲

        // 左の方が移動範囲が少し広い
        float r_cherry = GetFruitRadius(1); // Rank 1 radius
        float asymmetry_offset = r_cherry / 3.0f;
        float limit_left = base_limit + asymmetry_offset;
        float limit_right = base_limit;

        // 移動処理
        if (action == kActionLeft) dropper_.x -= config_.dropper_speed;
        else if (action == kActionRight) dropper_.x += config_.dropper_speed;
        else if (action == kActionFastLeft) dropper_.x -= config_.dropper_speed2;
        else if (action == kActionFastRight) dropper_.x += config_.dropper_speed2;
        else if (action == kActionDrop) execute_drop = true;

        // 端ワープ (移動モードのみ)
        float total_width = limit_right - (-limit_left);
        if (dropper_.x > limit_right) {// 右にはみ出した場合
            while (dropper_.x > limit_right) dropper_.x -= total_width; // 超えた分だけ、左端(-limit_left)から右に進める
        } else if (dropper_.x < -limit_left) {  // 左にはみ出した場合
            while (dropper_.x < -limit_left) dropper_.x += total_width; // 超えた分だけ、右端(limit_left)から左に進める
        }
    }

    // --- 共通のDROP処理 ---
    if (execute_drop) {
        if (dropper_.is_busy) return;

        float spawn_y = GetSpawnHeight();
        float r_drop = GetFruitRadius(dropper_.current_rank);

        // ノイズ計算
        float noise = (config_.drop_noise > 0.0f) ? rnd_->Uniform(-config_.drop_noise, config_.drop_noise) : 0.0f;
        float actual_x = dropper_.x + noise;

        // 壁めり込み防止クランプ
        float limit = ComputeDropLimit(r_drop);
        actual_x = std::clamp(actual_x, -limit, limit);

        // 置けない状態でDROPしたらGameOver
        if (!isSpawnAreaClear(actual_x, spawn_y, r_drop)) {
            game_over_ = true;
            statistics_.term_reason_ = TerminationReason::SpawnBlocked;
            return;
        }

        // 落とした果物で最大ランクを更新
        statistics_.ep_max_rank_ = std::max(statistics_.ep_max_rank_, dropper_.current_rank);

        // 新しい果物つくる
        dropper_.pending_body = spawnFruit(actual_x, spawn_y, dropper_.current_rank);

        // リロード待ちに入る（タイマーセット）
        dropper_.wait_timer = config_.reload_max_steps;
        dropper_.min_wait_timer = config_.reload_min_steps;
        dropper_.is_busy = true;
        dropper_.current_rank = 0;  // 手持ちを空に（表示用）
    }
}

/// 衝突通知
void DropMergeEnv::notifyContact(b2Body* body)
{
    // 今待っている果物が何かにぶつかったらDrop待ち状態を解除
    if (dropper_.pending_body == body) {
        dropper_.pending_body = nullptr;
    }
}

void DropMergeEnv::processMerges()
{
    current_step_merge_score_ = 0.0f;

    // マージリクエスト処理
    // 複数のペアが登録されているが、すでに削除済み（bodies_to_destroy_入り）のものはスキップ
    for (const auto& req : merge_requests_) {
        bool a_removed = (bodies_to_destroy_.count(req.bodyA) > 0);
        bool b_removed = (bodies_to_destroy_.count(req.bodyB) > 0);

        if (a_removed || b_removed) {
            continue; // すでにどちらかがマージ処理された
        }

        if (req.next_rank <= kFruitTypeCount) {
            // 壁抜け防止のためのスポーン座標クランプ
            float new_radius = GetFruitRadius(req.next_rank); // 新しい果物の半径
            float half_w = config_.box_width * 0.5f;
            float limit_x = half_w - new_radius - 0.001f;              // 壁にめり込まない限界X座標

            // X座標を安全な範囲に強制クランプ
            float safe_x = std::clamp(req.center.x, -limit_x, limit_x);

            // 新しい果物を生成
            spawnFruit(safe_x, req.center.y, req.next_rank);

            // 合体後のランクで最大ランクを更新
            statistics_.ep_max_rank_ = std::max(statistics_.ep_max_rank_, req.next_rank);
            if (req.next_rank == kFruitTypeCount) {
                statistics_.ep_suika_created_++; // スイカ作成数をカウント
            }

			// スコア加算
            float s = config_.fruit_scores[req.next_rank - 1];
            current_step_merge_score_ += s;
            episode_score_ += s;


            // ログ
            if (req.next_rank >= kFruitTypeCount) { // スイカが出来たらログ＆音
                log.verbose() << "Merged fruits into Rank " << req.next_rank << " episode_score_=" << episode_score_ << " current_step_merge_score_=" << current_step_merge_score_;
                bell();
            }

            // 小爆発
            applyExplosion(req.center, config_.pop_force);
        } else {
            // 最大ランクを更新
            statistics_.ep_max_rank_ = std::max(statistics_.ep_max_rank_, req.next_rank);
            statistics_.ep_double_suika_created_++; // ダブルスイカ作成数をカウント

            // スイカ同士が消えた場合はSpawnしない（Rank 12相当、ダブルスイカ）
            log.info() << "Merged fruits into Rank " << req.next_rank << " episode_score_=" << episode_score_
                //<< " current_step_merge_score_=" << current_step_merge_score_
                << " ep_double_suika_created=" << statistics_.ep_double_suika_created_;
            bell();       /// @todo wxBell()はスレッドセーフじゃないのでwxSoundを使うべき

            // スコア加算
            float s = config_.fruit_scores[kFruitTypeCount];
            current_step_merge_score_ += s;
            episode_score_ += s;

            // スイカ消滅時の爆発…しない？
            //applyExplosion(req.center, config_.pop_force * 2.0f);
        }

        // 古い果物を削除予約
        bodies_to_destroy_.insert(req.bodyA);
        bodies_to_destroy_.insert(req.bodyB);
    }

	// マージ処理終わったのでクリア
    merge_requests_.clear();

    // 予約されていた古い果物削除を実行
    for (b2Body* b : bodies_to_destroy_) {
        world_->DestroyBody(b);
    }
    bodies_to_destroy_.clear();
}

void DropMergeEnv::applyExplosion(const b2Vec2& center, float force)
{
    // 周囲のBodyにインパルスを与える
    float blast_radius = 2.0f;

    // QueryAABB で効率化できるが、ここでは全Body走査で実装
    DoAllDynamicBodiesPass([&](b2Body* b) {
        b2Vec2 body_pos = b->GetWorldCenter();
        b2Vec2 diff = body_pos - center;
        float dist_sq = diff.LengthSquared();

        if (dist_sq < blast_radius * blast_radius && dist_sq > 0.0001f) {
            float dist = std::sqrt(dist_sq);
            b2Vec2 dir = diff;
            dir.Normalize();

            // 距離が近いほど強く
            float strength = force * (1.0f - dist / blast_radius);
            if (strength > 0.0f) {
                b->ApplyLinearImpulseToCenter(strength * dir, true);
            }
        }
        return true;
    });
}

bool DropMergeEnv::checkGameOver()
{
    // 箱の上端判定
    float dead_line_y = GetSpawnHeight();

	// overferlow中判定
    bool is_overflowing = false;

    const bool reached_end = DoAllDynamicBodiesPass([&](b2Body* body) {
        if (body == dropper_.pending_body) return true;
        const b2Vec2 pos = body->GetWorldCenter();
        if (std::abs(pos.x) > config_.box_width * 1.0f) {
            const auto data = DecodeUserData(body->GetUserData().pointer);
            log.error() << "Fruit out of bounds. x=" << pos.x << " rank=" << data.second;
            return false;
        }
        is_overflowing = pos.y > dead_line_y;
        return !is_overflowing;
    });
    if (!reached_end && !is_overflowing) return true;

    // オーバーフロー処理
    if (is_overflowing) {
		game_over_timer_++;   // 超えていたらタイマー加算
    } else {
        game_over_timer_ = 0; // 超えてなければリセット（回復）
    }

    // 60step以上オーバーフローが続いたらゲームオーバー
    if (game_over_timer_ > config_.game_over_grace_step) {
        statistics_.term_reason_ = TerminationReason::Overflow;
        return true;
    }

    return false;
}

void DropMergeEnv::updateDropperStatus()
{
    if (dropper_.is_busy) {
        // タイマー減算
        if (dropper_.wait_timer > 0) dropper_.wait_timer--;
        if (dropper_.min_wait_timer > 0) dropper_.min_wait_timer--;

        // 解除条件A: 物理的に着地した OR タイムアウト
        bool physics_ready = (dropper_.pending_body == nullptr || dropper_.wait_timer <= 0);

        // 解除条件B: アニメーション最小時間を経過した
        // InstantDrop時は、物理判定さえ終わればアニメーション時間は無視する(待たない)
        bool anim_ready = (config_.use_instant_drop) ? true : (dropper_.min_wait_timer <= 0);

        // A&Bならリロード完了
        if (physics_ready && anim_ready) {
            dropper_.current_rank = dropper_.next_rank;
            dropper_.next_rank = determineNextRank();
            dropper_.is_busy = false;
            dropper_.pending_body = nullptr;
        }
    }
}

bool DropMergeEnv::isWorldSettled() const
{
    // 落下中であれば無条件で安定していないとみなす
    if (dropper_.is_busy) return false;
    if (dropper_.pending_body != nullptr) return false;

    // マージ予約や削除予定のBodyが残っていればまだ安定していない
    if (!merge_requests_.empty()) return false;
    if (!bodies_to_destroy_.empty()) return false;

    float v_sq_thresh = config_.settle_velocity_threshold * config_.settle_velocity_threshold;
    float a_thresh = config_.settle_angular_threshold;

    return DoAllDynamicBodiesPass([&](b2Body* body) {
        return !(body->GetLinearVelocity().LengthSquared() > v_sq_thresh)
            && !(std::abs(body->GetAngularVelocity()) > a_thresh);
    });
}

bool DropMergeEnv::isNoLegalDropState() const
{
    ANET_PROFILE_FUNC();

    if (!isNoLegalCandidateState()) return false;
    return isWorldSettled();
}

bool DropMergeEnv::isNoLegalCandidateState() const
{
    ANET_PROFILE_FUNC();

    if (action_mode_ != ActionMode::DirectNoop) return false;
    if (game_over_) return false;
    if (dropper_.is_busy) return false;
    if (dropper_.pending_body != nullptr) return false;
    if (dropper_.current_rank < 1 || dropper_.current_rank > kFruitTypeCount) return false;
    if (!merge_requests_.empty()) return false;
    if (!bodies_to_destroy_.empty()) return false;

    return !hasAnyLegalDropForCurrentFruit();
}

DropMergeEnv::ActionCommand DropMergeEnv::decodeAction(int64_t action) const
{
    if (action_mode_ == ActionMode::Direct || action_mode_ == ActionMode::DirectNoop) {
        const bool direct = action_mode_ == ActionMode::Direct;
        const bool drop = direct || action > 0;
        const auto raw_column = static_cast<uint64_t>(action) - (direct ? 0u : 1u);
        const auto column = drop && raw_column < static_cast<uint64_t>(num_drop_actions_)
            ? static_cast<int>(raw_column) : -1;
        // 執行側が従来 int に変換してから範囲を調べた点も、非常に大きな action で保持する。
        return {.drop = drop, .noop = !direct && action == 0,
            .column = column, .execution_column = static_cast<int>(raw_column)};
    }
    return {.drop = action == kActionDrop, .noop = action == kActionNoop};
}

void DropMergeEnv::applyAction(int64_t action, const ActionCommand& command)
{
    ANET_PROFILE_FUNC();
    // direct 系で選択された DROP 命令列を、執行成否に関係なく連続比較する。
    const int drop_col = command.column;
    if (drop_col >= 0) {
        if (statistics_.ep_previous_drop_col_ >= 0 &&
            drop_col == statistics_.ep_previous_drop_col_) {
            statistics_.ep_same_drop_col_count_++;
        }
        statistics_.ep_drop_command_count_++;
        statistics_.ep_previous_drop_col_ = drop_col;
    }

    // DROP無しカウント更新
    if (command.drop) {
        steps_since_last_drop_ = 0; // DROPしたらリセット
    } else {
        steps_since_last_drop_++;   // それ以外ならカウント
    }

    // action 適用前に、現在の fruit を置ける DROP がない状態かを記録する。
    const bool pre_action_candidate = isNoLegalCandidateState();

    // アクション処理
    processAction(action, command.execution_column);

    // 確実に置けない状態で DROP を選び、実際に SpawnBlocked になったことを記録する。
    if (pre_action_candidate && command.drop && statistics_.term_reason_ == TerminationReason::SpawnBlocked) {
        statistics_.ep_blocked_drop_on_candidate_ = true;
    }
}

DropMergeEnv::PhysicsAdvance DropMergeEnv::advancePhysics(bool drop)
{
    ANET_PROFILE_FUNC();
    float merge_reward = 0.0f;
    if (game_over_) {
        // スポーン時に終了したときは Box2D を進めず、合体報酬だけを返す。
        if (current_step_merge_score_ > 0.0f) merge_reward += current_step_merge_score_;
        return {.sim_steps = 0, .merge_reward = merge_reward};
    }

    // 生存している場合、物理演算ループを回す
    int sim_steps = 0;

    // 無限ループ防止用の最大ステップ数
    int max_sim_steps = config_.reload_max_steps + 10;
    if (config_.use_settle_after_drop) {
        max_sim_steps = config_.settle_max_steps;
    }

    // 連続静止フレームのカウンター
    int settled_frames = 0;

    // このステップ中に一度でも不安定になったか
    bool was_unsettled_this_step = drop;

    // 最低1回は回す
    do {
        // Box2D Step
        float time_step = 1.0f / 60.0f;
        int32 velocity_iterations = 3;  // 6 3
        int32 position_iterations = 1;  // 2 1
        world_->Step(time_step, velocity_iterations, position_iterations);
        sim_steps++;

        // マージ処理 (スコア加算はこの中で current_step_merge_score_ に入る)
        processMerges();

        // ゲームオーバー判定
        if (!game_over_) {
            game_over_ = checkGameOver();
        }

        // 報酬計算 (1ステップ分)
        if (current_step_merge_score_ > 0.0f) merge_reward += current_step_merge_score_;

        // リロード判定ロジック
        updateDropperStatus();

        // ゲームオーバーになったら即抜ける
        if (game_over_) break;

        // NoLegal candidate の継続物理 frame 数を更新する。
        // candidate が途切れた run だけを記録し、継続中の打ち切り run は集計しない。
        if (isNoLegalCandidateState()) {
            blocked_candidate_frames_++;
        } else {
            if (blocked_candidate_frames_ > 0) {
                statistics_.ep_blocked_run_sum_ += blocked_candidate_frames_;
                statistics_.ep_blocked_run_count_++;
                statistics_.ep_blocked_run_max_ = std::max(statistics_.ep_blocked_run_max_, blocked_candidate_frames_);
            }
            blocked_candidate_frames_ = 0;
        }

        // 静止状態ならカウンターを増やし、動いていたらリセットする
        bool currently_settled = isWorldSettled();
        if (currently_settled) {
            settled_frames++;
        } else {
            settled_frames = 0;
            was_unsettled_this_step = true; // 一度でも不安定になったらフラグを立てる
        }

        bool keep_simulating = false;

        if (config_.use_settle_after_drop) {
            // 安定待ちモード
            if (was_unsettled_this_step || dropper_.is_busy) {
                // 不安定な状態を経験した、またはDROP中なら厳密に10フレーム待つ
                keep_simulating = dropper_.is_busy || (settled_frames < 10);
            } else {
                // ずっと安定したまま（ただの移動やNOOP）なら、無駄に回さず1ステップで抜ける
                keep_simulating = false;
            }
        } else if (config_.use_instant_drop) {
            // 即時落下モード
            keep_simulating = dropper_.is_busy;
        }

        // 継続条件を満たさなければ抜ける（通常の1ステップ動作含む）
        if (!keep_simulating) break;

        // 無限ループ防止のため強制脱出
        if (sim_steps >= max_sim_steps) {
            if (config_.use_settle_after_drop) {
                log.verbose() << "World did not settle within " << max_sim_steps << " steps. Forcing exit.";
            }
            break;
        }
    } while (true);

    // エピーソード統計用データを更新
    if (drop) {
        statistics_.ep_settle_steps_sum_ += sim_steps;
        statistics_.ep_settle_count_++;
        statistics_.ep_settle_steps_max_ = std::max(statistics_.ep_settle_steps_max_, sim_steps);
    }
    return {.sim_steps = sim_steps, .merge_reward = merge_reward};
}

DropMergeEnv::EpisodeEnd DropMergeEnv::checkEpisodeEnd(bool noop, float& reward)
{
    ANET_PROFILE_FUNC();
    auto reason = statistics_.term_reason_;
    // 盤面いっぱいでの NOOP を、既存 settled fast-path または blocked persistence で受理する。
    const bool settled_no_legal_drop = !game_over_ && noop && isNoLegalDropState();
    const bool persistent_no_legal_drop = !game_over_
        && noop
        && config_.use_no_legal_adjudication
        && blocked_candidate_frames_ >= config_.no_legal_min_blocked_frames;
    const bool no_legal_drop_terminal = settled_no_legal_drop || persistent_no_legal_drop;
    if (no_legal_drop_terminal) {
        reason = TerminationReason::NoLegalDrop;
    }

    // エピソード完了判定
    bool done = game_over_ || no_legal_drop_terminal;
    bool truncated = (!done && step_count_ >= config_.max_step);

    // 最大ステップ数到達による打ち切りを終了理由としてセット
    if (!done && truncated) {
        reason = TerminationReason::MaxStep;
    }

    // ショットクロック判定
    if (!done && !truncated && config_.no_drop_timeout_steps > 0 && steps_since_last_drop_ >= config_.no_drop_timeout_steps) {
        reason = TerminationReason::NoDropTimeout;
        statistics_.ep_no_drop_timeout_on_candidate_ = isNoLegalCandidateState();
        if (config_.use_no_drop_timeout_gameover) {
            done = true;
            reward += config_.no_drop_timeout_gameover_penalty;
        } else {
            truncated = true;
        }
    }
    return {.done = done, .truncated = truncated, .settled_no_legal_drop = settled_no_legal_drop, .reason = reason};
}

void DropMergeEnv::recordEpisodeEnd(const EpisodeEnd& end)
{
    // 判定がすべて確定してから、Step が返す終了ごとに1行だけ記録する。
    ++episode_count_;
    std::string reason;
    switch (end.reason) {
    case TerminationReason::SpawnBlocked: reason = "Game Over: Spawn area blocked."; break;
    case TerminationReason::Overflow: reason = "Game Over: overflow timeout."; break;
    case TerminationReason::MaxStep: reason = "Episode truncated. Maximum step count exceeded."; break;
    case TerminationReason::NoDropTimeout:
        reason = end.done ? "Episode done due to inactivity (No DROP)." : "Episode truncated due to inactivity (No DROP).";
        break;
    case TerminationReason::NoLegalDrop:
        reason = end.settled_no_legal_drop ? "Episode done: no legal drop remains."
            : "Episode done: no legal drop persisted for " + std::to_string(config_.no_legal_min_blocked_frames) + " frames.";
        break;
    // 横方向の壁抜けは checkGameOver が座標とrankを別に記録する。
    case TerminationReason::None: reason = "Game Over: fruit out of bounds."; break;
    }
    log.verbose() << reason << " episode_score=" << episode_score_ << " step_count=" << step_count_
        << " x=" << dropper_.x << " episode_count=" << episode_count_;

    // 果物の数を記録
    statistics_.ep_end_fruit_count_ = 0;
    DoAllFruitsPass([&](b2Body*, int) {
        ++statistics_.ep_end_fruit_count_;
        return true;
    });

    // View用の履歴だけを保持し、GetScalarの完了値には使わない。
    last_episode_score_ = episode_score_;
    last_episode_step_ = step_count_;
    last_episode_term_reason_ = end.reason;
    last_episode_reward_ = episode_reward_;
}

std::shared_ptr<const anet::rl::SingleStepResult> DropMergeEnv::Step(int64_t action)
{
    ANET_PROFILE_FUNC();
    last_action_ = action;
    ++step_count_;
    const auto command = decodeAction(action);
    applyAction(action, command);
    const auto [sim_steps, merge_reward] = advancePhysics(command.drop);
    last_step_sim_steps_ = sim_steps;
    float accumulated_reward = merge_reward;

    // --- ペナルティの計算（RL 1ステップにつき1回だけ） ---

    // DROP以外なら時間罰を与える
    if (!command.drop) {
        accumulated_reward += config_.time_penalty;
    }

    //  ゲームオーバー罰
    if (game_over_) {
        accumulated_reward += config_.game_over_penalty;
    }

    const auto end = checkEpisodeEnd(command.noop, accumulated_reward);
    statistics_.term_reason_ = end.reason;
    if (end.done || end.truncated) recordEpisodeEnd(end);

    // State生成
    auto state = makeState(command.column);
    state.done = end.done;
    state.truncated = end.truncated;

    // NOOPペナルティ
    if (command.noop) {
        accumulated_reward += config_.noop_penalty;
    }

    // 累積報酬更新
    episode_reward_ += accumulated_reward;

    return std::make_shared<StepResult>(
        *this, accumulated_reward, merge_reward, std::move(state));
}


// ======================================================
// Contact Listener
// ======================================================

void DropMergeEnv::ContactListener::BeginContact(b2Contact* contact)
{
    b2Fixture* fa = contact->GetFixtureA();
    b2Fixture* fb = contact->GetFixtureB();

    auto dataA = DecodeUserData(fa->GetBody()->GetUserData().pointer);
    auto dataB = DecodeUserData(fb->GetBody()->GetUserData().pointer);

    // 両方とも果物の場合
    if (dataA.first == BodyType::Fruit && dataB.first == BodyType::Fruit) {
        // 同じランクなら合体
        if (dataA.second == dataB.second) {
            // 重複登録防止は processMerges で行うが、ここでも簡易チェック可
            // 中点を計算
            b2Vec2 posA = fa->GetBody()->GetWorldCenter();
            b2Vec2 posB = fb->GetBody()->GetWorldCenter();
            b2Vec2 center = 0.5f * (posA + posB);

            env_.merge_requests_.push_back({
                fa->GetBody(),
                fb->GetBody(),
                center,
                dataA.second + 1 // Next Rank
                });
        }
    }

    // 着地判定（壁との接触は無視する）
    b2Body* pending = env_.dropper_.pending_body;
    if (pending != nullptr) {
        if (fa->GetBody() == pending && dataB.first != BodyType::Wall) {
            env_.notifyContact(pending);
        } else if (fb->GetBody() == pending && dataA.first != BodyType::Wall) {
            env_.notifyContact(pending);
        }
    }
}


// ======================================================
// Observation & Reward
// ======================================================

anet::rl::SingleState DropMergeEnv::makeState(int drop_col) const
{
    ANET_PROFILE_FUNC();

    // --- 定数・範囲の定義 ---
    const float min_x = -config_.box_width * 0.5f;
    const float max_x = config_.box_width * 0.5f;
    const float min_y = config_.ground_y;
    const float max_y = GetSpawnHeight();
    const float cell_w = (max_x - min_x) / config_.grid_cols;
    const float cell_h = (max_y - min_y) / config_.grid_rows;

    /// @todo CUDA bufferをhostから書かない観測構築へ分離する。現行CPU経路と別の既存不具合。
    float* vec_ptr = vec_buffer_.data_ptr<float>();
    int8_t* grid_ptr = grid_buffer_.data_ptr<int8_t>();

    // --- スカラー部を充填 ---

    // Dropper X 正規化
    if (action_mode_ == ActionMode::Direct || action_mode_ == ActionMode::DirectNoop) {
        vec_ptr[0] = 0.0f; // 座標指定モードの時は完全無効化（DropperX座標を使わないので）
    } else {
        vec_ptr[0] = std::clamp(dropper_.x / (config_.box_width * 0.5f), -1.0f, 1.0f);
    }

    // Rank 正規化
    const float norm_scale = 1.0f / (float)kFruitTypeCount;
    vec_ptr[1] = dropper_.current_rank * norm_scale;
    vec_ptr[2] = dropper_.next_rank * norm_scale;

    // Busy フラグ (instant_dropモード時は常に0)
    const bool is_busy = (config_.use_instant_drop) ? false : dropper_.is_busy;
    vec_ptr[3] = is_busy ? 1.0f : 0.0f;

    if (config_.use_no_drop_timeout_gameover) {
        float no_drop_timeout_ratio = 0.0f;
        if (config_.no_drop_timeout_steps > 0) {
            no_drop_timeout_ratio = static_cast<float>(steps_since_last_drop_) / static_cast<float>(config_.no_drop_timeout_steps);
        }
        vec_ptr[4] = std::clamp(no_drop_timeout_ratio, 0.0f, 1.0f);
    }
    if (config_.obs_include_prev_action) {
        const int prev_action_offset =
            config_.use_no_drop_timeout_gameover ? kNoDropTimeoutScalarObsDim : kBaseScalarObsDim;
        vec_ptr[prev_action_offset] = last_action_ >= 0 ? 1.0f : 0.0f;
        vec_ptr[prev_action_offset + 1] =
            action_mode_ == ActionMode::DirectNoop && last_action_ == 0 ? 1.0f : 0.0f;

        // direct 系 action を DROP 命令列へ復号し、命令列中心を [-1, 1] へ正規化する。
        vec_ptr[prev_action_offset + 2] =
            drop_col >= 0
            ? (2.0f * static_cast<float>(drop_col) + 1.0f - static_cast<float>(num_drop_actions_))
                / static_cast<float>(num_drop_actions_)
            : 0.0f;
    }

    // --- グリッド情報のクリア ---
    const int grid_size = config_.grid_rows * config_.grid_cols;
    std::fill(grid_ptr, grid_ptr + grid_size, 0);

    // --- グリッド充填 ---
    DoAllFruitsPass([&](b2Body* b, int rank) {
        const b2Vec2 pos = b->GetPosition();
        const float r_fruit = GetFruitRadius(rank);
        const int8_t val = static_cast<int8_t>(rank);

        // バウンディングボックスからインデックス範囲を算出
        int c_min = static_cast<int>((pos.x - r_fruit - min_x) / cell_w);
        int c_max = static_cast<int>((pos.x + r_fruit - min_x) / cell_w);
        int r_min = static_cast<int>((pos.y - r_fruit - min_y) / cell_h);
        int r_max = static_cast<int>((pos.y + r_fruit - min_y) / cell_h);

        c_min = std::max(0, c_min);
        c_max = std::min(config_.grid_cols - 1, c_max);
        r_min = std::max(0, r_min);
        r_max = std::min(config_.grid_rows - 1, r_max);

        const float r_sq = r_fruit * r_fruit;

        for (int iy = r_min; iy <= r_max; ++iy) {
            const float cell_y1 = min_y + iy * cell_h;
            const float cell_y2 = cell_y1 + cell_h;
            const float closest_y = std::clamp(pos.y, cell_y1, cell_y2);
            const float dy_sq = (pos.y - closest_y) * (pos.y - closest_y);
            const int row_offset = iy * config_.grid_cols;

            for (int ix = c_min; ix <= c_max; ++ix) {
                const float cell_x1 = min_x + ix * cell_w;
                const float cell_x2 = cell_x1 + cell_w;
                const float closest_x = std::clamp(pos.x, cell_x1, cell_x2);
                const float dx = pos.x - closest_x;

                if (dx * dx + dy_sq <= r_sq) {
                    const int idx = row_offset + ix;
                    // 重なっている場合はランクが低い（小さい）方を優先
                    if (grid_ptr[idx] == 0 || val < grid_ptr[idx]) {
                        grid_ptr[idx] = val;
                    }
                }
            }
        }
        return true;
    });

    // --- 直前 DROP 命令列マーカーの描画 ---
    if (config_.obs_prev_drop_marker) {
        if (drop_col >= 0) {
            const float command_x = ComputeColumnCenter(drop_col);
            int target_c = static_cast<int>((command_x - min_x) / cell_w);
            target_c = std::clamp(target_c, 0, config_.grid_cols - 1);
            const int target_idx =
                ((config_.grid_rows - 1) * config_.grid_cols) + target_c;
            grid_ptr[target_idx] = static_cast<int8_t>(kFruitTypeCount + 1);
        }
    }

    // --- Dropper X グリッドの描画---
    bool draw_dropper = config_.use_dropper_x_grid && (action_mode_ != ActionMode::Direct) && (action_mode_ != ActionMode::DirectNoop);
    if (draw_dropper) {
        int target_c = static_cast<int>((dropper_.x - min_x) / cell_w);
        target_c = std::clamp(target_c, 0, config_.grid_cols - 1);
        const int target_idx = ((config_.grid_rows - 1) * config_.grid_cols) + target_c;
        grid_ptr[target_idx] = static_cast<int8_t>(kFruitTypeCount + 1);
    }

    // それぞれのバッファからクローンを作成
    auto vec_tensor = vec_buffer_.clone();
    auto grid_tensor = grid_buffer_.view({ 1, config_.grid_rows, config_.grid_cols }).clone();

    // 返却
    return anet::rl::SingleState {
        .obs = {
            { anet::rl::ObsKeys::kVector, vec_tensor },
            { anet::rl::ObsKeys::kGrid, grid_tensor }
        },
        .done = false,            // Step/Reset側で後ほど上書きされる
        .truncated = false,
        .episode_start = false
    };
}

DropMergeEnv::Result::Result(const DropMergeEnv& env, float reward, float raw_reward)
{
    // 遷移時点の値を所有し、後の Step・Reset と Env の寿命から切り離す。
    ANET_PROFILE_SCOPE(capture_aux);
    float_opt_ = env.float_opt_;
    const float r_curr = env.dropper_.current_rank > 0
        ? env.GetFruitRadius(env.dropper_.current_rank) : 0.0f;
    const float r_next = env.dropper_.next_rank > 0
        ? env.GetFruitRadius(env.dropper_.next_rank) : 0.0f;
    dropper_ = {env.dropper_.x, static_cast<float>(env.dropper_.current_rank),
        static_cast<float>(env.dropper_.next_rank), r_curr, r_next};

    // Bodyの走査順と各果物の5要素をそのまま固定し、body/configの参照を持ち越さない。
    env.DoAllFruitsPass([&](b2Body* body, int rank) {
        const b2Vec2 position = body->GetPosition();
        const float radius = env.GetFruitRadius(rank);
        const float angle = body->GetAngle();
        fruits_.insert(fruits_.end(), {position.x, position.y, radius,
            static_cast<float>(rank), angle});
        return true;
    });
    // 観測の受け手が盤面を書き換えても、結果は生成時の値を返す。
    grid_ = env.grid_buffer_.view({env.config_.grid_rows, env.config_.grid_cols}).clone();
    world_info_ = {env.config_.box_width, env.config_.box_height, env.config_.ground_y};
    rewards_ = {reward, raw_reward, env.episode_reward_, env.last_episode_reward_};
    steps_ = {static_cast<float>(env.step_count_), static_cast<float>(env.last_step_sim_steps_)};
    last_step_ = static_cast<float>(env.last_episode_step_);
    last_term_reason_ = static_cast<float>(env.last_episode_term_reason_);
    score_ = env.episode_score_;
    last_score_ = env.last_episode_score_;
    action_mode_info_ = {static_cast<float>(env.action_mode_), static_cast<float>(env.num_drop_actions_)};
}

anet::rl::AuxData DropMergeEnv::Result::GetAuxData() const
{
    ANET_PROFILE_FUNC();
    anet::rl::AuxData aux;

    // 表示要求時だけ、所有する値を従来のキー・shape・deviceへ変換する。
    aux.emplace("dropper", torch::tensor({dropper_[0], dropper_[1], dropper_[2], dropper_[3], dropper_[4]}, float_opt_));
    if (!fruits_.empty()) {
        aux.emplace("fruits", torch::tensor(fruits_, torch::kFloat32).reshape(
            {static_cast<int64_t>(fruits_.size() / 5), 5}));
    }
    if (grid_.numel() > 0) {
        aux.emplace(anet::rl::ObsKeys::kGrid, grid_.to(torch::kCPU, torch::kFloat32));
    }
    aux.emplace("world_info", torch::tensor({world_info_[0], world_info_[1], world_info_[2]}, float_opt_));
    aux.emplace("rewards", torch::tensor({rewards_[0], rewards_[1], rewards_[2], rewards_[3]}, float_opt_));
    aux.emplace("step", torch::tensor({steps_[0], steps_[1]}, float_opt_));
    aux.emplace("last_step", torch::tensor({last_step_}, float_opt_));
    aux.emplace("last_term_reason", torch::tensor({last_term_reason_}, float_opt_));
    aux.emplace("score", torch::tensor({score_}, float_opt_));
    aux.emplace("last_score", torch::tensor({last_score_}, float_opt_));
    aux.emplace("action_mode", torch::tensor({action_mode_info_[0], action_mode_info_[1]}, float_opt_));
    return aux;
}

std::optional<float> DropMergeEnv::Result::GetScalar(const std::string& key) const
{
    // aux全体をTensor化せず、従来numel==1だった値だけを同じfloatで返す。
    if (key == "last_step") return last_step_;
    if (key == "last_term_reason") return last_term_reason_;
    if (key == "score") return score_;
    if (key == "last_score") return last_score_;
    if (key == anet::rl::ObsKeys::kGrid && grid_.numel() == 1) return grid_.item<float>();
    return std::nullopt;
}

std::optional<float> DropMergeEnv::GetScalar(const std::string& key, int64_t index) const
{
    // 統計の問い合わせはStepの結果へ移し、今のenvはその鍵を公開しない。
    return std::nullopt;
}

constexpr char kSpawnBlockedKey[] = "term_reason_spawn_blocked";
constexpr char kOverflowKey[] = "term_reason_overflow";
constexpr char kMaxStepKey[] = "term_reason_maxstep";
constexpr char kNoDropTimeoutKey[] = "term_reason_no_drop_timeout";
constexpr char kNoLegalDropKey[] = "term_reason_no_legal_drop";
constexpr char kEndFruitCountKey[] = "ep_end_fruit_count";
constexpr char kBlockedDropOnCandidateKey[] = "blocked_drop_on_candidate";
constexpr char kNoDropTimeoutOnCandidateKey[] = "no_drop_timeout_on_candidate";
constexpr char kTerminalBlockedFramesKey[] = "ep_terminal_blocked_frames";

std::optional<float> DropMergeEnv::StepResult::GetScalar(const std::string& key) const
{
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // --- 基本情報 ---

    if (key == "ep_step") {
        return static_cast<float>(step_count_);
    }

    // --- 成果・盤面状態 ---
    if (key == "ep_max_rank") {
        float display_rank = static_cast<float>(statistics_.ep_max_rank_);

        // スイカ(Rank 11)以上が出来ている場合の特別計算
        if (statistics_.ep_max_rank_ >= 11) {
            display_rank = 11.0f; // ベースを11に固定

            // ダブルスイカ1つにつき +1.0 (12.0, 13.0, 14.0...)
            display_rank += static_cast<float>(statistics_.ep_double_suika_created_);

            // マージされていない「余剰のスイカ」の数を計算
            // (ダブルスイカ1つにつき、スイカを2つ消費しているため)
            int extra_suikas = statistics_.ep_suika_created_ - (statistics_.ep_double_suika_created_ * 2);

            // ダブルスイカが0個で、スイカが2個あるなら 11.5 (ダブルスイカリーチ状態)
            if (statistics_.ep_double_suika_created_ == 0 && extra_suikas >= 2) {
                display_rank += 0.5f;
            }
            // ダブルスイカが1個以上で、余剰スイカが1個以上あるなら +0.5 (12.5, 13.5...)
            else if (statistics_.ep_double_suika_created_ > 0 && extra_suikas >= 1) {
                display_rank += 0.5f;
            }
        }
        return display_rank;
    }
    if (key == "ep_double_suika_created") {
        return static_cast<float>(statistics_.ep_double_suika_created_);
    }
    if (key == "ep_double_suika_achieved") {
        return statistics_.ep_double_suika_created_ > 0 ? 1.0f : 0.0f;
    }
    if (key == "ep_same_drop_col_ratio") {
        if (action_mode_ != ActionMode::Direct &&
            action_mode_ != ActionMode::DirectNoop) {
            return nan;
        }
        return statistics_.ep_drop_command_count_ >= 2
            ? static_cast<float>(statistics_.ep_same_drop_col_count_) /
                static_cast<float>(statistics_.ep_drop_command_count_ - 1)
            : 0.0f;
    }

    // --- Settle関連統計 ---
    if (key == "ep_mean_settle_steps") {
        return (statistics_.ep_settle_count_ > 0) ? (static_cast<float>(statistics_.ep_settle_steps_sum_) / statistics_.ep_settle_count_) : 0.0f;
    }
    if (key == "ep_max_settle_steps") {
        return static_cast<float>(statistics_.ep_settle_steps_max_);
    }

    if (key == "ep_mean_blocked_frames") {
        return (statistics_.ep_blocked_run_count_ > 0)
            ? (static_cast<float>(statistics_.ep_blocked_run_sum_) / statistics_.ep_blocked_run_count_)
            : 0.0f;
    }
    if (key == "ep_max_blocked_frames") {
        return static_cast<float>(statistics_.ep_blocked_run_max_);
    }
    if (key == "ep_blocked_run_count") {
        return static_cast<float>(statistics_.ep_blocked_run_count_);
    }


    // 終端専用の鍵は途中経過で NaN を返し、未知の鍵は共通の aux に問い合わせる。
    constexpr std::pair<std::string_view, TerminationReason> reasons[]{
        {kSpawnBlockedKey, TerminationReason::SpawnBlocked},
        {kOverflowKey, TerminationReason::Overflow},
        {kMaxStepKey, TerminationReason::MaxStep},
        {kNoDropTimeoutKey, TerminationReason::NoDropTimeout},
        {kNoLegalDropKey, TerminationReason::NoLegalDrop},
    };
    const auto terminal_value = [&](float value) {
        if (!episode_ended_) return nan;
        return value;
    };
    for (const auto& [name, reason] : reasons) {
        if (key == name) return terminal_value(statistics_.term_reason_ == reason ? 1.0f : 0.0f);
    }
    if (key == kEndFruitCountKey) return terminal_value(static_cast<float>(statistics_.ep_end_fruit_count_));
    if (key == kBlockedDropOnCandidateKey) return terminal_value(statistics_.ep_blocked_drop_on_candidate_ ? 1.0f : 0.0f);
    if (key == kNoDropTimeoutOnCandidateKey) return terminal_value(statistics_.ep_no_drop_timeout_on_candidate_ ? 1.0f : 0.0f);
    if (key == kTerminalBlockedFramesKey) return terminal_value(static_cast<float>(blocked_candidate_frames_));

    return Result::GetScalar(key);
}

std::optional<torch::Tensor> DropMergeEnv::GetTensor(const std::string& key, int64_t index) const
{
    return std::nullopt;
}

std::optional<std::vector<torch::Tensor>>
DropMergeEnv::GetTensorVector(const std::string& key, int64_t index) const
{
    return std::nullopt;
}


// ======================================================
// DropMergeEnvFactory
// ======================================================

std::shared_ptr<anet::rl::SingleDiscreteEnv>
DropMergeEnvFactory::CreateSingleEnv(const anet::ConfigData& config_data, const torch::Device& device,
    const std::string& name, std::optional<anet::seed_t> seed, anet::rl::RunMode run_mode,
    const std::string& config_prefix)
{
    DropMergeEnvConfig config(config_data, config_prefix);
    return std::make_shared<DropMergeEnv>(config, device, name, seed, run_mode);
}
