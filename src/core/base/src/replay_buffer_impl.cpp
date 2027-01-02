// replay_buffer_impl.cpp

#include "replay_buffer_impl.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <map>
#include <numeric>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include "anet/metrics_logger.hpp"
#include "anet/tensor_check.hpp"
#include "anet/profile.hpp"
#include "anet/log.hpp"
#include "anet/random.hpp"
#include "anet/thread.hpp"
#include "anet/transfer.hpp"
#include "rl_impl.hpp"

using namespace anet::rl;
using anet::LaneTimeIndex;
using anet::SeriesRange;
using anet::TensorDict;
namespace LOG = anet::log;

// ======================================================
// SampleWindowRule
// ======================================================

static auto MakeReplayActionMatcher(const torch::Tensor& actions, int64_t time, int64_t capacity)
{
    // CPUの離散行動は連続した整数配列として比較し、slotごとのTensor生成を避ける。
    const auto* scalar_actions = actions.device().is_cpu() && actions.scalar_type() == torch::kInt64
        && actions.dim() == 1 && actions.is_contiguous() ? actions.const_data_ptr<int64_t>() : nullptr;
    // 取り出した行動の順に比較する。窓が ring をまたいでも行動の並びは連続している。
    return [&actions, time, capacity, scalar_actions,
        action = scalar_actions ? torch::Tensor{} : actions[0]](int64_t slot) {
        const auto offset = (slot - time + capacity) % capacity;
        if (offset >= actions.size(0))
            ANET_SYSTEM_ERROR("Invalid window: unwritten action slot=" << slot << " after start slot=" << time << ".");
        return scalar_actions ? scalar_actions[0] == scalar_actions[offset]
            : torch::equal(action, actions[offset]);
    };
}

namespace {

class BoundedSampleWindowRule final : public SampleWindowRule {
public:
    BoundedSampleWindowRule(SampleWindowRuleKind kind, int limit) : kind_(kind), limit_(limit) {}
public:
    int GetLimit() const override { return limit_; }
    int GetMaxLength(const ReplayExperienceStorage& storage, int64_t env, int64_t time) const override
    {
        const auto capacity = storage.GetTargetReturns().size(1);
        // エピソードで閉じる規則は、起点の行動を読む処理も作らない。
        if (kind_ == SampleWindowRuleKind::EPISODE_END)
            return ScanWindow<SampleWindowRuleKind::EPISODE_END>(storage, env, time, capacity, [](int64_t) { return true; });

        std::vector<LaneTimeIndex> positions;
        positions.reserve(limit_);
        const auto base = storage.GetTimeForSlot(env, time);
        for (int offset = 0; offset < limit_; ++offset) {
            const auto slot = (time + offset) % capacity;
            const auto at = storage.GetTimeForSlot(env, slot);
            if (at < 0 || at != base + offset) break;
            positions.push_back({.lane = env, .time = at});
        }
        if (positions.empty()) ANET_SYSTEM_ERROR("Invalid window: unwritten start slot. lane=" << env << " slot=" << time);
        const auto actions = storage.GatherActions(positions);
        const auto matches = MakeReplayActionMatcher(actions, time, capacity);
        if (kind_ == SampleWindowRuleKind::DECISION)
            return ScanWindow<SampleWindowRuleKind::DECISION>(storage, env, time, capacity, matches);
        return ScanWindow<SampleWindowRuleKind::ACTION_CHANGE>(storage, env, time, capacity, matches);
    }
private:
    template<SampleWindowRuleKind Kind, class Matcher>
    int ScanWindow(const ReplayExperienceStorage& storage, int64_t env, int64_t time,
        int64_t capacity, const Matcher& matches) const
    {
        for (int offset = 0; offset < limit_; ++offset) {
            const auto slot = (time + offset) % capacity;
            const auto flags = storage.GetStepFlags(env, slot);
            if constexpr (Kind == SampleWindowRuleKind::DECISION) {
                // 次の判断点は窓の外なので、dummy や行動の一致を検査しない。
                if (offset > 0 && (flags & ReplayExperienceStorage::kDecision)) return offset;
            }
            if (flags & ReplayExperienceStorage::kDummy)
                ANET_SYSTEM_ERROR("Invalid window: dummy slot inside window. lane=" << env << " slot=" << slot);

            if constexpr (Kind == SampleWindowRuleKind::DECISION) {
                if (!matches(slot))
                    ANET_SYSTEM_ERROR("Invalid window action: lane=" << env << " slot=" << slot
                        << " expected the action selected at slot=" << time);
            } else if constexpr (Kind == SampleWindowRuleKind::ACTION_CHANGE) {
                if (!matches(slot)) return offset;
            }
            if (flags & (ReplayExperienceStorage::kDone | ReplayExperienceStorage::kTruncated)) return offset + 1;
        }
        return limit_;
    }
private:
    const SampleWindowRuleKind kind_;
    const int limit_;
};

torch::Tensor DrawWindowLengths(const torch::Tensor& max_lengths, const torch::Generator& generator)
{
    // 同じ上限をまとめて抽選し、batch件数分の小さいTensor確保を避ける。
    std::map<int64_t, std::vector<int64_t>> groups;
    const auto maximum = max_lengths.accessor<int64_t, 1>();
    for (int64_t i = 0; i < max_lengths.numel(); ++i) groups[maximum[i]].push_back(i);
    auto result = torch::empty_like(max_lengths);
    auto values = result.accessor<int64_t, 1>();
    for (const auto& [limit, rows] : groups) {
        if (limit < 1) ANET_SYSTEM_ERROR("Invalid window maximum: value=" << limit << " expected >= 1");
        const auto draws = torch::randint(1, limit + 1, { static_cast<int64_t>(rows.size()) }, generator, max_lengths.options());
        const auto sampled = draws.accessor<int64_t, 1>();
        for (size_t i = 0; i < rows.size(); ++i) values[rows[i]] = sampled[i];
    }
    return result;
}

} // namespace

std::shared_ptr<const SampleWindowRule> anet::rl::CreateSampleWindowRule(SampleWindowRuleKind kind, int max_length)
{
    if (max_length < 1) ANET_SYSTEM_ERROR("Invalid window limit: value=" << max_length << " expected >= 1");
    switch (kind) {
    case SampleWindowRuleKind::DECISION:
    case SampleWindowRuleKind::ACTION_CHANGE:
    case SampleWindowRuleKind::EPISODE_END:
        return std::make_shared<BoundedSampleWindowRule>(kind, max_length);
    }
    ANET_SYSTEM_ERROR("Unknown sample window rule kind: value=" << static_cast<int>(kind));
}

int64_t anet::rl::EncodeReplayItemKeyChecked(
    int64_t generation, int64_t flat_slot_index, int64_t actual_capacity)
{
    if (actual_capacity <= 0) {
        ANET_SYSTEM_ERROR("Replay item key capacity must be positive. actual_capacity=" << actual_capacity);
    }
    if (generation <= 0) {
        ANET_SYSTEM_ERROR("Replay item key generation must be positive. generation=" << generation);
    }
    if (flat_slot_index < 0 || flat_slot_index >= actual_capacity) {
        ANET_SYSTEM_ERROR("Replay item key slot is out of range. flat_slot_index=" << flat_slot_index
            << " actual_capacity=" << actual_capacity);
    }
    if (generation > (std::numeric_limits<int64_t>::max() - flat_slot_index) / actual_capacity) {
        ANET_SYSTEM_ERROR("Replay item key overflow. generation=" << generation
            << " actual_capacity=" << actual_capacity << " flat_slot_index=" << flat_slot_index);
    }
    return generation * actual_capacity + flat_slot_index;
}

DecodedReplayItemKey anet::rl::DecodeReplayItemKeyChecked(int64_t key, int64_t actual_capacity)
{
    if (actual_capacity <= 0) {
        ANET_SYSTEM_ERROR("Replay item key capacity must be positive. actual_capacity=" << actual_capacity);
    }
    if (key < 0) {
        ANET_SYSTEM_ERROR("Replay item key must be non-negative. key=" << key);
    }
    const int64_t generation = key / actual_capacity;
    if (generation <= 0) {
        ANET_SYSTEM_ERROR("Replay item key generation must be positive. key=" << key);
    }
    return DecodedReplayItemKey{
        .generation = generation,
        .flat_slot_index = key % actual_capacity,
    };
}


/* ==============================================================================
 * [設計仕様] 時間軸の方向とエピソード境界処理のメカニズム
 * ==============================================================================
 *
 * ■ 1. 時間軸の方向と役割
 * ------------------------------------------------------------------------------
 * - Frame Stacking : 【過去方向 (Past)】
 * 　エージェントに「動き」や「速度」を認識させるため、現在から過去へ遡って観測(Obs)を重ねる。
 * - N-Step Return  : 【未来方向 (Future)】
 *  TD誤差（Target Q）をより正確に計算するため、現在から未来へ進んで得られた報酬を累積する。
 * - Unroll Steps   : 【未来方向 (Future)】
 * 役割: MuZero(RNN)等の系列学習のために、現在から未来へ向かって連続するステップを展開・抽出する。
 *
 *
 * ■ 2. エピソード境界の処理仕様
 * ------------------------------------------------------------------------------
 * 【エピソード開始時 (t=0 付近)】 -> 過去(Stack)の不足
 * - 症状: 過去のフレームが存在しないため、Stacking が物理的に不可能。
 * - 解決: Push時のepisode_startをslotの「履歴開始」として保存する。Extractorは
 * 最新slotから過去へ走査し、最初の履歴開始までを有効なstackとする。履歴開始より前の
 * 不足分は、履歴開始のフレームを必要な回数だけ複製（コピーパディング）して補完する。
 *
 * 【エピソード終了時 (Done / Truncated)】 -> 未来(N-Step)の不足
 * - 症状: 未来のステップが存在しないため、N-Step分の報酬累積や未来状態の取得が不可能。
 * - 解決 (3段構え):
 * 1. 早期精算 (Flush) : N歩先を待たずに、キューに残留している未確定ステップを強制Valid化する。
 * 2. ダミーステップ   : 終了状態の「次」にダミーステップ(is_dummy=true)を挿入し、参照エラーを防ぐ。
 * 3. 未来価値の遮断   : ダミーには terminals=true フラグを立てる。
 * Target Q = Reward + γ^N * Q(Next) * (1.0 - terminals)
 * の数式により、終端を越えた未来の価値(Q)を数学的に完全にゼロにする。
 *
 * ■ 3. サンプリング有効判定 (Valid 条件) の大原則
 * ------------------------------------------------------------------------------
 * - 条件: 「未来方向 (N-Step / Unroll) が確定した瞬間」に Valid とする。
 * - 禁忌: 「過去方向 (Stacking) の物理的データが揃うまで待つ」というロジックは入れてはならない。
 * （これをやると、エピソード開始直後の重要な数ステップの経験が永遠にサンプリングされず消失する）
 * ============================================================================== */


// ======================================================
// Valid Index Manager
// ======================================================

ValidIndexManager::ValidIndexManager(int64_t num_envs, int64_t capacity_per_env)
    : num_envs_(num_envs), capacity_per_env_(capacity_per_env)
{
    valid_cursors_.assign(num_envs, 0);
    write_cursors_.assign(num_envs, 0);
    is_dummy_.assign(num_envs * capacity_per_env, false);
    // 列挙用のCPUストレージを構築時に確保し、呼び出しごとの再確保とコピーを避ける。
    valid_buf_ = torch::empty({ num_envs * capacity_per_env },
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
}

void ValidIndexManager::MarkWritten(int64_t env_idx, int64_t time_idx)
{
    is_dummy_[env_idx * capacity_per_env_ + time_idx] = false;
}

void ValidIndexManager::MarkValid(int64_t env_idx)
{
    // N-Step計算が完了し、サンプリング可能になった上限をインクリメント
    valid_cursors_[env_idx]++;
}

void ValidIndexManager::MarkDummy(int64_t env_idx, int64_t time_idx)
{
    is_dummy_[env_idx * capacity_per_env_ + time_idx] = true; 
}

void ValidIndexManager::AdvanceWriteCursor(int64_t env_idx)
{
    write_cursors_[env_idx]++;
}

std::optional<ValidIndexManager::LogicalReadyRange>
ValidIndexManager::GetLogicalReadyRange(int64_t env_idx, int unroll_steps, int n_step) const
{
    const int64_t write_cursor = write_cursors_[env_idx];
    const int64_t valid_cursor = valid_cursors_[env_idx];
    const int64_t future_obs_lag = std::max<int64_t>(1, n_step);

    // リング上で未上書き、かつ必要な未来観測とunroll範囲が確定済みの論理区間を求める。
    const int64_t logical_start = std::max<int64_t>(0, write_cursor - capacity_per_env_);
    const int64_t max_safe_by_write = std::max<int64_t>(-1, write_cursor - future_obs_lag - 1);
    const int64_t max_safe_by_valid = valid_cursor - 1 - unroll_steps;
    const int64_t logical_end = std::min(max_safe_by_write, max_safe_by_valid);
    if (logical_end < logical_start) return std::nullopt;
    return LogicalReadyRange{ .start = logical_start, .end = logical_end };
}

torch::Tensor ValidIndexManager::GetValidIndices1D(int history_lookback, int unroll_steps, int n_step) const
{
    ANET_PROFILE_FUNC();

    // 既存の物理昇順の列挙を保ち、ownerのmetadata排他下で持続バッファへ書き込む。
    int64_t* out = valid_buf_.data_ptr<int64_t>();
    int64_t count = 0;
    for (int64_t env = 0; env < num_envs_; ++env) {
        ForEachSampleableIndex(env, history_lookback, unroll_steps, n_step, [&](int64_t idx1d) {
            out[count++] = idx1d;
        });
    }

    // 空集合も同じストレージの長さ0のビューとして返す。
    return valid_buf_.narrow(0, 0, count);
}

int64_t ValidIndexManager::GetSampleableCount(int history_lookback, int unroll_steps, int n_step) const
{
    ANET_PROFILE_FUNC();

    int64_t total = 0;
    for (int64_t env = 0; env < num_envs_; ++env) {
        ForEachSampleableIndex(env, history_lookback, unroll_steps, n_step, [&](int64_t) {
            ++total;
        });
    }
    return total;
}

bool ValidIndexManager::IsOverwritingReady(int64_t env_idx, int64_t time_idx, int unroll_steps, int n_step) const
{
    const int64_t w_cursor = write_cursors_[env_idx];
    if (w_cursor < capacity_per_env_) return false;
    if (time_idx != w_cursor % capacity_per_env_) return false;

    const int64_t flat_idx = env_idx * capacity_per_env_ + time_idx;
    if (is_dummy_[flat_idx]) return false;

    const int64_t evicted_logical = w_cursor - capacity_per_env_;
    const auto range = GetLogicalReadyRange(env_idx, unroll_steps, n_step);
    return range.has_value() && range->Contains(evicted_logical);
}

bool ValidIndexManager::IsLogicalReady(
    int64_t env_idx, int64_t logical_idx, int unroll_steps, int n_step) const
{
    // 単点判定へ上書き境界、未来観測、unroll終端を適用する。
    const auto range = GetLogicalReadyRange(env_idx, unroll_steps, n_step);
    return range.has_value() && range->Contains(logical_idx);
}


// ======================================================
// Initial Priority Completer
// ======================================================

InitialPriorityCompleter::InitialPriorityCompleter(
    Config config, int64_t num_envs,
    std::unique_ptr<InitialPriorityEstimator> estimator)
    : config_(config)
    , estimator_(std::move(estimator))
    , pending_(static_cast<size_t>(num_envs))
{
}

void InitialPriorityCompleter::Enqueue(int64_t env_idx, PendingEntry entry)
{
    pending_[static_cast<size_t>(env_idx)].push_back(std::move(entry));
}

void InitialPriorityCompleter::CompleteReady(
    int64_t env_idx,
    const std::optional<ReplayInitialPriorityHintRow>& current_hint,
    int64_t current_logical_idx,
    const ValidIndexManager& index_manager,
    ReplayPriorityStore& priority_store)
{
    ANET_PROFILE_FUNC();

    auto& pending = pending_[static_cast<size_t>(env_idx)];
    // FIFO先頭から、必要な未来観測とunroll範囲が確定してreadyになった遷移だけを処理する。
    while (!pending.empty()
        && index_manager.IsLogicalReady(
            env_idx, pending.front().logical_time_idx, config_.unroll_steps, config_.n_step)) {
        const auto entry = pending.front();
        pending.pop_front();

        // fixed/maxはActorヒントを参照せず、同じready化境界で初期sourceを確定する。
        if (config_.mode == ReplayInitialPriorityMode::FIXED) {
            priority_store.SetRawInitialPriority(
                entry.flat_slot_index, config_.fixed_raw_priority, ReplayPrioritySource::FIXED_INITIAL);
            continue;
        }
        if (config_.mode == ReplayInitialPriorityMode::MAX) {
            priority_store.SetMaxInitialPriority(entry.flat_slot_index);
            continue;
        }

        ++stats_.attempt_count;

        // 実遷移の開始stepには必ずschemaを満たすhint行が付随する契約を検証する。
        if (!entry.start_hint.has_value()) {
            ANET_SYSTEM_ERROR("actor_approx requires a Replay initial priority hint for every real start step."
                << " env=" << env_idx << " logical_time_idx=" << entry.logical_time_idx);
        }
        if (!estimator_) {
            ANET_SYSTEM_ERROR("actor_approx requires InitialPriorityEstimator.");
        }
        const auto start_hint = std::span<const float>(entry.start_hint->data(), entry.start_hint->size());
        // Actor由来の非finite値はDebugでは原因を表面化し、Release系ではmaxへ退避して学習を継続する。
        if (!estimator_->ValidateHint(start_hint)) {
#ifdef NDEBUG
            ++stats_.nonfinite_fallback_count;
            priority_store.SetMaxInitialPriority(entry.flat_slot_index);
            continue;
#else
            ANET_SYSTEM_ERROR("actor_approx received a non-finite start Replay initial priority hint.");
#endif
        }
        // truncatedは終端観測を推論しないため、bootstrapせずmax初期化へフォールバックする。
        if (entry.truncated) {
            ++stats_.truncation_fallback_count;
            priority_store.SetMaxInitialPriority(entry.flat_slot_index);
            continue;
        }

        std::span<const float> bootstrap_hint;
        if (!entry.terminal) {
            // 非終端では実n-step先の現在hintだけをbootstrapに使い、時系列ずれを契約違反として止める。
            const int64_t expected_logical = entry.logical_time_idx + entry.actual_n_steps;
            if (current_logical_idx != expected_logical || !current_hint.has_value()) {
                ANET_SYSTEM_ERROR("actor_approx bootstrap Replay initial priority hint mismatch. expected_logical="
                    << expected_logical << " actual_logical=" << current_logical_idx);
            }
            bootstrap_hint = std::span<const float>(current_hint->data(), current_hint->size());
            if (!estimator_->ValidateHint(bootstrap_hint)) {
#ifdef NDEBUG
                ++stats_.nonfinite_fallback_count;
                priority_store.SetMaxInitialPriority(entry.flat_slot_index);
                continue;
#else
                ANET_SYSTEM_ERROR("actor_approx received a non-finite bootstrap Replay initial priority hint.");
#endif
            }
        }

        // 確定済み収益とActor値をアルゴリズム固有Estimatorへ渡し、raw優先度を完成させる。
        const auto raw_priority = estimator_->Estimate(InitialPriorityEstimateInput{
            .start_hint = start_hint,
            .bootstrap_hint = bootstrap_hint,
            .target_return = entry.target_return,
            .discount = entry.discount,
            .extra_component_returns = entry.extra_component_returns,
            .extra_component_discounts = entry.extra_component_discounts,
            .terminal = entry.terminal,
            .actual_n_steps = entry.actual_n_steps,
        });
        if (!raw_priority.has_value() || !std::isfinite(*raw_priority)) {
#ifdef NDEBUG
            ++stats_.nonfinite_fallback_count;
            priority_store.SetMaxInitialPriority(entry.flat_slot_index);
            continue;
#else
            ANET_SYSTEM_ERROR("actor_approx estimator returned a non-finite priority.");
#endif
        }
        if (*raw_priority < 0.0f) {
            ANET_SYSTEM_ERROR("actor_approx estimator returned a negative priority. value=" << *raw_priority);
        }

        // per.alpha適用前のraw値として保存し、sourceをactor_initialへ遷移させる。
        priority_store.SetRawInitialPriority(
            entry.flat_slot_index, *raw_priority, ReplayPrioritySource::ACTOR_INITIAL);
        ++stats_.success_count;
    }
}

std::unique_ptr<InitialPriorityCompleter> anet::rl::CreateInitialPriorityCompleter(
    const ReplayBufferConfig& config,
    int64_t num_envs,
    std::unique_ptr<InitialPriorityEstimator> estimator)
{
    if (config.sampler_type == ReplaySamplerType::UNIFORM) return nullptr;

    return std::make_unique<InitialPriorityCompleter>(
        InitialPriorityCompleter::Config{
            .mode = config.per.initial_priority.mode,
            .fixed_raw_priority = config.per.initial_priority.fixed.value,
            .n_step = config.n_step,
            .unroll_steps = config.muzero.unroll_steps,
        },
        num_envs,
        std::move(estimator));
}


// ======================================================
// ReplayExperienceStorage
// ======================================================


ReplayExperienceStorage::ReplayExperienceStorage(int64_t num_envs, int64_t capacity_per_env, const EnvSpec& spec, const ReplayBufferConfig& config, torch::Device device, bool pin_memory)
    : num_envs_(num_envs), capacity_per_env_(capacity_per_env), reward_component_count_(config.reward_component_count),
      device_(device), series_(capacity_per_env, true, num_envs), frame_specs_(spec.state_spec.obs_spec)
{
    if (frame_specs_.contains(kActionSeriesKey))
        ANET_SYSTEM_ERROR("Replay observation key conflicts with series key=" << kActionSeriesKey << ".");
    frame_keys_.reserve(frame_specs_.size());
    for (const auto& [key, _] : frame_specs_) frame_keys_.push_back(key);
    std::ranges::sort(frame_keys_);
    if (reward_component_count_ < 1)
        ANET_SYSTEM_ERROR("Invalid Replay reward_component_count=" << reward_component_count_ << "; expected >= 1.");
    ANET_CHECK_MSG(config.episode_only_reward_count >= 0,
        "Invalid episode_only_reward_count=" << config.episode_only_reward_count << "; expected >= 0.");
    reward_column_count_ = int64_t{reward_component_count_} + config.episode_only_reward_count;
    step_rewards_.assign(static_cast<size_t>(num_envs_ * capacity_per_env_ * reward_column_count_), 0.0f);
    step_flags_.assign(static_cast<size_t>(num_envs_ * capacity_per_env_), kDummy);
    // 値と既知フラグは欄ごとに独立して書き戻す。
    for (const auto& field : config.episode_discounted_returns) {
        const auto known_key = field.key + "_known";
        for (const auto& key : {field.key, known_key}) {
            if (key.empty() || key == kActionSeriesKey || key == BatchActionInfo::kKeyDecision
                || frame_specs_.contains(key) || std::ranges::any_of(return_fields_, [&](const auto& other) {
                    return other.key == key || other.known_key == key;
                }))
                ANET_SYSTEM_ERROR("Invalid episode_discounted_returns.key='" << key << "'; expected nonempty unique sample keys.");
        }
        ANET_CHECK_MSG(field.reward_column >= 0 && field.reward_column < reward_column_count_,
            "Invalid episode_discounted_returns.reward_column=" << field.reward_column << "; expected [0," << reward_column_count_ << ").");
        ANET_CHECK_MSG(field.gamma_component >= 0 && field.gamma_component < reward_component_count_,
            "Invalid episode_discounted_returns.gamma_component=" << field.gamma_component << "; expected [0," << reward_component_count_ << ").");
        return_fields_.push_back({.key = field.key, .known_key = known_key,
            .values = torch::zeros({num_envs_ * capacity_per_env_}, torch::kFloat32),
            .known = torch::zeros({num_envs_ * capacity_per_env_}, torch::kBool)});
    }

    auto options = torch::TensorOptions().device(device_).pinned_memory(pin_memory && device_.is_cpu());

    // Core配列を事前確保
    dummy_action_ = torch::zeros(spec.action_spec.GetShape(), options.dtype(spec.action_spec.GetDataType()));
    // 先に列を確保して、入力テンソルの配置にかかわらず保存先の固定メモリ指定を保つ。
    series_.AddKey(kActionSeriesKey, dummy_action_);
    target_returns_ = torch::empty({ num_envs_, capacity_per_env_ }, options.dtype(torch::kFloat32));
    if (reward_component_count_ > 1)
        target_returns_ = torch::empty({num_envs_, capacity_per_env_, reward_component_count_}, options.dtype(torch::kFloat32));
    terminals_ = torch::empty({ num_envs_, capacity_per_env_ }, options.dtype(torch::kBool));
    actual_n_steps_ = torch::empty({ num_envs_, capacity_per_env_ }, options.dtype(torch::kInt64));

    target_returns_.fill_(0.0f);
    terminals_.fill_(true);
    actual_n_steps_.fill_(0);

    // 系列の列は、最初に値が届いたときに確保する。
}

std::vector<int64_t> ReplayExperienceStorage::PushRows(std::span<const int64_t> lanes,
    const TensorDict& obs, const torch::Tensor& actions, const TensorDict& info,
    std::span<const uint8_t> starts, const TensorDict& terminal_obs, int64_t terminal_count)
{
    ANET_PROFILE_SCOPE(push_rows);
    const auto count = static_cast<int64_t>(lanes.size());
    // 初回の info 列を追加する前に、打ち切りの終端も含めて全列を検査する。
    RequireObservations(obs, count);
    if (terminal_count) RequireObservations(terminal_obs, terminal_count);
    if (!actions.defined() || actions.layout() != torch::kStrided || actions.dim() == 0
        || actions.size(0) != count || actions.sizes().slice(1) != dummy_action_.sizes()
        || actions.scalar_type() != dummy_action_.scalar_type())
        ANET_SYSTEM_ERROR("Invalid Replay action; expected the shape and dtype of the action spec.");
    RequireInfoColumns(info, true);
    auto rows = obs;
    rows.Set(kActionSeriesKey, actions);
    for (const auto& [key, value] : info) {
        if (value.size(0) != count)
            ANET_SYSTEM_ERROR("Invalid Replay info key=" << key << " shape=" << value.sizes() << "; expected rows=" << count);
        rows.Set(key, value);
    }
    AddInfoColumns(info, true);
    series_.AppendRows(rows, lanes, starts);

    std::vector<int64_t> slots;
    slots.reserve(count);
    for (auto lane : lanes) {
        const auto slot = series_.GetLatestTime(lane) % capacity_per_env_;
        slots.push_back(slot);
        ClearDiscountedReturn(lane, slot);
    }
    return slots;
}

void ReplayExperienceStorage::RequireObservations(const TensorDict& obs, int64_t count) const
{
    if (obs.size() != frame_specs_.size())
        ANET_SYSTEM_ERROR("Replay observation has " << obs.size() << " keys; expected " << frame_specs_.size() << ".");
    for (const auto& [key, value] : obs) {
        const auto spec = frame_specs_.find(key);
        if (spec == frame_specs_.end() || !value.defined() || value.layout() != torch::kStrided
            || value.dim() == 0 || value.size(0) != count
            || value.sizes().slice(1) != torch::IntArrayRef(spec->second.shape)
            || value.scalar_type() != spec->second.dtype)
            ANET_SYSTEM_ERROR("Invalid Replay observation key=" << key << "; expected a frame matching its spec.");
    }
}

void ReplayExperienceStorage::ClearDiscountedReturn(int64_t lane, int64_t slot)
{
    const auto index = lane * capacity_per_env_ + slot;
    for (auto& field : return_fields_) {
        field.values.data_ptr<float>()[index] = 0;
        field.known.data_ptr<bool>()[index] = false;
    }
}

void ReplayExperienceStorage::RequireInfoColumns(const TensorDict& info, bool batched) const
{
    for (const auto& [key, value] : info) {
        if (frame_specs_.contains(key) || key == kActionSeriesKey || std::ranges::any_of(return_fields_,
            [&](const auto& field) { return field.key == key || field.known_key == key; }))
            ANET_SYSTEM_ERROR("Replay info key=" << key << " conflicts with a stored series column.");
        if (!value.defined() || value.layout() != torch::kStrided
            || (batched && (value.dim() == 0 || value.size(0) == 0)))
            ANET_SYSTEM_ERROR("Invalid Replay info key=" << key << "; expected a defined row.");
        const auto spec = info_specs_.find(key);
        const auto shape = batched ? value.sizes().slice(1) : value.sizes();
        if (spec != info_specs_.end() && (shape != torch::IntArrayRef(spec->second.shape)
            || value.scalar_type() != spec->second.dtype))
            ANET_SYSTEM_ERROR("Invalid Replay info key=" << key << "; expected the stored shape and dtype.");
    }
}

void ReplayExperienceStorage::AddInfoColumns(const TensorDict& info, bool batched)
{
    for (const auto& [key, value] : info) {
        if (info_specs_.contains(key)) continue;
        const auto row = batched ? value.select(0, 0) : value;
        series_.AddKey(key, row.to(device_));
        info_specs_.emplace(key, anet::TensorSpec{ .shape = row.sizes().vec(), .dtype = row.scalar_type() });
        info_keys_.push_back(key);
    }
}

int64_t ReplayExperienceStorage::GetTimeForSlot(int64_t lane, int64_t slot) const
{
    if (slot < 0 || slot >= capacity_per_env_)
        ANET_SYSTEM_ERROR("Replay physical slot=" << slot << "; expected [0, " << capacity_per_env_ << ").");
    const auto latest = series_.GetLatestTime(lane);
    if (latest < capacity_per_env_) return slot <= latest ? slot : -1;
    auto distance = latest % capacity_per_env_ - slot;
    if (distance < 0) distance += capacity_per_env_;
    return latest - distance;
}

bool ReplayExperienceStorage::IsHistoryStart(int64_t env_idx, int64_t physical_idx) const
{
    const auto time = GetTimeForSlot(env_idx, physical_idx);
    return time >= 0 && series_.IsHistoryStart({.lane = env_idx, .time = time});
}

TensorDict ReplayExperienceStorage::TakeObservations(std::span<const LaneTimeIndex> bases,
    std::span<const SeriesRange> ranges) const
{
    return series_.Take(bases, frame_keys_, ranges);
}

TensorDict ReplayExperienceStorage::GatherObservations(std::span<const LaneTimeIndex> rows, const std::string& key) const
{
    if (key.empty()) return series_.Gather(rows, frame_keys_);
    if (!frame_specs_.contains(key)) ANET_SYSTEM_ERROR("ReplayBuffer observation storage key '" << key << "' was not found.");
    return series_.Gather(rows, std::span(&key, 1));
}

TensorDict ReplayExperienceStorage::GatherInfo(std::span<const LaneTimeIndex> rows) const
{
    if (info_keys_.empty()) return {};
    return series_.Gather(rows, info_keys_);
}

torch::Tensor ReplayExperienceStorage::GatherActions(std::span<const LaneTimeIndex> rows) const
{
    const std::array<std::string, 1> keys{kActionSeriesKey};
    return series_.Gather(rows, keys).At(kActionSeriesKey);
}

void ReplayExperienceStorage::RecordStep(int64_t env, int64_t time, float reward, bool done, bool truncated, bool decision,
    std::span<const float> components)
{
    // n-step 集約とは別に、窓の割引報酬と判断境界に必要な各 step の情報を残す。
    const auto index = static_cast<size_t>(env * capacity_per_env_ + time);
    step_rewards_[index * reward_column_count_] = reward;
    for (int64_t column = 1; column < reward_column_count_; ++column)
        step_rewards_[index * reward_column_count_ + column] = components[column - 1];
    step_flags_[index] = (done ? kDone : 0) | (truncated ? kTruncated : 0) | (decision ? kDecision : 0);
}

void ReplayExperienceStorage::WriteEpisodeDiscountedReturns(int64_t lane, int64_t last, size_t field, int column, float gamma)
{
    ANET_PROFILE_SCOPE(episode_discounted_return_write);
    auto* values = return_fields_[field].values.data_ptr<float>() + lane * capacity_per_env_;
    auto* known = return_fields_[field].known.data_ptr<bool>() + lane * capacity_per_env_;
    double total = 0;
    int64_t slot = last;
    // エピソードの先頭が上書きされている場合は、lane を一周するまでが残っている範囲。
    for (int64_t n = 0; n < capacity_per_env_; ++n) {
        total = GetStepReward(lane, slot, column) + gamma * total;
        values[slot] = static_cast<float>(total);
        known[slot] = true;
        if (IsHistoryStart(lane, slot)) break;
        slot = (slot + capacity_per_env_ - 1) % capacity_per_env_;
    }
}

void ReplayExperienceStorage::SampleEpisodeDiscountedReturns(TensorDict& info, const torch::Tensor& indices, int unroll_steps) const
{
    if (return_fields_.empty()) return;
    ANET_PROFILE_FUNC();
    auto slots = indices;
    if (unroll_steps > 0) {
        // unroll の途中で末尾に達しても、次の lane に入らず同じ lane の先頭に戻す。
        const auto start = indices.unsqueeze(1);
        const auto offset = start.remainder(capacity_per_env_);
        slots = start - offset + (offset + torch::arange(unroll_steps, indices.options())).remainder(capacity_per_env_);
    }
    const auto flat = slots.flatten();
    for (const auto& field : return_fields_) {
        info.Set(field.key, field.values.index_select(0, flat).view(slots.sizes()).to(device_));
        info.Set(field.known_key, field.known.index_select(0, flat).view(slots.sizes()).to(device_));
    }
}

float ReplayExperienceStorage::GetStepReward(int64_t env, int64_t time, int component) const
{
    return step_rewards_[static_cast<size_t>((env * capacity_per_env_ + time) * reward_column_count_ + component)];
}

uint8_t ReplayExperienceStorage::GetStepFlags(int64_t env, int64_t time) const
{
    return step_flags_[static_cast<size_t>(env * capacity_per_env_ + time)];
}

void ReplayExperienceStorage::Update(int64_t env_idx, int64_t time_idx, const ReplayExperience& exp)
{
    // 確定値は CPU なら連続領域へ直接書き、GPU なら従来どおり添字で書く。
    if (device_.is_cpu()) {
        const auto slot = env_idx * capacity_per_env_ + time_idx;
        auto* returns = target_returns_.data_ptr<float>() + slot * reward_component_count_;
        returns[0] = exp.target_return;
        for (int component = 1; component < reward_component_count_; ++component)
            returns[component] = exp.extra_component_returns.at(component - 1);
        terminals_.data_ptr<bool>()[slot] = exp.terminal;
        actual_n_steps_.data_ptr<int64_t>()[slot] = exp.actual_n_steps;
        return;
    }
    if (reward_component_count_ == 1) target_returns_[env_idx][time_idx] = exp.target_return;
    else {
        target_returns_[env_idx][time_idx][0] = exp.target_return;
        for (int component = 1; component < reward_component_count_; ++component)
            target_returns_[env_idx][time_idx][component] = exp.extra_component_returns.at(component - 1);
    }
    terminals_[env_idx][time_idx] = exp.terminal;
    actual_n_steps_[env_idx][time_idx] = exp.actual_n_steps;
}

void ReplayExperienceStorage::PushTerminalRows(std::span<const int64_t> lanes, const TensorDict& terminal_obs)
{
    ANET_PROFILE_SCOPE(push_terminal_rows);
    // 行動と info は追加列なので、省略した行はゼロになる。
    series_.AppendRows(terminal_obs, lanes, std::vector<uint8_t>(lanes.size()));
    for (auto lane : lanes) {
        const auto t = series_.GetLatestTime(lane) % capacity_per_env_;
        const auto slot = lane * capacity_per_env_ + t;
        ClearDiscountedReturn(lane, t);
        step_flags_[slot] = kDummy;
        if (device_.is_cpu()) {
            std::fill_n(target_returns_.data_ptr<float>() + slot * reward_component_count_, reward_component_count_, 0.f);
            terminals_.data_ptr<bool>()[slot] = true;
            actual_n_steps_.data_ptr<int64_t>()[slot] = 0;
        } else {
            target_returns_[lane][t] = 0.0f;
            terminals_[lane][t] = true;
            actual_n_steps_[lane][t] = 0;
        }
    }
}

std::optional<float> ReplayExperienceStorage::GetScalar(const std::string& key, int64_t index) const
{
    return std::nullopt;
}

std::optional<torch::Tensor> ReplayExperienceStorage::GetTensor(const std::string& key, int64_t index) const
{
    return std::nullopt;
}

std::optional<std::vector<torch::Tensor>> ReplayExperienceStorage::GetTensorVector(const std::string& key, int64_t index) const
{
    return std::nullopt;
}

void ReplayExperienceStorage::DumpToLog() const
{
    LOG::info() << "=== ReplayExperienceStorage Dump ===";
    for (int64_t e = 0; e < num_envs_; ++e) {
        const auto end = series_.GetLatestTime(e) + 1;
        LOG::info() << "Env " << e << " WriteCursor=" << end;
        for (auto time = std::max<int64_t>(0, end - capacity_per_env_); time < end; ++time) {
            const auto t = time % capacity_per_env_;
            const std::array<LaneTimeIndex, 1> rows{{{.lane = e, .time = time}}};
            float ret = target_returns_[e][t].item<float>();
            bool term = terminals_[e][t].item<bool>();
            int64_t n = actual_n_steps_[e][t].item<int64_t>();
            bool history_start = IsHistoryStart(e, t);

            std::string obs_str = "";
            for (const auto& kv : GatherObservations(rows)) {
                float val = -999.0f; // 未初期化時のダミー
                if (kv.second.numel() > 0) {
                    val = kv.second.contiguous().view({ -1 })[0].item<float>();
                }
                obs_str += kv.first + ":" + std::to_string(val) + " ";
            }
            const auto action = GatherActions(rows).select(0, 0);
            std::string act_str;
            if (action.dim() == 0)
                act_str = std::to_string(action.item<float>());
            else
                act_str = anet::ToString(action);

            LOG::info() << "  [idx=" << t << "] ret=" << ret
                << " term=" << term << " n_steps=" << n << " history_start=" << history_start
                << " obs={" << obs_str << "}"
                << " act={" << act_str << "}";
        }
    }
}


// ======================================================
// Sampler (具象クラス)
// ======================================================

namespace {
    // --- 内部ヘルパー関数 ---
    // リングバッファの物理境界を考慮して、安全にスライス(時間軸)を切り出す関数
    torch::Tensor RingSlice(const torch::Tensor& t, int64_t env_idx, int64_t logical_start, int64_t length, int64_t capacity, bool squeeze_time)
    {
        // C++の負数の剰余算を安全に行う
        int64_t start = (logical_start % capacity + capacity) % capacity;
        int64_t end = start + length;

        torch::Tensor res;
        if (end <= capacity) {
            // バッファ境界をまたがない場合（通常スライス）
            res = t[env_idx].slice(0, start, end);
        } else {
            // バッファ境界をまたぐ場合（末尾と先頭を結合）
            int64_t over = end - capacity;
            res = torch::cat({ t[env_idx].slice(0, start, capacity), t[env_idx].slice(0, 0, over) }, 0);
        }

        // unroll を使わない場合は時間軸を消す。
        if (squeeze_time) {
            res = res.squeeze(0);
        }
        return res;
    }

    torch::Tensor FlattenRows(torch::Tensor tensor)
    {
        if (!tensor.defined()) return tensor;
        if (tensor.dim() == 0) return tensor.reshape({ 1, 1 });
        if (tensor.dim() == 1) return tensor.reshape({ tensor.size(0), 1 });
        if (tensor.dim() > 2) return tensor.flatten(1);
        return tensor;
    }

    torch::Tensor ToUnifiedRows(const anet::TensorDict& obs)
    {
        return FlattenRows(anet::rl::ToUnifiedObservation(obs));
    }

    torch::Tensor SelectRowIfRequested(torch::Tensor tensor, int64_t index)
    {
        if (index < 0 || !tensor.defined()) return tensor;
        if (tensor.size(0) <= index) return torch::Tensor();
        return tensor[index];
    }

    struct StorageTensorVectorKey {
        enum class Kind {
            kStateObs,
            kAction,
            kTargetReturn,
            kNextStateObs,
            kNextStateTerminal,
            kNStep,
        };
        Kind kind;
        std::string obs_subkey;
    };

    std::optional<StorageTensorVectorKey> ParseStorageTensorVectorKey(const std::string& key)
    {
        for (const auto& [base, kind] : {std::pair{ReplayBuffer::STATE_OBS, StorageTensorVectorKey::Kind::kStateObs},
            std::pair{ReplayBuffer::NEXT_STATE_OBS, StorageTensorVectorKey::Kind::kNextStateObs}}) {
            if (const auto parts = anet::rl::detail::SplitObservationKey(key, base)) {
                if (parts->kind == anet::rl::detail::ObservationKeyParts::Kind::EMPTY_SUBKEY) {
                    ANET_SYSTEM_ERROR("ReplayBuffer observation key requires a subkey after '" << key << "'.");
                }
                return StorageTensorVectorKey{kind, parts->subkey};
            }
        }
        if (key == ReplayBuffer::ACTION) {
            return StorageTensorVectorKey{ StorageTensorVectorKey::Kind::kAction, std::string() };
        }
        if (key == ReplayBuffer::TARGET_RETURN) {
            return StorageTensorVectorKey{ StorageTensorVectorKey::Kind::kTargetReturn, std::string() };
        }
        if (key == ReplayBuffer::NEXT_STATE_TERMINAL) {
            return StorageTensorVectorKey{ StorageTensorVectorKey::Kind::kNextStateTerminal, std::string() };
        }
        if (key == ReplayBuffer::N_STEP) {
            return StorageTensorVectorKey{ StorageTensorVectorKey::Kind::kNStep, std::string() };
        }
        return std::nullopt;
    }

    torch::Tensor GatherFlatRowsRaw(const torch::Tensor& storage, const torch::Tensor& indices)
    {
        if (!storage.defined()) return torch::Tensor();
        if (indices.numel() == 0) return torch::Tensor();
        ANET_ASSERT_MSG(storage.dim() >= 2, "ReplayBuffer storage tensor must have [env, time, ...] layout: " << anet::ToDefString(storage));

        std::vector<int64_t> flat_shape;
        flat_shape.reserve(static_cast<size_t>(storage.dim() - 1));
        flat_shape.push_back(storage.size(0) * storage.size(1));
        for (int64_t dim = 2; dim < storage.dim(); ++dim) {
            flat_shape.push_back(storage.size(dim));
        }

        auto gather_indices = indices.to(
            torch::TensorOptions().dtype(torch::kInt64).device(storage.device()),
            /*non_blocking=*/true);
        return storage.reshape(flat_shape).index_select(0, gather_indices);
    }

    torch::Tensor GatherFlatRows(const torch::Tensor& storage, const torch::Tensor& indices)
    {
        return FlattenRows(GatherFlatRowsRaw(storage, indices));
    }

}

static std::vector<LaneTimeIndex> GetSeriesPositions(const ReplayExperienceStorage& storage,
    const torch::Tensor& indices, int64_t capacity)
{
    std::vector<LaneTimeIndex> positions;
    positions.reserve(indices.numel());
    const auto values = indices.accessor<int64_t, 1>();
    for (int64_t row = 0; row < indices.numel(); ++row) {
        const auto lane = values[row] / capacity;
        positions.push_back({.lane = lane, .time = storage.GetTimeForSlot(lane, values[row] % capacity)});
    }
    return positions;
}

static torch::Tensor GatherObservationRows(const ReplayExperienceStorage& storage,
    const torch::Tensor& indices, const std::string& obs_subkey, int64_t capacity)
{
    const auto values = storage.GatherObservations(GetSeriesPositions(storage, indices, capacity), obs_subkey);
    if (obs_subkey.empty()) return ToUnifiedRows(values);
    return FlattenRows(values.At(obs_subkey).to(torch::kFloat32));
}

namespace {

    torch::Tensor MakeNextFlatIndices(const torch::Tensor& indices, const torch::Tensor& actual_n_steps, int64_t capacity_per_env)
    {
        auto actual_rows = GatherFlatRowsRaw(actual_n_steps, indices).to(torch::kCPU).contiguous();
        auto indices_cpu = indices.to(torch::kCPU).contiguous();
        auto actual_acc = actual_rows.accessor<int64_t, 1>();
        auto index_acc = indices_cpu.accessor<int64_t, 1>();

        std::vector<int64_t> next_indices(static_cast<size_t>(indices_cpu.size(0)));
        for (int64_t i = 0; i < indices_cpu.size(0); ++i) {
            const int64_t flat_index = index_acc[i];
            const int64_t env_idx = flat_index / capacity_per_env;
            const int64_t time_idx = flat_index % capacity_per_env;
            next_indices[static_cast<size_t>(i)] = env_idx * capacity_per_env + ((time_idx + actual_acc[i]) % capacity_per_env);
        }

        return torch::tensor(next_indices, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    }
} // namespace


class UniformSampler : public ReplayExperienceSampler, public anet::RandomHolder {
public:
    UniformSampler(std::optional<anet::seed_t> seed)
        : anet::RandomHolder(seed)
        , gen_(rnd_->GetTorchGenerator(torch::kCPU))
        , opt_long_(torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU))    // idxはCPU固定
        , opt_float_(torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)) // idxはCPU固定
    {
    }
    torch::Tensor SampleWindowLengths(const torch::Tensor& limits) override { return DrawWindowLengths(limits, gen_); }
    IndexSampleResult SampleIndices(int64_t batch_size, const torch::Tensor& valid_indices_1d, float beta) override
    {
        ANET_PROFILE_FUNC();

        int64_t valid_count = valid_indices_1d.size(0);
        auto rand_idx = torch::randint(0, valid_count, { batch_size }, gen_, opt_long_);
        auto indices = valid_indices_1d.index_select(0, rand_idx);
        auto ones = torch::ones({ batch_size }, opt_float_);



        return { indices, ones / valid_count, ones, torch::Tensor() };
    }
private:
    torch::Generator gen_;
    torch::TensorOptions opt_long_;
    torch::TensorOptions opt_float_;
};

class UniqueUniformSampler final : public ReplayExperienceSampler {
public:
    explicit UniqueUniformSampler(anet::RandomGenerator& random)
        : gen_(random.GetTorchGenerator(torch::kCPU))
        , opt_long_(torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU))
        , opt_float_(torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
    {
    }
    torch::Tensor SampleWindowLengths(const torch::Tensor& limits) override { return DrawWindowLengths(limits, gen_); }
    IndexSampleResult SampleIndices(int64_t batch_size, const torch::Tensor& valid_indices_1d, float) override
    {
        ANET_PROFILE_FUNC();

        const int64_t valid_count = valid_indices_1d.size(0);
        torch::Tensor positions;
        if (batch_size == valid_count) {
            positions = torch::arange(valid_count, opt_long_);
        } else {
            std::set<int64_t> selected;
            std::vector<int64_t> selected_in_draw_order;
            selected_in_draw_order.reserve(static_cast<size_t>(batch_size));
            while (static_cast<int64_t>(selected.size()) < batch_size) {
                const int64_t needed = batch_size - static_cast<int64_t>(selected.size());
                const auto draws = torch::randint(0, valid_count, { needed }, gen_, opt_long_);
                const auto acc = draws.accessor<int64_t, 1>();
                for (int64_t i = 0; i < draws.size(0); ++i) {
                    if (selected.insert(acc[i]).second) selected_in_draw_order.push_back(acc[i]);
                }
            }
            positions = torch::tensor(selected_in_draw_order, opt_long_);
        }

        const auto indices = valid_indices_1d.index_select(0, positions);
        const auto ones = torch::ones({ batch_size }, opt_float_);
        return { indices, ones / valid_count, ones, torch::Tensor() };
    }
private:
    torch::Generator gen_;
    torch::TensorOptions opt_long_;
    torch::TensorOptions opt_float_;
};

void anet::rl::FillActorLearnerComparison(
    const std::vector<std::pair<float, float>>& pairs, ReplayPriorityUpdateResult* result)
{
    result->actor_learner_pair_count = static_cast<int64_t>(pairs.size());
    if (pairs.empty()) return;

    // 倍率統計は除算と対数が定義できる正値ペアだけを対象にする。
    std::vector<float> ratios;
    double log_sum = 0.0;
    for (const auto& [actor, learner] : pairs) {
        if (actor > 0.0f && learner > 0.0f) {
            ratios.push_back(actor / learner);
            log_sum += std::log(actor / learner);
        }
    }
    result->actor_learner_positive_pair_ratio =
        static_cast<float>(ratios.size()) / static_cast<float>(pairs.size());
    if (!ratios.empty()) {
        // 偶数件では中央2値を平均し、倍率の外れ値に強い代表値を作る。
        std::sort(ratios.begin(), ratios.end());
        const size_t mid = ratios.size() / 2;
        result->actor_learner_ratio_median = ratios.size() % 2 == 0
            ? (ratios[mid - 1] + ratios[mid]) * 0.5f
            : ratios[mid];
        result->actor_learner_log_ratio_mean = static_cast<float>(log_sum / ratios.size());
    }

    if (pairs.size() < 2) return;
    // 同値には占有順位の平均を割り当て、tieを含む通常のSpearman順位相関にする。
    auto make_ranks = [](const std::vector<float>& values) {
        std::vector<size_t> order(values.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return values[a] < values[b]; });
        std::vector<double> ranks(values.size());
        for (size_t i = 0; i < order.size();) {
            size_t j = i + 1;
            while (j < order.size() && values[order[j]] == values[order[i]]) ++j;
            const double rank = (static_cast<double>(i) + static_cast<double>(j - 1)) * 0.5;
            for (size_t k = i; k < j; ++k) ranks[order[k]] = rank;
            i = j;
        }
        return ranks;
    };
    std::vector<float> actor;
    std::vector<float> learner;
    actor.reserve(pairs.size());
    learner.reserve(pairs.size());
    for (const auto& pair : pairs) {
        actor.push_back(pair.first);
        learner.push_back(pair.second);
    }
    const auto actor_ranks = make_ranks(actor);
    const auto learner_ranks = make_ranks(learner);
    const double actor_mean = std::accumulate(actor_ranks.begin(), actor_ranks.end(), 0.0) / actor_ranks.size();
    const double learner_mean = std::accumulate(learner_ranks.begin(), learner_ranks.end(), 0.0) / learner_ranks.size();
    double covariance = 0.0;
    double actor_variance = 0.0;
    double learner_variance = 0.0;
    for (size_t i = 0; i < actor_ranks.size(); ++i) {
        const double actor_delta = actor_ranks[i] - actor_mean;
        const double learner_delta = learner_ranks[i] - learner_mean;
        covariance += actor_delta * learner_delta;
        actor_variance += actor_delta * actor_delta;
        learner_variance += learner_delta * learner_delta;
    }
    // 片側が全tieなら順位の分散がなく相関を定義できないためNaNを維持する。
    if (actor_variance == 0.0 || learner_variance == 0.0) return;
    result->actor_learner_spearman = static_cast<float>(
        covariance / std::sqrt(actor_variance * learner_variance));
}

class PrioritizedSampler : public ReplayExperienceSampler, public ReplayPriorityStore, public anet::RandomHolder {
public:
    PrioritizedSampler(int64_t capacity, const ReplayPerConfig& config, std::optional<anet::seed_t> seed)
        : anet::RandomHolder(seed)
        , tree_(capacity)
        , sources_(static_cast<size_t>(capacity), ReplayPrioritySource::NONE)
        , alpha_(config.alpha)
        , norm_mode_(config.is_weight_norm_mode)
        , gen_(rnd_->GetTorchGenerator(torch::kCPU))
        , opt_long_(torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU))
        , opt_float_(torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
        , max_prio_(1.0f)
    {
    }
    torch::Tensor SampleWindowLengths(const torch::Tensor& limits) override { return DrawWindowLengths(limits, gen_); }
    IndexSampleResult SampleIndices(int64_t batch_size, const torch::Tensor& valid_indices_1d, float beta) override
    {
        ANET_PROFILE_FUNC();

        int64_t valid_count = valid_indices_1d.size(0);
        const int64_t* valid_ptr = valid_indices_1d.data_ptr<int64_t>();

        std::vector<int64_t> sampled_indices(batch_size);
        std::vector<float> sampled_probs(batch_size);
        std::vector<float> sampled_weights(batch_size);
        std::vector<int8_t> sampled_sources(batch_size);

        const double total_prio = tree_.GetTotalPriority();

        int64_t b = 0;
        int max_attempts = batch_size * 10;
        int attempts = 0;

        // valid_indices_1d は昇順ソートが保証されているため、std::binary_search による O(1)~O(log V) 判定が可能
        while (b < batch_size && attempts < max_attempts) {
            attempts++;
            const double r = static_cast<double>(torch::rand({ 1 }, gen_, opt_float_).item<float>()) * total_prio;
            int64_t idx = tree_.Retrieve(r);

            bool is_valid = std::binary_search(valid_ptr, valid_ptr + valid_count, idx);
            if (is_valid) {
                const double p = tree_.GetPriority(idx);
                if (p <= 0.0) continue; // 安全装置

                sampled_indices[b] = idx;
                const double prob = p / total_prio;
                sampled_probs[b] = static_cast<float>(prob);

                const double weight = std::pow(static_cast<double>(valid_count) * prob, -static_cast<double>(beta));
                sampled_weights[b] = static_cast<float>(weight);
                sampled_sources[b] = static_cast<int8_t>(sources_[static_cast<size_t>(idx)]);
                b++;
            }
        }

        // フェイルセーフ（滅多に起きないが、ツリーが空に近い極初期など）
        if (b < batch_size) {
            LOG::warn_once() << "PER Rejection Sampling failed to fill batch. Falling back to uniform. filled=" << b
                << " requested=" << batch_size << " valid_count=" << valid_count
                << ". Further occurrences in this Run will not be reported.";
            auto rand_idx = torch::randint(0, valid_count, { batch_size - b }, gen_, opt_long_);
            auto rand_acc = rand_idx.accessor<int64_t, 1>();
            for (int64_t i = 0; i < batch_size - b; ++i) {
                int64_t idx = valid_ptr[rand_acc[i]];
                sampled_indices[b + i] = idx;
                sampled_probs[b + i] = 1.0f / valid_count;
                sampled_weights[b + i] = 1.0f;
                sampled_sources[b + i] = static_cast<int8_t>(sources_[static_cast<size_t>(idx)]);
            }
        }

        auto idx_device = valid_indices_1d.device();
        auto indices_t = torch::tensor(sampled_indices, opt_long_).to(idx_device);
        auto probs_t = torch::tensor(sampled_probs, opt_float_).to(idx_device);
        auto weights_t = torch::tensor(sampled_weights, opt_float_).to(idx_device);
        auto source_t = torch::tensor(sampled_sources, torch::TensorOptions().dtype(torch::kInt8).device(torch::kCPU));

        // 不足を補った行も含め、この抽選で返す行だけで分母を決める。
        if (norm_mode_ == ReplayImportanceWeightNormMode::MEAN) {
            weights_t /= weights_t.mean(torch::kDouble);
        } else if (norm_mode_ == ReplayImportanceWeightNormMode::MAX) {
            weights_t /= weights_t.max();
        }

        return { indices_t, probs_t, weights_t, source_t };
    }
public:
    void InvalidateSlot(int64_t flat_slot_index) override
    {
        UpdateTreePriority(flat_slot_index, 0.0f, ReplayPrioritySource::NONE);
    }

    void SetRawInitialPriority(
        int64_t flat_slot_index, float raw_priority, ReplayPrioritySource source) override
    {
        UpdateTreePriority(flat_slot_index, std::pow(raw_priority, alpha_), source);
    }

    void SetMaxInitialPriority(int64_t flat_slot_index) override
    {
        UpdateTreePriority(flat_slot_index, max_prio_, ReplayPrioritySource::MAX_INITIAL);
    }

    ReplayPriorityUpdateResult ApplyLearnerPriorities(
        const std::vector<int64_t>& flat_slot_indices,
        const std::vector<float>& raw_priorities) override
    {
        ANET_PROFILE_FUNC();
        ReplayPriorityUpdateResult result;
        std::vector<std::pair<float, float>> actor_pairs;
        actor_pairs.reserve(flat_slot_indices.size());

        for (size_t i = 0; i < flat_slot_indices.size(); ++i) {
            const int64_t index = flat_slot_indices[i];
            const float adjusted = std::pow(raw_priorities[i], alpha_);
            if (sources_[static_cast<size_t>(index)] == ReplayPrioritySource::ACTOR_INITIAL) {
                actor_pairs.emplace_back(static_cast<float>(tree_.GetPriority(index)), adjusted);
            }
            UpdateTreePriority(index, adjusted, ReplayPrioritySource::LEARNER_UPDATED);
            max_prio_ = std::max(max_prio_, adjusted);
            ++result.applied_count;
        }

        FillActorLearnerComparison(actor_pairs, &result);
        return result;
    }
public:
    std::optional<float> GetScalar(const std::string& key) const override
    {
        if (key == ReplayBuffer::PER_TOTAL) return static_cast<float>(tree_.GetTotalPriority());
        const double total = tree_.GetTotalPriority();
        if (total <= 0.0) return std::numeric_limits<float>::quiet_NaN();
        if (key == ReplayBuffer::PER_INITIAL_MASS_RATIO) {
            const double mass = source_mass_[1] + source_mass_[2] + source_mass_[3];
            return static_cast<float>(std::clamp(mass, 0.0, total) / total);
        }
        if (key == ReplayBuffer::PER_FIXED_INITIAL_MASS_RATIO) return SourceMassRatio(ReplayPrioritySource::FIXED_INITIAL, total);
        if (key == ReplayBuffer::PER_MAX_INITIAL_MASS_RATIO) return SourceMassRatio(ReplayPrioritySource::MAX_INITIAL, total);
        if (key == ReplayBuffer::PER_ACTOR_INITIAL_MASS_RATIO) return SourceMassRatio(ReplayPrioritySource::ACTOR_INITIAL, total);
        return std::nullopt;
    }
public:
    std::optional<torch::Tensor> GetPriorityTensor(int64_t index) const override
    {
        if (index < 0 || index >= tree_.Capacity()) return std::nullopt;
        return torch::tensor(static_cast<float>(tree_.GetPriority(index)), opt_float_);
    }
    torch::Tensor GatherPriorityRows(const torch::Tensor& indices) const override
    {
        ANET_PROFILE_FUNC();

        auto indices_cpu = indices.to(torch::kCPU).contiguous();
        auto acc = indices_cpu.accessor<int64_t, 1>();
        std::vector<float> priorities(static_cast<size_t>(indices_cpu.size(0)));
        for (int64_t i = 0; i < indices_cpu.size(0); ++i) {
            priorities[static_cast<size_t>(i)] = static_cast<float>(tree_.GetPriority(acc[i]));
        }
        return torch::tensor(priorities, opt_float_).reshape({ indices_cpu.size(0), 1 });
    }
private:
    float SourceMassRatio(ReplayPrioritySource source, double total) const
    {
        return static_cast<float>(std::clamp(source_mass_[static_cast<size_t>(source)], 0.0, total) / total);
    }
private:
    void UpdateTreePriority(int64_t index, float adjusted_priority, ReplayPrioritySource source)
    {
        const size_t slot = static_cast<size_t>(index);
        const double old_priority = tree_.GetPriority(index);
        source_mass_[static_cast<size_t>(sources_[slot])] -= old_priority;

        tree_.Update(index, static_cast<double>(adjusted_priority));
        sources_[slot] = source;
        source_mass_[static_cast<size_t>(source)] += static_cast<double>(adjusted_priority);
    }
private:
    SumTree<double> tree_;
    std::vector<ReplayPrioritySource> sources_;
    std::array<double, 5> source_mass_{};
    const float alpha_;
    const ReplayImportanceWeightNormMode norm_mode_;
    const torch::Generator gen_;
    const torch::TensorOptions opt_long_;
    const torch::TensorOptions opt_float_;
    float max_prio_;
};


// ======================================================
// Extractor (具象クラス)
// ======================================================

class DefaultSampleExtractor : public ExperienceSampleExtractor {
public:
    explicit DefaultSampleExtractor(const ReplayBufferConfig& config)
        : series_ranges_(config.series_ranges), reward_component_count_(config.reward_component_count),
          needs_return_recompute_(config.needs_return_recompute), window_rule_(config.window_rule),
          needs_any_return_recompute_(std::ranges::any_of(needs_return_recompute_, [](bool value) { return value; })), n_step_(config.n_step)
    {
        if (needs_return_recompute_.size() != static_cast<size_t>(reward_component_count_))
            ANET_SYSTEM_ERROR("Replay needs_return_recompute count=" << needs_return_recompute_.size()
                << "; expected " << reward_component_count_ << " entries (reward_component_count).");
        if (needs_any_return_recompute_ && config.muzero.unroll_steps != 0)
            ANET_SYSTEM_ERROR("Scheduled return extraction: " << config.full_keys.GetFullKey("muzero.unroll_steps")
                << "=" << config.muzero.unroll_steps << " expected=0");
    }
    void ExtractSamples(ExperienceSamples& out, const ReplayExperienceStorage& storage, const IndexSampleResult& idx_result,
        int unroll_steps, ReplayExperienceSampler& sampler, std::span<const float> gammas) const override
    {
        if (gammas.size() != static_cast<size_t>(reward_component_count_))
            ANET_SYSTEM_ERROR("Replay sample gammas count=" << gammas.size() << "; expected " << reward_component_count_ << ".");
        ANET_PROFILE_FUNC();

        ANET_PROFILE_SCOPE(prepare);

        int64_t B = idx_result.flat_slot_indices.size(0);
        auto indices_acc = idx_result.flat_slot_indices.accessor<int64_t, 1>();

        int64_t cap = storage.GetTargetReturns().size(1); // capacity_per_env

        // 再利用される出力に、前回の窓を残さない。無効時はRNGを消費しない。
        out.window = {};
        out.sampled_rewards = torch::Tensor();
        out.sampled_window_rewards = torch::Tensor();
        out.needs_return_recompute = torch::Tensor();
        std::vector<float> sampled_rewards, sampled_window_rewards;
        std::vector<uint8_t> truncated_flags;
        // schedule γだけ抽選時のstep報酬snapshotを確保し、定数γの保存済み収益経路は保つ。
        if (needs_any_return_recompute_) {
            sampled_rewards.resize(B * n_step_ * reward_component_count_, 0.0f);
            if (window_rule_) sampled_window_rewards.resize(B * window_rule_->GetLimit(), 0.0f);
        }
        std::vector<float> window_returns;
        std::vector<uint8_t> window_terminals, window_truncated;
        if (window_rule_) {
            // 各起点の次の判断境界までを調べ、[1, 上限] から窓長を一様抽選する。
            out.window.max_lengths = torch::empty({ B }, torch::kInt64);
            auto limits = out.window.max_lengths.accessor<int64_t, 1>();
            for (int64_t b = 0; b < B; ++b) {
                limits[b] = window_rule_->GetMaxLength(storage, indices_acc[b] / cap, indices_acc[b] % cap);
                if (limits[b] < 1 || limits[b] > window_rule_->GetLimit()) {
                    ANET_SYSTEM_ERROR("Invalid window length: row=" << b << " value=" << limits[b]
                        << " expected [1," << window_rule_->GetLimit() << "]");
                }
            }
            out.window.lengths = sampler.SampleWindowLengths(out.window.max_lengths);
            window_returns.reserve(B);
            window_terminals.reserve(B);
            window_truncated.reserve(B);
        }

        // 次元スカラー化のフラグ (DQNのような1ステップ構成の場合は時間次元をSqueezeする)
        int unroll_len = (unroll_steps > 0) ? unroll_steps : 1;
        bool squeeze_unroll = (unroll_steps == 0);
        // テンソル構築用の配列
        std::vector<torch::Tensor> batch_returns, batch_terminals, batch_actual_n;
        // 現在、n-step 後、判断窓の末尾の順で、基準点をバッチ単位に並べる。
        std::vector<LaneTimeIndex> bases(B * (window_rule_ ? 3 : 2));
        std::vector<LaneTimeIndex> unroll_rows;
        unroll_rows.reserve(B * unroll_len);
        // n-step出力はサンプルへそのまま返す。frame stackの境界には履歴開始だけを使う。
        auto terminals_tensor = storage.GetTerminals();
        auto actual_n_steps_tensor = storage.GetActualNSteps();
        auto actual_n_steps_acc = actual_n_steps_tensor.accessor<int64_t, 2>();

        /// @todo [Performance] 現在はバッチサイズ(B)回数分のループで C++ 側からスライスと torch::stack を行っている。
        /// GPU上でストレージを持つ場合、Pythonの `tensor[batch_indices, time_indices]` のように
        /// 高度なインデックス演算 (Advanced Indexing) を用いてベクトル化された一括抽出にリファクタリングすることで更なる学習FPSの向上が見込める

        ANET_PROFILE_SCOPE_NEXT(extract);
        // windowの抽選結果はこの抽出中はCPU int64のまま。rowごとのselect/itemを省く。
        const auto* window_lengths = window_rule_ ? out.window.lengths.const_data_ptr<int64_t>() : nullptr;
        const auto* window_max_lengths = window_rule_ ? out.window.max_lengths.const_data_ptr<int64_t>() : nullptr;
        for (int64_t b = 0; b < B; ++b) {
            int64_t idx1d = indices_acc[b];
            int64_t env_idx = idx1d / cap;
            int64_t time_idx = idx1d % cap;
            int64_t actual_n = actual_n_steps_acc[env_idx][time_idx];
            // ringが上書きされる前に行ごとの報酬と長さを確保し、prefetch消費時に読み直さない。
            if (needs_any_return_recompute_) {
                ANET_CHECK_MSG(actual_n > 0 && actual_n <= n_step_, "Invalid sampled return length: row=" << b << " lane=" << env_idx << " slot=" << time_idx << " value=" << actual_n << " expected [1," << n_step_ << "]");
                for (int64_t offset = 0; offset < actual_n; ++offset) {
                    for (int component = 0; component < reward_component_count_; ++component)
                        sampled_rewards[(b * n_step_ + offset) * reward_component_count_ + component]
                            = storage.GetStepReward(env_idx, (time_idx + offset) % cap, component);
                }
            }

            // 未来方向 (Unroll) のスライス抽出 ---
            const auto base_time = storage.GetTimeForSlot(env_idx, time_idx);
            for (int offset = 0; offset < unroll_len; ++offset)
                unroll_rows.push_back({.lane = env_idx, .time = base_time + offset});
            batch_returns.push_back(RingSlice(storage.GetTargetReturns(), env_idx, time_idx, unroll_len, cap, squeeze_unroll));
            batch_terminals.push_back(RingSlice(terminals_tensor, env_idx, time_idx, unroll_len, cap, squeeze_unroll));
            batch_actual_n.push_back(actual_n_steps_tensor[env_idx][time_idx]);
            truncated_flags.push_back((storage.GetStepFlags(env_idx, (time_idx + actual_n - 1) % cap)
                & ReplayExperienceStorage::kTruncated) != 0);

            // 現在と n-step 先を基準点にして、観測はループの後でまとめて取り出す。
            bases[b] = {.lane = env_idx, .time = base_time};
            bases[B + b] = {.lane = env_idx, .time = base_time + actual_n};

            if (window_rule_) {
                const auto length = window_lengths[b];
                if (length < 1 || length > window_max_lengths[b]) {
                    ANET_SYSTEM_ERROR("Invalid sampled window length: row=" << b << " value=" << length);
                }
                float value = 0.0f;
                float discount = 1.0f;
                uint8_t flags = 0;
                for (int64_t offset = 0; offset < length; ++offset) {
                    const auto slot = (time_idx + offset) % cap;
                    flags = storage.GetStepFlags(env_idx, slot);
                    if ((flags & ReplayExperienceStorage::kDummy)
                        || (offset + 1 < length && (flags & (ReplayExperienceStorage::kDone | ReplayExperienceStorage::kTruncated)))) {
                        ANET_SYSTEM_ERROR("Invalid window boundary: lane=" << env_idx << " slot=" << slot
                            << " expected no dummy or episode end before window end");
                    }
                    value += discount * storage.GetStepReward(env_idx, slot);
                    discount *= gammas.front();
                    // TempoRL窓も同じ抽選時点の列を保持し、消費側γで窓収益を確定できるようにする。
                    if (needs_any_return_recompute_) sampled_window_rewards[b * window_rule_->GetLimit() + offset] = storage.GetStepReward(env_idx, slot);
                }
                window_returns.push_back(value);
                window_terminals.push_back((flags & ReplayExperienceStorage::kDone) != 0);
                window_truncated.push_back((flags & ReplayExperienceStorage::kTruncated) != 0);
                bases[2 * B + b] = {.lane = env_idx, .time = base_time + length};
            }
        }

        ANET_PROFILE_SCOPE_NEXT(stack);
        // バッチスタック
        const auto group_unroll = [squeeze_unroll, B, unroll_len](const torch::Tensor& value) {
            if (squeeze_unroll) return value;
            auto shape = value.sizes().vec();
            shape.front() = unroll_len;
            shape.insert(shape.begin(), B);
            return value.reshape(shape);
        };
        out.actions = group_unroll(storage.GatherActions(unroll_rows));
        out.target_returns = torch::stack(batch_returns, 0);
        out.next_state.terminals = torch::stack(batch_terminals, 0);
        out.n_steps = torch::stack(batch_actual_n, 0);
        out.next_state.truncated = torch::tensor(truncated_flags, torch::kUInt8).to(out.n_steps.device()).to(torch::kBool);

        const auto observations = storage.TakeObservations(bases, series_ranges_);
        out.obs = {};
        out.next_state.next_obs = {};
        out.window.next_obs = {};
        for (const auto& [key, values] : observations) {
            out.obs.Set(key, values.narrow(0, 0, B));
            out.next_state.next_obs.Set(key, values.narrow(0, B, B));
            if (window_rule_) out.window.next_obs.Set(key, values.narrow(0, 2 * B, B));
        }
        if (window_rule_) {
            const auto options = out.target_returns.options();
            out.window.returns = torch::tensor(window_returns, options);
            out.window.terminals = torch::tensor(window_terminals, options.dtype(torch::kUInt8)).to(torch::kBool);
            out.window.truncated = torch::tensor(window_truncated, options.dtype(torch::kUInt8)).to(torch::kBool);
            out.window.lengths = out.window.lengths.to(options.device());
            out.window.max_lengths = out.window.max_lengths.to(options.device());
        }
        out.info = {};
        for (const auto& [key, value] : storage.GatherInfo(unroll_rows)) out.info.Set(key, group_unroll(value));
        storage.SampleEpisodeDiscountedReturns(out.info, idx_result.flat_slot_indices, unroll_steps);

        // snapshotをバッチ所有のTensorへ移し、抽出時γで一度確定する。
        // prefetchはこの列を運び、消費側Sampleが返す時点のγで再確定する（D20）。
        if (needs_any_return_recompute_) {
            const auto reward_shape = reward_component_count_ == 1 ? std::vector<int64_t>{B, n_step_}
                : std::vector<int64_t>{B, n_step_, reward_component_count_};
            out.sampled_rewards = torch::tensor(sampled_rewards).view(reward_shape).to(out.target_returns.device());
            if (reward_component_count_ > 1) {
                std::vector<uint8_t> flags(needs_return_recompute_.begin(), needs_return_recompute_.end());
                out.needs_return_recompute = torch::tensor(flags, torch::kUInt8).to(out.target_returns.device()).to(torch::kBool);
            }
            if (window_rule_) out.sampled_window_rewards = torch::tensor(sampled_window_rewards).view({B, window_rule_->GetLimit()}).to(out.target_returns.device());
            out.FinalizeReturns(gammas);
        }

        // --- PER等のメタデータ引き継ぎ ---
        out.is_weights = idx_result.is_weights;
        out.per_priority_sources = idx_result.per_priority_sources;
    }
private:
    std::vector<SeriesRange> series_ranges_;
    int reward_component_count_;
    std::vector<bool> needs_return_recompute_;
    std::shared_ptr<const SampleWindowRule> window_rule_;
    bool needs_any_return_recompute_;
    int n_step_;
};


// ======================================================
// DefaultReplayBuffer ( Facade )
// ======================================================

DefaultReplayBuffer::DefaultReplayBuffer(
    const ReplayBufferConfig& config, const EnvSpec& env_spec, int64_t num_envs,
    std::unique_ptr<ExperienceQueueController> queue_controller,
    std::unique_ptr<ReplayExperienceBuilder> builder,
    std::shared_ptr<ReplayExperienceSampler> sampler,
    std::shared_ptr<ReplayPriorityStore> priority_store,
    std::shared_ptr<ExperienceSampleExtractor> extractor,
    std::unique_ptr<InitialPriorityCompleter> initial_priority_completer,
    torch::Device device, bool pin_memory)
    : config_(config)
    , sample_obs_specs_(MakeSeriesSpecs(env_spec.state_spec.obs_spec,
        MakeActionSeriesSpecs(env_spec.action_spec), config.series_ranges))
    , num_envs_(num_envs)
    , queue_controller_(std::move(queue_controller))
    , builder_(std::move(builder))
    , sampler_(sampler)
    , priority_store_(std::move(priority_store))
    , extractor_(extractor)
    , initial_priority_completer_(std::move(initial_priority_completer))
{
    if (config_.reward_component_count < 1 || (config_.reward_component_count > 1 && config_.window_rule))
        ANET_SYSTEM_ERROR("Invalid Replay reward_component_count=" << config_.reward_component_count
            << " window_rule=" << static_cast<bool>(config_.window_rule) << "; expected count >= 1 and no window rule for multiple components.");
    history_lookback_ = GetSeriesLookback(config_.series_ranges);
    capacity_per_env_ = config_.capacity / num_envs_;
    sample_n_step_ = std::max(config_.n_step, config_.window_rule ? config_.window_rule->GetLimit() : 1);
    actual_capacity_ = capacity_per_env_ * num_envs_;
    queues_.resize(num_envs_);
    lane_expects_episode_start_.assign(static_cast<size_t>(num_envs_), true);
    generations_.assign(static_cast<size_t>(actual_capacity_), 0);

    // PERではpriority storeとcompletion Moduleを対で構築し、uniformではどちらも持たない。
    if (static_cast<bool>(priority_store_) != static_cast<bool>(initial_priority_completer_)) {
        ANET_SYSTEM_ERROR("ReplayPriorityStore and InitialPriorityCompleter must be configured together.");
    }

    storage_ = std::make_unique<ReplayExperienceStorage>(num_envs_, capacity_per_env_, env_spec, config_, device, pin_memory);
    index_manager_ = std::make_unique<ValidIndexManager>(num_envs_, capacity_per_env_);
    sampled_once_.assign(static_cast<size_t>(num_envs_ * capacity_per_env_), 0);
}

void DefaultReplayBuffer::Push(const BatchExperience& batch, std::span<const float> gammas)
{
    ANET_PROFILE_FUNC();

    std::unique_lock<std::shared_mutex> storage_lock(storage_mutex_);
    if (gammas.size() != static_cast<size_t>(config_.reward_component_count))
        ANET_SYSTEM_ERROR("Replay Push gammas count=" << gammas.size() << "; expected " << config_.reward_component_count << ".");
    const auto require_shape = [](const char* name, const torch::Tensor& column, torch::IntArrayRef shape) {
        ANET_CHECK_MSG(column.sizes() == shape,
            "Invalid Replay " << name << " shape=" << column.sizes() << "; expected " << shape);
    };
    const auto columns = int64_t{config_.reward_component_count} + config_.episode_only_reward_count;
    const std::array<int64_t, 2> shape{num_envs_, columns};
    require_shape("reward", batch.reward, torch::IntArrayRef(shape).slice(0, columns == 1 ? 1 : 2));
    require_shape("episode_start", batch.state.episode_start, {num_envs_});
    require_shape("done", batch.next_state.done, {num_envs_});
    require_shape("truncated", batch.next_state.truncated, {num_envs_});
    // CPU で使う値は lane ごとに同期せず、列ごとにまとめて読み戻す。
    const auto rewards = config_.reward_component_count == 1
        ? batch.reward.to(torch::kCPU, torch::kFloat32).contiguous() : batch.reward.to(torch::kCPU).contiguous();
    const auto episode_starts = batch.state.episode_start.to(torch::kCPU, torch::kBool).contiguous();
    const auto done = batch.next_state.done.to(torch::kCPU, torch::kBool).contiguous();
    const auto* component_reward_values = rewards.const_data_ptr<float>();
    const auto* start_flags = episode_starts.const_data_ptr<bool>();
    const auto* done_flags = done.const_data_ptr<bool>();

    // 無効な行は継ぎ目の検査にも書き込みにも使わない。lane 番号は維持する。
    const auto rows = batch.state.ReadActiveRows();
    if (rows && rows->size(0) != num_envs_) {
        ANET_SYSTEM_ERROR("ReplayBuffer::Push BatchState::active rows=" << rows->size(0) << " expected " << num_envs_);
    }
    const auto active = rows ? rows->contiguous() : torch::Tensor();
    const auto* flags = rows ? active.const_data_ptr<bool>() : nullptr;
    for (int64_t b = 0; b < num_envs_; ++b) {
        if (flags && !flags[b]) continue;
        const bool actual = start_flags[b];
        const bool expected = lane_expects_episode_start_[static_cast<size_t>(b)];
        if (actual != expected) {
            ANET_SYSTEM_ERROR("ReplayBuffer::Push episode_start mismatch. lane=" << b
                << " logical_index=" << index_manager_->GetWriteCursor(b)
                << " expected=" << expected << " actual=" << actual);
        }
    }

    // 事前に action の info を取得しておく
    anet::TensorDict action_info = batch.action->GetInfo();
    const auto decision = action_info.Get(BatchActionInfo::kKeyDecision);
    if (decision && (decision->scalar_type() != torch::kBool || decision->dim() != 1 || decision->size(0) != num_envs_)) {
        ANET_SYSTEM_ERROR("Invalid decision: expected bool tensor with shape [" << num_envs_ << "]");
    }
    // 判断の旗は Actor が device 上で作る。lane ごとに item() で読む・保存先へ copy_ すると lane 数だけ
    // device との同期が起きるので、書き込みの前に一度だけ CPU へ移し、info の値も保存先の device の版に差し替える。
    torch::Tensor decision_cpu;
    if (decision) {
        decision_cpu = decision->to(torch::kCPU).contiguous();
        action_info.Set(BatchActionInfo::kKeyDecision, decision_cpu.to(storage_->GetDevice()));
    }
    const bool* decision_flags = decision_cpu.defined() ? decision_cpu.data_ptr<bool>() : nullptr;
    const auto& replay_hint = batch.action->GetReplayInitialPriorityHint();
    torch::Tensor replay_hint_payload;
    if (replay_hint.has_value()) {
        ANET_PROFILE_SCOPE(replay_initial_priority_hint_cpu);
        replay_hint_payload = replay_hint->GetPayloadCpu();
        if (replay_hint_payload.size(0) != num_envs_) {
            ANET_SYSTEM_ERROR("ReplayInitialPriorityHint batch size mismatch. expected=" << num_envs_
                << " actual=" << replay_hint_payload.size(0));
        }
    }

    int64_t evicted_sampleable_count = 0;
    int64_t evicted_never_sampled_count = 0;

    // 無効な行を除き、系列に渡す順と後続のメタデータ更新順をそろえる。
    const auto truncated = batch.next_state.truncated.to(torch::kCPU).contiguous();
    const auto* truncated_flags = truncated.const_data_ptr<bool>();
    std::vector<int64_t> lanes, terminal_lanes;
    std::vector<uint8_t> starts;
    lanes.reserve(num_envs_);
    starts.reserve(num_envs_);
    for (int64_t lane = 0; lane < num_envs_; ++lane) {
        if (flags && !flags[lane]) continue;
        lanes.push_back(lane);
        starts.push_back(lane_expects_episode_start_[lane]);
        if (truncated_flags[lane]) terminal_lanes.push_back(lane);
    }
    if (lanes.empty()) {
        StoreLastEvictionStats(0, 0);
        InvalidateAccessorCacheForStorage();
        return;
    }

    const auto device = storage_->GetDevice();
    const auto selector = [&](const std::vector<int64_t>& ids) {
        if (ids.size() == num_envs_) return torch::Tensor();
        auto host = torch::empty({static_cast<int64_t>(ids.size())},
            torch::TensorOptions().dtype(torch::kLong).pinned_memory(device.is_cuda()));
        std::copy(ids.begin(), ids.end(), host.data_ptr<int64_t>());
        return host.to(device, true);
    };
    const auto select = [&](const auto& key, const torch::Tensor& values, const torch::Tensor& indices) {
        if (!values.defined() || values.dim() == 0 || values.size(0) != num_envs_ || values.layout() != torch::kStrided)
            ANET_SYSTEM_ERROR("Invalid Replay key=" << key << " shape=" << values.sizes()
                << " defined=" << values.defined() << "; expected strided rows=" << num_envs_);
        auto local = values.to(device);
        return indices.defined() ? local.index_select(0, indices) : local;
    };
    const auto select_columns = [&](const TensorDict& columns, const torch::Tensor& indices) {
        TensorDict result;
        for (const auto& [key, value] : columns) result.Set(key, select(key, value, indices));
        return result;
    };
    std::vector<int64_t> slots;
    TensorDict terminal_observations;
    {
        ANET_PROFILE_SCOPE(prepare_series_rows);
        const auto indices = selector(lanes);
        if (!terminal_lanes.empty())
            terminal_observations = select_columns(batch.next_state.obs, selector(terminal_lanes));
        slots = storage_->PushRows(lanes, select_columns(batch.state.obs, indices),
            select("action", batch.action->GetAction(), indices), select_columns(action_info, indices), starts,
            terminal_observations, terminal_lanes.size());
    }
    for (size_t row_index = 0; row_index < lanes.size(); ++row_index) {
        const auto b = lanes[row_index];
        const int64_t logical_time_idx = index_manager_->GetWriteCursor(b);
        const int64_t time_idx = slots[row_index];
        const int64_t flat_slot_index = b * capacity_per_env_ + time_idx;
        {
            std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
            RecordEvictionIfSampleable(b, time_idx, &evicted_sampleable_count, &evicted_never_sampled_count);
            sampled_once_[static_cast<size_t>(flat_slot_index)] = 0;
            OnSlotWritten(flat_slot_index);
            index_manager_->MarkWritten(b, time_idx);
            index_manager_->AdvanceWriteCursor(b); // カーソルを進める

        }

        // 正常なステップを先に Queue に入れる (タイムトラベル防止)
        QueueRecord rec;
        rec.time_idx = time_idx;
        rec.logical_time_idx = logical_time_idx;
        const auto* row = component_reward_values + b * columns;
        rec.reward = row[0];
        for (int component = 1; component < config_.reward_component_count; ++component)
            rec.extra_component_rewards.push_back(row[component]);
        rec.done = done_flags[b];
        rec.truncated = truncated_flags[b];
        // 追加列は保存だけに使い、n-step のキューへ入れない。
        storage_->RecordStep(b, time_idx, rec.reward, rec.done, rec.truncated, !decision_flags || decision_flags[b],
            std::span<const float>(row + 1, row + columns));
        if (rec.done || rec.truncated) {
            for (size_t i = 0; i < config_.episode_discounted_returns.size(); ++i) {
                const auto& field = config_.episode_discounted_returns[i];
                if (rec.done || field.include_truncated)
                    storage_->WriteEpisodeDiscountedReturns(b, time_idx, i, field.reward_column, gammas[field.gamma_component]);
            }
        }
        if (replay_hint.has_value()) {
            // 共通層では列を解釈せず、CPU化済みの1行をinline保持できる小配列へコピーする。
            auto payload = replay_hint_payload.accessor<float, 2>();
            ReplayInitialPriorityHintRow row;
            row.reserve(static_cast<size_t>(replay_hint_payload.size(1)));
            for (int64_t k = 0; k < replay_hint_payload.size(1); ++k) {
                row.push_back(payload[b][k]);
            }
            rec.replay_initial_priority_hint = std::move(row);
        }
        queues_[b].Push(rec);

        // Truncatedのパラドックス対策 (ダミーステップの挿入)
        if (truncated_flags[b]) {
            int64_t dummy_idx = (time_idx + 1) % capacity_per_env_;
            const int64_t dummy_logical_idx = index_manager_->GetWriteCursor(b);
            {
                std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
                RecordEvictionIfSampleable(b, dummy_idx, &evicted_sampleable_count, &evicted_never_sampled_count);
                sampled_once_[static_cast<size_t>(b * capacity_per_env_ + dummy_idx)] = 0;
                OnSlotWritten(b * capacity_per_env_ + dummy_idx);
                index_manager_->MarkDummy(b, dummy_idx);
                index_manager_->AdvanceWriteCursor(b); // ダミー書き込み分もカーソルを進める

            }

            QueueRecord dummy_rec;
            dummy_rec.time_idx = dummy_idx;
            dummy_rec.logical_time_idx = dummy_logical_idx;
            dummy_rec.reward = 0.0f;
            dummy_rec.done = true;
            dummy_rec.truncated = false;
            dummy_rec.is_dummy = true;
            queues_[b].Push(dummy_rec);
        }

        ProcessQueue(b, rec.replay_initial_priority_hint, rec.logical_time_idx, gammas);
        lane_expects_episode_start_[static_cast<size_t>(b)] = rec.done || rec.truncated;
    }

    // 全 lane の割引収益を書き終えてから、終端観測で履歴の末尾を進める。
    if (!terminal_lanes.empty()) storage_->PushTerminalRows(terminal_lanes, terminal_observations);
    StoreLastEvictionStats(evicted_sampleable_count, evicted_never_sampled_count);
    InvalidateAccessorCacheForStorage();
}

void ValidIndexManager::SetEpisodeRange(int64_t lane, int64_t length, int64_t history_margin, int64_t future_margin)
{
    // 最後の実遷移を ready にし、欠けたスタック履歴のぶんだけ先頭を抽選から除く。
    write_cursors_.at(lane) = length + future_margin;
    valid_cursors_.at(lane) = length;
    auto first = is_dummy_.begin() + lane * capacity_per_env_;
    std::fill(first, first + length, false);
    std::fill(first, first + std::min(length, history_margin), true);
}

EpisodeExperience ReplayExperienceStorage::ExportEpisode(int64_t lane, int64_t max_length) const
{
    ANET_PROFILE_FUNC();
    // 終端直後のダミーを除き、直近の開始位置と ring に残った長さで範囲を決める。
    ANET_CHECK_MSG(lane >= 0 && lane < num_envs_ && max_length > 0, "Invalid episode export lane=" << lane << " length=" << max_length);
    const int64_t end = series_.GetLatestTime(lane) + 1;
    ANET_CHECK_MSG(end > 0, "Cannot export empty lane " << lane);
    const bool dummy = (GetStepFlags(lane, (end - 1) % capacity_per_env_) & kDummy) != 0;
    const int64_t last = end - 1 - static_cast<int>(dummy);
    ANET_CHECK_MSG(last >= 0 && (GetStepFlags(lane, last % capacity_per_env_) & (kDone | kTruncated)), "Lane has no just-completed episode: " << lane);
    int64_t first = last;
    const auto oldest = std::max<int64_t>({0, end - capacity_per_env_, last - max_length + 1});
    while (first > oldest && !series_.IsHistoryStart({.lane = lane, .time = first})) --first;
    const int64_t count = last - first + 1;
    const auto indices = torch::arange(first, last + 1, torch::kInt64).remainder(capacity_per_env_).to(device_);
    const auto select = [&](const torch::Tensor& storage) { return storage[lane].index_select(0, indices); };
    std::vector<LaneTimeIndex> rows;
    rows.reserve(count);
    for (auto time = first; time <= last; ++time) rows.push_back({.lane = lane, .time = time});
    EpisodeExperience episode;
    episode.obs = GatherObservations(rows);
    if (dummy) {
        const std::array<LaneTimeIndex, 1> terminal{{{.lane = lane, .time = end - 1}}};
        for (const auto& [key, values] : GatherObservations(terminal))
            episode.truncation_next_obs.Set(key, values.select(0, 0));
    }
    episode.info = GatherInfo(rows);
    episode.actions = GatherActions(rows);
    episode.target_returns = select(target_returns_);
    episode.terminals = select(terminals_);
    episode.n_steps = select(actual_n_steps_);
    episode.starts_at_episode_start = series_.IsHistoryStart({.lane = lane, .time = first});
    episode.step_rewards = torch::empty({count, reward_component_count_}, torch::kFloat32);
    episode.step_flags = torch::empty({count}, torch::kUInt8);
    auto* rewards = episode.step_rewards.data_ptr<float>();
    auto* flags = episode.step_flags.data_ptr<uint8_t>();
    for (int64_t i = 0; i < count; ++i) {
        auto pos = (first + i) % capacity_per_env_;
        flags[i] = GetStepFlags(lane, pos);
        for (int c = 0; c < reward_component_count_; ++c)
            rewards[i * reward_component_count_ + c] = GetStepReward(lane, pos, c);
    }
    return episode;
}

void ReplayExperienceStorage::ReplaceEpisode(int64_t lane, const EpisodeExperience& episode, const TensorDict& extra_info)
{
    ANET_PROFILE_FUNC();
    // 全フィールドの行と型を検査してから既存の lane を上書きする。
    const auto count = episode.actions.size(0);
    const auto check_rows = [count](const torch::Tensor& value, const torch::Tensor& storage, const std::string& key) {
        ANET_CHECK_MSG(value.defined() && value.dim() > 0 && value.size(0) == count
            && (!storage.defined() || (value.scalar_type() == storage.scalar_type()
                && value.sizes().slice(1) == storage.sizes().slice(2))), "Incompatible episode field: " << key);
    };
    check_rows(episode.actions, {}, "actions");
    ANET_CHECK_MSG(count > 0 && count < capacity_per_env_ && episode.actions.scalar_type() == dummy_action_.scalar_type()
        && episode.actions.sizes().slice(1) == dummy_action_.sizes(), "Incompatible episode action rows");
    check_rows(episode.terminals, terminals_, "terminals");
    check_rows(episode.n_steps, actual_n_steps_, "n_steps");
    check_rows(episode.target_returns, target_returns_, "target_returns");
    ANET_CHECK_MSG(episode.step_rewards.scalar_type() == torch::kFloat32
        && episode.step_rewards.sizes() == torch::IntArrayRef({count, reward_component_count_}), "Invalid episode step_rewards");
    ANET_CHECK_MSG(episode.step_flags.scalar_type() == torch::kUInt8 && episode.step_flags.dim() == 1
        && episode.step_flags.numel() == count, "Invalid episode step_flags");
    const auto flags = episode.step_flags.to(torch::kCPU).contiguous();
    const auto rewards = episode.step_rewards.to(torch::kCPU).contiguous();
    const bool truncated = (flags.const_data_ptr<uint8_t>()[count - 1] & kTruncated) != 0;
    ANET_CHECK_MSG(!episode.obs.empty() && episode.obs.size() == frame_specs_.size(),
        "Incompatible episode observation keys");
    for (const auto& [key, values] : episode.obs) {
        const auto spec = frame_specs_.find(key);
        ANET_CHECK_MSG(spec != frame_specs_.end(), "Unknown episode observation: " << key);
        check_rows(values, {}, key);
        ANET_CHECK_MSG(values.scalar_type() == spec->second.dtype
            && values.sizes().slice(1) == torch::IntArrayRef(spec->second.shape), "Incompatible episode observation: " << key);
        if (truncated) {
            const auto next = episode.truncation_next_obs.Get(key);
            ANET_CHECK_MSG(next && next->scalar_type() == values.scalar_type() && next->sizes() == values.sizes().slice(1),
                "Invalid pre-reset observation: " << key);
        }
    }
    for (const auto& [key, values] : episode.info) {
        ANET_CHECK_MSG(!extra_info.Contains(key), "Duplicate episode info: " << key);
        check_rows(values, {}, key);
    }
    for (const auto& [key, values] : extra_info) check_rows(values, {}, key);

    // 終端の行は同じ lane に置き、info はゼロで埋める。欠けた列は置き場がゼロにする。
    RequireInfoColumns(episode.info, true);
    RequireInfoColumns(extra_info, true);
    TensorDict rows;
    for (const auto& [key, obs] : episode.obs) {
        const auto next = episode.truncation_next_obs.Get(key);
        auto values = obs.to(device_);
        const auto last_obs = next ? next->to(device_) : values[count - 1];
        rows.Set(key, torch::cat({values, last_obs.unsqueeze(0)}, 0));
    }
    rows.Set(kActionSeriesKey, torch::cat({episode.actions.to(device_), dummy_action_.unsqueeze(0)}, 0));
    const auto append_info = [&](const TensorDict& columns) {
        for (const auto& [key, values] : columns) {
            const auto on_device = values.to(device_);
            rows.Set(key, torch::cat({on_device, torch::zeros_like(on_device.narrow(0, 0, 1))}, 0));
        }
    };
    append_info(episode.info);
    append_info(extra_info);
    std::vector<uint8_t> starts(count + 1, 0);
    starts.front() = episode.starts_at_episode_start;
    AddInfoColumns(episode.info, true);
    AddInfoColumns(extra_info, true);
    series_.ReplaceLane(lane, rows, starts);
    target_returns_[lane].narrow(0, 0, count).copy_(episode.target_returns);
    terminals_[lane].narrow(0, 0, count).copy_(episode.terminals);
    actual_n_steps_[lane].narrow(0, 0, count).copy_(episode.n_steps);
    const auto offset = lane * capacity_per_env_;
    std::copy_n(flags.const_data_ptr<uint8_t>(), count, step_flags_.begin() + offset);
    for (int64_t i = 0; i < count; ++i)
        std::copy_n(rewards.const_data_ptr<float>() + i * reward_component_count_, reward_component_count_,
            step_rewards_.begin() + (offset + i) * reward_column_count_);
    step_flags_[offset + count] = kDummy;
}

EpisodeExperience DefaultReplayBuffer::ExportLastEpisode(int64_t lane, int64_t max_length) const
{
    std::shared_lock lock(storage_mutex_);
    return storage_->ExportEpisode(lane, max_length);
}

void DefaultReplayBuffer::ReplaceLane(int64_t lane, const EpisodeExperience& episode, const TensorDict& extra_info)
{
    ANET_CHECK_MSG(config_.episode_discounted_returns.empty(),
        "Cannot replace lane=" << lane << " with episode_discounted_returns; replacement has no discount.");
    std::unique_lock storage_lock(storage_mutex_);
    const auto count = episode.actions.size(0);
    ANET_CHECK_MSG(!priority_store_ && lane >= 0 && lane < num_envs_ && count > 0 && count + sample_n_step_ <= capacity_per_env_,
        "Invalid episode replacement: lane=" << lane << " length=" << count << " capacity=" << capacity_per_env_);
    storage_->ReplaceEpisode(lane, episode, extra_info);
    {
        std::lock_guard lock(metadata_mutex_);
        const auto offset = lane * capacity_per_env_;
        for (int64_t i = 0; i < count; ++i) OnSlotWritten(offset + i);
        std::fill_n(sampled_once_.begin() + offset, count, 0);
        index_manager_->SetEpisodeRange(lane, count, episode.starts_at_episode_start ? 0 : history_lookback_, sample_n_step_);
    }
    InvalidateAccessorCacheForStorage();
}

void DefaultReplayBuffer::MarkSampledOnce(const torch::Tensor& indices) const
{
    if (!indices.defined()) return;

    auto indices_cpu = indices.device().is_cpu() ? indices.contiguous() : indices.to(torch::kCPU).contiguous();
    auto acc = indices_cpu.accessor<int64_t, 1>();
    for (int64_t i = 0; i < indices_cpu.size(0); ++i) {
        const int64_t flat_idx = acc[i];
        if (flat_idx >= 0 && flat_idx < static_cast<int64_t>(sampled_once_.size())) {
            sampled_once_[static_cast<size_t>(flat_idx)] = 1;
        }
    }
}

void DefaultReplayBuffer::RecordEvictionIfSampleable(
    int64_t env_idx,
    int64_t time_idx,
    int64_t* evicted_sampleable_count,
    int64_t* evicted_never_sampled_count)
{
    if (!index_manager_->IsOverwritingReady(env_idx, time_idx, config_.muzero.unroll_steps, config_.n_step)) {
        return;
    }

    const int64_t flat_idx = env_idx * capacity_per_env_ + time_idx;
    ++(*evicted_sampleable_count);
    if (!sampled_once_[static_cast<size_t>(flat_idx)]) {
        ++(*evicted_never_sampled_count);
    }
}

void DefaultReplayBuffer::StoreLastEvictionStats(int64_t evicted_sampleable_count, int64_t evicted_never_sampled_count)
{
    std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
    last_evicted_sampleable_count_ = evicted_sampleable_count;
    last_evicted_never_sampled_count_ = evicted_never_sampled_count;
    last_evicted_never_sampled_ratio_ = evicted_sampleable_count > 0
        ? static_cast<float>(evicted_never_sampled_count) / static_cast<float>(evicted_sampleable_count)
        : std::numeric_limits<float>::quiet_NaN();
}

void DefaultReplayBuffer::ProcessQueue(
    int64_t env_idx,
    const std::optional<ReplayInitialPriorityHintRow>& current_hint,
    int64_t current_logical_idx, std::span<const float> gammas)
{
    ANET_PROFILE_FUNC();

    auto sequences = queue_controller_->ExtractSequences(queues_[env_idx]);

    int64_t valid_count = 0;
    std::vector<InitialPriorityCompleter::PendingEntry> completion_entries;
    if (initial_priority_completer_) completion_entries.reserve(sequences.size());

    for (const auto& seq : sequences) {
        // 念のため空チェック
        if (seq.empty()) continue;

        //ダミーステップ自身が起点(state)となっているシーケンスはStorageに登録しない
        if (seq[0].is_dummy) {
            ++valid_count;
            continue;
        }

        // Builderで割引報酬和を計算
        ReplayExperience exp = builder_->Build(seq, gammas);

        // 先頭の time_idx を取り出し、Storageを上書き(Update)
        int64_t time_idx = seq.front().time_idx;
        storage_->Update(env_idx, time_idx, exp);

        ++valid_count;
        if (initial_priority_completer_) {
            // ExperienceQueueで系列が確定したreal transitionから、priority完成に必要な小さい情報だけを移す。
            completion_entries.push_back(InitialPriorityCompleter::PendingEntry{
                .logical_time_idx = seq.front().logical_time_idx,
                .flat_slot_index = env_idx * capacity_per_env_ + time_idx,
                .target_return = exp.target_return,
                // discountを使うactor_approxだけγ^nを計算する。他方式では未使用なので0を保持する。
                .discount = config_.per.initial_priority.mode == ReplayInitialPriorityMode::ACTOR_APPROX
                    ? static_cast<float>(std::pow(gammas.front(), exp.actual_n_steps)) : 0.0f,
                .extra_component_returns = exp.extra_component_returns,
                .extra_component_discounts = {},
                .terminal = exp.terminal,
                .truncated = exp.truncated,
                .actual_n_steps = exp.actual_n_steps,
                .start_hint = seq.front().replay_initial_priority_hint,
            });
            if (config_.per.initial_priority.mode == ReplayInitialPriorityMode::ACTOR_APPROX) {
                for (size_t component = 1; component < gammas.size(); ++component)
                    completion_entries.back().extra_component_discounts.push_back(std::pow(gammas[component], exp.actual_n_steps));
            }
        }
    }

    if (valid_count == 0 && !initial_priority_completer_) return;

    // pending登録、sampleable化、priority/source適用を同じmetadata排他区間で公開する。
    std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
    if (initial_priority_completer_) {
        for (auto& entry : completion_entries) {
            initial_priority_completer_->Enqueue(env_idx, std::move(entry));
        }
    }
    // pendingを先に登録してから封印解除し、sampleableだがpriority未完成という状態を作らない。
    for (int64_t i = 0; i < valid_count; ++i) {
        index_manager_->MarkValid(env_idx);
    }
    if (initial_priority_completer_) {
        initial_priority_completer_->CompleteReady(
            env_idx, current_hint, current_logical_idx, *index_manager_, *priority_store_);
    }
}

int64_t DefaultReplayBuffer::OnSlotWritten(int64_t flat_slot_index)
{
    auto& generation = generations_[static_cast<size_t>(flat_slot_index)];
    if (generation == std::numeric_limits<int64_t>::max()) {
        ANET_SYSTEM_ERROR("Replay item generation overflow. flat_slot_index=" << flat_slot_index);
    }
    ++generation;
    if (priority_store_) priority_store_->InvalidateSlot(flat_slot_index);
    return generation;
}

int64_t DefaultReplayBuffer::EncodeReplayItemKey(int64_t flat_slot_index) const
{
    const int64_t generation = generations_[static_cast<size_t>(flat_slot_index)];
    return EncodeReplayItemKeyChecked(generation, flat_slot_index, actual_capacity_);
}

void DefaultReplayBuffer::Sample(ExperienceSamples& out_samples, int64_t minibatch_size, float beta, std::span<const float> gammas) const
{
    ANET_PROFILE_FUNC();

    ANET_PROFILE_SCOPE(storage_lock_wait);
    std::shared_lock<std::shared_mutex> storage_lock(storage_mutex_);
    ANET_PROFILE_SCOPE_END(storage_lock_wait);

    IndexSampleResult idx_result;

    ANET_PROFILE_SCOPE(metadata_lock_wait);
    std::unique_lock<std::mutex> metadata_lock(metadata_mutex_);
    ANET_PROFILE_SCOPE_END(metadata_lock_wait);

    ANET_PROFILE_SCOPE(valid_indices);
    auto valid_1d = index_manager_->GetValidIndices1D(history_lookback_, config_.muzero.unroll_steps, sample_n_step_);
    ANET_PROFILE_SCOPE_END(valid_indices);
    ANET_ASSERT_MSG(valid_1d.size(0) >= minibatch_size, "Not enough valid samples in ReplayBuffer. size=" << valid_1d.size(0) << " minibatch_size=" << minibatch_size);

    ANET_PROFILE_SCOPE(sample_indices);
    idx_result = sampler_->SampleIndices(minibatch_size, valid_1d, beta);
    ANET_PROFILE_SCOPE_END(sample_indices);
    MarkSampledOnce(idx_result.flat_slot_indices);
    metadata_lock.unlock();

    ANET_PROFILE_SCOPE(extract);
    extractor_->ExtractSamples(out_samples, *storage_, idx_result, config_.muzero.unroll_steps, *sampler_, gammas);
    out_samples.replay_index = torch::Tensor();
    auto flat_indices = idx_result.flat_slot_indices.to(torch::kCPU).contiguous();
    auto flat_acc = flat_indices.accessor<int64_t, 1>();
    std::vector<int64_t> item_keys(static_cast<size_t>(flat_indices.size(0)));
    for (int64_t i = 0; i < flat_indices.size(0); ++i) {
        item_keys[static_cast<size_t>(i)] = EncodeReplayItemKey(flat_acc[i]);
    }
    out_samples.replay_item_keys = torch::tensor(
        item_keys, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    ANET_PROFILE_SCOPE_END(extract);
}

bool DefaultReplayBuffer::SampleUniqueUniform(
    ExperienceSamples& out_samples, int64_t batch_size, anet::RandomGenerator& random, std::span<const float> gammas) const
{
    ANET_PROFILE_FUNC();
    ANET_ASSERT_MSG(batch_size >= 1, "SampleUniqueUniform requires batch_size >= 1. batch_size=" << batch_size);

    // 通常 Sample と同じ storage/metadata snapshot から sampleable index を得る
    std::shared_lock<std::shared_mutex> storage_lock(storage_mutex_);
    std::unique_lock<std::mutex> metadata_lock(metadata_mutex_);
    const auto valid_1d = index_manager_->GetValidIndices1D(
        history_lookback_, config_.muzero.unroll_steps, sample_n_step_);
    if (valid_1d.size(0) < batch_size) return false;

    // caller 所有 RNG で一様・非復元抽選し、priority や sampled-once 統計には触れない
    UniqueUniformSampler unique_uniform_sampler(random);
    const auto idx_result = unique_uniform_sampler.SampleIndices(batch_size, valid_1d, 0.0f);
    metadata_lock.unlock();

    ExperienceSamples samples;
    extractor_->ExtractSamples(samples, *storage_, idx_result, config_.muzero.unroll_steps, unique_uniform_sampler, gammas);
    const auto flat_indices = idx_result.flat_slot_indices.to(torch::kCPU).contiguous();
    const auto flat_acc = flat_indices.accessor<int64_t, 1>();
    std::vector<int64_t> item_keys(static_cast<size_t>(flat_indices.size(0)));
    for (int64_t i = 0; i < flat_indices.size(0); ++i) {
        item_keys[static_cast<size_t>(i)] = EncodeReplayItemKey(flat_acc[i]);
    }
    samples.replay_item_keys = torch::tensor(
        item_keys, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    out_samples = std::move(samples);
    return true;
}

SamplingHistoryProbeResult DefaultReplayBuffer::ProbeSamplingHistory(
    const SamplingHistoryProbeRequest& request, anet::RandomGenerator* random, std::span<const float> gammas) const
{
    ANET_PROFILE_FUNC();
    SamplingHistoryProbeResult result;
    for (const auto& [name, size] : {
        std::pair{ "unsampled_batch_size", request.unsampled_batch_size },
        std::pair{ "sampled_batch_size", request.sampled_batch_size } }) {
        if (size && *size < 1) {
            ANET_SYSTEM_ERROR("ProbeSamplingHistory " << name << "=" << *size << " expected integer >= 1.");
        }
    }
    const bool extract = request.unsampled_batch_size.has_value() || request.sampled_batch_size.has_value();
    if (extract && random == nullptr) {
        ANET_SYSTEM_ERROR("ProbeSamplingHistory requires a non-null random generator when requesting a batch.");
    }
    if (!request.counts && !extract) return result;

    // 通常Sampleと同じ排他順で履歴とwrite cursorを固定し、sampleableな群だけ集計する。
    std::shared_lock<std::shared_mutex> storage_lock(storage_mutex_);
    std::unique_lock<std::mutex> metadata_lock(metadata_mutex_);
    double unsampled_age_sum = 0.0;
    double sampled_age_sum = 0.0;
    std::vector<int64_t> unsampled_indices;
    std::vector<int64_t> sampled_indices;
    ANET_PROFILE_SCOPE(scan);
    for (int64_t env = 0; env < num_envs_; ++env) {
        const auto cursor = index_manager_->GetWriteCursor(env);
        index_manager_->ForEachSampleableIndex(env, history_lookback_, config_.muzero.unroll_steps,
            sample_n_step_, [&](int64_t slot) {
                const bool sampled = sampled_once_[static_cast<size_t>(slot)] != 0;
                if (request.counts) {
                    const auto physical = slot % capacity_per_env_;
                    const auto age = 1 + (cursor - 1 - physical) % capacity_per_env_;
                    if (sampled) {
                        ++result.sampled_count;
                        sampled_age_sum += static_cast<double>(age);
                    } else {
                        ++result.unsampled_count;
                        unsampled_age_sum += static_cast<double>(age);
                    }
                }
                if (sampled && request.sampled_batch_size) sampled_indices.push_back(slot);
                if (!sampled && request.unsampled_batch_size) unsampled_indices.push_back(slot);
            });
    }
    if (result.unsampled_count > 0) result.unsampled_age_mean = static_cast<float>(unsampled_age_sum / result.unsampled_count);
    if (result.sampled_count > 0) result.sampled_age_mean = static_cast<float>(sampled_age_sum / result.sampled_count);
    if (!extract) return result;

    // 必要な群だけ同じmetadata snapshotで抽選し、不足群は他群やRNGへ影響させない。
    ANET_PROFILE_SCOPE_NEXT(sample);
    const auto select = [&](const std::vector<int64_t>& indices, std::optional<int64_t> size)
        -> std::optional<IndexSampleResult> {
        if (!size || static_cast<int64_t>(indices.size()) < *size) return std::nullopt;
        UniqueUniformSampler sampler(*random);
        return sampler.SampleIndices(*size, torch::tensor(indices, torch::kInt64), 0.0f);
    };
    const auto unsampled = select(unsampled_indices, request.unsampled_batch_size);
    const auto sampled = select(sampled_indices, request.sampled_batch_size);
    metadata_lock.unlock();

    // storage共有lockを保ち、frame stack/n-stepと世代keyを同じitemから復元する。
    ANET_PROFILE_SCOPE_NEXT(extract);
    const auto extract_samples = [&](const IndexSampleResult& indices) {
        ExperienceSamples samples;
        UniqueUniformSampler window_sampler(*random);
        extractor_->ExtractSamples(samples, *storage_, indices, config_.muzero.unroll_steps, window_sampler, gammas);
        const auto flat = indices.flat_slot_indices.contiguous();
        const auto slots = flat.accessor<int64_t, 1>();
        std::vector<int64_t> keys(static_cast<size_t>(flat.numel()));
        for (int64_t i = 0; i < flat.numel(); ++i) keys[static_cast<size_t>(i)] = EncodeReplayItemKey(slots[i]);
        samples.replay_item_keys = torch::tensor(keys, torch::kInt64);
        return samples;
    };
    if (unsampled) result.unsampled = extract_samples(*unsampled);
    if (sampled) result.sampled = extract_samples(*sampled);
    return result;
}

int64_t DefaultReplayBuffer::Size() const
{
    ANET_PROFILE_FUNC();

    // 生のカウントではなく、Stack/Unrollを考慮して安全なサンプリング可能な数を返す
    std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
    return index_manager_->GetSampleableCount(history_lookback_, config_.muzero.unroll_steps, sample_n_step_);
}

DecodedReplayItemKey DefaultReplayBuffer::DecodePriorityKey(int64_t key) const
{
    const auto decoded = DecodeReplayItemKeyChecked(key, actual_capacity_);
    const auto current = generations_[static_cast<size_t>(decoded.flat_slot_index)];
    ANET_CHECK_MSG(decoded.generation <= current, "ReplayBuffer::UpdatePriorities future generation. key=" << key << " current_generation=" << current);
    return decoded;
}

bool DefaultReplayBuffer::TryValidatePriorityKeys(std::span<const int64_t> keys) const
{
    if (!priority_store_) return true;
    std::lock_guard lock(metadata_mutex_);
    for (auto key : keys) DecodePriorityKey(key);
    return true;
}

ReplayPriorityUpdateResult DefaultReplayBuffer::UpdatePriorities(
    const std::vector<int64_t>& item_keys, const std::vector<float>& priorities)
{
    ANET_PROFILE_FUNC();

    ReplayPriorityUpdateResult result;
    if (!priority_store_) return result;
    if (item_keys.size() != priorities.size()) {
        ANET_SYSTEM_ERROR("ReplayBuffer::UpdatePriorities size mismatch. item_keys=" << item_keys.size()
            << " priorities=" << priorities.size());
    }

    std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
    std::vector<DecodedReplayItemKey> decoded_keys;
    std::vector<int64_t> valid_slots;
    std::vector<float> valid_priorities;
    decoded_keys.reserve(item_keys.size());
    valid_slots.reserve(item_keys.size());
    valid_priorities.reserve(priorities.size());

    // どのleafも変更する前にbatch全体を検証する。
    for (size_t i = 0; i < item_keys.size(); ++i) {
        const int64_t key = item_keys[i];
        const float priority = priorities[i];
        if (!std::isfinite(priority) || priority < 0.0f) {
            ANET_SYSTEM_ERROR("ReplayBuffer::UpdatePriorities invalid priority. key=" << key
                << " priority=" << priority << " expected non-negative finite priority");
        }
        decoded_keys.push_back(DecodePriorityKey(key));
    }
    // 過去generationだけを要素単位で棄却し、現generationの更新を物理slotへ変換する。
    for (size_t i = 0; i < item_keys.size(); ++i) {
        const auto& decoded = decoded_keys[i];
        if (decoded.generation < generations_[static_cast<size_t>(decoded.flat_slot_index)]) {
            ++result.stale_count;
            continue;
        }
        valid_slots.push_back(decoded.flat_slot_index);
        valid_priorities.push_back(priorities[i]);
    }
    if (!valid_slots.empty()) {
        auto applied = priority_store_->ApplyLearnerPriorities(valid_slots, valid_priorities);
        applied.stale_count = result.stale_count;
        result = applied;
        InvalidateAccessorCacheForPriority();
    }
    priority_update_stale_drop_count_ += result.stale_count;
    return result;
}

void DefaultReplayBuffer::InvalidateAccessorCacheForStorage()
{
    std::lock_guard<std::mutex> lock(accessor_cache_mutex_);
    ++accessor_storage_version_;
    ++accessor_priority_version_;
    tensor_vector_cache_.clear();
}

void DefaultReplayBuffer::InvalidateAccessorCacheForPriority()
{
    std::lock_guard<std::mutex> lock(accessor_cache_mutex_);
    ++accessor_priority_version_;
    tensor_vector_cache_.clear();
}

std::optional<std::vector<torch::Tensor>> DefaultReplayBuffer::TryGetCachedTensorVector(const std::string& key, int64_t index) const
{
    std::lock_guard<std::mutex> lock(accessor_cache_mutex_);
    for (const auto& entry : tensor_vector_cache_) {
        if (entry.key == key &&
            entry.index == index &&
            entry.storage_version == accessor_storage_version_ &&
            entry.priority_version == accessor_priority_version_) {
            return entry.value;
        }
    }
    return std::nullopt;
}

void DefaultReplayBuffer::StoreTensorVectorCache(const std::string& key, int64_t index, std::vector<torch::Tensor> value) const
{
    constexpr size_t kMaxCacheEntries = 8;

    std::lock_guard<std::mutex> lock(accessor_cache_mutex_);
    for (auto& entry : tensor_vector_cache_) {
        if (entry.key == key && entry.index == index) {
            entry.storage_version = accessor_storage_version_;
            entry.priority_version = accessor_priority_version_;
            entry.value = std::move(value);
            return;
        }
    }

    if (tensor_vector_cache_.size() >= kMaxCacheEntries) {
        tensor_vector_cache_.erase(tensor_vector_cache_.begin());
    }

    tensor_vector_cache_.push_back(TensorVectorCacheEntry{
        key,
        index,
        accessor_storage_version_,
        accessor_priority_version_,
        std::move(value)
    });
}

std::optional<float> DefaultReplayBuffer::GetScalar(const std::string& key, int64_t) const
{
    using Stats = InitialPriorityCompleter::Stats;
    using Reader = std::optional<float> (*)(const DefaultReplayBuffer&, const std::string&);
    constexpr auto read_sampler = [](const DefaultReplayBuffer& buffer, const std::string& key) {
        return buffer.ReadSamplerScalar(key, std::numeric_limits<float>::quiet_NaN());
    };
    struct ScalarRoute {
        const char* key;
        Reader read = nullptr;
        int64_t Stats::* member = nullptr;
        bool ratio = false;
    };
    // PER 無効でも、表にある鍵は欠測の NaN として購読側へ返す。
    static constexpr ScalarRoute routes[]{
        {.key = PER_TOTAL, .read = read_sampler},
        {.key = PER_INITIAL_MASS_RATIO, .read = read_sampler},
        {.key = PER_FIXED_INITIAL_MASS_RATIO, .read = read_sampler},
        {.key = PER_MAX_INITIAL_MASS_RATIO, .read = read_sampler},
        {.key = PER_ACTOR_INITIAL_MASS_RATIO, .read = read_sampler},
        {.key = PER_ACTOR_COMPLETION_ATTEMPT_COUNT, .member = &Stats::attempt_count},
        {.key = PER_ACTOR_COMPLETION_SUCCESS_COUNT, .member = &Stats::success_count},
        {.key = PER_ACTOR_COMPLETION_SUCCESS_RATIO, .member = &Stats::success_count, .ratio = true},
        {.key = PER_ACTOR_TRUNCATION_FALLBACK_COUNT, .member = &Stats::truncation_fallback_count},
        {.key = PER_ACTOR_TRUNCATION_FALLBACK_RATIO, .member = &Stats::truncation_fallback_count, .ratio = true},
        {.key = PER_ACTOR_NONFINITE_FALLBACK_COUNT, .member = &Stats::nonfinite_fallback_count},
        {.key = PER_ACTOR_NONFINITE_FALLBACK_RATIO, .member = &Stats::nonfinite_fallback_count, .ratio = true},
        {.key = PER_PRIORITY_UPDATE_STALE_DROP_COUNT, .read = [](const DefaultReplayBuffer& buffer, const std::string&) -> std::optional<float> {
            std::lock_guard<std::mutex> metadata_lock(buffer.metadata_mutex_);
            if (!buffer.priority_store_) return std::numeric_limits<float>::quiet_NaN();
            return static_cast<float>(buffer.priority_update_stale_drop_count_);
        }},
        {.key = PER_LAST_EVICTED_NEVER_SAMPLED_RATIO, .read = [](const DefaultReplayBuffer& buffer, const std::string&) -> std::optional<float> {
            std::lock_guard<std::mutex> metadata_lock(buffer.metadata_mutex_);
            return buffer.priority_store_ ? buffer.last_evicted_never_sampled_ratio_
                : std::numeric_limits<float>::quiet_NaN();
        }},
    };
    for (const auto& route : routes) {
        if (key != route.key) continue;
        if (route.read) return route.read(*this, key);
        return ReadCompletionScalar(route.member, route.ratio);
    }
    // PER 有効で合計が 0 のとき、sampler は未知の鍵にも NaN を返す。
    return ReadSamplerScalar(key, std::nullopt);
}

std::optional<float> DefaultReplayBuffer::ReadSamplerScalar(const std::string& key, std::optional<float> no_store) const
{
    if (!priority_store_) return no_store;
    std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
    return priority_store_->GetScalar(key);
}

float DefaultReplayBuffer::ReadCompletionScalar(int64_t InitialPriorityCompleter::Stats::* member, bool ratio) const
{
    std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
    const auto no_data = std::numeric_limits<float>::quiet_NaN();
    if (!initial_priority_completer_) return no_data;
    const auto stats = initial_priority_completer_->GetStats();
    const auto count = static_cast<float>(stats.*member);
    if (!ratio) return count;
    return stats.attempt_count > 0 ? count / static_cast<float>(stats.attempt_count) : no_data;
}

std::optional<torch::Tensor> DefaultReplayBuffer::GetTensor(const std::string& key, int64_t index) const
{
    if (key == PER_VALUES) {
        std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
        return priority_store_ ? priority_store_->GetPriorityTensor(index) : std::nullopt;
    }

    auto opt_vec = GetTensorVector(key, -1);
    if (!opt_vec.has_value() || opt_vec->empty()) return std::nullopt;

    auto tensor = (*opt_vec)[0];
    if (!tensor.defined()) return std::nullopt;
    if (index >= 0) {
        tensor = SelectRowIfRequested(tensor, index);
        if (!tensor.defined()) return std::nullopt;
    }
    return tensor;
}

std::optional<std::vector<torch::Tensor>> DefaultReplayBuffer::GetTensorVector(const std::string& key, int64_t index) const
{
    ANET_PROFILE_FUNC();

    auto storage_key = ParseStorageTensorVectorKey(key);
    const bool is_per_vector_key = key == PER_VALUES || key == PER_DIST;
    if (!storage_key.has_value() && !is_per_vector_key) return std::nullopt;

    ANET_PROFILE_SCOPE(cache_lookup);
    if (auto cached = TryGetCachedTensorVector(key, index)) {
        ANET_PROFILE_SCOPE_NEXT(cache_hit);
        return cached;
    }

    ANET_PROFILE_SCOPE_NEXT(cache_miss);
    std::shared_lock<std::shared_mutex> storage_lock(storage_mutex_);

    ANET_PROFILE_SCOPE_NEXT(valid_indices);
    torch::Tensor valid_1d;
    {
        std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
        // ロック解放後の利用中に、次の列挙で内容が上書きされないようsnapshotを所有する。
        valid_1d = index_manager_->GetValidIndices1D(history_lookback_, config_.muzero.unroll_steps, sample_n_step_).clone();
    }
    if (valid_1d.numel() == 0) {
        std::vector<torch::Tensor> result;
        StoreTensorVectorCache(key, index, result);
        return result;
    }

    torch::Tensor tensor;

    if (is_per_vector_key) {
        ANET_PROFILE_SCOPE_NEXT(gather_per);
        {
            std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
            if (!priority_store_) return std::nullopt;
            tensor = priority_store_->GatherPriorityRows(valid_1d);
            if (key == PER_DIST) {
                // PER_DIST は正規化サンプリング確率 p/total を返す（SampleIndices の prob=p/total と同義）。
                const float total = priority_store_->GetScalar(PER_TOTAL).value_or(0.0f);
                if (total > 0.0f) tensor = tensor / total;  // total<=0（極初期）はゼロのまま
            }
        }
    } else {
        ANET_PROFILE_SCOPE_NEXT(direct_gather);

        switch (storage_key->kind) {
        case StorageTensorVectorKey::Kind::kStateObs:
            tensor = GatherObservationRows(*storage_, valid_1d, storage_key->obs_subkey, capacity_per_env_);
            break;
        case StorageTensorVectorKey::Kind::kAction:
            tensor = FlattenRows(storage_->GatherActions(GetSeriesPositions(*storage_, valid_1d, capacity_per_env_)));
            break;
        case StorageTensorVectorKey::Kind::kTargetReturn:
            // target return（N-step 割引報酬和、bootstrap 前）を返す。
            tensor = GatherFlatRows(storage_->GetTargetReturns(), valid_1d);
            break;
        case StorageTensorVectorKey::Kind::kNextStateObs:
            tensor = GatherObservationRows(
                *storage_,
                MakeNextFlatIndices(valid_1d, storage_->GetActualNSteps(), capacity_per_env_),
                storage_key->obs_subkey, capacity_per_env_);
            break;
        case StorageTensorVectorKey::Kind::kNextStateTerminal:
            tensor = GatherFlatRows(storage_->GetTerminals(), valid_1d);
            break;
        case StorageTensorVectorKey::Kind::kNStep:
            tensor = GatherFlatRows(storage_->GetActualNSteps(), valid_1d);
            break;
        }
    }

    tensor = SelectRowIfRequested(tensor, index);
    if (!tensor.defined()) return std::nullopt;

    std::vector<torch::Tensor> result{ tensor };
    StoreTensorVectorCache(key, index, result);
    return result;
}

void DefaultReplayBuffer::DumpToLog() const
{
    std::shared_lock<std::shared_mutex> storage_lock(storage_mutex_);

    if (storage_) {
        storage_->DumpToLog();
    }
    torch::Tensor valid_1d;
    {
        std::lock_guard<std::mutex> metadata_lock(metadata_mutex_);
        // ロック解放後の利用中に、次の列挙で内容が上書きされないようsnapshotを所有する。
        valid_1d = index_manager_->GetValidIndices1D(history_lookback_, config_.muzero.unroll_steps, sample_n_step_).clone();
    }

    // Valid Index を見やすく出力
    std::string valid_str = "[ ";
    if (valid_1d.numel() > 0) {
        auto acc = valid_1d.accessor<int64_t, 1>();
        for (int64_t i = 0; i < valid_1d.size(0); ++i) {
            valid_str += std::to_string(acc[i]) + " ";
        }
    }
    valid_str += "]";

    LOG::info() << "=== Valid Indices (1D) ===";
    LOG::info() << valid_str;
    LOG::info() << "Total Valid Count: " << valid_1d.size(0);
}


// ======================================================
// Prefetching ReplayBuffer
// ======================================================

struct PrefetchingReplayBuffer::State {
    using PrefetchedBatch = anet::transfer::DeviceTransfer<ExperienceSamples>;

    State(ReplayBuffer& inner, torch::Device target_device)
        : inner(inner)
        , target_device(std::move(target_device))
        , pool(std::make_unique<anet::PinnedThreadPool>(1, "ReplayBufferPrefetch"))
    {
        if (this->target_device.is_cuda()) {
            copy_stream = at::cuda::getStreamFromPool(false);
        }
    }

    /// inner からサンプルし transfer まで行って PrefetchedBatch を作る（prefetch worker 本体）。
    PrefetchedBatch Fetch(int64_t minibatch_size, float beta, std::span<const float> gammas);

    /// CPU サンプルを pin→H2D→event record して DeviceTransfer 化する（CPU device 時は同期 To のみ）。
    PrefetchedBatch TransferSamples(ExperienceSamples cpu_samples);

    /// future 未起動なら次の 1-deep prefetch を worker に投入する（mutex 保持前提）。
    void LaunchPrefetchLocked(int64_t minibatch_size, float beta, std::span<const float> gammas);

    /// in-flight prefetch future の完了を待つ（消費はしない。mutex 保持前提）。
    void WaitForPrefetchLocked();

    /// armed 後の Push を worker FIFO に write-behind 投入する（mutex 保持前提）。
    void EnqueueDelayedPushLocked(BatchExperience batch_exp, std::span<const float> gammas);

    /// 完了済み delayed push を非ブロッキングで回収する（mutex 保持前提）。
    void PruneCompletedPushesLocked();

    /// 残る delayed push を全て完了待ちする（mutex 保持前提）。
    void WaitForQueuedPushesLocked();

    /// shutdown: prefetch/push 完了待ち→event_recycler.Drain→pool 停止まで行う（内部で lock）。
    void StopPrefetch();

    ReplayBuffer& inner;
    torch::Device target_device;
    std::mutex mutex;
    std::unique_ptr<anet::PinnedThreadPool> pool;
    std::optional<at::cuda::CUDAStream> copy_stream;
    anet::transfer::EventRecycler<ExperienceSamples> event_recycler;
    std::future<PrefetchedBatch> future;
    std::deque<std::future<void>> push_futures;
};

PrefetchingReplayBuffer::State::PrefetchedBatch PrefetchingReplayBuffer::State::Fetch(int64_t minibatch_size, float beta, std::span<const float> gammas)
{
    ANET_PROFILE_SCOPE(sample);
    ExperienceSamples cpu_samples;
    inner.Sample(cpu_samples, minibatch_size, beta, gammas);

    return TransferSamples(std::move(cpu_samples));
}

PrefetchingReplayBuffer::State::PrefetchedBatch PrefetchingReplayBuffer::State::TransferSamples(ExperienceSamples cpu_samples)
{
    if (!target_device.is_cuda()) {
        ANET_PROFILE_SCOPE_FULL(to, "PrefetchingReplayBuffer::Fetch.to");

        // CPU learnerではCUDA用のpin/stream/eventを使わず、抽出済みsampleだけをCPUへそろえる。
        return PrefetchedBatch(std::move(cpu_samples), target_device);
    }

    ANET_PROFILE_SCOPE_FULL(to, "PrefetchingReplayBuffer::Fetch.to");

    // CUDA learnerではworker側でCPU tensorをpinned化し、copy streamへH2D転送を積む。
    // 転送元とeventはSample側でevent_recyclerへ渡し、完了後にまとめて回収・再利用する。
    return PrefetchedBatch(
        std::move(cpu_samples),
        target_device,
        copy_stream.value(),
        event_recycler);
}

void PrefetchingReplayBuffer::State::LaunchPrefetchLocked(int64_t minibatch_size, float beta, std::span<const float> gammas)
{
    if (future.valid()) return;

    // 呼び出し元のspanを保持せず、workerが使うγの値を所有する。
    future = pool->EnqueueFuture(0, [this, minibatch_size, beta, gammas = std::vector<float>(gammas.begin(), gammas.end())]() {
        return Fetch(minibatch_size, beta, gammas);
    });
}

void PrefetchingReplayBuffer::State::WaitForPrefetchLocked()
{
    if (future.valid()) {
        future.wait();
    }
}

void PrefetchingReplayBuffer::State::EnqueueDelayedPushLocked(BatchExperience batch_exp, std::span<const float> gammas)
{
    // 遅延Pushにも、呼び出し元のspanとは独立したγのコピーを渡す。
    push_futures.push_back(pool->EnqueueFuture(0, [this, batch_exp = std::move(batch_exp), gammas = std::vector<float>(gammas.begin(), gammas.end())]() mutable {
        ANET_PROFILE_SCOPE_FULL(push_worker, "PrefetchingReplayBuffer::Push.push_worker");
        inner.Push(batch_exp, gammas);
    }));
}

void PrefetchingReplayBuffer::State::PruneCompletedPushesLocked()
{
    while (!push_futures.empty()) {
        if (push_futures.front().wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        auto push = std::move(push_futures.front());
        push_futures.pop_front();
        push.get();
    }
}

void PrefetchingReplayBuffer::State::WaitForQueuedPushesLocked()
{
    while (!push_futures.empty()) {
        auto push = std::move(push_futures.front());
        push_futures.pop_front();
        push.get();
    }
}

void PrefetchingReplayBuffer::State::StopPrefetch()
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        WaitForPrefetchLocked();
        WaitForQueuedPushesLocked();
        event_recycler.Drain();
    }

    if (pool) {
        pool->WaitAll();
        pool->Stop();
    }
}

PrefetchingReplayBuffer::PrefetchingReplayBuffer(std::shared_ptr<ReplayBuffer> inner, torch::Device target_device)
    : inner_(std::move(inner))
    , target_device_(std::move(target_device))
{
    ANET_ASSERT_MSG(inner_ != nullptr, "PrefetchingReplayBuffer requires a non-null inner ReplayBuffer.");
    state_ = std::make_unique<State>(*inner_, target_device_);
}

PrefetchingReplayBuffer::~PrefetchingReplayBuffer()
{
    if (state_) {
        state_->StopPrefetch();
    }
}

void PrefetchingReplayBuffer::Push(const BatchExperience& batch_exp, std::span<const float> gammas)
{
    ANET_PROFILE_FUNC();

    std::lock_guard<std::mutex> lock(state_->mutex);
    if (!state_->future.valid()) {
        inner_->Push(batch_exp, gammas);
        return;
    }

    ANET_PROFILE_SCOPE(snapshot);
    // prefetch armed 後は現在のfutureの後、次のFetchの前にPushをFIFO投入する。
    // runner側でstable化済みのBatchExperienceを浅く保持し、Tensor storageの寿命だけ延ばす。
    BatchExperience snapshot = batch_exp;
    {
        ANET_PROFILE_SCOPE_NEXT(enqueue_push);
        state_->EnqueueDelayedPushLocked(std::move(snapshot), gammas);
    }
}

void PrefetchingReplayBuffer::Sample(ExperienceSamples& out_samples, int64_t minibatch_size, float beta, std::span<const float> gammas) const
{
    ANET_PROFILE_FUNC();

    State::PrefetchedBatch batch;
    {
        std::unique_lock<std::mutex> lock(state_->mutex);
        if (state_->future.valid()) {
            ANET_PROFILE_SCOPE(consume_wait);

            // 前回起動した1-deep prefetchをここで消費し、同じ排他区間で次のprefetchを起動する。
            // futureの有無をこの順序で更新することで、二重起動せず常に最大1件だけ先読みする。
            batch = state_->future.get();
            state_->PruneCompletedPushesLocked();
            state_->LaunchPrefetchLocked(minibatch_size, beta, gammas);
        } else {
            ANET_PROFILE_SCOPE(cold_fetch);

            // 初回はfutureが無いため、state mutex内で同期Sampleし、Push/UpdatePrioritiesとの順序を固定する。
            batch = state_->Fetch(minibatch_size, beta, gammas);
            state_->LaunchPrefetchLocked(minibatch_size, beta, gammas);
        }
    }

    if (!batch.ready_event) {
        out_samples = std::move(batch.device_samples);
        out_samples.FinalizeReturns(gammas);
        return;
    }

    {
        ANET_PROFILE_SCOPE(event_wait);

        // CUDA転送はcopy streamで済ませるため、利用側のcurrent streamからevent待ちしてから返す。
        auto current_stream = at::cuda::getCurrentCUDAStream();
        batch.ready_event->block(current_stream);
        anet::transfer::RecordStreamOn(batch.device_samples, current_stream);
    }
    out_samples = std::move(batch.device_samples);
    out_samples.FinalizeReturns(gammas);

    {
        ANET_PROFILE_SCOPE(retire_ready_event);

        state_->event_recycler.Retire(std::move(*batch.ready_event), std::move(batch.retained_source));
    }
}

bool PrefetchingReplayBuffer::SampleUniqueUniform(
    ExperienceSamples& out_samples, int64_t batch_size, anet::RandomGenerator& random, std::span<const float> gammas) const
{
    ANET_PROFILE_FUNC();

    std::lock_guard<std::mutex> lock(state_->mutex);
    // 呼び出し時点までの worker FIFO を確定し、通常 prefetch future は消費しない
    state_->WaitForPrefetchLocked();
    state_->WaitForQueuedPushesLocked();
    return inner_->SampleUniqueUniform(out_samples, batch_size, random, gammas);
}

SamplingHistoryProbeResult PrefetchingReplayBuffer::ProbeSamplingHistory(
    const SamplingHistoryProbeRequest& request, anet::RandomGenerator* random, std::span<const float> gammas) const
{
    ANET_PROFILE_FUNC();
    std::lock_guard<std::mutex> lock(state_->mutex);
    // 通常prefetchを消費せず、呼び出し時点までのPushと抽選履歴を確定する。
    state_->WaitForPrefetchLocked();
    state_->WaitForQueuedPushesLocked();
    return inner_->ProbeSamplingHistory(request, random, gammas);
}

const anet::TensorSpecMap& PrefetchingReplayBuffer::GetSampleObsSpecs() const
{
    return inner_->GetSampleObsSpecs();
}

int64_t PrefetchingReplayBuffer::Size() const
{
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->PruneCompletedPushesLocked();
    return inner_->Size();
}

ReplayPriorityUpdateResult PrefetchingReplayBuffer::UpdatePriorities(
    const std::vector<int64_t>& item_keys, const std::vector<float>& priorities)
{
    ANET_PROFILE_FUNC();

    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->future.valid()) {
        ANET_PROFILE_SCOPE(wait_prefetch);

        // background Sample と priority 更新の順序を固定する。
        state_->WaitForPrefetchLocked();
        state_->WaitForQueuedPushesLocked();
    }
    return inner_->UpdatePriorities(item_keys, priorities);
}

std::optional<float> PrefetchingReplayBuffer::GetScalar(const std::string& key, int64_t index) const
{
    return inner_->GetScalar(key, index);
}

std::optional<torch::Tensor> PrefetchingReplayBuffer::GetTensor(const std::string& key, int64_t index) const
{
    return inner_->GetTensor(key, index);
}

std::optional<std::vector<torch::Tensor>> PrefetchingReplayBuffer::GetTensorVector(const std::string& key, int64_t index) const
{
    return inner_->GetTensorVector(key, index);
}

namespace anet::rl {

    namespace {

        // ======================================================
        // ReplayBuffer の委譲
        // ======================================================

        template<class Base, class Primary = ReplayBuffer>
        class ReplayDelegate : public Base {
        public:
            explicit ReplayDelegate(std::shared_ptr<Primary> replay) : primary_(std::move(replay)) {}
            bool TryValidatePriorityKeys(std::span<const int64_t> keys) const override
            {
                return primary_->TryValidatePriorityKeys(keys);
            }
        public:
            const TensorSpecMap& GetSampleObsSpecs() const override { return primary_->GetSampleObsSpecs(); }
            int64_t Size() const override { return primary_->Size(); }
        public:
            void Push(const BatchExperience& batch, std::span<const float> gammas) override { primary_->Push(batch, gammas); }
            void Sample(ExperienceSamples& out, int64_t count, float beta, std::span<const float> gammas) const override
            { primary_->Sample(out, count, beta, gammas); }
            bool SampleUniqueUniform(ExperienceSamples& out, int64_t count, RandomGenerator& rng, std::span<const float> gammas) const override
            { return primary_->SampleUniqueUniform(out, count, rng, gammas); }
            SamplingHistoryProbeResult ProbeSamplingHistory(const SamplingHistoryProbeRequest& request, RandomGenerator* rng, std::span<const float> gammas) const override
            { return primary_->ProbeSamplingHistory(request, rng, gammas); }
        public:
            ReplayPriorityUpdateResult UpdatePriorities(const std::vector<int64_t>& keys, const std::vector<float>& values) override
            { return primary_->UpdatePriorities(keys, values); }
        public:
            std::optional<float> GetScalar(const std::string& key, int64_t index) const override { return primary_->GetScalar(key, index); }
            std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index) const override { return primary_->GetTensor(key, index); }
            std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index) const override
            { return primary_->GetTensorVector(key, index); }
        protected:
            std::shared_ptr<Primary> primary_;
        };
    }

    static bool HasSameEpisodeSpec(const TensorSpecMap& left, const TensorSpecMap& right)
    {
        if (left.size() != right.size()) return false;
        for (const auto& [key, x] : left) {
            auto it = right.find(key);
            if (it == right.end()) return false;
            const auto& y = it->second;
            if (x.shape != y.shape || x.dtype != y.dtype || x.type != y.type || x.scale != y.scale
                || x.has_stack_axis != y.has_stack_axis || x.num_classes != y.num_classes || x.labels != y.labels
                || x.min_values != y.min_values || x.max_values != y.max_values) return false;
        }
        return true;
    }

    static torch::Tensor JoinReplayRows(torch::Tensor a, torch::Tensor b, int64_t left_count, int64_t right_count,
        const std::string& field, int64_t part, bool fill_missing)
    {
        if (!a.defined() && !b.defined()) return {};
        const auto zero_rows = [](const torch::Tensor& reference, int64_t rows) {
            auto shape = reference.sizes().vec();
            shape.at(0) = rows;
            return torch::zeros(shape, reference.options());
        };
        if (fill_missing) {
            if (!a.defined()) a = zero_rows(b, left_count);
            if (!b.defined()) b = zero_rows(a, right_count);
        }
        ANET_CHECK_MSG(a.defined() && b.defined() && a.dim() > 0 && b.dim() > 0
            && a.size(0) == left_count && b.size(0) == right_count && a.scalar_type() == b.scalar_type()
            && a.sizes().slice(1) == b.sizes().slice(1), "Mixed replay part=" << part << " incompatible field=" << field);
        return torch::cat({a, b}, 0);
    }


    // ======================================================
    // MixedReplayBuffer
    // ======================================================

    class MixedReplayBufferImpl final : public ReplayDelegate<MixedReplayBuffer> {
    public:
        MixedReplayBufferImpl(std::vector<MixedReplayPart> parts, int64_t primary)
            : ReplayDelegate(parts.at(primary).replay), parts_(std::move(parts)), primary_index_(primary)
        {
            for (const auto& part : parts_) counts_.push_back(part.count);
        }
    public:
        void SetSampleCounts(std::span<const int64_t> counts) override
        {
            ANET_CHECK_MSG(counts.size() == parts_.size(), "Mixed replay count entries=" << counts.size() << "; expected " << parts_.size());
            for (size_t i = 0; i < counts.size(); ++i) {
                ANET_CHECK_MSG(counts[i] >= 0, "Mixed replay part=" << i << " count=" << counts[i] << "; expected >= 0");
            }
            std::lock_guard lock(count_mutex_);
            counts_.assign(counts.begin(), counts.end());
        }
    public:
        void Sample(ExperienceSamples& out, int64_t batch_size, float beta, std::span<const float> gammas) const override
        {
            ANET_PROFILE_FUNC();
            std::vector<int64_t> counts;
            {
                std::lock_guard lock(count_mutex_);
                counts = counts_;
            }
            const auto total = std::accumulate(counts.begin(), counts.end(), int64_t{0});
            ANET_CHECK_MSG(total == batch_size, "Mixed replay configured total=" << total << "; expected batch size=" << batch_size);
            // 件数のスナップショットを取ったので、子を抽選している間も次回の件数を変更できる。
            for (size_t i = 0; i < counts.size(); ++i) {
                if (i != primary_index_ && counts[i] && parts_[i].replay->Size() < counts[i]) {
                    counts[primary_index_] += counts[i];
                    counts[i] = 0;
                }
            }
            int64_t accumulated = 0;
            ExperienceSamples result;
            for (int64_t i = 0; i < static_cast<int64_t>(parts_.size()); ++i) {
                const auto count = counts[i];
                if (!count) continue;
                ExperienceSamples batch;
                try {
                    parts_[i].replay->Sample(batch, count, beta, gammas);
                } catch (const std::exception& e) {
                    ANET_SYSTEM_ERROR("Mixed replay part=" << i << " failed to sample: " << e.what());
                }
                EncodePartKeys(batch, i, count);
                if (!accumulated) result = std::move(batch);
                else ExperienceSamples::VisitFields(batch, result, [&](const auto& source, auto& dest, const char* name, bool) {
                    const std::string_view field(name);
                    if constexpr (std::is_same_v<std::decay_t<decltype(source)>, TensorDict>) {
                        const bool fill_missing = field == "info";
                        TensorDict merged;
                        for (const auto& [key, value] : dest) {
                            const auto other = source.Get(key).value_or(torch::Tensor());
                            merged.Set(key, JoinReplayRows(value, other, accumulated, count, std::string(name) + "." + key, i, fill_missing));
                        }
                        for (const auto& [key, value] : source) {
                            if (!dest.Contains(key)) merged.Set(key, JoinReplayRows({}, value, accumulated, count, std::string(name) + "." + key, i, fill_missing));
                        }
                        dest = std::move(merged);
                    } else if (field == "needs_return_recompute") {
                        ANET_CHECK_MSG(dest.defined() == source.defined() && (!dest.defined() ||
                            (dest.scalar_type() == source.scalar_type() && dest.sizes() == source.sizes() && torch::equal(dest, source))),
                            "Mixed replay part=" << i << " incompatible field=" << name);
                    } else {
                        dest = JoinReplayRows(dest, source, accumulated, count, name, i, field == "per_priority_sources");
                    }
                });
                accumulated += count;
            }
            out = std::move(result);
        }
        bool SampleUniqueUniform(ExperienceSamples& out, int64_t count, RandomGenerator& rng, std::span<const float> gammas) const override
        {
            if (!primary_->SampleUniqueUniform(out, count, rng, gammas)) return false;
            EncodePartKeys(out, primary_index_, count);
            return true;
        }
        SamplingHistoryProbeResult ProbeSamplingHistory(const SamplingHistoryProbeRequest& request, RandomGenerator* rng, std::span<const float> gammas) const override
        {
            auto probe = primary_->ProbeSamplingHistory(request, rng, gammas);
            for (auto* batch : {&probe.unsampled, &probe.sampled}) {
                if (*batch) EncodePartKeys(**batch, primary_index_, (*batch)->actions.size(0));
            }
            return probe;
        }
    public:
        bool TryValidatePriorityKeys(std::span<const int64_t> keys) const override
        {
            const auto grouped = SplitPriorityKeys(keys);
            for (size_t i = 0; i < grouped.size(); ++i) {
                if (grouped[i].empty()) continue;
                if (!parts_[i].replay->TryValidatePriorityKeys(grouped[i])) return false;
            }
            return true;
        }
        ReplayPriorityUpdateResult UpdatePriorities(const std::vector<int64_t>& keys, const std::vector<float>& values) override
        {
            ANET_CHECK_MSG(keys.size() == values.size(), "Mixed replay keys=" << keys.size() << " priorities=" << values.size() << "; expected equal counts");
            auto grouped = SplitPriorityKeys(keys);
            std::vector<std::vector<float>> priorities(parts_.size());
            for (size_t j = 0; j < keys.size(); ++j) {
                ANET_CHECK_MSG(std::isfinite(values[j]) && values[j] >= 0, "Invalid mixed replay priority=" << values[j] << " key=" << keys[j]);
                priorities[keys[j] % parts_.size()].push_back(values[j]);
            }
            std::vector<size_t> active;
            for (size_t i = 0; i < parts_.size(); ++i) if (!grouped[i].empty()) active.push_back(i);
            // 複数の組を更新するときは全組の世代を先に検査する。検査後の上書きでは世代が進み、通常の stale 判定に入る。
            if (active.size() > 1) {
                std::optional<size_t> opaque;
                for (size_t j = 0; j < active.size(); ++j) {
                    auto i = active[j];
                    if (!parts_[i].replay->TryValidatePriorityKeys(grouped[i])) {
                        ANET_CHECK_MSG(!opaque, "Mixed replay part=" << i << " requires key validation for cross-part priority updates");
                        opaque = j;
                    }
                }
                // 自身で検査と適用を行う組が1つなら、その組の失敗が他の組に残らないよう先に渡す。
                if (opaque) std::swap(active.front(), active[*opaque]);
            }
            ReplayPriorityUpdateResult result;
            int64_t applied = 0, stale = 0;
            for (auto i : active) {
                auto updated = parts_[i].replay->UpdatePriorities(grouped[i], priorities[i]);
                applied += updated.applied_count;
                stale += updated.stale_count;
                if (i == primary_index_) result = updated;
            }
            // Actorとの比較はPushを受ける組の診断。適用・失効件数には全組を数える。
            result.applied_count = applied;
            result.stale_count = stale;
            return result;
        }
    private:
        std::vector<std::vector<int64_t>> SplitPriorityKeys(std::span<const int64_t> keys) const
        {
            std::vector<std::vector<int64_t>> grouped(parts_.size());
            for (auto key : keys) {
                ANET_CHECK_MSG(key >= 0, "Invalid mixed replay key=" << key);
                grouped[key % parts_.size()].push_back(key / static_cast<int64_t>(parts_.size()));
            }
            return grouped;
        }
        void EncodePartKeys(ExperienceSamples& batch, int64_t i, int64_t count) const
        {
            const auto n = static_cast<int64_t>(parts_.size());
            ANET_CHECK_MSG(batch.replay_item_keys.defined() && batch.replay_item_keys.device().is_cpu()
                && batch.replay_item_keys.scalar_type() == torch::kInt64 && batch.replay_item_keys.dim() == 1
                && batch.replay_item_keys.size(0) == count, "Mixed replay part=" << i << " incompatible field=replay_item_keys");
            auto keys = batch.replay_item_keys.contiguous().clone();
            auto* raw = keys.data_ptr<int64_t>();
            for (int64_t row = 0; row < count; ++row) {
                ANET_CHECK_MSG(raw[row] >= 0 && raw[row] <= (INT64_MAX - i) / n, "Mixed replay key overflow: part=" << i << " key=" << raw[row]);
                raw[row] = raw[row] * n + i;
            }
            batch.replay_item_keys = std::move(keys);
            batch.replay_index = torch::full({count}, i, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        }
    private:
        std::vector<MixedReplayPart> parts_;
        int64_t primary_index_;
        mutable std::mutex count_mutex_;
        std::vector<int64_t> counts_;
    };

    std::shared_ptr<MixedReplayBuffer> CreateMixedReplayBuffer(std::vector<MixedReplayPart> parts)
    {
        ANET_CHECK_MSG(!parts.empty(), "Mixed replay parts=0; expected at least 1");
        for (size_t i = 0; i < parts.size(); ++i) {
            ANET_CHECK_MSG(parts[i].replay, "Mixed replay part=" << i << " has no replay");
            ANET_CHECK_MSG(parts[i].count >= 0, "Mixed replay part=" << i << " count=" << parts[i].count << "; expected >= 0");
        }
        const auto receivers = std::ranges::count(parts, true, &MixedReplayPart::receives_push);
        ANET_CHECK_MSG(receivers == 1, "Mixed replay Push destinations=" << receivers << "; expected 1");
        auto primary = std::ranges::find(parts, true, &MixedReplayPart::receives_push) - parts.begin();
        for (size_t i = 0; i < parts.size(); ++i) {
            ANET_CHECK_MSG(HasSameEpisodeSpec(parts[primary].replay->GetSampleObsSpecs(), parts[i].replay->GetSampleObsSpecs()),
                "Mixed replay part=" << i << " incompatible observation spec");
        }
        return std::make_shared<MixedReplayBufferImpl>(std::move(parts), primary);
    }


    // ======================================================
    // Episode Capture
    // ======================================================

    static double RoundEpisodeScore(double score)
    {
        // 採用ログと同じ有効数字 6 桁の表記を、数値の順序で比べる。
        if (!std::isfinite(score)) return score;
        std::array<char, 32> buffer;
        const auto encoded = std::to_chars(buffer.data(), buffer.data() + buffer.size(), score, std::chars_format::general, 6);
        ANET_CHECK(encoded.ec == std::errc{});
        double rounded = 0;
        const auto decoded = std::from_chars(buffer.data(), encoded.ptr, rounded);
        ANET_CHECK(decoded.ec == std::errc{});
        return rounded;
    }

    static bool IsEpisodeExpired(const TopEpisodeMemory::TieConfig& tie, const TopEpisodeMemory::Entry& slot, int64_t end_step)
    {
        return tie.mode == TopEpisodeMemory::TieMode::FreshShorter
            && end_step - slot.end_step >= tie.fresh_shorter.lifetime_steps;
    }

    TopEpisodeMemory::TopEpisodeMemory(std::shared_ptr<EpisodeLaneController> destination, int64_t slots,
        int component, TieConfig tie, Notification notify)
        : destination_(std::move(destination)), component_(component), tie_(tie), notify_(std::move(notify))
    {
        ANET_CHECK_MSG(destination_ && slots > 0 && component >= 0, "Invalid episode memory: slots=" << slots << " component=" << component);
        slots_.resize(slots);
    }

    std::optional<TopEpisodeMemory::Admission> TopEpisodeMemory::Select(const Entry& entry)
    {
        std::lock_guard lock(mutex_);
        const auto expired = [&](const Slot& slot) {
            return IsEpisodeExpired(tie_, slot.entry, entry.end_step);
        };
        // 不採用では、記憶に残る枠の期限だけを今回の時刻で数え直す。
        const auto reject = [&]() -> std::optional<Admission> {
            if (tie_.mode == TieMode::FreshShorter) {
                stats_.expired_count = std::ranges::count_if(slots_, [&](const auto& slot) {
                    return slot && expired(*slot);
                });
            }
            return std::nullopt;
        };
        // 全体と写せる末尾の順位は同じ在庫に対して比較し、コピーで順位が落ちた場合を数える。
        const auto rank = [&](double raw_score, double rounded_score) {
            if (!(raw_score > 0)) return slots_.size();
            return static_cast<size_t>(std::ranges::count_if(slots_, [&](const auto& slot) {
                return slot && slot->rounded_score > rounded_score;
            }));
        };
        const auto suffix_score = RoundEpisodeScore(entry.suffix_reward_sum);
        const auto suffix_rank = rank(entry.suffix_reward_sum, suffix_score);
        if (rank(entry.episode_reward_sum, RoundEpisodeScore(entry.episode_reward_sum)) < suffix_rank) ++stats_.rank_lost;
        if (suffix_rank == slots_.size()) return reject();
        auto target = std::ranges::find_if(slots_, [](const auto& s) { return !s; });
        bool replaced_expired = false;
        if (target == slots_.end()) {
            // 和が小さい枠から、同じ和では期限切れ、期限内なら長い枠、最後に古い枠を選ぶ。
            const bool prefer_shorter = tie_.mode != TieMode::Newer;
            target = std::ranges::min_element(slots_, {}, [&](const auto& slot) {
                const bool fresh = !expired(*slot);
                const auto length_order = prefer_shorter && fresh ? -slot->entry.episode_length : 0;
                return std::tuple{slot->rounded_score, fresh, length_order, slot->order};
            });
            const auto& worst = **target;
            replaced_expired = expired(worst);
            // 候補は期限内で最も新しい。同点の期限内の枠より長い場合にだけ、長さで負ける。
            if (prefer_shorter && !replaced_expired && suffix_score == worst.rounded_score
                && entry.episode_length > worst.entry.episode_length) {
                ++stats_.length_lost;
                return reject();
            }
        }
        return Admission{.slot = target - slots_.begin(), .entry = entry,
            .replaced = *target ? std::optional((*target)->entry) : std::nullopt, .replaced_expired = replaced_expired};
    }

    void TopEpisodeMemory::Store(const Admission& admission, const EpisodeExperience& episode, float gamma)
    {
        ANET_PROFILE_FUNC();
        const auto rewards = episode.step_rewards.select(1, component_).to(torch::kCPU).contiguous();
        const auto count = rewards.numel();
        auto discounted = torch::empty({count}, rewards.options());
        auto* values = discounted.data_ptr<float>();
        const auto* step = rewards.const_data_ptr<float>();
        double total = 0;
        for (int64_t i = count; i-- > 0;) {
            total = step[i] + gamma * total;
            values[i] = static_cast<float>(total);
        }
        // 格納が成功してから順位表を確定し、ロックを外した後で利用側へ通知する。
        destination_->ReplaceLane(admission.slot, episode, {{kEpisodeDiscountedReturnKey, discounted},
            {kEpisodeDiscountedReturnKnownKey, torch::ones_like(discounted, torch::kBool)}});
        {
            std::lock_guard lock(mutex_);
            auto& slot = slots_.at(admission.slot);
            if (slot) ++stats_.replaced;
            else ++stats_.count;
            if (admission.replaced_expired) ++stats_.expired_replaced;
            slot = Slot{.entry = admission.entry, .order = ++sequence_,
                .rounded_score = RoundEpisodeScore(admission.entry.suffix_reward_sum)};
            stats_.min_return = stats_.max_return = admission.entry.suffix_reward_sum;
            stats_.min_length = stats_.max_length = static_cast<double>(admission.entry.episode_length);
            // 格納に成功したあと、外れた枠を除いた記憶の期限を数える。
            stats_.expired_count = 0;
            double total_length = 0;
            for (const auto& other : slots_) {
                if (!other) continue;
                stats_.min_return = std::min(stats_.min_return, other->entry.suffix_reward_sum);
                stats_.max_return = std::max(stats_.max_return, other->entry.suffix_reward_sum);
                const auto length = static_cast<double>(other->entry.episode_length);
                stats_.min_length = std::min(stats_.min_length, length);
                stats_.max_length = std::max(stats_.max_length, length);
                total_length += length;
                if (IsEpisodeExpired(tie_, other->entry, admission.entry.end_step)) ++stats_.expired_count;
            }
            stats_.mean_length = total_length / stats_.count;
        }
        if (notify_) notify_(admission);
    }

    TopEpisodeMemory::Stats TopEpisodeMemory::GetStats() const
    {
        std::lock_guard lock(mutex_);
        return stats_;
    }

    class EpisodeCapturingReplayBuffer final : public ReplayDelegate<ReplayBuffer, EpisodeReplayBuffer> {
    public:
        EpisodeCapturingReplayBuffer(std::shared_ptr<EpisodeReplayBuffer> source, std::shared_ptr<TopEpisodeMemory> memory,
            int64_t lanes, int64_t source_capacity, int64_t max_length, int component, bool include_truncated)
            : ReplayDelegate(std::move(source)), memory_(std::move(memory)),
              source_capacity_(source_capacity), max_length_(max_length), limit_(std::min(max_length, source_capacity)),
              component_(component), include_truncated_(include_truncated)
        {
            ANET_CHECK_MSG(primary_ && memory_ && limit_ > 0 && lanes > 0 && component >= 0,
                "Invalid capturing replay: lanes=" << lanes << " max_length=" << max_length);
            lanes_.resize(lanes);
        }
    public:
        void Push(const BatchExperience& batch, std::span<const float> gammas) override
        {
            ANET_PROFILE_FUNC();
            std::lock_guard lock(push_mutex_);
            const auto count = static_cast<int64_t>(lanes_.size());
            ANET_CHECK_MSG(batch.reward.defined() && (batch.reward.dim() == 1 || batch.reward.dim() == 2)
                && batch.reward.size(0) == count && component_ < (batch.reward.dim() == 1 ? 1 : batch.reward.size(1))
                && component_ < static_cast<int64_t>(gammas.size()) && batch.next_state.done.numel() == count
                && batch.next_state.truncated.numel() == count, "Episode capture batch does not match lanes=" << count << " component=" << component_);
            primary_->Push(batch, gammas);
            // 同じ呼び出しの採用時刻は、有効な行をすべて積んだ時点にそろえる。
            const auto rows = batch.state.ReadActiveRows();
            if (rows && rows->size(0) != count) {
                ANET_SYSTEM_ERROR("Episode capture BatchState::active rows=" << rows->size(0) << " expected " << count);
            }
            const auto active = rows ? rows->contiguous() : torch::Tensor();
            const auto* flags = rows ? active.const_data_ptr<bool>() : nullptr;
            pushed_steps_ += flags ? std::count(flags, flags + count, true) : count;
            const auto rewards = (batch.reward.dim() == 1 ? batch.reward : batch.reward.select(1, component_)).to(torch::kCPU).contiguous();
            const auto done = batch.next_state.done.to(torch::kCPU).contiguous();
            const auto truncated = batch.next_state.truncated.to(torch::kCPU).contiguous();
            const auto* step = rewards.const_data_ptr<float>();
            const auto* ended = done.const_data_ptr<bool>();
            const auto* cut = truncated.const_data_ptr<bool>();
            for (size_t i = 0; i < lanes_.size(); ++i) {
                if (flags && !flags[i]) continue;
                auto& lane = lanes_[i];
                ++lane.length;
                lane.total += step[i];
                lane.suffix += step[i];
                lane.rewards.push_back(step[i]);
                // 打ち切り直後には、元の ring の最後の1枠をリセット前の観測が使う。
                const auto retained = std::min(limit_, source_capacity_ - static_cast<int>(cut[i]));
                while (static_cast<int64_t>(lane.rewards.size()) > retained) {
                    lane.suffix -= lane.rewards.front();
                    lane.rewards.pop_front();
                }
                if (!ended[i] && !cut[i]) continue;
                if (!cut[i] || include_truncated_) {
                    // 全体か末尾に正の報酬の和がある候補について、末尾だけで順位を付けることを知らせる。
                    if (lane.length > retained && (lane.total > 0 || lane.suffix > 0)) {
                        LOG::warn_once() << "Top episode memory: episode length " << lane.length
                            << " exceeds the copyable length " << retained
                            << " (source_lane=" << i << " episode_count=" << lane.number
                            << " max_episode_length=" << max_length_ << " source_lane_capacity=" << source_capacity_
                            << "). Ranking and copy use its last " << retained << " steps.";
                    }
                    auto admission = memory_->Select({.source_lane = static_cast<int64_t>(i), .episode_count = lane.number,
                        .episode_reward_sum = lane.total, .suffix_reward_sum = lane.suffix,
                        .episode_length = lane.length, .end_step = pushed_steps_});
                    if (admission) memory_->Store(*admission, primary_->ExportLastEpisode(i, limit_), gammas[component_]);
                }
                ++lane.number;
                lane.length = 0;
                lane.total = lane.suffix = 0;
                lane.rewards.clear();
            }
        }
    private:
        struct Lane {
            int64_t number = 1;
            int64_t length = 0;
            double total = 0, suffix = 0;
            std::deque<float> rewards;
        };
    private:
        std::shared_ptr<TopEpisodeMemory> memory_;
        int64_t source_capacity_, max_length_, limit_;
        int component_;
        bool include_truncated_;
        int64_t pushed_steps_ = 0;
        std::vector<Lane> lanes_;
        std::mutex push_mutex_;
    };

    std::shared_ptr<ReplayBuffer> CreateEpisodeCapturingReplayBuffer(std::shared_ptr<EpisodeReplayBuffer> source,
        std::shared_ptr<TopEpisodeMemory> memory, int64_t lanes, int64_t source_lane_capacity,
        int64_t max_length, int component, bool include_truncated)
    {
        return std::make_shared<EpisodeCapturingReplayBuffer>(std::move(source), std::move(memory), lanes,
            source_lane_capacity, max_length, component, include_truncated);
    }

} // namespace anet::rl


// ======================================================
// 標準 ReplayBuffer の生成
// ======================================================

std::shared_ptr<EpisodeReplayBuffer> anet::rl::CreateReplayBuffer(
    const ReplayBufferConfig& config, const EnvSpec& env_spec, int64_t num_envs,
    torch::Device storage_device, bool pin_memory, std::optional<uint64_t> seed,
    std::unique_ptr<InitialPriorityEstimator> initial_priority_estimator)
{
    if (config.n_step < 1) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("n_step") << ": value=" << config.n_step
            << " expected >= 1");
    }
    // capacity の割り切れ補正
    int64_t capacity_per_env = config.capacity / num_envs;
    const int64_t actual_capacity = capacity_per_env * num_envs;
    const int64_t required_capacity_per_env =
        std::max<int64_t>({1, config.n_step, config.window_rule ? config.window_rule->GetLimit() : 1})
        + 1 + GetSeriesLookback(config.series_ranges);
    if (capacity_per_env < required_capacity_per_env) {
        ANET_SYSTEM_ERROR("ReplayBuffer capacity per env is too small. " << config.full_keys.GetFullKey("capacity") << "=" << config.capacity
            << " num_envs=" << num_envs << " capacity_per_env=" << capacity_per_env
            << " required_min=" << required_capacity_per_env);
    }
    // 抽選方法にかかわらず、指定単独で判定できる誤りを先に検出する。
    if (config.sampler_type != ReplaySamplerType::UNIFORM && config.sampler_type != ReplaySamplerType::PRIORITIZED) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("sampler_type") << "="
            << static_cast<int>(config.sampler_type) << "; expected UNIFORM or PRIORITIZED.");
    }
    const auto initial = config.per.initial_priority.mode;
    if (initial != ReplayInitialPriorityMode::FIXED && initial != ReplayInitialPriorityMode::MAX
        && initial != ReplayInitialPriorityMode::ACTOR_APPROX) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("per.initial_priority.mode") << "="
            << static_cast<int>(initial) << "; expected FIXED, MAX or ACTOR_APPROX.");
    }
    const auto norm = config.per.is_weight_norm_mode;
    if (norm != ReplayImportanceWeightNormMode::MAX && norm != ReplayImportanceWeightNormMode::MEAN
        && norm != ReplayImportanceWeightNormMode::NONE) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("per.is_weight_norm_mode") << "="
            << static_cast<int>(norm) << "; expected MAX, MEAN or NONE.");
    }
    if (!std::isfinite(config.per.alpha) || config.per.alpha < 0.0f) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("per.alpha") << "="
            << config.per.alpha << "; expected finite value >= 0.");
    }
    if (!std::isfinite(config.per.initial_priority.fixed.value) || config.per.initial_priority.fixed.value < 0.0f) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("per.initial_priority.fixed.value") << ": value=" << config.per.initial_priority.fixed.value
            << " expected finite value >= 0; use " << config.full_keys.GetFullKey("per.initial_priority.mode") << "=max for maximum initialization");
    }
    if (config.sampler_type == ReplaySamplerType::UNIFORM
        && config.per.initial_priority.mode != ReplayInitialPriorityMode::FIXED) {
        const auto mode = initial == ReplayInitialPriorityMode::MAX ? "max" : "actor_approx";
        ANET_SYSTEM_ERROR(config.full_keys.GetFullKey("per.initial_priority.mode") << "=" << mode
            << "; expected fixed for " << config.full_keys.GetFullKey("sampler_type") << "=UNIFORM.");
    }
    if (config.per.initial_priority.mode == ReplayInitialPriorityMode::ACTOR_APPROX
        && !initial_priority_estimator) {
        ANET_SYSTEM_ERROR(config.full_keys.GetFullKey("per.initial_priority.mode") << "=actor_approx requires InitialPriorityEstimator.");
    }
    if (capacity_per_env * num_envs != config.capacity) {
        LOG::info() << "ReplayBuffer capacity adjusted to be divisible by num_envs."
            << " " << config.full_keys.GetFullKey("capacity") << "=" << config.capacity
            << " actual_capacity=" << capacity_per_env * num_envs;
    }

    // 内部コンポーネントの構築
    auto queue_controller = CreateNStepQueueController(config.n_step);
    auto builder = CreateDefaultExperienceBuilder();

    std::shared_ptr<ReplayExperienceSampler> sampler;
    std::shared_ptr<ReplayPriorityStore> priority_store;
    if (config.sampler_type == ReplaySamplerType::UNIFORM) {
        sampler = std::make_shared<UniformSampler>(seed);
        priority_store = nullptr;
    } else {
        auto per = std::make_shared<PrioritizedSampler>(actual_capacity, config.per, seed);
        sampler = per;
        priority_store = per;
    }
    auto initial_priority_completer = CreateInitialPriorityCompleter(
        config, num_envs, std::move(initial_priority_estimator));

    auto extractor = std::make_shared<DefaultSampleExtractor>(config);

    return std::make_shared<DefaultReplayBuffer>(
        config, env_spec, num_envs, std::move(queue_controller), std::move(builder), sampler,
        priority_store, extractor, std::move(initial_priority_completer), storage_device, pin_memory);
}
