// default_dqn_agent.cpp

#include "default_dqn_agent.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <random>
#include <functional>
#include <memory>
#include <numeric>
#include <limits>
#include <sstream>
#include <torch/torch.h>
#include <cmath>
#include "anet/profile.hpp"
#include "anet/str_util.hpp"
#include "anet/nn_util.hpp"
#include "anet/tensor_util.hpp"
#include "anet/tensor_store.hpp"
#include "anet/tensor_check.hpp"
#include "anet/log.hpp"
#include "anet/random.hpp"
#include "anet/config.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/serialize.hpp"
#include "anet/intrinsic.hpp"
#include "anet/nn_head.hpp"
#include "dqn_heads.hpp"
#include "dqn_assembler.hpp"


using namespace anet::rl::dqn;
namespace LOG = anet::log;


// ======================================================
// 観測の変換
// ======================================================

constexpr char kPerceptionSeed[] = "perception";
constexpr char kPerceptionStructureTag[] = "perception.structure";
constexpr char kPerceptionDetailTag[] = "perception.detail";


// ======================================================
// チェックポイント
// ======================================================

// Agent全体の保存形式。第1版の識別子は既存primary checkpointのため保持する。
constexpr char kCheckpointFormatV1[] = "DefaultDQNAgent";

constexpr char kCheckpointFormatV2[] = "DefaultDQNAgent-2";
constexpr char kCheckpointIntrinsicV1[] = "DefaultDQNAgent;intrinsic";
constexpr char kCheckpointIntrinsicV2[] = "DefaultDQNAgent-2;intrinsic";
constexpr char kCheckpointFormatV3[] = "DefaultDQNAgent-3";
constexpr char kCheckpointIntrinsicV3[] = "DefaultDQNAgent-3;intrinsic";
constexpr char kCheckpointFormatV4[] = "DefaultDQNAgent-4";
constexpr char kCheckpointIntrinsicV4[] = "DefaultDQNAgent-4;intrinsic";


// ======================================================
// 内的報酬
// ======================================================

constexpr char kIntrinsicPrefix[] = "intrinsic.";
constexpr char kIntrinsicRewardScale[] = "intrinsic.reward_scaler.scale";
constexpr char kIntrinsicBonus[] = "intrinsic.bonus";
constexpr char kIntrinsicError[] = "intrinsic.error";
constexpr char kIntrinsicBonusMean[] = "intrinsic.bonus_mean";
constexpr char kIntrinsicBonusMax[] = "intrinsic.bonus_max";
constexpr char kIntrinsicBonusShare[] = "intrinsic.bonus_share";
constexpr char kIntrinsicBonusMin[] = "intrinsic.bonus_min";
constexpr char kIntrinsicBonusPosRatio[] = "intrinsic.bonus_pos_ratio";
constexpr char kIntrinsicLearnCount[] = "intrinsic.learn_count";
constexpr char kIntrinsicLearnSeed[] = "intrinsic.learn";
constexpr char kIntrinsicRndGraphPrefix[] = "intrinsic.rnd.";
constexpr char kNetworkStructureSuffix[] = ".net.structure";
constexpr char kNetworkDetailSuffix[] = ".net.detail";
constexpr const char* kSkipStructureTag = "skip.net.structure";
constexpr const char* kSkipDetailTag = "skip.net.detail";
constexpr char kStateValueStructureTag[] = "state_value.structure";
constexpr char kStateValueDetailTag[] = "state_value.detail";
constexpr char kStateValueSeedName[] = "state_value_network";
constexpr const char* kSkipNetworkSeed = "skip_network";


// 観測の全キーを同じ行順で取り出す。添字の転送はキー数によらず1回にまとめる。
static anet::TensorDict SelectActiveObservations(const anet::TensorDict& observations, const torch::Tensor& rows)
{
    ANET_PROFILE_FUNC();
    const auto indices = rows.to(observations.device());
    anet::TensorDict selected;
    for (const auto& [key, value] : observations) selected.Set(key, value.index_select(0, indices));
    return selected;
}

namespace {

    // ======================================================
    // 内的報酬の学習
    // ======================================================

    // 読み出し順はエポックごとに作る。分散時は、ためる側と学ぶ側の領域を交代で使う。
    class IntrinsicLearnRolloutBatcher {
    public:
        IntrinsicLearnRolloutBatcher(int64_t lanes, int64_t length, int64_t batch_size,
            int64_t steps, int64_t epochs, bool spread)
            : lanes_(lanes), length_(length), batch_size_(batch_size), total_steps_(steps),
              steps_per_epoch_(steps / epochs), spread_(spread),
              collecting_(length, false, lanes), training_(length, false, lanes) {}
    public:
        int64_t AppendAndLearn(const anet::TensorDict& observations,
            anet::rl::intrinsic::LifelongNoveltyEstimator& estimator, std::mt19937_64& random)
        {
            ANET_PROFILE_SCOPE(intrinsic_rollout_append);
            const auto count = observations.Size(0);
            const auto capacity = lanes_ * length_;
            int64_t learned = 0;
            // 境目をまたぐときは前の学習を完了し、残った行を次の先頭から積む。
            for (int64_t offset = 0; offset < count;) {
                const auto take = std::min(count - offset, capacity - collected_);
                if (take == lanes_ && collected_ % lanes_ == 0) {
                    collecting_.Append(observations);
                } else {
                    // 収集途中の lane から始め、rollout の境目をまたいだ分は次の周回で扱う。
                    std::vector<int64_t> lanes(take);
                    for (int64_t i = 0; i < take; ++i) lanes[i] = (collected_ + i) % lanes_;
                    anet::TensorDict rows;
                    for (const auto& [key, value] : observations) rows.Set(key, value.narrow(0, offset, take));
                    collecting_.AppendRows(rows, lanes, std::vector<uint8_t>(take));
                }
                offset += take;
                collected_ += take;
                if (spread_ && training_.GetTimeCount() != 0) {
                    learned += LearnSteps(training_, SpreadSteps(take), estimator, random);
                }
                if (collected_ != capacity) continue;
                if (spread_) {
                    training_.Clear();
                    std::swap(collecting_, training_);
                } else {
                    ANET_PROFILE_SCOPE(intrinsic_rollout_batch);
                    learned += LearnSteps(collecting_, total_steps_, estimator, random);
                    collecting_.Clear();
                }
                collected_ = 0;
                next_step_ = 0;
                spread_remainder_ = 0;
            }
            return learned;
        }
        void Reset()
        {
            collecting_.Clear();
            training_.Clear();
            collected_ = 0;
            next_step_ = 0;
            spread_remainder_ = 0;
        }
    private:
        int64_t SpreadSteps(int64_t count)
        {
            // 累積件数と総 step 数の積を作らず、割り切れなかった分だけを持ち越す。
            const auto capacity = lanes_ * length_;
            if (count == lanes_) {
                spread_remainder_ += (total_steps_ % length_) * lanes_;
                const auto steps = total_steps_ / length_ + spread_remainder_ / capacity;
                spread_remainder_ %= capacity;
                return steps;
            }
            int64_t steps = 0;
            for (int64_t i = 0; i < count; ++i) {
                spread_remainder_ += total_steps_ % capacity;
                steps += total_steps_ / capacity + spread_remainder_ / capacity;
                spread_remainder_ %= capacity;
            }
            return steps;
        }
        int64_t LearnSteps(const anet::LaneTimeTensorStore& source, int64_t steps,
            anet::rl::intrinsic::LifelongNoveltyEstimator& estimator, std::mt19937_64& random)
        {
            int64_t learned = 0;
            for (int64_t step = 0; step < steps; ++step, ++next_step_) {
                ANET_PROFILE_SCOPE(intrinsic_rollout_selection);
                // エポックの最初に全観測を並べ替え、以後は同じ並びを使う。
                const auto epoch_step = next_step_ % steps_per_epoch_;
                if (epoch_step == 0) {
                    order_.resize(lanes_ * length_);
                    std::iota(order_.begin(), order_.end(), int64_t{0});
                    std::shuffle(order_.begin(), order_.end(), random);
                }
                // 今回の区間だけを lane と時間の組に戻し、観測を取り出す。
                const auto first = epoch_step * batch_size_;
                batch_indices_.clear();
                batch_indices_.reserve(batch_size_);
                for (int64_t offset = 0; offset < batch_size_; ++offset) {
                    const auto index = order_.at(first + offset);
                    batch_indices_.push_back({.lane = index % lanes_, .time = index / lanes_});
                }
                const auto observations = source.Gather(batch_indices_);
                ANET_PROFILE_SCOPE_NEXT(intrinsic_learn);
                // 予定された step は消費し、optimizer が進んだ回数だけを返す。
                if (estimator.Learn(observations)) ++learned;
            }
            return learned;
        }
    private:
        const int64_t lanes_;
        const int64_t length_;
        const int64_t batch_size_;
        const int64_t total_steps_;
        const int64_t steps_per_epoch_;
        const bool spread_;
        anet::LaneTimeTensorStore collecting_;
        anet::LaneTimeTensorStore training_;
        std::vector<int64_t> order_;
        std::vector<anet::LaneTimeIndex> batch_indices_;
        int64_t collected_ = 0;
        int64_t next_step_ = 0;
        int64_t spread_remainder_ = 0;
    };
}

// Agent の内的報酬の State と処理をまとめ、設定は不変な値として保持する。
class DefaultDQNAgent::IntrinsicRewardCoordinator {
    using IntrinsicConfig = decltype(DefaultDQNAgentConfig::intrinsic);
public:
    IntrinsicRewardCoordinator(const IntrinsicConfig& config, bool learning_enabled,
        const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec, const torch::Device& device,
        anet::SeedMaker& seed_maker, const std::string& prefix, const ConfigFullKeyTable& keys,
        float reward_gamma, const std::string& gamma_key)
        : config_(config), learning_enabled_(learning_enabled)
    {
        if (config_.enabled)
            intrinsic_learn_random_.emplace(seed_maker.MakeNamedSeed(kIntrinsicLearnSeed));

        // 鍵は生成側が宣言し、部品を作らない場合も既知の未成立値を保つ。
        for (const auto& [key, value] : anet::rl::intrinsic::LifelongNoveltyEstimatorFactory::InitialDiagnostics())
            intrinsic_diagnostics_.try_emplace(std::string(kIntrinsicPrefix) + key, value);
        for (const auto* key : {kIntrinsicBonusMean, kIntrinsicBonusMax, kIntrinsicBonusShare,
            kIntrinsicBonusMin, kIntrinsicBonusPosRatio, kIntrinsicLearnCount})
            intrinsic_diagnostics_.try_emplace(key, std::numeric_limits<float>::quiet_NaN());

        // 内的報酬の推定器を初期化
        if (config_.enabled) {
            reward_scaler_ = RewardScalerFactory(config_.reward_scaler,
                prefix.substr(0, prefix.size() - std::string(".rnd").size()) + ".reward_scaler")
                .CreateRewardScaler(reward_gamma, batch_env_spec.num_envs, gamma_key);
            if (learning_enabled_) {
                if (config_.learn.mode == DefaultDQNAgentConfig::kIntrinsicLearnRollout) {
                    const auto& rollout = config_.learn.rollout;
                    const auto steps = ValidateRolloutSteps(batch_env_spec.num_envs, keys);
                    rollout_.emplace(batch_env_spec.num_envs, rollout.length, rollout.batch_size,
                        steps, rollout.epochs, rollout.use_spread);
                } else if (batch_env_spec.num_envs < config_.learn.intake.batch_size) {
                    ANET_SYSTEM_ERROR(keys.GetFullKey("intrinsic.learn.intake.batch_size") << "=" << config_.learn.intake.batch_size
                        << " exceeds num_envs=" << batch_env_spec.num_envs
                        << "; expected " << keys.GetFullKey("intrinsic.learn.intake.batch_size") << " <= run.train.num_envs when "
                        << keys.GetFullKey("learner.enabled") << "=true.");
                } else {
                    intake_batch_size_key_ = keys.GetFullKey("intrinsic.learn.intake.batch_size");
                }
            }
            lifelong_novelty_ = anet::rl::intrinsic::LifelongNoveltyEstimatorFactory::Create(
                config_.rnd, prefix,
                env_spec.state_spec.obs_spec, device, seed_maker);
            intrinsic_beta_.emplace(config_.beta);
            // 学習の入口を通らない評価専用 Run にも、現在の Run の開始時点の β を用意する。
            last_intrinsic_beta_ = intrinsic_beta_->Evaluate(0);
            intrinsic_diagnostics_.at(kIntrinsicLearnCount).store(0.0f, std::memory_order_relaxed);
            if (!learning_enabled_)
                LOG::info_once() << keys.GetFullKey("intrinsic.enabled") << "=true with "
                    << keys.GetFullKey("learner.enabled") << "=false: intrinsic scoring and training are suspended.";
        }
    }

    bool IsEnabled() const { return static_cast<bool>(lifelong_novelty_); }
    void RecordNetworkStructure(const anet::nn::NetworkGraphVizConfig& detail) const
    {
        if (!lifelong_novelty_) return;
        const auto logger = anet::MetricsLogger::Instance();
        for (const auto& [role, graph] : lifelong_novelty_->MakeNetworkGraphs({}))
            logger->Log(kIntrinsicRndGraphPrefix + role + kNetworkStructureSuffix, *graph);
        for (const auto& [role, graph] : lifelong_novelty_->MakeNetworkGraphs(detail))
            logger->Log(kIntrinsicRndGraphPrefix + role + kNetworkDetailSuffix, *graph);
    }
    std::string ScalerStateKind() const { return reward_scaler_ ? reward_scaler_->StateKind() : RewardScaler::kConstantState; }

    void AdvanceBeta(const StepCounts& counts)
    {
        // 学習停止中も Run の予定を進める。推定器と診断値の更新は学習有効時に限る。
        if (lifelong_novelty_)
            last_intrinsic_beta_ = intrinsic_beta_->Evaluate(counts.exp_step);
    }

    bool IsLearningEnabled() const { return lifelong_novelty_ && learning_enabled_; }

    float Beta() const { return last_intrinsic_beta_.value_or(0.0f); }

    torch::Tensor ScoreBonus(const BatchExperience& batch_exp, const torch::Tensor& scaled_rewards,
        const std::optional<torch::Tensor>& active, const torch::Tensor& rows, torch::Tensor* component)
    {
        ANET_PROFILE_FUNC();

        // 生の観測を選んで採点する。次観測だけは終端のボーナスをマスクする。
        ANET_PROFILE_SCOPE(estimate);
        const auto& intrinsic_observations = SelectObservations(batch_exp);
        const bool suppress_bonus = lifelong_novelty_->SuppressesBonus();
        const auto alpha = lifelong_novelty_->Estimate(intrinsic_observations);
        ANET_PROFILE_SCOPE_NEXT(bonus);
        auto unscaled = CalculateBonus(alpha, 1.0f, batch_exp.next_state.done,
            UsesDoneMask(), BonusMaskOperation::Copy);
        // 割引和を保持するスケーラには元の lane 番号で渡す。
        if (active) {
            unscaled = torch::zeros({ active->numel() }, unscaled.options())
                .index_copy_(0, rows.to(unscaled.device()), unscaled);
        }
        auto scaled = reward_scaler_->Scale(unscaled, active);
        if (suppress_bonus) scaled = torch::zeros_like(scaled);
        const auto full_bonus = *last_intrinsic_beta_ * scaled;
        if (component) *component = scaled;

        // ボーナスの診断値を公開する。比率の分母には加算前の外的報酬を使う。
        ANET_PROFILE_SCOPE_NEXT(diagnostics);
        const auto bonus = active ? full_bonus.index_select(0, rows.to(full_bonus.device())) : full_bonus;
        const auto external = active ? scaled_rewards.index_select(0, rows.to(scaled_rewards.device())) : scaled_rewards;
        const float bonus_sum = bonus.abs().sum().item<float>();
        const float denominator = external.abs().sum().item<float>() + bonus_sum;
        intrinsic_diagnostics_.at(kIntrinsicBonusMean).store(bonus.mean().item<float>(), std::memory_order_relaxed);
        intrinsic_diagnostics_.at(kIntrinsicBonusMax).store(bonus.max().item<float>(), std::memory_order_relaxed);
        intrinsic_diagnostics_.at(kIntrinsicBonusMin).store(bonus.min().item<float>(), std::memory_order_relaxed);
        intrinsic_diagnostics_.at(kIntrinsicBonusPosRatio).store((bonus > 0.0f).to(torch::kFloat32).mean().item<float>(),
            std::memory_order_relaxed);
        intrinsic_diagnostics_.at(kIntrinsicBonusShare).store(denominator > 0.0f ? bonus_sum / denominator
            : std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed);
        return full_bonus;
    }

    void Learn(const BatchExperience& batch_exp)
    {
        if (!lifelong_novelty_ || !learning_enabled_) return;
        const auto& intrinsic_observations = SelectObservations(batch_exp);
        if (rollout_)
            intrinsic_learn_count_ += rollout_->AppendAndLearn(intrinsic_observations, *lifelong_novelty_, *intrinsic_learn_random_);
        else
            LearnIntake(intrinsic_observations);

        // 補助学習後の推定器の診断値を公開する。
        intrinsic_diagnostics_.at(kIntrinsicLearnCount).store(static_cast<float>(intrinsic_learn_count_), std::memory_order_relaxed);
        for (const auto& [key, value] : lifelong_novelty_->Diagnostics())
            intrinsic_diagnostics_.at(std::string(kIntrinsicPrefix) + key).store(value, std::memory_order_relaxed);
    }

    void LearnIntake(const anet::TensorDict& intrinsic_observations)
    {
        // 経験件数に比例したcreditを貯め、同じintakeのlaneを重複なくk件ずつ渡す。
        const auto num_lanes = intrinsic_observations.Size(0);
        const auto batch_size = config_.learn.intake.batch_size;
        intrinsic_learn_credit_ += static_cast<float>(num_lanes) * config_.learn.intake.ratio / batch_size;
        if (intrinsic_learn_credit_ >= 1.0f) {
            // 抽選できない回は未消費分を持ち越し、設定の見直しを Agent ごとに一度だけ促す。
            if (num_lanes < batch_size) {
                if (!warned_short_intake_) {
                    anet::log::warn() << "Intrinsic learning deferred: " << intake_batch_size_key_
                        << "=" << batch_size << " exceeds active rows=" << num_lanes << ".";
                    warned_short_intake_ = true;
                }
                return;
            }
            ANET_PROFILE_SCOPE(intrinsic_selection);
            std::vector<int64_t> lanes(num_lanes);
            std::iota(lanes.begin(), lanes.end(), 0);
            std::shuffle(lanes.begin(), lanes.end(), *intrinsic_learn_random_);
            auto indices = torch::tensor(lanes, torch::kInt64);
            // indexのdevice転送はstepループの前にまとめ、CUDAにはpinnedから非同期で送る。
            if (intrinsic_observations.device().is_cuda())
                indices = indices.pin_memory().to(intrinsic_observations.device(), true);
            for (int64_t offset = 0; offset + batch_size <= num_lanes && intrinsic_learn_credit_ >= 1.0f;
                offset += batch_size) {
                ANET_PROFILE_SCOPE(intrinsic_learn);
                anet::TensorDict observations;
                const auto selected = indices.narrow(0, offset, batch_size);
                for (const auto& [key, value] : intrinsic_observations)
                    observations.Set(key, value.index_select(0, selected));
                if (lifelong_novelty_->Learn(observations)) ++intrinsic_learn_count_;
                // warm-upの未実行分も消費し、明けたときに追いつき学習をしない。
                intrinsic_learn_credit_ -= 1.0f;
            }
        }

    }
public:
    int64_t Save(anet::OutputArchive& archive) const
    {
        int64_t total_size = 0;
        // RND本体に続けて、Coordinatorのcredit・lane抽選の乱数状態・累計成功回数を保存する。
        // 読込時にRND本体の書式検査で異なる形式を拒否できるよう、本体を先に置く。
        if (lifelong_novelty_) {
            total_size += lifelong_novelty_->Save(archive);
            total_size += archive.Write(intrinsic_learn_credit_);
            std::ostringstream random_state;
            random_state << *intrinsic_learn_random_;
            total_size += archive.Write(random_state.str());
            total_size += archive.Write(intrinsic_learn_count_);
            total_size += reward_scaler_->Save(archive);
        }
        return total_size;
    }
    void Load(anet::InputArchive& in)
    {
        // RND本体に続けて、Coordinatorのcredit・lane抽選の乱数状態・累計成功回数を復元し、診断へ反映する。
        // 異なる形式をCoordinatorの状態として読む前に拒否するため、RND本体の書式検査を先に行う。
        if (lifelong_novelty_) {
            lifelong_novelty_->Load(in);
            in.Read(intrinsic_learn_credit_);
            if (!std::isfinite(intrinsic_learn_credit_) || intrinsic_learn_credit_ < 0.0f)
                ANET_SYSTEM_ERROR("Invalid intrinsic learning credit=" << intrinsic_learn_credit_ << "; expected finite value >= 0.");
            std::string random_state;
            in.Read(random_state);
            std::istringstream random_stream(random_state);
            if (!(random_stream >> *intrinsic_learn_random_))
                ANET_SYSTEM_ERROR("Invalid intrinsic learning RNG state in checkpoint; expected mt19937_64 state.");
            in.Read(intrinsic_learn_count_);
            if (intrinsic_learn_count_ < 0)
                ANET_SYSTEM_ERROR("Invalid intrinsic learn_count=" << intrinsic_learn_count_ << "; expected value >= 0.");
            intrinsic_diagnostics_.at(kIntrinsicLearnCount).store(
                static_cast<float>(intrinsic_learn_count_), std::memory_order_relaxed);
            for (const auto& [key, value] : lifelong_novelty_->Diagnostics())
                intrinsic_diagnostics_.at(std::string(kIntrinsicPrefix) + key).store(value, std::memory_order_relaxed);
            reward_scaler_->Load(in);
            if (rollout_) rollout_->Reset();
        }
    }
public:
    std::optional<float> GetScalar(const std::string& key) const
    {
        if (key == kIntrinsicRewardScale)
            return reward_scaler_ ? reward_scaler_->GetScalar(RewardScaler::kKeyScale) : std::optional<float>(std::numeric_limits<float>::quiet_NaN());
        const auto it = intrinsic_diagnostics_.find(key);
        if (it == intrinsic_diagnostics_.end()) return std::nullopt;
        if (!config_.enabled || !learning_enabled_) return std::numeric_limits<float>::quiet_NaN();
        return it->second.load(std::memory_order_relaxed);
    }
public:
    static std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> CreateStepDiagnosticsProvider(
        const AgentStepDiagnosticsRequest& request,
        std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> base,
        std::shared_ptr<std::shared_mutex> mutex,
        std::shared_ptr<const IntrinsicRewardCoordinator> self);
private:
    int64_t ValidateRolloutSteps(int64_t lanes, const ConfigFullKeyTable& keys) const
    {
        // lane 数から、rollout 全体で必要になる実数の step 数を求める。
        const auto& rollout = config_.learn.rollout;
        const auto observations = lanes * rollout.length;
        const double steps = static_cast<double>(observations) * rollout.ratio / rollout.batch_size;
        const double nearest = std::round(steps);
        constexpr double kRelativeTolerance = 1e-6;
        const auto describe = [&] {
            std::ostringstream text;
            text << "num_envs=" << lanes << " * " << keys.GetFullKey("intrinsic.learn.rollout.length") << "=" << rollout.length
                << " * " << keys.GetFullKey("intrinsic.learn.rollout.ratio") << "=" << rollout.ratio
                << " / " << keys.GetFullKey("intrinsic.learn.rollout.batch_size") << "=" << rollout.batch_size
                << " gives " << steps << " step(s) per rollout";
            return text.str();
        };
        // 許容誤差内の正の整数に限って、実行する step 数として使う。
        if (nearest < 1.0 || nearest >= static_cast<double>(std::numeric_limits<int64_t>::max())
            || std::abs(steps - nearest) > steps * kRelativeTolerance)
            ANET_SYSTEM_ERROR(describe() << "; expected a positive integer step count representable by int64_t.");
        const auto count = static_cast<int64_t>(nearest);
        // エポックを均等に分け、各エポックで同じ観測を繰り返さずに済むことを確かめる。
        if (count % rollout.epochs != 0 || count / rollout.epochs > observations / rollout.batch_size)
            ANET_SYSTEM_ERROR(describe() << "; expected divisibility by "
                << keys.GetFullKey("intrinsic.learn.rollout.epochs") << "=" << rollout.epochs
                << " and at most " << observations << " observations per epoch.");
        return count;
    }

    bool UsesNextState() const
    {
        return config_.observation == DefaultDQNAgentConfig::kIntrinsicObservationNextState;
    }

    bool UsesDoneMask() const { return UsesNextState() && config_.use_done_mask; }

    const anet::TensorDict& SelectObservations(const BatchExperience& experience) const
    {
        return UsesNextState() ? experience.next_state.obs : experience.state.obs;
    }
private:
    enum class BonusMaskOperation { Copy, InPlace };
private:
    static torch::Tensor CalculateBonus(const torch::Tensor& multipliers, float beta,
        const torch::Tensor& done, bool mask, BonusMaskOperation operation)
    {
        auto bonus = beta * (multipliers - 1.0f);
        if (mask) {
            // 学習側の複製と Trace 側の書き換えを保ち、式と mask の判定を共有する。
            if (operation == BonusMaskOperation::Copy) bonus = bonus.masked_fill(done, 0.0f);
            else bonus.masked_fill_(done, 0.0f);
        }
        return bonus;
    }
    std::map<std::string, torch::Tensor> ScoreTrace(intrinsic::LifelongNoveltyEstimator& estimator,
        std::optional<float> beta, const BatchExperience& experience, torch::Tensor* component = nullptr) const
    {
        auto result = estimator.EstimateWithoutUpdate(SelectObservations(experience));
        std::map<std::string, torch::Tensor> values;
        for (auto& [key, value] : result.diagnostics)
            values.emplace(std::string(kIntrinsicPrefix) + key, std::move(value));
        auto bonus = torch::full_like(result.multipliers, std::numeric_limits<float>::quiet_NaN());
        if (beta) {
            const bool mask = UsesDoneMask();
            const auto raw = CalculateBonus(result.multipliers, 1.0f,
                mask ? experience.next_state.done.to(torch::kCPU) : torch::Tensor{}, mask, BonusMaskOperation::InPlace);
            auto scaled = reward_scaler_->ScaleWithoutUpdate(raw);
            if (estimator.SuppressesBonus()) scaled = torch::zeros_like(scaled);
            if (component) *component = scaled;
            bonus = *beta * scaled;
            bonus.masked_fill_(~torch::isfinite(values.at(kIntrinsicError)), std::numeric_limits<float>::quiet_NaN());
        }
        values.emplace(kIntrinsicBonus, std::move(bonus));
        return values;
    }
private:
    const IntrinsicConfig config_;
    const bool learning_enabled_;
    std::string intake_batch_size_key_;
    bool warned_short_intake_ = false;
    std::unique_ptr<anet::rl::intrinsic::LifelongNoveltyEstimator> lifelong_novelty_;
    std::unique_ptr<RewardScaler> reward_scaler_;
    std::optional<anet::ProfiledValue<float>> intrinsic_beta_;
    std::optional<float> last_intrinsic_beta_; ///< 構築時は exp step 0、以後は学習の入口が直近に評価した値。checkpointには保存しない。
    float intrinsic_learn_credit_ = 0.0f; ///< Coordinatorが更新する補助学習の未消費credit。
    int64_t intrinsic_learn_count_ = 0; ///< optimizerが実際に進んだ累計step数。
    std::optional<std::mt19937_64> intrinsic_learn_random_; ///< 有効時だけ作るlane抽選のResource。
    std::optional<IntrinsicLearnRolloutBatcher> rollout_;
    std::map<std::string, std::atomic<float>> intrinsic_diagnostics_; ///< キーは構築時に固定。UI は値だけ読む。
};

void DefaultDQNAgent::IntrinsicRewardCoordinatorDeleter::operator()(IntrinsicRewardCoordinator* value) const
{
    delete value;
}


// ======================================================
// DefaultDQNAgent
// ======================================================

DefaultDQNAgent::DefaultDQNAgent(
    const DefaultDQNAgentConfig& config
    , const anet::nn::NetworkConfig& net_config
    , const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec, const torch::Device device
    , std::optional<seed_t> seed)
    : AgentBase(device, batch_env_spec, env_spec, seed)
    , config_(config)
{
    // 直接DTOを渡す構築経路でも、有効化時は未指定のJを資源構築前に拒否する。
    if (config_.skip.enabled && config_.skip.max_length < 1) {
        ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey("skip.max_length") << "=" << config_.skip.max_length
            << "; expected explicit value >= 1 when " << config_.GetFullKey("skip.enabled") << "=true.");
    }
    ANET_LOG_DEBUG("seed=" << GetSeed());

    // ログ：パラメータ記録
    LOG::info() << "DefaultDQNAgent config=" << config_.ToString();
    anet::MetricsLogger::Instance()->Log(config_);
    anet::MetricsLogger::Instance()->Log("net.body", net_config.ToJson());

	// 割引率gammaと実効ホライズンのログ
    {
        // 実効ホライズン (Effective Horizon) = 1 / (1 - gamma)
        // gamma=0.9 -> 10 steps, 0.99 -> 100 steps, 0.995 -> 200 steps
        float g = anet::ProfiledValue<float>(config_.learner.gamma).Evaluate(0);
        float horizon = (std::abs(g - 1.0f) < 1e-6) ? -1.0f : (1.0f / (1.0f - g));

        //時系列の重みが約37%に減衰するまでのSTEP数
        if (horizon > 0) {
            LOG::info() << GetInitialProfiledValueKey(config_.learner.gamma) << "=" << g
                << " (EffectiveHorizon: " << static_cast<int>(horizon) << " steps)";
        } else {
            LOG::info() << GetInitialProfiledValueKey(config_.learner.gamma) << "=" << g << " (Effective Horizon: Infinite)";
        }
    }

    // seed
    anet::SeedMaker seed_maker(GetSeed());
    auto replay_seed = seed_maker.MakeNamedSeed("replaybuffer");
    auto learner_seed = seed_maker.MakeNamedSeed("learner");
    auto network_seed = seed_maker.MakeNamedSeed("network");
    const bool is_distributional = config_.quantile_mode != ActionPolicyConfig::kQuantileModeNone;

    // 無効時も既知の診断キーを保つ。可変の State は Coordinator に集める。
    const auto& intrinsic_gamma = config_.learner.GetIntrinsicGammaConfig();
    const float initial_intrinsic_gamma = anet::ProfiledValue<float>(intrinsic_gamma).Evaluate(0);
    intrinsic_.reset(new IntrinsicRewardCoordinator(config_.intrinsic, config_.learner.enabled,
        batch_env_spec, env_spec, device_, seed_maker, config_.GetConfigPrefix() + ".intrinsic.rnd",
        config_.GetFullKeys(), initial_intrinsic_gamma, GetInitialProfiledValueKey(intrinsic_gamma)));

    // RewardScaler生成
    anet::rl::RewardScalerFactory reward_scaler_factory(config_.reward_scaler);
    const auto& gamma = config_.learner.gamma;
    this->reward_scaler_ = reward_scaler_factory.CreateRewardScaler(anet::ProfiledValue<float>(gamma).Evaluate(0), batch_env_spec.num_envs,
        GetInitialProfiledValueKey(gamma));

    const auto& observations = env_spec.state_spec.obs_spec;
    if (observations.contains(kActionSeriesKey)) {
        ANET_SYSTEM_ERROR("Actor observation key conflicts with series key=" << kActionSeriesKey << ".");
    }
    const auto action_specs = MakeActionSeriesSpecs(env_spec.action_spec);
    perception_ = std::make_unique<anet::ForwarderBuilder>(
        config_.perception_config, config_.GetConfigPrefix() + ".perception",
        seed_maker.MakeNamedSeed(kPerceptionSeed));
    // 受入れが変えてよいのはキーの数だけ。SetSpec の宣言は Frame に引き継がない。
    frame_intake_ = perception_->BuildForwarder(MakeFrameWithStatsUpdateRequest(), observations);
    // 経験ごとの問い合わせでは並びをたどらず、組み立てた受入れの判定を使う。
    updates_intake_state_ = frame_intake_->UpdatesStateFromInput();
    const auto& output = frame_intake_->GetOutputSpecs();
    if (output.empty()) ANET_SYSTEM_ERROR("FrameWithStatsUpdate output must retain at least one key.");
    for (const auto& [key, spec] : output) {
        if (!observations.contains(key)) ANET_SYSTEM_ERROR("FrameWithStatsUpdate output has unknown key='" << key << "'.");
    }
    frame_specs_ = observations;
    std::vector<std::string> excluded;
    int64_t bytes_per_row = 0;
    for (const auto& [key, spec] : observations) {
        if (output.contains(key)) continue;
        frame_specs_.erase(key);
        // 採点と学習が動く内的報酬は受入れ前の観測一式を使う。正規化は並びの順序に従う。
        if (!intrinsic_->IsLearningEnabled() && !frame_intake_->ReadsInput(key))
            optional_observation_keys_.push_back(key);
        excluded.push_back(key);
        bytes_per_row += spec.CalcFlattenDim() * c10::elementSize(spec.dtype);
    }
    anet::RequireSameSpecs(frame_specs_, output, anet::SpecMatch::ShapeAndDtype, "FrameWithStatsUpdate output");
    if (!excluded.empty()) {
        std::ranges::sort(excluded);
        LOG::info() << "DefaultDQN: Frame excludes observation keys=" << anet::json(excluded).dump()
            << " bytes_per_row=" << bytes_per_row;
    }

    // 可視化の出力 spec を NN の基準にする。
    const auto& frame_specs = frame_specs_;
    const auto request = MakePerceptionFromSeriesRequest();
    visualization_perception_ = perception_->BuildForwarder(request, frame_specs, action_specs);
    // 履歴を動かす前に、Actor の束と出力の spec を試作用の Forwarder で照合する。
    const auto probe_actor = perception_->BuildForwarder(request, frame_specs, action_specs);
    const auto ranges = probe_actor->GetRequiredSeries();
    ValidateActionMaskSpec(env_spec, probe_actor.get());
    anet::GetSeriesLookback(ranges);
    anet::RequireSameSpecs(probe_actor->GetInputSpecs(), anet::MakeSeriesSpecs(frame_specs, action_specs, ranges),
        anet::SpecMatch::All, "Actor series input");
    anet::RequireSameSpecs(visualization_perception_->GetOutputSpecs(), probe_actor->GetOutputSpecs(),
        anet::SpecMatch::All, "Actor perception output");


    // ------------------------------------------------------------
    // HeadFactory の準備
    // ------------------------------------------------------------

    auto head_factory = SelectHeadFactory();

    // DTO にある設定データから、用途が参照する不変 Resource を構築する。
    for (const auto& [key, data] : config_.nn_forward) {
        forward_configs_.emplace(key, std::make_shared<const anet::nn::NetworkForwardConfig>(
            config_.MakeForwardConfigKey(key), data));
    }
    auto network_obs_spec = visualization_perception_->GetOutputSpecs();
    // IQN の taus は Perception に含めず、Network の入力 spec に足す。
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        anet::TensorSpec tau_spec;
        tau_spec.type = anet::SpaceType::Vector;
        tau_spec.shape = { config_.learner.iqn.current_taus.num_taus };
        tau_spec.dtype = torch::kFloat32;
        tau_spec.num_classes = 0;
        network_obs_spec[anet::rl::dqn::kKey_Taus] = tau_spec;
    }


    // NetworkModel生成
    std::optional<SkipNetworkDefinition> skip_definition;
    if (config_.skip.enabled) {
        skip_definition.emplace(SkipNetworkDefinition{
            .config = config_.skip,
            .network_config = anet::nn::NetworkConfig(config_.skip_net, "DefaultDQNAgent.skip.net"),
            .head_factory = std::make_shared<SkipHeadFactory>(n_actions_, config_.skip.max_length,
                config_.skip.network_mode, config_.quantile_mode, config_.qr.num_quantiles,
                config_.skip.head.init, config_.skip.head.projection),
            .seed = seed_maker.MakeNamedSeed(kSkipNetworkSeed)});
    }
    std::optional<StateValueNetworkDefinition> state_value;
    if (config_.state_value.enabled) {
        state_value.emplace(StateValueNetworkDefinition{
            .network_config = anet::nn::NetworkConfig(config_.state_value.net, "DefaultDQNAgent.state_value.net"),
            .head_factory = std::make_shared<StateValueHeadFactory>(config_.head.init),
            .seed = seed_maker.MakeNamedSeed(kStateValueSeedName)});
    }
    this->model_ = std::make_unique<NetworkModel>(
        config_.model, device_,
        net_config, network_obs_spec, n_actions_, head_factory,
        is_distributional, network_seed, skip_definition ? &*skip_definition : nullptr,
        state_value ? &*state_value : nullptr
    );

    // target用のランダム探索は全有効端点で禁止する。
    if (config_.target_policy.policy_type == "EpsilonGreedy") {
        auto epsilon = config_.target_policy.epsilon;
        epsilon.max_value = 0.0f;
        anet::detail::ValidateProfiledValueConfig(epsilon);
    }

    // ActionPolicy生成
    this->target_policy_ = DqnComponentAssembler::CreateActionPolicy(config_.target_policy, config_.quantile_mode, false, num_envs_, device_);

    InitializeLearner(batch_env_spec, env_spec, replay_seed, learner_seed);
    RecordNetworkStructure(*visualization_perception_);

    // load
    if (!config_.auto_load_file.empty()) {
        LOG::info() << "Auto-loading network from file: " << config_.auto_load_file;
        LoadNetwork(config_.auto_load_file);
	}
}

std::shared_ptr<anet::nn::NetworkHeadFactory> DefaultDQNAgent::SelectHeadFactory() const
{
    auto extrinsic = DqnComponentAssembler::CreateHeadFactory(config_.quantile_mode, config_.head.use_dueling,
        n_actions_, config_.qr.num_quantiles, config_.head.init, config_.head.projection);
    if (!config_.learner.intrinsic.decomposed) return extrinsic;
    const auto& head = config_.intrinsic.value.head;
    auto intrinsic = DqnComponentAssembler::CreateHeadFactory(config_.quantile_mode, head.use_dueling,
        n_actions_, config_.qr.num_quantiles, head.init, head.projection);
    return std::make_shared<DecomposedHeadFactory>(std::move(extrinsic), std::move(intrinsic),
        head.input_mode == DefaultDQNAgentConfig::kHeadInputDedicated, head.use_dueling, config_.GetFullKey("intrinsic.value.head.input_mode"));
}

void DefaultDQNAgent::RecordNetworkStructure(const anet::SpecForwarder& visualization) const
{
    auto structure = visualization.MakeGraphViz(false);
    auto detail = visualization.MakeGraphViz(true);
    if (!structure || !detail) {
        ANET_SYSTEM_ERROR(kForwardKindPerceptionFromSeries << ": expected both perception diagrams.");
    }
    anet::MetricsLogger::Instance()->Log(kPerceptionStructureTag, *structure);
    anet::MetricsLogger::Instance()->Log(kPerceptionDetailTag, *detail);
    // Network グラフ可視化
    {
        const auto& net = *model_->GetOnlineNetwork();
        auto structure_view = net.MakeGraphViz(anet::nn::NetworkGraphVizConfig{});
        anet::MetricsLogger::Instance()->Log("net.structure", *structure_view);
        auto detail_view = net.MakeGraphViz(config_.nn_viz);
        anet::MetricsLogger::Instance()->Log("net.detail", *detail_view);
        if (const auto skip = model_->GetSkipOnlineNetwork()) {
            anet::MetricsLogger::Instance()->Log(kSkipStructureTag, *skip->MakeGraphViz(anet::nn::NetworkGraphVizConfig{}));
            anet::MetricsLogger::Instance()->Log(kSkipDetailTag, *skip->MakeGraphViz(config_.nn_viz));
        }
        if (const auto& value = model_->GetStateValueNetworks().value) {
            anet::MetricsLogger::Instance()->Log(kStateValueStructureTag, *value->MakeGraphViz({}));
            anet::MetricsLogger::Instance()->Log(kStateValueDetailTag, *value->MakeGraphViz(config_.nn_viz));
        }
        intrinsic_->RecordNetworkStructure(config_.nn_viz);
    }

}

void DefaultDQNAgent::InitializeLearner(const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec,
    anet::seed_t replay_seed, anet::seed_t learner_seed)
{
    // 解決済みのbootstrap方策をログへ示し、平均と経験分位のsoft targetを区別する。
    const auto risk_score = target_policy_->GetRiskScoreSpec();
    std::ostringstream munchausen_info;
    munchausen_info << " munchausen=" << (config_.learner.munchausen.enabled ? "on" : "off")
        << " log_policy_mode=" << config_.learner.munchausen.log_policy_mode
        << " score_source=" << (risk_score ? "risk_biased" : "mean");
    if (risk_score) munchausen_info << " risk_tau=" << risk_score->tau << " use_tail_mean=" << risk_score->use_tail_mean;

    // Noisy parameter がある Network にだけ、probe の固定用途を構築時に準備する。
    std::shared_ptr<const anet::nn::NetworkForwardConfig> noisy_probe_config;
    if (!model_->GetOnlineNetwork()->GetNoisyParameterEntries().empty()) {
        auto data = forward_configs_.at(config_.learner.current.nn_forward_key)->GetConfigData();
        data.Set("noisy.mode", "sample");
        data.Set("noisy.hold", "call");
        data.Set("noisy.share", "batch");
        noisy_probe_config = std::make_shared<const anet::nn::NetworkForwardConfig>(
            MakeNetworkForwardConfigKey("noisy_probe"), data);
    }

    // Learner は Sample の範囲を決め、可視化と同じ出力か照合する。
    const LearnerPerceptionSetup perception_setup{
        .builder = *perception_,
        .frame_specs = frame_specs_,
        .expected_specs = visualization_perception_->GetOutputSpecs(),
    };
    learner_ = DqnComponentAssembler::CreateLearner(config_.quantile_mode, config_.qr.num_quantiles, config_.learner,
        *model_, batch_env_spec, env_spec, device_, replay_seed, GetSeed(), target_policy_,
        &perception_setup, LearnerForwardResources{
            .current = *forward_configs_.at(config_.learner.current.nn_forward_key),
            .target = *forward_configs_.at(config_.learner.target.nn_forward_key)},
        learner_seed, noisy_probe_config, munchausen_info.str());
}

int64_t DefaultDQNAgent::Save(anet::OutputArchive& archive) const
{
    ANET_PROFILE_FUNC();
	std::shared_lock<std::shared_mutex> lock(*mutex_);

	int64_t total_size = 0;

    // ヘッダ
    anet::ArchiveHeader header;
    header.info = config_.skip.enabled ? kCheckpointFormatV2 : kCheckpointFormatV1;
    if (intrinsic_->IsEnabled())
        header.info = config_.skip.enabled ? kCheckpointIntrinsicV2 : kCheckpointIntrinsicV1;
    const bool has_scaler_state = reward_scaler_->StateKind() != RewardScaler::kConstantState;
    const bool extended = config_.state_value.enabled || has_scaler_state || config_.learner.intrinsic.decomposed || intrinsic_->ScalerStateKind() != RewardScaler::kConstantState;
    if (extended) header.info = intrinsic_->IsEnabled() ? kCheckpointIntrinsicV3 : kCheckpointFormatV3;
    if (config_.state_value.enabled) header.info = intrinsic_->IsEnabled() ? kCheckpointIntrinsicV4 : kCheckpointFormatV4;
    auto header_size = archive.Write(header);
	total_size += header_size;

    // V 無効時の checkpoint は、使わない V の構成を含めず従来の大きさに保つ。
    auto settings = config_.ToJson();
    if (!config_.state_value.enabled) {
        for (auto it = settings.begin(); it != settings.end();) {
            if (it.key().starts_with("state_value.") || it.key().starts_with("learner.state_value."))
                it = settings.erase(it);
            else ++it;
        }
    }
    auto config_size = archive.Write(settings.dump(2));
	total_size += config_size;
    if (extended) {
        // Networkを読む前に検査できる構成の契約を、payloadから独立して保存する。
        total_size += archive.Write(config_.skip.enabled);
        total_size += archive.Write(config_.learner.intrinsic.decomposed);
        total_size += archive.Write(config_.learner.intrinsic.feature_gradient);
        total_size += archive.Write(reward_scaler_->StateKind());
        total_size += archive.Write(intrinsic_->ScalerStateKind());
    }

    /// @todo state_dim_やn_actions_の永続化対応(NN整合チェックで必要)
    /// @todo ObservationNormalizerの永続化対応

    // Network(policy_net/target_net)
	auto model_size = model_->Save(archive);
	total_size += model_size;

    // Learner(Adam)
    auto adam_size = learner_->Save(archive);
	total_size += adam_size;

    total_size += intrinsic_->Save(archive);
    if (extended) total_size += reward_scaler_->Save(archive);

    // ログ
    LOG::info() << "DefaultDQNAgent Serialized. total_size=" << anet::FormatWithCommas(total_size)
        << " config_size=" << anet::FormatWithCommas(config_size)
        << " adam_size=" << anet::FormatWithCommas(adam_size)
        << " model_size=" << anet::FormatWithCommas(model_size);

    return total_size;
}

void DefaultDQNAgent::LoadNetwork(const std::string& filename)
{
	std::ifstream ifs(filename, std::ios::binary);
    if (!ifs) {
        LOG::info() << "cwd=" << std::filesystem::current_path();
        ANET_SYSTEM_ERROR("Failed to open file for loading: " << filename);
	}
	anet::InputArchive in(ifs);

    // Header
    anet::ArchiveHeader header;
	in.Read(header);
    const bool has_value = header.info == kCheckpointFormatV4 || header.info == kCheckpointIntrinsicV4;
    if (has_value && !config_.state_value.enabled)
        ANET_SYSTEM_ERROR("Checkpoint contains state value weights but " << config_.GetFullKey("state_value.enabled") << "=false. Expected true.");
	LOG::verbose() << "LoadNetwork: Archive Header: " << header.kMagicWord << " " << header.kFormatVersion << " "  << header.info;

    // Config
	std::string config_str;
	auto config_len = in.Read(config_str);
    LOG::info() << "LoadNetwork: config: len=" << config_len;
    LOG::verbose() << "LoadNetwork: config: config_str=\n" << config_str;

    const bool extended = has_value || header.info == kCheckpointFormatV3 || header.info == kCheckpointIntrinsicV3;
    const bool has_intrinsic = header.info == kCheckpointIntrinsicV1 || header.info == kCheckpointIntrinsicV2
        || header.info == kCheckpointIntrinsicV3 || header.info == kCheckpointIntrinsicV4;
    bool has_skip = header.info == kCheckpointFormatV2 || header.info == kCheckpointIntrinsicV2;
    if (header.info != kCheckpointFormatV1 && header.info != kCheckpointFormatV2 && !has_intrinsic && !extended) {
        ANET_SYSTEM_ERROR("Invalid DefaultDQN checkpoint header='" << header.info
            << "'; expected " << kCheckpointFormatV1 << ", " << kCheckpointFormatV2
            << ", " << kCheckpointIntrinsicV1 << ", " << kCheckpointIntrinsicV2
            << ", " << kCheckpointFormatV3 << ", " << kCheckpointIntrinsicV3
            << ", " << kCheckpointFormatV4 << " or " << kCheckpointIntrinsicV4 << ".");
    }
    bool decomposed = false;
    std::string feature_gradient = LearnerConfig::kFeatureGradientMerge;
    std::string external_kind = RewardScaler::kConstantState, internal_kind = RewardScaler::kConstantState;
    if (extended) {
        in.Read(has_skip);
        in.Read(decomposed);
        in.Read(feature_gradient);
        in.Read(external_kind);
        in.Read(internal_kind);
    }
    if (decomposed != config_.learner.intrinsic.decomposed)
        ANET_SYSTEM_ERROR("Checkpoint value_mode=" << (decomposed ? DefaultDQNAgentConfig::kValueModeDecomposed : DefaultDQNAgentConfig::kValueModeCombined)
            << "; expected " << config_.GetFullKey("intrinsic.value_mode") << "=" << config_.intrinsic.value_mode << ".");
    if (decomposed && feature_gradient != config_.learner.intrinsic.feature_gradient)
        ANET_SYSTEM_ERROR("Checkpoint feature_gradient=" << feature_gradient
            << "; expected " << config_.GetFullKey("learner.intrinsic.feature_gradient") << "=" << config_.learner.intrinsic.feature_gradient << ".");
    if (external_kind != reward_scaler_->StateKind())
        ANET_SYSTEM_ERROR("Checkpoint reward_scaler kind=" << external_kind << "; expected " << reward_scaler_->StateKind() << ".");
    if (internal_kind != intrinsic_->ScalerStateKind())
        ANET_SYSTEM_ERROR("Checkpoint intrinsic reward scaler kind=" << internal_kind << "; expected " << intrinsic_->ScalerStateKind() << ".");
    if (has_intrinsic != config_.intrinsic.enabled)
        ANET_SYSTEM_ERROR("Checkpoint header='" << header.info << "' intrinsic=" << has_intrinsic
            << "; expected " << config_.GetFullKey("intrinsic.enabled") << "=" << config_.intrinsic.enabled << ".");
    if (has_skip && !config_.skip.enabled) ANET_SYSTEM_ERROR("Checkpoint contains skip networks but " << config_.GetFullKey("skip.enabled") << "=false.");

	// Network
    if (!has_value && config_.state_value.enabled)
        LOG::warn_once() << "Checkpoint has no state value weights. Initialized network and optimizer for "
            << config_.GetFullKey("state_value.enabled") << "=true.";
    auto model_size = model_->LoadCheckpoint(in, has_skip, has_value);
    LOG::info() << "LoadNetwork: model_size=" << model_size;

	// Learner
    auto learner_size = learner_->LoadCheckpoint(in, has_skip, has_value);

    intrinsic_->Load(in);
    if (extended) reward_scaler_->Load(in);
    LOG::info() << "LoadNetwork: learner_size=" << learner_size;
    if (config_.skip.enabled && !has_skip) {
        LOG::warn_once(filename) << "Checkpoint has no skip networks; restored primary networks and optimizer state, initialized skip networks and optimizer groups. file=" << filename;
    }
}

bool EvaluationInputTransfer::CanBatch(const anet::TensorDict& frame, torch::Device device)
{
    if (!device.is_cuda()) return false;
    // TensorDict の先頭だけでは CPU と別の CUDA 番号の混在を判断できない。
    if (!device.has_index()) device.set_index(at::cuda::current_device());
    bool has_cpu = false;
    for (const auto& [key, value] : frame) {
        if (!value.defined()) continue;
        if (value.is_cpu()) has_cpu = true;
        else if (value.device() != device) return false;
    }
    return has_cpu;
}

EvaluationInputTransfer::EvaluationInputTransfer(torch::Device device)
    : stream_(at::cuda::getCurrentCUDAStream(device.index()))
{
}

void EvaluationInputTransfer::RecordCompletion()
{
    // イベント作成・記録自体の失敗は部分転送と同じ扱いにする。
    completion_.record(stream_);
    recorded_ = true;
}

EvaluationInputTransfer::~EvaluationInputTransfer() noexcept
{
    // 推論は待たない。転送中の例外かイベントの確認失敗時だけストリーム全体を待つ。
    if (recorded_) {
        try {
            completion_.synchronize();
            return;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "DQN evaluation input event wait failed on CUDA %d: %s. Waiting for the stream.\n",
                static_cast<int>(stream_.device_index()), error.what());
        }
    }
    try {
        stream_.synchronize();
    } catch (const std::exception& error) {
        // 転送元を再利用できないので、呼び出し元による例外回復も許さない。
        std::fprintf(stderr, "DQN evaluation input stream wait failed on CUDA %d: %s. Unsafe to reuse CPU inputs.\n",
            static_cast<int>(stream_.device_index()), error.what());
        std::terminate();
    }
}

std::optional<anet::TensorDictFunction> DefaultDQNAgent::GetTensorDictFunction(const std::string& key)
{
    // NetworkModel に委譲してベース関数を取得
    auto fn = model_->GetTensorDictFunction(key, device_);
    if (fn == std::nullopt) return std::nullopt;

    auto self = shared_from_this();
    auto network_fn = *fn;
    auto perception = visualization_perception_;
    auto action_specs = MakeActionSeriesSpecs(env_spec_.action_spec);
    auto ranges = perception->GetRequiredSeries();

    const bool combine = config_.learner.intrinsic.decomposed && key != NetworkModel::kStateValueFunction;
    return [self, network_fn, perception, combine, action_specs = std::move(action_specs), ranges = std::move(ranges)](const anet::TensorDict& obs) {
        // 学習中の Network と統計の更新から読み出しを保護する。
        std::shared_lock<std::shared_mutex> lock(*self->mutex_);
        torch::NoGradGuard grad_guard;
        ANET_PROFILE_SCOPE_FULL(evaluate, "DefaultDQNAgent::GetTensorDictFunction.evaluate");
        // 選択済みの転送元は、完了待ちを担う transfer より長く保持する。
        std::optional<anet::TensorDict> selected;
        const auto& source = self->frame_specs_.size() == self->env_spec_.state_spec.obs_spec.size()
            ? obs : selected.emplace(SelectFrameKeys(obs, self->frame_specs_));
        std::optional<EvaluationInputTransfer> transfer;
        if (EvaluationInputTransfer::CanBatch(source, self->device_)) transfer.emplace(self->device_);
        auto frame = transfer ? source.To(self->device_, true) : source.To(self->device_);
        if (transfer) transfer->RecordCompletion();

        // 同じストリームに系列の生成と推論を発行してから、復帰時に入力の転送だけを待つ。
        const auto bundle = anet::MakeStartSeries(frame, action_specs, ranges);
        auto output = network_fn(perception->Forward(bundle));
        if (combine)
            DecomposedValueCombiner::Combine(output, self->intrinsic_->Beta(), self->config_.learner.use_tbo, self->config_.learner.tbo_epsilon);
        return output;
    };
}

std::optional<float> DefaultDQNAgent::GetScalar(const std::string& key, int64_t index) const
{
    if (key.starts_with(kIntrinsicPrefix)) return intrinsic_->GetScalar(key);
    if (const auto value = DqnComponentAssembler::GetScalar(
        key, index, *learner_, *target_policy_, *mutex_)) return value;
    if (key.find(RewardScaler::kKeyPrefix) == 0) {
        std::shared_lock<std::shared_mutex> lock(*mutex_);
        return reward_scaler_->GetScalar(key);
    }
    std::shared_lock<std::shared_mutex> lock(*mutex_);
    return perception_->GetScalar(key);
}

void DefaultDQNAgent::ConfigureScalarMetricSubscriptions(
    const std::vector<ScalarMetricSubscription>& subscriptions)
{
    std::unique_lock<std::shared_mutex> lock(*mutex_);
    learner_->ConfigureScalarMetricSubscriptions(subscriptions);
}

std::optional<torch::Tensor> DefaultDQNAgent::GetTensor(const std::string& key, int64_t index) const
{
    if (const auto value = DqnComponentAssembler::GetTensor(key, *learner_, *mutex_)) return value;
    if (key.find(RewardScaler::kKeyPrefix) == 0) {
        std::shared_lock<std::shared_mutex> lock(*mutex_);
        return reward_scaler_->GetTensor(key);
    }
    std::shared_lock<std::shared_mutex> lock(*mutex_);
    return perception_->GetTensor(key);
}

std::optional<std::vector<torch::Tensor>> DefaultDQNAgent::GetTensorVector(const std::string& key, int64_t index) const
{
    return DqnComponentAssembler::GetTensorVector(key, *learner_, *mutex_);
}

std::shared_ptr<anet::rl::Actor> DefaultDQNAgent::CreateActor(const ActorRequest& request) const
{
    ANET_PROFILE_FUNC();
    env_spec_.CheckSameStateActionSpec(request.env_spec);
    const auto& cfg = FindActorConfig(config_.actor, request.actor_key, config_.GetConfigPrefix());
    if (!forward_configs_.contains(cfg.nn_forward_key)) {
        ANET_SYSTEM_ERROR("Missing resolved " << cfg.full_keys.GetFullKey("nn_forward_key") << "; expected a declared forward configuration.");
    }
    ValidateActorDevice(cfg.clone_model, request.device);
    auto policy = DqnComponentAssembler::CreateActionPolicy(cfg.policy, config_.quantile_mode, cfg.policy.spatial.enabled,
        request.batch_env_spec.num_envs, request.device);
    std::optional<SkipActorResources> skip;
    if (config_.skip.enabled) {
        auto skip_source = cfg.network == "target" ? model_->GetSkipTargetNetwork() : model_->GetSkipOnlineNetwork();
        // greedy評価は両方をgreedyに揃え、既定では同じPolicyの現在値を使う。
        const bool shared_policy = !cfg.has_skip_policy || cfg.policy.policy_type == kActionPolicyTypeStr_Greedy;
        // モードは設定の選択だけを分け、skip の専用 seed と時計は Actor に任せる。
        const auto& skip_forward_key = cfg.skip.nn_forward_mode == DQNActorConfig::kForwardDedicated
            ? *cfg.skip.nn_forward_key : cfg.nn_forward_key;
        skip.emplace(SkipActorResources{
            .config = config_.skip,
            .policy = shared_policy ? policy : DqnComponentAssembler::CreateActionPolicy(cfg.skip_policy, config_.quantile_mode, cfg.skip_policy.spatial.enabled,
                request.batch_env_spec.num_envs, request.device),
            .network = skip_source, .source = skip_source,
            .forward_config = forward_configs_.at(skip_forward_key),
            .use_amp = cfg.policy.use_amp, .use_amp_bf16 = cfg.policy.use_amp_bf16,
            .shared_policy = shared_policy, .max_length_mode = cfg.skip.max_length_mode,
            .max_length = cfg.skip.max_length, .actor_keys = cfg.full_keys,
            .enabled_key = config_.GetFullKey("skip.enabled")});
    }
    const ActorActionValueConfig action_value{
        .munchausen = config_.learner.munchausen, .use_tbo = config_.learner.use_tbo,
        .tbo_epsilon = config_.learner.tbo_epsilon, .gamma = config_.learner.gamma,
        .decomposed = config_.learner.intrinsic.decomposed,
        .beta = config_.learner.intrinsic.decomposed && cfg.intrinsic.action_beta_mode == DQNActorConfig::kActionBetaFixed
            ? anet::ProfiledValueConfig<float>{.value = cfg.intrinsic.action_beta.value(), .min_value = 0.0f} : config_.intrinsic.beta,
        .intrinsic_gamma = config_.learner.GetIntrinsicGammaConfig()};
    auto perception = perception_->BuildForwarder(MakePerceptionFromSeriesRequest(), frame_specs_,
        MakeActionSeriesSpecs(env_spec_.action_spec));
    return DqnComponentAssembler::CreateActor(cfg, config_.learner, request, *model_, mutex_, policy,
        *forward_configs_.at(cfg.nn_forward_key), std::move(perception),
        true, action_value, ActorQHintConfig{.extrinsic_bootstrap_mode = config_.learner.intrinsic.extrinsic_bootstrap_mode},
        cfg.clone_model ? cfg.sync_interval : std::nullopt, std::move(skip), /*accepts_inactive_rows=*/true,
        frame_specs_, optional_observation_keys_);
}

namespace {
    class IntrinsicSnapshot final : public anet::rl::ActorSyncFollower {
    public:
        using Estimator = anet::rl::intrinsic::LifelongNoveltyEstimator;
        using Capture = std::function<std::pair<std::unique_ptr<Estimator>, std::optional<float>>() >;
    public:
        explicit IntrinsicSnapshot(Capture capture) : capture_(std::move(capture)) {}

        void OnActorSync() override
        {
            ANET_PROFILE_FUNC();
            // Actor が既に取った source の読み取りロックの中でだけ写す。
            if (active_) {
                auto captured = capture_();
                estimator = std::move(captured.first);
                beta = captured.second;
            } else {
                estimator.reset();
                beta.reset();
            }
        }

        void Suspend() { active_ = false; }
        bool Resume() { active_ = true; return !estimator; }
    public:
        std::unique_ptr<Estimator> estimator;
        std::optional<float> beta;
    private:
        Capture capture_;
        bool active_ = true;
    };


    // ======================================================
    // 内的報酬と状態価値のステップ診断
    // ======================================================

    class StepDiagnosticsValues final : public anet::ModuleBase {
    public:
        StepDiagnosticsValues(std::unique_ptr<const anet::Module> base,
            std::map<std::string, torch::Tensor> values,
            std::shared_ptr<const std::vector<std::string>> keys, int64_t num_lanes)
            : base_(std::move(base)), values_(std::move(values)), keys_(std::move(keys)), num_lanes_(num_lanes) {}
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t lane = -1) const override
        {
            const auto found = values_.find(key);
            if (found == values_.end()) {
                if (std::ranges::find(*keys_, key) == keys_->end())
                    return base_ ? base_->GetScalar(key, lane) : std::nullopt;
                ANET_CHECK_MSG(lane >= 0 && lane < num_lanes_,
                    "Invalid diagnostic lane. key='" << key << "' lane=" << lane
                    << " expected=[0," << num_lanes_ << ").");
                return std::numeric_limits<float>::quiet_NaN();
            }
            ANET_CHECK_MSG(lane >= 0 && lane < found->second.size(0),
                "Invalid diagnostic lane. key='" << key << "' lane=" << lane
                << " expected=[0," << found->second.size(0) << ").");
            return found->second[lane].item<float>();
        }
    private:
        std::unique_ptr<const anet::Module> base_;
        std::map<std::string, torch::Tensor> values_;
        std::shared_ptr<const std::vector<std::string>> keys_;
        int64_t num_lanes_;
    };

    class IntrinsicStepDiagnosticsProvider final : public anet::rl::AgentStepDiagnosticsProvider {
    public:
        using Score = std::function<std::map<std::string, torch::Tensor>(const anet::rl::BatchExperience&, torch::Tensor*)>;
    public:
        IntrinsicStepDiagnosticsProvider(std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> base,
            int64_t num_lanes, std::vector<std::string> keys, Score score,
            std::shared_ptr<IntrinsicSnapshot> snapshot, bool needs_component_rewards)
            : base_(std::move(base)), num_lanes_(num_lanes), keys_(std::make_shared<const std::vector<std::string>>(std::move(keys))),
              score_(std::move(score)), snapshot_(std::move(snapshot)), needs_component_rewards_(needs_component_rewards) {}

        anet::rl::AgentStepDiagnosticsResult Observe(const anet::rl::BatchExperience& experience) override
        {
            ANET_PROFILE_FUNC();
            experience.state.RequireAllRowsActive("IntrinsicStepDiagnosticsProvider::Observe");
            // 既存の系列窓と遅延確定はそのまま使い、即時値だけを追加する。
            std::map<std::string, torch::Tensor> values;
            torch::Tensor component;
            if (score_) values = score_(experience, needs_component_rewards_ ? &component : nullptr);
            auto trace_experience = experience;
            if (needs_component_rewards_) {
                if (!component.defined()) component = torch::full_like(experience.reward, std::numeric_limits<float>::quiet_NaN());
                trace_experience.reward = torch::stack({experience.reward, component.to(experience.reward.device())}, 1);
            }
            auto result = base_->Observe(trace_experience);
            result.current = std::make_unique<StepDiagnosticsValues>(
                std::move(result.current), std::move(values), keys_, num_lanes_);
            return result;
        }
        void Reset() override { base_->Reset(); }
        void Suspend() override { if (snapshot_) snapshot_->Suspend(); }
        bool Resume() override { return snapshot_ && snapshot_->Resume(); }
    private:
        std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> base_;
        int64_t num_lanes_;
        std::shared_ptr<const std::vector<std::string>> keys_;
        Score score_;
        std::shared_ptr<IntrinsicSnapshot> snapshot_;
        bool needs_component_rewards_;
    };


    // ======================================================
    // 状態価値のステップ診断
    // ======================================================

    class StateValueSnapshot final : public anet::rl::ActorSyncFollower {
    public:
        StateValueSnapshot(const StateValueNetworks& source, anet::rl::Actor& actor)
            : source_(source), request_(std::make_shared<anet::rl::ActorInputRequest>())
        {
            device_ = actor.RequestDiagnosticInput(request_);
            if (!device_) ANET_SYSTEM_ERROR("Actor does not supply input for " << StateValueHeadFactory::kOutputKey);
        }
    public:
        void OnActorSync() override
        {
            ANET_PROFILE_FUNC();
            // 行動用の target と取り違えないよう、常に online から同じロック内で両方を写す。
            if (!request_->active) {
                snapshot_ = {};
                return;
            }
            if (!snapshot_.value) {
                snapshot_ = source_;
                snapshot_.primary = source_.primary->Clone(*device_);
                snapshot_.value = source_.value->Clone(*device_);
                snapshot_.primary->eval();
                snapshot_.value->eval();
            } else {
                source_.primary->CopyTo(*snapshot_.primary);
                source_.value->CopyTo(*snapshot_.value);
            }
        }
    public:
        void Suspend() { request_->active = false; }
        bool Resume() { request_->active = true; return !live_mutex_ && !snapshot_.value; }
        void UseLive(std::shared_ptr<std::shared_mutex> mutex) { live_mutex_ = std::move(mutex); }

        torch::Tensor Predict(const anet::rl::BatchExperience& exp) const
        {
            ANET_PROFILE_FUNC();
            const auto* input = exp.action ? exp.action->GetDiagnosticInput() : nullptr;
            if (!input) ANET_SYSTEM_ERROR("Missing action input for " << StateValueHeadFactory::kOutputKey);
            if (live_mutex_) {
                std::shared_lock lock(*live_mutex_);
                return source_.Predict(*input).At(StateValueHeadFactory::kOutputKey).flatten();
            }
            if (!snapshot_.value) ANET_SYSTEM_ERROR("Actor sync required before " << StateValueHeadFactory::kOutputKey);
            return snapshot_.Predict(*input).At(StateValueHeadFactory::kOutputKey).flatten();
        }
    private:
        StateValueNetworks source_, snapshot_;
        std::shared_ptr<anet::rl::ActorInputRequest> request_;
        std::optional<torch::Device> device_;
        std::shared_ptr<std::shared_mutex> live_mutex_;
    };

    class StateValueStepDiagnosticsProvider final : public anet::rl::AgentStepDiagnosticsProvider {
    public:
        StateValueStepDiagnosticsProvider(std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> base,
            int64_t lanes, std::shared_ptr<StateValueSnapshot> snapshot)
            : base_(std::move(base)), lanes_(lanes), snapshot_(std::move(snapshot)) {}
    public:
        anet::rl::AgentStepDiagnosticsResult Observe(const anet::rl::BatchExperience& exp) override
        {
            ANET_PROFILE_FUNC();
            auto result = base_->Observe(exp);
            std::map<std::string, torch::Tensor> values;
            if (snapshot_) {
                const auto prediction = snapshot_->Predict(exp);
                // 読み取りロックを解放してから、全 lane の分を一括で転送する。
                ANET_PROFILE_SCOPE(state_value_trace_readback);
                values.emplace(StateValueHeadFactory::kOutputKey, prediction.cpu());
            }
            result.current = std::make_unique<StepDiagnosticsValues>(std::move(result.current), std::move(values), keys_, lanes_);
            return result;
        }
        void Reset() override { base_->Reset(); }
        void Suspend() override { base_->Suspend(); if (snapshot_) snapshot_->Suspend(); }
        bool Resume() override
        {
            const bool sync = base_->Resume();
            return (snapshot_ && snapshot_->Resume()) || sync;
        }
    private:
        std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> base_;
        int64_t lanes_;
        std::shared_ptr<StateValueSnapshot> snapshot_;
        std::shared_ptr<const std::vector<std::string>> keys_ =
            std::make_shared<const std::vector<std::string>>(1, StateValueHeadFactory::kOutputKey);
    };
} // namespace

std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> DefaultDQNAgent::CreateStepDiagnosticsProvider(
    const AgentStepDiagnosticsRequest& request) const
{
    auto self = shared_from_this();
    const bool needs_step_priority = !config_.learner.intrinsic.decomposed
        || std::ranges::find(request.keys, DqnComponentAssembler::kStepApproxPriorityKey) != request.keys.end();
    auto base = anet::rl::dqn::CreateStepDiagnosticsProvider(config_.learner, request.num_lanes,
        [self](const torch::Tensor& reward) {
            if (self->config_.learner.intrinsic.decomposed)
                return torch::stack({self->reward_scaler_->ScaleWithoutUpdate(reward.select(1, 0)), reward.select(1, 1)}, 1);
            return self->reward_scaler_->ScaleWithoutUpdate(reward);
        }, needs_step_priority);
    // Agent の所有する Coordinator を Agent と同じ寿命で借り、採点は Coordinator に委ねる。
    auto intrinsic = std::shared_ptr<const IntrinsicRewardCoordinator>(self, intrinsic_.get());
    base = IntrinsicRewardCoordinator::CreateStepDiagnosticsProvider(
        request, std::move(base), mutex_, std::move(intrinsic));
    const auto& key = StateValueHeadFactory::kOutputKey;
    if (std::ranges::find(request.keys, key) == request.keys.end()) return base;
    std::shared_ptr<StateValueSnapshot> snapshot;
    if (config_.state_value.enabled) {
        if (!request.actor) ANET_SYSTEM_ERROR("Step diagnostics key='" << key << "' requires an Actor.");
        snapshot = std::make_shared<StateValueSnapshot>(model_->GetStateValueNetworks(), *request.actor);
        if (!request.actor->AttachSyncFollower(snapshot)) snapshot->UseLive(mutex_);
    } else {
        LOG::info_once(key) << "Skipping " << key << " because " << config_.GetFullKey("state_value.enabled") << "=false.";
    }
    return std::make_unique<StateValueStepDiagnosticsProvider>(std::move(base), request.num_lanes, std::move(snapshot));
}

std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> DefaultDQNAgent::IntrinsicRewardCoordinator::CreateStepDiagnosticsProvider(
    const AgentStepDiagnosticsRequest& request, std::unique_ptr<anet::rl::AgentStepDiagnosticsProvider> base,
    std::shared_ptr<std::shared_mutex> mutex, std::shared_ptr<const IntrinsicRewardCoordinator> self)
{
    // 既知の鍵と計算要求を分け、無効・未要求でも鍵はNaNとして認識する。
    std::vector<std::string> keys;
    for (const auto& key : intrinsic::LifelongNoveltyEstimatorFactory::LaneDiagnosticKeys())
        keys.push_back(std::string(kIntrinsicPrefix) + key);
    keys.emplace_back(kIntrinsicBonus);
    const auto requested = std::ranges::find_if(request.keys, [](const auto& key) { return key.starts_with(kIntrinsicPrefix); });
    IntrinsicStepDiagnosticsProvider::Score observe;
    std::shared_ptr<IntrinsicSnapshot> snapshot;
    const bool decomposed = self->config_.value_mode == DefaultDQNAgentConfig::kValueModeDecomposed;
    const bool needs_component_rewards = decomposed && std::ranges::find(request.keys, DqnComponentAssembler::kStepApproxPriorityKey) != request.keys.end();
    if (self->lifelong_novelty_ && (requested != request.keys.end() || needs_component_rewards)) {
        if (!request.actor)
            ANET_SYSTEM_ERROR("Step diagnostics key='" << (requested != request.keys.end() ? *requested : std::string(DqnComponentAssembler::kStepApproxPriorityKey))
                << "' requires an Actor; actual=null expected=Runner Actor.");
        snapshot = std::make_shared<IntrinsicSnapshot>([self] {
            return std::pair(self->lifelong_novelty_->Clone(), self->last_intrinsic_beta_);
        });
        if (!request.actor->AttachSyncFollower(snapshot)) snapshot.reset();
        observe = [self, snapshot, mutex](const BatchExperience& experience, torch::Tensor* component) {
            if (snapshot) {
                if (!snapshot->estimator) return std::map<std::string, torch::Tensor>{};
                return self->ScoreTrace(*snapshot->estimator, snapshot->beta, experience, component);
            }
            // 写しを持たないActorだけ、stepごとに学習側を読み取りロックで守る。
            std::shared_lock<std::shared_mutex> lock(*mutex);
            return self->ScoreTrace(*self->lifelong_novelty_, self->last_intrinsic_beta_, experience, component);
        };
    }
    return std::make_unique<IntrinsicStepDiagnosticsProvider>(std::move(base), request.num_lanes,
        std::move(keys), std::move(observe), std::move(snapshot), needs_component_rewards);
}

std::shared_ptr<anet::rl::Learner> DefaultDQNAgent::CreateLearner()
{
    return this->shared_from_this();
}

bool DefaultDQNAgent::NeedsObservation(const std::string& key) const
{
    return std::ranges::find(optional_observation_keys_, key) == optional_observation_keys_.end();
}

bool DefaultDQNAgent::NeedsExperience(bool uses_results) const
{
    // 学習停止時も入力統計と報酬スケール・クリップ率が経験から変わり得る。
    return learner_->NeedsExperience(uses_results) || updates_intake_state_
        || config_.reward_scaler.use_dynamic_scaling || config_.reward_scaler.use_clipping;
}

anet::rl::BatchUpdateResultList
DefaultDQNAgent::UpdateFromBatch(const StepCounts& counts, const anet::rl::BatchExperience& batch_exp)
{
    ANET_PROFILE_FUNC();
    auto active = batch_exp.state.ReadActiveRows();
    torch::Tensor rows;
    if (active) {
        rows = active->nonzero().flatten();
        if (rows.numel() == 0) return {};
        if (rows.numel() == active->numel()) {
            active.reset();
            rows = torch::Tensor();
        }
    }
    // 打ち切りの検査ではエラーの lane 番号を保つ。次の観測の active は参照しない。
    if (active) {
        auto next = batch_exp.next_state;
        next.truncated = next.truncated & active->to(next.truncated.device());
        ValidateLegalRows(next, visualization_perception_.get(), n_actions_, true);
    } else {
        ValidateLegalRows(batch_exp.next_state, visualization_perception_.get(), n_actions_, true);
    }

    BatchUpdateResultList result_list;

    {
        // 排他ロック（Writeロック)
        std::unique_lock<std::shared_mutex> lock(*mutex_);

        // 採点と観測の取り込みでは有効な行だけを使う。Replay に渡す経験は全行を保つ。
        std::optional<BatchExperience> selected;
        if (active) {
            selected.emplace(batch_exp);
            selected->state.obs = SelectActiveObservations(batch_exp.state.obs, rows);
            selected->next_state.obs = SelectActiveObservations(batch_exp.next_state.obs, rows);
            const auto& done = batch_exp.next_state.done;
            selected->next_state.done = done.index_select(0, rows.to(done.device()));
        }
        const auto& input = selected ? *selected : batch_exp;
        auto scaled_rewards = this->reward_scaler_->Scale(batch_exp.reward, active);

        intrinsic_->AdvanceBeta(counts);
        torch::Tensor intrinsic_rewards;
        if (intrinsic_->IsLearningEnabled()) {
            ANET_PROFILE_SCOPE(intrinsic_reward);
            const auto bonus = intrinsic_->ScoreBonus(input, scaled_rewards, active, rows,
                config_.learner.intrinsic.decomposed ? &intrinsic_rewards : nullptr);
            // 学習報酬へボーナスを加算する。
            scaled_rewards = config_.learner.intrinsic.decomposed ? torch::stack({scaled_rewards, intrinsic_rewards}, 1) : scaled_rewards + bonus;
            intrinsic_->Learn(input);
        }

        // V は方策が実際に得た外的報酬を使う。成分の後ろに専用の列を足す。
        if (config_.state_value.enabled) {
            const auto raw = batch_exp.reward.to(scaled_rewards.device());
            scaled_rewards = scaled_rewards.dim() == 1 ? torch::stack({scaled_rewards, raw}, 1)
                : torch::cat({scaled_rewards, raw.unsqueeze(1)}, 1);
        }

        // 現在と次の観測を順に通し、統計に終端の観測も反映する。
        BatchExperience exp{
            batch_exp.state,
            batch_exp.action,
            scaled_rewards,
            batch_exp.next_state
        };
        // 現在と次で省かれたキーが異なっても、届いた観測をそのまま受け入れる。
        auto current_frame = frame_intake_->Forward(input.state.obs);
        auto next_frame = frame_intake_->Forward(input.next_state.obs);
        if (active) {
            // 統計は有効な行だけで更新した。保存する観測は全行のままキーを絞る。
            if (frame_specs_.size() != env_spec_.state_spec.obs_spec.size()) {
                exp.state.obs = SelectFrameKeys(exp.state.obs, frame_specs_);
                exp.next_state.obs = SelectFrameKeys(exp.next_state.obs, frame_specs_);
            }
        } else {
            exp.state.obs = std::move(current_frame);
            exp.next_state.obs = std::move(next_frame);
        }

        // Update実行
        auto result = this->learner_->UpdateFromBatch(counts, exp, intrinsic_->Beta());
        result_list = std::move(result);

        // Update後処理
        target_policy_->UpdateSchedule(counts);
    }

    // BatchUpdateResultを返す
    return result_list;
}


// ======================================================
// DefaultDQNAgentFactory
// ======================================================

void DefaultDQNAgentFactory::ValidateQuantileNetworkContract(
    const DefaultDQNAgentConfig& config,
    const anet::nn::NetworkConfig& net_config,
    const std::string& net_config_prefix,
    const anet::ConfigData& config_data)
{
    // 各 branch の解析済み bind factor から、taus を直接要求する設定キーを列挙する。
    std::vector<std::string> taus_bind_keys;
    for (const auto& [branch_name, branch_config] : net_config.branches) {
        bool binds_taus = false;
        for (const auto& term : branch_config.bind_terms) {
            if (std::find(term.begin(), term.end(), anet::rl::dqn::kKey_Taus) != term.end()) {
                binds_taus = true;
                break;
            }
        }
        if (binds_taus) {
            taus_bind_keys.push_back(config_data.GetFullKey(net_config_prefix + ".branch.[" + branch_name + "].bind"));
        }
    }

    // quantile_mode と自分の net サブツリーとの局所契約を、モデル構築前に検証する。
    if (config.quantile_mode == ActionPolicyConfig::kQuantileModeIqn && taus_bind_keys.empty()) {
        ANET_SYSTEM_ERROR(
            "Invalid " << config.GetFullKey("quantile_mode") << "='" << config.quantile_mode
            << "': expected at least one 'taus' factor in "
            << net_config.config_prefix << ".branch.[*].bind.");
    }
    if (config.quantile_mode != ActionPolicyConfig::kQuantileModeIqn && !taus_bind_keys.empty()) {
        std::string joined_keys;
        for (const auto& key : taus_bind_keys) {
            if (!joined_keys.empty()) {
                joined_keys += ", ";
            }
            joined_keys += key;
        }
        ANET_SYSTEM_ERROR(
            "Invalid " << config.GetFullKey("quantile_mode") << "='" << config.quantile_mode
            << "': unexpected 'taus' factor in " << joined_keys << ".");
    }
}

std::shared_ptr<anet::rl::Agent> DefaultDQNAgentFactory::CreateAgent(
    const EnvSpec& env_spec, const BatchEnvSpec& batch_env_spec,
    const torch::Device& device, const anet::ConfigData& config_data,
    std::shared_ptr<anet::rl::Notifier> notifier, std::optional<anet::seed_t> seed) const
{
    DefaultDQNAgentConfig config(config_data);
    const auto net_config_prefix = GetTargetAgentClassId() + ".net";
    anet::nn::NetworkConfig net_config(config_data, net_config_prefix);
    ValidateQuantileNetworkContract(config, net_config, net_config_prefix, config_data);
    auto agent = std::make_shared<DefaultDQNAgent>(config, net_config, batch_env_spec, env_spec, device, seed);
    return agent;

    /// @todo 引数の順番を統一
}
