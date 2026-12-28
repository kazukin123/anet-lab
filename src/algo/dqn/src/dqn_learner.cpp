#include "dqn_learner.hpp"
#include <algorithm>
#include <charconv>
#include <tuple>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <set>
#include <utility>
#include <unordered_set>
#include <ATen/record_function.h>
#include "anet/log.hpp"
#include "anet/advantage.hpp"
#include "anet/profile.hpp"
#include "anet/tensor_check.hpp"
#include "anet/tensor_util.hpp"
#include "anet/str_util.hpp"
#include "anet/replay_buffer.hpp"
#include "anet/replay_experience.hpp"
#include "anet/image.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/nn_head.hpp"
#include "dqn_heads.hpp"

using namespace anet::rl::dqn;
namespace LOG = anet::log;


// ======================================================
// 学習バッチの行選択
// ======================================================

// DQN は本体を先頭の組に置く。混合束は組順に並び、件数不足による補充分もここに含む。
static int64_t GetPrimaryRowCount(const anet::rl::ExperienceSamples& batch)
{
    if (!batch.replay_index.defined()) return batch.actions.size(0);
    const auto groups = batch.replay_index.to(torch::kCPU).contiguous();
    const auto* first = groups.const_data_ptr<int64_t>();
    return std::lower_bound(first, first + groups.numel(), int64_t{1}) - first;
}

static torch::Tensor SelectPrimaryRows(const torch::Tensor& values, int64_t count)
{
    return values.defined() && values.size(0) != count ? values.narrow(0, 0, count) : values;
}

namespace {

    // ======================================================
    // 上位エピソードの記憶
    // ======================================================

    enum class TopEpisodeScalar {
        Count, Transitions, ReturnMin, ReturnMax, Replaced, RankLost,
        LengthMin, LengthMean, LengthMax, LengthLost, ExpiredReplaced, ExpiredCount
    };
}
constexpr std::array<const char*, 12> kTopEpisodeStorageKeys{
    "top_episode_count", "top_episode_transitions", "top_episode_return_min",
    "top_episode_return_max", "top_episode_replaced", "top_episode_rank_lost",
    "top_episode_length_min", "top_episode_length_mean", "top_episode_length_max",
    "top_episode_length_lost", "top_episode_expired_replaced", "top_episode_expired_count"
};



// ======================================================
// 学習指標とパラメータ群
// ======================================================

constexpr const char* kIntrinsicOptimizerKeyPrefix = "intrinsic_optimizer.";

static constexpr std::string_view kPlasticityTargetPrefix = "plasticity_target_";

static constexpr std::string_view kPlasticityPrefix = "plasticity_";

// optimizerの保存契約は、roleの対応付け・Torch読込・診断で同じ値を使う。
constexpr const char* kOptimizerRolePrimary = "primary";

constexpr const char* kOptimizerRolePrimarySigma = "primary_sigma";

constexpr const char* kOptimizerRoleSkip = "skip";

constexpr const char* kOptimizerRoleSkipSigma = "skip_sigma";

constexpr const char* kOptimizerRolePrimarySkip = "primary_skip";

constexpr const char* kOptimizerSigmaRoleSuffix = "_sigma";

constexpr const char* kArchiveParamGroups = "param_groups";

constexpr const char* kArchiveParamGroupCount = "param_groups/size";


// ======================================================
// Replay fit の順位相関
// ======================================================

static std::vector<double> MakeAverageRanks(const std::vector<float>& values)
{
    std::vector<size_t> order(values.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
        return values[lhs] < values[rhs];
    });

    std::vector<double> ranks(values.size());
    size_t begin = 0;
    while (begin < order.size()) {
        size_t end = begin + 1;
        while (end < order.size() && values[order[end]] == values[order[begin]]) {
            ++end;
        }
        const double average_rank = (static_cast<double>(begin + 1) + static_cast<double>(end)) / 2.0;
        for (size_t i = begin; i < end; ++i) {
            ranks[order[i]] = average_rank;
        }
        begin = end;
    }
    return ranks;
}

static float CalculateSpearmanCorrelation(const torch::Tensor& lhs_cpu, const torch::Tensor& rhs_cpu)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    if (!lhs_cpu.defined() || !rhs_cpu.defined()
        || lhs_cpu.dim() != 1 || rhs_cpu.sizes() != lhs_cpu.sizes()
        || lhs_cpu.size(0) < 2) {
        return nan;
    }

    // clipで生じた同値を平均順位へまとめ、minibatch内の順位相関だけをCPUで求める。
    const auto lhs = lhs_cpu.to(torch::kFloat32).contiguous();
    const auto rhs = rhs_cpu.to(torch::kFloat32).contiguous();
    if (!torch::isfinite(lhs).all().item<bool>() || !torch::isfinite(rhs).all().item<bool>()) {
        return nan;
    }
    std::vector<float> lhs_values(lhs.data_ptr<float>(), lhs.data_ptr<float>() + lhs.numel());
    std::vector<float> rhs_values(rhs.data_ptr<float>(), rhs.data_ptr<float>() + rhs.numel());
    const auto lhs_ranks = MakeAverageRanks(lhs_values);
    const auto rhs_ranks = MakeAverageRanks(rhs_values);
    const double lhs_mean = std::accumulate(lhs_ranks.begin(), lhs_ranks.end(), 0.0) / lhs_ranks.size();
    const double rhs_mean = std::accumulate(rhs_ranks.begin(), rhs_ranks.end(), 0.0) / rhs_ranks.size();

    double covariance = 0.0;
    double lhs_square_sum = 0.0;
    double rhs_square_sum = 0.0;
    for (size_t i = 0; i < lhs_ranks.size(); ++i) {
        const double lhs_centered = lhs_ranks[i] - lhs_mean;
        const double rhs_centered = rhs_ranks[i] - rhs_mean;
        covariance += lhs_centered * rhs_centered;
        lhs_square_sum += lhs_centered * lhs_centered;
        rhs_square_sum += rhs_centered * rhs_centered;
    }
    if (lhs_square_sum == 0.0 || rhs_square_sum == 0.0) {
        return nan;
    }
    return static_cast<float>(std::clamp(
        covariance / std::sqrt(lhs_square_sum * rhs_square_sum), -1.0, 1.0));
}


// ======================================================
// Learner
// ======================================================

Learner::Learner(const LearnerConfig& config, NetworkModel& model,
    const BatchEnvSpec batch_env_spec, const EnvSpec& env_spec, torch::Device device, anet::seed_t replay_seed, anet::seed_t agent_seed,
    std::shared_ptr<ActionPolicy> target_policy, const LearnerForwardResources& forward_resources,
    std::optional<anet::seed_t> target_seed,
    std::shared_ptr<const anet::nn::NetworkForwardConfig> noisy_probe_config)
    : RandomHolder(target_seed), config_(config), learning_rate_(config.learning_rate), weight_decay_(config.weight_decay), per_beta_(config.per.beta), soft_update_tau_(model.GetSoftUpdateTauConfig()), gamma_(config.gamma), intrinsic_gamma_(config.GetIntrinsicGammaConfig()),
      munchausen_alpha_(config.munchausen.alpha), munchausen_entropy_tau_(config.munchausen.entropy_tau),
      munchausen_values_(config.munchausen.Resolve(munchausen_alpha_.Value(), munchausen_entropy_tau_.Value())),
      has_optimizer_schedule_(config.learning_rate.type != kConstantScheduleType || config.weight_decay.type != kConstantScheduleType), model_(model)
    , num_envs_(batch_env_spec.num_envs)
    , n_actions_(env_spec.action_spec.GetNumActions())//, state_dim_(env_spec.state_spec.CalcFlattenDim())
    , device_(std::move(device))
    , target_policy_(std::move(target_policy))
    , plasticity_probe_random_(anet::SeedMaker(agent_seed).MakeNamedSeed("plasticity_probe"))
    , policy_churn_probe_random_(anet::SeedMaker(agent_seed).MakeNamedSeed("policy_churn_probe"))
    , replay_fit_probe_random_(anet::SeedMaker(agent_seed).MakeNamedSeed("replay_fit_probe"))
    , noisy_probe_random_(anet::SeedMaker(agent_seed).MakeNamedSeed("noisy_probe.sample"))
    , attention_entropy_probe_random_(anet::SeedMaker(agent_seed).MakeNamedSeed("attention_entropy_probe"))
    , noisy_probe_config_(std::move(noisy_probe_config))
{
    // 名前付き参照と受け取ったResourceの対応を、NNの準備や資源確保より前に確認する。
    config_.ValidateTrainingValues();
    config_.grad_noise.Validate(config_.full_keys, "grad_noise.");
    const auto validate_resource = [&](const std::string& purpose, const std::string& key,
        const anet::nn::NetworkForwardConfig& resource) {
        const bool matches = key.empty() ? resource.IsDefault()
            : !resource.IsDefault() && resource.key.ends_with(MakeNetworkForwardConfigKey(key));
        if (!matches) {
            ANET_SYSTEM_ERROR("Mismatched " << config_.full_keys.GetFullKey(purpose + ".nn_forward_key") << "=" << key
                << "; supplied resource=" << resource.key
                << "; expected " << (key.empty() ? "an explicit default resource" : "a named resource ending in " + MakeNetworkForwardConfigKey(key)) << ".");
        }
    };
    if (config_.enabled) {
        validate_resource("current", config_.current.nn_forward_key, forward_resources.current);
        validate_resource("target", config_.target.nn_forward_key, forward_resources.target);
    }

    // 用途ごとに設定を準備し、既存の学習/τ RNGとは独立した State を所有する。
    const anet::SeedMaker forward_seeds(GetSeed());
    const auto& current = config_.enabled ? forward_resources.current : anet::nn::NetworkForwardConfig::GetDefault();
    const auto& target = config_.enabled ? forward_resources.target : anet::nn::NetworkForwardConfig::GetDefault();
    const auto prepare = [](const std::shared_ptr<anet::nn::Network>& network,
        const anet::nn::NetworkForwardConfig& config, anet::seed_t seed) {
        return network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kTransientRows, seed);
    };
    current_forward_ = prepare(model_.GetOnlineNetwork(), current, forward_seeds.MakeNamedSeed("network_forward.current"));
    if (model_.GetSkipOnlineNetwork()) {
        if (config_.use_amp && !config_.use_amp_bf16) {
            ANET_SYSTEM_ERROR("Skip learning requires " << config_.full_keys.GetFullKey("use_amp")
                << "=false or " << config_.full_keys.GetFullKey("use_amp_bf16") << "=true.");
        }
        skip_current_forward_ = prepare(model_.GetSkipOnlineNetwork(), current,
            forward_seeds.MakeNamedSeed("network_forward.skip_current"));
    }
    target_forwards_.target = prepare(model_.GetTargetNetwork(), target, forward_seeds.MakeNamedSeed("network_forward.target"));
    // target用途のonline側もNetwork別の箱を持ち、専用named seedで抽選する。
    target_forwards_.online = prepare(model_.GetOnlineNetwork(), target,
        forward_seeds.MakeNamedSeed("network_forward.target_online"));
    diagnostic_forwards_.online = prepare(model_.GetOnlineNetwork(), anet::nn::NetworkForwardConfig::GetDefault(), 0);
    diagnostic_forwards_.target = prepare(model_.GetTargetNetwork(), anet::nn::NetworkForwardConfig::GetDefault(), 0);
    if (config_.enabled && config_.munchausen.enabled && config_.munchausen.log_policy_mode == MunchausenValues::kLogPolicyOnlineReuse) {
        model_.GetOnlineNetwork()->ValidateForwardReuse(current, target);
    }

    // Credit計算
    if (config_.replay_ratio > 0) {
        // RRモード:  U = (N * RR) / B
        earned_credit_ = static_cast<float>(num_envs_) * config_.replay_ratio / config_.replay_batch_size;
    } else {
        // Intervalモード: U = 1.0 / Interval
        earned_credit_ = 1.0f / static_cast<float>(std::max(1, config_.update_interval));
    }

    LOG::info() << "Learner: U = " << earned_credit_;
    if (!config_.enabled) {
        LOG::info() << "Learner: learning is disabled (" << config_.full_keys.GetFullKey("enabled") << "=false)."
            << " No replay buffer and no gradient updates.";
    }

    if (device_.is_cuda()) {
        per_priority_copy_stream_ = at::cuda::getStreamFromPool(false);
    }
}

std::optional<float> Learner::GetScalar(const std::string& key, int64_t index) const
{
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kValueDecompositionMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            if (!decomposition_metrics_.defined()) return std::nullopt;
            if (!decomposition_metrics_cpu_.defined()) decomposition_metrics_cpu_ = decomposition_metrics_.to(torch::kCPU);
            return decomposition_metrics_cpu_.data_ptr<float>()[metric];
        })) return value;
    if (key == kLearnerScheduleMetricKeys[LearnerScheduleMetric::LearningRate]) return learning_rate_.Value();
    if (key == kLearnerScheduleMetricKeys[LearnerScheduleMetric::WeightDecay]) return weight_decay_.Value();
    if (key == kLearnerScheduleMetricKeys[LearnerScheduleMetric::SoftUpdateTau]) return soft_update_tau_.Value();
    if (key == kLearnerScheduleMetricKeys[LearnerScheduleMetric::Gamma]) return gamma_.Value();
    if (key == kLearnerScheduleMetricKeys[LearnerScheduleMetric::MunchausenAlpha]) return munchausen_alpha_.Value();
    if (key == kLearnerScheduleMetricKeys[LearnerScheduleMetric::MunchausenEntropyTau]) return munchausen_entropy_tau_.Value();
    if (const auto metric = ParseDiagnosticMetric(key, kTopEpisodeStorageKeys)) {
        if (!top_episode_memory_) return std::numeric_limits<float>::quiet_NaN();
        const auto stats = top_episode_memory_->GetStats();
        switch (static_cast<TopEpisodeScalar>(*metric)) {
        case TopEpisodeScalar::Count: return static_cast<float>(stats.count);
        case TopEpisodeScalar::Transitions: return static_cast<float>(top_episode_replay_->Size());
        case TopEpisodeScalar::ReturnMin: return static_cast<float>(stats.min_return);
        case TopEpisodeScalar::ReturnMax: return static_cast<float>(stats.max_return);
        case TopEpisodeScalar::Replaced: return static_cast<float>(stats.replaced);
        case TopEpisodeScalar::RankLost: return static_cast<float>(stats.rank_lost);
        case TopEpisodeScalar::LengthMin: return static_cast<float>(stats.min_length);
        case TopEpisodeScalar::LengthMean: return static_cast<float>(stats.mean_length);
        case TopEpisodeScalar::LengthMax: return static_cast<float>(stats.max_length);
        case TopEpisodeScalar::LengthLost: return static_cast<float>(stats.length_lost);
        case TopEpisodeScalar::ExpiredReplaced: return static_cast<float>(stats.expired_replaced);
        case TopEpisodeScalar::ExpiredCount: return static_cast<float>(stats.expired_count);
        }
    }
    if (key == kPerBetaMetricKey) return current_per_beta_;
    if (const auto value = ReadDiagnosticScalar(ParseNoisyMetric(key),
        [&](size_t metric) -> std::optional<float> { return noisy_.values[metric]; })) return value;
    if (key.starts_with(kPlasticityProbePrefix)) {
        const auto suffix = key.substr(kPlasticityProbePrefix.size());
        return ReadDiagnosticScalar(anet::nn::ParsePlasticityMetricSuffix(suffix), [&](auto metric) -> std::optional<float> {
        if (!plasticity_.probe_request.Contains(metric)) {
            return std::nullopt;
        }
        if (!plasticity_.probe_features.defined()) return std::nullopt;
        if (!plasticity_.probe_metrics_cache.has_value()) {
            plasticity_.probe_metrics_cache = anet::nn::ComputePlasticityMetrics(
                plasticity_.probe_features, plasticity_.probe_request);
        }
        const auto value = plasticity_.probe_metrics_cache->Get(metric);
        if (!value.has_value()) {
            ANET_SYSTEM_ERROR("Learner plasticity probe cache is missing a requested metric.");
        }
        return value;
        });
    }
    if (key.find(ReplayBuffer::kKeyPrefix) == 0) {
        // ReplayBufferを持たないRun(learner.enabled=false)でも、この prefix は Learner が所有する
        // 既知の名前空間なので値未成立としてNaNを返す。nullopt は購読側で未知key扱いになり、
        // 他sourceを探索した末にupdateごとのWARNへ落ちる。
        if (replay_buffer_ == nullptr) return std::numeric_limits<float>::quiet_NaN();
        return replay_buffer_->GetScalar(key);
    }

    return std::nullopt;
}


// ======================================================
// 学習診断の購読
// ======================================================

void Learner::ConfigureScalarMetricSubscriptions(const std::vector<ScalarMetricSubscription>& subscriptions)
{
    DistributeDiagnosticSubscriptions(subscriptions);
    ValidateDiagnosticSubscriptions();
    PrepareDiagnosticResources();
}

void Learner::DistributeDiagnosticSubscriptions(const std::vector<ScalarMetricSubscription>& subscriptions)
{
    attention_ = AttentionEntropyState{};
    grad_noise_ = GradientNoiseState{};
    q_update_demand_.clear();
    plasticity_ = PlasticityState{};
    noisy_ = NoisyDiagnosticState{};
    policy_churn_.demand.clear();
    replay_fit_demand_.clear();
    const auto update_min = [](int current, int candidate, bool was_enabled) {
        return was_enabled ? std::min(current, candidate) : candidate;
    };
    for (const auto& subscription : subscriptions) {
        if (subscription.scope != RunnerScope::TRAIN || subscription.event != EventType::LEARN) continue;
        const auto& key = subscription.source_key;
        if (subscription.target == EventField::UPDATE_RESULT) {
            if (const auto layer = ParseAttentionEntropyMetric(key)) {
                if (subscription.interval < 1) {
                    ANET_SYSTEM_ERROR("Invalid attention metric interval=" << subscription.interval << " key='" << key << "' expected >=1.");
                }
                if (config_.enabled) attention_.demand.emplace_back(*layer, subscription.interval);
                continue;
            }
            if (q_update_demand_.Add(key, subscription.interval)) continue;
            if (const auto metric = grad_noise_.demand.Add(key, subscription.interval)) {
                const auto i = *metric;
                if (i == GradientNoiseMetric::Scale || i == GradientNoiseMetric::SignalRaw || i == GradientNoiseMetric::VarianceRaw) grad_noise_.subscribed.raw = true;
                else if (i == GradientNoiseMetric::ScaleAdamFeature || i == GradientNoiseMetric::SignalAdamFeatureRaw || i == GradientNoiseMetric::VarianceAdamFeatureRaw) grad_noise_.subscribed.adam[1] = true;
                else if (i == GradientNoiseMetric::ScaleAdamReadout || i == GradientNoiseMetric::SignalAdamReadoutRaw || i == GradientNoiseMetric::VarianceAdamReadoutRaw) grad_noise_.subscribed.adam[2] = true;
                else grad_noise_.subscribed.adam[0] = true;
                continue;
            }
        }
        if (const auto metric = noisy_.demand.Add(key, subscription.interval)) {
            continue;
        }
        if (config_.enabled && subscription.target == EventField::UPDATE_RESULT) {
            if (const auto metric = replay_fit_demand_.Add(key, subscription.interval)) {
                continue;
            }
        }
        if (subscription.target == EventField::UPDATE_RESULT) {
            if (const auto metric = policy_churn_.demand.Add(key, subscription.interval)) {
                continue;
            }
        }
        if (ParseDiagnosticMetric(key, kPlasticityWeightNormMetricKeys)) {
            plasticity_.weight_norm_interval = update_min(
                plasticity_.weight_norm_interval, subscription.interval, plasticity_.weight_norm_enabled);
            plasticity_.weight_norm_enabled = true;
        } else if (key.starts_with(kPlasticityProbePrefix)) {
            const auto metric = anet::nn::ParsePlasticityMetricSuffix(
                key.substr(kPlasticityProbePrefix.size()));
            if (metric.has_value()) plasticity_.probe.Add(*metric, subscription.interval);
        } else if (key.starts_with(kPlasticityTargetPrefix)) {
            const auto metric = anet::nn::ParsePlasticityMetricSuffix(
                key.substr(kPlasticityTargetPrefix.size()));
            if (metric.has_value()) plasticity_.target.Add(*metric, subscription.interval);
        } else if (key.starts_with(kPlasticityPrefix)) {
            const auto metric = anet::nn::ParsePlasticityMetricSuffix(
                key.substr(kPlasticityPrefix.size()));
            if (metric.has_value()) plasticity_.online.Add(*metric, subscription.interval);
        }
    }

}

void Learner::ValidateDiagnosticSubscriptions()
{
    if (!replay_fit_demand_.empty() && target_policy_->GetConfig().IsThompsonSampling()) {
        ANET_SYSTEM_ERROR("Replay fit requires a deterministic target policy; " << target_policy_->GetConfig().full_keys.GetFullKey("policy_type") << "="
            << target_policy_->GetConfig().policy_type << " expected " << kActionPolicyTypeStr_Greedy << ", "
            << kActionPolicyTypeStr_EpsilonGreedy << ", or " << kActionPolicyTypeStr_UQE << ".");
    }
    // 購読のある構成だけで値域・精度と測定用parameterを確定する。
    const bool grad_noise_split = grad_noise_.subscribed.adam[1] || grad_noise_.subscribed.adam[2];
    if (!grad_noise_.demand.empty()) {
        const auto& setting = config_.grad_noise;
        const int batch = config_.replay_batch_size;
        if (batch <= 0 || batch % setting.num_micro_batches != 0) {
            ANET_SYSTEM_ERROR("Invalid " << config_.full_keys.GetFullKey("grad_noise.num_micro_batches") << "="
                              << setting.num_micro_batches << "; expected integer >=2 dividing " << config_.full_keys.GetFullKey("replay_batch_size") << "=" << batch);
        }
        if (config_.use_amp && !config_.use_amp_bf16) {
            ANET_SYSTEM_ERROR("Invalid " << config_.full_keys.GetFullKey("use_amp") << "=true "
                << config_.full_keys.GetFullKey("use_amp_bf16") << "=false for grad_noise metrics; expected FP32 or BF16");
        }
        for (auto& estimator : grad_noise_.estimators)
            estimator = anet::GradientNoiseEstimator(setting.ema_alpha);
        std::set<int> intervals;
        for (const auto& entry : grad_noise_.demand)
            intervals.insert(entry.interval);
        if (intervals.size() > 1) {
            std::ostringstream list;
            for (const auto interval : intervals) {
                if (list.tellp() > 0) list << ",";
                list << interval;
            }
            LOG::warn_once() << "Gradient noise subscription intervals differ: intervals=[" << list.str()
                        << "]; shared EMA updates at the union of measurement points.";
        }
        if (!grad_noise_split) {
            // 群別未購読時はfeatureフラグが結果に影響しないため、既定のfalseで全parameterを渡す。
            for (const auto& parameter : model_.GetOnlineParameters())
                grad_noise_.parameters.push_back({ .parameter = parameter });
        }
    }
}

void Learner::PrepareDiagnosticResources()
{
    const auto missing_config_hint = [this](const std::string& key) -> const char* {
        return config_.full_keys.Contains(key)
            ? ""
            : " This agent does not read this setting; remove the metric subscription that requires it.";
    };
    const bool grad_noise_split = grad_noise_.subscribed.adam[1] || grad_noise_.subscribed.adam[2];
    // Agent が解決した sample/call/batch 設定の検証は NN に委ねる。
    if (config_.enabled && std::ranges::any_of(noisy_.demand, [](const auto& entry) { return entry.metric >= NoisyMetric::QAbsDiff; })
        && !model_.GetOnlineNetwork()->GetNoisyParameterEntries().empty()) {
        if (!noisy_probe_config_) {
            ANET_SYSTEM_ERROR(config_.full_keys.GetFullKey("noisy_probe")
                << " requires a resolved sample forward config." << missing_config_hint("noisy_probe"));
        }
        noisy_.sample_forward = model_.GetOnlineNetwork()->CreateForwardExecutor(*noisy_probe_config_,
            anet::nn::NetworkForwardClock::kTransientRows,
            anet::SeedMaker(GetSeed()).MakeNamedSeed("network_forward.noisy_probe"));
    }

    // hard update と同一位相だけを観測する interval を、設定単位で一度だけ診断する。
    const int hard_update_interval = model_.GetHardUpdateInterval();
    if (hard_update_interval > 0) {
        for (const auto& entry : policy_churn_.demand) {
            const int metrics_interval = entry.interval;
            const int phase_count = hard_update_interval / std::gcd(hard_update_interval, metrics_interval);
            if (phase_count == 1) {
                LOG::warn_once(std::to_string(metrics_interval)) << "Policy churn metrics observe one hard-target phase: target_sync_age=0"
                    << " metrics_interval=" << metrics_interval
                    << " " << model_.GetHardUpdateIntervalKey() << "=" << hard_update_interval << ".";
            }
        }
    }

    if (!plasticity_.online.enabled && !plasticity_.target.enabled
        && !plasticity_.probe.enabled && !plasticity_.weight_norm_enabled
        && !std::ranges::any_of(noisy_.demand, [](const auto& entry) { return entry.metric < NoisyMetric::QAbsDiff; })
        && !grad_noise_split && attention_.demand.empty()) return;
    const auto branch_names = model_.GetOnlineNetwork()->GetBranchNames();
    std::ostringstream available;
    for (size_t i = 0; i < branch_names.size(); ++i) {
        if (i > 0) available << ", ";
        available << branch_names[i];
    }
    if (config_.final_feature_branch_key.empty()) {
        ANET_SYSTEM_ERROR(config_.full_keys.GetFullKey("final_feature_branch_key")
            << "='' is required when feature-boundary diagnostics are subscribed; available_branches=["
            << available.str() << "]" << missing_config_hint("final_feature_branch_key"));
    }
    if (std::ranges::find(branch_names, config_.final_feature_branch_key) == branch_names.end()) {
        ANET_SYSTEM_ERROR("Unknown " << config_.full_keys.GetFullKey("final_feature_branch_key") << "='"
            << config_.final_feature_branch_key << "'. available_branches=[" << available.str()
            << "]" << missing_config_hint("final_feature_branch_key"));
    }
    if (grad_noise_split) {
        const auto split = model_.GetOnlineNetwork()->GetParameterSplit(config_.final_feature_branch_key);
        for (const auto& parameter : split.feature) grad_noise_.parameters.push_back({ .parameter = parameter, .feature = true });
        for (const auto& parameter : split.readout) grad_noise_.parameters.push_back({ .parameter = parameter, .feature = false });
    }
    plasticity_.online_capture = anet::ForwardCapture({ config_.final_feature_branch_key });
    plasticity_.target_capture = anet::ForwardCapture({ config_.final_feature_branch_key });
}


// ======================================================
// Replay fit
// ======================================================

ReplayFitRequirements anet::rl::dqn::ResolveReplayFitRequirements(
    const std::array<bool, kReplayFitMetricKeys.size()>& request, bool use_per)
{
    // 購読時のResource確保と測定回ごとの処理で、同じ指標依存を使う。
    const bool uniform = request[ReplayFitMetric::UniformTdMean] || (use_per && request[ReplayFitMetric::PerSelectivity]);
    return ReplayFitRequirements{
        .uniform = uniform,
        .per = use_per && (request[ReplayFitMetric::PerTdMean] || request[ReplayFitMetric::PerSelectivity]),
        .td_u = request[ReplayFitMetric::UnsampledTdMean] || request[ReplayFitMetric::UnsampledTdRatio] || uniform,
        .td_s = request[ReplayFitMetric::SampledTdMean] || request[ReplayFitMetric::UnsampledTdRatio] || uniform,
        .loss_u = request[ReplayFitMetric::UnsampledLossMean] || request[ReplayFitMetric::UnsampledLossRatio],
        .loss_s = request[ReplayFitMetric::SampledLossMean] || request[ReplayFitMetric::UnsampledLossRatio],
        .counts = request[ReplayFitMetric::UnsampledCount] || request[ReplayFitMetric::SampledCount] || request[ReplayFitMetric::UnsampledAgeMean] || request[ReplayFitMetric::SampledAgeMean] || uniform,
    };
}

std::optional<ReplayFitMetrics> Learner::CaptureReplayFit(const ExperienceSamples& samples)
{
    // 未購読では測定用配列やpackを作らず、cadence判定へも入らない。
    if (replay_fit_demand_.empty()) return std::nullopt;
    const auto request = replay_fit_demand_.MakeRequest(learn_step_);
    if (!std::ranges::any_of(request, [](bool value) { return value; })) return std::nullopt;
    ANET_PROFILE_SCOPE(replay_fit);
    ReplayFitMetrics values;
    values.fill(std::numeric_limits<float>::quiet_NaN());
    // その回の出力の依存だけを合成し、PER無効時の比だけでは群を抽出しない。
    const auto [uniform, per, td_u, td_s, loss_u, loss_s, counts] = ResolveReplayFitRequirements(request, config_.per.enabled);
    SamplingHistoryProbeResult snapshot;
    if (counts || td_u || td_s || loss_u || loss_s) {
        snapshot = replay_buffer_->ProbeSamplingHistory(SamplingHistoryProbeRequest{
            .counts = counts,
            .unsampled_batch_size = td_u || loss_u ? std::optional<int64_t>(config_.replay_fit.probe.batch_size) : std::nullopt,
            .sampled_batch_size = td_s || loss_s ? std::optional<int64_t>(config_.replay_fit.probe.batch_size) : std::nullopt,
        }, &replay_fit_probe_random_, ComponentGammas());
        if (request[ReplayFitMetric::UnsampledCount]) values[ReplayFitMetric::UnsampledCount] = static_cast<float>(snapshot.unsampled_count);
        if (request[ReplayFitMetric::SampledCount]) values[ReplayFitMetric::SampledCount] = static_cast<float>(snapshot.sampled_count);
        if (request[ReplayFitMetric::UnsampledAgeMean]) values[ReplayFitMetric::UnsampledAgeMean] = snapshot.unsampled_age_mean;
        if (request[ReplayFitMetric::SampledAgeMean]) values[ReplayFitMetric::SampledAgeMean] = snapshot.sampled_age_mean;
    }
    if (!snapshot.unsampled && !snapshot.sampled && !per) return values;

    // 診断のforward全体でeval/NoGrad/FP32を保ち、既存captureを触らず例外時もmodeを戻す。
    torch::NoGradGuard no_grad;
    anet::TrainingModeGuard online_eval(*model_.GetOnlineNetwork(), false);
    anet::TrainingModeGuard target_eval(*model_.GetTargetNetwork(), false);
    anet::Autocast full_precision(device_, false, torch::kFloat32);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto u = snapshot.unsampled ? EvaluateReplayFit(*snapshot.unsampled, td_u, loss_u) : std::pair<float, float>{ nan, nan };
    const auto s = snapshot.sampled ? EvaluateReplayFit(*snapshot.sampled, td_s, loss_s) : std::pair<float, float>{ nan, nan };
    const auto ratio = [nan](float numerator, float denominator) {
        return denominator == 0.0f ? nan : numerator / denominator;
    };
    if (request[ReplayFitMetric::UnsampledTdMean]) values[ReplayFitMetric::UnsampledTdMean] = u.first;
    if (request[ReplayFitMetric::SampledTdMean]) values[ReplayFitMetric::SampledTdMean] = s.first;
    if (request[ReplayFitMetric::UnsampledTdRatio]) values[ReplayFitMetric::UnsampledTdRatio] = ratio(u.first, s.first);
    if (request[ReplayFitMetric::UnsampledLossMean]) values[ReplayFitMetric::UnsampledLossMean] = u.second;
    if (request[ReplayFitMetric::SampledLossMean]) values[ReplayFitMetric::SampledLossMean] = s.second;
    if (request[ReplayFitMetric::UnsampledLossRatio]) values[ReplayFitMetric::UnsampledLossRatio] = ratio(u.second, s.second);
    float uniform_td = nan;
    if (uniform) {
        const auto total = snapshot.unsampled_count + snapshot.sampled_count;
        if (total > 0) {
            const double sum = (snapshot.unsampled_count > 0 ? snapshot.unsampled_count * static_cast<double>(u.first) : 0.0)
                + (snapshot.sampled_count > 0 ? snapshot.sampled_count * static_cast<double>(s.first) : 0.0);
            uniform_td = static_cast<float>(sum / total);
        }
        if (request[ReplayFitMetric::UniformTdMean]) values[ReplayFitMetric::UniformTdMean] = uniform_td;
    }
    if (per) {
        const float per_td = EvaluateReplayFit(samples, true, false).first;
        if (request[ReplayFitMetric::PerTdMean]) values[ReplayFitMetric::PerTdMean] = per_td;
        if (request[ReplayFitMetric::PerSelectivity]) values[ReplayFitMetric::PerSelectivity] = ratio(per_td, uniform_td);
    }
    return values;
}

std::pair<float, float> Learner::EvaluateReplayFit(const ExperienceSamples& input, bool td, bool loss)
{
    const auto evaluation = MakeTargetEvaluation(true);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    ANET_PROFILE_SCOPE(transfer);
    const auto batch = input.To(device_);
    const auto normalized = MakeSamplePerception(batch);
    const int64_t size = batch.actions.size(0);
    auto current_input = normalized.obs;
    torch::Tensor taus;
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        taus = evaluation.current_taus(size);
        current_input.Set(anet::rl::dqn::kKey_Taus, taus);
    }
    ANET_PROFILE_SCOPE_NEXT(forward);
    auto current = model_.GetOnlineNetwork()->Forward(current_input);
    AddCombinedActionValues(current);
    const bool distributional = config_.quantile_mode != ActionPolicyConfig::kQuantileModeNone;
    const auto all = current.At(distributional ? "q_dist" : "q");
    const auto selected = GatherSelectedActionValues(all, batch.actions);
    ANET_PROFILE_SCOPE_NEXT(error);
    ElementError error;
    if (config_.intrinsic.decomposed) {
        const CurrentForwardResult state{.input = current_input, .output = current, .all_values = all};
        const auto targets = MakeDecomposedTargets(batch, normalized.obs, normalized.next_obs, state, evaluation);
        const auto gather = [&](const std::string& key) {
            return GatherSelectedActionValues(current.At(key), batch.actions);
        };
        if (loss && config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) taus = taus.unsqueeze(2);
        const auto external = ComputeElementError(gather(distributional ? DecomposedHeadFactory::kExtrinsicQDistOutputKey : DecomposedHeadFactory::kExtrinsicQOutputKey),
            targets.primary, taus, ElementErrorRequest{.td = td, .loss = loss});
        const auto internal = ComputeElementError(gather(distributional ? DecomposedHeadFactory::kIntrinsicQDistOutputKey : DecomposedHeadFactory::kIntrinsicQOutputKey),
            targets.intrinsic, taus, ElementErrorRequest{.td = td, .loss = loss});
        if (td) error.td = external.td.abs() + config_.intrinsic.priority_lambda * internal.td.abs();
        if (loss) error.loss = external.loss + config_.intrinsic.loss_weight * internal.loss;
    } else {
        const auto targets = MakeTarget(batch, normalized.obs, normalized.next_obs, all, evaluation);
        if (loss && config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) taus = taus.unsqueeze(2);
        error = ComputeElementError(selected, targets.primary, taus, ElementErrorRequest{.td = td, .loss = loss});
    }
    // 必要な平均だけをまとめてCPUへ移し、IS weightや学習時の補助診断は適用しない。
    ANET_PROFILE_SCOPE_NEXT(aggregate);
    std::vector<torch::Tensor> means;
    const auto primary_count = GetPrimaryRowCount(batch);
    if (td) means.push_back(SelectPrimaryRows(error.td, primary_count).abs().mean());
    if (loss) means.push_back(SelectPrimaryRows(error.loss, primary_count).mean());
    const auto cpu = torch::stack(means).to(torch::kCPU);
    const auto* data = cpu.data_ptr<float>();
    return std::pair<float, float>{ td ? data[0] : nan, loss ? data[td ? 1 : 0] : nan };
}


// ======================================================
// Noisy Network の診断
// ======================================================

void Learner::CaptureNoisyDiagnostics()
{
    // 各更新で失効させ、購読 cadence が発火した項目だけを成立させる。
    noisy_.values.fill(std::numeric_limits<float>::quiet_NaN());
    const auto request = noisy_.demand.MakeRequest(learn_step_);
    if (std::ranges::any_of(std::span(request).first(NoisyMetric::QAbsDiff), [](bool value) { return value; })) {
        ANET_PROFILE_SCOPE(statistics);
        const auto stats = model_.GetOnlineNetwork()->ComputeNoisyParameterStatistics(config_.final_feature_branch_key).cpu();
        const auto values = stats.accessor<float, 1>();
        for (size_t metric = 0; metric < NoisyMetric::QAbsDiff; ++metric) {
            if (request[metric]) noisy_.values[metric] = values[metric];
        }
    }
    if (!std::ranges::any_of(std::span(request).subspan(NoisyMetric::QAbsDiff), [](bool value) { return value; })) return;
    const auto network = model_.GetOnlineNetwork();
    if (network->GetNoisyParameterEntries().empty()) return;
    ANET_PROFILE_SCOPE(probe);
    if (!noisy_.sample_forward) {
        ANET_SYSTEM_ERROR("Noisy probe Resource is unavailable for subscribed metrics.");
    }
    auto observation = SampleProbeObservation(config_.noisy_probe.probe.batch_size, noisy_probe_random_);
    if (!observation) return;
    auto& input = *observation;
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        const auto midpoint = MakeTauMidpointPositions(config_.noisy_probe.iqn.num_taus,
            torch::TensorOptions().dtype(torch::kFloat32).device(device_));
        input.Set(anet::rl::dqn::kKey_Taus, midpoint.unsqueeze(0)
            .expand({config_.noisy_probe.probe.batch_size, config_.noisy_probe.iqn.num_taus}));
    }
    // 精度・mode・grad の変更はこの測定の lifetime に閉じ、通常 forward へ漏らさない。
    torch::NoGradGuard no_grad;
    anet::Autocast autocast_guard(device_, false, torch::kFloat32);
    anet::TrainingModeGuard training_guard(*network, false);
    auto mean_output = network->Forward(input);
    AddCombinedActionValues(mean_output);
    const auto mean_q = mean_output.At(HeadFactoryBase::kQOutputKey);
    const auto metrics = MeasureNoisyQProbe(mean_q, config_.noisy_probe.num_draws, [&](int) {
        const anet::nn::NetworkForwardCallInfo info({.clock = ++noisy_.forward_clock});
        auto output = noisy_.sample_forward->Forward(input, info);
        AddCombinedActionValues(output);
        return output.At(HeadFactoryBase::kQOutputKey);
    }, ReadActionMaskForBatch(input));
    for (size_t metric = NoisyMetric::QAbsDiff; metric < kNoisyMetricKeys.size(); ++metric) {
        if (request[metric]) noisy_.values[metric] = metrics[metric - NoisyMetric::QAbsDiff];
    }

}


// ======================================================
// Attention の診断
// ======================================================

torch::Tensor Learner::CaptureAttentionEntropy()
{
    bool due = false;
    for (auto& entry : attention_.demand) if (entry.gate.ShouldFire(learn_step_)) due = true;
    if (!due) return {};
    ANET_PROFILE_FUNC();

    // 専用の非復元抽選と既存の正規化適用だけを使い、学習側の状態へ触れない。
    torch::NoGradGuard no_grad;
    const auto observation = SampleProbeObservation(config_.attention_entropy.probe.batch_size, attention_entropy_probe_random_);
    if (!observation) return {};
    const auto dtype = config_.use_amp_bf16 ? torch::kBFloat16 : torch::kHalf;
    anet::Autocast amp(device_, config_.use_amp, dtype);
    const auto prefix = std::string(anet::nn::kTransformerEncoderAttentionEntropyCaptureKey) + "/";
    anet::ForwardCapture capture({ prefix });
    model_.ForwardOnlineUpTo(*observation, config_.final_feature_branch_key, &capture);

    // サイズは同期せず調べ、全moduleの層を実行順に連結して一度だけCPUへ転送する。
    std::vector<torch::Tensor> values;
    int64_t layer_count = 0;
    std::ostringstream written;
    for (const auto& [key, value] : capture.GetAll(prefix)) {
        if (value.dim() != 1 || value.scalar_type() != torch::kFloat32) {
            ANET_SYSTEM_ERROR("Attention capture key='" << key << "' shape=" << value.sizes() << " expected FP32 [layers].");
        }
        written << key << ":" << value.numel() << ", ";
        layer_count += value.numel();
        values.push_back(value);
    }
    for (const auto& entry : attention_.demand) {
        if (entry.layer >= layer_count) {
            ANET_SYSTEM_ERROR("Invalid scalar key='attention_entropy.[" << entry.layer << "]' layer_count=" << layer_count
                << " expected n in [0," << layer_count - 1 << "] written_keys_and_layers=[" << written.str() << "].");
        }
    }
    return torch::cat(values).to(torch::kCPU);
}


// ======================================================
// 可塑性の診断
// ======================================================

void Learner::CapturePlasticityProbe()
{
    ANET_PROFILE_SCOPE(plasticity_probe);

    const auto observation = SampleProbeObservation(config_.plasticity.probe.batch_size, plasticity_probe_random_);
    if (!observation) return;
    const torch::ScalarType amp_dtype = config_.use_amp_bf16 ? torch::kBFloat16 : torch::kHalf;
    anet::Autocast amp_guard(device_, config_.use_amp, amp_dtype);
    const auto state = model_.ForwardOnlineUpTo(*observation, config_.final_feature_branch_key);
    plasticity_.probe_features = state.At(config_.final_feature_branch_key).detach();
    if (plasticity_.probe_features.dim() != 2) {
        ANET_SYSTEM_ERROR("Plasticity probe feature must be rank-2 (N, D). feature_key='"
            << config_.final_feature_branch_key << "' shape=" << plasticity_.probe_features.sizes());
    }
    plasticity_.probe_metrics_cache.reset();
}


// ======================================================
// 方策変化の診断
// ======================================================

void Learner::PreparePolicyChurnRequest()
{
    // update を跨ぐ probe と Q を失効させ、現在 cadence の要求だけを再構築する。
    policy_churn_.request.fill(false);
    policy_churn_.probe_obs = {};
    policy_churn_.fixed_taus = torch::Tensor();
    policy_churn_.online_before = torch::Tensor();
    policy_churn_.online_after = torch::Tensor();
    policy_churn_.request = policy_churn_.demand.MakeRequest(learn_step_);
}

void Learner::CapturePolicyChurnProbe()
{
    if (!policy_churn_.AnyQRequest()) return;
    ANET_PROFILE_SCOPE_FULL(sample, "Learner::PolicyChurn.sample");

    auto observation = SampleProbeObservation(config_.policy_churn.probe.batch_size, policy_churn_probe_random_);
    if (!observation) return;
    policy_churn_.probe_obs = std::move(*observation);

    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
        const auto midpoint = MakeTauMidpointPositions(config_.policy_churn.iqn.num_taus, options);
        policy_churn_.fixed_taus = midpoint.unsqueeze(0)
            .expand({ config_.policy_churn.probe.batch_size, config_.policy_churn.iqn.num_taus });
    }
}

torch::Tensor Learner::ForwardPolicyChurnExpectedQ(bool target) const
{
    torch::NoGradGuard no_grad;
    anet::Autocast autocast_guard(device_, false, torch::kFloat32);
    auto network = target ? model_.GetTargetNetwork() : model_.GetOnlineNetwork();
    anet::TrainingModeGuard training_guard(*network, false);

    // IQN は 1 update 内で共有する固定 midpoint taus を shallow copy へ注入する。
    auto input = policy_churn_.probe_obs;
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        input.Set(anet::rl::dqn::kKey_Taus, policy_churn_.fixed_taus);
    }
    auto output = network->Forward(input);
    AddCombinedActionValues(output);
    const auto q = output.At(HeadFactoryBase::kQOutputKey);
    if (q.scalar_type() != torch::kFloat32) {
        ANET_SYSTEM_ERROR("Policy churn forward must produce float32 Q values. dtype="
            << c10::toString(q.scalar_type()) << ".");
    }
    return q.detach();
}

void Learner::CapturePolicyChurnOnlineBefore()
{
    if (!policy_churn_.NeedsOnlineBefore() || !policy_churn_.probe_obs.Defined()) return;
    ANET_PROFILE_SCOPE_FULL(online_before, "Learner::PolicyChurn.online_before");
    policy_churn_.online_before = ForwardPolicyChurnExpectedQ(false);
}

void Learner::CapturePolicyChurnOnlineAfter()
{
    if (!policy_churn_.NeedsOnlineAfter() || !policy_churn_.probe_obs.Defined()) return;
    ANET_PROFILE_SCOPE_FULL(online_after, "Learner::PolicyChurn.online_after");
    policy_churn_.online_after = ForwardPolicyChurnExpectedQ(false);
}

void Learner::FinalizePolicyChurn(BatchUpdateResult& result)
{
    const bool any_request = std::ranges::any_of(policy_churn_.request, [](bool value) { return value; });
    if (!any_request) return;
    ANET_PROFILE_SCOPE_FULL(aggregate, "Learner::PolicyChurn.aggregate");

    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto values = torch::full(
        { static_cast<int64_t>(kPolicyChurnMetricKeys.size()) },
        std::numeric_limits<float>::quiet_NaN(), options);
    const auto set_value = [&](size_t index, const torch::Tensor& value) {
        if (policy_churn_.request[index]) values[static_cast<int64_t>(index)] = value.to(torch::kCPU);
    };

    const auto legal = policy_churn_.probe_obs.Defined() ? ReadActionMaskForBatch(policy_churn_.probe_obs) : torch::Tensor();
    const auto disagreement = [&](const torch::Tensor& first, const torch::Tensor& second) {
        const auto changed = SelectLegalArgmax(first, legal).ne(SelectLegalArgmax(second, legal)).to(torch::kFloat32);
        return ComputeMaskedMean(changed, legal.defined() ? legal.any(1) : torch::Tensor());
    };
    // online update 差分は before/after の両方が成立した場合だけ集計する。
    if (policy_churn_.online_before.defined() && policy_churn_.online_after.defined()) {
        const auto delta = policy_churn_.online_after - policy_churn_.online_before;
        set_value(PolicyChurnMetric::ActionRatio, disagreement(policy_churn_.online_before, policy_churn_.online_after));
        set_value(PolicyChurnMetric::QDeltaAbsMean, ComputeMaskedMean(delta.abs(), legal));
        if (legal.defined()) {
            // 行動ごとの分母は、その行動が合法だった観測の件数。
            const auto counts = legal.sum(0);
            const auto means = delta.masked_fill(~legal, 0).sum(0) / counts.clamp_min(1);
            const auto valid = counts.gt(0);
            const auto extreme = [&](const torch::Tensor& values) {
                return values.masked_fill(~valid, std::numeric_limits<float>::lowest()).max()
                    .masked_fill(~valid.any(), std::numeric_limits<float>::quiet_NaN());
            };
            set_value(PolicyChurnMetric::QDeltaSignedMax, extreme(means));
            set_value(PolicyChurnMetric::QDeltaSignedMin, -extreme(-means));
        } else {
            const auto action_mean = delta.mean(0);
            set_value(PolicyChurnMetric::QDeltaSignedMax, action_mean.max());
            set_value(PolicyChurnMetric::QDeltaSignedMin, action_mean.min());
        }
    }

    // target 指標は通常 target update 後の online/target を同一 probe 上で比較する。
    if (policy_churn_.NeedsTargetAfter() && policy_churn_.online_after.defined()) {
        ANET_PROFILE_SCOPE_FULL(target_after_profile, "Learner::PolicyChurn.target_after");
        const auto target_after = ForwardPolicyChurnExpectedQ(true);
        set_value(PolicyChurnMetric::TargetPolicyDisagreement, disagreement(policy_churn_.online_after, target_after));
        set_value(PolicyChurnMetric::TargetQDeltaAbsMean, ComputeMaskedMean((policy_churn_.online_after - target_after).abs(), legal));
    }

    if (policy_churn_.request[PolicyChurnMetric::TargetSyncAge] && model_.GetHardUpdateInterval() > 0) {
        values[PolicyChurnMetric::TargetSyncAge] = static_cast<float>(learn_step_ % model_.GetHardUpdateInterval());
    }
    result.policy_churn_metrics = std::move(values);
}

std::optional<torch::Tensor> Learner::GetTensor(const std::string& key, int64_t index) const
{
    if (key.find(ReplayBuffer::kKeyPrefix) == 0 && replay_buffer_ != nullptr)
        return replay_buffer_->GetTensor(key);

    return std::nullopt;
}

std::optional<std::vector<torch::Tensor>> Learner::GetTensorVector(const std::string& key, int64_t index) const
{
    if (key.find(ReplayBuffer::kKeyPrefix) == 0 && replay_buffer_ != nullptr)
        return replay_buffer_->GetTensorVector(key);

    return std::nullopt;
}


// ======================================================
// Optimizer の構築
// ======================================================

std::vector<std::string> Learner::OptimizerRoles() const
{
    if (model_.GetSkipOnlineNetwork()) return {kOptimizerRolePrimary, kOptimizerRolePrimarySigma, kOptimizerRoleSkip, kOptimizerRoleSkipSigma};
    return model_.GetOnlineNetwork()->GetNoisyParameterEntries().empty()
        ? std::vector<std::string>{kOptimizerRolePrimary} : std::vector<std::string>{kOptimizerRolePrimary, kOptimizerRolePrimarySigma};
}

std::vector<torch::optim::AdamWOptions> Learner::BuildOptimizerOptions() const
{
    // 構築と引き継ぎで同じ設定を使い、通常・sigma の group 順を保つ。
    std::vector<torch::optim::AdamWOptions> options{
        torch::optim::AdamWOptions(anet::ProfiledValue<float>(config_.learning_rate).Evaluate(0)).weight_decay(anet::ProfiledValue<float>(config_.weight_decay).Evaluate(0)).eps(config_.adam_eps)
    };
    if (model_.GetSkipOnlineNetwork()) {
        auto sigma = options.front();
        sigma.weight_decay(config_.noisy_weight_decay);
        return {options.front(), sigma, options.front(), sigma};
    }
    if (!model_.GetOnlineNetwork()->GetNoisyParameterEntries().empty()) {
        auto sigma_options = options.front();
        sigma_options.weight_decay(config_.noisy_weight_decay);
        options.push_back(sigma_options);
    }
    return options;
}

void Learner::SetupOptimizer()
{
    // Q 側は Head 構成ごとに早期 return するため、どの構成にも共通の V を先に初期化する。
    if (const auto& value = model_.GetStateValueNetworks().value) {
        state_value_learning_rate_.emplace(config_.state_value.learning_rate);
        auto options = BuildOptimizerOptions().front();
        options.lr(state_value_learning_rate_->Evaluate(0));
        if (config_.use_fused_optimizer) state_value_optimizer_ = std::make_unique<anet::FusedAdamW>(value->parameters(), options);
        else state_value_optimizer_ = std::make_unique<torch::optim::AdamW>(value->parameters(), options);
    }
    if (config_.intrinsic.decomposed) {
        std::unordered_set<const c10::TensorImpl*> sigma_ids;
        for (const auto& entry : model_.GetOnlineNetwork()->GetNoisyParameterEntries()) sigma_ids.insert(entry.sigma.unsafeGetTensorImpl());
        std::array<std::vector<torch::Tensor>, 4> parameters;
        for (const auto& entry : model_.GetOnlineNetwork()->named_parameters()) {
            const bool internal = entry.key().starts_with(DecomposedHeadFactory::kIntrinsicParameterPrefix);
            if (internal || entry.key().starts_with(DecomposedHeadFactory::kExtrinsicParameterPrefix)) value_head_parameters_[internal ? 1 : 0].push_back(entry.value());
            parameters[(internal ? 2 : 0) + (sigma_ids.contains(entry.value().unsafeGetTensorImpl()) ? 1 : 0)].push_back(entry.value());
        }
        if (config_.intrinsic.feature_gradient == LearnerConfig::kFeatureGradientSplit) {
            const auto options = BuildOptimizerOptions().front();
            std::vector<torch::optim::OptimizerParamGroup> groups;
            for (size_t i = 0; i < parameters.size(); ++i) {
                auto group_options = options;
                // 共有部分のdecayは外的の更新で1回だけ、内的Headは自分の更新で1回だけ掛ける。
                group_options.weight_decay(i < 2 ? 0.0 : i == 3 ? config_.noisy_weight_decay : options.weight_decay());
                groups.emplace_back(parameters[i], std::make_unique<torch::optim::AdamWOptions>(group_options));
            }
            if (config_.use_fused_optimizer) intrinsic_optimizer_ = std::make_unique<anet::FusedAdamW>(groups, options);
            else intrinsic_optimizer_ = std::make_unique<torch::optim::AdamW>(groups, options);
        }
    }
    optimizer_sigma_groups_.clear();
    for (const auto& role : OptimizerRoles()) optimizer_sigma_groups_.push_back(role.ends_with(kOptimizerSigmaRoleSuffix));
    const auto options = BuildOptimizerOptions();
    const auto& opts = options.front();
    LOG::verbose() << "Learner: lr=" << opts.lr() << " weight_decay=" << opts.weight_decay()
        << " eps=" << opts.eps() << " fused=" << config_.use_fused_optimizer;
    if (model_.GetSkipOnlineNetwork()) {
        std::vector<torch::optim::OptimizerParamGroup> groups;
        for (const auto& network : {model_.GetOnlineNetwork(), model_.GetSkipOnlineNetwork()}) {
            std::unordered_set<const c10::TensorImpl*> sigma_ids;
            for (const auto& entry : network->GetNoisyParameterEntries()) sigma_ids.insert(entry.sigma.unsafeGetTensorImpl());
            std::vector<torch::Tensor> regular, sigma;
            for (const auto& parameter : network->parameters()) {
                (sigma_ids.contains(parameter.unsafeGetTensorImpl()) ? sigma : regular).push_back(parameter);
            }
            groups.emplace_back(regular, std::make_unique<torch::optim::AdamWOptions>(options[groups.size()]));
            groups.emplace_back(sigma, std::make_unique<torch::optim::AdamWOptions>(options[groups.size()]));
        }
        if (config_.use_fused_optimizer) optimizer_ = std::make_unique<anet::FusedAdamW>(groups, opts);
        else optimizer_ = std::make_unique<torch::optim::AdamW>(groups, opts);
        if (config_.skip.feature_gradient == LearnerConfig::kFeatureGradientSplit) {
            // primaryのdecayはQ側で一度だけ掛け、sigmaを含むskip側の状態を別に持つ。
            auto skip_options = opts;
            skip_options.weight_decay(0);
            if (config_.use_fused_optimizer) skip_primary_optimizer_ = std::make_unique<anet::FusedAdamW>(model_.GetOnlineParameters(), skip_options);
            else skip_primary_optimizer_ = std::make_unique<torch::optim::AdamW>(model_.GetOnlineParameters(), skip_options);
        }
        return;
    }
    const auto entries = model_.GetOnlineNetwork()->GetNoisyParameterEntries();
    // Noisy OFF は既存の単一 group と parameter 順序をそのまま維持する。
    if (entries.empty()) {
        if (config_.use_fused_optimizer) {
            optimizer_ = std::make_unique<anet::FusedAdamW>(model_.GetOnlineParameters(), opts);
        } else {
            optimizer_ = std::make_unique<torch::optim::AdamW>(model_.GetOnlineParameters(), opts);
        }
        return;
    }
    // 計算部品が公開した対応だけから sigma を分類し、parameter 名には依存しない。
    std::unordered_set<const c10::TensorImpl*> sigma_ids;
    for (const auto& entry : entries) sigma_ids.insert(entry.sigma.unsafeGetTensorImpl());
    std::vector<torch::Tensor> ordinary_parameters;
    std::vector<torch::Tensor> sigma_parameters;
    for (const auto& parameter : model_.GetOnlineParameters()) {
        (sigma_ids.contains(parameter.unsafeGetTensorImpl()) ? sigma_parameters : ordinary_parameters).push_back(parameter);
    }
    std::vector<torch::optim::OptimizerParamGroup> groups;
    groups.emplace_back(ordinary_parameters, std::make_unique<torch::optim::AdamWOptions>(opts));
    groups.emplace_back(sigma_parameters, std::make_unique<torch::optim::AdamWOptions>(options[1]));
    // 両 optimizer は未定義勾配の parameter を skip し、mu-only では decay も適用しない。
    if (config_.use_fused_optimizer) {
        optimizer_ = std::make_unique<anet::FusedAdamW>(groups, opts);
    } else {
        optimizer_ = std::make_unique<torch::optim::AdamW>(groups, opts);
    }
}


// ======================================================
// ReplayBuffer の構築
// ======================================================

void Learner::SetupReplayBuffer(const BatchEnvSpec batch_env_spec, const EnvSpec& env_spec, seed_t seed,
    const LearnerPerceptionSetup* perception_setup)
{
    // 通常と上位エピソードの Replay、Sample が同じ Frame を扱う。
    auto replay_spec = env_spec;
    std::vector<anet::SeriesRange> ranges;
    if (perception_setup) {
        replay_spec.state_spec.obs_spec = perception_setup->frame_specs;
        // Sample の入力範囲を確定し、必要な履歴を含めて上位エピソードの長さを検査する。
        sample_perception_ = perception_setup->builder.BuildForwarder(MakePerceptionFromSeriesRequest(),
            perception_setup->frame_specs, MakeActionSeriesSpecs(env_spec.action_spec));
        ranges = sample_perception_->GetRequiredSeries();
        ValidateActionMaskSpec(env_spec, sample_perception_.get());
        anet::RequireSameSpecs(perception_setup->expected_specs, sample_perception_->GetOutputSpecs(),
            anet::SpecMatch::All, "Sample perception output");
    }
    config_.ValidateTopEpisodeLearning(1 + anet::GetSeriesLookback(ranges),
        model_.GetSkipOnlineNetwork() ? model_.GetSkipConfig().max_length : 1);
    // 学習しないRunではcapacity分の確保が丸ごと無駄になるため構築しない。
    // 学習経路の無条件derefはUpdateFromBatchの早期returnで到達不能で、
    // metrics accessor側(GetScalar/GetTensor/GetTensorVector)は既にnullptrガード済み。
    if (!config_.enabled) return;

    const auto initial_priority_mode = ParseReplayInitialPriorityMode(config_);
    ValidateReplayPriorityConfig(config_, initial_priority_mode);
    anet::rl::ReplayBufferConfig rep_config{};
    rep_config.full_keys.CopyFieldFrom("capacity", config_.full_keys, "replay_capacity");
    rep_config.full_keys.CopyFieldFrom("n_step", config_.full_keys, "n_step");
    rep_config.capacity = config_.replay_capacity;
    if (config_.sail.enabled) {
        rep_config.episode_discounted_returns.push_back({
            .include_truncated = config_.sail.truncation_mode == LearnerConfig::kTopEpisodeTerminal});
        sail_alpha_.emplace(config_.sail.alpha);
        if (UsesIqnTaus()) sail_random_.emplace(anet::SeedMaker(seed).MakeNamedSeed("replay_sail"));
        if (config_.munchausen.enabled && config_.sail.clip_min < 0)
            LOG::warn_once() << config_.full_keys.GetFullKey("sail.clip_min") << "=" << config_.sail.clip_min
                << " with " << config_.full_keys.GetFullKey("munchausen.enabled") << "=true: both target terms penalize non-greedy actions.";
    }
    rep_config.needs_return_recompute = {config_.gamma.type != kConstantScheduleType};
    if (config_.intrinsic.decomposed) {
        rep_config.reward_component_count = 2;
        rep_config.needs_return_recompute = {config_.gamma.type != kConstantScheduleType,
            config_.GetIntrinsicGammaConfig().type != kConstantScheduleType};
    }
    if (model_.GetStateValueNetworks().value) {
        rep_config.episode_only_reward_count = 1;
        rep_config.episode_discounted_returns.push_back({
            .key = kStateValueReturn, .reward_column = rep_config.reward_component_count,
            .include_truncated = config_.state_value.truncation_mode == LearnerConfig::kTopEpisodeTerminal});
    }
    rep_config.n_step = config_.use_n_step ? config_.n_step : 1;
    if (model_.GetSkipOnlineNetwork()) {
        // 窓の抽出・抽選・転送は共通機構へ任せ、閉じる条件だけを選ぶ。
        const auto limit = model_.GetSkipConfig().max_length;
        if (config_.skip.target_window == LearnerConfig::kTargetWindowActionChange) {
            rep_config.window_rule = CreateSampleWindowRule(SampleWindowRuleKind::ACTION_CHANGE, limit);
        } else if (config_.skip.target_window == LearnerConfig::kTargetWindowEpisodeEnd) {
            rep_config.window_rule = CreateSampleWindowRule(SampleWindowRuleKind::EPISODE_END, limit);
        } else {
            rep_config.window_rule = CreateSampleWindowRule(SampleWindowRuleKind::DECISION, limit);
        }
    }

    if (config_.per.enabled) {
        for (const auto* key : {"per.alpha", "per.initial_priority.fixed.value", "per.initial_priority.mode", "per.is_weight_norm_mode"}) {
            rep_config.full_keys.CopyFieldFrom(key, config_.full_keys, key);
        }
        rep_config.sampler_type = anet::rl::ReplaySamplerType::PRIORITIZED;
        rep_config.per.alpha = config_.per.alpha;
        rep_config.per.initial_priority.fixed.value = config_.per.initial_priority.fixed.value;
        rep_config.per.initial_priority.mode = initial_priority_mode;
        rep_config.per.is_weight_norm_mode = ParseReplayImportanceWeightNormMode(config_);
        current_per_beta_ = per_beta_.Evaluate(0);
    } else {
        rep_config.sampler_type = ReplaySamplerType::UNIFORM;
    }
    rep_config.series_ranges = std::move(ranges);

    // PER無効時のmodeはPER有効化に備えた設定値でしかない(sampler=UNIFORMでReplayBufferへ渡さない)。
    // estimatorもActorヒントも作らず完全に不活性にする。
    std::unique_ptr<InitialPriorityEstimator> estimator;
    if (config_.per.enabled && initial_priority_mode == ReplayInitialPriorityMode::ACTOR_APPROX) {
        estimator = CreateInitialPriorityEstimator(config_);
    }
    auto primary_replay = anet::rl::CreateReplayBuffer(
        rep_config, replay_spec, batch_env_spec.num_envs, torch::kCPU, false, seed, std::move(estimator));
    const auto& top = config_.top_episode;
    if (top.enabled) {
        const int horizon = std::max(rep_config.n_step, rep_config.window_rule ? model_.GetSkipConfig().max_length : 1);

        auto memory_config = rep_config;
        memory_config.episode_discounted_returns.clear();
        memory_config.episode_only_reward_count = 0;
        memory_config.sampler_type = ReplaySamplerType::UNIFORM;
        memory_config.per.initial_priority.mode = ReplayInitialPriorityMode::FIXED;
        memory_config.capacity = (static_cast<int64_t>(top.max_episode_length) + horizon) * top.episodes;
        top_episode_replay_ = CreateReplayBuffer(memory_config, replay_spec, top.episodes, torch::kCPU, false, seed);
        const auto report = [](const TopEpisodeMemory::Admission& admission) {
            std::ostringstream line;
            line << "Top episode " << (admission.replaced ? "replaced" : "admitted")
                << ": source_lane=" << admission.entry.source_lane << " episode_count=" << admission.entry.episode_count
                << " slot=" << admission.slot << " episode_reward_sum=" << admission.entry.episode_reward_sum
                << " suffix_reward_sum=" << admission.entry.suffix_reward_sum
                << " episode_length=" << admission.entry.episode_length;
            if (admission.replaced) {
                line << " replaced_source_lane=" << admission.replaced->source_lane
                    << " replaced_episode_count=" << admission.replaced->episode_count
                    << " replaced_episode_length=" << admission.replaced->episode_length
                    << " replaced_expired=" << admission.replaced_expired;
            }
            LOG::verbose() << line.str();
        };
        auto tie_mode = TopEpisodeMemory::TieMode::Newer;
        if (top.tie.mode == LearnerConfig::kTopEpisodeShorter) tie_mode = TopEpisodeMemory::TieMode::Shorter;
        else if (top.tie.mode == LearnerConfig::kTopEpisodeFreshShorter) tie_mode = TopEpisodeMemory::TieMode::FreshShorter;
        const TopEpisodeMemory::TieConfig tie{.mode = tie_mode,
            .fresh_shorter = {.lifetime_steps = top.tie.fresh_shorter.lifetime_steps}};
        top_episode_memory_ = std::make_shared<TopEpisodeMemory>(top_episode_replay_, top.episodes, 0, tie, report);
        auto capture = CreateEpisodeCapturingReplayBuffer(std::move(primary_replay), top_episode_memory_, batch_env_spec.num_envs,
            rep_config.capacity / batch_env_spec.num_envs, top.max_episode_length, 0, top.truncation_mode == LearnerConfig::kTopEpisodeTerminal);
        top_episode_count_.emplace(top.batch_size);
        if (top.lower_bound.enabled) top_episode_weight_.emplace(top.lower_bound.loss_weight);
        if (top.margin.enabled) margin_weight_.emplace(top.margin.loss_weight);
        if (top.td.mode == LearnerConfig::kTopEpisodeSail) {
            sail_alpha_.emplace(top.td.sail.alpha);
            if (UsesIqnTaus()) sail_random_.emplace(anet::SeedMaker(seed).MakeNamedSeed("top_episode_sail"));
        }
        const auto selected = top_episode_count_->Value();
        mixed_replay_ = CreateMixedReplayBuffer({{.replay = capture, .count = config_.replay_batch_size - selected, .receives_push = true},
            {.replay = top_episode_replay_, .count = selected, .receives_push = false}});
        replay_buffer_ = mixed_replay_;
    } else {
        replay_buffer_ = std::move(primary_replay);
    }
    if (config_.use_rb_prefetch) {
        this->replay_buffer_ = std::make_shared<anet::rl::PrefetchingReplayBuffer>(this->replay_buffer_, device_);
    }
    if (perception_setup) {
        anet::RequireSameSpecs(sample_perception_->GetInputSpecs(), replay_buffer_->GetSampleObsSpecs(),
            anet::SpecMatch::All, "Replay series input");
    }
}


// ======================================================
// 学習バッチの観測
// ======================================================

SamplePerception Learner::MakeSamplePerception(const anet::rl::ExperienceSamples& samples) const
{
    auto obs = samples.obs;
    auto next_obs = samples.next_state.next_obs;
    if (sample_perception_) {
        // ReplayBuffer が取り出した束を、Noise や行動の問い合わせと同じ Perception にそろえる。
        obs = sample_perception_->Forward(obs);
        next_obs = sample_perception_->Forward(next_obs);
    }
    return { obs, next_obs };
}

std::optional<anet::TensorDict> Learner::SampleProbeObservation(int batch_size, anet::RandomGenerator& random) const
{
    // 学習/PER とは別の一様非復元抽選を使い、必要な件数が揃った場合だけ測る。
    ExperienceSamples cpu_samples;
    if (!replay_buffer_->SampleUniqueUniform(cpu_samples, batch_size, random, ComponentGammas())) return std::nullopt;
    const auto samples = cpu_samples.To(device_);
    ValidateDeviceSamples(samples, batch_size);
    // probe は今の観測だけを読む。次の観測の Perception は学習経路に残す。
    return sample_perception_ ? sample_perception_->Forward(samples.obs) : samples.obs;
}

std::optional<GradientNoiseMetrics> Learner::CaptureGradientNoise(const torch::Tensor& weighted_element_loss)
{
    // 未購読・未発火ではTensor、勾配、payloadを作らない。
    if (grad_noise_.demand.empty() || !std::ranges::any_of(grad_noise_.request, [](bool requested) { return requested; }))
        return std::nullopt;
    ANET_PROFILE_FUNC();
    // SetupOptimizerはAdamWまたはその派生のFusedAdamWだけを生成するため、このcastが成立する。
    const auto measurement =
        anet::MeasureGradientNoise(weighted_element_loss, grad_noise_.parameters, static_cast<const torch::optim::AdamW&>(*optimizer_),
            config_.grad_noise.num_micro_batches, config_.adam_eps, grad_noise_.subscribed);
    const auto raw_ema = grad_noise_.estimators[0].Update(measurement.raw);
    std::array<anet::GradientNoiseEstimate, 3> adam_ema;
    for (size_t group = 0; group < 3; ++group)
        adam_ema[group] = grad_noise_.estimators[group + 1].Update(measurement.adam[group]);
    const auto scale = [](const anet::GradientNoiseEstimate& estimate) {
        return estimate.signal > 0 ? estimate.variance / estimate.signal : std::numeric_limits<double>::quiet_NaN();
    };
    const auto values = MakeDiagnosticValues<GradientNoiseMetric::Count,
        GradientNoiseMetric::ScaleAdam, GradientNoiseMetric::ScaleAdamFeature, GradientNoiseMetric::ScaleAdamReadout,
        GradientNoiseMetric::RatioAdam, GradientNoiseMetric::Scale, GradientNoiseMetric::SignalAdam,
        GradientNoiseMetric::VarianceAdam, GradientNoiseMetric::SignalAdamRaw, GradientNoiseMetric::VarianceAdamRaw,
        GradientNoiseMetric::SignalRaw, GradientNoiseMetric::VarianceRaw, GradientNoiseMetric::SignalAdamFeatureRaw,
        GradientNoiseMetric::VarianceAdamFeatureRaw, GradientNoiseMetric::SignalAdamReadoutRaw, GradientNoiseMetric::VarianceAdamReadoutRaw>(scale(adam_ema[0]), scale(adam_ema[1]), scale(adam_ema[2]),
        scale(adam_ema[0]) / weighted_element_loss.size(0), scale(raw_ema), adam_ema[0].signal, adam_ema[0].variance,
        measurement.adam[0].signal, measurement.adam[0].variance, measurement.raw.signal, measurement.raw.variance,
        measurement.adam[1].signal, measurement.adam[1].variance, measurement.adam[2].signal, measurement.adam[2].variance);
    GradientNoiseMetrics result;
    result.fill(std::numeric_limits<float>::quiet_NaN());
    // EMA更新と公開を分離し、当該key自身が発火した値だけを確定する。
    for (size_t i = 0; i < values.size(); ++i) {
        if (grad_noise_.request[i] && std::isfinite(values[i]) && std::abs(values[i]) <= std::numeric_limits<float>::max()) {
            result[i] = static_cast<float>(values[i]);
        }
    }
    return result;
}


// ======================================================
// 状態価値の損失
// ======================================================

StateValueLoss anet::rl::dqn::ComputeStateValueLoss(const torch::Tensor& prediction, const torch::Tensor& returns,
    const torch::Tensor& known, const torch::Tensor& weights, float reward_scale)
{
    ANET_PROFILE_FUNC();
    // 1 行に 1 つの予測・教師・印が対応する。列ベクトルとの broadcast は許さない。
    if (prediction.dim() != 1 || prediction.sizes() != returns.sizes() || known.sizes() != prediction.sizes()
        || known.scalar_type() != torch::kBool || (weights.defined() && weights.sizes() != prediction.sizes()))
        ANET_SYSTEM_ERROR("Invalid state value batch: prediction=" << prediction.sizes()
            << " returns=" << returns.sizes() << " known=" << anet::ToDefString(known)
            << " weights=" << (weights.defined() ? anet::ToDefString(weights) : "undefined")
            << "; expected matching vectors with a bool known mask.");
    const auto targets = returns * reward_scale;
    const auto count = known.sum().to(torch::kFloat32);
    const auto squared = torch::where(known, prediction - targets, 0).square();
    const auto weighted = (weights.defined() ? squared * weights : squared).sum() / count.clamp_min(1);
    // 既知行が無いとき、診断の平均だけは 0/0 で NaN にする。
    torch::NoGradGuard guard;
    return {.weighted = weighted, .loss = squared.sum() / count, .known = count / prediction.size(0),
        .mean = torch::where(known, prediction, 0).sum() / count,
        .target_mean = torch::where(known, targets, 0).sum() / count,
        .explained_variance = anet::rl::ComputeExplainedVariance(prediction, targets, known)};
}


// ======================================================
// 勾配更新
// ======================================================

OptimizerStepResult Learner::Optimize(const torch::Tensor& primary_loss, const torch::Tensor& weighted_element_loss,
    const torch::Tensor& skip_loss, const torch::Tensor& intrinsic_loss)
{
	ANET_PROFILE_FUNC();
	
    auto parameters = model_.GetOnlineParameters();

    OptimizerStepResult result;
    result.grad_noise = CaptureGradientNoise(weighted_element_loss);
    result.grad_clip_tau = config_.use_grad_clip ? config_.grad_clip_tau : std::numeric_limits<float>::infinity();

    // 全経路で最後の backward のあとに呼ぶ。検査の同期は他の Network とまとめる。
    const auto prepare_value_gradients = [&] {
        if (!state_value_optimizer_) return;
        ANET_PROFILE_SCOPE(state_value_gradients);
        const auto grads = anet::CollectDefinedGrads(model_.GetStateValueNetworks().value->parameters());
        result.state_value_grad_norm = anet::ForeachGradNorm(grads);
#if ANET_ENABLE_TENSOR_NAN_CHECK
        std::vector<torch::Tensor> norms{result.grad_norm_tensor, result.state_value_grad_norm};
        for (const auto& norm : {result.skip_grad_norm, result.skip_primary_grad_norm, result.intrinsic_grad_norm})
            if (norm.defined()) norms.push_back(norm);
        const auto all = torch::stack(norms);
        if (!torch::isfinite(all).all().item<bool>())
            ANET_SYSTEM_ERROR("Nonfinite gradient norms before optimizer step (Q, state value, auxiliary): "
                << all << "; expected all finite.");
#endif
        if (config_.use_grad_clip) anet::ForeachClipGradNorm_(grads, result.state_value_grad_norm, config_.grad_clip_tau);
    };

    ANET_PROFILE_SCOPE(zero_grad);
    optimizer_->zero_grad();

    if (config_.intrinsic.decomposed) {
        ANET_PROFILE_SCOPE_NEXT(decomposed_prepare);
        const bool scaled = config_.use_amp && !config_.use_amp_bf16;
        const auto backward = [&](const torch::Tensor& loss, bool retain) {
            (scaled ? grad_scaler_.Scale(loss) : loss).backward({}, retain);
            if (scaled) grad_scaler_.Unscale_(*optimizer_);
        };
        const auto head_norm = [&](size_t index) {
            const auto grads = anet::CollectDefinedGrads(value_head_parameters_[index]);
            return grads.empty() ? torch::zeros({}, primary_loss.options().dtype(torch::kFloat32)) : anet::ForeachGradNorm(grads);
        };
        // 同じforwardから外的側の勾配を取り、split時だけ参照を保存する。
        ANET_PROFILE_SCOPE_NEXT(primary_backward);
        backward(primary_loss, intrinsic_optimizer_ != nullptr);
        ANET_PROFILE_SCOPE_NEXT(primary_grad_norm);
        const auto external_grads = anet::CollectDefinedGrads(parameters);
        result.grad_norm_tensor = anet::ForeachGradNorm(external_grads);
        result.extrinsic_head_grad_norm = head_norm(0);
        std::vector<torch::Tensor> external_gradients;
        if (intrinsic_optimizer_) {
            for (const auto& parameter : parameters) external_gradients.push_back(parameter.grad());
            ANET_PROFILE_SCOPE_NEXT(intrinsic_zero_grad);
            optimizer_->zero_grad(true);
            ANET_PROFILE_SCOPE_NEXT(intrinsic_backward);
            backward(config_.intrinsic.loss_weight * intrinsic_loss, false);
            ANET_PROFILE_SCOPE_NEXT(intrinsic_grad_norm);
            result.intrinsic_grad_norm = anet::ForeachGradNorm(anet::CollectDefinedGrads(parameters));
        }
        result.intrinsic_head_grad_norm = head_norm(1);
        const auto internal_grads = intrinsic_optimizer_ ? anet::CollectDefinedGrads(parameters) : std::vector<torch::Tensor>{};
        std::vector<torch::Tensor> internal_gradients;
        if (intrinsic_optimizer_) for (const auto& parameter : parameters) internal_gradients.push_back(parameter.grad());
        ANET_PROFILE_SCOPE_NEXT(grad_check);
        prepare_value_gradients();
#if ANET_ENABLE_TENSOR_NAN_CHECK
        // 両方の勾配を一度に検査し、片方のoptimizerさえ適用する前に止める。
        // FP16のoverflowは従来どおりGradScalerによる両更新のskipで扱う。
        if (!scaled && !state_value_optimizer_) {
            const auto norms = intrinsic_optimizer_ ? torch::stack({result.grad_norm_tensor, result.intrinsic_grad_norm})
                : result.grad_norm_tensor;
            if (!torch::isfinite(norms).all().item<bool>())
                ANET_SYSTEM_ERROR("Nonfinite gradient norms before decomposed optimizer step: " << config_.full_keys.GetFullKey("intrinsic.feature_gradient") << "="
                    << config_.intrinsic.feature_gradient << " norms=" << norms << "; expected all finite.");
        }
#endif
        bool found_inf = false;
        if (scaled) {
            const auto norm = intrinsic_optimizer_ ? result.grad_norm_tensor + result.intrinsic_grad_norm : result.grad_norm_tensor;
            found_inf = !torch::isfinite(norm).item<bool>();
        }
        ANET_PROFILE_SCOPE_NEXT(grad_clip);
        if (config_.use_grad_clip) {
            anet::ForeachClipGradNorm_(external_grads, result.grad_norm_tensor, config_.grad_clip_tau);
            if (intrinsic_optimizer_) anet::ForeachClipGradNorm_(internal_grads, result.intrinsic_grad_norm, config_.grad_clip_tau);
        }
        ANET_PROFILE_SCOPE_NEXT(optimizer_step);
        CapturePolicyChurnOnlineBefore();
        if (intrinsic_optimizer_) for (size_t i = 0; i < parameters.size(); ++i) parameters[i].mutable_grad() = external_gradients[i];
        if (scaled) grad_scaler_.Step(*optimizer_, found_inf);
        else optimizer_->step();
        if (intrinsic_optimizer_) {
            for (size_t i = 0; i < parameters.size(); ++i) parameters[i].mutable_grad() = internal_gradients[i];
            if (scaled) grad_scaler_.Step(*intrinsic_optimizer_, found_inf);
            else intrinsic_optimizer_->step();
        }
        if (scaled) grad_scaler_.Update(found_inf);
        CapturePolicyChurnOnlineAfter();
        return result;
    }

    if (skip_primary_optimizer_) {
        // 同じforwardのgraphでQの勾配を先に取り、参照を保ったまま.gradだけを外す。
        ANET_PROFILE_SCOPE_NEXT(primary_backward);
        primary_loss.backward({}, true);
        std::vector<torch::Tensor> primary_gradients;
        for (const auto& parameter : parameters) primary_gradients.push_back(parameter.grad());
        const auto primary_grads = anet::CollectDefinedGrads(parameters);
        optimizer_->zero_grad(true);

        // パラメータを動かす前にskipの勾配も取り、Network別の3集合を確定する。
        ANET_PROFILE_SCOPE_NEXT(skip_backward);
        (config_.skip.loss_weight * skip_loss).backward();
        std::vector<torch::Tensor> skip_primary_gradients;
        for (const auto& parameter : parameters) skip_primary_gradients.push_back(parameter.grad());
        const auto skip_primary_grads = anet::CollectDefinedGrads(parameters);
        const auto skip_grads = anet::CollectDefinedGrads(model_.GetSkipOnlineNetwork()->parameters());
        ANET_PROFILE_SCOPE_NEXT(grad_norm);
        result.grad_norm_tensor = anet::ForeachGradNorm(primary_grads);
        result.skip_grad_norm = anet::ForeachGradNorm(skip_grads);
        result.skip_primary_grad_norm = skip_primary_grads.empty()
            ? torch::zeros_like(result.grad_norm_tensor) : anet::ForeachGradNorm(skip_primary_grads);
        prepare_value_gradients();
#if ANET_ENABLE_TENSOR_NAN_CHECK
        // 診断用の同期を既存経路と同じ一回にまとめ、どちらの更新よりも前に失敗させる。
        const auto norms = torch::stack({result.grad_norm_tensor, result.skip_primary_grad_norm, result.skip_grad_norm});
        if (!state_value_optimizer_ && !torch::isfinite(norms).all().item<bool>()) {
            ANET_SYSTEM_ERROR("Nonfinite gradient norms before optimizer step: [primary, skip_primary, skip]=" << norms);
        }
#endif
        ANET_PROFILE_SCOPE_NEXT(grad_clip);
        if (config_.use_grad_clip) {
            anet::ForeachClipGradNorm_(primary_grads, result.grad_norm_tensor, config_.grad_clip_tau);
            anet::ForeachClipGradNorm_(skip_primary_grads, result.skip_primary_grad_norm, config_.grad_clip_tau);
            anet::ForeachClipGradNorm_(skip_grads, result.skip_grad_norm, config_.grad_clip_tau);
        }

        // Q側とskip Networkを更新し、primaryへskip由来の更新を足す。churnは和の前後で測る。
        ANET_PROFILE_SCOPE_NEXT(optimizer_step);
        for (size_t i = 0; i < parameters.size(); ++i) parameters[i].mutable_grad() = primary_gradients[i];
        CapturePolicyChurnOnlineBefore();
        optimizer_->step();
        for (size_t i = 0; i < parameters.size(); ++i) parameters[i].mutable_grad() = skip_primary_gradients[i];
        skip_primary_optimizer_->step();
        CapturePolicyChurnOnlineAfter();
        return result;
    }

    // 既定のstop/mergeは従来の合算式と一回のbackwardを保つ。
    const auto loss = skip_loss.defined() ? primary_loss + config_.skip.loss_weight * skip_loss : primary_loss;
    if (model_.GetSkipOnlineNetwork()) {
        ANET_PROFILE_SCOPE_NEXT(backward);
        loss.backward();
        ANET_PROFILE_SCOPE_NEXT(grad_norm);
        const auto primary_grads = anet::CollectDefinedGrads(parameters);
        const auto skip_grads = anet::CollectDefinedGrads(model_.GetSkipOnlineNetwork()->parameters());
        result.grad_norm_tensor = anet::ForeachGradNorm(primary_grads);
        result.skip_grad_norm = anet::ForeachGradNorm(skip_grads);
        prepare_value_gradients();
#if ANET_ENABLE_TENSOR_NAN_CHECK
        // 両Networkの勾配の非有限値はnormへ伝播する。まとめて1回だけ同期し、適用前に止める。
        ANET_PROFILE_SCOPE_NEXT(nan_check);
        const auto gradient_norms = torch::stack({result.grad_norm_tensor, result.skip_grad_norm});
        if (!state_value_optimizer_ && !torch::isfinite(gradient_norms).all().item<bool>()) {
            ANET_SYSTEM_ERROR("Nonfinite gradient norms before optimizer step: [primary, skip]=" << gradient_norms);
        }
        ANET_PROFILE_SCOPE_NEXT(grad_clip);
#endif
        if (config_.use_grad_clip) {
            anet::ForeachClipGradNorm_(primary_grads, result.grad_norm_tensor, config_.grad_clip_tau);
            anet::ForeachClipGradNorm_(skip_grads, result.skip_grad_norm, config_.grad_clip_tau);
        }
        ANET_PROFILE_SCOPE_NEXT(optimizer_step);
        CapturePolicyChurnOnlineBefore();
        optimizer_->step();
        CapturePolicyChurnOnlineAfter();
        return result;
    }

    // ------------------------------------------------------------
    // AMP + BF16: scalerを使わず、旧QRLearnerと同じ順序で更新する
    // ------------------------------------------------------------
    if (config_.use_amp && config_.use_amp_bf16) {
        ANET_PROFILE_SCOPE_NEXT(backward);
        loss.backward();

        // V があるときは更新前の検査を Q とまとめる。無効なら同期は従来どおり更新後。
        ANET_PROFILE_SCOPE_NEXT(grad_norm);
        auto grads = anet::CollectDefinedGrads(parameters);
        result.grad_norm = std::nullopt;
        result.grad_norm_tensor = anet::ForeachGradNorm(grads);
        prepare_value_gradients();

        if (config_.use_grad_clip) {
            ANET_PROFILE_SCOPE_NEXT(grad_clip);
            anet::ForeachClipGradNorm_(grads, result.grad_norm_tensor, config_.grad_clip_tau);

            ANET_PROFILE_SCOPE_NEXT(optimizer_step);
            CapturePolicyChurnOnlineBefore();
            optimizer_->step();
            CapturePolicyChurnOnlineAfter();
            return result;
        } else {
            ANET_PROFILE_SCOPE_NEXT(optimizer_step);
            CapturePolicyChurnOnlineBefore();
            optimizer_->step();
            CapturePolicyChurnOnlineAfter();
            return result;
        }
    }

    // ------------------------------------------------------------
    // AMP + FP16: scale -> backward -> unscale -> clip/norm -> step/update
    // ------------------------------------------------------------
    if (config_.use_amp) {
        ANET_PROFILE_SCOPE_NEXT(backward);
        grad_scaler_.Scale(loss).backward();

        ANET_PROFILE_SCOPE_NEXT(unscale);
        grad_scaler_.Unscale_(*optimizer_);

        // Unscale後の勾配に対してノルム計算とclipを行う
        auto grads = anet::CollectDefinedGrads(parameters);
        ANET_PROFILE_SCOPE_NEXT(grad_norm);
        result.grad_norm = std::nullopt;
        result.grad_norm_tensor = anet::ForeachGradNorm(grads);

        if (config_.use_grad_clip) {
            ANET_PROFILE_SCOPE_NEXT(grad_clip);
            anet::ForeachClipGradNorm_(grads, result.grad_norm_tensor, config_.grad_clip_tau);

            ANET_PROFILE_SCOPE_NEXT(scaler_step);
            CapturePolicyChurnOnlineBefore();
            grad_scaler_.Step(*optimizer_);
            CapturePolicyChurnOnlineAfter();

            ANET_PROFILE_SCOPE_NEXT(scaler_update);
            grad_scaler_.Update();
            return result;
        } else {
            ANET_PROFILE_SCOPE_NEXT(scaler_step);
            CapturePolicyChurnOnlineBefore();
            grad_scaler_.Step(*optimizer_);
            CapturePolicyChurnOnlineAfter();

            ANET_PROFILE_SCOPE_NEXT(scaler_update);
            grad_scaler_.Update();
            return result;
        }
    }

    // ------------------------------------------------------------
    // FP32: grad_norm_tensorをTensorのまま保持し、CPU同期を避けて手動clipする
    // ------------------------------------------------------------
    ANET_PROFILE_SCOPE_NEXT(backward);
    loss.backward();

#if ANET_ENABLE_TENSOR_NAN_CHECK
    ANET_PROFILE_SCOPE_NEXT(nan_check);
    if (!state_value_optimizer_) for (auto& param : parameters) {
        if (param.grad().defined()) {
            ANET_ASSERT_NAN(param.grad());
        }
    }
    ANET_PROFILE_SCOPE_NEXT(grad_norm);
#else
    ANET_PROFILE_SCOPE_NEXT(grad_norm);
#endif

    auto grads = anet::CollectDefinedGrads(parameters);

    // BatchUpdateResult側でgrad_norm_tensorへフォールバックさせるため、FP32ではgrad_normを値化しない
    result.grad_norm = std::nullopt;
    result.grad_norm_tensor = anet::ForeachGradNorm(grads);
    prepare_value_gradients();

    if (config_.use_grad_clip) {
        ANET_PROFILE_SCOPE_NEXT(grad_clip);

        // clip_grad_norm_のCPU同期を避けるため、foreach演算のままスケールを適用する
        anet::ForeachClipGradNorm_(grads, result.grad_norm_tensor, config_.grad_clip_tau);

        ANET_PROFILE_SCOPE_NEXT(optimizer_step);
        CapturePolicyChurnOnlineBefore();
        optimizer_->step();
        CapturePolicyChurnOnlineAfter();
        return result;
    }

    ANET_PROFILE_SCOPE_NEXT(optimizer_step);
    CapturePolicyChurnOnlineBefore();
    optimizer_->step();
    CapturePolicyChurnOnlineAfter();
    return result;
}


// ======================================================
// PER 優先度の更新
// ======================================================

// 初回 priority（固定・最大・Actor 近似）由来の行をbool [B] のフラグに。
// source は ReplayBuffer の CPU metadata なので、device へ送らずに CPU で判定する。
static torch::Tensor MakeInitialPrioritySourceFlags(const torch::Tensor& per_priority_sources)
{
    using anet::rl::ReplayPrioritySource;
    const auto sources = per_priority_sources.to(torch::kInt8).to(torch::kCPU).contiguous();
    return sources.eq(static_cast<int8_t>(ReplayPrioritySource::FIXED_INITIAL))
        | sources.eq(static_cast<int8_t>(ReplayPrioritySource::MAX_INITIAL))
        | sources.eq(static_cast<int8_t>(ReplayPrioritySource::ACTOR_INITIAL));
}

PerPriorityUpdatePending Learner::PreparePerPriorityUpdate(
    const anet::rl::ExperienceSamples& samples,
    const torch::Tensor& td_error,
    const torch::Tensor& iqn_diagnostics,
    const torch::Tensor& upper_tail_std,
    const torch::Tensor& munchausen_diagnostics)
{
    PerPriorityUpdatePending pending;

    if (!config_.per.enabled && !iqn_diagnostics.defined() && !munchausen_diagnostics.defined()) {
        return pending;
    }

    torch::NoGradGuard grad_guard;
    const int64_t batch_size = samples.replay_index.defined() ? GetPrimaryRowCount(samples) : td_error.size(0);
    if (batch_size == 0) return pending;
    pending.enabled = true;
    pending.per_enabled = config_.per.enabled;
    pending.per_minibatch_size = batch_size;
    pending.iqn_diagnostics_count = iqn_diagnostics.defined() ? iqn_diagnostics.numel() : 0;
    pending.munchausen_diagnostics_count = munchausen_diagnostics.defined() ? munchausen_diagnostics.numel() : 0;
    pending.upper_tail_std_count = config_.per.enabled && upper_tail_std.defined() ? upper_tail_std.numel() : 0;
    if (samples.is_weights.defined()) {
        pending.per_is_weights = SelectPrimaryRows(samples.is_weights, batch_size);
    }

    // source未指定またはPER無効時も、初回行数は明示的な0として公開する。
    const auto count_options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    pending.per_sample_initial_count = torch::zeros({}, count_options);
    pending.per_sample_fixed_initial_count = torch::zeros({}, count_options);
    pending.per_sample_max_initial_count = torch::zeros({}, count_options);
    pending.per_sample_actor_initial_count = torch::zeros({}, count_options);
    if (config_.per.enabled && samples.per_priority_sources.defined()) {
        auto sources = SelectPrimaryRows(samples.per_priority_sources, batch_size).to(torch::kInt8).to(torch::kCPU).contiguous();
        auto initial_flags = MakeInitialPrioritySourceFlags(sources);
        ANET_ASSERT_SHAPE(initial_flags, { batch_size });
        pending.per_sample_initial_count = initial_flags.to(torch::kFloat32).sum();
        pending.per_sample_fixed_initial_count = sources.eq(
            static_cast<int8_t>(ReplayPrioritySource::FIXED_INITIAL)).to(torch::kFloat32).sum();
        pending.per_sample_max_initial_count = sources.eq(
            static_cast<int8_t>(ReplayPrioritySource::MAX_INITIAL)).to(torch::kFloat32).sum();
        pending.per_sample_actor_initial_count = sources.eq(
            static_cast<int8_t>(ReplayPrioritySource::ACTOR_INITIAL)).to(torch::kFloat32).sum();
    }

    std::vector<torch::Tensor> readback_parts;
    if (config_.per.enabled) {
        ANET_PROFILE_SCOPE_FULL(indices_cpu, "Learner::UpdatePerPriorities.indices_cpu");

        if (!samples.replay_item_keys.device().is_cpu()) {
            ANET_SYSTEM_ERROR("Learner::PreparePerPriorityUpdate expected samples.replay_item_keys on CPU, actual="
                << samples.replay_item_keys.device());
        }
        ANET_ASSERT_DEVICE_CPU(samples.replay_item_keys);
        ANET_ASSERT_SHAPE(samples.replay_item_keys, { td_error.size(0) });
        ANET_ASSERT_DTYPE(samples.replay_item_keys, torch::kInt64);
        auto indices_tensor_cpu = samples.replay_item_keys.contiguous();
        auto indices_ptr = indices_tensor_cpu.data_ptr<int64_t>();
        pending.indices.assign(indices_ptr, indices_ptr + batch_size);

        // TD error由来のpriorityとclip件数を先頭へ置き、ReplayBuffer更新契約を維持する。
        auto priority_result = MakePerRawPriorityBatch(
            SelectPrimaryRows(td_error.detach(), batch_size), config_.per.eps, config_.per.priority_clip.enabled, config_.per.priority_clip.value);
        auto raw_priorities = priority_result.priorities.to(torch::kFloat32).contiguous();
        ANET_ASSERT_SHAPE(raw_priorities, { batch_size });
        ANET_ASSERT_NAN(raw_priorities);
        readback_parts.push_back(raw_priorities);
        readback_parts.push_back(priority_result.clipped_count.to(raw_priorities.options()).reshape({ 1 }));
    }
    if (iqn_diagnostics.defined()) {
        if (iqn_diagnostics.dim() != 1) {
            ANET_SYSTEM_ERROR("Learner::PreparePerPriorityUpdate expected rank-1 IQN diagnostics. actual="
                << iqn_diagnostics.sizes());
        }
        readback_parts.push_back(iqn_diagnostics.detach().to(
            torch::TensorOptions().dtype(torch::kFloat32).device(td_error.device())).contiguous());
    }
    if (munchausen_diagnostics.defined()) {
        // PERなしでも診断だけを既存の単一readbackへ載せる。
        if (munchausen_diagnostics.dim() != 1 || munchausen_diagnostics.numel() != MunchausenMetric::Count) {
            ANET_SYSTEM_ERROR("Invalid Munchausen diagnostics shape=" << munchausen_diagnostics.sizes()
                << "; expected [" << MunchausenMetric::Count << "].");
        }
        readback_parts.push_back(munchausen_diagnostics.detach().to(
            torch::TensorOptions().dtype(torch::kFloat32).device(td_error.device())).contiguous());
    }
    if (pending.upper_tail_std_count > 0) {
        if (upper_tail_std.dim() != 1 || upper_tail_std.size(0) != batch_size) {
            ANET_SYSTEM_ERROR("Learner::PreparePerPriorityUpdate expected upper_tail_std shape ["
                << batch_size << "], actual=" << upper_tail_std.sizes());
        }
        readback_parts.push_back(upper_tail_std.detach().to(
            torch::TensorOptions().dtype(torch::kFloat32).device(td_error.device())).contiguous());
    }
    auto packed_readback = torch::cat(readback_parts).contiguous();
    const int64_t priority_value_count = config_.per.enabled ? batch_size + 1 : 0;
    ANET_ASSERT_SHAPE(packed_readback, {
        priority_value_count + pending.iqn_diagnostics_count + pending.munchausen_diagnostics_count + pending.upper_tail_std_count });

    if (packed_readback.is_cuda() && per_priority_copy_stream_.has_value()) {
        ANET_PROFILE_SCOPE_FULL(launch, "Learner::PerPriorityD2H.launch");
        const auto producer_stream = at::cuda::getCurrentCUDAStream();
        pending.priority_readback = anet::transfer::HostReadback(
            std::move(packed_readback),
            per_priority_copy_stream_.value(),
            producer_stream,
            per_priority_event_recycler_);
    } else {
        pending.priority_readback = anet::transfer::HostReadback(
            packed_readback.device().is_cpu() ? std::move(packed_readback) : packed_readback.cpu());
    }

    return pending;
}

PerPriorityUpdateInfo Learner::ApplyPerPriorityUpdate(PerPriorityUpdatePending pending)
{
    PerPriorityUpdateInfo info;
    if (!pending.enabled) {
        return info;
    }

    const int64_t batch_size = pending.per_minibatch_size;
    info.per_minibatch_size = batch_size;
    info.per_is_weights = pending.per_is_weights;
    info.per_sample_initial_count = pending.per_sample_initial_count;
    info.per_sample_fixed_initial_count = pending.per_sample_fixed_initial_count;
    info.per_sample_max_initial_count = pending.per_sample_max_initial_count;
    info.per_sample_actor_initial_count = pending.per_sample_actor_initial_count;

    {
        ANET_PROFILE_SCOPE_FULL(wait, "Learner::PerPriorityD2H.wait");
        pending.priority_readback.Wait();
    }

    std::vector<float> priorities_vec;
    {
        ANET_PROFILE_SCOPE_FULL(vector_copy, "Learner::PerPriorityD2H.vector_copy");

        auto packed_cpu = pending.priority_readback.pinned_result.to(torch::kFloat32).contiguous();
        ANET_ASSERT_DEVICE_CPU(packed_cpu);
        const int64_t priority_value_count = pending.per_enabled ? batch_size + 1 : 0;
        ANET_ASSERT_SHAPE(packed_cpu, {
            priority_value_count + pending.iqn_diagnostics_count + pending.munchausen_diagnostics_count + pending.upper_tail_std_count });

        torch::Tensor priorities_cpu;
        if (pending.per_enabled) {
            // pack先頭のpriorityとclip件数だけをReplayBuffer更新へ渡す。
            const int64_t clipped_count = static_cast<int64_t>(packed_cpu[batch_size].item<float>());
            info.per_clipped_count = torch::tensor(
                clipped_count, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
            priorities_cpu = packed_cpu.narrow(0, 0, batch_size).contiguous();
            info.per_priorities = priorities_cpu;
            auto priorities_ptr = priorities_cpu.data_ptr<float>();
            priorities_vec.assign(priorities_ptr, priorities_ptr + batch_size);
        }
        if (pending.iqn_diagnostics_count > 0) {
            info.iqn_diagnostics = packed_cpu.narrow(
                0, priority_value_count, pending.iqn_diagnostics_count).contiguous();
        }
        if (pending.munchausen_diagnostics_count > 0) {
            info.munchausen_diagnostics = packed_cpu.narrow(
                0, priority_value_count + pending.iqn_diagnostics_count, pending.munchausen_diagnostics_count).contiguous();
        }
        if (pending.upper_tail_std_count > 0) {
            const auto upper_tail_std_cpu = packed_cpu.narrow(
                0,
                priority_value_count + pending.iqn_diagnostics_count + pending.munchausen_diagnostics_count,
                pending.upper_tail_std_count).contiguous();
            info.upper_tail_priority_spearman = CalculateSpearmanCorrelation(
                upper_tail_std_cpu, priorities_cpu);
        }
    }

    pending.priority_readback.RetireEvents(per_priority_event_recycler_);

    if (pending.per_enabled) {
        ANET_PROFILE_SCOPE_FULL(update_tree, "Learner::UpdatePerPriorities.update_tree");
        info.per_update_result = replay_buffer_->UpdatePriorities(pending.indices, priorities_vec);
    }

    return info;
}

PerPriorityUpdateInfo Learner::UpdatePerPriorities(const anet::rl::ExperienceSamples& samples, const torch::Tensor& td_error)
{
    auto pending = PreparePerPriorityUpdate(samples, td_error);
    return ApplyPerPriorityUpdate(std::move(pending));
}

torch::Tensor Learner::TransformH(const torch::Tensor& x) const
{
    // h 空間へ圧縮し、大きなBellmanターゲットの影響を抑える。
    return dqn::TransformH(x, config_.tbo_epsilon);
}

torch::Tensor Learner::TransformHInv(const torch::Tensor& x) const
{
    // h 空間の値を、報酬と足し合わせる前に実空間へ戻す。
    return config_.intrinsic.decomposed ? InverseDecomposedValue(x, config_.tbo_epsilon) : dqn::TransformHInv(x, config_.tbo_epsilon);
}

std::shared_ptr<anet::rl::dqn::BatchUpdateResult> Learner::MakeBatchUpdateResult(
    const torch::Tensor& loss,
    const torch::Tensor& td_error,
    const OptimizerStepResult& opt_result,
    const torch::Tensor& max_q,
    const torch::Tensor& q_sa,
    const PerPriorityUpdateInfo& per_info,
    const torch::Tensor& q_std,
    const torch::Tensor& q_gap,
    const torch::Tensor& q_gap_rel, const SkipLearningResult& skip) const
{
    auto result = std::make_shared<BatchUpdateResult>();
    if (skip.loss.defined()) {
        const auto skip_primary_norm = opt_result.skip_primary_grad_norm.defined()
            ? opt_result.skip_primary_grad_norm
            : torch::full({}, std::numeric_limits<float>::quiet_NaN(), skip.loss.options());
        const auto skip_primary_clip = opt_result.skip_primary_grad_norm.defined()
            ? skip_primary_norm.gt(opt_result.grad_clip_tau).to(torch::kFloat32) : skip_primary_norm;
        result->skip_metrics = StackDiagnosticValues<SkipUpdateMetric::Count,
        SkipUpdateMetric::Loss, SkipUpdateMetric::TdAbsMean, SkipUpdateMetric::SampleKMean,
        SkipUpdateMetric::KmaxMean, SkipUpdateMetric::GradNorm, SkipUpdateMetric::PrimaryGradNorm,
        SkipUpdateMetric::PrimaryClipRatio>(skip.loss.detach(), skip.td.detach().abs().mean(),
            skip.k_mean, skip.kmax_mean, opt_result.skip_grad_norm, skip_primary_norm, skip_primary_clip).detach();
    }
    result->grad_noise = opt_result.grad_noise;
    result->loss = loss.detach();
    result->td_error = td_error.detach();
    result->grad_norm = opt_result.grad_norm;
    result->grad_norm_tensor = opt_result.grad_norm_tensor;
    result->grad_clip_ratio = opt_result.grad_clip_ratio;
    result->grad_clip_tau = opt_result.grad_clip_tau;
    result->max_q = max_q;
    result->q_sa = q_sa;
    if (config_.use_tbo) {
        result->max_q_real = TransformHInv(max_q);
        result->q_sa_real = TransformHInv(q_sa);
    }
    result->q_std = q_std;
    result->q_gap = q_gap;
    result->q_gap_rel = q_gap_rel;
    result->iqn_diagnostics = per_info.iqn_diagnostics;
    result->munchausen_diagnostics = per_info.munchausen_diagnostics;
    result->upper_tail_priority_spearman = per_info.upper_tail_priority_spearman;
    if (const auto features = plasticity_.online_capture.Get(config_.final_feature_branch_key); features.defined()) {
        if (features.dim() != 2) {
            ANET_SYSTEM_ERROR("Plasticity feature must be rank-2 (N, D). " << config_.full_keys.GetFullKey("final_feature_branch_key") << "='"
                << config_.final_feature_branch_key << "' shape=" << features.sizes());
        }
        result->plasticity_features = SelectPrimaryRows(features, td_error.size(0));
    }
    result->plasticity_request = plasticity_.online_request;
    if (const auto features = plasticity_.target_capture.Get(config_.final_feature_branch_key); features.defined()) {
        if (features.dim() != 2) {
            ANET_SYSTEM_ERROR("Target plasticity feature must be rank-2 (N, D). " << config_.full_keys.GetFullKey("final_feature_branch_key") << "='"
                << config_.final_feature_branch_key << "' shape=" << features.sizes());
        }
        // captureの鍵は一度だけ書き、joint targetの切出しは利用側の結果で行う。
        result->plasticity_target_features = plasticity_.target_capture_batch_size
            ? features.narrow(0, plasticity_.target_capture_offset, *plasticity_.target_capture_batch_size)
            : features;
    }
    result->plasticity_target_features = SelectPrimaryRows(result->plasticity_target_features, td_error.size(0));
    result->plasticity_target_request = plasticity_.target_request;
    if (plasticity_.weight_norms.defined()) {
        result->plasticity_weight_norms = plasticity_.weight_norms;
        result->plasticity_online_network = model_.GetOnlineNetwork();
        result->plasticity_target_network = model_.GetTargetNetwork();
    }
    if (per_info.per_minibatch_size > 0) {
        result->per_minibatch_size = per_info.per_minibatch_size;
        result->per_clipped_count = per_info.per_clipped_count;
        result->per_priorities = per_info.per_priorities;
        result->per_is_weights = per_info.per_is_weights;
        result->per_sample_initial_count = per_info.per_sample_initial_count;
        result->per_sample_fixed_initial_count = per_info.per_sample_fixed_initial_count;
        result->per_sample_max_initial_count = per_info.per_sample_max_initial_count;
        result->per_sample_actor_initial_count = per_info.per_sample_actor_initial_count;
        result->per_update_result = per_info.per_update_result;
    }
    return result;
}


// ======================================================
// 学習ステップ
// ======================================================

void Learner::UpdateTargetNetwork(step_t step)
{
    ANET_PROFILE_FUNC();
    model_.UpdateTarget(step, soft_update_tau_.Value());
}

void Learner::UpdatePerBeta(step_t step)
{
    ANET_PROFILE_FUNC();

    if (config_.per.enabled) current_per_beta_ = per_beta_.Evaluate(step);
}

bool Learner::CanUpdate(step_t exp_step)
{
    // warmupの境界だけを通知し、Replay件数の成立や最初の学習更新とは区別する。
    if (config_.update_warmup_steps > 0 && exp_step < config_.update_warmup_steps) {
        if (!warmup_active_) {
            LOG::info_once() << "Learner warmup started: " << config_.full_keys.GetFullKey("update_warmup_steps") << "=" << config_.update_warmup_steps;
            warmup_active_ = true;
        }
        return false;
    }
    if (warmup_active_) {
        LOG::info_once() << "Learner warmup finished: " << config_.full_keys.GetFullKey("update_warmup_steps") << "=" << config_.update_warmup_steps;
        warmup_active_ = false;
    }

    // ReplayBufferのサイズがminibatchサイズに満たない場合はスキップ（N-STEPであり得る）
    // 一度 minibatch サイズに到達した後は sampleable count が閾値未満へ戻らない前提で、
    // 高コストな Size() 再走査を避ける。
    if (!has_enough_replay_samples_) {
        if (replay_buffer_->Size() < config_.replay_batch_size)
            return false;
        has_enough_replay_samples_ = true;
    }

    return true;
}

void Learner::ValidateDeviceSamples(const anet::rl::ExperienceSamples& samples, int64_t batch_size) const
{
    ANET_ASSERT_DEVICE(samples.obs, device_);
    ANET_ASSERT_DEVICE(samples.actions, device_);
    ANET_ASSERT_DEVICE(samples.target_returns, device_);
    ANET_ASSERT_DEVICE(samples.next_state.next_obs, device_);
    ANET_ASSERT_DEVICE(samples.next_state.terminals, device_);
    ANET_ASSERT_DEVICE(samples.n_steps, device_);
    ANET_ASSERT_DEVICE_CPU(samples.replay_item_keys);
    ANET_ASSERT_SHAPE(samples.actions, { batch_size });    // 離散アクション
    if (config_.intrinsic.decomposed) ANET_ASSERT_SHAPE(samples.target_returns, {batch_size, 2});
    else ANET_ASSERT_SHAPE(samples.target_returns, { batch_size });
    ANET_ASSERT_SHAPE(samples.next_state.terminals, { batch_size });
    ANET_ASSERT_SHAPE(samples.n_steps, { batch_size });
    ANET_ASSERT_SHAPE(samples.replay_item_keys, { batch_size });
    ANET_ASSERT_DTYPE(samples.actions, torch::kInt64);    // 離散アクション
    ANET_ASSERT_DTYPE(samples.target_returns, torch::kFloat32);
    ANET_ASSERT_DTYPE(samples.next_state.terminals, torch::kBool);
    ANET_ASSERT_DTYPE(samples.n_steps, torch::kInt64);
    ANET_ASSERT_DTYPE(samples.replay_item_keys, torch::kInt64);
}

anet::rl::BatchUpdateResultList
Learner::UpdateFromBatch(const anet::rl::StepCounts& counts, const anet::rl::BatchExperience& experiences)
{
    ANET_PROFILE_FUNC();

    if (mixed_replay_) {
        const auto previous = top_episode_count_->Value();
        top_episode_count_->Update(counts.exp_step);
        const auto count = top_episode_count_->Value();
        if (count != previous) mixed_replay_->SetSampleCounts(std::array<int64_t, 2>{config_.replay_batch_size - count, count});
        if (top_episode_weight_) top_episode_weight_->Update(counts.exp_step);
        if (margin_weight_) margin_weight_->Update(counts.exp_step);
    }
    if (sail_alpha_) sail_alpha_->Update(counts.exp_step);
    learning_rate_.Update(counts.exp_step);
    weight_decay_.Update(counts.exp_step);
    if (state_value_optimizer_) {
        state_value_learning_rate_->Update(counts.exp_step);
        auto& options = static_cast<torch::optim::AdamWOptions&>(state_value_optimizer_->param_groups().front().options());
        options.lr(state_value_learning_rate_->Value()).weight_decay(weight_decay_.Value());
    }
    soft_update_tau_.Update(counts.exp_step);
    gamma_.Update(counts.exp_step);
    intrinsic_gamma_.Update(counts.exp_step);
    munchausen_alpha_.Update(counts.exp_step);
    munchausen_entropy_tau_.Update(counts.exp_step);
    munchausen_values_ = config_.munchausen.Resolve(munchausen_alpha_.Value(), munchausen_entropy_tau_.Value());
    // 定数optionsは構築・読込時に反映済み。時間変化する構成だけを書き戻す。
    if (optimizer_ && has_optimizer_schedule_) {
        auto& groups = optimizer_->param_groups();
        ANET_ASSERT(groups.size() == optimizer_sigma_groups_.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            auto& options = static_cast<torch::optim::AdamWOptions&>(groups[i].options());
            options.lr(learning_rate_.Value());
            if (!optimizer_sigma_groups_[i]) options.weight_decay(weight_decay_.Value());
        }
        if (skip_primary_optimizer_) {
            static_cast<torch::optim::AdamWOptions&>(skip_primary_optimizer_->param_groups().front().options()).lr(learning_rate_.Value());
        }
        if (intrinsic_optimizer_) {
            for (size_t i = 0; i < intrinsic_optimizer_->param_groups().size(); ++i) {
                auto& options = static_cast<torch::optim::AdamWOptions&>(intrinsic_optimizer_->param_groups()[i].options());
                options.lr(learning_rate_.Value());
                if (i == 2) options.weight_decay(weight_decay_.Value());
            }
        }
    }

    // 学習停止時。空listを返すとLearnEventが発火せず(trainer側の発火条件が非空)、
    // evalの唯一の駆動源であるEpisodeEvalObserver::OnLearnが呼ばれない。
    // 全診断値が未成立(=NaN)の結果を1件だけ返し、trainer側にlearn_stepを1進めさせる。
    if (!config_.enabled) {
        return { std::make_shared<BatchUpdateResult>() };
    }

    // ReplayBuffer へ push
    replay_buffer_->Push(experiences, ComponentGammas());

    // 戻り値のUpdateResultを準備
    BatchUpdateResultList result_list;

    // Agent source の probe 値は、この LearnEvent に対応する update 群だけで共有する。
    // 群の途中で cadence が発火した値は後続 update で消さず、次の event 開始時に失効させる。
    plasticity_.probe_request = {};
    plasticity_.probe_features = torch::Tensor();
    plasticity_.probe_metrics_cache.reset();

    // Update不可なら空の結果を返す
    if (!CanUpdate(counts.exp_step)) {
        return result_list;  // 空配列
    }

    // 全行有効なら丸め方を変えず、部分的な経験では積んだ行の比率だけ加算する。
    const auto rows = experiences.state.ReadActiveRows();
    const auto active_count = rows ? rows->sum().item<int64_t>() : num_envs_;
    update_credit_ += active_count == num_envs_ ? earned_credit_
        : earned_credit_ * (static_cast<float>(active_count) / num_envs_);

    // update_credit が十分な間、学習ループを回す
    while (update_credit_ >= 1.0f) {
        const int64_t B = config_.replay_batch_size;
        //const int S = state_dim_;

        // Sample
        float current_beta = config_.per.enabled ? current_per_beta_ : 0.0f;
        ExperienceSamples samples;
        replay_buffer_->Sample(samples, B, current_beta, ComponentGammas());
        ExperienceSamples dev_samples = samples.To(device_);
//LOG::info() << "\n========\nUpdateFromBatch() exp_step=" << counts.exp_step << "\n========";
//LOG::verbose() << "indexes=" << anet::ToString(samples.indices);
//LOG::verbose() << "samples=" << samples.ToString();

        //ANET_LOG_DEBUG("raw_samples.obs=" << anet::ToDefString(raw_samples.obs));
        //ANET_LOG_DEBUG("raw_samples.next_states.obs=" << anet::ToDefString(raw_samples.next_states.obs));
//LOG::info() << "[ " << counts.exp_step << "] samples=\n" << samples.ToString() << "\n[" << counts.exp_step << "] ---- END OF SAMPLES ----";
//if (counts.exp_step > 120) {
//    LOG::info() << "DEUBG";
//}

        // Check shapes & dtypes
        ValidateDeviceSamples(dev_samples, B);

        // 現在の learn_step に対応する actual/probe 測定要求を準備
        if (!grad_noise_.demand.empty()) {
            grad_noise_.request = grad_noise_.demand.MakeRequest(learn_step_);
        }
        PreparePolicyChurnRequest();
        CapturePolicyChurnProbe();
        plasticity_.online_request = plasticity_.online.MakeRequest(learn_step_);
        plasticity_.target_request = plasticity_.target.MakeRequest(learn_step_);
        const auto probe_request = plasticity_.probe.MakeRequest(learn_step_);
        plasticity_.online_capture.Reset();
        plasticity_.target_capture.Reset();
        plasticity_.target_capture_batch_size.reset();
        plasticity_.target_capture_offset = 0;
        plasticity_.weight_norms = torch::Tensor();
        if (probe_request.Any()) {
            plasticity_.probe_request = probe_request;
            plasticity_.probe_features = torch::Tensor();
            plasticity_.probe_metrics_cache.reset();
            CapturePlasticityProbe();
        }

        // このupdateが適用される直前のonline parameterを、購読cadenceでのみ集計する。
        if (plasticity_.weight_norm_enabled
            && learn_step_ % plasticity_.weight_norm_interval == 0) {
            ANET_PROFILE_SCOPE(plasticity_weight_norm);
            const auto norms = model_.GetOnlineNetwork()->ComputeParameterNormSplit(
                config_.final_feature_branch_key);
            const auto target_invalid = model_.GetTargetNetwork()->ComputeSpectralNormValidity();
            plasticity_.weight_norms = StackDiagnosticValues<PlasticityWeightNormMetric::PackCount,
        PlasticityWeightNormMetric::Feature, PlasticityWeightNormMetric::Readout, PlasticityWeightNormMetric::FeatureEffective,
        PlasticityWeightNormMetric::ReadoutEffective, PlasticityWeightNormMetric::SpectralSigmaFeature, PlasticityWeightNormMetric::SpectralSigmaReadout,
        PlasticityWeightNormMetric::OnlineInvalidCount, PlasticityWeightNormMetric::TargetInvalidCount>(
                norms.feature,
                norms.readout,
                norms.feature_effective,
                norms.readout_effective,
                norms.sigma_feature_max,
                norms.sigma_readout_max,
                norms.invalid_count,
                target_invalid
            );
        }

        // 固有処理呼び出し
        //auto samples = raw_samples.FlattenStates();
        std::shared_ptr<anet::rl::dqn::BatchUpdateResult> result;
        CaptureNoisyDiagnostics();
        const auto replay_fit = CaptureReplayFit(dev_samples);
        const auto attention_entropy = CaptureAttentionEntropy();
        result = UpdateFromSamples(dev_samples);
        if (attention_entropy.defined()) result->attention_entropy = attention_entropy;
        if (replay_fit) result->replay_fit_metrics = replay_fit;
        if (!noisy_.demand.empty()) result->noisy_metrics = noisy_.values;

        // 更新後処理
        UpdateTargetNetwork(learn_step_);
        FinalizePolicyChurn(*result);
        result_list.push_back(result);
        UpdatePerBeta(counts.exp_step);

        // カウント系更新
        learn_step_++;
        update_credit_ -= 1.0f;
    }

    return result_list;
}

int64_t Learner::Save(OutputArchive& archive) const
{
    int64_t size = 0;
    if (model_.GetSkipOnlineNetwork()) {
        auto roles = OptimizerRoles();
        if (skip_primary_optimizer_) roles.push_back(kOptimizerRolePrimarySkip);
        size += archive.Write(static_cast<int64_t>(roles.size()));
        for (const auto& role : roles) size += archive.Write(role);
    }
    size += archive.WriteTorchObject(*optimizer_);
    if (skip_primary_optimizer_) size += archive.WriteTorchObject(*skip_primary_optimizer_);
    if (intrinsic_optimizer_) size += archive.WriteTorchObject(*intrinsic_optimizer_);
    if (state_value_optimizer_) size += archive.WriteTorchObject(*state_value_optimizer_);
    return size;
}

int64_t Learner::Load(InputArchive& archive)
{
    return LoadCheckpoint(archive, model_.GetSkipOnlineNetwork() != nullptr, state_value_optimizer_ != nullptr);
}

namespace {


    // OFF checkpointの既存Torch形式を読み、stateを復元する前にprimaryの構成差を診断する。
    class PrimaryOptimizerCheckpointReader final : public torch::optim::AdamW {
    public:
        using torch::optim::AdamW::AdamW;

        void load(torch::serialize::InputArchive& archive) override
        {
            torch::serialize::InputArchive groups;
            archive.read(kArchiveParamGroups, groups);
            torch::Tensor count;
            groups.read(kArchiveParamGroupCount, count);
            const auto saved = count.item<int64_t>();
            const auto expected = static_cast<int64_t>(param_groups().size());
            if (saved != expected) {
                ANET_SYSTEM_ERROR("Invalid primary optimizer checkpoint: checkpoint_groups=" << saved
                    << " expected_primary_groups=" << expected
                    << "; primary NoisyNet configuration must match the checkpoint.");
            }
            torch::optim::AdamW::load(archive);
        }
    };

} // namespace


// ======================================================
// チェックポイントの読み込み
// ======================================================

int64_t Learner::LoadCheckpoint(InputArchive& archive, bool has_skip, bool has_value)
{
    ANET_PROFILE_FUNC();
    int64_t size = 0;
    auto roles = OptimizerRoles();
    bool has_primary_skip = false;
    if (has_skip) {
        if (!model_.GetSkipOnlineNetwork()) ANET_SYSTEM_ERROR("Checkpoint contains skip optimizer groups but "
            << model_.GetSkipConfig().full_keys.GetFullKey("enabled") << "=false.");
        int64_t count = 0;
        size += archive.Read(count);
        if (count != static_cast<int64_t>(roles.size()) && count != static_cast<int64_t>(roles.size() + 1)) {
            ANET_SYSTEM_ERROR("Invalid skip optimizer role count=" << count << " expected=4 or 5.");
        }
        std::vector<std::string> saved_roles;
        std::vector<torch::optim::OptimizerParamGroup> ordered;
        for (int64_t i = 0; i < count; ++i) {
            std::string role;
            size += archive.Read(role);
            if (role == kOptimizerRolePrimarySkip) {
                if (!skip_primary_optimizer_ || has_primary_skip) {
                    ANET_SYSTEM_ERROR("Invalid optimizer role='" << role
                        << "'; expected exactly one " << kOptimizerRolePrimarySkip << " role only for "
                        << config_.full_keys.GetFullKey("skip.feature_gradient") << "="
                        << LearnerConfig::kFeatureGradientSplit << ".");
                }
                has_primary_skip = true;
                continue;
            }
            const auto it = std::find(roles.begin(), roles.end(), role);
            if (it == roles.end() || std::find(saved_roles.begin(), saved_roles.end(), role) != saved_roles.end()) {
                ANET_SYSTEM_ERROR("Invalid optimizer role='" << role << "'; expected each " << kOptimizerRolePrimary << "/" << kOptimizerRolePrimarySigma
                    << "/" << kOptimizerRoleSkip << "/" << kOptimizerRoleSkipSigma << " role once.");
            }
            saved_roles.push_back(role);
            ordered.emplace_back(optimizer_->param_groups()[std::distance(roles.begin(), it)]);
        }
        if (ordered.size() != roles.size()) {
            ANET_SYSTEM_ERROR("Incomplete skip optimizer roles: count=" << ordered.size() << " expected=" << roles.size());
        }
        // 保存順へ同じ役割のparameterを並べ、Torchのstate読込後は構築時の役割順へ戻す。
        optimizer_->param_groups() = std::move(ordered);
        size += archive.ReadTorchObject(*optimizer_);
        std::vector<torch::optim::OptimizerParamGroup> restored;
        for (const auto& role : roles) {
            const auto it = std::find(saved_roles.begin(), saved_roles.end(), role);
            restored.emplace_back(std::move(optimizer_->param_groups()[std::distance(saved_roles.begin(), it)]));
        }
        optimizer_->param_groups() = std::move(restored);
        if (has_primary_skip) size += archive.ReadTorchObject(*skip_primary_optimizer_);
    } else if (model_.GetSkipOnlineNetwork()) {
        // 無効checkpointの1/2 groupをprimaryの同じTensorへ読み、skipのstateは初期状態にする。
        std::vector<torch::optim::OptimizerParamGroup> primary_groups;
        primary_groups.emplace_back(optimizer_->param_groups()[0]);
        if (!model_.GetOnlineNetwork()->GetNoisyParameterEntries().empty()) primary_groups.emplace_back(optimizer_->param_groups()[1]);
        PrimaryOptimizerCheckpointReader primary(primary_groups, BuildOptimizerOptions().front());
        size += archive.ReadTorchObject(primary);
        optimizer_->state().clear();
        for (auto& [parameter, state] : primary.state()) optimizer_->state()[parameter] = std::move(state);
        for (size_t i = 0; i < primary.param_groups().size(); ++i) {
            static_cast<torch::optim::AdamWOptions&>(optimizer_->param_groups()[i].options())
                = static_cast<const torch::optim::AdamWOptions&>(primary.param_groups()[i].options());
        }
    } else {
        size += archive.ReadTorchObject(*optimizer_);
    }
    if (intrinsic_optimizer_) {
        std::vector<torch::optim::AdamWOptions> current;
        for (const auto& group : intrinsic_optimizer_->param_groups())
            current.push_back(static_cast<const torch::optim::AdamWOptions&>(group.options()));
        size += archive.ReadTorchObject(*intrinsic_optimizer_);
        for (size_t i = 0; i < current.size(); ++i) {
            auto& loaded = static_cast<torch::optim::AdamWOptions&>(intrinsic_optimizer_->param_groups()[i].options());
            if (loaded.lr() != current[i].lr() || loaded.weight_decay() != current[i].weight_decay() || loaded.eps() != current[i].eps()) {
                LOG::info_once(kIntrinsicOptimizerKeyPrefix + std::to_string(i))
                    << "Learner::Load: intrinsic optimizer options replaced from config. group=" << i
                    << " checkpoint_lr=" << loaded.lr() << " config_lr=" << current[i].lr()
                    << " checkpoint_weight_decay=" << loaded.weight_decay() << " config_weight_decay=" << current[i].weight_decay()
                    << " checkpoint_eps=" << loaded.eps() << " config_eps=" << current[i].eps();
            }
            loaded = current[i];
        }
    }
    if (has_value) {
        // V のモーメントと step は保存から、予定の初期値と eps は現在の設定から復元する。
        const auto current = static_cast<const torch::optim::AdamWOptions&>(state_value_optimizer_->param_groups().front().options());
        size += archive.ReadTorchObject(*state_value_optimizer_);
        auto& loaded = static_cast<torch::optim::AdamWOptions&>(state_value_optimizer_->param_groups().front().options());
        if (loaded.lr() != current.lr() || loaded.weight_decay() != current.weight_decay() || loaded.eps() != current.eps()) {
            LOG::info_once() << "Learner::Load: applied state value optimizer config: "
                << GetInitialProfiledValueKey(config_.state_value.learning_rate) << " " << loaded.lr() << " -> " << current.lr()
                << ", " << GetInitialProfiledValueKey(config_.weight_decay) << " " << loaded.weight_decay() << " -> " << current.weight_decay()
                << ", " << config_.full_keys.GetFullKey("adam_eps") << " " << loaded.eps() << " -> " << current.eps();
        }
        loaded = current;
    }
    if (skip_primary_optimizer_ && !has_primary_skip) {
        skip_primary_optimizer_->state().clear();
        LOG::warn_once(kOptimizerRolePrimarySkip) << "Learner::Load: checkpoint has no " << kOptimizerRolePrimarySkip
            << " optimizer role; initialized moments for " << config_.full_keys.GetFullKey("skip.feature_gradient")
            << "=" << LearnerConfig::kFeatureGradientSplit << ".";
    }
    // 診断EMAはcheckpointの一部ではなく、引き継ぎ時は未初期化へ戻す。
    if (!grad_noise_.demand.empty()) {
        for (auto& estimator : grad_noise_.estimators) estimator = anet::GradientNoiseEstimator(config_.grad_noise.ema_alpha);
    }
    // moment と step の復元後、保存時との差を通知して group の options だけを置き換える。
    auto options = BuildOptimizerOptions();
    const auto learning_rate_key = GetInitialProfiledValueKey(config_.learning_rate);
    const auto weight_decay_key = GetInitialProfiledValueKey(config_.weight_decay);
    const auto noisy_weight_decay_key = config_.full_keys.GetFullKey("noisy_weight_decay");
    const auto adam_eps_key = config_.full_keys.GetFullKey("adam_eps");
    const auto main_group_count = options.size();
    if (skip_primary_optimizer_) {
        options.push_back(torch::optim::AdamWOptions(options.front()).weight_decay(0.0));
        roles.push_back(kOptimizerRolePrimarySkip);
    }
    for (size_t i = 0; i < options.size(); ++i) {
        auto& group = i < main_group_count ? optimizer_->param_groups()[i] : skip_primary_optimizer_->param_groups().front();
        auto& loaded = static_cast<torch::optim::AdamWOptions&>(group.options());
        const auto& current = options[i];
        const std::string* group_decay_key = nullptr;
        if (roles[i] != kOptimizerRolePrimarySkip) {
            group_decay_key = roles[i].ends_with(kOptimizerSigmaRoleSuffix) ? &noisy_weight_decay_key : &weight_decay_key;
        }
        const auto report_difference = [i, &roles](const char* option, const std::string* key,
            const auto& saved_value, const auto& applied_value, bool fixed = false) {
            auto notification = LOG::info_once(roles[i] + ":" + option);
            notification << "Learner::Load: optimizer option differs from checkpoint; "
                << (fixed ? "fixed value applied" : "config applied") << ". group=" << i
                << " role=" << roles[i] << " option=" << option;
            if (key != nullptr) notification << " key=" << *key;
            notification << " checkpoint=" << saved_value << (fixed ? " fixed=" : " config=") << applied_value;
        };
        if (loaded.lr() != current.lr()) {
            report_difference("lr", &learning_rate_key, loaded.lr(), current.lr());
        }
        if (loaded.weight_decay() != current.weight_decay()) {
            report_difference("weight_decay", group_decay_key, loaded.weight_decay(), current.weight_decay(), group_decay_key == nullptr);
        }
        if (loaded.eps() != current.eps()) {
            report_difference("eps", &adam_eps_key, loaded.eps(), current.eps());
        }
        if (loaded.betas() != current.betas()) {
            // 比較は丸める前の値で行い、ログでは2値を1つの option として示す。
            std::ostringstream saved_betas, config_betas;
            saved_betas << "(" << std::get<0>(loaded.betas()) << "," << std::get<1>(loaded.betas()) << ")";
            config_betas << "(" << std::get<0>(current.betas()) << "," << std::get<1>(current.betas()) << ")";
            report_difference("betas", nullptr, saved_betas.str(), config_betas.str());
        }
        if (loaded.amsgrad() != current.amsgrad()) {
            report_difference("amsgrad", nullptr, loaded.amsgrad(), current.amsgrad());
        }
        // state はそのままに全 options を代入し、実際に適用された値を記録する。
        loaded = current;
        auto applied = LOG::info();
        applied << "Learner::Load: optimizer options applied from config. group=" << i
            << " " << learning_rate_key << "=" << loaded.lr();
        if (group_decay_key != nullptr) {
            applied << " " << *group_decay_key << "=" << loaded.weight_decay();
        } else {
            applied << " fixed weight decay " << loaded.weight_decay();
        }
        applied << " " << adam_eps_key << "=" << loaded.eps();
    }
    return size;
}


// ======================================================
// Bellman 目標
// ======================================================

torch::Tensor Learner::MakeBellmanTarget(const ExperienceSamples& samples,
    const torch::Tensor& bootstrap_real, const torch::Tensor& bonus, std::optional<float> gamma) const
{
    torch::NoGradGuard no_grad;
    ANET_PROFILE_FUNC();
    const int64_t B = samples.target_returns.size(0);
    auto gamma_n = torch::pow(gamma.value_or(gamma_.Value()), samples.n_steps.to(torch::kFloat32));
    auto mask = 1.0f - samples.next_state.terminals.to(torch::kFloat32);
    auto returns = samples.target_returns.to(torch::kFloat32);
    ANET_ASSERT_SHAPE(returns, { B });
    ANET_ASSERT_SHAPE(mask, { B });
    // bonus は先頭 return に一度だけ加え、終端でも残す。
    if (bonus.defined()) {
        ANET_ASSERT_SHAPE(bonus, { B });
        returns = returns + bonus;
    }
    // サンプル軸を保ち、分位点の軸だけへ同じ return と割引を広げる。
    if (bootstrap_real.dim() == 2) {
        returns = returns.view({ B, 1 });
        gamma_n = gamma_n.view({ B, 1 });
        mask = mask.view({ B, 1 });
    }
    const auto raw_target = returns + gamma_n * mask * bootstrap_real;
    // 実空間で完成させた target にだけ h を一度掛ける。
    const auto target = config_.use_tbo ? TransformH(raw_target) : raw_target;
    if (bootstrap_real.dim() == 2) {
        ANET_ASSERT_SHAPE(target, { B, bootstrap_real.size(1) });
    } else {
        ANET_ASSERT_SHAPE(target, { B });
    }
    ANET_ASSERT_NAN(target);
    return target;
}

torch::Tensor Learner::ReadActionMaskForBatch(const anet::TensorDict& obs, int64_t rows) const
{
    auto legal = ReadPolicyMask(obs, n_actions_, sample_perception_.get());
    // TempoRL では 1 つの現在観測に通常と窓末の 2 通りの目標を作る。
    if (legal.defined() && rows == 2 * legal.size(0)) return torch::cat({legal, legal});
    return legal;
}

LearningTargets Learner::MakeExtrinsicTarget(const ExperienceSamples& samples, const anet::TensorDict& obs,
    const TargetEvaluation& evaluation, const std::string& output_key, const torch::Tensor& bootstrap,
    const torch::Tensor& munchausen_bonus, const torch::Tensor& diagnostics, const torch::Tensor& policy_current,
    const torch::Tensor& intrinsic_current)
{
    torch::NoGradGuard guard;
    LearningTargets result;
    result.diagnostics = diagnostics;
    auto bonus = munchausen_bonus;
    if (sail_alpha_ && !evaluation.diagnostic) {
        const bool all_rows = config_.sail.enabled;
        const int64_t batch = obs.Size(0);
        // skip の束では actions と収益だけが 2B 行。現在状態は B 行を一度だけ評価する。
        const auto primary = samples.replay_index.defined() ? GetPrimaryRowCount(samples) : batch;
        const auto first = all_rows ? int64_t{0} : primary;
        const auto end = all_rows && config_.top_episode.enabled && config_.top_episode.td.mode == LearnerConfig::kTopEpisodeNone
            ? primary : batch;
        const auto count = end - first;
        if (count > 0) {
            ANET_PROFILE_SCOPE(sail_target);
            const bool combined = all_rows && config_.intrinsic.decomposed
                && config_.intrinsic.extrinsic_bootstrap_mode == LearnerConfig::kBootstrapCombined;
            torch::Tensor values, intrinsic;
            if (policy_current.defined() && config_.munchausen.log_policy_mode == MunchausenValues::kLogPolicyTarget) {
                values = policy_current.narrow(0, first, count);
                if (combined) intrinsic = intrinsic_current.narrow(0, first, count);
            } else {
                anet::TensorDict input;
                for (const auto& [key, value] : obs) input.Set(key, value.narrow(0, first, count));
                if (sail_random_) {
                    const auto& taus = config_.iqn.target_taus;
                    input.Set(kKey_Taus, GenerateTaus(count, taus.num_taus, taus.sample_mode, 0.0f, 1.0f, device_, *sail_random_));
                }
                // 部分束で NoisyNet が参照する時計を、元の遷移の行に合わせる。
                if (count != batch && (!sail_row_mapping_ || sail_row_mapping_->GetRows() != count
                    || sail_row_mapping_->GetSourceRows() != batch))
                    sail_row_mapping_.emplace(torch::arange(first, end, torch::kInt64), batch, device_);
                const auto info = evaluation.info.WithRowMapping(count == batch ? std::nullopt : sail_row_mapping_);
                const auto output = evaluation.forwards->target->Forward(input, info);
                values = output.At(output_key);
                if (combined) intrinsic = output.At(GetDecomposedTargetKeys().second);
            }
            const auto mean = [&](const torch::Tensor& raw) {
                const auto fp32 = raw.to(torch::kFloat32);
                return ComputeTargetActionMean(config_.use_tbo ? TransformHInv(fp32) : fp32);
            };
            const auto q = mean(values);
            auto legal = ReadActionMaskForBatch(obs);
            if (legal.defined()) legal = legal.narrow(0, first, count);
            const auto returns = samples.info.At(kEpisodeDiscountedReturnKey).narrow(0, first, count);
            const auto actions = samples.actions.narrow(0, first, count);
            if (all_rows) {
                const auto& sail = config_.sail;
                const auto reference = combined ? ZeroEmptyRows(GatherSelectedActionValues(q,
                    SelectLegalArgmax(q + intrinsic_beta_ * mean(intrinsic), legal)), legal) : ComputeLegalMax(q, legal);
                const auto known = samples.info.At(kEpisodeDiscountedReturnKnownKey).narrow(0, first, count);
                const auto [shift, active, imitation] = ComputeReplaySailBonus(q, reference, actions, returns, known,
                    sail_alpha_->Value(), sail.clip_min, sail.clip_max, sail.unknown_return_mode == LearnerConfig::kSailZero);
                using Metric = SailUpdateMetric;
                result.replay_sail_metrics = StackDiagnosticValues<Metric::Count, Metric::Bonus, Metric::Active, Metric::ReturnKnown, Metric::Imitation>(
                    shift.narrow(0, 0, primary).mean(), active.narrow(0, 0, primary).to(torch::kFloat32).mean(),
                    known.narrow(0, 0, primary).to(torch::kFloat32).mean(), imitation.narrow(0, 0, primary).mean());
                bonus = bonus.defined() ? bonus.clone() : torch::zeros_like(samples.target_returns);
                bonus.narrow(0, 0, count).add_(shift);
                if (bonus.size(0) != batch) bonus.narrow(0, batch, count).add_(shift);
            } else {
                const auto& sail = config_.top_episode.td.sail;
                const auto [shift, active] = ComputeTopEpisodeSailBonus(q, actions, returns, sail_alpha_->Value(), sail.clip_min, sail.clip_max, legal);
                bonus = bonus.defined() ? bonus.clone() : torch::zeros_like(samples.target_returns);
                bonus.narrow(0, first, count).add_(shift);
                result.sail_bonus = shift.mean();
                result.sail_active = active.to(torch::kFloat32).mean();
            }
        }
    }
    result.primary = MakeBellmanTarget(samples, bootstrap, bonus);
    return result;
}

void Learner::AddCombinedActionValues(anet::TensorDict& output) const
{
    if (config_.intrinsic.decomposed)
        DecomposedValueCombiner::Combine(output, intrinsic_beta_, config_.use_tbo, config_.tbo_epsilon);
}

static int64_t GetMunchausenGroupCount(int64_t rows, bool has_window)
{
    const int64_t groups = has_window ? 3 : 2;
    const auto max_rows = std::numeric_limits<int64_t>::max() / groups;
    if (rows <= 0 || rows > max_rows)
        ANET_SYSTEM_ERROR("Munchausen mapping with " << groups << " groups requires rows in [1,"
            << max_rows << "], actual=" << rows << ".");
    return groups;
}

static void ValidateMunchausenObservations(const anet::TensorDict& obs, int64_t rows, torch::Device device)
{
    for (const auto& [key, value] : obs) {
        if (!value.defined() || value.dim() < 1)
            ANET_SYSTEM_ERROR("Munchausen observation '" << key << "' requires a defined batch with " << rows << " rows.");
        if (value.size(0) != rows || value.device() != device)
            ANET_SYSTEM_ERROR("Munchausen observation '" << key << "' expected rows=" << rows << " device=" << device
                << ", actual rows=" << value.size(0) << " device=" << value.device() << ".");
    }
}

bool MunchausenRowMapping::Matches(int64_t rows, int64_t total, torch::Device device) const
{
    return mapping_ && mapping_->GetDevice() == device
        && mapping_->GetSourceRows() == rows && mapping_->GetRows() == total;
}

anet::nn::NetworkForwardRowMapping MunchausenRowMapping::Get(int64_t rows, bool has_window, torch::Device device)
{
    ANET_PROFILE_FUNC();
    const auto groups = GetMunchausenGroupCount(rows, has_window);
    if (!Matches(rows, rows * groups, device)) {
        // 検査と転送が成功してから差し替える。使用中の表の Tensor は呼び出し情報が保持する。
        const anet::nn::NetworkForwardRowMapping next(
            torch::arange(rows, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU)).repeat({groups}),
            rows, device);
        mapping_.emplace(next);
    }
    return *mapping_;
}

std::vector<MunchausenForwardResult> Learner::ForwardMunchausenValues(
    const ExperienceSamples& samples, const anet::TensorDict& obs, const anet::TensorDict& next_obs,
    const anet::TensorDict& current, const TargetEvaluation& evaluation,
    std::initializer_list<std::string> output_keys, bool use_taus, const char* capture_context)
{
    torch::NoGradGuard no_grad;
    const int64_t B = samples.actions.size(0);
    const int64_t C = obs.Size(0);
    const bool target_mode = config_.munchausen.log_policy_mode == MunchausenValues::kLogPolicyTarget;
    // TempoRL は current B 行と next 2B 行を連結しても、元の遷移と時計を共有する。
    ANET_PROFILE_SCOPE(forward_target);
    auto target_input = next_obs;
    if (target_mode) {
        const auto groups = GetMunchausenGroupCount(C, evaluation.has_window);
        const auto expected = C * (groups - 1);
        if (B != expected)
            ANET_SYSTEM_ERROR("Munchausen expected endpoint rows=" << expected << ", actual=" << B << ".");
        ValidateMunchausenObservations(obs, C, obs.device());
        ValidateMunchausenObservations(next_obs, B, obs.device());
        for (const auto& [key, value] : obs) target_input.Set(key, torch::cat({value, next_obs.At(key)}, 0));
    }
    if (use_taus) target_input.Set(kKey_Taus, evaluation.target_taus(target_mode ? C + B : B));
    auto row_mapping = evaluation.info.GetRowMapping();
    if (target_mode) {
        auto& rows = evaluation.diagnostic ? diagnostic_rows_ : learning_rows_;
        row_mapping.emplace(rows.Get(C, evaluation.has_window, target_input.device()));
    }
    const auto target = evaluation.forwards->target->Forward(target_input,
        evaluation.info.WithRowMapping(std::move(row_mapping)), evaluation.target_capture);
    const auto validate_capture = [&] {
        if (evaluation.diagnostic || !target_mode) return;
        const auto capture = plasticity_.target_capture.Get(config_.final_feature_branch_key);
        if (!capture.defined()) return;
        if (capture.dim() != 2 || capture.size(0) != C + B)
            ANET_SYSTEM_ERROR(capture_context << " target capture expected rows=" << C + B
                << ", actual=" << capture.sizes());
        SetTargetCaptureSlice(C, C);
    };

    // 従来の検査順を保つため、分解では出力を読む前、通常は読んだ後に capture を検査する。
    const bool decomposed = output_keys.size() > 1;
    if (decomposed) validate_capture();
    std::vector<MunchausenForwardResult> values;
    values.reserve(output_keys.size());
    for (const auto& key : output_keys) {
        const auto& next = target.At(key);
        values.push_back({.current_values = target_mode ? next.narrow(0, 0, C) : current.At(key),
            .next_values = target_mode ? next.narrow(0, C, B) : next});
    }
    if (!decomposed) validate_capture();
    ANET_PROFILE_SCOPE_END(forward_target);

    // fresh online だけを eval で追加評価し、train の capture や既存の τ は上書きしない。
    if (config_.munchausen.log_policy_mode == MunchausenValues::kLogPolicyOnline) {
        ANET_PROFILE_SCOPE(forward_munchausen_online);
        auto current_input = obs;
        if (use_taus) current_input.Set(kKey_Taus, evaluation.current_taus(C));
        anet::TrainingModeGuard eval_guard(*model_.GetOnlineNetwork(), false);
        const auto online = evaluation.forwards->online->Forward(current_input,
            C == B ? evaluation.info : evaluation.info.WithRowMapping(std::nullopt));
        auto value = values.begin();
        for (const auto& key : output_keys) {
            value->current_values = online.At(key);
            ++value;
        }
    }
    if (C != B) {
        for (auto& value : values) value.current_values = torch::cat({value.current_values, value.current_values});
    }
    return values;
}

std::shared_ptr<DQNActionInfo> Learner::SelectHardTargetAction(const anet::TensorDict& next_obs,
    const TargetEvaluation& evaluation, std::optional<float> beta)
{
    // Double DQN では online 側で行動を選ぶ。価値の評価は呼び出し元が target 側で行う。
    const auto& source = config_.use_double_dqn ? evaluation.forwards->online : evaluation.forwards->target;
    const DqnForwardExecutor forward(*source, beta, config_.use_tbo, config_.tbo_epsilon, sample_perception_.get());
    const DiagnosticActionEvaluation action_evaluation{config_.replay_fit.iqn.num_taus};
    return target_policy_->SelectAction(next_obs, /*greedy_only=*/true, forward, GetRandomGenerator(),
        evaluation.info, {}, evaluation.diagnostic ? &action_evaluation : nullptr);
}

void Learner::SetTargetCaptureSlice(int64_t rows, int64_t offset)
{
    plasticity_.target_capture_batch_size = rows;
    plasticity_.target_capture_offset = offset;
}

bool Learner::UsesIqnTaus() const
{
    return config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn;
}


// ======================================================
// 分位点学習
// ======================================================

QuantileLearnerBase::QuantileLearnerBase(const LearnerConfig& config, NetworkModel& model,
    const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec, torch::Device device, seed_t replay_seed, seed_t agent_seed,
    std::shared_ptr<ActionPolicy> target_policy, const LearnerForwardResources& forward_resources,
    std::optional<anet::seed_t> target_seed,
    std::shared_ptr<const anet::nn::NetworkForwardConfig> noisy_probe_config)
    : Learner(config, model, batch_env_spec, env_spec, std::move(device), replay_seed, agent_seed,
        std::move(target_policy), forward_resources, target_seed, std::move(noisy_probe_config))
{
}

CurrentForwardResult QuantileLearnerBase::ForwardCurrent(const ExperienceSamples& samples,
    const anet::TensorDict& obs, const anet::nn::NetworkForwardCallInfo& info)
{
    return ForwardCurrentQuantiles(samples, obs, info, {});
}

CurrentForwardResult QuantileLearnerBase::ForwardCurrentQuantiles(const ExperienceSamples& samples,
    const anet::TensorDict& input, const anet::nn::NetworkForwardCallInfo& info,
    const torch::Tensor& current_taus)
{
    ANET_PROFILE_FUNC();
    const int B = config_.replay_batch_size;
    const int A = n_actions_;
    const int64_t N = current_taus.defined() ? current_taus.size(1) : config_.num_quantiles;
    auto output = model_.ForwardOnlineWithTrain(input, *current_forward_, info, OnlineBranchCapture());
    AddCombinedActionValues(output);
    const auto current_dist_all = output.At(HeadFactoryBase::kQDistOutputKey);
    ANET_ASSERT_SHAPE(current_dist_all, { B, A, N });
    ANET_ASSERT_NAN(current_dist_all);
    const auto current_dist = GatherActionQuantiles(current_dist_all, samples.actions);

    // IQN では値の大小でなく tau の順へ並べ、上側の広がりを測る。
    auto ordered_dist = current_dist;
    if (current_taus.defined()) {
        const auto order = std::get<1>(current_taus.sort(/*dim=*/1));
        ordered_dist = current_dist.gather(1, order);
    }
    const auto upper_tail_std = CalculateQuantileTailStatistics(ordered_dist).upper_truncated_std;
    const auto primary_count = GetPrimaryRowCount(samples);
    auto metrics = MakeQuantileMetrics(SelectPrimaryRows(current_dist, primary_count), SelectPrimaryRows(output.At(HeadFactoryBase::kQOutputKey), primary_count),
        SelectPrimaryRows(ReadActionMaskForBatch(input), primary_count));
    return CurrentForwardResult{
        .input = input, .output = std::move(output), .all_values = current_dist_all,
        .action_values = current_dist,
        .taus = current_taus.defined() ? current_taus.unsqueeze(2) : torch::Tensor(),
        .current_mean = primary_count == B ? metrics.q_sa : current_dist.mean(1),
        .error_request = ElementErrorRequest{ .auxiliary = current_taus.defined() },
        .metrics = std::move(metrics), .upper_tail_std = upper_tail_std
    };
}

torch::Tensor QuantileLearnerBase::GatherActionQuantiles(const torch::Tensor& quantiles, const torch::Tensor& actions) const
{
    ANET_ASSERT_SHAPE(quantiles, {actions.size(0), -1, -1});
    ANET_ASSERT_NAN(actions);

    auto selected = GatherSelectedActionValues(quantiles, actions);
    ANET_ASSERT_NAN(selected);
    return selected;
}

std::pair<const std::string&, const std::string&> QuantileLearnerBase::GetDecomposedTargetKeys() const
{
    return {DecomposedHeadFactory::kExtrinsicQDistOutputKey, DecomposedHeadFactory::kIntrinsicQDistOutputKey};
}

torch::Tensor QuantileLearnerBase::ComputeTargetActionMean(const torch::Tensor& values) const
{
    return values.mean(2);
}

torch::Tensor QuantileLearnerBase::ComputeMunchausenTargetScores(const torch::Tensor& values,
    const std::optional<RiskScoreSpec>& risk) const
{
    return risk ? MakeRiskBiasedScore(risk->tau, values, risk->use_tail_mean) : ComputeTargetActionMean(values);
}

std::pair<torch::Tensor, torch::Tensor> QuantileLearnerBase::ReadExtrinsicBootstrapValues(
    const DQNActionInfo& selection, const std::string& key) const
{
    auto distribution = selection.forward_output.At(key);
    if (UsesIqnTaus() && selection.risk_num_taus > 0) distribution = distribution.narrow(2, 0, selection.risk_num_taus);
    return {ComputeTargetActionMean(distribution), distribution};
}

LearningTargets QuantileLearnerBase::MakeMunchausenTarget(
    const anet::rl::ExperienceSamples& samples, const anet::TensorDict& obs,
    const anet::TensorDict& next_obs, const torch::Tensor& current_dist_all,
    const TargetEvaluation& evaluation)
{
    torch::NoGradGuard no_grad;
    const auto values = ForwardMunchausenValues(samples, obs, next_obs,
        anet::TensorDict(HeadFactoryBase::kQDistOutputKey, current_dist_all.detach()), evaluation,
        {HeadFactoryBase::kQDistOutputKey}, UsesIqnTaus(), "Munchausen").front();

    // 分位点を個別に実空間へ戻し、方策と全分布混合をFP32で計算する。
    ANET_PROFILE_SCOPE(munchausen_target);
    const auto current_real = config_.use_tbo ? TransformHInv(values.current_values.to(torch::kFloat32)) : values.current_values.to(torch::kFloat32);
    const auto next_real = config_.use_tbo ? TransformHInv(values.next_values.to(torch::kFloat32)) : values.next_values.to(torch::kFloat32);
    const auto next_mean = next_real.mean(2);
    // tauの減衰StateはPolicyが所有する。IQNでは既存tau集合の経験分位を近似スコアとして使う。
    const auto risk = target_policy_->GetRiskScoreSpec();
    const auto current_score = risk ? MakeRiskBiasedScore(risk->tau, current_real, risk->use_tail_mean) : current_real.mean(2);
    const auto next_score = risk ? MakeRiskBiasedScore(risk->tau, next_real, risk->use_tail_mean) : next_mean;
    const auto terms = MakeMunchausenTargetTerms(current_score, next_score, next_mean, samples.actions, munchausen_values_, !evaluation.diagnostic, GetPrimaryRowCount(samples),
        ReadActionMaskForBatch(obs, samples.actions.size(0)), ReadActionMaskForBatch(next_obs));
    const auto soft_dist = (terms.next_policy.unsqueeze(2)
        * (next_real - terms.next_scaled_log_policy.unsqueeze(2))).sum(1);

    return MakeExtrinsicTarget(samples, obs, evaluation, HeadFactoryBase::kQDistOutputKey, soft_dist,
        terms.bonus, terms.diagnostics, values.current_values);
}

static void SetActionGap(QuantileMetrics& metrics, const torch::Tensor& q, const torch::Tensor& legal)
{
    if (q.size(1) < 2) return;
    // 最大 Q が負でも相対差の符号を変えず、0 の近くでは分母に下限を持たせる。
    const auto top = std::get<0>(SelectLegalTopTwo(q, legal));
    const auto best = top.select(1, 0);
    const auto gap = best - top.select(1, 1);
    const auto valid = legal.defined() ? legal.sum(1).ge(2) : torch::Tensor();
    metrics.q_gap = ComputeMaskedMean(gap, valid);
    metrics.q_gap_rel = ComputeMaskedMean(gap / (best.abs() + 1e-6f), valid);
}

QuantileMetrics QuantileLearnerBase::MakeQuantileMetrics(const torch::Tensor& current_dist, const torch::Tensor& q_values_mean,
    const torch::Tensor& legal) const
{
    QuantileMetrics metrics;
    const int64_t B = current_dist.size(0);
    auto current_dist_metrics = current_dist.detach();
    auto q_values_metrics = q_values_mean.detach();

    // 実際に選択された行動の期待値と合法な行動の最大値を記録する。
    metrics.q_sa = current_dist_metrics.mean(1);
    metrics.max_q = ComputeLegalMax(q_values_metrics, legal);
    ANET_ASSERT_SHAPE(metrics.max_q, { B });

    // 分布の広がりをQ stdとして保持する。N=1は不偏分散が未定義なので明示的に0とする。
    if (current_dist_metrics.size(1) == 1) {
        metrics.q_std = torch::zeros({}, current_dist_metrics.options());
    } else {
        metrics.q_std = current_dist_metrics.std(1).mean();
    }
    ANET_ASSERT_SHAPE(metrics.q_std, {});

    SetActionGap(metrics, q_values_metrics, legal);

    return metrics;
}

torch::Tensor QuantileLearnerBase::ComputeQuantileHuberLoss(
    const torch::Tensor& current_dist, const torch::Tensor& target_dist, const torch::Tensor& taus, float kappa)
{
    ANET_PROFILE_FUNC();

    const auto B = current_dist.size(0);
    const auto N = current_dist.size(1);
    const auto M = target_dist.size(1);

    ANET_ASSERT_SHAPE(current_dist, { B, N });
    ANET_ASSERT_SHAPE(target_dist, { B, M });

    // current: (B, N) -> (B, N, 1), target: (B, M) -> (B, 1, M)
    // QR-DQNではN==M、IQNではtarget側のサンプル数Mが異なる可能性を許容する
    auto cur = current_dist.unsqueeze(2);
    auto tgt = target_dist.unsqueeze(1);
    ANET_ASSERT_SHAPE(cur, { B, N, 1 });
    ANET_ASSERT_SHAPE(tgt, { B, 1, M });

    // pair-wise差分 δ_ij = z'_j - z_i
    auto diff = tgt - cur;
    ANET_ASSERT_SHAPE(diff, { B, N, M });

    // Huber loss。|δ| < κ では二乗、外側では線形にする
    auto abs_diff = diff.abs();
    auto huber = torch::where(abs_diff < kappa, 0.5f * diff.pow(2), kappa * (abs_diff - 0.5f * kappa));
    ANET_ASSERT_SHAPE(huber, { B, N, M });

    // quantile regressionの重み |τ - I(δ < 0)| を掛ける
    auto indicator = (diff.detach() < 0).to(torch::kFloat);
    auto quantile_weight = torch::abs(taus - indicator);
    ANET_ASSERT_SHAPE(quantile_weight, { B, N, M });

    // target quantile方向を合計し、current quantile方向を平均してサンプル単位のlossにする
    auto loss_per_pair = quantile_weight * huber;
    auto element_wise_loss = loss_per_pair.sum(2).mean(1);
    ANET_ASSERT_SHAPE(element_wise_loss, { B });

    return element_wise_loss;
}

torch::Tensor QuantileLearnerBase::ComputeQuantileHuberLoss(
    const torch::Tensor& current_dist, const torch::Tensor& target_dist, const torch::Tensor& taus) const
{
    return ComputeQuantileHuberLoss(current_dist, target_dist, taus, config_.quantile_huber_kappa);
}

IqnLossResult QuantileLearnerBase::ComputeIqnQuantileHuberLoss(
    const torch::Tensor& current_dist, const torch::Tensor& target_dist, const torch::Tensor& taus, float kappa, bool auxiliary)
{
    ANET_PROFILE_FUNC();

    const auto B = current_dist.size(0);
    const auto N = current_dist.size(1);
    const auto M = target_dist.size(1);

    ANET_ASSERT_SHAPE(current_dist, { B, N });
    ANET_ASSERT_SHAPE(target_dist, { B, M });
    ANET_ASSERT_SHAPE(taus, { B, N, 1 });

    // Eq. 3 の全 (current tau_i, target tau'_j) ペアを作る。
    auto diff = target_dist.unsqueeze(1) - current_dist.unsqueeze(2);
    ANET_ASSERT_SHAPE(diff, { B, N, M });

    // IQN論文どおりHuberをkappaで正規化し、quantile regression重みを掛ける。
    auto abs_diff = diff.abs();
    auto huber = torch::where(
        abs_diff < kappa,
        0.5f * diff.pow(2),
        kappa * (abs_diff - 0.5f * kappa));
    auto indicator = (diff.detach() < 0).to(torch::kFloat);
    auto loss_per_pair = torch::abs(taus - indicator) * huber / kappa;
    ANET_ASSERT_SHAPE(loss_per_pair, { B, N, M });

    // current側Nをsum、target側Mをmeanし、サンプル単位のlossを返す。
    auto element_wise_loss = loss_per_pair.sum(1).mean(1);
    ANET_ASSERT_SHAPE(element_wise_loss, { B });

    if (!auxiliary) return IqnLossResult{ .element_loss = element_wise_loss };

    // 同じdeltaから相殺前の大きさと相殺率をfloat32で集約し、pairwise Tensorを再生成しない。
    const auto diff_float = diff.detach().to(torch::kFloat32);
    const auto pair_abs_td = diff_float.abs().mean({ 1, 2 });
    const auto pair_mean_td = diff_float.mean({ 1, 2 });
    const auto cancellation_ratio = (1.0f - pair_mean_td.abs() / (pair_abs_td + 1.0e-6f))
        .clamp(0.0f, 1.0f);

    return IqnLossResult{
        .element_loss = element_wise_loss,
        .pair_abs_td = pair_abs_td,
        .cancellation_ratio = cancellation_ratio,
    };
}


// ======================================================
// TDLearner
// ======================================================

TDLearner::TDLearner(const LearnerConfig& config, NetworkModel& model, const LearnerPerceptionSetup* perception_setup,
    const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec, torch::Device device, seed_t replay_seed, seed_t agent_seed,
    std::shared_ptr<ActionPolicy> target_policy, const LearnerForwardResources& forward_resources,
    std::optional<anet::seed_t> target_seed,
    std::shared_ptr<const anet::nn::NetworkForwardConfig> noisy_probe_config)
    : Learner(config, model, batch_env_spec, env_spec, device, replay_seed, agent_seed,
        std::move(target_policy), forward_resources, target_seed, std::move(noisy_probe_config))
{
    SetupReplayBuffer(batch_env_spec, env_spec, replay_seed, perception_setup);
    SetupOptimizer();
}

anet::nn::NetworkForwardCallInfo Learner::MakeCurrentForwardInfo() const
{
    // 実更新の learn_step をそのまま使い、再 forward でも用途と時計を変えない。
    return anet::nn::NetworkForwardCallInfo({.clock = learn_step_});
}

anet::ForwardCapture* Learner::OnlineBranchCapture()
{
    // 今回の更新で要求されたときだけ、Learner所有の受け皿を同期forwardへ渡す。
    return plasticity_.online_request.Any() ? &plasticity_.online_capture : nullptr;
}

anet::ForwardCapture* Learner::TargetBranchCapture()
{
    // targetの測定要求はonlineとは独立し、診断用forwardでは利用しない。
    return plasticity_.target_request.Any() ? &plasticity_.target_capture : nullptr;
}

TargetEvaluation Learner::MakeTargetEvaluation(bool diagnostic)
{
    // 生成関数はforward順序を動かさず、従来の各tau生成位置から呼ぶ。
    const auto make = [this, diagnostic](int64_t batch, bool current) {
        const auto& rule = current ? config_.iqn.current_taus : config_.iqn.target_taus;
        if (diagnostic) {
            const int64_t count = config_.replay_fit.iqn.num_taus;
            return MakeTauMidpointPositions(count, torch::TensorOptions().dtype(torch::kFloat32).device(device_))
                .unsqueeze(0).expand({ batch, count });
        }
        return GenerateTaus(batch, rule.num_taus, rule.sample_mode, 0.0f, 1.0f, device_, *GetRandomGenerator());
    };
    return TargetEvaluation{
        .diagnostic = diagnostic,
        .info = anet::nn::NetworkForwardCallInfo({.clock = diagnostic ? 0 : learn_step_}),
        .forwards = diagnostic ? &diagnostic_forwards_ : &target_forwards_,
        .target_capture = diagnostic ? nullptr : TargetBranchCapture(),
        .current_taus = [make](int64_t batch) { return make(batch, true); },
        .target_taus = [make](int64_t batch) { return make(batch, false); },
    };
}

LearningTargets Learner::MakeLearningTargets(const ExperienceSamples& samples, const anet::TensorDict& obs,
    const anet::TensorDict& next_obs, const torch::Tensor& current_all, const TargetEvaluation& evaluation)
{
    if (!skip_current_forward_) {
        return MakeTarget(samples, obs, next_obs, current_all, evaluation);
    }
    ANET_PROFILE_FUNC();
    const auto batch = samples.actions.size(0);
    if (!samples.window.lengths.defined()) ANET_SYSTEM_ERROR("Skip learner requires replay window lengths.");
    // 通常の n-step と、同じサンプル起点から抽選した k-step 窓の R・k・終端を並べ、同じ target 規則を適用する。
    auto window_obs = sample_perception_ ? sample_perception_->Forward(samples.window.next_obs) : samples.window.next_obs;
    const bool target_mode = config_.munchausen.enabled
        && config_.munchausen.log_policy_mode == MunchausenValues::kLogPolicyTarget;
    if (target_mode) {
        // 連結後の総数が合っていても、次と窓終端の境界がずれていれば同じ遷移にならない。
        GetMunchausenGroupCount(batch, true);
        ValidateMunchausenObservations(next_obs, batch, obs.device());
        ValidateMunchausenObservations(window_obs, batch, obs.device());
    }
    auto combined = samples;
    combined.actions = torch::cat({samples.actions, samples.actions});
    combined.target_returns = torch::cat({samples.target_returns, samples.window.returns});
    combined.n_steps = torch::cat({samples.n_steps, samples.window.lengths});
    combined.next_state.terminals = torch::cat({samples.next_state.terminals, samples.window.terminals});
    anet::TensorDict endpoints;
    for (const auto& [key, value] : next_obs) endpoints.Set(key, torch::cat({value, window_obs.At(key)}));
    // target 方式は現在を含めた表を最終評価で渡す。それ以外は次・窓終端の対応が必要。
    std::optional<anet::nn::NetworkForwardRowMapping> mapping;
    if (!target_mode) {
        mapping.emplace(torch::arange(batch, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU)).repeat({2}),
            batch, endpoints.device());
    }
    const TargetEvaluation paired{
        .diagnostic = evaluation.diagnostic,
        .has_window = true,
        .info = evaluation.info.WithRowMapping(std::move(mapping)),
        .forwards = evaluation.forwards, .target_capture = evaluation.target_capture,
        .current_taus = evaluation.current_taus, .target_taus = evaluation.target_taus};
    // currentはBのまま、終端を2Bで渡す。Munchausen target方式はcurrentを1回だけ含む3Bになる。
    auto targets = MakeTarget(combined, obs, endpoints, current_all, paired);
    if (evaluation.target_capture) {
        SetTargetCaptureSlice(batch, target_mode ? batch : 0);
    }
    targets.window = targets.primary.narrow(0, batch, batch);
    targets.primary = targets.primary.narrow(0, 0, batch);
    return targets;
}

SkipLearningResult Learner::ComputeSkipLoss(const ExperienceSamples& samples, const anet::TensorDict& input,
    const anet::TensorDict& primary, const torch::Tensor& target,
    const anet::nn::NetworkForwardCallInfo& info, const torch::Tensor& taus)
{
    if (!skip_current_forward_) return {};
    ANET_PROFILE_FUNC();
    // stop は公開特徴を detach、merge は同じ forward graph を通じて primary Body にも勾配を戻す。
    const auto skip_input = MakeSkipInput(input, primary, samples.actions, config_.skip.feature_gradient == LearnerConfig::kFeatureGradientStop);
    anet::TrainingModeGuard train(*model_.GetSkipOnlineNetwork(), true);
    const auto output = skip_current_forward_->Forward(skip_input, info);
    const auto values = ReadSkipValues(output, primary, samples.actions, model_.GetSkipConfig());
    const bool distributed = values.Contains("q_dist");
    const auto all = values.At(distributed ? "q_dist" : "q");
    // 実際に抽選した窓長 k の Q だけを窓の target に回帰する。
    const auto lengths = samples.window.lengths.to(torch::kInt64) - 1;
    const auto selected = GatherSelectedActionValues(all, lengths);
    const auto error = ComputeElementError(selected, target, taus, {});
    const auto count = GetPrimaryRowCount(samples);
    auto weighted = SelectPrimaryRows(config_.per.enabled ? error.loss * samples.is_weights : error.loss, count);
    if (config_.skip.sample_weight == LearnerConfig::kSampleWeightKmax) {
        const auto maximum = SelectPrimaryRows(samples.window.max_lengths, count).to(torch::kFloat32);
        weighted = weighted * (maximum / maximum.mean());
    }
    return {.loss = count == samples.actions.size(0) ? weighted.mean() : weighted.sum() / samples.actions.size(0),
        .td = error.td, .k_mean = SelectPrimaryRows(samples.window.lengths, count).to(torch::kFloat32).mean(),
        .kmax_mean = SelectPrimaryRows(samples.window.max_lengths, count).to(torch::kFloat32).mean(),
        .diagnostic_loss = weighted.detach().mean()};
}

torch::Tensor Learner::CombinePriorityErrors(const torch::Tensor& primary, const SkipLearningResult& skip) const
{
    // lambda > 0 のときだけ、primary の絶対 TD に skip の絶対 TD を足して PER へ返す。
    return skip.td.defined() && config_.skip.priority_lambda > 0.0f
        ? primary.abs() + config_.skip.priority_lambda * skip.td.abs() : primary;
}

ElementError Learner::ComputeElementError(const torch::Tensor& current,
    const torch::Tensor& target, const torch::Tensor& taus, const ElementErrorRequest& request,
    const torch::Tensor& current_mean) const
{
    ElementError result{ .td = current - target };
    if (!request.loss) return result;
    ANET_PROFILE_SCOPE(element_loss);
    // clipは損失にのみ適用し、観測TDとPERの符号付き残差を保持する。
    const auto residual = config_.use_td_clip
        ? result.td.clamp(-config_.td_clip_value, config_.td_clip_value) : result.td;
    result.loss = torch::nn::functional::smooth_l1_loss(residual, torch::zeros_like(residual),
        torch::nn::functional::SmoothL1LossFuncOptions().reduction(torch::kNone));
    return result;
}

LearningTargets QuantileLearnerBase::MakeTarget(
    const ExperienceSamples& samples, const anet::TensorDict& obs,
    const anet::TensorDict& next_obs, const torch::Tensor& current_all,
    const TargetEvaluation& evaluation)
{
    if (config_.munchausen.enabled) return MakeMunchausenTarget(samples, obs, next_obs, current_all, evaluation);
    torch::NoGradGuard guard;
    // hard targetは行動選択後にtarget tausを生成する。IQNのRNG消費順序を保持する。
    ANET_PROFILE_SCOPE(select_target_action);
    const auto actions = SelectHardTargetAction(next_obs, evaluation)->GetAction(device_);
    ANET_PROFILE_SCOPE_NEXT(forward_target);
    auto input = next_obs;
    if (UsesIqnTaus()) input.Set(kKey_Taus, evaluation.target_taus(samples.actions.size(0)));
    const auto output = evaluation.forwards->target->Forward(input, evaluation.info, evaluation.target_capture);
    const auto next_dist = GatherActionQuantiles(output.At(HeadFactoryBase::kQDistOutputKey), actions);
    const auto bootstrap = ZeroEmptyRows(config_.use_tbo ? TransformHInv(next_dist) : next_dist, ReadActionMaskForBatch(next_obs));
    return MakeExtrinsicTarget(samples, obs, evaluation, HeadFactoryBase::kQDistOutputKey, bootstrap);
}

ElementError QuantileLearnerBase::ComputeElementError(const torch::Tensor& current,
    const torch::Tensor& target, const torch::Tensor& taus, const ElementErrorRequest& request,
    const torch::Tensor& current_mean) const
{
    ElementError result;
    if (request.td) result.td = (current_mean.defined() ? current_mean : current.mean(1)) - target.mean(1).detach();
    if (!request.loss) return result;
    // TDのみの観測では全quantileペアを生成しない。IQNの補助統計は学習側だけが要求する。
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        const auto error = ComputeIqnQuantileHuberLoss(current, target, taus, config_.quantile_huber_kappa, request.auxiliary);
        result.loss = error.element_loss;
        result.pair_abs_td = error.pair_abs_td;
        result.cancellation_ratio = error.cancellation_ratio;
    } else {
        result.loss = ComputeQuantileHuberLoss(current, target, taus);
    }
    return result;
}

LearningTargets Learner::MakeTarget(
    const ExperienceSamples& samples, const anet::TensorDict& obs,
    const anet::TensorDict& next_obs, const torch::Tensor& q_all,
    const TargetEvaluation& evaluation)
{
    const int64_t B = samples.actions.size(0);
    const int A = n_actions_;
    torch::Tensor max_next_q;
    if (config_.munchausen.enabled) {
        torch::NoGradGuard no_grad;
        const auto values = ForwardMunchausenValues(samples, obs, next_obs,
            anet::TensorDict(HeadFactoryBase::kQOutputKey, q_all.detach()), evaluation,
            {HeadFactoryBase::kQOutputKey}, false, "Munchausen").front();

        ANET_PROFILE_SCOPE(munchausen_target);
        const auto current_q = config_.use_tbo ? TransformHInv(values.current_values.to(torch::kFloat32)) : values.current_values.to(torch::kFloat32);
        const auto next_q = config_.use_tbo ? TransformHInv(values.next_values.to(torch::kFloat32)) : values.next_values.to(torch::kFloat32);
        const auto terms = MakeMunchausenTargetTerms(current_q, next_q, next_q, samples.actions, munchausen_values_, !evaluation.diagnostic, GetPrimaryRowCount(samples),
            ReadActionMaskForBatch(obs, samples.actions.size(0)), ReadActionMaskForBatch(next_obs));
        max_next_q = (terms.next_policy * (next_q - terms.next_scaled_log_policy)).sum(1);
        return MakeExtrinsicTarget(samples, obs, evaluation, HeadFactoryBase::kQOutputKey, max_next_q,
            terms.bonus, terms.diagnostics, values.current_values);
    } else {
        torch::NoGradGuard no_grad;

        const auto next_actions = SelectHardTargetAction(next_obs, evaluation)->GetAction(device_);

        // 選んだ行動の価値を TargetNet で評価する (価値評価は常に TargetNet)
        auto next_q_out = (evaluation.forwards->target->Forward(next_obs, evaluation.info, evaluation.target_capture));
        auto next_q_target = next_q_out.At("q"); // (B, A)
        ANET_ASSERT_SHAPE(next_q_target, { B, A });

        max_next_q = ZeroEmptyRows(GatherSelectedActionValues(next_q_target, next_actions), ReadActionMaskForBatch(next_obs));
    }
    ANET_ASSERT_SHAPE(max_next_q, { B });
    ANET_ASSERT_DTYPE(max_next_q, torch::kFloat32);

    // ------------------------------------------------------------
    // TD target & TD Error
    // ------------------------------------------------------------
    const auto bootstrap = config_.use_tbo ? TransformHInv(max_next_q.detach()) : max_next_q.detach();
    return MakeExtrinsicTarget(samples, obs, evaluation, HeadFactoryBase::kQOutputKey, bootstrap);
}

std::vector<float> Learner::ComponentGammas() const
{
    if (!config_.intrinsic.decomposed) return {gamma_.Value()};
    return {gamma_.Value(), intrinsic_gamma_.Value()};
}

anet::rl::BatchUpdateResultList Learner::UpdateFromBatch(const StepCounts& counts, const BatchExperience& experiences, float beta)
{
    // βは取り込みの入口で評価した今回の値を受け取る。診断用にも最後の値を保持する。
    intrinsic_beta_ = beta;
    return UpdateFromBatch(counts, experiences);
}

std::pair<const std::string&, const std::string&> Learner::GetDecomposedTargetKeys() const
{
    return {DecomposedHeadFactory::kExtrinsicQOutputKey, DecomposedHeadFactory::kIntrinsicQOutputKey};
}

torch::Tensor Learner::ComputeTargetActionMean(const torch::Tensor& values) const
{
    return values;
}

torch::Tensor Learner::ComputeMunchausenTargetScores(const torch::Tensor& values,
    const std::optional<RiskScoreSpec>&) const
{
    return values;
}

std::pair<torch::Tensor, torch::Tensor> Learner::ReadExtrinsicBootstrapValues(
    const DQNActionInfo& selection, const std::string& key) const
{
    return {selection.forward_output.At(key), {}};
}

LearningTargets Learner::MakeDecomposedTargets(const ExperienceSamples& samples, const anet::TensorDict& obs,
    const anet::TensorDict& next_obs, const CurrentForwardResult& current, const TargetEvaluation& evaluation)
{
    torch::NoGradGuard guard;
    ANET_PROFILE_FUNC();
    const int64_t batch = samples.actions.size(0);
    const auto [external_key, internal_key] = GetDecomposedTargetKeys();
    const bool iqn = UsesIqnTaus();
    const auto real = [&](const torch::Tensor& value) {
        return config_.use_tbo ? TransformHInv(value.to(torch::kFloat32)) : value.to(torch::kFloat32);
    };
    const auto gather = [&](const torch::Tensor& value, const torch::Tensor& action) {
        return GatherSelectedActionValues(value, action);
    };
    torch::Tensor external_bootstrap, internal_bootstrap, bonus, diagnostics, policy_current, intrinsic_current;
    if (config_.munchausen.enabled) {
        const auto values = ForwardMunchausenValues(samples, obs, next_obs, current.output, evaluation,
            {external_key, internal_key}, iqn, "Decomposed Munchausen");
        const auto external_current_real = real(values[0].current_values);
        const auto internal_current_real = real(values[1].current_values);
        const auto external_next_real = real(values[0].next_values);
        const auto internal_next_real = real(values[1].next_values);
        const auto score = [&](const torch::Tensor& value) {
            return ComputeMunchausenTargetScores(value, target_policy_->GetRiskScoreSpec());
        };
        const auto combined_current = external_current_real + intrinsic_beta_ * internal_current_real;
        const auto combined_next = external_next_real + intrinsic_beta_ * internal_next_real;
        const auto combined_terms = MakeMunchausenTargetTerms(score(combined_current), score(combined_next),
            ComputeTargetActionMean(combined_next), samples.actions, munchausen_values_,
            !evaluation.diagnostic, GetPrimaryRowCount(samples),
                ReadActionMaskForBatch(obs, samples.actions.size(0)), ReadActionMaskForBatch(next_obs));
        const auto external_terms = config_.intrinsic.extrinsic_bootstrap_mode == LearnerConfig::kBootstrapExtrinsic
            ? MakeMunchausenTargetTerms(score(external_current_real), score(external_next_real),
                ComputeTargetActionMean(external_next_real), samples.actions, munchausen_values_,
                !evaluation.diagnostic, GetPrimaryRowCount(samples),
                    ReadActionMaskForBatch(obs, samples.actions.size(0)), ReadActionMaskForBatch(next_obs))
            : combined_terms;
        const bool has_distribution = external_next_real.dim() == 3;
        const auto external_policy = has_distribution ? external_terms.next_policy.unsqueeze(2) : external_terms.next_policy;
        const auto internal_policy = has_distribution ? combined_terms.next_policy.unsqueeze(2) : combined_terms.next_policy;
        const auto entropy = has_distribution ? external_terms.next_scaled_log_policy.unsqueeze(2) : external_terms.next_scaled_log_policy;
        external_bootstrap = (external_policy * (external_next_real - entropy)).sum(1);
        internal_bootstrap = (internal_policy * internal_next_real).sum(1);
        policy_current = values[0].current_values;
        intrinsic_current = values[1].current_values;
        bonus = external_terms.bonus;
        diagnostics = external_terms.diagnostics;
    } else {
        const auto action_info = SelectHardTargetAction(next_obs, evaluation, intrinsic_beta_);
        const auto action = action_info->GetAction(device_);
        auto external_action = action;
        if (config_.intrinsic.extrinsic_bootstrap_mode == LearnerConfig::kBootstrapExtrinsic) {
            const auto [values, distribution] = ReadExtrinsicBootstrapValues(*action_info, external_key);
            // 同じτとforwardへ方策を当て、探索を除く。Thompsonも抽選済みτを使い直す。
            external_action = target_policy_->SelectFromValues(values, distribution, GetRandomGenerator(),
                /*greedy_only=*/true, action_info->selection_taus, ReadActionMaskForBatch(next_obs));
        }
        auto input = next_obs;
        if (iqn) input.Set(anet::rl::dqn::kKey_Taus, evaluation.target_taus(batch));
        const auto target = evaluation.forwards->target->Forward(input, evaluation.info, evaluation.target_capture);
        const auto legal = ReadActionMaskForBatch(next_obs);
        external_bootstrap = ZeroEmptyRows(real(gather(target.At(external_key), external_action)), legal);
        internal_bootstrap = ZeroEmptyRows(real(gather(target.At(internal_key), action)), legal);
    }
    auto component = samples;
    component.target_returns = samples.target_returns.select(1, 0);
    auto targets = MakeExtrinsicTarget(component, obs, evaluation, external_key, external_bootstrap, bonus, diagnostics, policy_current, intrinsic_current);
    component.target_returns = samples.target_returns.select(1, 1);
    if (config_.intrinsic.terminal_mode == LearnerConfig::kTerminalNonEpisodic)
        component.next_state.terminals = samples.next_state.terminals & samples.next_state.truncated;
    targets.intrinsic = MakeBellmanTarget(component, internal_bootstrap, {}, ComponentGammas()[1]);
    return targets;
}

std::shared_ptr<anet::rl::dqn::BatchUpdateResult>
Learner::UpdateFromSamples(const anet::rl::ExperienceSamples& samples)
{
    ANET_PROFILE_FUNC();
    const int B = config_.replay_batch_size;
    const torch::ScalarType amp_dtype = config_.use_amp_bf16 ? torch::kBFloat16 : torch::kHalf;

    // ReplayBuffer の batch 契約は、直接この更新を呼ぶ経路でも検査する。
    ANET_ASSERT_SHAPE(samples.actions, { B });
    if (config_.intrinsic.decomposed) ANET_ASSERT_SHAPE(samples.target_returns, {B, 2});
    else ANET_ASSERT_SHAPE(samples.target_returns, { B });
    ANET_ASSERT_SHAPE(samples.next_state.terminals, { B });
    //ANET_LOG_DEBUG("obs=" << samples.obs.ToString());

    ANET_PROFILE_SCOPE(normalize);
    auto norm_samples = MakeSamplePerception(samples);
    const auto& obs = norm_samples.obs;
    const auto& next_obs = norm_samples.next_obs;
    ANET_ASSERT_NAN(obs);
    ANET_ASSERT_NAN(next_obs);
    ANET_PROFILE_SCOPE_END(normalize);

    torch::Tensor loss;
    torch::Tensor weighted_element_loss;
    torch::Tensor td_error;
    torch::Tensor iqn_diagnostics;
    torch::Tensor upper_tail_std;
    torch::Tensor munchausen_diagnostics;
    QuantileMetrics metrics;
    SkipLearningResult skip_result;
    torch::Tensor extrinsic_loss, intrinsic_loss, head_values;
    torch::Tensor lower_bound_loss, lower_bound_active, diagnostic_external, diagnostic_internal;
    torch::Tensor top_metrics;
    torch::Tensor replay_sail_metrics;
    StateValueLoss value_loss;
    const int64_t primary_count = GetPrimaryRowCount(samples);
    {
        // current の forward から PER の重み付けと平均までを同じ AMP 範囲に置く。
        anet::Autocast amp_guard(device_, config_.use_amp, amp_dtype);
        ANET_PROFILE_SCOPE(forward_current);
        const auto forward_info = MakeCurrentForwardInfo();
        auto current = ForwardCurrent(samples, obs, forward_info);
        if (const auto& networks = model_.GetStateValueNetworks(); networks.value) {
            ANET_PROFILE_SCOPE(state_value_forward);
            const auto& settings = config_.state_value;
            const auto input = networks.MakeInput(current.input, current.output, primary_count,
                settings.feature_gradient == LearnerConfig::kFeatureGradientStop);
            anet::TrainingModeGuard train(*networks.value, true);
            const auto prediction = networks.value->Forward(input).At(StateValueHeadFactory::kOutputKey);
            value_loss = ComputeStateValueLoss(prediction.squeeze(1).to(torch::kFloat32),
                SelectPrimaryRows(samples.info.At(kStateValueReturn), primary_count),
                SelectPrimaryRows(samples.info.At(kStateValueKnown), primary_count),
                config_.per.enabled ? SelectPrimaryRows(samples.is_weights, primary_count) : torch::Tensor(),
                settings.reward_scale);
        }
        metrics = current.metrics;
        upper_tail_std = SelectPrimaryRows(current.upper_tail_std, primary_count);
        if (config_.intrinsic.decomposed) {
            const auto gather = [&](const torch::Tensor& values) {
                return GatherSelectedActionValues(values, samples.actions);
            };
            const bool distribution = config_.quantile_mode != ActionPolicyConfig::kQuantileModeNone;
            current.action_values = gather(current.output.At(distribution ? DecomposedHeadFactory::kExtrinsicQDistOutputKey : DecomposedHeadFactory::kExtrinsicQOutputKey));
            current.intrinsic_action_values = gather(current.output.At(distribution ? DecomposedHeadFactory::kIntrinsicQDistOutputKey : DecomposedHeadFactory::kIntrinsicQOutputKey));
            current.current_mean = distribution ? current.action_values.mean(1) : current.action_values;
            const auto internal_mean = distribution ? current.intrinsic_action_values.mean(1) : current.intrinsic_action_values;
            // 表示するHead平均は出力空間のまま、割合だけは分位点ごとに逆変換した実空間で作る。
            const auto external_real = config_.use_tbo ? TransformHInv(current.action_values.detach()) : current.action_values.detach();
            const auto internal_real = config_.use_tbo ? TransformHInv(current.intrinsic_action_values.detach()) : current.intrinsic_action_values.detach();
            const auto external_real_mean = distribution ? external_real.mean(1) : external_real;
            const auto internal_real_mean = distribution ? internal_real.mean(1) : internal_real;
            const auto weighted_internal = intrinsic_beta_ * internal_real_mean;
            const auto denominator = external_real_mean.abs() + weighted_internal.abs();
            head_values = torch::stack({SelectPrimaryRows(current.current_mean.detach(), primary_count).mean(), SelectPrimaryRows(internal_mean.detach(), primary_count).mean(),
                SelectPrimaryRows(torch::where(denominator > 0, weighted_internal.abs() / denominator.clamp_min(std::numeric_limits<float>::min()), torch::zeros_like(denominator)), primary_count).mean()});
        }
        ANET_PROFILE_SCOPE_END(forward_current);

        const auto evaluation = MakeTargetEvaluation(false);
        auto targets = config_.intrinsic.decomposed ? MakeDecomposedTargets(samples, obs, next_obs, current, evaluation)
            : MakeLearningTargets(samples, obs, next_obs, current.all_values, evaluation);
        munchausen_diagnostics = targets.diagnostics;
        replay_sail_metrics = targets.replay_sail_metrics;
        // primary と同じ batch から窓の skip loss を計算し、後段で一度だけ最適化する。
        skip_result = ComputeSkipLoss(samples, current.input, current.output, targets.window, forward_info, current.taus);

        ANET_PROFILE_SCOPE(loss);
        const auto error = ComputeElementError(current.action_values, targets.primary,
            current.taus, current.error_request, current.current_mean);
        td_error = error.td;
        ANET_ASSERT_SHAPE(td_error, { B });
        ANET_ASSERT_DTYPE(td_error, torch::kFloat32);
        ANET_ASSERT_NAN(td_error);
        auto element_loss = error.loss;
        const auto upper_count = B - primary_count;
        if (upper_count > 0) {
            const auto ordinary = element_loss.narrow(0, 0, primary_count);
            auto upper = element_loss.narrow(0, primary_count, upper_count);
            if (config_.top_episode.td.mode == LearnerConfig::kTopEpisodeNone) upper = torch::zeros_like(upper);
            if (config_.top_episode.lower_bound.enabled) {
                auto returns = samples.info.At(kEpisodeDiscountedReturnKey).narrow(0, primary_count, upper_count);
                if (config_.use_tbo) returns = TransformH(returns);
                const auto values = current.action_values.narrow(0, primary_count, upper_count);
                const double kappa = values.dim() == 2 ? config_.quantile_huber_kappa : 1.0;
                const auto [bounds, active] = ComputeTopEpisodeLowerBound(values, returns, kappa);
                lower_bound_loss = bounds.detach().mean();
                lower_bound_active = active.to(torch::kFloat32).mean();
                const auto weighted_bound = top_episode_weight_->Value() * bounds;
                upper = upper + weighted_bound;
            }
            // 通常の行動選択値を使い、margin の勾配だけ外的の Head に限定する。
            auto scores = current.output.At(HeadFactoryBase::kQOutputKey).narrow(0, primary_count, upper_count);
            if (margin_weight_ && config_.intrinsic.decomposed) {
                const auto [external_key, internal_key] = GetDecomposedTargetKeys();
                const auto external = current.output.At(external_key).narrow(0, primary_count, upper_count);
                const auto internal = current.output.At(internal_key).narrow(0, primary_count, upper_count);
                scores = DecomposedValueCombiner::ComputeMarginScores(external, internal, intrinsic_beta_, config_.use_tbo, config_.tbo_epsilon);
            }
            auto legal = ReadActionMaskForBatch(obs);
            if (legal.defined()) legal = legal.narrow(0, primary_count, upper_count);
            const auto [margins, match] = ComputeTopEpisodeMargin(scores, samples.actions.narrow(0, primary_count, upper_count),
                config_.top_episode.margin.width, legal);
            const auto nan = torch::full({}, std::numeric_limits<float>::quiet_NaN(), scores.options());
            auto margin_loss = nan;
            auto margin_active = nan;
            if (margin_weight_) {
                upper = upper + margin_weight_->Value() * margins;
                margin_loss = margins.detach().mean();
                margin_active = margins.detach().gt(0).to(torch::kFloat32).mean();
            }
            element_loss = torch::cat({ordinary, upper});
            using Metric = TopEpisodeUpdateMetric;
            top_metrics = StackDiagnosticValues<Metric::Count, Metric::LowerBoundLoss, Metric::LowerBoundActive,
                Metric::SailBonus, Metric::SailActive, Metric::ActionMatch, Metric::MarginLoss, Metric::MarginActive>(
                lower_bound_loss.defined() ? lower_bound_loss : nan, lower_bound_active.defined() ? lower_bound_active : nan,
                targets.sail_bonus.defined() ? targets.sail_bonus : nan, targets.sail_active.defined() ? targets.sail_active : nan,
                match.to(torch::kFloat32).mean(), margin_loss, margin_active);
        }
        if (config_.intrinsic.decomposed) {
            const auto internal = ComputeElementError(current.intrinsic_action_values, targets.intrinsic, current.taus, current.error_request);
            const auto weights = config_.per.enabled ? samples.is_weights : torch::ones_like(element_loss);
            const auto external_weighted = element_loss * weights;
            const auto internal_primary = SelectPrimaryRows(internal.loss, primary_count);
            const auto internal_weighted = internal_primary * SelectPrimaryRows(weights, primary_count);
            extrinsic_loss = external_weighted.mean();
            intrinsic_loss = internal_weighted.sum() / B;
            diagnostic_external = SelectPrimaryRows(external_weighted.detach(), primary_count).mean();
            diagnostic_internal = internal_weighted.detach().mean();
            const auto internal_rows = upper_count ? torch::cat({internal_primary, torch::zeros_like(element_loss.narrow(0, primary_count, upper_count))}) : internal.loss;
            element_loss = element_loss + config_.intrinsic.loss_weight * internal_rows;
            td_error = td_error.abs() + config_.intrinsic.priority_lambda * internal.td.abs();
        }
        ANET_LOG_DEBUG("element_loss=" << anet::ToString(element_loss));
        ANET_ASSERT_SHAPE(element_loss, { B });
        ANET_ASSERT_NAN(element_loss);

        iqn_diagnostics = MakeUpdateDiagnostics(samples, current, targets.primary, error);
        // PER 無効時は重みの Tensor を確保せず、要素 loss をそのまま平均する。
        if (config_.per.enabled) {
            const auto& weights = samples.is_weights;
            ANET_LOG_DEBUG("weights=" << anet::ToString(weights));
            ANET_ASSERT_SHAPE(weights, { B });
            ANET_ASSERT_NAN(weights);
            weighted_element_loss = element_loss * weights;
        } else {
            weighted_element_loss = element_loss;
        }
        loss = weighted_element_loss.mean();
        ANET_ASSERT_SHAPE(loss, {});
#if ANET_ENABLE_TENSOR_NAN_CHECK
        // 通常の NaN と Inf の検査は同期 2 回。V 有効時は有限性を 1 回で判定し、
        // BF16 でも残りの 1 回を更新前の全勾配の検査に使う。
        if (state_value_optimizer_) {
            if (!torch::isfinite(loss).item<bool>())
                ANET_SYSTEM_ERROR("Invalid DQN loss=" << loss << "; expected a finite scalar before backward.");
        } else {
            ANET_ASSERT_NAN(loss);
        }
#endif
    }

    // backward 前の誤差で優先度を準備し、optimizer の完了後に反映する。
    ANET_PROFILE_SCOPE(prepare_per);
    auto per_pending = PreparePerPriorityUpdate(samples, CombinePriorityErrors(td_error, skip_result),
        iqn_diagnostics, upper_tail_std, munchausen_diagnostics);
    ANET_PROFILE_SCOPE_NEXT(optimize);
    // split の共有部も一度だけ数える。optimizer ごとの変化は足さず、全更新を挟む。
    const auto requested = q_update_demand_.MakeRequest(learn_step_);
    const bool measure = requested[QUpdateMetric::Norm] || requested[QUpdateMetric::Ratio];
    std::vector<torch::Tensor> before;
    if (measure) {
        ANET_PROFILE_SCOPE(q_snapshot);
        RECORD_FUNCTION("Learner::UpdateFromSamples.q_snapshot", std::vector<c10::IValue>());
        for (const auto& p : model_.GetOnlineParameters()) before.push_back(p.detach().clone());
    }
    auto primary_loss = intrinsic_optimizer_ ? extrinsic_loss : loss;
    if (state_value_optimizer_) {
        ANET_PROFILE_SCOPE(state_value_backward);
        state_value_optimizer_->zero_grad();
        const auto weighted = config_.state_value.loss_weight * value_loss.weighted;
        // split でも外的側だけに足す。PER と勾配の雑音には従来の誤差を渡す。
        if (config_.state_value.feature_gradient == LearnerConfig::kFeatureGradientStop) weighted.backward();
        else primary_loss = primary_loss + weighted;
    }
    auto opt_result = Optimize(primary_loss, weighted_element_loss, skip_result.loss, intrinsic_loss);
    if (state_value_optimizer_) {
        ANET_PROFILE_SCOPE(state_value_step);
        state_value_optimizer_->step();
    }
    torch::Tensor q_update;
    if (measure) {
        ANET_PROFILE_SCOPE(q_delta);
        RECORD_FUNCTION("Learner::UpdateFromSamples.q_delta", std::vector<c10::IValue>());
        // 差や二乗が float の範囲を超えても、比は有限になり得る。読み戻しは GetScalar にまとめる。
        const auto after = model_.GetOnlineParameters();
        std::vector<torch::Tensor> squares;
        squares.reserve(before.size());
        for (size_t i = 0; i < before.size(); ++i) {
            const auto original = before[i].to(torch::kDouble);
            const auto delta = after[i].detach().to(torch::kDouble) - original;
            squares.push_back(torch::stack({delta.square().sum(), original.square().sum()}));
        }
        const auto norms = torch::stack(squares).sum(0).sqrt();
        const auto missing = torch::full_like(norms[0], std::numeric_limits<double>::quiet_NaN());
        q_update = torch::stack({requested[QUpdateMetric::Norm] ? norms[0] : missing,
            requested[QUpdateMetric::Ratio] ? norms[0] / norms[1] : missing}).to(torch::kFloat32);
    }
    if (config_.intrinsic.decomposed) {
        // 更新後の診断の読出しへ、device上の値をひとまとめで渡す。
        const auto nan = torch::full({}, std::numeric_limits<float>::quiet_NaN(), head_values.options());
        decomposition_metrics_ = StackDiagnosticValues<ValueDecompositionMetric::Count,
            ValueDecompositionMetric::ExtrinsicLoss, ValueDecompositionMetric::IntrinsicLoss,
            ValueDecompositionMetric::ExtrinsicQSaMean, ValueDecompositionMetric::IntrinsicQSaMean,
            ValueDecompositionMetric::ExtrinsicHeadGradNorm, ValueDecompositionMetric::IntrinsicHeadGradNorm,
            ValueDecompositionMetric::ExtrinsicGradNorm, ValueDecompositionMetric::IntrinsicGradNorm,
            ValueDecompositionMetric::IntrinsicQShare>(
            diagnostic_external, diagnostic_internal, head_values[0], head_values[1],
            opt_result.extrinsic_head_grad_norm, opt_result.intrinsic_head_grad_norm,
            intrinsic_optimizer_ ? opt_result.grad_norm_tensor : nan,
            intrinsic_optimizer_ ? opt_result.intrinsic_grad_norm : nan, head_values[2]);
        decomposition_metrics_cpu_ = torch::Tensor();
    }
    ANET_PROFILE_SCOPE_NEXT(update_per);
    auto per_result = ApplyPerPriorityUpdate(std::move(per_pending));
    ANET_PROFILE_SCOPE_NEXT(make_result);
    const auto diagnostic_loss = primary_count == B ? loss : SelectPrimaryRows(weighted_element_loss.detach(), primary_count).mean();
    skip_result.td = SelectPrimaryRows(skip_result.td, primary_count);
    if (skip_result.diagnostic_loss.defined()) skip_result.loss = skip_result.diagnostic_loss;
    auto result = MakeBatchUpdateResult(diagnostic_loss, SelectPrimaryRows(td_error, primary_count), opt_result,
        SelectPrimaryRows(metrics.max_q, primary_count), SelectPrimaryRows(metrics.q_sa, primary_count), per_result,
        metrics.q_std, metrics.q_gap, metrics.q_gap_rel, skip_result);
    if (obs.Contains(ObsKeys::kActionMask)) {
        // 目標で 0 とした空行は診断の母集団から外す。抽出は購読時の CPU 転送まで遅らせる。
        result->max_q_valid = SelectPrimaryRows(ReadActionMaskForBatch(obs), primary_count).any(1);
    }
    result->top_episode_metrics = top_metrics;
    result->q_update_metrics = std::move(q_update);
    result->replay_sail_metrics = replay_sail_metrics;
    if (state_value_optimizer_) {
        using M = StateValueMetric;
        result->state_value_metrics = StackDiagnosticValues<M::Count, M::Loss, M::Known, M::Mean,
            M::TargetMean, M::ExplainedVariance, M::GradNorm>(value_loss.loss, value_loss.known,
            value_loss.mean, value_loss.target_mean, value_loss.explained_variance, opt_result.state_value_grad_norm);
    }
    return result;
}

CurrentForwardResult Learner::ForwardCurrent(const ExperienceSamples& samples,
    const anet::TensorDict& obs, const anet::nn::NetworkForwardCallInfo& info)
{
    ANET_PROFILE_FUNC();
    const int B = config_.replay_batch_size;
    const int A = n_actions_;
    auto output = model_.ForwardOnlineWithTrain(obs, *current_forward_, info, OnlineBranchCapture());
    AddCombinedActionValues(output);
    const auto q_all = output.At(HeadFactoryBase::kQOutputKey);
    ANET_ASSERT_SHAPE(q_all, { B, A });
    ANET_ASSERT_DTYPE(samples.actions, torch::kInt64);
    const auto q_sa = GatherSelectedActionValues(q_all, samples.actions);
    ANET_ASSERT_SHAPE(q_sa, { B });
    ANET_ASSERT_DTYPE(q_sa, torch::kFloat32);

    // 最大 Q と top-1/top-2 の差は、学習グラフから切り離して集約する。
    const auto count = GetPrimaryRowCount(samples);
    const auto q_metrics = SelectPrimaryRows(q_all.detach(), count);
    const auto legal = SelectPrimaryRows(ReadActionMaskForBatch(obs), count);
    QuantileMetrics metrics{ .q_sa = SelectPrimaryRows(q_sa.detach(), count), .max_q = ComputeLegalMax(q_metrics, legal) };
    SetActionGap(metrics, q_metrics, legal);
    return CurrentForwardResult{
        .input = obs, .output = std::move(output), .all_values = q_all, .action_values = q_sa,
        .metrics = std::move(metrics)
    };
}

torch::Tensor Learner::MakeUpdateDiagnostics(const ExperienceSamples&,
    const CurrentForwardResult&, const torch::Tensor&, const ElementError&) const
{
    // 診断を持たない分布は未定義のまま返し、readback の有無を保つ。
    return {};
}


// ======================================================
// QRLearner
// ======================================================

QRLearner::QRLearner(const LearnerConfig& config, NetworkModel& model, const LearnerPerceptionSetup* perception_setup,
    const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec, torch::Device device, seed_t replay_seed, seed_t agent_seed,
    std::shared_ptr<ActionPolicy> target_policy, const LearnerForwardResources& forward_resources,
    std::optional<anet::seed_t> target_seed,
    std::shared_ptr<const anet::nn::NetworkForwardConfig> noisy_probe_config)
    : QuantileLearnerBase(config, model, batch_env_spec, env_spec, std::move(device), replay_seed, agent_seed,
        std::move(target_policy), forward_resources, target_seed, std::move(noisy_probe_config))
{
    SetupReplayBuffer(batch_env_spec, env_spec, replay_seed, perception_setup);
    SetupOptimizer();

    // tau_iの事前計算
    const int N = config_.num_quantiles;
    tau_i_ = torch::arange(0.5f / N, 1.0f, 1.0f / N, device).view({ 1, N, 1 });
    ANET_ASSERT_SHAPE(tau_i_, { 1, N, 1 });
}

ElementError QRLearner::ComputeElementError(const torch::Tensor& current,
    const torch::Tensor& target, const torch::Tensor&, const ElementErrorRequest& request,
    const torch::Tensor& current_mean) const
{
    // QRの固定分位点はLearnerが所有し、学習・診断の両経路で共有する。
    return QuantileLearnerBase::ComputeElementError(current, target, tau_i_, request, current_mean);
}


// ======================================================
// IQNLearner
// ======================================================

IQNLearner::IQNLearner(const LearnerConfig& config, NetworkModel& model, const LearnerPerceptionSetup* perception_setup,
    const BatchEnvSpec& batch_env_spec, const EnvSpec& env_spec, torch::Device device, seed_t replay_seed, seed_t agent_seed,
    std::shared_ptr<ActionPolicy> target_policy, const LearnerForwardResources& forward_resources,
    std::optional<anet::seed_t> target_seed,
    std::shared_ptr<const anet::nn::NetworkForwardConfig> noisy_probe_config)
    : QuantileLearnerBase(config, model, batch_env_spec, env_spec, std::move(device), replay_seed, agent_seed,
        std::move(target_policy), forward_resources, target_seed, std::move(noisy_probe_config))
{
    SetupReplayBuffer(batch_env_spec, env_spec, replay_seed, perception_setup);
    SetupOptimizer();
}

CurrentForwardResult IQNLearner::ForwardCurrent(const ExperienceSamples& samples,
    const anet::TensorDict& obs, const anet::nn::NetworkForwardCallInfo& info)
{
    const int B = config_.replay_batch_size;
    const int N = config_.iqn.current_taus.num_taus;
    ANET_PROFILE_SCOPE(generate_current_taus);
    // current の tau は forward より前に消費し、ReplayBuffer の観測は変えない。
    const auto current_taus = GenerateTaus(B, N, config_.iqn.current_taus.sample_mode, 0.0f, 1.0f, device_, *GetRandomGenerator());
    ANET_ASSERT_SHAPE(current_taus, { B, N });
    anet::TensorDict input = obs;
    input.Set(anet::rl::dqn::kKey_Taus, current_taus);
    ANET_PROFILE_SCOPE_END(generate_current_taus);
    return ForwardCurrentQuantiles(samples, input, info, current_taus);
}

torch::Tensor IQNLearner::MakeUpdateDiagnostics(const ExperienceSamples& samples,
    const CurrentForwardResult& current, const torch::Tensor& target_dist, const ElementError& error) const
{
    ANET_PROFILE_SCOPE(iqn_diagnostics);
    torch::NoGradGuard grad_guard;
    const int B = config_.replay_batch_size;
    const int N = config_.iqn.current_taus.num_taus;
    const int M = config_.iqn.target_taus.num_taus;
    const auto& current_dist = current.action_values;
    // current・target分布のMonte Carlo標準誤差をfloat32で求め、priorityを合成標準誤差で正規化する。
    const auto float_options = current_dist.options().dtype(torch::kFloat32);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    torch::Tensor current_scale = torch::full({ B }, nan, float_options);
    torch::Tensor target_scale = torch::full({ B }, nan, float_options);
    if (N >= 2) {
        current_scale = current_dist.detach().to(torch::kFloat32).std(/*dim=*/1, /*unbiased=*/true)
            / std::sqrt(static_cast<float>(N));
    }
    if (M >= 2) {
        target_scale = target_dist.detach().to(torch::kFloat32).std(/*dim=*/1, /*unbiased=*/true)
            / std::sqrt(static_cast<float>(M));
    }
    const auto priority_ratio = error.td.detach().to(torch::kFloat32).abs()
        / ((current_scale.square() + target_scale.square()).sqrt() + 1.0e-6f);

    // 初回priority由来の行だけを抽出し、対象行がない場合は初回系診断をNaNにする。
    auto initial_mask = torch::zeros(
        { B }, torch::TensorOptions().dtype(torch::kBool).device(device_));
    if (config_.per.enabled && samples.per_priority_sources.defined()) {
        // 旗は CPU で作り、CUDA では pinned から非同期に送る。同期コピーにすると、
        // ここで CPU がそれまでに積んだ forward の完了を待ち、後続の演算を積めなくなるため。
        const auto flags = MakeInitialPrioritySourceFlags(samples.per_priority_sources);
        initial_mask = device_.is_cuda()
            ? flags.pin_memory().to(device_, /*non_blocking=*/true)
            : flags.to(device_);
    }
    const auto initial_count = initial_mask.to(torch::kFloat32).sum();
    const auto masked_mean = [&](const torch::Tensor& values) {
        const auto value_sum = torch::where(initial_mask, values, torch::zeros_like(values)).sum();
        return torch::where(initial_count.gt(0.0f), value_sum / initial_count.clamp_min(1.0f),
            torch::full({}, nan, float_options));
    };

    const auto B_primary = GetPrimaryRowCount(samples);
    // 本体の抽選行の診断を、既存priority readbackへ同梱する固定長packにまとめる。
    return StackDiagnosticValues<IqnMetric::Count,
        IqnMetric::CurrentMcScale, IqnMetric::TargetMcScale, IqnMetric::PriorityMcRatio,
        IqnMetric::FirstPriorityMcRatio, IqnMetric::FirstPairAbsTd, IqnMetric::FirstCancellationRatio,
        IqnMetric::FirstQuantileLossNorm>(
        SelectPrimaryRows(current_scale, B_primary).mean(),
        SelectPrimaryRows(target_scale, B_primary).mean(),
        SelectPrimaryRows(priority_ratio, B_primary).mean(),
        masked_mean(priority_ratio),
        masked_mean(error.pair_abs_td),
        masked_mean(error.cancellation_ratio),
        masked_mean(error.loss.detach().to(torch::kFloat32) / static_cast<float>(N))
    ).detach();
}

std::optional<float> BatchUpdateResult::GetScalar(const std::string& key, int64_t index) const
{
    ANET_PROFILE_FUNC();
    // 名前の解析や固定のキー配列を使う群は、従来の順に先に引く。
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kTopEpisodeUpdateMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            if (!top_episode_metrics.defined()) return std::nullopt;
            if (!top_episode_metrics_cpu.defined()) top_episode_metrics_cpu = top_episode_metrics.cpu();
            return top_episode_metrics_cpu[static_cast<int64_t>(metric)].item<float>();
        })) return value;
    if (const auto value = GetAttentionEntropyScalar(key)) return value;
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kSailUpdateMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            if (!replay_sail_metrics.defined()) return std::nullopt;
            if (!replay_sail_metrics_cpu.defined()) {
                ANET_PROFILE_SCOPE_FULL(readback, "BatchUpdateResult::GetScalar.sail_readback");
                replay_sail_metrics_cpu = replay_sail_metrics.cpu();
            }
            return replay_sail_metrics_cpu[static_cast<int64_t>(metric)].item<float>();
        })) return value;
    if (const auto value = GetSkipScalar(key)) return value;
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kStateValueMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            if (!state_value_metrics.defined()) return std::nullopt;
            if (!state_value_metrics_cpu.defined()) {
                ANET_PROFILE_SCOPE_FULL(readback, "BatchUpdateResult::GetScalar.state_value_readback");
                state_value_metrics_cpu = state_value_metrics.cpu();
            }
            return state_value_metrics_cpu[static_cast<int64_t>(metric)].item<float>();
        })) return value;
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kQUpdateMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            if (!q_update_metrics.defined()) return std::nullopt;
            if (!q_update_metrics_cpu.defined()) {
                ANET_PROFILE_SCOPE_FULL(readback, "BatchUpdateResult::GetScalar.q_update_readback");
                q_update_metrics_cpu = q_update_metrics.cpu();
            }
            const auto v = q_update_metrics_cpu[static_cast<int64_t>(metric)].item<float>();
            return std::isfinite(v) ? v : std::numeric_limits<float>::quiet_NaN();
        })) return value;
    if (const auto value = GetGradientNoiseScalar(key)) return value;
    if (const auto value = GetNoisyScalar(key)) return value;
    if (const auto value = GetReplayFitScalar(key)) return value;
    if (const auto value = GetMunchausenScalar(key)) return value;
    if (const auto value = GetPolicyChurnScalar(key)) return value;
    if (const auto value = GetPlasticityScalar(key)) return value;

    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kIqnMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            return iqn_diagnostics.defined()
                ? std::optional<float>(iqn_diagnostics[static_cast<int64_t>(metric)].item<float>()) : std::nullopt;
        })) return value;

    // 固定名は1つの表に並べ、値の計算と遅延転送は当たった行だけで行う。
    struct ScalarReaderEntry {
        std::string_view key;
        std::optional<float> (*read)(const BatchUpdateResult&);
    };
    static constexpr std::array<ScalarReaderEntry, 36> kDirectScalarReaders{{
        { .key = "loss", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (!result.loss.defined()) return std::numeric_limits<float>::quiet_NaN();
            return result.loss.item<float>();
        } },
        { .key = "td_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (!result.td_error.defined()) return std::numeric_limits<float>::quiet_NaN();
            if (!result.td_error_abs_cpu.defined())
                result.td_error_abs_cpu = result.td_error.abs().cpu();
            return result.td_error_abs_cpu.mean().item<float>();
        } },
        { .key = "td_std", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (!result.td_error.defined()) return std::numeric_limits<float>::quiet_NaN();
            if (!result.td_error_abs_cpu.defined())
                result.td_error_abs_cpu = result.td_error.abs().cpu();
            return result.td_error_abs_cpu.std().item<float>();
        } },
        { .key = "grad_norm", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.grad_norm.has_value())
                return *result.grad_norm;
            if (result.grad_norm_tensor.defined())
                return result.grad_norm_tensor.item<float>();
            // 既知keyなのでnulloptではなくNaN。nulloptは購読側で未知key扱いになり、
            // 値未成立のupdateごとにWARNを出させてしまう。
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "grad_clip_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (!result.grad_norm_tensor.defined()) return std::numeric_limits<float>::quiet_NaN();
            return (result.grad_norm_tensor.item<float>() > result.grad_clip_tau) ? 1.0f : 0.0f;
        } },
        { .key = "q_max_max", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            result.TransQToCpu();
            return result.max_q_cpu.defined() ? std::optional<float>(result.max_q_cpu.max().item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_max_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            result.TransQToCpu();
            return result.max_q_cpu.defined() ? std::optional<float>(result.max_q_cpu.mean().item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_max_std", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            result.TransQToCpu();
            return result.max_q_cpu.defined() ? std::optional<float>(result.max_q_cpu.std(false).item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_sa_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (!result.q_sa_cpu.defined() && result.q_sa.defined()) result.q_sa_cpu = result.q_sa.cpu();
            return result.q_sa_cpu.defined() ? std::optional<float>(result.q_sa_cpu.mean().item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_max_real_max", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            result.TransRealQToCpu();
            return result.max_q_real_cpu.defined() ? std::optional<float>(result.max_q_real_cpu.max().item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_max_real_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            result.TransRealQToCpu();
            return result.max_q_real_cpu.defined() ? std::optional<float>(result.max_q_real_cpu.mean().item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_max_real_std", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            result.TransRealQToCpu();
            return result.max_q_real_cpu.defined() ? std::optional<float>(result.max_q_real_cpu.std(false).item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_sa_real_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (!result.q_sa_real_cpu.defined() && result.q_sa_real.defined()) result.q_sa_real_cpu = result.q_sa_real.cpu();
            return result.q_sa_real_cpu.defined() ? std::optional<float>(result.q_sa_real_cpu.mean().item<float>()) : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_std", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.q_std.defined()) return anet::ToFloat(result.q_std);
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_gap", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.q_gap.defined()) return anet::ToFloat(result.q_gap);
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "q_gap_rel", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.q_gap_rel.defined()) return anet::ToFloat(result.q_gap_rel);
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "upper_tail_priority_spearman", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.upper_tail_priority_spearman;
        } },
        { .key = "per_td_error_abs_max", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.td_error.defined())
                return result.td_error.abs().max().item<float>();
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_prio_clip_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_clipped_count.defined() && result.per_minibatch_size > 0)
                return result.per_clipped_count.item<float>() / static_cast<float>(result.per_minibatch_size);
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_sample_initial_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_sample_initial_count.defined() && result.per_minibatch_size > 0)
                return result.per_sample_initial_count.item<float>() / static_cast<float>(result.per_minibatch_size);
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_sample_initial_count", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_sample_initial_count.defined()
                ? result.per_sample_initial_count.item<float>()
                : 0.0f;
        } },
        { .key = "per_sample_fixed_initial_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_minibatch_size > 0 && result.per_sample_fixed_initial_count.defined()
                ? result.per_sample_fixed_initial_count.item<float>() / static_cast<float>(result.per_minibatch_size)
                : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_sample_max_initial_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_minibatch_size > 0 && result.per_sample_max_initial_count.defined()
                ? result.per_sample_max_initial_count.item<float>() / static_cast<float>(result.per_minibatch_size)
                : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_sample_actor_initial_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_minibatch_size > 0 && result.per_sample_actor_initial_count.defined()
                ? result.per_sample_actor_initial_count.item<float>() / static_cast<float>(result.per_minibatch_size)
                : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_priority_update_stale_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            const int64_t total = result.per_update_result.applied_count + result.per_update_result.stale_count;
            return total > 0 ? static_cast<float>(result.per_update_result.stale_count) / static_cast<float>(total)
                : std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_actor_learner_pair_count", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return static_cast<float>(result.per_update_result.actor_learner_pair_count);
        } },
        { .key = "per_actor_learner_positive_pair_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_update_result.actor_learner_positive_pair_ratio;
        } },
        { .key = "per_actor_learner_ratio_median", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_update_result.actor_learner_ratio_median;
        } },
        { .key = "per_actor_learner_log_ratio_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_update_result.actor_learner_log_ratio_mean;
        } },
        { .key = "per_actor_learner_spearman", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            return result.per_update_result.actor_learner_spearman;
        } },
        { .key = "per_prio_max", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_priorities.defined())
                return result.per_priorities.max().item<float>();
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_batch_prio_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_priorities.defined())
                return result.per_priorities.mean().item<float>();
            return std::numeric_limits<float>::quiet_NaN();
        } },
        { .key = "per_is_weight_mean", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_is_weights.defined())
                return result.per_is_weights.mean().item<float>();
            return std::numeric_limits<float>::quiet_NaN();
        } },
        // CV = 標準偏差 / 平均
        //  高: 特定の経験に優先度が集中しており、PERが「選別」を強く行っている状態。
        //  低(0に近い) : すべての経験が似たようなTD誤差を持っており、一様サンプリングに近い状態。
        // 対策: per.alpha を調整
        { .key = "per_prio_cv", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_priorities.defined()) {
                auto mean = result.per_priorities.mean();
                auto std = result.per_priorities.std();
                return (std / (mean + 1e-9)).item<float>();
            }
            return std::numeric_limits<float>::quiet_NaN();
        } },
        // 勾配更新の偏り(IS Weightsベース)
        { .key = "per_is_ess_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_is_weights.defined() && result.per_minibatch_size > 0) {
                auto w = result.per_is_weights;
                auto sum_w = w.sum();
                auto sum_w2 = (w * w).sum();
                // ESS = (Σw)^2 / (Σw^2) / B
                return ((sum_w * sum_w) / (static_cast<float>(result.per_minibatch_size) * sum_w2 + 1e-9)).item<float>();
            }
            return std::numeric_limits<float>::quiet_NaN();
        } },
        // 有効サンプルサイズ比率 (ESS Ratio) 実質的にバッチ内の何割のデータが学習に寄与しているか (0.0 ~ 1.0) 公式: (Σp)^2 / (B * Σp^2)
        //   1.0に近い: バッチ内のデータが均等に重要。
        //   0に近い : バッチ内の極一部のデータ（外れ値など）が支配的で、実質的な学習効率が低下している警告信号。 対策: per.beta を上げる（初期値を 0.6 -> 0.8 にするなど）か、per.alpha を下げる。
        // 理想: 0.5 〜 0.8 付近
        { .key = "per_prio_ess_ratio", .read = [](const BatchUpdateResult& result) -> std::optional<float> {
            if (result.per_priorities.defined() && result.per_minibatch_size > 0) {
                auto p = result.per_priorities;
                auto sum_p = p.sum();
                auto sum_p2 = (p * p).sum();
                auto ess = (sum_p * sum_p) / (static_cast<float>(result.per_minibatch_size) * sum_p2 + 1e-9);
                return ess.item<float>();
            }
            return std::numeric_limits<float>::quiet_NaN();
        } },
    }};
    static_assert([] {
        for (size_t i = 0; i < kDirectScalarReaders.size(); ++i) {
            for (size_t j = i + 1; j < kDirectScalarReaders.size(); ++j) {
                if (kDirectScalarReaders[i].key == kDirectScalarReaders[j].key) return false;
            }
        }
        return true;
    }(), "Duplicate DQN update scalar key");
    for (const auto& entry : kDirectScalarReaders) {
        if (key == entry.key) return entry.read(*this);
    }
    return std::nullopt;
}


// ======================================================
// 更新結果の診断
// ======================================================

std::optional<float> BatchUpdateResult::GetAttentionEntropyScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParseAttentionEntropyMetric(key), [&](int64_t layer) -> std::optional<float> {
        if (!attention_entropy.defined() || layer >= attention_entropy.numel()) return std::nullopt;
        return attention_entropy.data_ptr<float>()[layer];
    });
}

std::optional<float> BatchUpdateResult::GetSkipScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParseDiagnosticMetric(key, kSkipUpdateMetricKeys), [&](size_t metric) -> std::optional<float> {
        if (!skip_metrics.defined()) return std::nullopt;
        if (!skip_metrics_cpu.defined()) skip_metrics_cpu = skip_metrics.cpu();
        return skip_metrics_cpu[static_cast<int64_t>(metric)].item<float>();
    });
}

std::optional<float> BatchUpdateResult::GetGradientNoiseScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParseGradientNoiseMetric(key), [&](size_t metric) -> std::optional<float> {
        return grad_noise ? std::optional<float>((*grad_noise)[metric]) : std::nullopt;
    });
}

std::optional<float> BatchUpdateResult::GetNoisyScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParseNoisyMetric(key), [&](size_t metric) -> std::optional<float> {
        return noisy_metrics ? std::optional<float>((*noisy_metrics)[metric]) : std::nullopt;
    });
}

std::optional<float> BatchUpdateResult::GetReplayFitScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParseReplayFitMetric(key), [&](size_t metric) -> std::optional<float> {
        return replay_fit_metrics ? std::optional<float>((*replay_fit_metrics)[metric]) : std::nullopt;
    });
}

std::optional<float> BatchUpdateResult::GetMunchausenScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParseDiagnosticMetric(key, kMunchausenMetricKeys), [&](size_t metric) -> std::optional<float> {
        if (!munchausen_diagnostics.defined()) return std::nullopt;
        if (munchausen_diagnostics.dim() != 1 || munchausen_diagnostics.numel() != MunchausenMetric::Count) {
            ANET_SYSTEM_ERROR("Invalid Munchausen diagnostics shape=" << munchausen_diagnostics.sizes()
                << "; expected [" << MunchausenMetric::Count << "].");
        }
        return munchausen_diagnostics[static_cast<int64_t>(metric)].item<float>();
    });
}

std::optional<float> BatchUpdateResult::GetPolicyChurnScalar(const std::string& key) const
{
    return ReadDiagnosticScalar(ParsePolicyChurnMetric(key), [&](size_t metric) -> std::optional<float> {
        if (!policy_churn_metrics.defined()) return std::nullopt;
        if (policy_churn_metrics.numel() != static_cast<int64_t>(kPolicyChurnMetricKeys.size())) {
            ANET_SYSTEM_ERROR("DQN policy churn scalar pack has invalid size="
                << policy_churn_metrics.numel() << " expected=" << kPolicyChurnMetricKeys.size() << ".");
        }
        return policy_churn_metrics[static_cast<int64_t>(metric)].item<float>();
    });
}

std::optional<float> BatchUpdateResult::GetPlasticityScalar(const std::string& key) const
{
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kPlasticityWeightNormMetricKeys),
        [&](size_t metric) -> std::optional<float> {
            if (!plasticity_weight_norms.defined()) return std::nullopt;
            if (!plasticity_weight_norms_cpu.defined()) plasticity_weight_norms_cpu = plasticity_weight_norms.cpu();
            if (plasticity_weight_norms_cpu.numel() != PlasticityWeightNormMetric::PackCount) {
                ANET_SYSTEM_ERROR("DQN plasticity weight norm pack has invalid size="
                    << plasticity_weight_norms_cpu.numel() << " expected=" << PlasticityWeightNormMetric::PackCount << ".");
            }
            ValidateSpectralNormSentinel(
                plasticity_weight_norms_cpu[PlasticityWeightNormMetric::OnlineInvalidCount].item<float>(), "online", plasticity_online_network);
            ValidateSpectralNormSentinel(
                plasticity_weight_norms_cpu[PlasticityWeightNormMetric::TargetInvalidCount].item<float>(), "target", plasticity_target_network);
            return plasticity_weight_norms_cpu[static_cast<int64_t>(metric)].item<float>();
        })) return value;

    const torch::Tensor* features = nullptr;
    const anet::nn::PlasticityMetricRequest* request = nullptr;
    std::optional<anet::nn::PlasticityMetrics>* cache = nullptr;
    std::string suffix;
    if (key.starts_with(kPlasticityTargetPrefix)) {
        features = &plasticity_target_features;
        request = &plasticity_target_request;
        cache = &plasticity_target_metrics_cache;
        suffix = key.substr(kPlasticityTargetPrefix.size());
    } else if (key.starts_with(kPlasticityPrefix)) {
        features = &plasticity_features;
        request = &plasticity_request;
        cache = &plasticity_metrics_cache;
        suffix = key.substr(kPlasticityPrefix.size());
    } else {
        return std::nullopt;
    }

    return ReadDiagnosticScalar(anet::nn::ParsePlasticityMetricSuffix(suffix), [&](auto metric) -> std::optional<float> {
    if (!request->Contains(metric)) return std::nullopt;
    if (!features->defined() || features->size(0) == 0) return std::nullopt;
    if (!cache->has_value()) {
        *cache = anet::nn::ComputePlasticityMetrics(*features, *request);
    }
    const auto value = cache->value().Get(metric);
    if (!value.has_value()) {
        ANET_SYSTEM_ERROR("BatchUpdateResult plasticity cache is missing a requested metric.");
    }
    return value;
    });
}

void BatchUpdateResult::ValidateSpectralNormSentinel(
    float invalid_count,
    const std::string& network_name,
    const std::shared_ptr<anet::nn::Network>& network)
{
    if (invalid_count < 1.0f) return;
    if (!network) {
        ANET_SYSTEM_ERROR("DQN spectral normalization sentinel failed: network="
            << network_name << " invalid_count=" << invalid_count << " network handle is unavailable.");
    }
    for (const auto& entry : network->GetSpectralNormEntries()) {
        const auto sigma = anet::nn::ComputeSpectralSigma(
            entry.weight.reshape({ entry.weight.size(0), -1 }), entry.u, entry.v).item<float>();
        const bool valid = std::isfinite(sigma)
            && (entry.mode == anet::nn::WeightNormMode::kSpectralCap || sigma > 0.0f);
        if (!valid) {
            ANET_SYSTEM_ERROR("DQN spectral normalization is invalid: network="
                << network_name << " layer=" << entry.name << " sigma=" << sigma << ".");
        }
    }
    ANET_SYSTEM_ERROR("DQN spectral normalization sentinel mismatch: network="
        << network_name << " invalid_count=" << invalid_count << ".");
}

void BatchUpdateResult::TransQToCpu() const
{
    if (max_q_cpu.defined()) return;
    // 未測定のupdateではmax_qがundefinedなので、real側と同じくCPU転送を試みない。
    if (max_q.defined() && max_q.numel() > 0) {
        auto values = max_q.cpu();
        if (max_q_valid.defined()) values = values.masked_select(max_q_valid.cpu());
        if (values.numel() > 0) max_q_cpu = values;
    }
}

void BatchUpdateResult::TransRealQToCpu() const
{
    if (max_q_real_cpu.defined()) return;
    if (max_q_real.defined() && max_q_real.numel() > 0) {
        auto values = max_q_real.cpu();
        if (max_q_valid.defined()) values = values.masked_select(max_q_valid.cpu());
        if (values.numel() > 0) max_q_real_cpu = values;
    }
}
