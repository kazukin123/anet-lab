#include "dqn_actor.hpp"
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
#include "anet/log.hpp"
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
// 行動選択の診断
// ======================================================

constexpr const char* kActionQQuantilesAuxKey = "q_quantiles";

static constexpr char kValueSelectionDiagnostics[] = "value_selection_diagnostics";

namespace {

    struct ValueSelectionMetric {
        enum : size_t { ExtrinsicArgmaxDisagreement, ExtrinsicRegret, ExtrinsicGap, IntrinsicGap, Count };
    };

} // namespace

static constexpr auto kValueSelectionLaneKeys = MakeDiagnosticMetricKeys<ValueSelectionMetric::Count>({{
    {.index = ValueSelectionMetric::ExtrinsicArgmaxDisagreement, .key = "extrinsic_q_argmax_disagreement"},
    {.index = ValueSelectionMetric::ExtrinsicRegret, .key = "extrinsic_q_regret"},
    {.index = ValueSelectionMetric::ExtrinsicGap, .key = "extrinsic_q_gap"},
    {.index = ValueSelectionMetric::IntrinsicGap, .key = "intrinsic_q_gap"},
}});

static constexpr auto kValueSelectionMeanKeys = MakeDiagnosticMetricKeys<ValueSelectionMetric::Count>({{
    {.index = ValueSelectionMetric::ExtrinsicArgmaxDisagreement, .key = "extrinsic_q_argmax_disagreement_rate"},
    {.index = ValueSelectionMetric::ExtrinsicRegret, .key = "extrinsic_q_regret_mean"},
    {.index = ValueSelectionMetric::ExtrinsicGap, .key = "extrinsic_q_gap_mean"},
    {.index = ValueSelectionMetric::IntrinsicGap, .key = "intrinsic_q_gap_mean"},
}});

static constexpr auto kValueSelectionSessionKeys = MakeDiagnosticMetricKeys<ValueSelectionMetric::Count>({{
    {.index = ValueSelectionMetric::ExtrinsicArgmaxDisagreement, .key = "extrinsic_q_session_argmax_disagreement_rate"},
    {.index = ValueSelectionMetric::ExtrinsicRegret, .key = "extrinsic_q_session_regret_mean"},
    {.index = ValueSelectionMetric::ExtrinsicGap, .key = "extrinsic_q_session_gap_mean"},
    {.index = ValueSelectionMetric::IntrinsicGap, .key = "intrinsic_q_session_gap_mean"},
}});


// ======================================================
// Skip Actor
// ======================================================

constexpr const char* kSkipForwardSeed = "skip_network_forward";

constexpr const char* kSkipPolicySeed = "skip_policy";

constexpr const char* kSkipSessionDecisionRate = "skip_session_decision_rate";

constexpr const char* kSkipMaxLength = "skip_max_length";

constexpr const char* kSkipSessionLengthMean = "skip_session_length_mean";

constexpr const char* kSkipSessionLengthRatePrefix = "skip_session_length_rate.";

constexpr const char* kSkipSessionLengthRateIndexPrefix = "skip_session_length_rate.[";


// ======================================================
// Actor の Q ヒント
// ======================================================

torch::Tensor anet::rl::dqn::PackActorQHint(
    const torch::Tensor& actor_q_sa, const torch::Tensor& actor_q_state_value, const torch::Tensor& munchausen_term,
    const torch::Tensor& intrinsic_q_sa, const torch::Tensor& intrinsic_q_state_value)
{
    // Replay が各列を読み出せるよう、行動の Q 値、状態価値、Munchausen 項、内発報酬の Q 値と状態価値の順で格納する。
    if (!actor_q_sa.defined() || !actor_q_state_value.defined() || !munchausen_term.defined()) {
        ANET_SYSTEM_ERROR("PackActorQHint requires defined tensors.");
    }
    if (actor_q_sa.dim() != 1 || actor_q_state_value.dim() != 1 || munchausen_term.dim() != 1
        || actor_q_sa.sizes() != actor_q_state_value.sizes() || actor_q_sa.sizes() != munchausen_term.sizes()) {
        ANET_SYSTEM_ERROR("PackActorQHint expected matching rank-1 tensors. actor_q_sa="
            << actor_q_sa.sizes() << " actor_q_state_value=" << actor_q_state_value.sizes() << " munchausen_term=" << munchausen_term.sizes());
    }
    if (actor_q_sa.device() != actor_q_state_value.device() || actor_q_sa.device() != munchausen_term.device()) {
        ANET_SYSTEM_ERROR("PackActorQHint expected tensors on the same device. actor_q_sa="
            << actor_q_sa.device() << " actor_q_state_value=" << actor_q_state_value.device() << " munchausen_term=" << munchausen_term.device());
    }
    for (const auto& [name, value] : {std::pair{kStepIntrinsicQSaKey, intrinsic_q_sa},
        std::pair{kStepIntrinsicQStateValueKey, intrinsic_q_state_value}}) {
        if (!value.defined() || value.sizes() != actor_q_sa.sizes() || value.device() != actor_q_sa.device()) {
            std::ostringstream actual;
            if (value.defined()) actual << "shape=" << value.sizes() << " device=" << value.device();
            else actual << "shape=undefined device=undefined";
            ANET_SYSTEM_ERROR("PackActorQHint requires matching intrinsic tensor. tensor=" << name
                << " " << actual.str() << " expected_shape=" << actor_q_sa.sizes()
                << " expected_device=" << actor_q_sa.device());
        }
    }
    return torch::stack({ actor_q_sa, actor_q_state_value, munchausen_term, intrinsic_q_sa, intrinsic_q_state_value }, 1)
        .to(torch::kFloat32).contiguous();
}

ActorQHintValues anet::rl::dqn::ResolveActorQHintValues(
    const AuxData& aux, const ActorActionValueConfig& action_value, const ActorQHintConfig& hint,
    float munchausen_alpha, float munchausen_entropy_tau)
{
    ActorQHintValues values{.munchausen = action_value.munchausen.Resolve(munchausen_alpha, munchausen_entropy_tau),
        .use_tbo = action_value.use_tbo, .tbo_epsilon = action_value.tbo_epsilon};
    if (auto it = aux.find(ObsKeys::kActionMask); it != aux.end()) values.legal = it->second;
    if (action_value.decomposed) {
        values.extrinsic_q = aux.at(kExtrinsicQValues);
        values.intrinsic_q = aux.at(kIntrinsicQValues);
        values.extrinsic_scores = aux.at(kExtrinsicActionScores);
        values.combined_scores = aux.at(kCombinedActionScores);
        values.extrinsic_bootstrap = hint.extrinsic_bootstrap_mode == LearnerConfig::kBootstrapExtrinsic;
    }
    return values;
}

torch::Tensor anet::rl::dqn::MakeActorQHint(const torch::Tensor& q_values,
    const torch::Tensor& action, const ActorQHintValues& config)
{
    ANET_PROFILE_FUNC();
    // 既存Actorと同じgather/maxと平均Q近似を使い、forwardを追加しない。
    if (action.device() != q_values.device()) {
        ANET_SYSTEM_ERROR("actor_approx action and q_values must share a device. action="
            << action.device() << " q_values=" << q_values.device());
    }
    if (config.extrinsic_q.defined()) {
        // 分解経路ではcombined用のgather・方策・soft valueを重ねて計算しない。
        auto terms = torch::zeros_like(q_values);
        const auto real = [&](const torch::Tensor& value) {
            return config.use_tbo ? InverseDecomposedValue(value, config.tbo_epsilon) : value;
        };
        const auto transformed = [&](const torch::Tensor& value) {
            return config.use_tbo ? TransformH(value, config.tbo_epsilon) : value;
        };
        const auto gather = [&](const torch::Tensor& value, const torch::Tensor& indices) {
            return GatherSelectedActionValues(value, indices);
        };
        const auto external_real = real(config.extrinsic_q);
        const auto internal_real = real(config.intrinsic_q);
        const auto combined_real = real(config.combined_scores.defined() ? config.combined_scores : q_values);
        const auto external_scores = config.extrinsic_bootstrap
            ? real(config.extrinsic_scores.defined() ? config.extrinsic_scores : config.extrinsic_q) : combined_real;
        torch::Tensor external_value, internal_value;
        if (config.munchausen.enabled) {
            const auto external_log = MakeScaledLogPolicy(external_scores, config.munchausen.entropy_tau, config.legal);
            const auto internal_log = MakeScaledLogPolicy(combined_real, config.munchausen.entropy_tau, config.legal);
            const auto probability = ComputePolicyProbabilities(external_log, config.munchausen.entropy_tau, config.legal);
            const auto entropy_log = config.legal.defined() ? external_log.masked_fill(probability.eq(0), 0) : external_log;
            external_value = (probability * (external_real - entropy_log)).sum(1);
            internal_value = (ComputePolicyProbabilities(internal_log, config.munchausen.entropy_tau, config.legal) * internal_real).sum(1);
            terms = config.munchausen.alpha * external_log.clamp(config.munchausen.clip_value_min, 0.0f);
        } else {
            external_value = ZeroEmptyRows(gather(external_real, SelectLegalArgmax(external_scores, config.legal)), config.legal);
            internal_value = ZeroEmptyRows(gather(internal_real, SelectLegalArgmax(combined_real, config.legal)), config.legal);
        }
        return PackActorQHint(gather(config.extrinsic_q, action), transformed(external_value),
            gather(terms, action), gather(config.intrinsic_q, action), transformed(internal_value));
    }
    auto q_sa = GatherSelectedActionValues(q_values, action.to(torch::kInt64));
    auto q_state_value = ComputeLegalMax(q_values, config.legal);
    auto terms = torch::zeros_like(q_values);
    if (config.munchausen.enabled) {
        // log_policy_modeはLearner専用。Actorは常に既存のaction scoreから近似する。
        const auto& munchausen = config.munchausen;
        const auto real_score = config.use_tbo ? TransformHInv(q_values, config.tbo_epsilon) : q_values;
        const auto scaled_log = MakeScaledLogPolicy(real_score, munchausen.entropy_tau, config.legal);
        const auto probability = ComputePolicyProbabilities(scaled_log, munchausen.entropy_tau, config.legal);
        const auto entropy_log = config.legal.defined() ? scaled_log.masked_fill(probability.eq(0), 0) : scaled_log;
        const auto soft_value = (probability * (real_score - entropy_log)).sum(1);
        q_state_value = config.use_tbo ? TransformH(soft_value, config.tbo_epsilon) : soft_value;
        terms = munchausen.alpha * scaled_log.clamp(munchausen.clip_value_min, 0.0f);
    }
    // Munchausen が無効のときも第 3 列を 0 として運ぶ。
    const auto bonus = GatherSelectedActionValues(terms, action.to(torch::kInt64));
    return PackActorQHint(q_sa, q_state_value, bonus, torch::zeros_like(q_sa), torch::zeros_like(q_sa));
}

ActorQHintBatch anet::rl::dqn::DecodeActorQHint(const torch::Tensor& payload)
{
    // tensor carrierからDQN列を取り出す境界で、共通層が扱わないschemaを検証する。
    if (!payload.defined()) {
        ANET_SYSTEM_ERROR("DQN Actor Q hint payload must be defined.");
    }
    if (payload.dim() != 2 || payload.scalar_type() != torch::kFloat32
        || payload.size(1) != kActorQHintColumnCount) {
        ANET_SYSTEM_ERROR("DQN Actor Q hint must be float32 [B," << kActorQHintColumnCount << "]. actual=" << payload.sizes());
    }
    return ActorQHintBatch{
        .actor_q_sa = payload.select(1, kActorQSaColumn),
        .actor_q_state_value = payload.select(1, kActorQStateValueColumn),
        .munchausen_term = payload.select(1, kActorMunchausenTermColumn),
        .intrinsic_q_sa = payload.select(1, kActorIntrinsicQSaColumn),
        .intrinsic_q_state_value = payload.select(1, kActorIntrinsicQStateValueColumn),
    };
}

std::shared_ptr<anet::rl::BatchActionInfo> DQNActionInfo::To(torch::Device device) const
{
    auto result = std::make_shared<DQNActionInfo>(
        GetAction(device), info_.To(device), aux_, replay_initial_priority_hint_);
    result->train_actor_snapshot_metrics_ = train_actor_snapshot_metrics_;
    result->diagnostic_input_ = diagnostic_input_;
    result->effective_gamma = effective_gamma;
    result->effective_intrinsic_gamma = effective_intrinsic_gamma;
    result->risk_num_taus = risk_num_taus;
    result->selection_taus = selection_taus;
    result->munchausen_alpha = munchausen_alpha;
    result->munchausen_entropy_tau = munchausen_entropy_tau;
    return result;
}

void DQNActionInfo::ApplyForcedActions(const anet::rl::ForcedActions& forced_actions)
{
    auto actions = forced_actions.Apply(GetAction(), aux_.at(kActionQValuesAuxKey).size(1));
    const auto device = actions.device();
    if (device.is_cpu()) {
        action_cpu_ = std::move(actions);
        gpu_.reset();
    } else {
        action_cpu_ = torch::Tensor();
        gpu_.emplace(device, std::move(actions));
    }
}


// ======================================================
// 行動選択の診断値
// ======================================================

constexpr char kIqnPolicyDiagnostics[] = "iqn_policy_diagnostics";
constexpr char kQuantileTailUpperStdAuxKey[] = "quantile_tail_upper_std";
constexpr char kQuantileTailLowerStdAuxKey[] = "quantile_tail_lower_std";
constexpr char kQuantileTailFullQuantilesAuxKey[] = "quantile_tail_full_quantiles";
constexpr char kQuantileTailGlobalAuxKey[] = "quantile_tail_global_diagnostics";
constexpr char kTrainActorSnapshotIntervalMetricKey[] = "train_actor_snapshot_interval";
constexpr char kTrainActorSnapshotAgeMetricKey[] = "train_actor_snapshot_age";
constexpr char kIqnPolicyMarginRatioMetricKey[] = "iqn_policy_margin_mc_ratio";
constexpr char kIqnFullQDisagreementMetricKey[] = "iqn_uqe_full_q_argmax_disagreement";
constexpr char kPolicyUpperTruncatedStdMetricKey[] = "policy_upper_truncated_std";
constexpr char kPolicyLowerTruncatedStdMetricKey[] = "policy_lower_truncated_std";
constexpr char kLowerRiskFullQDisagreementMetricKey[] = "lower_risk_full_q_argmax_disagreement";
constexpr char kQuantileCrossingRatioMetricKey[] = "quantile_crossing_ratio";
constexpr char kSelectedCrossingDepthMetricKey[] = "policy_selected_crossing_depth_p90_ratio";

static torch::Tensor ComputeSelectedCrossingDepthP90(const torch::Tensor& quantiles,
    const torch::Tensor& action, const torch::TensorOptions& options)
{
    const int64_t num_quantiles = quantiles.size(2);
    if (num_quantiles < 2)
        return torch::full({}, std::numeric_limits<float>::quiet_NaN(), options);

    // positive crossingだけを母集団にし、lane別nearest-rank p90をdevice上で選ぶ。
    const auto quantile_action = action.unsqueeze(2).expand({ -1, 1, num_quantiles });
    const auto selected_quantiles = quantiles.gather(1, quantile_action)
        .squeeze(1).to(torch::kFloat32);
    const auto depths = (selected_quantiles.slice(1, 0, num_quantiles - 1)
        - selected_quantiles.slice(1, 1, num_quantiles)).clamp_min(0.0f);
    const auto ranges = std::get<0>(selected_quantiles.max(1))
        - std::get<0>(selected_quantiles.min(1));
    const auto normalized_depths = depths / ranges.clamp_min(
     std::numeric_limits<float>::epsilon()).unsqueeze(1);
    const auto positive_count = depths.gt(0.0f).sum(1);
    const auto nearest_rank = (positive_count.to(torch::kFloat32) * 0.9f)
        .ceil().to(torch::kInt64);
    const int64_t pair_count = num_quantiles - 1;
    const auto sorted_depths = std::get<0>(normalized_depths.sort(1));
    const auto sorted_index = (pair_count - positive_count + nearest_rank - 1)
        .clamp(0, pair_count - 1).unsqueeze(1);
    const auto lane_p90 = sorted_depths.gather(1, sorted_index).squeeze(1);
    return torch::where(
        positive_count.gt(0), lane_p90, torch::zeros_like(lane_p90)).mean();
}

static torch::Tensor ReadActionMaskFromAux(const anet::rl::AuxData& aux)
{
    const auto it = aux.find(anet::rl::ObsKeys::kActionMask);
    return it == aux.end() ? torch::Tensor() : it->second;
}

static void AttachQuantileTailPolicyDiagnostics(
    const std::shared_ptr<DQNActionInfo>& action_info,
    const torch::Tensor& tau_ordered_quantiles)
{
    const auto stats = CalculateQuantileTailStatistics(tau_ordered_quantiles);
    const auto float_quantiles = tau_ordered_quantiles.detach().to(torch::kFloat32);
    torch::Tensor disagreement;
    if (tau_ordered_quantiles.size(-1) < 2) {
        disagreement = torch::full(
            {}, std::numeric_limits<float>::quiet_NaN(),
            float_quantiles.options().dtype(torch::kFloat32));
    } else {
        const auto full_q = float_quantiles.mean(-1);
        const auto lower_risk_score = full_q - stats.lower_truncated_std;
        const auto legal = ReadActionMaskFromAux(action_info->GetAuxData());
        disagreement = SelectLegalArgmax(full_q, legal).ne(SelectLegalArgmax(lower_risk_score, legal))
            .to(torch::kFloat32).mean();
    }

    auto& aux = action_info->GetAuxData();
    aux[kQuantileTailUpperStdAuxKey] = stats.upper_truncated_std;
    aux[kQuantileTailLowerStdAuxKey] = stats.lower_truncated_std;
    aux[kQuantileTailFullQuantilesAuxKey] = tau_ordered_quantiles.detach();
    aux[kQuantileTailGlobalAuxKey] = torch::stack({
        disagreement, stats.crossing_ratio,
    }).detach();
}

namespace {


    enum class ActionUqeScalarKind {
        kWinRate,
        kMargin,
    };

    struct ActionUqeScalarKey {
        ActionUqeScalarKind kind;
        int64_t action_index;
    };

} // namespace


static int64_t ParseActionScalarIndex(const std::string& key, const char* prefix)
{
    const std::string prefix_text(prefix);
    if (!anet::StartsWith(key, prefix_text) || !anet::EndsWith(key, "]")) {
        ANET_SYSTEM_ERROR("DQNActionInfo: invalid scalar key format: " << key);
    }

    const std::string index_text = key.substr(
        prefix_text.size(),
        key.size() - prefix_text.size() - 1);
    if (index_text.empty()) {
        ANET_SYSTEM_ERROR("DQNActionInfo: action index is empty in scalar key: " << key);
    }

    int64_t action_index = -1;
    size_t parsed_len = 0;
    try {
        action_index = std::stoll(index_text, &parsed_len);
    } catch (const std::logic_error&) {
        parsed_len = 0;
    }
    if (parsed_len != index_text.size()) {
        ANET_SYSTEM_ERROR("DQNActionInfo: invalid action index in scalar key: " << key);
    }
    if (action_index < 0) {
        ANET_SYSTEM_ERROR("DQNActionInfo: action index must be non-negative in scalar key: " << key);
    }
    return action_index;
}

static std::optional<ActionUqeScalarKey> ParseActionUqeScalarKey(const std::string& key)
{
    static constexpr const char* kWinRatePrefix = "action_uqe_win_rate.[";
    static constexpr const char* kWinRateBase = "action_uqe_win_rate";
    static constexpr const char* kMarginPrefix = "action_uqe_margin.[";
    static constexpr const char* kMarginBase = "action_uqe_margin";

    if (anet::StartsWith(key, kWinRateBase)) {
        return ActionUqeScalarKey{ ActionUqeScalarKind::kWinRate, ParseActionScalarIndex(key, kWinRatePrefix) };
    }
    if (anet::StartsWith(key, kMarginBase)) {
        return ActionUqeScalarKey{ ActionUqeScalarKind::kMargin, ParseActionScalarIndex(key, kMarginPrefix) };
    }
    return std::nullopt;
}

namespace {


    enum class EpisodeStartActionMarginValueKind {
        kUqe,
        kQ,
    };

    struct EpisodeStartActionMarginKey {
        EpisodeStartActionMarginValueKind value_kind;
        int64_t action_index;
    };

} // namespace


static std::optional<EpisodeStartActionMarginKey> ParseEpisodeStartActionMarginKey(const std::string& key)
{
    static constexpr const char* kUqePrefix = "episode_start_action_uqe_margin.[";
    static constexpr const char* kUqeBase = "episode_start_action_uqe_margin";
    static constexpr const char* kQPrefix = "episode_start_action_q_margin.[";
    static constexpr const char* kQBase = "episode_start_action_q_margin";

    if (anet::StartsWith(key, kUqeBase)) {
        return EpisodeStartActionMarginKey{
            EpisodeStartActionMarginValueKind::kUqe,
            ParseActionScalarIndex(key, kUqePrefix)
        };
    }
    if (anet::StartsWith(key, kQBase)) {
        return EpisodeStartActionMarginKey{
            EpisodeStartActionMarginValueKind::kQ,
            ParseActionScalarIndex(key, kQPrefix)
        };
    }
    return std::nullopt;
}

static std::optional<int64_t> ParseActionFullQMarginKey(const std::string& key)
{
    static constexpr const char* kPrefix = "action_full_q_margin.[";
    static constexpr const char* kBase = "action_full_q_margin";
    if (!anet::StartsWith(key, kBase)) {
        return std::nullopt;
    }
    return ParseActionScalarIndex(key, kPrefix);
}

static torch::Tensor MakeValueSelectionDiagnostics(const anet::TensorDict& output, float beta, bool use_tbo, float epsilon,
    const torch::Tensor& legal)
{
    ANET_PROFILE_FUNC();
    const auto mean = [&](const std::string& scalar, const std::string& distribution) {
        const auto quantiles = output.Get(distribution);
        auto value = (quantiles ? *quantiles : output.At(scalar)).to(torch::kFloat32);
        if (use_tbo) value = InverseDecomposedValue(value, epsilon);
        return quantiles ? value.mean(2) : value;
    };
    const auto external = mean(DecomposedHeadFactory::kExtrinsicQOutputKey, DecomposedHeadFactory::kExtrinsicQDistOutputKey);
    const auto internal = beta * mean(DecomposedHeadFactory::kIntrinsicQOutputKey, DecomposedHeadFactory::kIntrinsicQDistOutputKey);
    const auto best_external = legal.defined() ? SelectLegalArgmax(external, legal) : std::get<1>(external.max(1));
    const auto best_combined_action = SelectLegalArgmax(external + internal, legal);
    const auto disagreement = (best_combined_action != best_external).to(torch::kFloat32);
    const auto regret = GatherSelectedActionValues(external, best_external) - GatherSelectedActionValues(external, best_combined_action);
    auto external_gap = torch::full_like(regret, std::numeric_limits<float>::quiet_NaN());
    auto internal_gap = external_gap;
    if (external.size(1) > 1) {
        const auto external_top = std::get<0>(SelectLegalTopTwo(external, legal));
        const auto internal_top = std::get<0>(SelectLegalTopTwo(internal, legal));
        external_gap = external_top.select(1, 0) - external_top.select(1, 1);
        internal_gap = internal_top.select(1, 0) - internal_top.select(1, 1);
        if (legal.defined()) {
            const auto excluded = legal.sum(1).lt(2);
            external_gap.masked_fill_(excluded, std::numeric_limits<float>::quiet_NaN());
            internal_gap.masked_fill_(excluded, std::numeric_limits<float>::quiet_NaN());
        }
    }
    return StackDiagnosticColumns<ValueSelectionMetric::Count,
        ValueSelectionMetric::ExtrinsicArgmaxDisagreement, ValueSelectionMetric::ExtrinsicRegret,
        ValueSelectionMetric::ExtrinsicGap, ValueSelectionMetric::IntrinsicGap>(
        disagreement, regret, external_gap, internal_gap);
}

static torch::Tensor ComputeBestOtherAction(const torch::Tensor& values, int64_t action_index)
{
    const int64_t num_actions = values.size(1);
    torch::Tensor other_values;
    if (action_index == 0) {
        other_values = values.slice(1, 1, num_actions);
    } else if (action_index == num_actions - 1) {
        other_values = values.slice(1, 0, num_actions - 1);
    } else {
        other_values = torch::cat({
            values.slice(1, 0, action_index),
            values.slice(1, action_index + 1, num_actions)
        }, 1);
    }
    return std::get<0>(other_values.max(1));
}

std::optional<float> DQNActionInfo::ReadValueSelectionScalar(const std::string& key, int64_t index) const
{
    const auto lane_metric = ParseDiagnosticMetric(key, kValueSelectionLaneKeys);
    const auto selection_metric = lane_metric ? lane_metric : ParseDiagnosticMetric(key, kValueSelectionMeanKeys);
    return ReadDiagnosticScalar(selection_metric, [&](size_t metric) -> std::optional<float> {
        const auto& aux = GetAuxData();
        const auto found = aux.find(kValueSelectionDiagnostics);
        if (found == aux.end()) return std::nullopt;
        const auto& values = found->second;
        if (values.dim() != 2 || values.size(1) != ValueSelectionMetric::Count)
            ANET_SYSTEM_ERROR("Invalid " << kValueSelectionDiagnostics << " shape=" << values.sizes()
                << "; expected [lanes," << ValueSelectionMetric::Count << "].");
        if (lane_metric && (index < 0 || index >= values.size(0)))
            ANET_SYSTEM_ERROR("Invalid value selection diagnostic lane: key=" << key << " lane=" << index
                << "; expected [0," << values.size(0) << ").");
        if (!value_selection_diagnostics_cpu_.defined()) value_selection_diagnostics_cpu_ = values.to(torch::kCPU);
        const auto column = value_selection_diagnostics_cpu_.select(1, static_cast<int64_t>(metric));
        if (lane_metric) return column[index].item<float>();
        return (aux_.contains(anet::rl::ObsKeys::kActionMask) ? column.nanmean() : column.mean()).item<float>();
    });
}

std::optional<float> DQNActionInfo::ReadSkipScalar(SkipScalar kind, const std::string& key, int64_t index) const
{
    const bool skip_rate = kind == SkipScalar::DurationRate;
    const bool skip_value = kind == SkipScalar::ActionValue;
    const auto duration = skip_rate ? ParseActionScalarIndex(key, DQNActionInfo::kSkipLengthRateIndexPrefix)
        : skip_value ? ParseActionScalarIndex(key, DQNActionInfo::kSkipQIndexPrefix) : 1;
    if (duration < 1) ANET_SYSTEM_ERROR("DQNActionInfo: " << key << " requires duration >= 1.");
    const auto decision_it = aux_.find(DQNActionInfo::kSkipDecision);
    if (decision_it == aux_.end()) return std::numeric_limits<float>::quiet_NaN();
    const auto& decision = decision_it->second;
    const auto& lengths = aux_.at(DQNActionInfo::kSkipLength);
    const auto& values = aux_.at(DQNActionInfo::kSkipQValues);
    const auto batch = GetAction().size(0);
    if (decision.scalar_type() != torch::kBool || decision.dim() != 1 || decision.size(0) != batch
        || lengths.scalar_type() != torch::kInt64 || lengths.sizes() != decision.sizes()
        || values.dim() != 2 || values.size(0) != batch || values.size(1) < 1) {
        ANET_SYSTEM_ERROR("DQNActionInfo: invalid skip diagnostic payload. decision=" << decision.sizes()
            << " lengths=" << lengths.sizes() << " values=" << values.sizes() << " batch=" << batch);
    }
    const auto limit = values.size(1);
    if ((skip_rate || skip_value) && duration > limit) ANET_SYSTEM_ERROR("DQNActionInfo: " << key << " requires duration in [1," << limit << "].");
    const bool trace = skip_value || kind == SkipScalar::Decision || kind == SkipScalar::Length;
    if (trace && (index < 0 || index >= batch)) ANET_SYSTEM_ERROR("DQNActionInfo: " << key << " lane=" << index << " expected=[0," << batch - 1 << "].");
    if (!skip_diagnostics_cpu_.defined()) {
        ANET_PROFILE_SCOPE(skip_diagnostics);
        // 判断laneだけをdevice上で集約し、scalarとTraceの値を一度だけ転送する。
        const auto mask = decision.to(torch::kFloat32);
        const auto count = mask.sum();
        const auto selected = values.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1);
        const auto rates = lengths.unsqueeze(1).eq(torch::arange(1, limit + 1, lengths.options()))
            .to(torch::kFloat32).mul(mask.unsqueeze(1)).sum(0) / count;
        skip_diagnostics_cpu_ = torch::cat({mask.mean().reshape({1}),
            ((lengths * mask).sum() / count).reshape({1}),
            (((selected - values.select(1, 0)) * mask).sum() / count).reshape({1}), rates,
            mask, lengths.to(torch::kFloat32), values.reshape({-1})}).detach().to(torch::kCPU);
    }
    int64_t offset = 0;
    switch (kind) {
    case SkipScalar::DecisionRate: break;
    case SkipScalar::LengthMean: offset = 1; break;
    case SkipScalar::Gap: offset = 2; break;
    case SkipScalar::DurationRate: offset = 3 + duration - 1; break;
    case SkipScalar::Decision: offset = 3 + limit + index; break;
    case SkipScalar::Length: offset = 3 + limit + batch + index; break;
    case SkipScalar::ActionValue: offset = 3 + limit + 2 * batch + index * limit + duration - 1; break;
    }
    return skip_diagnostics_cpu_[offset].item<float>();
}

std::optional<float> DQNActionInfo::ReadSnapshotScalar(float TrainActorSnapshotMetrics::* member) const
{
    if (!train_actor_snapshot_metrics_) return std::nullopt;
    return (*train_actor_snapshot_metrics_).*member;
}

std::optional<float> DQNActionInfo::ReadIqnPolicyScalar(const std::string& key, int64_t diagnostics_index,
    std::optional<int64_t> full_q_margin_index) const
{
    const auto diagnostics_it = aux_.find(kIqnPolicyDiagnostics);
    if (diagnostics_it == aux_.end() || !diagnostics_it->second.defined()) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    // packed Tensorのshapeからaction契約を検証し、初回参照時だけCPUへ転送する。
    const auto& diagnostics = diagnostics_it->second;
    if (diagnostics.dim() != 1 || diagnostics.size(0) < 4) {
        ANET_SYSTEM_ERROR("DQNActionInfo: " << kIqnPolicyDiagnostics << " must have shape [2+A] with A >= 2. actual="
            << diagnostics.sizes());
    }
    const int64_t num_actions = diagnostics.size(0) - 2;
    if (full_q_margin_index.has_value()) {
        if (*full_q_margin_index >= num_actions) {
            ANET_SYSTEM_ERROR("DQNActionInfo: action index out of range. key=" << key
                << " index=" << *full_q_margin_index
                << " valid_range=[0," << (num_actions - 1) << "]");
        }
        diagnostics_index = 2 + *full_q_margin_index;
    }
    if (!iqn_policy_diagnostics_cpu_.defined()) {
        iqn_policy_diagnostics_cpu_ = diagnostics.to(torch::kCPU);
    }
    return iqn_policy_diagnostics_cpu_[diagnostics_index].item<float>();
}

std::optional<float> DQNActionInfo::ReadQuantileTailScalar(int64_t quantile_tail_index) const
{
    const auto upper_it = aux_.find(kQuantileTailUpperStdAuxKey);
    const auto lower_it = aux_.find(kQuantileTailLowerStdAuxKey);
    const auto quantiles_it = aux_.find(kQuantileTailFullQuantilesAuxKey);
    const auto global_it = aux_.find(kQuantileTailGlobalAuxKey);
    if (upper_it == aux_.end() || lower_it == aux_.end()
        || quantiles_it == aux_.end() || global_it == aux_.end()) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    // 最終実行actionへ追従した幅とcrossing深度、global診断を初回参照時だけ1本にpackする。
    if (!quantile_tail_diagnostics_cpu_.defined()) {
        const auto& upper = upper_it->second;
        const auto& lower = lower_it->second;
        const auto& quantiles = quantiles_it->second;
        const auto& global = global_it->second;
        const int64_t batch_size = GetAction().size(0);
        if (upper.dim() != 2 || lower.sizes() != upper.sizes()
            || upper.size(0) != batch_size || quantiles.dim() != 3
            || quantiles.size(0) != batch_size
            || quantiles.size(1) != upper.size(1)
            || global.dim() != 1 || global.size(0) != 2) {
            ANET_SYSTEM_ERROR("DQNActionInfo: invalid quantile tail diagnostic payload. upper="
                << upper.sizes() << " lower=" << lower.sizes()
                << " quantiles=" << quantiles.sizes() << " global=" << global.sizes());
        }
        const auto action = GetAction(upper.device()).to(torch::kInt64).unsqueeze(1);
        const auto selected_upper = upper.gather(1, action).squeeze(1).mean();
        const auto selected_lower = lower.gather(1, action).squeeze(1).mean();
        const auto selected_crossing_depth_p90 =
            ComputeSelectedCrossingDepthP90(quantiles, action, upper.options());
        quantile_tail_diagnostics_cpu_ = torch::cat({
            selected_upper.reshape({ 1 }),
            selected_lower.reshape({ 1 }),
            global,
            selected_crossing_depth_p90.reshape({ 1 }),
        }).detach().to(torch::kCPU);
    }
    return quantile_tail_diagnostics_cpu_[quantile_tail_index].item<float>();
}

std::optional<float> DQNActionInfo::ReadEpisodeStartMargin(const std::string& key) const
{
    const auto episode_start_key = ParseEpisodeStartActionMarginKey(key);
    if (episode_start_key.has_value()) {
        // 指定された価値表現を取得し、非UQE Policyだけは未対応値としてNaNを返す。
        const bool is_uqe = episode_start_key->value_kind == EpisodeStartActionMarginValueKind::kUqe;
        const char* values_key = is_uqe ? "uqe_values" : DQNActionInfo::kActionQValuesAuxKey;
        const auto values_it = aux_.find(values_key);
        if (values_it == aux_.end() || !values_it->second.defined()) {
            if (is_uqe) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            ANET_SYSTEM_ERROR("DQNActionInfo: required aux value is missing. key=" << key << " aux=" << values_key);
        }

        const auto& values = values_it->second;
        if (values.dim() != 2) {
            ANET_SYSTEM_ERROR("DQNActionInfo: " << values_key << " must have shape [B,A]. actual=" << values.sizes());
        }
        const int64_t batch_size = values.size(0);
        const int64_t num_actions = values.size(1);
        if (batch_size > 0 && num_actions == 1 && episode_start_key->action_index == 0 && ReadActionMaskFromAux(aux_).defined())
            return std::numeric_limits<float>::quiet_NaN();
        if (batch_size <= 0 || num_actions < 2) {
            ANET_SYSTEM_ERROR("DQNActionInfo: " << values_key
                << " must have non-empty batch and at least two actions. actual=" << values.sizes());
        }
        const int64_t action_index = episode_start_key->action_index;
        if (action_index >= num_actions) {
            ANET_SYSTEM_ERROR("DQNActionInfo: action index out of range. key=" << key << " num_actions=" << num_actions);
        }

        // 現在actionと同じbatchに対応するepisode開始maskを検証する。
        const auto episode_start_it = aux_.find("episode_start");
        if (episode_start_it == aux_.end() || !episode_start_it->second.defined()) {
            ANET_SYSTEM_ERROR("DQNActionInfo: required aux value is missing. key=" << key << " aux=episode_start");
        }
        const auto& episode_start = episode_start_it->second;
        if (episode_start.scalar_type() != torch::kBool) {
            ANET_SYSTEM_ERROR("DQNActionInfo: episode_start must have dtype bool. actual=" << episode_start.scalar_type());
        }
        if (episode_start.dim() != 1 || episode_start.size(0) != batch_size) {
            ANET_SYSTEM_ERROR("DQNActionInfo: episode_start must have shape [" << batch_size
                << "]. actual=" << episode_start.sizes());
        }

        // resetがない通常stepではdevice転送せず、Observerが出力をskipするNaNを返す。
        const auto episode_start_cpu = episode_start.device().is_cpu()
            ? episode_start
            : episode_start.to(torch::kCPU);
        if (!episode_start_cpu.any().item<bool>()) {
            return std::numeric_limits<float>::quiet_NaN();
        }

        // reset laneだけを抽出し、指定actionと最良の他actionとの差を平均する。
        const auto episode_start_on_device = episode_start.device() == values.device()
            ? episode_start
            : episode_start.to(values.device());
        if (const auto legal = ReadActionMaskFromAux(aux_); legal.defined()) {
            const auto valid = episode_start_on_device & legal.select(1, action_index) & legal.sum(1).ge(2);
            const auto other = ComputeBestOtherAction(MaskActionScores(values, legal), action_index);
            return ComputeMaskedMean(values.select(1, action_index) - other, valid).item<float>();
        }
        const auto reset_values = values.index({ episode_start_on_device });
        const auto selected = reset_values.select(1, action_index);
        const auto max_other = ComputeBestOtherAction(reset_values, action_index);
        return (selected - max_other).mean().item<float>();
    }
    return std::nullopt;
}

std::optional<float> DQNActionInfo::ReadUqeActionScalar(const std::string& key) const
{
    const auto parsed_key = ParseActionUqeScalarKey(key);
    if (!parsed_key.has_value()) {
        return std::nullopt;
    }
    const int64_t action_index = parsed_key->action_index;

    auto it = aux_.find("uqe_values");
    if (it == aux_.end() || !it->second.defined()) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    const auto& uqe_values = it->second;
    if (uqe_values.dim() != 2) {
        ANET_SYSTEM_ERROR("DQNActionInfo: uqe_values must have shape [B,A]. actual=" << uqe_values.sizes());
    }
    const int64_t batch_size = uqe_values.size(0);
    const int64_t num_actions = uqe_values.size(1);
    if (batch_size > 0 && num_actions == 1 && action_index == 0 && ReadActionMaskFromAux(aux_).defined())
        return std::numeric_limits<float>::quiet_NaN();
    if (batch_size <= 0 || num_actions < 2) {
        ANET_SYSTEM_ERROR("DQNActionInfo: uqe_values must have non-empty batch and at least two actions. actual=" << uqe_values.sizes());
    }
    if (action_index >= num_actions) {
        ANET_SYSTEM_ERROR("DQNActionInfo: action index out of range. key=" << key << " num_actions=" << num_actions);
    }

    const auto selected = uqe_values.select(1, action_index);
    const auto legal = ReadActionMaskFromAux(aux_);
    const auto valid = legal.defined() ? legal.select(1, action_index) & legal.sum(1).ge(2) : torch::Tensor();
    const auto max_other = ComputeBestOtherAction(MaskActionScores(uqe_values, legal), action_index);
    if (parsed_key->kind == ActionUqeScalarKind::kWinRate) {
        return ComputeMaskedMean(selected.ge(max_other).to(torch::kFloat32), valid).item<float>();
    }
    const auto margin = ComputeMaskedMean(selected - max_other, valid);
    return margin.item<float>();
}

std::optional<float> DQNActionInfo::GetScalar(const std::string& key, int64_t index) const
{
    // 添字を含む鍵は、各グループが従来と同じ順で解析・検査する。
    if (auto value = ReadValueSelectionScalar(key, index)) return value;
    if (key.starts_with(kSkipLengthRatePrefix)) return ReadSkipScalar(SkipScalar::DurationRate, key, index);
    if (key.starts_with(kSkipQPrefix)) return ReadSkipScalar(SkipScalar::ActionValue, key, index);
    if (auto action_index = ParseActionFullQMarginKey(key)) return ReadIqnPolicyScalar(key, 0, action_index);
    if (auto value = ReadEpisodeStartMargin(key)) return value;
    if (auto value = ReadUqeActionScalar(key)) return value;

    struct ScalarRoute {
        const char* key;
        std::optional<float> (*read)(const DQNActionInfo&, const std::string&, int64_t);
    };
    static constexpr ScalarRoute routes[]{
        {.key = kLearnerScheduleMetricKeys[LearnerScheduleMetric::Gamma], .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.effective_gamma;
        }},
        {.key = kIntrinsicGamma, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.effective_intrinsic_gamma;
        }},
        {.key = kLearnerScheduleMetricKeys[LearnerScheduleMetric::MunchausenAlpha], .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.munchausen_alpha;
        }},
        {.key = kLearnerScheduleMetricKeys[LearnerScheduleMetric::MunchausenEntropyTau], .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.munchausen_entropy_tau;
        }},
        {.key = kSkipDecisionRate, .read = [](const auto& info, const auto& key, int64_t index) -> std::optional<float> {
            return info.ReadSkipScalar(SkipScalar::DecisionRate, key, index);
        }},
        {.key = kSkipLengthMean, .read = [](const auto& info, const auto& key, int64_t index) -> std::optional<float> {
            return info.ReadSkipScalar(SkipScalar::LengthMean, key, index);
        }},
        {.key = kSkipQGap, .read = [](const auto& info, const auto& key, int64_t index) -> std::optional<float> {
            return info.ReadSkipScalar(SkipScalar::Gap, key, index);
        }},
        {.key = kSkipDecision, .read = [](const auto& info, const auto& key, int64_t index) -> std::optional<float> {
            return info.ReadSkipScalar(SkipScalar::Decision, key, index);
        }},
        {.key = kSkipLength, .read = [](const auto& info, const auto& key, int64_t index) -> std::optional<float> {
            return info.ReadSkipScalar(SkipScalar::Length, key, index);
        }},
        {.key = kTrainActorSnapshotIntervalMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadSnapshotScalar(&TrainActorSnapshotMetrics::interval);
        }},
        {.key = kTrainActorSnapshotAgeMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadSnapshotScalar(&TrainActorSnapshotMetrics::age);
        }},
        {.key = kIqnPolicyMarginRatioMetricKey, .read = [](const auto& info, const auto& key, int64_t) -> std::optional<float> {
            return info.ReadIqnPolicyScalar(key, 0, std::nullopt);
        }},
        {.key = kIqnFullQDisagreementMetricKey, .read = [](const auto& info, const auto& key, int64_t) -> std::optional<float> {
            return info.ReadIqnPolicyScalar(key, 1, std::nullopt);
        }},
        {.key = kPolicyUpperTruncatedStdMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadQuantileTailScalar(0);
        }},
        {.key = kPolicyLowerTruncatedStdMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadQuantileTailScalar(1);
        }},
        {.key = kLowerRiskFullQDisagreementMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadQuantileTailScalar(2);
        }},
        {.key = kQuantileCrossingRatioMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadQuantileTailScalar(3);
        }},
        {.key = kSelectedCrossingDepthMetricKey, .read = [](const auto& info, const auto&, int64_t) -> std::optional<float> {
            return info.ReadQuantileTailScalar(4);
        }},
    };
    static_assert([] {
        for (size_t i = 0; i < std::size(routes); ++i) {
            for (size_t j = i + 1; j < std::size(routes); ++j) {
                if (std::string_view(routes[i].key) == routes[j].key) return false;
            }
        }
        return true;
    }(), "Duplicate DQN action scalar key");
    for (const auto& route : routes) {
        if (key == route.key) return route.read(*this, key, index);
    }
    return BatchActionInfo::GetScalar(key, index);
}

// ======================================================
// ActionPolicy
// ======================================================

anet::rl::dqn::ActionPolicy::ActionPolicy(
    const ActionPolicyConfig& config, bool enable_spatial_exploration, int64_t num_envs, const torch::Device& device)
    : config_(config)
    , spatial_enabled_(enable_spatial_exploration)
    , spatial_num_envs_(enable_spatial_exploration ? num_envs : 0)
{
    if (!spatial_enabled_) return;

    if (num_envs <= 0) {
        ANET_SYSTEM_ERROR("ActionPolicy spatial exploration requires num_envs > 0. num_envs=" << num_envs);
    }
    if (num_envs < 32) {
        LOG::warn_once() << "ActionPolicy spatial exploration is enabled with num_envs < 32. num_envs=" << num_envs;
    }

    current_epsilon_ = std::numeric_limits<float>::quiet_NaN();
    current_uqe_tau_ = std::numeric_limits<float>::quiet_NaN();
}

anet::TensorDict anet::rl::dqn::ActionPolicy::ForwardForAction(
    const anet::TensorDict& obs, const DqnForwardExecutor& forward, const anet::nn::NetworkForwardCallInfo& info, anet::ForwardCapture* capture) const
{
    return forward.Forward(obs, info, capture);
}

anet::TensorDict anet::rl::dqn::ActionPolicy::ForwardForActionWithTaus(
    const anet::TensorDict& obs, const torch::Tensor& taus,
    const DqnForwardExecutor& forward, const anet::nn::NetworkForwardCallInfo& info, anet::ForwardCapture* capture,
    const torch::Tensor& additional_taus) const
{
    // 追加方策のqueryも同じforwardへ含め、両Networkが全く同じtausを参照できるようにする。
    const auto combined_taus = additional_taus.defined() ? torch::cat({taus, additional_taus}, 1) : taus;
    anet::TensorDict network_input = obs;
    network_input.Set(anet::rl::dqn::kKey_Taus, combined_taus);
    auto result = ForwardForAction(network_input, forward, info, capture);
    result.Set(anet::rl::dqn::kKey_Taus, combined_taus);
    return result;
}


// ======================================================
// 空間探索
// ======================================================

static anet::ProfiledValueConfig<float> ValidateSpatialEndpoint(anet::ProfiledValueConfig<float> endpoint)
{
    // 単体構築のmetadataを補い、ProfiledValue構築より先に論理キー付きで全active端点を検証する。
    endpoint.min_value = 0.0f;
    endpoint.max_value = 1.0f;
    anet::detail::ValidateProfiledValueConfig(endpoint);
    return endpoint;
}

SpatialLadderSchedule::SpatialLadderSchedule(const ActionPolicyConfig::LadderConfig& config,
    std::string scale, int64_t lanes, torch::Device device, const std::string& scale_key)
    : first_(ValidateSpatialEndpoint(config.first))
    , last_(ValidateSpatialEndpoint(config.last))
    , scale_(std::move(scale)), lanes_(lanes), device_(device)
{
    ValidateSpatialScale(scale_, scale_key);
    if (lanes < 1)
        ANET_SYSTEM_ERROR("Invalid spatial ladder: lanes=" << lanes << " expected lanes>=1");
    Update(0);
}

void SpatialLadderSchedule::Update(step_t step)
{
    ANET_PROFILE_FUNC();
    const float first = first_.Evaluate(step), last = last_.Evaluate(step);
    if (first == current_first_ && last == current_last_) return;
    current_first_ = first;
    current_last_ = last;
    constexpr float kLogFloor = 1.0e-4f;
    const float a = std::max(first, kLogFloor), b = std::max(last, kLogFloor);
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    if (lanes_ == 1) {
        tensor_ = torch::full({1}, first, options);
        mean_ = minimum_ = maximum_ = first;
        return;
    }
    // 両端が下限以上の経路は従来と同じ式・演算順を維持する。
    const auto base = torch::linspace(0.0f, 1.0f, lanes_, options);
    if (scale_ == "linear" || a == b) {
        tensor_ = first + base * (last - first);
    } else if (first < kLogFloor || last < kLogFloor) {
        // 下限付近の微小差を直接引かず、D8の伸縮を正規化した重みで計算する。
        const double log_ratio = std::log(static_cast<double>(a) / static_cast<double>(b));
        const auto numerator = torch::expm1((1.0f - base) * log_ratio);
        // 同じdevice計算の先頭で割ると端点の重みが正確に1になり、readbackも不要。
        const auto weight = numerator / numerator.select(0, 0);
        tensor_ = first * weight + last * (1.0f - weight);
    } else {
        tensor_ = b * torch::exp((1.0f - base) * std::log(a / b));
    }
    tensor_ = tensor_.flip({0});
    // scalar診断はCPU上の端点から算出し、device同期を増やさない。
    double sum = 0.0;
    for (int64_t i = 0; i < lanes_; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(lanes_ - 1);
        float v = first + t * (last - first);
        if (scale_ == "log" && a != b) {
            if (first < kLogFloor || last < kLogFloor) {
                // Tensorと同じ正規化重みをCPUで評価し、診断用のdevice同期を避ける。
                const double log_ratio = std::log(static_cast<double>(a) / static_cast<double>(b));
                const double weight = std::expm1((1.0 - static_cast<double>(t)) * log_ratio) / std::expm1(log_ratio);
                v = static_cast<float>(first * weight + last * (1.0 - weight));
            } else {
                v = b * std::exp((1.0f - t) * std::log(a / b));
            }
        }
        sum += v;
    }
    mean_ = static_cast<float>(sum / lanes_);
    minimum_ = std::min(first, last);
    maximum_ = std::max(first, last);
}

static torch::Tensor PrepareSpatialTensorForAction(
    const torch::Tensor& tensor, int64_t expected_num_envs, int64_t actual_num_envs, const torch::Device& device, const char* name)
{
    if (!tensor.defined()) {
        ANET_SYSTEM_ERROR("Spatial exploration tensor is not initialized: " << name);
    }
    if (expected_num_envs != actual_num_envs) {
        ANET_SYSTEM_ERROR("Spatial exploration batch size mismatch for " << name
            << ". expected num_envs=" << expected_num_envs << " actual=" << actual_num_envs);
    }
    if (tensor.dim() != 1 || tensor.size(0) != actual_num_envs) {
        ANET_SYSTEM_ERROR("Spatial exploration tensor shape mismatch for " << name
            << ". expected=[" << actual_num_envs << "] actual=" << tensor.sizes());
    }
    return tensor.device() == device ? tensor : tensor.to(device);
}

torch::Tensor anet::rl::dqn::ActionPolicy::GetSpatialEpsilonTensor(int64_t num_envs, const torch::Device& device, bool is_uqe) const
{
    return PrepareSpatialTensorForAction(
        is_uqe ? spatial_uqe_eps_tensor_ : spatial_eps_tensor_,
        spatial_num_envs_,
        num_envs,
        device,
        is_uqe ? "uqe_epsilon" : "epsilon");
}

torch::Tensor anet::rl::dqn::ActionPolicy::GetSpatialTauTensor(int64_t num_envs, const torch::Device& device) const
{
    return PrepareSpatialTensorForAction(spatial_tau_tensor_, spatial_num_envs_, num_envs, device, kUqeTauMetricKey);
}

// 各行の合法手を左から数え、一様に引いた順番の行動を選ぶ。
static torch::Tensor DrawRandomActions(int64_t lanes, int64_t actions, const torch::Device& device,
    const torch::Generator& generator, const torch::Tensor& legal)
{
    if (!legal.defined())
        return torch::randint(0, actions, {lanes}, generator, torch::TensorOptions().dtype(torch::kInt64).device(device));
    const auto rank = torch::rand({lanes, 1}, generator, torch::TensorOptions().device(device)) * legal.sum(1, true);
    return legal.cumsum(1).gt(rank).to(torch::kLong).argmax(1);
}

torch::Tensor anet::rl::dqn::ActionPolicy::MakeEpsilonGreedyAction(const torch::Tensor& greedy_action, float epsilon, int64_t num_envs, int64_t n_actions, std::shared_ptr<anet::RandomGenerator> rnd, const torch::Tensor& legal) const
{
    ANET_PROFILE_FUNC();

    // epsilongがゼロ(十分小さい)場合はGreedy（乱数生成影響を排除）
    if (epsilon <= std::numeric_limits<float>::epsilon()) {
        return greedy_action;
    }

    auto device = greedy_action.device();
    auto gen = rnd->GetTorchGenerator(device);

    // ランダム選択するActionをマスクとして選択（εを使って）
    auto mask = torch::rand({ num_envs }, gen, torch::TensorOptions().device(device)).lt(epsilon);    // mask: (N) bool, GPU上で生成

    // ランダム選択対象のアクションについて、乱数でアクション決定
    auto random_actions = DrawRandomActions(num_envs, n_actions, device, gen, legal);

    // actions: where(mask, random_actions, greedy)
    auto actions = torch::where(mask, random_actions, greedy_action);

    return actions;
}

torch::Tensor anet::rl::dqn::ActionPolicy::MakeEpsilonGreedyAction(
    const torch::Tensor& greedy_action, const torch::Tensor& epsilon_tensor, int64_t num_envs, int64_t n_actions, std::shared_ptr<anet::RandomGenerator> rnd, const torch::Tensor& legal) const
{
    ANET_PROFILE_FUNC();

    if (epsilon_tensor.dim() != 1 || epsilon_tensor.size(0) != num_envs) {
        ANET_SYSTEM_ERROR("Vectorized epsilon shape mismatch. expected=[" << num_envs << "] actual=" << epsilon_tensor.sizes());
    }

    auto device = greedy_action.device();
    auto gen = rnd->GetTorchGenerator(device);
    auto epsilon = epsilon_tensor.device() == device ? epsilon_tensor : epsilon_tensor.to(device);

    auto mask = torch::rand({ num_envs }, gen, torch::TensorOptions().device(device)).lt(epsilon);
    auto random_actions = DrawRandomActions(num_envs, n_actions, device, gen, legal);
    return torch::where(mask, random_actions, greedy_action);
}

std::shared_ptr<DQNActionInfo> anet::rl::dqn::ActionPolicy::MakeActionInfo(const torch::Tensor& action_values, const torch::Tensor& q_values, const torch::Tensor& q_quantiles, const torch::Tensor& legal) const
{
    ANET_PROFILE_FUNC();

    auto action_info = std::make_shared<DQNActionInfo>(action_values);
    auto& aux = action_info->GetAuxData();

    // aux[max_q]
    if (legal.defined()) aux[ObsKeys::kActionMask] = legal;
    auto max_q = ComputeLegalMax(q_values, legal).detach();
    aux["max_q"] = max_q;
    aux[DQNActionInfo::kActionQValuesAuxKey] = q_values;
    aux["q_quantiles"] = q_quantiles;
    aux["raw_actions"] = action_values;

    // QRの固定quantile列はtau順のfull distributionとしてそのまま診断へ使う。
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeQr && q_quantiles.defined()) {
        AttachQuantileTailPolicyDiagnostics(action_info, q_quantiles);
    }

    return action_info;
}

void anet::rl::dqn::ActionPolicy::UpdateEpsilon(step_t step, bool is_uqe)
{
    if (IsSpatialExplorationEnabled()) {
        auto& ladder = is_uqe ? uqe_epsilon_ladder_ : epsilon_ladder_;
        ladder->Update(step);
        (is_uqe ? spatial_uqe_eps_tensor_ : spatial_eps_tensor_) = ladder->Tensor();
        current_epsilon_ = ladder->Mean();
    } else {
        current_epsilon_ = epsilon_schedule_->Evaluate(step);
    }
}

std::optional<float> anet::rl::dqn::ActionPolicy::GetScalar(const std::string& key, int64_t index) const
{
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    constexpr const char* kMetricKeys[] = {"epsilon", kUqeTauMetricKey, "uqe_epsilon", "epsilon_lane_min", "epsilon_lane_max", "uqe_epsilon_lane_min", "uqe_epsilon_lane_max", "uqe_tau_lane_min", "uqe_tau_lane_max"};
    const auto* epsilon = uses_uqe_ ? uqe_epsilon_ladder_.get() : epsilon_ladder_.get();
    if (key == kMetricKeys[0]) return current_epsilon_;
    if (key == kMetricKeys[1]) return uses_uqe_ && !thompson_ ? current_uqe_tau_ : kNaN;
    if (key == kMetricKeys[2]) return uses_uqe_ ? current_epsilon_ : kNaN;
    if (key == kMetricKeys[3]) return epsilon ? epsilon->Min() : current_epsilon_;
    if (key == kMetricKeys[4]) return epsilon ? epsilon->Max() : current_epsilon_;
    if (key == kMetricKeys[5]) return uses_uqe_ ? (epsilon ? epsilon->Min() : current_epsilon_) : kNaN;
    if (key == kMetricKeys[6]) return uses_uqe_ ? (epsilon ? epsilon->Max() : current_epsilon_) : kNaN;
    if (key == kMetricKeys[7]) return tau_ladder_ ? tau_ladder_->Min() : (uses_uqe_ && !thompson_ ? current_uqe_tau_ : kNaN);
    if (key == kMetricKeys[8]) return tau_ladder_ ? tau_ladder_->Max() : (uses_uqe_ && !thompson_ ? current_uqe_tau_ : kNaN);
    return std::nullopt;
}


// ======================================================
// EpsilonGreedyActionPolicy
// ======================================================

anet::rl::dqn::EpsilonGreedyActionPolicy::EpsilonGreedyActionPolicy(
    const ActionPolicyConfig& config, bool enable_spatial_exploration, int64_t num_envs, const torch::Device& device)
    : ActionPolicy(config, enable_spatial_exploration, num_envs, device)
{
    if (IsSpatialExplorationEnabled())
        epsilon_ladder_ = std::make_unique<SpatialLadderSchedule>(config.spatial.epsilon, config.spatial.scale, num_envs,
            device, config.full_keys.GetFullKey("spatial.scale"));
    if (!IsSpatialExplorationEnabled()) epsilon_schedule_.emplace(config.epsilon);
    UpdateEpsilon(0);
}

void anet::rl::dqn::EpsilonGreedyActionPolicy::UpdateSchedule(const StepCounts& counts)
{
    UpdateEpsilon(counts.exp_step);
}

std::shared_ptr<DQNActionInfo> EpsilonGreedyActionPolicy::SelectAction(const anet::TensorDict& obs, bool greedy_only,
    const DqnForwardExecutor& forward, std::shared_ptr<anet::RandomGenerator> rnd, const anet::nn::NetworkForwardCallInfo& info, anet::ForwardCapture* capture,
    const DiagnosticActionEvaluation* evaluation, const torch::Tensor& additional_taus) const
{
    ANET_PROFILE_FUNC();

    torch::NoGradGuard grad_guard;
    torch::ScalarType amp_dtype = config_.use_amp_bf16 ? torch::kBFloat16 : torch::kHalf;
    anet::Autocast cast_guard(obs.device(), config_.use_amp && evaluation == nullptr, amp_dtype);

    // IQNではpolicy自身のtau ruleでサンプルし、QR/TDは従来入力をそのまま使う。
    anet::TensorDict out;
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        auto taus = evaluation
            ? MakeTauMidpointPositions(evaluation->num_taus, torch::TensorOptions().dtype(torch::kFloat32).device(obs.device()))
                .unsqueeze(0).expand({ obs.Size(0), evaluation->num_taus })
            : GenerateTaus(obs.Size(0), config_.tau_rule.num_taus, config_.tau_rule.sample_mode,
                0.0f, 1.0f, obs.device(), *rnd);
        out = ForwardForActionWithTaus(obs, taus, forward, info, capture, additional_taus);
    } else {
        out = ForwardForAction(obs, forward, info, capture);
    }
    auto q_values = out.At("q");
    torch::Tensor q_quantiles;
    if (out.Contains("q_dist")) {
        q_quantiles = out.At("q_dist");
        if (additional_taus.defined()) {
            q_quantiles = q_quantiles.narrow(-1, 0, q_quantiles.size(-1) - additional_taus.size(1));
            q_values = q_quantiles.mean(-1);
        }
    }

    // Q値GreedyなActionを生成
    const auto legal = forward.ReadMask(obs, q_values.size(1));
    auto greedy_action = SelectLegalArgmax(q_values, legal);

    // Greedy指定ならargmxを返す
    if (evaluation) {
        auto result = std::make_shared<DQNActionInfo>(greedy_action);
        result->forward_output = std::move(out);
        return result;
    }
    const auto actions = ApplyEpsilonExploration(greedy_action, q_values, greedy_only, rnd, legal);
    auto action_info = MakeActionInfo(actions, q_values, q_quantiles, legal);
    action_info->forward_output = std::move(out);
    return action_info;
}


// ======================================================
// UQEActionPolicy
// ======================================================

anet::rl::dqn::UQEActionPolicy::UQEActionPolicy(
    const ActionPolicyConfig& config, bool enable_spatial_exploration, int64_t num_envs, const torch::Device& device)
    : ActionPolicy(config, enable_spatial_exploration, num_envs, device)
{
    uses_uqe_ = true;
    if (IsSpatialExplorationEnabled()) {
        const auto scale_key = config.full_keys.GetFullKey("spatial.scale");
        uqe_epsilon_ladder_ = std::make_unique<SpatialLadderSchedule>(config.spatial.uqe.epsilon, config.spatial.scale, num_envs, device, scale_key);
        tau_ladder_ = std::make_unique<SpatialLadderSchedule>(config.spatial.uqe.tau, config.spatial.scale, num_envs, device, scale_key);
    }
    if (!IsSpatialExplorationEnabled()) {
        epsilon_schedule_.emplace(config.uqe.epsilon);
        if (!config.IsThompsonSampling()) tau_schedule_.emplace(config.uqe.tau);
    }
    if (!tau_schedule_ && !IsSpatialExplorationEnabled()) thompson_ = true;
    UpdateEpsilon(0, true);
    UpdateTau(0);
}

void anet::rl::dqn::UQEActionPolicy::UpdateTau(step_t step)
{
    if (IsSpatialExplorationEnabled()) {
        tau_ladder_->Update(step);
        spatial_tau_tensor_ = tau_ladder_->Tensor();
        current_uqe_tau_ = tau_ladder_->Mean();
    } else if (!thompson_) {
        current_uqe_tau_ = tau_schedule_->Evaluate(step);
    }
}

void anet::rl::dqn::UQEActionPolicy::UpdateSchedule(const StepCounts& counts)
{
    UpdateEpsilon(counts.exp_step, true);
    UpdateTau(counts.exp_step);
}

/// Q分布の上位tau%(上振れ時)Q値が最大になる行動を選択する。
/// tauが大きい(1.0に近い)程、不確実だけど化ける可能性がある行動が相対的に選択されやすくなる
torch::Tensor UQEActionPolicy::MakeUQEValues(float tau, const torch::Tensor& q_quantiles) const
{
    ANET_PROFILE_FUNC();
    
    // hard方策の演算順を維持し、soft方策とも同じ経験分位計算を共有する。
    return MakeRiskBiasedScore(tau, q_quantiles, config_.uqe.use_tail_mean);
}

torch::Tensor UQEActionPolicy::MakeVectorizedUQEValues(const torch::Tensor& tau_tensor, const torch::Tensor& q_quantiles) const
{
    // q_quantiles: (N, A, n_quantiles)
    // tau_tensor:  (N, 1)  (0.0 ~ 1.0)

    if (q_quantiles.dim() != 3) {
        ANET_SYSTEM_ERROR("UQEActionPolicy::MakeVectorizedUQEValues expected q_quantiles shape [N,A,Q], actual=" << q_quantiles.sizes());
    }

    const int64_t N = q_quantiles.size(0);
    const int64_t A = q_quantiles.size(1);
    const int64_t n_quantiles = q_quantiles.size(2);
    auto device = q_quantiles.device();

    if (!tau_tensor.defined()) {
        ANET_SYSTEM_ERROR("UQEActionPolicy::MakeVectorizedUQEValues received undefined tau_tensor.");
    }
    if (tau_tensor.dim() != 2 || tau_tensor.size(0) != N || tau_tensor.size(1) != 1) {
        ANET_SYSTEM_ERROR("UQEActionPolicy::MakeVectorizedUQEValues expected tau_tensor shape [" << N << ",1], actual="
            << tau_tensor.sizes());
    }
    auto tau = tau_tensor.device() == device ? tau_tensor : tau_tensor.to(device);
    if (tau.dtype() != q_quantiles.dtype()) {
        tau = tau.to(q_quantiles.dtype());
    }

    // 最後の次元(分位点)を確実に昇順(小さい順)にソートする
    torch::Tensor sorted_quantiles = std::get<0>(q_quantiles.sort(-1, /*descending=*/false));

    // インデックスの計算 (N, 1)
    auto tau_idx = (tau * (n_quantiles - 1)).to(torch::kLong);
    tau_idx = tau_idx.clamp(0, n_quantiles - 1);

    torch::Tensor uqe_values;

    if (config_.uqe.use_tail_mean) {
        // マスクを使って平均を計算する

        // range: (1, 1, n_quantiles) -> [0, 1, 2, ...]
        auto range = torch::arange(n_quantiles, device).view({ 1, 1, -1 });

        // mask: (N, 1, n_quantiles)
        // range >= tau_idx の部分が True (1.0)
        // tau_idx は (N, 1) なので (N, 1, 1) に view して broadcast
        auto mask = range.ge(tau_idx.view({ N, 1, 1 })).to(q_quantiles.dtype());

        // 平均計算: (sum(Q * mask) / sum(mask))
        // small_epsilon を足して 0除算防止
        uqe_values = (sorted_quantiles * mask).sum(-1) / (mask.sum(-1) + 1e-6);
    } else {
        // tau_idx を (N, A, 1) に拡張
        // バッチ(N)ごとに違うインデックスだが、Action(A)に対しては同じインデックスを使う
        auto gather_idx = tau_idx.view({ N, 1, 1 }).expand({ N, A, 1 });

        // gather: dim=-1 (quantiles次元) に沿って収集
        // output: (N, A, 1) -> squeeze -> (N, A)
        uqe_values = sorted_quantiles.gather(-1, gather_idx).squeeze(-1);
    }

    return uqe_values;
}

torch::Tensor UQEActionPolicy::MakeRiskQueryTaus(int64_t batch, const torch::Device& device,
    anet::RandomGenerator* random, float lower_bound, const torch::Tensor& lane_lower_bounds,
    int64_t count, bool full_range, bool fixed_midpoint) const
{
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    if (fixed_midpoint) {
        const auto unit = MakeTauMidpointPositions(count, options);
        const auto lower = lane_lower_bounds.defined() ? lane_lower_bounds.reshape({batch, 1})
            : torch::full({batch, 1}, lower_bound, unit.options());
        return config_.uqe.use_tail_mean ? lower + (1.0f - lower) * unit.unsqueeze(0) : lower;
    }
    if (full_range)
        return GenerateTaus(batch, count, config_.tau_rule.sample_mode, 0.0f, 1.0f, device, *random);
    if (lane_lower_bounds.defined()) {
        const auto lower = lane_lower_bounds.reshape({batch});
        return config_.uqe.use_tail_mean
            ? GenerateTaus(lower, 1.0f, count, config_.tau_rule.sample_mode, *random)
            : lower.unsqueeze(1).expand({batch, count});
    }
    if (config_.uqe.use_tail_mean)
        return GenerateTaus(batch, count, config_.tau_rule.sample_mode, lower_bound, 1.0f, device, *random);
    return torch::full({batch, count}, lower_bound, options);
}

torch::Tensor UQEActionPolicy::EvaluateRiskScores(const torch::Tensor& q, const torch::Tensor& distribution,
    float lower_bound, const torch::Tensor& lane_lower_bounds) const
{
    // IQN の risk query の出力は、その範囲を平均した Q がそのまま score になる。
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) return q;
    if (lane_lower_bounds.defined()) return MakeVectorizedUQEValues(lane_lower_bounds, distribution);
    return MakeUQEValues(lower_bound, distribution);
}

static void AttachIqnPolicyDiagnostics(const std::shared_ptr<DQNActionInfo>& action_info,
    const torch::Tensor& q_values, const torch::Tensor& q_quantiles, const torch::Tensor& uqe_values,
    const torch::Tensor& full_q_values, int64_t risk_num_taus, bool estimate_margin_ratio)
{
    const auto float_options = q_values.options().dtype(torch::kFloat32);
    const auto legal = ReadActionMaskFromAux(action_info->GetAuxData());
    const auto A = q_values.size(1);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    torch::Tensor margin_ratio = torch::full({}, nan, float_options);
    if (risk_num_taus >= 2 && estimate_margin_ratio) {
        const auto risk_quantiles_float = q_quantiles.detach().to(torch::kFloat32);
        const auto uqe_values_float = uqe_values.detach().to(torch::kFloat32);
        const auto top2 = SelectLegalTopTwo(uqe_values_float, legal);
        const auto top2_values = std::get<0>(top2);
        const auto top2_indices = std::get<1>(top2);
        const auto mc_scale = risk_quantiles_float.std(/*dim=*/2, /*unbiased=*/true)
            / std::sqrt(static_cast<float>(risk_num_taus));
        const auto top2_scale = mc_scale.gather(1, top2_indices);
        const auto denominator = (top2_scale.square().sum(1)).sqrt() + 1.0e-6f;
        margin_ratio = ComputeMaskedMean((top2_values.select(1, 0) - top2_values.select(1, 1)) / denominator,
            legal.defined() ? legal.sum(1).ge(2) : torch::Tensor());
    }

    torch::Tensor disagreement = torch::full({}, nan, float_options);
    torch::Tensor full_q_margins = torch::full({ A }, nan, float_options);
    if (full_q_values.defined()) {
        const auto uqe_values_float = uqe_values.detach().to(torch::kFloat32);
        const auto full_q_values_float = full_q_values.detach().to(torch::kFloat32);
        disagreement = SelectLegalArgmax(uqe_values_float, legal).ne(SelectLegalArgmax(full_q_values_float, legal))
            .to(torch::kFloat32).mean();

        const auto full_top2 = SelectLegalTopTwo(full_q_values_float, legal);
        const auto top2_values = std::get<0>(full_top2);
        const auto top1_indices = std::get<1>(full_top2).select(1, 0).unsqueeze(1);
        const auto action_indices = torch::arange(A,
            torch::TensorOptions().dtype(torch::kInt64).device(full_q_values.device())).unsqueeze(0);
        const auto max_other = torch::where(
            action_indices.eq(top1_indices),
            top2_values.select(1, 1).unsqueeze(1),
            top2_values.select(1, 0).unsqueeze(1));
        const auto margins = full_q_values_float - max_other;
        if (legal.defined()) {
            const auto valid = legal & legal.sum(1, true).ge(2);
            full_q_margins = margins.masked_fill(~valid, 0).sum(0) / valid.sum(0);
        } else {
            full_q_margins = margins.mean(0);
        }
    }
    action_info->GetAuxData()[kIqnPolicyDiagnostics] = torch::cat({
        margin_ratio.reshape({ 1 }), disagreement.reshape({ 1 }), full_q_margins
    }).detach();
}

std::shared_ptr<DQNActionInfo> UQEActionPolicy::MakeUQEActionInfo(float tau, const torch::Tensor& tau_tensor, const anet::TensorDict& obs,
    bool greedy_only, const DqnForwardExecutor& forward, std::shared_ptr<anet::RandomGenerator> rnd, const anet::nn::NetworkForwardCallInfo& info, anet::ForwardCapture* capture,
    bool iqn_use_full_range, const DiagnosticActionEvaluation* evaluation, const torch::Tensor& additional_taus) const
{
    ANET_PROFILE_FUNC();

    torch::NoGradGuard grad_guard;
    torch::ScalarType amp_dtype = config_.use_amp_bf16 ? torch::kBFloat16 : torch::kHalf;
    anet::Autocast cast_guard(obs.device(), config_.use_amp && evaluation == nullptr, amp_dtype);

    const bool full_query = config_.full_distribution_query.enabled && evaluation == nullptr;
    // IQNでは行動scoreを作るrisk queryを先頭へ置き、任意のfull queryを後ろへ連結して1回のforwardで処理する。
    // QRではネットワークが固定quantileを返すため、tausを観測へ追加せず従来のforwardを使う。
    ANET_PROFILE_SCOPE(generate_taus);
    anet::TensorDict out;
    int64_t risk_num_taus = 0;
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        const int64_t N = obs.Size(0);
        const auto risk_count = evaluation ? (config_.uqe.use_tail_mean ? evaluation->num_taus : 1)
            : (!iqn_use_full_range && !config_.uqe.use_tail_mean && full_query ? 1 : config_.tau_rule.num_taus);
        auto risk_taus = MakeRiskQueryTaus(N, obs.device(), rnd.get(), tau, tau_tensor,
            risk_count, iqn_use_full_range, evaluation != nullptr);
        risk_num_taus = risk_taus.size(1);

        // 可視化・統計用のfull rangeはrisk queryと混ぜず、後段で切り分けられる順序で連結する。
        torch::Tensor iqn_taus = risk_taus;
        if (full_query) {
            const auto& full_rule = config_.full_distribution_query.tau_rule;
            auto full_taus = GenerateTaus(
                N, full_rule.num_taus, full_rule.sample_mode,
                0.0f, 1.0f, obs.device(), *rnd);
            iqn_taus = torch::cat({ risk_taus, full_taus }, 1);
        }

        ANET_PROFILE_SCOPE_NEXT(forward);
        out = ForwardForActionWithTaus(obs, iqn_taus, forward, info, capture, additional_taus);
    } else {
        ANET_PROFILE_SCOPE_NEXT(forward);
        out = ForwardForAction(obs, forward, info, capture);
    }
    // Headのqは連結した全tausの平均になるため、full query有効時は使わず各領域から平均を再計算する。
    ANET_PROFILE_SCOPE_NEXT(split_outputs);
    auto q_values = out.At("q");
    auto q_quantiles = out.At("q_dist");
    // primaryの選択と診断には、追加方策のqueryを混ぜない。
    if (additional_taus.defined()) {
        q_quantiles = q_quantiles.narrow(-1, 0, q_quantiles.size(-1) - additional_taus.size(1));
        q_values = q_quantiles.mean(-1);
    }
    torch::Tensor full_q_values;
    torch::Tensor full_q_quantiles;
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn && full_query) {
        full_q_quantiles = q_quantiles.slice(2, risk_num_taus);
        q_quantiles = q_quantiles.slice(2, 0, risk_num_taus);
        q_values = q_quantiles.mean(2);
        full_q_values = full_q_quantiles.mean(2);
    }

    const auto uqe_values = EvaluateRiskScores(q_values, q_quantiles, tau, tau_tensor);
    const auto legal = forward.ReadMask(obs, q_values.size(1));
    auto uqe_action_values = SelectLegalArgmax(uqe_values, legal);
    if (evaluation) {
        auto result = std::make_shared<DQNActionInfo>(uqe_action_values);
        result->forward_output = std::move(out);
        result->risk_num_taus = risk_num_taus;
        result->selection_taus = tau_tensor;
        return result;
    }

    const auto actions = ApplyEpsilonExploration(uqe_action_values, q_values, greedy_only, rnd, legal);

    // q_quantilesは行動選択に使ったrisk分布、full_q_quantilesは独立した観測用分布として公開する。
    // どちらも同一forward由来なので、EvalActionPanelやmetricのための追加forwardは発生しない。
    auto action_info = MakeActionInfo(actions, q_values, q_quantiles, legal);
    action_info->forward_output = std::move(out);
    action_info->risk_num_taus = risk_num_taus;
    action_info->selection_taus = tau_tensor;
    action_info->GetAuxData()["uqe_values"] = uqe_values.detach();
    if (full_q_quantiles.defined()) {
        action_info->GetAuxData()["full_q_values"] = full_q_values.detach();
        action_info->GetAuxData()["full_q_quantiles"] = full_q_quantiles.detach();
        if (config_.full_distribution_query.tau_rule.sample_mode == "fixed") {
            AttachQuantileTailPolicyDiagnostics(action_info, full_q_quantiles);
        }
    }

    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        ANET_PROFILE_SCOPE_NEXT(policy_diagnostics);
        AttachIqnPolicyDiagnostics(action_info, q_values, q_quantiles, uqe_values, full_q_values,
            risk_num_taus, config_.uqe.use_tail_mean || iqn_use_full_range);
    }
    return action_info;
}

std::shared_ptr<DQNActionInfo> UQEActionPolicy::SelectAction(const anet::TensorDict& obs, bool greedy_only,
    const DqnForwardExecutor& forward, std::shared_ptr<anet::RandomGenerator> rnd, const anet::nn::NetworkForwardCallInfo& info, anet::ForwardCapture* capture,
    const DiagnosticActionEvaluation* evaluation, const torch::Tensor& additional_taus) const
{
    if (IsSpatialExplorationEnabled()) {
        const int64_t N = obs.Size(0);
        auto tau_tensor = GetSpatialTauTensor(N, obs.device()).view({ N, 1 });
        return MakeUQEActionInfo(0.0f, tau_tensor, obs, greedy_only, forward, rnd, info, capture, false, evaluation, additional_taus);
    }
    return MakeUQEActionInfo(current_uqe_tau_, torch::Tensor(), obs, greedy_only, forward, rnd, info, capture, false, evaluation, additional_taus);
}


// ======================================================
// ThompsonSamplingActionPolicy
// ======================================================

anet::rl::dqn::ThompsonSamplingActionPolicy::ThompsonSamplingActionPolicy(
    const ActionPolicyConfig& config, bool enable_spatial_exploration, int64_t num_envs, const torch::Device& device)
    : UQEActionPolicy(config, enable_spatial_exploration, num_envs, device)
{
    thompson_ = true;
}

void anet::rl::dqn::ThompsonSamplingActionPolicy::UpdateSchedule(const StepCounts& counts)
{
    UpdateEpsilon(counts.exp_step, true);
    if (IsSpatialExplorationEnabled()) UpdateTau(counts.exp_step);
}

std::shared_ptr<DQNActionInfo> ThompsonSamplingActionPolicy::SelectAction(const anet::TensorDict& obs, bool greedy_only,
    const DqnForwardExecutor& forward, std::shared_ptr<anet::RandomGenerator> rnd, const anet::nn::NetworkForwardCallInfo& info, anet::ForwardCapture* capture,
    const DiagnosticActionEvaluation* evaluation, const torch::Tensor& additional_taus) const
{
    if (evaluation) ANET_SYSTEM_ERROR("Replay fit requires a deterministic target policy; ThompsonSampling is unsupported.");
    // ランダムな Tau をバッチサイズ分生成 (N, 1)
    const int64_t N = obs.Size(0);
    auto device = obs.device();
    if (IsSpatialExplorationEnabled()) {
        auto tau_tensor = GetSpatialTauTensor(N, device).view({ N, 1 });
        return MakeUQEActionInfo(0.0f, tau_tensor, obs, greedy_only, forward, rnd, info, capture, false, nullptr, additional_taus);
    }

    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) {
        return MakeUQEActionInfo(
            0.0f, torch::Tensor(), obs, greedy_only, forward, rnd, info, capture,
            /*iqn_use_full_range=*/true, nullptr, additional_taus);
    }

    auto gen = rnd->GetTorchGenerator(device);
    auto tau_tensor = torch::rand({ N, 1 }, gen, torch::TensorOptions().device(device));

    // tau_tensor(ランダム)でUQE適用
    return MakeUQEActionInfo(0.0f, tau_tensor, obs, greedy_only, forward, rnd, info, capture, false, nullptr, additional_taus);
}

torch::Tensor ActionPolicy::MakeValueQueryTaus(int64_t batch, const torch::Device& device, anet::RandomGenerator& random) const
{
    if (config_.quantile_mode != ActionPolicyConfig::kQuantileModeIqn) return {};
    // 平均方策はprimaryのrisk範囲によらずfull rangeを問い合わせる。
    return GenerateTaus(batch, config_.tau_rule.num_taus, config_.tau_rule.sample_mode, 0.0f, 1.0f, device, random);
}

torch::Tensor UQEActionPolicy::MakeValueQueryTaus(int64_t batch, const torch::Device& device, anet::RandomGenerator& random) const
{
    if (config_.quantile_mode != ActionPolicyConfig::kQuantileModeIqn) return {};
    if (config_.IsThompsonSampling() && !IsSpatialExplorationEnabled()) {
        return MakeRiskQueryTaus(batch, device, &random, 0.0f, {}, config_.tau_rule.num_taus, true, false);
    }
    // 専用方策の query は、共通下限でも lane ごとの Tensor で範囲を指定する。
    const auto lower = IsSpatialExplorationEnabled() ? GetSpatialTauTensor(batch, device)
        : torch::full({batch}, current_uqe_tau_, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    return MakeRiskQueryTaus(batch, device, &random, current_uqe_tau_, lower, config_.tau_rule.num_taus, false, false);
}

torch::Tensor ActionPolicy::MakeActionScores(const torch::Tensor& q, const torch::Tensor&,
    const torch::Tensor&) const
{
    return q;
}

torch::Tensor ActionPolicy::ApplyEpsilonExploration(const torch::Tensor& greedy, const torch::Tensor& q,
    bool greedy_only, const std::shared_ptr<anet::RandomGenerator>& random, const torch::Tensor& legal) const
{
    if (greedy_only) return greedy;
    const auto lanes = q.size(0);
    const auto actions = q.size(1);
    if (IsSpatialExplorationEnabled())
        return MakeEpsilonGreedyAction(greedy, GetSpatialEpsilonTensor(lanes, q.device(), uses_uqe_), lanes, actions, random, legal);
    return MakeEpsilonGreedyAction(greedy, current_epsilon_, lanes, actions, random, legal);
}

torch::Tensor ActionPolicy::SelectFromValues(const torch::Tensor& q, const torch::Tensor&,
    std::shared_ptr<anet::RandomGenerator> random, bool greedy_only, const torch::Tensor&, const torch::Tensor& legal) const
{
    return ApplyEpsilonExploration(SelectLegalArgmax(q, legal), q, greedy_only, random, legal);
}

torch::Tensor UQEActionPolicy::MakeActionScores(const torch::Tensor& q, const torch::Tensor& distribution,
    const torch::Tensor& selection_taus) const
{
    if (config_.quantile_mode == ActionPolicyConfig::kQuantileModeIqn) return q;
    torch::Tensor lower;
    if (IsSpatialExplorationEnabled()) {
        lower = selection_taus.defined() ? selection_taus : GetSpatialTauTensor(q.size(0), q.device()).unsqueeze(1);
    } else if (config_.IsThompsonSampling()) {
        ANET_CHECK_MSG(selection_taus.defined(), "Thompson action scores require previously sampled selection_taus.");
        lower = selection_taus;
    }
    return EvaluateRiskScores(q, distribution, current_uqe_tau_, lower);
}

torch::Tensor UQEActionPolicy::SelectFromValues(const torch::Tensor& q, const torch::Tensor& distribution,
    std::shared_ptr<anet::RandomGenerator> random, bool greedy_only, const torch::Tensor& selection_taus, const torch::Tensor& legal) const
{
    auto taus = selection_taus;
    if (!taus.defined() && config_.IsThompsonSampling() && !IsSpatialExplorationEnabled()
        && config_.quantile_mode != ActionPolicyConfig::kQuantileModeIqn)
        taus = torch::rand({q.size(0), 1}, random->GetTorchGenerator(q.device()), q.options());
    const auto greedy = SelectLegalArgmax(MakeActionScores(q, distribution, taus), legal);
    return ApplyEpsilonExploration(greedy, q, greedy_only, random, legal);
}


// ======================================================
// Actor
// ======================================================

anet::TensorDict anet::rl::dqn::SelectFrameKeys(const anet::TensorDict& observations, const anet::TensorSpecMap& frame_specs)
{
    ANET_PROFILE_FUNC();
    // 元の Tensor を共有し、Frame に無いキーを転送対象に含めない。
    anet::TensorDict frame;
    for (const auto& [key, spec] : frame_specs) {
        if (!observations.Contains(key)) ANET_SYSTEM_ERROR("Missing Frame observation key='" << key << "'.");
        frame.Set(key, observations.At(key));
    }
    return frame;
}

Actor::Actor(std::shared_ptr<ActionPolicy> policy,
    std::shared_ptr<anet::SpecForwarder> perception,
    torch::Device device,
    std::optional<seed_t> seed,
    std::shared_ptr<std::shared_mutex> mutex,
    std::shared_ptr<anet::nn::Network> network,
    std::shared_ptr<anet::nn::Network> src_network,
    const anet::nn::NetworkForwardConfig& forward_config,
    ActorActionValueConfig action_value, ActorQHintConfig hint,
    std::optional<anet::ProfiledValueConfig<step_t>> snapshot_sync_interval,
    bool emit_snapshot_metrics, std::optional<SkipActorResources> skip,
    const anet::TensorSpecMap& frame_specs, int num_lanes, const anet::TensorSpecMap& action_specs,
    bool accepts_inactive_rows, const ActionSpec& action_spec, std::string actor_key,
    const anet::TensorSpecMap& observation_specs, std::vector<std::string> optional_observation_keys)
    : RandomHolder(seed), policy_(std::move(policy)), perception_(std::move(perception)), frame_specs_(frame_specs)
    , observation_specs_(observation_specs.empty() ? frame_specs : observation_specs)
    , optional_observation_keys_(std::move(optional_observation_keys))
    , accepts_inactive_rows_(accepts_inactive_rows), action_spec_(action_spec)
    , device_(device), mutex_(std::move(mutex))
    , network_(std::move(network)), src_network_(std::move(src_network))
    , action_value_config_(std::move(action_value))
    , hint_config_(std::move(hint))
    , gamma_(action_value_config_.gamma)
    , intrinsic_gamma_(action_value_config_.intrinsic_gamma)
    , intrinsic_beta_(action_value_config_.beta)
    , munchausen_alpha_(action_value_config_.munchausen.alpha)
    , munchausen_entropy_tau_(action_value_config_.munchausen.entropy_tau)
    , emit_snapshot_metrics_(emit_snapshot_metrics)
    , skip_(std::move(skip))
{
    // 呼び出しのたびに設定を引かず、無効な行を扱えない最初の理由を保持する。
    if (accepts_inactive_rows_) {
        const auto lookback = perception_ ? anet::GetSeriesLookback(perception_->GetRequiredSeries()) : 0;
        const auto& data = forward_config.GetConfigData();
        if (lookback > 0) {
            inactive_row_restriction_ = "Perception reads history: lookback=" + std::to_string(lookback)
                + " actor_key=" + actor_key;
        } else if (skip_) {
            inactive_row_restriction_ = skip_->enabled_key + "=true";
        } else if (anet::nn::LinearProjectionModule::HoldsNoiseForEpisode(forward_config)) {
            inactive_row_restriction_ = data.GetFullKey("noisy.hold") + "=episode";
        }
    }
    if (perception_) {
        // 要求範囲に合わせて履歴を確保し、行動が必要な場合だけ未行動の列を用意する。
        series_ranges_ = perception_->GetRequiredSeries();
        anet::RequireSameSpecs(perception_->GetInputSpecs(), anet::MakeSeriesSpecs(frame_specs_, action_specs, series_ranges_),
            anet::SpecMatch::All, "Actor series input");
        if (!series_ranges_.empty()) {
            history_.emplace(1 + anet::GetSeriesLookback(series_ranges_), true, num_lanes);
            for (const auto& [key, spec] : frame_specs_) frame_keys_.push_back(key);
            if (std::ranges::find(series_ranges_, kActionSeriesKey, &anet::SeriesRange::key) != series_ranges_.end()) {
                const auto dtype = action_specs.at(kActionSeriesKey).dtype;
                unwritten_actions_ = torch::full({num_lanes}, -1, torch::TensorOptions().dtype(dtype).device(device_));
            }
        }
    }
    // 設定の実行可否は計算部品へ委譲し、既存のacting/τ RNGとは独立した箱を作る。
    actor_forward_ = network_->CreateForwardExecutor(forward_config, anet::nn::NetworkForwardClock::kContinuingRows,
            anet::SeedMaker(GetSeed()).MakeNamedSeed("network_forward"));
    if (skip_) {
        const anet::SeedMaker seeds(GetSeed());
        skip_forward_ = skip_->network->CreateForwardExecutor(*skip_->forward_config, anet::nn::NetworkForwardClock::kContinuingRows,
            seeds.MakeNamedSeed(kSkipForwardSeed));
        skip_random_ = std::make_shared<anet::RandomGenerator>(seeds.MakeNamedSeed(kSkipPolicySeed));
        if (skip_->max_length_mode == DQNActorConfig::kMaxLengthVariable) {
            if (!skip_->max_length) ANET_SYSTEM_ERROR("Skip Actor " << skip_->actor_keys.GetFullKey("skip.max_length_mode")
                << "=variable requires " << skip_->actor_keys.GetFullKey("skip.max_length") << ".");
            auto length = *skip_->max_length;
            length.min_value = 1;
            length.max_value = skip_->config.max_length;
            skip_max_length_.emplace(std::move(length));
        }
    }
    if (snapshot_sync_interval.has_value()) {
        snapshot_sync_interval_.emplace(std::move(*snapshot_sync_interval));
    }
}

std::optional<torch::Device> Actor::RequestDiagnosticInput(std::weak_ptr<const ActorInputRequest> request)
{
    diagnostic_request_ = std::move(request);
    return device_;
}

bool Actor::AttachSyncFollower(std::weak_ptr<ActorSyncFollower> follower)
{
    // source と共有するActorは同期せず、呼び出し側が直接読む契約を選ぶ。
    if (network_ == src_network_) return false;
    sync_followers_.push_back(std::move(follower));
    return true;
}

void Actor::CopySourceNetwork() const
{
    if (network_ == src_network_) {
        return;
    }

    // Learner更新と同じAgent mutexでsourceを保護してsnapshotへ複製する。
    std::shared_lock<std::shared_mutex> lock(*mutex_);
    src_network_->CopyTo(*network_);
    network_->eval();
    if (skip_) {
        skip_->source->CopyTo(*skip_->network);
        skip_->network->eval();
    }
    // network と同じ時点のsourceを読ませ、寿命の切れた相手は取り除く。
    std::erase_if(sync_followers_, [](const auto& weak) {
        const auto follower = weak.lock();
        if (!follower) return true;
        follower->OnActorSync();
        return false;
    });
}

void Actor::UpdateSnapshot(const StepCounts& step) const
{
    if (!snapshot_sync_interval_.has_value()) {
        return;
    }

    // exp_stepで現在周期を評価してから、強制同期後のage基準を現在actionへ合わせる。
    snapshot_sync_interval_->Update(step.exp_step);
    if (reset_snapshot_age_on_next_action_) {
        last_snapshot_sync_train_step_ = step.train_step;
        reset_snapshot_age_on_next_action_ = false;
    }

    // 現在ageが評価済み周期へ到達したaction境界でsnapshotを更新する。
    const auto snapshot_age = step.train_step - last_snapshot_sync_train_step_;
    if (snapshot_age >= snapshot_sync_interval_->Value()) {
        CopySourceNetwork();
        ResetSessionDiagnostics();
        last_snapshot_sync_train_step_ = step.train_step;
    }
}

std::shared_ptr<anet::rl::BatchActionInfo> Actor::MakeAction(const StepCounts& step, const anet::rl::BatchState& state, const anet::rl::MakeActionOptions& options) const
{
    ANET_PROFILE_FUNC();
    torch::NoGradGuard ng;
    // 有効な行の乱数の順番を保つため、行を詰めずに無効な行の合法手だけを補う。
    std::optional<BatchState> adjusted;
    if (!accepts_inactive_rows_) {
        state.RequireAllRowsActive("dqn::Actor::MakeAction");
    } else if (const auto rows = state.ReadActiveRows(); rows && !rows->all().item<bool>()) {
        const auto inactive = rows->logical_not();
        if (!inactive_row_restriction_.empty()) {
            ANET_SYSTEM_ERROR("Inactive row is unsupported with " << inactive_row_restriction_
                << " lane=" << inactive.nonzero()[0].item<int64_t>());
        }
        if (options.forced_actions) {
            options.forced_actions->Validate(action_spec_, rows->size(0));
            const auto invalid = inactive & options.forced_actions->MakeMask(rows->size(0), torch::kCPU);
            if (invalid.any().item<bool>()) {
                ANET_SYSTEM_ERROR("Invalid forced action on inactive row. lane=" << invalid.nonzero()[0].item<int64_t>());
            }
        }
        if (state.obs.Contains(ObsKeys::kActionMask)) {
            const auto& mask = state.obs.At(ObsKeys::kActionMask);
            ANET_CHECK_MSG(mask.dim() == 2 && mask.size(0) == rows->size(0),
                "Invalid action_mask " << mask.sizes() << " expected [" << rows->size(0) << ", actions].");
            adjusted.emplace(state);
            adjusted->obs.Set(ObsKeys::kActionMask, mask.masked_fill(inactive.to(mask.device()).unsqueeze(1), 1));
        }
    }
    const auto& input = adjusted ? *adjusted : state;
    if (state.obs.Contains(ObsKeys::kActionMask) && (!perception_ || perception_->GetOutputSpecs().contains(ObsKeys::kActionMask))) {
        // Runner を経ない直接の強制も、履歴や skip の残りを変える前に検査する。
        ANET_CHECK_MSG(frame_specs_.contains(ObsKeys::kActionMask), "Missing Env spec for " << ObsKeys::kActionMask);
        const auto& spec = frame_specs_.at(ObsKeys::kActionMask);
        ValidateLegalRows(input, perception_.get(), spec.shape.at(0), false, options.forced_actions);
    }

    // 方策状態はActorの実行境界だけで更新する。
    policy_->UpdateSchedule(step);
    if (skip_ && skip_->policy != policy_) skip_->policy->UpdateSchedule(step);
    if (skip_max_length_) skip_max_length_->Update(step.exp_step);

    // action forwardより前にTrain Actor network snapshotを必要な場合だけ同期する。
    UpdateSnapshot(step);

    // 履歴を使わない Perception も初回に必須キーを照合する。
    const bool filter = perception_ && frame_specs_.size() != observation_specs_.size();
    const bool first_frame = history_ ? history_->GetLatestTime(0) < 0 : perception_ && forward_clock_ == 0;
    torch::Tensor starts;
    if (history_ || (filter && first_frame)) {
        starts = state.episode_start.contiguous();
        if (!starts.device().is_cpu() || starts.scalar_type() != torch::kBool || starts.dim() != 1) {
            ANET_SYSTEM_ERROR("Actor episode_start must be a one-dimensional CPU bool tensor.");
        }
    }
    if (first_frame) {
        // 履歴もキーの除外もない場合は、開始の印が CUDA 上でも行数だけで照合できる。
        const auto lanes = state.episode_start.size(0);
        anet::TensorSpecMap observed;
        for (const auto& [key, value] : state.obs) {
            if (!value.defined() || value.dim() == 0 || value.size(0) != lanes) {
                ANET_SYSTEM_ERROR("Actor frame key='" << key << "' must have " << lanes << " rows.");
            }
            observed.emplace(key, anet::TensorSpec{
                .shape = value.sizes().slice(1).vec(), .dtype = value.scalar_type()});
        }
        // 届いた任意キーは通常どおり照合する。必須キーの欠落は件数の差より先に名前で知らせる。
        auto expected = observation_specs_;
        for (const auto& key : optional_observation_keys_) {
            if (!observed.contains(key)) expected.erase(key);
        }
        for (const auto& [key, spec] : expected) {
            if (!observed.contains(key))
                ANET_SYSTEM_ERROR("Actor frame key='" << key << "' is missing; expected a declared observation.");
        }
        anet::RequireSameSpecs(expected, observed, anet::SpecMatch::ShapeAndDtype, "Actor frame");
    }

    // Frame に残るキーだけを device へ移し、開始の印は CPU で読む。
    auto perception = filter
        ? SelectFrameKeys(input.obs, frame_specs_).To(device_, /*non_blocking=*/true)
        : input.obs.To(device_, /*non_blocking=*/static_cast<bool>(perception_));
    std::vector<anet::LaneTimeIndex> bases;
    if (history_) {
        const auto lanes = starts.size(0);
        // Actor を途中から使い始めた場合も、初回の観測で存在しない履歴を埋める。
        std::vector<uint8_t> marks(lanes, first_frame);
        if (!first_frame) std::copy_n(starts.const_data_ptr<bool>(), lanes, marks.begin());
        if (unwritten_actions_.defined()) perception.Set(kActionSeriesKey, unwritten_actions_);
        history_->Append(perception, marks);
        bases.reserve(lanes);
        for (int64_t lane = 0; lane < lanes; ++lane)
            bases.push_back({.lane = lane, .time = history_->GetLatestTime(lane)});
        perception = history_->Take(bases, frame_keys_, series_ranges_);
    }
    if (perception_) perception = perception_->Forward(perception);

    // 行動選択の時計を進め、同じ選択内の全forwardへ不透明な実行情報を渡す。
    const anet::nn::NetworkForwardCallInfo forward_info({
        .clock = ++forward_clock_, .episode_start = state.episode_start});

    // 行動選択
    std::optional<anet::ForwardCapture> capture;
    if (options.nn_trace) capture.emplace(std::vector<std::string>{std::string(anet::nn::kNnTracePrefix)});
    const auto additional_taus = skip_ && !skip_->shared_policy
        ? skip_->policy->MakeValueQueryTaus(perception.Size(0), device_, *skip_random_) : torch::Tensor();
    const auto dedicated_tau_count = additional_taus.defined() ? additional_taus.size(1) : 0;
    // skip 中も両網を全 lane で forward する（高速化は非ゴール）。Runner へ返す行動だけを継続値にする。
    std::shared_ptr<DQNActionInfo> act_info;
    const float action_beta = action_value_config_.decomposed ? intrinsic_beta_.Evaluate(step.exp_step) : 0.0f;
    const DqnForwardExecutor action_forward(*actor_forward_, action_value_config_.decomposed
        ? std::optional<float>(action_beta) : std::nullopt,
        action_value_config_.use_tbo, action_value_config_.tbo_epsilon, perception_.get());
    if (network_ != src_network_) {
        // Clone済み: 自分専用のネットワークなので排他不要
        act_info = policy_->SelectAction(perception, false, action_forward, rnd_, forward_info, capture ? &*capture : nullptr, nullptr, additional_taus);
        // 行動 forward の直後に取り出し、skip 側の forward へ持ち越さない。
        if (capture) {
            anet::rl::AppendNnTraceAux(act_info->GetAuxData(), *capture);
            capture.reset();
        }
        if (skip_) act_info = ApplySkip(std::move(act_info), perception, state.episode_start, forward_info, dedicated_tau_count,
            options.forced_actions);
    } else {
        // Clone無し（直列モード）: Learnerの更新と競合しないようSharedLock
        std::shared_lock<std::shared_mutex> lock(*mutex_);
        act_info = policy_->SelectAction(perception, false, action_forward, rnd_, forward_info, capture ? &*capture : nullptr, nullptr, additional_taus);
        // 行動 forward の直後に取り出し、skip 側の forward へ持ち越さない。
        if (capture) {
            anet::rl::AppendNnTraceAux(act_info->GetAuxData(), *capture);
            capture.reset();
        }
        if (skip_) act_info = ApplySkip(std::move(act_info), perception, state.episode_start, forward_info, dedicated_tau_count,
            options.forced_actions);
    }
    // 履歴と直前の行動を反映した同じ入力を渡す。Tensor のデータは共有する。
    if (const auto request = diagnostic_request_.lock(); request && request->active)
        act_info->diagnostic_input_ = std::make_shared<const anet::TensorDict>(perception);
    if (!skip_ && options.forced_actions) act_info->ApplyForcedActions(*options.forced_actions);
    if (unwritten_actions_.defined()) {
        // 継続行動と強制行動を反映した、Env へ返す番号を保存する。
        history_->Write(kActionSeriesKey, bases, act_info->GetAction().to(device_, /*non_blocking=*/true));
    }
    if (action_value_config_.decomposed) {
        // IQNの追加full queryを、行動のrisk領域と初期優先度の近似へ混ぜない。
        const auto component = [&](const std::string& q_key, const std::string& dist_key) {
            auto distribution = act_info->forward_output.Contains(dist_key) ? act_info->forward_output.At(dist_key) : torch::Tensor();
            if (distribution.defined() && act_info->risk_num_taus > 0)
                distribution = distribution.narrow(2, 0, act_info->risk_num_taus);
            const auto values = distribution.defined() ? distribution.mean(2) : act_info->forward_output.At(q_key);
            return std::pair(values, distribution);
        };
        const auto [external_q, external_dist] = component(DecomposedHeadFactory::kExtrinsicQOutputKey, DecomposedHeadFactory::kExtrinsicQDistOutputKey);
        const auto [internal_q, internal_dist] = component(DecomposedHeadFactory::kIntrinsicQOutputKey, DecomposedHeadFactory::kIntrinsicQDistOutputKey);
        act_info->GetAuxData()[kExtrinsicQValues] = external_q;
        act_info->GetAuxData()[kIntrinsicQValues] = internal_q;
        act_info->GetAuxData()[kExtrinsicActionScores] = policy_->MakeActionScores(external_q, external_dist, act_info->selection_taus);
        act_info->GetAuxData()[kCombinedActionScores] = policy_->MakeActionScores(act_info->GetAuxData().at(DQNActionInfo::kActionQValuesAuxKey),
            act_info->GetAuxData().at(kActionQQuantilesAuxKey), act_info->selection_taus);
        const auto legal = ReadActionMaskFromAux(act_info->GetAuxData());
        auto diagnostics = MakeValueSelectionDiagnostics(act_info->forward_output,
            action_beta, action_value_config_.use_tbo, action_value_config_.tbo_epsilon, legal);
        act_info->GetAuxData()[kValueSelectionDiagnostics] = diagnostics;
        // Actorと同じdeviceでlane×stepを足し、session末の読出しまでCPUへ戻さない。
        const auto sums = legal.defined() ? diagnostics.nansum(0) : diagnostics.sum(0);
        if (legal.defined()) {
            const auto counts = diagnostics.isnan().logical_not().sum(0);
            if (!value_selection_session_counts_.defined()) value_selection_session_counts_ = counts;
            else value_selection_session_counts_.add_(counts);
        }
        if (!value_selection_session_sums_.defined()) value_selection_session_sums_ = sums;
        else value_selection_session_sums_.add_(sums);
        value_selection_session_lane_steps_ += diagnostics.size(0);
        value_selection_session_cpu_ = torch::Tensor();
    }
    act_info->forward_output = {};
    act_info->effective_gamma = gamma_.Evaluate(step.exp_step);
    if (action_value_config_.decomposed) act_info->effective_intrinsic_gamma = intrinsic_gamma_.Evaluate(step.exp_step);
    act_info->munchausen_alpha = munchausen_alpha_.Evaluate(step.exp_step);
    act_info->munchausen_entropy_tau = munchausen_entropy_tau_.Evaluate(step.exp_step);

    // 上書き後の行動で既存 forward の平均 Q を gather し、学習 Actor の初期優先度ヒントを作る。
    if (hint_config_.enabled) {
        ANET_PROFILE_SCOPE(actor_q_hint);
        
        const auto q_it = act_info->GetAuxData().find(DQNActionInfo::kActionQValuesAuxKey);
        if (q_it == act_info->GetAuxData().end() || !q_it->second.defined()) {
            ANET_SYSTEM_ERROR("actor_approx requires ActionPolicy aux[q_values].");
        }
        const auto& q_values = q_it->second;
        const auto hint_values = ResolveActorQHintValues(act_info->GetAuxData(), action_value_config_, hint_config_,
            act_info->munchausen_alpha, act_info->munchausen_entropy_tau);
        auto hint = MakeActorQHint(q_values, act_info->GetAction(), hint_values);
        act_info->SetReplayInitialPriorityHint(ReplayInitialPriorityHint(std::move(hint)));
    }

    // AuxData の詰め込み
    // 現在actionがepisode開始直後かを、device転送せず診断用auxへ保持する。
    act_info->GetAuxData()["episode_start"] = state.episode_start;

    // DefaultDQNでは無効時もNaN、周期snapshot有効時は同期後の現在値を公開する。
    if (emit_snapshot_metrics_) {
        TrainActorSnapshotMetrics metrics;
        if (snapshot_sync_interval_.has_value()) {
            metrics.interval = static_cast<float>(snapshot_sync_interval_->Value());
            metrics.age = static_cast<float>(step.train_step - last_snapshot_sync_train_step_);
        }
        act_info->SetTrainActorSnapshotMetrics(metrics);
    }

    return act_info;
}

std::shared_ptr<DQNActionInfo> Actor::ApplySkip(std::shared_ptr<DQNActionInfo> proposal,
    const anet::TensorDict& obs, const torch::Tensor& episode_start,
    const anet::nn::NetworkForwardCallInfo& info, int64_t dedicated_tau_count,
    const std::optional<anet::rl::ForcedActions>& forced_actions) const
{
    ANET_PROFILE_FUNC();

    const auto proposed_actions = proposal->GetAction();
    const bool single = skip_->max_length_mode == DQNActorConfig::kMaxLengthSingle;

    // lane ごとに、続けている行動・残り step 数・選んだ j を保持する。
    if (!single && !skip_remaining_.defined()) {
        skip_remaining_ = torch::zeros_like(proposed_actions);
        skip_actions_ = torch::zeros_like(proposed_actions);
        skip_lengths_ = torch::ones_like(proposed_actions);
    }

    // Action形状チェック
    if (!single && skip_remaining_.sizes() != proposed_actions.sizes()) {
        ANET_SYSTEM_ERROR("Skip Actor lane count changed: actual=" << proposed_actions.sizes() << " expected=" << skip_remaining_.sizes());
    }

    // episode 開始時と残り 0 の lane だけ、新しい行動と j を判断する。
    auto decision = single ? torch::ones_like(proposed_actions, torch::kBool)
        : episode_start.to(proposed_actions.device()).logical_or(skip_remaining_.eq(0));
    if (!single) {
        const auto& aux = proposal->GetAuxData();
        if (auto it = aux.find(ObsKeys::kActionMask); it != aux.end()) {
            // 前に選んだ行動が使えなければ、この step で長さも選び直す。
            decision = decision | ~GatherSelectedActionValues(it->second, skip_actions_);
        }
    }
    // 継続中の lane は今回の提案を捨て、前に選んだ行動で上書きする。
    auto actions = single ? proposed_actions : torch::where(decision, proposed_actions, skip_actions_);

    // SKIPネットワークでforward
    const auto input = MakeSkipInput(obs, proposal->forward_output, actions, true);
    anet::Autocast amp(proposed_actions.device(), skip_->use_amp, skip_->use_amp_bf16 ? torch::kBFloat16 : torch::kHalf);
    const auto output = skip_forward_->Forward(input, info);

    // SKIP-Qを取り出す
    auto values = ReadSkipValues(output, proposal->forward_output, actions, skip_->config);
    auto q = values.At("q");
    auto distribution = values.Get("q_dist").value_or(torch::Tensor());
    // IQN の専用 query は末尾、共有 risk query は先頭を選ぶ。Dueling も同じ分位で合成済み。
    if (dedicated_tau_count > 0) {
        distribution = distribution.narrow(-1, distribution.size(-1) - dedicated_tau_count, dedicated_tau_count);
        q = distribution.mean(-1);
    } else if (skip_->shared_policy && proposal->risk_num_taus > 0 && distribution.defined()) {
        distribution = distribution.narrow(-1, 0, proposal->risk_num_taus);
        q = distribution.mean(-1);
    }

    // SKIP-Qをもとに、skip_policyを使ってSKIP長を決定
    // 上限の絞りは選択用のviewだけに適用し、診断のJ本の値は保持する。
    const auto selection_q = skip_max_length_ ? q.narrow(1, 0, skip_max_length_->Value()) : q;
    const auto selection_distribution = skip_max_length_ && distribution.defined()
        ? distribution.narrow(1, 0, skip_max_length_->Value()) : distribution;
    auto lengths = single ? torch::ones_like(proposed_actions)
        : skip_->policy->SelectFromValues(selection_q, selection_distribution, skip_random_) + 1;
    if (forced_actions) {
        // 方策の抽選後に反映し、強制した step を長さ 1 の新しい判断として扱う。
        actions = forced_actions->Apply(actions, proposal->GetAuxData().at(DQNActionInfo::kActionQValuesAuxKey).size(1));
        const auto forced_lanes = forced_actions->MakeMask(actions.size(0), actions.device());
        decision = decision.logical_or(forced_lanes);
        lengths = torch::where(forced_lanes, torch::ones_like(lengths), lengths);
    }
    // 判断 lane だけ j を更新し、今回の 1 step を引いてから返す情報を組み立てる。
    if (!single) {
        skip_lengths_ = torch::where(decision, lengths, skip_lengths_);
        skip_remaining_ = torch::where(decision, lengths - 1, skip_remaining_ - 1);
        skip_actions_ = actions;
    }

    // 判断laneだけをdevice上で累積する。CPU転送はGetScalar要求時まで行わない。
    ANET_PROFILE_SCOPE(skip_session);
    const auto durations = torch::arange(1, skip_->config.max_length + 1, lengths.options());
    const auto counts = lengths.unsqueeze(1).eq(durations).logical_and(decision.unsqueeze(1)).sum(0);
    if (!skip_session_counts_.defined()) skip_session_counts_ = counts;
    else skip_session_counts_.add_(counts);
    skip_session_lane_steps_ += lengths.size(0);
    skip_session_counts_cpu_ = torch::Tensor();

    // info.decision は replay の判断境界、aux 3 つは scalar と Trace の診断へ渡す。
    auto result = std::make_shared<DQNActionInfo>(actions, proposal->GetInfo(), proposal->GetAuxData());
    result->GetInfo().Set(anet::rl::BatchActionInfo::kKeyDecision, decision);
    result->GetAuxData()[DQNActionInfo::kSkipDecision] = decision;
    result->GetAuxData()[DQNActionInfo::kSkipLength] = single ? lengths : skip_lengths_;
    result->GetAuxData()[DQNActionInfo::kSkipQValues] = q;
    return result;
}

void Actor::Sync()
{
    CopySourceNetwork();
    ResetSessionDiagnostics();
    if (snapshot_sync_interval_.has_value()) {
        // Syncはstepを受け取らないため、次actionのtrain_stepを新しいage基準にする。
        reset_snapshot_age_on_next_action_ = true;
    }
}

void Actor::ResetSessionDiagnostics() const
{
    skip_session_counts_ = torch::Tensor();
    skip_session_counts_cpu_ = torch::Tensor();
    skip_session_lane_steps_ = 0;
    value_selection_session_sums_ = torch::Tensor();
    value_selection_session_counts_ = torch::Tensor();
    value_selection_session_cpu_ = torch::Tensor();
    value_selection_session_lane_steps_ = 0;
}

std::optional<float> Actor::GetScalar(const std::string& key, int64_t index) const
{
    if (const auto value = ReadDiagnosticScalar(ParseDiagnosticMetric(key, kValueSelectionSessionKeys),
        [&](size_t metric) -> std::optional<float> {
            if (value_selection_session_lane_steps_ == 0) return std::nullopt;
            if (value_selection_session_counts_.defined()) {
                if (!value_selection_session_cpu_.defined())
                    value_selection_session_cpu_ = (value_selection_session_sums_ / value_selection_session_counts_).cpu();
                return value_selection_session_cpu_[static_cast<int64_t>(metric)].item<float>();
            }
            if (!value_selection_session_cpu_.defined()) value_selection_session_cpu_ = value_selection_session_sums_.to(torch::kCPU);
            return value_selection_session_cpu_[static_cast<int64_t>(metric)].item<float>() / value_selection_session_lane_steps_;
        })) return value;
    if (key == kSkipMaxLength) {
        return skip_max_length_ ? static_cast<float>(skip_max_length_->Value())
            : std::numeric_limits<float>::quiet_NaN();
    }
    const bool length_rate = key.starts_with(kSkipSessionLengthRatePrefix);
    if (!length_rate && key != kSkipSessionDecisionRate && key != kSkipSessionLengthMean) {
        return policy_->GetScalar(key, index);
    }
    const auto duration = length_rate ? ParseActionScalarIndex(key, kSkipSessionLengthRateIndexPrefix) : 1;
    if (duration < 1 || (skip_ && duration > skip_->config.max_length)) {
        ANET_SYSTEM_ERROR("Actor: invalid key=" << key << " duration=" << duration
            << "; expected duration >= 1 and <= "
            << (skip_ ? skip_->config.full_keys.GetFullKey("max_length") : ConfigFullKeyTable::FormatKeyNotReadFromConfig("max_length"))
            << "=" << (skip_ ? skip_->config.max_length : 0) << ".");
    }
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    if (!skip_ || skip_session_lane_steps_ == 0) return nan;

    // 同じsessionの各指標は一度の読み戻しを共用し、CPU上で割合と平均にする。
    ANET_PROFILE_SCOPE(skip_session_readback);
    if (!skip_session_counts_cpu_.defined()) skip_session_counts_cpu_ = skip_session_counts_.to(torch::kCPU);
    const auto* counts = skip_session_counts_cpu_.data_ptr<int64_t>();
    int64_t decisions = 0, length_sum = 0;
    for (int64_t j = 0; j < skip_->config.max_length; ++j) {
        decisions += counts[j];
        length_sum += (j + 1) * counts[j];
    }
    if (key == kSkipSessionDecisionRate) return static_cast<float>(decisions) / skip_session_lane_steps_;
    if (decisions == 0) return nan;
    return static_cast<float>(length_rate ? counts[duration - 1] : length_sum) / decisions;
}
