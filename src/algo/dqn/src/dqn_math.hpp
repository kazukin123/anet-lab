#pragma once
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <limits>
#include <span>
#include <string_view>
#include <unordered_set>
#include <utility>
#include "anet/diag.hpp"
#include "anet/random.hpp"
#include "anet/schedule.hpp"
#include "anet/forwarder.hpp"
#include "anet/nn_util.hpp"
#include "anet/nn.hpp"
#include "anet/rl.hpp"
#include "anet/scaler.hpp"
#include "anet/replay_buffer.hpp"
#include "dqn_config.hpp"
#include "anet/transfer.hpp"


namespace anet::rl::dqn {

    // ======================================================
    // 行動の制約
    // ======================================================

    void ValidateActionMaskSpec(const EnvSpec& env, const anet::SpecForwarder* perception);
    void ValidateLegalRows(const BatchState& state, const anet::SpecForwarder* perception, int64_t actions,
        bool truncated_only, const std::optional<ForcedActions>& forced = std::nullopt);


    // ======================================================
    // 診断指標
    // ======================================================

    /// 未知keyはnullopt、認識したindexed keyの不正番号はfail-fastにする。
    std::optional<int64_t> ParseAttentionEntropyMetric(std::string_view key);

    struct DiagnosticMetricEntry {
        size_t index;
        const char* key;
    };

    template<size_t Count>
    consteval std::array<const char*, Count> MakeDiagnosticMetricKeys(
        const std::array<DiagnosticMetricEntry, Count>& entries)
    {
        std::array<const char*, Count> keys{};
        for (size_t i = 0; i < Count; ++i) {
            if (entries[i].index != i) throw "DQN diagnostic metric order does not match its named index";
            keys[i] = entries[i].key;
        }
        return keys;
    }

    template<size_t Count>
    std::optional<size_t> ParseDiagnosticMetric(
        const std::string& key, const std::array<const char*, Count>& keys)
    {
        for (size_t i = 0; i < Count; ++i) if (key == keys[i]) return i;
        return std::nullopt;
    }

    template<size_t Count>
    class DiagnosticDemandTable {
    public:
        struct Entry {
            size_t metric;
            int interval;
            anet::IntervalGate gate;

            Entry(size_t metric, int interval)
                : metric(metric), interval(interval), gate(static_cast<uint64_t>(interval)) {}
        };
    public:
        explicit DiagnosticDemandTable(const std::array<const char*, Count>& keys) : keys_(keys) {}
        std::optional<size_t> Add(const std::string& key, int interval) {
            const auto metric = ParseDiagnosticMetric(key, keys_);
            if (!metric) return std::nullopt;
            if (interval < 1) {
                ANET_SYSTEM_ERROR("Invalid diagnostic metric interval=" << interval << " key='" << key << "' expected >=1.");
            }
            entries_.emplace_back(*metric, interval);
            return metric;
        }
        std::array<bool, Count> MakeRequest(uint64_t step) {
            std::array<bool, Count> request{};
            for (auto& entry : entries_) if (entry.gate.ShouldFire(step)) request[entry.metric] = true;
            return request;
        }
    public:
        void clear() { entries_.clear(); }
        bool empty() const { return entries_.empty(); }
    public:
        auto begin() { return entries_.begin(); }
        auto end() { return entries_.end(); }
    public:
        auto begin() const { return entries_.begin(); }
        auto end() const { return entries_.end(); }
    private:
        std::array<const char*, Count> keys_;
        std::vector<Entry> entries_;
    };

    template<size_t Count, size_t... Indices, class... Values>
    auto MakeDiagnosticValues(Values&&... values)
    {
        static_assert(sizeof...(Indices) == Count && sizeof...(Values) == Count);
        static_assert([] {
            constexpr std::array<size_t, sizeof...(Indices)> indices{Indices...};
            for (size_t i = 0; i < indices.size(); ++i) if (indices[i] != i) return false;
            return true;
        }(), "DQN diagnostic values do not match their named order");
        return std::array{std::forward<Values>(values)...};
    }

    template<size_t Count, size_t... Indices, class... Values>
    torch::Tensor StackDiagnosticValues(Values&&... values)
    {
        const auto ordered = MakeDiagnosticValues<Count, Indices...>(std::forward<Values>(values)...);
        return torch::stack(ordered);
    }

    template<size_t Count, size_t... Indices, class... Values>
    torch::Tensor StackDiagnosticColumns(Values&&... values)
    {
        const auto ordered = MakeDiagnosticValues<Count, Indices...>(std::forward<Values>(values)...);
        return torch::stack(ordered, 1);
    }

    // 先にキーを解析し、未知キーでは遅延転送や診断の計算を始めない。
    template<class Index, class Read>
    std::optional<float> ReadDiagnosticScalar(std::optional<Index> metric, Read&& read)
    {
        if (!metric) return std::nullopt;
        return read(*metric).value_or(std::numeric_limits<float>::quiet_NaN());
    }


    // ======================================================
    // 学習スケジュールの指標
    // ======================================================

    struct LearnerScheduleMetric {
        enum : size_t { LearningRate, WeightDecay, SoftUpdateTau, Gamma, MunchausenAlpha, MunchausenEntropyTau, Count };
    };

    inline constexpr auto kLearnerScheduleMetricKeys = MakeDiagnosticMetricKeys<LearnerScheduleMetric::Count>({{
        { .index = LearnerScheduleMetric::LearningRate, .key = "learning_rate" },
        { .index = LearnerScheduleMetric::WeightDecay, .key = "weight_decay" },
        { .index = LearnerScheduleMetric::SoftUpdateTau, .key = "soft_update_tau" },
        { .index = LearnerScheduleMetric::Gamma, .key = "gamma" },
        { .index = LearnerScheduleMetric::MunchausenAlpha, .key = "munchausen_alpha" },
        { .index = LearnerScheduleMetric::MunchausenEntropyTau, .key = "munchausen_entropy_tau" },
    }});


    // ======================================================
    // Munchausen の指標
    // ======================================================

    struct MunchausenMetric {
        enum : size_t { ScaledLogPolicyMean, ClipRatio, BonusMean, NextEntropy, SoftGap, Count };
    };

    inline constexpr auto kMunchausenMetricKeys = MakeDiagnosticMetricKeys<MunchausenMetric::Count>({{
        { .index = MunchausenMetric::ScaledLogPolicyMean, .key = "munchausen_scaled_log_policy_mean" },
        { .index = MunchausenMetric::ClipRatio, .key = "munchausen_clip_ratio" },
        { .index = MunchausenMetric::BonusMean, .key = "munchausen_bonus_mean" },
        { .index = MunchausenMetric::NextEntropy, .key = "munchausen_next_entropy" },
        { .index = MunchausenMetric::SoftGap, .key = "munchausen_soft_gap" },
    }});


    // ======================================================
    // 選択行動の価値
    // ======================================================

    torch::Tensor GatherSelectedActionValues(const torch::Tensor& values, const torch::Tensor& choices);

    /// Perception で重ねた場合だけ最新行を読む。鍵がなければ未定義。
    torch::Tensor ReadPolicyMask(const anet::TensorDict& obs, int64_t actions, const anet::SpecForwarder* perception);

    torch::Tensor MaskActionScores(const torch::Tensor& scores, const torch::Tensor& legal);
    torch::Tensor SelectLegalArgmax(const torch::Tensor& scores, const torch::Tensor& legal);
    torch::Tensor ZeroEmptyRows(const torch::Tensor& values, const torch::Tensor& legal);
    torch::Tensor ComputeLegalMax(const torch::Tensor& scores, const torch::Tensor& legal);


    // ======================================================
    // 上位エピソード記憶の学習
    // ======================================================

    /// 記憶の行動と最も高いほかの行動の差から、margin 損失と厳密に最大の行を返す。
    std::pair<torch::Tensor, torch::Tensor> ComputeTopEpisodeMargin(const torch::Tensor& q,
        const torch::Tensor& actions, float width, const torch::Tensor& legal = {});

    /// 実空間の target Q [B,A] から、記憶行の SAIL項と G が最大 Q を超える行を返す。
    std::pair<torch::Tensor, torch::Tensor> ComputeTopEpisodeSailBonus(const torch::Tensor& q,
        const torch::Tensor& actions, const torch::Tensor& returns, float alpha, float clip_min, float clip_max, const torch::Tensor& legal = {});

    /// 本体・plain 記憶の SAIL 項、G が基準値を上回る行、自己模倣の量を返す。
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> ComputeReplaySailBonus(const torch::Tensor& q,
        const torch::Tensor& reference, const torch::Tensor& actions, const torch::Tensor& returns,
        const torch::Tensor& known, float alpha, float clip_min, float clip_max, bool zero_unknown);

    /// 同じスケールの収益と選択行動のQを比較し、行ごとの片側Huber損失と活動フラグを返す。
    std::pair<torch::Tensor, torch::Tensor> ComputeTopEpisodeLowerBound(
        const torch::Tensor& action_values, const torch::Tensor& returns, double kappa);


    // ======================================================
    // リスクを反映した行動スコア
    // ======================================================

    torch::Tensor MakeRiskBiasedScore(float tau, const torch::Tensor& q_quantiles, bool use_tail_mean);


    // ======================================================
    // Munchausen の目標値
    // ======================================================

    struct MunchausenTargetTerms {
        torch::Tensor bonus;
        torch::Tensor next_policy;
        torch::Tensor next_scaled_log_policy;
        torch::Tensor diagnostics;
    };

    MunchausenTargetTerms MakeMunchausenTargetTerms(
        const torch::Tensor& current_score, const torch::Tensor& next_score,
        const torch::Tensor& next_mean_q, const torch::Tensor& actions,
        const MunchausenValues& config, bool collect_diagnostics = true, int64_t diagnostic_rows = -1,
        const torch::Tensor& current_legal = {}, const torch::Tensor& next_legal = {});


    // ======================================================
    // Noisy Q 診断
    // ======================================================

    std::array<float, 3> MeasureNoisyQProbe(const torch::Tensor& mean_q, int num_draws,
        const std::function<torch::Tensor(int)>& draw, const torch::Tensor& legal = {});

    /// 比較できる行だけで平均する。対象なしは 0/0 で NaN。
    torch::Tensor ComputeMaskedMean(const torch::Tensor& values, const torch::Tensor& valid);

    std::tuple<torch::Tensor, torch::Tensor> SelectLegalTopTwo(const torch::Tensor& values, const torch::Tensor& legal);


    // ======================================================
    // Replay 優先度の設定
    // ======================================================

    ReplayInitialPriorityMode ParseReplayInitialPriorityMode(const LearnerConfig& config);
    ReplayImportanceWeightNormMode ParseReplayImportanceWeightNormMode(const LearnerConfig& config);

    void ValidateReplayPriorityConfig(const LearnerConfig& config, ReplayInitialPriorityMode initial_priority_mode);


    // ======================================================
    // 価値の変換
    // ======================================================

    torch::Tensor TransformH(const torch::Tensor& x, float epsilon);

    float TransformH(float x, float epsilon);

    torch::Tensor TransformHInv(const torch::Tensor& x, float epsilon);

    float TransformHInv(float x, float epsilon);


    // ======================================================
    // 分位点の抽選
    // ======================================================

    torch::Tensor GenerateTaus(
        int64_t batch_size,
        int64_t num_taus,
        const std::string& sample_mode,
        float tau_min,
        float tau_max,
        const torch::Device& device,
        anet::RandomGenerator& rnd);

    torch::Tensor GenerateTaus(
        const torch::Tensor& tau_min_per_env,
        float tau_max,
        int64_t num_taus,
        const std::string& sample_mode,
        anet::RandomGenerator& rnd);


    // ======================================================
    // PER 優先度の計算
    // ======================================================

    struct PerRawPriorityBatchResult {
        torch::Tensor priorities;    ///< clip適用後のfloat32 priority [B]
        torch::Tensor clipped_count; ///< clip前priorityが上限を超えた件数のscalar
    };

    PerRawPriorityBatchResult MakePerRawPriorityBatch(
        const torch::Tensor& td_error, float per_eps, bool use_clip, float clip_value);

    torch::Tensor MakePerRawPriority(
        const torch::Tensor& td_error, float per_eps, bool use_clip, float clip_value);

    float MakePerRawPriority(
        float td_error, float per_eps, bool use_clip, float clip_value);

    std::unique_ptr<InitialPriorityEstimator> CreateInitialPriorityEstimator(const LearnerConfig& config);


    // ======================================================
    // Actor の Q ヒント
    // ======================================================

    inline constexpr int64_t kActorQHintColumnCount = 5;

    inline constexpr int64_t kActorQSaColumn = 0;

    inline constexpr int64_t kActorQStateValueColumn = 1;

    inline constexpr int64_t kActorMunchausenTermColumn = 2;

    inline constexpr int64_t kActorIntrinsicQSaColumn = 3;

    inline constexpr int64_t kActorIntrinsicQStateValueColumn = 4;

    struct ActorQHintRow {
        float actor_q_sa = 0.0f;
        float actor_q_state_value = 0.0f;
        float munchausen_term = 0.0f;
        float intrinsic_q_sa = 0.0f;
        float intrinsic_q_state_value = 0.0f;
    };

    ActorQHintRow DecodeActorQHint(std::span<const float> payload);


    // ======================================================
    // Actor の診断
    // ======================================================

    const float MET_EMA_DECAY = 0.001f;  // 平滑化係数(メトリクス用)
    const float MET_EMA_DECAY_ACT = 0.0005f;  // 平滑化係数(メトリクス用)action_ema用

    struct DiagnosticActionEvaluation {
        int64_t num_taus;
    };

    struct RiskScoreSpec {
        float tau;
        bool use_tail_mean;
    };

    class DecomposedValueCombiner {
    public:
        static void Combine(anet::TensorDict& output, float beta, bool use_tbo, float epsilon);
        /// 記憶行の行動選択値。内的 Q は定数とし、外的 Q には変換の微分を適用する。
        static torch::Tensor ComputeMarginScores(const torch::Tensor& external, const torch::Tensor& internal,
            float beta, bool use_tbo, float epsilon);
    };

    /// DQN側だけで結合する同期呼び出し。NNの出力契約へβを持ち込まない。
    class DqnForwardExecutor {
    public:
        explicit DqnForwardExecutor(anet::nn::NetworkForwardExecutor& forward,
            std::optional<float> beta = std::nullopt, bool use_tbo = false, float epsilon = 0.01f,
            const anet::SpecForwarder* perception = nullptr)
            : forward_(forward), beta_(beta), use_tbo_(use_tbo), epsilon_(epsilon), perception_(perception) {}
        torch::Tensor ReadMask(const anet::TensorDict& obs, int64_t actions) const { return ReadPolicyMask(obs, actions, perception_); }
        anet::TensorDict Forward(const anet::TensorDict& input, const anet::nn::NetworkForwardCallInfo& info,
            anet::ForwardCapture* capture = nullptr) const;
    private:
        anet::nn::NetworkForwardExecutor& forward_; ///< 同期呼び出しの間、ActorまたはLearner所有の実行器を借りる。
        std::optional<float> beta_;
        bool use_tbo_;
        float epsilon_;
        const anet::SpecForwarder* perception_; ///< Actor または Learner 所有。同期呼び出し中だけ参照する。
    };

    inline constexpr std::string_view kPlasticityProbePrefix = "plasticity_probe_";

    inline constexpr char kExtrinsicQValues[] = "extrinsic_q_values";

    inline constexpr char kIntrinsicQValues[] = "intrinsic_q_values";

    inline constexpr char kConstantScheduleType[] = "constant";

    inline constexpr char kStepIntrinsicQSaKey[] = "intrinsic_q_sa";

    inline constexpr char kStepIntrinsicQStateValueKey[] = "intrinsic_q_state_value";


    // ======================================================
    // 価値分解の診断
    // ======================================================

    struct ValueDecompositionMetric {
        enum : size_t {
            ExtrinsicLoss, IntrinsicLoss, ExtrinsicQSaMean, IntrinsicQSaMean,
            ExtrinsicHeadGradNorm, IntrinsicHeadGradNorm, ExtrinsicGradNorm, IntrinsicGradNorm, IntrinsicQShare, Count
        };
    };

    inline constexpr auto kValueDecompositionMetricKeys = MakeDiagnosticMetricKeys<ValueDecompositionMetric::Count>({{
        {.index = ValueDecompositionMetric::ExtrinsicLoss, .key = "extrinsic_loss"},
        {.index = ValueDecompositionMetric::IntrinsicLoss, .key = "intrinsic_loss"},
        {.index = ValueDecompositionMetric::ExtrinsicQSaMean, .key = "extrinsic_q_sa_mean"},
        {.index = ValueDecompositionMetric::IntrinsicQSaMean, .key = "intrinsic_q_sa_mean"},
        {.index = ValueDecompositionMetric::ExtrinsicHeadGradNorm, .key = "extrinsic_head_grad_norm"},
        {.index = ValueDecompositionMetric::IntrinsicHeadGradNorm, .key = "intrinsic_head_grad_norm"},
        {.index = ValueDecompositionMetric::ExtrinsicGradNorm, .key = "extrinsic_grad_norm"},
        {.index = ValueDecompositionMetric::IntrinsicGradNorm, .key = "intrinsic_grad_norm"},
        {.index = ValueDecompositionMetric::IntrinsicQShare, .key = "intrinsic_q_share"},
    }});

    inline constexpr char kExtrinsicActionScores[] = "extrinsic_action_scores";

    inline constexpr char kCombinedActionScores[] = "combined_action_scores";

    torch::Tensor MakeScaledLogPolicy(const torch::Tensor& score, float entropy_tau, const torch::Tensor& legal = {});
    torch::Tensor ComputePolicyProbabilities(const torch::Tensor& scaled_log, float entropy_tau, const torch::Tensor& legal);

    torch::Tensor MakeTauMidpointPositions(int64_t num_taus, const torch::TensorOptions& options);

    // 分解の和と差は桁落ちに敏感なので、同じ逆関数を引き算なしの形で評価する。
// combinedの既存系列は従来の逆変換を保つ。
torch::Tensor InverseDecomposedValue(const torch::Tensor& value, float epsilon);

    float InverseDecomposedValue(float value, float epsilon);


    // ======================================================
    // 分位点分布の裾
    // ======================================================

    struct QuantileTailStatistics {
        torch::Tensor upper_truncated_std;
        torch::Tensor lower_truncated_std;
        torch::Tensor crossing_ratio;
    };

    QuantileTailStatistics CalculateQuantileTailStatistics(const torch::Tensor& tau_ordered_quantiles);

} // namespace anet::rl::dqn
