//anet/replay_buffer.hpp

#pragma once

#include <memory>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <random>
#include <span>
#include <torch/torch.h>
#include "anet/config.hpp"
#include "anet/random.hpp"
#include "anet/rl.hpp"
#include "anet/tensor_store.hpp"

namespace anet::rl {

    // ======================================================
    // SampleWindowRule
    // ======================================================

    class SampleWindowRule;

    /// 窓の規則の種類。Sample の起点から、どこで窓を閉じるかを選ぶ。
    enum class SampleWindowRuleKind {
        DECISION,       ///< 次の判断の直前で閉じ、区間内の行動の一致を検証する。
        ACTION_CHANGE,  ///< 起点と違う行動の slot の直前で閉じる。
        EPISODE_END,    ///< 行動と判断を問わず、エピソードの終わりか上限で閉じる。
    };

    /// 種類と上限から窓の規則を生成する。上限は 1 以上。
    std::shared_ptr<const SampleWindowRule> CreateSampleWindowRule(SampleWindowRuleKind kind, int max_length);


    // ======================================================
    // DefaultReplayBuffer
    // ======================================================

    enum class ReplaySamplerType {
        UNIFORM = 0,
        PRIORITIZED   // PER
    };

    enum class ReplayInitialPriorityMode {
        FIXED = 0,
        MAX,
        ACTOR_APPROX,
    };

    struct InitialPriorityEstimateInput {
        std::span<const float> start_hint;     ///< 開始stepのopaqueなhint行。呼び出し中だけ有効
        std::span<const float> bootstrap_hint; ///< bootstrap stepのopaqueなhint行。真の終端では空
        float target_return = 0.0f;            ///< 確定済みのn-step収益
        float discount = 0.0f;                 ///< 実n-step数を反映したbootstrap割引率
        std::span<const float> extra_component_returns; ///< 2成分目以降の収益。
        std::span<const float> extra_component_discounts; ///< 2成分目以降のbootstrap割引率。
        bool terminal = false;                 ///< bootstrapを行わない真の終端か
        int actual_n_steps = 1;                ///< 終端短縮を反映した実n-step数
    };

    class InitialPriorityEstimator {
    public:
        virtual bool ValidateHint(std::span<const float> hint) const = 0; ///< schema違反は停止し、nonfiniteだけfalseを返す
        virtual std::optional<float> Estimate(const InitialPriorityEstimateInput& input) const = 0;
        virtual ~InitialPriorityEstimator() = default;
    };

    inline constexpr const char* kEpisodeDiscountedReturnKey = "episode_discounted_return";
    inline constexpr const char* kEpisodeDiscountedReturnKnownKey = "episode_discounted_return_known";

    /// 終端までの割引収益をサンプルの info に載せる指定。
    struct ReplayEpisodeDiscountedReturnConfig {
        std::string key = kEpisodeDiscountedReturnKey; ///< 値と key + "_known" を info に載せる。
        int reward_column = 0;          ///< Push の報酬の列番号。
        int gamma_component = 0;        ///< 割引率を読む成分番号。
        bool include_truncated = false; ///< 打ち切りも終端として書き戻す。
    };

    /// 抽選した重要度重みを何で割るか。
    enum class ReplayImportanceWeightNormMode { MAX, MEAN, NONE };

    /// 優先度付き抽選の構築時の指定。
    struct ReplayPerConfig {
        float alpha = 0.5f;
        struct {
            ReplayInitialPriorityMode mode = ReplayInitialPriorityMode::FIXED;
            struct { float value = 1.0f; } fixed; ///< α 乗する前の初期優先度。
        } initial_priority;
        ReplayImportanceWeightNormMode is_weight_norm_mode = ReplayImportanceWeightNormMode::MAX;
    };

    struct ReplayBufferConfig {

        std::shared_ptr<const SampleWindowRule> window_rule; ///< 未指定なら追加の窓を抽出しない。

        int64_t capacity = 100000;              // ENV毎の容量ではなく、全ENVの総容量(1Dツリーサイズ)
        ReplaySamplerType sampler_type = ReplaySamplerType::UNIFORM;

        // N-step 用
        int n_step = 1;
        int reward_component_count = 1;
        int episode_only_reward_count = 0; ///< 成分のあとに続く、割引収益専用の列数。
        std::vector<ReplayEpisodeDiscountedReturnConfig> episode_discounted_returns;
        /// 成分数のstd::vector<bool>。真の成分はsampled_rewardsから収益を作り直す必要があり、FinalizeReturnsが消費時のγで計算する。
        std::vector<bool> needs_return_recompute{false};

        // PER系
        ReplayPerConfig per;

        std::vector<SeriesRange> series_ranges; ///< Sample の各基準点から取り出す系列。

		// MuZero系
        struct {
            int unroll_steps = 0;                   // 未来方向へのスライス数 (MuZero Unroll 等)
        } muzero;   /// @todo MuZeroのキーワードは排除して「未来方向」で一般化？
        ConfigFullKeyTable full_keys;
    };

    class EpisodeReplayBuffer;

    std::shared_ptr<EpisodeReplayBuffer> CreateReplayBuffer(
        const ReplayBufferConfig& config,
        const EnvSpec& env_spec,
        int64_t num_envs,
        torch::Device storage_device,
        bool pin_memory = true,
        std::optional<uint64_t> seed = std::nullopt,
        std::unique_ptr<InitialPriorityEstimator> initial_priority_estimator = nullptr
    );


    // ======================================================
    // PrefetchingReplayBuffer
    // ======================================================

    /// ReplayBuffer を 1-deep で先読みする decorator。
    ///
    /// `Sample()` は cold start では同期 `Fetch()` を返し、その同じ排他区間で次の
    /// background `Fetch()` を起動する。以後は前回 future を `get()` で消費してから
    /// 次 future を起動するため、同時に in-flight になる prefetch は最大 1 本。
    ///
    /// `Push()` は future 未起動の cold/warmup 区間では同期的に inner へ委譲する。future が
    /// 起動済みなら caller 側で stable 化済みの BatchExperience を浅く保持し、同じ worker
    /// FIFO へ write-behind task として積む。queued Push は現在 consume する prefetched batch
    /// には反映されず、次の `Fetch()` より前に実行されるため、次以降の prefetched batch から見える。
    ///
    /// `UpdatePriorities()` は従来通り in-flight future を `wait()` してから inner へ mutation を
    /// 委譲する。これにより `Push -> next SampleIndices -> UpdatePriorities` の順序を固定する。
    /// `wait()` は future を消費しないため、prefetch worker の例外は次回 `Sample()` が future を
    /// `get()` するときに表面化する。write-behind Push の例外は次の同期境界で回収する。
    ///
    /// CPU path は background `Sample()+To(CPU)` のみを行う。CUDA path は CPU sample を
    /// pinned 化し、copy stream の non-blocking H2D と CUDAEvent 待ちで転送完了を保証する。
    class PrefetchingReplayBuffer final : public ReplayBuffer {
    public:
        PrefetchingReplayBuffer(std::shared_ptr<ReplayBuffer> inner, torch::Device target_device);

        ~PrefetchingReplayBuffer() override;

        void Push(const BatchExperience& batch_exp, std::span<const float> gammas) override;
        void Sample(ExperienceSamples& out_samples, int64_t minibatch_size, float beta, std::span<const float> gammas) const override;
        const TensorSpecMap& GetSampleObsSpecs() const override;
        bool SampleUniqueUniform(
            ExperienceSamples& out_samples, int64_t batch_size, anet::RandomGenerator& random, std::span<const float> gammas) const override;
        SamplingHistoryProbeResult ProbeSamplingHistory(
            const SamplingHistoryProbeRequest& request, anet::RandomGenerator* random, std::span<const float> gammas) const override;
        int64_t Size() const override;
        ReplayPriorityUpdateResult UpdatePriorities(
            const std::vector<int64_t>& item_keys, const std::vector<float>& priorities) override;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index = -1) const override;
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index = -1) const override;
    private:
        struct State;
    private:
        std::shared_ptr<ReplayBuffer> inner_;
        torch::Device target_device_;
        std::unique_ptr<State> state_;
    };


    // ======================================================
    // MixedReplayBuffer
    // ======================================================

    struct MixedReplayPart {
        std::shared_ptr<ReplayBuffer> replay;
        int64_t count;      ///< 次に組み立てるバッチでこの Replay に要求する件数。
        bool receives_push; ///< 本体となる1組だけが Push と診断を受け取る。
    };

    class MixedReplayBuffer : public ReplayBuffer {
    public:
        /// 全組の件数を一度に差し替える。先読み済みのバッチは以前の件数を保持する。
        virtual void SetSampleCounts(std::span<const int64_t> counts) = 0;
    };
    std::shared_ptr<MixedReplayBuffer> CreateMixedReplayBuffer(std::vector<MixedReplayPart> parts);


    // ======================================================
    // Episode Capture
    // ======================================================

    /// 時刻順のエピソード末尾。割引済みの Replay メタデータも対応する遷移と一緒に運ぶ。
    struct EpisodeExperience {
        TensorDict obs, info, truncation_next_obs;
        torch::Tensor actions, step_rewards, step_flags;
        torch::Tensor target_returns, terminals, n_steps;
        bool starts_at_episode_start = false;
    };

    /// 抽選対象の遷移と終了フラグを保持したまま、lane ごとにエピソードの末尾を移す。
    class EpisodeLaneController {
    public:
        virtual ~EpisodeLaneController() = default;
        virtual EpisodeExperience ExportLastEpisode(int64_t lane, int64_t max_length) const = 0;
        virtual void ReplaceLane(int64_t lane, const EpisodeExperience& episode, const TensorDict& extra_info) = 0;
    };

    /// エピソードを lane ごとに出し入れできる Replay。
    class EpisodeReplayBuffer : public ReplayBuffer, public EpisodeLaneController {};

    class TopEpisodeMemory {
    public:
        /// 有効数字 6 桁に丸めた報酬の和が等しいときの採用規則。
        enum class TieMode { Newer, Shorter, FreshShorter };
        struct TieConfig {
            TieMode mode;
            struct FreshShorter {
                int64_t lifetime_steps;
            } fresh_shorter;
        };
        struct Entry {
            int64_t source_lane;
            int64_t episode_count;
            double episode_reward_sum;
            double suffix_reward_sum;
            int64_t episode_length; ///< 学習エピソード全体の遷移数。
            int64_t end_step;       ///< 呼び出し側の時刻。単位は寿命と同じで、後戻りしない。
        };
        struct Admission {
            int64_t slot;
            Entry entry;
            std::optional<Entry> replaced;
            bool replaced_expired;
        };
        struct Stats {
            int64_t count = 0, replaced = 0, rank_lost = 0;
            int64_t length_lost = 0, expired_replaced = 0, expired_count = 0;
            double min_return = std::numeric_limits<double>::quiet_NaN();
            double max_return = std::numeric_limits<double>::quiet_NaN();
            double min_length = std::numeric_limits<double>::quiet_NaN();
            double mean_length = std::numeric_limits<double>::quiet_NaN();
            double max_length = std::numeric_limits<double>::quiet_NaN();
        };
        using Notification = std::function<void(const Admission&)>;
    public:
        TopEpisodeMemory(std::shared_ptr<EpisodeLaneController> destination, int64_t slots,
            int component, TieConfig tie, Notification notify);
        /// 同じ書き手が判定と格納を続けて行う。採用時にだけ元の Replay から経験を取り出す。
        std::optional<Admission> Select(const Entry& entry);
        void Store(const Admission& admission, const EpisodeExperience& episode, float gamma);
    public:
        Stats GetStats() const;
    private:
        struct Slot {
            Entry entry;
            int64_t order;
            double rounded_score;
        };
    private:
        std::shared_ptr<EpisodeLaneController> destination_;
        std::vector<std::optional<Slot>> slots_;
        int component_;
        TieConfig tie_;
        Notification notify_;
        mutable std::mutex mutex_;
        Stats stats_;
        int64_t sequence_ = 0;
    };

    std::shared_ptr<ReplayBuffer> CreateEpisodeCapturingReplayBuffer(
        std::shared_ptr<EpisodeReplayBuffer> source, std::shared_ptr<TopEpisodeMemory> memory,
        int64_t lanes, int64_t source_lane_capacity, int64_t max_length, int component, bool include_truncated);

} // namespace anet
