// replay_buffer_impl.hpp

#pragma once

#include "anet/replay_buffer.hpp"
#include "anet/replay_experience.hpp"
#include <algorithm>
#include <limits>
#include <vector>
#include <memory>
#include <deque>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <type_traits>
#include <c10/util/SmallVector.h>
#include <torch/torch.h>
#include "anet/tensor_store.hpp"
#include "anet/tensor_util.hpp"

namespace anet::rl {

    // ======================================================
    // Replay item key
    // ======================================================

    struct DecodedReplayItemKey {
        int64_t generation = 0;      ///< slotへ最後に書き込まれた世代
        int64_t flat_slot_index = 0; ///< ReplayBuffer全体での物理slot index
    };

    /// generation付きopaque keyをoverflow検証付きで生成する内部helper。
    int64_t EncodeReplayItemKeyChecked(
        int64_t generation, int64_t flat_slot_index, int64_t actual_capacity);

    /// generation付きopaque keyを算術境界検証付きで分解する内部helper。
    DecodedReplayItemKey DecodeReplayItemKeyChecked(int64_t key, int64_t actual_capacity);


    // ======================================================
    // サンプリング履歴の診断
    // ======================================================

    /// Actor初期値とLearner更新値の比較ペアから呼び出し単位の診断統計を埋める。
    void FillActorLearnerComparison(
        const std::vector<std::pair<float, float>>& pairs, ReplayPriorityUpdateResult* result);


    // ======================================================
    // Valid Index Manager
    // ======================================================

    /// Storageから安全にサンプリング可能なインデックス範囲を管理するクラス.
    /// Storageには随時データを書き込むが、完全にサンプリング可能になるまでに遅延が存在する事から必要となる。
    class ValidIndexManager {
    public:
        ValidIndexManager(int64_t num_envs, int64_t capacity_per_env);

        /// 指定位置にデータが書き込まれたことを通知 (この時点ではまだサンプリング封印状態)
        void MarkWritten(int64_t env_idx, int64_t time_idx);

        /// N-Step等を経て「未来」が担保され、readyになったことを通知 (封印解除)
        void MarkValid(int64_t env_idx);
        void SetEpisodeRange(int64_t lane, int64_t length, int64_t history_margin, int64_t future_margin);

        /// ダミーデータが書き込まれた事を通知
        void MarkDummy(int64_t env_idx, int64_t time_idx);

		/// 書き込みカーソルを進める
        void AdvanceWriteCursor(int64_t env_idx);
        int64_t GetWriteCursor(int64_t env_idx) const { return write_cursors_[env_idx]; }
    public:
        // サンプリング可能な位置の照会・列挙
        /// Stack/Unroll 制約を考慮し、安全に引ける 1D インデックス列のビューを返す。
        /// owner (DefaultReplayBuffer) の metadata_mutex_ 排他下で呼ぶ。自身では同期しない。
        /// 返り値の内容は同じinstanceへの次回呼び出しまで有効。それ以降の内容は未規定。
        torch::Tensor GetValidIndices1D(int history_lookback, int unroll_steps, int n_step) const;

        int64_t GetSampleableCount(int history_lookback, int unroll_steps, int n_step) const;

        bool IsOverwritingReady(int64_t env_idx, int64_t time_idx, int unroll_steps, int n_step) const;
        /// 指定logical indexが上書き境界、未来観測、unroll終端の全条件を満たすか判定する。
        bool IsLogicalReady(int64_t env_idx, int64_t logical_idx, int unroll_steps, int n_step) const;

        // snapshotを所有する利用側へsampleable slotを列挙し、集計だけならTensorを作らない。
        template <class Fn>
        void ForEachSampleableIndex(int64_t env, int history_lookback, int unroll_steps, int n_step, Fn&& fn) const
        {
            const auto range = GetLogicalReadyRange(env, unroll_steps, n_step);
            if (!range.has_value()) return;

            // ring折り返し後は、上書き済みの過去frameを必要とする先頭側を候補から除外する。
            const int64_t retained_start = range->start;
            const int64_t history_margin = retained_start > 0 ? history_lookback : 0;
            const int64_t sample_start = retained_start + history_margin;
            if (sample_start > range->end) return;

            int64_t start_phys = sample_start % capacity_per_env_;
            int64_t end_phys = range->end % capacity_per_env_;

            auto visit_range = [&](int64_t p_start, int64_t p_end) {
                for (int64_t p = p_start; p <= p_end; ++p) {
                    if (!is_dummy_[env * capacity_per_env_ + p]) {
                        fn(env * capacity_per_env_ + p);
                    }
                }
            };

            // 物理インデックス昇順にして、PER側の binary_search 前提を保つ。
            if (start_phys <= end_phys) {
                visit_range(start_phys, end_phys);
            } else {
                visit_range(0, end_phys);
                visit_range(start_phys, capacity_per_env_ - 1);
            }
        }
    private:
        struct LogicalReadyRange {
            int64_t start = 0; ///< 未上書きで保持されている最古のlogical index
            int64_t end = -1;  ///< 未来観測とunroll終端が確定済みの最新logical index
            bool Contains(int64_t logical_idx) const
            {
                return logical_idx >= start && logical_idx <= end;
            }
        };
    private:
        /**
         * @brief write、valid、unrollの制約を満たすlogical indexの閉区間を返す。
         *
         * dummyは論理的な時系列幅へ含まれるため、このrangeでは除外しない。
         * 列挙と上書き判定の各処理が物理slotのdummy状態を別途判断する。
         */
        std::optional<LogicalReadyRange> GetLogicalReadyRange(
            int64_t env_idx, int unroll_steps, int n_step) const;
    private:
        int64_t num_envs_;
        int64_t capacity_per_env_;
        std::vector<int64_t> valid_cursors_;
        std::vector<int64_t> write_cursors_;
        std::vector<bool> is_dummy_;
        mutable torch::Tensor valid_buf_; ///< metadata排他下で再利用する列挙用バッファ
    };


    // ======================================================
    // Storage (CPU/GPU対応)
    // ======================================================

    class ReplayExperienceStorage : public anet::Module {
    public:
        static constexpr uint8_t kDone = 1;
        static constexpr uint8_t kTruncated = 2;
        static constexpr uint8_t kDecision = 4;
        static constexpr uint8_t kDummy = 8;
    public:
        ReplayExperienceStorage(int64_t num_envs, int64_t capacity_per_env, const EnvSpec& spec, const ReplayBufferConfig& config, torch::Device device, bool pin_memory);

        /// 終端観測も先に検査し、有効な行を追加して lane 指定順の物理位置を返す。
        std::vector<int64_t> PushRows(std::span<const int64_t> lanes, const TensorDict& obs,
            const torch::Tensor& actions, const TensorDict& info, std::span<const uint8_t> starts,
            const TensorDict& terminal_obs, int64_t terminal_count);

        /// Builderが構築したメタデータを、指定したインデックスに上書き(遅延反映)する
        void Update(int64_t env_idx, int64_t time_idx, const ReplayExperience& exp);

        /// 終端到達時の「ダミーステップ」を書き込む（パラドックス回避用）
        void PushTerminalRows(std::span<const int64_t> lanes, const TensorDict& terminal_obs);

        torch::Device GetDevice() const { return device_; }
    public:
        // Extractor向けの読み出し
        int64_t GetTimeForSlot(int64_t lane, int64_t slot) const;
        TensorDict TakeObservations(std::span<const LaneTimeIndex> bases, std::span<const SeriesRange> ranges) const;
        TensorDict GatherObservations(std::span<const LaneTimeIndex> rows, const std::string& key = {}) const;
        TensorDict GatherInfo(std::span<const LaneTimeIndex> rows) const;
        torch::Tensor GatherActions(std::span<const LaneTimeIndex> rows) const;
        const torch::Tensor& GetTargetReturns() const { return target_returns_; }
        const torch::Tensor& GetTerminals() const { return terminals_; }
        const torch::Tensor& GetActualNSteps() const { return actual_n_steps_; }
        /// extractorへring layoutを露出せず、実slotの履歴開始だけを返す。
        bool IsHistoryStart(int64_t env_idx, int64_t physical_idx) const;
        void WriteEpisodeDiscountedReturns(int64_t lane, int64_t last, size_t field, int column, float gamma);
        void SampleEpisodeDiscountedReturns(TensorDict& info, const torch::Tensor& indices, int unroll_steps) const;
    public:
        // ステップ記録
        /// 1 step の事実を、n-step確定とは独立して保存する。
        void RecordStep(int64_t env_idx, int64_t time_idx, float reward, bool done, bool truncated,
                        bool decision, std::span<const float> components = {});
        float GetStepReward(int64_t env_idx, int64_t time_idx, int component = 0) const;
        uint8_t GetStepFlags(int64_t env_idx, int64_t time_idx) const;
    public:
        EpisodeExperience ExportEpisode(int64_t lane, int64_t max_length) const;
        void ReplaceEpisode(int64_t lane, const EpisodeExperience& episode, const TensorDict& extra_info);
    public:
        /// デバッグ用: Storageの内容をログに出力する
        void DumpToLog() const;

        std::optional<float> GetScalar(const std::string& key, int64_t index) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index) const override;
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index) const override;
    private:
        struct ReturnField {
            std::string key;
            std::string known_key;
            torch::Tensor values;
            torch::Tensor known;
        };
    private:
        void RequireObservations(const TensorDict& obs, int64_t count) const;
        void ClearDiscountedReturn(int64_t lane, int64_t slot);
        void RequireInfoColumns(const TensorDict& info, bool batched) const;
        void AddInfoColumns(const TensorDict& info, bool batched);
    private:
        int64_t num_envs_;
        int64_t capacity_per_env_;
        int reward_component_count_;
        torch::Device device_;
    private:
        // 保存した観測・行動とメタデータ
        LaneTimeTensorStore series_;
        TensorSpecMap frame_specs_;
        TensorSpecMap info_specs_;
        std::vector<std::string> frame_keys_;
        std::vector<std::string> info_keys_;
        torch::Tensor dummy_action_;
        torch::Tensor target_returns_;
        torch::Tensor terminals_;
        torch::Tensor actual_n_steps_;
        std::vector<float> step_rewards_;
        std::vector<uint8_t> step_flags_;
        // 書き戻しは lane 内を CPU で連続してたどり、抽選した値だけをサンプルの device へ送る。
        std::vector<ReturnField> return_fields_;
        int64_t reward_column_count_;
    };

    /// slot の記録から、利用側が要求する窓の上限を求める規則。
    class SampleWindowRule {
    public:
        virtual int GetLimit() const = 0;
        virtual int GetMaxLength(const ReplayExperienceStorage& storage, int64_t env_idx, int64_t time_idx) const = 0;
        virtual ~SampleWindowRule() = default;
    };


    // ======================================================
    // Sampler & Extractor (Controller)
    // ======================================================

    struct IndexSampleResult {
        torch::Tensor flat_slot_indices; ///< [B] 内部物理位置
        torch::Tensor sampling_prob; ///< [B] probabilities
        torch::Tensor is_weights;    ///< [B] importance sampling weights
        torch::Tensor per_priority_sources; ///< [B] ReplayPrioritySource
    };

    class ReplayExperienceSampler {
    public:
        virtual IndexSampleResult SampleIndices(int64_t batch_size, const torch::Tensor& valid_indices_1d, float beta) = 0;
        virtual torch::Tensor SampleWindowLengths(const torch::Tensor& max_lengths) = 0;
        virtual ~ReplayExperienceSampler() = default;
    };

    class ExperienceSampleExtractor {
    public:
        /// サンプリングされたインデックスに基づき、StorageからStack/Unrollを考慮したサンプルを抽出する
        virtual void ExtractSamples(
            ExperienceSamples& out_samples,
            const ReplayExperienceStorage& storage,
            const IndexSampleResult& idx_result,
            int unroll_steps, ReplayExperienceSampler& sampler, std::span<const float> gammas) const = 0;
        virtual ~ExperienceSampleExtractor() = default;
    };


    // ======================================================
    // 優先度の管理
    // ======================================================

    class ReplayPriorityStore {
    public:
        virtual void InvalidateSlot(int64_t flat_slot_index) = 0;
        virtual void SetRawInitialPriority(int64_t flat_slot_index, float raw_priority, ReplayPrioritySource source) = 0;
        virtual void SetMaxInitialPriority(int64_t flat_slot_index) = 0;
        virtual ReplayPriorityUpdateResult ApplyLearnerPriorities(
            const std::vector<int64_t>& flat_slot_indices, const std::vector<float>& raw_priorities) = 0;
    public:
        virtual std::optional<float> GetScalar(const std::string& key) const = 0;
    public:
        virtual std::optional<torch::Tensor> GetPriorityTensor(int64_t flat_slot_index) const = 0;
        virtual torch::Tensor GatherPriorityRows(const torch::Tensor& flat_slot_indices) const = 0;
        virtual ~ReplayPriorityStore() = default;
    };


    // ======================================================
    // 初期優先度の確定
    // ======================================================

    /**
     * @brief サンプリング可能化境界でPER初期優先度を完成させる内部Module。
     *
     * ExperienceQueueがn-step/系列を確定した後のpriority未完成entryをenv別FIFOで保持し、
     * ValidIndexManagerがsampleableと判定した順に初期優先度を適用する。
     * mode、Estimator呼び出し、fallback、初期source、completion counterを所有する一方、
     * mutex、ValidIndexManager、ReplayPriorityStore内のpriority/source実体は所有しない。
     *
     * @note Enqueue、CompleteReady、GetStatsは、呼び出し側がmetadata_mutex_を保持した状態で実行する。
     * @note 現在は開始itemごとにscalar priorityを1つ完成させる。MuZero等で系列内の
     *       複数stepを集約する場合は、Estimator入力とPendingEntryの表現を拡張する。
     */
    class InitialPriorityCompleter {
    public:
        struct Config {
            ReplayInitialPriorityMode mode = ReplayInitialPriorityMode::FIXED; ///< 初期優先度の決定方式
            float fixed_raw_priority = 1.0f; ///< FIXEDで適用するper.alpha変換前の優先度
            int n_step = 1;                  ///< sampleable判定に使う未来観測幅
            int unroll_steps = 0;            ///< sampleable判定に使う未来系列幅
        };
        struct PendingEntry {
            int64_t logical_time_idx = 0; ///< 開始stepのenv内単調増加index
            int64_t flat_slot_index = 0;  ///< 初期優先度を適用する物理slot
            float target_return = 0.0f;   ///< ExperienceQueue通過後の確定済みtarget return
            float discount = 0.0f;        ///< 収益を確定したPushでの割引率
            std::vector<float> extra_component_returns;
            std::vector<float> extra_component_discounts;
            bool terminal = false;        ///< bootstrapを行わない真の終端か
            bool truncated = false;       ///< 終端観測を推論せずmaxへfallbackする打切りか
            int actual_n_steps = 1;       ///< 終端短縮を反映した実n-step数
            std::optional<ReplayInitialPriorityHintRow> start_hint; ///< 開始stepのopaqueなhint行
        };
        struct Stats {
            int64_t attempt_count = 0;             ///< Actor近似completionを試みた累積件数
            int64_t success_count = 0;             ///< Actor近似priorityを適用できた累積件数
            int64_t truncation_fallback_count = 0; ///< truncatedを理由にmaxへfallbackした累積件数
            int64_t nonfinite_fallback_count = 0;  ///< nonfiniteを理由にmaxへfallbackした累積件数
        };
    public:
        InitialPriorityCompleter(
            Config config, int64_t num_envs,
            std::unique_ptr<InitialPriorityEstimator> estimator);
        /// target return確定済みのreal transitionを、env別の完成待ちFIFOへ追加する。
        void Enqueue(int64_t env_idx, PendingEntry entry);
        /// sampleableになったFIFO先頭から、初期優先度とsourceを同じ同期区間で適用する。
        void CompleteReady(
            int64_t env_idx,
            const std::optional<ReplayInitialPriorityHintRow>& current_hint,
            int64_t current_logical_idx,
            const ValidIndexManager& index_manager,
            ReplayPriorityStore& priority_store);
    public:
        /// public metricsへ変換するための累積counter snapshotを返す。
        Stats GetStats() const { return stats_; }
    private:
        Config config_;
        std::unique_ptr<InitialPriorityEstimator> estimator_;
        std::vector<std::deque<PendingEntry>> pending_;
        Stats stats_;
    };

    /// productionとテストで共用し、PER時だけcompletion Moduleを構築する。
    std::unique_ptr<InitialPriorityCompleter> CreateInitialPriorityCompleter(
        const ReplayBufferConfig& config,
        int64_t num_envs,
        std::unique_ptr<InitialPriorityEstimator> estimator);


    // ======================================================
    // SumTree (汎用部品)
    // ======================================================

    template <typename Value>
    class SumTree {
        static_assert(std::is_floating_point_v<Value>, "SumTree Value must be a floating-point type.");
    public:
        explicit SumTree(int64_t capacity) : capacity_(capacity)
        {
            tree_.assign(2 * capacity_ - 1, Value{ 0 });
        }

        void Update(int64_t index, Value priority)
        {
            int64_t tree_idx = index + capacity_ - 1;
            const Value change = priority - tree_[tree_idx];
            tree_[tree_idx] = priority;
            while (tree_idx != 0) {
                tree_idx = (tree_idx - 1) / 2;
                tree_[tree_idx] += change;
            }
        }

        Value GetTotalPriority() const
        {
            return tree_[0];
        }

        int64_t Retrieve(Value value) const
        {
            int64_t tree_idx = 0;
            while (tree_idx < capacity_ - 1) {
                const int64_t left = 2 * tree_idx + 1;
                const int64_t right = left + 1;
                if (value <= tree_[left]) {
                    tree_idx = left;
                } else {
                    value -= tree_[left];
                    tree_idx = right;
                }
            }
            return tree_idx - capacity_ + 1;
        }

        Value GetPriority(int64_t index) const
        {
            return tree_[index + capacity_ - 1];
        }

        int64_t Capacity() const { return capacity_; }
    private:
        int64_t capacity_;
        std::vector<Value> tree_;
    };


    // ======================================================
    // Facade (DefaultReplayBuffer)
    // ======================================================

    class DefaultReplayBuffer final : public EpisodeReplayBuffer {
    public:
        DefaultReplayBuffer(
            const ReplayBufferConfig& config,
            const EnvSpec& env_spec,
            int64_t num_envs,
            std::unique_ptr<ExperienceQueueController> queue_controller,
            std::unique_ptr<ReplayExperienceBuilder> builder,
            std::shared_ptr<ReplayExperienceSampler> sampler,
            std::shared_ptr<ReplayPriorityStore> priority_store,
            std::shared_ptr<ExperienceSampleExtractor> extractor,
            std::unique_ptr<InitialPriorityCompleter> initial_priority_completer,
            torch::Device device,
            bool pin_memory);
    public:
        bool TryValidatePriorityKeys(std::span<const int64_t> keys) const override;
    public:
        EpisodeExperience ExportLastEpisode(int64_t lane, int64_t max_length) const override;
        void ReplaceLane(int64_t lane, const EpisodeExperience& episode, const TensorDict& extra_info) override;
    public:
        void Push(const BatchExperience& batch_exp, std::span<const float> gammas) override;
        void Sample(ExperienceSamples& out_samples, int64_t minibatch_size, float beta, std::span<const float> gammas) const override;
        const TensorSpecMap& GetSampleObsSpecs() const override { return sample_obs_specs_; }
    public:
        bool SampleUniqueUniform(ExperienceSamples& out_samples, int64_t batch_size, anet::RandomGenerator& random, std::span<const float> gammas) const override;
        SamplingHistoryProbeResult ProbeSamplingHistory(
            const SamplingHistoryProbeRequest& request, anet::RandomGenerator* random, std::span<const float> gammas) const override;
        int64_t Size() const override;
    public:
        ReplayPriorityUpdateResult UpdatePriorities(
            const std::vector<int64_t>& item_keys, const std::vector<float>& priorities) override;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index) const override;
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index) const override;
    public:
		/// デバッグ用: Storageの内容とValid Indexをログに出力する
        void DumpToLog() const;
    private:
        void ProcessQueue(
            int64_t env_idx,
            const std::optional<ReplayInitialPriorityHintRow>& current_hint,
            int64_t current_logical_idx, std::span<const float> gammas); // 内部パイプラインの駆動
        int64_t OnSlotWritten(int64_t flat_slot_index);
    private:
        int64_t EncodeReplayItemKey(int64_t flat_slot_index) const;
        DecodedReplayItemKey DecodePriorityKey(int64_t key) const;
    private:
        void InvalidateAccessorCacheForStorage();
        void InvalidateAccessorCacheForPriority();
        std::optional<std::vector<torch::Tensor>> TryGetCachedTensorVector(const std::string& key, int64_t index) const;
        void StoreTensorVectorCache(const std::string& key, int64_t index, std::vector<torch::Tensor> value) const;
    private:
        std::optional<float> ReadSamplerScalar(const std::string& key, std::optional<float> no_store) const;
        float ReadCompletionScalar(int64_t InitialPriorityCompleter::Stats::* member, bool ratio) const;
    private:
        void MarkSampledOnce(const torch::Tensor& indices) const;
        void RecordEvictionIfSampleable(
            int64_t env_idx,
            int64_t time_idx,
            int64_t* evicted_sampleable_count,
            int64_t* evicted_never_sampled_count);
        void StoreLastEvictionStats(int64_t evicted_sampleable_count, int64_t evicted_never_sampled_count);
    private:
        struct TensorVectorCacheEntry {
            std::string key;
            int64_t index = -1;
            uint64_t storage_version = 0;
            uint64_t priority_version = 0;
            std::vector<torch::Tensor> value;
        };
    private:
        ReplayBufferConfig config_;
        TensorSpecMap sample_obs_specs_;
        int64_t num_envs_;
        int64_t capacity_per_env_;
    private:
        std::unique_ptr<ReplayExperienceStorage> storage_;
        int history_lookback_ = 0; ///< Sample の各基準点より前に必要な行数。
        int sample_n_step_ = 1; ///< sampleableだけに適用する未来側の幅。readyの幅はconfig_.n_step。
        std::unique_ptr<ValidIndexManager> index_manager_;
    private:
        std::unique_ptr<ExperienceQueueController> queue_controller_;
        std::unique_ptr<ReplayExperienceBuilder> builder_;
        std::shared_ptr<ReplayExperienceSampler> sampler_;
        std::shared_ptr<ReplayPriorityStore> priority_store_;
        std::shared_ptr<ExperienceSampleExtractor> extractor_;
        std::unique_ptr<InitialPriorityCompleter> initial_priority_completer_;
    private:
        std::vector<ExperienceQueue> queues_;
        std::vector<bool> lane_expects_episode_start_;
        std::vector<int64_t> generations_;
        int64_t actual_capacity_ = 0;
        int64_t priority_update_stale_drop_count_ = 0;
    private:
        mutable std::shared_mutex storage_mutex_;
        mutable std::mutex metadata_mutex_;
        mutable std::mutex accessor_cache_mutex_;
    private:
        mutable std::vector<uint8_t> sampled_once_;
        int64_t last_evicted_sampleable_count_ = 0;
        int64_t last_evicted_never_sampled_count_ = 0;
        float last_evicted_never_sampled_ratio_ = std::numeric_limits<float>::quiet_NaN();
    private:
        uint64_t accessor_storage_version_ = 0;
        uint64_t accessor_priority_version_ = 0;
        mutable std::vector<TensorVectorCacheEntry> tensor_vector_cache_;
    };

} // namespace anet::rl
