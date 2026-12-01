#pragma once
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include "anet/config.hpp"
#include "anet/rl.hpp"

namespace anet::rl {

    // ======================================================
    // Probe interface
    // ======================================================

    /**
     * @brief TimeHistogram 用の float ベクトル Probe
     */
    class VectorProbe {
    public:
        virtual std::optional<std::vector<float>> GetVector(const UpdateEvent& event) const = 0;
        virtual std::optional<std::vector<float>> GetVector(const TrainEvent& event) const { return GetVector((UpdateEvent)event); }

        virtual std::string GetName() const = 0;
        virtual std::optional<float> GetMin() const = 0;
        virtual std::optional<float> GetMax() const = 0;

        virtual ~VectorProbe() = default;
    };

    class TensorVectorProbe : public VectorProbe {
    public:
        enum class Source { EXPERIENCE, AGENT };
    public:
        TensorVectorProbe(
            Source source, const std::string& key,
            int index,
            const anet::rl::StateSpec* state_spec = nullptr,
            const anet::rl::ActionSpec* action_spec = nullptr,
            std::optional<float> min_override = std::nullopt,
            std::optional<float> max_override = std::nullopt,
            std::optional<std::string> name = std::nullopt);

        std::optional<std::vector<float>> GetVector(const UpdateEvent& event) const override;

        std::string GetName() const override { return name_; }
        std::optional<float> GetMin() const override { return min_; }
        std::optional<float> GetMax() const override { return max_; }
    private:
        Source source_;
        std::string name_;
        std::string key_;
        int index_;
        std::optional<float> min_;
        std::optional<float> max_;
    };

    // ======================================================
    // Sweep
    // ======================================================

    class ISweepInputGenerator {
    public:
        // -1 の axis は Generator が決めてよい
        /// @param grid_width gridの幅。-1は指定しないの意味
        /// @param grid_height gridの高さ。-1は指定しないの意味
        /// @brief Observer側からの希望Gridサイズを受け取る
        virtual void ApplyGridSize(int grid_width, int grid_height) = 0;

        /// @brief Generator が最終決定した Gridサイズ
        virtual std::pair<int, int> GetGridSize() const = 0;

        /// @return TensorDict: 各Tensorは [W*H, ...obs_shape]、device上
        virtual anet::TensorDict BuildInputTensor() = 0;

        virtual ~ISweepInputGenerator() = default;
    };

    struct ExtractResult {
        torch::Tensor grid;                          // HeatMap 用
        std::vector<std::string> labels;             // それぞれの scalar 名
        std::vector<torch::Tensor> scalars;          // 個別 scalar 値（GPU Tensor）
    };

    using ValueExtractFunction = std::function<
        ExtractResult(const torch::Tensor& t, const std::unordered_set<std::string>& required_labels) >;

    /**
     * @brief SweepedHeatMap の出力処理側インタフェース。
     * batched NN 出力から HeatMap の 1セル値を抽出する役割を持つ。
     *
     * GridSize は InputGenerator が決定し、Observer が確定値を通知する。
     */
    class ISweepOutputExtractor {
    public:
        virtual ~ISweepOutputExtractor() = default;

        /**
         * @brief Observer から確定された GridSize を受け取る。
         * @param grid_width  グリッド幅 (W)
         * @param grid_height グリッド高さ (H)
         */
        virtual void ApplyGridSize(int grid_width, int grid_height) = 0;

        /**
         * @brief OutputExtractor が保持している最終 GridSize を返す。
         * @return (width, height)
         */
        virtual std::pair<int, int> GetGridSize() const = 0;

        /// @brief batched output から W*H 個の値を GPU 上で抽出
        /// @return shape = [W*H], dtype=float32, device=device
        virtual ExtractResult Extract(const torch::Tensor& output,
            const std::unordered_set<std::string>& required_labels) = 0;
    };

    namespace extractor {
        using IdxExtractor = std::function<ExtractResult(const torch::Tensor&, const std::unordered_set<std::string>&, int)>;
        IdxExtractor SelectIdxExtractor(const std::string& name);
    }

    /**
        * @brief
        * RL の State を 2軸で sweep し、NN 入力テンソルを生成する。
        * 同時に NN 出力から値抽出を行う。
        * ISweepInputGenerator / ISweepOutputExtractor を統合した処理クラス。
        */
    class StateSweepProcessor : public ISweepInputGenerator, public ISweepOutputExtractor {
    public:
        /**
            * @param env_spec      状態仕様
            * @param x_index       X 軸に割り当てる state flatten index
            * @param y_index       Y 軸に割り当てる state flatten index
            * @param base_state    Sweep ベースとなる state(flatten)。未指定なら zero state。
            * @param x_min_override  X sweep 範囲の最小値（未指定時は StateSpec に従う）
            * @param x_max_override  X sweep 範囲の最大値
            * @param y_min_override  Y sweep 範囲の最小値
            * @param y_max_override  Y sweep 範囲の最大値
            * @param value_extractor 出力抽出関数。デフォルト max(sample)。
            */
        StateSweepProcessor(
            const anet::rl::StateSpec& state_spec,
            int x_index,
            int y_index,
            ValueExtractFunction value_extract_fn,
            std::string obs_key = anet::rl::ObsKeys::kVector,
            const torch::Device& device = torch::kCUDA,
            std::optional<torch::Tensor> base_state = std::nullopt,
            std::optional<float> x_min_override = std::nullopt,
            std::optional<float> x_max_override = std::nullopt,
            std::optional<float> y_min_override = std::nullopt,
            std::optional<float> y_max_override = std::nullopt,
            const ConfigFullKeyTable& full_keys = {}
        );

        ~StateSweepProcessor() override = default;
    public:
        void ApplyGridSize(int width, int height) override;
        std::pair<int, int> GetGridSize() const override;
    public:
        anet::TensorDict BuildInputTensor() override;
    public:
        ExtractResult Extract(const torch::Tensor& batched_out,
            const std::unordered_set<std::string>& required_labels) override;
    private:
        const anet::rl::StateSpec state_spec_;
        const torch::Device device_;
        const std::string obs_key_;

        int x_index_;
        int y_index_;

        // Sweep 範囲
        float x_min_;
        float x_max_;
        float y_min_;
        float y_max_;

        // Base(flatten) state
        torch::Tensor base_flatten_;

        // GridSize（InputGenerator が決定して OutputExtractor に伝える）
        int grid_w_ = 256;
        int grid_h_ = 256;

        // NN 出力 → 値抽出
        ValueExtractFunction value_extract_fn_;
    };

} // namespace anet::rl
