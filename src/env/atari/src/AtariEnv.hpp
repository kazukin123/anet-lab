#pragma once

#include <bitset>
#include <cstdint>
#include <memory>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "AtariPreprocess.hpp"
#include "anet/config.hpp"
#include "anet/env.hpp"
#include "anet/random.hpp"

namespace ale {
    class ALEInterface;
}

namespace anet::rl::env {

    // ======================================================
    // Human Normalized Score
    // ======================================================

    /**
     * @brief 人間正規化スコアの基準表。
     *
     * 2 系統が併存しており値が実質的に異なる（例: Pong の human は 14.6 対 9.3）。
     * どちらの表で正規化したかを取り違えると文献比較が狂うため、キーを分けて両方出す。
     */
    enum class HnsBaseline {
        Dqn57,      ///< Wang et al. 2016 系 57 ゲーム表。DeepMind dqn_zoo/atari_data.py と同一値。Rainbow / IQN / Agent57 / BBF が使う現代標準
        Nature49,   ///< Mnih et al. 2015 Extended Data Table 2 の 49 ゲーム表
    };

    /**
     * @brief 人間正規化スコア HNS を % 表記（100 = 人間）で返す。
     *
     * `100 * (raw_score - random) / (human - random)`。分母は絶対値化しない
     * （dqn_zoo / Dopamine / IQN / Agent57 と同一式）。
     *
     * @param game      ALE の rom() 表記（snake_case）
     * @param raw_score reward clip 前の生スコア
     * @return 基準表に game が無ければ std::nullopt
     */
    std::optional<float> HumanNormalizedScore(
        const std::string& game, float raw_score, HnsBaseline baseline);


    // ======================================================
    // RAM の計測
    // ======================================================

    enum class RamMetricReducer {
        MaxSeen, MinSeen, DistinctSeen, IncCount, DecCount, ReachCount, BitRiseCount, BitFallCount,
        LastSeen, StaySteps, FirstSeenSteps, ChangeCount
    };

    enum class RamMetricComparison {
        Equal, NotEqual, Less, LessOrEqual, Greater, GreaterOrEqual
    };

    struct RamMetricCondition {
        uint8_t address;
        RamMetricComparison comparison;
        uint8_t value;

        bool IsMet(uint8_t actual) const;
    };

    struct RamMetricDefinition {
        std::string label;
        uint8_t address = 0;
        RamMetricReducer reducer = RamMetricReducer::MaxSeen;
        uint8_t target = 0;
        uint8_t mask = 0;
        uint8_t from = 0;
        std::optional<RamMetricCondition> condition;
    };

    struct RamMetricState {
        RamMetricDefinition definition;
        uint8_t previous = 0;
        int64_t value = 0;
        std::bitset<256> seen;

        void Begin(uint8_t initial);
        void Observe(uint8_t current, int64_t game_steps = 0, bool condition_matches = true);
        void ObserveStepEnd(uint8_t current, bool condition_matches);
        bool HasValue() const { return value >= 0; }
        int64_t Value() const { return value; }
        bool ShouldDisplay() const;
    };


    // ======================================================
    // AtariEnv
    // ======================================================

    struct AtariEnvConfig : public anet::Config {
        struct RewardConfig {
            enum class Mode { Raw, Clip };
            struct EventValues { float life_loss = 0.0f; };

            float Apply(float points, bool lost_life) const;

            Mode mode = Mode::Clip;
            EventValues raw;
            EventValues clip;
        };

        explicit AtariEnvConfig(
            const anet::ConfigData& config_data,
            const std::string& config_prefix = "");

        void Validate() const;

        std::string game;
        std::string rom_dir;
        int screen_size = 84;
        atari::ResizeMode resize_mode = atari::ResizeMode::AdaptiveAverage;
        int frame_skip = 4;
        bool max_pool = true;
        float repeat_action_probability = 0.25f;
        int noop_max = 0;
        bool fire_reset = false;
        bool episodic_life = false;
        RewardConfig reward;
        bool full_action_space = false;
        int mode = -1;
        int difficulty = -1;
        int max_episode_frames = 108000;
        bool retain_rgb_frame = true;
        bool display_screen = false;
        bool sound = false;
        std::map<std::string, std::map<int64_t, RamMetricDefinition>> ram_metrics;
        std::set<int64_t> known_ram_metric_numbers;
    private:
        void ReadRamMetrics(const anet::ConfigData& config_data);
    };

    // 補助 NOOP より前の残機と game over を判定に使う。
    bool HasLostLife(int previous_lives, int lives, bool game_over);

    struct AtariScalarContext;
    class AtariEnvTestAccess;

    class AtariEnv final : public SingleDiscreteEnvBase, public anet::RandomHolder {
    public:
        static constexpr char kGameSteps[] = "game_steps";
        static constexpr char kRamMetric[] = "ram_metric";
    public:
        AtariEnv(
            const AtariEnvConfig& config,
            const torch::Device& device,
            const std::string& name,
            std::optional<anet::seed_t> seed = std::nullopt,
            RunMode run_mode = RunMode::Train);
        ~AtariEnv() override;
        EnvSpec GetSpec() const override;
    public:
        std::shared_ptr<const SingleResetResult> Reset() override;
        std::shared_ptr<const SingleStepResult> Step(int64_t action) override;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index = -1) const override;
        std::optional<std::vector<torch::Tensor>> GetTensorVector(
            const std::string& key, int64_t index = -1) const override;
    private:
        friend class AtariEnvTestAccess;  // RAM fixtureの初期条件設定だけに使うテスト専用の入口。
        std::string ResolveRomPath() const;
        void ConfigureAle(const std::string& rom_path);
    private:
        void SelectActions();
        void ApplyResetActions();
        float ApplyFireReset();     ///< fire_reset有効時にFIREを1回打ち、その報酬を返す
    private:
        torch::Tensor CaptureObservation();
        void CaptureRgbFrame();
        AuxData MakeAuxData() const;
        SingleState MakeState(torch::Tensor grid, bool done, bool truncated, bool episode_start) const;
    private:
        void RecordGameCompletion(bool truncated);  ///< 実ゲーム完了値を確定し、同じ値を verbose ログへ 1 行出す
        void AddGameReward(float reward);
    private:
        void BeginRamMetrics();
        void ObserveRamMetrics(int64_t game_steps);
        void ObserveRamStepEnd();
        float ActAndObserve(int action, int64_t game_steps);
        void ResetAleGame();
    private:
        AtariEnvConfig config_;
        std::shared_ptr<const AtariScalarContext> scalar_context_;
        torch::Device device_;
        std::unique_ptr<atari::GrayscaleResizer> resizer_;
        std::unique_ptr<ale::ALEInterface> ale_;
        std::vector<int> action_set_;
        std::vector<std::string> action_labels_;

        float game_score_ = 0.0f;
        int64_t game_steps_ = 0;
        int64_t last_reward_steps_ = 0;
        int64_t life_loss_count_ = 0;
        int64_t episode_count_ = 0; ///< この lane が Step で返した学習エピソードの終了数。
        int current_lives_ = 0;
        bool life_loss_pending_ = false;

        std::vector<RamMetricState> ram_metrics_;

        std::vector<uint8_t> pooled_frame_;
        torch::Tensor rgb_frame_;
    };

    class AtariEnvFactory final : public SingleDiscreteEnvFactory {
    public:
        void ValidateConfig(const anet::ConfigData& data, RunMode, const std::string& prefix) const override
        {
            AtariEnvConfig(data, prefix).Validate();
        }
        std::shared_ptr<SingleDiscreteEnv> CreateSingleEnv(
            const anet::ConfigData& config_data,
            const torch::Device& device,
            const std::string& name,
            std::optional<anet::seed_t> seed = std::nullopt,
            RunMode run_mode = RunMode::Train,
            const std::string& config_prefix = "") override;

        std::string GetTargetEnvClassId() const override { return "AtariEnv"; }
        std::string GetDefaultConfigPrefix() const override { return "AtariEnv"; }
    };

} // namespace anet::rl::env
