// GridMazeEnv.hpp
#pragma once

#include <optional>
#include <string>
#include <vector>
#include <torch/torch.h>
#include "anet/random.hpp"
#include "anet/config.hpp"
#include "anet/env.hpp"

namespace anet::rl::env {

    struct GridMazeEnvConfig : public anet::Config {
        struct RewardConfig {
            float goal = 1.0f;
            float hole = -1.0f;
            float wall = -0.1f;
            float step = -0.01f;
        };

        static constexpr char kSeedModeEpisode[] = "episode";
        static constexpr char kSeedModeProcess[] = "process";

        int width = 5;
        int height = 5;
        std::optional<seed_t> seed;
        std::string seed_mode = kSeedModeProcess;

        float wall_density = 0.2f;
        float hole_density = 0.1f;

        int init_pos_x = 0;
        int init_pos_y = -1;
        int goal_pos_x = -1;
        int goal_pos_y = -1;

        RewardConfig reward;

        int max_steps = 100;

        GridMazeEnvConfig(const anet::ConfigData& config_data = anet::EmptyConfigData,
            const std::string& config_prefix = "")
            : anet::Config(config_data, "GridMazeEnv", config_prefix)
        {
            // 設定を読み取り、生成を始める前にモードの値域を検証する。
            ANET_READ_CONFIG(config_data, width);
            ANET_READ_CONFIG(config_data, height);
            ANET_READ_CONFIG(config_data, seed);
            ANET_READ_CONFIG(config_data, seed_mode);
            ANET_READ_CONFIG(config_data, wall_density);
            ANET_READ_CONFIG(config_data, hole_density);
            ANET_READ_CONFIG(config_data, init_pos_x);
            ANET_READ_CONFIG(config_data, init_pos_y);
            ANET_READ_CONFIG(config_data, goal_pos_x);
            ANET_READ_CONFIG(config_data, goal_pos_y);
            ANET_READ_CONFIG(config_data, reward.goal);
            ANET_READ_CONFIG(config_data, reward.hole);
            ANET_READ_CONFIG(config_data, reward.wall);
            ANET_READ_CONFIG(config_data, reward.step);
            ANET_READ_CONFIG(config_data, max_steps);
            ValidateSeedMode();
        }

        void ValidateSeedMode() const;
    };

    class GridMazeEnv : public anet::rl::SingleDiscreteEnvBase, public anet::RandomHolder {
    public:
        enum class Cell { Empty = 0, Wall = 1, Hole = 2, Goal = 3 };
    public:
        GridMazeEnv(
            const GridMazeEnvConfig& config,
            const torch::Device& device,
            const std::string& name,
            const std::optional<anet::seed_t> seed = std::nullopt,
            anet::rl::RunMode run_mode = anet::rl::RunMode::Train);
        anet::rl::EnvSpec GetSpec() const override;
    public:
        std::shared_ptr<const anet::rl::SingleResetResult> Reset() override;
        std::shared_ptr<const anet::rl::SingleStepResult> Step(int64_t action) override;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index = -1) const override { return std::nullopt; }
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index = -1) const override { return std::nullopt; }
    private:
        void GenerateGridMap();
        bool HasReachableGoal() const;
    private:
        std::vector<float> GetObservation() const;
        anet::rl::AuxData MakeAuxData() const;
    private:
        GridMazeEnvConfig config_;
        torch::TensorOptions obs_opt_;

        std::vector<std::vector<Cell>> map_;
        seed_t current_seed_;
        seed_t initial_seed_;
        bool regeneration_notice_checked_ = false;
        int pos_x_, pos_y_;
        int step_count_;
        int wall_collisions_;
        float ep_reward_sum_;
        bool done_, truncated_, episode_start_;

    };

    class GridMazeEnvFactory : public anet::rl::SingleDiscreteEnvFactory {
    public:
        GridMazeEnvFactory() = default;

        void ValidateConfig(const anet::ConfigData& data, anet::rl::RunMode, const std::string& prefix) const override
        {
            (void)GridMazeEnvConfig(data, prefix);
        }
        std::string GetTargetEnvClassId() const override { return "GridMazeEnv"; }
        std::shared_ptr<anet::rl::SingleDiscreteEnv> CreateSingleEnv(
            const anet::ConfigData& config_data,
            const torch::Device& device, const std::string& name,
            std::optional<anet::seed_t> seed = std::nullopt,
            anet::rl::RunMode run_mode = anet::rl::RunMode::Train,
            const std::string& config_prefix = "") override;
    };

} // namespace anet::rl::env
