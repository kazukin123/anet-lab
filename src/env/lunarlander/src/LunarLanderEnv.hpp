// LunarLanderEnv.hpp

#pragma once

#include <memory>
#include <type_traits>
#include <string>
#include <vector>
#include <optional>
#include <box2d/box2d.h>
#include <torch/torch.h>
#include "anet/random.hpp"
#include "anet/config.hpp"
#include "anet/env.hpp"

namespace anet::rl::env {

    inline constexpr char kLunarLanderClassId[] = "LunarLanderEnv";
    inline constexpr char kContinuousLanderClassId[] = "LunarLanderContinuousEnv";

    constexpr float kMainEngineForce = 40.0f;   ///< メインエンジンの推力
    constexpr float kSideEngineForce = 10.0f;   ///< サイドエンジンの推力
    constexpr float kSideEngineTorque = 5.0f;   ///< サイドエンジンの回転トルク
    constexpr float kLanderRadius = 0.25f;      ///< Lander本体（円形）の半径

    constexpr int kActionNoop = 0;
    constexpr int kActionLeft = 1;
    constexpr int kActionMain = 2;
    constexpr int kActionRight = 3;
    constexpr int kActionCount = 4;

    /// LunarLander 環境の設定
    struct LunarLanderEnvConfig : public anet::Config {
        int limit_step = 1000;
        float world_half_width = 1.5f;
        float world_height = 2.0f;
        float ground_y = 0.0f;
        float gravity = -10.0f;
        bool obs_include_action = false;

        bool enable_wind = false;
        float wind_power = 15.0f;       ///< Gym の WIND_POWER 相当
        float turbulence_power = 1.5f;  ///< Gym の TURBULENCE_POWER 相当
        std::string wind_stop_mode = "ground";

        int terrain_point_count = 21;   ///< 地形 polyline の頂点数（少なくとも 2）
        float terrain_noise_height = 0.3f; ///< 地形高さノイズの上限
        std::string contact_mode = "ground";
        std::string landing_detection_mode = "contact";

        struct {
            float x_range = 1.0;
            float y_range = 0.0;
            float x_velocity_range = 0.0;
            float y_velocity_range = 0.0;
            float angle_range = 0.1;
            float angular_velocity_range = 0.0;
        } init;

        /// @todo terrain_point_count / terrain_noise_height の適切な値を検討する。

        LunarLanderEnvConfig(
            const anet::ConfigData& config_data = anet::EmptyConfigData,
            const std::string& config_prefix = "")
            : anet::Config(config_data, kLunarLanderClassId, config_prefix)
        {
            ANET_READ_CONFIG(config_data, limit_step);
            ANET_READ_CONFIG(config_data, world_half_width);
            ANET_READ_CONFIG(config_data, world_height);
            ANET_READ_CONFIG(config_data, ground_y);
            ANET_READ_CONFIG(config_data, gravity);
            ANET_READ_CONFIG(config_data, obs_include_action);
            ANET_READ_CONFIG(config_data, enable_wind);
            ANET_READ_CONFIG(config_data, wind_power);
            ANET_READ_CONFIG(config_data, turbulence_power);
            ANET_READ_CONFIG(config_data, wind_stop_mode);
            ANET_READ_CONFIG(config_data, terrain_point_count);
            ANET_READ_CONFIG(config_data, terrain_noise_height);
            ANET_READ_CONFIG(config_data, contact_mode);
            ANET_READ_CONFIG(config_data, landing_detection_mode);
            ANET_READ_CONFIG(config_data, init.x_range);
            ANET_READ_CONFIG(config_data, init.y_range);
            ANET_READ_CONFIG(config_data, init.x_velocity_range);
            ANET_READ_CONFIG(config_data, init.y_velocity_range);
            ANET_READ_CONFIG(config_data, init.angle_range);
            ANET_READ_CONFIG(config_data, init.angular_velocity_range);


            ANET_ASSERT(terrain_point_count >= 2);
            if (wind_stop_mode != "none" && wind_stop_mode != "ground" && wind_stop_mode != "pad") {
                ANET_SYSTEM_ERROR("Invalid " << GetFullKey("wind_stop_mode") << ": "
                    << wind_stop_mode << ". Expected none, ground, or pad.");
            }
            if (contact_mode != "ground" && contact_mode != "pad") {
                ANET_SYSTEM_ERROR("Invalid " << GetFullKey("contact_mode") << ": "
                    << contact_mode << ". Expected ground or pad.");
            }
            if (landing_detection_mode != "contact" && landing_detection_mode != "not_awake") {
                ANET_SYSTEM_ERROR("Invalid " << GetFullKey("landing_detection_mode") << ": "
                    << landing_detection_mode << ". Expected contact or not_awake.");
            }
        }
    };

    /// 離散版と連続版が共有する Box2D の世界、観測、報酬。
    class LunarLanderWorld : public anet::RandomHolder {
    public:
        LunarLanderWorld(const LunarLanderEnvConfig& config, const torch::Device& device,
            const std::string& name, std::optional<anet::seed_t> seed);
        ~LunarLanderWorld();

        EnvSpec GetSpec(bool continuous) const;
        std::shared_ptr<const SingleResetResult> Reset();
        std::shared_ptr<const SingleStepResult> Step(float main, float side, int64_t action);
        std::optional<float> GetScalar(const std::string& key, int64_t index) const;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index) const;
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index) const;
    private:
        class Result;
        class ResetResult;
        class StepResult;
    private:
        void buildWorld(float init_x, float init_y, float init_angle);
        void destroyWorld();

        void buildGround();
        void buildLander(float init_x, float init_y, float init_angle);
    private:
        void applyWind();
        bool shouldStopWind() const;
        bool legTouchesGround(const b2Body* leg_body) const;
        bool legTouchesPad(const b2Body* leg_body) const;
    private:
        void applyActionForce(float main, float side);
    private:
        anet::rl::SingleState makeState() const;
        float computeShaping(const anet::rl::SingleState& state) const;
    private:
        std::pair<float, float> calcReward(const anet::rl::SingleState& state, bool crashed, bool landed, float main, float side);
        bool checkCrash() const;
        bool checkLanded() const;
    private:
        // 着陸パッドの水平区間と高さ
        struct PadInfo {
            float x1 = 0.0f;
            float x2 = 0.0f;
            float y = 0.0f;
        };
    private:
        anet::log::Logger log;
        LunarLanderEnvConfig config_;
        torch::TensorOptions float_opt_;
        torch::TensorOptions bool_opt_;
    private:
        std::unique_ptr<b2World> world_;
        b2Body* ground_body_ = nullptr;
        b2Body* lander_body_ = nullptr;
        b2Body* left_leg_body_ = nullptr;
        b2Body* right_leg_body_ = nullptr;
        b2WeldJoint* left_leg_joint_ = nullptr;
        b2WeldJoint* right_leg_joint_ = nullptr;
    private:
        std::vector<b2Vec2> terrain_points_;
        PadInfo pad_info_;
    private:
        bool body_contact_ = false;
        bool left_leg_contact_ = false;
        bool right_leg_contact_ = false;
        int left_leg_contact_count_ = 0;
        int right_leg_contact_count_ = 0;
    private:
        int step_count_ = 0;
        float last_wind_x_ = 0.0f;
        float last_wind_torque_ = 0.0f;
        int64_t wind_idx_ = 0;
        int64_t torque_idx_ = 0;
        int64_t last_action_ = -1; ///< 直前に実行した action。-1 は Reset 直後の未行動を表す。
    private:
        float last_shaping_ = 0.0f;
        bool has_prev_shaping_ = false;
    private:
        // ContactListener は脚の接地を検出するために使用
        class ContactListener : public b2ContactListener {
        public:
            explicit ContactListener(LunarLanderWorld& env) : env_(env) {}
            void BeginContact(b2Contact* contact) override;
            void EndContact(b2Contact* contact) override;
        private:
            LunarLanderWorld& env_;
        };
    private:
        std::unique_ptr<ContactListener> contact_listener_;
    };

    /// 単体環境の共通操作を物理シミュレーションに委譲する。
    template<class Interface>
    class LunarLanderBase : public Interface {
    public:
        LunarLanderBase(const LunarLanderEnvConfig& config, const torch::Device& device,
            const std::string& name, std::optional<anet::seed_t> seed = std::nullopt,
            RunMode run_mode = RunMode::Train)
            : world_(config, device, name, seed), name_(name), run_mode_(run_mode), config_data_(config.GetScopedConfigData())
        {
            ANET_CHECK_MSG(!name.empty(), "Env name must not be empty.");
            if constexpr (std::is_same_v<Interface, SingleContinuousEnv>) {
                ANET_CHECK_MSG(!config.obs_include_action, "Continuous LunarLander requires " << config.GetFullKey("obs_include_action") << "=false.");
            }
        }

        const std::string& GetName() const override { return name_; }
        RunMode GetRunMode() const override { return run_mode_; }
        EnvSpec GetSpec() const override { return world_.GetSpec(std::is_same_v<Interface, SingleContinuousEnv>); }
        std::optional<ConfigData> GetConfigData() const override { return config_data_; }
        std::shared_ptr<const SingleResetResult> Reset() override { return world_.Reset(); }
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override
        { return world_.GetScalar(key, index); }
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index = -1) const override
        { return world_.GetTensor(key, index); }
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string& key, int64_t index = -1) const override
        { return world_.GetTensorVector(key, index); }
    protected:
        LunarLanderWorld world_;
    private:
        std::string name_;
        RunMode run_mode_;
        std::optional<ConfigData> config_data_;
    };

    class LunarLanderEnv : public LunarLanderBase<SingleDiscreteEnv> {
    public:
        using LunarLanderBase::LunarLanderBase;
        std::shared_ptr<const SingleStepResult> Step(int64_t action) override;
    };

    class LunarLanderContinuousEnv : public LunarLanderBase<SingleContinuousEnv> {
    public:
        using LunarLanderBase::LunarLanderBase;
        std::shared_ptr<const SingleStepResult> Step(std::span<const float> action) override;
    };

    class LunarLanderContinuousEnvFactory : public SingleContinuousEnvFactory {
    public:
        std::string GetTargetEnvClassId() const override { return kContinuousLanderClassId; }
        std::string GetDefaultConfigPrefix() const override { return kLunarLanderClassId; }
        void ValidateConfig(const ConfigData& data, RunMode, const std::string& prefix) const override;
        std::shared_ptr<SingleContinuousEnv> CreateSingleEnv(const ConfigData& data, const torch::Device& device,
            const std::string& name, std::optional<seed_t> seed, RunMode mode, const std::string& prefix) override;
    };

    class LunarLanderEnvFactory : public anet::rl::SingleDiscreteEnvFactory {
    public:
        LunarLanderEnvFactory() = default;

        void ValidateConfig(const anet::ConfigData& data, anet::rl::RunMode, const std::string& prefix) const override
        {
            (void)LunarLanderEnvConfig(data, prefix);
        }

        std::string GetTargetEnvClassId() const override { return kLunarLanderClassId; }

        std::shared_ptr<anet::rl::SingleDiscreteEnv> CreateSingleEnv(
            const anet::ConfigData& config_data,
            const torch::Device& device,
            const std::string& name,
            std::optional<anet::seed_t> seed = std::nullopt,
            anet::rl::RunMode run_mode = anet::rl::RunMode::Train,
            const std::string& config_prefix = "") override;
    };
}
