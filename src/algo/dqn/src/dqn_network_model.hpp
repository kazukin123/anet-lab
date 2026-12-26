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
#include "anet/random.hpp"
#include "anet/schedule.hpp"
#include "anet/nn_util.hpp"
#include "anet/nn.hpp"
#include "anet/rl.hpp"
#include "anet/scaler.hpp"
#include "anet/replay_buffer.hpp"
#include "anet/agent.hpp"
#include "anet/transfer.hpp"
#include "dqn_math.hpp"

namespace anet::rl::dqn {

    // ======================================================
    // 状態価値の Network
    // ======================================================

    struct StateValueNetworkDefinition {
        anet::nn::NetworkConfig network_config;
        std::shared_ptr<anet::nn::NetworkHeadFactory> head_factory;
        anet::seed_t seed;
    };

    /// 推論で使う online の組。評価用の写しも同じ入力の対応を使う。
    struct StateValueNetworks {
        anet::TensorDict Predict(const anet::TensorDict& obs) const;
        anet::TensorDict MakeInput(const anet::TensorDict& obs, const anet::TensorDict& output,
            int64_t count, bool stop) const;

        std::shared_ptr<anet::nn::Network> primary;
        std::shared_ptr<anet::nn::Network> value;
        std::vector<std::string> output_keys;
        std::vector<std::string> observations;
    };


    // ======================================================
    // Skip Network の構成
    // ======================================================

    struct SkipNetworkDefinition {
        SkipConfig config;
        anet::nn::NetworkConfig network_config;
        std::shared_ptr<anet::nn::NetworkHeadFactory> head_factory;
        anet::seed_t seed;
    };


    // ======================================================
    // NetworkModel
    // ======================================================

    class NetworkModel : public anet::Serializable {
    public:
        static constexpr const char* kKeyActionInput = "action";
        static constexpr char kStateValueFunction[] = "state-value-net.forward";
    public:
        NetworkModel(
            const NetworkModelConfig& config,
            const torch::Device device,
            const anet::nn::NetworkConfig& network_config,
            const anet::TensorSpecMap& obs_spec,
            int64_t n_actions,
            std::shared_ptr<anet::nn::NetworkHeadFactory> head_factory,
            bool distributional,
            anet::seed_t network_seed,
            const SkipNetworkDefinition* skip_definition = nullptr,
            const StateValueNetworkDefinition* state_value_definition = nullptr);
    protected:
        NetworkModel(
            const NetworkModelConfig& config,
            std::shared_ptr<anet::nn::Network> online_net,
            std::shared_ptr<anet::nn::Network> target_net,
            int64_t n_actions,
            bool distributional);
    public:
        /// 訓練モードを一時的に有効にし、復元して返す。
        anet::TensorDict ForwardOnlineWithTrain(const anet::TensorDict& obs, anet::nn::NetworkForwardExecutor& forward, const anet::nn::NetworkForwardCallInfo& info,
            anet::ForwardCapture* capture = nullptr) const;
        anet::TensorDict ForwardOnlineUpTo(const anet::TensorDict& obs, const std::string& branch_key,
            anet::ForwardCapture* capture = nullptr) const;
    public:
        // Network取得
        std::shared_ptr<anet::nn::Network> GetOnlineNetwork() { return online_net_; }
        std::shared_ptr<anet::nn::Network> GetTargetNetwork() { return target_net_; }
        std::shared_ptr<anet::nn::Network> GetSkipOnlineNetwork() { return skip_online_net_; }
        std::shared_ptr<anet::nn::Network> GetSkipTargetNetwork() { return skip_target_net_; }
        const SkipConfig& GetSkipConfig() const { return skip_config_; }
        const StateValueNetworks& GetStateValueNetworks() const { return state_value_; }
    public:
        /// 分布型Head判定
        bool IsDistributional() const;
    public:
        /// online_netのパラメータ取得
        std::vector<torch::Tensor> GetOnlineParameters() const;
        torch::OrderedDict<std::string, torch::Tensor> GetOnlineNamedParameters() const;
    public:
        /// target network 同期
        void UpdateTarget(anet::rl::step_t learn_step, float tau);
        const anet::ProfiledValueConfig<float>& GetSoftUpdateTauConfig() const { return config_.soft_update_tau; }
        int GetHardUpdateInterval() const { return config_.hard_update_interval; }
        std::string GetHardUpdateIntervalKey() const { return config_.full_keys.GetFullKey("hard_update_interval"); }
    public:
        /// メトリクス用：TensorDict
        std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key, const torch::Device& device);
    public:
        int64_t Save(OutputArchive& archive) const override;
        int64_t Load(InputArchive& archive) override;
        int64_t LoadCheckpoint(InputArchive& archive, bool has_skip, bool has_value = false);
    private:
        void BuildStateValue(const StateValueNetworkDefinition& definition, const anet::nn::NetworkConfig& primary,
            const anet::TensorSpecMap& obs_spec, torch::Device device);
        void ValidateSpectralNormSoftUpdateConfig() const;
        void SoftUpdate(float tau);
        void HardUpdate();
    private:
        const anet::rl::dqn::NetworkModelConfig config_;
        std::shared_ptr<anet::nn::Network> online_net_;
        std::shared_ptr<anet::nn::Network> target_net_;
        SkipConfig skip_config_;
        std::shared_ptr<anet::nn::Network> skip_online_net_;
        std::shared_ptr<anet::nn::Network> skip_target_net_;
        StateValueNetworks state_value_;

        int64_t n_actions_;
        bool distributional_;
    };


    // ======================================================
    // Skip Network の入出力
    // ======================================================

    anet::TensorDict MakeSkipInput(const anet::TensorDict& obs, const anet::TensorDict& primary,
        const torch::Tensor& actions, bool stop_gradient);

    anet::TensorDict ReadSkipValues(const anet::TensorDict& output, const anet::TensorDict& primary,
        const torch::Tensor& actions, const SkipConfig& config);

} // namespace anet::rl::dqn
