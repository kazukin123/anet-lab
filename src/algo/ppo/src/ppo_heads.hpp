#pragma once

#include "anet/nn_head.hpp"

namespace anet::rl::ppo {

    /// 対角 Gaussian の平均は観測から作り、探索幅は次元ごとに学習する。
    class GaussianHeadFactory final : public anet::nn::NetworkHeadFactory {
    public:
        GaussianHeadFactory(int64_t dimensions, float log_std_init, anet::nn::WeightInitConfig init)
            : dimensions_(dimensions), log_std_init_(log_std_init), init_(std::move(init)) {}
        std::shared_ptr<anet::nn::NetworkHead> CreateHead(const anet::TensorDict& dummy_features) const override;
    private:
        int64_t dimensions_;
        float log_std_init_;
        anet::nn::WeightInitConfig init_;
    };

} // namespace anet::rl::ppo
