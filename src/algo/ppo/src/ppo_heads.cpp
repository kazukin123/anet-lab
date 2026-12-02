#include "ppo_heads.hpp"
#include "ppo_network_model.hpp"

using namespace anet::rl::ppo;

namespace {

    class GaussianHead final : public anet::nn::LinearHead {
    public:
        GaussianHead(int64_t inputs, int64_t dimensions, float log_std_init, const anet::nn::WeightInitConfig& init)
            : LinearHead(inputs, dimensions, NetworkModel::kMeanKey, init)
            , log_std_(register_parameter(NetworkModel::kLogStdKey, torch::full({ dimensions }, log_std_init))) {}

        anet::TensorDict Forward(const anet::TensorDict& features, const anet::nn::NetworkForwardContext& context) override
        {
            auto outputs = LinearHead::Forward(features, context);
            // Actor は Forward の後でロックを解放する。同じ世代の平均と組にできるよう、
            // パラメータ本体への view を返さず、次元数ぶんだけ値を写してから行方向へ展開する。
            outputs.Set(NetworkModel::kLogStdKey, log_std_.clone().expand_as(outputs.At(NetworkModel::kMeanKey)));
            return outputs;
        }
    private:
        torch::Tensor log_std_;
    };

} // namespace

std::shared_ptr<anet::nn::NetworkHead> GaussianHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    const auto inputs = dummy_features.At(anet::nn::kKey_DefaultOutput).size(-1);
    return std::make_shared<GaussianHead>(inputs, dimensions_, log_std_init_, init_);
}
