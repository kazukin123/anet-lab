#include "anet/distribution.hpp"
#include <string>
#include <numbers>
#include <cmath>
#include "anet/tensor_util.hpp"
#include "anet/diag.hpp"

using namespace anet::rl;

CategoricalDistribution::CategoricalDistribution(const torch::Tensor& logits)
{
    // 形を先に確かめる。行動が 1 つしか無い分布は、抽選も学習も意味を持たない。
    if (!logits.defined() || logits.dim() != 2 || logits.size(1) < 2 || !logits.is_floating_point()) {
        ANET_SYSTEM_ERROR("Invalid categorical logits="
            << (logits.defined() ? anet::ToDefString(logits) : std::string("undefined"))
            << "; expected a floating-point tensor [rows, actions] with actions >= 2.");
    }
    // log π(a|s) = logits_a − log Σ_b exp(logits_b)。
    // log_softmax は最大の logits を引いてから指数を取るので、大きな logits でも桁あふれしない。
    // 半精度の logits でも確率の和が 1 からずれないよう、float32 で正規化する。
    log_probs_ = torch::log_softmax(logits.to(torch::kFloat32), 1);
    probs_ = log_probs_.exp();
}

torch::Tensor CategoricalDistribution::Sample(torch::Generator generator) const
{
    // 行ごとに、確率に比例して 1 つ選ぶ。抽選は微分できないので、結果は勾配を持たない。
    return torch::multinomial(probs_, 1, /*replacement=*/true, generator).squeeze(1);
}

torch::Tensor CategoricalDistribution::GetMode() const
{
    return log_probs_.argmax(1);
}

torch::Tensor CategoricalDistribution::ComputeLogProb(const torch::Tensor& actions) const
{
    // 行動は行ごとに 1 つの番号で受け取る。broadcast で別の形が通らないよう、形と型を確かめる。
    if (!actions.defined() || actions.dim() != 1 || actions.size(0) != log_probs_.size(0)
        || !torch::isIntegralType(actions.scalar_type(), /*includeBool=*/false)) {
        ANET_SYSTEM_ERROR("Invalid categorical actions="
            << (actions.defined() ? anet::ToDefString(actions) : std::string("undefined"))
            << "; expected an integer tensor [" << log_probs_.size(0) << "].");
    }
    // 選ばれた行動の列だけを取り出す。log_probs_ が勾配を持てば、結果も勾配を持つ。
    return log_probs_.gather(1, actions.to(torch::kInt64).unsqueeze(1)).squeeze(1);
}

torch::Tensor CategoricalDistribution::ComputeEntropy() const
{
    // p=0 の項は寄与も勾配も 0。xlogy(0,0) の backward には 0/0 があるため、
    // マスク位置だけ定数 1 に置き換える。1 log 1 は 0 で、ここから勾配は戻らない。
    const auto safe_probs = probs_.masked_fill(probs_.eq(0), 1.0);
    return torch::xlogy(safe_probs, safe_probs).sum(1).neg();
}

DiagGaussianDistribution::DiagGaussianDistribution(torch::Tensor mean, torch::Tensor log_std)
    : mean_(std::move(mean)), log_std_(std::move(log_std))
{
    if (!mean_.defined() || !log_std_.defined() || mean_.dim() != 2 || mean_.size(1) == 0
        || mean_.sizes() != log_std_.sizes() || mean_.device() != log_std_.device()
        || mean_.scalar_type() != torch::kFloat32 || log_std_.scalar_type() != torch::kFloat32) {
        ANET_SYSTEM_ERROR("Expected Gaussian mean and log_std as float32 [rows, dimensions] on the same device. mean="
            << (mean_.defined() ? anet::ToDefString(mean_) : "undefined") << " log_std="
            << (log_std_.defined() ? anet::ToDefString(log_std_) : "undefined"));
    }
}

torch::Tensor DiagGaussianDistribution::Sample(torch::Generator generator) const
{
    // 再パラメータ化した標本なので、tanh の entropy の推定でも勾配が通る。
    return mean_ + log_std_.exp() * torch::randn(mean_.sizes(), generator, mean_.options());
}

torch::Tensor DiagGaussianDistribution::ComputeLogProb(const torch::Tensor& samples) const
{
    if (!samples.defined() || samples.sizes() != mean_.sizes() || samples.scalar_type() != torch::kFloat32
        || samples.device() != mean_.device()) {
        ANET_SYSTEM_ERROR("Expected Gaussian samples matching " << anet::ToDefString(mean_)
            << "; actual=" << (samples.defined() ? anet::ToDefString(samples) : "undefined"));
    }
    const auto z = (samples - mean_) * (-log_std_).exp();
    return (-0.5 * z.square() - log_std_ - 0.5 * std::log(2.0 * std::numbers::pi)).sum(1);
}

torch::Tensor DiagGaussianDistribution::ComputeEntropy() const
{
    return (log_std_ + 0.5 * (1.0 + std::log(2.0 * std::numbers::pi))).sum(1);
}

torch::Tensor TanhDiagGaussianDistribution::ComputeLogProb(const torch::Tensor& samples) const
{
    // log(1 - tanh(u)^2) を tanh の丸めや逆変換に依存せずに計算する。
    const auto normal_log_prob = normal_.ComputeLogProb(samples);
    const auto log_jacobian = 2.0 * (std::numbers::ln2 - samples - torch::softplus(-2.0 * samples));
    return normal_log_prob - log_jacobian.sum(1);
}
