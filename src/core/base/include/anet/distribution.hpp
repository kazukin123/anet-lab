#pragma once

#include <cstdint>
#include <torch/torch.h>

namespace anet::rl {

    /// 標本を選び、その標本を同じ座標で採点する。
    class ActionDistribution {
    public:
        virtual ~ActionDistribution() = default;

        virtual torch::Tensor Sample(torch::Generator generator) const = 0;
        virtual torch::Tensor GetMode() const = 0;
        virtual torch::Tensor ComputeLogProb(const torch::Tensor& samples) const = 0;
    };

    class EntropyActionDistribution : public ActionDistribution {
    public:
        virtual torch::Tensor ComputeEntropy() const = 0;
    };

    /// 離散行動の分布。行ごとの logits から作り、計算と結果は logits と同じ device に置く。
    /// 値を CPU へ読み戻さないので、行動の番号が範囲に入っているかは検査しない。
    class CategoricalDistribution : public EntropyActionDistribution {
    public:
        /// logits は [行, 行動数] の浮動小数で、行動数は 2 以上。
        explicit CategoricalDistribution(const torch::Tensor& logits);

        /// 行ごとに 1 つの行動を抽選し、[行] の int64 で返す。generator は logits と同じ device のものを渡す。
        torch::Tensor Sample(torch::Generator generator) const override;
        /// 行ごとに、確率が最大の行動を [行] の int64 で返す。
        torch::Tensor GetMode() const override;
        /// [行] の整数の行動を受け取り、その行動の log 確率を [行] で返す。
        torch::Tensor ComputeLogProb(const torch::Tensor& actions) const override;
        /// 行ごとの entropy を [行] で返す。
        torch::Tensor ComputeEntropy() const override;

        const torch::Tensor& GetProbs() const { return probs_; }
        const torch::Tensor& GetLogProbs() const { return log_probs_; }
        int64_t GetActionCount() const { return log_probs_.size(1); }
    private:
        torch::Tensor log_probs_; ///< [行, 行動数]。logits を正規化した log 確率。
        torch::Tensor probs_;     ///< [行, 行動数]。
    };

    /// 独立な正規分布の積。mean と log_std は同じ [B,A] の tensor。
    class DiagGaussianDistribution final : public EntropyActionDistribution {
    public:
        DiagGaussianDistribution(torch::Tensor mean, torch::Tensor log_std);

        torch::Tensor Sample(torch::Generator generator) const override;
        torch::Tensor GetMode() const override { return mean_; }
        torch::Tensor ComputeLogProb(const torch::Tensor& samples) const override;
        torch::Tensor ComputeEntropy() const override;
    private:
        torch::Tensor mean_;
        torch::Tensor log_std_;
    };

    /// 採点には tanh 前の標本を渡す。結果は tanh 後の座標の log 密度。
    class TanhDiagGaussianDistribution final : public ActionDistribution {
    public:
        TanhDiagGaussianDistribution(torch::Tensor mean, torch::Tensor log_std)
            : normal_(std::move(mean), std::move(log_std)) {}

        torch::Tensor Sample(torch::Generator generator) const override { return normal_.Sample(generator); }
        torch::Tensor GetMode() const override { return normal_.GetMode(); }
        torch::Tensor ComputeLogProb(const torch::Tensor& samples) const override;
    private:
        DiagGaussianDistribution normal_;
    };

} // namespace anet::rl
