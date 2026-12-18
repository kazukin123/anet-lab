// dqn_heads.cpp

#include "dqn_heads.hpp"
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include "anet/profile.hpp"
#include "anet/nn_head.hpp"


using namespace anet::rl::dqn;

// ======================================================
// 価値分解 Head
// ======================================================

static constexpr const char* kKey_ValueFeature = "value_feature";
static constexpr const char* kKey_AdvFeature = "adv_feature";
static constexpr char kDecomposedHeadType[] = "Decomposed";

constexpr char kDecomposedForwardFunction[] = "forward";
constexpr char kDecomposedForwardQFunction[] = "forward.q";
constexpr char kDecomposedQValuesFunction[] = "q_values";
constexpr char kDecomposedForwardDistFunction[] = "forward.dist";
constexpr char kDecomposedDistributionsFunction[] = "distributions";

static anet::TensorDict MakeIntrinsicHeadFeatures(const anet::TensorDict& features, bool dedicated)
{
    if (!dedicated) return features;
    // 専用の出力だけを標準Headの入力名へ対応付け、shape検証はそのHeadへ任せる。
    anet::TensorDict result;
    for (const auto* key : {anet::nn::kKey_DefaultOutput, kKey_ValueFeature, kKey_AdvFeature}) {
        const auto value = features.Get(DecomposedHeadFactory::kIntrinsicOutputPrefix + key);
        if (value) result.Set(key, *value);
    }
    return result;
}

static anet::TensorDict MakeDecomposedHeadOutputs(const anet::TensorDict& extrinsic, const anet::TensorDict& intrinsic)
{
    // 初期化のdummy実行でも検査し、異なるbatch・行動・τの組を実行時まで持ち越さない。
    for (const auto* key : {HeadFactoryBase::kQOutputKey, HeadFactoryBase::kQDistOutputKey}) {
        const auto external = extrinsic.Get(key), internal = intrinsic.Get(key);
        if (!external && !internal && key == HeadFactoryBase::kQDistOutputKey) continue;
        const int rank = key == HeadFactoryBase::kQOutputKey ? 2 : 3;
        if (!external || !internal || external->dim() != rank || external->sizes() != internal->sizes())
            ANET_SYSTEM_ERROR("Invalid decomposed Head output key=" << key
                << " extrinsic_shape=" << (external ? external->sizes().vec() : std::vector<int64_t>{})
                << " intrinsic_shape=" << (internal ? internal->sizes().vec() : std::vector<int64_t>{})
                << "; expected matching rank=" << rank << " and batch/action/tau dimensions.");
    }
    anet::TensorDict result;
    for (const auto& [key, value] : extrinsic) result.Set(DecomposedHeadFactory::kExtrinsicOutputPrefix + key, value);
    for (const auto& [key, value] : intrinsic) result.Set(DecomposedHeadFactory::kIntrinsicOutputPrefix + key, value);
    return result;
}

namespace {
    class DecomposedHead final : public anet::nn::NetworkHead {
    public:
        DecomposedHead(std::shared_ptr<anet::nn::NetworkHead> extrinsic,
            std::shared_ptr<anet::nn::NetworkHead> intrinsic, bool dedicated)
            : extrinsic_(register_module(DecomposedHeadFactory::kExtrinsicHeadName, std::move(extrinsic))),
              intrinsic_(register_module(DecomposedHeadFactory::kIntrinsicHeadName, std::move(intrinsic))), dedicated_(dedicated) {}
        anet::TensorDict Forward(const anet::TensorDict& features, const anet::nn::NetworkForwardContext& context) override
        {
            ANET_PROFILE_FUNC();
            const auto extrinsic = extrinsic_->Forward(features, context);
            const auto intrinsic = intrinsic_->Forward(MakeIntrinsicHeadFeatures(features, dedicated_), context);
            return MakeDecomposedHeadOutputs(extrinsic, intrinsic);
        }
    public:
        std::unique_ptr<anet::nn::NetworkHeadExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig& config, anet::nn::NetworkForwardClock clock) override
        {
            return std::make_unique<Executor>(*this, config, clock);
        }
        void ValidateForwardReuse(const anet::nn::NetworkForwardConfig& source,
            const anet::nn::NetworkForwardConfig& requested) const override
        {
            extrinsic_->ValidateForwardReuse(source, requested);
            intrinsic_->ValidateForwardReuse(source, requested);
        }
    public:
        std::vector<anet::nn::NetworkNoisyParameterEntry> GetNoisyParameterEntries() const override
        {
            auto result = extrinsic_->GetNoisyParameterEntries();
            auto intrinsic = intrinsic_->GetNoisyParameterEntries();
            result.insert(result.end(), intrinsic.begin(), intrinsic.end());
            return result;
        }
        anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
        {
            anet::nn::HeadGraphVizInfo info;
            info.type = kDecomposedHeadType;
            for (const auto& [name, head] : {std::pair{DecomposedHeadFactory::kExtrinsicHeadName, extrinsic_}, std::pair{DecomposedHeadFactory::kIntrinsicHeadName, intrinsic_}}) {
                for (auto output : head->GetGraphVizInfo().outputs) {
                    output.name = std::string(name) + DecomposedHeadFactory::kHeadKeySeparator + output.name;
                    info.outputs.push_back(std::move(output));
                }
            }
            return info;
        }
    public:
        std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
        {
            const bool values = key == kDecomposedForwardFunction || key == kDecomposedForwardQFunction || key == kDecomposedQValuesFunction;
            const bool distribution = key == kDecomposedForwardDistFunction || key == kDecomposedDistributionsFunction;
            if ((!values && !distribution) || !extrinsic_->GetTensorDictFunction(key) || !intrinsic_->GetTensorDictFunction(key))
                return std::nullopt;
            return [this](const anet::TensorDict& features) {
                // 結合側が個々の分位点へ逆変換できるよう、平均Qの要求でも分布を保つ。
                return Forward(features, anet::nn::NetworkForwardContext::GetDefault());
            };
        }
    private:
        class Executor final : public anet::nn::NetworkHeadExecutor {
        public:
            Executor(DecomposedHead& owner, const anet::nn::NetworkForwardConfig& config, anet::nn::NetworkForwardClock clock)
                : owner_(owner), extrinsic_(owner.extrinsic_->CreateExecutor(config, clock)),
                  intrinsic_(owner.intrinsic_->CreateExecutor(config, clock)) {}
                  anet::TensorDict Forward(const anet::TensorDict& features, const anet::nn::NetworkForwardContext& context) override
            {
                ANET_PROFILE_FUNC();
                const auto extrinsic = (extrinsic_ ? extrinsic_.get() : owner_.extrinsic_.get())->Forward(features, context);
                const auto input = MakeIntrinsicHeadFeatures(features, owner_.dedicated_);
                const auto intrinsic = (intrinsic_ ? intrinsic_.get() : owner_.intrinsic_.get())->Forward(input, context);
                return MakeDecomposedHeadOutputs(extrinsic, intrinsic);
            }
        private:
            DecomposedHead& owner_; ///< 所有者のNetworkが実行器も所有する。
            std::unique_ptr<anet::nn::NetworkHeadExecutor> extrinsic_, intrinsic_;
        };
    private:
        std::shared_ptr<anet::nn::NetworkHead> extrinsic_, intrinsic_;
        bool dedicated_;
    };
}

DecomposedHeadFactory::DecomposedHeadFactory(std::shared_ptr<anet::nn::NetworkHeadFactory> extrinsic,
    std::shared_ptr<anet::nn::NetworkHeadFactory> intrinsic, bool dedicated, bool intrinsic_dueling, std::string input_mode_key)
    : extrinsic_(std::move(extrinsic)), intrinsic_(std::move(intrinsic)), dedicated_(dedicated), intrinsic_dueling_(intrinsic_dueling)
    , input_mode_key_(std::move(input_mode_key)) {}

std::shared_ptr<anet::nn::NetworkHead> DecomposedHeadFactory::CreateHead(const anet::TensorDict& features) const
{
    // 各Headの既存の構築・検証を使い、重みの登録順を外的→内的に固定する。
    auto extrinsic = extrinsic_->CreateHead(features);
    const auto input = MakeIntrinsicHeadFeatures(features, dedicated_);
    if (dedicated_) {
        // 専用出力の配線漏れは改名前のキーで示す。rank等の検証は既存Headが所有する。
        const auto require_input = [&](const char* key) {
            if (!input.Contains(key)) {
                const auto source_key = DecomposedHeadFactory::kIntrinsicOutputPrefix + key;
                ANET_SYSTEM_ERROR("Missing dedicated intrinsic Head input key='" << source_key
                    << "'; expected net.body.output.[" << source_key << "] for " << input_mode_key_ << "=dedicated.");
            }
        };
        if (intrinsic_dueling_ && (input.Contains(kKey_ValueFeature) || input.Contains(kKey_AdvFeature))) {
            require_input(kKey_ValueFeature);
            require_input(kKey_AdvFeature);
        } else {
            require_input(anet::nn::kKey_DefaultOutput);
        }
    }
    auto intrinsic = intrinsic_->CreateHead(input);
    return std::make_shared<DecomposedHead>(std::move(extrinsic), std::move(intrinsic), dedicated_);
}


// ======================================================
// DQN Head 共通
// ======================================================

HeadFactoryBase::HeadFactoryBase(int64_t action_dim, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : action_dim_(action_dim), init_config_(init_config), projection_config_(projection_config)
{
}

// Bodyから渡されたTensorDictから、指定キーの特徴量を抽出する安全なヘルパー
static torch::Tensor GetFeature(const anet::TensorDict& feature_dict, const std::string& key)
{
    auto opt = feature_dict.Get(key);
    if (!opt) {
        // 設定ファイルでの net.body.output.[feature]=XXX の指定漏れを親切に案内する
        ANET_SYSTEM_ERROR("NetworkHead expected key '" << key << "' in TensorDict, but it was not found. "
            "Please ensure 'net.body.output.[" << key << "]' is properly configured.");
        return torch::Tensor(); // 到達不可
    }
    return *opt;
}


// ======================================================
// 射影を使う Head
// ======================================================

// 射影Headの定型処理を集約し、登録順と固有の計算は具象Headへ残す。
template <typename Derived, size_t N>
class ProjectionHead : public anet::nn::NetworkHead {
public:
    std::unique_ptr<anet::nn::NetworkHeadExecutor> CreateExecutor(
        const anet::nn::NetworkForwardConfig& config, anet::nn::NetworkForwardClock clock) override
    {
        std::array<anet::nn::NetworkModule*, N> modules;
        for (size_t i = 0; i < N; ++i) modules[i] = projections_[i].get();
        return anet::nn::MakePreparedHeadExecutor<Derived, &Derived::ForwardProjected>(
            static_cast<Derived&>(*this), modules, config, clock);
    }

    void ValidateForwardReuse(const anet::nn::NetworkForwardConfig& source,
        const anet::nn::NetworkForwardConfig& requested) const override
    {
        for (const auto& projection : projections_) projection->ValidateForwardReuse(source, requested);
    }

    std::vector<anet::nn::NetworkNoisyParameterEntry> GetNoisyParameterEntries() const override
    {
        std::vector<anet::nn::NetworkNoisyParameterEntry> result;
        // 通常Headは1射影、Duelingはvalue→advでoptimizer・診断の列挙順を固定する。
        for (const auto& projection : projections_) {
            const auto entries = projection->GetNoisyParameterEntries();
            result.insert(result.end(), entries.begin(), entries.end());
        }
        return result;
    }

    anet::TensorDict Forward(const anet::TensorDict& features,
        const anet::nn::NetworkForwardContext& context) override
    {
        return ForwardWithProjections(features, context, std::make_index_sequence<N>{});
    }
protected:
    explicit ProjectionHead(std::array<std::shared_ptr<anet::nn::LinearProjectionModule>, N> projections)
        : projections_(std::move(projections)) {}
protected:
    const std::array<std::shared_ptr<anet::nn::LinearProjectionModule>, N> projections_;
private:
    template <size_t... I>
    anet::TensorDict ForwardWithProjections(const anet::TensorDict& features,
        const anet::nn::NetworkForwardContext& context, std::index_sequence<I...>)
    {
        return static_cast<Derived&>(*this).ForwardProjected(features, context, *projections_[I]...);
    }
};


// ===========================================================================
// SkipHead
// ===========================================================================

namespace {
constexpr const char* kSkipHeadType = "SkipHead";

class SkipHead final : public ProjectionHead<SkipHead, 1> {
public:
    SkipHead(int64_t in_features, int64_t actions, int lengths, SkipNetworkMode network_mode,
        std::string mode, int quantiles, const anet::nn::WeightInitConfig& init,
        const anet::ConfigData& projection)
        : ProjectionHead<SkipHead, 1>({std::make_shared<anet::nn::LinearProjectionModule>(projection)})
        , actions_(actions), lengths_(lengths), network_mode_(network_mode), mode_(std::move(mode)), quantiles_(quantiles)
    {
        const int64_t width = ((network_mode_ == SkipNetworkMode::ActionIn) ? 1 : actions_) * lengths_ * (mode_ == ActionPolicyConfig::kQuantileModeQr ? quantiles_ : 1);
        linear_ = register_module("linear", torch::nn::Linear(in_features, width));
        anet::nn::WeightInitializer::Initialize(linear_, init);
        projections_[0]->Bind(linear_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& features,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection)
    {
        ANET_PROFILE_FUNC();
        const auto x = GetFeature(features, anet::nn::kKey_DefaultOutput);
        const int rank = mode_ == ActionPolicyConfig::kQuantileModeIqn ? 3 : 2;
        if (x.dim() != rank) {
            ANET_SYSTEM_ERROR("SkipHead features shape=" << x.sizes() << " expected rank=" << rank << " mode=" << mode_);
        }
        auto values = projection.Forward(x, context);
        const auto batch = x.size(0);
        const auto actions = (network_mode_ == SkipNetworkMode::ActionIn) ? 1 : actions_;
        anet::TensorDict result;
        if (mode_ == ActionPolicyConfig::kQuantileModeNone) {
            values = values.reshape({batch, actions, lengths_});
            result.Set(SkipHeadFactory::kKeyQ, (network_mode_ == SkipNetworkMode::ActionIn) ? values.squeeze(1) : values);
        } else {
            values = mode_ == ActionPolicyConfig::kQuantileModeIqn
                ? values.reshape({batch, x.size(1), actions, lengths_}).permute({0, 2, 3, 1})
                : values.reshape({batch, actions, lengths_, quantiles_});
            if ((network_mode_ == SkipNetworkMode::ActionIn)) values = values.squeeze(1);
            result.Set(SkipHeadFactory::kKeyQDist, values);
            result.Set(SkipHeadFactory::kKeyQ, values.mean(-1));
        }
        return result;
    }
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = kSkipHeadType;
        info.outputs.push_back({.name = SkipHeadFactory::kKeyQ, .shape = (network_mode_ == SkipNetworkMode::ActionIn) ? std::vector<int64_t>{lengths_} : std::vector<int64_t>{actions_, lengths_}});
        // 平均 Q と分布を分け、IQN の可変 K は primary Head と同じ -1 で示す。
        if (mode_ != ActionPolicyConfig::kQuantileModeNone) {
            auto shape = info.outputs.back().shape;
            shape.push_back(mode_ == ActionPolicyConfig::kQuantileModeQr ? quantiles_ : -1);
            info.outputs.push_back({.name = SkipHeadFactory::kKeyQDist, .shape = std::move(shape)});
        }
        info.details.push_back({"quantile_mode", mode_});
        return info;
    }
private:
    torch::nn::Linear linear_{nullptr};
    int64_t actions_;
    int lengths_;
    SkipNetworkMode network_mode_;
    std::string mode_;
    int quantiles_;
};
} // namespace

SkipHeadFactory::SkipHeadFactory(int64_t action_dim, int max_length, SkipNetworkMode network_mode,
    std::string quantile_mode, int num_quantiles, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
    , max_length_(max_length), network_mode_(network_mode), quantile_mode_(std::move(quantile_mode)), num_quantiles_(num_quantiles)
{
}

std::shared_ptr<anet::nn::NetworkHead> SkipHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    const auto x = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    return std::make_shared<SkipHead>(x.size(-1), action_dim_, max_length_, network_mode_, quantile_mode_,
        num_quantiles_, init_config_, projection_config_);
}


// ======================================================
// LinearHead (Standard Q-Network Head)
// ======================================================

class LinearHead : public ProjectionHead<LinearHead, 1> {
public:
    LinearHead(int64_t in_features, int64_t out_features, const anet::nn::WeightInitConfig& init_config,
        const anet::ConfigData& projection_config)
        : ProjectionHead<LinearHead, 1>({std::make_shared<anet::nn::LinearProjectionModule>(projection_config)})
        , out_features_(out_features)
    {
        torch::nn::LinearOptions opts(in_features, out_features);
        opts.bias(true);

        linear_ = register_module("linear", torch::nn::Linear(opts));
        anet::nn::WeightInitializer::Initialize(linear_, init_config);

        // 既存の μ 初期化を維持して、最終射影に必要な σ だけを登録する。
        projections_[0]->Bind(linear_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& feature_dict,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection0)
    {
        ANET_PROFILE_FUNC();
        const auto x = feature_dict.At(anet::nn::kKey_DefaultOutput);
        anet::TensorDict out;
        out.Set("q", projection0.Forward(x, context));
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        if (key == "forward" || key == "forward.q" || key == "q_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                return Forward(features, anet::nn::NetworkForwardContext::GetDefault());
            };
        }
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "LinearHead";
        info.outputs.push_back({ "q", { out_features_ } });
        info.details.push_back({ "action_dim", std::to_string(out_features_) });
        return info;
    }
private:
    torch::nn::Linear linear_{ nullptr };
    int64_t out_features_;
};

LinearHeadFactory::LinearHeadFactory(int64_t action_dim, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
{
}


std::shared_ptr<anet::nn::NetworkHead> LinearHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    torch::Tensor t = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    int64_t input_dim = t.size(-1); // Flattenされている前提で最終次元を取得
    return std::make_shared<LinearHead>(input_dim, action_dim_, init_config_, projection_config_);
}


// ======================================================
// DuelingHead (V + A)
// ======================================================

class DuelingHead : public ProjectionHead<DuelingHead, 2> {
public:
    DuelingHead(
        int64_t value_in_features,
        int64_t adv_in_features,
        int64_t action_dim,
        std::string value_key,
        std::string adv_key,
        const anet::nn::WeightInitConfig& init_config,
        const anet::ConfigData& projection_config)
        : ProjectionHead<DuelingHead, 2>({std::make_shared<anet::nn::LinearProjectionModule>(projection_config),
            std::make_shared<anet::nn::LinearProjectionModule>(projection_config)})
        , action_dim_(action_dim)
        , value_key_(std::move(value_key))
        , adv_key_(std::move(adv_key))
    {
        torch::nn::LinearOptions v_opts(value_in_features, 1);
        v_opts.bias(true);
        value_ = register_module("value", torch::nn::Linear(v_opts));

        torch::nn::LinearOptions a_opts(adv_in_features, action_dim);
        a_opts.bias(true);
        adv_ = register_module("adv", torch::nn::Linear(a_opts));

        anet::nn::WeightInitializer::Initialize(value_, init_config);
        anet::nn::WeightInitializer::Initialize(adv_, init_config);

        // 全 μ の既存初期化が終わってから、最終射影の σ を登録する。
        projections_[0]->Bind(value_);
        projections_[1]->Bind(adv_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& feature_dict,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection0, anet::nn::NetworkModuleExecutor& projection1)
    {
        ANET_PROFILE_FUNC();

        torch::Tensor value_x = feature_dict.At(value_key_);
        torch::Tensor adv_x = feature_dict.At(adv_key_);

        auto v = projection0.Forward(value_x, context); // (B, 1)
        auto a = projection1.Forward(adv_x, context);     // (B, A)
        auto a_mean = a.mean(/*dim=*/1, /*keepdim=*/true);
        auto q = v + (a - a_mean);

        anet::TensorDict out;
        out.Set("q", q);
        out.Set("v", v);
        out.Set("a", a);
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        if (key == "forward" || key == "forward.q" || key == "q_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor value_x = GetFeature(features, value_key_);
                torch::Tensor adv_x = GetFeature(features, adv_key_);
                auto v = projections_[0]->Forward(value_x, anet::nn::NetworkForwardContext::GetDefault());
                auto a = projections_[1]->Forward(adv_x, anet::nn::NetworkForwardContext::GetDefault());
                anet::TensorDict out;
                out.Set("q", v + (a - a.mean(1, true)));
                return out;
                };
        }
        if (key == "forward.v" || key == "v_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor x = GetFeature(features, value_key_);
                anet::TensorDict out;
                out.Set("v", projections_[0]->Forward(x, anet::nn::NetworkForwardContext::GetDefault()));
                return out;
                };
        }
        if (key == "forward.a" || key == "a_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor x = GetFeature(features, adv_key_);
                anet::TensorDict out;
                out.Set("a", projections_[1]->Forward(x, anet::nn::NetworkForwardContext::GetDefault()));
                return out;
                };
        }
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "DuelingHead";
        info.outputs.push_back({ "q", { action_dim_ } });
        info.outputs.push_back({ "v", { 1 } });
        info.outputs.push_back({ "a", { action_dim_ } });
        info.details.push_back({ "action_dim", std::to_string(action_dim_) });
        info.details.push_back({ "streams", "value, adv" });
        info.details.push_back({ "mode", value_key_ == adv_key_ ? "shared" : "branched" });
        info.details.push_back({ "value_input_key", value_key_ });
        info.details.push_back({ "adv_input_key", adv_key_ });
        return info;
    }
private:
    torch::nn::Linear value_{ nullptr };
    torch::nn::Linear adv_{ nullptr };
    int64_t action_dim_;
    std::string value_key_;
    std::string adv_key_;
};

DuelingHeadFactory::DuelingHeadFactory(int64_t action_dim, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
{
}


std::shared_ptr<anet::nn::NetworkHead> DuelingHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    auto value_feature = dummy_features.Get(kKey_ValueFeature);
    auto adv_feature = dummy_features.Get(kKey_AdvFeature);
    if (value_feature && adv_feature) {
        return std::make_shared<DuelingHead>(
            value_feature->size(-1), adv_feature->size(-1), action_dim_, kKey_ValueFeature, kKey_AdvFeature, init_config_, projection_config_);
    }
    if (value_feature || adv_feature) {
        ANET_SYSTEM_ERROR("DuelingHead requires both 'value_feature' and 'adv_feature', or neither. "
            "Please configure both 'net.body.output.[value_feature]' and 'net.body.output.[adv_feature]'.");
    }

    torch::Tensor t = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    int64_t input_dim = t.size(-1);
    return std::make_shared<DuelingHead>(
        input_dim, input_dim, action_dim_, anet::nn::kKey_DefaultOutput, anet::nn::kKey_DefaultOutput, init_config_, projection_config_);
}


// ======================================================
// QuantileHead (QR-DQN Plain)
// ======================================================

class QuantileHead : public ProjectionHead<QuantileHead, 1> {
public:
    QuantileHead(int64_t in_features, int64_t action_dim, int64_t num_quantiles, const anet::nn::WeightInitConfig& init_config,
        const anet::ConfigData& projection_config)
        : ProjectionHead<QuantileHead, 1>({std::make_shared<anet::nn::LinearProjectionModule>(projection_config)})
        , action_dim_(action_dim), num_quantiles_(num_quantiles)
    {
        int64_t out_features = action_dim * num_quantiles;

        torch::nn::LinearOptions opts(in_features, out_features);
        opts.bias(true);
        linear_ = register_module("linear", torch::nn::Linear(opts));

        anet::nn::WeightInitializer::Initialize(linear_, init_config);

        // 全 μ の既存初期化が終わってから、最終射影の σ を登録する。
        projections_[0]->Bind(linear_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& feature_dict,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection0)
    {
        ANET_PROFILE_FUNC();
        torch::Tensor x = feature_dict.At(anet::nn::kKey_DefaultOutput);

        auto flat = projection0.Forward(x, context); // (B, A*N)
        auto batch_size = flat.size(0);
        auto q_dist = flat.view({ batch_size, action_dim_, num_quantiles_ });
        auto q = q_dist.mean(2);

        anet::TensorDict out;
        out.Set("q_dist", q_dist);  // (B, A, N)
        out.Set("q", q);            // (B, A)
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        if (key == "forward" || key == "forward.q" || key == "q_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor x = anet::GetOrFail(features, anet::nn::kKey_DefaultOutput);
                auto flat = projections_[0]->Forward(x, anet::nn::NetworkForwardContext::GetDefault());
                anet::TensorDict out;
                out.Set("q", flat.view({ flat.size(0), action_dim_, num_quantiles_ }).mean(2));
                return out;
                };
        }
        if (key == "forward.dist" || key == "distributions") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor x = anet::GetOrFail(features, anet::nn::kKey_DefaultOutput);
                auto flat = projections_[0]->Forward(x, anet::nn::NetworkForwardContext::GetDefault());
                anet::TensorDict out;
                out.Set("q_dist", flat.view({ flat.size(0), action_dim_, num_quantiles_ }));
                return out;
                };
        }
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "QuantileHead";
        info.outputs.push_back({ "q", { action_dim_ } });
        info.outputs.push_back({ "q_dist", { action_dim_, num_quantiles_ } });
        info.details.push_back({ "action_dim", std::to_string(action_dim_) });
        info.details.push_back({ "num_quantiles", std::to_string(num_quantiles_) });
        return info;
    }
private:
    torch::nn::Linear linear_{ nullptr };
    int64_t action_dim_;
    int64_t num_quantiles_;
};

QuantileHeadFactory::QuantileHeadFactory(int64_t action_dim, int64_t num_quantiles, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
    , num_quantiles_(num_quantiles)
{
}


std::shared_ptr<anet::nn::NetworkHead> QuantileHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    torch::Tensor t = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    int64_t input_dim = t.size(-1);
    return std::make_shared<QuantileHead>(input_dim, action_dim_, num_quantiles_, init_config_, projection_config_);
}


// ======================================================
// QuantileDuelingHead (QR-DQN + Dueling)
// ======================================================

class QuantileDuelingHead : public ProjectionHead<QuantileDuelingHead, 2> {
public:
    QuantileDuelingHead(
        int64_t value_in_features,
        int64_t adv_in_features,
        int64_t action_dim,
        int64_t num_quantiles,
        std::string value_key,
        std::string adv_key,
        const anet::nn::WeightInitConfig& init_config,
        const anet::ConfigData& projection_config)
        : ProjectionHead<QuantileDuelingHead, 2>({std::make_shared<anet::nn::LinearProjectionModule>(projection_config),
            std::make_shared<anet::nn::LinearProjectionModule>(projection_config)})
        , action_dim_(action_dim)
        , num_quantiles_(num_quantiles)
        , value_key_(std::move(value_key))
        , adv_key_(std::move(adv_key))
    {
        value_ = register_module("value", torch::nn::Linear(value_in_features, num_quantiles));
        adv_ = register_module("adv", torch::nn::Linear(adv_in_features, action_dim * num_quantiles));

        anet::nn::WeightInitializer::Initialize(value_, init_config);
        anet::nn::WeightInitializer::Initialize(adv_, init_config);

        // 全 μ の既存初期化が終わってから、最終射影の σ を登録する。
        projections_[0]->Bind(value_);
        projections_[1]->Bind(adv_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& feature_dict,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection0, anet::nn::NetworkModuleExecutor& projection1)
    {
        ANET_PROFILE_FUNC();
        torch::Tensor value_x = feature_dict.At(value_key_);
        torch::Tensor adv_x = feature_dict.At(adv_key_);

        auto batch_size = value_x.size(0);

        // V: (B, N) -> (B, 1, N)
        auto v = projection0.Forward(value_x, context).view({ batch_size, 1, num_quantiles_ });

        // A: (B, A*N) -> (B, A, N)
        auto a = projection1.Forward(adv_x, context).view({ adv_x.size(0), action_dim_, num_quantiles_ });

        // Mean A over actions: (B, 1, N)
        auto a_mean = a.mean(1, true);

        // Q = V + (A - mean(A)) -> (B, A, N)
        auto q_dist = v + (a - a_mean);

        // Q分布の平均としてQ値を算出
        auto q = q_dist.mean(2); // (B, A)

        // 結果を返す
        anet::TensorDict out;
        out.Set("q_dist", q_dist);
        out.Set("q", q);
        out.Set("v_dist", v);
        out.Set("a_dist", a);
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        if (key == "forward" || key == "forward.q" || key == "q_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor value_x = GetFeature(features, value_key_);
                torch::Tensor adv_x = GetFeature(features, adv_key_);
                auto v = projections_[0]->Forward(value_x, anet::nn::NetworkForwardContext::GetDefault()).view({ value_x.size(0), 1, num_quantiles_ });
                auto a = projections_[1]->Forward(adv_x, anet::nn::NetworkForwardContext::GetDefault()).view({ adv_x.size(0), action_dim_, num_quantiles_ });
                auto q_dist = v + (a - a.mean(1, true));
                anet::TensorDict out;
                out.Set("q", q_dist.mean(2));
                return out;
                };
        }
        if (key == "forward.dist" || key == "distributions") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor value_x = GetFeature(features, value_key_);
                torch::Tensor adv_x = GetFeature(features, adv_key_);
                auto v = projections_[0]->Forward(value_x, anet::nn::NetworkForwardContext::GetDefault()).view({ value_x.size(0), 1, num_quantiles_ });
                auto a = projections_[1]->Forward(adv_x, anet::nn::NetworkForwardContext::GetDefault()).view({ adv_x.size(0), action_dim_, num_quantiles_ });
                anet::TensorDict out;
                out.Set("q_dist", v + (a - a.mean(1, true)));
                return out;
                };
        }
        if (key == "forward.v" || key == "v_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor x = GetFeature(features, value_key_);
                auto v = projections_[0]->Forward(x, anet::nn::NetworkForwardContext::GetDefault());
                anet::TensorDict out;
                out.Set("v_dist", v.view({ v.size(0), 1, num_quantiles_ }));
                return out;
                };
        }
        if (key == "forward.a" || key == "a_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                torch::Tensor x = GetFeature(features, adv_key_);
                auto a = projections_[1]->Forward(x, anet::nn::NetworkForwardContext::GetDefault());
                anet::TensorDict out;
                out.Set("a_dist", a.view({ a.size(0), action_dim_, num_quantiles_ }));
                return out;
                };
        }
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "QuantileDuelingHead";
        info.outputs.push_back({ "q", { action_dim_ } });
        info.outputs.push_back({ "q_dist", { action_dim_, num_quantiles_ } });
        info.outputs.push_back({ "v_dist", { 1, num_quantiles_ } });
        info.outputs.push_back({ "a_dist", { action_dim_, num_quantiles_ } });
        info.details.push_back({ "action_dim", std::to_string(action_dim_) });
        info.details.push_back({ "num_quantiles", std::to_string(num_quantiles_) });
        info.details.push_back({ "streams", "value, adv" });
        info.details.push_back({ "mode", value_key_ == adv_key_ ? "shared" : "branched" });
        info.details.push_back({ "value_input_key", value_key_ });
        info.details.push_back({ "adv_input_key", adv_key_ });
        return info;
    }
private:
    torch::nn::Linear value_{ nullptr };
    torch::nn::Linear adv_{ nullptr };
    int64_t action_dim_;
    int64_t num_quantiles_;
    std::string value_key_;
    std::string adv_key_;
};

QuantileDuelingHeadFactory::QuantileDuelingHeadFactory(int64_t action_dim, int64_t num_quantiles, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
    , num_quantiles_(num_quantiles)
{
}


std::shared_ptr<anet::nn::NetworkHead> QuantileDuelingHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    auto value_feature = dummy_features.Get(kKey_ValueFeature);
    auto adv_feature = dummy_features.Get(kKey_AdvFeature);
    if (value_feature && adv_feature) {
        return std::make_shared<QuantileDuelingHead>(
            value_feature->size(-1), adv_feature->size(-1),
            action_dim_, num_quantiles_, kKey_ValueFeature, kKey_AdvFeature, init_config_, projection_config_);
    }
    if (value_feature || adv_feature) {
        ANET_SYSTEM_ERROR("QuantileDuelingHead requires both 'value_feature' and 'adv_feature', or neither. "
            "Please configure both 'net.body.output.[value_feature]' and 'net.body.output.[adv_feature]'.");
    }

    torch::Tensor t = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    int64_t input_dim = t.size(-1);
    return std::make_shared<QuantileDuelingHead>(
        input_dim, input_dim, action_dim_, num_quantiles_,
        anet::nn::kKey_DefaultOutput, anet::nn::kKey_DefaultOutput, init_config_, projection_config_);
}


// ======================================================
// IQNHead
// ======================================================

class IQNHead : public ProjectionHead<IQNHead, 1> {
public:
    IQNHead(int64_t in_features, int64_t action_dim, const anet::nn::WeightInitConfig& init_config,
        const anet::ConfigData& projection_config)
        : ProjectionHead<IQNHead, 1>({std::make_shared<anet::nn::LinearProjectionModule>(projection_config)})
        , action_dim_(action_dim)
    {
        linear_ = register_module("linear", torch::nn::Linear(in_features, action_dim));
        anet::nn::WeightInitializer::Initialize(linear_, init_config);

        // 全 μ の既存初期化が終わってから、最終射影の σ を登録する。
        projections_[0]->Bind(linear_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& feature_dict,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection0)
    {
        ANET_PROFILE_FUNC();

        // IQN Head の局所入力契約を確認してから、tau 次元を末尾へ移す。
        const auto x = GetFeature(feature_dict, anet::nn::kKey_DefaultOutput);
        ValidateInput(x);
        const auto q_dist = projection0.Forward(x, context).permute({ 0, 2, 1 }).contiguous();

        anet::TensorDict out;
        out.Set("q_dist", q_dist);
        out.Set("q", q_dist.mean(2));
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        if (key == "forward" || key == "forward.q" || key == "q_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                const auto q_dist = ForwardDistribution(features, anet::nn::NetworkForwardContext::GetDefault());
                anet::TensorDict out;
                out.Set("q", q_dist.mean(2));
                return out;
                };
        }
        if (key == "forward.dist" || key == "distributions") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                anet::TensorDict out;
                out.Set("q_dist", ForwardDistribution(features, anet::nn::NetworkForwardContext::GetDefault()));
                return out;
                };
        }
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "IQNHead";
        info.outputs.push_back({ "q", { action_dim_ } });
        info.outputs.push_back({ "q_dist", { action_dim_, -1 } });
        info.details.push_back({ "action_dim", std::to_string(action_dim_) });
        return info;
    }
private:
    void ValidateInput(const torch::Tensor& x) const
    {
        if (x.dim() != 3) {
            ANET_SYSTEM_ERROR("IQNHead expected rank-3 'features' input (B,K,D), but got shape=" << x.sizes()
                << ". The features output may not pass through the IQN fusion branch.");
        }
    }
    torch::Tensor ForwardDistribution(const anet::TensorDict& features, const anet::nn::NetworkForwardContext& context)
    {
        const auto x = GetFeature(features, anet::nn::kKey_DefaultOutput);
        ValidateInput(x);
        return projections_[0]->Forward(x, context).permute({ 0, 2, 1 }).contiguous();
    }
private:
    torch::nn::Linear linear_{ nullptr };
    int64_t action_dim_;
};

IQNHeadFactory::IQNHeadFactory(int64_t action_dim, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
{
}


std::shared_ptr<anet::nn::NetworkHead> IQNHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    const auto t = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    if (t.dim() != 3) {
        ANET_SYSTEM_ERROR("IQNHead expected rank-3 'features' input (B,K,D), but got shape=" << t.sizes()
            << ". The features output may not pass through the IQN fusion branch.");
    }
    return std::make_shared<IQNHead>(t.size(-1), action_dim_, init_config_, projection_config_);
}


// ======================================================
// IQNDuelingHead
// ======================================================

class IQNDuelingHead : public ProjectionHead<IQNDuelingHead, 2> {
public:
    IQNDuelingHead(
        int64_t value_in_features,
        int64_t adv_in_features,
        int64_t action_dim,
        std::string value_key,
        std::string adv_key,
        const anet::nn::WeightInitConfig& init_config,
        const anet::ConfigData& projection_config)
        : ProjectionHead<IQNDuelingHead, 2>({std::make_shared<anet::nn::LinearProjectionModule>(projection_config),
            std::make_shared<anet::nn::LinearProjectionModule>(projection_config)})
        , action_dim_(action_dim)
        , value_key_(std::move(value_key))
        , adv_key_(std::move(adv_key))
    {
        value_ = register_module("value", torch::nn::Linear(value_in_features, 1));
        adv_ = register_module("adv", torch::nn::Linear(adv_in_features, action_dim));
        anet::nn::WeightInitializer::Initialize(value_, init_config);
        anet::nn::WeightInitializer::Initialize(adv_, init_config);

        // 全 μ の既存初期化が終わってから、最終射影の σ を登録する。
        projections_[0]->Bind(value_);
        projections_[1]->Bind(adv_);
    }
    anet::TensorDict ForwardProjected(const anet::TensorDict& feature_dict,
        const anet::nn::NetworkForwardContext& context, anet::nn::NetworkModuleExecutor& projection0, anet::nn::NetworkModuleExecutor& projection1)
    {
        ANET_PROFILE_FUNC();

        // value/adv を同じ (B,K) 標本上で合成し、公開 shape へ並べ替える。
        const auto distributions = ForwardDistributions(feature_dict, context, projection0, projection1);
        anet::TensorDict out;
        out.Set("q_dist", distributions.q_dist);
        out.Set("q", distributions.q_dist.mean(2));
        out.Set("v_dist", distributions.v_dist);
        out.Set("a_dist", distributions.a_dist);
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        if (key == "forward" || key == "forward.q" || key == "q_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                const auto distributions = ForwardDistributions(features, anet::nn::NetworkForwardContext::GetDefault(), *projections_[0], *projections_[1]);
                anet::TensorDict out;
                out.Set("q", distributions.q_dist.mean(2));
                return out;
                };
        }
        if (key == "forward.dist" || key == "distributions") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                anet::TensorDict out;
                out.Set("q_dist", ForwardDistributions(features, anet::nn::NetworkForwardContext::GetDefault(), *projections_[0], *projections_[1]).q_dist);
                return out;
                };
        }
        if (key == "forward.v" || key == "v_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                const auto x = GetFeature(features, value_key_);
                ValidateInput(x, value_key_);
                anet::TensorDict out;
                out.Set("v_dist", projections_[0]->Forward(x, anet::nn::NetworkForwardContext::GetDefault()).permute({ 0, 2, 1 }).contiguous());
                return out;
                };
        }
        if (key == "forward.a" || key == "a_values") {
            return [this](const anet::TensorDict& features) -> anet::TensorDict {
                torch::NoGradGuard no_grad;
                const auto x = GetFeature(features, adv_key_);
                ValidateInput(x, adv_key_);
                anet::TensorDict out;
                out.Set("a_dist", projections_[1]->Forward(x, anet::nn::NetworkForwardContext::GetDefault()).permute({ 0, 2, 1 }).contiguous());
                return out;
                };
        }
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "IQNDuelingHead";
        info.outputs.push_back({ "q", { action_dim_ } });
        info.outputs.push_back({ "q_dist", { action_dim_, -1 } });
        info.outputs.push_back({ "v_dist", { 1, -1 } });
        info.outputs.push_back({ "a_dist", { action_dim_, -1 } });
        info.details.push_back({ "action_dim", std::to_string(action_dim_) });
        info.details.push_back({ "streams", "value, adv" });
        info.details.push_back({ "mode", value_key_ == adv_key_ ? "shared" : "branched" });
        info.details.push_back({ "value_input_key", value_key_ });
        info.details.push_back({ "adv_input_key", adv_key_ });
        return info;
    }
private:
    struct Distributions {
        torch::Tensor q_dist;
        torch::Tensor v_dist;
        torch::Tensor a_dist;
    };
private:
    void ValidateInput(const torch::Tensor& x, const std::string& key) const
    {
        if (x.dim() != 3) {
            ANET_SYSTEM_ERROR("IQNDuelingHead expected rank-3 '" << key << "' input (B,K,D), but got shape=" << x.sizes()
                << ". The output may not pass through the IQN fusion branch.");
        }
    }
    void ValidateInputs(const torch::Tensor& value_x, const torch::Tensor& adv_x) const
    {
        ValidateInput(value_x, value_key_);
        ValidateInput(adv_x, adv_key_);
        if (value_x.size(0) != adv_x.size(0) || value_x.size(1) != adv_x.size(1)) {
            ANET_SYSTEM_ERROR("IQNDuelingHead requires matching B and K dimensions for value and advantage inputs, but value_shape="
                << value_x.sizes() << " and advantage_shape=" << adv_x.sizes() << ".");
        }
    }
    Distributions ForwardDistributions(const anet::TensorDict& features, const anet::nn::NetworkForwardContext& context,
        anet::nn::NetworkModuleExecutor& value_call, anet::nn::NetworkModuleExecutor& adv_call)
    {
        const auto value_x = GetFeature(features, value_key_);
        const auto adv_x = GetFeature(features, adv_key_);
        ValidateInputs(value_x, adv_x);

        const auto value_k = value_call.Forward(value_x, context);
        const auto adv_k = adv_call.Forward(adv_x, context);
        const auto q_k = value_k + (adv_k - adv_k.mean(2, true));
        return {
            .q_dist = q_k.permute({ 0, 2, 1 }).contiguous(),
            .v_dist = value_k.permute({ 0, 2, 1 }).contiguous(),
            .a_dist = adv_k.permute({ 0, 2, 1 }).contiguous(),
        };
    }
private:
    torch::nn::Linear value_{ nullptr };
    torch::nn::Linear adv_{ nullptr };
    int64_t action_dim_;
    std::string value_key_;
    std::string adv_key_;
};

IQNDuelingHeadFactory::IQNDuelingHeadFactory(int64_t action_dim, const anet::nn::WeightInitConfig& init_config,
    const anet::ConfigData& projection_config)
    : HeadFactoryBase(action_dim, init_config, projection_config)
{
}


std::shared_ptr<anet::nn::NetworkHead> IQNDuelingHeadFactory::CreateHead(const anet::TensorDict& dummy_features) const
{
    auto value_feature = dummy_features.Get(kKey_ValueFeature);
    auto adv_feature = dummy_features.Get(kKey_AdvFeature);
    if (value_feature && adv_feature) {
        if (value_feature->dim() != 3 || adv_feature->dim() != 3) {
            ANET_SYSTEM_ERROR("IQNDuelingHead expected rank-3 value and advantage inputs (B,K,D), but value_shape="
                << value_feature->sizes() << " and advantage_shape=" << adv_feature->sizes()
                << ". Both outputs must pass through the IQN fusion branch.");
        }
        if (value_feature->size(0) != adv_feature->size(0) || value_feature->size(1) != adv_feature->size(1)) {
            ANET_SYSTEM_ERROR("IQNDuelingHead requires matching B and K dimensions for value and advantage inputs, but value_shape="
                << value_feature->sizes() << " and advantage_shape=" << adv_feature->sizes() << ".");
        }
        return std::make_shared<IQNDuelingHead>(
            value_feature->size(-1), adv_feature->size(-1), action_dim_,
            kKey_ValueFeature, kKey_AdvFeature, init_config_, projection_config_);
    }
    if (value_feature || adv_feature) {
        ANET_SYSTEM_ERROR("IQNDuelingHead requires both 'value_feature' and 'adv_feature', or neither. "
            "Please configure both 'net.body.output.[value_feature]' and 'net.body.output.[adv_feature]'.");
    }

    const auto t = GetFeature(dummy_features, anet::nn::kKey_DefaultOutput);
    if (t.dim() != 3) {
        ANET_SYSTEM_ERROR("IQNDuelingHead expected rank-3 'features' input (B,K,D), but got shape=" << t.sizes()
            << ". The features output may not pass through the IQN fusion branch.");
    }
    return std::make_shared<IQNDuelingHead>(
        t.size(-1), t.size(-1), action_dim_,
        anet::nn::kKey_DefaultOutput, anet::nn::kKey_DefaultOutput, init_config_, projection_config_);
}
