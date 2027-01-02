// nn_module_impl.cpp

#include <array>
#include <charconv>
#include <exception>
#include <numeric>
#include <numbers>
#include <sstream>
#include "nn_impl.hpp"
#include "anet/log.hpp"
#include "anet/nn_util.hpp"
#include "anet/profile.hpp"
#include "anet/init.hpp"


using namespace anet::nn;
namespace LOG = anet::log;


// ======================================================
// 重みの初期化と Dropout の検査
// ======================================================

static void ValidateWeightInitialization(const WeightInitConfig& config, at::ScalarType dtype,
    at::IntArrayRef weight_shape, std::exception_ptr& failure)
{
    // 初回 forward での検査に失敗した block は、後続でも同じ例外を返す。
    if (failure) std::rethrow_exception(failure);
    if (config.mode != WeightInitConfig::kVarianceScalingMode) return;

    // どの層も登録されていない時点で、実際の重みと同じ条件を検査する。
    try {
        (void)ComputeVarianceScalingBound(weight_shape, dtype, config.variance_scale, config.full_keys.GetFullKey("variance_scale"));
    } catch (...) {
        failure = std::current_exception();
        throw;
    }
}

static void ValidateDropRate(const std::string& key, double value)
{
    if (value < 0.0 || value >= 1.0) {
        ANET_SYSTEM_ERROR("Invalid dropout rate. key=" << key
            << " value=" << value << " expected=[0.0, 1.0)");
    }
}

static std::shared_ptr<anet::RandomGenerator> GetSpectralNormRandom(
    const ModuleContext& context, WeightNormMode mode, const WeightNormConfig& config, const std::string& module_type)
{
    if (mode == WeightNormMode::kNone) return nullptr;
    if (!context.random_source) {
        ANET_SYSTEM_ERROR(module_type
            << " " << config.full_keys.GetFullKey("mode") << " requires a Network-scoped ModuleRandomSource.");
    }
    return context.random_source->Get("spectral_norm");
}


// ======================================================
// Spectral Normalization
// ======================================================

/// SN対応moduleが共有する設定・buffer初期化・functional forward処理。
class SpectralNormModuleBase {
protected:
    SpectralNormModuleBase(
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
        : weight_norm_config_(weight_norm_config)
        , weight_norm_mode_(ParseWeightNormMode(weight_norm_config.mode, weight_norm_config.full_keys.GetFullKey("mode")))
        , spectral_norm_rnd_(std::move(spectral_norm_rnd))
    {
    }

    bool HasSpectralNorm() const
    {
        return weight_norm_mode_ != WeightNormMode::kNone;
    }

    const WeightNormConfig& GetWeightNormConfig() const
    {
        return weight_norm_config_;
    }

    const std::shared_ptr<anet::RandomGenerator>& GetSpectralNormRandom() const
    {
        return spectral_norm_rnd_;
    }

    void AppendWeightNormConfig(anet::ConfigData& config_data) const
    {
        config_data.Set("weight_norm.mode", weight_norm_config_.mode);
    }
protected:
    void InitializeSpectralNorm(
        torch::nn::Module& owner,
        const std::string& name,
        const torch::Tensor& weight,
        SpectralNormState& state,
        std::optional<std::string_view> init2_mode_key)
    {
        if (!HasSpectralNorm()) return;
        ANET_CHECK_MSG(spectral_norm_rnd_ != nullptr,
            "Spectral normalization requires ModuleRandomSource.");
        state = MakeSpectralNormState(weight, weight_norm_mode_, name, *spectral_norm_rnd_,
            weight_norm_config_.full_keys.GetFullKey("mode"), init2_mode_key);
        state.u = owner.register_buffer("sn_u_" + name, state.u);
        state.v = owner.register_buffer("sn_v_" + name, state.v);
    }
    torch::Tensor MakeEffectiveWeight(
        const torch::nn::Module& owner,
        const torch::Tensor& weight,
        SpectralNormState& state) const
    {
        return MakeSpectralNormalizedWeight(
            weight, weight_norm_mode_, state,
            owner.is_training() && torch::GradMode::is_enabled());
    }
    SpectralNormEntry MakeSpectralNormEntry(
        const std::string& name,
        const torch::Tensor& weight,
        const SpectralNormState& state) const
    {
        return SpectralNormEntry{
            .name = name,
            .mode = weight_norm_mode_,
            .weight = weight,
            .u = state.u,
            .v = state.v,
        };
    }
protected:
    torch::Tensor ForwardSpectralLinear(
        const torch::nn::Module& owner,
        torch::nn::Linear& linear,
        const torch::Tensor& input,
        SpectralNormState& state) const
    {
        return torch::nn::functional::linear(
            input, MakeEffectiveWeight(owner, linear->weight, state), linear->bias);
    }
    torch::Tensor ForwardSpectralConv2d(
        const torch::nn::Module& owner,
        torch::nn::Conv2d& conv,
        const torch::Tensor& input,
        SpectralNormState& state) const
    {
        const auto options = torch::nn::functional::Conv2dFuncOptions()
            .bias(conv->bias)
            .stride(conv->options.stride())
            .padding(conv->options.padding())
            .dilation(conv->options.dilation())
            .groups(conv->options.groups());
        return torch::nn::functional::conv2d(
            input, MakeEffectiveWeight(owner, conv->weight, state), options);
    }
private:
    WeightNormConfig weight_norm_config_;
    WeightNormMode weight_norm_mode_ = WeightNormMode::kNone;
    std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd_;
};

static std::string FormatInt64Vector(const std::vector<int64_t>& values)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << values[i];
    }
    oss << "]";
    return oss.str();
}


torch::nn::init::NonlinearityType anet::nn::GetNonlinearityType(const std::string& name, const std::string& key)
{
    if (name == "relu") return torch::kReLU;
    if (name == "linear") return torch::kLinear;
    if (name == "tanh") return torch::kTanh;
    if (name == "leaky_relu") return torch::kLeakyReLU;
    ANET_SYSTEM_ERROR("Invalid " << key << "='" << name
        << "'; expected relu, linear, tanh or leaky_relu.");
    // ThrowErrorは必ず送出するが、宣言にnoreturnが無い。
    std::terminate();
}

torch::Tensor anet::nn::DropPath(const torch::Tensor& x, double drop_prob, bool training)
{
    if (!training || drop_prob <= 0.0) {
        return x;
    }

    ANET_CHECK_MSG(drop_prob < 1.0, "DropPath: drop_prob must be less than 1.0. actual=" << drop_prob);
    ANET_CHECK_MSG(x.dim() > 0, "DropPath: input must have a batch dimension.");

    const double keep_prob = 1.0 - drop_prob;
    std::vector<int64_t> shape(static_cast<size_t>(x.dim()), 1);
    shape[0] = x.size(0);
    torch::Tensor mask = torch::empty(shape, x.options()).bernoulli_(keep_prob);
    return x / keep_prob * mask;
}


// ===========================================================================
// Standard Module Implementations
// ===========================================================================

namespace {

// ======================================================
// LinearProjectionModule
// ======================================================

// 設定の読取りと検証を共有し、事前検証でもNetwork・重み・乱数を生成しない。
struct LinearProjectionNoisyConfig {
    LinearProjectionNoisyConfig(const anet::ConfigData& data, const std::string& owner)
        : enabled(data.Get<bool>("noisy.enabled", false))
        , sigma0(data.Get<double>("noisy.sigma0", 0.5))
    {
        // 無効な定義でも、明示された値の誤りは構築時に検出する。
        if (!std::isfinite(sigma0) || sigma0 < 0.0) {
            const auto key = data.GetFullKey("noisy.sigma0");
            ANET_SYSTEM_ERROR("Invalid " << (key == "noisy.sigma0" ? owner + "." + key : key)
                << '=' << sigma0 << "; expected finite >= 0.");
        }
    }
    const bool enabled;
    const double sigma0;
};
} // namespace

void anet::nn::ValidateLinearProjectionConfig(const ConfigData& config, const std::string& owner)
{
    (void)LinearProjectionNoisyConfig(config, owner);
}

void anet::nn::ReportUnusedLinearProjectionConfig(const ConfigData& config, const std::string& owner,
    bool used, const std::string& reason)
{
    if (used) return;
    const LinearProjectionNoisyConfig actual(config, owner);
    const LinearProjectionNoisyConfig defaults(EmptyConfigData, owner);
    const auto report = [&](const std::string& key, const auto& value, const auto& default_value) {
        if (config.Has(key) && value != default_value)
            LOG::warn_once(owner + "." + key) << "Ignored " << config.GetFullKey(key)
                << "=" << anet::json(value).dump() << "; default=" << anet::json(default_value).dump()
                << "; reason=" << reason << ".";
    };
    report("noisy.enabled", actual.enabled, defaults.enabled);
    report("noisy.sigma0", actual.sigma0, defaults.sigma0);
}

// Lazy Linear Implementation
// 射影を利用する具象 Module が設定・検証・保持の意味を一か所で所有する。
struct LinearProjectionModule::Impl {
    explicit Impl(const anet::ConfigData& data) : noisy_config_(data, "Linear") {}

    enum class Mode { kMuOnly, kSample };
    enum class Hold { kCall, kCount, kEpisode };
    enum class Share { kBatch, kSample };

    static const char* ModeName(Mode mode) { return mode == Mode::kSample ? "sample" : "mu_only"; }
    static const char* HoldName(Hold hold) {
        return hold == Hold::kEpisode ? "episode" : (hold == Hold::kCount ? "count" : "call");
    }

    struct ForwardConfig {
        struct ValuesConfig : anet::Config {
            struct {
                std::string mode;
                std::string hold;
                std::string share;
                std::optional<uint64_t> count;
            } noisy;
            explicit ValuesConfig(const anet::ConfigData& data) : anet::Config(data, "")
            {
                // Noisy OFFでも、明示した既知の値を同じ設定DTOで読む。
                ANET_READ_CONFIG(data, noisy.mode);
                ANET_READ_CONFIG(data, noisy.hold);
                ANET_READ_CONFIG(data, noisy.share);
                ANET_READ_CONFIG(data, noisy.count);
            }
        };

        static ValuesConfig Read(const NetworkForwardConfig& request, bool require_fields)
        {
            const auto& data = request.GetConfigData();
            // 準備時に各設定キーを一度だけ取得し、その同じ値を検証とenum化へ使う。
            const ValuesConfig values(data);
            const auto& raw_mode = values.noisy.mode;
            const auto& raw_hold = values.noisy.hold;
            const auto& raw_share = values.noisy.share;
            const auto& count = values.noisy.count;
            // 利用する具象部品の準備で、明示値と必要項目をまとめて検証する。
            if (data.Has("noisy.mode") && raw_mode != "sample" && raw_mode != "mu_only") {
                ANET_SYSTEM_ERROR("Invalid Linear execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.mode") << "='" << raw_mode << "' expected sample or mu_only.");
            }
            if (data.Has("noisy.hold") && raw_hold != "call" && raw_hold != "count" && raw_hold != "episode") {
                ANET_SYSTEM_ERROR("Invalid Linear execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.hold") << "='" << raw_hold << "' expected call, count, or episode.");
            }
            if (data.Has("noisy.share") && raw_share != "batch" && raw_share != "sample") {
                ANET_SYSTEM_ERROR("Invalid Linear execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.share") << "='" << raw_share << "' expected batch or sample.");
            }
            if (count && *count == 0) {
                ANET_SYSTEM_ERROR("Invalid Linear execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.count") << "=0 expected a positive integer.");
            }
            if (raw_mode == "sample" && raw_hold == "episode" && raw_share == "batch") {
                ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.hold") << "=episode requires "
                    << data.GetFullKey("noisy.share") << "=sample; actual=batch.");
            }
            if (require_fields && !data.Has("noisy.mode")) {
                ANET_SYSTEM_ERROR("Invalid Linear execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.mode") << "='' expected sample or mu_only.");
            }
            if (require_fields && raw_mode == "sample" && (!data.Has("noisy.hold") || !data.Has("noisy.share"))) {
                ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << request.key
                    << "' requires " << data.GetFullKey("noisy.hold") << "=call, count, or episode and "
                    << data.GetFullKey("noisy.share") << "=batch or sample.");
            }
            if (require_fields && raw_mode == "sample" && raw_hold == "count" && !count) {
                ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << request.key << "' "
                    << data.GetFullKey("noisy.hold") << "=count requires " << data.GetFullKey("noisy.count") << ".");
            }
            return values;
        }

        explicit ForwardConfig(const NetworkForwardConfig& request, bool require_fields = true)
            : ForwardConfig(request, Read(request, require_fields)) {}
        ForwardConfig(const NetworkForwardConfig& request, const ValuesConfig& values)
            : key(request.key)
            , mode(values.noisy.mode == "sample" ? Mode::kSample : Mode::kMuOnly)
            , hold(values.noisy.hold == "episode" ? Hold::kEpisode : (values.noisy.hold == "count" ? Hold::kCount : Hold::kCall))
            , share(values.noisy.share == "sample" ? Share::kSample : Share::kBatch)
            , count(values.noisy.count)
            , full_keys(values.GetFullKeys()) {}

        const std::string key;
        const Mode mode;
        const Hold hold;
        const Share share;
        const std::optional<uint64_t> count;
        const ConfigFullKeyTable full_keys;
    };
    struct NoiseState {
        torch::Tensor input;
        torch::Tensor output;
        uint64_t drawn_at = 0;
        std::optional<uint64_t> episode_at;
    };

    void ValidateForwardReuse(const NetworkForwardConfig& source, const NetworkForwardConfig& requested) const
    {
        if (!noisy_config_.enabled) return;
        // sigma0=0 でも有効な Noisy 計算部品は、要求された方式の意味を保持する。
        const auto source_mode = source.IsDefault() ? Mode::kMuOnly : ForwardConfig(source).mode;
        const auto requested_mode = requested.IsDefault() ? Mode::kMuOnly : ForwardConfig(requested).mode;
        if (source_mode != requested_mode) {
            ANET_SYSTEM_ERROR("LinearProjectionModule online_reuse requires matching modes; source '" << source.key
                << "' " << source.GetConfigData().GetFullKey("noisy.mode") << "=" << ModeName(source_mode)
                << ", requested '" << requested.key << "' " << requested.GetConfigData().GetFullKey("noisy.mode") << "=" << ModeName(requested_mode)
                << "; expected sample/sample or mu_only/mu_only.");
        }
    }
    torch::Tensor Compute(const torch::Tensor& input, const torch::Tensor& mean, const NetworkForwardContext& context,
        const ForwardConfig& config)
    {
        ANET_PROFILE_FUNC();
        if (config.mode == Mode::kMuOnly) return mean;
        ANET_CHECK_MSG(context.GetState(), "Prepared Noisy computation requires its execution state.");

        // 箱と層の実体ごとに専用の factor を持ち、同じ時計では再利用する。
        ANET_PROFILE_SCOPE(noise);
        auto& state = context.GetState()->Get<NoiseState>(linear.get());
        if (input.dim() < 2) {
            ANET_SYSTEM_ERROR("LinearProjectionModule " << config.full_keys.GetFullKey("noisy.mode")
                << "=sample requires a batch axis; input rank=" << input.dim() << ".");
        }
        const bool independent = config.share == Share::kSample;
        int64_t source_rows = input.size(0);
        const NetworkForwardRowMapping* row_mapping = nullptr;
        if (independent && context.GetRowMapping()) {
            // 確定済みの対応を全層で再利用し、ここではメタデータだけ確認する。
            const auto& mapping = *context.GetRowMapping();
            if (input.size(0) == 0 || mapping.GetRows() != input.size(0)
                || mapping.GetDevice() != input.device()) {
                ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << config.key
                    << "' row_mapping rows=" << mapping.GetRows() << " device=" << mapping.GetDevice()
                    << " expected rows=" << input.size(0) << " device=" << input.device() << ".");
            }
            source_rows = mapping.GetSourceRows();
            row_mapping = &mapping;
        }
        if (config.hold == Hold::kEpisode && (!independent || !context.GetEpisodeStart().defined()
            || context.GetEpisodeStart().scalar_type() != torch::kBool
            || context.GetEpisodeStart().dim() != 1 || context.GetEpisodeStart().size(0) != source_rows)) {
            ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << config.key
                << "' " << config.full_keys.GetFullKey("noisy.hold") << "=episode requires "
                << config.full_keys.GetFullKey("noisy.share") << "=sample and a bool episode_start mask of size=" << source_rows << ".");
        }
        const std::vector<int64_t> input_shape = independent
            ? std::vector<int64_t>{ source_rows, input.size(-1) }
            : std::vector<int64_t>{ input.size(-1) };
        const std::vector<int64_t> output_shape = independent
            ? std::vector<int64_t>{ source_rows, linear->options.out_features() }
            : std::vector<int64_t>{ linear->options.out_features() };
        if (state.input.defined() && (state.input.sizes() != torch::IntArrayRef(input_shape)
            || state.output.sizes() != torch::IntArrayRef(output_shape)
            || state.input.device() != input.device() || state.output.device() != input.device())) {
            ANET_SYSTEM_ERROR("LinearProjectionModule held noise shape/device mismatch for execution setting '" << config.key << "'.");
        }
        if (state.input.defined() && context.GetClock() < state.drawn_at) {
            ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << config.key << "' clock=" << context.GetClock()
                << " precedes held draw clock=" << state.drawn_at << ".");
        }
        const bool initialized = state.input.defined();
        const uint64_t period = config.hold == Hold::kCount ? *config.count : 1;
        if (!initialized || (config.hold != Hold::kEpisode && context.GetClock() - state.drawn_at >= period)) {
            auto& random = context.GetState()->GetRandom();
            const auto generator = random.GetTorchGenerator(input.device());
            const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(input.device());
            const auto raw_input = torch::randn(input_shape, generator, options);
            const auto raw_output = torch::randn(output_shape, generator, options);
            state.input = raw_input.sign() * raw_input.abs().sqrt();
            state.output = raw_output.sign() * raw_output.abs().sqrt();
            state.drawn_at = context.GetClock();
        }
        if (config.hold == Hold::kEpisode && state.episode_at != context.GetClock()) {
            // 初回は全行の抽選で境界を処理済みにし、以後は未処理の mask の行だけを更新する。
            if (initialized) {
                const auto rows = context.GetEpisodeStart().nonzero().flatten().to(input.device(), torch::kLong);
                if (rows.numel() > 0) {
                    auto& random = context.GetState()->GetRandom();
                    const auto generator = random.GetTorchGenerator(input.device());
                    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(input.device());
                    const auto raw_input = torch::randn({ rows.numel(), input.size(-1) }, generator, options);
                    const auto raw_output = torch::randn({ rows.numel(), linear->options.out_features() }, generator, options);
                    // 前の forward のグラフが保持する factor を in-place で変更しない。
                    state.input = state.input.index_copy(0, rows, raw_input.sign() * raw_input.abs().sqrt());
                    state.output = state.output.index_copy(0, rows, raw_output.sign() * raw_output.abs().sqrt());
                    state.drawn_at = context.GetClock();
                }
            }
            state.episode_at = context.GetClock();
        }

        // 行対応を済ませた factor を、設定を解釈しない共通演算へ渡す。
        const auto input_factor = row_mapping ? row_mapping->SelectRows(state.input) : state.input;
        const auto output_factor = row_mapping ? row_mapping->SelectRows(state.output) : state.output;
        return AddFactorizedLinearNoise(input, mean, sigma_weight_, sigma_bias_, input_factor, output_factor);
    }

    class Prepared final : public LinearProjectionModule::Executor {
    public:
        Prepared(Impl& owner, const NetworkForwardConfig& request, NetworkForwardClock clock)
            : owner_(owner), config_(request)
        {
            if (config_.mode != Mode::kSample) return;
            if (config_.hold != Hold::kCall && clock != NetworkForwardClock::kContinuingRows) {
                ANET_SYSTEM_ERROR("LinearProjectionModule execution setting '" << config_.key
                    << "' " << config_.full_keys.GetFullKey("noisy.hold") << '='
                    << HoldName(config_.hold) << " requires continuing rows.");
            }
        }

        bool IsMeanOnly() const { return config_.mode == Mode::kMuOnly; }

        torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
        {
            ANET_PROFILE_FUNC();
            const auto mean = owner_.linear->forward(input);
            return owner_.Compute(input, mean, context, config_);
        }
        torch::Tensor ForwardWithMean(const torch::Tensor& input, const torch::Tensor& mean,
            const NetworkForwardContext& context) override
        {
            ANET_PROFILE_FUNC();
            return owner_.Compute(input, mean, context, config_);
        }
    private:
        Impl& owner_;
        const ForwardConfig config_;
    };

    const LinearProjectionNoisyConfig noisy_config_;
    torch::nn::Linear linear{nullptr};
    torch::Tensor sigma_weight_;
    torch::Tensor sigma_bias_;
};

LinearProjectionModule::LinearProjectionModule(const anet::ConfigData& data)
    : impl_(std::make_unique<Impl>(data)) {}
LinearProjectionModule::~LinearProjectionModule() = default;

void LinearProjectionModule::Bind(torch::nn::Linear layer)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(layer && !impl_->linear, "LinearProjectionModule requires exactly one valid Linear binding.");
    // μ の登録・初期化が終わった既存 Linear にだけ σ を追加する。
    impl_->linear = std::move(layer);
    if (impl_->noisy_config_.enabled) {
        const auto sigma = InitializeLinearSigma(impl_->linear, impl_->noisy_config_.sigma0);
        impl_->sigma_weight_ = sigma.first;
        impl_->sigma_bias_ = sigma.second;
    }
}

std::unique_ptr<LinearProjectionModule::Executor> LinearProjectionModule::CreateProjectionExecutor(
    const NetworkForwardConfig& config, NetworkForwardClock clock)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(!config.IsDefault(), "Default forward settings must not be passed to LinearProjectionModule::CreateProjectionExecutor.");
    if (!impl_->noisy_config_.enabled) {
        (void)Impl::ForwardConfig(config, false);
        return nullptr;
    }
    auto prepared = std::make_unique<Impl::Prepared>(*impl_, config, clock);
    if (prepared->IsMeanOnly()) return nullptr;
    return prepared;
}

std::unique_ptr<NetworkModuleExecutor> LinearProjectionModule::CreateExecutor(
    const NetworkForwardConfig& config, NetworkForwardClock clock)
{
    return CreateProjectionExecutor(config, clock);
}


bool LinearProjectionModule::HoldsNoiseForEpisode(const NetworkForwardConfig& config)
{
    // 実行器と同じ設定解釈を使い、Noise の指定が無い要求も扱う。
    const Impl::ForwardConfig forward(config, false);
    return forward.mode == Impl::Mode::kSample && forward.hold == Impl::Hold::kEpisode;
}

void LinearProjectionModule::ValidateForwardReuse(const NetworkForwardConfig& source, const NetworkForwardConfig& requested) const
{
    impl_->ValidateForwardReuse(source, requested);
}

torch::Tensor LinearProjectionModule::Forward(torch::Tensor input, const NetworkForwardContext& context)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(impl_->linear, "LinearProjectionModule requires a bound Linear before Forward.");
    const auto mean = impl_->linear->forward(input);
    return mean;
}

torch::Tensor LinearProjectionModule::ForwardWithMean(
    const torch::Tensor& input, const torch::Tensor& mean, const NetworkForwardContext& context)
{
    ANET_PROFILE_FUNC();
    ANET_CHECK_MSG(impl_->linear, "LinearProjectionModule requires a bound Linear before ForwardWithMean.");
    return mean;
}

std::vector<NetworkNoisyParameterEntry> LinearProjectionModule::GetNoisyParameterEntries() const
{
    // parameter の登録階層は既存所有者に残し、対応だけを共通で列挙する。
    if (!impl_->sigma_weight_.defined()) return {};
    std::vector<NetworkNoisyParameterEntry> entries{
        {.mean=impl_->linear->weight, .sigma=impl_->sigma_weight_}};
    if (impl_->sigma_bias_.defined()) entries.push_back(
        {.mean=impl_->linear->bias, .sigma=impl_->sigma_bias_, .is_bias=true});
    return entries;
}

anet::ConfigData LinearProjectionModule::GetCurrentConfigData() const
{
    anet::ConfigData data;
    data.Set("noisy.enabled", impl_->noisy_config_.enabled);
    data.Set("noisy.sigma0", impl_->noisy_config_.sigma0);
    return data;
}

class LinearModule : public NetworkModule, private SpectralNormModuleBase {
public:
    LinearModule(
        int64_t out_features,
        bool bias,
        const WeightInitConfig& init_config,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd,
        const anet::ConfigData& config_data)
        : SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , out_features_(out_features)
        , with_bias_(bias)
        , init_config_(init_config)
        , projection_(std::make_shared<LinearProjectionModule>(config_data))
        , force_fp32_(config_data.Get<bool>("force_fp32", false))
    {
    }

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();

        if (!linear) {
            // 初回実行時に入力次元数を自動取得

            // 入力次元数
            const int64_t in_features = x.size(-1);
            ANET_LOG_DEBUG("in_features=" << in_features);
            ValidateWeightInitialization(init_config_, x.scalar_type(),
                {out_features_, in_features}, weight_init_failure_);

            // モジュール生成と登録
            torch::nn::LinearOptions opts(in_features, out_features_);
            opts.bias(with_bias_);
            linear = register_module("linear", torch::nn::Linear(opts));

            // デバイス同期 (入力と同じデバイスへ移動)
            linear->to(x.device(), x.scalar_type());

            // 重み初期化
            WeightInitializer::Initialize(linear, init_config_);

            // μ の既存初期化を保ったまま、σ だけを fan-in に従って追加する。
            projection_->Bind(linear);

            InitializeSpectralNorm(*this, "linear", linear->weight, spectral_norm_state_, std::nullopt);
        }
        if (!HasSpectralNorm()) return linear->forward(x);

        ANET_PROFILE_SCOPE(spectral_norm);
        return ForwardSpectralLinear(*this, linear, x, spectral_norm_state_);
    }

    void ValidateForwardReuse(const NetworkForwardConfig& source, const NetworkForwardConfig& requested) const override
    { projection_->ValidateForwardReuse(source, requested); }


    std::vector<NetworkNoisyParameterEntry> GetNoisyParameterEntries() const override
    { return projection_->GetNoisyParameterEntries(); }

    std::unique_ptr<NetworkModuleExecutor> CreateExecutor(
        const NetworkForwardConfig& config, NetworkForwardClock clock) override
    {
        auto projection = projection_->CreateProjectionExecutor(config, clock);
        if (!projection) return nullptr;
        return std::make_unique<Prepared>(*this, std::move(projection));
    }

    // NetworkModule interface override
    torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
    { return RunForward(std::move(input), context, nullptr); }

    torch::Tensor RunForward(torch::Tensor input, const NetworkForwardContext& context,
        LinearProjectionModule::Executor* projection)
    {
        ANET_PROFILE_FUNC();
        // Noisy の有無に依存せず、この Linear の射影全体の精度を保護する。
        std::optional<anet::Autocast> disable_amp;
        if (force_fp32_) {
            disable_amp.emplace(input.device(), false, torch::kFloat32);
            input = input.to(torch::kFloat32);
        }
        const auto mean = forward(input);
        return projection ? projection->ForwardWithMean(input, mean, context)
            : projection_->ForwardWithMean(input, mean, context);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("out_features", out_features_);
        cd.Set("bias", with_bias_);
        cd.Set("force_fp32", force_fp32_);
        cd.OverwriteFrom(projection_->GetCurrentConfigData());
        AppendWeightNormConfig(cd);
        if (linear) {
            cd.Set("in_features", linear->options.in_features());
        }
        return cd;
    }

    std::vector<SpectralNormEntry> GetSpectralNormEntries() const override
    {
        if (!HasSpectralNorm() || !linear) return {};
        return { MakeSpectralNormEntry("linear", linear->weight, spectral_norm_state_) };
    }
private:
    class Prepared final : public NetworkModuleExecutor {
    public:
        Prepared(LinearModule& owner, std::unique_ptr<LinearProjectionModule::Executor> projection)
            : owner_(owner), projection_(std::move(projection)) {}
        torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
        { return owner_.RunForward(std::move(input), context, projection_.get()); }
    private:
        LinearModule& owner_;
        const std::unique_ptr<LinearProjectionModule::Executor> projection_;
    };
private:
    WeightInitConfig init_config_;
    std::exception_ptr weight_init_failure_;
    std::shared_ptr<LinearProjectionModule> projection_;
    SpectralNormState spectral_norm_state_;
    torch::nn::Linear linear{ nullptr };
    int64_t out_features_;
    bool with_bias_;
    const bool force_fp32_;
};


// ======================================================
// 畳み込み
// ======================================================

// Lazy Conv1d Implementation
class Conv1dModule : public NetworkModule, private SpectralNormModuleBase {
public:
    Conv1dModule(
        int64_t out_channels, int64_t kernel_size, int64_t stride, int64_t padding, int64_t dilation,
        const WeightInitConfig& init_config,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
        : SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , out_channels_(out_channels), kernel_size_(kernel_size), stride_(stride), padding_(padding), dilation_(dilation)
        , init_config_(init_config)
    {
    }

    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();

        if (!conv) {
            // 初回実行時に入力チャンネル数(in_channels)を自動取得

            // x: (Batch, Channel, H, W) -> in_channels is dim 1
            const int64_t in_channels = x.size(1);
            ANET_LOG_DEBUG("in_channels=" << in_channels);
            ValidateWeightInitialization(init_config_, x.scalar_type(),
                {out_channels_, in_channels, kernel_size_}, weight_init_failure_);

            // モジュール生成と登録
            torch::nn::Conv1dOptions opts(in_channels, out_channels_, kernel_size_);
            opts.stride(stride_);
            opts.padding(padding_);
            opts.dilation(dilation_);
            conv = register_module("conv", torch::nn::Conv1d(opts));

            // 重み初期化
            conv->to(x.device(), x.scalar_type());

            // 重み初期化
            WeightInitializer::Initialize(conv, init_config_);
            InitializeSpectralNorm(*this, "conv", conv->weight, spectral_norm_state_, std::nullopt);
        }
        if (!HasSpectralNorm()) return conv->forward(x);
        ANET_PROFILE_SCOPE(spectral_norm);
        const auto weight = MakeEffectiveWeight(*this, conv->weight, spectral_norm_state_);
        const auto options = torch::nn::functional::Conv1dFuncOptions()
            .bias(conv->bias)
            .stride(conv->options.stride())
            .padding(conv->options.padding())
            .dilation(conv->options.dilation())
            .groups(conv->options.groups());
        return torch::nn::functional::conv1d(x, weight, options);
    }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override {
        return forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("out_channels", out_channels_);
        cd.Set("kernel_size", kernel_size_);
        cd.Set("stride", stride_);
        cd.Set("padding", padding_);
        cd.Set("dilation", dilation_);
        AppendWeightNormConfig(cd);
        if (conv) {
            cd.Set("in_channels", conv->options.in_channels());
        }
        return cd;
    }
    std::vector<SpectralNormEntry> GetSpectralNormEntries() const override
    {
        if (!HasSpectralNorm() || !conv) return {};
        return { MakeSpectralNormEntry("conv", conv->weight, spectral_norm_state_) };
    }
private:
    WeightInitConfig init_config_;
    std::exception_ptr weight_init_failure_;
    SpectralNormState spectral_norm_state_;
    torch::nn::Conv1d conv{ nullptr };
    int64_t out_channels_;
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
};

class Conv2dModule : public NetworkModule, private SpectralNormModuleBase {
public:
    Conv2dModule(
        int64_t out_channels, int64_t kernel_size, int64_t stride, int64_t padding, int64_t dilation,
        const WeightInitConfig& init_config,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
		: SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , out_channels_(out_channels), kernel_size_(kernel_size), stride_(stride), padding_(padding), dilation_(dilation)
        , init_config_(init_config)
    {
    }

    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();

 //       ANET_LOG_DEBUG("x=" << anet::ToString(x));

        if (!conv_) {
            // 初回の処理で入力チャンネル数(in_channels)を自動取得

            // x: (Batch, Channel, Length) -> in_channels is dim 1
            const int64_t in_channels = x.size(1);
            ValidateWeightInitialization(init_config_, x.scalar_type(),
                {out_channels_, in_channels, kernel_size_, kernel_size_}, weight_init_failure_);

            // モジュール生成と登録
            torch::nn::Conv2dOptions opts(in_channels, out_channels_, kernel_size_);
            opts.stride(stride_);
            opts.padding(padding_);
			opts.dilation(dilation_);
            conv_ = register_module("conv2d", torch::nn::Conv2d(opts));

            // 重み初期化
            conv_->to(x.device(), x.scalar_type());

            // 重み初期化
            WeightInitializer::Initialize(conv_, init_config_);
            InitializeSpectralNorm(*this, "conv2d", conv_->weight, spectral_norm_state_, std::nullopt);
        }
        if (!HasSpectralNorm()) return conv_->forward(x);
        ANET_PROFILE_SCOPE(spectral_norm);
        return ForwardSpectralConv2d(*this, conv_, x, spectral_norm_state_);
    }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override {
        return forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("out_channels", out_channels_);
        cd.Set("kernel_size", kernel_size_);
        cd.Set("stride", stride_);
        cd.Set("padding", padding_);
        cd.Set("dilation", dilation_);
        AppendWeightNormConfig(cd);
        if (conv_) {
            cd.Set("in_channels", conv_->options.in_channels());
        }
        return cd;
    }
    std::vector<SpectralNormEntry> GetSpectralNormEntries() const override
    {
        if (!HasSpectralNorm() || !conv_) return {};
        return { MakeSpectralNormEntry("conv2d", conv_->weight, spectral_norm_state_) };
    }
private:
    WeightInitConfig init_config_;
    std::exception_ptr weight_init_failure_;
    SpectralNormState spectral_norm_state_;
    torch::nn::Conv2d conv_{ nullptr };
    int64_t out_channels_;
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
};


// ======================================================
// テンソル形状の変換
// ======================================================

/// バッチを残し、指定した軸だけを短くする。
class SliceModule final : public NetworkModule {
public:
    SliceModule(int64_t dim, int64_t start, int64_t length, std::string description)
        : dim_(dim), start_(start), length_(length), description_(std::move(description)) {}
    TokenMaskRule GetTokenMaskHandling() const override
    {
        return TokenMaskSlice{.dim=dim_, .start=start_, .length=length_, .description=description_};
    }
    torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext&) override
    {
        ANET_PROFILE_FUNC();
        // 負の指定も現在の入力で解決し、バッチ軸を除外する。
        const auto rank = input.dim();
        const auto axis = dim_ < 0 ? dim_ + rank : dim_;
        if (axis <= 0 || axis >= rank) {
            ANET_SYSTEM_ERROR(description_ << " expected a non-batch axis for input=" << input.sizes());
        }
        // 和の桁あふれを避け、末尾から残りを数える。末尾の空範囲も許す。
        const auto size = input.size(axis);
        if (start_ < 0 || start_ > size || length_ < 0 || length_ > size - start_) {
            ANET_SYSTEM_ERROR(description_ << " range outside input=" << input.sizes() << " axis size=" << size);
        }
        // 軸を残したまま取り出し、逆伝播は元の位置へ戻す。
        return input.narrow(axis, start_, length_);
    }
private:
    int64_t dim_;
    int64_t start_;
    int64_t length_;
    std::string description_;
};

/// Permute Module (Transpose axes)
/// e.g. dims=[0, 2, 1] -> (Batch, Time, Feat) -> (Batch, Feat, Time)
class PermuteModule : public NetworkModule {
public:
    explicit PermuteModule(std::vector<int64_t> dims) : dims_(std::move(dims))
    {
    }

    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();
        return x.permute(dims_);
    }

    bool HandlesStackAxis() const override { return true; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("dims", FormatInt64Vector(dims_));
        return cd;
    }
private:
    std::vector<int64_t> dims_;
};

/// Reshape Module (Batch次元を除いた目標形状を指定)
/// e.g. dims=[4, 8] -> (Batch, 32) -> (Batch, 4, 8)
class ReshapeModule : public NetworkModule {
public:
    explicit ReshapeModule(std::vector<int64_t> dims) : dims_(std::move(dims))
    {
    }

    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();
        std::vector<int64_t> shape;
        shape.reserve(dims_.size() + 1);
        shape.push_back(x.size(0));
        shape.insert(shape.end(), dims_.begin(), dims_.end());
        return x.reshape(shape);
    }

    bool HandlesStackAxis() const override { return true; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("dims", FormatInt64Vector(dims_));
        return cd;
    }
private:
    std::vector<int64_t> dims_;
};

/// Flatten Module
class FlattenModule : public NetworkModule {
public:
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kPool; }
    bool HandlesStackAxis() const override { return true; }

    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();

        return x.flatten(1);
    }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        const auto& mask = context.GetTokenMask();
        return forward(mask.defined() ? input.masked_fill(mask.logical_not().unsqueeze(-1), 0) : input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("start_dim", 1);
        return cd;
    }
};


// ======================================================
// EmbeddingModule
// ======================================================

class EmbeddingModule final : public NetworkModule {
public:
    EmbeddingModule(int64_t rows, int64_t dim, int64_t lower, int64_t upper, std::string key, WeightInitConfig init)
        : rows_(rows), dim_(dim), lower_(lower), upper_(upper), key_(std::move(key)), init_(std::move(init)) {}

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext&) override
    {
        ANET_PROFILE_FUNC();
        if (!c10::isIntegralType(input.scalar_type(), false) || (input.dim() != 2 && input.dim() != 3)) {
            ANET_SYSTEM_ERROR(key_ << " expects rank 2 or 3 integer input (raw), got "
                << input.scalar_type() << " " << input.sizes());
        }
        // CUDA の検査では最小・最大をまとめて一度だけ同期する。
        if (input.numel() && (input.is_cpu() || ANET_ENABLE_ASSERT)) {
            ANET_PROFILE_SCOPE(check_range);
            const auto [low, high] = at::aminmax(input);
            auto bounds = torch::stack({low, high}).to(torch::kCPU, torch::kLong);
            const auto* values = bounds.data_ptr<int64_t>();
            if (values[0] < lower_ || values[1] > upper_) {
                ANET_SYSTEM_ERROR(key_ << " index=" << (values[0] < lower_ ? values[0] : values[1])
                    << " expected [" << lower_ << ", " << upper_ << "]");
            }
        }
        if (!weight_.defined()) {
            // Linear と同じ順に乱数を使い、表引きの向きで重みだけを登録する。
            torch::nn::Linear linear(torch::nn::LinearOptions(rows_, dim_).bias(false));
            linear->to(input.device());
            WeightInitializer::Initialize(linear, init_);
            weight_ = register_parameter("weight", linear->weight.detach().t().contiguous());
        }
        // 空きは一時的に先頭行を引き、出力と勾配をともに遮断する。
        // uint8 の 255 を -1 と取り違えないよう、比較前に符号付きにする。
        auto indices = input.to(torch::kLong);
        auto empty = indices.eq(-1);
        return torch::embedding(weight_, indices.masked_fill(empty, 0))
            .masked_fill(empty.unsqueeze(-1), 0);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData data;
        data.Set("embed.num_classes", rows_);
        data.Set("embed.dim", dim_);
        return data;
    }
private:
    int64_t rows_;
    int64_t dim_;
    int64_t lower_;
    int64_t upper_;
    std::string key_;
    WeightInitConfig init_;
    torch::Tensor weight_;
};

class EmbeddingModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        struct {
            int64_t dim = 0;
            int64_t num_classes = 0;
        } embed;
        WeightInitConfig init;

        explicit Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, embed.dim);
            ANET_READ_CONFIG(config_data, embed.num_classes);
            ANET_READ_CONFIG(config_data, init);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& data, const ModuleContext& context) const override
    {
        const Config config(data);
        const auto dim = config.embed.dim;
        if (dim < 1) ANET_SYSTEM_ERROR(config.GetFullKey("embed.dim") << "=" << dim << " expected a positive integer");
        const auto key = config.GetFullKey("embed.num_classes");
        const bool specified = data.Has("embed.num_classes");
        auto rows = config.embed.num_classes;
        if (specified && rows < 1) ANET_SYSTEM_ERROR(key << "=" << rows << " expected a positive integer");

        // 明示した余剰行と、番号として許す範囲は別々に決める。
        int64_t lower = context.input_specs.empty() ? -1 : 0;
        int64_t upper = -1;
        for (const auto& [name, spec] : context.input_specs) {
            if (!c10::isIntegralType(spec.dtype, false)) {
                ANET_SYSTEM_ERROR(key << " input " << name << " expected integer, got " << spec.dtype);
            }
            if (specified && rows < spec.num_classes) {
                ANET_SYSTEM_ERROR(key << "=" << rows << " must cover " << name << " classes=" << spec.num_classes);
            }
            if (!specified && rows && rows != spec.num_classes) {
                ANET_SYSTEM_ERROR("Specify " << key << " for inputs with different class counts");
            }
            if (!specified) rows = spec.num_classes;
            if (!spec.min_values.empty() && std::ranges::min(spec.min_values) == -1) lower = -1;
            upper = std::max<int64_t>(upper, spec.num_classes - 1);
        }
        if (!rows) ANET_SYSTEM_ERROR("Specify " << key << " when input declarations are unavailable");
        return std::make_shared<EmbeddingModule>(rows, dim, lower, upper < 0 ? rows - 1 : upper, key, config.init);
    }
};


// ======================================================
// CosineEmbeddingModule
// ======================================================

/// IQN の分位点を固定 cosine basis へ展開する module。
class CosineEmbeddingModule : public NetworkModule {
public:
    explicit CosineEmbeddingModule(int64_t num_basis)
        : num_basis_(num_basis)
    {
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        if (input.dim() != 2) {
            ANET_SYSTEM_ERROR(
                "CosineEmbedding input rank is invalid: rank=" << input.dim()
                << " shape=" << input.sizes() << " expected=2 for (B,K).");
        }

        // Network構築時のdummy inputを基準にbasisを遅延生成し、以後のforwardで再利用する。
        if (!frequencies_.defined()
            || frequencies_.device() != input.device()
            || frequencies_.scalar_type() != input.scalar_type()) {
            frequencies_ = torch::arange(num_basis_, input.options()) * std::numbers::pi_v<double>;
        }
        return torch::cos(input.unsqueeze(-1) * frequencies_);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData config_data;
        config_data.Set("num_basis", num_basis_);
        return config_data;
    }
private:
    int64_t num_basis_;
    torch::Tensor frequencies_;
};


// ======================================================
// StackMergeModule
// ======================================================

class StackMergeModule : public NetworkModule {
public:
    StackMergeModule() {}

    bool HandlesStackAxis() const override { return true; }

    torch::Tensor forward(torch::Tensor x)
    {
        if (x.dim() != 5) {
            ANET_SYSTEM_ERROR("StackMerge got shape=" << x.sizes() << "; expected [B, S, C, H, W].");
        }
        return x.reshape({ x.size(0), x.size(1) * x.size(2), x.size(3), x.size(4) }).contiguous();
    }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("merge", "stack_channel");
        return cd;
    }
};


// ======================================================
// DropoutModule
// ======================================================

class DropoutModule : public NetworkModule {
public:
    explicit DropoutModule(double dropout_rate)
        : dropout_rate_(dropout_rate)
    {
        if (dropout_rate > 0.0) {
            dropout_ = register_module("dropout", torch::nn::Dropout(torch::nn::DropoutOptions(dropout_rate)));
        }
    }

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor forward(torch::Tensor x)
    {
        if (dropout_) {
            return dropout_->forward(x);
        }
        return x;
    }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("dropout_rate", dropout_rate_);
        return cd;
    }
private:
    double dropout_rate_ = 0.0;
    torch::nn::Dropout dropout_{ nullptr };
};

class DropoutModuleFactory : public NetworkModuleFactory {
public:
    struct Config : anet::Config {
        double dropout_rate = 0.0;
        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, dropout_rate);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);

        ValidateDropRate(config.GetFullKey("dropout_rate"), config.dropout_rate);
        return std::make_shared<DropoutModule>(config.dropout_rate);
    }
};


// ======================================================
// 活性化関数Modules
// ======================================================

/// ReLU Module
class ReLUModule : public NetworkModule {
public:
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    bool IsConv2dVisualizable() const override { return true; }
    torch::Tensor forward(torch::Tensor x)
    {
        ANET_PROFILE_FUNC();

        return torch::relu(x);
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return forward(input);
    }
};

// --- GELU Module ---
class GELUModule : public NetworkModule {
public:
    explicit GELUModule(const std::string& approximate)
        : approximate_(approximate)
    {
        torch::nn::GELUOptions opts;
        opts.approximate(approximate); // "none" or "tanh"
        impl_ = register_module("gelu", torch::nn::GELU(opts));
    }

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    bool IsConv2dVisualizable() const override { return true; }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return impl_->forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("approximate", approximate_);
        return cd;
    }
private:
    std::string approximate_;
    torch::nn::GELU impl_{ nullptr };
};

// --- SiLU (Swish) Module ---
class SiLUModule : public NetworkModule {
public:
    SiLUModule()
    {
        impl_ = register_module("silu", torch::nn::SiLU());
    }
    bool IsConv2dVisualizable() const override { return true; }
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return impl_->forward(input);
    }
private:
    torch::nn::SiLU impl_{ nullptr };
};

// --- Tanh Module ---
// 出力を (-1, 1) に収める活性化。方策勾配の MLP（PPO の参照実装など）が隠れ層に使う。
class TanhModule : public NetworkModule {
public:
    TanhModule()
    {
        impl_ = register_module("tanh", torch::nn::Tanh());
    }
    bool IsConv2dVisualizable() const override { return true; }
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return impl_->forward(input);
    }
private:
    torch::nn::Tanh impl_{ nullptr };
};

// --- Mish Module ---
class MishModule : public NetworkModule {
public:
    MishModule()
    {
        impl_ = register_module("mish", torch::nn::Mish());
    }
    bool IsConv2dVisualizable() const override { return true; }
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return impl_->forward(input);
    }
private:
    torch::nn::Mish impl_{ nullptr };
};

// --- LeakyReLU Module ---
class LeakyReLUModule : public NetworkModule {
public:
    explicit LeakyReLUModule(double negative_slope)
        : negative_slope_(negative_slope)
    {
        torch::nn::LeakyReLUOptions opts;
        opts.negative_slope(negative_slope);
        impl_ = register_module("leaky_relu", torch::nn::LeakyReLU(opts));
    }

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    bool IsConv2dVisualizable() const override { return true; }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return impl_->forward(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("negative_slope", negative_slope_);
        return cd;
    }
private:
    double negative_slope_ = 0.01;
    torch::nn::LeakyReLU impl_{ nullptr };
};


// ======================================================
//  BatchNorm2d Module
// ======================================================

// BatchNorm2d Module
class BatchNorm2dModule : public NetworkModule {
public:
    explicit BatchNorm2dModule(int64_t num_features, bool force_fp32 = true)
        : num_features_(num_features), force_fp32_(force_fp32)
    {
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        // Lazy Init
        if (!bn_) {
            torch::nn::BatchNorm2dOptions opts(num_features_);
            bn_ = register_module("bn", torch::nn::BatchNorm2d(opts));
            bn_->to(input.device(), force_fp32_ ? torch::kFloat32 : input.scalar_type());
        }

        if (force_fp32_) {
            // Conv autocast 後の BF16 activation でも、BatchNorm の統計更新と正規化は FP32 で行う。
            anet::Autocast disable_amp(input.device(), false, torch::kFloat32);
            return bn_->forward(input.to(torch::kFloat32));
        }
        return bn_->forward(input);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("num_features", num_features_);
        cd.Set("force_fp32", force_fp32_);
        return cd;
    }
private:
    int64_t num_features_;
    bool force_fp32_;
    torch::nn::BatchNorm2d bn_{ nullptr };
};

// Factory
class BatchNorm2dModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        int num_features = 0;
        bool force_fp32 = true;
        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, num_features);
            ANET_READ_CONFIG(config_data, force_fp32);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        return std::make_shared<BatchNorm2dModule>(config.num_features, config.force_fp32);
    }
};


// ======================================================
//  LayerNorm2d Module
// ======================================================

class LayerNorm2dModule : public NetworkModule {
public:
    LayerNorm2dModule(int64_t num_channels, double eps, bool force_fp32 = true)
        : num_channels_(num_channels), eps_(eps), force_fp32_(force_fp32)
    {
    }

    bool IsConv2dVisualizable() const override { return true; }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        if (input.dim() != 4) {
            ANET_SYSTEM_ERROR("LayerNorm2dModule: input must be 4D NCHW. actual_dim=" << input.dim());
        }
        if (input.size(1) != num_channels_) {
            ANET_SYSTEM_ERROR("LayerNorm2dModule: input channels(" << input.size(1)
                << ") != num_channels(" << num_channels_ << ")");
        }

        if (!weight_.defined()) {
            auto options = input.options().dtype(force_fp32_ ? torch::kFloat32 : input.scalar_type());
            weight_ = register_parameter("weight", torch::ones({ num_channels_ }, options));
            bias_ = register_parameter("bias", torch::zeros({ num_channels_ }, options));
        }

        if (force_fp32_) {
            anet::Autocast disable_amp(input.device(), false, torch::kFloat32);
            return ForwardImpl(input.to(torch::kFloat32));
        }
        return ForwardImpl(input);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("num_channels", num_channels_);
        cd.Set("eps", eps_);
        cd.Set("force_fp32", force_fp32_);
        return cd;
    }
private:
    torch::Tensor ForwardImpl(torch::Tensor x)
    {
        // NCHWのまま各ピクセル位置でchannel軸だけを正規化する。
        auto mean = x.mean({ 1 }, /*keepdim=*/true);
        auto variance = (x - mean).pow(2).mean({ 1 }, /*keepdim=*/true);
        auto normalized = (x - mean) / torch::sqrt(variance + eps_);
        return weight_.view({ 1, num_channels_, 1, 1 }) * normalized
            + bias_.view({ 1, num_channels_, 1, 1 });
    }
private:
    int64_t num_channels_;
    double eps_;
    bool force_fp32_;
    torch::Tensor weight_;
    torch::Tensor bias_;
};

class LayerNorm2dModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        int num_channels = 0;
        double eps = 1.0e-6;
        bool force_fp32 = true;

        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, num_channels);
            ANET_READ_CONFIG(config_data, eps);
            ANET_READ_CONFIG(config_data, force_fp32);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        if (config.num_channels <= 0) {
            ANET_SYSTEM_ERROR("LayerNorm2dModule: 'num_channels' must be strictly positive.");
        }
        return std::make_shared<LayerNorm2dModule>(config.num_channels, config.eps, config.force_fp32);
    }
};


// ======================================================
//  GroupNormModule Module
// ======================================================

class GroupNormModule : public NetworkModule {
public:
    GroupNormModule(int64_t num_groups, int64_t num_channels)
        : num_groups_(num_groups), num_channels_(num_channels)
    {
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        // Lazy Init
        if (!impl_) {
            torch::nn::GroupNormOptions opts(num_groups_, num_channels_);
            // GroupNormは学習可能パラメータ(Affine)を持つのがデフォルト
            opts.affine(true);
            impl_ = register_module("gn", torch::nn::GroupNorm(opts));
            impl_->to(input.device(), input.scalar_type());
        }
        return impl_->forward(input);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("num_groups", num_groups_);
        cd.Set("num_channels", num_channels_);
        return cd;
    }
private:
    int64_t num_groups_;
    int64_t num_channels_;
    torch::nn::GroupNorm impl_{ nullptr };
};

class GroupNormModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        int num_groups = 32;
        int num_channels = 0;
        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, num_groups);
            ANET_READ_CONFIG(config_data, num_channels);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        if (config.num_channels <= 0) {
            // GroupNormはチャンネル数がグループ数で割り切れる必要がある。明示指定を必須とする
            ANET_SYSTEM_ERROR("GroupNormModule: num_channels is 0.");
        }
        return std::make_shared<GroupNormModule>(config.num_groups, config.num_channels);
    }
};


// ======================================================
//  ResBlock Module
// ======================================================

struct ResBlockConfig {
    int channels = 64;
    int kernel_size = 3;
    int padding = -1;
    int stride = 1;
    int dilation = 1;
    std::string activation = "silu"; // "relu" or "silu"(default)  / "swish"
    std::string activation_mode = "post"; // "post" (v1) or "pre" (v2)
    std::string norm_type = "none"; // "none", "batch", "group"
    bool norm_force_fp32 = true;
    int group_norm_groups = 32;
    bool conv1_bias = true;        // Norm無しならtrue必須。None有りならFalse推奨。
    bool conv2_bias = true;        // ZeroInitするならTrue推奨
    double droppath_rate = 0.0;     ///< 残差枝の Stochastic Depth ドロップ確率
    double dropout_rate = 0.0;      ///< conv1->conv2 間 Dropout2d の channel dropout 確率
};

/// ResNet Basic Block
class ResBlockModule : public NetworkModule, private SpectralNormModuleBase {
private:
    enum class ActType { ReLU, SiLU };
    enum class ActMode { Post, Pre };
public:
    ResBlockModule(
        const ResBlockConfig& config,
        const WeightInitConfig& init1_config,
        const WeightInitConfig& init2_config,
        const WeightInitConfig& init_ds_config,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
        : SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , config_(config), init1_config_(init1_config), init2_config_(init2_config), init_ds_config_(init_ds_config)
    {
        // 活性化関数設定取得
        if (config_.activation == "SiLU" || config_.activation == "silu" ||
            config_.activation == "Swish" || config_.activation == "swish") {
            act_type_ = ActType::SiLU;
        } else {
            act_type_ = ActType::ReLU;
        }

        // モード設定取得
        if (config_.activation_mode == "pre" || config_.activation_mode == "Pre") {
            act_mode_ = ActMode::Pre;
        } else {
            act_mode_ = ActMode::Post;
        }
    }

    bool IsConv2dVisualizable() const override { return true; }

    std::unique_ptr<NetworkModuleExecutor> CreateExecutor(
        const NetworkForwardConfig& config, NetworkForwardClock clock) override
    {
        auto prepared = std::make_unique<Prepared>(*this, config, clock);
        return prepared->HasPrepared() ? std::move(prepared) : nullptr;
    }
    torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
    { return RunForward(std::move(input), context, nullptr); }
private:
    class Prepared final : public NetworkModuleExecutor {
    public:
        Prepared(ResBlockModule& owner, const NetworkForwardConfig& config, NetworkForwardClock clock)
            : owner_(owner), children_({owner.norm1_.get(), owner.norm2_.get(), owner.norm_ds_.get()}, config, clock) {}
        bool HasPrepared() const { return children_.HasPrepared(); }
        torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
        { return owner_.RunForward(std::move(input), context, &children_); }
    private:
        ResBlockModule& owner_;
        const PreparedModuleChildren<3> children_;
    };
private:
    torch::Tensor RunForward(torch::Tensor input, const NetworkForwardContext& context,
        const PreparedModuleChildren<3>* prepared)
    {
        ANET_PROFILE_FUNC();

        // Lazy Initialization
        if (!conv1_) {
            ANET_PROFILE_SCOPE(init);

            auto device = input.device();
            auto dtype = input.scalar_type();
            int64_t in_channels = input.size(1);
            int padding = config_.padding < 0 ? (config_.dilation * (config_.kernel_size - 1) / 2) : config_.padding;

            // shortcut まで検査してから層を登録し、後続の層の失敗で前の層を残さない。
            const bool needs_downsample = config_.stride > 1 || in_channels != config_.channels;
            ValidateWeightInitialization(init1_config_, dtype,
                {config_.channels, in_channels, config_.kernel_size, config_.kernel_size}, weight_init_failure_);
            ValidateWeightInitialization(init2_config_, dtype,
                {config_.channels, config_.channels, config_.kernel_size, config_.kernel_size}, weight_init_failure_);
            if (needs_downsample) {
                ValidateWeightInitialization(init_ds_config_, dtype,
                    {config_.channels, in_channels, 1, 1}, weight_init_failure_);
            }

            // ------------------------------------------------
            // Main Path (Conv1)
            // ------------------------------------------------
            torch::nn::Conv2dOptions conv1_opts(in_channels, config_.channels, config_.kernel_size);
            conv1_opts.stride(config_.stride);
            conv1_opts.padding(padding);
            conv1_opts.dilation(config_.dilation);
            conv1_opts.bias(config_.conv1_bias);
            conv1_ = register_module("conv1", torch::nn::Conv2d(conv1_opts));
            conv1_->to(device, dtype);
            WeightInitializer::Initialize(conv1_, init1_config_);
            InitializeSpectralNorm(*this, "conv1", conv1_->weight, spectral_norm_conv1_, std::nullopt);

            norm1_ = CreateAndRegisterNorm("norm1", config_.channels);

            // ------------------------------------------------
            // Main Path (Conv2)
            // ------------------------------------------------
            torch::nn::Conv2dOptions conv2_opts(config_.channels, config_.channels, config_.kernel_size);
            conv2_opts.stride(1);
            conv2_opts.padding(padding);
            conv2_opts.dilation(config_.dilation);
            conv2_opts.bias(config_.conv2_bias);
            conv2_ = register_module("conv2", torch::nn::Conv2d(conv2_opts));
            conv2_->to(device, dtype);

            WeightInitializer::Initialize(conv2_, init2_config_);
            InitializeSpectralNorm(*this, "conv2", conv2_->weight, spectral_norm_conv2_, init2_config_.full_keys.GetFullKey("mode"));

            if (config_.dropout_rate > 0.0) {
                dropout2d_ = register_module("dropout2d",
                    torch::nn::Dropout2d(torch::nn::Dropout2dOptions(config_.dropout_rate)));
            }

            norm2_ = CreateAndRegisterNorm("norm2", config_.channels);

            // ------------------------------------------------
            // Shortcut Path
            // ------------------------------------------------
            if (needs_downsample) {
                torch::nn::Conv2dOptions ds_opts(in_channels, config_.channels, 1);
                ds_opts.stride(config_.stride);
                ds_opts.padding(0);
                ds_opts.bias(false); // Shortcutは通常Biasなし(直後にAddされるため)
                downsample_conv_ = register_module("ds_conv", torch::nn::Conv2d(ds_opts));
                downsample_conv_->to(device, dtype);
                WeightInitializer::Initialize(downsample_conv_, init_ds_config_);
                InitializeSpectralNorm(*this, "downsample", downsample_conv_->weight, spectral_norm_downsample_, std::nullopt);

                // Shortcut Norm (Conv1x1 -> Norm)
                norm_ds_ = CreateAndRegisterNorm("ds_norm", config_.channels);
            }
        }

        // none は block ごとに一度だけ分岐し、既存の module forward を直接通す。
        // SN ON 時だけ functional conv へ切り替え、OFF の per-conv 分岐を避ける。
        if (!HasSpectralNorm()) {
            return ForwardImpl(input, context, prepared,
                [](torch::nn::Conv2d& conv, const torch::Tensor& value, SpectralNormState&) {
                    return conv->forward(value);
                });
        }
        ANET_PROFILE_SCOPE(spectral_norm);
        return ForwardImpl(input, context, prepared,
            [this](torch::nn::Conv2d& conv, const torch::Tensor& value, SpectralNormState& state) {
                return ForwardSpectralConv2d(*this, conv, value, state);
            });
    }
public:
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("channels", config_.channels);
        cd.Set("kernel_size", config_.kernel_size);
        cd.Set("stride", config_.stride);
        cd.Set("padding", config_.padding);
        cd.Set("dilation", config_.dilation);
        cd.Set("activation", config_.activation);
        cd.Set("activation_mode", config_.activation_mode);
        cd.Set("norm_type", config_.norm_type);
        cd.Set("norm_force_fp32", config_.norm_force_fp32);
        cd.Set("group_norm_groups", config_.group_norm_groups);
        cd.Set("conv1_bias", config_.conv1_bias);
        cd.Set("conv2_bias", config_.conv2_bias);
        cd.Set("droppath_rate", config_.droppath_rate);
        cd.Set("dropout_rate", config_.dropout_rate);
        AppendWeightNormConfig(cd);
        if (conv1_) {
            cd.Set("in_channels", conv1_->options.in_channels());
        }
        return cd;
    }
    std::vector<SpectralNormEntry> GetSpectralNormEntries() const override
    {
        if (!HasSpectralNorm() || !conv1_) return {};
        std::vector<SpectralNormEntry> entries{
            MakeSpectralNormEntry("conv1", conv1_->weight, spectral_norm_conv1_),
            MakeSpectralNormEntry("conv2", conv2_->weight, spectral_norm_conv2_),
        };
        if (downsample_conv_) {
            entries.push_back(MakeSpectralNormEntry(
                "downsample", downsample_conv_->weight, spectral_norm_downsample_));
        }
        return entries;
    }
private:
    template <typename ConvForward>
    torch::Tensor ForwardImpl(torch::Tensor input, const NetworkForwardContext& context, const PreparedModuleChildren<3>* prepared, ConvForward&& forward_conv)
    {
        auto* norm1_call = prepared ? prepared->Get(0) : norm1_.get();
        auto* norm2_call = prepared ? prepared->Get(1) : norm2_.get();
        auto* norm_ds_call = prepared ? prepared->Get(2) : norm_ds_.get();
        if (act_mode_ == ActMode::Pre) {
            // Pre-Activation は Norm -> Act を両枝で共有してから畳み込む。
            ANET_PROFILE_SCOPE(pre_act);
            torch::Tensor pre_act = input;
            if (norm1_) pre_act = norm1_call->Forward(pre_act, context);
            pre_act = Activate(pre_act);

            torch::Tensor residual = input;
            if (downsample_conv_) {
                // 次元が変わる場合は Pre-Act 済みの値から shortcut を射影する。
                residual = forward_conv(downsample_conv_, pre_act, spectral_norm_downsample_);
                if (norm_ds_) residual = norm_ds_call->Forward(residual, context);
            }

            torch::Tensor out = forward_conv(conv1_, pre_act, spectral_norm_conv1_);
            if (norm2_) out = norm2_call->Forward(out, context);
            out = Activate(out);
            if (dropout2d_) out = dropout2d_->forward(out);
            out = forward_conv(conv2_, out, spectral_norm_conv2_);

            // DropPath は残差枝だけを落とし、shortcut/downsample は維持する。
            return DropPath(out, config_.droppath_rate, is_training()) + residual;
        }

        // Post-Activation は Conv -> Norm -> Act の既存順序を維持する。
        ANET_PROFILE_SCOPE(post_act);
        torch::Tensor out = forward_conv(conv1_, input, spectral_norm_conv1_);
        if (norm1_) out = norm1_call->Forward(out, context);
        out = Activate(out);
        if (dropout2d_) out = dropout2d_->forward(out);

        out = forward_conv(conv2_, out, spectral_norm_conv2_);
        if (norm2_) out = norm2_call->Forward(out, context);

        torch::Tensor residual = input;
        if (downsample_conv_) {
            residual = forward_conv(downsample_conv_, residual, spectral_norm_downsample_);
            if (norm_ds_) residual = norm_ds_call->Forward(residual, context);
        }

        // DropPath 後に shortcut を加算し、最後の活性化を適用する。
        out = DropPath(out, config_.droppath_rate, is_training());
        out += residual;
        return Activate(out);
    }
    std::shared_ptr<NetworkModule> CreateAndRegisterNorm(const std::string& name, int64_t channels)
    {
        std::shared_ptr<NetworkModule> mod = nullptr;

        if (config_.norm_type == "batch") {
            mod = std::make_shared<BatchNorm2dModule>(channels, config_.norm_force_fp32);
        } else if (config_.norm_type == "group") {
            mod = std::make_shared<GroupNormModule>(config_.group_norm_groups, channels);
        }

        if (mod) {
            // パラメータ登録のため register_module を経由させる
            register_module(name, mod);
        }
        return mod;
    }
    inline torch::Tensor Activate(const torch::Tensor& x) const
    {
        if (act_type_ == ActType::SiLU) {
            return torch::silu(x);
        }
        return torch::relu(x);
    }
private:
    ResBlockConfig config_;
    WeightInitConfig init1_config_;
    WeightInitConfig init2_config_;
    WeightInitConfig init_ds_config_;
    std::exception_ptr weight_init_failure_;
    SpectralNormState spectral_norm_conv1_;
    SpectralNormState spectral_norm_conv2_;
    SpectralNormState spectral_norm_downsample_;

    ActType act_type_ = ActType::ReLU;
	ActMode act_mode_ = ActMode::Post;

    // Conv2d
    torch::nn::Conv2d conv1_{ nullptr };
    torch::nn::Conv2d conv2_{ nullptr };
    torch::nn::Conv2d downsample_conv_{ nullptr };
    torch::nn::Dropout2d dropout2d_{ nullptr };

    // Normalization Layers
    std::shared_ptr<NetworkModule> norm1_{ nullptr };
    std::shared_ptr<NetworkModule> norm2_{ nullptr };
    std::shared_ptr<NetworkModule> norm_ds_{ nullptr };
};

// ResBlockModuleFactory
class ResBlockModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        ResBlockConfig res;
        WeightInitConfig init1;
        WeightInitConfig init2;
        WeightInitConfig init_ds;
        WeightNormConfig weight_norm;

        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            init1.mode = "he";          // Default: He
            init2.mode = "constant";    // Default: ZeroInit
            init_ds.mode = "he";        // Default: He

            ANET_READ_CONFIG(config_data, res.channels);
            ANET_READ_CONFIG(config_data, res.kernel_size);
            ANET_READ_CONFIG(config_data, res.stride);
            ANET_READ_CONFIG(config_data, res.padding);
            ANET_READ_CONFIG(config_data, res.dilation);
            ANET_READ_CONFIG(config_data, res.conv1_bias);
            ANET_READ_CONFIG(config_data, res.conv2_bias);
            ANET_READ_CONFIG(config_data, res.activation);
            ANET_READ_CONFIG(config_data, res.activation_mode);
            ANET_READ_CONFIG(config_data, res.norm_type);
            ANET_READ_CONFIG(config_data, res.norm_force_fp32);
            ANET_READ_CONFIG(config_data, res.group_norm_groups);
            ANET_READ_CONFIG(config_data, res.droppath_rate);
            ANET_READ_CONFIG(config_data, res.dropout_rate);

            ANET_READ_CONFIG(config_data, init1);

            ANET_READ_CONFIG(config_data, init2);

            ANET_READ_CONFIG(config_data, init_ds);
            ANET_READ_CONFIG(config_data, weight_norm.mode);
            weight_norm.full_keys = GetFullKeys().Extract("weight_norm");
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        const auto mode = ParseWeightNormMode(config.weight_norm.mode, config.weight_norm.full_keys.GetFullKey("mode"));
        ValidateDropRate(config.GetFullKey("res.droppath_rate"), config.res.droppath_rate);
        ValidateDropRate(config.GetFullKey("res.dropout_rate"), config.res.dropout_rate);
        if (config.res.dropout_rate > 0.0 && config.res.norm_type == "batch") {
            LOG::warn_once() << "ResBlock " << config.GetFullKey("res.dropout_rate") << " is enabled with BatchNorm. "
                << "key=" << config.GetFullKey("res.dropout_rate") << " value=" << config.res.dropout_rate
                << " reason=channel dropout can shift BatchNorm statistics"
                << " recommended=use " << config.GetFullKey("res.droppath_rate")
                << " or set " << config.GetFullKey("res.norm_type") << " to group/none.";
        }
        auto rnd = GetSpectralNormRandom(context, mode, config.weight_norm, "ResBlock");
        return std::make_shared<ResBlockModule>(
            config.res, config.init1, config.init2, config.init_ds, config.weight_norm, std::move(rnd));
    }
};


// ======================================================
//  CNBlock Module
// ======================================================

struct CNBlockConfig {
    int channels = 0;
    anet::ConfigFullKeyTable full_keys;
    int kernel_size = 7;
    int ffn_expand_ratio = 4;
    double layerscale_init = 1.0e-6;
    double droppath_rate = 0.0;
    std::string norm_type = "layernorm2d";
    bool norm_force_fp32 = true;
};

class CNBlockModule : public NetworkModule, private SpectralNormModuleBase {
public:
    CNBlockModule(
        const CNBlockConfig& config,
        const WeightInitConfig& init_dw,
        const WeightInitConfig& init_pw1,
        const WeightInitConfig& init_pw2,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
        : SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , config_(config), init_dw_(init_dw), init_pw1_(init_pw1), init_pw2_(init_pw2)
    {
    }

    bool IsConv2dVisualizable() const override { return true; }

    std::unique_ptr<NetworkModuleExecutor> CreateExecutor(
        const NetworkForwardConfig& config, NetworkForwardClock clock) override
    {
        auto prepared = std::make_unique<Prepared>(*this, config, clock);
        return prepared->HasPrepared() ? std::move(prepared) : nullptr;
    }
    torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
    { return RunForward(std::move(input), context, nullptr); }
private:
    class Prepared final : public NetworkModuleExecutor {
    public:
        Prepared(CNBlockModule& owner, const NetworkForwardConfig& config, NetworkForwardClock clock)
            : owner_(owner), children_({owner.norm_.get()}, config, clock) {}
        bool HasPrepared() const { return children_.HasPrepared(); }
        torch::Tensor Forward(torch::Tensor input, const NetworkForwardContext& context) override
        { return owner_.RunForward(std::move(input), context, &children_); }
    private:
        CNBlockModule& owner_;
        const PreparedModuleChildren<1> children_;
    };
private:
    torch::Tensor RunForward(torch::Tensor input, const NetworkForwardContext& context,
        const PreparedModuleChildren<1>* prepared)
    {
        ANET_PROFILE_FUNC();

        if (!dwconv_) {
            ANET_PROFILE_SCOPE(init);

            const auto device = input.device();
            const auto dtype = input.scalar_type();
            const int64_t in_channels = input.size(1);
            if (in_channels != config_.channels) {
                ANET_SYSTEM_ERROR("CNBlock: in_channels(" << in_channels << ") != "
                    << config_.full_keys.GetFullKey("channels") << '(' << config_.channels
                    << "). CNBlock does not change channel count internally; insert a downsample block before it.");
            }

            const int padding = config_.kernel_size / 2;
            const int64_t hidden_channels = static_cast<int64_t>(config_.channels) * config_.ffn_expand_ratio;

            // depthwise の重みはグループごとの入力 1 チャネルで、pointwise は全チャネルを使う。
            ValidateWeightInitialization(init_dw_, dtype,
                {config_.channels, 1, config_.kernel_size, config_.kernel_size}, weight_init_failure_);
            ValidateWeightInitialization(init_pw1_, dtype,
                {hidden_channels, config_.channels, 1, 1}, weight_init_failure_);
            ValidateWeightInitialization(init_pw2_, dtype,
                {config_.channels, hidden_channels, 1, 1}, weight_init_failure_);

            torch::nn::Conv2dOptions dw_opts(config_.channels, config_.channels, config_.kernel_size);
            dw_opts.stride(1);
            dw_opts.padding(padding);
            dw_opts.groups(config_.channels);
            dw_opts.bias(true);
            dwconv_ = register_module("dwconv", torch::nn::Conv2d(dw_opts));
            dwconv_->to(device, dtype);
            WeightInitializer::Initialize(dwconv_, init_dw_);
            InitializeSpectralNorm(*this, "dwconv", dwconv_->weight, spectral_norm_dw_, std::nullopt);

            if (config_.norm_type == "layernorm2d") {
                norm_ = register_module("norm", std::make_shared<LayerNorm2dModule>(
                    config_.channels,
                    1.0e-6,
                    config_.norm_force_fp32));
            } else if (config_.norm_type != "none") {
                ANET_SYSTEM_ERROR("CNBlock: unknown " << config_.full_keys.GetFullKey("norm_type") << "='" << config_.norm_type
                    << "' expected one of: layernorm2d, none");
            }

            pwconv1_ = register_module("pwconv1",
                torch::nn::Conv2d(torch::nn::Conv2dOptions(config_.channels, hidden_channels, 1).bias(true)));
            pwconv1_->to(device, dtype);
            WeightInitializer::Initialize(pwconv1_, init_pw1_);
            InitializeSpectralNorm(*this, "pwconv1", pwconv1_->weight, spectral_norm_pw1_, std::nullopt);

            pwconv2_ = register_module("pwconv2",
                torch::nn::Conv2d(torch::nn::Conv2dOptions(hidden_channels, config_.channels, 1).bias(true)));
            pwconv2_->to(device, dtype);
            WeightInitializer::Initialize(pwconv2_, init_pw2_);
            InitializeSpectralNorm(*this, "pwconv2", pwconv2_->weight, spectral_norm_pw2_, std::nullopt);

            if (config_.layerscale_init > 0.0) {
                gamma_ = register_parameter("gamma",
                    torch::full({ config_.channels }, config_.layerscale_init, input.options()));
            }
        }

        auto* norm_call = prepared ? prepared->Get(0) : norm_.get();
        const auto forward_block = [&]() {
            torch::Tensor residual = input;
            torch::Tensor out = ForwardConv(dwconv_, input, spectral_norm_dw_);
            if (norm_) {
                out = norm_call->Forward(out, context);
            }
            out = ForwardConv(pwconv1_, out, spectral_norm_pw1_);
            out = torch::gelu(out, "none");
            out = ForwardConv(pwconv2_, out, spectral_norm_pw2_);
            if (gamma_.defined()) {
                out = out * gamma_.view({ 1, config_.channels, 1, 1 });
            }
            return DropPath(out, config_.droppath_rate, is_training()) + residual;
        };
        if (!HasSpectralNorm()) return forward_block();
        ANET_PROFILE_SCOPE(spectral_norm);
        return forward_block();
    }
public:
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("channels", config_.channels);
        cd.Set("kernel_size", config_.kernel_size);
        cd.Set("ffn_expand_ratio", config_.ffn_expand_ratio);
        cd.Set("layerscale_init", config_.layerscale_init);
        cd.Set("droppath_rate", config_.droppath_rate);
        cd.Set("norm_type", config_.norm_type);
        cd.Set("norm_force_fp32", config_.norm_force_fp32);
        AppendWeightNormConfig(cd);
        if (dwconv_) {
            cd.Set("in_channels", dwconv_->options.in_channels());
        }
        return cd;
    }
    std::vector<SpectralNormEntry> GetSpectralNormEntries() const override
    {
        if (!HasSpectralNorm() || !dwconv_) return {};
        return {
            MakeSpectralNormEntry("dwconv", dwconv_->weight, spectral_norm_dw_),
            MakeSpectralNormEntry("pwconv1", pwconv1_->weight, spectral_norm_pw1_),
            MakeSpectralNormEntry("pwconv2", pwconv2_->weight, spectral_norm_pw2_),
        };
    }
private:
    torch::Tensor ForwardConv(
        torch::nn::Conv2d& conv, const torch::Tensor& input, SpectralNormState& state)
    {
        if (!HasSpectralNorm()) return conv->forward(input);
        return ForwardSpectralConv2d(*this, conv, input, state);
    }
private:
    CNBlockConfig config_;
    WeightInitConfig init_dw_;
    WeightInitConfig init_pw1_;
    WeightInitConfig init_pw2_;
    std::exception_ptr weight_init_failure_;
    SpectralNormState spectral_norm_dw_;
    SpectralNormState spectral_norm_pw1_;
    SpectralNormState spectral_norm_pw2_;
    torch::nn::Conv2d dwconv_{ nullptr };
    torch::nn::Conv2d pwconv1_{ nullptr };
    torch::nn::Conv2d pwconv2_{ nullptr };
    std::shared_ptr<NetworkModule> norm_{ nullptr };
    torch::Tensor gamma_;
};

class CNBlockModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        CNBlockConfig cn;
        WeightInitConfig init_dw;
        WeightInitConfig init_pw1;
        WeightInitConfig init_pw2;
        WeightNormConfig weight_norm;

        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            init_dw.mode = "trunc_normal";
            init_dw.trunc_std = 0.02;
            init_pw1.mode = "trunc_normal";
            init_pw1.trunc_std = 0.02;
            init_pw2.mode = "trunc_normal";
            init_pw2.trunc_std = 0.02;

            ANET_READ_CONFIG(config_data, cn.channels);
            ANET_READ_CONFIG(config_data, cn.kernel_size);
            ANET_READ_CONFIG(config_data, cn.ffn_expand_ratio);
            ANET_READ_CONFIG(config_data, cn.layerscale_init);
            ANET_READ_CONFIG(config_data, cn.droppath_rate);
            ANET_READ_CONFIG(config_data, cn.norm_type);
            ANET_READ_CONFIG(config_data, cn.norm_force_fp32);

            ANET_READ_CONFIG(config_data, init_dw);

            ANET_READ_CONFIG(config_data, init_pw1);

            ANET_READ_CONFIG(config_data, init_pw2);
            ANET_READ_CONFIG(config_data, weight_norm.mode);
            weight_norm.full_keys = GetFullKeys().Extract("weight_norm");
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        const auto mode = ParseWeightNormMode(config.weight_norm.mode, config.weight_norm.full_keys.GetFullKey("mode"));
        if (config.cn.channels <= 0) {
            ANET_SYSTEM_ERROR("CNBlock: '" << config.GetFullKey("cn.channels") << "' must be strictly positive.");
        }
        if (config.cn.kernel_size <= 0 || config.cn.kernel_size % 2 == 0) {
            ANET_SYSTEM_ERROR("CNBlock: '" << config.GetFullKey("cn.kernel_size")
                << "' must be a positive odd number. value=" << config.cn.kernel_size);
        }
        if (config.cn.ffn_expand_ratio <= 0) {
            ANET_SYSTEM_ERROR("CNBlock: '" << config.GetFullKey("cn.ffn_expand_ratio")
                << "' must be strictly positive. value=" << config.cn.ffn_expand_ratio);
        }
        if (config.cn.norm_type != "layernorm2d" && config.cn.norm_type != "none") {
            ANET_SYSTEM_ERROR("CNBlock: unknown " << config.GetFullKey("cn.norm_type") << "='" << config.cn.norm_type
                << "' expected one of: layernorm2d, none");
        }
        ValidateDropRate(config.GetFullKey("cn.droppath_rate"), config.cn.droppath_rate);
        config.cn.full_keys = config.GetFullKeys().Extract("cn");
        auto rnd = GetSpectralNormRandom(context, mode, config.weight_norm, "CNBlock");
        return std::make_shared<CNBlockModule>(
            config.cn, config.init_dw, config.init_pw1, config.init_pw2,
            config.weight_norm, std::move(rnd));
    }
};


// ======================================================
//  LayerNorm Module
// ======================================================

class LayerNormModule : public NetworkModule {
public:
    LayerNormModule(int64_t normalized_shape, double eps, bool force_fp32 = true)
        : normalized_shape_(normalized_shape), eps_(eps), force_fp32_(force_fp32)
    {
        torch::nn::LayerNormOptions opts({ normalized_shape });
        opts.eps(eps);
        ln_ = register_module("ln", torch::nn::LayerNorm(opts));
    }

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kIgnore; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // Lazy Init for device/dtype transfer
        if (!initialized_) {
            ln_->to(input.device(), force_fp32_ ? torch::kFloat32 : input.scalar_type());
            initialized_ = true;
        }
        if (force_fp32_) {
            anet::Autocast disable_amp(input.device(), false, torch::kFloat32);
            return ln_->forward(input.to(torch::kFloat32));
        }
        return ln_->forward(input);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("normalized_shape", normalized_shape_);
        cd.Set("eps", eps_);
        cd.Set("force_fp32", force_fp32_);
        return cd;
    }
private:
    int64_t normalized_shape_;
    double eps_;
    bool force_fp32_;
    bool initialized_ = false;
    torch::nn::LayerNorm ln_{ nullptr };
};

class LayerNormModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        int normalized_shape = 0;
        double eps = 1.0e-5;
        bool force_fp32 = true;

        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, normalized_shape);
            ANET_READ_CONFIG(config_data, eps);
            ANET_READ_CONFIG(config_data, force_fp32);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        if (config.normalized_shape <= 0) {
            ANET_SYSTEM_ERROR("LayerNormModule: 'normalized_shape' must be strictly positive.");
        }
        return std::make_shared<LayerNormModule>(
            config.normalized_shape,
            config.eps,
            config.force_fp32);
    }
};


// ======================================================
//  SpatialPositionalEmbedding2D Module
// ======================================================

/// @brief CNNの2次元特徴マップに空間位置情報(Positional Embedding)を付与し、
///        Transformer用の1次元シーケンスデータへ変換するブリッジモジュール。
///
/// 【入出力のテンソル形状】
/// - Input : [Batch, Channels, Height, Width]  (CNNの出力)
/// - Output: [Batch, SequenceLength, Channels] (Transformerの入力)
///           ※ SequenceLength = Height * Width
///
/// 【使用上の注意点】
/// 1. 直前の層（通常は 1x1 Conv 等）において、出力チャンネル数(Channels)を
///    後続の TransformerEncoder の `d_model` と完全に一致させておく必要がある。
///    (例: Transformerのd_modelが32なら、直前のConvのout_channelsも32にする)
/// 2. 本モジュールは Lazy Initialization（遅延初期化）を採用しています。
///    初回の順伝播時に入力テンソルの形状から Height, Width, Channels を自動取得し、
///    必要なサイズのパラメータを自己構築するため、Configでの設定値は一切不要。
///
/// 【内部処理】
/// X座標用とY座標用に独立した学習可能なベクトル(Embedding)を保持し、ブロードキャストに
/// よって特徴マップの各ピクセルへ一括加算。その後、空間次元を平坦化(Flatten)し、
/// 軸を入れ替える(Transpose)ことで、Transformerが読めるシーケンス配列を生成する。
class SpatialPositionalEmbedding2DModule : public NetworkModule {
public:
    SpatialPositionalEmbedding2DModule() = default;
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // 初回実行時のLazy Initialization
        if (!initialized_) {
            // 入力: [Batch, d_model(Channels), Height, Width]
            int64_t d_model = input.size(1);
            int64_t height = input.size(2);
            int64_t width = input.size(3);

            // X座標用とY座標用のEmbeddingを独立して学習可能なパラメータとして登録
            y_embed_ = register_parameter("y_embed", torch::randn({ height, d_model }) * 0.02f);
            x_embed_ = register_parameter("x_embed", torch::randn({ width, d_model }) * 0.02f);

            // デバイス同期
            this->to(input.device(), input.scalar_type());
            initialized_ = true;

            LOG::info() << "SpatialPositionalEmbedding2D initialized with Height:" << height
                << " Width:" << width << " d_model:" << d_model;
        }

        // --- 位置情報の加算 ---
        auto y_emb = y_embed_.transpose(0, 1).unsqueeze(0).unsqueeze(-1);
        auto x_emb = x_embed_.transpose(0, 1).unsqueeze(0).unsqueeze(2);
        auto out = input + y_emb + x_emb;

        // --- Transformer用シーケンスへの変形 ---
        // [Batch, C, H, W] -> [Batch, H*W, C]
        return out.flatten(2).transpose(1, 2);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        if (initialized_) {
            cd.Set("height", y_embed_.size(0));
            cd.Set("width", x_embed_.size(0));
            cd.Set("d_model", y_embed_.size(1));
        }
        return cd;
    }
private:
    bool initialized_ = false;
    torch::Tensor y_embed_;
    torch::Tensor x_embed_;
};

class SpatialPositionalEmbedding2DFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override {
        // パラメータ不要のため即座に生成
        return std::make_shared<SpatialPositionalEmbedding2DModule>();
    }
};


// ======================================================
// SpatialEmbedderModule (For 2D Grid + Scalar Input)
// ======================================================

struct HybridSpatialEmbedderConfig {
    int scalar_dim = 0;
    int grid_width = 0;
    int grid_height = 0;
    int num_classes = 0;
};

class HybridSpatialEmbedderModule : public NetworkModule {
public:
    HybridSpatialEmbedderModule(const HybridSpatialEmbedderConfig& config)
        : config_(config)
    {
        ANET_CHECK(config_.scalar_dim >= 0);
        ANET_CHECK(config_.grid_width > 0);
        ANET_CHECK(config_.grid_height > 0);
        ANET_CHECK(config_.num_classes > 0);
    }

    bool HandlesStackAxis() const override { return true; }
    bool IsConv2dVisualizable() const override { return true; }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // Input: (Batch, Stack, Features) or (Batch, Features)
        // Features = scalar_dim + (grid_w * grid_h)

        auto shape = input.sizes().vec();
        const int64_t batch_size = shape[0];
        const int64_t input_feature_dim = shape.back();

        // Stack次元の有無を確認
        // dim=3なら (Batch, Stack, Feat)、dim=2なら (Batch, Feat)
        bool has_stack = (input.dim() == 3);
        int64_t stack_count = has_stack ? shape[1] : 1;

        // 処理のために (TotalBatch, Feat) にFlattenする
        // TotalBatch = Batch * Stack
        torch::Tensor flat_input = input;
        if (has_stack) {
            flat_input = input.reshape({ -1, input_feature_dim });
        }

        // 次元チェック
        const int64_t expected_grid_dim = (int64_t)config_.grid_width * config_.grid_height;
        const int64_t expected_total_dim = ((int64_t)config_.scalar_dim + expected_grid_dim) * stack_count;
        if (input_feature_dim != expected_total_dim) {
            ANET_SYSTEM_ERROR("SpatialEmbedder: Input dimension mismatch. Expected "
                << expected_total_dim << " (Scalar:" << config_.scalar_dim << " + Grid:" << expected_grid_dim << ")"
                << " but got " << input_feature_dim);
        }

        // 1. Split (Scalar / Grid)
        // scalar_part: (N, scalar_dim)
        // grid_part:   (N, grid_dim)
        std::vector<torch::Tensor> parts;
        if (config_.scalar_dim > 0) {
            parts = torch::split(flat_input, { (int64_t)config_.scalar_dim, expected_grid_dim }, /*dim=*/1);
        } else {
            // スカラーがない場合
            parts = { torch::Tensor(), flat_input };
        }
        auto& scalar_part = parts[0];
        auto& grid_part = parts[1];

        // 2. Grid -> One-Hot Image
        // (N, grid_dim) -> (N, H, W)
        auto grid_2d = grid_part.view({ -1, config_.grid_height, config_.grid_width });

        // float(ID) -> long -> one_hot
        // ※ IDが num_classes 以上だとクラッシュするので注意（Env側の保証が必要）
        auto grid_long = grid_2d.to(torch::kLong);
        auto grid_onehot = torch::one_hot(grid_long, config_.num_classes); // (N, H, W, Classes)

        // Permute: (N, H, W, C) -> (N, C, H, W)
        auto grid_img = grid_onehot.permute({ 0, 3, 1, 2 }).to(torch::kFloat32);

        // 3. Scalar -> Broadcast Image
        torch::Tensor scalar_img;
        if (config_.scalar_dim > 0) {
            // (N, scalar_dim) -> (N, scalar_dim, 1, 1) -> (N, scalar_dim, H, W)
            // expandはメモリコピーを行わないView操作なので高速
            scalar_img = scalar_part.view({ -1, config_.scalar_dim, 1, 1 })
                .expand({ -1, config_.scalar_dim, config_.grid_height, config_.grid_width });
        }

        // 4. Concat
        torch::Tensor out_img;
        if (config_.scalar_dim > 0) {
            out_img = torch::cat({ grid_img, scalar_img }, /*dim=*/1);
        } else {
            out_img = grid_img;
        }

        // 5. Stack次元の統合 (Stack as Channel)
        // 現在: (Batch*Stack, TotalChannels, H, W)
        // 目標: (Batch, Stack*TotalChannels, H, W)
        if (has_stack) {
            int64_t total_channels = config_.num_classes + config_.scalar_dim;

            // (B*S, C, H, W) -> (B, S, C, H, W)
            out_img = out_img.view({ batch_size, stack_count, total_channels, config_.grid_height, config_.grid_width });

            // (B, S, C, H, W) -> (B, S*C, H, W)
            out_img = out_img.reshape({ batch_size, stack_count * total_channels, config_.grid_height, config_.grid_width });
        }

        return out_img;
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("scalar_dim", config_.scalar_dim);
        cd.Set("grid_width", config_.grid_width);
        cd.Set("grid_height", config_.grid_height);
        cd.Set("num_classes", config_.num_classes);
        return cd;
    }
private:
    HybridSpatialEmbedderConfig config_;
};


// ======================================================
// SpatialEmbedderModule (Vector to Spatial Image)
// ======================================================

struct SpatialEmbedderConfig {
    int grid_width = 0;
    int grid_height = 0;
};

class SpatialEmbedderModule : public NetworkModule {
public:
    SpatialEmbedderModule(const SpatialEmbedderConfig& config)
        : config_(config)
    {
        ANET_CHECK(config_.grid_width > 0);
        ANET_CHECK(config_.grid_height > 0);
    }

    bool HandlesStackAxis() const override { return true; }
    bool IsConv2dVisualizable() const override { return true; }

    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // Input: (Batch, Features) または FrameStack時 (Batch, Stack, Features)
        auto shape = input.sizes().vec();
        const int64_t batch_size = shape[0];
        const int64_t input_feature_dim = shape.back();

        bool has_stack = (input.dim() == 3);
        int64_t stack_count = has_stack ? shape[1] : 1;

        // 処理のために (TotalBatch, Feat) にFlatten
        torch::Tensor flat_input = has_stack ? input.reshape({ -1, input_feature_dim }) : input;

        // (N, Feat) -> (N, Feat, 1, 1) -> (N, Feat, H, W) へBroadcast
        torch::Tensor out_img = flat_input.view({ -1, input_feature_dim, 1, 1 })
            .expand({ -1, input_feature_dim, config_.grid_height, config_.grid_width });

        // Stack次元の統合 (Stack as Channel)
        if (has_stack) {
            // (B*S, C, H, W) -> (B, S, C, H, W) -> (B, S*C, H, W)
            out_img = out_img.view({ batch_size, stack_count, input_feature_dim, config_.grid_height, config_.grid_width });
            out_img = out_img.reshape({ batch_size, stack_count * input_feature_dim, config_.grid_height, config_.grid_width });
        }

        // float32 キャストして返す
        return out_img.to(torch::kFloat32);
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("grid_width", config_.grid_width);
        cd.Set("grid_height", config_.grid_height);
        return cd;
    }
private:
    SpatialEmbedderConfig config_;
};


// ======================================================
//  TransformerEncoder Module
// ======================================================

torch::Tensor anet::nn::SdpaSelfAttention(const torch::nn::MultiheadAttention& mha, const torch::Tensor& x)
{
    return SdpaSelfAttention(mha, x, mha->in_proj_weight, mha->out_proj->weight);
}

torch::Tensor anet::nn::SdpaSelfAttention(
    const torch::nn::MultiheadAttention& mha,
    const torch::Tensor& x,
    const torch::Tensor& in_proj_weight,
    const torch::Tensor& out_proj_weight, const torch::Tensor& token_mask)
{
    namespace F = torch::nn::functional;

    ANET_CHECK_MSG(x.dim() == 3, "SdpaSelfAttention: input must have shape [B, S, E]. actual_dim=" << x.dim());
    ANET_CHECK_MSG(mha->_qkv_same_embed_dim, "SdpaSelfAttention: separate q/k/v projection is not supported.");
    ANET_CHECK_MSG(!mha->bias_k.defined() && !mha->bias_v.defined(), "SdpaSelfAttention: add_bias_kv is not supported.");
    ANET_CHECK_MSG(mha->in_proj_weight.defined(), "SdpaSelfAttention: in_proj_weight is undefined.");
    ANET_CHECK_MSG(mha->out_proj, "SdpaSelfAttention: out_proj is undefined.");

    const int64_t batch_size = x.size(0);
    const int64_t seq_len = x.size(1);
    const int64_t embed_dim = x.size(2);
    const int64_t expected_embed_dim = in_proj_weight.size(1);
    const int64_t num_heads = mha->options.num_heads();
    const int64_t head_dim = mha->head_dim;

    ANET_CHECK_MSG(embed_dim == expected_embed_dim,
        "SdpaSelfAttention: input embed_dim mismatch. expected=" << expected_embed_dim << " actual=" << embed_dim);
    ANET_CHECK_MSG(in_proj_weight.size(0) == 3 * expected_embed_dim,
        "SdpaSelfAttention: in_proj_weight must have shape [3E, E]. actual=" << in_proj_weight.sizes());
    ANET_CHECK_MSG(num_heads > 0, "SdpaSelfAttention: num_heads must be positive. actual=" << num_heads);
    ANET_CHECK_MSG(head_dim > 0 && embed_dim == num_heads * head_dim,
        "SdpaSelfAttention: invalid head layout. embed_dim=" << embed_dim
        << " num_heads=" << num_heads << " head_dim=" << head_dim);

    // QKVをまとめて射影し、最後の次元を [Q, K, V] に分割する。
    torch::Tensor qkv = F::linear(x, in_proj_weight, mha->in_proj_bias);
    std::vector<torch::Tensor> chunks = qkv.chunk(3, /*dim=*/-1);

    auto to_heads = [&](const torch::Tensor& t) {
        return t.reshape({ batch_size, seq_len, num_heads, head_dim }).transpose(1, 2);
    };

    torch::Tensor q = to_heads(chunks[0]);
    torch::Tensor k = to_heads(chunks[1]);
    torch::Tensor v = to_heads(chunks[2]);

    const double dropout_p = mha->is_training() ? mha->options.dropout() : 0.0;
    torch::Tensor attn = at::scaled_dot_product_attention(
        q, k, v, token_mask.defined() ? std::optional<torch::Tensor>(token_mask.unsqueeze(1).unsqueeze(1))
            : std::nullopt, dropout_p, /*is_causal=*/false);

    attn = attn.transpose(1, 2).reshape({ batch_size, seq_len, embed_dim });
    return F::linear(attn, out_proj_weight, mha->out_proj->bias);
}

/// libtorchの制約（Post-LN固定、[SeqLen, Batch, d_model] 形式の入力）を突破するためカスタムのTransformer層を用意
class CustomTransformerEncoderLayer : public torch::nn::Module, private SpectralNormModuleBase {
public:
    CustomTransformerEncoderLayer(
        int64_t d_model, int64_t nhead, int64_t dim_feedforward,
        bool norm_first, const std::string& activation, bool use_sdpa,
        double hidden_dropout_rate, double attn_dropout_rate, double droppath_rate,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
        : SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , norm_first_(norm_first)
        , use_sdpa_(use_sdpa)
        , droppath_rate_(droppath_rate)
        , use_gelu_(anet::ToLower(activation) == "gelu")
    {
        // Multihead Attention
        torch::nn::MultiheadAttentionOptions mha_opts(d_model, nhead);
        mha_opts.dropout(attn_dropout_rate);
        mha_ = register_module("self_attn", torch::nn::MultiheadAttention(mha_opts));

        // Feed Forward Network (FFN)
        linear1_ = register_module("linear1", torch::nn::Linear(d_model, dim_feedforward));
        linear2_ = register_module("linear2", torch::nn::Linear(dim_feedforward, d_model));

        if (HasSpectralNorm()) {
            const auto qkv = mha_->in_proj_weight.chunk(3, 0);
            InitializeSpectralNorm(*this, "q", qkv[0], spectral_norm_q_, std::nullopt);
            InitializeSpectralNorm(*this, "k", qkv[1], spectral_norm_k_, std::nullopt);
            InitializeSpectralNorm(*this, "v", qkv[2], spectral_norm_v_, std::nullopt);
            InitializeSpectralNorm(*this, "out_proj", mha_->out_proj->weight, spectral_norm_out_, std::nullopt);
            InitializeSpectralNorm(*this, "linear1", linear1_->weight, spectral_norm_linear1_, std::nullopt);
            InitializeSpectralNorm(*this, "linear2", linear2_->weight, spectral_norm_linear2_, std::nullopt);
        }

        // Transformer の hidden_dropout_rate は attention/FFN の要素 dropout。
        if (hidden_dropout_rate > 0.0) {
            dropout_ = register_module("dropout", torch::nn::Dropout(torch::nn::DropoutOptions(hidden_dropout_rate)));
        }

        // Layer Normalizations
        norm1_ = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({ d_model })));
        norm2_ = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({ d_model })));
    }
    torch::Tensor forward(torch::Tensor src, torch::Tensor* attention_entropy, const torch::Tensor& token_mask)
    {
        ANET_PROFILE_FUNC();

        // srcの期待形状: [Batch, SeqLen, d_model]
        torch::Tensor x = src;

        if (norm_first_) {
            // ==========================================
            // Pre-LN：強化学習では推奨（表現力が僅かに落ちるが学習が極めて安定。現代のデファクトスタンダード）
            // ==========================================

            // --- Attention Block ---
            ANET_PROFILE_SCOPE(attn_norm);
            torch::Tensor x_norm = norm1_->forward(x);

            if (attention_entropy) *attention_entropy = MeasureAttentionEntropy(x_norm, token_mask);
            ANET_PROFILE_SCOPE_NEXT(self_attn);
            torch::Tensor attn_out;
            if (token_mask.defined()) {
                attn_out = ForwardMaskedAttention(x_norm, token_mask);
            } else if (use_sdpa_) {
                attn_out = ForwardAttention(x_norm);
            } else {
                // libtorchのMHAは [SeqLen, Batch, d_model] 形式なので旧経路だけ転置する。
                torch::Tensor x_norm_t = x_norm.transpose(0, 1);
                attn_out = std::get<0>(mha_->forward(x_norm_t, x_norm_t, x_norm_t)).transpose(0, 1);
            }

            ANET_PROFILE_SCOPE_NEXT(attn_residual);
            attn_out = ApplyDropout(attn_out);
            x = x + DropPath(attn_out, droppath_rate_, is_training());

            // --- FFN Block ---
            ANET_PROFILE_SCOPE_NEXT(ffn_norm);
            x_norm = norm2_->forward(x);
            ANET_PROFILE_SCOPE_NEXT(ffn_linear1);
            torch::Tensor ffn_out = ForwardLinear(linear1_, x_norm, spectral_norm_linear1_);
            ANET_PROFILE_SCOPE_NEXT(ffn_activation);
            ffn_out = use_gelu_ ? torch::gelu(ffn_out) : torch::relu(ffn_out);
            ffn_out = ApplyDropout(ffn_out);
            ANET_PROFILE_SCOPE_NEXT(ffn_linear2);
            ffn_out = ForwardLinear(linear2_, ffn_out, spectral_norm_linear2_);

            // Skip Connection (Add)
            ANET_PROFILE_SCOPE_NEXT(ffn_residual);
            ffn_out = ApplyDropout(ffn_out);
            x = x + DropPath(ffn_out, droppath_rate_, is_training());
        } else {
            // ==========================================
            // Post-LN：オリジナルTransformer相当（最終的な性能は高いが不安定）
            // ==========================================

            if (attention_entropy) *attention_entropy = MeasureAttentionEntropy(x, token_mask);
            ANET_PROFILE_SCOPE(self_attn);
            torch::Tensor attn_out;
            if (token_mask.defined()) {
                attn_out = ForwardMaskedAttention(x, token_mask);
            } else if (use_sdpa_) {
                attn_out = ForwardAttention(x);
            } else {
                // libtorchのMHAは [SeqLen, Batch, d_model] 形式なので旧経路だけ転置する。
                torch::Tensor x_t = x.transpose(0, 1);
                attn_out = std::get<0>(mha_->forward(x_t, x_t, x_t)).transpose(0, 1);
            }
            ANET_PROFILE_SCOPE_NEXT(attn_residual_norm);
            attn_out = ApplyDropout(attn_out);
            x = norm1_->forward(x + DropPath(attn_out, droppath_rate_, is_training()));

            ANET_PROFILE_SCOPE_NEXT(ffn_linear1);
            torch::Tensor ffn_out = ForwardLinear(linear1_, x, spectral_norm_linear1_);
            ANET_PROFILE_SCOPE_NEXT(ffn_activation);
            ffn_out = use_gelu_ ? torch::gelu(ffn_out) : torch::relu(ffn_out);
            ffn_out = ApplyDropout(ffn_out);
            ANET_PROFILE_SCOPE_NEXT(ffn_linear2);
            ffn_out = ForwardLinear(linear2_, ffn_out, spectral_norm_linear2_);
            ANET_PROFILE_SCOPE_NEXT(ffn_residual_norm);
            ffn_out = ApplyDropout(ffn_out);
            x = norm2_->forward(x + DropPath(ffn_out, droppath_rate_, is_training()));
        }

        return x;
    }
    std::vector<SpectralNormEntry> GetSpectralNormEntries() const
    {
        if (!HasSpectralNorm()) return {};
        const auto qkv = mha_->in_proj_weight.chunk(3, 0);
        return {
            MakeSpectralNormEntry("q", qkv[0], spectral_norm_q_),
            MakeSpectralNormEntry("k", qkv[1], spectral_norm_k_),
            MakeSpectralNormEntry("v", qkv[2], spectral_norm_v_),
            MakeSpectralNormEntry("out_proj", mha_->out_proj->weight, spectral_norm_out_),
            MakeSpectralNormEntry("linear1", linear1_->weight, spectral_norm_linear1_),
            MakeSpectralNormEntry("linear2", linear2_->weight, spectral_norm_linear2_),
        };
    }
private:
    torch::Tensor MeasureAttentionEntropy(const torch::Tensor& input, const torch::Tensor& token_mask)
    {
        ANET_PROFILE_FUNC();

        // SNの反復と学習用bufferを更新せず、実効Q/Kだけを診断へ渡す。
        torch::NoGradGuard no_grad;
        anet::Autocast disable_amp(input.device(), false, torch::kFloat32);
        const int64_t embed = mha_->options.embed_dim();
        auto weight = mha_->in_proj_weight.narrow(0, 0, 2 * embed);
        if (HasSpectralNorm()) {
            const auto qkv = mha_->in_proj_weight.chunk(3, 0);
            weight = torch::cat({ MakeEffectiveWeight(*this, qkv[0], spectral_norm_q_),
                MakeEffectiveWeight(*this, qkv[1], spectral_norm_k_) }, 0);
        }
        const auto bias = mha_->in_proj_bias.defined() ? mha_->in_proj_bias.narrow(0, 0, 2 * embed) : torch::Tensor();
        return anet::ComputeAttentionEntropy(input, weight, bias, mha_->options.num_heads(), token_mask);
    }

    torch::Tensor ForwardMaskedAttention(const torch::Tensor& input, const torch::Tensor& mask)
    {
        ANET_PROFILE_FUNC();
        // 全空行だけは softmax の分母を確保し、射影の bias ごと残差に足す前に消す。
        const auto empty = mask.any(1, true).logical_not();
        const auto valid = mask.logical_or(empty);
        torch::Tensor output;
        if (use_sdpa_) {
            output = ForwardAttention(input, valid);
        } else {
            // MHA の padding mask は真が除外。AMP 下でもこの呼び出しだけ FP32 にする。
            anet::Autocast disable_amp(input.device(), false, torch::kFloat32);
            const auto x = input.to(torch::kFloat32).transpose(0, 1);
            output = std::get<0>(mha_->forward(x, x, x, valid.logical_not())).transpose(0, 1);
        }
        return output.masked_fill(empty.unsqueeze(-1), 0);
    }

    torch::Tensor ForwardAttention(const torch::Tensor& input, const torch::Tensor& token_mask = {})
    {
        if (!HasSpectralNorm()) return anet::nn::SdpaSelfAttention(mha_, input,
            mha_->in_proj_weight, mha_->out_proj->weight, token_mask);
        const auto qkv = mha_->in_proj_weight.chunk(3, 0);
        const auto in_weight = torch::cat({
            MakeEffectiveWeight(*this, qkv[0], spectral_norm_q_),
            MakeEffectiveWeight(*this, qkv[1], spectral_norm_k_),
            MakeEffectiveWeight(*this, qkv[2], spectral_norm_v_) }, 0);
        const auto out_weight = MakeEffectiveWeight(*this, mha_->out_proj->weight, spectral_norm_out_);
        return anet::nn::SdpaSelfAttention(mha_, input, in_weight, out_weight, token_mask);
    }

    torch::Tensor ForwardLinear(
        torch::nn::Linear& linear, const torch::Tensor& input, SpectralNormState& state)
    {
        if (!HasSpectralNorm()) return linear->forward(input);
        return ForwardSpectralLinear(*this, linear, input, state);
    }

    torch::Tensor ApplyDropout(torch::Tensor x)
    {
        if (dropout_) {
            return dropout_->forward(x);
        }
        return x;
    }
private:
    const bool norm_first_;
    const bool use_sdpa_;
    bool use_gelu_;
    const double droppath_rate_;
    SpectralNormState spectral_norm_q_;
    SpectralNormState spectral_norm_k_;
    SpectralNormState spectral_norm_v_;
    SpectralNormState spectral_norm_out_;
    SpectralNormState spectral_norm_linear1_;
    SpectralNormState spectral_norm_linear2_;
    torch::nn::MultiheadAttention mha_{ nullptr };
    torch::nn::Linear linear1_{ nullptr };
    torch::nn::Linear linear2_{ nullptr };
    torch::nn::LayerNorm norm1_{ nullptr };
    torch::nn::LayerNorm norm2_{ nullptr };
    torch::nn::Dropout dropout_{ nullptr };
};

struct TransformerConfig {
    int d_model = 32;
    int nhead = 4;
    int num_layers = 2;
    int dim_feedforward = 128;
    bool norm_first = true;             ///< Pre-LN default
    bool use_sdpa = true;               ///< SDPA/FlashAttention経路を使う
    std::string activation = "gelu";    ///< relu / gelu
    double hidden_dropout_rate = 0.0;    ///< hidden activations/residual branch の要素 dropout 確率
    double attn_dropout_rate = 0.0;      ///< attention weights dropout 確率
    double droppath_rate = 0.0;          ///< residual branch の Stochastic Depth 確率
};

// --- TransformerEncoderModule 本体 ---
class TransformerEncoderModule : public NetworkModule, private SpectralNormModuleBase {
public:
    TransformerEncoderModule(
        const TransformerConfig& config,
        const WeightNormConfig& weight_norm_config,
        std::shared_ptr<anet::RandomGenerator> spectral_norm_rnd)
        : SpectralNormModuleBase(weight_norm_config, std::move(spectral_norm_rnd))
        , config_(config)
    {
        ANET_CHECK_MSG(config_.d_model % config_.nhead == 0, "TransformerEncoder: d_model must be divisible by nhead.");

        // カスタムレイヤーをループで生成・登録
        for (int i = 0; i < config_.num_layers; ++i) {
            auto layer = std::make_shared<CustomTransformerEncoderLayer>(
                config_.d_model, config_.nhead, config_.dim_feedforward,
                config_.norm_first, config_.activation, config_.use_sdpa,
                config_.hidden_dropout_rate, config_.attn_dropout_rate, config_.droppath_rate,
                GetWeightNormConfig(), GetSpectralNormRandom()
            );
            layers_.push_back(register_module("layer_" + std::to_string(i), layer));
        }

        // Pre-LNの場合、ネットワークの最後を締める正規化
        if (config_.norm_first) {
            torch::nn::LayerNormOptions ln_opts({ config_.d_model });
            norm_ = register_module("norm", torch::nn::LayerNorm(ln_opts));
        }
    }

    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kApply; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        if (!initialized_) {
            ANET_PROFILE_SCOPE(init);

            // 初回の形状チェック
            int64_t input_dim = input.size(2); // [B, SeqLen, d_model]
            if (input_dim != config_.d_model) {
                ANET_SYSTEM_ERROR("TransformerEncoder: Dimension mismatch! "
                    << "Configured d_model is " << config_.d_model << ", but received input with dimension " << input_dim << ". "
                    << "Please check the 'out_channels' of the preceding layer.");
            }
            this->to(input.device(), input.scalar_type());
            initialized_ = true;
        }

        torch::Tensor out = input;
        const bool capture_entropy = context.WantsCapture(kTransformerEncoderAttentionEntropyCaptureKey);
        std::vector<torch::Tensor> entropy;
        if (capture_entropy) entropy.reserve(layers_.size());

        {
            ANET_PROFILE_SCOPE(layers);

            if (!HasSpectralNorm()) {
                // OFF時は既存のlayer forwardだけを通し、SN計測rangeを作らない。
                for (auto& layer : layers_) {
                    torch::Tensor value;
                    out = layer->forward(out, capture_entropy ? &value : nullptr, context.GetTokenMask());
                    if (capture_entropy) entropy.push_back(std::move(value));
                }
            } else {
                // 全layerのSN経路を、encoderとして意味のある単一範囲で測定する。
                ANET_PROFILE_SCOPE(spectral_norm);
                for (auto& layer : layers_) {
                    torch::Tensor value;
                    out = layer->forward(out, capture_entropy ? &value : nullptr, context.GetTokenMask());
                    if (capture_entropy) entropy.push_back(std::move(value));
                }
            }
        }

        // 最終正規化
        if (norm_) {
            ANET_PROFILE_SCOPE(final_norm);
            out = norm_->forward(out);
        }

        // 層数長のFP32 Tensorだけを持ち帰り、確率行列は各層で解放する。
        if (capture_entropy) context.AddCapture(kTransformerEncoderAttentionEntropyCaptureKey, torch::stack(entropy));
        return out;
    }

    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("d_model", config_.d_model);
        cd.Set("nhead", config_.nhead);
        cd.Set("num_layers", config_.num_layers);
        cd.Set("dim_feedforward", config_.dim_feedforward);
        cd.Set("norm_first", config_.norm_first);
        cd.Set("use_sdpa", config_.use_sdpa);
        cd.Set("activation", config_.activation);
        cd.Set("hidden_dropout_rate", config_.hidden_dropout_rate);
        cd.Set("attn_dropout_rate", config_.attn_dropout_rate);
        cd.Set("droppath_rate", config_.droppath_rate);
        AppendWeightNormConfig(cd);
        return cd;
    }
    std::vector<SpectralNormEntry> GetSpectralNormEntries() const override
    {
        std::vector<SpectralNormEntry> entries;
        for (size_t i = 0; i < layers_.size(); ++i) {
            for (auto entry : layers_[i]->GetSpectralNormEntries()) {
                entry.name = "layer_" + std::to_string(i) + "." + entry.name;
                entries.push_back(std::move(entry));
            }
        }
        return entries;
    }
private:
    TransformerConfig config_;
    bool initialized_ = false;
    std::vector<std::shared_ptr<CustomTransformerEncoderLayer>> layers_;
    torch::nn::LayerNorm norm_{ nullptr };
};

class TransformerEncoderModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        TransformerConfig tf;
        WeightNormConfig weight_norm;
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, tf.d_model);
            ANET_READ_CONFIG(config_data, tf.nhead);
            ANET_READ_CONFIG(config_data, tf.num_layers);
            ANET_READ_CONFIG(config_data, tf.dim_feedforward);
            ANET_READ_CONFIG(config_data, tf.norm_first);
            ANET_READ_CONFIG(config_data, tf.use_sdpa);
            ANET_READ_CONFIG(config_data, tf.activation);
            ANET_READ_CONFIG(config_data, tf.hidden_dropout_rate);
            ANET_READ_CONFIG(config_data, tf.attn_dropout_rate);
            ANET_READ_CONFIG(config_data, tf.droppath_rate);
            ANET_READ_CONFIG(config_data, weight_norm.mode);
            weight_norm.full_keys = GetFullKeys().Extract("weight_norm");
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        const auto mode = ParseWeightNormMode(config.weight_norm.mode, config.weight_norm.full_keys.GetFullKey("mode"));
        ValidateDropRate(config.GetFullKey("tf.hidden_dropout_rate"), config.tf.hidden_dropout_rate);
        ValidateDropRate(config.GetFullKey("tf.attn_dropout_rate"), config.tf.attn_dropout_rate);
        ValidateDropRate(config.GetFullKey("tf.droppath_rate"), config.tf.droppath_rate);
        if (mode != WeightNormMode::kNone && !config.tf.use_sdpa) {
            ANET_SYSTEM_ERROR("Invalid TransformerEncoder config: " << config.GetFullKey("weight_norm.mode")
                << '=' << config.weight_norm.mode << " requires " << config.GetFullKey("tf.use_sdpa") << "=true.");
        }
        auto rnd = GetSpectralNormRandom(context, mode, config.weight_norm, "TransformerEncoder");
        return std::make_shared<TransformerEncoderModule>(
            config.tf, config.weight_norm, std::move(rnd));
    }
};


// ======================================================
//  Global Average Pooling 1D Module (GAP1D)
// ======================================================

class GlobalAveragePooling1DModule : public NetworkModule {
public:
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kPool; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();
        const auto& mask = context.GetTokenMask();
        if (mask.defined()) {
            // 全空行は分母を 1 にして零ベクトルのまま返す。
            return input.masked_fill(mask.logical_not().unsqueeze(-1), 0).sum(1) / mask.sum(1, true).clamp_min(1);
        }
        // [Batch, SeqLen, d_model] の SeqLen (dim=1) を平均して潰す
        return input.mean(/*dim=*/1);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("dim", 1);
        cd.Set("op", "mean");
        return cd;
    }
};

class GlobalAveragePooling1DFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<GlobalAveragePooling1DModule>();
    }
};


// ======================================================
//  Global Average Pooling 2D Module (GAP2D)
// ======================================================

class GlobalAveragePooling2DModule : public NetworkModule {
public:
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();
        // [Batch, Channel, Height, Width] の空間次元を平均して潰す
        return input.mean(/*dims=*/{ 2, 3 }, /*keepdim=*/false);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("dims", "[2, 3]");
        cd.Set("op", "mean");
        return cd;
    }
};

class GlobalAveragePooling2DFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<GlobalAveragePooling2DModule>();
    }
};


// ======================================================
//  Max Pooling 2D Module
// ======================================================

class MaxPool2dModule : public NetworkModule {
public:
    MaxPool2dModule(int64_t kernel_size, int64_t stride, int64_t padding, int64_t dilation, bool ceil_mode)
        : kernel_size_(kernel_size)
        , stride_(stride)
        , padding_(padding)
        , dilation_(dilation)
        , ceil_mode_(ceil_mode)
        , pool_(torch::nn::MaxPool2dOptions(kernel_size)
            .stride(stride)
            .padding(padding)
            .dilation(dilation)
            .ceil_mode(ceil_mode))
    {
        register_module("maxpool2d", pool_);
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();
        return pool_->forward(input);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("kernel_size", kernel_size_);
        cd.Set("stride", stride_);
        cd.Set("padding", padding_);
        cd.Set("dilation", dilation_);
        cd.Set("ceil_mode", ceil_mode_);
        return cd;
    }
private:
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
    bool ceil_mode_;
    torch::nn::MaxPool2d pool_{ nullptr };
};

class MaxPool2dFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        struct {
            int kernel_size = 3;
            int stride = 2;
            int padding = 1;
            int dilation = 1;
            bool ceil_mode = false;
        } pool;
        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, pool.kernel_size);
            ANET_READ_CONFIG(config_data, pool.stride);
            ANET_READ_CONFIG(config_data, pool.padding);
            ANET_READ_CONFIG(config_data, pool.dilation);
            ANET_READ_CONFIG(config_data, pool.ceil_mode);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        if (config.pool.kernel_size <= 0) {
            ANET_SYSTEM_ERROR("MaxPool2dModule: " << config.GetFullKey("pool.kernel_size") << " must be positive. actual=" << config.pool.kernel_size);
        }
        if (config.pool.stride <= 0) {
            ANET_SYSTEM_ERROR("MaxPool2dModule: " << config.GetFullKey("pool.stride") << " must be positive. actual=" << config.pool.stride);
        }
        if (config.pool.padding < 0) {
            ANET_SYSTEM_ERROR("MaxPool2dModule: " << config.GetFullKey("pool.padding") << " must be non-negative. actual=" << config.pool.padding);
        }
        if (config.pool.dilation <= 0) {
            ANET_SYSTEM_ERROR("MaxPool2dModule: " << config.GetFullKey("pool.dilation") << " must be positive. actual=" << config.pool.dilation);
        }
        return std::make_shared<MaxPool2dModule>(
            config.pool.kernel_size,
            config.pool.stride,
            config.pool.padding,
            config.pool.dilation,
            config.pool.ceil_mode);
    }
};


// ======================================================
//  CLS Token Append Module
// ======================================================

class ClsTokenAppendModule : public NetworkModule {
public:
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kPrepend; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        int64_t batch_size = input.size(0);
        int64_t d_model = input.size(2);

        if (!initialized_) {
            // ダミートークンを初期化
            cls_token_ = register_parameter("cls_token", torch::randn({ 1, 1, d_model }) * 0.02f);
            this->to(input.device(), input.scalar_type());
            initialized_ = true;
        }

        // [1, 1, d_model] -> [Batch, 1, d_model] に拡張
        auto cls_expanded = cls_token_.expand({ batch_size, -1, -1 });

        // 先頭にくっつけて出力: [Batch, 1 + SeqLen, d_model]
        return torch::cat({ cls_expanded, input }, /*dim=*/1);
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        if (initialized_) {
            cd.Set("d_model", cls_token_.size(2));
        }
        cd.Set("append_dim", 1);
        return cd;
    }
private:
    bool initialized_ = false;
    torch::Tensor cls_token_;
};

class ClsTokenAppendFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<ClsTokenAppendModule>();
    }
};


// ======================================================
//  CLS Token Extract Module
// ======================================================

class ClsTokenExtractModule : public NetworkModule {
public:
    TokenMaskRule GetTokenMaskHandling() const override { return TokenMaskHandling::kPool; }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // [Batch, 1 + SeqLen, d_model] の 0番目 (先頭) を抽出する
        auto first = input.select(1, 0);
        const auto& mask = context.GetTokenMask();
        return mask.defined() ? first.masked_fill(mask.select(1, 0).logical_not().unsqueeze(-1), 0) : first;
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("dim", 1);
        cd.Set("index", 0);
        return cd;
    }
};

class ClsTokenExtractFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<ClsTokenExtractModule>();
    }
};


// ======================================================
//  NetworkModuleFactory
// ======================================================

struct LinearConfig {
    int out_features = 128;
    bool bias = true;
};

struct ConvConfig {
    int out_channels = 128;
    int kernel_size = 3;
    int stride = 1;
    int padding = 0;
    int dilation = 1;
};

struct PermuteConfig {
    std::vector<int64_t> dims;
};

struct ReshapeConfig {
    std::vector<int64_t> dims;
};

struct CosineEmbeddingConfig {
    int64_t num_basis = 64;
};

class LinearModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        LinearConfig linear;
        WeightInitConfig init;
        WeightNormConfig weight_norm;

        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, linear.out_features);
            ANET_READ_CONFIG(config_data, linear.bias);
            ANET_READ_CONFIG(config_data, init);
            ANET_READ_CONFIG(config_data, weight_norm.mode);
            weight_norm.full_keys = GetFullKeys().Extract("weight_norm");
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        const auto mode = ParseWeightNormMode(config.weight_norm.mode, config.weight_norm.full_keys.GetFullKey("mode"));
        auto rnd = GetSpectralNormRandom(context, mode, config.weight_norm, "Linear");
        return std::make_shared<LinearModule>(
            config.linear.out_features, config.linear.bias, config.init, config.weight_norm, std::move(rnd), config_data);
    }
};

class Conv1dModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        ConvConfig conv;
        WeightInitConfig init;
        WeightNormConfig weight_norm;

        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
            init.mode = "he"; // Default: He
            ANET_READ_CONFIG(config_data, conv.out_channels);
            ANET_READ_CONFIG(config_data, conv.kernel_size);
            ANET_READ_CONFIG(config_data, conv.stride);
            ANET_READ_CONFIG(config_data, conv.padding);
            ANET_READ_CONFIG(config_data, conv.dilation);
            ANET_READ_CONFIG(config_data, init);
            ANET_READ_CONFIG(config_data, weight_norm.mode);
            weight_norm.full_keys = GetFullKeys().Extract("weight_norm");
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        const auto mode = ParseWeightNormMode(config.weight_norm.mode, config.weight_norm.full_keys.GetFullKey("mode"));
        auto rnd = GetSpectralNormRandom(context, mode, config.weight_norm, "Conv1d");
        return std::make_shared<Conv1dModule>(
            config.conv.out_channels, config.conv.kernel_size, config.conv.stride, config.conv.padding,
            config.conv.dilation, config.init, config.weight_norm, std::move(rnd));
    }
};

class Conv2dModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        ConvConfig conv;
        WeightInitConfig init;
        WeightNormConfig weight_norm;

        Config(const anet::ConfigData& config_data) : anet::Config("")
        {
			init.mode = "he"; // Default: He
            ANET_READ_CONFIG(config_data, conv.out_channels);
            ANET_READ_CONFIG(config_data, conv.kernel_size);
            ANET_READ_CONFIG(config_data, conv.stride);
            ANET_READ_CONFIG(config_data, conv.padding);
            ANET_READ_CONFIG(config_data, conv.dilation);
            ANET_READ_CONFIG(config_data, init);
            ANET_READ_CONFIG(config_data, weight_norm.mode);
            weight_norm.full_keys = GetFullKeys().Extract("weight_norm");
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        const auto mode = ParseWeightNormMode(config.weight_norm.mode, config.weight_norm.full_keys.GetFullKey("mode"));
        auto rnd = GetSpectralNormRandom(context, mode, config.weight_norm, "Conv2d");
        return std::make_shared<Conv2dModule>(
            config.conv.out_channels, config.conv.kernel_size, config.conv.stride, config.conv.padding,
            config.conv.dilation, config.init, config.weight_norm, std::move(rnd));
    }
};

class SliceModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& data, const ModuleContext& context) const override
    {
        std::string description = "branch=" + context.branch_name;
        // 欠落と空文字を区別し、値を与えた設定キーを診断に残す。
        const auto read = [&](const std::string& key) {
            description += " " + data.GetFullKey(key) + "=";
            if (!data.Has(key)) {
                ANET_SYSTEM_ERROR(description << "<missing> required integer");
            }
            const auto value = data.Get(key);
            description += "'" + value + "'";
            int64_t number = 0;
            const auto end = value.data() + value.size();
            // from_chars が扱わない正符号だけを外し、二重符号と未消費の文字を拒否する。
            // 共通の数値読み取りはカンマを除去するが、Slice では数字の途中のカンマも不正。
            const bool plus = value.starts_with('+');
            const auto result = std::from_chars(value.data() + plus, end, number);
            if (result.ec != std::errc{} || result.ptr != end || (plus && value[1] == '-')) {
                ANET_SYSTEM_ERROR(description << " expected signed 64-bit integer");
            }
            return number;
        };
        const auto dim = read("slice.dim");
        const auto start = read("slice.start");
        const auto length = read("slice.length");
        return std::make_shared<SliceModule>(dim, start, length, std::move(description));
    }
};

class PermuteModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        PermuteConfig permute;
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, permute.dims);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        if (config.permute.dims.empty()) {
            ANET_SYSTEM_ERROR("PermuteModule: 'dims' is empty.");
        }
        return std::make_shared<PermuteModule>(config.permute.dims);
    }
};

class ReshapeModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        ReshapeConfig reshape;
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, reshape.dims);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        if (config.reshape.dims.empty()) {
            ANET_SYSTEM_ERROR("ReshapeModule: 'dims' is empty.");
        }
        return std::make_shared<ReshapeModule>(config.reshape.dims);
    }
};

class CosineEmbeddingModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        CosineEmbeddingConfig cos;
        explicit Config(const anet::ConfigData& config_data)
            : anet::Config("")
        {
            ANET_READ_CONFIG(config_data, cos.num_basis);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(
        const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        (void)context;
        Config config(config_data);
        if (config.cos.num_basis <= 0) {
            ANET_SYSTEM_ERROR(
                "Invalid CosineEmbedding config: key=" << config.GetFullKey("cos.num_basis") << " value=" << config.cos.num_basis
                << " expected=>0.");
        }
        return std::make_shared<CosineEmbeddingModule>(config.cos.num_basis);
    }
};

class StackMergeModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<StackMergeModule>();
    }
};

class HybridSpatialEmbedderModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        HybridSpatialEmbedderConfig embed;
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, embed.scalar_dim);
            ANET_READ_CONFIG(config_data, embed.grid_width);
            ANET_READ_CONFIG(config_data, embed.grid_height);
            ANET_READ_CONFIG(config_data, embed.num_classes);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        return std::make_shared<HybridSpatialEmbedderModule>(config.embed);
    }
};
class SpatialEmbedderModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        SpatialEmbedderConfig embed;
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, embed.grid_width);
            ANET_READ_CONFIG(config_data, embed.grid_height);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        Config config(config_data);
        return std::make_shared<SpatialEmbedderModule>(config.embed);
    }
};

class FlattenModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<FlattenModule>();
    }
};

class ReLUModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& context) const override
    {
        return std::make_shared<ReLUModule>();
    }
};
class GELUModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        /// none:標準正規分布の累積分布関数（厳密解、デフォルト）
		/// tanh: 計算コストが抑えられた近似関数
        std::string approximate = "none";
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, approximate);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& ctx) const override {
        Config config(config_data);
        return std::make_shared<GELUModule>(config.approximate);
    }
};

class SiLUModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& ctx) const override {
        return std::make_shared<SiLUModule>();
    }
};

class TanhModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& ctx) const override {
        return std::make_shared<TanhModule>();
    }
};

class MishModuleFactory final : public NetworkModuleFactory {
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& ctx) const override {
        return std::make_shared<MishModule>();
    }
};

// --- LeakyReLU Factory ---
class LeakyReLUModuleFactory final : public NetworkModuleFactory {
private:
    struct Config : anet::Config {
        /// 負の領域(x < 0)における直線の傾き係数。 例: 0.01 (default) の場合、負の値は 0.01倍 されて出力される
        double negative_slope = 0.01;
        Config(const anet::ConfigData& config_data) : anet::Config("") {
            ANET_READ_CONFIG(config_data, negative_slope);
        }
    };
public:
    std::shared_ptr<NetworkModule> CreateModule(const anet::ConfigData& config_data, const ModuleContext& ctx) const override {
        Config config(config_data);
        return std::make_shared<LeakyReLUModule>(config.negative_slope);
    }
};

void anet::nn::InitNN()
{
    static const auto failure = anet::rl::detail::CaptureRegistrationFailure([] {
        auto& repo = NetworkModuleRepository::Instance();

        // 基本モジュール登録
        repo.Register("Flatten", std::make_shared<FlattenModuleFactory>());
        repo.Register("Slice", std::make_shared<SliceModuleFactory>());
        repo.Register("Permute", std::make_shared<PermuteModuleFactory>());
        repo.Register("Reshape", std::make_shared<ReshapeModuleFactory>());
        repo.Register("StackMerge", std::make_shared<StackMergeModuleFactory>());
        repo.Register("Dropout", std::make_shared<DropoutModuleFactory>());

        // 活性化関数モジュール登録
        repo.Register("ReLU", std::make_shared<ReLUModuleFactory>());
        repo.Register("GELU", std::make_shared<GELUModuleFactory>());
        repo.Register("SiLU", std::make_shared<SiLUModuleFactory>());
        repo.Register("Mish", std::make_shared<MishModuleFactory>());
        repo.Register("Tanh", std::make_shared<TanhModuleFactory>());
        repo.Register("LeakyReLU", std::make_shared<LeakyReLUModuleFactory>());

        // 正規化・Pooling登録
        repo.Register("GroupNorm", std::make_shared<GroupNormModuleFactory>());
        repo.Register("LayerNorm", std::make_shared<LayerNormModuleFactory>());
        repo.Register("LayerNorm2d", std::make_shared<LayerNorm2dModuleFactory>());
        repo.Register("BatchNorm2d", std::make_shared<BatchNorm2dModuleFactory>());
        repo.Register("GAP1D", std::make_shared<GlobalAveragePooling1DFactory>());
        repo.Register("GAP2D", std::make_shared<GlobalAveragePooling2DFactory>());
        repo.Register("MaxPool2d", std::make_shared<MaxPool2dFactory>());

        // データ加工系モジュール登録
        repo.Register("HybridSpatialEmbedder", std::make_shared<HybridSpatialEmbedderModuleFactory>());
        repo.Register("SpatialEmbedder", std::make_shared<SpatialEmbedderModuleFactory>());
        repo.Register("SpatialPositionalEmbedding2D", std::make_shared<SpatialPositionalEmbedding2DFactory>());
        repo.Register("Embedding", std::make_shared<EmbeddingModuleFactory>());
        repo.Register("CosineEmbedding", std::make_shared<CosineEmbeddingModuleFactory>());

        // レイヤー系モジュール登録
        repo.Register("Linear", std::make_shared<LinearModuleFactory>());
        repo.Register("Conv1d", std::make_shared<Conv1dModuleFactory>());
        repo.Register("Conv2d", std::make_shared<Conv2dModuleFactory>());
        repo.Register("ResBlock", std::make_shared<ResBlockModuleFactory>());
        repo.Register("CNBlock", std::make_shared<CNBlockModuleFactory>());
        repo.Register("TransformerEncoder", std::make_shared<TransformerEncoderModuleFactory>());

        // Tokenモジュール登録
        repo.Register("ClsAppend", std::make_shared<ClsTokenAppendFactory>());
        repo.Register("ClsExtract", std::make_shared<ClsTokenExtractFactory>());

        //RegisterNetworkModuleFactory<Module>("Linear");
    });
    if (failure) std::rethrow_exception(failure);
}
