// nn_impl.cpp

#include "nn_impl.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <sstream>
#include <regex>
#include <stdexcept>
#include <algorithm>
#include <cctype>
#include <format>
#include <iomanip>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/_foreach_lerp.h>
#include "anet/profile.hpp"
#include "anet/log.hpp"
#include "anet/str_util.hpp"
#include "anet/tensor_util.hpp"
#include "anet/nn_util.hpp"
#include "anet/util.hpp"


using namespace anet::nn;

NetworkForwardContext NetworkForwardContext::WithCapture(ForwardCapture* capture) const
{
    auto context = *this;
    context.capture_ = capture;
    return context;
}

NetworkForwardContext NetworkForwardContext::WithTokenMask(torch::Tensor mask) const
{
    auto copy = *this;
    copy.token_mask_ = std::move(mask);
    return copy;
}

NetworkForwardContext NetworkForwardContext::WithCaptureBranch(std::string_view branch) const
{
    auto context = *this;
    context.capture_branch_ = branch;
    context.capture_block_ = {};
    return context;
}

NetworkForwardContext NetworkForwardContext::WithCaptureBlock(std::string_view block) const
{
    auto context = *this;
    context.capture_block_ = block;
    return context;
}

std::string NetworkForwardContext::MakeCaptureKey(std::string_view key) const
{
    // moduleは素鍵だけを扱い、実行器が与えた位置をここで付与する。
    std::string result(key);
    if (!capture_branch_.empty() && !capture_block_.empty()) {
        result += '/'; result += capture_branch_; result += '/'; result += capture_block_;
    }
    return result;
}

bool NetworkForwardContext::WantsCapture(std::string_view key) const
{
    return capture_ && capture_->Wants(MakeCaptureKey(key));
}

void NetworkForwardContext::AddCapture(std::string_view key, torch::Tensor value) const
{
    if (!capture_) ANET_SYSTEM_ERROR("NetworkForwardContext: capture unavailable for key='" << key << "'.");
    capture_->Add(MakeCaptureKey(key), std::move(value));
}

static void ValidateForwardCapture(const anet::ForwardCapture& capture,
    const std::vector<std::string>& branches, std::string_view reached)
{
    const auto missing = capture.Unfulfilled();
    if (missing.empty()) return;
    std::ostringstream message;
    message << "Network forward capture unfulfilled requests=[";
    for (const auto& request : missing) message << request << ", ";
    message << "] reached_branch='" << reached << "' written_keys=[";
    for (const auto& [key, value] : capture.GetAll("")) message << key << ", ";
    message << "] available_branches=[";
    for (const auto& branch : branches) message << branch << ", ";
    message << "].";
    ANET_SYSTEM_ERROR(message.str());
}
namespace LOG = anet::log;



NetworkForwardConfig::NetworkForwardConfig(std::string selected_key, const anet::ConfigData& data)
    : key(std::move(selected_key)), config_data_(data), is_default_(false)
{
}

NetworkForwardConfig::NetworkForwardConfig()
    : key("default"), config_data_(), is_default_(true)
{
}

const NetworkForwardConfig& NetworkForwardConfig::GetDefault()
{
    // 各計算部品の既定動作を明示的に要求し、具体的な設定値は共通層に置かない。
    static const NetworkForwardConfig config;
    return config;
}

struct NetworkForwardState::Impl {
    explicit Impl(anet::seed_t seed) : random(seed) { }
    anet::RandomGenerator random;
    std::map<std::pair<const void*, std::type_index>, std::shared_ptr<void>> slots;
};

NetworkForwardState::NetworkForwardState(anet::seed_t seed)
    : impl_(std::make_unique<Impl>(seed))
{
}

NetworkForwardState::~NetworkForwardState() = default;

std::shared_ptr<void>& NetworkForwardState::GetSlot(const void* owner, std::type_index type)
{
    return impl_->slots[{ owner, type }];
}

anet::RandomGenerator& NetworkForwardState::GetRandom()
{
    return impl_->random;
}

static torch::Tensor MakeForwardRowMappingIndices(
    const torch::Tensor& cpu_indices, int64_t source_rows, torch::Device device)
{
    ANET_PROFILE_SCOPE_FULL(mapping_profile, "NetworkForwardRowMapping::NetworkForwardRowMapping");
    // CPU の宣言を先に検証し、不正な要求で device 転送を始めない。
    if (!cpu_indices.defined() || !cpu_indices.device().is_cpu()
        || cpu_indices.scalar_type() != torch::kInt64 || cpu_indices.dim() != 1
        || cpu_indices.numel() == 0 || source_rows <= 0) {
        ANET_SYSTEM_ERROR("NetworkForwardRowMapping requires a nonempty CPU int64 vector and source_rows > 0; source_rows="
            << source_rows << ".");
    }
    const auto contiguous = cpu_indices.contiguous();
    const auto values = contiguous.accessor<int64_t, 1>();
    for (int64_t row = 0; row < contiguous.numel(); ++row) {
        if (values[row] < 0 || values[row] >= source_rows) {
            ANET_SYSTEM_ERROR("NetworkForwardRowMapping index[" << row << "]=" << values[row]
                << " expected [0," << source_rows << ").");
        }
    }
    // 呼び出し元の変更から切り離し、使用 device への転送はこの一回だけにする。
    return contiguous.clone().to(device);
}

NetworkForwardRowMapping::NetworkForwardRowMapping(
    const torch::Tensor& cpu_indices, int64_t source_rows, torch::Device device)
    : source_rows_(source_rows), indices_(MakeForwardRowMappingIndices(cpu_indices, source_rows, device))
{
}

torch::Tensor NetworkForwardRowMapping::GetIndices() const
{
    ANET_PROFILE_FUNC();
    // Tensor の const API でも in-place 操作できるため、内部への別名を公開しない。
    // 別ストリームへの複製も、差し替え後に元の領域を読み終える場合がある。
    if (indices_.is_cuda()) indices_.record_stream(at::cuda::getCurrentCUDAStream(indices_.device().index()));
    return indices_.clone();
}

torch::Tensor NetworkForwardRowMapping::SelectRows(const torch::Tensor& source) const
{
    ANET_PROFILE_FUNC();
    // 値域は構築時に検証済み。実行時は source のメタデータだけ確認する。
    if (!source.defined() || source.dim() < 1 || source.size(0) != source_rows_
        || source.device() != indices_.device()) {
        ANET_SYSTEM_ERROR("NetworkForwardRowMapping source requires rows=" << source_rows_
            << " device=" << indices_.device() << ".");
    }
    // 別ストリームで再利用した直後に表が差し替わっても、選択の完了まで領域を再利用させない。
    if (indices_.is_cuda()) indices_.record_stream(at::cuda::getCurrentCUDAStream(indices_.device().index()));
    return source.index_select(0, indices_);
}

NetworkForwardContext NetworkForwardContext::GetDefault()
{
    // 既定経路では箱を持たず、参照する呼び出し情報に静的なlifetimeを保証する。
    static const NetworkForwardCallInfo info({});
    return NetworkForwardContext(nullptr, info);
}

void Network::ValidateForwardReuse(const NetworkForwardConfig& source, const NetworkForwardConfig& requested) const
{
    ANET_PROFILE_FUNC();
    // 再利用の両立条件も各計算部品が所有し、共通層は設定の差を解釈しない。
    for (const auto& branch : body_->GetBranches()) {
        body_->VisitBranchModules(branch, [&](const auto&, const auto& module) {
            module->ValidateForwardReuse(source, requested);
        });
    }
    if (head_) head_->ValidateForwardReuse(source, requested);
}


// ======================================================
// Noisy Linear
// ======================================================

std::pair<torch::Tensor, torch::Tensor> anet::nn::InitializeLinearSigma(torch::nn::Linear& layer, double sigma0)
{
    ANET_PROFILE_FUNC();
    const auto fan_in = layer->options.in_features();
    ANET_CHECK_MSG(fan_in > 0, "Linear sigma initialization requires positive fan-in; actual=" << fan_in);
    // 既存 μ の parameter 名と初期化を変更せず、同じ層に σ を追加する。
    const double sigma = sigma0 / std::sqrt(static_cast<double>(fan_in));
    const auto weight = layer->register_parameter("sigma_weight", torch::full_like(layer->weight, sigma));
    const auto bias = layer->bias.defined()
        ? layer->register_parameter("sigma_bias", torch::full_like(layer->bias, sigma)) : torch::Tensor{};
    return { weight, bias };
}

torch::Tensor anet::nn::AddFactorizedLinearNoise(
    const torch::Tensor& input, const torch::Tensor& mean,
    const torch::Tensor& sigma_weight, const torch::Tensor& sigma_bias,
    const torch::Tensor& input_factor, const torch::Tensor& output_factor)
{
    ANET_PROFILE_FUNC();
    // dim 0 の行対応を維持し、τ などの中間軸へ factor ベクトルだけを broadcast する。
    const auto broadcast = [&input](const torch::Tensor& factor) {
        if (factor.dim() == 1) return factor;
        std::vector<int64_t> shape(static_cast<size_t>(input.dim()), 1);
        shape.front() = factor.size(0);
        shape.back() = factor.size(-1);
        return factor.reshape(shape);
    };
    // AMP の入力・出力精度を維持し、sample ごとの重み行列は実体化しない。
    const auto perturbation = torch::nn::functional::linear(
        input * broadcast(input_factor.to(input.scalar_type())), sigma_weight, sigma_bias);
    return mean + perturbation * broadcast(output_factor.to(perturbation.scalar_type()));
}

static constexpr const char* kNetBlockConfigKeyPrefix = "net.block.[";
static constexpr const char* kNetBlockConfigKeySuffix = "]";

WeightNormMode anet::nn::ParseWeightNormMode(const std::string& mode, const std::string& key)
{
    if (mode == "none") return WeightNormMode::kNone;
    if (mode == "spectral") return WeightNormMode::kSpectral;
    if (mode == "spectral_cap") return WeightNormMode::kSpectralCap;
    ANET_SYSTEM_ERROR("Invalid config key " << key << ": value=\"" << mode
        << "\" expected one of: none, spectral, spectral_cap");
    return WeightNormMode::kNone;
}

std::shared_ptr<anet::RandomGenerator> ModuleRandomSource::Get(const std::string& purpose)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = generators_.find(purpose);
    if (it != generators_.end()) return it->second;

    auto generator = std::make_shared<anet::RandomGenerator>(seed_maker_.MakeNamedSeed(purpose.c_str()));
    generators_.emplace(purpose, generator);
    return generator;
}

constexpr double kEps = 1.0e-12;

static torch::Tensor ReshapeSpectralWeight(const torch::Tensor& weight)
{
    return weight.reshape({weight.size(0), -1});
}

static torch::Tensor NormalizeSpectralVector(const torch::Tensor& value)
{
    return value / value.norm().clamp_min(kEps);
}

static torch::Tensor ComputeEntrySpectralSigma(const SpectralNormEntry& entry)
{
    return ComputeSpectralSigma(ReshapeSpectralWeight(entry.weight), entry.u, entry.v);
}

static torch::Tensor ComputeSpectralDenominator(WeightNormMode mode, const torch::Tensor& sigma)
{
    return mode == WeightNormMode::kSpectralCap ? sigma.abs().clamp_min(1.0) : sigma;
}

static torch::Tensor IsSpectralSigmaInvalid(WeightNormMode mode, const torch::Tensor& sigma)
{
    auto invalid = torch::logical_not(torch::isfinite(sigma));
    if (mode == WeightNormMode::kSpectral) invalid = torch::logical_or(invalid, sigma.le(0.0));
    return invalid;
}

static bool IsSpectralSigmaInvalid(WeightNormMode mode, double sigma)
{
    return !std::isfinite(sigma) || (mode == WeightNormMode::kSpectral && sigma <= 0.0);
}

void anet::nn::PowerIterationStep(const torch::Tensor& weight_mat, SpectralNormState& state)
{
    torch::NoGradGuard no_grad;
    anet::Autocast disable_amp(weight_mat.device(), false, torch::kFloat32);
    const auto weight_fp32 = weight_mat.to(torch::kFloat32);
    const auto u_fp32 = state.u.to(torch::kFloat32);
    const auto v_fp32 = state.v.to(torch::kFloat32);

    // u を先に更新し、ゼロ候補では既存値を保持する。
    const auto u_candidate = torch::mv(weight_fp32, v_fp32);
    const auto u_norm = u_candidate.norm();
    const auto normalized_u = u_candidate / u_norm.clamp_min(kEps);
    const auto next_u = torch::where(u_norm.gt(kEps), normalized_u, u_fp32);
    state.u.copy_(next_u.to(state.u.scalar_type()));

    // 更新済み u から v を進め、同じ保持ガードを適用する。
    const auto v_candidate = torch::mv(weight_fp32.transpose(0, 1), next_u);
    const auto v_norm = v_candidate.norm();
    const auto normalized_v = v_candidate / v_norm.clamp_min(kEps);
    const auto next_v = torch::where(v_norm.gt(kEps), normalized_v, v_fp32);
    state.v.copy_(next_v.to(state.v.scalar_type()));
}


// ======================================================
// Spectral Normalization
// ======================================================

torch::Tensor anet::nn::ComputeSpectralSigma(
    const torch::Tensor& weight_mat, const torch::Tensor& u, const torch::Tensor& v)
{
    anet::Autocast disable_amp(weight_mat.device(), false, torch::kFloat32);
    const auto u_fp32 = u.detach().to(torch::kFloat32);
    const auto v_fp32 = v.detach().to(torch::kFloat32);
    const auto normalized_u = NormalizeSpectralVector(u_fp32);
    const auto normalized_v = NormalizeSpectralVector(v_fp32);
    return torch::dot(normalized_u, torch::mv(weight_mat.to(torch::kFloat32), normalized_v));
}

SpectralNormState anet::nn::MakeSpectralNormState(
    const torch::Tensor& weight,
    WeightNormMode mode,
    const std::string& name,
    anet::RandomGenerator& rnd, std::string_view mode_key, std::optional<std::string_view> init2_mode_key)
{
    const auto weight_mat = ReshapeSpectralWeight(weight);
    const auto options = weight.options().dtype(torch::kFloat32).requires_grad(false);
    auto generator = rnd.GetTorchGenerator(weight.device());

    SpectralNormState state{
        .u = torch::randn({ weight_mat.size(0) }, generator, options),
        .v = torch::randn({ weight_mat.size(1) }, generator, options),
    };
    state.u = NormalizeSpectralVector(state.u);
    state.v = NormalizeSpectralVector(state.v);

    // 参照実装と同じ回数で初期ベクトルを重みに馴染ませる。
    for (int i = 0; i < kSpectralNormWarmStartIters; ++i) {
        PowerIterationStep(weight_mat, state);
    }

    const double sigma = ComputeSpectralSigma(weight_mat, state.u, state.v).detach().item<double>();
    if (IsSpectralSigmaInvalid(mode, sigma)) {
        std::string init2_hint;
        if (init2_mode_key) {
            init2_hint = " For a zero-initialized ResBlock conv2, set " + std::string(*init2_mode_key) + "=he.";
        }
        ANET_SYSTEM_ERROR("Spectral normalization initialization failed: name=" << name
            << " sigma=" << sigma
            << " " << mode_key << "=" << (mode == WeightNormMode::kSpectral ? "spectral" : "spectral_cap")
            << ". spectral requires a non-degenerate weight. Use " << mode_key << "=spectral_cap."
            << init2_hint);
    }
    return state;
}

torch::Tensor anet::nn::MakeSpectralNormalizedWeight(
    const torch::Tensor& weight,
    WeightNormMode mode,
    SpectralNormState& state,
    bool update_state)
{
    ANET_CHECK_MSG(mode != WeightNormMode::kNone,
        "MakeSpectralNormalizedWeight requires spectral or spectral_cap mode.");
    const auto weight_mat = ReshapeSpectralWeight(weight);
    if (update_state) PowerIterationStep(weight_mat, state);
    const auto sigma = ComputeSpectralSigma(weight_mat, state.u, state.v);
    return weight / ComputeSpectralDenominator(mode, sigma);
}


std::optional<PlasticityMetric> anet::nn::ParsePlasticityMetricSuffix(const std::string_view suffix)
{
    if (suffix == "srank") return PlasticityMetric::SRANK_DELTA_001;
    if (suffix == "srank_delta_005") return PlasticityMetric::SRANK_DELTA_005;
    if (suffix == "srank_delta_020") return PlasticityMetric::SRANK_DELTA_020;
    if (suffix == "srank_ratio") return PlasticityMetric::SRANK_RATIO_DELTA_001;
    if (suffix == "srank_ratio_delta_005") return PlasticityMetric::SRANK_RATIO_DELTA_005;
    if (suffix == "srank_ratio_delta_020") return PlasticityMetric::SRANK_RATIO_DELTA_020;
    if (suffix == "dormant_ratio") return PlasticityMetric::DORMANT_RATIO;
    if (suffix == "dead_ratio") return PlasticityMetric::DEAD_RATIO;
    if (suffix == "feature_norm") return PlasticityMetric::FEATURE_NORM;
    return std::nullopt;
}


// ======================================================
// 可塑性指標
// ======================================================

std::optional<float> PlasticityMetrics::Get(const PlasticityMetric metric) const
{
    switch (metric) {
    case PlasticityMetric::SRANK_DELTA_001: return srank[0];
    case PlasticityMetric::SRANK_DELTA_005: return srank[1];
    case PlasticityMetric::SRANK_DELTA_020: return srank[2];
    case PlasticityMetric::SRANK_RATIO_DELTA_001: return srank_ratio[0];
    case PlasticityMetric::SRANK_RATIO_DELTA_005: return srank_ratio[1];
    case PlasticityMetric::SRANK_RATIO_DELTA_020: return srank_ratio[2];
    case PlasticityMetric::DORMANT_RATIO: return dormant_ratio;
    case PlasticityMetric::DEAD_RATIO: return dead_ratio;
    case PlasticityMetric::FEATURE_NORM: return feature_norm;
    case PlasticityMetric::COUNT: break;
    }
    ANET_SYSTEM_ERROR("PlasticityMetrics::Get received an invalid metric.");
    return std::nullopt;
}

PlasticityMetrics anet::nn::ComputePlasticityMetrics(
    const torch::Tensor& features,
    const PlasticityMetricRequest& request)
{
    ANET_PROFILE_FUNC();

    // 公開契約のshapeは要求が空でも同じ境界で検証する。
    if (!features.defined() || features.dim() != 2) {
        ANET_SYSTEM_ERROR("ComputePlasticityMetrics: features must be rank-2 (N, D). shape="
            << (features.defined() ? features.sizes() : torch::IntArrayRef{}));
    }
    PlasticityMetrics result;
    if (!request.Any()) return result;

    torch::NoGradGuard no_grad;

    // 要求された統計を一度のCPU転送から計算する。
    ANET_PROFILE_SCOPE(to_cpu);
    const auto cpu_features = features.detach().to(
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32));
    ANET_PROFILE_SCOPE_END(to_cpu);

    // srank系は、要求されたδの数にかかわらずSVDとcumsumを一度だけ実行する。
    const std::array<PlasticityMetric, 3> srank_metrics{
        PlasticityMetric::SRANK_DELTA_001,
        PlasticityMetric::SRANK_DELTA_005,
        PlasticityMetric::SRANK_DELTA_020,
    };
    const std::array<PlasticityMetric, 3> srank_ratio_metrics{
        PlasticityMetric::SRANK_RATIO_DELTA_001,
        PlasticityMetric::SRANK_RATIO_DELTA_005,
        PlasticityMetric::SRANK_RATIO_DELTA_020,
    };
    bool needs_srank = false;
    for (size_t i = 0; i < srank_metrics.size(); ++i) {
        needs_srank = needs_srank
            || request.Contains(srank_metrics[i])
            || request.Contains(srank_ratio_metrics[i]);
    }
    if (needs_srank) {
        ANET_PROFILE_SCOPE(svd);
        const auto singular_values = torch::linalg_svdvals(cpu_features);
        const float singular_sum = singular_values.sum().item<float>();
        const auto cumulative = singular_values.cumsum(0);
        const float rank_limit = static_cast<float>(std::min(cpu_features.size(0), cpu_features.size(1)));
        for (size_t i = 0; i < kPlasticitySrankDeltas.size(); ++i) {
            if (!request.Contains(srank_metrics[i]) && !request.Contains(srank_ratio_metrics[i])) continue;
            float srank = 0.0f;
            if (singular_sum > 0.0f) {
                const auto reached = cumulative >= singular_sum * (1.0f - kPlasticitySrankDeltas[i]);
                srank = static_cast<float>(reached.to(torch::kInt64).argmax().item<int64_t>() + 1);
            }
            if (request.Contains(srank_metrics[i])) result.srank[i] = srank;
            if (request.Contains(srank_ratio_metrics[i])) {
                result.srank_ratio[i] = singular_sum > 0.0f ? srank / rank_limit : 0.0f;
            }
        }
        ANET_PROFILE_SCOPE_END(svd);
    }

    // dormant/deadは共通のunit activationを作り、要求された比較だけを行う。
    if (request.Contains(PlasticityMetric::DORMANT_RATIO)
        || request.Contains(PlasticityMetric::DEAD_RATIO)) {
        ANET_PROFILE_SCOPE(activation);
        const auto unit_activations = cpu_features.abs().mean(0);
        const float mean_activation = unit_activations.mean().item<float>();
        if (mean_activation > 0.0f) {
            const auto normalized = unit_activations / mean_activation;
            if (request.Contains(PlasticityMetric::DORMANT_RATIO)) {
                result.dormant_ratio = (normalized <= kPlasticityDormantTau)
                    .to(torch::kFloat32).mean().item<float>();
            }
            if (request.Contains(PlasticityMetric::DEAD_RATIO)) {
                result.dead_ratio = (normalized <= 0.0f).to(torch::kFloat32).mean().item<float>();
            }
        } else {
            if (request.Contains(PlasticityMetric::DORMANT_RATIO)) result.dormant_ratio = 1.0f;
            if (request.Contains(PlasticityMetric::DEAD_RATIO)) result.dead_ratio = 1.0f;
        }
        ANET_PROFILE_SCOPE_END(activation);
    }

    if (request.Contains(PlasticityMetric::FEATURE_NORM)) {
        ANET_PROFILE_SCOPE(feature_norm);
        result.feature_norm = torch::linalg_vector_norm(cpu_features, 2, { 1 }).mean().item<float>();
        ANET_PROFILE_SCOPE_END(feature_norm);
    }

    return result;
}


// ======================================================
// Helper Functions (Internal)
// ======================================================

// 文字列のトリム
static std::string Trim(const std::string& s)
{
    auto start = s.begin();
    while (start != s.end() && std::isspace(*start)) start++;
    auto end = s.end();
    do { end--; } while (std::distance(start, end) > 0 && std::isspace(*end));
    return std::string(start, end + 1);
}

// 文字列から整数への変換
static int ParseInt(const std::string& s, const std::string& param_name)
{
    try {
        return std::stoi(s);
    } catch (...) {
        throw std::runtime_error("Invalid integer parameter: " + param_name + " = " + s);
    }
}

static std::string FormatDoubleForConfig(double value)
{
    std::ostringstream oss;
    oss << std::setprecision(17) << value;
    return oss.str();
}

static std::string MakeDotNodeId(const std::string& prefix, const std::string& key)
{
    std::string id = prefix + "_";
    id.reserve(prefix.size() + key.size() + 1);
    for (unsigned char c : key) {
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.') {
            id.push_back(static_cast<char>(c));
        } else {
            id.push_back('_');
        }
    }
    return id;
}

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

static std::string FormatStringVector(const std::vector<std::string>& values)
{
    std::ostringstream oss;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << values[i];
    }
    return oss.str();
}

static std::optional<double> TryParseFloatingLiteral(const std::string& value)
{
    if (value.find_first_of(".eE") == std::string::npos) {
        return std::nullopt;
    }

    double number = 0.0;
    const char* first = value.data();
    const char* last = first + value.size();
    const auto [ptr, ec] = std::from_chars(first, last, number, std::chars_format::general);
    if (ec == std::errc{} && ptr == last) {
        return number;
    }

    return std::nullopt;
}

static void AddConfigAttr(anet::graphviz::LabelData& label, const std::string& key, const std::string& value, int precision)
{
    if (const auto number = TryParseFloatingLiteral(value)) {
        label.AddAttr(key, *number, precision);
        return;
    }

    label.AddAttr(key, value);
}

static anet::graphviz::LayoutDirection ToGraphVizLayoutDirection(const NetworkGraphVizConfig& config)
{
    if (config.layout == "LR") return anet::graphviz::LayoutDirection::LeftToRight;
    if (config.layout == "TB") return anet::graphviz::LayoutDirection::TopToBottom;

    ANET_SYSTEM_ERROR("Invalid NetworkGraphVizConfig.layout: " << config.layout << ". Expected LR or TB.");
    return anet::graphviz::LayoutDirection::LeftToRight;
}

static void RegisterNetworkGraphVizStyles(anet::graphviz::Tree& tree)
{
    anet::graphviz::NodeStyle input_style;
    input_style.shape = anet::graphviz::NodeShape::Ellipse;
    input_style.border_style = anet::graphviz::BorderStyle::Filled;
    input_style.color = "#2E86AB";
    input_style.fillcolor = "#E8F4FA";
    tree.RegisterNodeStyle("input", input_style);

    anet::graphviz::NodeStyle branch_style;
    branch_style.shape = anet::graphviz::NodeShape::Box;
    branch_style.border_style = anet::graphviz::BorderStyle::Filled;
    branch_style.color = "#7D6608";
    branch_style.fillcolor = "#FCF3CF";
    tree.RegisterNodeStyle("branch", branch_style);

    anet::graphviz::NodeStyle block_style;
    block_style.shape = anet::graphviz::NodeShape::Plain;
    tree.RegisterNodeStyle("block", block_style);

    anet::graphviz::NodeStyle output_style;
    output_style.shape = anet::graphviz::NodeShape::Ellipse;
    output_style.border_style = anet::graphviz::BorderStyle::Filled;
    output_style.color = "#1E8449";
    output_style.fillcolor = "#E9F7EF";
    tree.RegisterNodeStyle("output", output_style);

    anet::graphviz::NodeStyle head_output_style;
    head_output_style.shape = anet::graphviz::NodeShape::Ellipse;
    head_output_style.border_style = anet::graphviz::BorderStyle::Filled;
    head_output_style.color = "#C0392B";
    head_output_style.fillcolor = "#FDEDEC";
    tree.RegisterNodeStyle("head_output", head_output_style);

    anet::graphviz::NodeStyle head_style;
    head_style.shape = anet::graphviz::NodeShape::Diamond;
    head_style.border_style = anet::graphviz::BorderStyle::Filled;
    head_style.color = "#6C3483";
    head_style.fillcolor = "#F4ECF7";
    tree.RegisterNodeStyle("head", head_style);
}

static void AddTensorSpecAttrs(anet::graphviz::LabelData& label, const anet::TensorSpec& spec)
{
    label.AddAttr("shape", FormatInt64Vector(spec.shape));
    label.AddAttr("dtype", std::string(c10::toString(spec.dtype)));
    if (spec.num_classes > 0) {
        label.AddAttr("num_classes", spec.num_classes);
    }
}

static void AddHeadGraphVizInfo(anet::graphviz::LabelData& label, const HeadGraphVizInfo& info, const NetworkGraphVizConfig& config)
{
    if (!info.type.empty()) {
        label.SetTitle(info.type);
    }

    if (!config.show_head_info) return;

    for (const auto& [key, value] : info.details) {
        label.AddAttr(key, value);
    }
}

void anet::ConfigReader<anet::nn::WeightInitConfig>::Read(
    Config& owner, const ConfigData& data, const std::string& key, nn::WeightInitConfig& value)
{
    // 既定値と指定値を解決してから、利用側の設定キーの接頭辞で検証する。
    ReadFields(owner, data, key, value);
    nn::ValidateWeightInitConfig(value);
}

void anet::ConfigReader<anet::nn::WeightInitConfig>::ReadFields(
    Config& owner, const ConfigData& data, const std::string& key, nn::WeightInitConfig& value)
{
    // 既存キーの設定記録順を保ち、新しい倍率を最後に記録する。
    owner.ReadInheritedSubConfig(data, key, "mode", value.mode, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "manual_gain", value.manual_gain, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "nonlinearity", value.nonlinearity, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "constant_val", value.constant_val, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "trunc_std", value.trunc_std, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "trunc_a", value.trunc_a, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "trunc_b", value.trunc_b, value.full_keys);
    owner.ReadInheritedSubConfig(data, key, "variance_scale", value.variance_scale, value.full_keys);
    value.full_keys = owner.GetFullKeys().Extract(key);
}

void anet::nn::ValidateWeightInitConfigChoices(const WeightInitConfig& config)
{
    // 方式の契約は利用側によらず共通とし、設定元のキーで診断する。
    if (config.mode != "default" && config.mode != "xavier" && config.mode != "he"
        && config.mode != "orthogonal" && config.mode != "constant" && config.mode != "trunc_normal"
        && config.mode != WeightInitConfig::kVarianceScalingMode) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("mode") << "='" << config.mode
            << "'; expected default, xavier, he, orthogonal, constant, trunc_normal or "
            << WeightInitConfig::kVarianceScalingMode << ".");
    }
    // gain を使わない方式でも、指定した活性化名が現行の列挙に含まれることを確かめる。
    if (config.nonlinearity != "relu" && config.nonlinearity != "linear" && config.nonlinearity != "tanh"
        && config.nonlinearity != "leaky_relu") {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("nonlinearity") << "='" << config.nonlinearity
            << "'; expected relu, linear, tanh or leaky_relu.");
    }
}

void anet::nn::ValidateWeightInitConfig(const WeightInitConfig& config)
{
    ValidateWeightInitConfigChoices(config);
    // 直接組み立てたDTOも検証し、不正値を重みへ適用する前に止める。
    for (const auto& [key, value] : std::initializer_list<std::pair<const char*, double>>{
        {"manual_gain", config.manual_gain}, {"constant_val", config.constant_val},
        {"trunc_std", config.trunc_std}, {"trunc_a", config.trunc_a}, {"trunc_b", config.trunc_b},
        {"variance_scale", config.variance_scale}}) {
        if (!std::isfinite(value)) {
            ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey(key) << "=" << value << "; expected finite value.");
        }
    }
    if (config.trunc_std <= 0.0) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("trunc_std") << "=" << config.trunc_std << "; expected > 0.");
    }
    if (config.trunc_a >= config.trunc_b) {
        const auto lower_key = config.full_keys.GetFullKey("trunc_a");
        const auto upper_key = config.full_keys.GetFullKey("trunc_b");
        ANET_SYSTEM_ERROR("Invalid " << lower_key << "=" << config.trunc_a
            << " " << upper_key << "=" << config.trunc_b << "; expected " << lower_key << " < " << upper_key << ".");
    }
    if (config.variance_scale <= 0.0) {
        ANET_SYSTEM_ERROR("Invalid " << config.full_keys.GetFullKey("variance_scale") << "=" << config.variance_scale << "; expected > 0.");
    }
}

void anet::nn::ValidateNetworkGraphVizConfig(const NetworkGraphVizConfig& config, const std::string& owner)
{
    if (config.layout != "LR" && config.layout != "TB") {
        ANET_SYSTEM_ERROR("Invalid " << owner << ".layout: " << config.layout << ". Expected LR or TB.");
    }
    if (config.float_precision < 0) {
        ANET_SYSTEM_ERROR("Invalid " << owner << ".float_precision: " << config.float_precision << ". Expected non-negative integer.");
    }
}


// ======================================================
// NetworkConfig
// ======================================================

constexpr char kLinearProfileType[] = "linear";

namespace {
    struct BlockTypeConfig final : anet::Config {
        std::string type;
        explicit BlockTypeConfig(const anet::ConfigData& data) : anet::Config(data, "")
        {
            ANET_READ_CONFIG(data, type);
        }
    };

    struct ResolvedConfigProfileConfig final : anet::Config {
        std::string type = kLinearProfileType;
        double start = 0.0;
        std::optional<double> end;

        explicit ResolvedConfigProfileConfig(const anet::ConfigData& data) : anet::Config(data, "")
        {
            // 参照時の読み取り範囲で、固定キーをそのままの階層へ読む。
            ANET_READ_CONFIG(data, type);
            ANET_READ_CONFIG(data, start);
            ANET_READ_CONFIG(data, end);
        }
    };
}

static void OverwriteCatalogItem(anet::ConfigData& merged, const anet::ConfigData& local)
{
    // 欠けた欄の置き場は type を与えた項目。どこにも type が無い場合は局所の項目を案内する。
    if (local.Has("type") || !merged.Has("type")) merged.UseLocationOf(local);
    merged.OverwriteFrom(local);
}

static std::map<std::string, NetworkBlockConfig> ReadBlockConfig(const anet::ConfigData& config_data, const std::string& config_prefix)
{
    // 元キーの対応を保ったまま、局所側の同じ項目を優先する。
    auto merged = config_data.MakeSubConfigData("net.block");
    if (config_prefix != "net") {
        for (const auto& [tag, local] : config_data.MakeSubConfigData(config_prefix + ".block")) {
            OverwriteCatalogItem(merged[tag], local);
        }
    }
    std::map<std::string, NetworkBlockConfig> block_configs;
    for (const auto& [tag, data] : merged) {
        config_data.MarkInventory("net.block.[" + tag + "]");
        config_data.MarkInventory(config_prefix + ".block.[" + tag + "]");
        NetworkBlockConfig block_config;
        block_config.type = BlockTypeConfig(data).type;
        block_config.config_data.UseLocationOf(data);
        for (const auto& [key, value] : data.Map()) {
            if (key != "type") block_config.config_data.CopyValueFrom(key, data, key);
        }
        // 型とスキーマの検証は、その block を実体化するときに行う。
        block_configs[tag] = std::move(block_config);
    }
    return block_configs;
}

class ConfigProfile {
public:
    virtual double GenerateValue(size_t index, size_t count) const = 0;
    virtual ~ConfigProfile() = default;
};

class LinearConfigProfile final : public ConfigProfile {
public:
    LinearConfigProfile(double start, double end) : start_(start), end_(end) {}
    double GenerateValue(size_t index, size_t count) const override
    {
        if (count <= 1) {
            return start_;
        }

        const double t = static_cast<double>(index) / static_cast<double>(count - 1);
        return start_ + (end_ - start_) * t;
    }
private:
    double start_;
    double end_;
};

using ConfigProfilePtrMap = std::map<std::string, std::unique_ptr<ConfigProfile>>;

static std::unique_ptr<ConfigProfile> CreateConfigProfile(const ConfigProfileConfig& config)
{
    // 参照された定義だけを新しい読み取り範囲で型付きの補間規則へ変換する。
    const auto data = config.config_data.CreateReadScope();
    const ResolvedConfigProfileConfig parsed(data);
    data.RequireAllKeysRead();
    if (parsed.type != kLinearProfileType) {
        ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("type") << ": " << parsed.type << ". Expected " << kLinearProfileType << ".");
    }
    if (!parsed.end.has_value()) {
        ANET_SYSTEM_ERROR("Missing required " << data.GetFullKey("end") << ". Expected a double value.");
    }
    return std::make_unique<LinearConfigProfile>(parsed.start, *parsed.end);
}

static ConfigProfilePtrMap CreateConfigProfileMap(
    const std::map<std::string, ConfigProfileConfig>& configs, const std::set<std::string>& used_groups)
{
    ConfigProfilePtrMap profiles;
    for (const auto& [tag, config] : configs) {
        if (used_groups.contains(tag)) profiles.emplace(tag, CreateConfigProfile(config));
    }
    return profiles;
}

static std::map<std::string, ConfigProfileConfig> MergeConfigProfileConfig(
    const std::map<std::string, ConfigProfileConfig>& base_profiles,
    const std::map<std::string, ConfigProfileConfig>& override_profiles)
{
    auto merged_profiles = base_profiles;
    for (const auto& [tag, override_config] : override_profiles) {
        OverwriteCatalogItem(merged_profiles[tag].config_data, override_config.config_data);
    }
    return merged_profiles;
}

static std::map<std::string, ConfigProfileConfig> ReadConfigProfileConfig(
    const anet::ConfigData& config_data, const std::string& config_prefix)
{
    std::map<std::string, ConfigProfileConfig> config_profiles;

    auto merged = config_data.MakeSubConfigData("net.config_profile");
    if (config_prefix != "net") {
        for (const auto& [tag, local] : config_data.MakeSubConfigData(config_prefix + ".config_profile")) {
            OverwriteCatalogItem(merged[tag], local);
        }
    }
    for (auto& [tag, data] : merged) {
        config_data.MarkInventory("net.config_profile.[" + tag + "]");
        config_data.MarkInventory(config_prefix + ".config_profile.[" + tag + "]");
        config_profiles[tag].config_data = std::move(data);
    }

    return config_profiles;
}

static std::map<std::string, NetworkBranchConfig> ReadBranchConfig(const anet::ConfigData& config_data, const std::string& config_prefix)
{
    std::map<std::string, NetworkBranchConfig> branches;

    std::string escaped_prefix = std::regex_replace(config_prefix, std::regex(R"(\.)"), R"(\.)");
    std::regex re_branch(escaped_prefix + R"(\.branch\.\[([^\]]+)\]\.(bind|bind_concat_dim|structure|auto_format|token_mask_key))");
    std::regex re_raw(R"(\(raw\))");

    for (const auto& [key, value] : config_data.Map()) {
        std::smatch m;
        if (std::regex_match(key, m, re_branch)) {
            std::string b_name = m[1].str();
            std::string b_prop = m[2].str();
            // 走査自体は読み取りに数えず、この読み口が解釈する項目だけを記録する。
            const auto read_value = config_data.Get(key);

            branches[b_name].name = b_name;

            if (b_prop == "bind") {
                std::stringstream ss(read_value);
                std::string term_text;
                while (std::getline(ss, term_text, ',')) {
                    if (term_text.empty()) continue;
                    term_text = Trim(term_text);
                    if (term_text.empty()) continue;

                    std::vector<std::string> factors;
                    size_t factor_begin = 0;
                    while (true) {
                        const size_t separator = term_text.find('*', factor_begin);
                        std::string factor = term_text.substr(factor_begin, separator - factor_begin);
                        if (factor.empty()) {
                            ANET_SYSTEM_ERROR(
                                "Invalid bind product in branch '" << b_name << "': " << config_data.GetFullKey(key) << "=\"" << value
                                << "\" contains an empty factor.");
                        }
                        factor = Trim(factor);
                        if (factor.empty()) {
                            ANET_SYSTEM_ERROR(
                                "Invalid bind product in branch '" << b_name << "': " << config_data.GetFullKey(key) << "=\"" << value
                                << "\" contains an empty factor.");
                        }

                        const bool is_raw = std::regex_search(factor, re_raw);
                        if (is_raw) {
                            factor = std::regex_replace(factor, re_raw, "");
                            if (!factor.empty()) {
                                factor = Trim(factor);
                            }
                        }
                        if (factor.empty()) {
                            ANET_SYSTEM_ERROR(
                                "Invalid bind product in branch '" << b_name << "': " << config_data.GetFullKey(key) << "=\"" << value
                                << "\" contains an empty factor.");
                        }
                        factors.push_back(factor);
                        if (is_raw) {
                            branches[b_name].raw_keys.push_back(factor);
                        }

                        if (separator == std::string::npos) break;
                        factor_begin = separator + 1;
                    }
                    branches[b_name].bind_terms.push_back(std::move(factors));
                }
            } else if (b_prop == "token_mask_key") {
                branches[b_name].token_mask_key = read_value;
            } else if (b_prop == "bind_concat_dim") {
                config_data.Read(key, branches[b_name].bind_concat_dim, branches[b_name].bind_concat_dim);
            } else if (b_prop == "structure") {
                branches[b_name].structure_str = read_value;
            } else if (b_prop == "auto_format") {
                config_data.Read(key, branches[b_name].auto_format, branches[b_name].auto_format);
            }
        }
    }

    for (const auto& [b_name, branch_data] : config_data.MakeSubConfigData(config_prefix + ".branch")) {
        auto config_profiles = branch_data.MakeSubConfigData("config_profile");
        if (config_profiles.empty()) continue;
        auto it = branches.find(b_name);
        if (it == branches.end()) {
            ANET_SYSTEM_ERROR(
                "Branch config_profile is specified for undefined branch '" << b_name
                << "'. Define '" << branch_data.GetFullKey("bind") << "' and '" << branch_data.GetFullKey("structure") << "' first.");
        }
        for (auto& [tag, profile_data] : config_profiles) {
            it->second.config_profiles[tag].config_data = std::move(profile_data);
        }
    }

    // 「auto_format=false」の場合、全ての bind factor を raw_keys へ追加する。
    for (auto& [b_name, branch_cfg] : branches) {    // 全ブランチでチェック
        if (!branch_cfg.auto_format) {
            for (const auto& term : branch_cfg.bind_terms) {
                for (const auto& factor : term) {
                    if (!anet::Contains(branch_cfg.raw_keys, factor)) {
                        branch_cfg.raw_keys.push_back(factor);
                    }
                }
            }
        }
    }

    // ブランチ無しだとエラー
    if (branches.empty()) {
        ANET_SYSTEM_ERROR(
            "No branches defined in NetworkConfig for prefix '" << config_prefix << "'. "
            "Please define at least one branch using '" << config_prefix << ".branch.[name].bind' and 'structure'."
        );
    }

    return branches;
}

NetworkConfig::NetworkConfig(const anet::ConfigData& config_data, const std::string& config_prefix)
    : config_prefix(config_data.GetFullKey(config_prefix))
{
    block_configs = ReadBlockConfig(config_data, config_prefix);
    config_profiles = ReadConfigProfileConfig(config_data, config_prefix);
    branches = ReadBranchConfig(config_data, config_prefix);

    // [config_prefix].body.output.[Head期待キー] = Bodyブランチ名 を読み取る
    std::string escaped_prefix = std::regex_replace(config_prefix, std::regex(R"(\.)"), R"(\.)");
    std::regex re_output(escaped_prefix + R"(\.body\.output\.\[([^\]]+)\])");
    for (const auto& [key, value] : config_data.Map()) {
        std::smatch m;
        if (std::regex_match(key, m, re_output)) {
            output_keys[m[1].str()] = config_data.Get(key);
        }
    }
}

anet::json NetworkConfig::ToJson() const
{
    anet::json j;
    j["blocks"] = anet::json::object();
    j["branches"] = anet::json::object();

    // 各ブランチのstructure_strをパースし、使用されているブロック名を抽出
    std::set<std::string> used_blocks;
    std::regex re_rep(R"(\(\*(\d+)\))");

    for (const auto& [b_name, b_cfg] : branches) {
        auto tokens = anet::SplitPipelineString(b_cfg.structure_str);

        for (const auto& token_raw : tokens) {
            std::string current_token = token_raw;

            // "ResBlock(*4)" のようなリピート指定部分を削ぎ落とす
            std::smatch m_rep;
            if (std::regex_search(current_token, m_rep, re_rep)) {
                current_token = std::regex_replace(current_token, re_rep, "");
            }

            std::string block_def_name = Trim(current_token);
            if (!block_def_name.empty()) {
                used_blocks.insert(block_def_name);
            }
        }
    }

    // 使用されているブロックのみをJSONに出力
    for (const auto& [k, v] : block_configs) {
        if (used_blocks.find(k) != used_blocks.end()) {
            j["blocks"][k] = { {"type", v.type}, {"config", v.config_data.ToJson()} };
        }
    }

    // ブランチ情報はすべて出力
    for (const auto& [k, v] : branches) {
        j["branches"][k] = {
            {"bind_terms", v.bind_terms},
            {"bind_concat_dim", v.bind_concat_dim},
            {"structure", v.structure_str},
            {"raw_keys", v.raw_keys},
        };
        if (v.token_mask_key) j["branches"][k][kTokenMaskKey] = *v.token_mask_key;
        if (!v.config_profiles.empty()) {
            j["branches"][k]["config_profiles"] = anet::json::object();
            for (const auto& [profile_name, profile_config] : v.config_profiles) {
                j["branches"][k]["config_profiles"][profile_name] = profile_config.config_data.ToJson();
            }
        }
    }

    // profile 定義は、展開後の per-block 実効値と合わせて dump から追えるようにする。
    j["config_profiles"] = anet::json::object();
    for (const auto& [k, v] : config_profiles) {
        j["config_profiles"][k] = v.config_data.ToJson();
    }

    // 出力のマッピング情報を出力
    for (const auto& [head_key, branch_key] : output_keys) {
        j["output_keys"][head_key] = branch_key;
    }

    return j;
}


// ======================================================
// NetworkBlock (Runtime Node)
// ======================================================

NetworkBlock::NetworkBlock(std::string name, std::shared_ptr<NetworkModule> module)
    : name_(std::move(name)), module_(std::move(module))
{
    register_module("inner", module_);
}

torch::Tensor NetworkBlock::Forward(torch::Tensor input, const NetworkForwardContext& context)
{
    return module_->Forward(input, context);
}


// ======================================================
// NetworkStruct (Execution Engine)
// ======================================================

NetworkStruct::NetworkStruct(std::vector<std::shared_ptr<NetworkBlock>> blocks)
    : blocks_(std::move(blocks))
{
    for (const auto& block : blocks_) {
        register_module(block->GetName(), block);
        default_calls_.push_back(block->GetModule().get());
    }
}

// 切り出しは独自に処理し、注意・集約・未宣言のどれにも数えない。
static TokenMaskHandling GetMaskHandling(const TokenMaskRule& rule)
{
    if (auto value = std::get_if<TokenMaskHandling>(&rule)) return *value;
    return TokenMaskHandling::kIgnore;
}

torch::Tensor NetworkStruct::Forward(torch::Tensor input, const NetworkForwardContext& context,
    const std::vector<NetworkModuleExecutor*>* calls, torch::Tensor* mask,
    const TokenMaskSource* source, const TensorDict* raw, const TensorDict* outputs)
{
    ANET_PROFILE_FUNC();

    static constexpr char kInputTraceName[] = "00_Input";
    // nn_trace の要求があるときだけ鍵を作り、既存の番号と書き込み順を保つ。
    auto* capture = context.GetCapture();
    const bool trace_requested = capture && capture->WantsAny(kNnTracePrefix);
    std::string trace_prefix;
    if (trace_requested) {
        trace_prefix = std::string(kNnTracePrefix) + std::string(context.GetCaptureBranch()) + "/";
        const auto key = trace_prefix + kInputTraceName;
        if (capture->Wants(key)) capture->Add(key, input);
    }

    torch::Tensor x = input;
    int index = 1;
    const auto& execution = calls ? *calls : default_calls_;
    // 差し替えの入力は Branch 入り口の並び。通過時の形状だけを残し、Tensor は保持しない。
    struct MaskStep {
        torch::Tensor Apply(const torch::Tensor& value, const TokenMaskSource& origin) const
        {
            // 先頭追加なら有効位置を一つ足す。切り出しなら元の形と照合する。
            if (!slice) {
                return torch::cat({torch::ones({value.size(0),1},value.options()),value},1);
            }
            if (value.size(0) != shape[0] || value.size(1) != shape[1]) {
                ANET_SYSTEM_ERROR(origin.description << " block=" << block->GetName()
                    << " " << slice->description << " input=" << at::IntArrayRef(shape)
                    << " axis size=" << shape[slice->dim] << " expected mask=[" << shape[0] << ", " << shape[1]
                    << "] actual=" << value.sizes());
            }
            // 特徴軸の切り出しでは token の位置は変わらない。
            return slice->dim == 1 ? value.narrow(1,slice->start,slice->length) : value;
        }

        const NetworkBlock* block; ///< NetworkStruct::blocks_ が所有し、この Forward の間だけ参照する。
        std::optional<TokenMaskSlice> slice;
        std::vector<int64_t> shape;
    };
    std::vector<MaskStep> steps;
    for (size_t block_index = 0; block_index < blocks_.size(); ++block_index) {
        const auto& block = blocks_[block_index];
        // captureを渡した呼び出しだけにcheckpointと同じblock位置を付ける。
        const auto block_context = context.HasCapture() ? context.WithCaptureBlock(block->GetName()) : context;
        const auto rule = block->GetModule()->GetTokenMaskHandling();
        const auto handling = GetMaskHandling(rule);
        if (auto slice = std::get_if<TokenMaskSlice>(&rule)) {
            auto range = *slice;
            if (range.dim < 0) range.dim += x.dim();
            auto shape = x.sizes().vec();
            // データ側で軸と範囲を検査してから、切る前の形状でマスクを照合する。
            x = execution[block_index]->Forward(x, block_context);
            steps.push_back({.block=block.get(), .slice=range, .shape=std::move(shape)});
            if (mask && mask->defined()) {
                if (!source) {
                    ANET_SYSTEM_ERROR("Missing token mask context for " << block->GetName());
                }
                *mask = steps.back().Apply(*mask,*source);
            }
            continue;
        }
        if (block->mask_source || (mask && mask->defined())) {
            if (!mask || (block->mask_source ? (!raw || !outputs) : !source)) {
                ANET_SYSTEM_ERROR("Missing token mask context for " << block->GetName());
            }
            // 差し替えはこの呼び出しだけに適用する。
            const auto& current = block->mask_source ? *block->mask_source : *source;
            auto effective = block->mask_source ? current.Read(*raw, *outputs) : *mask;
            if (block->mask_source) {
                // 入り口のマスクに先頭追加と切り出しを通過順に適用する。
                for (const auto& step : steps) effective = step.Apply(effective,current);
            }
            const bool reads = handling == TokenMaskHandling::kPool || handling == TokenMaskHandling::kApply;
            if ((reads || handling == TokenMaskHandling::kPrepend)
                && (x.dim() != 3 || x.size(0) != effective.size(0) || x.size(1) != effective.size(1))) {
                ANET_SYSTEM_ERROR(current.description << " block=" << block->GetName()
                    << " mask=" << effective.sizes() << " expected input [B,N,D], got " << x.sizes());
            }
            x = execution[block_index]->Forward(x, reads ? block_context.WithTokenMask(effective) : block_context);
            // 先頭に加えた token は有効。まとめた後には並びが残らない。
            if (handling == TokenMaskHandling::kPrepend) {
                *mask = torch::cat({torch::ones({mask->size(0), 1}, mask->options()), *mask}, 1);
            } else if (handling == TokenMaskHandling::kPool) {
                *mask = torch::Tensor();
            }
        } else {
            x = execution[block_index]->Forward(x, block_context);
        }
        if (handling == TokenMaskHandling::kPrepend) steps.push_back({.block=block.get()});
        if (handling == TokenMaskHandling::kPool) steps.clear();
        if (trace_requested && block->IsConv2dVisualizable() && x.dim() == 4 && x.size(2) >= 2 && x.size(3) >= 2 && x.is_floating_point()) {
            const auto key = trace_prefix + std::format("{:02d}_{}", index++, block->GetName());
            if (capture->Wants(key)) capture->Add(key, x);
        }
    }
    return x;
}


// ======================================================
// NetworkBoundaryPreprocessor
// ======================================================

NetworkBoundaryPreprocessor::NetworkBoundaryPreprocessor(
    const anet::TensorSpecMap& specs, const std::vector<std::string>& raw_keys)
    : specs_(specs), raw_keys_(raw_keys.begin(), raw_keys.end())
{
    for (const auto& [key, spec] : specs_) {
        if (!spec.IsDiscrete() || spec.min_values.empty()) continue;
        const auto lower = std::ranges::min(spec.min_values);
        if (lower < 0 && lower != -1) {
            ANET_SYSTEM_ERROR("Discrete network input key='" << key << "' has lower bound=" << lower
                << "; expected -1 or a nonnegative lower bound.");
        }
        if (lower == -1) zero_for_missing_keys_.insert(key);
    }
}

anet::TensorDict NetworkBoundaryPreprocessor::Format(const anet::TensorDict& raw_input) const
{
	ANET_PROFILE_FUNC();

    anet::TensorDict formatted;

    for (const auto& kv : raw_input) {
        const std::string& key = kv.first;
        const torch::Tensor& tensor = kv.second;
        if (!tensor.defined()) continue;

        // (raw) 指定されている場合はそのまま通す
        if (raw_keys_.count(key) > 0) {
            formatted.Set(key, tensor);
            continue;
        }

        // Specが無いもの（Agent独自のテンソル等）はそのまま通す
        auto it = specs_.find(key);
        if (it == specs_.end()) {
            formatted.Set(key, tensor);
            continue;
        }

        const TensorSpec& spec = it->second;
        torch::Tensor t = tensor;

        // 離散値は One-Hot 化する
        if (spec.IsDiscrete()) {
            t = t.to(torch::kInt64);
            if (zero_for_missing_keys_.contains(key)) {
                const auto missing = t.eq(-1);
                t = torch::one_hot(t.masked_fill(missing, 0), spec.num_classes).to(torch::kFloat32);
                t.masked_fill_(missing.unsqueeze(-1), 0.0);
            } else {
                t = torch::one_hot(t, spec.num_classes).to(torch::kFloat32);
            }
            auto new_dim = t.dim();
            // Shapeの補正: PyTorchのone_hotは末尾に次元(クラス数)を足すので余計なサイズ1次元を補正

            if (spec.type == anet::SpaceType::Grid) {
                if (tensor.dim() != static_cast<int64_t>(spec.shape.size()) + 1 ||
                    tensor.sizes().slice(1) != torch::IntArrayRef(spec.shape)) {
                    ANET_SYSTEM_ERROR("Discrete Grid input key='" << key << "' has shape=" << tensor.sizes()
                        << "; expected a batch axis and declared shape=" << torch::IntArrayRef(spec.shape)
                        << " (stack_axis=" << spec.has_stack_axis << ").");
                }
                // spec の宣言から stack 軸を決め、one-hot 後はクラスと stack を channel にまとめる。
                const int64_t rank = spec.has_stack_axis ? 5 : 4;
                const int64_t channel_axis = spec.has_stack_axis ? 2 : 1;
                if (t.dim() == rank + 1 && t.size(channel_axis) == 1) t = t.squeeze(channel_axis);
                if (t.dim() != rank) {
                    ANET_SYSTEM_ERROR("Discrete Grid input key='" << key << "' has shape=" << tensor.sizes()
                        << "; expected batch, " << (spec.has_stack_axis ? "stack, " : "")
                        << "an optional singleton channel, height and width.");
                }
                if (spec.has_stack_axis) {
                    t = t.permute({ 0, 1, 4, 2, 3 });
                    t = t.reshape({ t.size(0), t.size(1) * t.size(2), t.size(3), t.size(4) });
                } else {
                    t = t.permute({ 0, 3, 1, 2 });
                }
            } else if (spec.type == anet::SpaceType::Vector) {
                // Vectorの場合も念のためFrameStack(6次元/4次元)をケアしておく
                if (new_dim == 4 && t.size(2) == 1) { // [B, S, 1] -> one_hot -> [B, S, 1, C]
                    t = t.squeeze(2); // -> [B, S, C]
                } else if (new_dim == 3 && t.size(1) == 1) { // [B, 1] -> one_hot -> [B, 1, C]
                    t = t.squeeze(1); // -> [B, C]
                }
            }
        } else {
            // 連続値の正規化・キャスト
            if (t.scalar_type() == torch::kByte || t.scalar_type() == torch::kInt8 || t.scalar_type() == torch::kUInt8) {
                t = t.to(torch::kFloat32) / 255.0f;
            } else if (t.scalar_type() != torch::kFloat32) {
                t = t.to(torch::kFloat32);
            }
        }
        formatted.Set(key, t);
    }
    return formatted;
}


// ======================================================
// NetworkBranch
// ======================================================

NetworkBindTerms anet::nn::ResolveNetworkBindTerms(
    const std::vector<std::vector<std::string>>& terms, const TensorSpecMap& input_specs)
{
    NetworkBindTerms bindings;
    for (const auto& term : terms) {
        auto& resolved = bindings.emplace_back();
        for (const auto& key : term) {
            resolved.push_back({ .key = key, .from_input = input_specs.contains(key) });
        }
    }
    return bindings;
}

NetworkBranch::NetworkBranch(
    std::string name,
    NetworkBindTerms bind_terms,
    int64_t bind_concat_dim,
    std::shared_ptr<NetworkStruct> network_struct)
    : name_(std::move(name))
    , bind_terms_(std::move(bind_terms))
    , bind_concat_dim_(bind_concat_dim)
    , network_struct_(std::move(network_struct))
{
    if (name_.find('/') != std::string::npos) {
        ANET_SYSTEM_ERROR("Network branch name='" << name_ << "' must not contain '/'.");
    }
    register_module("network_struct", network_struct_);
}

torch::Tensor TokenMaskSource::Read(const TensorDict& raw, const TensorDict& outputs) const
{
    ANET_PROFILE_FUNC();
    const auto& value = (dependency.empty() ? raw : outputs).At(key);
    if (value.dim() != 2 || !c10::isIntegralType(value.scalar_type(), true)) {
        ANET_SYSTEM_ERROR(description << " expected bool or integer [B,N], got " << value.scalar_type() << " " << value.sizes());
    }
    // uint8 は -1 を表せない。255 も有効な番号として残す。
    if (value.scalar_type() == torch::kUInt8) return torch::ones_like(value, torch::kBool);
    return value.scalar_type() == torch::kBool ? value : value.ne(-1);
}

bool NetworkBranch::CanExportTokenMask() const
{
    return mask_source && std::ranges::none_of(network_struct_->GetBlocks(), [](const auto& block) {
        return GetMaskHandling(block->GetModule()->GetTokenMaskHandling()) == TokenMaskHandling::kPool;
    });
}

void NetworkBranch::Execute(const anet::TensorDict& inputs, anet::TensorDict& outputs, const NetworkForwardContext& context,
    const std::vector<NetworkModuleExecutor*>* calls, const TensorDict* raw)
{
    torch::Tensor block_input;

    if (bind_terms_.empty()) {
        // 従来の統合状態と同じく、辞書順で先頭のキーにある Tensor の device を使う。
        // 同じキーにはすでに実行した branch の出力が入っていた。
        const bool first_is_input = outputs.empty()
            || (!inputs.empty() && inputs.begin()->first < outputs.begin()->first);
        block_input = torch::empty({ 0 }, first_is_input ? inputs.device() : outputs.device());
    } else {
        std::vector<torch::Tensor> term_values;
        term_values.reserve(bind_terms_.size());

        // 各項を左から評価する。積を取るtensorのrankが異なる場合は、
        // batch次元の直後へサイズ1の軸を追加し、broadcast可能なrankへ揃える。
        for (const auto& term : bind_terms_) {
            torch::Tensor term_value;
            std::string accumulated_factor;
            for (const auto& [factor, from_input] : term) {
                auto factor_value = (from_input ? inputs : outputs).Get(factor);
                if (!factor_value.has_value()) {
                    ANET_SYSTEM_ERROR(
                        "NetworkBranch '" << name_ << "' failed to execute: Input key '"
                        << factor << "' not found in TensorDict.");
                }
                if (factor_value->dim() == 0) {
                    ANET_SYSTEM_ERROR(
                        "NetworkBranch '" << name_ << "' bind factor '" << factor
                        << "' has no batch dimension. shape=" << factor_value->sizes());
                }

                if (!term_value.defined()) {
                    term_value = *factor_value;
                    accumulated_factor = factor;
                    continue;
                }
                if (term_value.size(0) != factor_value->size(0)) {
                    ANET_SYSTEM_ERROR(
                        "NetworkBranch '" << name_ << "' bind product batch size mismatch: factor '"
                        << accumulated_factor << "' shape=" << term_value.sizes() << ", factor '"
                        << factor << "' shape=" << factor_value->sizes() << ".");
                }

                torch::Tensor lhs = term_value;
                torch::Tensor rhs = *factor_value;
                while (lhs.dim() < rhs.dim()) lhs = lhs.unsqueeze(1);
                while (rhs.dim() < lhs.dim()) rhs = rhs.unsqueeze(1);
                term_value = lhs * rhs;
                accumulated_factor += "*" + factor;
            }
            term_values.push_back(term_value);
        }

        if (term_values.size() == 1) {
            block_input = term_values.front();
        } else {
            ANET_PROFILE_SCOPE(bind_concat);
            
            // 末尾feature結合は最高rankを基準にし、低rank項の中間軸をbroadcastする。
            const auto shape_source = std::max_element(term_values.begin(), term_values.end(),
                [](const auto& lhs, const auto& rhs) { return lhs.dim() < rhs.dim(); });
            const int64_t rank = shape_source->dim();
            int64_t normalized_dim = bind_concat_dim_;
            if (normalized_dim < 0) normalized_dim += rank;

            // shape列は診断時だけ必要なため、正常forwardでは整形しない。
            const auto format_term_shapes = [&term_values]() {
                std::ostringstream shapes;
                shapes << "[";
                for (size_t i = 0; i < term_values.size(); ++i) {
                    if (i > 0) shapes << ", ";
                    shapes << term_values[i].sizes();
                }
                shapes << "]";
                return shapes.str();
            };

            if (normalized_dim < 0 || normalized_dim >= rank) {
                ANET_SYSTEM_ERROR(
                    "NetworkBranch '" << name_ << "' bind_concat_dim is out of range: value="
                    << bind_concat_dim_ << ", rank=" << rank << ", term_shapes=" << format_term_shapes() << ".");
            }
            if (normalized_dim == 0) {
                ANET_SYSTEM_ERROR(
                    "NetworkBranch '" << name_ << "' bind_concat_dim must not select the batch dimension: value="
                    << bind_concat_dim_ << ", rank=" << rank << ", term_shapes=" << format_term_shapes() << ".");
            }
            const int64_t batch_size = term_values.front().size(0);
            for (size_t term_index = 0; term_index < term_values.size(); ++term_index) {
                auto& term_value = term_values[term_index];
                // batchと既存軸は変えず、不足する中間軸だけをviewで補う。
                if (normalized_dim == rank - 1 && term_value.dim() >= 2 && term_value.dim() < rank) {
                    const auto missing = rank - term_value.dim();
                    for (int64_t axis = 0; axis < missing; ++axis) term_value = term_value.unsqueeze(1);
                    auto shape = term_value.sizes().vec();
                    for (int64_t axis = 1; axis <= missing; ++axis) shape[axis] = shape_source->size(axis);
                    term_value = term_value.expand(shape);
                }
                // 非末尾結合やfeature軸を持たない項は、従来どおり不正な軸を拒否する。
                if (normalized_dim >= term_value.dim()) {
                    ANET_SYSTEM_ERROR(
                        "NetworkBranch '" << name_ << "' bind_concat_dim is out of range for term: value="
                        << bind_concat_dim_ << ", normalized_dim=" << normalized_dim
                        << ", term_index=" << term_index << ", term_rank=" << term_value.dim()
                        << ", term_shapes=" << format_term_shapes() << ".");
                }
                if (term_value.dim() == 0 || term_value.size(0) != batch_size) {
                    ANET_SYSTEM_ERROR(
                        "NetworkBranch '" << name_ << "' bind term batch size mismatch before concat: value="
                        << bind_concat_dim_ << ", rank=" << rank << ", term_shapes=" << format_term_shapes() << ".");
                }
            }
            block_input = torch::cat(term_values, normalized_dim);
        }
    }

    const auto branch_context = context.HasCapture() ? context.WithCaptureBranch(name_) : context;
    const auto& original = raw ? *raw : inputs;
    auto mask = mask_source ? mask_source->Read(original, outputs) : torch::Tensor();
    torch::Tensor output = network_struct_->Forward(block_input, branch_context, calls, &mask,
        mask_source ? &*mask_source : nullptr, &original, &outputs);
    if (mask.defined()) outputs.Set(name_ + kTokenMaskSuffix, mask);
    outputs.Set(name_, output);
}


// ======================================================
// NetworkBody / CompositeModule
// ======================================================

NetworkBody::NetworkBody(
    std::vector<std::shared_ptr<NetworkBranch>> branches,
    const anet::TensorSpecMap& specs,
    const std::vector<std::string>& raw_keys,
    std::map<std::string, std::string> output_keys)
	: branches_(std::move(branches))
    , preprocessor_(specs, raw_keys)
    , output_keys_(std::move(output_keys))
{
    for (const auto& branch : branches_) {
        register_module("branch_" + branch->GetName(), branch);
    }
}

anet::TensorDict NetworkBody::Forward(
    const anet::TensorDict& input,
    const NetworkForwardContext& context,
    const std::vector<std::vector<NetworkModuleExecutor*>>* calls)
{
    ANET_PROFILE_FUNC();

    // 前回値を破棄してから、要求を同じContext経路で各moduleへ届ける。
    auto* capture = context.GetCapture();
    if (capture) capture->Reset();
    auto inputs = preprocessor_.Format(input);
    anet::TensorDict outputs;
    for (size_t index = 0; index < branches_.size(); ++index) {
        const auto& branch = branches_[index];
        branch->Execute(inputs, outputs, context, calls ? &(*calls)[index] : nullptr, &input);
        if (capture && capture->Wants(branch->GetName())) {
            capture->Add(branch->GetName(), outputs.At(branch->GetName()).detach());
        }
    }
    if (capture) {
        const std::string_view reached = branches_.empty() ? std::string_view("<none>") : branches_.back()->GetName();
        ValidateForwardCapture(*capture, GetBranchNames(), reached);
    }

    // 指定されたマッピングに従って Head用の TensorDict を構築
    anet::TensorDict out;
    for (const auto& [head_key, branch_key] : output_keys_) {
        auto t = outputs.Get(branch_key);
        if (!t) t = inputs.Get(branch_key);
        if (t) {
            out.Set(head_key, *t);
        } else {
            ANET_SYSTEM_ERROR("NetworkBody output mapping failed: branch '" << branch_key << "' not found in DAG state.");
        }
    }
    return out;
}

anet::TensorDict NetworkBody::ForwardUpTo(const anet::TensorDict& input, const NetworkForwardContext& context,
    const std::string& branch_key)
{
    ANET_PROFILE_FUNC();

    // 依存閉包だけを計算し、要求の充足はこの部分forwardの出口で検証する。
    auto* capture = context.GetCapture();
    if (capture) capture->Reset();
    auto state = ForwardBranches(input, context, ComputeDependencyClosure(branch_key));
    if (capture) ValidateForwardCapture(*capture, GetBranchNames(), branch_key);
    return state;
}

anet::TensorDict NetworkBody::ForwardOutputs(const anet::TensorDict& input, const std::vector<std::string>& keys)
{
    ANET_PROFILE_FUNC();
    // 公開名をまとめて解決する。入力と同名の branch があれば通常の Forward と同じく branch を優先する。
    std::set<std::string> required;
    for (const auto& key : keys) {
        const auto it = output_keys_.find(key);
        if (it == output_keys_.end())
            ANET_SYSTEM_ERROR("Unknown network output '" << key << "'; expected a configured body output.");
        const auto& source = it->second;
        // branch が公開するマスクにも生成元が要る。入力を直接公開しただけなら分岐は増やさない。
        const bool mask = source.ends_with(kTokenMaskSuffix);
        for (const auto& branch : branches_) {
            const auto& name = branch->GetName();
            if (required.contains(name)) continue;
            if (name == source || (mask && name + kTokenMaskSuffix == source && branch->CanExportTokenMask()))
                required.merge(ComputeDependencyClosure(name));
        }
    }
    const auto state = ForwardBranches(input, NetworkForwardContext::GetDefault(), required);
    anet::TensorDict outputs;
    for (const auto& key : keys) outputs.Set(key, state.At(output_keys_.at(key)));
    return outputs;
}

anet::TensorDict NetworkBody::ForwardBranches(const anet::TensorDict& input, const NetworkForwardContext& context,
    const std::set<std::string>& required_branches)
{
    auto* capture = context.GetCapture();
    auto inputs = preprocessor_.Format(input);
    anet::TensorDict outputs;
    for (const auto& branch : branches_) {
        if (!required_branches.contains(branch->GetName())) continue;
        branch->Execute(inputs, outputs, context, nullptr, &input);
        if (capture && capture->Wants(branch->GetName())) {
            capture->Add(branch->GetName(), outputs.At(branch->GetName()).detach());
        }
    }
    for (const auto& [key, value] : outputs) inputs.Set(key, value);
    return inputs;
}

std::set<std::string> NetworkBody::ComputeDependencyClosure(const std::string& branch_key) const
{
    // 対象名を検証し、名前から branch を引ける表を構築
    std::map<std::string, std::shared_ptr<NetworkBranch>> branches_by_name;
    for (const auto& branch : branches_) {
        branches_by_name.emplace(branch->GetName(), branch);
    }
    if (!branches_by_name.contains(branch_key)) {
        std::ostringstream available;
        bool first = true;
        for (const auto& [name, branch] : branches_by_name) {
            (void)branch;
            if (!first) available << ", ";
            available << name;
            first = false;
        }
        ANET_SYSTEM_ERROR("Network: unknown branch_key='" << branch_key
            << "'. available_branches=[" << available.str() << "]");
    }

    // bind を逆向きに辿り、入力 key を同名 branch より優先して依存閉包を確定
    std::set<std::string> required_branches;
    std::function<void(const std::string&)> add_dependencies = [&](const std::string& name) {
        if (!required_branches.insert(name).second) return;
        const auto& branch = branches_by_name.at(name);
        const auto include_mask = [&](const auto& source) {
            if (source && !source->dependency.empty()) add_dependencies(source->dependency);
        };
        include_mask(branch->mask_source);
        for (const auto& block : branch->GetNetworkStruct()->GetBlocks()) include_mask(block->mask_source);
        for (const auto& term : branch->GetBindTerms()) {
            for (const auto& factor : term) {
                if (!factor.from_input) add_dependencies(factor.key);
            }
        }
    };
    add_dependencies(branch_key);
    return required_branches;
}

std::vector<std::string> NetworkBody::GetBranchNames() const
{
    std::vector<std::string> names;
    names.reserve(branches_.size());
    for (const auto& branch : branches_) {
        names.push_back(branch->GetName());
    }
    return names;
}


// ===========================================================================
// NetworkStructBuilder
// ===========================================================================

namespace {

struct ConfigProfileMarkerUse {
    size_t instance_seq = 0;
    std::string block_def_name;
    std::string field_key;
};

struct ConfigProfileMarker {
    std::string field_key;
    std::string group_name;
    size_t group_index = 0;
};

struct ConfigProfileBlockInstance {
    std::string block_def_name;
    std::vector<ConfigProfileMarker> markers;
};

struct ConfigProfileExpansionPlan {
    std::vector<ConfigProfileBlockInstance> instances;
    std::map<std::string, std::vector<ConfigProfileMarkerUse>> group_uses;
    std::set<std::string> used_groups;
};

static std::optional<std::string> ExtractConfigProfileMarkerGroup(const std::string& value)
{
    if (value.empty() || value[0] != '@') {
        return std::nullopt;
    }
    return value.substr(1);
}

static ConfigProfileExpansionPlan MakeConfigProfileExpansionPlan(
    const NetworkConfig& root_config, const std::string& structure_str)
{
    ConfigProfileExpansionPlan plan;
    if (structure_str.empty()) return plan;

    auto tokens = anet::SplitPipelineString(structure_str);
    std::regex re_rep(R"(\(\*(\d+)\))");

    size_t instance_seq = 0;
    for (const auto& token_raw : tokens) {
        std::string current_token = token_raw;

        int repeat_count = 1;
        std::smatch m_rep;
        if (std::regex_search(current_token, m_rep, re_rep)) {
            repeat_count = std::stoi(m_rep[1].str());
            current_token = std::regex_replace(current_token, re_rep, "");
        }

        for (int r = 0; r < repeat_count; ++r) {
            std::string block_def_name = Trim(current_token);
            if (block_def_name.empty()) continue;

            if (root_config.block_configs.find(block_def_name) == root_config.block_configs.end()) {
                throw std::runtime_error("Block definition not found: " + block_def_name);
            }
            const auto& block_cfg = root_config.block_configs.at(block_def_name);

            ConfigProfileBlockInstance instance;
            instance.block_def_name = block_def_name;

            // branch内の展開順に沿って、instanceごとのprofile markerを集計する。
            for (const auto& [field_key, value] : block_cfg.config_data.Map()) {
                const auto group_name = ExtractConfigProfileMarkerGroup(value);
                if (!group_name.has_value()) continue;
                if (group_name->empty()) {
                    ANET_SYSTEM_ERROR(
                        "Invalid config_profile marker in block '" << block_def_name
                        << "' field '" << block_cfg.config_data.GetFullKey(field_key) << "': value=\""
                        << value << "\". Expected @<group>.");
                }

                const size_t group_index = plan.group_uses[*group_name].size();
                plan.group_uses[*group_name].push_back(ConfigProfileMarkerUse{
                    .instance_seq = instance_seq,
                    .block_def_name = block_def_name,
                    .field_key = block_cfg.config_data.GetFullKey(field_key),
                });
                plan.used_groups.insert(*group_name);
                instance.markers.push_back(ConfigProfileMarker{
                    .field_key = field_key,
                    .group_name = *group_name,
                    .group_index = group_index,
                });
            }

            plan.instances.push_back(std::move(instance));
            ++instance_seq;
        }
    }

    return plan;
}

static void ValidateConfigProfileExpansionPlan(
    const std::map<std::string, ConfigProfileConfig>& config_profiles,
    const ConfigProfileExpansionPlan& plan,
    const std::string& config_prefix,
    const std::string& branch_name)
{
    for (const auto& [group_name, uses] : plan.group_uses) {
        if (config_profiles.find(group_name) == config_profiles.end()) {
            const auto& use = uses.front();
            const auto suffix = ".config_profile.[" + group_name + "]";
            std::string locations = "net" + suffix;
            if (config_prefix != "net") locations += ", " + config_prefix + suffix;
            if (!branch_name.empty()) locations += ", " + config_prefix + ".branch.[" + branch_name + "]" + suffix;
            ANET_SYSTEM_ERROR(
                "Undefined config profile group: @" << group_name
                << " used by block '" << use.block_def_name
                << "' field '" << use.field_key
                << "'. Expected a definition at " << locations << ".");
        }
    }
}

} // namespace

std::vector<std::string> anet::nn::detail::GetTokenMaskKeys(const NetworkConfig& config)
{
    std::vector<std::string> keys;
    // カタログの未使用定義は入力候補に加えない。
    for (const auto& [name, branch] : config.branches) {
        if (branch.token_mask_key) keys.push_back(*branch.token_mask_key);
        const auto plan = MakeConfigProfileExpansionPlan(config, branch.structure_str);
        for (const auto& instance : plan.instances) {
            const auto& data = config.block_configs.at(instance.block_def_name).config_data;
            if (data.Has(kTokenMaskKey)) keys.push_back(data.Get(kTokenMaskKey));
        }
    }
    return keys;
}

std::optional<TokenMaskSource> TokenMaskSource::MakeFromBlock(const ConfigData& config, const NetworkModule& module,
    const std::string& branch, const std::string& block)
{
    if (!config.Has(kTokenMaskKey)) return std::nullopt;
    const auto key = config.Get(kTokenMaskKey);
    TokenMaskSource mask{.key = key, .description = "branch=" + branch + " block=" + block + " "
        + config.GetFullKey(kTokenMaskKey) + "='" + key + "'"};
    const auto handling = GetMaskHandling(module.GetTokenMaskHandling());
    if (handling != TokenMaskHandling::kApply && handling != TokenMaskHandling::kPool) {
        ANET_SYSTEM_ERROR(mask.description << " block does not read a token mask");
    }
    if (branch.empty() || key.empty()) ANET_SYSTEM_ERROR(mask.description << " expected a branch and mask key");
    return mask;
}

std::shared_ptr<NetworkStruct> NetworkStructBuilder::Build(
    const NetworkConfig& root_config,
    const std::string& structure_str,
    std::shared_ptr<ModuleRandomSource> random_source)
{
    return Build(root_config, structure_str, root_config.config_profiles, std::move(random_source), {});
}

std::shared_ptr<NetworkStruct> NetworkStructBuilder::Build(
    const NetworkConfig& root_config,
    const std::string& structure_str,
    const std::map<std::string, ConfigProfileConfig>& config_profiles,
    std::shared_ptr<ModuleRandomSource> random_source,
    const std::string& branch_name, const TensorSpecMap& input_specs)
{
    if (structure_str.empty()) return std::make_shared<NetworkStruct>();

    std::vector<std::shared_ptr<NetworkBlock>> blocks;
    const auto expansion_plan = MakeConfigProfileExpansionPlan(root_config, structure_str);
    ValidateConfigProfileExpansionPlan(config_profiles, expansion_plan, root_config.config_prefix, branch_name);
    const auto profile_objects = CreateConfigProfileMap(config_profiles, expansion_plan.used_groups);

    std::map<std::string, int> type_counters;

    for (const auto& instance : expansion_plan.instances) {
        const auto& block_def_name = instance.block_def_name;
        const auto& block_cfg = root_config.block_configs.at(block_def_name);

        if (block_cfg.type.empty()) {
            ANET_SYSTEM_ERROR("Block type not specified for block: " << block_cfg.config_data.GetFullKey("type"));
        }
        auto factory = NetworkModuleRepository::Instance().GetFactory(block_cfg.type);
        ModuleContext ctx{ .random_source = random_source, .branch_name = branch_name };
        if (blocks.empty() && root_config.branches.contains(branch_name)) {
            // 積や別 branch の出力には元の宣言を流用できない。
            for (const auto& term : root_config.branches.at(branch_name).bind_terms) {
                if (term.size() != 1 || !input_specs.contains(term.front())
                    || !input_specs.at(term.front()).IsDiscrete()) {
                    ctx.input_specs.clear();
                    break;
                }
                ctx.input_specs.emplace(term.front(), input_specs.at(term.front()));
            }
        }
        auto effective_config = block_cfg.config_data.CreateReadScope();

        std::shared_ptr<NetworkModule> inner_module;
        if (instance.markers.empty()) {
            inner_module = factory->CreateModule(effective_config, ctx);
        } else {
            // 補間は今回の読み取り範囲だけへ適用し、元の定義を変えない。
            for (const auto& marker : instance.markers) {
                const auto& profile = *profile_objects.at(marker.group_name);
                const size_t count = expansion_plan.group_uses.at(marker.group_name).size();
                const double value = profile.GenerateValue(marker.group_index, count);
                effective_config.Set(marker.field_key, FormatDoubleForConfig(value));
            }
            inner_module = factory->CreateModule(effective_config, ctx);
        }

        auto mask = TokenMaskSource::MakeFromBlock(effective_config, *inner_module, branch_name, block_def_name);
        effective_config.RequireAllKeysRead("type=" + block_cfg.type);
        int idx = type_counters[block_def_name]++;
        std::string instance_name = block_def_name + "_" + std::to_string(idx);

        blocks.push_back(std::make_shared<NetworkBlock>(instance_name, inner_module));
        blocks.back()->mask_source = std::move(mask);
    }
    return std::make_shared<NetworkStruct>(std::move(blocks));
}


// ======================================================
// NetworkBodyBuilder
// ======================================================

std::shared_ptr<NetworkBody> NetworkBodyBuilder::Build(
    const NetworkConfig& config,
    const anet::TensorSpecMap& input_specs,
    std::shared_ptr<ModuleRandomSource> random_source)
{
    std::map<std::string, std::shared_ptr<NetworkBranch>> all_branches;
    std::map<std::string, int> in_degree;
    std::map<std::string, std::vector<std::string>> adj;
    std::vector<std::string> all_raw_keys;
    std::set<std::string> bound_input_keys;

    // 各ブランチの生成と初期化
    for (const auto& [b_name, b_cfg] : config.branches) {
        const auto effective_profiles = MergeConfigProfileConfig(config.config_profiles, b_cfg.config_profiles);
        auto engine = NetworkStructBuilder::Build(
            config, b_cfg.structure_str, effective_profiles, random_source, b_name, input_specs);
        auto bindings = ResolveNetworkBindTerms(b_cfg.bind_terms, input_specs);
        all_branches[b_name] = std::make_shared<NetworkBranch>(
            b_name, std::move(bindings), b_cfg.bind_concat_dim, engine);
        if (b_cfg.token_mask_key) {
            all_branches.at(b_name)->mask_source = TokenMaskSource{.key = *b_cfg.token_mask_key,
                .description = config.config_prefix + ".branch.[" + b_name + "]." + kTokenMaskKey + "='" + *b_cfg.token_mask_key + "'"};
        }
        in_degree[b_name] = 0;

        for (const auto& rk : b_cfg.raw_keys) {
            all_raw_keys.push_back(rk);
        }
    }

    // 依存関係（エッジ）の構築
    for (const auto& [b_name, b_cfg] : config.branches) {
        const auto& blocks = all_branches.at(b_name)->GetNetworkStruct()->GetBlocks();
        for (const auto& term : all_branches.at(b_name)->GetBindTerms()) {
            for (const auto& [bind_key, from_input] : term) {
                if (from_input) {
                    // Envからの入力（依存なし）
                    bound_input_keys.insert(bind_key);
                    const auto& spec = input_specs.at(bind_key);
                    const bool single_discrete_vector = spec.type == SpaceType::Vector
                        && spec.shape.size() == 1 && spec.shape.front() == 1;
                    const bool folds_stack_axis = (spec.type == SpaceType::Grid || single_discrete_vector) && spec.IsDiscrete()
                        && std::ranges::find(all_raw_keys, bind_key) == all_raw_keys.end();
                    if (spec.has_stack_axis && !folds_stack_axis && !blocks.empty()
                        && !blocks.front()->GetModule()->HandlesStackAxis()) {
                        const auto& module_name = blocks.front()->GetName();
                        LOG::warn_once(config.config_prefix + "/" + b_name + "/" + bind_key)
                            << "Network branch='" << b_name << "' first module='" << module_name
                            << "' does not declare handling the stack axis of input key='" << bind_key
                            << "' shape=" << torch::IntArrayRef(spec.shape) << ".";
                    }
                    continue;
                } else if (all_branches.find(bind_key) != all_branches.end()) {
                    // 他のブランチからの入力（依存あり）
                    adj[bind_key].push_back(b_name);
                    in_degree[b_name]++;
                } else {
                    ANET_SYSTEM_ERROR(
                        "NetworkBodyBuilder: Branch '" << b_name << "' requires unknown input key '"
                        << bind_key << "'. Check your 'bind' configuration.");
                }
            }
        }
    }

    // bind と同じ優先順で参照元を固定し、公開マスクの依存先は生成元の branch にする。
    std::set<std::string> mask_inputs;
    std::set<std::string> used_masks;
    for (const auto& [name, branch] : all_branches) {
        const auto resolve = [&](TokenMaskSource& source) {
            const auto& key = source.key;
            if (key.empty()) ANET_SYSTEM_ERROR(source.description << " expected a nonempty key");
            if (input_specs.contains(key)) {
                mask_inputs.insert(key);
                const auto& spec = input_specs.at(key);
                if (!c10::isIntegralType(spec.dtype, true)) {
                    ANET_SYSTEM_ERROR(source.description << " expected bool or integer, got " << spec.dtype);
                }
                if (spec.dtype != torch::kBool && (spec.min_values.empty() || std::ranges::min(spec.min_values) > -1)) {
                    const auto lower = spec.min_values.empty() ? "unset" : std::to_string(std::ranges::min(spec.min_values));
                    LOG::warn_once(source.description + "/" + lower)
                        << source.description << " input does not declare -1 as a missing value, lower=" << lower;
                }
                return;
            }
            source.dependency = key;
            if (key.ends_with(kTokenMaskSuffix)) {
                source.dependency = key.substr(0, key.size() - std::string_view(kTokenMaskSuffix).size());
                if (!all_branches.contains(source.dependency) || !all_branches.at(source.dependency)->CanExportTokenMask()) {
                    ANET_SYSTEM_ERROR(source.description << " branch does not export a token mask");
                }
                used_masks.insert(key);
            }
            if (!all_branches.contains(source.dependency)) ANET_SYSTEM_ERROR(source.description << " unknown mask key");
            if (source.dependency == name) ANET_SYSTEM_ERROR(source.description << " cyclic mask dependency");
            adj[source.dependency].push_back(name);
            ++in_degree[name];
        };
        if (branch->mask_source) resolve(*branch->mask_source);
        for (const auto& block : branch->GetNetworkStruct()->GetBlocks()) {
            if (block->mask_source) resolve(*block->mask_source);
        }
    }
    for (const auto& [key, value] : config.output_keys) used_masks.insert(value);
    for (const auto& [name, branch] : all_branches) {
        if (!branch->mask_source) continue;
        bool consumed = false;
        for (const auto& block : branch->GetNetworkStruct()->GetBlocks()) {
            const auto handling = GetMaskHandling(block->GetModule()->GetTokenMaskHandling());
            const auto definition = block->GetName().substr(0, block->GetName().rfind('_'));
            if (handling == TokenMaskHandling::kUndeclared) {
                LOG::warn_once(branch->mask_source->description + "/" + definition)
                    << branch->mask_source->description << " undeclared token mask handling for " << definition;
            }
            if (!block->mask_source && (handling == TokenMaskHandling::kApply || handling == TokenMaskHandling::kPool)) consumed = true;
            if (handling == TokenMaskHandling::kPool) break;
        }
        if (!consumed && !used_masks.contains(name + kTokenMaskSuffix)) {
            LOG::warn_once(branch->mask_source->description) << branch->mask_source->description << " token mask is unused";
        }
    }

    // トポロジカルソート (Kahn's algorithm)
    std::queue<std::string> q;
    for (const auto& [b_name, deg] : in_degree) {
        if (deg == 0) q.push(b_name);
    }

    std::vector<std::shared_ptr<NetworkBranch>> sorted_branches;
    while (!q.empty()) {
        std::string u = q.front();
        q.pop();
        sorted_branches.push_back(all_branches[u]);

        for (const auto& v : adj[u]) {
            in_degree[v]--;
            if (in_degree[v] == 0) {
                q.push(v);
            }
        }
    }

    // 循環参照のチェック
    if (sorted_branches.size() != all_branches.size()) {
        ANET_SYSTEM_ERROR("NetworkBodyBuilder: Cycle detected in branch bindings! Check for circular dependencies in configuration.");
    }

    // bind も direct body output も参照しない入力だけを、構成確認用の診断として一度警告する。
    std::set<std::string> direct_output_keys;
    for (const auto& [head_key, source_key] : config.output_keys) {
        (void)head_key;
        if (input_specs.find(source_key) != input_specs.end()) {
            direct_output_keys.insert(source_key);
        }
    }
    for (const auto& [input_key, spec] : input_specs) {
        (void)spec;
        if (bound_input_keys.find(input_key) == bound_input_keys.end()
            && direct_output_keys.find(input_key) == direct_output_keys.end()) {
            if (mask_inputs.contains(input_key)) {
                all_raw_keys.push_back(input_key);
                continue;
            }
            LOG::warn_once(input_key) << "NetworkBodyBuilder: input key '" << input_key
                << "' is present in input_specs but not bound by any branch and not mapped directly by net.body.output.";
        }
    }

    return std::make_shared<NetworkBody>(sorted_branches, input_specs, all_raw_keys, config.output_keys);
}


// ======================================================
// Network
// ======================================================

Network::Network(
    const NetworkConfig& config, const anet::TensorSpecMap& input_specs, std::shared_ptr<NetworkHeadFactory> head_factory,
    std::shared_ptr<NetworkBody> body, std::shared_ptr<NetworkHead> head, anet::seed_t construction_seed)
    : config_(config)
    , input_specs_(input_specs)
    , head_factory_(head_factory)
    , body_(std::move(body))
    , head_(std::move(head))
    , construction_seed_(construction_seed)
{
    register_module("body", body_);
    if (head_) register_module("head", head_);
    // Builder の dummy forward 後なので、全 lazy module の SN 有無を一度だけ確定できる。
    has_spectral_norm_ = !GetSpectralNormEntries().empty();
}

// 既定経路と準備済み経路で、Body・Head・精度保護の計算を共用する。
static anet::TensorDict RunForward(
    NetworkBody& body, const anet::TensorDict& input, const NetworkForwardContext& context,
    const std::vector<std::vector<NetworkModuleExecutor*>>* body_calls, NetworkHeadExecutor* head_call)
{
    //  Body部を実行 (ここはAMPが有効ならFP16で高速処理される)
    auto features = body.Forward(input, context, body_calls);

    // Head部を実行
    if (head_call) {
        // Head部では特徴量が置かれた device の AMP を強制OFF（外側の設定を無効化）にする。
        anet::Autocast disable_amp(features.device(), false, torch::kFloat32);

        // Bodyから出てきたTensorはBF16になっているかもしれないのでキャストしてHeadに流し込む
        auto output = head_call->Forward(features.To(torch::kFloat32), context.WithCapture(nullptr));
        // Head の公開キーを保ち、Body の特徴量は元の dtype・勾配接続のまま共有する。
        for (const auto& [key, value] : features) {
            if (!output.Contains(key)) output.Set(key, value);
        }
        return output;
    } else {
		// Headが無い場合はBodyの出力をそのまま返す
        return features;
    }
}

anet::TensorDict Network::Forward(
    const anet::TensorDict& input,
    ForwardCapture* capture)
{
    ANET_PROFILE_FUNC();
    return RunForward(*body_, input, NetworkForwardContext::GetDefault().WithCapture(capture), nullptr, head_.get());
}

anet::TensorDict Network::ForwardUpTo(const anet::TensorDict& input, const std::string& branch_key, ForwardCapture* capture)
{
    return body_->ForwardUpTo(input, NetworkForwardContext::GetDefault().WithCapture(capture), branch_key);
}

anet::TensorDict Network::ForwardOutputs(const anet::TensorDict& input, const std::vector<std::string>& keys)
{
    return body_->ForwardOutputs(input, keys);
}

NetworkForwardCallInfo NetworkForwardCallInfo::WithRowMapping(
    std::optional<NetworkForwardRowMapping> row_mapping) const
{
    auto params = params_;
    params.row_mapping.reset();
    if (row_mapping) params.row_mapping.emplace(std::move(*row_mapping));
    return NetworkForwardCallInfo(std::move(params));
}

struct NetworkForwardExecutor::Impl {
    explicit Impl(std::shared_ptr<Network> owner)
        : network(std::move(owner)), config(NetworkForwardConfig::GetDefault()), head_call(network->head_.get()) {}
    Impl(std::shared_ptr<Network> owner, const NetworkForwardConfig& requested_config,
        NetworkForwardClock clock_kind, std::shared_ptr<NetworkForwardState> state)
        : network(std::move(owner))
        , config(requested_config.key, requested_config.GetConfigData().CreateReadScope())
        , state(std::move(state))
    {
        ANET_PROFILE_SCOPE_FULL(prepare, "NetworkForwardExecutor::Create");
        // 各具象部品が解釈結果を所有し、共通層は具体型や設定の意味を扱わない。
        for (const auto& branch : network->body_->GetBranches()) {
            auto& calls = body_calls.emplace_back();
            network->body_->VisitBranchModules(branch, [&](const auto&, const auto& module) {
                auto prepared = module->CreateExecutor(config, clock_kind);
                calls.push_back(prepared ? prepared.get() : module.get());
                if (prepared) owned_modules.push_back(std::move(prepared));
            });
        }
        call_table = &body_calls;
        if (network->head_) {
            owned_head = network->head_->CreateExecutor(config, clock_kind);
            head_call = owned_head ? owned_head.get() : network->head_.get();
        }
        config.GetConfigData().RequireAllKeysRead();
    }
    NetworkForwardContext MakeContext(const NetworkForwardCallInfo& info) const
    {
        // 参照の組み立てだけを行い、抽選・箱の更新・Tensor計算は計算部品へ残す。
        return NetworkForwardContext(state.get(), info);
    }

    const std::shared_ptr<Network> network;
    const NetworkForwardConfig config; ///< 準備済み部品が借用する設定と読み取り範囲を所有する。
    const std::shared_ptr<NetworkForwardState> state;
    std::vector<std::unique_ptr<NetworkModuleExecutor>> owned_modules;
    std::vector<std::vector<NetworkModuleExecutor*>> body_calls;
    const std::vector<std::vector<NetworkModuleExecutor*>>* call_table = nullptr; ///< 自身のbody_callsを指す。既定経路ではnullptr。
    std::unique_ptr<NetworkHeadExecutor> owned_head;
    NetworkHeadExecutor* head_call = nullptr; ///< networkが所有するHead、またはowned_headを借用する。
};

std::shared_ptr<NetworkForwardExecutor> Network::CreateForwardExecutor(
    const NetworkForwardConfig& config, NetworkForwardClock clock_kind, anet::seed_t seed)
{
    ANET_PROFILE_FUNC();
    auto owner = std::static_pointer_cast<Network>(shared_from_this());
    std::unique_ptr<NetworkForwardExecutor::Impl> impl;
    // 既定要求は部品の準備・箱・RNGを作らず、同じ計算経路へ直接接続する。
    if (config.IsDefault()) {
        impl = std::make_unique<NetworkForwardExecutor::Impl>(std::move(owner));
    } else {
        auto state = std::make_shared<NetworkForwardState>(seed);
        impl = std::make_unique<NetworkForwardExecutor::Impl>(std::move(owner), config, clock_kind, std::move(state));
    }
    return std::shared_ptr<NetworkForwardExecutor>(new NetworkForwardExecutor(std::move(impl)));
}

NetworkForwardExecutor::NetworkForwardExecutor(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

NetworkForwardExecutor::~NetworkForwardExecutor() = default;

anet::TensorDict NetworkForwardExecutor::Forward(
    const anet::TensorDict& input, const NetworkForwardCallInfo& info,
    ForwardCapture* capture)
{
    ANET_PROFILE_FUNC();
    const auto context = impl_->MakeContext(info).WithCapture(capture);
    return RunForward(*impl_->network->body_, input, context, impl_->call_table, impl_->head_call);
}

std::vector<NetworkNoisyParameterEntry> Network::GetNoisyParameterEntries() const
{
    ANET_PROFILE_FUNC();
    std::vector<NetworkNoisyParameterEntry> result;
    // Body の所有単位を辿り、計算部品が列挙した対応へ所属 branch だけを付ける。
    for (const auto& branch : body_->GetBranches()) {
        body_->VisitBranchModules(branch, [&](const auto&, const auto& module) {
            for (auto entry : module->GetNoisyParameterEntries()) {
                entry.branch = branch->GetName();
                result.push_back(std::move(entry));
            }
        });
    }
    // Head の射影も同じ対応として返し、利用先で readout 群へ分類できるようにする。
    if (head_) {
        for (auto entry : head_->GetNoisyParameterEntries()) result.push_back(std::move(entry));
    }
    return result;
}

torch::Tensor Network::ComputeNoisyParameterStatistics(const std::string& feature_key) const
{
    ANET_PROFILE_FUNC();
    torch::NoGradGuard no_grad;
    const auto feature_branches = body_->ComputeDependencyClosure(feature_key);
    const auto entries = GetNoisyParameterEntries();
    const auto device = entries.empty() ? torch::Device(torch::kCPU) : entries.front().sigma.device();
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const auto nan = torch::full({}, std::numeric_limits<float>::quiet_NaN(), options);
    std::array<int64_t, 4> counts{};
    std::array<torch::Tensor, 4> absolute;
    std::array<torch::Tensor, 4> sigma_squared;
    std::array<torch::Tensor, 4> mean_squared;
    for (size_t group = 0; group < 4; ++group) {
        absolute[group] = torch::zeros({}, options);
        sigma_squared[group] = torch::zeros({}, options);
        mean_squared[group] = torch::zeros({}, options);
    }
    std::unordered_map<const c10::TensorImpl*, SpectralNormEntry> spectral;
    for (const auto& entry : GetSpectralNormEntries()) spectral.emplace(entry.weight.unsafeGetTensorImpl(), entry);
    // sigma を持つ射影の対応する mu だけを集計し、非 Noisy 層の大きさを分母へ混ぜない。
    for (const auto& entry : entries) {
        const size_t group = (feature_branches.contains(entry.branch) ? 0 : 2) + (entry.is_bias ? 1 : 0);
        const auto sigma = entry.sigma.detach().to(torch::kFloat32);
        const auto mean = entry.mean.detach().to(torch::kFloat32);
        counts[group] += sigma.numel();
        absolute[group].add_(sigma.abs().sum());
        sigma_squared[group].add_(sigma.square().sum());
        auto squared = mean.square().sum();
        // SN の永続 buffer を更新せず、既存 parameter norm と同じ実効 mu に換算する。
        if (const auto found = spectral.find(entry.mean.unsafeGetTensorImpl()); found != spectral.end()) {
            const auto& sn = found->second;
            const auto raw = ComputeEntrySpectralSigma(sn);
            const auto denominator = ComputeSpectralDenominator(sn.mode, raw);
            squared = squared / denominator.square();
        }
        mean_squared[group].add_(squared);
    }
    std::vector<torch::Tensor> values;
    for (size_t group = 0; group < 4; ++group) {
        values.push_back(counts[group] > 0 ? absolute[group] / counts[group] : nan);
    }
    // 分母ゼロは ratio だけを未成立にし、成立している mean-abs を失わせない。
    for (size_t group = 0; group < 4; ++group) {
        values.push_back(counts[group] > 0
            ? torch::where(mean_squared[group].gt(0), (sigma_squared[group] / mean_squared[group]).sqrt(), nan)
            : nan);
    }
    return torch::stack(values);
}

NetworkParameterSplit Network::GetParameterSplit(const std::string& feature_key) const
{
    ANET_PROFILE_FUNC();
    const auto closure = body_->ComputeDependencyClosure(feature_key);
    NetworkParameterSplit result;
    // Headは常にreadoutとし、学習対象だけを元のparameter identityで返す。
    const auto append = [](const torch::nn::Module& module, std::vector<torch::Tensor>& output) {
        for (const auto& parameter : module.parameters()) if (parameter.requires_grad()) output.push_back(parameter);
    };
    for (const auto& branch : body_->GetBranches()) {
        append(*branch, closure.contains(branch->GetName()) ? result.feature : result.readout);
    }
    if (head_) append(*head_, result.readout);
    return result;
}

NetworkParameterNormSplit Network::ComputeParameterNormSplit(const std::string& feature_key) const
{
    ANET_PROFILE_FUNC();
    torch::NoGradGuard no_grad;
    const auto feature_branches = body_->ComputeDependencyClosure(feature_key);

    // Networkが通常どおり単一deviceへ配置されている前提で、空群用scalarのdeviceを確定する。
    torch::Device device(torch::kCPU);
    const auto all_parameters = parameters();
    if (!all_parameters.empty()) {
        device = all_parameters.front().device();
    } else {
        const auto all_buffers = buffers();
        if (!all_buffers.empty()) device = all_buffers.front().device();
    }
    const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    auto feature_squared_norm = torch::zeros({}, options);
    auto readout_squared_norm = torch::zeros({}, options);
    auto feature_effective_squared_norm = torch::zeros({}, options);
    auto readout_effective_squared_norm = torch::zeros({}, options);
    auto invalid_count = torch::zeros({}, options);
    torch::Tensor sigma_feature_max;
    torch::Tensor sigma_readout_max;

    // sigma は別の診断で扱い、既存の parameter norm の母集団へ入れない。
    std::unordered_set<const c10::TensorImpl*> noisy_sigma_ids;
    for (const auto& entry : GetNoisyParameterEntries()) noisy_sigma_ids.insert(entry.sigma.unsafeGetTensorImpl());

    const auto accumulate = [&noisy_sigma_ids](const torch::nn::Module& module, torch::Tensor& squared_norm) {
        for (const auto& parameter : module.parameters()) {
            if (!parameter.requires_grad() || noisy_sigma_ids.contains(parameter.unsafeGetTensorImpl())) continue;
            squared_norm.add_(parameter.detach().to(torch::kFloat32).square().sum());
        }
    };

    const auto accumulate_spectral = [&invalid_count](
        const SpectralNormEntry& entry,
        torch::Tensor& effective_squared_norm,
        torch::Tensor& sigma_max) {
        const auto sigma_raw = ComputeEntrySpectralSigma(entry);
        const auto sigma_report = entry.mode == WeightNormMode::kSpectralCap
            ? sigma_raw.abs()
            : sigma_raw;
        const auto denominator = ComputeSpectralDenominator(entry.mode, sigma_raw);

        // parameter norm の既存契約に合わせ、学習対象weightだけを実効値へ置換する。
        if (entry.weight.requires_grad()) {
            const auto raw_squared_norm = entry.weight.detach().to(torch::kFloat32).square().sum();
            effective_squared_norm.sub_(raw_squared_norm);
            effective_squared_norm.add_(raw_squared_norm / denominator.square());
        }

        sigma_max = sigma_max.defined() ? torch::maximum(sigma_max, sigma_report) : sigma_report;
        invalid_count.add_(IsSpectralSigmaInvalid(entry.mode, sigma_raw).to(torch::kFloat32));
    };

    // branchを依存閉包の内外で分け、headは常にreadoutへ帰属させる。
    for (const auto& branch : body_->GetBranches()) {
        const bool is_feature = feature_branches.contains(branch->GetName());
        auto& squared_norm = is_feature ? feature_squared_norm : readout_squared_norm;
        auto& effective_squared_norm = is_feature
            ? feature_effective_squared_norm
            : readout_effective_squared_norm;
        auto& sigma_max = is_feature ? sigma_feature_max : sigma_readout_max;
        accumulate(*branch, squared_norm);
        accumulate(*branch, effective_squared_norm);

        body_->VisitBranchModules(branch, [&](const auto&, const auto& module) {
            for (const auto& entry : module->GetSpectralNormEntries()) {
                accumulate_spectral(entry, effective_squared_norm, sigma_max);
            }
        });
    }
    if (head_) {
        accumulate(*head_, readout_squared_norm);
        accumulate(*head_, readout_effective_squared_norm);
    }

    const auto nan = torch::full({}, std::numeric_limits<float>::quiet_NaN(), options);
    if (!sigma_feature_max.defined()) sigma_feature_max = nan.clone();
    if (!sigma_readout_max.defined()) sigma_readout_max = nan.clone();

    return NetworkParameterNormSplit{
        .feature = feature_squared_norm.sqrt(),
        .readout = readout_squared_norm.sqrt(),
        .feature_effective = feature_effective_squared_norm.clamp_min(0.0).sqrt(),
        .readout_effective = readout_effective_squared_norm.clamp_min(0.0).sqrt(),
        .sigma_feature_max = sigma_feature_max,
        .sigma_readout_max = sigma_readout_max,
        .invalid_count = invalid_count,
    };
}

torch::Tensor Network::ComputeSpectralNormValidity() const
{
    torch::NoGradGuard no_grad;
    const auto entries = GetSpectralNormEntries();
    torch::Device device(torch::kCPU);
    if (!entries.empty()) {
        device = entries.front().weight.device();
    } else {
        const auto all_parameters = parameters();
        if (!all_parameters.empty()) {
            device = all_parameters.front().device();
        } else {
            const auto all_buffers = buffers();
            if (!all_buffers.empty()) device = all_buffers.front().device();
        }
    }
    auto invalid_count = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    for (const auto& entry : entries) {
        const auto sigma = ComputeEntrySpectralSigma(entry);
        invalid_count.add_(IsSpectralSigmaInvalid(entry.mode, sigma).to(torch::kFloat32));
    }
    return invalid_count;
}

std::vector<SpectralNormEntry> Network::GetSpectralNormEntries() const
{
    std::vector<SpectralNormEntry> entries;
    for (const auto& branch : body_->GetBranches()) {
        body_->VisitBranchModules(branch, [&](const auto& block, const auto& module) {
            for (auto entry : module->GetSpectralNormEntries()) {
                entry.name = branch->GetName() + "." + block->GetName() + "." + entry.name;
                entries.push_back(std::move(entry));
            }
        });
    }
    return entries;
}

std::vector<std::string> Network::GetBranchNames() const
{
    return body_->GetBranchNames();
}

std::optional<anet::TensorDictFunction> Network::GetTensorDictFunction(const std::string& key)
{
    // Headが無い Network では Function key として forward だけを公開する
    if (!head_) {
        if (key != "forward") return std::nullopt;

        return [this](const anet::TensorDict& state_input) -> anet::TensorDict {
            torch::NoGradGuard grad_guard;

            // Bodyのみ実行し、Network::Forward の Headなし経路と同じ出力を返す
            return this->body_->Forward(state_input, anet::nn::NetworkForwardContext::GetDefault());
        };
    }

    // Headが指定されたキーの機能(関数)を持ってい無ければ無し
    auto head_func = head_->GetTensorDictFunction(key);
    if (!head_func) {
        return std::nullopt;
    }

    //  Bodyの実行を内包したクロージャ(ラムダ)を返す
    return [this, h_func = *head_func](const anet::TensorDict& state_input) -> anet::TensorDict {
        torch::NoGradGuard grad_guard;

        // Bodyを実行 (ここはAMPが有効ならFP16で高速処理される)
        anet::TensorDict features = this->body_->Forward(state_input, anet::nn::NetworkForwardContext::GetDefault());

        // 関数実行時もHead扱いの処理なので、特徴量側の device で確実にAMPを切る
        anet::Autocast disable_amp(features.device(), false, torch::kFloat32);

        // 抽出された特徴量DictをHeadの関数に渡して結果を返す
        return h_func(features.To(torch::kFloat32));
        };
}

std::unique_ptr<anet::graphviz::GraphViz> Network::MakeGraphViz(const NetworkGraphVizConfig& viz_config) const
{
    ValidateNetworkGraphVizConfig(viz_config, "NetworkGraphVizConfig");

    auto tree = std::make_unique<anet::graphviz::Tree>("Network", ToGraphVizLayoutDirection(viz_config));
    RegisterNetworkGraphVizStyles(*tree);

    std::unordered_map<std::string, std::string> input_nodes;
    for (const auto& [key, spec] : input_specs_) {
        const std::string node_id = MakeDotNodeId("input", key);
        auto& node = tree->AddNode(node_id, "input");
        node.label.SetTitle("input: " + key);
        if (viz_config.show_tensor_specs) {
            AddTensorSpecAttrs(node.label, spec);
        }
        input_nodes[key] = node_id;
    }

    std::unordered_map<std::string, std::string> branch_output_nodes;
    // 通常の bind とは別に、実際にマスクを指定した branch または block に線を引く。
    const auto connect_mask = [&](const std::optional<TokenMaskSource>& source, const std::string& target) {
        if (!source) return;
        const auto& nodes = source->dependency.empty() ? input_nodes : branch_output_nodes;
        tree->AddEdge(nodes.at(source->key), target).label.SetText(std::string(kTokenMaskKey) + "=" + source->key);
    };
    for (const auto& branch : body_->GetBranches()) {
        const std::string branch_name = branch->GetName();
        const std::string branch_id = MakeDotNodeId("branch", branch_name);
        auto& branch_node = tree->AddNode(branch_id, viz_config.cluster_branches ? "branch" : "default");
        branch_node.label.SetTitle("branch: " + branch_name);
        if (viz_config.show_branch_config) {
            auto branch_config_it = config_.branches.find(branch_name);
            if (branch_config_it != config_.branches.end()) {
                const auto& branch_config = branch_config_it->second;
                branch_node.label.AddAttr("auto_format", branch_config.auto_format ? "true" : "false");
                branch_node.label.AddAttr("raw_keys", FormatStringVector(branch_config.raw_keys));
                branch_node.label.AddAttr("bind_concat_dim", branch_config.bind_concat_dim);
            }
        }

        for (const auto& bind_term : branch->GetBindTerms()) {
            for (const auto& bind_factor : bind_term) {
                const auto& nodes = bind_factor.from_input ? input_nodes : branch_output_nodes;
                auto& edge = tree->AddEdge(nodes.at(bind_factor.key), branch_id);
                edge.label.SetText(bind_factor.key);
            }
        }

        connect_mask(branch->mask_source, branch_id);
        std::string prev_id = branch_id;
        int block_index = 0;
        body_->VisitBranchModules(branch, [&](const auto& block, const auto& module) {
            const std::string block_id = MakeDotNodeId(
                "block",
                branch_name + "." + block->GetName() + "." + std::to_string(block_index++));
            auto& block_node = tree->AddNode(block_id, "block");
            block_node.label.SetTitle(block->GetName());
            connect_mask(block->mask_source, block_id);

            if (viz_config.show_param_shapes) {
                const auto current_config = module->GetCurrentConfigData();
                for (const auto& [key, value] : current_config.Map()) {
                    AddConfigAttr(block_node.label, key, value, viz_config.float_precision);
                }
            }

            if (viz_config.show_param_count) {
                int64_t param_count = 0;
                for (const auto& param : block->parameters(true)) {
                    param_count += param.numel();
                }
                block_node.label.AddAttr("params", param_count);
            }

            tree->AddEdge(prev_id, block_id);
            prev_id = block_id;
        });
        branch_output_nodes[branch_name] = prev_id;
        if (branch->CanExportTokenMask()) branch_output_nodes[branch_name + kTokenMaskSuffix] = prev_id;
    }

    std::vector<std::string> body_output_nodes;
    for (const auto& [head_key, branch_key] : body_->GetOutputKeys()) {
        const std::string output_id = MakeDotNodeId("output", head_key);
        auto& output_node = tree->AddNode(output_id, "output");
        output_node.label.SetTitle("body output: " + head_key);
        output_node.label.AddAttr("from", branch_key);

        auto branch_it = branch_output_nodes.find(branch_key);
        auto input_it = input_nodes.find(branch_key);
        if (branch_it != branch_output_nodes.end()) {
            tree->AddEdge(branch_it->second, output_id);
        } else if (input_it != input_nodes.end()) {
            tree->AddEdge(input_it->second, output_id);
        }
        body_output_nodes.push_back(output_id);
    }

    if (head_) {
        const std::string head_id = "head";
        auto& head_node = tree->AddNode(head_id, "head");
        head_node.label.SetTitle("Head");
        const auto head_info = head_->GetGraphVizInfo();
        AddHeadGraphVizInfo(head_node.label, head_info, viz_config);

        if (!body_output_nodes.empty()) {
            for (const auto& output_id : body_output_nodes) {
                tree->AddEdge(output_id, head_id);
            }
        } else {
            for (const auto& [_, branch_output_id] : branch_output_nodes) {
                tree->AddEdge(branch_output_id, head_id);
            }
        }

        for (const auto& output : head_info.outputs) {
            const std::string output_id = MakeDotNodeId("head_output", output.name);
            auto& output_node = tree->AddNode(output_id, "head_output");
            output_node.label.SetTitle("output: " + output.name);
            if (viz_config.show_head_info && !output.shape.empty()) {
                output_node.label.AddAttr("shape", FormatInt64Vector(output.shape));
            }
            tree->AddEdge(head_id, output_id);
        }
    }

    return tree;
}

std::shared_ptr<Network> Network::Clone(std::optional<torch::Device> device) const
{
    ANET_PROFILE_FUNC();

    // デバイス指定がない場合は、自身のパラメータが乗っているデバイスに合わせる
    torch::Device target_device = torch::kCPU;
    if (device.has_value()) {
        target_device = *device;
    } else {
        auto params = this->parameters();
        if (!params.empty()) {
            target_device = params[0].device();
        }
    }

    // config と input_specs を元に新しいインスタンスを再構築する
    auto cloned_net = NetworkBuilder::BuildNetwork(config_, input_specs_, head_factory_, construction_seed_, target_device);

    // デバイス移動
    cloned_net->to(target_device);

    // 現在の重みとバッファを完全にコピー
    this->CopyTo(*cloned_net);
    return cloned_net;
}

static auto GetNetworkTensorMaps(const Network& source, Network& target, bool buffers)
{
    // Debug の assert は式を診断文に出すので、parameter と buffer の式名を保つ。
    if (buffers) {
        auto src_buffers = source.named_buffers(true);
        auto dst_buffers = target.named_buffers(true);
        ANET_ASSERT(src_buffers.size() == dst_buffers.size());
        return std::pair{std::move(src_buffers), std::move(dst_buffers)};
    }
    auto src_params = source.named_parameters(true);
    auto dst_params = target.named_parameters(true);
    ANET_ASSERT(src_params.size() == dst_params.size());
    return std::pair{std::move(src_params), std::move(dst_params)};
}

// 次の名前を引く前に対を処理し、途中で失敗してもコピー済みの値を保つ。
static void ForEachMatchedNetworkTensor(const auto& source, const auto& target, const auto& visit)
{
    for (const auto& item : source) {
        visit(item.value(), target[item.key()]);
    }
}

void Network::CopyTo(Network& target) const
{
    ANET_PROFILE_FUNC();
    torch::NoGradGuard no_grad;

    for (const bool buffers : {false, true}) {
        const auto [source, destination] = GetNetworkTensorMaps(*this, target, buffers);
        ForEachMatchedNetworkTensor(source, destination, [](const auto& src, const auto& dst) {
            dst.copy_(src);
        });
    }
}

void Network::SoftCopyTo(Network& target, double tau) const
{
    ANET_PROFILE_FUNC();
    torch::NoGradGuard no_grad;

    const bool has_spectral_norm = has_spectral_norm_ || target.has_spectral_norm_;
    const bool valid_tau = std::isfinite(tau)
        && ((tau >= 0.0 && tau <= kSpectralNormMaxSoftUpdateTau) || tau == 1.0);
    if (has_spectral_norm && !valid_tau) {
        ANET_SYSTEM_ERROR("Network::SoftCopyTo invalid tau=" << tau
            << " for spectral normalization; expected finite tau in [0, 0.1] or tau=1.");
    }
    // SN buffer の再正規化が必要な構成だけ、entry walk を実行する。
    const auto target_sn_entries = target.has_spectral_norm_
        ? target.GetSpectralNormEntries()
        : std::vector<SpectralNormEntry>{};

    // パラメータのブレンド: target = tau * src + (1 - tau) * target
    const auto [src_params, dst_params] = GetNetworkTensorMaps(*this, target, false);
    std::vector<torch::Tensor> src_param_tensors;
    std::vector<torch::Tensor> dst_param_tensors;
    src_param_tensors.reserve(src_params.size());
    dst_param_tensors.reserve(src_params.size());
    ForEachMatchedNetworkTensor(src_params, dst_params, [&](const auto& src, const auto& dst) {
        src_param_tensors.push_back(src);
        dst_param_tensors.push_back(dst);
    });
    if (!dst_param_tensors.empty()) {
        torch::_foreach_lerp_(dst_param_tensors, src_param_tensors, tau);
    }

    // バッファのブレンド
    const auto [src_buffers, dst_buffers] = GetNetworkTensorMaps(*this, target, true);
    std::vector<torch::Tensor> src_float_buffers;
    std::vector<torch::Tensor> dst_float_buffers;
    src_float_buffers.reserve(src_buffers.size());
    dst_float_buffers.reserve(src_buffers.size());
    ForEachMatchedNetworkTensor(src_buffers, dst_buffers, [&](const auto& src, const auto& dst) {
        if (src.is_floating_point()) {
            src_float_buffers.push_back(src);
            dst_float_buffers.push_back(dst);
        } else {
            dst.copy_(src);
        }
    });
    if (!dst_float_buffers.empty()) {
        torch::_foreach_lerp_(dst_float_buffers, src_float_buffers, tau);
    }

    if (!target_sn_entries.empty()) {
        ANET_PROFILE_SCOPE(spectral_norm_buffers);
            // soft update 後も次回 forward が単位ベクトルを前提にできるよう buffer を復元する。
        for (const auto& entry : target_sn_entries) {
            entry.u.copy_(NormalizeSpectralVector(entry.u));
            entry.v.copy_(NormalizeSpectralVector(entry.v));
        }
    }
}


// ======================================================
// NetworkModuleRepository & Standard Factories
// ======================================================

NetworkModuleRepository& NetworkModuleRepository::Instance()
{
    static NetworkModuleRepository instance;
    return instance;
}

void NetworkModuleRepository::Register(const std::string& type_name, std::shared_ptr<NetworkModuleFactory> factory)
{
    std::lock_guard<std::mutex> lock(mtx_);

    if (!registry_.try_emplace(type_name, std::move(factory)).second) {
        ANET_SYSTEM_ERROR("Network module factory is already registered. type_name='" << type_name << "'");
    }
}

std::shared_ptr<NetworkModuleFactory> NetworkModuleRepository::GetFactory(const std::string& type_name) const
{
    std::lock_guard<std::mutex> lock(mtx_);

    auto it = registry_.find(type_name);
    if (it == registry_.end()) {
        ANET_SYSTEM_ERROR("Unknown module type: " << type_name);
    }
    return it->second;
}


// ======================================================
// NetworkBuilder
// ======================================================

std::shared_ptr<Network> NetworkBuilder::BuildNetwork(
    const NetworkConfig& network_config,
    const anet::TensorSpecMap& input_specs,
    std::shared_ptr<NetworkHeadFactory> head_factory,
    anet::seed_t seed,
    std::optional<torch::Device> device)
{
	ANET_LOG_DEBUG("network_config=" << network_config.ToJson().dump());

    // Body (DAG) の構築
    auto random_source = std::make_shared<ModuleRandomSource>(seed);
    auto body = NetworkBodyBuilder::Build(network_config, input_specs, random_source);

    // ダミー入力を作成 (Lazyモジュールの初期化 兼 Shape推論用)
    anet::TensorDict dummy_input;
    for (const auto& [key, spec] : input_specs) {
        auto shape = spec.shape;
        shape.insert(shape.begin(), 1); // Batch次元(1)を先頭に追加

        // Float型等のダミーテンソルを生成
        auto dtype = (spec.IsDiscrete() || spec.dtype == torch::kUInt8) ? torch::kInt64 : spec.dtype;
        auto options = torch::TensorOptions().dtype(dtype);
        if (device.has_value()) {
            options = options.device(*device);
        }

        auto t = torch::zeros(shape, options);
        dummy_input.Set(key, t);
    }
	ANET_LOG_DEBUG("NetworkBuilder: input_shape=" << dummy_input.ToDefString());

    // 初回ダミー実行
    // これにより、Body内の全Lazy層(Linear等)が初期化され、Head構築用の出力Shapeが確定する
    anet::TensorDict dummy_feature;
    {
        torch::NoGradGuard grad_guard;

        dummy_feature = body->Forward(dummy_input, anet::nn::NetworkForwardContext::GetDefault());
    }   // あえて例外キャッチしない

    // 遅延初期化された層も含め、Head が受け取る特徴の形を検査する前に判定する。
    if (head_factory && !head_factory->CanUseNoisyBody()) {
        for (const auto& branch : body->GetBranches()) {
            body->VisitBranchModules(branch, [&](const auto&, const auto& module) {
                if (!module->GetNoisyParameterEntries().empty())
                    ANET_SYSTEM_ERROR("Invalid Noisy layer in branch " << branch->GetName() << " ("
                        << network_config.branches.at(branch->GetName()).structure_str << "); expected a deterministic layer.");
            });
        }
    }
    // Headを構築 (Bodyの出力TensorDictをそのまま渡す)
    std::shared_ptr<anet::nn::NetworkHead> head = head_factory ? head_factory->CreateHead(dummy_feature) : nullptr;

    // Network作って終わり
    return std::make_shared<Network>(network_config, input_specs, head_factory, body, head, seed);
}
