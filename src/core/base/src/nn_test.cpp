#include "anet/test/catch.hpp"
#include "anet/test/rfd0211_characterization.hpp"

#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include "anet/metrics_logger.hpp"
#include "anet/nn_util.hpp"
#include "anet/test/util.hpp"
#include "nn_impl.hpp"
#include "anet/nn_head.hpp"

#include <ATen/autocast_mode.h>
#include <torch/csrc/autograd/profiler_legacy.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

constexpr char kObservationKey[] = "obs";
constexpr char kFeaturesOutput[] = "features";
constexpr char kStackMergeType[] = "StackMerge";
constexpr char kLinearType[] = "Linear";

constexpr char kRfd0170TraceFeature[] = "feature";

namespace {
// テストの既定経路も、製品と同じ統合factoryで生成する。
std::shared_ptr<anet::nn::NetworkForwardExecutor> MakeDefaultExecutor(
    const std::shared_ptr<anet::nn::Network>& network)
{
    return network->CreateForwardExecutor(anet::nn::NetworkForwardConfig::GetDefault(),
        anet::nn::NetworkForwardClock::kTransientRows, 0);
}

// テスト用の生データから選択項目だけを取り出し、公開 constructor へ渡す。
anet::ConfigData SelectForwardConfigData(const anet::ConfigData& data, const std::string& prefix)
{
    anet::ConfigData selected;
    for (const auto& [key, value] : data.Map()) {
        if (key.starts_with(prefix + ".")) selected.Set(key.substr(prefix.size() + 1), value);
    }
    return selected;
}





static_assert(!std::is_copy_constructible_v<anet::Autocast>);
static_assert(!std::is_move_constructible_v<anet::Autocast>);
static_assert(!std::is_constructible_v<anet::Autocast, torch::DeviceType, bool, torch::ScalarType>);
static_assert(std::is_constructible_v<anet::Autocast, torch::Device, bool, torch::ScalarType>);

bool Contains(const std::string& text, const std::string& pattern)
{
    return text.find(pattern) != std::string::npos;
}

size_t CountProfileOperator(const std::function<void()>& operation, const std::string& operator_name)
{
    std::ostringstream output;
    {
        torch::autograd::profiler::RecordProfile profile(output);
        operation();
    }

    const std::string trace = output.str();
    const std::string needle = "\"name\": \"" + operator_name + "\"";
    size_t count = 0;
    for (size_t offset = 0; (offset = trace.find(needle, offset)) != std::string::npos; offset += needle.size()) {
        ++count;
    }
    return count;
}

void EnsureNNInitialized()
{
    static const bool initialized = [] {
        // mkldnnはmain_test.cppのmainが全テストの前に切るので、ここでは切らない（RFD0124）。
        anet::nn::InitNN();
        return true;
    }();
    (void)initialized;
}

std::shared_ptr<anet::nn::ModuleRandomSource> MakeTestModuleRandomSource()
{
    return std::make_shared<anet::nn::ModuleRandomSource>(0);
}

std::vector<torch::Tensor> MakeAdamWTestParams(const torch::Device& device)
{
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    auto p0 = (torch::arange(0, 6, options).reshape({ 2, 3 }) * 0.1f + 0.5f).clone();
    auto p1 = (torch::arange(0, 4, options).reshape({ 4 }) * -0.2f + 0.3f).clone();
    p0.requires_grad_(true);
    p1.requires_grad_(true);
    return { p0, p1 };
}

std::vector<torch::Tensor> CloneAdamWTestParams(const std::vector<torch::Tensor>& params)
{
    std::vector<torch::Tensor> cloned;
    cloned.reserve(params.size());
    for (const auto& param : params) {
        auto copy = param.detach().clone();
        copy.requires_grad_(true);
        cloned.push_back(copy);
    }
    return cloned;
}

torch::Tensor MakeAdamWTestGrad(const torch::Tensor& param, int step, size_t index)
{
    auto options = torch::TensorOptions().dtype(param.scalar_type()).device(param.device());
    auto values = torch::arange(0, param.numel(), options).reshape(param.sizes());
    const float offset = static_cast<float>((step + 1) * (index + 1)) * 0.13f;
    return torch::sin(values * 0.17f + offset);
}

void RunAdamWTestStep(torch::optim::Optimizer& optimizer, const std::vector<torch::Tensor>& params, int step)
{
    optimizer.zero_grad();
    auto loss = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(params.front().device()));
    for (size_t i = 0; i < params.size(); ++i) {
        loss = loss + (params[i] * MakeAdamWTestGrad(params[i], step, i)).sum();
    }
    loss.backward();
    optimizer.step();
}

const torch::optim::AdamWParamState& GetAdamWState(
    const torch::optim::Optimizer& optimizer,
    const torch::Tensor& param)
{
    const auto& state = optimizer.state();
    auto it = state.find(param.unsafeGetTensorImpl());
    REQUIRE(it != state.end());
    return static_cast<const torch::optim::AdamWParamState&>(*it->second);
}

void CheckAdamWParamsAndStateClose(
    const std::vector<torch::Tensor>& expected_params,
    const torch::optim::Optimizer& expected_optimizer,
    const std::vector<torch::Tensor>& actual_params,
    const torch::optim::Optimizer& actual_optimizer,
    double rtol = 1.0e-5,
    double atol = 1.0e-7)
{
    REQUIRE(expected_params.size() == actual_params.size());
    for (size_t i = 0; i < expected_params.size(); ++i) {
        INFO("param index=" << i);
        CHECK(torch::allclose(expected_params[i].detach().cpu(), actual_params[i].detach().cpu(), rtol, atol));

        const auto& expected_state = GetAdamWState(expected_optimizer, expected_params[i]);
        const auto& actual_state = GetAdamWState(actual_optimizer, actual_params[i]);
        CHECK(expected_state.step() == actual_state.step());
        CHECK(torch::allclose(expected_state.exp_avg().detach().cpu(), actual_state.exp_avg().detach().cpu(), rtol, atol));
        CHECK(torch::allclose(expected_state.exp_avg_sq().detach().cpu(), actual_state.exp_avg_sq().detach().cpu(), rtol, atol));
    }
}

void CheckTensorClose(
    const torch::Tensor& expected,
    const torch::Tensor& actual,
    double rtol = 1.0e-4,
    double atol = 1.0e-5)
{
    CHECK(torch::allclose(expected.detach().cpu(), actual.detach().cpu(), rtol, atol));
}

std::vector<double> GetDropoutRates(const std::shared_ptr<anet::nn::NetworkStruct>& network_struct)
{
    std::vector<double> rates;
    for (const auto& block : network_struct->GetBlocks()) {
        REQUIRE(block->GetModule());
        const auto config_data = block->GetModule()->GetCurrentConfigData();
        rates.push_back(std::stod(config_data.Get("dropout_rate")));
    }
    return rates;
}

std::shared_ptr<anet::nn::NetworkStruct> GetBranchNetworkStruct(
    const std::shared_ptr<anet::nn::NetworkBody>& body, const std::string& branch_name)
{
    for (const auto& branch : body->GetBranches()) {
        if (branch->GetName() == branch_name) {
            return branch->GetNetworkStruct();
        }
    }
    FAIL("Branch not found: " << branch_name);
    return nullptr;
}

anet::TensorSpec MakeConfigProfileVectorSpec()
{
    anet::TensorSpec spec;
    spec.type = anet::SpaceType::Vector;
    spec.shape = { 4 };
    spec.dtype = torch::kFloat32;
    return spec;
}

torch::Tensor LegacyMhaSelfAttention(torch::nn::MultiheadAttention& mha, const torch::Tensor& x)
{
    torch::Tensor x_t = x.transpose(0, 1);
    return std::get<0>(mha->forward(x_t, x_t, x_t)).transpose(0, 1);
}

torch::Tensor ManualScaledDotProductSelfAttention(const torch::nn::MultiheadAttention& mha, const torch::Tensor& x)
{
    namespace F = torch::nn::functional;

    const int64_t batch_size = x.size(0);
    const int64_t seq_len = x.size(1);
    const int64_t embed_dim = x.size(2);
    const int64_t num_heads = mha->options.num_heads();
    const int64_t head_dim = mha->head_dim;

    torch::Tensor qkv = F::linear(x, mha->in_proj_weight, mha->in_proj_bias);
    std::vector<torch::Tensor> chunks = qkv.chunk(3, /*dim=*/-1);

    auto to_heads = [&](const torch::Tensor& t) {
        return t.reshape({ batch_size, seq_len, num_heads, head_dim }).transpose(1, 2);
    };

    torch::Tensor q = to_heads(chunks[0]);
    torch::Tensor k = to_heads(chunks[1]);
    torch::Tensor v = to_heads(chunks[2]);

    torch::Tensor scores = torch::matmul(q, k.transpose(-2, -1)) / std::sqrt(static_cast<double>(head_dim));
    torch::Tensor weights = torch::softmax(scores, /*dim=*/-1);
    torch::Tensor attn = torch::matmul(weights, v);
    attn = attn.transpose(1, 2).reshape({ batch_size, seq_len, embed_dim });
    return F::linear(attn, mha->out_proj->weight, mha->out_proj->bias);
}

void CopyModuleState(torch::nn::Module& src, torch::nn::Module& dst)
{
    torch::NoGradGuard no_grad;

    auto src_params = src.named_parameters(true);
    auto dst_params = dst.named_parameters(true);
    REQUIRE(src_params.size() == dst_params.size());
    for (const auto& kv : src_params) {
        INFO("param name=" << kv.key());
        dst_params[kv.key()].copy_(kv.value());
    }

    auto src_buffers = src.named_buffers(true);
    auto dst_buffers = dst.named_buffers(true);
    REQUIRE(src_buffers.size() == dst_buffers.size());
    for (const auto& kv : src_buffers) {
        INFO("buffer name=" << kv.key());
        dst_buffers[kv.key()].copy_(kv.value());
    }
}

void CheckModuleGradientsClose(
    torch::nn::Module& expected,
    torch::nn::Module& actual,
    double rtol,
    double atol)
{
    auto expected_params = expected.named_parameters(true);
    auto actual_params = actual.named_parameters(true);
    REQUIRE(expected_params.size() == actual_params.size());
    for (const auto& kv : expected_params) {
        const auto& actual_param = actual_params[kv.key()];
        INFO("grad name=" << kv.key());
        REQUIRE(kv.value().grad().defined());
        REQUIRE(actual_param.grad().defined());
        CheckTensorClose(kv.value().grad(), actual_param.grad(), rtol, atol);
    }
}

torch::nn::Linear MakeWeightInitTestLinear()
{
    return torch::nn::Linear(torch::nn::LinearOptions(4, 3).bias(true));
}

void FillWeightInitTestLinear(torch::nn::Linear& layer, double weight_value, double bias_value)
{
    torch::NoGradGuard no_grad;
    layer->weight.fill_(weight_value);
    layer->bias.fill_(bias_value);
}

void CheckWeightInitMatchesDirect(
    const anet::nn::WeightInitConfig& config,
    int64_t seed,
    const std::function<void(torch::nn::Linear&)>& initialize_expected)
{
    auto actual = MakeWeightInitTestLinear();
    auto expected = MakeWeightInitTestLinear();

    torch::manual_seed(seed);
    anet::nn::WeightInitializer::Initialize(actual, config);

    torch::manual_seed(seed);
    {
        torch::NoGradGuard no_grad;
        initialize_expected(expected);
    }

    CheckTensorClose(expected->weight, actual->weight);
    CheckTensorClose(expected->bias, actual->bias);
}

template <typename Dict>
bool HasKey(const Dict& dict, const std::string& key)
{
    for (const auto& kv : dict) {
        if (kv.key() == key) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<anet::nn::NetworkModule> MakeDropoutTestModule(double dropout_rate, bool set_old_p = false)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    if (set_old_p) {
        config_data.Set("p", dropout_rate);
    } else {
        config_data.Set("dropout_rate", dropout_rate);
    }

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("Dropout");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

std::shared_ptr<anet::nn::NetworkModule> MakeCosineEmbeddingTestModule(int64_t num_basis = 64)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("cos.num_basis", num_basis);
    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("CosineEmbedding");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

std::shared_ptr<anet::nn::NetworkModule> MakeResBlockTestModule(
    double droppath_rate,
    double dropout_rate,
    const std::string& norm_type = "none",
    const std::string& activation_mode = "pre",
    std::optional<bool> norm_force_fp32 = std::nullopt)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("res.channels", 3);
    config_data.Set("res.kernel_size", 3);
    config_data.Set("res.padding", 1);
    config_data.Set("res.activation", "relu");
    config_data.Set("res.activation_mode", activation_mode);
    config_data.Set("res.norm_type", norm_type);
    if (norm_force_fp32.has_value()) {
        config_data.Set("res.norm_force_fp32", *norm_force_fp32);
    }
    config_data.Set("res.droppath_rate", droppath_rate);
    config_data.Set("res.dropout_rate", dropout_rate);
    config_data.Set("init2.mode", "he");

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("ResBlock");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

std::shared_ptr<anet::nn::NetworkModule> MakeBatchNorm2dTestModule(
    int num_features,
    std::optional<bool> force_fp32 = std::nullopt)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("num_features", num_features);
    if (force_fp32.has_value()) {
        config_data.Set("force_fp32", *force_fp32);
    }

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("BatchNorm2d");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

std::shared_ptr<anet::nn::NetworkModule> MakeLayerNormTestModule(
    int normalized_shape,
    std::optional<double> eps = std::nullopt,
    std::optional<bool> force_fp32 = std::nullopt)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("normalized_shape", normalized_shape);
    if (eps.has_value()) {
        config_data.Set("eps", *eps);
    }
    if (force_fp32.has_value()) {
        config_data.Set("force_fp32", *force_fp32);
    }

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("LayerNorm");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

std::shared_ptr<anet::nn::NetworkModule> MakeLayerNorm2dTestModule(
    int num_channels,
    double eps = 1.0e-6,
    std::optional<bool> force_fp32 = std::nullopt)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("num_channels", num_channels);
    config_data.Set("eps", eps);
    if (force_fp32.has_value()) {
        config_data.Set("force_fp32", *force_fp32);
    }

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("LayerNorm2d");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

std::shared_ptr<anet::nn::NetworkModule> MakeCNBlockTestModule(
    int channels = 3,
    double droppath_rate = 0.0,
    double layerscale_init = 1.0e-6,
    const std::string& norm_type = "layernorm2d",
    int kernel_size = 3,
    int ffn_expand_ratio = 2,
    bool constant_init = false,
    std::optional<bool> norm_force_fp32 = std::nullopt)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("cn.channels", channels);
    config_data.Set("cn.kernel_size", kernel_size);
    config_data.Set("cn.ffn_expand_ratio", ffn_expand_ratio);
    config_data.Set("cn.layerscale_init", layerscale_init);
    config_data.Set("cn.droppath_rate", droppath_rate);
    config_data.Set("cn.norm_type", norm_type);
    if (norm_force_fp32.has_value()) {
        config_data.Set("cn.norm_force_fp32", *norm_force_fp32);
    }
    if (constant_init) {
        for (const std::string prefix : { "init_dw.", "init_pw1.", "init_pw2." }) {
            config_data.Set(prefix + "mode", std::string("constant"));
            config_data.Set(prefix + "constant_val", 0.05);
        }
    }

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("CNBlock");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

torch::Tensor GetNamedParameter(torch::nn::Module& module, const std::string& name)
{
    for (const auto& kv : module.named_parameters(true)) {
        if (kv.key() == name) {
            return kv.value();
        }
    }
    FAIL("Parameter not found: " << name);
    return torch::Tensor();
}

std::shared_ptr<anet::nn::NetworkModule> MakeTransformerTestModule(
    bool use_sdpa,
    bool norm_first,
    double hidden_dropout_rate = 0.0,
    double attn_dropout_rate = 0.0,
    double droppath_rate = 0.0)
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("tf.d_model", 16);
    config_data.Set("tf.nhead", 4);
    config_data.Set("tf.num_layers", 1);
    config_data.Set("tf.dim_feedforward", 32);
    config_data.Set("tf.norm_first", norm_first ? "true" : "false");
    config_data.Set("tf.use_sdpa", use_sdpa ? "true" : "false");
    config_data.Set("tf.activation", "gelu");
    config_data.Set("tf.hidden_dropout_rate", hidden_dropout_rate);
    config_data.Set("tf.attn_dropout_rate", attn_dropout_rate);
    config_data.Set("tf.droppath_rate", droppath_rate);

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("TransformerEncoder");
    return factory->CreateModule(config_data, anet::nn::ModuleContext{});
}

void CheckTransformerSdpaMatchesLegacy(const torch::Device& device, bool norm_first)
{
    torch::manual_seed(2030 + (norm_first ? 1 : 0));
    auto sdpa_module = MakeTransformerTestModule(/*use_sdpa=*/true, norm_first);
    auto legacy_module = MakeTransformerTestModule(/*use_sdpa=*/false, norm_first);
    CopyModuleState(*sdpa_module, *legacy_module);

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    torch::Tensor sdpa_input = torch::randn({ 2, 5, 16 }, options);
    sdpa_input.requires_grad_(true);
    torch::Tensor legacy_input = sdpa_input.detach().clone();
    legacy_input.requires_grad_(true);

    torch::Tensor sdpa_output = sdpa_module->Forward(sdpa_input, anet::nn::NetworkForwardContext::GetDefault());
    torch::Tensor legacy_output = legacy_module->Forward(legacy_input, anet::nn::NetworkForwardContext::GetDefault());

    const double rtol = device.is_cuda() ? 1.0e-3 : 1.0e-4;
    const double atol = device.is_cuda() ? 1.0e-4 : 1.0e-5;
    CheckTensorClose(legacy_output, sdpa_output, rtol, atol);

    sdpa_output.pow(2).mean().backward();
    legacy_output.pow(2).mean().backward();

    CheckTensorClose(legacy_input.grad(), sdpa_input.grad(), rtol, atol);
    CheckModuleGradientsClose(*legacy_module, *sdpa_module, rtol, atol);
}

class DotTestModule final : public anet::nn::NetworkModule {
public:
    DotTestModule()
    {
        weight_ = register_parameter("weight", torch::ones({ 2, 3 }));
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return input;
    }
    anet::ConfigData GetCurrentConfigData() const override
    {
        anet::ConfigData cd;
        cd.Set("scale", 1.23456);
        cd.Set("activation_mode", "pre");
        cd.Set("mode", "test");
        return cd;
    }
private:
    torch::Tensor weight_;
};

class SoftCopyTestModule final : public anet::nn::NetworkModule {
public:
    SoftCopyTestModule(float base, int64_t counter)
    {
        auto float_options = torch::TensorOptions().dtype(torch::kFloat32);
        param0_ = register_parameter("param0", torch::tensor({ base, base + 1.0f }, float_options));
        param1_ = register_parameter("param1", torch::tensor({
            { base + 2.0f, base + 3.0f },
            { base + 4.0f, base + 5.0f },
        }, float_options));
        float_buffer_ = register_buffer("float_buffer", torch::tensor({ base + 6.0f, base + 7.0f }, float_options));
        int_buffer_ = register_buffer("int_buffer", torch::tensor({ counter }, torch::TensorOptions().dtype(torch::kInt64)));
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return input;
    }
private:
    torch::Tensor param0_;
    torch::Tensor param1_;
    torch::Tensor float_buffer_;
    torch::Tensor int_buffer_;
};

class TraceTestModule final : public anet::nn::NetworkModule {
public:
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return input + 1.0f;
    }
    bool IsConv2dVisualizable() const override { return true; }
};

class DotTestHead final : public anet::nn::NetworkHead {
public:
    anet::TensorDict Forward(const anet::TensorDict& feature_dict, const anet::nn::NetworkForwardContext& context) override
    {
        return feature_dict;
    }
};

class ParameterNormTestModule final : public anet::nn::NetworkModule {
public:
    explicit ParameterNormTestModule(
        const torch::Tensor& parameter,
        std::shared_ptr<int> forward_count = nullptr)
        : forward_count_(std::move(forward_count))
    {
        parameter_ = register_parameter("parameter", parameter.clone());
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        if (forward_count_) ++*forward_count_;
        return input;
    }
private:
    torch::Tensor parameter_;
    std::shared_ptr<int> forward_count_;
};

class ParameterNormTestHead final : public anet::nn::NetworkHead {
public:
    explicit ParameterNormTestHead(const torch::Tensor& parameter)
    {
        parameter_ = register_parameter("parameter", parameter.clone());
    }
    anet::TensorDict Forward(const anet::TensorDict& feature_dict, const anet::nn::NetworkForwardContext& context) override
    {
        return feature_dict;
    }
private:
    torch::Tensor parameter_;
};

class ParameterNormAffineTestModule final : public anet::nn::NetworkModule {
public:
    ParameterNormAffineTestModule()
    {
        weight_ = register_parameter("weight", torch::tensor({ 3.0f, 4.0f }));
        bias_ = register_parameter("bias", torch::tensor({ 5.0f }));
        norm_ = register_module(
            "norm",
            torch::nn::LayerNorm(torch::nn::LayerNormOptions({ 2 })));
        torch::NoGradGuard no_grad;
        norm_->weight.copy_(torch::tensor({ 6.0f, 8.0f }));
        norm_->bias.copy_(torch::tensor({ 12.0f, 0.0f }));
    }
    torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
    {
        return norm_->forward(input);
    }
private:
    torch::Tensor weight_;
    torch::Tensor bias_;
    torch::nn::LayerNorm norm_{ nullptr };
};

std::shared_ptr<anet::nn::Network> MakeParameterNormTestNetwork(
    std::shared_ptr<int> forward_count = nullptr)
{
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    const auto make_branch = [&forward_count](
        const std::string& name,
        const std::string& bind,
        const torch::Tensor& parameter) {
        auto block = std::make_shared<anet::nn::NetworkBlock>(
            name + "_block",
            std::make_shared<ParameterNormTestModule>(parameter, forward_count));
        auto structure = std::make_shared<anet::nn::NetworkStruct>(
            std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block });
        return std::make_shared<anet::nn::NetworkBranch>(
            name,
            anet::nn::NetworkBindTerms{ { { .key = bind, .from_input = bind == kObservationKey } } },
            1,
            structure);
    };

    auto main_feature = make_branch("main_feature", "obs", torch::tensor({ 3.0f, 4.0f }));
    auto value_stream = make_branch("value_stream", "main_feature", torch::tensor({ 12.0f }));
    anet::nn::NetworkConfig config;
    config.output_keys["features"] = "value_stream";
    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ main_feature, value_stream },
        anet::TensorSpecMap{ { "obs", spec } },
        std::vector<std::string>{},
        config.output_keys);
    return std::make_shared<anet::nn::Network>(
        config,
        anet::TensorSpecMap{ { "obs", spec } },
        nullptr,
        body,
        std::make_shared<ParameterNormTestHead>(torch::tensor({ 5.0f })));
}

std::shared_ptr<anet::nn::Network> MakeDotTestNetwork(
    std::shared_ptr<anet::nn::NetworkHead> head = nullptr,
    const std::string& head_key = "feature")
{
    anet::TensorSpec obs_spec;
    obs_spec.type = anet::SpaceType::Vector;
    obs_spec.shape = { 2 };
    obs_spec.dtype = torch::kFloat32;

    anet::TensorSpecMap input_specs;
    input_specs["obs"] = obs_spec;

    auto block = std::make_shared<anet::nn::NetworkBlock>(
        "Scale_0",
        std::make_shared<DotTestModule>());
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block });
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "feature",
        anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } },
        1,
        network_struct);

    anet::nn::NetworkConfig network_config;
    anet::nn::NetworkBranchConfig branch_config;
    branch_config.name = "feature";
    branch_config.bind_terms = { { "obs" } };
    branch_config.raw_keys = { "obs" };
    branch_config.auto_format = false;
    branch_config.structure_str = "Scale_0";
    network_config.branches["feature"] = branch_config;
    network_config.output_keys[head_key] = "feature";

    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch },
        input_specs,
        std::vector<std::string>{},
        network_config.output_keys);

    return std::make_shared<anet::nn::Network>(
        network_config,
        input_specs,
        nullptr,
        body,
        head ? head : std::make_shared<DotTestHead>());
}

std::shared_ptr<anet::nn::Network> MakeSoftCopyTestNetwork(float base, int64_t counter)
{
    anet::TensorSpec obs_spec;
    obs_spec.type = anet::SpaceType::Vector;
    obs_spec.shape = { 2 };
    obs_spec.dtype = torch::kFloat32;

    anet::TensorSpecMap input_specs;
    input_specs["obs"] = obs_spec;

    auto block = std::make_shared<anet::nn::NetworkBlock>(
        "SoftCopy_0",
        std::make_shared<SoftCopyTestModule>(base, counter));
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block });
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "feature",
        anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } },
        1,
        network_struct);

    anet::nn::NetworkConfig network_config;
    network_config.output_keys["feature"] = "feature";

    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch },
        input_specs,
        std::vector<std::string>{},
        network_config.output_keys);

    return std::make_shared<anet::nn::Network>(
        network_config,
        input_specs,
        nullptr,
        body,
        std::make_shared<DotTestHead>());
}

std::shared_ptr<anet::nn::Network> MakeBodyOnlyDotTestNetwork()
{
    anet::TensorSpec obs_spec;
    obs_spec.type = anet::SpaceType::Vector;
    obs_spec.shape = { 2 };
    obs_spec.dtype = torch::kFloat32;

    anet::TensorSpecMap input_specs;
    input_specs["obs"] = obs_spec;

    auto block = std::make_shared<anet::nn::NetworkBlock>(
        "Scale_0",
        std::make_shared<DotTestModule>());
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block });
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "feature",
        anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } },
        1,
        network_struct);

    anet::nn::NetworkConfig network_config;
    network_config.output_keys["feature"] = "feature";

    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch },
        input_specs,
        std::vector<std::string>{},
        network_config.output_keys);

    return std::make_shared<anet::nn::Network>(
        network_config,
        input_specs,
        nullptr,
        body,
        nullptr);
}


// ======================================================
// Head と特徴量の結合
// ======================================================

TEST_CASE("LinearHeadFactory emits configurable output key", "[nn][head]")
{
    EnsureNNInitialized();

    anet::nn::WeightInitConfig init_config;
    init_config.mode = "he";
    anet::nn::LinearHeadFactory factory(3, "logits", init_config);

    anet::TensorDict dummy_features;
    dummy_features.Set(anet::nn::kKey_DefaultOutput, torch::ones({ 2, 4 }));

    auto head = factory.CreateHead(dummy_features);
    auto output = head->Forward(dummy_features, anet::nn::NetworkForwardContext::GetDefault());
    REQUIRE(output.Contains("logits"));
    CHECK_FALSE(output.Contains("q"));
    CHECK(output.At("logits").sizes() == torch::IntArrayRef({ 2, 3 }));
    CHECK(output.At("logits").dtype() == torch::kFloat32);
    CHECK(HasKey(head->named_parameters(true), "linear.weight"));
    CHECK(HasKey(head->named_parameters(true), "linear.bias"));

    auto logits_func = head->GetTensorDictFunction("logits");
    REQUIRE(logits_func.has_value());
    auto func_output = (*logits_func)(dummy_features);
    REQUIRE(func_output.Contains("logits"));
    CHECK(func_output.At("logits").sizes() == torch::IntArrayRef({ 2, 3 }));

    auto graph_info = head->GetGraphVizInfo();
    REQUIRE(graph_info.outputs.size() == 1);
    CHECK(graph_info.type == "LinearHead");
    CHECK(graph_info.outputs[0].name == "logits");
    CHECK(graph_info.outputs[0].shape == std::vector<int64_t>{ 3 });
}

TEST_CASE("Network keeps head output FP32 under CPU autocast", "[nn][head][bf16]")
{
    EnsureNNInitialized();

    anet::nn::WeightInitConfig init_config;
    init_config.mode = "he";
    auto head = std::make_shared<anet::nn::LinearHead>(
        2,
        3,
        "logits",
        init_config);
    auto network = MakeDotTestNetwork(head, anet::nn::kKey_DefaultOutput);

    anet::TensorDict input;
    input.Set("obs", torch::ones({ 2, 2 }, torch::TensorOptions().dtype(torch::kFloat32)));

    anet::TensorDict output;
    {
        anet::Autocast autocast_guard(torch::Device(torch::kCPU), true, torch::kBFloat16);
        output = network->Forward(input);
    }
    REQUIRE(output.Contains("logits"));
    REQUIRE(output.At("logits").dtype() == torch::kFloat32);
    REQUIRE(output.Contains(anet::nn::kKey_DefaultOutput));
    REQUIRE(output.At(anet::nn::kKey_DefaultOutput).is_same(input.At("obs")));

    auto logits_func = network->GetTensorDictFunction("logits");
    REQUIRE(logits_func.has_value());
    anet::TensorDict func_output;
    {
        anet::Autocast autocast_guard(torch::Device(torch::kCPU), true, torch::kBFloat16);
        func_output = (*logits_func)(input);
    }
    REQUIRE(func_output.Contains("logits"));
    REQUIRE(func_output.At("logits").dtype() == torch::kFloat32);
}

TEST_CASE("Network bind product fuses feature and tau tensors", "[nn][bind]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.branch.[fusion].bind", "features * tau_embedding");
    config_data.Set("net.branch.[fusion].structure", "");
    config_data.Set("net.body.output.[features]", "fusion");
    anet::nn::NetworkConfig config(config_data);

    anet::TensorSpecMap input_specs;
    input_specs["features"] = anet::TensorSpec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    input_specs["tau_embedding"] = anet::TensorSpec{
        .type = anet::SpaceType::Vector,
        .shape = { 3, 2 },
        .dtype = torch::kFloat32,
    };

    auto body = anet::nn::NetworkBodyBuilder::Build(config, input_specs, MakeTestModuleRandomSource());
    anet::TensorDict input;
    input.Set("features", torch::tensor({ { 2.0f, 3.0f }, { 5.0f, 7.0f } }));
    input.Set("tau_embedding", torch::tensor({
        { { 1.0f, 2.0f }, { 3.0f, 4.0f }, { 5.0f, 6.0f } },
        { { 2.0f, 3.0f }, { 4.0f, 5.0f }, { 6.0f, 7.0f } },
    }));

    const auto output = body->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    const auto expected = torch::tensor({
        { { 2.0f, 6.0f }, { 6.0f, 12.0f }, { 10.0f, 18.0f } },
        { { 10.0f, 21.0f }, { 20.0f, 35.0f }, { 30.0f, 49.0f } },
    });
    CheckTensorClose(expected, output.At("features"));
}

TEST_CASE("CosineEmbedding expands taus into cosine basis features", "[nn][iqn][cosine_embedding]")
{
    auto module = MakeCosineEmbeddingTestModule(4);
    const auto taus = torch::tensor(
        { { 0.0, 0.5, 1.0 }, { 0.25, 0.75, 0.0 } },
        torch::TensorOptions().dtype(torch::kFloat64));
    const auto output = module->Forward(taus, anet::nn::NetworkForwardContext::GetDefault());

    CHECK(output.sizes() == torch::IntArrayRef({ 2, 3, 4 }));
    CHECK(output.dtype() == torch::kFloat64);
    CHECK(output.device() == taus.device());
    CHECK(module->GetCurrentConfigData().Get("num_basis") == "4");
    CHECK(torch::allclose(output.select(-1, 0), torch::ones({ 2, 3 }, taus.options())));
    CHECK(torch::allclose(output[0][0], torch::ones({ 4 }, taus.options())));
    CHECK(torch::allclose(
        output[0][2],
        torch::tensor({ 1.0, -1.0, 1.0, -1.0 }, taus.options()),
        1.0e-12,
        1.0e-12));
}

TEST_CASE("CosineEmbedding validates its local input and config contracts", "[nn][iqn][cosine_embedding]")
{
    CHECK_THROWS_WITH(
        MakeCosineEmbeddingTestModule(0),
        Catch::Matchers::ContainsSubstring("cos.num_basis")
        && Catch::Matchers::ContainsSubstring("value=0")
        && Catch::Matchers::ContainsSubstring("expected=>0"));

    auto module = MakeCosineEmbeddingTestModule(4);
    CHECK_THROWS_WITH(
        module->Forward(torch::zeros({ 2, 3, 1 }), anet::nn::NetworkForwardContext::GetDefault()),
        Catch::Matchers::ContainsSubstring("CosineEmbedding")
        && Catch::Matchers::ContainsSubstring("rank=3")
        && Catch::Matchers::ContainsSubstring("expected=2"));
}

TEST_CASE("Network bind config exposes product terms and concat dimension", "[nn][bind][config]")
{
    anet::ConfigData config_data;
    config_data.Set("net.branch.[fusion].bind", " a(raw) * b * c , d, , ");
    config_data.Set("net.branch.[fusion].bind_concat_dim", -1);
    config_data.Set("net.branch.[fusion].structure", "");

    const anet::nn::NetworkConfig config(config_data);
    const auto& branch = config.branches.at("fusion");
    CHECK(branch.bind_terms == std::vector<std::vector<std::string>>{ { "a", "b", "c" }, { "d" } });
    CHECK(branch.bind_concat_dim == -1);
    CHECK(branch.raw_keys == std::vector<std::string>{ "a" });

    const auto json = config.ToJson();
    const auto& branch_json = json.at("branches").at("fusion");
    CHECK(branch_json.at("bind_terms") == branch.bind_terms);
    CHECK(branch_json.at("bind_concat_dim") == -1);
    CHECK(branch_json.at("raw_keys") == branch.raw_keys);
    CHECK(branch_json.at("structure") == "");
    CHECK_FALSE(branch_json.contains("bind_keys"));
}

TEST_CASE("Network bind product rejects empty factors with context", "[nn][bind][config]")
{
    for (const std::string bind : { "a**b", "*a", "a*" }) {
        INFO("bind=" << bind);
        anet::ConfigData config_data;
        config_data.Set("net.branch.[fusion].bind", bind);
        config_data.Set("net.branch.[fusion].structure", "");
        CHECK_THROWS_WITH(
            anet::nn::NetworkConfig(config_data),
            Catch::Matchers::ContainsSubstring("branch 'fusion'")
            && Catch::Matchers::ContainsSubstring("bind=\"")
            && Catch::Matchers::ContainsSubstring(bind));
    }
}

TEST_CASE("NetworkBodyBuilder warns once only for directly unused inputs", "[nn][bind][warning]")
{
    anet::ConfigData config_data;
    config_data.Set("net.branch.[feature].bind", "used");
    config_data.Set("net.branch.[feature].structure", "");
    config_data.Set("net.body.output.[features]", "feature");
    config_data.Set("net.body.output.[direct]", "direct_input");
    const anet::nn::NetworkConfig config(config_data);

    anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    anet::TensorSpecMap input_specs{
        { "used", spec },
        { "direct_input", spec },
        { "unused", spec },
    };

    anet::test::LogCaptureGuard logs;
    (void)anet::nn::NetworkBodyBuilder::Build(config, input_specs, MakeTestModuleRandomSource());
    (void)anet::nn::NetworkBodyBuilder::Build(config, input_specs, MakeTestModuleRandomSource());
    logs.Flush();

    int unused_warning_count = 0;
    for (const auto& record : logs.Records()) {
        if (record.level == wxLOG_Warning && Contains(record.message, "input key 'unused'")
            && Contains(record.message, "not bound")) {
            ++unused_warning_count;
        }
        CHECK_FALSE((Contains(record.message, "input key 'direct_input'") && Contains(record.message, "not bound")));
        CHECK_FALSE((Contains(record.message, "input key 'used'") && Contains(record.message, "not bound")));
    }
    CHECK(unused_warning_count == 1);
}

TEST_CASE("Network bind concat honors non-batch dimensions", "[nn][bind]")
{
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>();
    anet::nn::NetworkBranch branch(
        "concat",
        anet::nn::NetworkBindTerms{ { { .key = "a", .from_input = true } }, { { .key = "b", .from_input = true } } },
        -1,
        network_struct);

    anet::TensorDict state;
    state.Set("a", torch::tensor({ { 1.0f, 2.0f }, { 3.0f, 4.0f } }));
    state.Set("b", torch::tensor({ { 5.0f }, { 6.0f } }));
    branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault());

    CHECK(torch::equal(
        state.At("concat"),
        torch::tensor({ { 1.0f, 2.0f, 5.0f }, { 3.0f, 4.0f, 6.0f } })));
}

TEST_CASE("Network bind enforces product and concat batch contracts", "[nn][bind]")
{
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>();

    SECTION("product factors must have matching batches")
    {
        anet::nn::NetworkBranch branch(
            "fusion", { { { .key = "a", .from_input = true }, { .key = "b", .from_input = true } } }, 1, network_struct);
        anet::TensorDict state;
        state.Set("a", torch::ones({ 2, 3 }));
        state.Set("b", torch::ones({ 3, 1, 3 }));
        CHECK_THROWS_WITH(
            branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault()),
            Catch::Matchers::ContainsSubstring("NetworkBranch 'fusion'")
            && Catch::Matchers::ContainsSubstring("factor 'a'")
            && Catch::Matchers::ContainsSubstring("factor 'b'")
            && Catch::Matchers::ContainsSubstring("shape="));
    }

    SECTION("concat terms must have matching batches")
    {
        anet::nn::NetworkBranch branch(
            "concat", { { { .key = "a", .from_input = true } }, { { .key = "b", .from_input = true } } }, 1, network_struct);
        anet::TensorDict state;
        state.Set("a", torch::ones({ 2, 3 }));
        state.Set("b", torch::ones({ 3, 4 }));
        CHECK_THROWS_WITH(
            branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault()),
            Catch::Matchers::ContainsSubstring("NetworkBranch 'concat'")
            && Catch::Matchers::ContainsSubstring("batch size mismatch")
            && Catch::Matchers::ContainsSubstring("term_shapes="));
    }
}

TEST_CASE("Network bind rejects batch and out-of-range concat dimensions", "[nn][bind]")
{
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>();
    for (const int64_t concat_dim : { int64_t{ 0 }, int64_t{ -2 }, int64_t{ 2 } }) {
        INFO("bind_concat_dim=" << concat_dim);
        anet::nn::NetworkBranch branch(
            "concat", { { { .key = "a", .from_input = true } }, { { .key = "b", .from_input = true } } }, concat_dim, network_struct);
        anet::TensorDict state;
        state.Set("a", torch::ones({ 2, 3 }));
        state.Set("b", torch::ones({ 2, 4 }));
        CHECK_THROWS_WITH(
            branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault()),
            Catch::Matchers::ContainsSubstring("NetworkBranch 'concat'")
            && Catch::Matchers::ContainsSubstring("value=" + std::to_string(concat_dim))
            && Catch::Matchers::ContainsSubstring("rank=2")
            && Catch::Matchers::ContainsSubstring("term_shapes="));
    }

    SECTION("feature concat requires a feature axis in every term")
    {
        anet::nn::NetworkBranch branch(
            "concat", { { { .key = "a", .from_input = true } }, { { .key = "b", .from_input = true } } }, 2, network_struct);
        anet::TensorDict state;
        state.Set("a", torch::ones({ 2, 3, 4 }));
        state.Set("b", torch::ones({ 2 }));
        CHECK_THROWS_WITH(
            branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault()),
            Catch::Matchers::ContainsSubstring("NetworkBranch 'concat'")
            && Catch::Matchers::ContainsSubstring("value=2")
            && Catch::Matchers::ContainsSubstring("term_rank=1")
            && Catch::Matchers::ContainsSubstring("term_shapes="));
    }
}

TEST_CASE("Network bind product factors participate in DAG validation", "[nn][bind]")
{
    anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };

    SECTION("factor dependency determines execution order")
    {
        anet::ConfigData config_data;
        config_data.Set("net.branch.[base].bind", "obs");
        config_data.Set("net.branch.[base].structure", "");
        config_data.Set("net.branch.[fusion].bind", "base * scale");
        config_data.Set("net.branch.[fusion].structure", "");
        config_data.Set("net.body.output.[features]", "fusion");
        const anet::nn::NetworkConfig config(config_data);
        auto body = anet::nn::NetworkBodyBuilder::Build(
            config, anet::TensorSpecMap{ { "obs", spec }, { "scale", spec } },
            MakeTestModuleRandomSource());
        REQUIRE(body->GetBranches().size() == 2);
        CHECK(body->GetBranches()[0]->GetName() == "base");
        CHECK(body->GetBranches()[1]->GetName() == "fusion");
    }

    SECTION("factor dependency cycles fail fast")
    {
        anet::ConfigData config_data;
        config_data.Set("net.branch.[a].bind", "obs * b");
        config_data.Set("net.branch.[a].structure", "");
        config_data.Set("net.branch.[b].bind", "a");
        config_data.Set("net.branch.[b].structure", "");
        const anet::nn::NetworkConfig config(config_data);
        CHECK_THROWS_WITH(
            anet::nn::NetworkBodyBuilder::Build(
                config, anet::TensorSpecMap{ { "obs", spec } }, MakeTestModuleRandomSource()),
            Catch::Matchers::ContainsSubstring("Cycle detected"));
    }
}


// ======================================================
// 正規化と演算精度
// ======================================================

TEST_CASE("BatchNorm2d runs in FP32 after BF16 autocast convolution", "[nn][batchnorm][bf16]")
{
    EnsureNNInitialized();

    std::vector<torch::Device> devices{ torch::Device(torch::kCPU) };
    if (torch::cuda::is_available()) {
        devices.emplace_back(torch::Device(torch::kCUDA, 0));
    }

    for (const auto& device : devices) {
        INFO("device=" << device.str());

        anet::ConfigData config_data;
        config_data.Set("net.block.[Conv].type", "Conv2d");
        config_data.Set("net.block.[Conv].conv.out_channels", 3);
        config_data.Set("net.block.[Conv].conv.kernel_size", 3);
        config_data.Set("net.block.[Conv].conv.stride", 1);
        config_data.Set("net.block.[Conv].conv.padding", 1);
        config_data.Set("net.block.[Conv].init.mode", "he");
        config_data.Set("net.block.[BN].type", "BatchNorm2d");
        config_data.Set("net.block.[BN].num_features", 3);
        config_data.Set("net.branch.[feature].bind", "obs");
        config_data.Set("net.branch.[feature].structure", "Conv > BN");
        config_data.Set("net.body.output.[feature]", "feature");

        anet::TensorSpec obs_spec;
        obs_spec.type = anet::SpaceType::Grid;
        obs_spec.shape = { 3, 4, 4 };
        obs_spec.dtype = torch::kFloat32;

        anet::TensorSpecMap input_specs;
        input_specs["obs"] = obs_spec;

        auto network_config = anet::nn::NetworkConfig(config_data);
        auto network = anet::nn::NetworkBuilder::BuildNetwork(
            network_config,
            input_specs,
            nullptr,
            0,
            device);

        anet::TensorDict input;
        input.Set("obs", torch::randn(
            { 2, 3, 4, 4 },
            torch::TensorOptions().dtype(torch::kFloat32).device(device)));

        anet::TensorDict output;
        {
            anet::Autocast autocast_guard(device, true, torch::kBFloat16);
            output = network->Forward(input);
        }

        REQUIRE(output.Contains("feature"));
        REQUIRE(output.At("feature").dtype() == torch::kFloat32);
        REQUIRE(output.At("feature").device().type() == device.type());
        CHECK_FALSE(at::autocast::is_autocast_enabled(device.type()));
    }
}

TEST_CASE("Norm modules can opt out of forced FP32 under BF16 input", "[nn][batchnorm][layernorm][layernorm2d][bf16]")
{
    EnsureNNInitialized();

    std::vector<torch::Device> devices{ torch::Device(torch::kCPU) };
    if (torch::cuda::is_available()) {
        devices.emplace_back(torch::Device(torch::kCUDA, 0));
    }

    for (const auto& device : devices) {
        INFO("device=" << device.str());

        {
            auto module = MakeBatchNorm2dTestModule(3);
            module->eval();
            auto input = torch::randn({ 2, 3, 4, 4 },
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
            REQUIRE(output.dtype() == torch::kFloat32);
            REQUIRE(GetNamedParameter(*module, "bn.weight").dtype() == torch::kFloat32);
            REQUIRE(module->GetCurrentConfigData().Get("force_fp32") == "true");
        }

        {
            auto module = MakeBatchNorm2dTestModule(3, false);
            module->eval();
            auto input = torch::randn({ 2, 3, 4, 4 },
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
            REQUIRE(output.dtype() == torch::kBFloat16);
            REQUIRE(GetNamedParameter(*module, "bn.weight").dtype() == torch::kBFloat16);
            REQUIRE(module->GetCurrentConfigData().Get("force_fp32") == "false");
        }

        {
            auto module = MakeLayerNormTestModule(4);
            auto input = torch::randn({ 2, 4 },
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
            REQUIRE(output.dtype() == torch::kFloat32);
            REQUIRE(GetNamedParameter(*module, "ln.weight").dtype() == torch::kFloat32);
            REQUIRE(module->GetCurrentConfigData().Get("force_fp32") == "true");
        }

        {
            auto module = MakeLayerNormTestModule(4, std::nullopt, false);
            auto input = torch::randn({ 2, 4 },
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
            REQUIRE(output.dtype() == torch::kBFloat16);
            REQUIRE(GetNamedParameter(*module, "ln.weight").dtype() == torch::kBFloat16);
            REQUIRE(module->GetCurrentConfigData().Get("force_fp32") == "false");
        }

        {
            auto module = MakeLayerNorm2dTestModule(3);
            auto input = torch::randn({ 2, 3, 4, 4 },
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
            REQUIRE(output.dtype() == torch::kFloat32);
            REQUIRE(GetNamedParameter(*module, "weight").dtype() == torch::kFloat32);
            REQUIRE(module->GetCurrentConfigData().Get("force_fp32") == "true");
        }

        {
            auto module = MakeLayerNorm2dTestModule(3, 1.0e-6, false);
            auto input = torch::randn({ 2, 3, 4, 4 },
                torch::TensorOptions().dtype(torch::kBFloat16).device(device));
            auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
            REQUIRE(output.dtype() == torch::kBFloat16);
            REQUIRE(GetNamedParameter(*module, "weight").dtype() == torch::kBFloat16);
            REQUIRE(module->GetCurrentConfigData().Get("force_fp32") == "false");
        }
    }
}

TEST_CASE("Internal norm force_fp32 config reaches ResBlock and CNBlock modules", "[nn][resblock][cnblock][bf16]")
{
    if (!torch::cuda::is_available()) {
        SKIP("CUDA is not available.");
    }

    const auto device = torch::Device(torch::kCUDA, 0);

    {
        auto module = MakeResBlockTestModule(
            /*droppath_rate=*/0.0,
            /*dropout_rate=*/0.0,
            "batch",
            "post");
        auto input = torch::randn({ 2, 3, 8, 8 },
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        {
            anet::Autocast autocast_guard(device, true, torch::kBFloat16);
            (void)module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        }

        REQUIRE(module->GetCurrentConfigData().Get("norm_force_fp32") == "true");
        REQUIRE(GetNamedParameter(*module, "norm1.bn.weight").dtype() == torch::kFloat32);
    }

    {
        auto module = MakeResBlockTestModule(
            /*droppath_rate=*/0.0,
            /*dropout_rate=*/0.0,
            "batch",
            "post",
            false);
        auto input = torch::randn({ 2, 3, 8, 8 },
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        {
            anet::Autocast autocast_guard(device, true, torch::kBFloat16);
            (void)module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        }

        REQUIRE(module->GetCurrentConfigData().Get("norm_force_fp32") == "false");
        REQUIRE(GetNamedParameter(*module, "norm1.bn.weight").dtype() == torch::kBFloat16);
    }

    {
        auto module = MakeCNBlockTestModule();
        auto input = torch::randn({ 2, 3, 8, 8 },
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        {
            anet::Autocast autocast_guard(device, true, torch::kBFloat16);
            (void)module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        }

        REQUIRE(module->GetCurrentConfigData().Get("norm_force_fp32") == "true");
        REQUIRE(GetNamedParameter(*module, "norm.weight").dtype() == torch::kFloat32);
    }

    {
        auto module = MakeCNBlockTestModule(
            /*channels=*/3,
            /*droppath_rate=*/0.0,
            /*layerscale_init=*/1.0e-6,
            /*norm_type=*/"layernorm2d",
            /*kernel_size=*/3,
            /*ffn_expand_ratio=*/2,
            /*constant_init=*/false,
            false);
        auto input = torch::randn({ 2, 3, 8, 8 },
            torch::TensorOptions().dtype(torch::kFloat32).device(device));
        {
            anet::Autocast autocast_guard(device, true, torch::kBFloat16);
            (void)module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        }

        REQUIRE(module->GetCurrentConfigData().Get("norm_force_fp32") == "false");
        REQUIRE(GetNamedParameter(*module, "norm.weight").dtype() == torch::kBFloat16);
    }
}

TEST_CASE("Autocast refreshes cached weight casts between scopes", "[nn][autocast][bf16]")
{
    if (!torch::cuda::is_available()) {
        SKIP("CUDA is not available.");
    }

    auto device = torch::Device(torch::kCUDA, 0);
    auto linear = torch::nn::Linear(torch::nn::LinearOptions(2, 1).bias(false));
    linear->to(device, torch::kFloat32);

    auto input = torch::ones({ 1, 2 }, torch::TensorOptions().dtype(torch::kFloat32).device(device));

    torch::Tensor before_update;
    {
        torch::NoGradGuard no_grad;
        linear->weight.fill_(1.0f);
    }
    {
        anet::Autocast autocast_guard(device, true, torch::kBFloat16);
        before_update = linear->forward(input).detach().to(torch::kFloat32);
    }

    torch::Tensor after_update;
    {
        torch::NoGradGuard no_grad;
        linear->weight.fill_(2.0f);
    }
    {
        anet::Autocast autocast_guard(device, true, torch::kBFloat16);
        after_update = linear->forward(input).detach().to(torch::kFloat32);
    }

    REQUIRE(before_update.defined());
    REQUIRE(after_update.defined());
    const float before_value = before_update.cpu().item<float>();
    const float after_value = after_update.cpu().item<float>();
    REQUIRE(before_value == Catch::Approx(2.0f));
    REQUIRE(after_value == Catch::Approx(4.0f));
}

TEST_CASE("Autocast restores nested enabled and disabled scopes", "[nn][autocast][bf16]")
{
    std::vector<torch::DeviceType> device_types{ torch::kCPU };
    if (torch::cuda::is_available()) {
        device_types.push_back(torch::kCUDA);
    }

    for (const auto device_type : device_types) {
        INFO("device_type=" << c10::DeviceTypeName(device_type));
        const bool original_enabled = at::autocast::is_autocast_enabled(device_type);
        const auto original_dtype = at::autocast::get_autocast_dtype(device_type);

        {
            anet::Autocast outer(torch::Device(device_type), true, torch::kBFloat16);
            REQUIRE(at::autocast::is_autocast_enabled(device_type));
            REQUIRE(at::autocast::get_autocast_dtype(device_type) == torch::kBFloat16);

            {
                anet::Autocast inner(torch::Device(device_type), false, torch::kFloat32);
                CHECK_FALSE(at::autocast::is_autocast_enabled(device_type));
                REQUIRE(at::autocast::get_autocast_dtype(device_type) == torch::kFloat32);
            }

            REQUIRE(at::autocast::is_autocast_enabled(device_type));
            REQUIRE(at::autocast::get_autocast_dtype(device_type) == torch::kBFloat16);
        }

        REQUIRE(at::autocast::is_autocast_enabled(device_type) == original_enabled);
        REQUIRE(at::autocast::get_autocast_dtype(device_type) == original_dtype);
    }
}

std::shared_ptr<anet::nn::Network> MakeTraceTestNetwork()
{
    anet::TensorSpec obs_spec;
    obs_spec.type = anet::SpaceType::Grid;
    obs_spec.shape = { 1, 2, 2 };
    obs_spec.dtype = torch::kFloat32;

    anet::TensorSpecMap input_specs;
    input_specs["obs"] = obs_spec;

    auto block = std::make_shared<anet::nn::NetworkBlock>(
        "Conv2d_0",
        std::make_shared<TraceTestModule>());
    auto network_struct = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block });
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "feature",
        anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } },
        1,
        network_struct);

    anet::nn::NetworkConfig network_config;
    network_config.output_keys["feature"] = "feature";

    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch },
        input_specs,
        std::vector<std::string>{ "obs" },
        network_config.output_keys);

    return std::make_shared<anet::nn::Network>(
        network_config,
        input_specs,
        nullptr,
        body,
        std::make_shared<DotTestHead>());
}

class CapturingBackend final : public anet::IBackend {
public:
    void Open(const std::filesystem::path&, const std::string&) override {}
    void WriteJsonl(const anet::json& obj) override { records.push_back(obj); }
    void Flush() override {}
public:
    std::vector<anet::json> records;
};

std::string ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream ifs(path);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

} // namespace


// ======================================================
// Graphviz のラベル
// ======================================================

TEST_CASE("LabelData AddAttr uses default and explicit float precision", "[graphviz][label]")
{
    anet::graphviz::LabelData label;
    label.SetTitle("precision")
        .AddAttr("default", 1.23456)
        .AddAttr("p1", 1.23456, 1);

    const auto dot_label = label.ToGraphvizLabel();
    CHECK(Contains(dot_label, ">1.235</TD>"));
    CHECK(Contains(dot_label, ">1.2</TD>"));
}

TEST_CASE("LabelData SetText emits plain quoted label", "[graphviz][label]")
{
    anet::graphviz::LabelData label;
    label.SetText("vector_feature");

    const auto dot_label = label.ToGraphvizLabel();
    CHECK(dot_label == "\"vector_feature\"");
    CHECK_FALSE(Contains(dot_label, "TABLE"));
    CHECK_FALSE(Contains(dot_label, "TD"));
}


// ======================================================
// 空間プーリング
// ======================================================

TEST_CASE("GAP2D averages spatial dimensions", "[nn]")
{
    static const bool initialized = [] {
        anet::nn::InitNN();
        return true;
    }();
    (void)initialized;

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("GAP2D");
    auto module = factory->CreateModule(anet::ConfigData{}, anet::nn::ModuleContext{});

    auto input = torch::arange(0, 48, torch::kFloat32).reshape({ 2, 3, 2, 4 });
    auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    auto expected = input.mean(/*dims=*/{ 2, 3 }, /*keepdim=*/false);

    CHECK(output.sizes() == torch::IntArrayRef({ 2, 3 }));
    CHECK(torch::allclose(output, expected));
}

TEST_CASE("MaxPool2d pools spatial dimensions from config", "[nn][pool]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("pool.kernel_size", 2);
    config_data.Set("pool.stride", 2);
    config_data.Set("pool.padding", 0);

    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("MaxPool2d");
    auto module = factory->CreateModule(config_data, anet::nn::ModuleContext{});

    auto input = torch::arange(0, 16, torch::kFloat32).reshape({ 1, 1, 4, 4 });
    auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    auto expected = torch::tensor({ 5.0f, 7.0f, 13.0f, 15.0f }).reshape({ 1, 1, 2, 2 });
    CHECK(torch::equal(output, expected));

    auto default_module = factory->CreateModule(anet::ConfigData{}, anet::nn::ModuleContext{});
    anet::ConfigData current = default_module->GetCurrentConfigData();
    CHECK(current.Get("kernel_size") == "3");
    CHECK(current.Get("stride") == "2");
    CHECK(current.Get("padding") == "1");
    CHECK(current.Get("dilation") == "1");
    CHECK(current.Get("ceil_mode") == "false");
}

TEST_CASE("NetworkBuilder builds MaxPool2d and GAP2D pipeline", "[nn][pool]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[Pool].type", "MaxPool2d");
    config_data.Set("net.block.[Pool].pool.kernel_size", 2);
    config_data.Set("net.block.[Pool].pool.stride", 2);
    config_data.Set("net.block.[Pool].pool.padding", 0);
    config_data.Set("net.block.[GAP].type", "GAP2D");
    config_data.Set("net.branch.[feature].bind", "obs");
    config_data.Set("net.branch.[feature].structure", "Pool > GAP");
    config_data.Set("net.body.output.[feature]", "feature");

    anet::TensorSpec obs_spec;
    obs_spec.type = anet::SpaceType::Grid;
    obs_spec.shape = { 1, 4, 4 };
    obs_spec.dtype = torch::kFloat32;

    anet::TensorSpecMap input_specs;
    input_specs["obs"] = obs_spec;

    auto network_config = anet::nn::NetworkConfig(config_data);
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        network_config, input_specs, nullptr, 0, torch::Device(torch::kCPU));

    anet::TensorDict input;
    input.Set("obs", torch::arange(0, 16, torch::kFloat32).reshape({ 1, 1, 4, 4 }));
    auto output = network->Forward(input);
    auto expected = torch::tensor({ 10.0f }).reshape({ 1, 1 });
    CHECK(torch::equal(output.At("feature"), expected));
}


// ======================================================
// Network の設定とカタログ
// ======================================================

TEST_CASE("Network config profile expands linear markers by branch order", "[nn][config_profile]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    const std::vector<std::string> block_names = { "A", "B", "C", "D" };
    for (const std::string& block_name : block_names) {
        const std::string prefix = "net.block.[" + block_name + "].";
        config_data.Set(prefix + "type", std::string("Dropout"));
        config_data.Set(prefix + "dropout_rate", std::string("@dp"));
    }
    config_data.Set("net.config_profile.[dp].type", std::string("linear"));
    config_data.Set("net.config_profile.[dp].start", 0.0);
    config_data.Set("net.config_profile.[dp].end", 0.1);
    config_data.Set("net.branch.[feature].bind", std::string("obs"));
    config_data.Set("net.branch.[feature].structure", std::string("A(*3) > B(*3) > C(*9) > D(*3)"));
    config_data.Set("net.body.output.[feature]", std::string("feature"));

    anet::nn::NetworkConfig config(config_data);
    const auto json = config.ToJson();
    CHECK(json.at("config_profiles").at("dp").at("type") == "linear");
    CHECK(json.at("config_profiles").at("dp").at("start") == "0");
    CHECK(json.at("config_profiles").at("dp").at("end") == "0.1");

    auto network_struct = anet::nn::NetworkStructBuilder::Build(
        config, config.branches.at("feature").structure_str, MakeTestModuleRandomSource());
    const auto rates = GetDropoutRates(network_struct);

    REQUIRE(rates.size() == 18);
    for (size_t i = 0; i < rates.size(); ++i) {
        const double expected = 0.1 * static_cast<double>(i) / static_cast<double>(rates.size() - 1);
        INFO("i=" << i);
        CHECK(rates[i] == Catch::Approx(expected).margin(1.0e-12));
    }
    CHECK(rates[3] > rates[2]);
    CHECK(rates[6] > rates[5]);
    CHECK(rates[15] > rates[14]);
}

TEST_CASE("NetworkConfig merges global catalogs into an agent-owned net tree", "[nn][config][agent_net]")
{
    EnsureNNInitialized();
    anet::test::LogCaptureGuard logs;
    anet::ConfigData config_data;
    config_data.Set("net.block.[Drop].type", "Dropout");
    config_data.Set("net.block.[Drop].dropout_rate", 0.25);
    config_data.Set("net.config_profile.[dp].type", "linear");
    config_data.Set("net.config_profile.[dp].start", 0.0);
    config_data.Set("net.config_profile.[dp].end", 0.5);
    config_data.Set("DefaultDQNAgent.net.block.[Drop].dropout_rate", 0.4);
    config_data.Set("DefaultDQNAgent.net.config_profile.[dp].end", 0.75);
    config_data.Set("DefaultDQNAgent.net.branch.[feature].bind", "obs");
    config_data.Set("DefaultDQNAgent.net.branch.[feature].structure", "Drop(*2)");
    config_data.Set("DefaultDQNAgent.net.body.output.[features]", "feature");

    const anet::nn::NetworkConfig config(config_data, "DefaultDQNAgent.net");

    REQUIRE(config.block_configs.contains("Drop"));
    CHECK(config.block_configs.at("Drop").type == "Dropout");
    CHECK(config.block_configs.at("Drop").config_data.Get("dropout_rate") == "0.4");
    REQUIRE(config.config_profiles.contains("dp"));
    CHECK(config.config_profiles.at("dp").config_data.Get<double>("start") == Catch::Approx(0.0));
    CHECK(config.config_profiles.at("dp").config_data.Get<double>("end") == Catch::Approx(0.75));
    REQUIRE(config.branches.contains("feature"));
    CHECK(config.output_keys.at("features") == "feature");
    CHECK_NOTHROW(anet::nn::NetworkBodyBuilder::Build(config,
        {{"obs", MakeConfigProfileVectorSpec()}}, MakeTestModuleRandomSource()));
    CHECK(config_data.GetUnreadKeys().empty());
    anet::WarnUnreadConfigKeys(config_data);
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 0);
}

TEST_CASE("Network config profile returns start for a single marker", "[nn][config_profile]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[One].type", std::string("Dropout"));
    config_data.Set("net.block.[One].dropout_rate", std::string("@single"));
    config_data.Set("net.config_profile.[single].type", std::string("linear"));
    config_data.Set("net.config_profile.[single].start", 0.25);
    config_data.Set("net.config_profile.[single].end", 0.75);
    config_data.Set("net.branch.[feature].bind", std::string("obs"));
    config_data.Set("net.branch.[feature].structure", std::string("One"));

    anet::nn::NetworkConfig config(config_data);
    auto network_struct = anet::nn::NetworkStructBuilder::Build(
        config, config.branches.at("feature").structure_str, MakeTestModuleRandomSource());
    const auto rates = GetDropoutRates(network_struct);

    REQUIRE(rates.size() == 1);
    CHECK(rates[0] == Catch::Approx(0.25).margin(1.0e-12));
}

TEST_CASE("Network config profile supports branch-local overrides", "[nn][config_profile]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[Drop].type", std::string("Dropout"));
    config_data.Set("net.block.[Drop].dropout_rate", std::string("@dp"));
    config_data.Set("net.config_profile.[dp].type", std::string("linear"));
    config_data.Set("net.config_profile.[dp].start", 0.25);
    config_data.Set("net.config_profile.[dp].end", 0.5);
    config_data.Set("net.branch.[base].bind", std::string("obs"));
    config_data.Set("net.branch.[base].structure", std::string("Drop(*2)"));
    config_data.Set("net.branch.[wide].bind", std::string("obs"));
    config_data.Set("net.branch.[wide].structure", std::string("Drop(*2)"));
    config_data.Set("net.branch.[wide].config_profile.[dp].end", 0.75);

    anet::nn::NetworkConfig config(config_data);
    const auto json = config.ToJson();
    CHECK(json.at("branches").at("wide").at("config_profiles").at("dp").at("end") == "0.75");

    anet::TensorSpecMap input_specs;
    input_specs["obs"] = MakeConfigProfileVectorSpec();
    auto body = anet::nn::NetworkBodyBuilder::Build(config, input_specs, MakeTestModuleRandomSource());
    REQUIRE(body);

    const auto base_rates = GetDropoutRates(GetBranchNetworkStruct(body, "base"));
    REQUIRE(base_rates.size() == 2);
    CHECK(base_rates[0] == Catch::Approx(0.25).margin(1.0e-12));
    CHECK(base_rates[1] == Catch::Approx(0.5).margin(1.0e-12));

    const auto wide_rates = GetDropoutRates(GetBranchNetworkStruct(body, "wide"));
    REQUIRE(wide_rates.size() == 2);
    CHECK(wide_rates[0] == Catch::Approx(0.25).margin(1.0e-12));
    CHECK(wide_rates[1] == Catch::Approx(0.75).margin(1.0e-12));

    // 実際に参照するbranch専用profileは、既読状態に関わらず未知キーを拒否する。
    config_data.Set("net.branch.[wide].config_profile.[dp].typo", 9);
    CHECK(config_data.Get<int>("net.branch.[wide].config_profile.[dp].typo") == 9);
    const anet::nn::NetworkConfig invalid(config_data);
    CHECK_THROWS_WITH(anet::nn::NetworkBodyBuilder::Build(invalid, input_specs, MakeTestModuleRandomSource()),
        Catch::Matchers::ContainsSubstring("config_profile.[dp]")
        && Catch::Matchers::ContainsSubstring("typo = 9"));
}

TEST_CASE("Unused shared NN definitions are validated only when referenced", "[nn][config][rfd0117]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Drop].type", "Dropout");
    data.Set("net.block.[Drop].dropout_rate", 0.25);
    data.Set("net.block.[unused].typo", "not a module setting");
    data.Set("net.config_profile.[unused].type", "linear");
    data.Set("net.config_profile.[unused].end", "not a number");
    data.Set("net.config_profile.[unused].typo", "unknown field");
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Drop");
    REQUIRE_NOTHROW([&] {
        const anet::nn::NetworkConfig config(data);
        const auto network = anet::nn::NetworkStructBuilder::Build(config, "Drop", MakeTestModuleRandomSource());
        CHECK(GetDropoutRates(network).at(0) == Catch::Approx(0.25));
        CHECK_FALSE(config.ToJson().empty());
    }());
    data.Set("net.block.[Drop].dropout_rate", "@unused");
    CHECK_THROWS([&] {
        const anet::nn::NetworkConfig config(data);
        return anet::nn::NetworkStructBuilder::Build(config, "Drop", MakeTestModuleRandomSource());
    }());
}

TEST_CASE("NN catalog reads distinguish shared inventory from unused branch profiles", "[nn][config][rfd0117]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Drop].type", "Dropout");
    data.Set("net.block.[Drop].dropout_rate", "@dp");
    data.Set("net.block.[unused].typo", "unvalidated");
    data.Set("net.config_profile.[dp].type", "linear");
    data.Set("net.config_profile.[dp].start", 0.0);
    data.Set("net.config_profile.[dp].end", 0.9);
    data.Set("net.config_profile.[unused].end", "unvalidated");
    data.Set("net.block.typo", "not-an-item");
    data.Set("net.config_profile.typo", "not-an-item");
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Drop(*2)");
    data.Set("net.branch.[feature].auto_format", true);
    data.Set("net.branch.[feature].config_profile.[dp].end", 0.5);
    data.Set("net.branch.[feature].config_profile.[unused].end", "unvalidated");
    data.Set("net.body.output.[features]", "feature");
    anet::test::LogCaptureGuard logs;
    const anet::nn::NetworkConfig config(data);
    const auto before_dump = data.GetUnreadKeys();
    CHECK_FALSE(config.ToJson().empty());
    CHECK(data.GetUnreadKeys() == before_dump);
    const auto body = anet::nn::NetworkBodyBuilder::Build(config,
        {{"obs", MakeConfigProfileVectorSpec()}}, MakeTestModuleRandomSource());
    REQUIRE(body);
    const auto rates = GetDropoutRates(GetBranchNetworkStruct(body, "feature"));
    REQUIRE(rates.size() == 2);
    CHECK(rates.at(1) == Catch::Approx(0.5));
    const auto unread = data.GetUnreadKeys();
    REQUIRE(unread.size() == 3);
    CHECK(unread.at(0).first == "net.block.typo");
    CHECK(unread.at(1).first == "net.branch.[feature].config_profile.[unused].end");
    CHECK(unread.at(2).first == "net.config_profile.typo");
    logs.Flush();
    CHECK(std::ranges::none_of(logs.Records(), [](const auto& record) { return record.level == wxLOG_Warning; }));
    anet::WarnUnreadConfigKeys(data);
    anet::WarnUnreadConfigKeys(data);
    logs.Flush();
    REQUIRE(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning,
        {"Unread config keys: 3", "net.branch.[feature].config_profile.[unused].end = unvalidated"}));
}

TEST_CASE("Network config profile leaves marker-free branches on original config", "[nn][config_profile]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[Drop].type", std::string("Dropout"));
    config_data.Set("net.block.[Drop].dropout_rate", 0.25);
    config_data.Set("net.config_profile.[unused].type", std::string("linear"));
    config_data.Set("net.config_profile.[unused].start", 0.0);
    config_data.Set("net.config_profile.[unused].end", 0.5);
    config_data.Set("net.branch.[feature].bind", std::string("obs"));
    config_data.Set("net.branch.[feature].structure", std::string("Drop"));

    anet::nn::NetworkConfig config(config_data);
    anet::TensorSpecMap input_specs;
    input_specs["obs"] = MakeConfigProfileVectorSpec();
    auto body = anet::nn::NetworkBodyBuilder::Build(config, input_specs, MakeTestModuleRandomSource());
    REQUIRE(body);

    auto network_struct = anet::nn::NetworkStructBuilder::Build(
        config, config.branches.at("feature").structure_str, MakeTestModuleRandomSource());
    const auto rates = GetDropoutRates(network_struct);

    REQUIRE(rates.size() == 1);
    CHECK(rates[0] == Catch::Approx(0.25).margin(1.0e-12));
}

TEST_CASE("Network config profile rejects invalid marker settings", "[nn][config_profile]")
{
    EnsureNNInitialized();

    anet::ConfigData undefined_group;
    undefined_group.Set("net.block.[Drop].type", std::string("Dropout"));
    undefined_group.Set("net.block.[Drop].dropout_rate", std::string("@missing"));
    undefined_group.Set("net.branch.[feature].bind", std::string("obs"));
    undefined_group.Set("net.branch.[feature].structure", std::string("Drop"));
    anet::nn::NetworkConfig undefined_config(undefined_group);
    CHECK_THROWS(anet::nn::NetworkStructBuilder::Build(
        undefined_config, undefined_config.branches.at("feature").structure_str,
        MakeTestModuleRandomSource()));

    auto selected_group = undefined_group;
    selected_group.Set("net.block.[Drop].dropout_rate", "@dp");
    const auto build = [&](const anet::ConfigData& data) {
        const anet::nn::NetworkConfig config(data);
        return anet::nn::NetworkStructBuilder::Build(config, "Drop", MakeTestModuleRandomSource());
    };
    auto missing_end = selected_group;
    missing_end.Set("net.config_profile.[dp].type", std::string("linear"));
    missing_end.Set("net.config_profile.[dp].start", 0.0);
    CHECK_THROWS_WITH(build(missing_end), Catch::Matchers::ContainsSubstring("net.config_profile.[dp].end"));

    auto legacy_minmax = selected_group;
    legacy_minmax.Set("net.config_profile.[dp].type", std::string("linear"));
    legacy_minmax.Set("net.config_profile.[dp].min", 0.0);
    legacy_minmax.Set("net.config_profile.[dp].max", 1.0);
    CHECK_THROWS_WITH(build(legacy_minmax), Catch::Matchers::ContainsSubstring("net.config_profile.[dp]"));

    auto unknown_type = selected_group;
    unknown_type.Set("net.config_profile.[dp].type", std::string("cosine"));
    unknown_type.Set("net.config_profile.[dp].end", 1.0);
    CHECK_THROWS_WITH(build(unknown_type), Catch::Matchers::ContainsSubstring("net.config_profile.[dp].type"));
}

TEST_CASE("Network config profile expands same group independently per branch", "[nn][config_profile]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[A].type", std::string("Dropout"));
    config_data.Set("net.block.[A].dropout_rate", std::string("@dp"));
    config_data.Set("net.block.[B].type", std::string("Dropout"));
    config_data.Set("net.block.[B].dropout_rate", std::string("@dp"));
    config_data.Set("net.config_profile.[dp].type", std::string("linear"));
    config_data.Set("net.config_profile.[dp].start", 0.0);
    config_data.Set("net.config_profile.[dp].end", 0.5);
    config_data.Set("net.branch.[feature_a].bind", std::string("obs_a"));
    config_data.Set("net.branch.[feature_a].structure", std::string("A(*2)"));
    config_data.Set("net.branch.[feature_b].bind", std::string("obs_b"));
    config_data.Set("net.branch.[feature_b].structure", std::string("B(*3)"));

    anet::nn::NetworkConfig config(config_data);
    anet::TensorSpecMap input_specs;
    input_specs["obs_a"] = MakeConfigProfileVectorSpec();
    input_specs["obs_b"] = MakeConfigProfileVectorSpec();

    auto body = anet::nn::NetworkBodyBuilder::Build(config, input_specs, MakeTestModuleRandomSource());
    REQUIRE(body);

    const auto a_rates = GetDropoutRates(GetBranchNetworkStruct(body, "feature_a"));
    REQUIRE(a_rates.size() == 2);
    CHECK(a_rates[0] == Catch::Approx(0.0).margin(1.0e-12));
    CHECK(a_rates[1] == Catch::Approx(0.5).margin(1.0e-12));

    const auto b_rates = GetDropoutRates(GetBranchNetworkStruct(body, "feature_b"));
    REQUIRE(b_rates.size() == 3);
    CHECK(b_rates[0] == Catch::Approx(0.0).margin(1.0e-12));
    CHECK(b_rates[1] == Catch::Approx(0.25).margin(1.0e-12));
    CHECK(b_rates[2] == Catch::Approx(0.5).margin(1.0e-12));
}

TEST_CASE("Branch config profile diagnostics identify the profile's full location", "[nn][config_profile][rfd0194]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Drop].type", "Dropout");
    data.Set("net.block.[Drop].dropout_rate", "@dp");
    data.Set("Agent.net.branch.[feature].bind", "obs");
    data.Set("Agent.net.branch.[feature].structure", "Drop");
    const std::string prefix = "Agent.net.branch.[feature].config_profile.[dp]";
    const auto build = [&] {
        return anet::nn::NetworkBodyBuilder::Build(anet::nn::NetworkConfig(data, "Agent.net"),
            {{"obs", MakeConfigProfileVectorSpec()}}, MakeTestModuleRandomSource());
    };

    SECTION("missing definition lists the locations where a definition can be supplied") {
        CHECK_THROWS_WITH(build(), Catch::Matchers::ContainsSubstring("net.config_profile.[dp], Agent.net.config_profile.[dp], " + prefix)
            && Catch::Matchers::ContainsSubstring("net.block.[Drop].dropout_rate"));
    }
    SECTION("missing end points to the branch profile") {
        data.Set(prefix + ".start", 0.1);
        CHECK_THROWS_WITH(build(), Catch::Matchers::ContainsSubstring("Missing required " + prefix + ".end"));
    }
    SECTION("an unread branch field names both the owner and the field") {
        data.Set(prefix + ".end", 0.5);
        data.Set(prefix + ".ennd", 0.5);
        CHECK_THROWS_WITH(build(), Catch::Matchers::ContainsSubstring("Unread config keys in " + prefix + ":")
            && Catch::Matchers::ContainsSubstring(prefix + ".ennd"));
    }
}


// ======================================================
// Network のコピーと出力
// ======================================================

TEST_CASE("Network copies preceding tensors before a missing target key", "[nn][soft-copy][rfd0211]")
{
    constexpr char kFirstTensor[] = "first_tensor";
    constexpr char kMissingTensor[] = "missing_tensor";
    constexpr char kOtherTensor[] = "other_tensor";

    auto source = MakeSoftCopyTestNetwork(10.0f, 42);
    auto target = MakeSoftCopyTestNetwork(2.0f, 7);
    const auto missing_key = Catch::Matchers::ContainsSubstring(kMissingTensor);

    SECTION("hard update copies preceding parameters") {
        source->register_parameter(kFirstTensor, torch::tensor({10.0f, 11.0f}));
        source->register_parameter(kMissingTensor, torch::tensor(20.0f));
        const auto copied = target->register_parameter(kFirstTensor, torch::zeros({2}));
        const auto other = target->register_parameter(kOtherTensor, torch::tensor(7.0f));

        CHECK_THROWS_WITH(source->CopyTo(*target), missing_key);
        CHECK(torch::equal(copied, torch::tensor({10.0f, 11.0f})));
        CHECK(other.item<float>() == 7.0f);
    }
    SECTION("hard update reports an earlier shape mismatch first") {
        source->register_parameter(kFirstTensor, torch::zeros({2}));
        source->register_parameter(kMissingTensor, torch::tensor(20.0f));
        target->register_parameter(kFirstTensor, torch::zeros({3}));
        target->register_parameter(kOtherTensor, torch::tensor(7.0f));

        CHECK_THROWS_WITH(source->CopyTo(*target), Catch::Matchers::ContainsSubstring("size of tensor"));
    }
    SECTION("soft update copies preceding integer buffers") {
        source->register_buffer(kFirstTensor, torch::tensor(int64_t{42}));
        source->register_buffer(kMissingTensor, torch::tensor(int64_t{20}));
        const auto copied = target->register_buffer(kFirstTensor, torch::tensor(int64_t{2}));
        const auto other = target->register_buffer(kOtherTensor, torch::tensor(int64_t{7}));

        CHECK_THROWS_WITH(source->SoftCopyTo(*target, 0.001), missing_key);
        CHECK(copied.item<int64_t>() == 42);
        CHECK(other.item<int64_t>() == 7);
    }
}

TEST_CASE("Network SoftCopyTo blends parameters and floating buffers", "[nn][soft-copy]")
{
    auto source = MakeSoftCopyTestNetwork(/*base=*/10.0f, /*counter=*/42);
    auto target = MakeSoftCopyTestNetwork(/*base=*/2.0f, /*counter=*/7);
    const double tau = 0.25;

    std::map<std::string, torch::Tensor> before_params;
    std::map<std::string, torch::Tensor> before_buffers;
    for (const auto& kv : target->named_parameters(true)) {
        before_params.emplace(kv.key(), kv.value().detach().clone());
    }
    for (const auto& kv : target->named_buffers(true)) {
        before_buffers.emplace(kv.key(), kv.value().detach().clone());
    }

    source->SoftCopyTo(*target, tau);

    auto src_params = source->named_parameters(true);
    auto dst_params = target->named_parameters(true);
    REQUIRE(src_params.size() == dst_params.size());
    for (const auto& kv : src_params) {
        INFO("param name=" << kv.key());
        const auto& before = before_params.at(kv.key());
        auto expected = before + (kv.value().detach() - before) * tau;
        CHECK(torch::equal(dst_params[kv.key()].detach(), expected));
    }

    auto src_buffers = source->named_buffers(true);
    auto dst_buffers = target->named_buffers(true);
    REQUIRE(src_buffers.size() == dst_buffers.size());
    for (const auto& kv : src_buffers) {
        INFO("buffer name=" << kv.key());
        if (kv.value().is_floating_point()) {
            const auto& before = before_buffers.at(kv.key());
            auto expected = before + (kv.value().detach() - before) * tau;
            CHECK(torch::equal(dst_buffers[kv.key()].detach(), expected));
        } else {
            CHECK(torch::equal(dst_buffers[kv.key()].detach(), kv.value().detach()));
        }
    }
}

TEST_CASE("Network forward trace captures branch-prefixed visual layers", "[nn][trace]")
{
    auto network = MakeTraceTestNetwork();
    auto input_tensor = torch::arange(8, torch::kFloat32).view({ 2, 1, 2, 2 });
    anet::TensorDict input{ { "obs", input_tensor } };
    anet::ForwardCapture capture({std::string(anet::nn::kNnTracePrefix)});
    auto out = network->Forward(input, &capture);
    anet::TensorDict trace;
    for (const auto& [key, value] : capture.GetAll(anet::nn::kNnTracePrefix)) {
        trace.Set(key.substr(anet::nn::kNnTracePrefix.size()), value);
    }

    REQUIRE(out.Contains("feature"));
    REQUIRE(trace.Contains("feature/00_Input"));
    REQUIRE(trace.Contains("feature/01_Conv2d_0"));
    CHECK(torch::equal(trace.At("feature/00_Input"), input_tensor));
    CHECK(torch::equal(trace.At("feature/01_Conv2d_0"), input_tensor + 1.0f));
}

TEST_CASE("Body-only Network exposes forward TensorDictFunction", "[nn][function]")
{
    auto network = MakeBodyOnlyDotTestNetwork();
    auto input_tensor = torch::tensor({ { 1.0f, 2.0f }, { 3.0f, 4.0f } });
    anet::TensorDict input{ { "obs", input_tensor } };

    auto forward_func = network->GetTensorDictFunction("forward");
    REQUIRE(forward_func.has_value());
    CHECK_FALSE(network->GetTensorDictFunction("feature").has_value());

    auto direct_out = network->Forward(input);
    auto func_out = (*forward_func)(input);

    REQUIRE(direct_out.Contains("feature"));
    REQUIRE(func_out.Contains("feature"));
    CHECK(torch::equal(func_out.At("feature"), direct_out.At("feature")));
}

static constexpr char kLinearWeightParameter[] = "linear.weight";
static constexpr char kConv2dWeightParameter[] = "conv2d.weight";


// ======================================================
// 重みの初期化
// ======================================================

TEST_CASE("Linear and Conv2d blocks apply variance scaling from their configuration", "[nn][init][rfd0193]")
{
    EnsureNNInitialized();
    const auto scale_text = GENERATE("0.5773502691896258", "1.0");
    const double scale = std::stod(scale_text);
    constexpr int64_t fan_in = 256;
    anet::ConfigData config;
    config.Set("init.mode", anet::nn::WeightInitConfig::kVarianceScalingMode);
    config.Set("init.variance_scale", scale_text);

    torch::manual_seed(19301);
    const auto check_distribution = [&](const torch::Tensor& weight, const torch::Tensor& bias) {
        const double expected_variance = scale / fan_in;
        const double bound = std::sqrt(3.0 * expected_variance);
        CHECK(weight.abs().max().item<double>() <= bound * (1.0 + 1.0e-6));
        CHECK(weight.var().item<double>() == Catch::Approx(expected_variance).epsilon(0.05));
        CHECK(torch::equal(bias, torch::zeros_like(bias)));
    };
    SECTION("Linear") {
        config.Set("linear.out_features", 512);
        config.Set("linear.bias", true);
        auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
            config, anet::nn::ModuleContext{});
        (void)module->Forward(torch::zeros({1, fan_in}), anet::nn::NetworkForwardContext::GetDefault());
        const auto params = module->named_parameters();
        check_distribution(params[kLinearWeightParameter], params["linear.bias"]);
    }
    SECTION("Conv2d") {
        config.Set("conv.out_channels", 32);
        config.Set("conv.kernel_size", 8);
        auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Conv2d")->CreateModule(
            config, anet::nn::ModuleContext{});
        (void)module->Forward(torch::zeros({1, 4, 8, 8}), anet::nn::NetworkForwardContext::GetDefault());
        const auto params = module->named_parameters();
        check_distribution(params[kConv2dWeightParameter], params["conv2d.bias"]);
    }
    SECTION("grouped Conv2d") {
        auto conv = torch::nn::Conv2d(torch::nn::Conv2dOptions(8, 32, 8).groups(2).bias(true));
        const anet::nn::WeightInitConfig init{
            .mode = anet::nn::WeightInitConfig::kVarianceScalingMode, .variance_scale = scale};
        anet::nn::WeightInitializer::Initialize(conv, init);
        check_distribution(conv->weight, conv->bias);
    }
}

TEST_CASE("Variance scaling rejects bounds the weight dtype cannot represent", "[nn][init][rfd0193][variance-scaling-bounds]")
{
    const double scale = GENERATE(1.0e-100, 1.0e80);
    auto layer = torch::nn::Linear(torch::nn::LinearOptions(256, 32).bias(true));
    layer->to(torch::kFloat32);
    const auto original_weight = layer->weight.detach().clone();
    const auto original_bias = layer->bias.detach().clone();
    const anet::nn::WeightInitConfig config{
        .mode = anet::nn::WeightInitConfig::kVarianceScalingMode, .variance_scale = scale};
    std::ostringstream scale_text;
    scale_text << scale;
    CHECK_THROWS_WITH(anet::nn::WeightInitializer::Initialize(layer, config),
        Catch::Matchers::ContainsSubstring("Invalid variance_scale (not read from config)=" + scale_text.str())
        && Catch::Matchers::ContainsSubstring("expected uniform bound in [")
        && Catch::Matchers::ContainsSubstring("Float")
        && Catch::Matchers::ContainsSubstring("fan_in=256"));
    CHECK(torch::equal(layer->weight, original_weight));
    CHECK(torch::equal(layer->bias, original_bias));
}

TEST_CASE("Variance scaling rejects complex weights before writing parameters", "[nn][init][rfd0193][variance-scaling-dtype]")
{
    auto layer = torch::nn::Linear(torch::nn::LinearOptions(4, 3).bias(true));
    layer->to(torch::kComplexFloat);
    const auto original_weight = layer->weight.detach().clone();
    const auto original_bias = layer->bias.detach().clone();
    const anet::nn::WeightInitConfig config{.mode = anet::nn::WeightInitConfig::kVarianceScalingMode};
    CHECK_THROWS_WITH(anet::nn::WeightInitializer::Initialize(layer, config),
        Catch::Matchers::ContainsSubstring("Invalid variance_scale (not read from config)=1")
        && Catch::Matchers::ContainsSubstring("expected real floating-point weight dtype")
        && Catch::Matchers::ContainsSubstring("ComplexFloat"));
    CHECK(torch::equal(layer->weight, original_weight));
    CHECK(torch::equal(layer->bias, original_bias));
}

TEST_CASE("Variance scaling requires weight output and input axes", "[nn][init][rfd0193][variance-scaling-shape]")
{
    auto layer = torch::nn::Linear(torch::nn::LinearOptions(4, 3).bias(true));
    const auto rank = GENERATE(0, 1);
    CAPTURE(rank);
    layer->weight = rank == 0 ? torch::full({}, 2.0) : torch::full({3}, 2.0);
    const auto original_weight = layer->weight.clone();
    const auto original_bias = layer->bias.detach().clone();
    const anet::nn::WeightInitConfig config{.mode = anet::nn::WeightInitConfig::kVarianceScalingMode};

    CHECK_THROWS_WITH(anet::nn::WeightInitializer::Initialize(layer, config),
        Catch::Matchers::ContainsSubstring("Invalid variance_scale (not read from config)=1")
        && Catch::Matchers::ContainsSubstring("expected weight rank >= 2")
        && Catch::Matchers::ContainsSubstring("actual rank=" + std::to_string(rank)));
    CHECK(torch::equal(layer->weight, original_weight));
    CHECK(torch::equal(layer->bias, original_bias));
}

TEST_CASE("Variance scaling keeps low-precision samples within the configured bound", "[nn][init][rfd0193][variance-scaling-precision]")
{
    const auto device = GENERATE(torch::kCPU, torch::kCUDA);
    CAPTURE(device);
    if (device == torch::kCUDA && !torch::cuda::is_available()) SKIP("CUDA is unavailable");
    constexpr int64_t fan_in = 256;
    constexpr int64_t out_features = 512;
    auto layer = torch::nn::Linear(torch::nn::LinearOptions(fan_in, out_features).bias(true));
    double scale = 1.0e-12;
    SECTION("Float16 subnormal bound") {
        layer->to(device, torch::kFloat16);
    }
    SECTION("BFloat16 near a rounding boundary") {
        layer->to(device, torch::kBFloat16);
        const double bound = 1.0 + 0.75 * static_cast<double>(std::numeric_limits<at::BFloat16>::epsilon());
        scale = bound * bound * fan_in / 3.0;
    }
    torch::manual_seed(19303);
    const anet::nn::WeightInitConfig config{
        .mode = anet::nn::WeightInitConfig::kVarianceScalingMode, .variance_scale = scale};
    anet::nn::WeightInitializer::Initialize(layer, config);

    const auto weight = layer->weight.to(torch::kFloat64);
    const double bound = std::sqrt(3.0 * scale / fan_in);
    CHECK(weight.abs().max().item<double>() <= bound);
    CHECK(weight.abs().max().item<double>() > 0.0);
    CHECK(torch::equal(layer->bias, torch::zeros_like(layer->bias)));
}

TEST_CASE("Block factories reject invalid variance scales before forward", "[nn][init][rfd0193]")
{
    EnsureNNInitialized();
    const auto [factory_name, prefix] = GENERATE(Catch::Generators::values<std::pair<std::string, std::string>>({
        {"Linear", "init"}, {"Conv1d", "init"}, {"Conv2d", "init"},
        {"ResBlock", "init1"}, {"ResBlock", "init2"}, {"ResBlock", "init_ds"},
        {"CNBlock", "init_dw"}, {"CNBlock", "init_pw1"}, {"CNBlock", "init_pw2"}}));
    CAPTURE(factory_name, prefix);
    anet::ConfigData config;
    const auto key = prefix + ".variance_scale";
    config.Set(key, 0.0);
    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory(factory_name);
    CHECK_THROWS_WITH(factory->CreateModule(config, anet::nn::ModuleContext{}),
        Catch::Matchers::ContainsSubstring("Invalid " + key + "=0; expected > 0."));
}

TEST_CASE("Blocks keep first-forward weight initialization failures", "[nn][init][rfd0193][weight-init-failure]")
{
    EnsureNNInitialized();
    anet::ConfigData config;
    const char* type = nullptr;
    const char* init_prefix = nullptr;
    torch::Tensor input;
    SECTION("Linear") {
        type = "Linear";
        init_prefix = "init";
        config.Set("linear.out_features", 16);
        input = torch::zeros({1, 4}, torch::kFloat32);
    }
    SECTION("Conv1d") {
        type = "Conv1d";
        init_prefix = "init";
        config.Set("conv.out_channels", 8);
        input = torch::zeros({1, 4, 8}, torch::kFloat32);
    }
    SECTION("Conv2d") {
        type = "Conv2d";
        init_prefix = "init";
        config.Set("conv.out_channels", 8);
        input = torch::zeros({1, 4, 8, 8}, torch::kFloat32);
    }
    SECTION("ResBlock main path with matching convolution shapes") {
        type = "ResBlock";
        init_prefix = GENERATE("init1", "init2");
        config.Set("res.channels", 4);
        input = torch::zeros({1, 4, 8, 8}, torch::kFloat32);
    }
    SECTION("ResBlock shortcut") {
        type = "ResBlock";
        init_prefix = "init_ds";
        config.Set("res.channels", 8);
        input = torch::zeros({1, 4, 8, 8}, torch::kFloat32);
    }
    SECTION("CNBlock final convolution") {
        type = "CNBlock";
        init_prefix = "init_pw2";
        config.Set("cn.channels", 8);
        input = torch::zeros({1, 8, 8, 8}, torch::kFloat32);
    }
    config.Set(std::string(init_prefix) + ".mode", anet::nn::WeightInitConfig::kVarianceScalingMode);
    config.Set(std::string(init_prefix) + ".variance_scale", "1e-100");
    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory(type);
    auto module = factory->CreateModule(config, anet::nn::ModuleContext{});
    const auto& context = anet::nn::NetworkForwardContext::GetDefault();

    const auto configured_scale = Catch::Matchers::ContainsSubstring(
        "Invalid " + std::string(init_prefix) + ".variance_scale=1e-100");
    const auto failed_dtype = Catch::Matchers::ContainsSubstring("dtype=Float ");
    const auto error = configured_scale && failed_dtype;
    CHECK_THROWS_WITH(module->Forward(input, context), error);
    CHECK(module->named_children().is_empty());
    CHECK(module->named_parameters().is_empty());

    CHECK_THROWS_WITH(module->Forward(input, context), error);
    // 型を変えて同じ block を呼んでも最初の初期化失敗を返す。
    CHECK_THROWS_WITH(module->Forward(input.to(torch::kFloat64), context), error);
    CHECK(module->named_children().is_empty());
}

TEST_CASE("Blocks retain their default weight initialization distributions", "[nn][init][rfd0193]")
{
    EnsureNNInitialized();
    torch::manual_seed(19302);
    const auto parameters = [](const char* type, const anet::ConfigData& config, const torch::Tensor& input) {
        auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory(type);
        auto module = factory->CreateModule(config, anet::nn::ModuleContext{});
        (void)module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        return module->named_parameters();
    };
    const auto check_variance = [](const torch::Tensor& weight, double expected) {
        REQUIRE(weight.numel() >= 8192);
        CHECK(weight.var().item<double>() == Catch::Approx(expected).epsilon(0.05));
    };
    SECTION("Linear uses Xavier uniform") {
        anet::ConfigData config;
        config.Set("linear.out_features", 512);
        const auto weights = parameters("Linear", config, torch::zeros({1, 256}));
        const auto& weight = weights[kLinearWeightParameter];
        constexpr int64_t fan_sum = 256 + 512;
        CHECK(weight.abs().max().item<double>() <= std::sqrt(6.0 / fan_sum) * (1.0 + 1.0e-6));
        check_variance(weight, 2.0 / fan_sum);
    }
    SECTION("Conv1d and Conv2d use He fan_out") {
        anet::ConfigData config;
        config.Set("conv.out_channels", 64);
        config.Set("conv.kernel_size", 3);
        const auto conv1d = parameters("Conv1d", config, torch::zeros({1, 64, 5}));
        check_variance(conv1d["conv.weight"], 2.0 / (64 * 3));
        const auto conv2d = parameters("Conv2d", config, torch::zeros({1, 64, 5, 5}));
        check_variance(conv2d[kConv2dWeightParameter], 2.0 / (64 * 3 * 3));
    }
    SECTION("ResBlock uses He fan_out on conv1 and the shortcut, with conv2 initialized to zero") {
        anet::ConfigData config;
        config.Set("res.channels", 128);
        config.Set("res.kernel_size", 3);
        config.Set("res.norm_type", "none");
        const auto weights = parameters("ResBlock", config, torch::zeros({1, 64, 5, 5}));
        check_variance(weights["conv1.weight"], 2.0 / (128 * 3 * 3));
        check_variance(weights["ds_conv.weight"], 2.0 / 128);
        const auto& second = weights["conv2.weight"];
        REQUIRE(second.numel() >= 8192);
        CHECK(torch::equal(second, torch::zeros_like(second)));
    }
    SECTION("CNBlock uses standard deviation 0.02 on all three convolutions") {
        anet::ConfigData config;
        config.Set("cn.channels", 128);
        config.Set("cn.kernel_size", 9);
        config.Set("cn.norm_type", "none");
        const auto weights = parameters("CNBlock", config, torch::zeros({1, 128, 9, 9}));
        for (const auto* key : {"dwconv.weight", "pwconv1.weight", "pwconv2.weight"}) {
            CAPTURE(key);
            REQUIRE(weights[key].numel() >= 8192);
            CHECK(weights[key].std().item<double>() == Catch::Approx(0.02).epsilon(0.05));
        }
    }
}

TEST_CASE("WeightInitConfig validates shared settings without a config source", "[nn][init][weight-init-config]")
{
    // 正常な各方式と既存のgain自動選択は、利用側にかかわらず受け付ける。
    for (const std::string mode : {"default", "xavier", "he", "orthogonal", "constant", "trunc_normal",
        anet::nn::WeightInitConfig::kVarianceScalingMode}) {
        const anet::nn::WeightInitConfig config{.mode = mode, .manual_gain = -1.0};
        CHECK_NOTHROW(anet::nn::ValidateWeightInitConfig(config));
    }
    const anet::nn::WeightInitConfig unknown{.mode = "unsupported"};
    CHECK_THROWS_WITH(anet::nn::ValidateWeightInitConfig(unknown),
        Catch::Matchers::ContainsSubstring("Invalid mode (not read from config)='unsupported'; "
            "expected default, xavier, he, orthogonal, constant, trunc_normal or variance_scaling."));

    const anet::nn::WeightInitConfig unknown_nonlinearity{.mode = "xavier", .nonlinearity = "selu"};
    CHECK_THROWS_WITH(anet::nn::ValidateWeightInitConfig(unknown_nonlinearity),
        Catch::Matchers::ContainsSubstring("Invalid nonlinearity (not read from config)='selu'; expected relu, linear, tanh or leaky_relu."));

    // 設定パーサを通らないDTOでも、非有限値を論理キー付きで拒否する。
    using NumericField = double anet::nn::WeightInitConfig::*;
    const std::pair<const char*, NumericField> fields[]{
        {"manual_gain", &anet::nn::WeightInitConfig::manual_gain},
        {"constant_val", &anet::nn::WeightInitConfig::constant_val},
        {"trunc_std", &anet::nn::WeightInitConfig::trunc_std},
        {"trunc_a", &anet::nn::WeightInitConfig::trunc_a},
        {"trunc_b", &anet::nn::WeightInitConfig::trunc_b},
        {"variance_scale", &anet::nn::WeightInitConfig::variance_scale}};
    for (const auto& [key, field] : fields) {
        for (const double value : {std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
            INFO("key=" << key << " value=" << value);
            anet::nn::WeightInitConfig config;
            config.*field = value;
            std::ostringstream text;
            text << value;
            CHECK_THROWS_WITH(anet::nn::ValidateWeightInitConfig(config),
                Catch::Matchers::ContainsSubstring(
                    "Invalid " + std::string(key) + " (not read from config)=" + text.str() + "; expected finite value."));
        }
    }

    // 使用方式に依存しない数値範囲は、構築前に同じ条件で検証する。
    for (const double deviation : {0.0, -0.1}) {
        const anet::nn::WeightInitConfig config{.trunc_std = deviation};
        CHECK_THROWS_WITH(anet::nn::ValidateWeightInitConfig(config),
            Catch::Matchers::ContainsSubstring("trunc_std (not read from config)") && Catch::Matchers::ContainsSubstring("expected > 0"));
    }
    for (const auto& [lower, upper] : {std::pair{0.0, 0.0}, std::pair{1.0, -1.0}}) {
        const anet::nn::WeightInitConfig config{.trunc_a = lower, .trunc_b = upper};
        CHECK_THROWS_WITH(anet::nn::ValidateWeightInitConfig(config),
            Catch::Matchers::ContainsSubstring("trunc_a (not read from config)")
            && Catch::Matchers::ContainsSubstring("trunc_b (not read from config)"));
    }
    for (const int scale : {0, -1}) {
        const anet::nn::WeightInitConfig config{.mode = "default", .variance_scale = static_cast<double>(scale)};
        CHECK_THROWS_WITH(anet::nn::ValidateWeightInitConfig(config),
            Catch::Matchers::ContainsSubstring(
                "Invalid variance_scale (not read from config)=" + std::to_string(scale) + "; expected > 0."));
    }
}

TEST_CASE("WeightInitializer validates settings before changing parameters", "[nn][init][weight-init-config]")
{
    auto layer = MakeWeightInitTestLinear();
    FillWeightInitTestLinear(layer, 0.25, -0.75);
    // 直接指定したNaNをweight/biasへ書き込む前に失敗させる。
    const anet::nn::WeightInitConfig constant{
        .mode = "constant", .constant_val = std::numeric_limits<double>::quiet_NaN()};
    CHECK_THROWS_WITH(anet::nn::WeightInitializer::Initialize(layer, constant),
        Catch::Matchers::ContainsSubstring("constant_val (not read from config)"));
    CheckTensorClose(torch::full_like(layer->weight, 0.25), layer->weight);
    CheckTensorClose(torch::full_like(layer->bias, -0.75), layer->bias);

    // defaultの早期returnでも、認識済みの不正な設定を見逃さない。
    const anet::nn::WeightInitConfig unchanged{.mode = "default", .trunc_std = 0.0};
    CHECK_THROWS_WITH(anet::nn::WeightInitializer::Initialize(layer, unchanged),
        Catch::Matchers::ContainsSubstring("trunc_std (not read from config)"));
    CheckTensorClose(torch::full_like(layer->weight, 0.25), layer->weight);
    CheckTensorClose(torch::full_like(layer->bias, -0.75), layer->bias);
}

TEST_CASE("WeightInitializer string modes match torch initializers", "[nn][init]")
{
    anet::nn::WeightInitConfig config;
    CheckWeightInitMatchesDirect(config, 1701, [](torch::nn::Linear& expected) {
        torch::nn::init::xavier_uniform_(expected->weight);
        torch::nn::init::constant_(expected->bias, 0.0);
    });

    config.mode = "he";
    config.nonlinearity = "relu";
    CheckWeightInitMatchesDirect(config, 1702, [](torch::nn::Linear& expected) {
        torch::nn::init::kaiming_normal_(expected->weight, 0.0, torch::kFanOut, torch::kReLU);
        torch::nn::init::constant_(expected->bias, 0.0);
    });

    config.mode = "orthogonal";
    config.nonlinearity = "linear";
    config.manual_gain = 0.0;
    CheckWeightInitMatchesDirect(config, 1703, [](torch::nn::Linear& expected) {
        const double gain = torch::nn::init::calculate_gain(torch::kLinear);
        torch::nn::init::orthogonal_(expected->weight, gain);
        torch::nn::init::constant_(expected->bias, 0.0);
    });

    config.mode = "constant";
    config.constant_val = 0.25;
    CheckWeightInitMatchesDirect(config, 1704, [](torch::nn::Linear& expected) {
        torch::nn::init::constant_(expected->weight, 0.25);
        torch::nn::init::constant_(expected->bias, 0.25);
    });
}

TEST_CASE("WeightInitializer preserves default mode and rejects unknown modes", "[nn][init]")
{
    anet::nn::WeightInitConfig config;
    config.mode = "default";
    auto layer = MakeWeightInitTestLinear();
    FillWeightInitTestLinear(layer, 0.25, -0.75);
    anet::nn::WeightInitializer::Initialize(layer, config);
    CheckTensorClose(torch::full_like(layer->weight, 0.25), layer->weight);
    CheckTensorClose(torch::full_like(layer->bias, -0.75), layer->bias);

    for (const std::string mode : { "unknown", "2" }) {
        INFO("mode=" << mode);
        config.mode = mode;
        auto invalid_layer = MakeWeightInitTestLinear();
        CHECK_THROWS(anet::nn::WeightInitializer::Initialize(invalid_layer, config));
    }
}

TEST_CASE("WeightInitializer trunc_normal clamps range and zeros bias", "[nn][init]")
{
    anet::nn::WeightInitConfig config;
    config.mode = "trunc_normal";
    config.trunc_std = 0.02;
    config.trunc_a = -0.04;
    config.trunc_b = 0.04;

    auto layer = torch::nn::Linear(torch::nn::LinearOptions(512, 512).bias(true));
    torch::manual_seed(1710);
    anet::nn::WeightInitializer::Initialize(layer, config);

    CHECK(layer->weight.min().item<double>() >= config.trunc_a - 1.0e-7);
    CHECK(layer->weight.max().item<double>() <= config.trunc_b + 1.0e-7);
    const double actual_std = layer->weight.std().item<double>();
    CHECK(actual_std > 0.01);
    CHECK(actual_std < 0.025);
    CheckTensorClose(torch::zeros_like(layer->bias), layer->bias);

    config.trunc_std = 0.0;
    CHECK_THROWS(anet::nn::WeightInitializer::Initialize(layer, config));

    config.trunc_std = 0.02;
    config.trunc_a = 0.1;
    config.trunc_b = 0.1;
    CHECK_THROWS(anet::nn::WeightInitializer::Initialize(layer, config));
}


// ======================================================
// LayerNorm と CNBlock
// ======================================================

TEST_CASE("LayerNorm exposes backward-compatible eps config", "[nn][layernorm]")
{
    auto default_module = MakeLayerNormTestModule(4);
    auto default_config = default_module->GetCurrentConfigData();
    CHECK(std::stod(default_config.Get("eps")) == Catch::Approx(1.0e-5));

    auto explicit_module = MakeLayerNormTestModule(4, 1.0e-6);
    auto explicit_config = explicit_module->GetCurrentConfigData();
    CHECK(std::stod(explicit_config.Get("eps")) == Catch::Approx(1.0e-6));

    CHECK_THROWS(MakeLayerNormTestModule(0));
}

TEST_CASE("LayerNorm2d normalizes channel axis only", "[nn][layernorm2d]")
{
    auto module = MakeLayerNorm2dTestModule(3, /*eps=*/0.0);
    torch::Tensor input = torch::arange(0, 24, torch::kFloat32).reshape({ 2, 3, 2, 2 });
    torch::Tensor output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());

    CHECK(output.sizes() == input.sizes());

    auto mean = input.mean({ 1 }, /*keepdim=*/true);
    auto variance = (input - mean).pow(2).mean({ 1 }, /*keepdim=*/true);
    auto expected = (input - mean) / torch::sqrt(variance);
    CheckTensorClose(expected, output);
    CheckTensorClose(torch::zeros_like(output.mean({ 1 }, /*keepdim=*/true)), output.mean({ 1 }, /*keepdim=*/true));
    CheckTensorClose(torch::ones_like(output.pow(2).mean({ 1 }, /*keepdim=*/true)), output.pow(2).mean({ 1 }, /*keepdim=*/true));

    auto cd = module->GetCurrentConfigData();
    CHECK(cd.Get("num_channels") == "3");
    CHECK(std::stod(cd.Get("eps")) == Catch::Approx(0.0));
}

TEST_CASE("LayerNorm2d rejects invalid config and input", "[nn][layernorm2d]")
{
    CHECK_THROWS(MakeLayerNorm2dTestModule(0));

    auto module = MakeLayerNorm2dTestModule(3);
    CHECK_THROWS(module->Forward(torch::randn({ 2, 3, 4 }, torch::kFloat32), anet::nn::NetworkForwardContext::GetDefault()));
    CHECK_THROWS(module->Forward(torch::randn({ 2, 4, 2, 2 }, torch::kFloat32), anet::nn::NetworkForwardContext::GetDefault()));
}

TEST_CASE("CNBlock preserves shape and exposes config", "[nn][cnblock]")
{
    auto module = MakeCNBlockTestModule(
        /*channels=*/8,
        /*droppath_rate=*/0.25,
        /*layerscale_init=*/1.0e-6,
        /*norm_type=*/"layernorm2d",
        /*kernel_size=*/3,
        /*ffn_expand_ratio=*/2);

    torch::Tensor input = torch::randn({ 2, 8, 6, 6 }, torch::kFloat32);
    module->eval();
    torch::Tensor output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CHECK(output.sizes() == input.sizes());

    anet::ConfigData cd = module->GetCurrentConfigData();
    CHECK(cd.Get("channels") == "8");
    CHECK(cd.Get("kernel_size") == "3");
    CHECK(cd.Get("ffn_expand_ratio") == "2");
    CHECK(std::stod(cd.Get("layerscale_init")) == Catch::Approx(1.0e-6));
    CHECK(std::stod(cd.Get("droppath_rate")) == Catch::Approx(0.25));
    CHECK(cd.Get("norm_type") == "layernorm2d");
    CHECK(cd.Get("in_channels") == "8");

    auto gamma = GetNamedParameter(*module, "gamma");
    CheckTensorClose(torch::full_like(gamma, 1.0e-6), gamma);

    auto no_layerscale = MakeCNBlockTestModule(/*channels=*/8, /*droppath_rate=*/0.0, /*layerscale_init=*/0.0);
    (void)no_layerscale->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CHECK_FALSE(HasKey(no_layerscale->named_parameters(true), "gamma"));
}

TEST_CASE("CNBlock DropPath is eval no-op and train can return shortcut", "[nn][cnblock]")
{
    auto baseline = MakeCNBlockTestModule(/*channels=*/8, /*droppath_rate=*/0.0, /*layerscale_init=*/1.0);
    auto droppath = MakeCNBlockTestModule(/*channels=*/8, /*droppath_rate=*/0.5, /*layerscale_init=*/1.0);
    torch::Tensor input = torch::randn({ 2, 8, 6, 6 }, torch::kFloat32);

    baseline->eval();
    droppath->eval();
    (void)baseline->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    (void)droppath->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CopyModuleState(*baseline, *droppath);

    CheckTensorClose(baseline->Forward(input, anet::nn::NetworkForwardContext::GetDefault()), droppath->Forward(input, anet::nn::NetworkForwardContext::GetDefault()));

    auto shortcut_only = MakeCNBlockTestModule(/*channels=*/8, /*droppath_rate=*/0.999, /*layerscale_init=*/1.0);
    shortcut_only->train();
    (void)shortcut_only->Forward(input, anet::nn::NetworkForwardContext::GetDefault());

    bool saw_shortcut = false;
    for (int seed = 1500; seed < 1510; ++seed) {
        torch::manual_seed(seed);
        torch::Tensor output = shortcut_only->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        if (torch::allclose(input, output)) {
            saw_shortcut = true;
            break;
        }
    }
    CHECK(saw_shortcut);
}

TEST_CASE("CNBlock CPU fallback supports backward", "[nn][cnblock]")
{
    auto module = MakeCNBlockTestModule(
        /*channels=*/8,
        /*droppath_rate=*/0.0,
        /*layerscale_init=*/1.0,
        /*norm_type=*/"layernorm2d",
        /*kernel_size=*/3,
        /*ffn_expand_ratio=*/2);
    module->train();

    torch::Tensor input = torch::randn({ 2, 8, 5, 5 }, torch::kFloat32);
    input.requires_grad_(true);
    torch::Tensor loss = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).pow(2).mean();
    loss.backward();

    CHECK(input.grad().defined());
    CHECK(GetNamedParameter(*module, "gamma").grad().defined());
    CHECK(GetNamedParameter(*module, "dwconv.weight").grad().defined());
    CHECK(GetNamedParameter(*module, "pwconv1.weight").grad().defined());
    CHECK(GetNamedParameter(*module, "pwconv2.weight").grad().defined());
}

TEST_CASE("CNBlock supports disabling norm and validates invalid settings", "[nn][cnblock]")
{
    torch::Tensor input = torch::randn({ 2, 8, 5, 5 }, torch::kFloat32) + 0.5;

    auto with_norm = MakeCNBlockTestModule(
        /*channels=*/8,
        /*droppath_rate=*/0.0,
        /*layerscale_init=*/1.0,
        /*norm_type=*/"layernorm2d",
        /*kernel_size=*/3,
        /*ffn_expand_ratio=*/2,
        /*constant_init=*/true);
    auto without_norm = MakeCNBlockTestModule(
        /*channels=*/8,
        /*droppath_rate=*/0.0,
        /*layerscale_init=*/1.0,
        /*norm_type=*/"none",
        /*kernel_size=*/3,
        /*ffn_expand_ratio=*/2,
        /*constant_init=*/true);

    with_norm->eval();
    without_norm->eval();
    torch::Tensor norm_output = with_norm->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    torch::Tensor no_norm_output = without_norm->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CHECK_FALSE(torch::allclose(norm_output, no_norm_output));
    CHECK(without_norm->GetCurrentConfigData().Get("norm_type") == "none");

    CHECK_THROWS(MakeCNBlockTestModule(/*channels=*/0));
    CHECK_THROWS(MakeCNBlockTestModule(/*channels=*/3, /*droppath_rate=*/1.0));
    CHECK_THROWS(MakeCNBlockTestModule(
        /*channels=*/3,
        /*droppath_rate=*/0.0,
        /*layerscale_init=*/1.0e-6,
        /*norm_type=*/"layernorm2d",
        /*kernel_size=*/2));
    CHECK_THROWS(MakeCNBlockTestModule(
        /*channels=*/3,
        /*droppath_rate=*/0.0,
        /*layerscale_init=*/1.0e-6,
        /*norm_type=*/"layernorm2d",
        /*kernel_size=*/3,
        /*ffn_expand_ratio=*/0));
    CHECK_THROWS(MakeCNBlockTestModule(
        /*channels=*/3,
        /*droppath_rate=*/0.0,
        /*layerscale_init=*/1.0e-6,
        /*norm_type=*/"batch"));

    auto channel_mismatch = MakeCNBlockTestModule(/*channels=*/3);
    CHECK_THROWS(channel_mismatch->Forward(torch::randn({ 2, 4, 5, 5 }, torch::kFloat32), anet::nn::NetworkForwardContext::GetDefault()));
}


// ======================================================
// Network の構造表示と部分実行
// ======================================================

TEST_CASE("Network dot view emits structure by default and configurable details", "[nn][dot]")
{
    auto network = MakeDotTestNetwork();

    const auto structure_dot = network->MakeGraphViz(anet::nn::NetworkGraphVizConfig{})->ToDotString();
    CHECK(Contains(structure_dot, "rankdir=\"LR\""));
    CHECK(Contains(structure_dot, "\"block_feature.Scale_0.0\" [shape=plain"));
    CHECK(Contains(structure_dot, "\"input_obs\" -> \"branch_feature\""));
    CHECK(Contains(structure_dot, "label=\"obs\""));
    CHECK(Contains(structure_dot, "\"branch_feature\" -> \"block_feature.Scale_0.0\""));
    CHECK(Contains(structure_dot, "\"output_feature\" -> \"head\""));
    CHECK(Contains(structure_dot, "<B>Head</B>"));
    CHECK_FALSE(Contains(structure_dot, "bind</TD>"));
    CHECK_FALSE(Contains(structure_dot, "outputs"));
    CHECK_FALSE(Contains(structure_dot, "head_output"));
    CHECK_FALSE(Contains(structure_dot, "scale"));
    CHECK_FALSE(Contains(structure_dot, "params"));
    CHECK_FALSE(Contains(structure_dot, "dtype"));
    CHECK_FALSE(Contains(structure_dot, "auto_format"));
    CHECK_FALSE(Contains(structure_dot, "raw_keys"));

    anet::nn::NetworkGraphVizConfig detail_config;
    detail_config.show_param_shapes = true;
    detail_config.show_param_count = true;
    detail_config.show_tensor_specs = true;
    detail_config.layout = "TB";
    detail_config.float_precision = 2;

    const auto detail_dot = network->MakeGraphViz(detail_config)->ToDotString();
    CHECK(Contains(detail_dot, "rankdir=\"TB\""));
    CHECK(Contains(detail_dot, "\"block_feature.Scale_0.0\" [shape=plain"));
    CHECK(Contains(detail_dot, "shape"));
    CHECK(Contains(detail_dot, "[2]"));
    CHECK(Contains(detail_dot, "dtype"));
    CHECK(Contains(detail_dot, "scale"));
    CHECK(Contains(detail_dot, "1.23"));
    CHECK(Contains(detail_dot, "activation_mode"));
    CHECK(Contains(detail_dot, ">pre</TD>"));
    CHECK(Contains(detail_dot, "params"));
    CHECK(Contains(detail_dot, "6"));
    CHECK_FALSE(Contains(detail_dot, "auto_format"));
    CHECK_FALSE(Contains(detail_dot, "raw_keys"));

    detail_config.show_branch_config = true;
    const auto branch_detail_dot = network->MakeGraphViz(detail_config)->ToDotString();
    CHECK(Contains(branch_detail_dot, "auto_format"));
    CHECK(Contains(branch_detail_dot, ">false</TD>"));
    CHECK(Contains(branch_detail_dot, "raw_keys"));
    CHECK(Contains(branch_detail_dot, ">obs</TD>"));
    CHECK(Contains(branch_detail_dot, "bind_concat_dim"));
    CHECK(Contains(branch_detail_dot, ">1</TD>"));
}

TEST_CASE("Network dot view emits an edge for every bind product factor", "[nn][bind][dot]")
{
    anet::ConfigData config_data;
    config_data.Set("net.branch.[fusion].bind", "features * tau_embedding");
    config_data.Set("net.branch.[fusion].structure", "");
    config_data.Set("net.body.output.[features]", "fusion");
    const anet::nn::NetworkConfig config(config_data);

    anet::TensorSpecMap input_specs;
    input_specs["features"] = anet::TensorSpec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    input_specs["tau_embedding"] = anet::TensorSpec{
        .type = anet::SpaceType::Vector,
        .shape = { 3, 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        config, input_specs, nullptr, 0, torch::Device(torch::kCPU));

    anet::nn::NetworkGraphVizConfig viz_config;
    viz_config.show_branch_config = true;
    const auto dot = network->MakeGraphViz(viz_config)->ToDotString();
    CHECK(Contains(dot, "\"input_features\" -> \"branch_fusion\""));
    CHECK(Contains(dot, "label=\"features\""));
    CHECK(Contains(dot, "\"input_tau_embedding\" -> \"branch_fusion\""));
    CHECK(Contains(dot, "label=\"tau_embedding\""));
    CHECK(Contains(dot, "bind_concat_dim"));
}


TEST_CASE("Network partial forward executes only the target dependency closure", "[nn][partial_forward][plasticity]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.branch.[base].bind", "obs");
    config_data.Set("net.branch.[base].structure", "");
    config_data.Set("net.branch.[target].bind", "base");
    config_data.Set("net.branch.[target].structure", "");
    config_data.Set("net.branch.[unrelated].bind", "aux");
    config_data.Set("net.branch.[unrelated].structure", "");
    config_data.Set("net.body.output.[features]", "target");

    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{ { "obs", spec }, { "aux", spec } },
        nullptr,
        0,
        torch::Device(torch::kCPU));

    anet::TensorDict input;
    input.Set("obs", torch::tensor({ { 1.0f, 2.0f } }));
    input.Set("aux", torch::tensor({ { 3.0f, 4.0f } }));

    const auto state = network->ForwardUpTo(input, "target");

    CHECK(state.Contains("obs"));
    CHECK(state.Contains("aux"));
    CHECK(state.Contains("base"));
    CHECK(state.Contains("target"));
    CHECK_FALSE(state.Contains("unrelated"));
    const auto branch_names = network->GetBranchNames();
    CHECK(std::set<std::string>(branch_names.begin(), branch_names.end())
        == std::set<std::string>{ "base", "target", "unrelated" });
}


// ======================================================
// Spectral Normalization
// ======================================================

TEST_CASE("Linear spectral normalization is constructed from config", "[nn][spectral_norm]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[Linear].type", "Linear");
    config_data.Set("net.block.[Linear].linear.out_features", 2);
    config_data.Set("net.block.[Linear].init.mode", "xavier");
    config_data.Set("net.block.[Linear].weight_norm.mode", "spectral");
    config_data.Set("net.branch.[feature].bind", "obs");
    config_data.Set("net.branch.[feature].structure", "Linear");
    config_data.Set("net.body.output.[feature]", "feature");

    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{ { "obs", spec } },
        nullptr,
        65065,
        torch::Device(torch::kCPU));

    const auto entries = network->GetSpectralNormEntries();
    REQUIRE(entries.size() == 1);
    CHECK(entries.front().name == "feature.Linear_0.linear");
    CHECK(entries.front().u.dim() == 1);
    CHECK(entries.front().v.dim() == 1);
    bool has_sn_u_linear = false;
    bool has_sn_v_linear = false;
    for (const auto& item : network->named_buffers(true)) {
        has_sn_u_linear |= item.key().ends_with("sn_u_linear");
        has_sn_v_linear |= item.key().ends_with("sn_v_linear");
    }
    CHECK(has_sn_u_linear);
    CHECK(has_sn_v_linear);

    network->eval();
    anet::TensorDict input;
    const auto x = torch::tensor({ { 1.0f, -2.0f } });
    input.Set("obs", x);
    const auto output = network->Forward(input).At("feature");

    const auto& entry = entries.front();
    const auto sigma = anet::nn::ComputeSpectralSigma(
        entry.weight.reshape({ entry.weight.size(0), -1 }), entry.u, entry.v);
    torch::Tensor bias;
    for (const auto& item : network->named_parameters(true)) {
        if (item.key().ends_with("linear.bias")) bias = item.value();
    }
    REQUIRE(bias.defined());
    const auto expected = torch::nn::functional::linear(x, entry.weight / sigma, bias);
    CHECK(torch::allclose(output, expected, 1.0e-5, 1.0e-6));
}

TEST_CASE("Spectral normalization sigma and gradient match an analytic diagonal matrix", "[nn][spectral_norm][math]")
{
    auto weight = torch::tensor(
        { { 3.0f, 0.0f }, { 0.0f, 2.0f } },
        torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    anet::nn::SpectralNormState state{
        .u = torch::tensor({ 1.0f, 0.0f }),
        .v = torch::tensor({ 1.0f, 0.0f }),
    };

    const auto sigma = anet::nn::ComputeSpectralSigma(weight, state.u, state.v);
    CHECK(sigma.scalar_type() == torch::kFloat32);
    CHECK(sigma.item<float>() == Catch::Approx(3.0f));

    const auto normalized = anet::nn::MakeSpectralNormalizedWeight(
        weight, anet::nn::WeightNormMode::kSpectral, state, /*update_state=*/false);
    normalized.sum().backward();
    const auto expected_gradient = torch::tensor(
        { { -2.0f / 9.0f, 1.0f / 3.0f }, { 1.0f / 3.0f, 1.0f / 3.0f } });
    CHECK(torch::allclose(weight.grad(), expected_gradient, 1.0e-6, 1.0e-6));
}

TEST_CASE("Spectral normalization gradient matches central difference", "[nn][spectral_norm][math]")
{
    auto weight = torch::tensor(
        { { 2.0f, 0.5f }, { -0.25f, 1.0f } },
        torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    anet::nn::SpectralNormState state{
        .u = torch::tensor({ 1.0f, 0.0f }),
        .v = torch::tensor({ 1.0f, 0.0f }),
    };
    const auto loss = anet::nn::MakeSpectralNormalizedWeight(
        weight, anet::nn::WeightNormMode::kSpectral, state, /*update_state=*/false).square().sum();
    loss.backward();
    const float analytic = weight.grad()[0][1].item<float>();

    constexpr float kEps = 1.0e-3f;
    const auto evaluate = [&](float delta) {
        auto perturbed = weight.detach().clone();
        perturbed[0][1].add_(delta);
        return anet::nn::MakeSpectralNormalizedWeight(
            perturbed, anet::nn::WeightNormMode::kSpectral, state,
            /*update_state=*/false).square().sum().item<float>();
    };
    const float numeric = (evaluate(kEps) - evaluate(-kEps)) / (2.0f * kEps);
    CHECK(analytic == Catch::Approx(numeric).margin(2.0e-3f));
}

TEST_CASE("Spectral normalization computes sigma in FP32 with autocast enabled", "[nn][spectral_norm][autocast]")
{
    auto weight = torch::tensor(
        { { 3.0f, 0.0f }, { 0.0f, 2.0f } },
        torch::TensorOptions().dtype(torch::kBFloat16));
    const auto u = torch::tensor({ 1.0f, 0.0f });
    const auto v = torch::tensor({ 1.0f, 0.0f });

    anet::Autocast autocast(torch::Device(torch::kCPU), true, torch::kBFloat16);
    const auto sigma = anet::nn::ComputeSpectralSigma(weight, u, v);

    CHECK(sigma.scalar_type() == torch::kFloat32);
    CHECK(sigma.item<float>() == Catch::Approx(3.0f));
}

TEST_CASE("Spectral cap preserves zero initialization and activates after a nonzero transition", "[nn][spectral_norm][spectral_cap]")
{
    auto weight = torch::zeros(
        { 2, 2 }, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    anet::RandomGenerator rnd(65065);
    auto state = anet::nn::MakeSpectralNormState(
        weight, anet::nn::WeightNormMode::kSpectralCap, "zero", rnd,
        anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("weight_norm.mode"), std::nullopt);
    const auto u_before = state.u.clone();
    const auto v_before = state.v.clone();

    auto effective = anet::nn::MakeSpectralNormalizedWeight(
        weight, anet::nn::WeightNormMode::kSpectralCap, state, /*update_state=*/true);
    CHECK(torch::equal(effective, weight));
    CHECK(torch::equal(state.u, u_before));
    CHECK(torch::equal(state.v, v_before));
    effective.sum().backward();
    CHECK(torch::equal(weight.grad(), torch::ones_like(weight)));

    {
        torch::NoGradGuard no_grad;
        weight[0][0].fill_(2.0f);
    }
    effective = anet::nn::MakeSpectralNormalizedWeight(
        weight, anet::nn::WeightNormMode::kSpectralCap, state, /*update_state=*/true);
    const auto sigma = anet::nn::ComputeSpectralSigma(weight, state.u, state.v).abs();
    CHECK(sigma.item<float>() == Catch::Approx(2.0f).margin(1.0e-5f));
    CHECK(effective[0][0].item<float>() == Catch::Approx(1.0f).margin(1.0e-5f));
}

TEST_CASE("Spectral normalization rejects a degenerate spectral initialization", "[nn][spectral_norm][config]")
{
    auto weight = torch::zeros({ 2, 2 }, torch::kFloat32);
    anet::RandomGenerator rnd(65065);

    CHECK_THROWS_WITH(
        anet::nn::MakeSpectralNormState(
            weight, anet::nn::WeightNormMode::kSpectral, "zero_linear", rnd,
            anet::ConfigFullKeyTable::FormatKeyNotReadFromConfig("weight_norm.mode"), std::nullopt),
        Catch::Matchers::ContainsSubstring("zero_linear")
            && Catch::Matchers::ContainsSubstring("spectral_cap")
            && !Catch::Matchers::ContainsSubstring("init2.mode"));
    CHECK_THROWS_WITH(
        anet::nn::MakeSpectralNormState(weight, anet::nn::WeightNormMode::kSpectral, "conv2", rnd,
            "net.block.[res].weight_norm.mode", "net.block.[res].init2.mode"),
        Catch::Matchers::ContainsSubstring("net.block.[res].weight_norm.mode=spectral_cap")
            && Catch::Matchers::ContainsSubstring("net.block.[res].init2.mode=he"));
    CHECK_THROWS_WITH(
        anet::nn::ParseWeightNormMode("mystery", "net.block.[mystery].weight_norm.mode"),
        Catch::Matchers::ContainsSubstring("weight_norm.mode")
            && Catch::Matchers::ContainsSubstring("mystery")
            && Catch::Matchers::ContainsSubstring("none, spectral, spectral_cap"));
}

TEST_CASE("Spectral normalization requires an explicit network random source", "[nn][spectral_norm][seed]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[Linear].type", "Linear");
    config_data.Set("net.block.[Linear].linear.out_features", 3);
    config_data.Set("net.block.[Linear].weight_norm.mode", "spectral");
    config_data.Set("net.branch.[feature].bind", "obs");
    config_data.Set("net.branch.[feature].structure", "Linear");
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };

    CHECK_THROWS_WITH(
        anet::nn::NetworkBodyBuilder::Build(
            anet::nn::NetworkConfig(config_data),
            anet::TensorSpecMap{ { "obs", spec } }, nullptr),
        Catch::Matchers::ContainsSubstring("Linear")
            && Catch::Matchers::ContainsSubstring("Network-scoped ModuleRandomSource"));
}

TEST_CASE("Spectral normalization updates buffers only in training with GradMode", "[nn][spectral_norm][buffer]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.block.[Linear].type", "Linear");
    config_data.Set("net.block.[Linear].linear.out_features", 3);
    config_data.Set("net.block.[Linear].weight_norm.mode", "spectral");
    config_data.Set("net.branch.[feature].bind", "obs");
    config_data.Set("net.branch.[feature].structure", "Linear");
    config_data.Set("net.body.output.[feature]", "feature");
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{ { "obs", spec } }, nullptr, 65065, torch::Device(torch::kCPU));
    anet::TensorDict input{ { "obs", torch::tensor({ { 0.25f, -1.5f } }) } };
    {
        torch::NoGradGuard no_grad;
        auto entry = network->GetSpectralNormEntries().front();
        entry.u.copy_(torch::tensor({ 1.0f, 0.0f, 0.0f }));
        entry.v.copy_(torch::tensor({ 1.0f, 0.0f }));
    }
    const auto initial_u = network->GetSpectralNormEntries().front().u.clone();

    network->eval();
    (void)network->Forward(input);
    CHECK(torch::equal(network->GetSpectralNormEntries().front().u, initial_u));

    network->train();
    {
        torch::NoGradGuard no_grad;
        (void)network->Forward(input);
    }
    CHECK(torch::equal(network->GetSpectralNormEntries().front().u, initial_u));

    (void)network->Forward(input);
    CHECK_FALSE(torch::equal(network->GetSpectralNormEntries().front().u, initial_u));
}

TEST_CASE("Spectral normalization covers convolution residual ConvNeXt and Transformer weights", "[nn][spectral_norm][modules]")
{
    EnsureNNInitialized();
    const auto create = [](const std::string& type, anet::ConfigData config_data) {
        config_data.Set("weight_norm.mode", "spectral");
        anet::nn::ModuleContext context{
            .random_source = std::make_shared<anet::nn::ModuleRandomSource>(65065),
        };
        return anet::nn::NetworkModuleRepository::Instance().GetFactory(type)->CreateModule(config_data, context);
    };
    const auto check_module = [](const auto& module, const std::set<std::string>& expected) {
        std::set<std::string> actual;
        for (const auto& entry : module->GetSpectralNormEntries()) actual.insert(entry.name);
        CHECK(actual == expected);
        CHECK(module->GetCurrentConfigData().Get("weight_norm.mode") == "spectral");
    };

    SECTION("Conv1d") {
        anet::ConfigData config;
        config.Set("conv.out_channels", 4);
        config.Set("conv.kernel_size", 3);
        auto module = create("Conv1d", config);
        auto input = torch::randn({ 2, 3, 8 });
        CHECK(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).sizes() == torch::IntArrayRef({ 2, 4, 6 }));
        check_module(module, { "conv" });
    }
    SECTION("Conv2d") {
        anet::ConfigData config;
        config.Set("conv.out_channels", 4);
        config.Set("conv.kernel_size", 3);
        auto module = create("Conv2d", config);
        auto input = torch::randn({ 2, 3, 8, 8 });
        CHECK(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).sizes() == torch::IntArrayRef({ 2, 4, 6, 6 }));
        check_module(module, { "conv2d" });
    }
    SECTION("ResBlock") {
        anet::ConfigData config;
        config.Set("res.channels", 4);
        config.Set("res.kernel_size", 3);
        config.Set("res.padding", 1);
        config.Set("res.stride", 2);
        config.Set("init2.mode", "he");
        auto module = create("ResBlock", config);
        auto input = torch::randn({ 2, 3, 8, 8 });
        CHECK(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).sizes() == torch::IntArrayRef({ 2, 4, 4, 4 }));
        check_module(module, { "conv1", "conv2", "downsample" });
    }
    SECTION("CNBlock") {
        anet::ConfigData config;
        config.Set("cn.channels", 3);
        config.Set("cn.kernel_size", 3);
        config.Set("cn.ffn_expand_ratio", 2);
        auto module = create("CNBlock", config);
        auto input = torch::randn({ 2, 3, 8, 8 });
        CHECK(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).sizes() == input.sizes());
        check_module(module, { "dwconv", "pwconv1", "pwconv2" });
    }
    SECTION("TransformerEncoder") {
        anet::ConfigData config;
        config.Set("tf.d_model", 4);
        config.Set("tf.nhead", 2);
        config.Set("tf.num_layers", 2);
        config.Set("tf.dim_feedforward", 8);
        config.Set("tf.use_sdpa", true);
        auto module = create("TransformerEncoder", config);
        auto input = torch::randn({ 2, 3, 4 });
        input.requires_grad_(true);
        const auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        CHECK(output.sizes() == input.sizes());
        check_module(module, {
            "layer_0.q", "layer_0.k", "layer_0.v", "layer_0.out_proj", "layer_0.linear1", "layer_0.linear2",
            "layer_1.q", "layer_1.k", "layer_1.v", "layer_1.out_proj", "layer_1.linear1", "layer_1.linear2" });
        output.backward(torch::randn_like(output));
        const auto packed_grad = GetNamedParameter(*module, "layer_0.self_attn.in_proj_weight").grad();
        REQUIRE(packed_grad.defined());
        const auto qkv_grad = packed_grad.chunk(3, 0);
        CHECK(qkv_grad[0].abs().sum().item<float>() > 0.0f);
        CHECK(qkv_grad[1].abs().sum().item<float>() > 0.0f);
        CHECK(qkv_grad[2].abs().sum().item<float>() > 0.0f);
    }
}

TEST_CASE("Transformer spectral normalization requires SDPA", "[nn][spectral_norm][transformer][config]")
{
    EnsureNNInitialized();
    anet::ConfigData config;
    config.Set("tf.d_model", 4);
    config.Set("tf.nhead", 2);
    config.Set("tf.use_sdpa", false);
    config.Set("weight_norm.mode", "spectral");
    anet::nn::ModuleContext context{
        .random_source = std::make_shared<anet::nn::ModuleRandomSource>(65065),
    };

    CHECK_THROWS_WITH(
        anet::nn::NetworkModuleRepository::Instance().GetFactory("TransformerEncoder")
            ->CreateModule(config, context),
        Catch::Matchers::ContainsSubstring("weight_norm.mode=spectral")
            && Catch::Matchers::ContainsSubstring("tf.use_sdpa=true"));
}

TEST_CASE("Spectral normalization uses reproducible purpose-local randomness", "[nn][spectral_norm][seed]")
{
    anet::nn::ModuleRandomSource first(65065);
    const auto first_spectral = first.Get("spectral_norm");
    const auto spectral_value = first_spectral->RandUint64();
    const auto other_value = first.Get("other")->RandUint64();
    CHECK(first.Get("spectral_norm") == first_spectral);

    anet::nn::ModuleRandomSource reordered(65065);
    CHECK(reordered.Get("other")->RandUint64() == other_value);
    CHECK(reordered.Get("spectral_norm")->RandUint64() == spectral_value);
}

TEST_CASE("Spectral normalization seed does not perturb parameter initialization", "[nn][spectral_norm][seed]")
{
    EnsureNNInitialized();
    const auto build = [](const std::string& mode, anet::seed_t seed) {
        anet::ConfigData config_data;
        config_data.Set("net.block.[Linear].type", "Linear");
        config_data.Set("net.block.[Linear].linear.out_features", 3);
        config_data.Set("net.block.[Linear].weight_norm.mode", mode);
        config_data.Set("net.branch.[feature].bind", "obs");
        config_data.Set("net.branch.[feature].structure", "Linear");
        config_data.Set("net.body.output.[feature]", "feature");
        const anet::TensorSpec spec{
            .type = anet::SpaceType::Vector,
            .shape = { 2 },
            .dtype = torch::kFloat32,
        };
        return anet::nn::NetworkBuilder::BuildNetwork(
            anet::nn::NetworkConfig(config_data),
            anet::TensorSpecMap{ { "obs", spec } }, nullptr, seed, torch::Device(torch::kCPU));
    };

    torch::manual_seed(9123);
    auto without_sn = build("none", 1);
    torch::manual_seed(9123);
    auto with_sn = build("spectral", 65065);
    const auto without_params = without_sn->named_parameters(true);
    const auto with_params = with_sn->named_parameters(true);
    REQUIRE(without_params.size() == with_params.size());
    for (const auto& item : without_params) {
        INFO(item.key());
        CHECK(torch::equal(item.value(), with_params[item.key()]));
    }

    torch::manual_seed(9123);
    auto same_seed = build("spectral", 65065);
    const auto first_entries = with_sn->GetSpectralNormEntries();
    const auto same_entries = same_seed->GetSpectralNormEntries();
    REQUIRE(first_entries.size() == same_entries.size());
    CHECK(torch::equal(first_entries.front().u, same_entries.front().u));
    CHECK(torch::equal(first_entries.front().v, same_entries.front().v));

    without_sn->eval();
    anet::TensorDict input{ { "obs", torch::tensor({ { 0.5f, -2.0f } }) } };
    torch::NoGradGuard no_grad;
    const auto direct = without_sn->Forward(input).At("feature");
    torch::manual_seed(9123);
    auto explicit_none = build("none", 999);
    explicit_none->eval();
    CHECK(torch::equal(direct, explicit_none->Forward(input).At("feature")));
}

TEST_CASE("Network parameter norm replaces only spectral weights with effective values", "[nn][spectral_norm][plasticity]")
{
    EnsureNNInitialized();
    anet::ConfigData config_data;
    config_data.Set("net.block.[Linear].type", "Linear");
    config_data.Set("net.block.[Linear].linear.out_features", 2);
    config_data.Set("net.block.[Linear].weight_norm.mode", "spectral");
    config_data.Set("net.branch.[feature].bind", "obs");
    config_data.Set("net.branch.[feature].structure", "Linear");
    config_data.Set("net.body.output.[feature]", "feature");
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{ { "obs", spec } }, nullptr, 65065, torch::Device(torch::kCPU));
    auto entry = network->GetSpectralNormEntries().front();
    torch::Tensor bias;
    for (const auto& item : network->named_parameters(true)) {
        if (item.key().ends_with("linear.bias")) bias = item.value();
    }
    REQUIRE(bias.defined());
    {
        torch::NoGradGuard no_grad;
        entry.weight.copy_(torch::tensor({ { 3.0f, 0.0f }, { 0.0f, 2.0f } }));
        bias.copy_(torch::tensor({ 4.0f, 0.0f }));
        entry.u.copy_(torch::tensor({ 1.0f, 0.0f }));
        entry.v.copy_(torch::tensor({ 1.0f, 0.0f }));
    }

    const auto norms = network->ComputeParameterNormSplit("feature");
    CHECK(norms.feature.item<float>() == Catch::Approx(std::sqrt(29.0f)));
    CHECK(norms.feature_effective.item<float>() == Catch::Approx(std::sqrt(157.0f / 9.0f)));
    CHECK(norms.sigma_feature_max.item<float>() == Catch::Approx(3.0f));
    CHECK(norms.readout.item<float>() == 0.0f);
    CHECK(norms.readout_effective.item<float>() == 0.0f);
    CHECK(std::isnan(norms.sigma_readout_max.item<float>()));
    CHECK(norms.invalid_count.item<float>() == 0.0f);
}

TEST_CASE("Spectral normalization buffers survive clone copy and serialization", "[nn][spectral_norm][seed][serialize]")
{
    EnsureNNInitialized();
    const auto build = [](anet::seed_t seed) {
        anet::ConfigData config_data;
        config_data.Set("net.block.[Linear].type", "Linear");
        config_data.Set("net.block.[Linear].linear.out_features", 3);
        config_data.Set("net.block.[Linear].weight_norm.mode", "spectral");
        config_data.Set("net.branch.[feature].bind", "obs");
        config_data.Set("net.branch.[feature].structure", "Linear");
        config_data.Set("net.body.output.[feature]", "feature");
        const anet::TensorSpec spec{
            .type = anet::SpaceType::Vector,
            .shape = { 2 },
            .dtype = torch::kFloat32,
        };
        return anet::nn::NetworkBuilder::BuildNetwork(
            anet::nn::NetworkConfig(config_data),
            anet::TensorSpecMap{ { "obs", spec } }, nullptr, seed, torch::Device(torch::kCPU));
    };

    torch::manual_seed(1001);
    auto source = build(65065);
    auto cloned = source->Clone(torch::Device(torch::kCPU));
    const auto source_entry = source->GetSpectralNormEntries().front();
    const auto cloned_entry = cloned->GetSpectralNormEntries().front();
    CHECK(torch::equal(source_entry.u, cloned_entry.u));
    CHECK(torch::equal(source_entry.v, cloned_entry.v));
    CHECK(source_entry.u.data_ptr<float>() != cloned_entry.u.data_ptr<float>());

    torch::manual_seed(1002);
    auto copied = build(123);
    source->CopyTo(*copied);
    CHECK(torch::equal(source_entry.u, copied->GetSpectralNormEntries().front().u));
    CHECK(torch::equal(source_entry.v, copied->GetSpectralNormEntries().front().v));

    torch::manual_seed(1003);
    auto restored = build(456);
    std::stringstream archive(std::ios::in | std::ios::out | std::ios::binary);
    std::shared_ptr<torch::nn::Module> source_base = source;
    torch::save(source_base, archive);
    archive.seekg(0);
    std::shared_ptr<torch::nn::Module> restored_base = restored;
    torch::load(restored_base, archive);
    CHECK(torch::equal(source_entry.u, restored->GetSpectralNormEntries().front().u));
    CHECK(torch::equal(source_entry.v, restored->GetSpectralNormEntries().front().v));
}

TEST_CASE("Spectral normalization soft copy validates tau before mutation and renormalizes buffers", "[nn][spectral_norm][soft-copy]")
{
    EnsureNNInitialized();
    const auto build = [](anet::seed_t seed) {
        anet::ConfigData config_data;
        config_data.Set("net.block.[Linear].type", "Linear");
        config_data.Set("net.block.[Linear].linear.out_features", 3);
        config_data.Set("net.block.[Linear].weight_norm.mode", "spectral");
        config_data.Set("net.branch.[feature].bind", "obs");
        config_data.Set("net.branch.[feature].structure", "Linear");
        config_data.Set("net.body.output.[feature]", "feature");
        const anet::TensorSpec spec{
            .type = anet::SpaceType::Vector,
            .shape = { 2 },
            .dtype = torch::kFloat32,
        };
        return anet::nn::NetworkBuilder::BuildNetwork(
            anet::nn::NetworkConfig(config_data),
            anet::TensorSpecMap{ { "obs", spec } }, nullptr, seed, torch::Device(torch::kCPU));
    };

    torch::manual_seed(111);
    auto source = build(65065);
    torch::manual_seed(222);
    auto target = build(65066);
    std::map<std::string, torch::Tensor> target_before;
    for (const auto& item : target->named_parameters(true)) {
        target_before.emplace(item.key(), item.value().detach().clone());
    }
    for (const auto& item : target->named_buffers(true)) {
        target_before.emplace(item.key(), item.value().detach().clone());
    }

    for (const double invalid_tau : {
        -0.001, 0.100001, 0.5, std::numeric_limits<double>::quiet_NaN() }) {
        CHECK_THROWS(source->SoftCopyTo(*target, invalid_tau));
        for (const auto& item : target->named_parameters(true)) {
            CHECK(torch::equal(item.value(), target_before.at(item.key())));
        }
        for (const auto& item : target->named_buffers(true)) {
            CHECK(torch::equal(item.value(), target_before.at(item.key())));
        }
    }

    for (const double valid_tau : { 0.0, static_cast<double>(0.1f), 1.0 }) {
        CHECK_NOTHROW(source->SoftCopyTo(*target, valid_tau));
        for (const auto& entry : target->GetSpectralNormEntries()) {
            CHECK(entry.u.norm().item<float>() == Catch::Approx(1.0f).margin(1.0e-5f));
            CHECK(entry.v.norm().item<float>() == Catch::Approx(1.0f).margin(1.0e-5f));
        }
    }
}


// ======================================================
// パラメータノルム
// ======================================================

TEST_CASE("Network splits parameter norm at the feature dependency closure", "[nn][plasticity][weight_norm]")
{
    auto network = MakeParameterNormTestNetwork();

    const auto norms = network->ComputeParameterNormSplit("main_feature");

    CHECK(norms.feature.dim() == 0);
    CHECK(norms.readout.dim() == 0);
    CHECK(norms.feature.scalar_type() == torch::kFloat32);
    CHECK(norms.readout.scalar_type() == torch::kFloat32);
    CHECK(norms.feature.item<float>() == Catch::Approx(5.0f));
    CHECK(norms.readout.item<float>() == Catch::Approx(13.0f));
    CHECK(norms.feature_effective.item<float>() == Catch::Approx(5.0f));
    CHECK(norms.readout_effective.item<float>() == Catch::Approx(13.0f));
    CHECK(std::isnan(norms.sigma_feature_max.item<float>()));
    CHECK(std::isnan(norms.sigma_readout_max.item<float>()));
    CHECK(norms.invalid_count.item<float>() == 0.0f);
}

TEST_CASE("Network parameter norm includes weight bias and normalization affine parameters", "[nn][plasticity][weight_norm]")
{
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto block = std::make_shared<anet::nn::NetworkBlock>(
        "affine_block",
        std::make_shared<ParameterNormAffineTestModule>());
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "main_feature",
        anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } },
        1,
        std::make_shared<anet::nn::NetworkStruct>(
            std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block }));
    anet::nn::NetworkConfig config;
    config.output_keys["features"] = "main_feature";
    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch },
        anet::TensorSpecMap{ { "obs", spec } },
        std::vector<std::string>{},
        config.output_keys);
    auto network = std::make_shared<anet::nn::Network>(
        config,
        anet::TensorSpecMap{ { "obs", spec } },
        nullptr,
        body,
        nullptr);

    const auto norms = network->ComputeParameterNormSplit("main_feature");

    CHECK(norms.feature.item<float>() == Catch::Approx(std::sqrt(294.0f)));
    CHECK(norms.readout.item<float>() == 0.0f);
}

TEST_CASE("Network parameter norm returns CPU zeros when the network has no tensors", "[nn][plasticity][weight_norm]")
{
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "main_feature",
        anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } },
        1,
        std::make_shared<anet::nn::NetworkStruct>(
            std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{}));
    anet::nn::NetworkConfig config;
    config.output_keys["features"] = "main_feature";
    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch },
        anet::TensorSpecMap{ { "obs", spec } },
        std::vector<std::string>{},
        config.output_keys);
    auto network = std::make_shared<anet::nn::Network>(
        config,
        anet::TensorSpecMap{ { "obs", spec } },
        nullptr,
        body,
        nullptr);

    const auto norms = network->ComputeParameterNormSplit("main_feature");

    CHECK(norms.feature.device().is_cpu());
    CHECK(norms.readout.device().is_cpu());
    CHECK(norms.feature.item<float>() == 0.0f);
    CHECK(norms.readout.item<float>() == 0.0f);
}

TEST_CASE("Network computes BF16 parameter norm in FP32 without changing parameters", "[nn][plasticity][weight_norm][bf16]")
{
    auto network = MakeParameterNormTestNetwork();
    network->to(torch::kBFloat16);

    const auto norms = network->ComputeParameterNormSplit("main_feature");

    CHECK(norms.feature.scalar_type() == torch::kFloat32);
    CHECK(norms.readout.scalar_type() == torch::kFloat32);
    CHECK(norms.feature.item<float>() == Catch::Approx(5.0f));
    CHECK(norms.readout.item<float>() == Catch::Approx(13.0f));
    for (const auto& parameter : network->parameters()) {
        CHECK(parameter.scalar_type() == torch::kBFloat16);
    }
}

TEST_CASE("Network excludes frozen parameters and returns zero for empty groups", "[nn][plasticity][weight_norm]")
{
    auto network = MakeParameterNormTestNetwork();
    for (auto& item : network->named_parameters()) {
        if (item.key().find("value_stream") != std::string::npos
            || item.key().starts_with("head.")) {
            item.value().requires_grad_(false);
        }
    }

    const auto readout_empty = network->ComputeParameterNormSplit("main_feature");
    CHECK(readout_empty.feature.item<float>() == Catch::Approx(5.0f));
    CHECK(readout_empty.readout.item<float>() == 0.0f);

    for (auto& item : network->named_parameters()) {
        item.value().requires_grad_(false);
    }
    const auto both_empty = network->ComputeParameterNormSplit("main_feature");
    CHECK(both_empty.feature.item<float>() == 0.0f);
    CHECK(both_empty.readout.item<float>() == 0.0f);
}

TEST_CASE("Network keeps IQN tau fusion and readout branches outside the feature norm group", "[nn][plasticity][weight_norm][iqn]")
{
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    const auto make_parameter_branch = [](
        const std::string& name,
        anet::nn::NetworkBindTerms bind_terms,
        const torch::Tensor& parameter) {
        auto block = std::make_shared<anet::nn::NetworkBlock>(
            name + "_block",
            std::make_shared<ParameterNormTestModule>(parameter));
        auto structure = std::make_shared<anet::nn::NetworkStruct>(
            std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ block });
        return std::make_shared<anet::nn::NetworkBranch>(
            name, std::move(bind_terms), 1, structure);
    };
    auto main_feature = make_parameter_branch(
        "main_feature", { { { .key = kObservationKey, .from_input = true } } }, torch::tensor({ 3.0f, 4.0f }));
    auto tau_embedding = make_parameter_branch(
        "tau_embedding", { { { .key = "taus", .from_input = true } } }, torch::tensor({ 6.0f, 8.0f }));
    auto fusion = std::make_shared<anet::nn::NetworkBranch>(
        "fusion",
        anet::nn::NetworkBindTerms{ { { .key = "main_feature", .from_input = false }, { .key = "tau_embedding", .from_input = false } } },
        1,
        std::make_shared<anet::nn::NetworkStruct>(
            std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{}));
    auto value_stream = make_parameter_branch(
        "value_stream", { { { .key = "fusion", .from_input = false } } }, torch::tensor({ 12.0f }));
    anet::nn::NetworkConfig config;
    config.output_keys["features"] = "value_stream";
    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{
            main_feature, tau_embedding, fusion, value_stream },
        anet::TensorSpecMap{ { "obs", spec }, { "taus", spec } },
        std::vector<std::string>{},
        config.output_keys);
    auto network = std::make_shared<anet::nn::Network>(
        config,
        anet::TensorSpecMap{ { "obs", spec }, { "taus", spec } },
        nullptr,
        body,
        std::make_shared<ParameterNormTestHead>(torch::tensor({ 5.0f })));

    const auto norms = network->ComputeParameterNormSplit("main_feature");

    CHECK(norms.feature.item<float>() == Catch::Approx(5.0f));
    CHECK(norms.readout.item<float>() == Catch::Approx(std::sqrt(269.0f)));
    CHECK_THROWS_WITH(network->ComputeParameterNormSplit("missing"),
        Catch::Matchers::ContainsSubstring("available_branches"));
}

TEST_CASE("Network parameter norm does not run forward or consume RNG", "[nn][plasticity][weight_norm]")
{
    auto forward_count = std::make_shared<int>(0);
    auto network = MakeParameterNormTestNetwork(forward_count);
    torch::manual_seed(32063);
    const auto expected_random = torch::randn({ 8 });

    torch::manual_seed(32063);
    const auto norms = network->ComputeParameterNormSplit("main_feature");
    const auto actual_random = torch::randn({ 8 });

    CHECK(norms.feature.item<float>() == Catch::Approx(5.0f));
    CHECK(*forward_count == 0);
    CHECK(torch::equal(actual_random, expected_random));
}


// ======================================================
// 部分実行と特徴量の取得
// ======================================================

TEST_CASE("Network partial forward stops before IQN tau fusion without taus input", "[nn][partial_forward][plasticity][iqn]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.branch.[main_feature].bind", "obs");
    config_data.Set("net.branch.[main_feature].structure", "");
    config_data.Set("net.branch.[tau_embedding].bind", "taus");
    config_data.Set("net.branch.[tau_embedding].structure", "");
    config_data.Set("net.branch.[fusion].bind", "main_feature * tau_embedding");
    config_data.Set("net.branch.[fusion].structure", "");
    config_data.Set("net.body.output.[features]", "fusion");

    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{
            { "obs", anet::TensorSpec{
                .type = anet::SpaceType::Vector,
                .shape = { 2 },
                .dtype = torch::kFloat32,
            } },
            { "taus", anet::TensorSpec{
                .type = anet::SpaceType::Vector,
                .shape = { 3, 2 },
                .dtype = torch::kFloat32,
            } },
        },
        nullptr,
        0,
        torch::Device(torch::kCPU));

    anet::TensorDict input;
    input.Set("obs", torch::tensor({ { 1.0f, 2.0f } }));
    const auto state = network->ForwardUpTo(input, "main_feature");

    CHECK(torch::equal(state.At("main_feature"), input.At("obs")));
    CHECK_FALSE(state.Contains("taus"));
    CHECK_FALSE(state.Contains("tau_embedding"));
    CHECK_FALSE(state.Contains("fusion"));
}

TEST_CASE("Network branch without a bind keeps the device of the first state key", "[rfd0214][nn]")
{
    constexpr char kMetaInput[] = "z";
    constexpr char kUnboundBranch[] = "unbound";
    constexpr char kResultOutput[] = "result";
    // 辞書順で先頭のキーが移る前後を、転送を伴わない Meta Tensor と CPU で区別する。
    const auto source = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{});
    const auto empty = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{});
    const auto earlier = std::make_shared<anet::nn::NetworkBranch>(
        "a", anet::nn::NetworkBindTerms{{{ .key = kMetaInput, .from_input = true }}}, 1, source);
    const auto unbound = std::make_shared<anet::nn::NetworkBranch>(
        kUnboundBranch, anet::nn::NetworkBindTerms{}, 1, empty);
    anet::nn::NetworkBody body({earlier, unbound}, {}, {}, {{kResultOutput, kUnboundBranch}});
    anet::TensorDict inputs;
    inputs.Set("m", torch::zeros({1, 1}));
    inputs.Set(kMetaInput, torch::empty({1, 1}, torch::TensorOptions().device(torch::kMeta)));
    const auto result = body.Forward(inputs, anet::nn::NetworkForwardContext::GetDefault());
    CHECK(result.At(kResultOutput).device().type() == torch::kMeta);
}

TEST_CASE("Network partial forward gives input keys precedence over same-named branches", "[rfd0214][nn][partial_forward][plasticity]")
{
    EnsureNNInitialized();
    constexpr char kAuxInput[] = "aux";
    constexpr char kTargetBranch[] = "target";

    anet::ConfigData config_data;
    config_data.Set("net.branch.[obs].bind", kAuxInput);
    config_data.Set("net.branch.[obs].structure", "");
    config_data.Set("net.branch.[target].bind", kObservationKey);
    config_data.Set("net.branch.[target].structure", "");
    config_data.Set("net.body.output.[features]", kTargetBranch);
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{ { kObservationKey, spec }, { kAuxInput, spec } },
        nullptr,
        0,
        torch::Device(torch::kCPU));

    anet::TensorDict input;
    input.Set(kObservationKey, torch::tensor({ { 1.0f, 2.0f } }));
    input.Set(kAuxInput, torch::tensor({ { 9.0f, 9.0f } }));
    const auto state = network->ForwardUpTo(input, kTargetBranch);

    CHECK(torch::equal(state.At(kTargetBranch), input.At(kObservationKey)));
    anet::ForwardCapture capture({std::string(anet::nn::kNnTracePrefix)});
    const auto output = network->Forward(input, &capture);
    CHECK(torch::equal(output.At(kFeaturesOutput), input.At(kObservationKey)));
    CHECK(torch::equal(capture.Get("nn_trace/target/00_Input"), input.At(kObservationKey)));
    const auto dot = network->MakeGraphViz(anet::nn::NetworkGraphVizConfig{})->ToDotString();
    CHECK(dot.find(R"("input_obs" -> "branch_target")") != std::string::npos);
    CHECK(dot.find(R"("input_aux" -> "branch_obs")") != std::string::npos);
    CHECK(dot.find(R"("branch_obs" -> "branch_target")") == std::string::npos);
    CHECK_THROWS_WITH(network->ForwardUpTo(input, "missing"),
        Catch::Matchers::ContainsSubstring("available_branches"));
}

TEST_CASE("Network branch capture returns the actual forward feature without changing outputs", "[nn][branch_capture][plasticity]")
{
    EnsureNNInitialized();

    anet::ConfigData config_data;
    config_data.Set("net.branch.[feature].bind", "obs");
    config_data.Set("net.branch.[feature].structure", "");
    config_data.Set("net.body.output.[features]", "feature");
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(config_data),
        anet::TensorSpecMap{ { "obs", spec } },
        nullptr,
        0,
        torch::Device(torch::kCPU));

    anet::TensorDict input;
    input.Set("obs", torch::tensor({ { 1.0f, 2.0f }, { 3.0f, 4.0f } }));
    anet::ForwardCapture expected_capture({std::string(anet::nn::kNnTracePrefix)});
    const auto expected = network->Forward(input, &expected_capture);
    const auto expected_trace = expected_capture.GetAll(anet::nn::kNnTracePrefix);
    anet::ForwardCapture capture({kRfd0170TraceFeature, std::string(anet::nn::kNnTracePrefix)});
    const auto actual = network->Forward(input, &capture);
    const auto actual_trace = capture.GetAll(anet::nn::kNnTracePrefix);

    CHECK(torch::equal(actual.At("features"), expected.At("features")));
    REQUIRE(actual_trace.size() == expected_trace.size());
    for (size_t i = 0; i < expected_trace.size(); ++i) {
        CHECK(actual_trace[i].first == expected_trace[i].first);
        CHECK(torch::equal(actual_trace[i].second, expected_trace[i].second));
    }
    REQUIRE(capture.Get("feature").defined());
    CHECK(torch::equal(capture.Get("feature"), expected.At("features")));
    CHECK_FALSE(capture.Get("feature").requires_grad());
}


// ======================================================
// 可塑性指標
// ======================================================

TEST_CASE("Plasticity metrics describe a full-rank feature matrix", "[nn][plasticity_metrics]")
{
    const auto features = torch::eye(2, torch::TensorOptions().dtype(torch::kFloat32));

    const auto metrics = anet::nn::ComputePlasticityMetrics(
        features, anet::nn::PlasticityMetricRequest::All());

    CHECK(metrics.srank[0] == 2.0f);
    CHECK(metrics.srank_ratio[0].value() == Catch::Approx(1.0f));
    CHECK(metrics.dormant_ratio.value() == Catch::Approx(0.0f));
    CHECK(metrics.dead_ratio.value() == Catch::Approx(0.0f));
    CHECK(metrics.feature_norm.value() == Catch::Approx(1.0f));
}

TEST_CASE("Plasticity metrics compute BF16 features through FP32", "[nn][plasticity_metrics][bf16]")
{
    const auto features = torch::eye(
        2, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));

    const auto metrics = anet::nn::ComputePlasticityMetrics(
        features, anet::nn::PlasticityMetricRequest::All());

    CHECK(features.scalar_type() == torch::kBFloat16);
    CHECK(metrics.srank[0] == 2.0f);
    CHECK(metrics.srank_ratio[0].value() == Catch::Approx(1.0f));
    CHECK(metrics.dormant_ratio.value() == Catch::Approx(0.0f));
    CHECK(metrics.dead_ratio.value() == Catch::Approx(0.0f));
    CHECK(metrics.feature_norm.value() == Catch::Approx(1.0f));
}

TEST_CASE("Plasticity metrics handle rank-one and all-zero features", "[nn][plasticity_metrics]")
{
    const auto rank_one = torch::tensor({ { 1.0f, 2.0f }, { 2.0f, 4.0f } });
    const auto rank_one_metrics = anet::nn::ComputePlasticityMetrics(
        rank_one, anet::nn::PlasticityMetricRequest::All());
    CHECK(rank_one_metrics.srank[0] == 1.0f);
    CHECK(rank_one_metrics.srank_ratio[0].value() == Catch::Approx(0.5f));

    const auto all_zero = torch::zeros({ 4, 3 }, torch::TensorOptions().dtype(torch::kFloat32));
    const auto zero_metrics = anet::nn::ComputePlasticityMetrics(
        all_zero, anet::nn::PlasticityMetricRequest::All());
    CHECK(zero_metrics.srank[0] == 0.0f);
    CHECK(zero_metrics.srank_ratio[0] == 0.0f);
    CHECK(zero_metrics.dormant_ratio.value() == 1.0f);
    CHECK(zero_metrics.dead_ratio.value() == 1.0f);
    CHECK(zero_metrics.feature_norm.value() == 0.0f);
}

TEST_CASE("Plasticity metrics reject a non-matrix input", "[nn][plasticity_metrics]")
{
    CHECK_THROWS(anet::nn::ComputePlasticityMetrics(
        torch::ones({ 3 }), anet::nn::PlasticityMetricRequest::All()));
}

TEST_CASE("Plasticity metrics compute three srank deltas from one SVD", "[nn][plasticity_metrics][srank]")
{
    const auto features = torch::diag(torch::tensor({ 70.0f, 20.0f, 6.0f, 4.0f }));
    anet::nn::PlasticityMetricRequest request;
    request.Add(anet::nn::PlasticityMetric::SRANK_DELTA_001);
    request.Add(anet::nn::PlasticityMetric::SRANK_DELTA_005);
    request.Add(anet::nn::PlasticityMetric::SRANK_DELTA_020);
    request.Add(anet::nn::PlasticityMetric::SRANK_RATIO_DELTA_001);
    request.Add(anet::nn::PlasticityMetric::SRANK_RATIO_DELTA_005);
    request.Add(anet::nn::PlasticityMetric::SRANK_RATIO_DELTA_020);

    anet::nn::PlasticityMetrics metrics;
    const size_t svd_count = CountProfileOperator([&] {
        metrics = anet::nn::ComputePlasticityMetrics(features, request);
    }, "aten::linalg_svdvals");

    CHECK(svd_count == 1);
    CHECK(metrics.srank[0] == 4.0f);
    CHECK(metrics.srank[1] == 3.0f);
    CHECK(metrics.srank[2] == 2.0f);
    CHECK(metrics.srank_ratio[0].value() == Catch::Approx(1.0f));
    CHECK(metrics.srank_ratio[1].value() == Catch::Approx(0.75f));
    CHECK(metrics.srank_ratio[2].value() == Catch::Approx(0.5f));
}

TEST_CASE("Plasticity metrics leave unrequested fields unavailable", "[nn][plasticity_metrics][demand]")
{
    const auto features = torch::eye(3, torch::TensorOptions().dtype(torch::kFloat32));
    anet::nn::PlasticityMetricRequest request;
    request.Add(anet::nn::PlasticityMetric::FEATURE_NORM);

    anet::nn::PlasticityMetrics metrics;
    const size_t svd_count = CountProfileOperator([&] {
        metrics = anet::nn::ComputePlasticityMetrics(features, request);
    }, "aten::linalg_svdvals");

    CHECK(svd_count == 0);
    CHECK_FALSE(metrics.srank[0].has_value());
    CHECK_FALSE(metrics.srank_ratio[0].has_value());
    CHECK_FALSE(metrics.dormant_ratio.has_value());
    CHECK_FALSE(metrics.dead_ratio.has_value());
    REQUIRE(metrics.feature_norm.has_value());
    CHECK(*metrics.feature_norm == Catch::Approx(1.0f));
}

TEST_CASE("Plasticity metrics empty request performs no tensor statistics", "[nn][plasticity_metrics][demand]")
{
    const auto features = torch::eye(3, torch::TensorOptions().dtype(torch::kFloat32));
    const anet::nn::PlasticityMetricRequest request;

    const auto metrics = anet::nn::ComputePlasticityMetrics(features, request);

    CHECK_FALSE(metrics.feature_norm.has_value());
    CHECK_FALSE(metrics.srank[0].has_value());
}


// ======================================================
// DropPath と Dropout
// ======================================================

TEST_CASE("DropPath applies sample-wise stochastic depth", "[nn][droppath]")
{
    torch::Tensor input = torch::ones({ 8, 3, 2, 2 }, torch::kFloat32);

    CHECK(torch::equal(anet::nn::DropPath(input, 0.5, /*training=*/false), input));
    CHECK(torch::equal(anet::nn::DropPath(input, 0.0, /*training=*/true), input));

    torch::Tensor output;
    bool found_mixed_mask = false;
    for (int seed = 1200; seed < 1230; ++seed) {
        torch::manual_seed(seed);
        output = anet::nn::DropPath(input, 0.5, /*training=*/true);

        bool saw_dropped = false;
        bool saw_kept = false;
        for (int64_t n = 0; n < output.size(0); ++n) {
            torch::Tensor sample = output[n];
            saw_dropped = saw_dropped || sample.eq(0.0).all().item<bool>();
            saw_kept = saw_kept || torch::allclose(sample, torch::full_like(sample, 2.0));
        }
        if (saw_dropped && saw_kept) {
            found_mixed_mask = true;
            break;
        }
    }

    REQUIRE(found_mixed_mask);
    CHECK(output.sizes() == input.sizes());
    for (int64_t n = 0; n < output.size(0); ++n) {
        torch::Tensor sample = output[n];
        const bool dropped = sample.eq(0.0).all().item<bool>();
        const bool kept = torch::allclose(sample, torch::full_like(sample, 2.0));
        CHECK((dropped || kept));
    }
}

TEST_CASE("DropoutModule uses dropout_rate config only", "[nn][dropout]")
{
    auto module = MakeDropoutTestModule(0.5);
    CHECK(module->GetCurrentConfigData().Get("dropout_rate") == "0.5");

    torch::Tensor input = torch::ones({ 64 }, torch::kFloat32);
    module->eval();
    CHECK(torch::equal(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()), input));

    module->train();
    torch::Tensor output;
    bool saw_dropout = false;
    for (int seed = 1300; seed < 1310; ++seed) {
        torch::manual_seed(seed);
        output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        if (!torch::equal(output, input)) {
            saw_dropout = true;
            break;
        }
    }
    CHECK(saw_dropout);
    CHECK(output.eq(0.0).any().item<bool>());

    auto old_key_module = MakeDropoutTestModule(0.9, /*set_old_p=*/true);
    old_key_module->train();
    torch::manual_seed(1301);
    CHECK(torch::equal(old_key_module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()), input));
    CHECK(old_key_module->GetCurrentConfigData().Get("dropout_rate") == "0");

    CHECK_THROWS(MakeDropoutTestModule(1.0));
}

TEST_CASE("ResBlock exposes dropout config and validates rates", "[nn][resblock][dropout]")
{
    auto module = MakeResBlockTestModule(/*droppath_rate=*/0.25, /*dropout_rate=*/0.125);
    anet::ConfigData cd = module->GetCurrentConfigData();
    CHECK(cd.Get("droppath_rate") == "0.25");
    CHECK(cd.Get("dropout_rate") == "0.125");

    CHECK_THROWS(MakeResBlockTestModule(/*droppath_rate=*/1.0, /*dropout_rate=*/0.0));
    CHECK_THROWS(MakeResBlockTestModule(/*droppath_rate=*/0.0, /*dropout_rate=*/-0.1));

    anet::test::LogCaptureGuard logs;
    constexpr char kBatchNorm[] = "batch";
    auto warn_module = MakeResBlockTestModule(/*droppath_rate=*/0.0, /*dropout_rate=*/0.1, kBatchNorm);
    CHECK_NOTHROW(MakeResBlockTestModule(/*droppath_rate=*/0.0, /*dropout_rate=*/0.1, kBatchNorm));
    (void)warn_module;
    logs.Flush();
    CHECK(anet::test::HasRecordContaining(
        logs.Records(),
        wxLOG_Warning,
        { "ResBlock", "key=res.dropout_rate", "value=0.1", "BatchNorm", "recommended=use res.droppath_rate" }));
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
}

TEST_CASE("ResBlock DropPath and Dropout2d affect training only", "[nn][resblock][dropout]")
{
    auto baseline = MakeResBlockTestModule(/*droppath_rate=*/0.0, /*dropout_rate=*/0.0);
    auto droppath = MakeResBlockTestModule(/*droppath_rate=*/0.5, /*dropout_rate=*/0.0);

    torch::Tensor input = torch::rand({ 2, 3, 8, 8 }, torch::kFloat32) + 0.1;
    baseline->eval();
    droppath->eval();
    (void)baseline->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    (void)droppath->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CopyModuleState(*baseline, *droppath);

    torch::Tensor expected = baseline->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    torch::Tensor actual = droppath->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CheckTensorClose(expected, actual);

    auto shortcut_only = MakeResBlockTestModule(/*droppath_rate=*/0.999999, /*dropout_rate=*/0.0);
    shortcut_only->train();
    (void)shortcut_only->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    torch::manual_seed(1401);
    torch::Tensor shortcut_output = shortcut_only->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    CheckTensorClose(input, shortcut_output);

    auto dropout2d_module = MakeResBlockTestModule(/*droppath_rate=*/0.0, /*dropout_rate=*/0.95);
    dropout2d_module->eval();
    torch::Tensor eval_output = dropout2d_module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).detach();
    dropout2d_module->train();

    bool saw_train_difference = false;
    for (int seed = 1402; seed < 1412; ++seed) {
        torch::manual_seed(seed);
        torch::Tensor train_output = dropout2d_module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).detach();
        if (!torch::allclose(eval_output, train_output)) {
            saw_train_difference = true;
            break;
        }
    }
    CHECK(saw_train_difference);
}

TEST_CASE("TransformerEncoder dropout config is eval no-op", "[nn][transformer][dropout]")
{
    torch::Tensor input = torch::randn({ 2, 5, 16 }, torch::kFloat32);

    for (bool use_sdpa : { true, false }) {
        for (bool norm_first : { true, false }) {
            INFO("use_sdpa=" << use_sdpa << " norm_first=" << norm_first);
            auto baseline = MakeTransformerTestModule(use_sdpa, norm_first);
            auto dropout = MakeTransformerTestModule(
                use_sdpa,
                norm_first,
                /*hidden_dropout_rate=*/0.5,
                /*attn_dropout_rate=*/0.4,
                /*droppath_rate=*/0.5);
            CopyModuleState(*baseline, *dropout);
            baseline->eval();
            dropout->eval();

            CheckTensorClose(baseline->Forward(input, anet::nn::NetworkForwardContext::GetDefault()), dropout->Forward(input, anet::nn::NetworkForwardContext::GetDefault()));

            anet::ConfigData cd = dropout->GetCurrentConfigData();
            CHECK(cd.Get("hidden_dropout_rate") == "0.5");
            CHECK(cd.Get("attn_dropout_rate") == "0.4");
            CHECK(cd.Get("droppath_rate") == "0.5");
        }
    }
}

TEST_CASE("TransformerEncoder dropout changes train output", "[nn][transformer][dropout]")
{
    torch::Tensor input = torch::randn({ 2, 5, 16 }, torch::kFloat32);

    for (bool use_sdpa : { true, false }) {
        for (bool norm_first : { true, false }) {
            INFO("use_sdpa=" << use_sdpa << " norm_first=" << norm_first);
            auto module = MakeTransformerTestModule(
                use_sdpa,
                norm_first,
                /*hidden_dropout_rate=*/0.6,
                /*attn_dropout_rate=*/0.0,
                /*droppath_rate=*/0.5);
            module->train();

            torch::manual_seed(1501);
            torch::Tensor first = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).detach();
            torch::Tensor second = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).detach();
            CHECK_FALSE(torch::allclose(first, second));
        }
    }
}


// ======================================================
// SDPA と Attention
// ======================================================

TEST_CASE("SdpaSelfAttention matches legacy MHA and manual reference", "[nn][transformer][sdpa]")
{
    torch::manual_seed(1201);
    torch::nn::MultiheadAttention mha(torch::nn::MultiheadAttentionOptions(16, 4));
    torch::Tensor x = torch::randn({ 2, 5, 16 }, torch::TensorOptions().dtype(torch::kFloat32));

    torch::Tensor sdpa_output = anet::nn::SdpaSelfAttention(mha, x);
    torch::Tensor legacy_output = LegacyMhaSelfAttention(mha, x);
    torch::Tensor manual_output = ManualScaledDotProductSelfAttention(mha, x);

    CheckTensorClose(legacy_output, sdpa_output);
    CheckTensorClose(manual_output, sdpa_output);
}

TEST_CASE("SdpaSelfAttention rejects unsupported MHA options", "[nn][transformer][sdpa]")
{
    torch::nn::MultiheadAttentionOptions options(16, 4);
    options.add_bias_kv(true);
    torch::nn::MultiheadAttention mha(options);
    torch::Tensor x = torch::randn({ 2, 5, 16 }, torch::TensorOptions().dtype(torch::kFloat32));

    CHECK_THROWS(anet::nn::SdpaSelfAttention(mha, x));
}

TEST_CASE("TransformerEncoder SDPA path matches legacy MHA path", "[nn][transformer][sdpa]")
{
    std::vector<torch::Device> devices{ torch::Device(torch::kCPU) };
    if (torch::cuda::is_available()) {
        devices.emplace_back(torch::Device(torch::kCUDA, 0));
    }

    for (const auto& device : devices) {
        for (bool norm_first : { true, false }) {
            INFO("device=" << device.str() << " norm_first=" << norm_first);
            CheckTransformerSdpaMatchesLegacy(device, norm_first);
        }
    }
}

TEST_CASE("TransformerEncoder SDPA preserves self_attn checkpoint names", "[nn][transformer][sdpa][serialize]")
{
    torch::manual_seed(1202);
    auto save_module = MakeTransformerTestModule(/*use_sdpa=*/true, /*norm_first=*/true);
    auto loaded_module = MakeTransformerTestModule(/*use_sdpa=*/true, /*norm_first=*/true);
    torch::Tensor input = torch::randn({ 2, 5, 16 }, torch::TensorOptions().dtype(torch::kFloat32));

    torch::Tensor before = save_module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).detach().clone();
    auto params = save_module->named_parameters(true);
    CHECK(HasKey(params, "layer_0.self_attn.in_proj_weight"));
    CHECK(HasKey(params, "layer_0.self_attn.in_proj_bias"));
    CHECK(HasKey(params, "layer_0.self_attn.out_proj.weight"));
    CHECK(HasKey(params, "layer_0.self_attn.out_proj.bias"));

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    std::shared_ptr<torch::nn::Module> save_base = save_module;
    torch::save(save_base, buffer);

    buffer.seekg(0);
    std::shared_ptr<torch::nn::Module> loaded_base = loaded_module;
    torch::load(loaded_base, buffer);

    torch::Tensor after = loaded_module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).detach();
    CheckTensorClose(before, after);

    auto loaded_params = loaded_module->named_parameters(true);
    CHECK(HasKey(loaded_params, "layer_0.self_attn.in_proj_weight"));
    CHECK(HasKey(loaded_params, "layer_0.self_attn.in_proj_bias"));
    CHECK(HasKey(loaded_params, "layer_0.self_attn.out_proj.weight"));
    CHECK(HasKey(loaded_params, "layer_0.self_attn.out_proj.bias"));
}


// ======================================================
// Optimizer と勾配処理
// ======================================================

TEST_CASE("FusedAdamW matches AdamW on deterministic gradients", "[nn][optimizer]")
{
    std::vector<torch::Device> devices{ torch::Device(torch::kCPU) };
    if (torch::cuda::is_available()) {
        devices.emplace_back(torch::Device(torch::kCUDA, 0));
    }

    for (const auto& device : devices) {
        for (double weight_decay : { 0.0, 1.0e-2 }) {
            INFO("device=" << device.str() << " weight_decay=" << weight_decay);
            auto adam_params = MakeAdamWTestParams(device);
            auto fused_params = CloneAdamWTestParams(adam_params);

            auto options = torch::optim::AdamWOptions(1.0e-2).weight_decay(weight_decay).eps(1.0e-8);
            torch::optim::AdamW adam(adam_params, options);
            anet::FusedAdamW fused(fused_params, options);

            for (int step = 0; step < 10; ++step) {
                RunAdamWTestStep(adam, adam_params, step);
                RunAdamWTestStep(fused, fused_params, step);
            }

            CheckAdamWParamsAndStateClose(adam_params, adam, fused_params, fused);
        }
    }
}

TEST_CASE("FusedAdamW checkpoint round-trip rebuilds device step tensors", "[nn][optimizer][serialize]")
{
    auto device = torch::Device(torch::kCPU);
    auto continuous_params = MakeAdamWTestParams(device);
    auto save_params = CloneAdamWTestParams(continuous_params);
    auto options = torch::optim::AdamWOptions(1.0e-2).weight_decay(1.0e-2).eps(1.0e-8);
    anet::FusedAdamW continuous_optimizer(continuous_params, options);
    anet::FusedAdamW save_optimizer(save_params, options);

    for (int step = 0; step < 3; ++step) {
        RunAdamWTestStep(continuous_optimizer, continuous_params, step);
        RunAdamWTestStep(save_optimizer, save_params, step);
    }

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    torch::optim::Optimizer& save_base = save_optimizer;
    torch::save(save_base, buffer);

    auto loaded_params = CloneAdamWTestParams(save_params);
    anet::FusedAdamW loaded_optimizer(loaded_params, options);
    buffer.seekg(0);
    torch::optim::Optimizer& loaded_base = loaded_optimizer;
    torch::load(loaded_base, buffer);

    for (int step = 3; step < 8; ++step) {
        RunAdamWTestStep(continuous_optimizer, continuous_params, step);
        RunAdamWTestStep(loaded_optimizer, loaded_params, step);
    }

    CheckAdamWParamsAndStateClose(continuous_params, continuous_optimizer, loaded_params, loaded_optimizer);
}

TEST_CASE("FusedAdamW loads AdamW checkpoint and continues updates", "[nn][optimizer][serialize]")
{
    auto device = torch::Device(torch::kCPU);
    auto continuous_params = MakeAdamWTestParams(device);
    auto save_params = CloneAdamWTestParams(continuous_params);
    auto options = torch::optim::AdamWOptions(1.0e-2).weight_decay(1.0e-2).eps(1.0e-8);
    torch::optim::AdamW continuous_optimizer(continuous_params, options);
    torch::optim::AdamW save_optimizer(save_params, options);

    for (int step = 0; step < 3; ++step) {
        RunAdamWTestStep(continuous_optimizer, continuous_params, step);
        RunAdamWTestStep(save_optimizer, save_params, step);
    }

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    torch::optim::Optimizer& save_base = save_optimizer;
    torch::save(save_base, buffer);

    auto fused_params = CloneAdamWTestParams(save_params);
    anet::FusedAdamW fused_optimizer(fused_params, options);
    buffer.seekg(0);
    torch::optim::Optimizer& fused_base = fused_optimizer;
    torch::load(fused_base, buffer);

    for (int step = 3; step < 8; ++step) {
        RunAdamWTestStep(continuous_optimizer, continuous_params, step);
        RunAdamWTestStep(fused_optimizer, fused_params, step);
    }

    CheckAdamWParamsAndStateClose(continuous_params, continuous_optimizer, fused_params, fused_optimizer);
}

TEST_CASE("GradScaler skips step and backs off scale when unscale finds inf", "[nn][optimizer][amp]")
{
    auto param = torch::ones({ 2 }, torch::TensorOptions().dtype(torch::kFloat32));
    param.requires_grad_(true);
    torch::optim::SGD optimizer({ param }, torch::optim::SGDOptions(0.1));
    anet::GradScaler scaler(8.0, 2.0, 0.5, 2);

    auto inf = torch::full_like(param, std::numeric_limits<float>::infinity());
    auto loss = (param * inf).sum();
    scaler.Scale(loss).backward();

    scaler.Unscale_(optimizer);
    auto before = param.detach().clone();
    scaler.Step(optimizer);
    CHECK(torch::allclose(param.detach(), before));

    scaler.Update();
    CHECK(scaler.Scale(torch::ones({})).item<float>() == Catch::Approx(4.0f));
}

TEST_CASE("Foreach gradient helpers match manual norm and clipping", "[nn][optimizer]")
{
    auto grad0 = torch::tensor({ 3.0f, 4.0f });
    auto grad1 = torch::tensor({ 1.0f, 2.0f, 2.0f });
    std::vector<torch::Tensor> grads{ grad0.clone(), grad1.clone() };

    auto expected_norm = (grad0.pow(2).sum() + grad1.pow(2).sum()).sqrt();
    auto actual_norm = anet::ForeachGradNorm(grads);
    CHECK(torch::allclose(actual_norm, expected_norm));

    const float tau = 5.0f;
    auto scale = (torch::full({}, tau) / (expected_norm + 1e-6)).clamp_max(1.0);
    anet::ForeachClipGradNorm_(grads, actual_norm, tau);

    CHECK(torch::allclose(grads[0], grad0 * scale));
    CHECK(torch::allclose(grads[1], grad1 * scale));
}


// ======================================================
// Graphviz のログ出力
// ======================================================

TEST_CASE("MetricsLogger writes step-less GraphViz dot file", "[metrics][dot]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "anet-core-nn-dot-test";
    std::filesystem::remove_all(root);

    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<CapturingBackend>();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "nn_viz_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, root);

    auto network = MakeDotTestNetwork();
    auto graph = network->MakeGraphViz(anet::nn::NetworkGraphVizConfig{});
    anet::MetricsLogger::Instance()->Log("net:detail", *graph);

    const auto dot_path = root / "runs" / "nn_viz_test" / "dot" / "net-detail.dot";
    REQUIRE(std::filesystem::exists(dot_path));
    CHECK(Contains(ReadTextFile(dot_path), "digraph \"Network\""));

    anet::MetricsLogger::Reset();
    std::filesystem::remove_all(root);
}


// ======================================================
// Forward の実行コンテキスト
// ======================================================

TEST_CASE("Explicit forward contexts preserve a configured ordinary network", "[nn][noisynet][context]")
{
    EnsureNNInitialized();

    // 設定から Body と Head を構築し、既存の μ の演算を比較基準にする。
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 3);
    data.Set("net.block.[Linear].init.mode", "constant");
    data.Set("net.block.[Linear].init.constant_val", 0.25);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    data.Set("nn_forward.[test].noisy.mode", "sample");
    data.Set("nn_forward.[test].noisy.hold", "call");
    data.Set("nn_forward.[test].noisy.share", "batch");
    const anet::TensorSpec spec{
        .type = anet::SpaceType::Vector,
        .shape = { 2 },
        .dtype = torch::kFloat32,
    };
    const anet::nn::WeightInitConfig head_init{
        .mode = "constant",
        .constant_val = 0.5,
    };
    auto head_factory = std::make_shared<anet::nn::LinearHeadFactory>(2, "logits", head_init);
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(data), anet::TensorSpecMap{ { "obs", spec } },
        head_factory, 17, torch::Device(torch::kCPU));
    std::vector<torch::Tensor> before;
    for (const auto& parameter : network->parameters()) before.push_back(parameter.detach().clone());

    // 不透明な箱を持つ sample と、箱を持たない μ-only を同じ公開経路へ渡す。
    const anet::nn::NetworkForwardConfig config("nn_forward.[test]", SelectForwardConfigData(data, "nn_forward.[test]"));
    auto forward = network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows, 123);
    const anet::nn::NetworkForwardCallInfo info({.clock = 0});
    anet::TensorDict input;
    input.Set("obs", torch::ones({ 2, 2 }));
    const auto sample = forward->Forward(input, info);
    const auto mean = network->Forward(input);
    const auto partial = network->ForwardUpTo(input, "feature");
    CHECK(torch::equal(sample.At("logits"), torch::full({ 2, 2 }, 1.625f)));
    CHECK(torch::equal(sample.At("logits"), mean.At("logits")));
    CHECK(torch::equal(network->Forward(input).At("logits"), mean.At("logits")));
    CHECK(torch::equal(partial.At("feature"), torch::full({ 2, 3 }, 0.75f)));
    const auto after = network->parameters();
    REQUIRE(after.size() == before.size());
    for (size_t i = 0; i < after.size(); ++i) CHECK(torch::equal(after[i], before[i]));
}

TEST_CASE("Concrete modules consume independent forward settings through existing network paths", "[nn][noisynet][context]")
{
    class ConfiguredModule final : public anet::nn::NetworkModule {
    public:
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
        { return input; }
        std::unique_ptr<anet::nn::NetworkModuleExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig& request, anet::nn::NetworkForwardClock) override
        { return std::make_unique<Execution>(request); }
    private:
        class Execution final : public anet::nn::NetworkModuleExecutor {
        public:
            explicit Execution(const anet::nn::NetworkForwardConfig& request)
                : scale_(request.IsDefault() ? 1.0f : request.GetConfigData().Get<float>("test_affine.scale")),
                  shift_(request.IsDefault() ? 0.0f : request.GetConfigData().Get<float>("test_affine.shift")) {}
            torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
            { return input * scale_ + shift_; }
        private:
            const float scale_;
            const float shift_;
        };
    };
    class ConfiguredHead final : public anet::nn::NetworkHead {
    public:
        anet::TensorDict Forward(const anet::TensorDict& features, const anet::nn::NetworkForwardContext&) override
        { return anet::TensorDict{{"logits", features.At("features")}}; }
        std::unique_ptr<anet::nn::NetworkHeadExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig& request, anet::nn::NetworkForwardClock) override
        { return std::make_unique<Execution>(request); }
    private:
        class Execution final : public anet::nn::NetworkHeadExecutor {
        public:
            explicit Execution(const anet::nn::NetworkForwardConfig& request)
                : offset_(request.IsDefault() ? 0.0f : request.GetConfigData().Get<float>("test_head.offset")) {}
            anet::TensorDict Forward(const anet::TensorDict& features, const anet::nn::NetworkForwardContext&) override
            { return anet::TensorDict{{"logits", features.At("features") + offset_}}; }
        private:
            const float offset_;
        };
    };

    // 既存 Module と新しい Module を、既存の Block・branch・Body で接続する。
    auto ordinary = std::make_shared<anet::nn::NetworkBlock>("ordinary", std::make_shared<TraceTestModule>());
    auto configured = std::make_shared<anet::nn::NetworkBlock>("configured", std::make_shared<ConfiguredModule>());
    auto structure = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{ ordinary, configured });
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "feature", anet::nn::NetworkBindTerms{ { { .key = kObservationKey, .from_input = true } } }, 1, structure);
    const anet::TensorSpec spec{ .type = anet::SpaceType::Vector, .shape = { 2 }, .dtype = torch::kFloat32 };
    const anet::TensorSpecMap specs{ { "obs", spec } };
    anet::nn::NetworkConfig network_config;
    network_config.output_keys["features"] = "feature";
    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{ branch }, specs,
        std::vector<std::string>{}, network_config.output_keys);
    auto network = std::make_shared<anet::nn::Network>(
        network_config, specs, nullptr, body, std::make_shared<ConfiguredHead>());

    // 選んだ項目だけを不変に保持し、後から元の設定を変更しても結果を変えない。
    anet::ConfigData data;
    data.Set("nn_forward.[custom].test_affine.scale", 2.0f);
    data.Set("nn_forward.[custom].test_affine.shift", 3.0f);
    data.Set("nn_forward.[custom].test_head.offset", 5.0f);
    data.Set("nn_forward.[other].test_affine.scale", 99.0f);
    const anet::nn::NetworkForwardConfig config("nn_forward.[custom]", SelectForwardConfigData(data, "nn_forward.[custom]"));
    data.Set("nn_forward.[custom].test_affine.scale", 100.0f);
    auto forward = network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows, 0);
    const anet::nn::NetworkForwardCallInfo info({.clock = 0});
    anet::TensorDict input;
    input.Set("obs", torch::ones({ 2, 2 }));
    CHECK(torch::equal(forward->Forward(input, info).At("logits"), torch::full({ 2, 2 }, 12.0f)));
    CHECK(torch::equal(network->ForwardUpTo(input, "feature").At("feature"), torch::full({ 2, 2 }, 2.0f)));
    CHECK(config.GetConfigData().Map().Size() == 3);
    CHECK(config.key == "nn_forward.[custom]");

    // 明示的な既定要求では、具象 Module と Head がそれぞれ既定値を選ぶ。
    CHECK(torch::equal(network->Forward(input).At("logits"), torch::full({ 2, 2 }, 2.0f)));

    // 新しい設定の検証を追加しても、共通 carrier と既存 Module の変更を要求しない。
    CHECK_NOTHROW(network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows, 0));
    auto invalid_data = data;
    invalid_data.Set("nn_forward.[custom].test_affine.scale", "oops");
    const anet::nn::NetworkForwardConfig invalid_module("nn_forward.[custom]", SelectForwardConfigData(invalid_data, "nn_forward.[custom]"));
    CHECK_THROWS_WITH(network->CreateForwardExecutor(invalid_module, anet::nn::NetworkForwardClock::kContinuingRows, 0),
        Catch::Matchers::ContainsSubstring("test_affine.scale"));
    invalid_data = data;
    invalid_data.Set("nn_forward.[custom].test_head.offset", "oops");
    const anet::nn::NetworkForwardConfig invalid_head("nn_forward.[custom]", SelectForwardConfigData(invalid_data, "nn_forward.[custom]"));
    CHECK_THROWS_WITH(network->CreateForwardExecutor(invalid_head, anet::nn::NetworkForwardClock::kContinuingRows, 0),
        Catch::Matchers::ContainsSubstring("test_head.offset"));

}

TEST_CASE("Default forward context is an explicit module-neutral request", "[nn][noisynet][context]")
{
    const auto context = anet::nn::NetworkForwardContext::GetDefault();
    CHECK(context.GetState() == nullptr);
    CHECK_FALSE(context.GetEpisodeStart().defined());
    CHECK_FALSE(context.GetRowMapping().has_value());

    // 名前付き設定が空でも、明示的な既定動作の要求へ読み替えない。
    const anet::nn::NetworkForwardConfig named("nn_forward.[empty]", SelectForwardConfigData(anet::EmptyConfigData, "nn_forward.[empty]"));
    CHECK_FALSE(named.IsDefault());
}


// ======================================================
// Noisy Linear
// ======================================================

TEST_CASE("Noisy Linear registers sigma without changing the mean-only computation", "[nn][noisynet][initialization]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", true);
    data.Set("noisy.sigma0", 0.5f);
    auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear");
    auto module = factory->CreateModule(data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto input = torch::ones({ 2, 4 }).requires_grad_(true);

    // μ の名前・初期化と通常の Linear 出力を保持し、σ だけを追加する。
    const auto output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    const auto params = module->named_parameters();
    REQUIRE(params.contains("linear.sigma_weight"));
    REQUIRE(params.contains("linear.sigma_bias"));
    CHECK(torch::equal(params["linear.weight"], torch::full({ 3, 4 }, 0.125f)));
    CHECK(torch::equal(params["linear.bias"], torch::full({ 3 }, 0.125f)));
    CHECK(torch::equal(params["linear.sigma_weight"], torch::full({ 3, 4 }, 0.25f)));
    CHECK(torch::equal(params["linear.sigma_bias"], torch::full({ 3 }, 0.25f)));
    CHECK(torch::equal(output, torch::full({ 2, 3 }, 0.625f)));

    // μ-only では σ を計算グラフへ入れず、入力と μ だけに勾配を作る。
    output.sum().backward();
    CHECK(input.grad().defined());
    CHECK(params["linear.weight"].grad().defined());
    CHECK_FALSE(params["linear.sigma_weight"].grad().defined());
    CHECK_FALSE(params["linear.sigma_bias"].grad().defined());
}

TEST_CASE("Noisy Linear factorized computation matches an explicit weight and its gradients", "[nn][noisynet][arithmetic]")
{
    EnsureNNInitialized();
    const auto with_bias = GENERATE(false, true);
    const auto sigma0 = GENERATE(0.0, 0.5);
    const auto negative_sigma = GENERATE(false, true);
    CAPTURE(with_bias, sigma0, negative_sigma);
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("linear.bias", with_bias);
    data.Set("noisy.sigma0", sigma0);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", true);
    data.Set("nn_forward.[sample].noisy.mode", "sample");
    data.Set("nn_forward.[sample].noisy.hold", "call");
    data.Set("nn_forward.[sample].noisy.share", "batch");
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto input = (torch::arange(8, torch::kFloat32).reshape({ 2, 4 }) / 7.0f).requires_grad_(true);
    module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    const auto params = module->named_parameters();
    if (negative_sigma) {
        torch::NoGradGuard no_grad;
        params["linear.sigma_weight"].mul_(-1.0);
        if (with_bias) params["linear.sigma_bias"].mul_(-1.0);
    }
    CHECK(params.contains("linear.sigma_bias") == with_bias);
    auto weight = params["linear.weight"].detach().clone().requires_grad_(true);
    auto bias = with_bias ? params["linear.bias"].detach().clone().requires_grad_(true) : torch::Tensor{};
    auto sigma_weight = params["linear.sigma_weight"].detach().clone().requires_grad_(true);
    auto sigma_bias = with_bias ? params["linear.sigma_bias"].detach().clone().requires_grad_(true) : torch::Tensor{};
    auto reference_input = input.detach().clone().requires_grad_(true);

    // 専用 RNG と同じ factor を抽選し、テストの参照だけで重みを明示合成する。
    constexpr anet::seed_t seed = 317;
    anet::RandomGenerator reference_random(seed);
    const auto generator = reference_random.GetTorchGenerator(input.device());
    const auto raw_in = torch::randn({ 4 }, generator, input.options());
    const auto raw_out = torch::randn({ 3 }, generator, input.options());
    const auto epsilon_in = raw_in.sign() * raw_in.abs().sqrt();
    const auto epsilon_out = raw_out.sign() * raw_out.abs().sqrt();
    const auto expected = torch::nn::functional::linear(reference_input,
        weight + sigma_weight * epsilon_out.unsqueeze(1) * epsilon_in.unsqueeze(0),
        with_bias ? bias + sigma_bias * epsilon_out : torch::Tensor{});
    auto state_owner = MakeDotTestNetwork(nullptr, anet::nn::kKey_DefaultOutput);
    auto state = std::make_shared<anet::nn::NetworkForwardState>(seed);
    const anet::nn::NetworkForwardConfig config("nn_forward.[sample]", SelectForwardConfigData(data, "nn_forward.[sample]"));
    const anet::nn::NetworkForwardCallInfo context_info({
        .clock = 0,
    });
    const anet::nn::NetworkForwardContext context(state.get(), context_info);
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    const auto actual = module_forward->Forward(input, context);
    CHECK(torch::allclose(actual, expected, 1e-5, 1e-6));

    // 出力だけでなく入力・μ・σ の全勾配を独立の参照グラフと比較する。
    actual.square().sum().backward();
    expected.square().sum().backward();
    CHECK(torch::allclose(input.grad(), reference_input.grad(), 1e-5, 1e-6));
    CHECK(torch::allclose(params["linear.weight"].grad(), weight.grad(), 1e-5, 1e-6));
    if (with_bias) {
        CHECK(torch::allclose(params["linear.bias"].grad(), bias.grad(), 1e-5, 1e-6));
        REQUIRE(params["linear.sigma_bias"].grad().defined());
        CHECK(torch::allclose(params["linear.sigma_bias"].grad(), sigma_bias.grad(), 1e-5, 1e-6));
    }
    REQUIRE(params["linear.sigma_weight"].grad().defined());
    CHECK(torch::allclose(params["linear.sigma_weight"].grad(), sigma_weight.grad(), 1e-5, 1e-6));
}

TEST_CASE("Noisy Linear sample factors stay shared across rank-three quantiles", "[nn][noisynet][sample]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", true);
    data.Set("nn_forward.[sample].noisy.mode", "sample");
    data.Set("nn_forward.[sample].noisy.hold", "call");
    data.Set("nn_forward.[sample].noisy.share", "sample");
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto input = torch::ones({ 3, 2, 4 }).requires_grad_(true);
    module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    const auto params = module->named_parameters();
    auto weight = params["linear.weight"].detach().clone().requires_grad_(true);
    auto bias = params["linear.bias"].detach().clone().requires_grad_(true);
    auto sigma_weight = params["linear.sigma_weight"].detach().clone().requires_grad_(true);
    auto sigma_bias = params["linear.sigma_bias"].detach().clone().requires_grad_(true);
    auto reference_input = input.detach().clone().requires_grad_(true);
    constexpr anet::seed_t seed = 419;
    anet::RandomGenerator random(seed);
    const auto generator = random.GetTorchGenerator(input.device());
    const auto raw_input = torch::randn({ 3, 4 }, generator, input.options());
    const auto raw_output = torch::randn({ 3, 3 }, generator, input.options());
    const auto epsilon_in = raw_input.sign() * raw_input.abs().sqrt();
    const auto epsilon_out = raw_output.sign() * raw_output.abs().sqrt();

    // 参照では遷移ごとの重みを合成し、同一遷移の全 τ へ同じ ε を適用する。
    const auto noisy_weight = weight.unsqueeze(0)
        + sigma_weight.unsqueeze(0) * epsilon_out.unsqueeze(2) * epsilon_in.unsqueeze(1);
    const auto noisy_bias = bias.unsqueeze(0) + sigma_bias.unsqueeze(0) * epsilon_out;
    const auto expected = torch::bmm(reference_input, noisy_weight.transpose(1, 2)) + noisy_bias.unsqueeze(1);
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(seed);
    const anet::nn::NetworkForwardConfig config("nn_forward.[sample]", SelectForwardConfigData(data, "nn_forward.[sample]"));
    const anet::nn::NetworkForwardCallInfo context_info({
        .clock = 0,
    });
    const anet::nn::NetworkForwardContext context(state.get(), context_info);
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    const auto actual = module_forward->Forward(input, context);
    CHECK(torch::allclose(actual, expected, 1e-5, 1e-6));
    CHECK(torch::equal(actual.select(1, 0), actual.select(1, 1)));
    CHECK_FALSE(torch::equal(actual.select(0, 0), actual.select(0, 1)));
    actual.square().sum().backward();
    expected.square().sum().backward();
    CHECK(torch::allclose(input.grad(), reference_input.grad(), 1e-5, 1e-6));
    CHECK(torch::allclose(params["linear.weight"].grad(), weight.grad(), 1e-5, 1e-6));
    CHECK(torch::allclose(params["linear.bias"].grad(), bias.grad(), 1e-5, 1e-6));
    CHECK(torch::allclose(params["linear.sigma_weight"].grad(), sigma_weight.grad(), 1e-5, 1e-6));
    CHECK(torch::allclose(params["linear.sigma_bias"].grad(), sigma_bias.grad(), 1e-5, 1e-6));
}

TEST_CASE("Noisy Linear count holding ignores episode boundaries and redraws at its period", "[nn][noisynet][count]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", true);
    data.Set("nn_forward.[count].noisy.mode", "sample");
    data.Set("nn_forward.[count].noisy.hold", "count");
    data.Set("nn_forward.[count].noisy.share", "sample");
    data.Set("nn_forward.[count].noisy.count", 3);
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(521);
    const anet::nn::NetworkForwardConfig config("nn_forward.[count]", SelectForwardConfigData(data, "nn_forward.[count]"));
    anet::nn::NetworkForwardCallInfo::Params context_params{
        .clock = 0,
    };
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    const auto input = torch::ones({ 2, 4 });
    const auto initial = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))).detach().clone();
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), initial));

    // episode をまたいでも抽選時計からの3回を保ち、同じ時計でも保持する。
    context_params.episode_start = torch::ones({ 2 }, torch::kBool);
    context_params.clock = 1;
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), initial));
    context_params.clock = 2;
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), initial));
    context_params.clock = 3;
    const auto second = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))).detach().clone();
    CHECK_FALSE(torch::equal(second, initial));
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), second));
    context_params.clock = 4;
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), second));
    context_params.clock = 6;
    CHECK_FALSE(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), second));
}

TEST_CASE("Noisy Linear episode masks update each lane once per clock", "[nn][noisynet][episode]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", true);
    data.Set("nn_forward.[episode].noisy.mode", "sample");
    data.Set("nn_forward.[episode].noisy.hold", "episode");
    data.Set("nn_forward.[episode].noisy.share", "sample");
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(587);
    const anet::nn::NetworkForwardConfig config("nn_forward.[episode]", SelectForwardConfigData(data, "nn_forward.[episode]"));
    anet::nn::NetworkForwardCallInfo::Params context_params{
        .clock = 0,
        .episode_start = torch::ones({ 2 }, torch::kBool),
    };
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    const auto input = torch::ones({ 2, 4 });
    const auto initial = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))).detach().clone();
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), initial));

    // 境界の lane だけを更新し、同じ時計の再 forward は mask が違っても再抽選しない。
    context_params.clock = 1;
    context_params.episode_start = torch::tensor({ false, true }, torch::kBool);
    const auto second = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))).detach().clone();
    CHECK(torch::equal(second.select(0, 0), initial.select(0, 0)));
    CHECK_FALSE(torch::equal(second.select(0, 1), initial.select(0, 1)));
    context_params.episode_start = torch::tensor({ true, false }, torch::kBool);
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), second));
    context_params.clock = 2;
    context_params.episode_start = torch::zeros({ 2 }, torch::kBool);
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), second));
    context_params.clock = 3;
    context_params.episode_start = torch::tensor({ true, false }, torch::kBool);
    const auto third = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))).detach().clone();
    CHECK_FALSE(torch::equal(third.select(0, 0), second.select(0, 0)));
    CHECK(torch::equal(third.select(0, 1), second.select(0, 1)));

    // μ の snapshot 相当の変更は、保持中の ε を再抽選する境界にしない。
    {
        torch::NoGradGuard no_grad;
        module->named_parameters()["linear.weight"].add_(0.25f);
    }
    CHECK(torch::allclose(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), third + 1.0f, 1e-5, 1e-6));
}

TEST_CASE("Noisy Linear row mapping reuses transition factors in a joint batch", "[nn][noisynet][row_mapping]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", true);
    data.Set("nn_forward.[sample].noisy.mode", "sample");
    data.Set("nn_forward.[sample].noisy.hold", "call");
    data.Set("nn_forward.[sample].noisy.share", "sample");
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(631);
    const anet::nn::NetworkForwardConfig config("nn_forward.[sample]", SelectForwardConfigData(data, "nn_forward.[sample]"));
    anet::nn::NetworkForwardCallInfo::Params single_params{
        .clock = 0,
    };
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    const auto input = torch::ones({ 2, 4 });
    const auto separate = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(single_params))).detach().clone();
    auto joint_params = single_params;
    joint_params.row_mapping.emplace(torch::tensor({ 0, 1, 0, 1 }, torch::kLong), 2, torch::Device(torch::kCPU));
    const auto joined = torch::cat({ input, input }, 0);

    // 結合 batch の current/next 行を元遷移へ対応させ、同じ時計の ε を再利用する。
    CHECK(torch::equal(module_forward->Forward(joined, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params))), torch::cat({ separate, separate }, 0)));
    CHECK(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(single_params))), separate));
    joint_params.clock = 1;
    const auto next = module_forward->Forward(joined, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params))).detach().clone();
    CHECK_FALSE(torch::equal(next, torch::cat({ separate, separate }, 0)));
    CHECK(torch::equal(next.slice(0, 0, 2), next.slice(0, 2, 4)));
    joint_params.row_mapping.emplace(torch::tensor({ 1, 0, 1, 0 }, torch::kLong), 2, torch::Device(torch::kCPU));
    const auto reordered = module_forward->Forward(joined, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params)));
    CHECK(torch::equal(reordered.select(0, 0), next.select(0, 1)));
    CHECK(torch::equal(reordered.select(0, 1), next.select(0, 0)));
}

TEST_CASE("Linear force_fp32 protects both default and sampled projections independently of Noisy", "[nn][noisynet][precision]")
{
    EnsureNNInitialized();
    const auto device_type = GENERATE(torch::kCPU, torch::kCUDA);
    if (device_type == torch::kCUDA && !torch::cuda::is_available()) SKIP("CUDA unavailable");
    const torch::Device device(device_type, device_type == torch::kCUDA ? 0 : -1);
    const auto noisy = GENERATE(false, true);
    const auto force = GENERATE(false, true);
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 0.125f);
    data.Set("noisy.enabled", noisy);
    data.Set("force_fp32", force);
    data.Set("nn_forward.[sample].noisy.mode", "sample");
    data.Set("nn_forward.[sample].noisy.hold", "call");
    data.Set("nn_forward.[sample].noisy.share", "batch");
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(1009);
    const anet::nn::NetworkForwardConfig config("nn_forward.[sample]", SelectForwardConfigData(data, "nn_forward.[sample]"));
    const anet::nn::NetworkForwardCallInfo context_info({
        .clock = 0,
    });
    const anet::nn::NetworkForwardContext context(state.get(), context_info);
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    const auto input = torch::ones({ 2, 4 }, torch::TensorOptions().device(device));
    module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    module->to(device);
    const auto expected_dtype = force ? torch::kFloat32 : torch::kBFloat16;
    CAPTURE(device, noisy, force);
    {
        // 外側の AMP を継承する層と、FP32 を明示する層を同じ入力で確認する。
        anet::Autocast autocast(device, true, torch::kBFloat16);
        CHECK(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()).scalar_type() == expected_dtype);
        CHECK(module_forward->Forward(input, context).scalar_type() == expected_dtype);
        if (force) {
            CHECK(module_forward->Forward(input.to(torch::kBFloat16), context).scalar_type() == torch::kFloat32);
        }
    }
    CHECK(module->named_parameters()["linear.weight"].scalar_type() == torch::kFloat32);
    CHECK(module->GetCurrentConfigData().Get<bool>("force_fp32") == force);
}

TEST_CASE("Noisy spectral Linear normalizes only the mean and preserves spectral buffers", "[nn][noisynet][spectral_norm]")
{
    EnsureNNInitialized();
    const auto mode = GENERATE(std::string("spectral"), std::string("spectral_cap"));
    const auto independent = GENERATE(false, true);
    anet::ConfigData data;
    data.Set("linear.out_features", 3);
    data.Set("init.mode", "constant");
    data.Set("init.constant_val", 1.0);
    data.Set("weight_norm.mode", mode);
    data.Set("noisy.enabled", true);
    data.Set("nn_forward.[sample].noisy.mode", "sample");
    data.Set("nn_forward.[sample].noisy.hold", "call");
    data.Set("nn_forward.[sample].noisy.share", independent ? "sample" : "batch");
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        data, anet::nn::ModuleContext{ .random_source = MakeTestModuleRandomSource() });
    const auto input = torch::arange(32, torch::kFloat32).reshape({ 2, 4, 4 }) * 0.03;
    module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    module->eval();
    const auto entry = module->GetSpectralNormEntries().front();
    const auto initial_u = entry.u.detach().clone();
    const auto initial_v = entry.v.detach().clone();
    const auto denominator = anet::nn::ComputeSpectralSigma(entry.weight, entry.u, entry.v);
    const auto effective_denominator = mode == "spectral_cap" ? denominator.abs().clamp_min(1.0) : denominator;
    auto parameters = module->named_parameters();
    const auto mean = torch::linear(input, parameters["linear.weight"] / effective_denominator, parameters["linear.bias"]);
    const anet::seed_t seed = 1051;
    anet::RandomGenerator reference_random(seed);
    const auto generator = reference_random.GetTorchGenerator(input.device());
    const auto input_shape = independent ? std::vector<int64_t>{ 2, 4 } : std::vector<int64_t>{ 4 };
    const auto output_shape = independent ? std::vector<int64_t>{ 2, 3 } : std::vector<int64_t>{ 3 };
    const auto raw_input = torch::randn(input_shape, generator, input.options());
    const auto raw_output = torch::randn(output_shape, generator, input.options());
    const auto epsilon_input = raw_input.sign() * raw_input.abs().sqrt();
    const auto epsilon_output = raw_output.sign() * raw_output.abs().sqrt();
    const auto mean_weight = parameters["linear.weight"] / effective_denominator;
    torch::Tensor reference;
    if (independent) {
        // 参照だけで [B,q,p] を合成し、σ と bias が SN 分母で割られないことを検証する。
        const auto weight = mean_weight.unsqueeze(0) + parameters["linear.sigma_weight"].unsqueeze(0)
            * epsilon_output.unsqueeze(2) * epsilon_input.unsqueeze(1);
        const auto bias = parameters["linear.bias"].unsqueeze(0) + parameters["linear.sigma_bias"].unsqueeze(0) * epsilon_output;
        reference = torch::bmm(input, weight.transpose(1, 2)) + bias.unsqueeze(1);
    } else {
        reference = torch::linear(input,
            mean_weight + parameters["linear.sigma_weight"] * epsilon_output.unsqueeze(1) * epsilon_input.unsqueeze(0),
            parameters["linear.bias"] + parameters["linear.sigma_bias"] * epsilon_output);
    }
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(seed);
    const anet::nn::NetworkForwardConfig config("nn_forward.[sample]", SelectForwardConfigData(data, "nn_forward.[sample]"));
    anet::nn::NetworkForwardCallInfo::Params context_params{
        .clock = 0,
    };
    auto owned_module_forward = module->CreateExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
    auto* module_forward = owned_module_forward ? owned_module_forward.get() : module.get();
    CAPTURE(mode, independent);
    const auto output = module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params)));
    CHECK(torch::allclose(output, reference, 1e-5, 1e-6));
    CHECK(torch::allclose(module->Forward(input, anet::nn::NetworkForwardContext::GetDefault()), mean, 1e-5, 1e-6));
    context_params.clock = 1;
    CHECK_FALSE(torch::equal(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))), output));
    CHECK(torch::equal(entry.u, initial_u));
    CHECK(torch::equal(entry.v, initial_v));
    CHECK(torch::equal(anet::nn::ComputeSpectralSigma(entry.weight, entry.u, entry.v), denominator));
    {
        anet::Autocast autocast(torch::Device(torch::kCPU), true, torch::kBFloat16);
        CHECK(module_forward->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(context_params))).scalar_type() == torch::kBFloat16);
        CHECK(anet::nn::ComputeSpectralSigma(entry.weight, entry.u, entry.v).scalar_type() == torch::kFloat32);
    }
}


// ======================================================
// Forward の設定と実行準備
// ======================================================

TEST_CASE("Named forward catalogs reject unknown fields independently of previous reads", "[rfd0117][nn][forward_catalog]")
{
    EnsureNNInitialized();
    const bool noisy_enabled = GENERATE(false, true);
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 3);
    data.Set("net.block.[Linear].noisy.enabled", noisy_enabled);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    data.Set("nn_forward.[selected].noisy.mode", "mu_only");
    data.Set("nn_forward.[selected].unknown_field", 7);
    const anet::TensorSpec spec{.type = anet::SpaceType::Vector, .shape = {2}, .dtype = torch::kFloat32};
    const auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{{"obs", spec}}, nullptr, 1093);
    const auto selected = data.MakeSubConfigData("nn_forward").at("selected");
    (void)selected.Get("unknown_field");
    const anet::nn::NetworkForwardConfig config("nn_forward.[selected]", selected);
    CHECK_THROWS_WITH(network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows, 0),
        Catch::Matchers::ContainsSubstring("nn_forward.[selected]")
        && Catch::Matchers::ContainsSubstring("unknown_field") && Catch::Matchers::ContainsSubstring("7"));
}

TEST_CASE("Ordinary projections consume explicit forward fields without changing their computation", "[rfd0117][nn][forward_catalog]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 3);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    data.Set("nn_forward.[selected].noisy.mode", "mu_only");
    data.Set("nn_forward.[selected].noisy.hold", "call");
    data.Set("nn_forward.[selected].noisy.share", "sample");
    data.Set("nn_forward.[selected].noisy.count", 3);
    data.Set("some.setting", 9);
    const anet::TensorSpec spec{.type = anet::SpaceType::Vector, .shape = {2}, .dtype = torch::kFloat32};
    const auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{{"obs", spec}}, nullptr, 1093);
    const anet::nn::NetworkForwardConfig config("nn_forward.[selected]", data.MakeSubConfigData("nn_forward").at("selected"));
    const auto executor = network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows, 0);
    const anet::TensorDict input("obs", torch::ones({2, 2}));
    CHECK(torch::equal(executor->Forward(input, anet::nn::NetworkForwardCallInfo({.clock = 0})).At("features"),
        network->Forward(input).At("features")));
    const auto unread = data.GetUnreadKeys();
    REQUIRE(unread.size() == 1);
    CHECK(unread[0].first == "some.setting");
}

TEST_CASE("Network validates local forward requirements before a configured computation", "[nn][noisynet][validation]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 3);
    data.Set("net.block.[Linear].noisy.enabled", true);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    const anet::TensorSpec spec{ .type = anet::SpaceType::Vector, .shape = { 2 }, .dtype = torch::kFloat32 };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(
        anet::nn::NetworkConfig(data), anet::TensorSpecMap{ { "obs", spec } }, nullptr, 1093);
    CHECK_NOTHROW(MakeDefaultExecutor(network));
    data.Set("nn_forward.[missing].noisy.mode", "sample");
    const anet::nn::NetworkForwardConfig missing("nn_forward.[missing]", SelectForwardConfigData(data, "nn_forward.[missing]"));
    CHECK_THROWS_WITH(network->CreateForwardExecutor(missing, anet::nn::NetworkForwardClock::kContinuingRows, 0),
        Catch::Matchers::ContainsSubstring("nn_forward.[missing]") && Catch::Matchers::ContainsSubstring("noisy.hold"));
    data.Set("nn_forward.[valid].noisy.mode", "sample");
    data.Set("nn_forward.[valid].noisy.hold", "call");
    data.Set("nn_forward.[valid].noisy.share", "batch");
    const anet::nn::NetworkForwardConfig valid("nn_forward.[valid]", SelectForwardConfigData(data, "nn_forward.[valid]"));
    CHECK_NOTHROW(network->CreateForwardExecutor(valid, anet::nn::NetworkForwardClock::kTransientRows, 0));
    data.Set("nn_forward.[actor].noisy.mode", "sample");
    data.Set("nn_forward.[actor].noisy.hold", "count");
    data.Set("nn_forward.[actor].noisy.count", 3);
    data.Set("nn_forward.[actor].noisy.share", "sample");
    const anet::nn::NetworkForwardConfig actor("nn_forward.[actor]", SelectForwardConfigData(data, "nn_forward.[actor]"));
    CHECK_NOTHROW(network->CreateForwardExecutor(actor, anet::nn::NetworkForwardClock::kContinuingRows, 0));
    CHECK_THROWS_WITH(network->CreateForwardExecutor(actor, anet::nn::NetworkForwardClock::kTransientRows, 0),
        Catch::Matchers::ContainsSubstring("nn_forward.[actor]") && Catch::Matchers::ContainsSubstring("continuing rows"));
    data.Set("nn_forward.[mean].noisy.mode", "mu_only");
    const anet::nn::NetworkForwardConfig mean("nn_forward.[mean]", SelectForwardConfigData(data, "nn_forward.[mean]"));
    CHECK_NOTHROW(network->CreateForwardExecutor(mean, anet::nn::NetworkForwardClock::kTransientRows, 0));
}

TEST_CASE("Used forward values are validated by the concrete preparation", "[nn][noisynet][config]")
{
    EnsureNNInitialized();
    anet::ConfigData structural;
    structural.Set("linear.out_features", 3);
    structural.Set("noisy.enabled", true);
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        structural, anet::nn::ModuleContext{.random_source=MakeTestModuleRandomSource()});
    module->Forward(torch::ones({2, 4}), anet::nn::NetworkForwardContext::GetDefault());
    const auto validate = [&](const anet::ConfigData& data) {
        const anet::nn::NetworkForwardConfig config("nn_forward.[used]", data);
        module->CreateExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows);
    };
    anet::ConfigData data;
    data.Set("noisy.mode", "mu_only");
    CHECK_NOTHROW(validate(data));
    for (const auto& [leaf, value] : std::vector<std::pair<std::string, std::string>>{
        {"mode", "other"}, {"hold", "other"}, {"share", "other"}, {"count", "0"},
        {"count", "-1"}, {"count", "1.5"},
    }) {
        auto invalid = data;
        invalid.Set("noisy." + leaf, value);
        CAPTURE(leaf, value);
        CHECK_THROWS_WITH(validate(invalid), Catch::Matchers::ContainsSubstring("noisy." + leaf));
    }
    data.Set("noisy.mode", "sample");
    data.Set("noisy.hold", "episode");
    data.Set("noisy.share", "batch");
    CHECK_THROWS_WITH(validate(data), Catch::Matchers::ContainsSubstring("episode") && Catch::Matchers::ContainsSubstring("sample"));
    data.Set("noisy.share", "sample");
    CHECK_NOTHROW(validate(data));
    data.Set("noisy.hold", "count");
    CHECK_THROWS_WITH(validate(data), Catch::Matchers::ContainsSubstring("noisy.count"));
    // 通常部品でも明示した値は検証し、設定を省略した既定の計算は保つ。
    structural.Set("noisy.enabled", false);
    auto ordinary = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear")->CreateModule(
        structural, anet::nn::ModuleContext{.random_source=MakeTestModuleRandomSource()});
    anet::ConfigData unused;
    unused.Set("noisy.mode", "invalid");
    CHECK_THROWS_WITH(ordinary->CreateExecutor(anet::nn::NetworkForwardConfig("unused", unused),
        anet::nn::NetworkForwardClock::kTransientRows), Catch::Matchers::ContainsSubstring("noisy.mode"));
    CHECK_FALSE(ordinary->CreateExecutor(anet::nn::NetworkForwardConfig("empty", anet::EmptyConfigData),
        anet::nn::NetworkForwardClock::kTransientRows));
}








TEST_CASE("Forward row mapping owns validated source indices", "[nn][noisynet][row_mapping]")
{
    // 呼び出し側の入力を変更しても、一度確定した対応は変わらない。
    auto indices = torch::tensor({ 0, 1, 0, 1 }, torch::kInt64);
    const anet::nn::NetworkForwardRowMapping mapping(indices, 2, torch::Device(torch::kCPU));
    indices.fill_(0);
    CHECK(mapping.GetSourceRows() == 2);
    CHECK(torch::equal(mapping.GetIndices(), torch::tensor({ 0, 1, 0, 1 }, torch::kInt64)));
}

TEST_CASE("Forward row mapping rejects invalid source declarations", "[nn][noisynet][row_mapping]")
{
    // CPU の宣言で判断できる誤りは、転送や射影まで潜伏させない。
    const auto invalid = GENERATE(-1, 2);
    CHECK_THROWS(anet::nn::NetworkForwardRowMapping({}, 2, torch::kCPU));
    CHECK_THROWS(anet::nn::NetworkForwardRowMapping(torch::empty({0}, torch::kInt64), 2, torch::kCPU));
    CHECK_THROWS(anet::nn::NetworkForwardRowMapping(
        torch::tensor({0, invalid}, torch::kInt64), 2, torch::Device(torch::kCPU)));
    CHECK_THROWS(anet::nn::NetworkForwardRowMapping(
        torch::tensor({0, 1}, torch::kInt64), 0, torch::Device(torch::kCPU)));
    CHECK_THROWS(anet::nn::NetworkForwardRowMapping(
        torch::ones({2}, torch::kFloat32), 2, torch::Device(torch::kCPU)));
    CHECK_THROWS(anet::nn::NetworkForwardRowMapping(
        torch::ones({1, 2}, torch::kInt64), 2, torch::Device(torch::kCPU)));
}

TEST_CASE("Prepared projection owns same-named settings independently", "[nn][noisynet][prepared]")
{
    anet::ConfigData structural;
    structural.Set("noisy.enabled", true);
    anet::nn::LinearProjectionModule projection(structural);
    projection.Bind(torch::nn::Linear(4, 3));
    auto state = std::make_shared<anet::nn::NetworkForwardState>(701);
    const auto input = torch::ones({2, 4});
    const auto mean = projection.Forward(input, anet::nn::NetworkForwardContext::GetDefault());
    std::unique_ptr<anet::nn::LinearProjectionModule::Executor> sample;
    {
        anet::ConfigData data;
        data.Set("noisy.mode", "sample");
        data.Set("noisy.hold", "call");
        data.Set("noisy.share", "batch");
        const anet::nn::NetworkForwardConfig config("same", data);
        sample = projection.CreateProjectionExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
        data.Set("noisy.mode", "mu_only");
    }
    // 設定元の寿命と変更から独立した値を、別々の準備結果が保持する。
    const anet::nn::NetworkForwardCallInfo context_info({.clock=0});
    const anet::nn::NetworkForwardContext context(state.get(), context_info);
    const auto noisy = sample->Forward(input, context);
    anet::ConfigData data;
    data.Set("noisy.mode", "mu_only");
    const anet::nn::NetworkForwardConfig same_key("same", data);
    CHECK_FALSE(projection.CreateProjectionExecutor(same_key, anet::nn::NetworkForwardClock::kTransientRows));
    CHECK(torch::equal(mean, projection.Forward(input, anet::nn::NetworkForwardContext::GetDefault())));
    CHECK_FALSE(torch::equal(mean, noisy));
    CHECK(torch::equal(noisy, sample->Forward(input, context)));
}

TEST_CASE("Inspecting a CUDA row mapping protects the copy on its consumer stream", "[nn][row_mapping][rfd0236]")
{
    if (!torch::cuda::is_available()) SKIP("CUDA unavailable");
    const torch::Device device(torch::kCUDA, 0);
    const auto expected = torch::tensor({0, 1, 0, 1}, torch::kInt64);
    std::optional<anet::nn::NetworkForwardRowMapping> mapping;
    mapping.emplace(expected, 2, device);
    const auto stream = at::cuda::getStreamFromPool(false, 0);
    torch::Tensor copy;
    // 行を選択せず、検査用の複製だけを発行して構築側で表を差し替える。
    const auto count = CountProfileOperator([&] {
        {
            const at::cuda::CUDAStreamGuard guard(stream);
            copy = mapping->GetIndices();
        }
        mapping.emplace(torch::zeros_like(expected), 2, device);
    }, "aten::record_stream");
    CHECK(count == 1);
    stream.synchronize();
    CHECK(torch::equal(copy.cpu(), expected));
}

TEST_CASE("Forward row mapping inspection cannot mutate held correspondence", "[nn][noisynet][row_mapping]")
{
    // 検査用に取得した Tensor は独立した値であり、共有する対応を変更しない。
    const anet::nn::NetworkForwardRowMapping mapping(
        torch::tensor({0, 1, 0, 1}, torch::kInt64), 2, torch::Device(torch::kCPU));
    auto inspection = mapping.GetIndices();
    inspection.fill_(0);
    CHECK(torch::equal(mapping.GetIndices(), torch::tensor({0, 1, 0, 1}, torch::kInt64)));
    CHECK(torch::equal(mapping.SelectRows(torch::tensor({5, 7})), torch::tensor({5, 7, 5, 7})));
    CHECK_THROWS(mapping.SelectRows({}));
    CHECK_THROWS(mapping.SelectRows(torch::tensor(5)));
}


TEST_CASE("Prepared projection permits concurrent callers with private states", "[nn][noisynet][prepared][concurrency]")
{
    EnsureNNInitialized();
    anet::ConfigData structural;
    structural.Set("noisy.enabled", true);
    anet::nn::LinearProjectionModule projection(structural);
    projection.Bind(torch::nn::Linear(4, 3));
    auto owner = MakeDotTestNetwork();
    const auto input = torch::ones({2, 4});
    std::vector<std::future<torch::Tensor>> futures;
    // 重みだけを共有し、各呼び出し側の準備結果・箱・RNG は独立させる。
    for (int i = 0; i < 4; ++i) {
        auto state = std::make_shared<anet::nn::NetworkForwardState>(701 + i / 2);
        futures.push_back(std::async(std::launch::async,
            [&, state = std::move(state)] {
                torch::NoGradGuard guard;
                anet::ConfigData data;
                data.Set("local.noisy.mode", "sample");
                data.Set("local.noisy.hold", "call");
                data.Set("local.noisy.share", "batch");
                const anet::nn::NetworkForwardConfig config("local", SelectForwardConfigData(data, "local"));
                auto prepared = projection.CreateProjectionExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows);
                const anet::nn::NetworkForwardCallInfo context_info({.clock=0});
                const anet::nn::NetworkForwardContext context(state.get(), context_info);
                const auto first = prepared->Forward(input, context);
                if (!torch::equal(first, prepared->Forward(input, context))) {
                    throw std::runtime_error("Concurrent caller changed its held draw");
                }
                return first;
            }));
    }
    std::vector<torch::Tensor> outputs;
    for (auto& future : futures) outputs.push_back(future.get());
    CHECK(torch::equal(outputs[0], outputs[1]));
    CHECK(torch::equal(outputs[2], outputs[3]));
    CHECK_FALSE(torch::equal(outputs[0], outputs[2]));
}

TEST_CASE("Validated row mapping reuses device indices without transfer or scalar extraction", "[nn][noisynet][row_mapping][profile]")
{
    EnsureNNInitialized();
    const auto device_type = GENERATE(torch::kCPU, torch::kCUDA);
    if (device_type == torch::kCUDA && !torch::cuda::is_available()) SKIP("CUDA unavailable");
    const torch::Device device(device_type, device_type == torch::kCUDA ? 0 : -1);
    const bool rank3 = GENERATE(false, true);
    CAPTURE(device, rank3);
    torch::NoGradGuard guard;
    anet::ConfigData structural;
    structural.Set("noisy.enabled", true);
    anet::nn::LinearProjectionModule projection(structural);
    auto native = torch::nn::Linear(4, 3);
    projection.Bind(native);
    native->to(device);
    auto owner = MakeDotTestNetwork();
    auto state = std::make_shared<anet::nn::NetworkForwardState>(702);
    anet::ConfigData data;
    data.Set("sample.noisy.mode", "sample");
    data.Set("sample.noisy.hold", "call");
    data.Set("sample.noisy.share", "sample");
    const anet::nn::NetworkForwardConfig config("sample", SelectForwardConfigData(data, "sample"));
    auto prepared = projection.CreateProjectionExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
    const auto input = torch::arange(rank3 ? 24 : 8,
        torch::TensorOptions().dtype(torch::kFloat32).device(device))
        .reshape(rank3 ? std::vector<int64_t>{2, 3, 4} : std::vector<int64_t>{2, 4});
    const anet::nn::NetworkForwardCallInfo separate_info({.clock=0});
    const anet::nn::NetworkForwardContext separate(state.get(), separate_info);
    const auto expected = prepared->Forward(input, separate);
    anet::nn::NetworkForwardCallInfo::Params joint_params{.clock=0};
    joint_params.row_mapping.emplace(torch::tensor({0, 1, 0, 1}, torch::kInt64), 2, device);
    const auto joined = torch::cat({input, input}, 0);
    CHECK(torch::allclose(prepared->Forward(joined, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params))), torch::cat({expected, expected}, 0), 1e-5, 1e-6));
    // 宣言の転送を終えた後の forward に GPU->CPU 転送や min/max の scalar 取得がない。
    CHECK(CountProfileOperator([&] { prepared->Forward(joined, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params))); }, "aten::_to_copy") == 0);
    CHECK(CountProfileOperator([&] { prepared->Forward(joined, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params))); }, "aten::_local_scalar_dense") == 0);
    CHECK_THROWS(prepared->Forward(input, anet::nn::NetworkForwardContext(state.get(), anet::nn::NetworkForwardCallInfo(joint_params))));
    CHECK_THROWS(joint_params.row_mapping->SelectRows(torch::ones({3, 4}, input.options())));
    if (device_type == torch::kCUDA) {
        CHECK_THROWS(joint_params.row_mapping->SelectRows(torch::ones({2, 4})));
        CHECK_THROWS(anet::nn::NetworkForwardRowMapping(
            torch::tensor({0, 1}, torch::kInt64).to(device), 2, device));
    }
}



TEST_CASE("Internal context references immutable call info", "[nn][noisynet][forward_context]")
{
    using Context = anet::nn::NetworkForwardContext;
    static_assert(!std::is_copy_assignable_v<Context>);
    static_assert(!std::is_move_assignable_v<Context>);
    anet::nn::NetworkForwardState state(17);
    anet::nn::NetworkForwardCallInfo::Params params{
        .clock = 7,
        .episode_start = torch::tensor({true, false}, torch::kBool),
        .row_mapping = anet::nn::NetworkForwardRowMapping(torch::tensor({0, 1}, torch::kInt64), 2, torch::kCPU),
    };
    const anet::nn::NetworkForwardCallInfo info(params);
    const Context context(&state, info);
    // 元のParamsは変更できても、不変CallInfoとContextの参照先は変えない。
    params.clock = 8;
    params.episode_start = torch::zeros({2}, torch::kBool);
    CHECK(context.GetClock() == 7);
    CHECK(context.GetState() == &state);
    CHECK(&context.GetEpisodeStart() == &info.GetEpisodeStart());
    CHECK(&context.GetRowMapping() == &info.GetRowMapping());
    const Context copied(context);
    CHECK(&copied.GetEpisodeStart() == &info.GetEpisodeStart());
    const auto fallback = Context::GetDefault();
    CHECK(fallback.GetState() == nullptr);
    CHECK(fallback.GetClock() == 0);
}

TEST_CASE("Network forward call info replaces only row mapping in its copy", "[nn][noisynet][forward_context]")
{
    EnsureNNInitialized();
    using Context = anet::nn::NetworkForwardCallInfo;
    anet::ConfigData data;
    data.Set("custom.value", 3);
    const anet::nn::NetworkForwardConfig config("custom", SelectForwardConfigData(data, "custom"));
    const auto mask = torch::tensor({ true, false }, torch::kBool);
    const Context source({
        .clock = 19,
        .episode_start = mask,
        .row_mapping = anet::nn::NetworkForwardRowMapping(
            torch::tensor({ 0, 1 }, torch::kInt64), 2, torch::Device(torch::kCPU)),
    });

    // 差し替え以外の情報は設定・状態の同一性を含めてそのまま保持する。
    const auto replaced = source.WithRowMapping(anet::nn::NetworkForwardRowMapping(
        torch::tensor({ 1, 0, 1, 0 }, torch::kInt64), 2, torch::Device(torch::kCPU)));
    CHECK(replaced.GetClock() == 19);
    CHECK(replaced.GetEpisodeStart().is_same(mask));
    REQUIRE(replaced.GetRowMapping().has_value());
    CHECK(torch::equal(replaced.GetRowMapping()->GetIndices(), torch::tensor({ 1, 0, 1, 0 }, torch::kInt64)));
    CHECK(torch::equal(source.GetRowMapping()->GetIndices(), torch::tensor({ 0, 1 }, torch::kInt64)));

    // 行対応を外した複製も元の Context と差し替え済みの Context を変更しない。
    const auto cleared = replaced.WithRowMapping(std::nullopt);
    CHECK_FALSE(cleared.GetRowMapping().has_value());
    CHECK(cleared.GetClock() == 19);
    CHECK(replaced.GetRowMapping()->GetRows() == 4);
}

TEST_CASE("Prepared forward interprets concrete settings once and owns network lifetime", "[nn][noisynet][prepared]")
{
    class ScalingModule final : public anet::nn::NetworkModule {
    public:
        explicit ScalingModule(std::shared_ptr<int> preparations) : preparations_(std::move(preparations)) {}
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
        { return input; }
        std::unique_ptr<anet::nn::NetworkModuleExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig& config, anet::nn::NetworkForwardClock) override
        {
            ++*preparations_;
            // 型付き設定と準備結果は、この具象 Module の内部だけに置く。
            return std::make_unique<Execution>(config.IsDefault() ? 1.0f
                : config.GetConfigData().Get<float>("independent.scale"));
        }
    private:
        class Execution final : public anet::nn::NetworkModuleExecutor {
        public:
            explicit Execution(float scale) : scale_(scale) {}
            torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
            { return input * scale_; }
        private:
            const float scale_;
        };
    private:
        const std::shared_ptr<int> preparations_;
    };
    const auto preparations = std::make_shared<int>(0);
    auto module = std::make_shared<ScalingModule>(preparations);
    auto block = std::make_shared<anet::nn::NetworkBlock>("scale", module);
    auto structure = std::make_shared<anet::nn::NetworkStruct>(
        std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{block});
    auto branch = std::make_shared<anet::nn::NetworkBranch>(
        "feature", anet::nn::NetworkBindTerms{{{ .key = kObservationKey, .from_input = true }}}, 1, structure);
    const anet::TensorSpecMap specs{{"obs", {.type=anet::SpaceType::Vector, .shape={2}, .dtype=torch::kFloat32}}};
    anet::nn::NetworkConfig structure_config;
    structure_config.output_keys["features"] = "feature";
    auto body = std::make_shared<anet::nn::NetworkBody>(
        std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{branch}, specs,
        std::vector<std::string>{}, structure_config.output_keys);
    auto network = std::make_shared<anet::nn::Network>(structure_config, specs, nullptr, body, nullptr);

    anet::ConfigData data;
    data.Set("independent.scale", 3.0f);
    auto config = std::make_unique<const anet::nn::NetworkForwardConfig>("custom", data);
    auto execution = network->CreateForwardExecutor(*config, anet::nn::NetworkForwardClock::kTransientRows, 991);
    CHECK(*preparations == 1);
    auto independent = network->CreateForwardExecutor(*config, anet::nn::NetworkForwardClock::kTransientRows, 992);
    config.reset();
    data.Set("independent.scale", 99.0f);
    network.reset();
    const anet::TensorDict input{{"obs", torch::ones({2, 2})}};
    for (uint64_t clock = 0; clock < 3; ++clock) {
        const anet::nn::NetworkForwardCallInfo info({.clock=clock});
        CHECK(torch::equal(execution->Forward(input, info).At("features"), torch::full({2, 2}, 3.0f)));
        CHECK(torch::equal(independent->Forward(input, info).At("features"), torch::full({2, 2}, 3.0f)));
        CHECK(torch::equal(execution->Forward(input, info).At("features"), torch::full({2, 2}, 3.0f)));
    }
    CHECK(*preparations == 2);
}

TEST_CASE("Prepared Noisy forward samples once at the supplied clock", "[nn][noisynet][prepared][sample]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 3);
    data.Set("net.block.[Linear].noisy.enabled", true);
    data.Set("net.block.[Linear].init.mode", "constant");
    data.Set("net.block.[Linear].init.constant_val", 0.125f);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    const anet::TensorSpecMap specs{{"obs", {.type=anet::SpaceType::Vector, .shape={4}, .dtype=torch::kFloat32}}};
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), specs, nullptr, 810);
    anet::ConfigData selected;
    selected.Set("noisy.mode", "sample");
    selected.Set("noisy.hold", "call");
    selected.Set("noisy.share", "batch");
    const anet::nn::NetworkForwardConfig config("selected", selected);
    auto execution = network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kTransientRows, 811);
    const anet::TensorDict input{{"obs", torch::ones({2, 4})}};
    const anet::nn::NetworkForwardCallInfo info({.clock=0});
    const auto first = execution->Forward(input, info).At("features");
    CHECK_FALSE(torch::equal(first, network->Forward(input).At("features")));
    CHECK(torch::equal(first, execution->Forward(input, info).At("features")));
    const anet::nn::NetworkForwardCallInfo next({.clock=1});
    CHECK_FALSE(torch::equal(first, execution->Forward(input, next).At("features")));
}

TEST_CASE("NN prepared Head composes configured and ordinary children",
    "[nn][noisynet][prepared-common]")
{
    class ScalingModule final : public anet::nn::NetworkModule {
    public:
        explicit ScalingModule(float initial)
            : weight(register_parameter("weight", torch::tensor(initial))) {}
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
        { return input * weight; }
        std::unique_ptr<anet::nn::NetworkModuleExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig& config, anet::nn::NetworkForwardClock) override
        {
            if (config.IsDefault()) return nullptr;
            ++interpretations;
            return std::make_unique<Execution>(*this, config.GetConfigData().Get<float>("independent.scale"));
        }
    public:
        torch::Tensor weight;
        int interpretations = 0;
    private:
        class Execution final : public anet::nn::NetworkModuleExecutor {
        public:
            Execution(ScalingModule& owner, float scale) : owner_(owner), scale_(scale) {}
            torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
            { return owner_.Forward(std::move(input), context) * scale_; }
        private:
            ScalingModule& owner_;
            const float scale_;
        };
    };
    class OrdinaryModule final : public anet::nn::NetworkModule {
    public:
        OrdinaryModule() : weight(register_parameter("weight", torch::tensor(3.0f))) {}
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
        { return input * weight; }
    public:
        torch::Tensor weight;
    };
    class SumHead final : public anet::nn::NetworkHead {
    public:
        SumHead()
            : configured(register_module("configured", std::make_shared<ScalingModule>(2.0f))),
              ordinary(register_module("ordinary", std::make_shared<OrdinaryModule>())) {}

        anet::TensorDict Combine(const anet::TensorDict& input,
            const anet::nn::NetworkForwardContext& context,
            anet::nn::NetworkModuleExecutor& first, anet::nn::NetworkModuleExecutor& second)
        {
            // 子の準備済み処理と本体を同じ計算経路へ渡し、Head固有の合成だけを行う。
            return {{"output", first.Forward(input.At("input"), context)
                + second.Forward(input.At("input"), context)}};
        }

        anet::TensorDict Forward(const anet::TensorDict& input,
            const anet::nn::NetworkForwardContext& context) override
        { return Combine(input, context, *configured, *ordinary); }
        std::unique_ptr<anet::nn::NetworkHeadExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig& config, anet::nn::NetworkForwardClock clock) override
        {
            return anet::nn::MakePreparedHeadExecutor<SumHead, &SumHead::Combine>(*this,
                std::array<anet::nn::NetworkModule*, 2>{configured.get(), ordinary.get()}, config, clock);
        }
    public:
        const std::shared_ptr<ScalingModule> configured;
        const std::shared_ptr<OrdinaryModule> ordinary;
    };
    SumHead head;
    anet::ConfigData data;
    data.Set("independent.scale", 5.0f);
    const anet::nn::NetworkForwardConfig config("custom", data);
    auto prepared = head.CreateExecutor(config, anet::nn::NetworkForwardClock::kTransientRows);
    REQUIRE(prepared);
    const auto context = anet::nn::NetworkForwardContext::GetDefault();
    const auto input = torch::tensor({1.0f, 2.0f}, torch::requires_grad());
    // 設定元の変更後も準備済み値を使い、通常の子だけは本体へfallbackする。
    data.Set("independent.scale", 99.0f);
    for (int repeat = 0; repeat < 3; ++repeat) {
        CHECK(torch::equal(prepared->Forward({{"input", input}}, context).At("output"), input * 13.0f));
    }
    CHECK(head.configured->interpretations == 1);
    // 同じ計算本体を通した出力と、入力・両子のparameterの勾配を確認する。
    prepared->Forward({{"input", input}}, context).At("output").sum().backward();
    CHECK(torch::equal(input.grad(), torch::full({2}, 13.0f)));
    CHECK(head.configured->weight.grad().item<float>() == 15.0f);
    CHECK(head.ordinary->weight.grad().item<float>() == 3.0f);
    // 全子が既定なら準備済みHeadを作らず、本体への直接経路を残す。
    CHECK_FALSE(head.CreateExecutor(anet::nn::NetworkForwardConfig::GetDefault(),
        anet::nn::NetworkForwardClock::kTransientRows));
    CHECK(torch::equal(head.Forward({{"input", input}}, context).At("output"), input * 5.0f));
    CHECK(head.configured->interpretations == 1);
}

TEST_CASE("Requested outputs execute shared dependencies once without unrelated branches", "[nn][rfd0235][body_outputs]")
{
    class CountingBlock final : public anet::nn::NetworkModule {
    public:
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override
        {
            ++calls;
            return input * 2;
        }
    public:
        int calls = 0;
    };
    constexpr char kStem[] = "stem";
    constexpr char kTail[] = "tail";
    constexpr char kOther[] = "other";
    auto stem = std::make_shared<CountingBlock>();
    auto tail = std::make_shared<CountingBlock>();
    auto other = std::make_shared<CountingBlock>();
    const auto make = [](const char* name, const char* source, bool from_input, const auto& module) {
        auto block = std::make_shared<anet::nn::NetworkBlock>(name, module);
        auto structure = std::make_shared<anet::nn::NetworkStruct>(std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{block});
        return std::make_shared<anet::nn::NetworkBranch>(name,
            anet::nn::NetworkBindTerms{{{.key = source, .from_input = from_input}}}, 1, structure);
    };
    const anet::TensorSpecMap specs{{kObservationKey, {.type = anet::SpaceType::Vector, .shape = {2}}}};
    constexpr char kValid[] = "valid";
    constexpr char kMask[] = "mask";
    auto branch = make(kTail, kStem, false, tail);
    branch->mask_source = anet::nn::TokenMaskSource{.key = kValid};
    anet::nn::NetworkBody body({make(kStem, kObservationKey, true, stem), branch,
        make(kOther, kObservationKey, true, other)}, specs, {}, {{kTail, kTail}, {kStem, kStem}, {kOther, kOther},
            {kMask, std::string(kTail) + anet::nn::kTokenMaskSuffix}});
    const auto valid = torch::ones({2, 2}, torch::kBool);
    const anet::TensorDict obs{{kObservationKey, torch::ones({2, 2})}, {kValid, valid}};
    const bool mask_only = GENERATE(false, true);
    std::vector<std::string> keys{kMask};
    if (!mask_only) keys.insert(keys.end(), {kTail, kStem});
    const auto outputs = body.ForwardOutputs(obs, keys);
    REQUIRE(outputs.size() == keys.size());
    CHECK(outputs.At(kMask).equal(valid));
    if (!mask_only) {
        CHECK(outputs.At(kTail).equal(torch::full({2, 2}, 4.f)));
        CHECK(outputs.At(kStem).equal(torch::full({2, 2}, 2.f)));
    }
    CHECK(stem->calls == 1);
    CHECK(tail->calls == 1);
    CHECK(other->calls == 0);
    CHECK_THROWS_WITH(body.ForwardOutputs(obs, {kObservationKey}), Catch::Matchers::ContainsSubstring(kObservationKey));
}

TEST_CASE("Default execution bypasses concrete preparation", "[nn][noisynet][simplify_default]")
{
    class CountingModule final : public anet::nn::NetworkModule {
    public:
        int preparations = 0;
    public:
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext&) override { return input * 2; }
        std::unique_ptr<anet::nn::NetworkModuleExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig&, anet::nn::NetworkForwardClock) override
        { ++preparations; return nullptr; }
    };
    class CountingHead final : public anet::nn::NetworkHead {
    public:
        int preparations = 0;
    public:
        anet::TensorDict Forward(const anet::TensorDict& input, const anet::nn::NetworkForwardContext&) override
        { return {{"result", input.At("features") * 3}}; }
        std::unique_ptr<anet::nn::NetworkHeadExecutor> CreateExecutor(
            const anet::nn::NetworkForwardConfig&, anet::nn::NetworkForwardClock) override
        { ++preparations; return nullptr; }
    };
    auto module = std::make_shared<CountingModule>();
    auto head = std::make_shared<CountingHead>();
    auto block = std::make_shared<anet::nn::NetworkBlock>("count", module);
    auto structure = std::make_shared<anet::nn::NetworkStruct>(std::vector<std::shared_ptr<anet::nn::NetworkBlock>>{block});
    auto branch = std::make_shared<anet::nn::NetworkBranch>("feature", anet::nn::NetworkBindTerms{{{ .key = kObservationKey, .from_input = true }}}, 1, structure);
    const anet::TensorSpecMap specs{{"obs", {.type=anet::SpaceType::Vector, .shape={2}, .dtype=torch::kFloat32}}};
    anet::nn::NetworkConfig config;
    config.output_keys["features"] = "feature";
    auto body = std::make_shared<anet::nn::NetworkBody>(std::vector<std::shared_ptr<anet::nn::NetworkBranch>>{branch}, specs,
        std::vector<std::string>{}, config.output_keys);
    auto network = std::make_shared<anet::nn::Network>(config, specs, nullptr, body, head);
    auto execution = network->CreateForwardExecutor(anet::nn::NetworkForwardConfig::GetDefault(),
        anet::nn::NetworkForwardClock::kTransientRows, 0);
    CHECK(module->preparations == 0);
    CHECK(head->preparations == 0);
    auto independent = MakeDefaultExecutor(network);
    CHECK(module->preparations == 0);
    CHECK(head->preparations == 0);
    const auto input = torch::ones({2, 2}, torch::requires_grad());
    const anet::TensorDict observations{{"obs", input}};
    const anet::nn::NetworkForwardCallInfo info({.clock=7});
    const auto actual = execution->Forward(observations, info).At("result");
    CHECK(torch::equal(actual, network->Forward(observations).At("result")));
    CHECK(torch::equal(actual, independent->Forward(observations, info).At("result")));
    actual.sum().backward();
    CHECK(torch::equal(input.grad(), torch::full({2, 2}, 6.0f)));
}


// ======================================================
// Forward の観測と Perception
// ======================================================

TEST_CASE("Forward capture enforces requested unique keys and preserves write order", "[nn][capture][rfd0093]")
{
    anet::ForwardCapture capture({ "X/", "branch" });
    const auto value = torch::ones({ 2 });
    CHECK(capture.Wants("X/z"));
    CHECK_FALSE(capture.Wants("X"));
    CHECK_FALSE(capture.Wants("XY/z"));
    CHECK_THROWS_WITH(capture.Add("X", value), Catch::Matchers::ContainsSubstring("unrequested"));
    capture.Add("X/z", value);
    capture.Add("X/a", value + 1);
    CHECK_THROWS_WITH(capture.Add("X/z", value), Catch::Matchers::ContainsSubstring("duplicate"));
    REQUIRE(capture.Unfulfilled() == std::vector<std::string>{ "branch" });
    capture.Add("branch", value);
    CHECK(capture.Unfulfilled().empty());
    const auto all = capture.GetAll("X/");
    REQUIRE(all.size() == 2);
    CHECK(all[0].first == "X/z");
    CHECK(all[1].first == "X/a");
    CHECK(torch::equal(capture.Get("X/a"), value + 1));
    CHECK_FALSE(capture.Get("missing").defined());
    capture.Reset();
    CHECK_FALSE(capture.Get("branch").defined());
    CHECK(capture.GetAll("").empty());
    CHECK(capture.Wants("branch"));
    CHECK(capture.Unfulfilled().size() == 2);
}

TEST_CASE("StackMerge requires batch, stack, channel, height and width", "[nn][perception]")
{
    EnsureNNInitialized();
    const auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory(kStackMergeType)
        ->CreateModule(anet::ConfigData{}, anet::nn::ModuleContext{});
    const auto context = anet::nn::NetworkForwardContext::GetDefault();
    const auto input = torch::arange(48, torch::kFloat32).reshape({ 2, 2, 3, 2, 2 });
    CHECK(torch::equal(module->Forward(input, context), input.reshape({ 2, 6, 2, 2 })));
    CHECK_THROWS_WITH(module->Forward(input.reshape({ 2, 6, 2, 2 }), context),
        Catch::Matchers::ContainsSubstring(kStackMergeType));
}


// ======================================================
// 埋め込みと token のマスク
// ======================================================

constexpr char kRfd0227Valid[] = "valid";
constexpr char kRfd0227Ids[] = "ids";
constexpr char kRfd0227Items[] = "items";
constexpr char kRfd0227Encoder[] = "TransformerEncoder";
constexpr char kRfd0227Embedding[] = "Embedding";
constexpr char kRfd0227MeanPool[] = "GAP1D";
constexpr char kRfd0227Append[] = "ClsAppend";
constexpr char kRfd0227ItemsMask[] = "items/token_mask";
constexpr char kRfd0227Lookup[] = "Lookup";
constexpr char kRfd0227RawIds[] = "ids(raw)";
constexpr char kRfd0227RawValid[] = "valid(raw)";
constexpr char kRfd0227LookupEncoderPool[] = "Lookup > TransformerEncoder > GAP1D";
constexpr char kRfd0227Flatten[] = "Flatten";
constexpr char kRfd0227MaskOption[] = "token_mask_key";
constexpr char kRfd0227Second[] = "second";
constexpr char kRfd0227Tokens[] = "tokens";
constexpr char kRfd0227Other[] = "other";
constexpr char kRfd0227Mean[] = "mean";
constexpr char kRfd0227Override[] = "B";
constexpr char kRfd0227Encoded[] = "encoded";
constexpr char kRfd0227Extract[] = "ClsExtract";
constexpr char kRfd0227Mask[] = "mask";
constexpr char kRfd0227Source[] = "z";
constexpr char kRfd0227Branches[] = "branches";
constexpr char kRfd0227Later[] = "later";
constexpr char kRfd0227TokensMask[] = "tokens/token_mask";
constexpr char kRfd0227ItemCls[] = "item_cls";
constexpr char kRfd0227ItemMean[] = "item_mean";
constexpr char kRfd0227Cls[] = "cls";
constexpr char kRfd0227Copy[] = "copy";
constexpr char kRfd0227Blocks[] = "blocks";
constexpr char kRfd0227Config[] = "config";
constexpr char kRfd0227Reshape[] = "Reshape";

TEST_CASE("Embedding matches the discrete linear projection", "[nn][rfd0227][embedding]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.branch.[encoded].bind", kRfd0227RawIds);
    data.Set("net.branch.[encoded].structure", kRfd0227Lookup);
    data.Set("net.block.[Lookup].type", kRfd0227Embedding);
    data.Set("net.block.[Lookup].embed.dim", "4");
    data.Set("net.block.[Lookup].embed.num_classes", "7");
    data.Set("net.body.output.[features]", kRfd0227Encoded);
    anet::TensorSpec spec{ .shape = {5}, .dtype = torch::kLong, .num_classes = 7, .min_values = {-1} };
    auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        {{kRfd0227Ids, spec}}, nullptr, 0, torch::kCPU);
    torch::nn::Linear linear(torch::nn::LinearOptions(7, 4).bias(false));
    REQUIRE(net->parameters().size() == 1);
    auto weight = net->parameters().front();
    {
        torch::NoGradGuard guard;
        weight.copy_(linear->weight.t());
    }
    const auto ids = torch::arange(15, torch::kLong).remainder(8).reshape({3, 5}) - 1;
    const auto project = [&](const torch::Tensor& x) {
        return linear->forward(torch::one_hot(x.clamp_min(0), 7).to(torch::kFloat32)
            .masked_fill(x.eq(-1).unsqueeze(-1), 0));
    };
    auto actual = net->Forward({{kRfd0227Ids, ids}}).At(kFeaturesOutput);
    auto expected = project(ids);
    CHECK(torch::equal(actual, expected));
    CHECK(actual[0][0].equal(torch::zeros({4})));
    auto coeff = torch::arange(actual.numel(), torch::kFloat32).reshape_as(actual);
    (actual * coeff).sum().backward();
    (expected * coeff).sum().backward();
    CHECK(weight.grad().equal(linear->weight.grad().t()));
    auto stacked = ids.unsqueeze(0).repeat({2, 1, 1});
    CHECK(net->Forward({{kRfd0227Ids, stacked}}).At(kFeaturesOutput).equal(project(stacked)));
}


TEST_CASE("Embedding resolves its table from input declarations", "[nn][rfd0227][embedding]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.branch.[encoded].bind", kRfd0227RawIds);
    data.Set("net.branch.[encoded].structure", kRfd0227Lookup);
    data.Set("net.block.[Lookup].type", kRfd0227Embedding);
    data.Set("net.body.output.[features]", kRfd0227Encoded);
    anet::TensorSpec spec{ .shape = {5}, .dtype = torch::kLong, .num_classes = 7, .min_values = {-1} };
    anet::TensorSpecMap specs{{kRfd0227Ids, spec}};
    const auto build = [&] {
        return anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), specs, nullptr, 0, torch::kCPU);
    };
    constexpr char kRows[] = "net.block.[Lookup].embed.num_classes";
    constexpr char kDim[] = "net.block.[Lookup].embed.dim";
    data.Set(kDim, "4");
    REQUIRE(build()->parameters().front().size(0) == 7);
    SECTION("explicit capacity never expands the declared domain") {
        data.Set(kRows, "9");
        auto net = build();
        CHECK(net->parameters().front().size(0) == 9);
        const auto run = [&](int64_t value) {
            return net->Forward({{kRfd0227Ids, torch::full({1,5}, value, torch::kLong)}});
        };
        CHECK_NOTHROW(run(-1));
        CHECK_NOTHROW(run(6));
        for (int rows : {9, 7}) {
            data.Set(kRows, rows);
            net = build();
            for (int index : {7, -2}) {
                CAPTURE(rows, index);
                CHECK_THROWS_WITH(run(index), Catch::Matchers::ContainsSubstring(kRfd0227Lookup)
                    && Catch::Matchers::ContainsSubstring("index=" + std::to_string(index))
                    && Catch::Matchers::ContainsSubstring("[-1, 6]"));
            }
        }
        data.Set(kRows, "5");
        CHECK_THROWS_WITH(build(), Catch::Matchers::ContainsSubstring(kRfd0227Ids) && Catch::Matchers::ContainsSubstring("5")
            && Catch::Matchers::ContainsSubstring("7"));
    }
    SECTION("multiple keys") {
        specs[kRfd0227Other] = spec;
        data.Set("net.branch.[encoded].bind", "ids(raw),other(raw)");
        CHECK(build()->parameters().front().size(0) == 7);
        specs.at(kRfd0227Other).num_classes = 9;
        CHECK_THROWS(build());
        data.Set(kRows, "9");
        auto mixed = build();
        CHECK(mixed->parameters().front().size(0) == 9);
        auto eight = torch::full({1,5}, 8, torch::kLong);
        CHECK_NOTHROW(mixed->Forward({{kRfd0227Ids,eight},{kRfd0227Other,eight}}));
        CHECK_THROWS(mixed->Forward({{kRfd0227Ids,eight},{kRfd0227Other,eight+1}}));
        data.Set(kRows, "8");
        CHECK_THROWS(build());
    }
    SECTION("indirect input") {
        data.Set("net.branch.[source].bind", kRfd0227RawIds);
        data.Set("net.branch.[source].structure", "");
        data.Set("net.branch.[encoded].bind", "source");
        CHECK_THROWS(build());
        data.Set(kRows, "9");
        auto net = build();
        CHECK_NOTHROW(net->Forward({{kRfd0227Ids, torch::tensor({{-1,8}}, torch::kLong)}}));
        CHECK_THROWS(net->Forward({{kRfd0227Ids, torch::tensor({{9}}, torch::kLong)}}));
    }
    SECTION("invalid declarations") {
        specs.at(kRfd0227Ids).dtype = torch::kFloat32;
        CHECK_THROWS(build());
        specs.at(kRfd0227Ids).dtype = torch::kBool;
        CHECK_THROWS(build());
        specs.at(kRfd0227Ids) = spec;
        specs.at(kRfd0227Ids).shape = {2,3,5};
        CHECK_THROWS(build());
        specs.at(kRfd0227Ids) = spec;
        specs.at(kRfd0227Ids).min_values.clear();
        auto net = build();
        CHECK_THROWS(net->Forward({{kRfd0227Ids, torch::full({1,5}, -1, torch::kLong)}}));
        data.Set("net.branch.[encoded].bind", kRfd0227Ids);
        CHECK_THROWS_WITH(build(), Catch::Matchers::ContainsSubstring("(raw)"));
    }
    SECTION("invalid options") {
        data.Set(kDim, "0");
        CHECK_THROWS(build());
        data.Set(kDim, "4");
        data.Set(kRows, "0");
        CHECK_THROWS(build());
        data.Set(kRows, "7");
        data.Set("net.block.[Lookup].weight_norm.mode", "none");
        CHECK_THROWS(build());
    }
}


TEST_CASE("Embedding initializes as a transposed bias-free Linear", "[nn][rfd0227][embedding]")
{
    EnsureNNInitialized();
    for (const std::string mode : {"", "default", "xavier", "he", "orthogonal", "constant", "trunc_normal", "variance_scaling"}) {
        CAPTURE(mode);
        const auto weight = [&](bool lookup) {
            anet::ConfigData data;
            data.Set("net.branch.[encoded].bind", lookup ? kRfd0227RawIds : kRfd0227Ids);
            data.Set("net.branch.[encoded].structure", "Projection");
            data.Set("net.block.[Projection].type", lookup ? kRfd0227Embedding : kLinearType);
            data.Set(lookup ? "net.block.[Projection].embed.dim" : "net.block.[Projection].linear.out_features", "8");
            if (!lookup) data.Set("net.block.[Projection].linear.bias", "false");
            if (!mode.empty()) data.Set("net.block.[Projection].init.mode", mode);
            data.Set("net.body.output.[features]", kRfd0227Encoded);
            anet::TensorSpec spec{ .shape = {5}, .dtype = torch::kLong, .num_classes = 37 };
            torch::manual_seed(42);
            auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
                {{kRfd0227Ids, spec}}, nullptr, 0, torch::kCPU);
            return net->parameters().front();
        };
        CHECK(weight(true).equal(weight(false).t()));
    }
}


static anet::ConfigData MakeTokenConfig(const std::string& structure, bool masked = true)
{
    anet::ConfigData data;
    data.Set("net.branch.[items].bind", kObservationKey);
    data.Set("net.branch.[items].structure", structure);
    if (masked) data.Set("net.branch.[items].token_mask_key", kRfd0227Valid);
    for (const std::string name : std::initializer_list<const char*>{kRfd0227MeanPool, kRfd0227Flatten, kRfd0227Append, kRfd0227Extract, kLinearType, kRfd0227Encoder}) {
        data.Set("net.block.[" + name + "].type", name);
    }
    data.Set("net.block.[Linear].linear.out_features", 8);
    data.Set("net.block.[TransformerEncoder].tf.d_model", 8);
    data.Set("net.block.[TransformerEncoder].tf.nhead", 2);
    data.Set("net.block.[TransformerEncoder].tf.num_layers", 2);
    data.Set("net.block.[TransformerEncoder].tf.dim_feedforward", 16);
    data.Set("net.body.output.[features]", kRfd0227Items);
    return data;
}

static auto BuildTokenNetwork(const anet::ConfigData& data, int64_t length = 6, int64_t width = 8)
{
    anet::TensorSpecMap specs{
        {kObservationKey, anet::TensorSpec{ .shape = {length, width} }},
        {kRfd0227Valid, anet::TensorSpec{ .shape = {length}, .dtype = torch::kBool }}
    };
    torch::manual_seed(227);
    auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), specs, nullptr, 227, torch::kCPU);
    net->eval();
    return net;
}

static constexpr char kSliceType[] = "Slice";
static constexpr char kPermuteType[] = "Permute";
static constexpr char kSliceBlock[] = "net.block.[Cut].";
static constexpr char kCut[] = "Cut";
static constexpr char kCutPool[] = "Cut > GAP1D";
static constexpr char kSwapOrder[] = "0 2 1";

static anet::ConfigData MakeSliceConfig(const std::string& structure = kCut, bool masked = false)
{
    auto data = MakeTokenConfig(structure, masked);
    const std::string prefix = kSliceBlock;
    data.Set(prefix + "type", kSliceType);
    data.Set(prefix + "slice.dim", 1);
    data.Set(prefix + "slice.start", 4);
    data.Set(prefix + "slice.length", 8);
    return data;
}

static torch::Tensor MakeSliceInput()
{
    auto idx = torch::arange(2 * 32 * 64, torch::kLong);
    return (idx / 2048.0).floor().mul(10000).add((idx % 2048 / 64.0).floor() * 100)
        .add(idx % 64).reshape({2,32,64}).to(torch::kFloat32);
}

TEST_CASE("Slice selects the requested tokens", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    auto x = MakeSliceInput();
    auto net = BuildTokenNetwork(MakeSliceConfig(), 32, 64);
    CHECK(net->Forward({{kObservationKey,x}}).At(kFeaturesOutput).equal(x.slice(1,4,12)));
}

TEST_CASE("Slice transforms branch masks and local replacements", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    auto mask = torch::zeros({2,32}, torch::kBool);
    for (int i : {4,7,11}) mask.select(1,i).fill_(true);
    auto x = MakeSliceInput();
    auto data = MakeSliceConfig(kCut, true);
    data.Set("net.body.output.[mask]", kRfd0227ItemsMask);
    auto net = BuildTokenNetwork(data,32,64);
    const anet::TensorDict obs{{kObservationKey, x}, {kRfd0227Valid, mask}};
    const auto reference = net->Forward(obs);
    CHECK(reference.At(kRfd0227Mask).equal(mask.slice(1,4,12)));
    const auto single = net->ForwardOutputs(obs, {kRfd0227Mask});
    REQUIRE(single.size() == 1);
    CHECK(single.At(kRfd0227Mask).equal(reference.At(kRfd0227Mask)));
    const auto both = net->ForwardOutputs(obs, {kFeaturesOutput, kRfd0227Mask});
    REQUIRE(both.size() == 2);
    CHECK(both.At(kFeaturesOutput).equal(reference.At(kFeaturesOutput)));
    CHECK(both.At(kRfd0227Mask).equal(reference.At(kRfd0227Mask)));
    auto local = MakeSliceConfig(kCutPool);
    local.Set("net.block.[GAP1D].token_mask_key", kRfd0227Valid);
    auto pool = BuildTokenNetwork(local,32,64);
    CHECK(pool->Forward({{kObservationKey,x},{kRfd0227Valid,mask}}).At(kFeaturesOutput)
        .equal((x.select(1,4) + x.select(1,7) + x.select(1,11)) / 3));
}

static constexpr char kPart[] = "part";
static constexpr char kWhole[] = "whole";
static constexpr char kPortion[] = "portion";
static constexpr char kFull[] = "full";
static constexpr char kSliceDim[] = "net.block.[Cut].slice.dim";
static constexpr char kSliceStart[] = "net.block.[Cut].slice.start";
static constexpr char kSliceLength[] = "net.block.[Cut].slice.length";

TEST_CASE("A slice leaves the shared encoding intact in either branch order", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    class SliceHeadFactory final : public anet::nn::NetworkHeadFactory {
    public:
        std::shared_ptr<anet::nn::NetworkHead> CreateHead(const anet::TensorDict& features) const override
        {
            CHECK(features.At(kPortion).equal(torch::zeros({1,8,64})));
            CHECK(features.At(kWhole).equal(torch::zeros({1,32,64})));
            return std::make_shared<DotTestHead>();
        }
    };
    anet::ConfigData data;
    data.Set("net.block.[Cut].type", kSliceType);
    data.Set(kSliceDim,1);
    data.Set(kSliceStart,4);
    data.Set(kSliceLength,8);
    data.Set("net.branch.[encoded].bind", kObservationKey);
    data.Set("net.branch.[encoded].structure", "");
    data.Set("net.branch.[part].bind", kRfd0227Encoded);
    data.Set("net.branch.[part].structure", kCut);
    data.Set("net.branch.[full].bind", kRfd0227Encoded);
    data.Set("net.branch.[full].structure", "");
    data.Set("net.body.output.[portion]", kPart);
    data.Set("net.body.output.[whole]", kRfd0227Encoded);
    data.Set("net.body.output.[full]", kFull);
    anet::TensorSpecMap specs{{kObservationKey,anet::TensorSpec{.shape={32,64}}}};
    anet::nn::NetworkConfig config(data);
    auto net = anet::nn::NetworkBuilder::BuildNetwork(config,specs,std::make_shared<SliceHeadFactory>(),233,torch::kCPU);
    auto x = MakeSliceInput();
    anet::TensorDict input{{kObservationKey,x.clone()}};
    const anet::nn::NetworkForwardCallInfo info({.clock=0});
    for (auto out : {net->Forward(input), MakeDefaultExecutor(net)->Forward(input,info)}) {
        CHECK(out.At(kPortion).equal(x.slice(1,4,12)));
        CHECK(out.At(kWhole).equal(x));
        CHECK(out.At(kFull).equal(x));
    }
    auto body = anet::nn::NetworkBodyBuilder::Build(config,specs,MakeTestModuleRandomSource());
    std::map<std::string,std::shared_ptr<anet::nn::NetworkBranch>> branches;
    for (auto& branch : body->GetBranches()) branches.emplace(branch->GetName(),branch);
    for (bool first : {true,false}) {
        anet::TensorDict fresh{{kObservationKey,x.clone()}}, outputs;
        for (const char* name : {static_cast<const char*>(kRfd0227Encoded), first ? kPart : kFull, first ? kFull : kPart}) {
            branches.at(name)->Execute(fresh,outputs,anet::nn::NetworkForwardContext::GetDefault());
        }
        CHECK(outputs.At(kPart).equal(x.slice(1,4,12)));
        CHECK(outputs.At(kFull).equal(x));
        CHECK(outputs.At(kRfd0227Encoded).equal(x));
    }
}

TEST_CASE("Slice preserves empty axes, gradients and layout", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    auto x = MakeSliceInput();
    const auto run = [&](const anet::ConfigData& data) {
        return BuildTokenNetwork(data,32,64)->Forward({{kObservationKey,x}}).At(kFeaturesOutput);
    };
    for (int axis : {1,-2}) {
        for (auto [start,length] : std::vector<std::pair<int,int>>{{0,1},{24,8},{0,32},{4,0},{32,0}}) {
            auto data = MakeSliceConfig();
            data.Set(kSliceDim,axis);
            data.Set(kSliceStart,start);
            data.Set(kSliceLength,length);
            CHECK(run(data).equal(x.slice(1,start,start+length)));
        }
    }
    auto empty = MakeSliceConfig("Cut > Cut");
    empty.Set(kSliceStart,0);
    empty.Set(kSliceLength,0);
    CHECK(run(empty).equal(x.slice(1,0,0)));
    empty.Set("net.branch.[items].structure","Cut > ClsExtract");
    CHECK_THROWS(BuildTokenNetwork(empty,32,64));

    auto layout = MakeSliceConfig("Swap > Cut > Swap > Pack");
    layout.Set("net.block.[Swap].type",kPermuteType);
    layout.Set("net.block.[Swap].permute.dims",kSwapOrder);
    layout.Set(kSliceDim,-1);
    layout.Set("net.block.[Pack].type",kRfd0227Reshape);
    layout.Set("net.block.[Pack].reshape.dims","512");
    CHECK(run(layout).equal(x.slice(1,4,12).flatten(1)));
    auto join = MakeSliceConfig();
    join.Set(kSliceLength,28);
    join.Set("net.block.[First].type",kSliceType);
    join.Set("net.block.[First].slice.dim",1);
    join.Set("net.block.[First].slice.start",0);
    join.Set("net.block.[First].slice.length",4);
    join.Set("net.branch.[first].bind",kObservationKey);
    join.Set("net.branch.[first].structure","First");
    join.Set("net.branch.[join].bind","first,items");
    join.Set("net.branch.[join].bind_concat_dim",1);
    join.Set("net.branch.[join].structure","");
    join.Set("net.body.output.[features]","join");
    CHECK(run(join).equal(x));

    for (auto [length,whole] : std::vector<std::pair<int,bool>>{{8,false},{8,true},{0,false}}) {
        x = MakeSliceInput().requires_grad_(true);
        auto data = MakeSliceConfig();
        data.Set(kSliceLength,length);
        data.Set("net.body.output.[whole]",kObservationKey);
        auto out = BuildTokenNetwork(data,32,64)->Forward({{kObservationKey,x}});
        auto loss = out.At(kFeaturesOutput).sum();
        if (whole) loss = loss + out.At(kWhole).sum();
        loss.backward();
        auto expected = torch::full_like(x,whole ? 1 : 0);
        expected.slice(1,4,4+length).add_(1);
        CHECK(x.grad().isfinite().all().item<bool>());
        CHECK(x.grad().allclose(expected,1e-5,1e-6));
    }
}

TEST_CASE("Slice rejects invalid integers, axes and ranges at construction", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    const auto reject = [](const anet::ConfigData& data, const std::string& key, const std::string& reason) {
        using Catch::Matchers::ContainsSubstring;
        CHECK_THROWS_WITH(BuildTokenNetwork(data,32,64),
            ContainsSubstring(key) && ContainsSubstring(kRfd0227Items) && ContainsSubstring(reason));
    };
    for (std::string key : {kSliceDim,kSliceStart,kSliceLength}) {
        auto missing = MakeTokenConfig(kCut,false);
        missing.Set("net.block.[Cut].type",kSliceType);
        for (std::string field : {kSliceDim,kSliceStart,kSliceLength}) {
            if (field != key) missing.Set(field,1);
        }
        reject(missing,key,"<missing>");
        for (auto value : {"","1.0","1.5","2a","1,2","+-1","9223372036854775808","-9223372036854775809"}) {
            auto data = MakeSliceConfig();
            data.Set(key,value);
            reject(data,key,"'" + std::string(value) + "'");
        }
    }
    for (int axis : {0,-3,3,-4}) {
        auto data = MakeSliceConfig();
        data.Set(kSliceDim,axis);
        reject(data,kSliceDim,"non-batch");
    }
    constexpr char kExpectedAxisSize[] = "axis size=32";
    for (int start : {-1,33,25}) {
        auto data = MakeSliceConfig();
        data.Set(kSliceStart,start);
        reject(data,kSliceStart,kExpectedAxisSize);
    }
    for (auto length : {"-1","9223372036854775807"}) {
        auto data = MakeSliceConfig();
        data.Set(kSliceStart,1);
        data.Set(kSliceLength,length);
        reject(data,kSliceLength,kExpectedAxisSize);
    }
    auto net = BuildTokenNetwork(MakeSliceConfig(),32,64);
    CHECK_THROWS_WITH(net->Forward({{kObservationKey,torch::zeros({2,10,64})}}),
        Catch::Matchers::ContainsSubstring("axis size=10"));
}

static constexpr char kMaskProbe[] = "SliceMaskProbe";
static constexpr char kLocalProbe[] = "net.block.[Local].token_mask_key";
static constexpr char kSwapDims[] = "net.block.[Swap].permute.dims";

static void RegisterSliceMaskProbe()
{
    class Probe final : public anet::nn::NetworkModule {
    public:
        anet::nn::TokenMaskRule GetTokenMaskHandling() const override { return anet::nn::TokenMaskHandling::kApply; }
        torch::Tensor Forward(torch::Tensor input, const anet::nn::NetworkForwardContext& context) override
        {
            return torch::cat({input,context.GetTokenMask().unsqueeze(-1).to(input.options())},2);
        }
    };

    class Factory final : public anet::nn::NetworkModuleFactory {
    public:
        std::shared_ptr<anet::nn::NetworkModule> CreateModule(const anet::ConfigData&, const anet::nn::ModuleContext&) const override
        {
            return std::make_shared<Probe>();
        }
    };
    anet::nn::RegisterNetworkModuleFactory<Factory>(kMaskProbe);
}

TEST_CASE("Local masks replay slice and prepend in order until pooling", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    RegisterSliceMaskProbe();
    auto valid = torch::zeros({2,32},torch::kBool);
    valid.select(1,1).fill_(true);
    valid.select(1,4).fill_(true);
    anet::TensorSpecMap specs{{kObservationKey,anet::TensorSpec{.shape={32,8}}},
        {kRfd0227Valid,anet::TensorSpec{.shape={32},.dtype=torch::kBool}},
        {kRfd0227Other,anet::TensorSpec{.shape={32},.dtype=torch::kBool}}};
    anet::TensorDict input{{kObservationKey,torch::zeros({2,32,8})},{kRfd0227Valid,valid},{kRfd0227Other,valid.logical_not()}};
    for (bool prepend : {true,false}) {
        auto expected = (prepend ? torch::tensor({0.f,1.f}) : torch::tensor({1.f,0.f,1.f,0.f,0.f})).repeat({2,1});
        auto other = 1 - expected;
        if (!prepend) other.select(1,0).fill_(1);
        for (bool branch : {true,false}) {
            std::string structure = prepend ? "ClsAppend > Cut > Again" : "Cut > ClsAppend";
            structure += branch ? " > Local > Original" : " > Local";
            auto data = MakeSliceConfig(structure,branch);
            data.Set(kSliceStart,0);
            data.Set(kSliceLength,4);
            data.Set("net.block.[Again].type",kSliceType);
            data.Set("net.block.[Again].slice.dim",1);
            data.Set("net.block.[Again].slice.start",1);
            data.Set("net.block.[Again].slice.length",2);
            data.Set("net.block.[Local].type",kMaskProbe);
            data.Set("net.block.[Original].type",kMaskProbe);
            data.Set(kLocalProbe,branch ? kRfd0227Other : kRfd0227Valid);
            auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),specs,nullptr,233,torch::kCPU);
            const anet::nn::NetworkForwardCallInfo info({.clock=0});
            for (auto out : {net->Forward(input),MakeDefaultExecutor(net)->Forward(input,info)}) {
                auto y = out.At(kFeaturesOutput);
                CHECK(y.select(2,-1).equal(expected));
                if (branch) CHECK(y.select(2,-2).equal(other));
            }
        }
    }
    auto reset = MakeSliceConfig("Cut > GAP1D > Restore > Local",true);
    reset.Set("net.block.[Restore].type",kRfd0227Reshape);
    reset.Set("net.block.[Restore].reshape.dims","4 2");
    reset.Set("net.block.[Local].type",kMaskProbe);
    reset.Set(kLocalProbe,kRfd0227Other);
    specs.at(kRfd0227Other).shape = {4};
    auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(reset),specs,nullptr,233,torch::kCPU);
    input.Set(kRfd0227Other,valid.slice(1,0,4));
    CHECK(net->Forward(input).At(kFeaturesOutput).select(2,-1).equal(valid.slice(1,0,4)));
}

TEST_CASE("Slice keeps mask axes fixed for IDs and split features", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    auto mask = torch::zeros({2,32},torch::kBool);
    for (int i : {4,7,11}) mask.select(1,i).fill_(true);
    for (bool ids : {true,false}) {
        auto x = ids ? torch::arange(64,torch::kLong).reshape({2,32}) : MakeSliceInput().reshape({2,32,8,8});
        anet::TensorSpecMap specs{{kObservationKey,anet::TensorSpec{.shape=x.sizes().slice(1).vec(),.dtype=x.scalar_type()}},
            {kRfd0227Valid,anet::TensorSpec{.shape={32},.dtype=torch::kBool}}};
        for (int axis : (ids ? std::vector<int>{1,-1} : std::vector<int>{1,-3,-1})) {
            for (int length : {0,4,8}) {
                const bool feature = !ids && axis == -1;
                auto data = MakeSliceConfig(kCut,true);
                if (ids) data.Set("net.branch.[items].bind","obs(raw)");
                data.Set(kSliceDim,axis);
                data.Set(kSliceLength,length);
                const int start = feature ? 0 : 4;
                data.Set(kSliceStart,start);
                data.Set("net.branch.[copy].bind",kRfd0227Items);
                data.Set("net.branch.[copy].structure","");
                data.Set("net.branch.[copy].token_mask_key",kRfd0227ItemsMask);
                data.Set("net.body.output.[mask]",kRfd0227ItemsMask);
                constexpr char kCopyMask[] = "copy/token_mask";
                data.Set("net.body.output.[copy]",kCopyMask);
                auto body = anet::nn::NetworkBodyBuilder::Build(anet::nn::NetworkConfig(data),specs,MakeTestModuleRandomSource());
                auto out = body->Forward({{kObservationKey,x},{kRfd0227Valid,mask}},anet::nn::NetworkForwardContext::GetDefault());
                CHECK(out.At(kFeaturesOutput).scalar_type() == x.scalar_type());
                CHECK(out.At(kFeaturesOutput).equal(x.slice(axis,start,start+length)));
                auto expected = feature ? mask : mask.slice(1,4,4+length);
                CHECK(out.At(kRfd0227Mask).scalar_type() == torch::kBool);
                CHECK(out.At(kRfd0227Mask).equal(expected));
                CHECK(out.At(kRfd0227Copy).equal(expected));
            }
        }
    }
}

TEST_CASE("Slice validates the pre-slice shape even for a later replacement", "[nn][rfd0233]")
{
    EnsureNNInitialized();
    using Catch::Matchers::ContainsSubstring;
    for (bool local : {true,false}) {
        // 切った後と同じ長さでも、入り口と一致しないマスクは使えない。
        auto short_mask = MakeSliceConfig(kCutPool,!local);
        if (local) short_mask.Set("net.block.[GAP1D].token_mask_key",kRfd0227Valid);
        anet::TensorSpecMap specs{{kObservationKey,anet::TensorSpec{.shape={32,64}}},
            {kRfd0227Valid,anet::TensorSpec{.shape={8},.dtype=torch::kBool}}};
        CHECK_THROWS_WITH(anet::nn::NetworkBuilder::BuildNetwork(
            anet::nn::NetworkConfig(short_mask),specs,nullptr,233,torch::kCPU),
            ContainsSubstring(kRfd0227Valid) && ContainsSubstring(kSliceDim)
            && ContainsSubstring("expected mask=[1, 32]") && ContainsSubstring("actual=[1, 8]"));

        auto data = MakeSliceConfig("Swap > Cut > GAP1D",!local);
        data.Set("net.block.[Swap].type",kPermuteType);
        if (local) data.Set("net.block.[GAP1D].token_mask_key", kRfd0227Valid);
        for (const char* dims : {static_cast<const char*>(kSwapOrder),"2 1 0"}) {
            data.Set(kSwapDims,dims);
            CHECK_THROWS_WITH(BuildTokenNetwork(data,32,64),
                ContainsSubstring(kRfd0227Valid) && ContainsSubstring(kSliceDim)
                && ContainsSubstring("expected mask=") && ContainsSubstring("actual="));
        }
        data.Set("net.branch.[items].structure","Swap > Swap > Cut");
        data.Set("net.body.output.[mask]",kRfd0227ItemsMask);
        if (local) {
            CHECK_THROWS(BuildTokenNetwork(data,32,64));
        } else {
            auto net = BuildTokenNetwork(data,32,64);
            auto mask = torch::rand({2,32}).gt(0.5);
            CHECK(net->Forward({{kObservationKey,MakeSliceInput()},{kRfd0227Valid,mask}}).At(kRfd0227Mask)
                .equal(mask.slice(1,4,12)));
        }
        data.Set("net.branch.[items].structure",kCutPool);
        CHECK_THROWS(BuildTokenNetwork(data,32,64));
    }
    auto invalid = MakeSliceConfig();
    invalid.Set("net.block.[Cut].token_mask_key",kRfd0227Valid);
    CHECK_THROWS_WITH(BuildTokenNetwork(invalid,32,64),ContainsSubstring("net.block.[Cut].token_mask_key"));
}

TEST_CASE("Pooling uses only valid tokens", "[nn][rfd0227][token_mask][pooling]")
{
    EnsureNNInitialized();
    auto x = torch::arange(24, torch::kFloat32).reshape({2,4,3});
    auto mask = torch::tensor({{1,1,1,0},{0,0,0,0}}).to(torch::kBool);
    const auto run = [&](const std::string& structure, bool masked = true) {
        auto net = BuildTokenNetwork(MakeTokenConfig(structure, masked), 4, 3);
        return net->Forward({{kObservationKey, x}, {kRfd0227Valid, mask}}).At(kFeaturesOutput);
    };
    auto mean = run(kRfd0227MeanPool);
    CHECK(mean[0].equal(x[0].narrow(0,0,3).mean(0)));
    CHECK(mean[1].equal(torch::zeros({3})));
    CHECK(run(kRfd0227Flatten).equal(x.masked_fill(mask.logical_not().unsqueeze(-1), 0).flatten(1)));
    CHECK(run(kRfd0227MeanPool, false).equal(x.mean(1)));
    CHECK(run(kRfd0227Flatten, false).equal(x.flatten(1)));
    CHECK(run("ClsAppend > GAP1D")[1].equal(run(kRfd0227Append)[1][0]));
    auto first = run(kRfd0227Extract);
    CHECK(first[0].equal(x[0][0]));
    CHECK(first[1].equal(torch::zeros({3})));
}


TEST_CASE("Standalone structures cannot resolve a block mask", "[nn][rfd0227]")
{
    EnsureNNInitialized();
    auto data = MakeTokenConfig(kRfd0227MeanPool, false);
    data.Set("net.block.[GAP1D].token_mask_key", kRfd0227Valid);
    const anet::nn::NetworkConfig config(data);
    CHECK_THROWS_WITH(anet::nn::NetworkStructBuilder::Build(config, kRfd0227MeanPool, MakeTestModuleRandomSource()),
        Catch::Matchers::ContainsSubstring(kRfd0227MaskOption));
}

TEST_CASE("Mask sources follow branch dependencies and lifetimes", "[nn][rfd0227][token_mask]")
{
    EnsureNNInitialized();
    constexpr char kMask[] = "net.branch.[items].token_mask_key";
    auto data = MakeTokenConfig(kRfd0227MeanPool);
    SECTION("invalid references") {
        for (const auto key : std::initializer_list<const char*>{"", "unknown", kRfd0227ItemsMask, kObservationKey}) {
            data.Set(kMask, key);
            CHECK_THROWS_WITH(BuildTokenNetwork(data), Catch::Matchers::ContainsSubstring(kMask));
        }
        data.Set("net.branch.[items].structure", kRfd0227Append);
        data.Set(kMask, kRfd0227ItemsMask);
        CHECK_THROWS_WITH(BuildTokenNetwork(data), Catch::Matchers::ContainsSubstring(kMask));
        for (const std::string name : std::initializer_list<const char*>{kLinearType, kRfd0227Append, "Conv1d"}) {
            auto invalid = MakeTokenConfig(name);
            const auto option = "net.block.[" + name + "].token_mask_key";
            invalid.Set("net.block.[" + name + "].type", name);
            invalid.Set(option, kRfd0227Valid);
            CHECK_THROWS_WITH(BuildTokenNetwork(invalid), Catch::Matchers::ContainsSubstring(option)
                && Catch::Matchers::ContainsSubstring("branch=items"));
        }
    }
    SECTION("the source sorts after its consumer") {
        data.Set("net.branch.[z].bind", kRfd0227RawValid);
        data.Set("net.branch.[z].structure", "");
        data.Set(kMask, kRfd0227Source);
        auto net = BuildTokenNetwork(data);
        auto x = torch::randn({2,6,8});
        auto m = torch::zeros({2,6}, torch::kBool);
        auto partial = net->ForwardUpTo({{kObservationKey, x},{kRfd0227Valid, m}}, kRfd0227Items);
        CHECK(partial.At(kRfd0227Source).equal(m));
        CHECK(partial.At(kRfd0227Items).equal(torch::zeros({2,8})));
    }
    SECTION("mask-only inputs remain raw") {
        anet::TensorSpecMap specs{{kObservationKey, anet::TensorSpec{.shape = {6,8}}},
            {kRfd0227Valid, anet::TensorSpec{.shape = {6}, .dtype = torch::kLong, .num_classes = 7, .min_values = {-1}}}};
        const auto build = [&] {
            return anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), specs, nullptr, 227, torch::kCPU);
        };
        anet::test::LogCaptureGuard logs;
        auto net = build();
        CHECK_FALSE(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {"input key 'valid'"}));
        auto ids = torch::full({2,6}, -1, torch::kLong);
        CHECK(net->ForwardUpTo({{kObservationKey, torch::randn({2,6,8})},{kRfd0227Valid, ids}}, kRfd0227Items).At(kRfd0227Valid).equal(ids));
        specs.at(kRfd0227Valid).shape = {1,6};
        CHECK_THROWS_WITH(build(), Catch::Matchers::ContainsSubstring(kMask));
        specs.at(kRfd0227Valid).shape = {6};
        specs.at(kRfd0227Valid).num_classes = 0;
        specs.at(kRfd0227Valid).min_values = {-5};
        CHECK_NOTHROW(build());
        specs.at(kRfd0227Valid).dtype = torch::kBool;
        specs.at(kRfd0227Valid).min_values.clear();
        specs.at(kRfd0227Valid).num_classes = 2;
        CHECK_NOTHROW(build());
        CHECK_FALSE(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {kRfd0227MaskOption}));
        specs.at(kRfd0227Valid).dtype = torch::kLong;
        CHECK_NOTHROW(build());
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
        specs.at(kRfd0227Valid).min_values = {0};
        CHECK_NOTHROW(build());
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 2);
    }
    SECTION("export extends the mask and pooling consumes it") {
        data.Set("net.branch.[items].structure", kRfd0227Append);
        data.Set("net.branch.[mean].bind", kRfd0227Items);
        data.Set("net.branch.[mean].structure", kRfd0227MeanPool);
        data.Set("net.branch.[mean].token_mask_key", kRfd0227ItemsMask);
        data.Set("net.body.output.[mask]", kRfd0227ItemsMask);
        data.Set("net.body.output.[mean]", kRfd0227Mean);
        auto net = BuildTokenNetwork(data);
        auto x = torch::randn({2,6,8});
        auto m = torch::zeros({2,6}, torch::kBool);
        auto out = net->Forward({{kObservationKey, x},{kRfd0227Valid, m}});
        CHECK(out.At(kRfd0227Mask).equal(torch::cat({torch::ones({2,1}, m.options()), m}, 1)));
        CHECK(out.At(kRfd0227Mean).equal(out.At(kFeaturesOutput).select(1,0)));
        for (const std::string name : std::initializer_list<const char*>{kRfd0227MeanPool, kRfd0227Flatten, kRfd0227Append, kRfd0227Encoder}) {
            data.Set("net.branch.[mean].structure", name);
            data.Set("net.branch.[mean].token_mask_key", kRfd0227Valid);
            CHECK_THROWS_WITH(BuildTokenNetwork(data), Catch::Matchers::ContainsSubstring(name)
                && Catch::Matchers::ContainsSubstring("[1, 7, 8]") && Catch::Matchers::ContainsSubstring("[1, 6]"));
        }
    }
    SECTION("warnings are scoped to the live interval") {
        anet::test::LogCaptureGuard logs;
        auto unused = MakeTokenConfig(kLinearType, false);
        unused.Set("net.branch.[unused_mask].bind", kObservationKey);
        unused.Set("net.branch.[unused_mask].structure", kLinearType);
        unused.Set("net.branch.[unused_mask].token_mask_key", kRfd0227Valid);
        CHECK_NOTHROW(BuildTokenNetwork(unused));
        CHECK_NOTHROW(BuildTokenNetwork(unused));
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
        const auto build_swapped = [](bool masked) {
            auto config = MakeTokenConfig("Swap > Swap > TransformerEncoder", masked);
            config.Set("net.block.[Swap].type", "Permute");
            config.Set("net.block.[Swap].permute.dims", "0 2 1");
            return BuildTokenNetwork(config);
        };
        auto obs = torch::randn({2,6,8});
        auto valid = torch::tensor({{1,1,1,1,0,0},{1,1,0,0,0,0}}).to(torch::kBool);
        auto net = build_swapped(true);
        CHECK_NOTHROW(build_swapped(true));
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 2);
        auto changed = torch::where(valid.unsqueeze(-1), obs, torch::randn_like(obs));
        auto y = net->Forward({{kObservationKey,obs},{kRfd0227Valid,valid}}).At(kFeaturesOutput);
        auto z = net->Forward({{kObservationKey,changed},{kRfd0227Valid,valid}}).At(kFeaturesOutput);
        CHECK((y-z).masked_select(valid.unsqueeze(-1)).abs().max().item<float>() <= 1e-6f);
        auto plain = build_swapped(false);
        CopyModuleState(*net, *plain);
        auto a = plain->Forward({{kObservationKey,obs},{kRfd0227Valid,valid}}).At(kFeaturesOutput);
        auto b = plain->Forward({{kObservationKey,changed},{kRfd0227Valid,valid}}).At(kFeaturesOutput);
        CHECK((a-b).masked_select(valid.unsqueeze(-1)).abs().max().item<float>() > 1e-3f);
    }
}


TEST_CASE("Attention excludes padded keys through both normalization orders", "[nn][rfd0227][token_mask][transformer][pooling]")
{
    EnsureNNInitialized();
    torch::manual_seed(227);
    auto x = torch::randn({2,6,8});
    auto mask = torch::tensor({{1,1,1,1,0,0},{1,1,0,0,0,0}}).to(torch::kBool);
    auto valid = mask.unsqueeze(-1);
    auto changed = torch::where(valid, x, torch::randn_like(x));
    auto changed_valid = torch::where(valid, torch::randn_like(x), x);
    auto empty = mask.clone();
    empty[1].zero_();
    for (bool pre : {false,true}) {
        torch::Tensor reference;
        for (bool sdpa : {false,true}) {
            CAPTURE(pre, sdpa);
            const auto build = [&](const std::string& structure, bool masked = true) {
                auto data = MakeTokenConfig(structure, masked);
                data.Set("net.block.[TransformerEncoder].tf.use_sdpa", sdpa);
                data.Set("net.block.[TransformerEncoder].tf.norm_first", pre);
                return BuildTokenNetwork(data);
            };
            const auto run = [](auto net, torch::Tensor input, torch::Tensor m) {
                return net->Forward({{kObservationKey,input},{kRfd0227Valid,m}}).At(kFeaturesOutput);
            };
            auto net = build(kRfd0227Encoder);
            auto plain = build(kRfd0227Encoder, false);
            CopyModuleState(*net, *plain);
            auto y = run(net, x, mask);
            auto diff = [&](auto t) { return t.masked_select(valid).abs().max().template item<float>(); };
            CHECK(diff(y-run(net, changed, mask)) <= 1e-6f);
            CHECK(diff(run(plain,x,mask)-run(plain,changed,mask)) > 1e-3f);
            CHECK((run(net,x,torch::ones_like(mask))-run(plain,x,mask)).abs().max().item<float>() <= 1e-6f);
            if (reference.defined()) CHECK(diff(y-reference) <= 1e-5f);
            reference = y;
            {
                torch::NoGradGuard guard;
                int biases = 0;
                for (const auto& p : net->named_parameters()) {
                    if (p.key().ends_with("out_proj.bias")) {
                        p.value().copy_(torch::arange(8, torch::kFloat32) + 1);
                        ++biases;
                    }
                }
                REQUIRE(biases == 2);
                CopyModuleState(*net, *plain);
                for (const auto& p : plain->named_parameters()) {
                    if (p.key().find("out_proj.") != std::string::npos) p.value().zero_();
                }
            }
            auto result = run(net,x,empty);
            CHECK(result.isfinite().all().item<bool>());
            CHECK((result[1]-run(plain,x,empty)[1]).abs().max().item<float>() <= 1e-6f);
            result.sum().backward();
            for (auto p : net->parameters()) CHECK(p.grad().isfinite().all().item<bool>());
            for (const std::string structure : {"ClsAppend > TransformerEncoder > ClsExtract",
                "TransformerEncoder > GAP1D", "TransformerEncoder > Flatten"}) {
                CAPTURE(structure);
                auto pool = build(structure);
                auto output = run(pool,x,mask);
                CHECK((output-run(pool,changed,mask)).abs().max().item<float>() <= 1e-6f);
                CHECK((output-run(pool,changed_valid,mask)).abs().max().item<float>() > 1e-3f);
                CHECK(run(pool,x,empty).isfinite().all().item<bool>());
            }
        }
    }
}


TEST_CASE("Entropy weights each valid query equally", "[nn][rfd0227][attention]")
{
    EnsureNNInitialized();
    // 1 行目は一様、2 行目は 4 つのうち同じ位置だけが高い対数確率を持つ。
    auto x = torch::stack({torch::zeros({4,4}), torch::eye(4)*4});
    auto w = torch::cat({torch::eye(4),torch::eye(4)},0);
    auto m = torch::tensor({{1,1,0,0},{1,1,1,1}}).to(torch::kBool);
    auto measure = [&] { return anet::ComputeAttentionEntropy(x,w,{},1,m).item<double>(); };
    double z = std::exp(8.0)+3;
    double h = (std::log(z)-8*std::exp(8.0)/z)/std::log(4.0);
    CHECK(std::abs(measure()-(2+4*h)/6) <= 1e-6);
    CHECK(std::abs(measure()-(1+h)/2) > 1e-3);
    m.fill_(true);
    CHECK(std::abs(measure()-anet::ComputeAttentionEntropy(x,w,{},1).item<double>()) <= 1e-6);
    m[0].zero_();
    m[0][0].fill_(true);
    CHECK(std::abs(measure()-h) <= 1e-6);
    m[1].zero_();
    CHECK(std::isnan(measure()));
    auto net = BuildTokenNetwork(MakeTokenConfig(kRfd0227Encoder));
    const auto prefix = std::string(anet::nn::kTransformerEncoderAttentionEntropyCaptureKey) + "/";
    auto valid = torch::arange(6).lt(3).repeat({2,1});
    auto input = torch::randn({2,6,8});
    const auto capture = [&](const torch::Tensor& value) {
        anet::ForwardCapture box({prefix});
        net->ForwardUpTo({{kObservationKey,value},{kRfd0227Valid,valid}}, kRfd0227Items, &box);
        return box.Get(prefix + "items/TransformerEncoder_0");
    };
    CHECK((capture(input)-capture(torch::where(valid.unsqueeze(-1),input,torch::randn_like(input)))).abs().max().item<float>() <= 1e-6f);
}


TEST_CASE("Mask references and resolved embedding rows appear in configuration and graph", "[nn][rfd0227][token_mask]")
{
    EnsureNNInitialized();
    auto data = MakeTokenConfig(kRfd0227LookupEncoderPool);
    data.Set("net.branch.[items].bind", kRfd0227RawIds);
    data.Set("net.block.[Lookup].type", kRfd0227Embedding);
    data.Set("net.block.[Lookup].embed.dim", 8);
    data.Set("net.block.[TransformerEncoder].token_mask_key", kRfd0227Ids);
    data.Set("net.branch.[copy].bind", kRfd0227Items);
    data.Set("net.branch.[copy].structure", "");
    const anet::nn::NetworkConfig config(data);
    auto json = config.ToJson();
    CHECK(json[kRfd0227Branches][kRfd0227Items][kRfd0227MaskOption] == kRfd0227Valid);
    CHECK_FALSE(json[kRfd0227Branches][kRfd0227Copy].contains(kRfd0227MaskOption));
    CHECK(json[kRfd0227Blocks][kRfd0227Encoder][kRfd0227Config][kRfd0227MaskOption] == kRfd0227Ids);
    anet::TensorSpecMap specs{
        {kRfd0227Ids, anet::TensorSpec{.shape = {6}, .dtype = torch::kLong, .num_classes = 983, .min_values = {-1}}},
        {kRfd0227Valid, anet::TensorSpec{.shape = {6}, .dtype = torch::kBool}}
    };
    auto net = anet::nn::NetworkBuilder::BuildNetwork(config, specs, nullptr, 227, torch::kCPU);
    anet::nn::NetworkGraphVizConfig viz;
    viz.show_param_shapes = true;
    auto dot = net->MakeGraphViz(viz)->ToDotString();
    CHECK(Contains(dot, "983"));
    CHECK(Contains(dot, "token_mask_key=valid"));
    CHECK(Contains(dot, "token_mask_key=ids"));
}


TEST_CASE("Masked embedding updates are deterministic on CUDA", "[nn][rfd0227][.cuda]")
{
    EnsureNNInitialized();
    if (!torch::cuda::is_available()) SKIP("CUDA unavailable");
    struct RestoreAlgorithms {
        bool enabled = at::globalContext().deterministicAlgorithms();
        bool warn = at::globalContext().deterministicAlgorithmsWarnOnly();
        ~RestoreAlgorithms() { at::globalContext().setDeterministicAlgorithms(enabled, warn); }
    } restore;
    at::globalContext().setDeterministicAlgorithms(true, false);
    const torch::Device device(torch::kCUDA);
    auto ids = torch::tensor({{1,2,-1,2,4,6},{-1,-1,-1,-1,-1,-1}}, torch::kLong).to(device);
    for (bool sdpa : {false,true}) {
        for (bool amp : {false,true}) {
            CAPTURE(sdpa, amp);
            auto data = MakeTokenConfig(kRfd0227LookupEncoderPool);
            data.Set("net.branch.[items].bind", kRfd0227RawIds);
            data.Set("net.branch.[items].token_mask_key", kRfd0227Ids);
            data.Set("net.block.[Lookup].type", kRfd0227Embedding);
            data.Set("net.block.[Lookup].embed.dim", 8);
            data.Set("net.block.[TransformerEncoder].tf.use_sdpa", sdpa);
            anet::TensorSpec spec{.shape = {6}, .dtype = torch::kLong, .num_classes = 7, .min_values = {-1}};
            const auto train = [&] {
                torch::manual_seed(227);
                auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
                    {{kRfd0227Ids, spec}}, nullptr, 227, device);
#if ANET_ENABLE_ASSERT
                CHECK_THROWS_WITH(net->Forward({{kRfd0227Ids, torch::full_like(ids,7)}}),
                    Catch::Matchers::ContainsSubstring(kRfd0227Lookup) && Catch::Matchers::ContainsSubstring("index=7")
                    && Catch::Matchers::ContainsSubstring("[-1, 6]"));
#endif
                net->train();
                auto params = net->parameters();
                auto initial = params.front().detach().clone();
                for (int step = 0; step < 10; ++step) {
                    net->zero_grad();
                    torch::Tensor loss;
                    {
                        anet::Autocast precision(device, amp, torch::kBFloat16);
                        loss = net->Forward({{kRfd0227Ids, ids}}).At(kFeaturesOutput).select(1,0).sum();
                    }
                    loss.backward();
                    torch::NoGradGuard guard;
                    for (auto& p : params) p.add_(p.grad(), -0.001);
                }
                CHECK_FALSE(initial.equal(params.front()));
                return params;
            };
            const auto first = train();
            const auto second = train();
            REQUIRE(first.size() == second.size());
            for (size_t i = 0; i < first.size(); ++i) {
                CHECK(first[i].isfinite().all().item<bool>());
                CHECK(first[i].equal(second[i]));
            }
        }
    }
}


TEST_CASE("Block masks override just one call and preserve the branch mask", "[nn][rfd0227][token_mask]")
{
    EnsureNNInitialized();
    auto data = MakeTokenConfig("TransformerEncoder > B > GAP1D");
    const auto definitions = MakeTokenConfig(kRfd0227Encoder);
    for (const auto& [key,value] : definitions.Map()) {
        const std::string prefix = "net.block.[TransformerEncoder]";
        if (key.starts_with(prefix)) data.Set("net.block.[B]" + key.substr(prefix.size()), value);
    }
    data.Set("net.block.[B].token_mask_key", kRfd0227Second);
    anet::TensorSpecMap specs{
        {kObservationKey, anet::TensorSpec{.shape = {3,8}}},
        {kRfd0227Valid, anet::TensorSpec{.shape = {3}, .dtype = torch::kBool}},
        {kRfd0227Second, anet::TensorSpec{.shape = {3}, .dtype = torch::kBool}}
    };
    const auto build = [&](const anet::ConfigData& config) {
        auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(config), specs, nullptr, 227, torch::kCPU);
        net->eval();
        return net;
    };
    auto x = torch::randn({1,3,8});
    auto m1 = torch::tensor({{1,0,0}}).to(torch::kBool);
    auto m2 = torch::tensor({{1,1,0}}).to(torch::kBool);
    auto run = [&](auto net, const torch::Tensor& input) {
        return net->Forward({{kObservationKey,input},{kRfd0227Valid,m1},{kRfd0227Second,m2}}).At(kFeaturesOutput);
    };
    auto copy = [](auto from, auto to) {
        torch::NoGradGuard guard;
        const auto parameters = from->named_parameters();
        for (const auto& p : to->named_parameters()) {
            auto suffix = p.key().substr(p.key().find(".network_struct."));
            p.value().copy_(parameters["body.branch_items" + suffix]);
        }
    };
    SECTION("the outer mask returns for pooling") {
        auto combined = build(data);
        auto split_data = data;
        split_data.Set("net.branch.[items].structure", kRfd0227Encoder);
        split_data.Set("net.branch.[later].bind", kRfd0227Items);
        split_data.Set("net.branch.[later].structure", kRfd0227Override);
        split_data.Set("net.branch.[later].token_mask_key", kRfd0227Second);
        split_data.Set("net.body.output.[features]", kRfd0227Later);
        // 別 branch ではその branch の指定だけで同じマスクを得る。
        auto config = anet::nn::NetworkConfig(split_data);
        config.block_configs.at(kRfd0227Override).config_data = config.block_configs.at(kRfd0227Encoder).config_data;
        auto split = anet::nn::NetworkBuilder::BuildNetwork(config, specs, nullptr, 227, torch::kCPU);
        split->eval();
        copy(combined, split);
        auto result = run(combined,x);
        CHECK(result.equal(run(split,x).select(1,0)));
        auto other = x.clone();
        other[0][2].normal_();
        CHECK((run(combined,other)-result).abs().max().item<float>() <= 1e-6f);
        other[0][1].normal_();
        CHECK((run(combined,other)-result).abs().max().item<float>() > 1e-3f);
        data.Set("net.branch.[items].structure", "TransformerEncoder > B");
        auto pair = build(data);
        copy(combined,pair);
        CHECK(run(pair,x).equal(run(split,x)));
    }
    SECTION("the override includes the prepended token") {
        data.Set("net.branch.[items].structure", "ClsAppend > B");
        auto combined = build(data);
        data.Set("net.branch.[items].structure", kRfd0227Append);
        data.Set("net.branch.[items].token_mask_key", kRfd0227Second);
        data.Set("net.branch.[later].bind", kRfd0227Items);
        data.Set("net.branch.[later].structure", kRfd0227Override);
        data.Set("net.branch.[later].token_mask_key", kRfd0227ItemsMask);
        data.Set("net.body.output.[features]", kRfd0227Later);
        auto config = anet::nn::NetworkConfig(data);
        config.block_configs.at(kRfd0227Override).config_data = config.block_configs.at(kRfd0227Encoder).config_data;
        auto split = anet::nn::NetworkBuilder::BuildNetwork(config, specs, nullptr, 227, torch::kCPU);
        split->eval();
        copy(combined,split);
        CHECK(run(combined,x).equal(run(split,x)));
    }
}

TEST_CASE("Prepared projections preserve padded attention and unmasked parameter names", "[nn][rfd0227][token_mask]")
{
    EnsureNNInitialized();
    auto plain = BuildTokenNetwork(MakeTokenConfig("Linear > ClsAppend > TransformerEncoder > GAP1D", false));
    const std::string root = "body.branch_items.network_struct.";
    const auto encoder = root + "TransformerEncoder_0.inner.";
    std::set<std::string> expected{root+"Linear_0.inner.linear.weight",root+"Linear_0.inner.linear.bias",
        root+"ClsAppend_0.inner.cls_token",encoder+"norm.weight",encoder+"norm.bias"};
    for (int layer = 0; layer < 2; ++layer) {
        for (auto key : {"self_attn.in_proj_weight","self_attn.in_proj_bias","self_attn.out_proj.weight",
            "self_attn.out_proj.bias","linear1.weight","linear1.bias","linear2.weight","linear2.bias",
            "norm1.weight","norm1.bias","norm2.weight","norm2.bias"}) {
            expected.insert(encoder+"layer_"+std::to_string(layer)+"."+key);
        }
    }
    std::set<std::string> names;
    for (const auto& p : plain->named_parameters()) names.insert(p.key());
    CHECK(names == expected);
    CHECK(plain->named_buffers().size() == 0);
    anet::ConfigData selected;
    selected.Set("noisy.mode","sample");
    selected.Set("noisy.hold","call");
    selected.Set("noisy.share","batch");
    auto x = torch::randn({2,6,8});
    auto mask = torch::tensor({{1,1,1,1,0,0},{1,1,0,0,0,0}}).to(torch::kBool);
    const anet::nn::NetworkForwardCallInfo info({.clock=0});
    auto changed = torch::where(mask.unsqueeze(-1), x, torch::randn_like(x));
    const auto build = [](bool masked) {
        auto data = MakeTokenConfig("Linear > TransformerEncoder", masked);
        data.Set("net.block.[Linear].noisy.enabled", true);
        return BuildTokenNetwork(data);
    };
    auto net = build(true);
    auto control = build(false);
    CopyModuleState(*net, *control);
    const auto difference = [&](const auto& model) {
        auto executor = model->CreateForwardExecutor(anet::nn::NetworkForwardConfig("selected", selected),
            anet::nn::NetworkForwardClock::kTransientRows, 227);
        const auto run = [&](const torch::Tensor& value) {
            return executor->Forward({{kObservationKey,value},{kRfd0227Valid,mask}},info).At(kFeaturesOutput);
        };
        return (run(x)-run(changed)).masked_select(mask.unsqueeze(-1)).abs().max().template item<float>();
    };
    CHECK(difference(net) <= 1e-6f);
    CHECK(difference(control) > 1e-3f);
}


TEST_CASE("One encoder supplies both summaries and a float mask to the head", "[nn][rfd0227][token_mask][pooling]")
{
    EnsureNNInitialized();
    class EchoHeadFactory final : public anet::nn::NetworkHeadFactory {
    public:
        std::shared_ptr<anet::nn::NetworkHead> CreateHead(const anet::TensorDict&) const override
        {
            return std::make_shared<DotTestHead>();
        }
    };
    auto data = MakeTokenConfig(kRfd0227Lookup);
    data.Set("net.branch.[items].bind", kRfd0227RawValid);
    data.Set("net.block.[Lookup].type", kRfd0227Embedding);
    data.Set("net.block.[Lookup].embed.dim", 4);
    data.Set("net.branch.[tokens].bind", "items,obs");
    data.Set("net.branch.[tokens].bind_concat_dim", -1);
    data.Set("net.branch.[tokens].structure", "Linear > ClsAppend > TransformerEncoder");
    data.Set("net.branch.[tokens].token_mask_key", kRfd0227ItemsMask);
    data.Set("net.branch.[item_cls].bind", kRfd0227Tokens);
    data.Set("net.branch.[item_cls].structure", kRfd0227Extract);
    data.Set("net.branch.[item_mean].bind", kRfd0227Tokens);
    data.Set("net.branch.[item_mean].structure", kRfd0227MeanPool);
    data.Set("net.branch.[item_mean].token_mask_key", kRfd0227TokensMask);
    data.Set("net.body.output.[features]", kRfd0227Tokens);
    data.Set("net.body.output.[cls]", kRfd0227ItemCls);
    data.Set("net.body.output.[mean]", kRfd0227ItemMean);
    data.Set("net.body.output.[mask]", kRfd0227TokensMask);
    anet::TensorSpecMap specs{
        {kObservationKey, anet::TensorSpec{.shape = {3,4}}},
        {kRfd0227Valid, anet::TensorSpec{.shape = {3}, .dtype = torch::kLong, .num_classes = 7, .min_values = {-1}}}
    };
    auto config = anet::nn::NetworkConfig(data);
    auto net = anet::nn::NetworkBuilder::BuildNetwork(config, specs, std::make_shared<EchoHeadFactory>(), 227, torch::kCPU);
    net->eval();
    anet::TensorDict input{{kRfd0227Valid,torch::tensor({{1,-1,3},{-1,-1,-1}},torch::kLong)},{kObservationKey,torch::randn({2,3,4})}};
    auto out = net->Forward(input);
    CHECK(out.At(kRfd0227Mask).scalar_type() == torch::kFloat32);
    CHECK(out.At(kRfd0227Mask).equal(torch::tensor({{1.f,1.f,0.f,1.f},{1.f,0.f,0.f,0.f}})));
    auto tokens = out.At(kFeaturesOutput);
    CHECK((out.At(kRfd0227Mean)[0]-(tokens[0][0]+tokens[0][1]+tokens[0][3])/3).abs().max().item<float>() <= 1e-6f);
    CHECK(out.At(kRfd0227Mean)[1].equal(tokens[1][0]));
    config.branches.erase(kRfd0227ItemCls);
    config.branches.erase(kRfd0227ItemMean);
    config.branches.at(kRfd0227Tokens).structure_str += " > ClsExtract";
    config.output_keys = {{kFeaturesOutput,kRfd0227Tokens}};
    auto single = anet::nn::NetworkBuilder::BuildNetwork(config, specs, nullptr, 227, torch::kCPU);
    single->eval();
    CopyModuleState(*net,*single);
    CHECK(single->Forward(input).At(kFeaturesOutput).equal(out.At(kRfd0227Cls)));
}

TEST_CASE("Embedding and mask reject invalid ranks and preserve valid indirect input", "[nn][rfd0227][embedding][token_mask]")
{
    EnsureNNInitialized();
    auto data = MakeTokenConfig(kRfd0227Lookup,false);
    data.Set("net.branch.[items].bind","obs(raw)");
    data.Set("net.block.[Lookup].type",kRfd0227Embedding);
    anet::TensorSpec spec{.shape={5}, .dtype=torch::kLong, .num_classes=7};
    auto build = [&] {
        return anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), {{kObservationKey,spec}}, nullptr, 227, torch::kCPU);
    };
    CHECK_THROWS(build());
    data.Set("net.block.[Lookup].embed.dim",4);
    auto net = build();
    CHECK_THROWS(net->Forward({{kObservationKey,torch::zeros({1,5})}}));
    CHECK_THROWS(net->Forward({{kObservationKey,torch::zeros({5},torch::kLong)}}));
    CHECK_THROWS(net->Forward({{kObservationKey,torch::zeros({1,2,3,5},torch::kLong)}}));
    CHECK(net->Forward({{kObservationKey,torch::zeros({1,1},torch::kLong)}}).At(kFeaturesOutput).sizes() == torch::IntArrayRef({1,1,4}));
    data.Set("net.branch.[items].structure","Flatten > Lookup");
    CHECK_THROWS(build());
    data.Set("net.block.[Lookup].embed.num_classes",7);
    CHECK_NOTHROW(build());
    data = MakeTokenConfig(kRfd0227Flatten);
    spec = anet::TensorSpec{.shape={2,6,8}};
    anet::TensorSpecMap specs{{kObservationKey,spec},{kRfd0227Valid,anet::TensorSpec{.shape={6},.dtype=torch::kBool}}};
    CHECK_THROWS_WITH(anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), specs, nullptr, 227, torch::kCPU),
        Catch::Matchers::ContainsSubstring(kRfd0227Flatten) && Catch::Matchers::ContainsSubstring("[1, 2, 6, 8]")
        && Catch::Matchers::ContainsSubstring("[1, 6]"));
    anet::test::LogCaptureGuard logs;
    data = MakeTokenConfig("GAP1D > View");
    data.Set("net.block.[View].type",kRfd0227Reshape);
    data.Set("net.block.[View].reshape.dims","2 4");
    CHECK_NOTHROW(BuildTokenNetwork(data));
    data = MakeTokenConfig(kLinearType);
    data.Set("net.branch.[pool].bind",kRfd0227Items);
    data.Set("net.branch.[pool].structure",kRfd0227MeanPool);
    data.Set("net.branch.[pool].token_mask_key",kRfd0227ItemsMask);
    CHECK_NOTHROW(BuildTokenNetwork(data));
    CHECK_FALSE(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {kRfd0227MaskOption}));
}


TEST_CASE("Unsigned token 255 is distinct from signed padding", "[nn][rfd0227][embedding][token_mask]")
{
    EnsureNNInitialized();
    auto data = MakeTokenConfig("Lookup > GAP1D");
    data.Set("net.branch.[items].bind", kRfd0227RawValid);
    data.Set("net.block.[Lookup].type", kRfd0227Embedding);
    data.Set("net.block.[Lookup].embed.dim", 4);
    anet::TensorSpec spec{.shape={1}, .dtype=torch::kUInt8, .num_classes=256};
    auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data), {{kRfd0227Valid,spec}}, nullptr, 227, torch::kCPU);
    auto result = net->Forward({{kRfd0227Valid,torch::full({1,1},255,torch::kUInt8)}}).At(kFeaturesOutput);
    CHECK(result[0].equal(net->parameters().front()[255]));
}


// ======================================================
// 離散入力の整形
// ======================================================

TEST_CASE("Discrete grid boundary uses the declared stack axis", "[nn][perception]")
{
    constexpr char kGrid[] = "grid";
    const anet::TensorSpec frame_spec{
        .type = anet::SpaceType::Grid, .shape = { 1, 2, 2 }, .dtype = torch::kInt64, .num_classes = 3,
    };
    auto stack_spec = frame_spec;
    stack_spec.shape.insert(stack_spec.shape.begin(), 1);
    stack_spec.has_stack_axis = true;
    const anet::nn::NetworkBoundaryPreprocessor frame({{ kGrid, frame_spec }}, {});
    const anet::nn::NetworkBoundaryPreprocessor stack({{ kGrid, stack_spec }}, {});
    const auto value = torch::arange(4, torch::kInt64).remainder(3).reshape({ 1, 1, 2, 2 });
    const anet::TensorDict raw_frame{ { kGrid, value } };
    const anet::TensorDict raw_stack{ { kGrid, value.unsqueeze(1) } };
    CHECK(torch::equal(frame.Format(raw_frame).At(kGrid), stack.Format(raw_stack).At(kGrid)));
    CHECK_THROWS(frame.Format(raw_stack));
    CHECK_THROWS(stack.Format(raw_frame));
}

TEST_CASE("Network encodes the declared missing discrete value as all zeros", "[nn][rfd0142][perception]")
{
    EnsureNNInitialized();
    constexpr char kHistory[] = "prev_action";
    constexpr char kFeatures[] = "features";
    anet::ConfigData data;
    data.Set("net.branch.[encoded].bind", kHistory);
    data.Set("net.branch.[encoded].structure", "");
    data.Set("net.body.output.[features]", "encoded");
    const anet::nn::NetworkConfig config(data);
    anet::TensorSpec spec{.shape = {1}, .dtype = torch::kLong, .num_classes = 3,
        .min_values = {-1}, .has_stack_axis = true};
    const auto build = [&](const anet::TensorSpec& input) {
        return anet::nn::NetworkBuilder::BuildNetwork(config, {{kHistory, input}}, nullptr, 0, torch::kCPU);
    };
    const auto net = build(spec);
    const auto input = torch::tensor({{-1}, {0}, {2}}, torch::kLong);
    const auto features = net->Forward({{kHistory, input}}).At(kFeatures);
    CHECK(features.sizes().vec() == std::vector<int64_t>{3, 3});
    CHECK(torch::equal(features, torch::tensor({{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}})));

    spec.min_values = {0};
    CHECK(torch::equal(build(spec)->Forward({{kHistory, input.narrow(0, 1, 2)}}).At(kFeatures),
        features.narrow(0, 1, 2)));
    CHECK_THROWS(build(spec)->Forward({{kHistory, input}}));
    spec.min_values = {-2};
    CHECK_THROWS_WITH(build(spec), Catch::Matchers::ContainsSubstring(kHistory));
}

TEST_CASE("Stacked branch diagnoses an undeclared first module and still constructs the Network", "[nn][perception]")
{
    EnsureNNInitialized();
    const bool handles_stack = GENERATE(false, true);
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", kLinearType);
    data.Set("net.block.[Linear].linear.out_features", 2);
    data.Set("net.block.[Flatten].type", "Flatten");
    data.Set("net.branch.[feature].bind", kObservationKey);
    data.Set("net.branch.[feature].structure", handles_stack ? "Flatten > Linear" : "Linear > Flatten");
    data.Set("net.body.output.[features]", kRfd0170TraceFeature);
    const anet::TensorSpec spec{ .shape = { 1, 2 }, .has_stack_axis = true };
    anet::test::LogCaptureGuard logs;
    const auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{ { kObservationKey, spec } }, nullptr, 0, torch::kCPU);
    REQUIRE(network);
    logs.Flush();
    const auto warnings = std::ranges::count_if(logs.Records(), [](const auto& record) {
        return record.level == wxLOG_Warning && record.message.find("stack axis") != std::string::npos
            && record.message.find(kRfd0170TraceFeature) != std::string::npos && record.message.find(kLinearType) != std::string::npos;
    });
    CHECK(warnings == (handles_stack ? 0 : 1));
}

TEST_CASE("Network preserves output and capture through the Forwarder interface", "[nn][forwarder]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.branch.[feature].bind", kObservationKey);
    data.Set("net.branch.[feature].structure", "");
    data.Set("net.body.output.[features]", kRfd0170TraceFeature);
    const anet::TensorSpec spec{ .type = anet::SpaceType::Vector, .shape = { 2 }, .dtype = torch::kFloat32 };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{ { kObservationKey, spec } }, nullptr, 0, torch::kCPU);
    const anet::TensorDict input{ { kObservationKey, torch::ones({ 2, 2 }) } };
    const auto forward = [&input](anet::Forwarder& forwarder, anet::ForwardCapture* capture = nullptr) {
        return forwarder.Forward(input, capture);
    };

    const auto expected = network->Forward(input);
    CHECK(torch::equal(forward(*network).At(kFeaturesOutput), expected.At(kFeaturesOutput)));
    anet::ForwardCapture expected_capture({ kRfd0170TraceFeature });
    anet::ForwardCapture actual_capture({ kRfd0170TraceFeature });
    network->Forward(input, &expected_capture);
    CHECK(torch::equal(forward(*network, &actual_capture).At(kFeaturesOutput), expected.At(kFeaturesOutput)));
    CHECK(torch::equal(actual_capture.Get(kRfd0170TraceFeature), expected_capture.Get(kRfd0170TraceFeature)));
}

TEST_CASE("Network partial and prepared forwards reset capture and reject unmet requests", "[nn][capture][rfd0093]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "");
    data.Set("net.body.output.[features]", "feature");
    const anet::TensorSpec spec{ .type = anet::SpaceType::Vector, .shape = { 2 }, .dtype = torch::kFloat32 };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{ { "obs", spec } }, nullptr, 0, torch::kCPU);
    anet::TensorDict input{ { "obs", torch::ones({ 2, 2 }, torch::TensorOptions().requires_grad(true)) } };
    anet::ForwardCapture capture({ kRfd0170TraceFeature });
    network->ForwardUpTo(input, "feature", &capture);
    CHECK_FALSE(capture.Get("feature").requires_grad());
    input.Set("obs", torch::zeros({ 2, 2 }));
    auto executor = network->CreateForwardExecutor(anet::nn::NetworkForwardConfig::GetDefault(),
        anet::nn::NetworkForwardClock::kTransientRows, 0);
    const anet::nn::NetworkForwardCallInfo info(anet::nn::NetworkForwardCallInfo::Params{});
    executor->Forward(input, info, &capture);
    CHECK(torch::equal(capture.Get("feature"), input.At("obs")));
    for (const auto& request : { "missing", "TransformerEncoder/attention_entropy/" }) {
        anet::ForwardCapture missing({ request });
        CHECK_THROWS_WITH(network->Forward(input, &missing), Catch::Matchers::ContainsSubstring(request));
        CHECK_THROWS_WITH(network->Forward(input, &missing), Catch::Matchers::ContainsSubstring("reached_branch='feature'"));
        CHECK_THROWS_WITH(network->ForwardUpTo(input, "feature", &missing), Catch::Matchers::ContainsSubstring("reached_branch='feature'"));
    }
    data.Set("net.branch.[bad/name].bind", "obs");
    data.Set("net.branch.[bad/name].structure", "");
    CHECK_THROWS_WITH(anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{ { "obs", spec } }, nullptr, 0, torch::kCPU), Catch::Matchers::ContainsSubstring("must not contain '/'") );
}


// ======================================================
// Attention エントロピー
// ======================================================

TEST_CASE("Attention entropy normalizes uniform concentration and singleton sequences", "[nn][attention][rfd0093]")
{
    const auto input = torch::eye(4).unsqueeze(0).requires_grad_(true);
    const auto zero = torch::zeros({ 8, 4 });
    const auto uniform = anet::ComputeAttentionEntropy(input, zero, {}, 1);
    CHECK(uniform.item<float>() == Catch::Approx(1.0f).margin(1e-6));
    CHECK(uniform.scalar_type() == torch::kFloat32);
    CHECK_FALSE(uniform.requires_grad());
    const auto identity = torch::cat({ torch::eye(4), torch::eye(4) }, 0) * 20;
    CHECK(anet::ComputeAttentionEntropy(input, identity, {}, 1).item<float>() < 1e-5f);
    CHECK(std::isnan(anet::ComputeAttentionEntropy(input.narrow(1, 0, 1), identity, {}, 1).item<float>()));
}

TEST_CASE("Transformer entropy matches independent per-head MHA probabilities", "[nn][attention][rfd0093][reference]")
{
    EnsureNNInitialized();
    const bool norm_first = GENERATE(false, true);
    const bool cuda = GENERATE(false, true);
    const bool use_sdpa = GENERATE(false, true);
    const auto norm_mode = GENERATE(std::string("none"), std::string("spectral"), std::string("spectral_cap"));
    if (!use_sdpa && norm_mode != "none") return;
    if (cuda && !torch::cuda::is_available()) SKIP("CUDA unavailable; attention BF16 acceptance remains unverified");
    const torch::Device device(cuda ? torch::kCUDA : torch::kCPU);
    anet::ConfigData data;
    data.Set("tf.d_model", 16); data.Set("tf.nhead", 4); data.Set("tf.num_layers", 1);
    data.Set("tf.dim_feedforward", 32); data.Set("tf.norm_first", norm_first);
    data.Set("tf.use_sdpa", use_sdpa); data.Set("weight_norm.mode", norm_mode);
    anet::nn::ModuleContext construction{ .random_source = std::make_shared<anet::nn::ModuleRandomSource>(9301) };
    auto module = anet::nn::NetworkModuleRepository::Instance().GetFactory("TransformerEncoder")->CreateModule(data, construction);
    module->to(device); module->eval();
    torch::NoGradGuard no_grad;
    auto input = torch::randn({ 2, 5, 16 }, torch::TensorOptions().device(device));
    // 非ゼロbiasも参照へ写し、Q/K biasの欠落を検出する。
    GetNamedParameter(*module, "layer_0.self_attn.in_proj_bias").copy_(torch::linspace(-0.3, 0.3, 48, input.options()));
    std::map<std::string, torch::Tensor> buffers;
    for (const auto& item : module->named_buffers()) buffers.emplace(item.key(), item.value().clone());
    const auto key = std::string(anet::nn::kTransformerEncoderAttentionEntropyCaptureKey);
    anet::ForwardCapture capture({ key });
    const auto context = anet::nn::NetworkForwardContext::GetDefault().WithCapture(&capture);
    torch::Tensor actual_output, ordinary_output;
    {
        anet::Autocast amp(device, cuda, torch::kBFloat16);
        ordinary_output = module->Forward(input, anet::nn::NetworkForwardContext::GetDefault());
        actual_output = module->Forward(input, context);
    }
    CHECK(torch::equal(ordinary_output, actual_output));
    REQUIRE(capture.Get(key).sizes() == torch::IntArrayRef({ 1 }));
    CHECK(capture.Get(key).scalar_type() == torch::kFloat32);
    CHECK(capture.Get(key).device() == input.device());
    CHECK_FALSE(capture.Get(key).requires_grad());

    // 本体のQ/K射影コードは使わず、libtorch MHAのhead別確率を独立参照にする。
    anet::Autocast disable_amp(device, false, torch::kFloat32);
    auto weight = GetNamedParameter(*module, "layer_0.self_attn.in_proj_weight").clone();
    if (norm_mode != "none") {
        for (const auto& entry : module->GetSpectralNormEntries()) {
            const int64_t offset = entry.name == "layer_0.q" ? 0 : entry.name == "layer_0.k" ? 16 : -1;
            if (offset < 0) continue;
            const auto raw = anet::nn::ComputeSpectralSigma(entry.weight, entry.u, entry.v);
            const auto denominator = norm_mode == "spectral_cap" ? raw.abs().clamp_min(1.0) : raw;
            weight.narrow(0, offset, 16).copy_(entry.weight / denominator);
        }
    }
    torch::nn::MultiheadAttention mha(torch::nn::MultiheadAttentionOptions(16, 4).dropout(0));
    mha->to(device); mha->eval();
    mha->in_proj_weight.copy_(weight);
    mha->in_proj_bias.copy_(GetNamedParameter(*module, "layer_0.self_attn.in_proj_bias"));
    auto attention_input = input;
    if (norm_first) {
        attention_input = torch::nn::functional::layer_norm(input,
            torch::nn::functional::LayerNormFuncOptions({ 16 })
                .weight(GetNamedParameter(*module, "layer_0.norm1.weight"))
                .bias(GetNamedParameter(*module, "layer_0.norm1.bias")));
    }
    const auto sequence = attention_input.transpose(0, 1);
    const auto probability = std::get<1>(mha->forward(sequence, sequence, sequence, {}, true, {}, false));
    REQUIRE(probability.sizes() == torch::IntArrayRef({ 2, 4, 5, 5 }));
    const auto terms = torch::where(probability.gt(0), probability * probability.log(), torch::zeros_like(probability));
    const auto expected = -terms.sum(-1).mean() / std::log(5.0);
    CHECK(capture.Get(key)[0].item<float>() == Catch::Approx(expected.item<float>()).margin(2e-6));
    for (const auto& item : module->named_buffers()) CHECK(torch::equal(item.value(), buffers.at(item.key())));
}

TEST_CASE("Repeated Transformer captures have stable positions and execution-order layers", "[nn][attention][capture][rfd0093]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[TF].type", "TransformerEncoder");
    data.Set("net.block.[TF].tf.d_model", 4); data.Set("net.block.[TF].tf.nhead", 2);
    data.Set("net.block.[TF].tf.num_layers", 2); data.Set("net.block.[TF].tf.dim_feedforward", 8);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "TF(*2) > Flatten");
    data.Set("net.block.[Flatten].type", "Flatten");
    data.Set("net.body.output.[features]", "feature");
    const anet::TensorSpec spec{ .type = anet::SpaceType::Vector, .shape = { 3, 4 }, .dtype = torch::kFloat32 };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{ { "obs", spec } }, nullptr, 93, torch::kCPU);
    network->eval();
    anet::TensorDict input{ { "obs", torch::randn({ 2, 3, 4 }).requires_grad_(true) } };
    const auto prefix = std::string(anet::nn::kTransformerEncoderAttentionEntropyCaptureKey) + "/";
    anet::ForwardCapture capture({ prefix, kRfd0170TraceFeature });
    const auto ordinary = network->Forward(input);
    const auto partial = network->ForwardUpTo(input, "feature", &capture);
    const auto entries = capture.GetAll(prefix);
    REQUIRE(entries.size() == 2);
    CHECK(entries[0].first == prefix + "feature/TF_0");
    CHECK(entries[1].first == prefix + "feature/TF_1");
    CHECK(torch::equal(partial.At("feature"), ordinary.At("features")));
    CHECK(torch::equal(capture.Get("feature"), partial.At("feature")));
    for (const auto& [key, value] : entries) {
        CHECK(value.sizes() == torch::IntArrayRef({ 2 }));
        CHECK_FALSE(value.requires_grad());
    }
    const auto layers = torch::cat({ entries[0].second, entries[1].second });
    REQUIRE(layers.numel() == 4);
    const auto info = anet::nn::NetworkForwardCallInfo(anet::nn::NetworkForwardCallInfo::Params{});
    auto executor = network->CreateForwardExecutor(anet::nn::NetworkForwardConfig::GetDefault(),
        anet::nn::NetworkForwardClock::kTransientRows, 0);
    executor->Forward(input, info, &capture);
    const auto prepared = capture.GetAll(prefix);
    REQUIRE(prepared.size() == entries.size());
    CHECK(torch::equal(torch::cat({ prepared[0].second, prepared[1].second }), layers));
}


// ======================================================
// Network の結合と設定検証
// ======================================================

TEST_CASE("Network feature-last concat broadcasts missing intermediate axes", "[nn][bind][rfd0098][rfd0098-r2-bind]")
{
    const int64_t count = GENERATE(1, 3);
    const bool reverse = GENERATE(false, true);
    const auto high = torch::arange(2 * count * 4, torch::kFloat32).reshape({2, count, 4});
    auto low = torch::arange(10, torch::kFloat32).reshape({2, 5}).clone();
    low.set_requires_grad(true);
    anet::nn::NetworkBindTerms terms{{{ .key = "high", .from_input = true }}, {{ .key = "low", .from_input = true }}};
    if (reverse) std::reverse(terms.begin(), terms.end());
    anet::nn::NetworkBranch branch("joined", terms, -1, std::make_shared<anet::nn::NetworkStruct>());
    anet::TensorDict state{{"high", high}, {"low", low}};
    // どちらの項順でもfeature以外の軸とbatchを保つ。
    branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault());
    const auto repeated = low.unsqueeze(1).expand({2, count, 5});
    const auto expected = reverse ? torch::cat({repeated, high}, -1) : torch::cat({high, repeated}, -1);
    CHECK(torch::equal(state.At("joined"), expected));
    state.At("joined").sum().backward();
    CHECK(torch::equal(low.grad(), torch::full_like(low, static_cast<double>(count))));
    // rank補完でbatchの食い違いを隠さない。
    state.Set("low", torch::ones({3, 5}));
    CHECK_THROWS_WITH(branch.Execute(state, state, anet::nn::NetworkForwardContext::GetDefault()),
        Catch::Matchers::ContainsSubstring("batch size mismatch"));
}

TEST_CASE("Projection validation shares the concrete Linear contract", "[nn][noisynet][config][rfd0098][review-fix-projection]")
{
    EnsureNNInitialized();
    // 事前検証は射影資源を作らず、既定とゼロsigmaをそのまま受理する。
    CHECK_NOTHROW(anet::nn::ValidateLinearProjectionConfig(anet::EmptyConfigData));
    const auto factory = anet::nn::NetworkModuleRepository::Instance().GetFactory("Linear");
    for (const bool enabled : {false, true}) {
        anet::ConfigData data;
        data.Set("linear.out_features", 3);
        data.Set("init.mode", "constant");
        data.Set("init.constant_val", 0.125);
        data.Set("noisy.enabled", enabled);
        data.Set("noisy.sigma0", 0.0);
        CHECK_NOTHROW(anet::nn::ValidateLinearProjectionConfig(data));
        const auto module = factory->CreateModule(data,
            anet::nn::ModuleContext{.random_source = MakeTestModuleRandomSource()});
        const auto out = module->Forward(torch::ones({2, 4}), anet::nn::NetworkForwardContext::GetDefault());
        CHECK(torch::equal(out, torch::full({2, 3}, 0.625)));
    }
    // 同じ不正値を事前検証と公開Module factoryの両方が拒否する。
    for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
        {"noisy.enabled", "sometimes"}, {"noisy.sigma0", "-0.5"},
        {"noisy.sigma0", "nan"}, {"noisy.sigma0", "inf"}}) {
        anet::ConfigData data;
        data.Set("linear.out_features", 3);
        data.Set(key, value);
        CAPTURE(key, value);
        CHECK_THROWS(anet::nn::ValidateLinearProjectionConfig(data));
        CHECK_THROWS(factory->CreateModule(data, anet::nn::ModuleContext{.random_source = MakeTestModuleRandomSource()}));
    }
    anet::ConfigData data;
    data.Set("noisy.sigma0", -0.5);
    CHECK_THROWS_WITH(anet::nn::ValidateLinearProjectionConfig(data, "probe.projection"),
        Catch::Matchers::ContainsSubstring("probe.projection.noisy.sigma0"));
}

TEST_CASE("NN block diagnostics identify the source of shared and Agent-specific fields", "[rfd0194][rfd0194_block]")
{
    EnsureNNInitialized();
    anet::test::LogCaptureGuard logs;
    const bool local = GENERATE(false, true);
    const std::string location = local ? "DefaultDQNAgent.net.block.[Example]" : "net.block.[Example]";
    anet::ConfigData data;
    data.Set(location + ".type", "CNBlock");
    data.Set("DefaultDQNAgent.net.branch.[feature].bind", "obs");
    data.Set("DefaultDQNAgent.net.branch.[feature].structure", "Example");
    data.Set("DefaultDQNAgent.net.body.output.[feature]", "feature");

    if (const int invalid = GENERATE(0, 1, 2); invalid == 0) {
        data.Set(location + ".cn.channels", 0);
        const anet::nn::NetworkConfig config(data, "DefaultDQNAgent.net");
        CHECK_THROWS_WITH(anet::nn::NetworkStructBuilder::Build(config, "Example", MakeTestModuleRandomSource()),
            Catch::Matchers::ContainsSubstring(location + ".cn.channels"));
    } else if (invalid == 1) {
        data.Set(location + ".cn.channels", "invalid");
        const anet::nn::NetworkConfig config(data, "DefaultDQNAgent.net");
        CHECK_THROWS_WITH(anet::nn::NetworkStructBuilder::Build(config, "Example", MakeTestModuleRandomSource()),
            Catch::Matchers::ContainsSubstring("key=" + location + ".cn.channels"));
    } else {
        data.Set(location + ".cn.channels", 8);
        data.Set(location + ".cn.channnels", 4);
        const anet::nn::NetworkConfig config(data, "DefaultDQNAgent.net");
        CHECK_THROWS_WITH(anet::nn::NetworkStructBuilder::Build(config, "Example", MakeTestModuleRandomSource()),
            Catch::Matchers::ContainsSubstring(location + ".cn.channnels = 4"));
    }
}

TEST_CASE("A missing block field uses the location that supplied the block type", "[rfd0194][rfd0194_block]")
{
    EnsureNNInitialized();
    anet::test::LogCaptureGuard logs;
    const int layers = GENERATE(0, 1, 2);
    anet::ConfigData data;
    data.Set("DefaultDQNAgent.net.branch.[feature].bind", "obs");
    data.Set("DefaultDQNAgent.net.branch.[feature].structure", "Example");
    data.Set("DefaultDQNAgent.net.body.output.[feature]", "feature");
    data.Set("net.block.[Example].type", "CNBlock");
    if (layers >= 1) data.Set("DefaultDQNAgent.net.block.[Example].cn.kernel_size", 3);
    if (layers == 2) data.Set("DefaultDQNAgent.net.block.[Example].type", "CNBlock");
    const auto* expected = layers == 2 ? "DefaultDQNAgent.net.block.[Example].cn.channels"
                                      : "net.block.[Example].cn.channels";
    const anet::nn::NetworkConfig config(data, "DefaultDQNAgent.net");
    CHECK_THROWS_WITH(anet::nn::NetworkStructBuilder::Build(config, "Example", MakeTestModuleRandomSource()),
        Catch::Matchers::ContainsSubstring(expected));
}

TEST_CASE("Linear reports one fatal for invalid forward configuration", "[rfd0194][rfd0194_linear]")
{
    EnsureNNInitialized();
    anet::ConfigData data;
    data.Set("net.block.[Linear].type", "Linear");
    data.Set("net.block.[Linear].linear.out_features", 3);
    data.Set("net.block.[Linear].noisy.enabled", true);
    data.Set("net.branch.[feature].bind", "obs");
    data.Set("net.branch.[feature].structure", "Linear");
    data.Set("net.body.output.[features]", "feature");
    data.Set("nn_forward.[selected].noisy.count", "invalid");
    const anet::TensorSpec spec{.type = anet::SpaceType::Vector, .shape = {2}, .dtype = torch::kFloat32};
    const auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
        anet::TensorSpecMap{{"obs", spec}}, nullptr, 1093);
    const anet::nn::NetworkForwardConfig config("nn_forward.[selected]", data.MakeSubConfigData("nn_forward").at("selected"));

    anet::test::LogCaptureGuard logs;
    CHECK_THROWS_WITH(network->CreateForwardExecutor(config, anet::nn::NetworkForwardClock::kContinuingRows, 0),
        Catch::Matchers::ContainsSubstring("nn_forward.[selected].noisy.count"));
    logs.Flush();
    CHECK(std::count_if(logs.Records().begin(), logs.Records().end(), [](const auto& record) {
        return record.level == wxLOG_Message && record.message.starts_with("Exception: ");
    }) == 1);
}

TEST_CASE("Instantiated network blocks reject unread config keys", "[nn][config][rfd0117]")
{
    EnsureNNInitialized();
    // module が読まないキーを、実際の構築の入口で拒否する。
    anet::ConfigData data;
    data.Set("net.block.[BadConv].type", std::string("Conv2d"));
    data.Set("net.block.[BadConv].out_channels", 32);
    data.Set("net.branch.[feature].bind", std::string("obs"));
    data.Set("net.branch.[feature].structure", std::string("BadConv"));
    data.Set("net.body.output.[feature]", std::string("feature"));
    const anet::nn::NetworkConfig config(data);
    // 別の読み口で既に読まれていても、この module のスキーマ検証は省かない。
    CHECK(config.block_configs.at("BadConv").config_data.Get<int>("out_channels") == 32);
    CHECK_THROWS_WITH(
        anet::nn::NetworkStructBuilder::Build(config, "BadConv", MakeTestModuleRandomSource()),
        Catch::Matchers::ContainsSubstring("BadConv")
        && Catch::Matchers::ContainsSubstring("Conv2d")
        && Catch::Matchers::ContainsSubstring("out_channels = 32")
        && Catch::Matchers::ContainsSubstring("conv.out_channels")
        && !Catch::Matchers::ContainsSubstring(", out_channels"));
}

TEST_CASE("Block schema rejects file defaults and type-only Run overrides", "[nn][config][rfd0117][block_schema_file]")
{
    EnsureNNInitialized();
    anet::test::LogCaptureGuard logs;
    const std::string assignment = GENERATE("?=", "=");
    const bool type_override = GENERATE(false, true);
    const bool referenced = GENERATE(false, true);
    CAPTURE(assignment, type_override, referenced);
    const auto directory = std::filesystem::current_path() / "out/test-tmp/rfd0117-block-schema";
    std::filesystem::create_directories(directory);
    const auto path = directory / "input.txt";
    {
        std::ofstream file(path);
        REQUIRE(file.good());
        // 実際のPropertiesとRun選択を通し、代入方法に依存しないことを確認する。
        file << "net.block.[Shared].type " << assignment << " Conv2d\n";
        file << "net.block.[Shared]." << (type_override ? "conv.out_channels" : "out_channels")
            << " " << assignment << " 32\n";
        file << "net.block.[Used].type = Dropout\nnet.block.[Used].dropout_rate = 0.0\n";
        file << "net.branch.[feature].bind = obs\nnet.branch.[feature].structure = "
            << (referenced ? "Shared" : "Used") << "\nnet.body.output.[feature] = feature\n";
        if (type_override) file << "run.@linear : net.block.[Shared].type = Linear\nrun.$ = run.@linear\n";
    }
    const anet::ConfigManager manager(path);
    const anet::nn::NetworkConfig config(manager.GetConfigData());
    if (referenced) {
        CHECK_THROWS_WITH(
            anet::nn::NetworkStructBuilder::Build(config, "Shared", MakeTestModuleRandomSource()),
            Catch::Matchers::ContainsSubstring("Shared")
            && Catch::Matchers::ContainsSubstring(type_override ? "Linear" : "Conv2d")
            && Catch::Matchers::ContainsSubstring(type_override ? "conv.out_channels = 32" : "out_channels = 32"));
    } else {
        CHECK_NOTHROW(anet::nn::NetworkStructBuilder::Build(config, "Used", MakeTestModuleRandomSource()));
        logs.Flush();
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 0);
    }
}


// ======================================================
// nn_trace の取得
// ======================================================

TEST_CASE("nn_trace capture respects exact and prefix requests", "[rfd0170][nn][capture]")
{
    const auto request = GENERATE(std::string("nn_trace/feature/00_Input"),
        std::string("nn_trace/feature/01_Conv2d_0"), std::string("nn_trace/feature/"), std::string("nn_trace/"));
    auto network = MakeTraceTestNetwork();
    const anet::TensorDict input{{"obs", torch::arange(8, torch::kFloat32).reshape({2, 1, 2, 2})}};
    anet::ForwardCapture capture({request});
    const auto actual = network->Forward(input, &capture);
    const auto entries = capture.GetAll(anet::nn::kNnTracePrefix);
    CHECK(entries.size() == (request.ends_with('/') ? 2 : 1));
    for (const auto& [key, value] : entries) {
        CHECK(key.starts_with(anet::nn::kNnTracePrefix));
        CHECK(value.sizes().vec() == std::vector<int64_t>{2, 1, 2, 2});
    }
    // branch の診断だけを要求したときは nn_trace を混ぜず、同じ出力を返す。
    anet::ForwardCapture branch({kRfd0170TraceFeature});
    const auto without_trace = network->Forward(input, &branch);
    CHECK(branch.GetAll(anet::nn::kNnTracePrefix).empty());
    CHECK(torch::equal(actual.At(kRfd0170TraceFeature), without_trace.At(kRfd0170TraceFeature)));
}


// ======================================================
// CompositeHeadFactory と Tanh（RFD0209）
// ======================================================

// 合成の Head のテストで使う名前。Network の入力、branch、Body の出力のキー、Head の出力のキー。
constexpr char kLeftInput[] = "left_input";

constexpr char kRightInput[] = "right_input";
constexpr char kSingleInput[] = "input";
constexpr char kSingleBody[] = "body";
constexpr char kLeftFeature[] = "left_feature";
constexpr char kRightFeature[] = "right_feature";
constexpr char kLogitsOutput[] = "logits";
constexpr char kValueOutput[] = "value";
constexpr char kSameOutput[] = "same";
constexpr char kEntryName[] = "a";
constexpr char kEntryFeature[] = "f";
constexpr char kTanhType[] = "Tanh";
constexpr int64_t kLeftInputSize = 4;
constexpr int64_t kRightInputSize = 2;
constexpr int64_t kLeftOutputSize = 3;

static std::shared_ptr<anet::nn::CompositeHeadFactory> MakeTwoPartHeadFactory(
    const std::string& first_output, const std::string& second_output)
{
    const anet::nn::WeightInitConfig init_config{ .mode = "xavier" };
    return std::make_shared<anet::nn::CompositeHeadFactory>(std::vector<anet::nn::CompositeHeadEntry>{
        { .name = "left", .feature_key = kLeftFeature,
          .factory = std::make_shared<anet::nn::LinearHeadFactory>(kLeftOutputSize, first_output, init_config) },
        { .name = "right", .feature_key = kRightFeature,
          .factory = std::make_shared<anet::nn::LinearHeadFactory>(1, second_output, init_config) } });
}

TEST_CASE("CompositeHeadFactory merges the outputs of named heads fed by their own feature keys",
    "[nn][head][composite_head][rfd0209]")
{
    EnsureNNInitialized();
    const auto device = GENERATE(torch::Device(torch::kCPU), torch::Device(torch::kCUDA, 0));
    if (device.is_cuda() && !torch::cuda::is_available()) SKIP("CUDA is unavailable");

    // 2 つの入力を、そのまま 2 つの branch として Head へ渡す。Head ごとに、受け取るキーの値だけが届く。
    anet::ConfigData config_data;
    config_data.Set("net.branch.[left_body].bind", kLeftInput);
    config_data.Set("net.branch.[left_body].structure", "");
    config_data.Set("net.branch.[right_body].bind", kRightInput);
    config_data.Set("net.branch.[right_body].structure", "");
    config_data.Set("net.body.output.[left_feature]", "left_body");
    config_data.Set("net.body.output.[right_feature]", "right_body");
    anet::TensorSpecMap input_specs;
    input_specs[kLeftInput] = anet::TensorSpec{
        .type = anet::SpaceType::Vector, .shape = { kLeftInputSize }, .dtype = torch::kFloat32 };
    input_specs[kRightInput] = anet::TensorSpec{
        .type = anet::SpaceType::Vector, .shape = { kRightInputSize }, .dtype = torch::kFloat32 };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(config_data), input_specs,
        MakeTwoPartHeadFactory(kLogitsOutput, kValueOutput), 0, device);

    // 出力は 1 つにまとまり、形は中の Head ごとに決まる。Body の出力が CUDA にあっても、中の Head が同じ device で作られる。
    constexpr int64_t kRows = 5;
    anet::TensorDict input{ { kLeftInput, torch::rand({ kRows, kLeftInputSize }).to(device) },
        { kRightInput, torch::rand({ kRows, kRightInputSize }).to(device) } };
    const auto output = network->Forward(input);
    REQUIRE(output.Contains(kLogitsOutput));
    REQUIRE(output.Contains(kValueOutput));
    CHECK(output.At(kLogitsOutput).sizes() == torch::IntArrayRef({ kRows, kLeftOutputSize }));
    CHECK(output.At(kValueOutput).sizes() == torch::IntArrayRef({ kRows, 1 }));

    // 片方の入力だけを変えると、その入力を受け取る Head の出力だけが変わる。
    anet::TensorDict changed = input;
    changed.Set(kRightInput, input.At(kRightInput) + 1.0f);
    const auto changed_output = network->Forward(changed);
    CHECK(torch::equal(output.At(kLogitsOutput), changed_output.At(kLogitsOutput)));
    CHECK_FALSE(torch::equal(output.At(kValueOutput), changed_output.At(kValueOutput)));

    // 中の Head は名前つきで登録され、parameter の名前で分けられる。
    const auto parameters = network->named_parameters(true);
    CHECK(HasKey(parameters, "head.left.linear.weight"));
    CHECK(HasKey(parameters, "head.right.linear.weight"));

    // 図の情報には、中の Head の出力が並ぶ。
    auto head = MakeTwoPartHeadFactory(kLogitsOutput, kValueOutput)->CreateHead(anet::TensorDict{
        { kLeftFeature, torch::ones({ 1, kLeftInputSize }) }, { kRightFeature, torch::ones({ 1, kRightInputSize }) } });
    const auto graph_info = head->GetGraphVizInfo();
    CHECK(graph_info.type == "CompositeHead");
    REQUIRE(graph_info.outputs.size() == 2);
    CHECK(graph_info.outputs[0].name == kLogitsOutput);
    CHECK(graph_info.outputs[1].name == kValueOutput);
}

TEST_CASE("CompositeHeadFactory shares one body between heads when their feature keys name the same branch",
    "[nn][head][composite_head][rfd0209]")
{
    EnsureNNInitialized();
    anet::ConfigData config_data;
    config_data.Set("net.block.[Linear].type", kLinearType);
    config_data.Set("net.block.[Linear].linear.out_features", 6);
    config_data.Set("net.branch.[body].bind", kSingleInput);
    config_data.Set("net.branch.[body].structure", kLinearType);
    config_data.Set("net.body.output.[left_feature]", kSingleBody);
    config_data.Set("net.body.output.[right_feature]", kSingleBody);
    anet::TensorSpecMap input_specs;
    input_specs[kSingleInput] = anet::TensorSpec{
        .type = anet::SpaceType::Vector, .shape = { kLeftInputSize }, .dtype = torch::kFloat32 };
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(config_data), input_specs,
        MakeTwoPartHeadFactory(kLogitsOutput, kValueOutput), 0, torch::Device(torch::kCPU));

    // 片方の Head の出力だけから勾配を作っても、共有の Body の parameter に勾配が届く。
    const auto output = network->Forward(anet::TensorDict{ { kSingleInput, torch::rand({ 3, kLeftInputSize }) } });
    output.At(kValueOutput).sum().backward();
    int64_t body_parameters_with_grad = 0;
    for (const auto& item : network->named_parameters(true)) {
        if (item.key().starts_with("body.") && item.value().grad().defined()) ++body_parameters_with_grad;
    }
    CHECK(body_parameters_with_grad > 0);
}

TEST_CASE("CompositeHeadFactory rejects invalid entries, missing feature keys and duplicate outputs",
    "[nn][head][composite_head][rfd0209]")
{
    EnsureNNInitialized();
    const auto linear = std::make_shared<anet::nn::LinearHeadFactory>(2, "out", anet::nn::WeightInitConfig{});
    using Entries = std::vector<anet::nn::CompositeHeadEntry>;

    // 組の一覧だけで決まる条件は、factory を作るときに止まる。
    CHECK_THROWS(anet::nn::CompositeHeadFactory(Entries{}));
    CHECK_THROWS(anet::nn::CompositeHeadFactory(
        Entries{ { .name = "", .feature_key = kEntryFeature, .factory = linear } }));
    CHECK_THROWS(anet::nn::CompositeHeadFactory(
        Entries{ { .name = "a.b", .feature_key = kEntryFeature, .factory = linear } }));
    CHECK_THROWS(anet::nn::CompositeHeadFactory(Entries{ { .name = kEntryName, .feature_key = "", .factory = linear } }));
    CHECK_THROWS(anet::nn::CompositeHeadFactory(
        Entries{ { .name = kEntryName, .feature_key = kEntryFeature, .factory = nullptr } }));
    CHECK_THROWS(anet::nn::CompositeHeadFactory(Entries{
        { .name = kEntryName, .feature_key = kEntryFeature, .factory = linear },
        { .name = kEntryName, .feature_key = "g", .factory = linear } }));

    // Body の出力に無いキーと、出力のキーの重複は、Head を作るときに止まる。
    const anet::TensorDict features{ { kLeftFeature, torch::ones({ 1, kLeftInputSize }) },
        { kRightFeature, torch::ones({ 1, kRightInputSize }) } };
    CHECK_THROWS(anet::nn::CompositeHeadFactory(
        Entries{ { .name = kEntryName, .feature_key = "missing", .factory = linear } }).CreateHead(features));
    CHECK_THROWS(MakeTwoPartHeadFactory(kSameOutput, kSameOutput)->CreateHead(features));
    CHECK_NOTHROW(MakeTwoPartHeadFactory(kLogitsOutput, kValueOutput)->CreateHead(features));
}

TEST_CASE("Tanh module applies the hyperbolic tangent in a configured network", "[nn][tanh][rfd0209]")
{
    EnsureNNInitialized();
    anet::ConfigData config_data;
    config_data.Set("net.block.[Tanh].type", kTanhType);
    config_data.Set("net.branch.[body].bind", kSingleInput);
    config_data.Set("net.branch.[body].structure", kTanhType);
    config_data.Set("net.body.output.[features]", kSingleBody);
    anet::TensorSpecMap input_specs;
    input_specs[kSingleInput] = anet::TensorSpec{ .type = anet::SpaceType::Vector, .shape = { 3 }, .dtype = torch::kFloat32 };
    // Head を付けない Network は、Body の出力をそのまま返す。
    auto network = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(config_data), input_specs,
        nullptr, 0, torch::Device(torch::kCPU));

    const auto input = torch::tensor({ { -2.0f, 0.0f, 0.5f }, { 3.0f, -0.1f, 10.0f } });
    const auto output = network->Forward(anet::TensorDict{ { kSingleInput, input } });
    CHECK(torch::allclose(output.At(anet::nn::kKey_DefaultOutput), input.tanh()));
}

TEST_CASE("Network traversal diagnostics and target copies match recorded values", "[rfd0211][nn]")
{
    // 同じ初期値から train forward、診断、target 更新をこの順で観測する。
    EnsureNNInitialized();
    constexpr char kSpectralMode[] = "spectral";
    constexpr char kLinear[] = "Linear";
    constexpr char kObservation[] = "obs";
    constexpr char kFeature[] = "feature";
    const std::string mode = GENERATE_COPY(std::string(kSpectralMode), std::string("spectral_cap"));
    const auto build = [&](int seed) {
        torch::manual_seed(seed);
        anet::ConfigData data;
        data.Set("net.block.[Linear].type", kLinear);
        data.Set("net.block.[Linear].linear.out_features", 3);
        data.Set("net.block.[Linear].weight_norm.mode", mode);
        data.Set("net.block.[Linear].noisy.enabled", true);
        data.Set("net.branch.[feature].bind", kObservation);
        data.Set("net.branch.[feature].structure", kLinear);
        data.Set("net.branch.[readout].bind", kFeature);
        data.Set("net.branch.[readout].structure", kLinear);
        data.Set("net.body.output.[values]", "readout");
        const anet::TensorSpec spec{.type = anet::SpaceType::Vector, .shape = {2}, .dtype = torch::kFloat32};
        auto net = anet::nn::NetworkBuilder::BuildNetwork(anet::nn::NetworkConfig(data),
            anet::TensorSpecMap{{kObservation, spec}}, nullptr, seed, torch::Device(torch::kCPU));
        net->register_buffer("integer_counter", torch::tensor({seed}, torch::kInt64));
        return net;
    };
    torch::NoGradGuard no_grad;
    const auto source = build(9123);
    const auto target = build(817);
    anet::json actual;
    actual["dot"] = source->MakeGraphViz(anet::nn::NetworkGraphVizConfig{})->ToDotString();
    const auto spectral = source->GetSpectralNormEntries();
    REQUIRE(spectral.size() == 2);
    for (const auto& entry : spectral) actual["spectral"].push_back(entry.name);
    const auto noisy = source->GetNoisyParameterEntries();
    REQUIRE_FALSE(noisy.empty());
    for (const auto& entry : noisy) {
        actual["noisy"].push_back({entry.branch, entry.is_bias, anet::test::RecordTensor(entry.mean),
            anet::test::RecordTensor(entry.sigma)});
    }
    const anet::TensorDict inputs(kObservation, torch::tensor({{0.125f, -2.0f}, {-1.5f, 0.75f}}));
    source->train();
    actual["forward"] = anet::test::RecordTensor(source->Forward(inputs).At("values"));
    if (mode == kSpectralMode) spectral.front().weight.zero_();
    const auto norm = source->ComputeParameterNormSplit(kFeature);
    for (const auto& value : {norm.feature, norm.readout, norm.feature_effective, norm.readout_effective,
             norm.sigma_feature_max, norm.sigma_readout_max, norm.invalid_count}) {
        actual["norms"].push_back(anet::test::RecordTensor(value));
    }
    actual["validity"] = anet::test::RecordTensor(source->ComputeSpectralNormValidity());
    actual["statistics"] = anet::test::RecordTensor(source->ComputeNoisyParameterStatistics(kFeature));
    const auto record_target = [&] (const std::string& phase) {
        for (const auto& item : target->named_parameters()) {
            actual[phase]["parameters"][item.key()] = anet::test::RecordTensor(item.value());
        }
        for (const auto& item : target->named_buffers()) {
            actual[phase]["buffers"][item.key()] = anet::test::RecordTensor(item.value());
        }
    };
    source->SoftCopyTo(*target, 0.001);
    record_target("soft");
    source->CopyTo(*target);
    record_target("hard");
    anet::test::CheckRecordedValues("network-" + mode, actual);
}
