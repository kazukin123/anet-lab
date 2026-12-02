// probe.cpp

#include "anet/probe.hpp"
#include <sstream>
#include <utility>
#include "anet/log.hpp"
#include "anet/profile.hpp"
#include "anet/str_util.hpp"
#include "rl_impl.hpp"

using namespace anet::rl;
namespace LOG = anet::log;

static std::optional<std::string> GetObservationSpecKey(const std::string& key)
{
    for (const auto* base : {BatchExperience::STATE_OBS, BatchExperience::NEXT_STATE_OBS,
        ReplayBuffer::STATE_OBS, ReplayBuffer::NEXT_STATE_OBS}) {
        if (const auto parts = anet::rl::detail::SplitObservationKey(key, base)) {
            if (parts->kind == anet::rl::detail::ObservationKeyParts::Kind::WHOLE) return ObsKeys::kVector;
            return parts->subkey;
        }
    }
    return std::nullopt;
}

TensorVectorProbe::TensorVectorProbe(
    Source source, const std::string& key, int index,
    const anet::rl::StateSpec* state_spec, const anet::rl::ActionSpec* action_spec,
    std::optional<float> min_override, std::optional<float> max_override,
    std::optional<std::string> name)
    : source_(source), key_(key), index_(index)
{
    std::optional<std::string> name_spec;

    const auto obs_spec_key = GetObservationSpecKey(key_);
    if (state_spec != nullptr && index_ >= 0 && obs_spec_key.has_value() && state_spec->obs_spec.count(*obs_spec_key) > 0) {
        const auto& tspec = state_spec->obs_spec.at(*obs_spec_key);
        ANET_ASSERT(index_ < (int)tspec.CalcFlattenDim());

        min_ = tspec.GetMin(index_);
        max_ = tspec.GetMax(index_);
        if (index_ < tspec.labels.size()) {
            name_spec = tspec.labels[index_];
        }
    } else if (action_spec && !action_spec->is_discrete) {
        if (index_ >= 0) {
            ANET_CHECK_MSG(static_cast<size_t>(index_) < action_spec->dims.size(), "Invalid action dimension " << index_
                << "; expected index below " << action_spec->dims.size());
            const auto& dim = action_spec->dims[index_];
            min_ = dim.min_value;
            max_ = dim.max_value;
            name_spec = dim.name;
        }
    } else if (action_spec != nullptr) {
        //  ActionSpec では index_ は使わない（離散を想定）
        // ActionSpec から範囲を取る（離散を想定）
        ANET_ASSERT(action_spec->is_discrete);

        //  離散 [0, n_actions-1]
        const int n_actions = action_spec->GetNumActions();
        ANET_ASSERT(n_actions > 0);
        min_ = 0.0f;
        max_ = static_cast<float>(n_actions - 1);
        if (source == Source::EXPERIENCE) {
            ANET_CHECK_MSG(index_ < 0 || index_ < action_spec->value_labels.size(), "Invalid index:" << index_);
            if (index_ >= 0) name_spec = action_spec->value_labels[index_];
        } else {
            ANET_CHECK(index < action_spec->value_labels.size());
            name_spec = action_spec->value_labels[index];
        }
    }

    // min/max の明示指定があればそれを最優先
    if (min_override.has_value()) {
        min_ = min_override;
    }
    if (max_override.has_value()) {
        max_ = max_override;
    }

    if (name.has_value()) {
        name_ = *name;
    } else {
        std::stringstream ss;
        ss << key_ << "[" << index_ << "]";
        if (name_spec.has_value()) {
            ss << "(" << *name_spec + ")";
        }
        name_ = ss.str();
    }

    // minだけ指定、maxだけ指定でもOK
}

std::optional<std::vector<float>> TensorVectorProbe::GetVector(const UpdateEvent& event) const
{
    ANET_PROFILE_FUNC();

    ANET_PROFILE_SCOPE(get_tensor_vector);

    auto opt_vec = source_ == Source::EXPERIENCE
        ? event.experience.GetTensorVector(key_) : event.agent->GetTensorVector(key_);
    if (!opt_vec.has_value()) {
        if (source_ == Source::EXPERIENCE) {
            LOG::warn_once(GetName()) << "TensorVectorProbe::GetVector() failed to get value. name=" << GetName()
                << " key=" << key_ << "; expected a tensor vector.";
        }
        return std::nullopt;
    }

    ANET_PROFILE_SCOPE_NEXT(dump);
    const auto& tvec = opt_vec.value();
    std::vector<float> out;

    // ---- index 指定なし：flatten して全て連結 ----
    if (index_ < 0) {
        for (const auto& t : tvec) {
            torch::Tensor flat = t.flatten().to(torch::kCPU);
            auto dtype = flat.dtype();

            ANET_ASSERT(dtype == torch::kFloat32 ||
                dtype == torch::kInt64 ||
                dtype == torch::kBool);

            const int64_t n = flat.size(0);
            const size_t old = out.size();
            out.resize(old + n);

            if (dtype == torch::kFloat32) {
                std::memcpy(out.data() + old, flat.data_ptr<float>(), n * sizeof(float));
            } else if (dtype == torch::kInt64) {
                const int64_t* src = flat.data_ptr<int64_t>();
                float* dst = out.data() + old;
                for (int64_t i = 0; i < n; i++)
                    dst[i] = static_cast<float>(src[i]);
            } else if (dtype == torch::kBool) {
                const bool* src = flat.data_ptr<bool>();
                float* dst = out.data() + old;
                for (int64_t i = 0; i < n; i++)
                    dst[i] = src[i] ? 1.0f : 0.0f;
            }
        }

        return out;
    }

    ANET_PROFILE_SCOPE_NEXT(extract);
    out.reserve(1024); // optional
    for (const auto& t : tvec) {
        ANET_LOG_DEBUG("t=" << anet::ToDefString(t));

        // t must be 2-D (ReplayBuffer)
        ANET_ASSERT_SHAPE(t, { ANET_SHAPE_ANY, ANET_SHAPE_ANY });
        ANET_ASSERT(t.dim() == 2);   // [rows, D]

        const int64_t rows = t.size(0);
        const int64_t dim = t.size(1);

        ANET_ASSERT(index_ < dim);

        // 1列だけ抽出
        torch::Tensor col = t.index({
            torch::indexing::Slice(),
            index_
            }).to(torch::kCPU);  // [rows]
        if (!col.is_contiguous()) {
            col = col.contiguous();
        }

        auto dtype = col.dtype();
        ANET_ASSERT(dtype == torch::kFloat32 || dtype == torch::kInt64 || dtype == torch::kBool);

        const int64_t n = col.size(0);
        const size_t old = out.size();
        out.resize(old + n);

        float* dst = out.data() + old;

        if (dtype == torch::kFloat32) {
            std::memcpy(dst, col.data_ptr<float>(), n * sizeof(float));
        } else if (dtype == torch::kInt64) {
            const int64_t* src = col.data_ptr<int64_t>();
            for (int64_t i = 0; i < n; i++)
                dst[i] = static_cast<float>(src[i]);
        } else { // bool
            const bool* src = col.data_ptr<bool>();
            for (int64_t i = 0; i < n; i++)
                dst[i] = src[i] ? 1.0f : 0.0f;
        }
    }

    return out;
}


// ======================================================
// StateSweepProcessor
// ======================================================

static const anet::TensorSpec& RequireSweepObservationSpec(
    const anet::rl::StateSpec& state_spec, const std::string& obs_key, const std::string& config_key)
{
    const auto it = state_spec.obs_spec.find(obs_key);
    if (it == state_spec.obs_spec.end()) {
        ANET_SYSTEM_ERROR("StateSweepProcessor: unknown sweep observation. " << config_key << "=" << obs_key);
    }

    const auto& spec = it->second;
    if (spec.type != anet::SpaceType::Vector) {
        ANET_SYSTEM_ERROR("StateSweepProcessor: sweep observation must be SpaceType::Vector. " << config_key << "=" << obs_key);
    }

    const auto flat_dim = spec.CalcFlattenDim();
    if (flat_dim < 1) {
        ANET_SYSTEM_ERROR("StateSweepProcessor: sweep observation has empty flatten dimension. " << config_key << "=" << obs_key);
    }

    return spec;
}

static void ValidateSweepIndex(const std::string& axis, const std::string& obs_key, const std::string& obs_config_key,
    int index, const std::string& index_config_key, int64_t flat_dim)
{
    if (index < 0 || static_cast<int64_t>(index) >= flat_dim) {
        ANET_SYSTEM_ERROR(
            "StateSweepProcessor: sweep index out of range. axis=" << axis
            << " " << obs_config_key << "=" << obs_key
            << " " << index_config_key << "=" << index
            << " expected=[0," << (flat_dim - 1) << "]");
    }
}

static std::vector<int64_t> MakeBatchedShape(int64_t batch_size, const anet::TensorSpec& spec)
{
    std::vector<int64_t> shape;
    shape.reserve(spec.shape.size() + 1);
    shape.push_back(batch_size);
    shape.insert(shape.end(), spec.shape.begin(), spec.shape.end());
    return shape;
}

StateSweepProcessor::StateSweepProcessor(
    const anet::rl::StateSpec& state_spec,
    int x_index,
    int y_index,
    ValueExtractFunction value_extract_fn,
    std::string obs_key,
    const torch::Device& device,
    std::optional<torch::Tensor> base_state,
    std::optional<float> x_min_override, std::optional<float> x_max_override,
    std::optional<float> y_min_override, std::optional<float> y_max_override, const ConfigFullKeyTable& full_keys)
    : state_spec_(state_spec)
    , device_(device)
    , obs_key_(std::move(obs_key))
    , x_index_(x_index)
    , y_index_(y_index)
    , value_extract_fn_(value_extract_fn)
{
    const auto obs_config_key = full_keys.GetFullKey("obs_key");
    const auto& sweep_spec = RequireSweepObservationSpec(state_spec_, obs_key_, obs_config_key);
    const int64_t flat_size = sweep_spec.CalcFlattenDim();
    ValidateSweepIndex("x", obs_key_, obs_config_key, x_index_, full_keys.GetFullKey("x_index"), flat_size);
    ValidateSweepIndex("y", obs_key_, obs_config_key, y_index_, full_keys.GetFullKey("y_index"), flat_size);

    if (base_state.has_value()) {
        auto base = base_state.value().flatten();
        if (base.numel() != flat_size) {
            ANET_SYSTEM_ERROR(
                "StateSweepProcessor: base_state flatten size mismatch. " << obs_config_key << "=" << obs_key_
                << " actual=" << base.numel()
                << " expected=" << flat_size);
        }
        base_flatten_ = base.to(torch::kFloat32).clone();
    } else {
        base_flatten_ = torch::zeros({ flat_size }, torch::kFloat32);
    }

    float xs_min = -1.0f;
    float xs_max = 1.0f;
    float ys_min = -1.0f;
    float ys_max = 1.0f;

    xs_min = sweep_spec.GetMin(x_index_).value_or(-1.0f);
    xs_max = sweep_spec.GetMax(x_index_).value_or(1.0f);
    ys_min = sweep_spec.GetMin(y_index_).value_or(-1.0f);
    ys_max = sweep_spec.GetMax(y_index_).value_or(1.0f);


    x_min_ = x_min_override.value_or(xs_min);
    x_max_ = x_max_override.value_or(xs_max);
    y_min_ = y_min_override.value_or(ys_min);
    y_max_ = y_max_override.value_or(ys_max);
}


// ======================================================
// ISweepInputGenerator
// ======================================================

void StateSweepProcessor::ApplyGridSize(int width, int height)
{
    if (width > 0) grid_w_ = width;
    if (height> 0) grid_h_ = height;
}

std::pair<int, int> StateSweepProcessor::GetGridSize() const
{
    return { grid_w_, grid_h_ };
}

anet::TensorDict StateSweepProcessor::BuildInputTensor()
{
    ANET_ASSERT(grid_w_ > 0);
    ANET_ASSERT(grid_h_ > 0);

    const int64_t flat_size = base_flatten_.size(0);
    const int64_t grid_num = static_cast<int64_t>(grid_w_) * static_cast<int64_t>(grid_h_);

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);

    // base_flatten_ を device に移動し、全セル分に複製
    torch::Tensor base = base_flatten_.to(opts);
    torch::Tensor batch = base.unsqueeze(0).repeat({ grid_num, 1 });

    // X軸補間値作成
    torch::Tensor xs;
    if (grid_w_ > 1) {
        xs = torch::linspace(0.0f, 1.0f, grid_w_, opts);
    } else {
        xs = torch::zeros({ 1 }, opts);
    }
    torch::Tensor xv = x_min_ + xs * (x_max_ - x_min_);
    xv = xv.repeat({ grid_h_ });

    // Y軸補間値作成
    torch::Tensor ys;
    if (grid_h_ > 1) {
        //ys = torch::linspace(1.0f, 0.0f, grid_h_, opts);    // Y軸反転
        ys = torch::linspace(0.0f, 1.0f, grid_h_, opts);    // Y軸反転
    } else {
        ys = torch::zeros({ 1 }, opts);
    }
    torch::Tensor yv = y_min_ + ys * (y_max_ - y_min_);
    yv = yv.repeat_interleave(grid_w_);

    // 行インデックス [0 .. grid_num-1]
    torch::Tensor idx = torch::arange(
        grid_num, torch::TensorOptions().dtype(torch::kLong).device(device_));

    // 指定された state index へ X/Y 値を上書き
    batch.index_put_({ idx, static_cast<int64_t>(x_index_) }, xv);
    batch.index_put_({ idx, static_cast<int64_t>(y_index_) }, yv);

    // Shape 検証
    ANET_ASSERT_SHAPE(batch, { grid_num, flat_size });

    anet::TensorDict out;
    for (const auto& kv : state_spec_.obs_spec) {
        const auto& key = kv.first;
        const auto& spec = kv.second;
        const auto shape = MakeBatchedShape(grid_num, spec);

        if (key == obs_key_) {
            // sweep対象 key だけ格子値を流し、それ以外は固定値として zeros にする。
            out.Set(key, batch.reshape(shape));
        } else {
            out.Set(key, torch::zeros(shape, torch::TensorOptions().dtype(spec.dtype).device(device_)));
        }
    }

    return out;
}

ExtractResult StateSweepProcessor::Extract(const torch::Tensor& batched_out,
    const std::unordered_set<std::string>& required_labels)
{
    const int64_t grid_num = static_cast<int64_t>(grid_w_) * static_cast<int64_t>(grid_h_);
    ANET_ASSERT_SHAPE(batched_out, { grid_num, ANET_SHAPE_ENDANY });

    auto extract_result = value_extract_fn_(batched_out, required_labels);
    ANET_ASSERT_SHAPE(extract_result.grid, { grid_num });

    return extract_result;
}

//struct ExtractResult {
//    torch::Tensor grid;                          // HeatMap 用
//    std::vector<std::string> labels;             // それぞれの scalar 名
//    std::vector<torch::Tensor> scalars;          // 個別 scalar 値（GPU Tensor）
//};

// ==== Extractors

namespace anet::rl::extractor {

    namespace {
        struct Reduction {
            const char* name;
            bool zero_singleton;
            torch::Tensor (*per_row)(const torch::Tensor&);
            torch::Tensor (*overall)(const torch::Tensor&);
        };

    }

    constexpr Reduction kMean{
        .name = "mean", .zero_singleton = false,
        .per_row = [](const torch::Tensor& t) { return t.mean(1); },
        .overall = [](const torch::Tensor& t) { return t.mean(); }
    };
    constexpr Reduction kReductions[] = {
        {.name = "max", .zero_singleton = false,
         .per_row = [](const torch::Tensor& t) { return std::get<0>(t.max(1)); },
         .overall = [](const torch::Tensor& t) { return t.max(); }},
        {.name = "min", .zero_singleton = false,
         .per_row = [](const torch::Tensor& t) { return std::get<0>(t.min(1)); },
         .overall = [](const torch::Tensor& t) { return t.min(); }},
        {.name = "std", .zero_singleton = true,
         .per_row = [](const torch::Tensor& t) { return t.std(1); },
         .overall = [](const torch::Tensor& t) { return t.std(); }},
        {.name = "argmax", .zero_singleton = true,
         .per_row = [](const torch::Tensor& t) { return t.argmax(1).to(torch::kFloat); },
         .overall = [](const torch::Tensor& t) { return t.max(); }}
    };

    IdxExtractor SelectIdxExtractor(const std::string& name)
    {
        const Reduction* selected = &kMean;
        for (const auto& reduction : kReductions) {
            if (name == reduction.name) {
                selected = &reduction;
                break;
            }
        }
        return [selected](const torch::Tensor& tensor, const std::unordered_set<std::string>&, int index) -> ExtractResult {
            const auto values = index < 0 ? tensor.flatten(1) : tensor.select(1, index);
            auto grid = values;
            if (values.dim() != 1) grid = selected->per_row(values);
            else if (selected->zero_singleton) grid = torch::zeros_like(values);
            return {.grid = grid, .labels = {selected->name}, .scalars = {selected->overall(grid)}};
        };
    }
}
