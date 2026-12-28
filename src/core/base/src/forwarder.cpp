#include "anet/forwarder.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <mutex>
#include "anet/init.hpp"
#include "anet/log.hpp"
#include "anet/profile.hpp"
#include "anet/rl.hpp"
#include "anet/str_util.hpp"
#include "anet/graphviz.hpp"
#include "anet/scaler.hpp"

using namespace anet;

// ======================================================
// ForwardCapture
// ======================================================

// 完全一致と末尾スラッシュの接頭辞は、同じ要求判定を共有する。
static bool MatchesCaptureRequest(std::string_view request, std::string_view key)
{
    return request.ends_with('/') ? key.starts_with(request) : key == request;
}

ForwardCapture::ForwardCapture(std::vector<std::string> requests)
    : requests_(std::move(requests)) {}

bool ForwardCapture::Wants(std::string_view key) const
{
    return std::ranges::any_of(requests_, [key](const auto& request) { return MatchesCaptureRequest(request, key); });
}

bool ForwardCapture::WantsAny(std::string_view prefix) const
{
    return std::any_of(requests_.begin(), requests_.end(), [prefix](const auto& request) {
        return std::string_view(request).starts_with(prefix)
            || (request.ends_with('/') && prefix.starts_with(request));
    });
}

void ForwardCapture::Add(std::string_view key, torch::Tensor value)
{
    // 要求外と二重書込みを発生点で検出し、上書きで不整合を隠さない。
    if (!Wants(key)) ANET_SYSTEM_ERROR("ForwardCapture: unrequested key='" << key << "'.");
    if (std::ranges::any_of(entries_, [key](const auto& entry) { return entry.first == key; })) {
        ANET_SYSTEM_ERROR("ForwardCapture: duplicate key='" << key << "'; expected one Tensor per key.");
    }
    entries_.emplace_back(std::string(key), std::move(value));
}

torch::Tensor ForwardCapture::Get(std::string_view key) const
{
    for (const auto& [name, value] : entries_) if (name == key) return value;
    return {};
}

std::vector<ForwardCapture::Entry> ForwardCapture::GetAll(std::string_view prefix) const
{
    // 順序は実行順のままとし、mapの辞書順へ並べ替えない。
    std::vector<Entry> result;
    for (const auto& entry : entries_) if (entry.first.starts_with(prefix)) result.push_back(entry);
    return result;
}

std::vector<std::string> ForwardCapture::Unfulfilled() const
{
    std::vector<std::string> result;
    for (const auto& request : requests_) {
        if (!std::ranges::any_of(entries_, [&](const auto& entry) { return MatchesCaptureRequest(request, entry.first); })) {
            result.push_back(request);
        }
    }
    return result;
}

void ForwardCapture::Reset()
{
    entries_.clear();
}


// ======================================================
// Forwarder 部品の設定
// ======================================================

constexpr char kFrameStackType[] = "FrameStack";
constexpr char kPrevActionType[] = "PrevAction";
constexpr char kSeriesType[] = "Series";
constexpr char kPreviousActionKey[] = "prev_action";
constexpr char kRepeatFirstMode[] = "repeat_first";
constexpr char kDropKeysType[] = "DropKeys";
constexpr char kNormalizeType[] = "Normalize";
constexpr char kSetSpecType[] = "SetSpec";
constexpr char kNoneMode[] = "none";
constexpr char kConstantMode[] = "constant";
constexpr char kRunningMode[] = "running";
constexpr char kAllKeys[] = "all";
constexpr char kListedKeys[] = "listed";
constexpr char kKeepMode[] = "keep";
constexpr char kSetMode[] = "set";
constexpr char kScaledValue[] = "Scaled";
constexpr char kUnscaledValue[] = "Unscaled";

namespace {

    enum class BlockConfigRead { Keys, Values };

    class ForwarderBlockConfig : public Config {
    protected:
        ForwarderBlockConfig(const ConfigData& data, BlockConfigRead read) : Config(data, ""), read_(read) {}
        template<typename T>
        void ReadConfig(const ConfigData& data, const std::string& key, T& value)
        {
            if (ReadsValues()) Config::ReadConfig(data, key, value);
            else (void)data.Get(key);
        }
        bool ReadsValues() const { return read_ == BlockConfigRead::Values; }
    private:
        BlockConfigRead read_;
    };

    struct ForwarderBuilderConfig final : Config {
        std::string structure;
        ForwarderBuilderConfig(const ConfigData& config_data, const std::string& prefix) : Config(config_data, prefix)
        {
            ANET_READ_CONFIG(config_data, structure);
        }
    };

    struct DropKeysBlockConfig final : ForwarderBlockConfig {
        std::vector<std::string> keys;
        DropKeysBlockConfig(const ConfigData& data, BlockConfigRead read) : ForwarderBlockConfig(data, read)
        {
            ANET_READ_CONFIG(data, keys);
        }
    };

    struct NormalizeBlockConfig final : ForwarderBlockConfig {
        std::string mode = kRunningMode;
        struct {
            std::vector<float> mean;
            std::vector<float> std;
            bool use_clipping = true;
            float clip_range = 10.0f;
        } constant;
        struct {
            bool use_clipping = true;
            float clip_range = 10.0f;
            bool use_centering = false;
            float epsilon = 1.0f;
            bool use_robust_update = true;
            int robust_warmup_count = 200;
            float robust_std_threshold = 5.0f;
            int post_process_type = rl::kPostProcessSymLog;
            float post_process_threshold = 10.0f;
        } running;

        NormalizeBlockConfig(const ConfigData& data, BlockConfigRead read) : ForwarderBlockConfig(data, read)
        {
            ANET_READ_CONFIG(data, mode);
            ANET_READ_CONFIG(data, constant.mean);
            ANET_READ_CONFIG(data, constant.std);
            ANET_READ_CONFIG(data, constant.use_clipping);
            ANET_READ_CONFIG(data, constant.clip_range);
            ANET_READ_CONFIG(data, running.use_clipping);
            ANET_READ_CONFIG(data, running.clip_range);
            ANET_READ_CONFIG(data, running.use_centering);
            ANET_READ_CONFIG(data, running.epsilon);
            ANET_READ_CONFIG(data, running.use_robust_update);
            ANET_READ_CONFIG(data, running.robust_warmup_count);
            ANET_READ_CONFIG(data, running.robust_std_threshold);
            ANET_READ_CONFIG(data, running.post_process_type);
            ANET_READ_CONFIG(data, running.post_process_threshold);
        }
    };

    struct NamedBlockConfig final : Config {
        NamedBlockConfig(std::string block_name, ConfigData scope)
            : Config(scope, ""), name(std::move(block_name)), config(std::move(scope))
        {
            ANET_READ_CONFIG(config, type);
        }

        std::string name;
        std::string type;
        ConfigData config;
    };

}

static std::vector<std::string> SortedSpecKeys(const TensorSpecMap& specs)
{
    std::vector<std::string> keys;
    for (const auto& [key, spec] : specs) keys.push_back(key);
    std::ranges::sort(keys);
    return keys;
}

static rl::ObservationNormalizerConfig MakeConstantNormalizationConfig(const NormalizeBlockConfig& config)
{
    rl::ObservationNormalizerConfig result{
        .use_clipping = config.constant.use_clipping,
        .clip_range = config.constant.clip_range,
        .constant_mean = config.constant.mean,
        .constant_std = config.constant.std,
        .use_dynamic_scaling = false,
        .full_keys = config.GetFullKeys().Extract("constant"),
    };
    result.full_keys.CopyFieldFrom("constant_mean", config.GetFullKeys(), "constant.mean");
    result.full_keys.CopyFieldFrom("constant_std", config.GetFullKeys(), "constant.std");
    return result;
}

static rl::ObservationNormalizerConfig MakeRunningNormalizationConfig(const NormalizeBlockConfig& config)
{
    return {
        .use_clipping = config.running.use_clipping,
        .clip_range = config.running.clip_range,
        .use_centering = config.running.use_centering,
        .epsilon = config.running.epsilon,
        .use_robust_update = config.running.use_robust_update,
        .robust_warmup_count = config.running.robust_warmup_count,
        .robust_std_threshold = config.running.robust_std_threshold,
        .post_process_type = config.running.post_process_type,
        .post_process_threshold = config.running.post_process_threshold,
        .full_keys = config.GetFullKeys().Extract("running"),
    };
}

static void ValidateNormalizationConstants(const std::vector<float>& values, const std::string& field,
    const TensorSpecMap& frame_specs)
{
    if (values.empty()) return;
    for (const auto& [key, spec] : frame_specs) {
        const auto expected = spec.CalcFlattenDim();
        if (std::ssize(values) != expected) {
            ANET_SYSTEM_ERROR("Invalid " << field << " for Frame key='" << key << "': got " << values.size()
                << " values; expected " << expected << ".");
        }
    }
}

static std::vector<NamedBlockConfig> ReadNamedBlocks(const ConfigData& config_data,
    const std::string& block_prefix, const std::vector<std::string>& names)
{
    // structure に列挙された名前だけを解決し、選ばれた各ブロックの型を検査する。
    const auto blocks = config_data.MakeSubConfigData(block_prefix);
    std::vector<std::string> selected_keys;
    std::vector<NamedBlockConfig> result;
    for (const auto& name : names) {
        auto selected_key = block_prefix + ".[" + name + "]";
        const auto found = blocks.find(name);
        if (found == blocks.end()) {
            ANET_SYSTEM_ERROR("Missing forwarder block '" << name << "'; expected "
                << config_data.GetFullKey(selected_key + ".type") << ".");
        }
        result.emplace_back(name, found->second.CreateReadScope());
        selected_keys.push_back(std::move(selected_key));
    }
    // 未使用の定義を区別できるよう、実体化した項目を設定カタログに記録する。
    config_data.MarkInventory(block_prefix, selected_keys);
    return result;
}

namespace {

    struct ForwarderFactories {
        static ForwarderFactories& Get()
        {
            static ForwarderFactories factories;
            return factories;
        }
        std::mutex mutex;
        std::unordered_map<std::string, std::shared_ptr<ForwarderModuleFactory>> by_type;
    };

    class PassThroughForwarder final : public SpecForwarder {
    public:
        explicit PassThroughForwarder(const TensorSpecMap& specs) : specs_(specs) {}
    public:
        const TensorSpecMap& GetInputSpecs() const override { return specs_; }
        const TensorSpecMap& GetOutputSpecs() const override { return specs_; }
        bool ReadsInput(const std::string&) const override { return false; }
        bool UpdatesStateFromInput() const override { return false; }
        TensorDict Forward(const TensorDict& input, ForwardCapture*) override { return input; }
    private:
        TensorSpecMap specs_;
    };

    struct BuiltForwarderBlock {
        std::string name;
        std::string type;
        seed_t seed;
        std::shared_ptr<SpecForwarder> forwarder;
    };

    class BuiltForwarder final : public SpecForwarder {
    public:
        BuiltForwarder(ForwardKind kind, TensorSpecMap input_specs, std::vector<BuiltForwarderBlock> blocks,
            std::vector<SeriesRange> ranges)
            : kind_(std::move(kind)), input_specs_(std::move(input_specs)), blocks_(std::move(blocks)),
              ranges_(std::move(ranges)) {}
    public:
        const TensorSpecMap& GetInputSpecs() const override { return input_specs_; }
        std::vector<SeriesRange> GetRequiredSeries() const override { return ranges_; }
        const TensorSpecMap& GetOutputSpecs() const override
        {
            return blocks_.empty() ? input_specs_ : blocks_.back().forwarder->GetOutputSpecs();
        }
        bool ReadsInput(const std::string& key) const override
        {
            // 途中で落としたキーを後続の部品が必要とすることはない。
            return std::ranges::any_of(blocks_, [&](const auto& block) {
                return block.forwarder->GetInputSpecs().contains(key) && block.forwarder->ReadsInput(key);
            });
        }
        bool UpdatesStateFromInput() const override
        {
            return std::ranges::any_of(blocks_, [](const auto& block) {
                return block.forwarder->UpdatesStateFromInput();
            });
        }
        TensorDict Forward(const TensorDict& input, ForwardCapture* capture) override
        {
            ANET_PROFILE_FUNC();
            if (blocks_.empty()) return input;
            auto output = blocks_.front().forwarder->Forward(input, capture);
            for (std::size_t index = 1; index < blocks_.size(); ++index) {
                output = blocks_[index].forwarder->Forward(output, capture);
            }
            return output;
        }
        std::unique_ptr<graphviz::GraphViz> MakeGraphViz(bool detail) const override
        {
            // 組み立て順が見えるよう、入力・各部品・出力を直列につなぐ。
            auto graph = std::make_unique<graphviz::Tree>(kind_, graphviz::LayoutDirection::LeftToRight);
            std::string previous = "input";
            AddSpecs(graph->AddNode(previous).label.SetTitle(previous), input_specs_, detail);
            for (std::size_t index = 0; index < blocks_.size(); ++index) {
                const auto& block = blocks_[index];
                const auto id = "block_" + std::to_string(index);
                auto& label = graph->AddNode(id).label.SetTitle(block.name).AddAttr("type", block.type);
                if (detail) {
                    label.AddAttr("seed", block.seed);
                    for (const auto& [key, value] : block.forwarder->GetGraphVizDetails()) label.AddAttr(key, value);
                    AddSpecs(label, block.forwarder->GetOutputSpecs(), true);
                }
                graph->AddEdge(previous, id);
                previous = id;
            }
            constexpr char kOutputNode[] = "output";
            AddSpecs(graph->AddNode(kOutputNode).label.SetTitle(kOutputNode), GetOutputSpecs(), detail);
            graph->AddEdge(previous, kOutputNode);
            return graph;
        }
    private:
        static void AddSpecs(graphviz::LabelData& label, const TensorSpecMap& specs, bool detail)
        {
            const auto keys = SortedSpecKeys(specs);
            label.AddAttr("keys", json(keys).dump());
            if (!detail) return;
            for (const auto& key : keys) {
                const auto spec = specs.at(key).ToJson();
                json summary;
                for (const auto* field : { TensorSpec::kShapeField, TensorSpec::kDtypeField,
                    TensorSpec::kScaleField, TensorSpec::kStackAxisField }) {
                    summary[field] = spec.at(field);
                }
                label.AddAttr(key, summary.dump());
            }
        }
    private:
        ForwardKind kind_;
        TensorSpecMap input_specs_;
        std::vector<BuiltForwarderBlock> blocks_;
        std::vector<SeriesRange> ranges_;
    };

}


// ======================================================
// Forwarder の構築
// ======================================================

struct ForwarderBuilder::Definition {
    struct Block {
        std::string name;
        std::string type;
        seed_t seed;
        std::shared_ptr<ForwarderModule> module;
    };
    std::optional<std::vector<ForwardKind>> forward_kinds;
    std::vector<Block> blocks;
};

std::unique_ptr<graphviz::GraphViz> SpecForwarder::MakeGraphViz(bool) const
{
    return {};
}

ForwarderRequest::ForwarderRequest(ForwardKind forward_kind, ConfigData options)
    : forward_kind_(std::move(forward_kind)), options_(std::move(options))
{
}

std::shared_ptr<SpecForwarder> anet::MakePassThroughForwarder(const TensorSpecMap& specs)
{
    return std::make_shared<PassThroughForwarder>(specs);
}

void anet::RegisterForwarderModuleFactory(const std::string& type_name,
    std::shared_ptr<ForwarderModuleFactory> factory)
{
    if (!factory) {
        ANET_SYSTEM_ERROR("Forwarder type='" << type_name << "' requires a factory.");
    }
    auto& factories = ForwarderFactories::Get();
    const std::lock_guard lock(factories.mutex);
    if (!factories.by_type.emplace(type_name, std::move(factory)).second) {
        ANET_SYSTEM_ERROR("Forwarder type='" << type_name << "' is already registered; expected unique type names.");
    }
}

ForwarderBuilder::ForwarderBuilder(const ConfigData& config_data, const std::string& config_prefix, seed_t seed)
    : definition_(std::make_unique<Definition>())
{
    // 並びに現れる名前と登録済みの型を対応付ける。
    const ForwarderBuilderConfig config(config_data, config_prefix);
    const auto names = SplitPipelineString(config.structure);
    const auto block_prefix = config_prefix.empty() ? "block" : config_prefix + ".block";
    const auto blocks = ReadNamedBlocks(config_data, block_prefix, names);
    std::vector<std::shared_ptr<ForwarderModuleFactory>> block_factories;
    for (const auto& block : blocks) {
        auto& factories = ForwarderFactories::Get();
        const std::lock_guard lock(factories.mutex);
        const auto factory = factories.by_type.find(block.type);
        if (factory == factories.by_type.end()) {
            ANET_SYSTEM_ERROR("Invalid " << block.config.GetFullKey("type") << "='" << block.type
                << "'; expected a registered Forwarder type.");
        }
        block_factories.push_back(factory->second);
    }
    // 各部品の対応用途から、並び全体で使える用途を絞る。
    for (const auto& factory : block_factories) {
        const auto kinds = factory->GetForwardKinds();
        if (!kinds) continue;
        auto& common_kinds = definition_->forward_kinds;
        if (common_kinds) {
            std::erase_if(*common_kinds, [&](const auto& kind) {
                return std::ranges::find(*kinds, kind) == kinds->end();
            });
        } else {
            common_kinds = kinds;
        }
    }
    // 設定値を検証する前に、どの部品でも読まれなかったキーを拒否する。
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        const auto& block = blocks[index];
        block_factories[index]->ReadConfigKeys(block.config);
        block.config.RequireAllKeysRead("type=" + block.type);
    }
    // 部品名ごとの seed で部品を生成し、設定された用途を照合する。
    const SeedMaker seed_maker(seed);
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        const auto& block = blocks[index];
        const ForwarderModuleContext context{
            .seed = seed_maker.MakeNamedSeed(block.name.c_str()),
            .forward_kinds = definition_->forward_kinds,
        };
        auto module = block_factories[index]->CreateModule(block.config, context);
        if (!module) {
            ANET_SYSTEM_ERROR("Forwarder factory " << block.config.GetFullKey("type") << "='" << block.type
                << "' returned an empty module for block '" << block.name << "'.");
        }
        definition_->blocks.push_back({ .name = block.name, .type = block.type, .seed = context.seed, .module = std::move(module) });
    }
    for (const auto& block : definition_->blocks) {
        block.module->ValidateForwardKinds(definition_->forward_kinds);
    }
}

ForwarderBuilder::~ForwarderBuilder() = default;

std::shared_ptr<SpecForwarder> ForwarderBuilder::BuildForwarder(const ForwarderRequest& request,
    const TensorSpecMap& input_specs, const TensorSpecMap& extra_specs) const
{
    // 依頼の用途と最初の入力 spec を確認する。
    if (input_specs.empty()) {
        ANET_SYSTEM_ERROR("ForwarderBuilder expected at least one input key, got 0.");
    }
    const auto& forward_kind = request.GetForwardKind();
    const auto& supported = definition_->forward_kinds;
    if (supported && std::ranges::find(*supported, forward_kind) == supported->end()) {
        ANET_SYSTEM_ERROR("ForwarderBuilder does not support ForwardKind='" << forward_kind
            << "'; supported kinds=" << json(*supported).dump() << ".");
    }
    // どの部品も、並びの位置によらず同じ一行分の spec から範囲を答える。
    std::vector<SeriesRange> ranges;
    if (forward_kind == rl::kForwardKindPerceptionFromSeries) {
        for (const auto& block : definition_->blocks) {
            for (auto& range : block.module->GetRequiredSeries(request, input_specs, extra_specs)) {
                const auto existing = std::ranges::find(ranges, range.name, &SeriesRange::name);
                if (existing == ranges.end()) ranges.push_back(std::move(range));
                else if (*existing != range)
                    ANET_SYSTEM_ERROR("Forwarder block=" << block.name << " requests conflicting series name="
                        << range.name << ".");
            }
        }
    }
    auto actual_input = MakeSeriesSpecs(input_specs, extra_specs, ranges);

    // 直前の出力 spec を次の部品の入力として渡す。
    std::vector<BuiltForwarderBlock> blocks;
    const TensorSpecMap* specs = &actual_input;
    for (const auto& block : definition_->blocks) {
        auto forwarder = block.module->CreateForwarder(request, *specs);
        if (!forwarder) {
            ANET_SYSTEM_ERROR("Forwarder block='" << block.name << "' returned an empty Forwarder for kind='" << forward_kind << "'.");
        }
        specs = &forwarder->GetOutputSpecs();
        blocks.push_back({ .name = block.name, .type = block.type, .seed = block.seed, .forwarder = std::move(forwarder) });
    }
    return std::make_shared<BuiltForwarder>(forward_kind, std::move(actual_input), std::move(blocks),
        std::move(ranges));
}

std::optional<float> ForwarderBuilder::GetScalar(const std::string& key, int64_t index) const
{
    for (const auto& block : definition_->blocks) {
        if (auto value = block.module->GetScalar(key, index)) return value;
    }
    return std::nullopt;
}

std::optional<torch::Tensor> ForwarderBuilder::GetTensor(const std::string& key, int64_t index) const
{
    for (const auto& block : definition_->blocks) {
        if (auto value = block.module->GetTensor(key, index)) return value;
    }
    return std::nullopt;
}

static std::vector<ForwardKind> GetPerceptionForwardKinds()
{
    return { rl::kForwardKindFrameWithStatsUpdate, rl::kForwardKindPerceptionFromSeries };
}

using GraphVizDetails = std::vector<std::pair<std::string, std::string>>;

static GraphVizDetails MakeConfigDetails(const Config& config)
{
    const auto fields = config.ToJson();
    GraphVizDetails details;
    for (const auto& [key, value] : fields.items()) details.emplace_back(key, value.dump());
    return details;
}

static rl::StateSpec MakeNormalizationFrameSpecs(const TensorSpecMap& input_specs)
{
    rl::StateSpec frames;
    for (const auto& [key, spec] : input_specs) {
        if (spec.scale != ValueScale::Unscaled || !torch::isFloatingType(spec.dtype) || spec.IsDiscrete()) continue;
        auto frame = spec;
        if (frame.has_stack_axis) {
            if (frame.shape.empty()) ANET_SYSTEM_ERROR("Normalize key='" << key << "' has no dimension for its stack axis.");
            frame.shape.erase(frame.shape.begin());
            frame.has_stack_axis = false;
        }
        frames.obs_spec.emplace(key, std::move(frame));
    }
    return frames;
}

namespace {

    class ConfiguredForwarder : public SpecForwarder {
    public:
        ConfiguredForwarder(const TensorSpecMap& input_specs, TensorSpecMap output_specs, GraphVizDetails details)
            : input_specs_(input_specs), output_specs_(std::move(output_specs)), details_(std::move(details)) {}
    public:
        const TensorSpecMap& GetInputSpecs() const override { return input_specs_; }
        const TensorSpecMap& GetOutputSpecs() const override { return output_specs_; }
        GraphVizDetails GetGraphVizDetails() const override { return details_; }
    private:
        TensorSpecMap input_specs_;
        TensorSpecMap output_specs_;
        GraphVizDetails details_;
    };

    class TransformForwarder final : public ConfiguredForwarder {
    public:
        TransformForwarder(const TensorSpecMap& input_specs, TensorSpecMap output_specs,
            GraphVizDetails details, TensorDictFunction transform = {},
            std::vector<std::string> read_keys = {}, bool updates_state = false)
            : ConfiguredForwarder(input_specs, std::move(output_specs), std::move(details)),
              transform_(std::move(transform)), read_keys_(std::move(read_keys)), updates_state_(updates_state) {}
    public:
        bool ReadsInput(const std::string& key) const override
        {
            return std::ranges::find(read_keys_, key) != read_keys_.end();
        }
        bool UpdatesStateFromInput() const override { return updates_state_; }
        TensorDict Forward(const TensorDict& input, ForwardCapture*) override
        {
            return transform_ ? transform_(input) : input;
        }
    private:
        TensorDictFunction transform_;
        std::vector<std::string> read_keys_;
        bool updates_state_;
    };

    struct FrameStackBlockConfig final : ForwarderBlockConfig {
        int count = 1;
        struct {
            std::string mode = kAllKeys;
            struct { std::vector<std::string> names; } listed;
        } keys;

        FrameStackBlockConfig(const ConfigData& data, BlockConfigRead read) : ForwarderBlockConfig(data, read)
        {
            ANET_READ_CONFIG(data, count);
            ANET_READ_CONFIG(data, keys.mode);
            ANET_READ_CONFIG(data, keys.listed.names);
            if (!ReadsValues()) return;
            if (count < 1)
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("count") << "=" << count << "; expected >= 1.");
            if (keys.mode != kAllKeys && keys.mode != kListedKeys)
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("keys.mode") << "=" << keys.mode
                    << "; expected " << kAllKeys << " or " << kListedKeys << ".");
            if (keys.mode == kListedKeys && keys.listed.names.empty())
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("keys.listed.names") << "; expected at least one key.");
        }
    };

    class FrameStackModule final : public ForwarderModule {
    public:
        explicit FrameStackModule(FrameStackBlockConfig config) : config_(std::move(config)) {}
    public:
        std::vector<SeriesRange> GetRequiredSeries(const ForwarderRequest& request, const TensorSpecMap& input_specs,
            const TensorSpecMap&) const override
        {
            if (request.GetForwardKind() != rl::kForwardKindPerceptionFromSeries) return {};
            const auto keys = config_.keys.mode == kAllKeys ? SortedSpecKeys(input_specs) : config_.keys.listed.names;
            std::vector<SeriesRange> ranges;
            ranges.reserve(keys.size());
            for (const auto& key : keys) {
                const auto spec = input_specs.find(key);
                if (spec == input_specs.end())
                    ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey("keys.listed.names") << " entry=" << key
                        << "; expected a frame key.");
                if (spec->second.has_stack_axis)
                    ANET_SYSTEM_ERROR("FrameStack key='" << key << "' stack_axis=true; expected a single frame.");
                ranges.push_back({ .key = key, .name = key, .first = 1 - config_.count });
            }
            return ranges;
        }

        std::shared_ptr<SpecForwarder> CreateForwarder(const ForwarderRequest&,
            const TensorSpecMap& input_specs) const override
        {
            return std::make_shared<TransformForwarder>(input_specs, input_specs,
                GraphVizDetails{{"count", std::to_string(config_.count)}, {"keys.mode", config_.keys.mode}});
        }
    private:
        FrameStackBlockConfig config_;
    };

    class FrameStackFactory final : public ForwarderModuleFactory {
    public:
        std::optional<std::vector<ForwardKind>> GetForwardKinds() const override { return GetPerceptionForwardKinds(); }
        void ReadConfigKeys(const ConfigData& data) const override
        {
            (void)FrameStackBlockConfig(data, BlockConfigRead::Keys);
        }
        std::shared_ptr<ForwarderModule> CreateModule(const ConfigData& data,
            const ForwarderModuleContext&) const override
        {
            return std::make_shared<FrameStackModule>(FrameStackBlockConfig(data, BlockConfigRead::Values));
        }
    };

}

static bool CanRepresentSeriesFill(double value, torch::Dtype dtype)
{
    if (!std::isfinite(value)) return false;
    const bool integral = c10::isIntegralType(dtype, true);
    if (!integral && !c10::isFloatingType(dtype)) return false;
    const auto converted = torch::scalar_tensor(value, torch::kFloat64).to(dtype).item<double>();
    return integral ? converted == value : std::isfinite(converted);
}

namespace {

    struct SeriesBlockConfig final : ForwarderBlockConfig {
        SeriesRange range;
        std::string context;
        SeriesBlockConfig(const ConfigData& data, BlockConfigRead read, bool previous_action)
            : ForwarderBlockConfig(data, read)
        {
            if (previous_action) {
                int count = 1;
                ANET_READ_CONFIG(data, count);
                if (!ReadsValues()) return;
                context = data.GetFullKey("count");
                if (count < 1) ANET_SYSTEM_ERROR("Invalid " << context << "=" << count << "; expected >= 1.");
                range = {.key = rl::kActionSeriesKey, .name = kPreviousActionKey, .first = -count,
                    .last = -1, .fill = {.constant = -1}};
                return;
            }

            std::string input_key, output_key;
            int64_t first = 0, last = 0;
            struct {
                std::string mode;
                struct {
                    double value = 0;
                } constant;
            } fill;
            ANET_READ_CONFIG(data, input_key);
            ANET_READ_CONFIG(data, output_key);
            ANET_READ_CONFIG(data, first);
            ANET_READ_CONFIG(data, last);
            ANET_READ_CONFIG(data, fill.mode);
            ANET_READ_CONFIG(data, fill.constant.value);
            if (!ReadsValues()) return;

            context = data.GetFullKey("input_key");
            for (const auto* field : {"input_key", "output_key", "first", "last", "fill.mode"}) {
                if (!data.Has(field)) ANET_SYSTEM_ERROR("Missing required setting " << data.GetFullKey(field) << ".");
            }
            if (input_key.empty() || output_key.empty()) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey(input_key.empty() ? "input_key" : "output_key")
                    << "; expected a nonempty key.");
            }
            if (first > last) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("first") << "=" << first
                    << "; expected <= " << data.GetFullKey("last") << "=" << last << ".");
            }
            SeriesFill padding;
            if (fill.mode == kConstantMode) {
                if (!data.Has("fill.constant.value"))
                    ANET_SYSTEM_ERROR("Missing required setting " << data.GetFullKey("fill.constant.value") << ".");
                padding.constant = fill.constant.value;
            } else if (fill.mode != kRepeatFirstMode) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("fill.mode") << "=" << fill.mode
                    << "; expected " << kRepeatFirstMode << " or " << kConstantMode << ".");
            }
            range = {.key = std::move(input_key), .name = std::move(output_key),
                .first = first, .last = last, .fill = padding};
        }
    };

    class SeriesModule final : public ForwarderModule {
    public:
        explicit SeriesModule(SeriesBlockConfig config) : config_(std::move(config)) {}
        std::vector<SeriesRange> GetRequiredSeries(const ForwarderRequest& request, const TensorSpecMap& frame_specs,
            const TensorSpecMap& extra_specs) const override
        {
            if (request.GetForwardKind() != rl::kForwardKindPerceptionFromSeries) return {};
            const auto& range = config_.range;
            const bool action = range.key == rl::kActionSeriesKey;
            const auto& columns = action ? extra_specs : frame_specs;
            const auto column = columns.find(range.key);
            if (action && (column == columns.end() || !column->second.IsDiscrete())) {
                ANET_SYSTEM_ERROR(config_.context << " requests column=" << range.key << "; expected a discrete action spec.");
            }
            if (column == columns.end()) {
                ANET_SYSTEM_ERROR(config_.context << " requests unknown column=" << range.key << ".");
            }
            const int last_allowed = action ? -1 : 0;
            if (range.last > last_allowed || range.first <= -std::numeric_limits<int>::max()) {
                ANET_SYSTEM_ERROR(config_.context << " requests range [" << range.first << "," << range.last
                    << "]; expected a representable history range ending at or before " << last_allowed << ".");
            }
            if (action && !range.fill.constant) {
                ANET_SYSTEM_ERROR(config_.context << " requests column=" << range.key << "; expected constant padding.");
            }
            if (range.fill.constant) {
                const auto value = *range.fill.constant;
                const auto& spec = column->second;
                if (spec.IsDiscrete() && value != -1 && !(value >= 0 && value < spec.num_classes && std::trunc(value) == value)) {
                    ANET_SYSTEM_ERROR(config_.context << " has fill value=" << value << " for column=" << range.key
                        << "; expected -1 or a class index in [0," << spec.num_classes << ").");
                }
                if (!CanRepresentSeriesFill(value, spec.dtype)) {
                    ANET_SYSTEM_ERROR(config_.context << " has fill value=" << value << " for column=" << range.key
                        << "; expected a representable value for dtype=" << c10::toString(spec.dtype) << ".");
                }
            }
            return {range};
        }
        std::shared_ptr<SpecForwarder> CreateForwarder(const ForwarderRequest&, const TensorSpecMap& input_specs) const override
        {
            const auto& range = config_.range;
            return std::make_shared<TransformForwarder>(input_specs, input_specs, GraphVizDetails{
                {"input_key", range.key}, {"output_key", range.name},
                {"first", std::to_string(range.first)}, {"last", std::to_string(range.last)}});
        }
    private:
        SeriesBlockConfig config_;
    };

    class SeriesFactory final : public ForwarderModuleFactory {
    public:
        explicit SeriesFactory(bool previous_action) : previous_action_(previous_action) {}

        std::optional<std::vector<ForwardKind>> GetForwardKinds() const override { return GetPerceptionForwardKinds(); }
        void ReadConfigKeys(const ConfigData& data) const override
        {
            (void)SeriesBlockConfig(data, BlockConfigRead::Keys, previous_action_);
        }
        std::shared_ptr<ForwarderModule> CreateModule(const ConfigData& data, const ForwarderModuleContext&) const override
        {
            return std::make_shared<SeriesModule>(SeriesBlockConfig(data, BlockConfigRead::Values, previous_action_));
        }
    private:
        bool previous_action_;
    };

    class NormalizeModule final : public ForwarderModule {
    public:
        explicit NormalizeModule(const NormalizeBlockConfig& config)
            : config_(config), constant_(MakeConstantNormalizationConfig(config)),
              running_(MakeRunningNormalizationConfig(config)), details_(MakeConfigDetails(config))
        {
            rl::ValidateObservationNormalizerConfig(constant_);
            rl::ValidateObservationNormalizerConfig(running_);
        }
    public:
        std::shared_ptr<SpecForwarder> CreateForwarder(const ForwarderRequest& request,
            const TensorSpecMap& input_specs) const override
        {
            const bool intake = request.GetForwardKind() == rl::kForwardKindFrameWithStatsUpdate;
            const bool running = config_.mode == kRunningMode;
            const bool passthrough = config_.mode == kNoneMode;
            const auto frames = MakeNormalizationFrameSpecs(input_specs);
            // 取り込みで作った running の統計を、ほかの用途からも参照する。
            std::shared_ptr<rl::ObservationNormalizer> normalizer;
            {
                const std::lock_guard lock(mutex_);
                if (running) {
                    if (intake && !running_specs_) {
                        metrics_normalizer_ = rl::ObservationNormalizerFactory(running_).CreateObservationNormalizer(frames);
                        running_specs_ = frames.obs_spec;
                    }
                    CheckRunningSpecs(frames.obs_spec, intake);
                    normalizer = metrics_normalizer_;
                } else if (!frames.obs_spec.empty() && (intake || !passthrough)) {
                    if (!passthrough) {
                        ValidateNormalizationConstants(config_.constant.mean, constant_.full_keys.GetFullKey("constant_mean"), frames.obs_spec);
                        ValidateNormalizationConstants(config_.constant.std, constant_.full_keys.GetFullKey("constant_std"), frames.obs_spec);
                    }
                    const rl::ObservationNormalizerConfig none{ .pass_through = true, .use_clipping = false };
                    normalizer = rl::ObservationNormalizerFactory(passthrough ? none : constant_).CreateObservationNormalizer(frames);
                    if (intake) metrics_normalizer_ = normalizer;
                }
            }
            if (passthrough || frames.obs_spec.empty()) {
                return std::make_shared<TransformForwarder>(input_specs, input_specs, details_);
            }

            // 取り込みが保存する値は保ち、それ以外は正規化した値の spec を作る。
            auto output_specs = input_specs;
            std::vector<std::string> keys;
            std::vector<std::string> stacked_intake_keys;
            for (const auto& [key, frame_spec] : frames.obs_spec) {
                keys.push_back(key);
                auto& output_spec = output_specs.at(key);
                if (intake) {
                    if (output_spec.has_stack_axis) stacked_intake_keys.push_back(key);
                } else {
                    output_spec.scale = ValueScale::Scaled;
                }
            }
            return std::make_shared<TransformForwarder>(input_specs, std::move(output_specs), details_,
                [normalizer, keys, stacked_intake_keys = std::move(stacked_intake_keys), intake]
                (const TensorDict& input) {
                    ANET_PROFILE_SCOPE(NormalizeObservation);
                    TensorDict selected;
                    for (const auto& key : keys) {
                        const auto value = input.At(key);
                        selected.Set(key, std::ranges::find(stacked_intake_keys, key) == stacked_intake_keys.end()
                            ? value : value.flatten(0, 1));
                    }
                    if (intake) {
                        // クリップ率も更新し、保存するデータはそのまま通す。
                        (void)normalizer->NormalizeAndUpdateStats(selected);
                        return input;
                    }
                    auto result = input;
                    const auto normalized = normalizer->Normalize(selected);
                    for (const auto& [key, tensor] : normalized) result.Set(key, tensor);
                    return result;
                }, keys, intake && (running || constant_.use_clipping));
        }
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index) const override
        {
            const std::lock_guard lock(mutex_);
            return metrics_normalizer_ ? metrics_normalizer_->GetScalar(key, index) : std::nullopt;
        }
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index) const override
        {
            const std::lock_guard lock(mutex_);
            return metrics_normalizer_ ? metrics_normalizer_->GetTensor(key, index) : std::nullopt;
        }
    private:
        void CheckRunningSpecs(const TensorSpecMap& frame_specs, bool intake) const
        {
            for (const auto& [key, spec] : frame_specs) {
                if (!running_specs_ || !running_specs_->contains(key)) {
                    ANET_SYSTEM_ERROR("Normalize key='" << key << "' has no running statistics; expected "
                        << rl::kForwardKindFrameWithStatsUpdate << " to supply the key first.");
                }
                const auto& stored_shape = running_specs_->at(key).shape;
                if (stored_shape != spec.shape) {
                    ANET_SYSTEM_ERROR("Normalize key='" << key << "' frame shape=" << json(spec.shape).dump()
                        << "; expected " << json(stored_shape).dump() << " for running statistics.");
                }
            }
            if (intake && running_specs_->size() != frame_specs.size()) {
                ANET_SYSTEM_ERROR("Normalize intake keys=" << json(SortedSpecKeys(frame_specs)).dump()
                    << "; expected " << json(SortedSpecKeys(*running_specs_)).dump() << " for running statistics.");
            }
        }
    private:
        NormalizeBlockConfig config_;
        rl::ObservationNormalizerConfig constant_;
        rl::ObservationNormalizerConfig running_;
        GraphVizDetails details_;
        mutable std::mutex mutex_;
        mutable std::shared_ptr<rl::ObservationNormalizer> metrics_normalizer_;
        mutable std::optional<TensorSpecMap> running_specs_;
    };

    class NormalizeFactory final : public ForwarderModuleFactory {
    public:
        std::optional<std::vector<ForwardKind>> GetForwardKinds() const override { return GetPerceptionForwardKinds(); }
        void ReadConfigKeys(const ConfigData& data) const override { (void)NormalizeBlockConfig(data, BlockConfigRead::Keys); }
        std::shared_ptr<ForwarderModule> CreateModule(const ConfigData& data, const ForwarderModuleContext&) const override
        {
            const NormalizeBlockConfig config(data, BlockConfigRead::Values);
            if (config.mode != kNoneMode && config.mode != kConstantMode && config.mode != kRunningMode) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("mode") << "='" << config.mode
                    << "'; expected " << kNoneMode << ", " << kConstantMode << " or " << kRunningMode << ".");
            }
            return std::make_shared<NormalizeModule>(config);
        }
    };

    template<typename T>
    struct SetSpecAttribute {
        std::string mode = kKeepMode;
        T set;
    };

    struct SetSpecBlockConfig final : ForwarderBlockConfig {
        struct Range { std::vector<double> values; };
        struct Labels { std::vector<std::string> names; };

        std::vector<std::string> keys;
        std::string scale = kKeepMode;
        SetSpecAttribute<Range> min_values;
        SetSpecAttribute<Range> max_values;
        SetSpecAttribute<Labels> labels;
        struct {
            std::string mode = kAllKeys;
            struct {
                std::vector<std::string> names;
            } listed;
        } forward_kinds;

        SetSpecBlockConfig(const ConfigData& data, BlockConfigRead read) : ForwarderBlockConfig(data, read)
        {
            ANET_READ_CONFIG(data, keys);
            ANET_READ_CONFIG(data, scale);
            ANET_READ_CONFIG(data, min_values.mode);
            ANET_READ_CONFIG(data, max_values.mode);
            ANET_READ_CONFIG(data, labels.mode);
            ANET_READ_CONFIG(data, forward_kinds.mode);
            ANET_READ_CONFIG(data, forward_kinds.listed.names);
            ReadNumbers(data, "min_values.set.values", min_values.set.values);
            ReadNumbers(data, "max_values.set.values", max_values.set.values);
            ANET_READ_CONFIG(data, labels.set.names);
        }

        void ReadNumbers(const ConfigData& data, const std::string& field, std::vector<double>& values)
        {
            const auto tokens = data.Get<std::vector<std::string>>(field);
            if (!ReadsValues()) return;
            const auto full_key = data.GetFullKey(field);
            ConfigData scalar;
            for (const auto& token : tokens) {
                // 各要素を設定の double と同じ文法で読み、診断には指定元の完全キーを使う。
                scalar.Set(full_key, token);
                values.push_back(scalar.Get<double>(full_key));
            }
            RecordFullKey(field, full_key);
            RecordConfigValue(field, values);
        }
    };

    class SetSpecModule final : public ForwarderModule {
    public:
        explicit SetSpecModule(const SetSpecBlockConfig& config)
            : config_(config), details_(MakeConfigDetails(config)) {}
    public:
        void ValidateForwardKinds(const std::optional<std::vector<ForwardKind>>& supported) const override
        {
            if (!supported || config_.forward_kinds.mode != kListedKeys) return;
            for (const auto& name : config_.forward_kinds.listed.names) {
                if (std::ranges::find(*supported, name) == supported->end()) {
                    ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey("forward_kinds.listed.names") << "='" << name
                        << "'; supported kinds=" << json(*supported).dump() << ".");
                }
            }
        }
        std::shared_ptr<SpecForwarder> CreateForwarder(const ForwarderRequest& request,
            const TensorSpecMap& input_specs) const override
        {
            // 適用対象の用途だけ、その時点の入力 spec を更新する。
            if (config_.forward_kinds.mode == kListedKeys
                && std::ranges::find(config_.forward_kinds.listed.names, request.GetForwardKind()) == config_.forward_kinds.listed.names.end()) {
                return std::make_shared<TransformForwarder>(input_specs, input_specs, details_);
            }
            auto output_specs = input_specs;
            for (const auto& key : config_.keys) {
                const auto found = output_specs.find(key);
                if (found == output_specs.end()) {
                    ANET_SYSTEM_ERROR("Unknown key '" << key << "' in " << config_.GetFullKey("keys")
                        << "; available keys=" << json(SortedSpecKeys(input_specs)).dump() << ".");
                }
                auto& spec = found->second;
                // 範囲とラベルは、重ねる軸を含めず 1 枚分に合わせる。
                const auto frame_spec = MakeFrameSpec(spec);
                if (config_.scale == kUnscaledValue) {
                    if (spec.IsDiscrete() || c10::isIntegralType(spec.dtype, /*includeBool=*/false)) {
                        ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey("scale") << "=" << kUnscaledValue << " for key='" << key
                            << "' dtype=" << spec.dtype << " num_classes=" << spec.num_classes
                            << "; expected a non-integral dtype with no discrete classes.");
                    }
                    spec.scale = ValueScale::Unscaled;
                } else if (config_.scale == kScaledValue) {
                    spec.scale = ValueScale::Scaled;
                }
                if (config_.min_values.mode == kSetMode) {
                    CheckRangeCount(key, "min_values.set.values", config_.min_values.set.values, frame_spec.CalcFlattenDim());
                    spec.min_values = config_.min_values.set.values;
                }
                if (config_.max_values.mode == kSetMode) {
                    CheckRangeCount(key, "max_values.set.values", config_.max_values.set.values, frame_spec.CalcFlattenDim());
                    spec.max_values = config_.max_values.set.values;
                }
                if (config_.labels.mode == kSetMode) {
                    auto labeled = frame_spec;
                    labeled.labels = config_.labels.set.names;
                    if (!labeled.HasValidLabels()) {
                        ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey("labels.set.names") << " for key='" << key
                            << "': got " << labeled.labels.size() << " labels; expected labels matching one frame, shape="
                            << json(labeled.shape).dump() << ".");
                    }
                    spec.labels = config_.labels.set.names;
                }
            }
            return std::make_shared<TransformForwarder>(input_specs, std::move(output_specs), details_);
        }
    private:
        static TensorSpec MakeFrameSpec(TensorSpec spec)
        {
            if (spec.has_stack_axis && !spec.shape.empty()) spec.shape.erase(spec.shape.begin());
            return spec;
        }
        void CheckRangeCount(const std::string& key, const std::string& field,
            const std::vector<double>& values, int64_t expected) const
        {
            if (values.size() != 1 && std::ssize(values) != expected) {
                ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey(field) << " for key='" << key << "': got " << values.size()
                    << " values; expected 1 or " << expected << ".");
            }
        }
    private:
        SetSpecBlockConfig config_;
        GraphVizDetails details_;
    };

    class SetSpecFactory final : public ForwarderModuleFactory {
    public:
        std::optional<std::vector<ForwardKind>> GetForwardKinds() const override { return std::nullopt; }
        void ReadConfigKeys(const ConfigData& data) const override { (void)SetSpecBlockConfig(data, BlockConfigRead::Keys); }
        std::shared_ptr<ForwarderModule> CreateModule(const ConfigData& data, const ForwarderModuleContext&) const override
        {
            const SetSpecBlockConfig config(data, BlockConfigRead::Values);
            if (config.keys.empty()) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("keys") << "=[]; expected at least one key.");
            }
            if (config.scale != kKeepMode && config.scale != kScaledValue && config.scale != kUnscaledValue) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("scale") << "='" << config.scale << "'; expected " << kKeepMode << ", " << kScaledValue << " or " << kUnscaledValue << ".");
            }
            CheckAttribute(data, "min_values", "set.values", config.min_values.mode, config.min_values.set.values.empty());
            CheckAttribute(data, "max_values", "set.values", config.max_values.mode, config.max_values.set.values.empty());
            CheckAttribute(data, "labels", "set.names", config.labels.mode, config.labels.set.names.empty());
            if (config.scale == kKeepMode && config.min_values.mode == kKeepMode
                && config.max_values.mode == kKeepMode && config.labels.mode == kKeepMode) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("type") << "=" << kSetSpecType
                    << "; expected at least one attribute to change.");
            }
            if (config.forward_kinds.mode != kAllKeys && config.forward_kinds.mode != kListedKeys) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("forward_kinds.mode") << "='" << config.forward_kinds.mode
                    << "'; expected " << kAllKeys << " or " << kListedKeys << ".");
            }
            if (config.forward_kinds.mode == kListedKeys && config.forward_kinds.listed.names.empty()) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("forward_kinds.listed.names")
                    << "=[]; expected at least one ForwardKind.");
            }
            return std::make_shared<SetSpecModule>(config);
        }
    private:
        static void CheckAttribute(const ConfigData& data, const std::string& field, const std::string& value_field,
            const std::string& mode, bool empty)
        {
            if (mode != kKeepMode && mode != kSetMode) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey(field + ".mode") << "='" << mode
                    << "'; expected " << kKeepMode << " or " << kSetMode << ".");
            }
            if (mode == kSetMode && empty) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey(field + "." + value_field)
                    << "=[]; expected at least one value.");
            }
        }
    };

    class DropKeysModule final : public ForwarderModule {
    public:
        explicit DropKeysModule(const DropKeysBlockConfig& config) : config_(config), details_(MakeConfigDetails(config)) {}
    public:
        std::shared_ptr<SpecForwarder> CreateForwarder(const ForwarderRequest& request,
            const TensorSpecMap& input_specs) const override
        {
            // 受入れで指定を検査する。Perception には既に外したキーが届かない。
            const bool intake = request.GetForwardKind() == rl::kForwardKindFrameWithStatsUpdate;
            auto output_specs = input_specs;
            for (const auto& key : config_.keys) {
                if (intake && !input_specs.contains(key)) {
                    ANET_SYSTEM_ERROR("Unknown key '" << key << "' in " << config_.GetFullKey("keys")
                        << "; available keys=" << json(SortedSpecKeys(input_specs)).dump() << ".");
                }
                output_specs.erase(key);
            }
            if (output_specs.empty()) {
                ANET_SYSTEM_ERROR("Invalid " << config_.GetFullKey("keys") << "=" << json(config_.keys).dump()
                    << "; expected at least one output key to remain.");
            }
            return std::make_shared<TransformForwarder>(input_specs, std::move(output_specs), details_,
                [keys = config_.keys](const TensorDict& input) {
                    // ラムダに移したあとも、以前の計測名で検索できるようにする。
                    ANET_PROFILE_SCOPE_FULL(drop_observation_keys, "DropKeysForwarder::Forward");
                    TensorDict output;
                    for (const auto& [key, value] : input) {
                        if (std::ranges::find(keys, key) == keys.end()) output.Set(key, value);
                    }
                    return output;
                });
        }
    private:
        DropKeysBlockConfig config_;
        GraphVizDetails details_;
    };

    class DropKeysFactory final : public ForwarderModuleFactory {
    public:
        std::optional<std::vector<ForwardKind>> GetForwardKinds() const override { return GetPerceptionForwardKinds(); }
        void ReadConfigKeys(const ConfigData& data) const override { (void)DropKeysBlockConfig(data, BlockConfigRead::Keys); }
        std::shared_ptr<ForwarderModule> CreateModule(const ConfigData& data, const ForwarderModuleContext&) const override
        {
            const DropKeysBlockConfig config(data, BlockConfigRead::Values);
            if (config.keys.empty()) {
                ANET_SYSTEM_ERROR("Invalid " << data.GetFullKey("keys") << "=[]; expected at least one key.");
            }
            return std::make_shared<DropKeysModule>(config);
        }
    };

}

ForwarderRequest rl::MakeFrameWithStatsUpdateRequest()
{
    return ForwarderRequest(kForwardKindFrameWithStatsUpdate);
}

ForwarderRequest rl::MakePerceptionFromSeriesRequest()
{
    return ForwarderRequest(kForwardKindPerceptionFromSeries);
}

void anet::rl::detail::InitForwarderModules()
{
    static const auto failure = CaptureRegistrationFailure([] {
        RegisterForwarderModuleFactory(kFrameStackType, std::make_shared<FrameStackFactory>());
        RegisterForwarderModuleFactory(kPrevActionType, std::make_shared<SeriesFactory>(true));
        RegisterForwarderModuleFactory(kSeriesType, std::make_shared<SeriesFactory>(false));
        RegisterForwarderModuleFactory(kNormalizeType, std::make_shared<NormalizeFactory>());
        RegisterForwarderModuleFactory(kDropKeysType, std::make_shared<DropKeysFactory>());
        RegisterForwarderModuleFactory(kSetSpecType, std::make_shared<SetSpecFactory>());
    });
    if (failure) std::rethrow_exception(failure);
}
