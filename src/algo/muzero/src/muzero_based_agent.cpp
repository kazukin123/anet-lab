// muzero_based_agent.cpp

#include "muzero_based_agent.hpp"
#include <algorithm>
#include <cmath>
#include "anet/log.hpp"
#include "anet/profile.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/tensor_check.hpp"
#include "anet/nn_util.hpp"
#include "anet/nn_head.hpp"

using namespace anet::rl::muzero_proto;


// ======================================================
// MuZeroDynamicsHead & Factory
// ======================================================

class MuZeroDynamicsHead : public anet::nn::NetworkHead {
public:
    MuZeroDynamicsHead(int64_t reward_feature_dim, const anet::nn::WeightInitConfig& reward_init_config)
        : reward_feature_dim_(reward_feature_dim)
    {
        // Bodyが抽出してくれた特徴量をスカラー報酬に変換する最終層のみを構築
        reward_layer_ = register_module("reward_layer", torch::nn::Linear(reward_feature_dim, 1));
        anet::nn::WeightInitializer::Initialize(reward_layer_, reward_init_config);
    }
    anet::TensorDict Forward(const anet::TensorDict& feature_dict, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // Bodyから2つの特徴量を受け取る
        torch::Tensor hidden_state = feature_dict.At("hidden_state");
        torch::Tensor reward_feature = feature_dict.At("reward_feature");
        ANET_ASSERT_NAN(hidden_state);
        ANET_ASSERT_NAN(reward_feature);

        // 報酬を計算
        auto reward = reward_layer_->forward(reward_feature);
        ANET_ASSERT_SHAPE(reward, { ANET_SHAPE_ANY, 1 });

        // 結果をDictに詰めて返す
        anet::TensorDict out;
        out.Set("hidden_state", hidden_state); // 隠れ状態はBodyの出力をそのままパススルー
        out.Set("reward", reward);             // rewardはLinearで集約した結果をセット
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "MuZeroDynamicsHead";
        info.outputs.push_back({ "hidden_state", {} });
        info.outputs.push_back({ "reward", { 1 } });
        info.details.push_back({ "reward_feature_dim", std::to_string(reward_feature_dim_) });
        return info;
    }
private:
    torch::nn::Linear reward_layer_{ nullptr };
    int64_t reward_feature_dim_;
};

class MuZeroDynamicsHeadFactory : public anet::nn::NetworkHeadFactory {
public:
    explicit MuZeroDynamicsHeadFactory(const anet::nn::WeightInitConfig& reward_init_config)
        : reward_init_config_(reward_init_config) {
    }
    std::shared_ptr<anet::nn::NetworkHead> CreateHead(const anet::TensorDict& dummy_features) const override
    {
        // Bodyから出力されたダミーTensorDictから次元数を取得
        torch::Tensor r_feat = anet::GetOrFail(dummy_features, "reward_feature",
            "Check your 'net.dyn.body.output.[reward_feature]' setting.");
        int64_t reward_feature_dim = r_feat.size(-1);

        return std::make_shared<MuZeroDynamicsHead>(reward_feature_dim, reward_init_config_);
    }
private:
    anet::nn::WeightInitConfig reward_init_config_;
};


// ======================================================
// MuZeroPredictionHead & Factory
// ======================================================

class MuZeroPredictionHead : public anet::nn::NetworkHead {
public:
    MuZeroPredictionHead(
        int64_t value_feature_dim, int64_t policy_feature_dim, int64_t num_actions,
        const anet::nn::WeightInitConfig& value_init_config,
        const anet::nn::WeightInitConfig& policy_init_config)
        : num_actions_(num_actions)
        , value_feature_dim_(value_feature_dim), policy_feature_dim_(policy_feature_dim)
    {
        // Value Layer
        value_layer_ = register_module("value_layer", torch::nn::Linear(value_feature_dim, 1));
        anet::nn::WeightInitializer::Initialize(value_layer_, value_init_config);

        // Policy Layer
        policy_layer_ = register_module("policy_layer", torch::nn::Linear(policy_feature_dim, num_actions));
        anet::nn::WeightInitializer::Initialize(policy_layer_, policy_init_config);
    }
    anet::TensorDict Forward(const anet::TensorDict& feature_dict, const anet::nn::NetworkForwardContext& context) override
    {
        ANET_PROFILE_FUNC();

        // Bodyから特徴量を受け取る
        torch::Tensor value_feature = feature_dict.At("value_feature");
        torch::Tensor policy_feature = feature_dict.At("policy_feature");

        // 最終層を通す
        auto value = value_layer_->forward(value_feature);
        auto policy_logits = policy_layer_->forward(policy_feature);

        anet::TensorDict out;
        out.Set("value", value);
        out.Set("policy_logits", policy_logits);
        return out;
    }
public:
    std::optional<anet::TensorDictFunction> GetTensorDictFunction(const std::string& key) override
    {
        return std::nullopt;
    }
public:
    anet::nn::HeadGraphVizInfo GetGraphVizInfo() const override
    {
        anet::nn::HeadGraphVizInfo info;
        info.type = "MuZeroPredictionHead";
        info.outputs.push_back({ "value", { 1 } });
        info.outputs.push_back({ "policy_logits", { num_actions_ } });
        info.details.push_back({ "value_feature_dim", std::to_string(value_feature_dim_) });
        info.details.push_back({ "policy_feature_dim", std::to_string(policy_feature_dim_) });
        info.details.push_back({ "num_actions", std::to_string(num_actions_) });
        return info;
    }
private:
    const int64_t num_actions_;
    const int64_t value_feature_dim_;
    const int64_t policy_feature_dim_;
    torch::nn::Linear value_layer_{ nullptr };
    torch::nn::Linear policy_layer_{ nullptr };
};

class MuZeroPredictionHeadFactory : public anet::nn::NetworkHeadFactory {
public:
    MuZeroPredictionHeadFactory(
        int64_t num_actions,
        const anet::nn::WeightInitConfig& value_init_config,
        const anet::nn::WeightInitConfig& policy_init_config)
        : num_actions_(num_actions)
        , value_init_config_(value_init_config), policy_init_config_(policy_init_config)
    {
    }
    std::shared_ptr<anet::nn::NetworkHead> CreateHead(const anet::TensorDict& dummy_features) const override
    {
        // Bodyが計算した各特徴量の次元を直接取得
        torch::Tensor v_feat = anet::GetOrFail(dummy_features, "value_feature", "Check 'net.pred.body.output.[value_feature]'.");
        torch::Tensor p_feat = anet::GetOrFail(dummy_features, "policy_feature", "Check 'net.pred.body.output.[policy_feature]'.");

        return std::make_shared<MuZeroPredictionHead>(
            v_feat.size(-1), p_feat.size(-1), num_actions_, value_init_config_, policy_init_config_);
    }
private:
    int64_t num_actions_;
    anet::nn::WeightInitConfig value_init_config_;
    anet::nn::WeightInitConfig policy_init_config_;
};


// ======================================================
// MuZeroRepresentationHeadFactory
// ======================================================

class MuZeroRepresentationHeadFactory : public anet::nn::NetworkHeadFactory {
public:
    MuZeroRepresentationHeadFactory(int64_t expected_input_dim, std::string expected_input_dim_key)
        : expected_input_dim_(expected_input_dim), expected_input_dim_key_(std::move(expected_input_dim_key)) {
    }
    std::shared_ptr<anet::nn::NetworkHead> CreateHead(const anet::TensorDict& dummy_features) const override
    {
        // ダミー特徴量から次元を取得して検証
        torch::Tensor t = anet::GetOrFail(dummy_features, anet::nn::kKey_DefaultOutput);
        int64_t input_dim = t.size(-1);

        // Body側の設定で指定された最終出力次元が
        // Agentの全体設定である hidden_state_dim と一致しているかを検証する
        ANET_ASSERT_MSG(input_dim == expected_input_dim_,
            "Representation Body's output dim " << input_dim << " does not match "
            << expected_input_dim_key_ << "=" << expected_input_dim_ << ".");

        return std::make_shared<anet::nn::PassThroughHead>("hidden_state");
    }
private:
    int64_t expected_input_dim_;
    std::string expected_input_dim_key_;
};


// ======================================================
// MuZeroNetworkSuite
// ======================================================

MuZeroNetworkSuite::MuZeroNetworkSuite(
    std::shared_ptr<anet::nn::Network> representation_net,
    std::shared_ptr<anet::nn::Network> dynamics_net,
    std::shared_ptr<anet::nn::Network> prediction_net)
    : representation_net_(std::move(representation_net))
    , dynamics_net_(std::move(dynamics_net))
    , prediction_net_(std::move(prediction_net))
{
    ANET_ASSERT(representation_net_ != nullptr);
    ANET_ASSERT(dynamics_net_ != nullptr);
    ANET_ASSERT(prediction_net_ != nullptr);

    // LibTorchのOptimizerが一括でパラメータを取得できるようモジュール登録
    register_module("representation", representation_net_);
    register_module("dynamics", dynamics_net_);
    register_module("prediction", prediction_net_);
}


// ======================================================
// MuZeroNetworkModel
// ======================================================

MuZeroNetworkModel::MuZeroNetworkModel(
    const ModelConfig& config, const ConfigData& config_data,
    const anet::rl::StateSpec& state_spec, const anet::rl::ActionSpec& action_spec,
    anet::seed_t agent_seed)
    : config_(config)
    , num_actions_(action_spec.GetNumActions())
{
    const anet::SeedMaker seed_maker(agent_seed);
    // Representation Network を構築
    anet::nn::NetworkConfig rep_config{ config_data, "net.rep" };
    anet::MetricsLogger::Instance()->Log("net.rep", rep_config.ToJson());
    auto rep_head_factory = std::make_shared<MuZeroRepresentationHeadFactory>(
        config_.hidden_state_dim, config_.full_keys.GetFullKey("hidden_state_dim"));
    auto rep_net = anet::nn::NetworkBuilder::BuildNetwork(
        rep_config, state_spec.obs_spec, rep_head_factory, seed_maker.MakeNamedSeed("network.rep"));

    // Dynamics Network を構築
    /// @todo MuZero試作制約：隠れ状態を1次元固定ではなく多次元表現に対応する。アクション用のプレーン(チャンネル)を考慮する必要がある
    anet::nn::NetworkConfig dyn_config{ config_data, "net.dyn" };
    anet::MetricsLogger::Instance()->Log("net.dyn", dyn_config.ToJson());
    int64_t action_dim = action_spec.GetNumActions();   // アクションをOne-Hot表現として結合すると想定し、アクション数をそのまま次元として足す
    std::vector<int64_t> dyn_input_shape = { config_.hidden_state_dim + action_dim };

	anet::TensorSpecMap dyn_input_specs;
    dyn_input_specs["hidden_state"].shape = { config_.hidden_state_dim };
    dyn_input_specs["action_one_hot"].shape = { action_dim };
    auto dyn_head_factory = std::make_shared<MuZeroDynamicsHeadFactory>(config_.head_init_weight.reward);
    auto dyn_net = anet::nn::NetworkBuilder::BuildNetwork(
        dyn_config, dyn_input_specs, dyn_head_factory, seed_maker.MakeNamedSeed("network.dyn"));

    //  Prediction Network を構築
    /// @todo MuZero試作制約：価値(Value)と報酬(Reward)をスカラー値ではなく、Two - Hotエンコーディング等を用いたカテゴリカル分布で予測・学習する
    anet::nn::NetworkConfig pred_config{ config_data, "net.pred" };
    anet::MetricsLogger::Instance()->Log("net.pred", pred_config.ToJson());
    //std::vector<int64_t> pred_input_shape = { config_.hidden_state_dim };
    anet::TensorSpecMap pred_input_specs;
    pred_input_specs["hidden_state"].shape = { config_.hidden_state_dim };
    auto pred_head_factory = std::make_shared<MuZeroPredictionHeadFactory>(
        num_actions_, config_.head_init_weight.value, config_.head_init_weight.policy);
    auto pred_net = anet::nn::NetworkBuilder::BuildNetwork(
        pred_config, pred_input_specs, pred_head_factory, seed_maker.MakeNamedSeed("network.pred"));

    // 自身が所有するSuiteを生成
    suite_ = std::make_shared<MuZeroNetworkSuite>(rep_net, dyn_net, pred_net);
}

/// @brief 隠れ状態のMin-Max正規化ヘルパー (MuZero特有の安定化処理)
/// バッチごとに状態ベクトルの値を [0, 1] の範囲にスケールします。
static torch::Tensor ScaleHiddenState(const torch::Tensor& hidden_state)
{
    ANET_PROFILE_FUNC();

    ANET_ASSERT_NAN(hidden_state);

    // (B, D) または (B, C, H, W) の場合を考慮し、バッチ次元(dim=0)以外をflattenして最大/最小を計算
    auto flat_h = hidden_state.view({ hidden_state.size(0), -1 });

    auto max_val = std::get<0>(flat_h.max(/*dim=*/1, /*keepdim=*/true));
    auto min_val = std::get<0>(flat_h.min(/*dim=*/1, /*keepdim=*/true));

    // 元の形状にbroadcastできるようにview (例: 2Dなら [B, 1, 1, 1] に戻す)
    auto view_shape = std::vector<int64_t>(hidden_state.dim(), 1);
    view_shape[0] = hidden_state.size(0);

    max_val = max_val.view(view_shape);
    min_val = min_val.view(view_shape);

    // ゼロ除算回避のイプシロン(1e-5)を加算
    return (hidden_state - min_val) / (max_val - min_val + 1e-5f);
}

anet::TensorDict MuZeroNetworkModel::InitialInference(const anet::TensorDict& obs) const
{
    ANET_PROFILE_FUNC();

    // obsの形状は環境に依存するため、バッチ次元があることのみを確認 (末尾ANYを許容)
    ANET_LOG_DEBUG("obs=" << obs.ToDefString());

    //  Representation: 観測 -> 隠れ状態
    auto rep_out = suite_->GetRepresentationNet()->Forward(obs);
    auto hidden_state = rep_out.At("hidden_state");
    ANET_LOG_DEBUG("hidden_state=" << anet::ToDefString(hidden_state));
    ANET_ASSERT_SHAPE(hidden_state, { ANET_SHAPE_ANY, config_.hidden_state_dim });

    // 隠れ状態を [0, 1] に正規化
    hidden_state = ::ScaleHiddenState(hidden_state);
	anet::TensorDict pred_input({ { "hidden_state", hidden_state } });

    //  Prediction: 隠れ状態 -> 価値, 方策
    auto pred_out = suite_->GetPredictionNet()->Forward(pred_input);
    torch::Tensor value = pred_out.At("value");
    torch::Tensor policy_logits = pred_out.At("policy_logits");
    ANET_LOG_DEBUG("value=" << anet::ToDefString(value));
    ANET_LOG_DEBUG("policy_logits=" << anet::ToDefString(policy_logits));

    anet::TensorDict result;
    result["hidden_state"] = hidden_state;
    result["value"] = value;
    result["policy_logits"] = policy_logits;

    return result;
}

anet::TensorDict MuZeroNetworkModel::RecurrentInference(const torch::Tensor& hidden_state, const torch::Tensor& action) const
{
    ANET_PROFILE_FUNC();

    ANET_LOG_DEBUG("hidden_state=" << anet::ToDefString(hidden_state));
    ANET_ASSERT_SHAPE(hidden_state, { ANET_SHAPE_ANY, config_.hidden_state_dim });
    ANET_ASSERT_NAN(hidden_state);
    ANET_LOG_DEBUG("action=" << anet::ToDefString(action));

    // MuZero特有の勾配スケーリング・トリック
    // Forwardでは元の値をそのまま通し、Backwardの時だけ勾配を0.5倍にする
    auto scaled_hidden_state = hidden_state * 0.5f + hidden_state.detach() * 0.5f;

    // アクションが [B, 1] などの2次元で渡された場合を考慮し、[B] に平坦化する
    auto flat_action = action.dim() > 1 ? action.squeeze(1) : action;
    ANET_ASSERT_SHAPE(flat_action, { ANET_SHAPE_ANY }); // Squeeze後は1D(Batch)になっているはず

    // One-Hotベクトルに変換し、隠れ状態のデータ型 (通常はFloat32) に合わせる
    // (one_hotはデフォルトでint64を返すため、型合わせが必須)
    auto action_one_hot = torch::nn::functional::one_hot(flat_action, num_actions_).to(hidden_state.dtype());
    ANET_ASSERT_SHAPE(action_one_hot, { ANET_SHAPE_ANY, num_actions_ });

    // 隠れ状態とOne-Hot化されたアクションを結合
    anet::TensorDict dyn_input({
        { "hidden_state", scaled_hidden_state },
        { "action_one_hot", action_one_hot }
        });

    // Dynamics: 隠れ状態 + アクション -> 次の隠れ状態, 報酬
    auto dyn_out = suite_->GetDynamicsNet()->Forward(dyn_input);
    auto next_hidden_state = dyn_out.At("hidden_state");
    auto reward = dyn_out.At("reward");
    ANET_ASSERT_SHAPE(next_hidden_state, { ANET_SHAPE_ANY, config_.hidden_state_dim });
    ANET_ASSERT_SHAPE(reward, { ANET_SHAPE_ANY, 1 });

    // 隠れ状態を [0, 1] に正規化
    next_hidden_state = ::ScaleHiddenState(next_hidden_state);

    // Prediction: 次の隠れ状態 -> 価値, 方策
    anet::TensorDict pred_input({ "hidden_state", next_hidden_state });
    auto pred_out = suite_->GetPredictionNet()->Forward(pred_input);
    torch::Tensor value = pred_out.At("value");
    torch::Tensor policy_logits = pred_out.At("policy_logits");

    anet::TensorDict result;
    result["hidden_state"] = next_hidden_state;
    result["reward"] = reward;
    result["value"] = value;
    result["policy_logits"] = policy_logits;

    return result;
}

void MuZeroNetworkModel::To(torch::Device device)
{
    suite_->to(device);
}


// ======================================================
// MCTS Data Structures
// ======================================================

void MinMaxStats::Update(float value)
{
    minimum_ = std::min(minimum_, value);
    maximum_ = std::max(maximum_, value);
}

float MinMaxStats::Normalize(float value) const
{
    if (maximum_ > minimum_) {
        float norm = (value - minimum_) / (maximum_ - minimum_);
        return std::clamp(norm, 0.0f, 1.0f);
    }
    return 0.5f;
}

Edge::Edge(int64_t action, float prior_prob)
    : action(action), prior_prob(prior_prob)
{
    ;
}

Node::Node()
{
    ;
}

MCTSTree::MCTSTree(const MCTSConfig& config)
    : config_(config)
{
    ;
}

std::unique_ptr<anet::graphviz::GraphViz> MCTSTree::CreateGraph(std::optional<int64_t> selected_action) const
{
    if (!root_) return nullptr;

    auto tree = std::make_unique<anet::graphviz::Tree>("MCTS_Snapshot", anet::graphviz::LayoutDirection::TopToBottom);

    // =======================================================
    // 選択されたアクション用のカスタムスタイルを登録
    // =======================================================
    anet::graphviz::EdgeStyle selected_edge;
    selected_edge.line_style = anet::graphviz::BorderStyle::Bold;
    selected_edge.color = "#27AE60";   // 目立つ緑色
    selected_edge.penwidth = 3.0f;     // 極太線
    tree->RegisterEdgeStyle("selected", selected_edge);

    anet::graphviz::NodeStyle selected_node;
    selected_node.border_style = anet::graphviz::BorderStyle::Bold;
    selected_node.color = "#27AE60";
    tree->RegisterNodeStyle("selected", selected_node);

    // =======================================================

    constexpr int MAX_NODES = 300;
    int node_count = 0;

    // 表示用の連番カウンターとIDマッピング
    int display_id_counter = 0;
    std::unordered_map<std::string, int> display_ids;

    std::queue<std::pair<std::shared_ptr<Node>, std::string>> q;

    // ルートノードのID
    std::string root_id = "node_root";
    display_ids[root_id] = display_id_counter++; // ルートは #0

    // ルートノードを柄
    tree->AddNode(root_id, "highlight").label
        .SetTitle("Root State")
        .AddAttr("V", root_->value)
        .AddAttr("N", root_->visit_count);
    q.push({ root_, root_id });

    while (!q.empty() && node_count < MAX_NODES) {
        auto [curr_node, curr_id] = q.front();
        q.pop();
        node_count++;

        for (const auto& edge : curr_node->edges) {
            if (edge->visit_count == 0 && edge->prior_prob < 0.01f) continue;

            std::string child_id = curr_id + "_" + std::to_string(edge->action);

            // このエッジが「ルートからの手」であり、かつ「実際に選ばれたAction」か判定
            bool is_selected = (curr_id == "node_root" && selected_action.has_value() && edge->action == *selected_action);

            // スタイルの決定
            std::string edge_style = "default";
            if (is_selected) {
                edge_style = "selected"; // 決定打は緑の極太線
            } else if (edge->visit_count > curr_node->visit_count * 0.5f) {
                edge_style = "highlight"; // 最有力候補(選ばれなかったが惜しかった手)は赤線
            }

            // Edge（Acion）を追加
            auto& dot_edge = tree->AddEdge(curr_id, child_id, edge_style);
            dot_edge.weight = std::max(1.0f, std::log10(static_cast<float>(edge->visit_count) + 1.0f));

            // Edgeラベルのタイトル
            if (is_selected) {
                dot_edge.label.SetTitle("* Action: " + std::to_string(edge->action));
            } else {
                dot_edge.label.SetTitle("Action: " + std::to_string(edge->action));
            }

            // Edgeラベルの属性
            dot_edge.label
                .AddAttr("N", edge->visit_count)
                .AddAttr("Q", edge->q_value)
                .AddAttr("P", edge->prior_prob)
                .AddAttr("R", edge->reward);

            if (edge->child) {
                std::string node_style = "default";
                if (is_selected) {
                    node_style = "selected"; // 選ばれた先のノードも緑の枠にする
                } else if (edge->child->visit_count <= 5) {
                    node_style = "muted";
                }

                // 表示用ノードID
                int child_display_id = display_id_counter++;
                display_ids[child_id] = child_display_id;

                // 子ノードを追加
                auto& dot_child = tree->AddNode(child_id, node_style);
                dot_child.label
                    .SetTitle("State (#" + std::to_string(child_display_id) + ")") // タイトルにノード番号を振る
                    .AddAttr("N", edge->child->visit_count)
                    .AddAttr("V", edge->child->value);

                q.push({ edge->child, child_id });
            } else {
                tree->AddNode(child_id, "muted").label.SetTitle("Unexpanded");
            }
        }
    }

    return tree;
}


// ======================================================
// MCTSEngine
// ======================================================

MCTSEngine::MCTSEngine(const MCTSConfig& config, std::shared_ptr<MuZeroNetworkModel> model, const anet::rl::ActionSpec& action_spec, std::optional<seed_t> seed)
    : anet::RandomHolder(seed)
    , config_(config), model_(std::move(model)), num_actions_(action_spec.GetNumActions())
{
    ANET_ASSERT(model_ != nullptr);
    ANET_ASSERT(rnd_ != nullptr);
}

void MCTSEngine::ExpandNode(std::shared_ptr<Node> node, const torch::Tensor& policy_logits)
{
    ANET_PROFILE_FUNC();

    // ロジットをソフトマックスで確率分布に変換
    torch::NoGradGuard no_grad;
    auto probs = torch::softmax(policy_logits, /*dim=*/-1).squeeze(0); // [1, A] -> [A]

    // CPUへ転送してアクセス (GPUの場合は同期が発生する)
    probs = probs.cpu();    // 同期発生

    node->edges.resize(num_actions_);
    for (int64_t a = 0; a < num_actions_; ++a) {
        node->edges[a] = std::make_shared<Edge>(a, probs[a].item<float>());
    }
}

void MCTSEngine::AddExplorationNoise(std::shared_ptr<Node> node)
{
    ANET_PROFILE_FUNC();

    // ディリクレノイズの生成
    /// @todo 試作版では std::gamma_distribution を用いてシンプルなディリクレノイズを生成
    std::vector<float> noise(num_actions_);
    float sum = 0.0f;
    for (int64_t i = 0; i < num_actions_; ++i) {
        noise[i] = rnd_->Gamma(config_.root_dirichlet_alpha, 1.0f);
        sum += noise[i];
    }
    if (sum < 1e-8f) sum = 1e-8f; // ゼロ除算防止の安全策

    // ノイズのブレンド
    float frac = config_.root_exploration_fraction;
    for (int64_t i = 0; i < num_actions_; ++i) {
        auto edge = node->edges[i];
        edge->prior_prob = edge->prior_prob * (1.0f - frac) + (noise[i] / sum) * frac;
    }
}

int64_t MCTSEngine::SelectAction(std::shared_ptr<Node> node, const MinMaxStats& min_max_stats)
{
    ANET_PROFILE_FUNC();

    int64_t best_action = -1;
    float best_ucb = std::numeric_limits<float>::lowest();

    for (const auto& edge : node->edges) {
        float ucb = CalculateUCBScore(node, edge, min_max_stats);
        if (ucb > best_ucb) {
            best_ucb = ucb;
            best_action = edge->action;
        }
    }

    ANET_ASSERT(best_action != -1);
    return best_action;
}

float MCTSEngine::CalculateUCBScore(std::shared_ptr<Node> parent, std::shared_ptr<Edge> edge, const MinMaxStats& min_max_stats)
{
    // PUCTアルゴリズムによるスコア計算
    float pb_c = std::log((parent->visit_count + config_.pb_c_base + 1.0f) / config_.pb_c_base) + config_.pb_c_init;
    pb_c *= std::sqrt(static_cast<float>(parent->visit_count)) / (edge->visit_count + 1.0f);

    float prior_score = pb_c * edge->prior_prob;

    if (edge->visit_count > 0) {
        float normalized_q = min_max_stats.Normalize(edge->q_value);
        return normalized_q + prior_score;
    } else {
        // 未訪問の場合は、親ノードの予測Valueを使って正規化スコアをゲタ履きさせる
        float normalized_parent_v = min_max_stats.Normalize(parent->value);
        return normalized_parent_v + prior_score;
    }
}

void MCTSEngine::Backpropagate(const std::vector<std::shared_ptr<Edge>>& search_path, float value, MinMaxStats& min_max_stats)
{
    ANET_PROFILE_FUNC();

    // 割引報酬和を計算しながら木を遡る
    // 本来は value = r + gamma * v だが、経路を下から遡るために逆順で更新する

    float current_value = value;
    for (auto it = search_path.rbegin(); it != search_path.rend(); ++it) {
        auto edge = *it;

        // 価値の更新
        current_value = edge->reward + config_.discount * current_value;

        // Edgeの統計情報を更新
        edge->q_value = (edge->visit_count * edge->q_value + current_value) / (edge->visit_count + 1);
        edge->visit_count += 1;

        // 子ノード(State)の訪問回数も増やす
        if (edge->child) {
            edge->child->visit_count += 1;
        }

        // MinMaxStatsの更新 (正規化用)
        min_max_stats.Update(edge->q_value);
    }
}

std::shared_ptr<MCTSTree> MCTSEngine::Search(
    const torch::Tensor& initial_hidden_state, const torch::Tensor& initial_policy_logits, float initial_value, bool add_noise)
{
    ANET_PROFILE_FUNC();

    /// @todo MuZero試作制約：現在は1スレッド/1状態の探索。将来的にBatched MCTSへの対応が必要

    auto tree = std::make_shared<MCTSTree>(config_);
    auto root = std::make_shared<Node>();

    // ①ルートノードの初期化
    root->hidden_state = initial_hidden_state;
    root->value = initial_value;
    ExpandNode(root, initial_policy_logits);
    if (add_noise) {
        AddExplorationNoise(root);
    }

    tree->SetRoot(root);

    // ②シミュレーション(探索)ループ
    for (int i = 0; i < config_.num_simulations; ++i) {
        auto current_node = root;
        std::vector<std::shared_ptr<Edge>> search_path;

        // ②-1 Select (末端ノードに到達するまで木を降下)
        while (current_node->IsExpanded()) {
            int64_t action = SelectAction(current_node, tree->GetMinMaxStats());
            auto edge = current_node->edges[action];
            search_path.push_back(edge);

            if (edge->child == nullptr) {
                break; // 未展開の末端ノードに到達
            }
            current_node = edge->child;
        }

        // search_pathの最後は必ず展開対象のエッジになる
        auto leaf_edge = search_path.back();
        auto parent_node = current_node; // 降下しきった時のノードが親

        // ②-2 Expand & Evaluate (Dynamics と Prediction を用いて展開)
        // テンソルを [B=1, ...] の形式に整える
        auto action_tensor = torch::tensor({ leaf_edge->action }, torch::dtype(torch::kInt64).device(parent_node->hidden_state.device())).unsqueeze(0);

        /// @todo MuZero試作制約：カテゴリカル分布予測から期待値への変換を省略し、直接スカラー値を使用している
        auto infer_out = model_->RecurrentInference(parent_node->hidden_state, action_tensor);
        ANET_PROFILE_SCOPE(sync);
        float reward = infer_out.At("reward").item<float>();    // GPU同期
        float value = infer_out.At("value").item<float>();      // GPU同期
        ANET_PROFILE_SCOPE_END(sync);

        // 新しい子ノードを構築してエッジに接続
        auto child_node = std::make_shared<Node>();
        child_node->hidden_state = infer_out.At("hidden_state");
        child_node->value = value;
        leaf_edge->reward = reward;
        leaf_edge->child = child_node;

        ExpandNode(child_node, infer_out.At("policy_logits"));

        // ②-3 Backpropagate (経路に沿ってQ値と訪問回数を更新)
        Backpropagate(search_path, value, tree->GetMinMaxStats());
        root->visit_count += 1;
    }

    return tree;
}


// ======================================================
// MuZeroActionInfo
// ======================================================

class MuZeroActionInfo : public anet::rl::BatchActionInfo {
public:
    MuZeroActionInfo(const torch::Tensor action, const anet::TensorDict& info, const anet::rl::AuxData& aux, std::vector<std::shared_ptr<MCTSTree>> mcts_trees)
        : BatchActionInfo(action, info, aux), mcts_trees_(std::move(mcts_trees))
    {
    }
    std::shared_ptr<BatchActionInfo> To(torch::Device device) const override
    {
        // 自分自身(MuZeroActionInfo)を make_shared で構築し直す。
        // この時、基底の Tensor 類は device 転送しつつ、MCTSのポインタはそのまま引き継ぐ
        auto cloned = std::make_shared<MuZeroActionInfo>(GetAction(device), info_, aux_, mcts_trees_);
        cloned->GetInfo() = this->GetInfo().To(device);
        cloned->GetAuxData() = this->GetAuxData();

        // 基底クラスの shared_ptr<BatchActionInfo> として返却（暗黙のアップキャスト）
        return cloned;
    }
    std::unique_ptr<anet::graphviz::GraphViz> CreateGraph(const std::string& key, int64_t index) const override
    {
        if (key != "mcts_tree" || mcts_trees_.empty()) return nullptr;

        int64_t target_idx = (index >= 0 && index < static_cast<int64_t>(mcts_trees_.size())) ? index : 0;

        // 自分が最終的に選択した行動(Action)をテンソルから取得する
        auto action_tensor = GetAction();
        std::optional<int64_t> selected_action = std::nullopt;
        if (action_tensor.defined() && action_tensor.size(0) > target_idx) {
            selected_action = action_tensor[target_idx].item<int64_t>();
        }

        // MCTSツリーに選択されたアクションを伝えて描画を依頼する
        return mcts_trees_[target_idx]->CreateGraph(selected_action);
    }
private:
    std::vector<std::shared_ptr<MCTSTree>> mcts_trees_;
};


// ======================================================
// MuZeroActor
// ======================================================

constexpr float kGreedyTemperature = 1e-3f;

VisitPolicy anet::rl::muzero_proto::SelectVisitPolicy(
    const std::vector<std::shared_ptr<Edge>>& edges, float temperature, float uniform_sample)
{
    VisitPolicy result{.probabilities = std::vector<float>(edges.size(), 0.0f), .action = -1};
    const auto most_visited = [&edges] {
        return *std::max_element(edges.begin(), edges.end(), [](const auto& a, const auto& b) {
            return a->visit_count < b->visit_count;
        });
    };
    if (temperature < kGreedyTemperature) {
        // 同率なら先頭の辺を選ぶ。搾取時は乱数を消費しない。
        result.action = most_visited()->action;
        result.probabilities[result.action] = 1.0f;
        return result;
    }

    // 通常の設定では元の float の累乗・加算順を保つ。
    const float inv_temp = 1.0f / temperature;
    float sum = 0.0f;
    for (size_t i = 0; i < edges.size(); ++i) {
        if (edges[i]->visit_count > 0) {
            result.probabilities[i] = std::pow(static_cast<float>(edges[i]->visit_count), inv_temp);
            sum += result.probabilities[i];
        }
    }
    // 個別の累乗またはその総和が溢れた場合だけ、最大の辺の重みを1にして計算し直す。
    const bool rescaled = !std::isfinite(sum);
    if (rescaled) {
        const float max_visits = static_cast<float>(most_visited()->visit_count);
        sum = 0.0f;
        for (size_t i = 0; i < edges.size(); ++i) {
            const float ratio = static_cast<float>(edges[i]->visit_count) / max_visits;
            result.probabilities[i] = std::pow(ratio, inv_temp);
            sum += result.probabilities[i];
        }
    }
    if (sum < 1e-8f) sum = 1e-8f;

    // 累積重みと比較してから、同じ重みを学習用の確率に変換する。
    const float draw = uniform_sample * sum;
    float cumulative = 0.0f;
    const int64_t last = static_cast<int64_t>(edges.size()) - 1;
    result.action = last;
    for (int64_t i = 0; i <= last; ++i) {
        const float weight = result.probabilities[i];
        result.probabilities[i] = weight / sum;
        cumulative += weight;
        if (draw <= cumulative && result.action == last && (!rescaled || weight > 0.0f)) result.action = i;
    }
    return result;
}

MuZeroActor::MuZeroActor(
    const ActorConfig& actor_config, const MCTSConfig& mcts_config,
    std::shared_ptr<std::shared_mutex> mutex,
    std::shared_ptr<MuZeroNetworkModel> model, const anet::rl::ActionSpec& action_spec, torch::Device device, std::optional<seed_t> seed)
    : anet::RandomHolder(seed)
    , mutex_(mutex)
    , actor_config_(actor_config), model_(model), num_actions_(action_spec.GetNumActions()), device_(device)
{
    ANET_ASSERT(model_ != nullptr);
    ANET_ASSERT(rnd_ != nullptr);

    // MCTSエンジンには MCTSConfig だけを渡す (関心の分離が完了)
    mcts_engine_ = std::make_shared<MCTSEngine>(mcts_config, model_, action_spec, seed);
}

void MuZeroActor::Sync()
{
    /// @todo MuZero試作制約：Actor向けのModelのClone非対応
}

std::shared_ptr<anet::rl::BatchActionInfo> MuZeroActor::MakeAction(const anet::rl::StepCounts& step, const anet::rl::BatchState& state, const anet::rl::MakeActionOptions& options) const
{
    ANET_PROFILE_FUNC();
    state.RequireAllRowsActive("MuZeroActor::MakeAction");

    // 表示用の追加出力は未実装なので、最初の要求だけ理由を知らせる。
    if (options.nn_trace && !nn_trace_warned_) {
        anet::log::warn() << "MuZeroActor: nn_trace=true requested; nn_trace is not implemented. Continuing without nn_trace.";
        nn_trace_warned_ = true;
    }
    torch::NoGradGuard grad_guard;

    int64_t batch_size = state.obs.Size(0);

    // デバイス転送
    auto batch_obs_dev = state.obs.To(device_, /*non_blocking=*/true); //anet::rl::ToUnifiedObservation(state.obs).to(device_, /*non_blocking=*/true);

    // バッチ分の結果を格納するテンソルを準備
    auto out_actions = torch::empty({ batch_size }, torch::TensorOptions().dtype(torch::kInt64));
    auto out_target_policies = torch::empty({ batch_size, num_actions_ }, torch::TensorOptions().dtype(torch::kFloat32));
    auto out_root_values = torch::empty({ batch_size, 1 }, torch::TensorOptions().dtype(torch::kFloat32));

    // 学習側countsでActor自身の温度を更新し、他Actorとは共有しない。
    const float progress = std::clamp(static_cast<float>(step.exp_step)
        / static_cast<float>(std::max<int64_t>(1, actor_config_.temp_decay_steps)), 0.0f, 1.0f);
    const float temperature = actor_config_.temp_start
        - progress * (actor_config_.temp_start - actor_config_.temp_end);
    latest_tau_ = temperature;

    /// @todo MuZero試作制約：MCTSは各環境で逐次実行しているため、探索のバッチ化が必要。

    // 読込排他開始
    std::shared_lock<std::shared_mutex> lock(*mutex_);
    std::vector<std::shared_ptr<MCTSTree>> out_trees(batch_size);

    for (int64_t b = 0; b < batch_size; ++b) {

        // Initial Inference (観測から初期の隠れ状態・価値・方策を得る)
        auto single_obs = batch_obs_dev[b].Unsqueeze(0); // [1, obs_dim...]
        auto infer_out = model_->InitialInference(single_obs);
        auto hidden_state = infer_out.At("hidden_state");
        auto policy_logits = infer_out.At("policy_logits");

        float value = 0.0f;
        {
            ANET_PROFILE_SCOPE(sync_initial_value);
            value = infer_out.At("value").item<float>();       // GPU同期
        }

        // MCTSの実行
        auto tree = mcts_engine_->Search(hidden_state, policy_logits, value, actor_config_.add_exploration_noise);
        auto root = tree->GetRoot();

        // 可視化用にTreeを保存
        out_trees[b] = tree;

        // 探索時だけ lane ごとに1回引き、重みを計算し直す場合も同じ標本を使う。
        const float uniform_sample = temperature < kGreedyTemperature ? 0.0f : rnd_->Uniform01();
        const auto [target_policy, selected_action] = SelectVisitPolicy(root->edges, temperature, uniform_sample);

        ANET_ASSERT(selected_action >= 0 && selected_action < num_actions_);

        // バッチ出力用のテンソルに書き込み
        out_actions[b] = selected_action;
        out_target_policies[b] = torch::tensor(target_policy, torch::dtype(torch::kFloat32));
        out_root_values[b] = root->value;
    }

    if (options.forced_actions) out_actions = options.forced_actions->Apply(out_actions, num_actions_);

    // 学習に必要な MCTSの結果(ターゲット) を info ディクショナリに格納
    // これらは ReplayBuffer に保存され、Learner で Loss の計算に使われる
    anet::TensorDict info;
    info["target_policy"] = out_target_policies;
    info["root_value"] = out_root_values;

    // BatchActionInfo を返却
    return std::make_shared<MuZeroActionInfo>(out_actions, info, anet::rl::AuxData(), std::move(out_trees));
}


// ======================================================
// MuZeroLearner
// ======================================================

MuZeroLearner::MuZeroLearner(
    const LearnerConfig& config,
    std::shared_ptr<std::shared_mutex> mutex,
    std::shared_ptr<MuZeroNetworkModel> model, std::shared_ptr<MuZeroReplayBuffer> replay_buffer, torch::Device device, float gamma)
    : config_(config)
    , gamma_(gamma)
    , mutex_(mutex)
    , model_(std::move(model))
    , replay_buffer_(std::move(replay_buffer))
    , device_(device)
{
    ANET_ASSERT(model_ != nullptr);
    ANET_ASSERT(replay_buffer_ != nullptr);

    // Optimizerの初期化
    auto optim_opts = torch::optim::AdamWOptions(config_.learning_rate).weight_decay(config_.weight_decay);
    optimizer_ = std::make_unique<torch::optim::AdamW>(model_->GetSuite()->parameters(), optim_opts);
}

anet::rl::BatchUpdateResultList MuZeroLearner::UpdateFromBatch(
    const anet::rl::StepCounts& step, const anet::rl::BatchExperience& experiences)
{
    ANET_PROFILE_FUNC();
    experiences.state.RequireAllRowsActive("MuZeroLearner::UpdateFromBatch");

    // Runnerから渡された最新の経験をReplayBufferに蓄積する
    replay_buffer_->Push(experiences, gamma_);

    // バッファ量不十分なら何もしない
    if (replay_buffer_->Size() < config_.batch_size) {
        return {};
    }

    // Kステップ展開(Unroll)されたバッチデータをサンプリング
    auto sample = replay_buffer_->Sample(config_.batch_size, device_, gamma_);

    // [ASSERT] サンプリング直後のバッチ形状チェック
    int64_t B = sample.obs.Size(0);
    int64_t K = sample.actions.size(1);
    int64_t num_actions = sample.target_policies.size(2);
    ANET_ASSERT(B == config_.batch_size);
    ANET_ASSERT_SHAPE(sample.actions, { B, K });
    ANET_ASSERT_SHAPE(sample.target_rewards, { B, K });
    ANET_ASSERT_SHAPE(sample.target_values, { B, K + 1 });
    ANET_ASSERT_SHAPE(sample.target_policies, { B, K + 1, num_actions });
    ANET_ASSERT_SHAPE(sample.masks, { B, K + 1 });

    // ここから先はモデルの推論と重み更新が走るため、書込排他を取得する
    std::unique_lock<std::shared_mutex> lock(*mutex_);

    // 更新準備
    anet::TrainingModeGuard train_guard(*model_->GetSuite(), true);
    optimizer_->zero_grad();

    // loss値計算用
    torch::Tensor total_loss = torch::zeros({ 1 }, torch::TensorOptions().dtype(torch::kFloat32).device(device_));
    torch::Tensor total_v_loss = torch::zeros_like(total_loss);
    torch::Tensor total_p_loss = torch::zeros_like(total_loss);
    torch::Tensor total_r_loss = torch::zeros_like(total_loss);


    // =================================================================
    // Initial Inference (t = 0)
    // =================================================================

    auto initial_out = model_->InitialInference(sample.obs);
    torch::Tensor hidden_state = initial_out.At("hidden_state");
    torch::Tensor value = initial_out.At("value");
    torch::Tensor policy_logits = initial_out.At("policy_logits");
    torch::Tensor reward;
    ANET_ASSERT_SHAPE(hidden_state, { B, ANET_SHAPE_ANY });
    ANET_ASSERT_SHAPE(value, { B, 1 });
    ANET_ASSERT_SHAPE(policy_logits, { B, num_actions });
    ANET_ASSERT_NAN(hidden_state);
    ANET_ASSERT_NAN(value);
    ANET_ASSERT_NAN(policy_logits);

    float gradient_scale = 1.0f / static_cast<float>(K);

    // メトリクス用のアキュムレータ
    torch::Tensor total_v_mae = torch::zeros_like(total_loss);
    torch::Tensor total_r_mae = torch::zeros_like(total_loss);
    torch::Tensor total_entropy = torch::zeros_like(total_loss);
    torch::Tensor total_target_v = torch::zeros_like(total_loss);


    // =================================================================
    // BPTT Unroll Loop (t = 0 to K)
    // =================================================================
    for (int k = 0; k <= K; ++k) {

        auto target_value = sample.target_values.select(1, k);
        auto target_policy = sample.target_policies.select(1, k);
        auto mask = sample.masks.select(1, k);
        auto mask_sum = mask.sum() + 1e-8f; // ゼロ除算防止

        ANET_ASSERT_SHAPE(target_value, { B });
        ANET_ASSERT_SHAPE(target_policy, { B, num_actions });
        ANET_ASSERT_SHAPE(mask, { B });
        ANET_ASSERT_SHAPE(mask_sum, { });

        auto target_value_metrics = target_value.detach();
        auto mask_metrics = mask.detach();
        auto mask_sum_metrics = mask_sum.detach();

        // =================================================================
        // Value Loss
        // =================================================================

        /// @todo MuZero試作制約: 本来はValueをカテゴリカル分布で予測し、CrossEntropyでLossを計算する
        /// @todo MuZero試作制約: target_value に対して Invertible Transform を適用して分散を抑えるべき
        auto v_loss_raw = torch::nn::functional::mse_loss(
            value.squeeze(-1), target_value,
            torch::nn::functional::MSELossFuncOptions().reduction(torch::kNone));
        auto v_loss = (v_loss_raw * mask).sum() / mask_sum;

        // メトリクス：Value MAE & Target Value Mean
        auto value_metrics = value.detach().squeeze(-1);
        auto v_diff = torch::abs(value_metrics - target_value_metrics);
        total_v_mae += (v_diff * mask_metrics).sum() / mask_sum_metrics;
        total_target_v += (target_value_metrics * mask_metrics).sum() / mask_sum_metrics;

        // =================================================================
        // Policy Loss
        // =================================================================

        auto log_probs = torch::log_softmax(policy_logits, /*dim=*/-1);
        auto p_loss_raw = -torch::sum(target_policy * log_probs, /*dim=*/-1);
        auto p_loss = (p_loss_raw * mask).sum() / mask_sum;

        // メトリクス: Policy Entropy (予測分布のエントロピー)
        auto log_probs_metrics = log_probs.detach();
        auto probs = torch::exp(log_probs_metrics);
        auto entropy_raw = -torch::sum(probs * log_probs_metrics, /*dim=*/-1);
        total_entropy += (entropy_raw * mask_metrics).sum() / mask_sum_metrics;

        // =================================================================
        // Reward Loss
        // =================================================================

        torch::Tensor r_loss = torch::zeros_like(v_loss);
        if (k > 0) {
            auto target_reward = sample.target_rewards.select(1, k - 1);
            ANET_ASSERT_SHAPE(target_reward, { B });

            auto prev_mask = sample.masks.select(1, k - 1);
            auto prev_mask_sum = prev_mask.sum() + 1e-8f;

            auto r_loss_raw = torch::nn::functional::mse_loss(
                reward.squeeze(-1), target_reward,
                torch::nn::functional::MSELossFuncOptions().reduction(torch::kNone));
            r_loss = (r_loss_raw * prev_mask).sum() / prev_mask_sum;

            // メトリクス: Reward MAE
            auto reward_metrics = reward.detach().squeeze(-1);
            auto target_reward_metrics = target_reward.detach();
            auto prev_mask_metrics = prev_mask.detach();
            auto prev_mask_sum_metrics = prev_mask_sum.detach();
            auto r_diff = torch::abs(reward_metrics - target_reward_metrics);
            total_r_mae += (r_diff * prev_mask_metrics).sum() / prev_mask_sum_metrics;
        }

        // [ASSERT] 各LossのNaNチェック
        ANET_ASSERT_NAN(v_loss);
        ANET_ASSERT_NAN(p_loss);
        ANET_ASSERT_NAN(r_loss);

        total_v_loss += v_loss;
        total_p_loss += p_loss;
        total_r_loss += r_loss;

        auto step_loss =
            (v_loss * config_.value_loss_weight) +
            (p_loss * config_.policy_loss_weight) +
            (r_loss * config_.reward_loss_weight);

        total_loss += step_loss * gradient_scale;

        //  次のステップへ (Dynamicsによる未来予測)
        if (k < K) {
            auto action = sample.actions.select(1, k);
            ANET_ASSERT_SHAPE(action, { B });

            auto dyn_out = model_->RecurrentInference(hidden_state, action);
            hidden_state = dyn_out.At("hidden_state");
            reward = dyn_out.At("reward");
            value = dyn_out.At("value");
            policy_logits = dyn_out.At("policy_logits");

            // [ASSERT] Recurrent推論結果の形状とNaNチェック
            ANET_ASSERT_SHAPE(hidden_state, { B, ANET_SHAPE_ANY });
            ANET_ASSERT_SHAPE(reward, { B, 1 });
            ANET_ASSERT_SHAPE(value, { B, 1 });
            ANET_ASSERT_SHAPE(policy_logits, { B, num_actions });
            ANET_ASSERT_NAN(hidden_state);
            ANET_ASSERT_NAN(reward);
            ANET_ASSERT_NAN(value);
            ANET_ASSERT_NAN(policy_logits);
        }
    }


    // =================================================================
    // Backpropagation & Optimization
    // =================================================================

    ANET_ASSERT_NAN(total_loss); // Backward直前の最終確認
    {
        ANET_PROFILE_SCOPE(backward);
        total_loss.backward();
    }
    torch::nn::utils::clip_grad_norm_(model_->GetSuite()->parameters(), config_.max_grad_norm);
    {
        ANET_PROFILE_SCOPE(optimizer_step);
        optimizer_->step();
    }

    /// @todo MuZero試作制約: PER (Prioritized Experience Replay) を実装した場合、ここで計算した誤差をPriorityとして返却する必要がある

    auto result = std::make_shared<MuZeroUpdateResult>();
    result->total_loss = total_loss.detach();
    result->value_loss = (total_v_loss * gradient_scale).detach();
    result->policy_loss = (total_p_loss * gradient_scale).detach();
    result->reward_loss = (total_r_loss * gradient_scale).detach();
    // 各時点の平均を等しく扱う。価値と方策は起点からKまで、報酬は遷移前の起点からK−1まで。
    // Replay の起点には必ず有効な標本があり、どちらの分母も1以上になる。
    const auto valid_times = sample.masks.any(0);
    const auto value_count = valid_times.sum();
    const auto reward_count = valid_times.narrow(0, 0, K).sum();
    result->value_mae = total_v_mae / value_count;
    result->reward_mae = total_r_mae / reward_count;
    result->policy_entropy = total_entropy / value_count;
    result->target_value_mean = total_target_v / value_count;

    return { result };
}
