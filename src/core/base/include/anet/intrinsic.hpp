#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "anet/config.hpp"
#include "anet/random.hpp"
#include "anet/serialize.hpp"

namespace anet::graphviz { class GraphViz; }
namespace anet::nn { struct NetworkGraphVizConfig; }

namespace anet::rl::intrinsic {

    /// 読むだけの採点結果。lane ごとの倍率と方式が宣言した診断値を CPU float で持つ。
    struct LifelongNoveltyEstimateResult {
        torch::Tensor multipliers;
        std::map<std::string, torch::Tensor> diagnostics;
    };

    /// 一生の新しさを倍率として返す。呼び出し側が報酬への合成を所有する。
    class LifelongNoveltyEstimator : public anet::Serializable {
    public:
        /// 観測を採点して統計を更新し、入力と同じ device の float の lane ごとの倍率を返す。
        virtual torch::Tensor Estimate(const anet::TensorDict& observations) = 0;
        /// 重み・統計・件数・集約診断を更新せず採点する。forward 自体の副作用は方式の制約に従う。
        virtual LifelongNoveltyEstimateResult EstimateWithoutUpdate(const anet::TensorDict& observations) const = 0;
    public:
        /// 元と独立した同じ状態の推定器を作る。呼び出し中は元を更新しない。
        virtual std::unique_ptr<LifelongNoveltyEstimator> Clone() const = 0;
    public:
        /// 任意のdeviceの観測すべてで補助学習を1 step進めたらtrueを返す。統計は更新しない。
        /// warm-up中だけは何も進めずfalseを返す。抽選と刻みは呼び出し側が持つ。
        /// Estimate と観測・順序・回数を揃える必要はなく、操作間ではいつでも Save/Load できる。
        virtual bool Learn(const anet::TensorDict& observations) = 0;
    public:
        /// 認識する診断キーを常に返し、未成立の値は NaN とする。
        virtual std::map<std::string, float> Diagnostics() const = 0;
        /// 次に採点する batch で、スケーラによる変換後の内的報酬を 0 にするかを返す。
        virtual bool SuppressesBonus() const = 0;
    public:
        /// Network の図を推定器の中での役割名とともに返す。
        virtual std::map<std::string, std::unique_ptr<anet::graphviz::GraphViz>> MakeNetworkGraphs(
            const anet::nn::NetworkGraphVizConfig& config) const = 0;
        virtual ~LifelongNoveltyEstimator() = default;
    };

    /// 設定キーの解釈と方式固有の構築を、呼び出し側から隠す。
    class LifelongNoveltyEstimatorFactory {
    public:
        /// 推定器を作らない場合も認識する診断キーを、初期値NaNとともに返す。
        static std::map<std::string, float> InitialDiagnostics();
        static std::vector<std::string> LaneDiagnosticKeys();
        static std::unique_ptr<LifelongNoveltyEstimator> Create(
            const anet::ConfigData& config_data, const std::string& prefix,
            const anet::TensorSpecMap& observation_spec, const torch::Device& device,
            const anet::SeedMaker& seed_maker);
    };

} // namespace anet::rl::intrinsic
