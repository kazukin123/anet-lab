#pragma once

#include "anet/config.hpp"
#include "anet/rl.hpp"

namespace anet::test {

    /// MuZero のテストで使う、2行動の環境、小さな3つの Network の設定、MetricsLogger。
    struct MuZeroTestContext {
        MuZeroTestContext();
        ~MuZeroTestContext();

        /// 固定したベクトル観測、指定した lane 数と終端フラグでレーンのバッチを作る。
        static rl::BatchState MakeState(int lanes, bool terminal);

        rl::EnvSpec env_spec;
        ConfigData data;
    };

} // namespace anet::test
