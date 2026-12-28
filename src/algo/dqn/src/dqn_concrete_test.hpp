#pragma once

#include "anet/rl.hpp"

namespace anet::test {

    void CheckIntakeTensor(const torch::Tensor& x, const torch::Tensor& y);
    void CheckChildAction(const rl::BatchActionInfo& full, const rl::BatchActionInfo& reduced);
    void CheckStoppedCheckpoint(const rl::Agent& full, const rl::Agent& skipped, bool pending, bool decomposed = false);

}
