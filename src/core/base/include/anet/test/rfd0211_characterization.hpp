#pragma once

#include "anet/test/catch.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <torch/types.h>
#include "anet/common.hpp"

namespace anet::test {
    std::uint64_t HashBytes(std::span<const std::uint8_t> bytes);
    anet::json RecordTensor(const torch::Tensor& value);
    void CheckRecordedValues(const std::string& name, const anet::json& actual);
}
