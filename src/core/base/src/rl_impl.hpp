// rl_impl.hpp
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace anet::rl::detail {
    struct ObservationKeyParts {
        enum class Kind { WHOLE, SUBKEY, EMPTY_SUBKEY };
        Kind kind;
        std::string subkey;
    };

    std::optional<ObservationKeyParts> SplitObservationKey(const std::string& key, std::string_view base_key);
}
