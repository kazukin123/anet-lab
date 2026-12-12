// metrics_impl.hpp
#pragma once
#include <string_view>
#include <variant>
#include "anet/rl.hpp"

namespace anet::rl::metric_tokens {
    enum class Kind { KEY, EVENT, STEP, TARGET, SCOPE, EMA, ATTRIBUTE };
    struct MetricWord {
        std::string_view name;
        std::variant<EventType, StepAxis, EventField> value;
        bool canonical = true;
        bool shorthand = true;
        bool attribute = true;
    };

    inline constexpr MetricWord kMetricWords[] = {
        {.name = "train", .value = EventType::TRAIN},
        {.name = "learn", .value = EventType::LEARN},
        {.name = "episode_end", .value = EventType::EPISODE_END},
        {.name = "session_end", .value = EventType::SESSION_END},
        {.name = "train_step", .value = StepAxis::TRAIN, .canonical = true, .shorthand = true, .attribute = false},
        {.name = "train", .value = StepAxis::TRAIN, .canonical = false, .shorthand = false},
        {.name = "learn_step", .value = StepAxis::LEARN, .canonical = true, .shorthand = true, .attribute = false},
        {.name = "learn", .value = StepAxis::LEARN, .canonical = false, .shorthand = false},
        {.name = "exp_step", .value = StepAxis::EXP, .canonical = true, .shorthand = true, .attribute = true},
        {.name = "exp", .value = StepAxis::EXP, .canonical = false, .shorthand = false},
        {.name = "episode_step", .value = StepAxis::EPISODE, .canonical = true, .shorthand = true, .attribute = true},
        {.name = "episode", .value = StepAxis::EPISODE, .canonical = false, .shorthand = false},
        {.name = "update_step", .value = StepAxis::UPDATE, .canonical = true, .shorthand = true, .attribute = true},
        {.name = "update", .value = StepAxis::UPDATE, .canonical = false, .shorthand = false},
        {.name = "sim_step", .value = StepAxis::SIM, .canonical = true, .shorthand = true, .attribute = true},
        {.name = "sim", .value = StepAxis::SIM, .canonical = false, .shorthand = false},
        {.name = "actor", .value = EventField::ACTOR},
        {.name = "agent", .value = EventField::AGENT},
        {.name = "env", .value = EventField::ENV},
        {.name = "env_step", .value = EventField::ENV_STEP},
        {.name = "runner", .value = EventField::RUNNER},
        {.name = "exp", .value = EventField::EXPERIENCE},
        {.name = "batch_experience", .value = EventField::EXPERIENCE, .canonical = false},
        {.name = "update_result", .value = EventField::UPDATE_RESULT},
        {.name = "result", .value = EventField::UPDATE_RESULT, .canonical = false},
        {.name = "batch_update_result", .value = EventField::UPDATE_RESULT, .canonical = false},
        {.name = "action_info", .value = EventField::ACTION_INFO},
        {.name = "action", .value = EventField::ACTION_INFO, .canonical = false},
        {.name = "agent_step", .value = EventField::AGENT_STEP, .canonical = true, .shorthand = false, .attribute = false},
    };

    template<class T>
    std::string_view GetCanonicalName(T value)
    {
        for (const auto& word : kMetricWords) {
            const auto* typed = std::get_if<T>(&word.value);
            if (typed && *typed == value && word.canonical) return word.name;
        }
        return "unknown";
    }

    struct Token {
        Kind kind = Kind::KEY;
        std::string raw;
        std::string value;
        std::string attribute;
        std::optional<EventType> event;
        std::optional<StepAxis> step;
        std::optional<EventField> field;
    };
    std::vector<Token> ParseMetricTokens(const std::string& definition);
}
