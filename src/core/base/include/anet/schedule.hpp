// anet/schedule.hpp

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "anet/config.hpp"
#include "anet/diag.hpp"

namespace anet {

    // ======================================================
    // ProfiledValue
    // ======================================================

    template<typename T>
    struct ProfiledValuePhaseConfig {
        std::string type = "constant";
        T value{};
        T start{};
        T end{};
        uint64_t steps = 0;
        double cycle_mult = 1.0;
        double time_constant = 1.0;
        ConfigFullKeyTable full_keys;
    };

    template<typename T>
    struct ProfiledValueConfig {
        std::string type = "constant";
        T value{};
        T start{};
        T end{};
        uint64_t steps = 0;
        double cycle_mult = 1.0;
        double time_constant = 1.0;
        std::vector<std::string> phases;
        anet::OrderedMap<std::string, ProfiledValuePhaseConfig<T>> phase;
        std::optional<T> min_value; ///< 設定入出力には含めないinclusiveな下限。
        std::optional<T> max_value; ///< 設定入出力には含めないinclusiveな上限。
        ConfigFullKeyTable full_keys;
    };

    namespace detail {

        inline bool IsProfiledValueRootType(const std::string& type)
        {
            return type == "constant"
                || type == "exponential"
                || type == "linear"
                || type == "cosine"
                || type == "cosine_restart"
                || type == "phased";
        }

        inline bool IsProfiledValuePhaseType(const std::string& type)
        {
            return type == "constant"
                || type == "exponential"
                || type == "linear"
                || type == "cosine"
                || type == "cosine_restart";
        }

        template<typename T>
        bool IsFiniteProfiledValue(T value)
        {
            if constexpr (std::is_floating_point_v<T>) {
                return std::isfinite(value);
            }
            return true;
        }

        template<typename T>
        std::optional<std::string> FindProfiledValueBoundsError(
            const ProfiledValueConfig<T>& config,
            const std::string& key,
            T value)
        {
            // 検査結果と失敗の通知を分け、利用側が複数対象の違反を一括報告できるようにする。
            std::ostringstream message;
            if (!IsFiniteProfiledValue(value)) {
                message << "ProfiledValue: active value must be finite. key=" << key
                    << " value=" << value << " expected=finite";
            } else if (config.min_value.has_value() && value < *config.min_value) {
                message << "ProfiledValue: active value is below min_value. key=" << key
                    << " value=" << value
                    << " min_value=" << *config.min_value
                    << " expected=>=" << *config.min_value;
            } else if (config.max_value.has_value() && value > *config.max_value) {
                message << "ProfiledValue: active value is above max_value. key=" << key
                    << " value=" << value
                    << " max_value=" << *config.max_value
                    << " expected=<=" << *config.max_value;
            } else {
                return std::nullopt;
            }
            return message.str();
        }

        template<typename T>
        void ValidateProfiledValueBounds(const ProfiledValueConfig<T>& config, const std::string& key, T value)
        {
            if (const auto error = FindProfiledValueBoundsError(config, key, value)) ANET_SYSTEM_ERROR(*error);
        }

        template<typename T>
        void ValidateProfiledValuePhaseConfig(
            const ProfiledValueConfig<T>& root_config,
            const ProfiledValuePhaseConfig<T>& config)
        {
            if (!IsProfiledValuePhaseType(config.type)) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: invalid phase type. key=" << config.full_keys.GetFullKey("type")
                    << " value=" << config.type
                    << " expected=constant|exponential|linear|cosine|cosine_restart");
            }
            if (config.steps == 0) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: phase steps must be greater than 0. key=" << config.full_keys.GetFullKey("steps")
                    << " value=" << config.steps << " expected=>=1");
            }
            if (config.type == "exponential" && (!std::isfinite(config.time_constant) || config.time_constant <= 0.0)) {
                ANET_SYSTEM_ERROR("ProfiledValue: invalid time_constant. key=" << config.full_keys.GetFullKey("time_constant") << " value=" << config.time_constant << " expected=finite >0");
            }
            if (config.type == "cosine_restart"
                && (!std::isfinite(config.cycle_mult) || config.cycle_mult <= 0.0)) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: cycle_mult must be greater than 0. key=" << config.full_keys.GetFullKey("cycle_mult")
                    << " value=" << config.cycle_mult << " expected=>0");
            }

            // phase typeが実際に参照する値だけを共通boundsで検証する。
            if (config.type == "constant") {
                ValidateProfiledValueBounds(root_config, config.full_keys.GetFullKey("value"), config.value);
            } else {
                ValidateProfiledValueBounds(root_config, config.full_keys.GetFullKey("start"), config.start);
                ValidateProfiledValueBounds(root_config, config.full_keys.GetFullKey("end"), config.end);
            }
        }

        template<typename T>
        void ValidateProfiledValueConfig(const ProfiledValueConfig<T>& config)
        {
            // bounds自体を先に検証し、active fieldのエラーへ誤って見せない。
            if (config.min_value.has_value() && !IsFiniteProfiledValue(*config.min_value)) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: min_value must be finite. key=" << config.full_keys.GetFullKey("min_value")
                    << " value=" << *config.min_value << " expected=finite");
            }
            if (config.max_value.has_value() && !IsFiniteProfiledValue(*config.max_value)) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: max_value must be finite. key=" << config.full_keys.GetFullKey("max_value")
                    << " value=" << *config.max_value << " expected=finite");
            }
            if (config.min_value.has_value()
                && config.max_value.has_value()
                && *config.min_value > *config.max_value) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: min_value must not exceed max_value. key=" << config.full_keys.GetFullKey("min_value")
                    << " min_value=" << *config.min_value
                    << " max_value=" << *config.max_value);
            }
            if (!IsProfiledValueRootType(config.type)) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: unknown type. key=" << config.full_keys.GetFullKey("type")
                    << " value=" << config.type
                    << " expected=constant|exponential|linear|cosine|cosine_restart|phased");
            }
            if ((config.type == "linear" || config.type == "cosine" || config.type == "cosine_restart")
                && config.steps == 0) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: steps must be greater than 0. key=" << config.full_keys.GetFullKey("steps")
                    << " value=" << config.steps << " expected=>=1");
            }
            if (config.type == "exponential" && (!std::isfinite(config.time_constant) || config.time_constant <= 0.0)) {
                ANET_SYSTEM_ERROR("ProfiledValue: invalid time_constant. key=" << config.full_keys.GetFullKey("time_constant") << " value=" << config.time_constant << " expected=finite >0");
            }
            if (config.type == "cosine_restart"
                && (!std::isfinite(config.cycle_mult) || config.cycle_mult <= 0.0)) {
                ANET_SYSTEM_ERROR(
                    "ProfiledValue: cycle_mult must be greater than 0. key=" << config.full_keys.GetFullKey("cycle_mult")
                    << " value=" << config.cycle_mult << " expected=>0");
            }

            // 最終typeが選択するfieldだけを検証し、dormant fieldは保持する。
            if (config.type == "constant") {
                ValidateProfiledValueBounds(config, config.full_keys.GetFullKey("value"), config.value);
            } else if (config.type == "linear" || config.type == "cosine" || config.type == "cosine_restart" || config.type == "exponential") {
                ValidateProfiledValueBounds(config, config.full_keys.GetFullKey("start"), config.start);
                ValidateProfiledValueBounds(config, config.full_keys.GetFullKey("end"), config.end);
            } else {
                if (config.phases.empty()) {
                    ANET_SYSTEM_ERROR(
                        "ProfiledValue: phases must not be empty for phased type. key=" << config.full_keys.GetFullKey("phases"));
                }
                for (const auto& phase_name : config.phases) {
                    if (config.phase.find(phase_name) == config.phase.end()) {
                        ANET_SYSTEM_ERROR(
                            "ProfiledValue: phase is listed but not defined. key=" << config.full_keys.GetFullKey("phases")
                            << " value=" << phase_name << " expected=defined phase");
                    }
                    ValidateProfiledValuePhaseConfig(config, config.phase.Get(phase_name));
                }
            }
        }

        template<typename T, typename Visitor>
        void VisitProfiledValueActiveFields(const ProfiledValueConfig<T>& config, Visitor&& visitor)
        {
            // 構造検証済みの設定から、実行時に読む欄だけを列挙する。
            constexpr const char* kConstant = "constant";
            if (config.type == kConstant) {
                visitor(config.full_keys.GetFullKey("value"), config.value);
            } else if (config.type == "phased") {
                for (const auto& name : config.phases) {
                    const auto& phase = config.phase.Get(name);
                    if (phase.type == kConstant) visitor(phase.full_keys.GetFullKey("value"), phase.value);
                    else {
                        visitor(phase.full_keys.GetFullKey("start"), phase.start);
                        visitor(phase.full_keys.GetFullKey("end"), phase.end);
                    }
                }
            } else {
                visitor(config.full_keys.GetFullKey("start"), config.start);
                visitor(config.full_keys.GetFullKey("end"), config.end);
            }
        }

        template<typename T>
        std::optional<std::string> FindProfiledValueBoundsError(const ProfiledValueConfig<T>& config)
        {
            // 構造は通常の読み込みで検証済み。boundsだけを変えた比較でもFATALを出さない。
            std::optional<std::string> error;
            VisitProfiledValueActiveFields(config, [&](const std::string& field, T value) {
                if (!error) error = FindProfiledValueBoundsError(config, field, value);
            });
            return error;
        }

        template<typename T>
        std::pair<T, T> GetProfiledValueActiveRange(const ProfiledValueConfig<T>& config)
        {
            ValidateProfiledValueConfig(config);
            T lower{}, upper{};
            bool first = true;
            VisitProfiledValueActiveFields(config, [&](const std::string&, T value) {
                if (first) {
                    lower = upper = value;
                    first = false;
                } else {
                    lower = std::min(lower, value);
                    upper = std::max(upper, value);
                }
            });
            return {lower, upper};
        }

    } // namespace detail

    template<typename T>
    struct ConfigReader<ProfiledValueConfig<T>> {
        static constexpr bool kEnabled = true;
        static void Read(
            Config& owner,
            const ConfigData& config_data,
            const std::string& key,
            ProfiledValueConfig<T>& value)
        {
            owner.ReadInheritedSubConfig(config_data, key, "type", value.type, value.full_keys, false);
            owner.ReadConfig(config_data, key, value.value, false);
            if (value.full_keys.Contains("value") && !owner.HasConfigValue(config_data, key)) {
                owner.RecordFullKey(key, value.full_keys.GetFullKey("value"));
            }
            owner.ReadInheritedSubConfig(config_data, key, "start", value.start, value.full_keys, false);
            owner.ReadInheritedSubConfig(config_data, key, "end", value.end, value.full_keys, false);
            owner.ReadInheritedSubConfig(config_data, key, "steps", value.steps, value.full_keys, false);
            owner.ReadInheritedSubConfig(config_data, key, "cycle_mult", value.cycle_mult, value.full_keys, false);
            owner.ReadInheritedSubConfig(config_data, key, "time_constant", value.time_constant, value.full_keys, false);
            owner.ReadInheritedSubConfig(config_data, key, "phases", value.phases, value.full_keys, false);
            value.full_keys = owner.GetFullKeys().Extract(key);
            value.full_keys.CopyFieldFrom("value", owner.GetFullKeys(), key);

            for (const auto& phase_name : value.phases) {
                const auto phase_key = owner.MakeTaggedSubConfigKey(key, "phase", phase_name);
                const bool has_explicit_definition =
                    owner.HasConfigValue(config_data, phase_key + ".type")
                    || owner.HasConfigValue(config_data, phase_key + ".value")
                    || owner.HasConfigValue(config_data, phase_key + ".start")
                    || owner.HasConfigValue(config_data, phase_key + ".end")
                    || owner.HasConfigValue(config_data, phase_key + ".steps")
                    || owner.HasConfigValue(config_data, phase_key + ".cycle_mult")
                    || owner.HasConfigValue(config_data, phase_key + ".time_constant");
                const auto existing_phase = value.phase.find(phase_name);
                if (!has_explicit_definition && existing_phase == value.phase.end()) {
                    continue;
                }

                // programmaticな既定phaseを保持し、明示fieldだけをlayer順に上書きする。
                ProfiledValuePhaseConfig<T> phase = existing_phase != value.phase.end()
                    ? value.phase.Get(phase_name)
                    : ProfiledValuePhaseConfig<T>{};

                owner.ReadInheritedSubConfig(config_data, phase_key, "type", phase.type, phase.full_keys, false);
                owner.ReadInheritedSubConfig(config_data, phase_key, "value", phase.value, phase.full_keys, false);
                owner.ReadInheritedSubConfig(config_data, phase_key, "start", phase.start, phase.full_keys, false);
                owner.ReadInheritedSubConfig(config_data, phase_key, "end", phase.end, phase.full_keys, false);
                owner.ReadInheritedSubConfig(config_data, phase_key, "steps", phase.steps, phase.full_keys, false);
                owner.ReadInheritedSubConfig(config_data, phase_key, "cycle_mult", phase.cycle_mult, phase.full_keys, false);
                owner.ReadInheritedSubConfig(config_data, phase_key, "time_constant", phase.time_constant, phase.full_keys, false);

                phase.full_keys = owner.GetFullKeys().Extract(phase_key);
                value.phase.Set(phase_name, phase);
            }
            detail::ValidateProfiledValueConfig(value);
            // 定数はbare、それ以外はtypeが使う欄だけをdumpへ残す。
            if (value.type == "constant") {
                owner.RecordConfigValue(key, value.value);
                return;
            }
            const auto record = [&](const std::string& root, const auto& profile, bool phase) {
                owner.RecordConfigValue(root + ".type", profile.type);
                if (phase || (profile.type != "exponential" && profile.type != "phased"))
                    owner.RecordConfigValue(root + ".steps", profile.steps);
                if (profile.type == "constant") {
                    owner.RecordConfigValue(root + ".value", profile.value);
                } else if (profile.type != "phased") {
                    owner.RecordConfigValue(root + ".start", profile.start);
                    owner.RecordConfigValue(root + ".end", profile.end);
                    if (profile.type == "cosine_restart")
                        owner.RecordConfigValue(root + ".cycle_mult", profile.cycle_mult);
                    if (profile.type == "exponential")
                        owner.RecordConfigValue(root + ".time_constant", profile.time_constant);
                }
            };
            record(key, value, false);
            if (value.type == "phased") {
                owner.RecordConfigValue(key + ".phases", value.phases);
                for (const auto& name : value.phases)
                    record(owner.MakeTaggedSubConfigKey(key, "phase", name), value.phase.Get(name), true);
            }
        }
    };

    template<typename T>
    class ProfiledValue {
        static_assert(std::is_arithmetic_v<T>, "ProfiledValue<T> requires arithmetic type T.");
    public:
        explicit ProfiledValue(ProfiledValueConfig<T> config)
            : config_(std::move(config))
        {
            detail::ValidateProfiledValueConfig(config_);
            value_ = Evaluate(0);
        }

        void Update(uint64_t step)
        {
            value_ = Evaluate(step);
        }

        T Value() const
        {
            return value_;
        }

        T Evaluate(uint64_t step) const
        {
            return EvaluateRootConfig(config_, step);
        }

        T EvaluateByIndex(size_t index, size_t count) const
        {
            if (config_.type == "constant") {
                return config_.value;
            }
            if (config_.type == "cosine_restart" || config_.type == "phased") {
                ANET_SYSTEM_ERROR("ProfiledValue: EvaluateByIndex does not support type. " << config_.full_keys.GetFullKey("type") << "=" << config_.type);
            }
            if (config_.type != "linear" && config_.type != "cosine") {
                ANET_SYSTEM_ERROR("ProfiledValue: EvaluateByIndex does not support type. " << config_.full_keys.GetFullKey("type") << "=" << config_.type);
            }
            if (count <= 1) {
                return config_.start;
            }
            const size_t clamped_index = std::min(index, count - 1);
            const double t = static_cast<double>(clamped_index) / static_cast<double>(count - 1);
            if (config_.type == "linear") {
                return Lerp(config_.start, config_.end, t);
            }

            const double weight = 0.5 * (1.0 + std::cos(kPi * t));
            return static_cast<T>(
                static_cast<double>(config_.end)
                + (static_cast<double>(config_.start) - static_cast<double>(config_.end)) * weight);
        }
    private:
        static constexpr double kPi = 3.14159265358979323846264338327950288;
    private:
        static T Lerp(T start, T end, double t)
        {
            return static_cast<T>(
                static_cast<double>(start)
                + (static_cast<double>(end) - static_cast<double>(start)) * t);
        }

        static T EvaluateTimeBased(
            const std::string& type,
            const ConfigFullKeyTable& full_keys,
            T start,
            T end,
            uint64_t steps,
            double cycle_mult,
            double time_constant,
            uint64_t step)
        {
            if (type == "exponential") {
                return static_cast<T>(static_cast<double>(end)
                    + (static_cast<double>(start) - static_cast<double>(end))
                        * std::exp(-static_cast<double>(step) / time_constant));
            }
            if (type == "linear") {
                if (step >= steps) return end;
                if constexpr (std::is_same_v<T, float>) {
                    const float t = static_cast<float>(step) / static_cast<float>(steps);
                    return start + t * (end - start);
                }
                return Lerp(start, end, static_cast<double>(step) / static_cast<double>(steps));
            }

            if (type == "cosine") {
                if (step >= steps) {
                    return end;
                }
                const double t = static_cast<double>(step) / static_cast<double>(steps);
                const double weight = 0.5 * (1.0 + std::cos(kPi * t));
                return static_cast<T>(
                    static_cast<double>(end)
                    + (static_cast<double>(start) - static_cast<double>(end)) * weight);
            }

            if (type == "cosine_restart") {
                double local_step = static_cast<double>(step);
                double cycle_steps = static_cast<double>(steps);

                if (cycle_mult == 1.0) {
                    local_step = std::fmod(local_step, cycle_steps);
                } else {
                    while (local_step >= cycle_steps && cycle_steps > 1.0) {
                        local_step -= cycle_steps;
                        cycle_steps = std::max(1.0, cycle_steps * cycle_mult);
                    }
                    if (local_step >= cycle_steps) {
                        local_step = std::fmod(local_step, cycle_steps);
                    }
                }

                const double t = local_step / cycle_steps;
                const double weight = 0.5 * (1.0 + std::cos(kPi * t));
                return static_cast<T>(
                    static_cast<double>(end)
                    + (static_cast<double>(start) - static_cast<double>(end)) * weight);
            }

            ANET_SYSTEM_ERROR("ProfiledValue: unsupported time-based type. " << full_keys.GetFullKey("type") << "=" << type);
            return T{};
        }

        static T EvaluatePhaseConfig(const ProfiledValuePhaseConfig<T>& config, uint64_t step)
        {
            if (config.type == "constant") {
                return config.value;
            }
            return EvaluateTimeBased(
                config.type,
                config.full_keys,
                config.start,
                config.end,
                config.steps,
                config.cycle_mult,
                config.time_constant,
                step);
        }

        static T EvaluatePhaseEnd(const ProfiledValuePhaseConfig<T>& config)
        {
            if (config.type == "constant") {
                return config.value;
            }
            return config.type == "exponential" ? EvaluatePhaseConfig(config, config.steps) : config.end;
        }

        T EvaluateRootConfig(const ProfiledValueConfig<T>& config, uint64_t step) const
        {
            if (config.type == "constant") {
                return config.value;
            }
            if (config.type == "linear" || config.type == "cosine" || config.type == "cosine_restart" || config.type == "exponential") {
                return EvaluateTimeBased(
                    config.type,
                    config.full_keys,
                    config.start,
                    config.end,
                    config.steps,
                    config.cycle_mult,
                    config.time_constant,
                    step);
            }
            if (config.type == "phased") {
                uint64_t phase_step = step;
                for (const auto& phase_name : config.phases) {
                    const auto& phase = config.phase.Get(phase_name);
                    if (phase_step < phase.steps) {
                        return EvaluatePhaseConfig(phase, phase_step);
                    }
                    phase_step -= phase.steps;
                }
                return EvaluatePhaseEnd(config.phase.Get(config.phases.back()));
            }

            ANET_SYSTEM_ERROR("ProfiledValue: unknown type. " << config.full_keys.GetFullKey("type") << "=" << config.type);
            return T{};
        }
    private:
        ProfiledValueConfig<T> config_;
        T value_{};
    };

} // namespace anet
