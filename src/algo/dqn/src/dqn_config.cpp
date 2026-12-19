#include "dqn_config.hpp"
#include "dqn_math.hpp"

using namespace anet::rl::dqn;

constexpr char kConstantProfile[] = "constant";

// ======================================================
// Learner の設定
// ======================================================

void LearnerConfig::ValidateTrainingValues() const
{
    const auto check = [&](bool valid, const char* key, auto value, std::string_view expected) {
        if (!valid) {
            ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey(key) << "=" << value << "; expected " << expected << ".");
        }
    };
    constexpr char kPositiveFloat[] = "finite value > 0";
    constexpr char kPositiveInteger[] = "integer >= 1";
    const auto& top = top_episode;
    check(top.td.mode == kTopEpisodeNone || top.td.mode == kTopEpisodePlain || top.td.mode == kTopEpisodeSail,
        "top_episode.td.mode", top.td.mode, std::string(kTopEpisodeNone) + ", " + kTopEpisodePlain + " or " + kTopEpisodeSail);
    check(top.truncation_mode == LearnerConfig::kTopEpisodeExclude || top.truncation_mode == LearnerConfig::kTopEpisodeTerminal,
        "top_episode.truncation_mode", top.truncation_mode, "exclude or terminal");
    check(top.tie.mode == kTopEpisodeNewer || top.tie.mode == kTopEpisodeShorter || top.tie.mode == kTopEpisodeFreshShorter,
        "top_episode.tie.mode", top.tie.mode, std::string(kTopEpisodeNewer) + ", " + kTopEpisodeShorter + " or " + kTopEpisodeFreshShorter);
    check(top.tie.fresh_shorter.lifetime_steps > 0, "top_episode.tie.fresh_shorter.lifetime_steps",
        top.tie.fresh_shorter.lifetime_steps, kPositiveInteger);
    check(top.episodes > 0, "top_episode.episodes", top.episodes, kPositiveInteger);
    check(top.max_episode_length > 0, "top_episode.max_episode_length", top.max_episode_length, kPositiveInteger);
    const auto range = anet::detail::GetProfiledValueActiveRange(top.batch_size);
    const auto weight_range = [&](const auto& weight, const char* key) {
        anet::detail::VisitProfiledValueActiveFields(weight, [&](const auto&, float v) {
            check(std::isfinite(v) && v >= 0, key, v, "finite value >= 0");
        });
    };
    weight_range(top.td.sail.alpha, "top_episode.td.sail.alpha");
    check(sail.unknown_return_mode == kSailAdvantageOnly || sail.unknown_return_mode == kSailZero,
        "sail.unknown_return_mode", sail.unknown_return_mode, std::string(kSailAdvantageOnly) + " or " + kSailZero);
    check(sail.truncation_mode == kTopEpisodeExclude || sail.truncation_mode == kTopEpisodeTerminal,
        "sail.truncation_mode", sail.truncation_mode, std::string(kTopEpisodeExclude) + " or " + kTopEpisodeTerminal);
    weight_range(sail.alpha, "sail.alpha");
    check(std::isfinite(sail.clip_min) && sail.clip_min <= 0, "sail.clip_min", sail.clip_min, "finite value <= 0");
    check(std::isfinite(sail.clip_max) && sail.clip_max > 0, "sail.clip_max", sail.clip_max, kPositiveFloat);
    if (sail.enabled) {
        if (top.enabled && top.td.mode == kTopEpisodeSail)
            ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("sail.enabled") << "=true with "
                << full_keys.GetFullKey("top_episode.td.mode") << "=" << kTopEpisodeSail << "; expected only one SAIL term.");
        if (top.enabled && top.td.mode == kTopEpisodePlain && top.truncation_mode == kTopEpisodeTerminal
            && sail.truncation_mode == kTopEpisodeExclude)
            ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("top_episode.truncation_mode") << "=" << kTopEpisodeTerminal << " with "
                << full_keys.GetFullKey("sail.truncation_mode") << "=" << kTopEpisodeExclude << "; expected "
                << kTopEpisodeTerminal << " for " << kTopEpisodePlain << " memory TD.");
        if (gamma.type != kConstantProfile)
            ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("gamma") << ".type=" << gamma.type
                << "; expected " << kConstantProfile << " for replay SAIL.");
    }
    weight_range(top.lower_bound.loss_weight, "top_episode.lower_bound.loss_weight");
    weight_range(top.margin.loss_weight, "top_episode.margin.loss_weight");
    check(std::isfinite(top.td.sail.clip_min) && top.td.sail.clip_min <= 0, "top_episode.td.sail.clip_min", top.td.sail.clip_min, "finite value <= 0");
    check(std::isfinite(top.td.sail.clip_max) && top.td.sail.clip_max > 0, "top_episode.td.sail.clip_max", top.td.sail.clip_max, kPositiveFloat);
    check(std::isfinite(top.margin.width) && top.margin.width > 0, "top_episode.margin.width", top.margin.width, kPositiveFloat);
    check(range.first >= 0, "top_episode.batch_size", range.first, "integer >= 0");

    check(std::isfinite(grad_clip_tau) && grad_clip_tau > 0.0f, "grad_clip_tau", grad_clip_tau, kPositiveFloat);
    check(std::isfinite(td_clip_value) && td_clip_value > 0.0f, "td_clip_value", td_clip_value, kPositiveFloat);
    check(update_interval >= 1, "update_interval", update_interval, kPositiveInteger);
    check(std::isfinite(quantile_huber_kappa) && quantile_huber_kappa > 0.0f,
        "quantile_huber_kappa", quantile_huber_kappa, kPositiveFloat);
    // 学習休止や PER 無効でも、各指定単独で決まる誤りは読込時に拒否する。
    ParseReplayInitialPriorityMode(*this);
    ParseReplayImportanceWeightNormMode(*this);
    constexpr char kNonnegative[] = "finite value >= 0";
    check(std::isfinite(per.alpha) && per.alpha >= 0.0f, "per.alpha", per.alpha, kNonnegative);
    check(std::isfinite(per.eps) && per.eps >= 0.0f, "per.eps", per.eps, kNonnegative);
    const auto fixed = per.initial_priority.fixed.value;
    check(std::isfinite(fixed) && fixed >= 0.0f, "per.initial_priority.fixed.value", fixed, kNonnegative);
    const auto limit = per.priority_clip.value;
    check(std::isfinite(limit) && limit >= 0.0f, "per.priority_clip.value", limit, kNonnegative);
    check(std::isfinite(replay_ratio) && replay_ratio != 0.0f,
        "replay_ratio", replay_ratio, "finite value > 0, or < 0 to use update_interval");
    check(replay_batch_size >= 1, "replay_batch_size", replay_batch_size, kPositiveInteger);
}

void LearnerConfig::ValidateTopEpisodeLearning(int stack_count, int skip_limit) const
{
    const auto& top = top_episode;
    if (!top.enabled) return;
    if (top.td.mode == kTopEpisodeNone && !top.lower_bound.enabled && !top.margin.enabled)
        ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("top_episode.td.mode") << "=" << kTopEpisodeNone << "; enable "
            << full_keys.GetFullKey("top_episode.lower_bound.enabled") << " or " << full_keys.GetFullKey("top_episode.margin.enabled") << ".");
    if ((top.lower_bound.enabled || top.td.mode == kTopEpisodeSail) && gamma.type != kConstantProfile)
        ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("gamma") << ".type=" << gamma.type
            << "; expected " << kConstantProfile << " for discounted episode returns.");
    const int64_t minimum = static_cast<int64_t>(std::max(use_n_step ? n_step : 1, skip_limit)) + stack_count;
    if (top.max_episode_length < minimum)
        ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("top_episode.max_episode_length") << "=" << top.max_episode_length << "; expected >= " << minimum);
    const auto maximum = anet::detail::GetProfiledValueActiveRange(top.batch_size).second;
    if (maximum >= replay_batch_size)
        ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("top_episode.batch_size") << "=" << maximum
            << "; expected < " << full_keys.GetFullKey("replay_batch_size") << "=" << replay_batch_size);
}

const anet::ProfiledValueConfig<float>& LearnerConfig::GetIntrinsicGammaConfig() const
{
    return intrinsic.decomposed && intrinsic.discount_mode == kDiscountSeparate ? intrinsic.gamma : gamma;
}

std::string anet::rl::dqn::GetInitialProfiledValueKey(const anet::ProfiledValueConfig<float>& config)
{
    if (config.type == "phased") {
        const auto& phase = config.phase.Get(config.phases.front());
        return phase.full_keys.GetFullKey(phase.type == "constant" ? "value" : "start");
    }
    return config.full_keys.GetFullKey(config.type == "constant" ? "value" : "start");
}
