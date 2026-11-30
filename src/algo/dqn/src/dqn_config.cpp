#include "dqn_config.hpp"

using namespace anet::rl::dqn;

// ======================================================
// Learner の設定
// ======================================================

void LearnerConfig::ValidateTrainingValues() const
{
    const auto check = [&](bool valid, const char* key, auto value, const char* expected) {
        if (!valid) {
            ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey(key) << "=" << value << "; expected " << expected << ".");
        }
    };
    constexpr char kPositiveFloat[] = "finite value > 0";
    constexpr char kPositiveInteger[] = "integer >= 1";
    const auto& top = top_episode;
    check(top.mode == LearnerConfig::kTopEpisodeNone || top.mode == LearnerConfig::kTopEpisodeLowerBound || top.mode == LearnerConfig::kTopEpisodeLowerBoundTd || top.mode == LearnerConfig::kTopEpisodeTd,
        "top_episode.mode", top.mode, "none, lower_bound, lower_bound_td or td");
    check(top.truncation_mode == LearnerConfig::kTopEpisodeExclude || top.truncation_mode == LearnerConfig::kTopEpisodeTerminal,
        "top_episode.truncation_mode", top.truncation_mode, "exclude or terminal");
    check(top.episodes > 0, "top_episode.episodes", top.episodes, kPositiveInteger);
    check(top.max_episode_length > 0, "top_episode.max_episode_length", top.max_episode_length, kPositiveInteger);
    const auto range = anet::detail::GetProfiledValueActiveRange(top.batch_size);
    const auto weight_range = [&](const auto& weight, const char* key) {
        anet::detail::VisitProfiledValueActiveFields(weight, [&](const auto&, float v) {
            check(std::isfinite(v) && v >= 0, key, v, "finite value >= 0");
        });
    };
    weight_range(top.lower_bound.loss_weight, "top_episode.lower_bound.loss_weight");
    weight_range(top.lower_bound_td.loss_weight, "top_episode.lower_bound_td.loss_weight");
    check(range.first >= 0, "top_episode.batch_size", range.first, "integer >= 0");

    check(std::isfinite(grad_clip_tau) && grad_clip_tau > 0.0f, "grad_clip_tau", grad_clip_tau, kPositiveFloat);
    check(std::isfinite(td_clip_value) && td_clip_value > 0.0f, "td_clip_value", td_clip_value, kPositiveFloat);
    check(update_interval >= 1, "update_interval", update_interval, kPositiveInteger);
    check(std::isfinite(quantile_huber_kappa) && quantile_huber_kappa > 0.0f,
        "quantile_huber_kappa", quantile_huber_kappa, kPositiveFloat);
    check(std::isfinite(per_alpha) && per_alpha >= 0.0f, "per_alpha", per_alpha, "finite value >= 0");
    check(std::isfinite(replay_ratio) && replay_ratio != 0.0f,
        "replay_ratio", replay_ratio, "finite value > 0, or < 0 to use update_interval");
    check(replay_batch_size >= 1, "replay_batch_size", replay_batch_size, kPositiveInteger);
}

void LearnerConfig::ValidateTopEpisodeLearning(int stack_count, int skip_limit) const
{
    const auto& top = top_episode;
    if (top.mode == LearnerConfig::kTopEpisodeNone) return;
    if (top.mode != LearnerConfig::kTopEpisodeTd && gamma.type != "constant")
        ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("gamma") << ".type=" << gamma.type << "; expected constant for lower bound.");
    if (top.mode != LearnerConfig::kTopEpisodeTd && munchausen.enabled)
        ANET_SYSTEM_ERROR("Invalid " << full_keys.GetFullKey("munchausen.enabled") << "=true; expected false for lower bound.");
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
