#include "StepStatusObserver.hpp"
#include <utility>
#include "anet/profile.hpp"

constexpr std::chrono::seconds kRateWindow{3};

void StepRateWindow::Expire(Clock::time_point now)
{
    while (!buckets_.empty() && now - buckets_.front().last_step >= kRateWindow) {
        window_steps_ -= buckets_.front().steps;
        buckets_.pop_front();
    }
}

void StepRateWindow::Add(Clock::time_point now, uint64_t steps, bool paused)
{
    if (steps == 0) return;
    Expire(now);
    // 同じミリ秒の通知をまとめ、保持件数をステップ速度によらず約3000件以内に収める。
    if (buckets_.empty() || std::chrono::floor<std::chrono::milliseconds>(buckets_.back().last_step)
        != std::chrono::floor<std::chrono::milliseconds>(now)) {
        buckets_.push_back({.last_step = now, .steps = steps});
    } else {
        buckets_.back().last_step = now;
        buckets_.back().steps += steps;
    }
    window_steps_ += steps;
    // Pause 中に完了した分も窓には含め、表示は Pause 前の値に保つ。
    if (!paused || last_active_steps_ == 0) last_active_steps_ = window_steps_;
    held_ = paused;
}

StepRate StepRateWindow::Sample(Clock::time_point now, bool paused)
{
    if (last_active_steps_ == 0) return {};
    Expire(now);
    // Pauseを解除しても、実際に次のステップが来るまでは停止前の値を表示する。
    if (paused || buckets_.empty()) held_ = true;
    const auto steps = held_ ? last_active_steps_ : window_steps_;
    return {.steps_per_second = static_cast<double>(steps) / kRateWindow.count(), .held = held_};
}

StepStatusObserver::StepStatusObserver(std::weak_ptr<const anet::rl::Runner> train_runner)
    : train_runner_(std::move(train_runner))
{
}

void StepStatusObserver::OnTrain(const anet::rl::TrainEvent& event)
{
    if (event.runner != train_runner_.lock()) {
        // 前景・背景の評価と EvalPanel の通知は、受け付けた順に同じ窓へ足す。
        ANET_PROFILE_SCOPE(eval_rate);
        const std::lock_guard lock(rates_mutex_);
        eval_rate_.Add(StepRateWindow::Clock::now(), event.step_result->n_transitions);
        return;
    }
    // 初回と UI の取得後だけ、学習スレッド上で可変状態を写す。UI はこの写しを表示する。
    if (!train_status_store_.ShouldUpdate()) return;
    train_status_store_.Update({
        .counts = event.counts,
        .elapsed_hour = event.runner->GetScalar(anet::rl::Runner::ELAPSE_HOUR),
        .captured_at = StepRateWindow::Clock::now(),
    });
}

void StepStatusObserver::OnTrainStepCompleted(const anet::rl::StepCounts& counts, const anet::ThreadBase& trainer)
{
    ANET_PROFILE_FUNC();
    // Serial・Pipeline とも、DoStep が返した実際の増分を同じ完了時刻に記録する。
    const std::lock_guard lock(rates_mutex_);
    const auto now = StepRateWindow::Clock::now();
    const bool paused = trainer.IsPaused();
    exp_rate_.Add(now, counts.exp_step - completed_counts_.exp_step, paused);
    train_rate_.Add(now, counts.train_step - completed_counts_.train_step, paused);
    completed_counts_ = counts;
}

StepStatusObserver::Rates StepStatusObserver::SampleRates(bool training_paused)
{
    const std::lock_guard lock(rates_mutex_);
    const auto now = StepRateWindow::Clock::now();
    return {
        .eval = eval_rate_.Sample(now, false),
        .exp = exp_rate_.Sample(now, training_paused),
        .train = train_rate_.Sample(now, training_paused),
    };
}
