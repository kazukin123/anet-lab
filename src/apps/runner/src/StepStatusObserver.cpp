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

void StepRateWindow::Add(Clock::time_point now, uint64_t steps)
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
    measured_ = true;
}

std::optional<double> StepRateWindow::Sample(Clock::time_point now)
{
    // 未計測と、計測済みで窓内の件数がゼロになった場合を区別する。
    if (!measured_) return std::nullopt;
    Expire(now);
    return static_cast<double>(window_steps_) / kRateWindow.count();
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
        const auto now = StepRateWindow::Clock::now();
        const auto transitions = event.step_result->n_transitions;
        eval_rate_.Add(now, transitions);
        exp_rate_.Add(now, transitions);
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

void StepStatusObserver::SetTrainingPaused(anet::ThreadBase& trainer, bool paused)
{
    // 完了通知と同じロック内で3欄を一度だけ記録し、重複した Pause では取り直さない。
    const std::lock_guard lock(rates_mutex_);
    if (paused) {
        if (!rates_at_pause_) rates_at_pause_ = ReadRates(StepRateWindow::Clock::now());
        trainer.Pause();
    } else {
        rates_at_pause_.reset();
        trainer.Resume();
    }
}

void StepStatusObserver::OnTrainStepCompleted(const anet::rl::StepCounts& counts)
{
    ANET_PROFILE_FUNC();
    // Serial・Pipeline とも、DoStep が返した実際の増分を同じ完了時刻に記録する。
    const std::lock_guard lock(rates_mutex_);
    const auto now = StepRateWindow::Clock::now();
    exp_rate_.Add(now, counts.exp_step - completed_counts_.exp_step);
    train_rate_.Add(now, counts.train_step - completed_counts_.train_step);
    completed_counts_ = counts;
}

StepRates StepStatusObserver::ReadRates(StepRateWindow::Clock::time_point now)
{
    return {.eval = eval_rate_.Sample(now), .exp = exp_rate_.Sample(now), .train = train_rate_.Sample(now)};
}

StepStatusObserver::Rates StepStatusObserver::SampleRates()
{
    // 現在値と Pause 時点の値を同じ更新で UI に渡す。
    const std::lock_guard lock(rates_mutex_);
    return {.current = ReadRates(StepRateWindow::Clock::now()), .at_pause = rates_at_pause_};
}
