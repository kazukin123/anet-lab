#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include "anet/thread.hpp"
#include "anet/rl.hpp"
#include "anet/gui.hpp"

struct TrainStatusSnapshot {
    anet::rl::StepCounts counts;
    std::optional<float> elapsed_hour;
    std::chrono::steady_clock::time_point captured_at;
};

struct StepRates {
    std::optional<double> eval;
    std::optional<double> exp;
    std::optional<double> train;
};

// 状態表示1欄分の直近3秒のステップ数を保持する。
class StepRateWindow {
public:
    using Clock = std::chrono::steady_clock;
public:
    void Add(Clock::time_point now, uint64_t steps);
    std::optional<double> Sample(Clock::time_point now);
private:
    struct Bucket {
        Clock::time_point last_step;
        uint64_t steps;
    };
private:
    void Expire(Clock::time_point now);
private:
    std::deque<Bucket> buckets_;
    uint64_t window_steps_ = 0;
    bool measured_ = false;
};

// Run 内のステップを集計し、ステータスバーに表示する値を UI へ渡す。
class StepStatusObserver final : public anet::rl::TrainObserver {
public:
    struct Rates {
        StepRates current;
        std::optional<StepRates> at_pause;
    };
public:
    explicit StepStatusObserver(std::weak_ptr<const anet::rl::Runner> train_runner);
    void OnTrain(const anet::rl::TrainEvent& event) override;
    std::string ToString() const override { return "StepStatusObserver"; }
public:
    void SetTrainingPaused(anet::ThreadBase& trainer, bool paused);
    void OnTrainStepCompleted(const anet::rl::StepCounts& counts);
    std::optional<TrainStatusSnapshot> GetTrainStatus() { return train_status_store_.Get(); }
    Rates SampleRates();
private:
    StepRates ReadRates(StepRateWindow::Clock::time_point now);
private:
    std::weak_ptr<const anet::rl::Runner> train_runner_;  ///< RunManager が所有する学習 Runner を識別する。
    anet::rl::gui::UIDataStore<TrainStatusSnapshot> train_status_store_{0};
private:
    std::mutex rates_mutex_;
    StepRateWindow eval_rate_;
    StepRateWindow exp_rate_;
    StepRateWindow train_rate_;
    std::optional<StepRates> rates_at_pause_;
    anet::rl::StepCounts completed_counts_;
};
