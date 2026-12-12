#pragma once

#ifndef ANET_TEST_SUPPORT
#error "anet/test/agent.hpp requires ANET_TEST_SUPPORT"
#endif

#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "anet/rl.hpp"
#include "anet/env.hpp"

namespace anet::test {

    class StubAgent final : public anet::rl::Agent {
    public:
        explicit StubAgent(torch::Device device);
    public:
        std::shared_ptr<anet::rl::Actor> CreateActor(const anet::rl::ActorRequest& request) const override;
        std::shared_ptr<anet::rl::Learner> CreateLearner() override;
        torch::Device GetDevice() const override;
    public:
        std::optional<float> GetScalar(const std::string& key, int64_t index = -1) const override;
        std::optional<torch::Tensor> GetTensor(const std::string& key, int64_t index = -1) const override;
        std::optional<std::vector<torch::Tensor>> GetTensorVector(
            const std::string& key, int64_t index = -1) const override;
    private:
        torch::Device device_;
    };

    class StubAgentFactory final : public anet::rl::AgentFactory {
    public:
        std::shared_ptr<anet::rl::Agent> CreateAgent(
            const anet::rl::EnvSpec& env_spec, const anet::rl::BatchEnvSpec& batch_env_spec,
            const torch::Device& device, const anet::ConfigData& config,
            std::shared_ptr<anet::rl::Notifier> notifier, std::optional<anet::seed_t> seed) const override;
        std::string GetTargetAgentClassId() const override;
    };

    /// 最初の強制行動と、Actor・経験受入れでの例外を公開の Runner で確かめる。
    class MaskedBatchEnv final : public rl::BatchEnvBase {
    public:
        explicit MaskedBatchEnv(rl::EnvSpec spec, int lanes = 1)
            : BatchEnvBase("mask-env", lanes), spec_(std::move(spec)), lanes_(lanes) {}
    public:
        rl::EnvSpec GetSpec() const override { return spec_; }
        rl::BatchEnvSpec GetBatchSpec() const override { return {.num_envs = lanes_, .num_threads = 1}; }
        torch::Device GetDevice() const override { return torch::kCPU; }
        std::shared_ptr<const rl::BatchResetResult> Reset() override;
        std::shared_ptr<const rl::BatchStepResult> Step(std::shared_ptr<rl::BatchActionInfo>) override;
    public:
        std::optional<float> GetScalar(const std::string&, int64_t) const override { return std::nullopt; }
        std::optional<torch::Tensor> GetTensor(const std::string&, int64_t) const override { return std::nullopt; }
        std::optional<std::vector<torch::Tensor>> GetTensorVector(const std::string&, int64_t) const override { return std::nullopt; }
    public:
        int steps = 0;
        bool empty_reset = false;
        bool truncate = false;
    private:
        rl::BatchState MakeState() const;
    private:
        rl::EnvSpec spec_;
        int lanes_;
    };

    void CheckMaskedEval(const rl::EnvSpec& spec, const std::shared_ptr<rl::Agent>& agent, const std::string& actor_key);
}
