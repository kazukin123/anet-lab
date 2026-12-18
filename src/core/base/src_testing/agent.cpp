#include "anet/test/agent.hpp"
#include <utility>
#include "anet/test/catch.hpp"
#include "anet/trainer.hpp"
#include "anet/observers.hpp"

using namespace anet::test;

namespace {

    // Run を組み立てるテストで、各 lane に有効な固定アクションを返す。
    class StubActor final : public anet::rl::Actor {
    public:
        StubActor(int64_t num_envs, torch::Device device)
            : num_envs_(num_envs), device_(std::move(device)) {}
    public:
        std::shared_ptr<anet::rl::BatchActionInfo> MakeAction(
            const anet::rl::StepCounts&, const anet::rl::BatchState&,
            const anet::rl::MakeActionOptions&) const override
        {
            return std::make_shared<anet::rl::BatchActionInfo>(
                torch::zeros({num_envs_}, torch::TensorOptions().dtype(torch::kInt64).device(device_)));
        }
        void Sync() override {}
    private:
        int64_t num_envs_;
        torch::Device device_;
    };

    // Run の更新経路を通る場合も、テストの外へ状態を持ち出さない。
    class StubLearner final : public anet::rl::Learner {
    public:
        anet::rl::BatchUpdateResultList UpdateFromBatch(
            const anet::rl::StepCounts&, const anet::rl::BatchExperience&) override
        {
            return {};
        }
    };

} // namespace

StubAgent::StubAgent(torch::Device device) : device_(std::move(device)) {}

std::shared_ptr<anet::rl::Actor> StubAgent::CreateActor(const anet::rl::ActorRequest& request) const
{
    return std::make_shared<StubActor>(request.batch_env_spec.num_envs, device_);
}

std::shared_ptr<anet::rl::Learner> StubAgent::CreateLearner()
{
    return std::make_shared<StubLearner>();
}

torch::Device StubAgent::GetDevice() const
{
    return device_;
}

std::optional<float> StubAgent::GetScalar(const std::string&, int64_t) const
{
    return std::nullopt;
}

std::optional<torch::Tensor> StubAgent::GetTensor(const std::string&, int64_t) const
{
    return std::nullopt;
}

std::optional<std::vector<torch::Tensor>> StubAgent::GetTensorVector(const std::string&, int64_t) const
{
    return std::nullopt;
}

std::shared_ptr<anet::rl::Agent> StubAgentFactory::CreateAgent(
    const anet::rl::EnvSpec&, const anet::rl::BatchEnvSpec&, const torch::Device& device,
    const anet::ConfigData&, std::shared_ptr<anet::rl::Notifier>, std::optional<anet::seed_t>) const
{
    return std::make_shared<StubAgent>(device);
}

std::string StubAgentFactory::GetTargetAgentClassId() const
{
    return "StubAgent";
}

std::shared_ptr<const anet::rl::BatchResetResult> MaskedBatchEnv::Reset()
{
    auto state = MakeState();
    state.episode_start.fill_(true);
    if (empty_reset) state.obs.At(anet::rl::ObsKeys::kActionMask)[1].zero_();
    return std::make_shared<anet::rl::PlainBatchResetResult>(state, std::vector<anet::rl::AuxData>(lanes_));
}

std::shared_ptr<const anet::rl::BatchStepResult> MaskedBatchEnv::Step(std::shared_ptr<anet::rl::BatchActionInfo>)
{
    ++steps;
    auto next = MakeState();
    auto continuation = MakeState();
    if (truncate) {
        next.truncated[1] = true;
        next.obs.At(anet::rl::ObsKeys::kActionMask)[1].zero_();
        continuation.episode_start[1] = true;
    }
    return std::make_shared<anet::rl::PlainBatchStepResult>(torch::zeros({lanes_}), next, continuation,
        lanes_, truncate ? 1 : 0, std::vector<anet::rl::AuxData>(lanes_));
}

anet::rl::BatchState MaskedBatchEnv::MakeState() const
{
    const auto& specs = spec_.state_spec.obs_spec;
    const auto flags = torch::zeros({lanes_}, torch::kBool);
    auto mask = torch::tensor({{1, 1, 0}}).to(specs.at(anet::rl::ObsKeys::kActionMask).dtype).repeat({lanes_, 1});
    return {anet::TensorDict{{anet::rl::ObsKeys::kVector, torch::zeros({lanes_, specs.at(anet::rl::ObsKeys::kVector).shape.at(0)})},
        {anet::rl::ObsKeys::kActionMask, mask}}, flags, flags.clone(), flags.clone()};
}

void anet::test::CheckMaskedEval(const anet::rl::EnvSpec& spec, const std::shared_ptr<anet::rl::Agent>& agent, const std::string& actor_key)
{
    auto env = std::make_shared<MaskedBatchEnv>(spec);
    auto runner = std::make_shared<anet::rl::EvalRunner>(env, agent, std::make_shared<anet::rl::Notifier>(), anet::rl::ActorRequest{.batch_env_spec = env->GetBatchSpec(),
        .env_spec = spec, .device = torch::kCPU, .seed = 123, .actor_key = actor_key});
    CHECK_FALSE(runner->IsActionLegal(0, 2).has_value());
    CHECK_THROWS_WITH(runner->DoStep(anet::rl::MakeActionOptions{.forced_actions = anet::rl::ForcedActions::ByLane(0, 2)}),
        Catch::Matchers::ContainsSubstring("Invalid forced action. lane=0 action=2 is not legal in action_mask.")
        && !Catch::Matchers::ContainsSubstring("actor_key="));
    CHECK(env->steps == 0);
    CHECK(runner->GetCounts().exp_step == 0);
    CHECK(runner->IsActionLegal(0, 2) == false);
    CHECK(runner->IsActionLegal(0, 1) == true);
    runner->DoStep(anet::rl::MakeActionOptions{.forced_actions = anet::rl::ForcedActions::ByLane(0, 1)});
    CHECK(env->steps == 1);
    CHECK(runner->GetScalar(anet::rl::EvalRunner::kKeyForced, 0) == 1.f);
}
