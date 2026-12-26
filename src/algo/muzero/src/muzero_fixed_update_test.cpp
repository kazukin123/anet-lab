#include "anet/test/catch.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>
#include <wx/utils.h>
#include "anet/agent.hpp"
#include "muzero_based_agent.hpp"
#include "muzero_proto_agent.hpp"
#include "muzero_actor_test.hpp"

using namespace anet::rl::muzero_proto;
namespace rl = anet::rl;


// ======================================================
// 固定入力での行動・勾配・更新結果
// ======================================================

constexpr char kTracePathVariable[] = "ANET_RFD0215_TRACE";
constexpr char kTraceActions[] = "actions";
constexpr char kTraceParameters[] = "parameters";
constexpr char kTraceShape[] = "shape";
constexpr char kTraceBits[] = "bits";
constexpr char kTraceGradient[] = "gradient";

static std::vector<int32_t> GetFloatBits(const torch::Tensor& tensor)
{
    REQUIRE(tensor.scalar_type() == torch::kFloat32);
    const auto bits = tensor.detach().cpu().contiguous().view(torch::kInt32);
    const auto* begin = bits.data_ptr<int32_t>();
    return {begin, begin + bits.numel()};
}

TEST_CASE_METHOD(anet::test::MuZeroTestContext, "MuZero records fixed-seed actions and every optimizer update", "[.][rfd0215-equivalence]")
{
    // 変更前と変更後を別ファイルへ保存し、同じ CPU バッチでの結果を全要素で照合する。
    wxString output;
    REQUIRE(wxGetEnv(kTracePathVariable, &output));
    const std::filesystem::path path(output.ToStdWstring());
    REQUIRE_FALSE(std::filesystem::exists(path));

    // Runner と同じ初期化で Torch のグローバル乱数も固定する。
    const anet::MasterSeedManager master_seed(215);
    MuZeroAgentConfig config(data);
    config.mcts.num_simulations = 5;
    config.buffer.n_step = 1;
    config.buffer.unroll_steps = 3;
    config.learner.batch_size = 2;
    config.model.head_init_weight.value.constant_val = 0.125;
    config.model.head_init_weight.reward.constant_val = 0.25;
    auto model = std::make_shared<MuZeroNetworkModel>(config.model, data, env_spec.state_spec, env_spec.action_spec, master_seed.GetMasterSeed());
    auto mutex = std::make_shared<std::shared_mutex>();
    auto replay = std::make_shared<MuZeroReplayBuffer>(config.buffer, 2, 2, 216);
    MuZeroActor actor(ActorConfig{}, config.mcts, mutex, model, env_spec.action_spec, torch::kCPU, 217);
    MuZeroLearner learner(config.learner, mutex, model, replay, torch::kCPU, config.buffer.gamma);
    const auto state = MakeState(2, false);
    anet::json trace = anet::json::array();
    int recorded_updates = 0;
    bool saw_nonzero_gradient = false;
    for (int step = 0; step < 6; ++step) {
        rl::StepCounts counts;
        counts.exp_step = step * 2;
        const auto action = actor.MakeAction(counts, state);
        const auto rewards = torch::tensor({1.0f, -0.25f});
        const auto updates = learner.UpdateFromBatch(counts, {state, action, rewards, MakeState(2, step % 3 == 0)});
        anet::json row;
        row[kTraceActions] = {action->GetAction()[0].item<int64_t>(), action->GetAction()[1].item<int64_t>()};
        for (const auto& update : updates) {
            REQUIRE(update);
            ++recorded_updates;
            for (const auto& parameter : model->GetSuite()->named_parameters()) {
                auto& record = row[kTraceParameters][parameter.key()];
                record[kTraceShape] = parameter.value().sizes().vec();
                record[kTraceBits] = GetFloatBits(parameter.value());
                auto& stored_gradient = record[kTraceGradient];
                const auto& grad = parameter.value().grad();
                if (grad.defined()) {
                    stored_gradient = GetFloatBits(grad);
                    saw_nonzero_gradient |= grad.ne(0).any().item<bool>();
                } else {
                    stored_gradient = nullptr;
                }
            }
        }
        trace.push_back(std::move(row));
    }
    REQUIRE(recorded_updates >= 2);
    REQUIRE(saw_nonzero_gradient);
    std::ofstream file(path, std::ios::binary);
    REQUIRE(file.is_open());
    file << trace.dump() << '\n';
    REQUIRE(file.flush().good());
}
