#include "AtariEnv.hpp"
#include "AtariPreprocess.hpp"
#include <ale/ale_interface.hpp>

#include <algorithm>
#include <array>
#include <random>
#include <clocale>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <wx/utils.h>

#include <torch/nn/functional/upsampling.h>

#include "anet/test/catch.hpp"
#include "anet/profile.hpp"
#include "anet/thread.hpp"
#include "anet/gui.hpp"
#include "anet/env/Atari.hpp"
#include "anet/test/util.hpp"

TEST_CASE("Atari initialization keeps its first Env factory and View creator", "[init][idempotent]")
{
    constexpr char kClassId[] = "AtariEnv";
    anet::rl::env::InitAtari();
    auto& envs = anet::rl::EnvRepository::Instance();
    auto& views = anet::rl::gui::ViewRepository::Instance();
    const auto factory = envs.GetSingleDiscreteEnvFactory(kClassId);
    const auto creator = views.GetViewCreator(kClassId);
    REQUIRE(factory);
    REQUIRE(creator);

    CHECK_NOTHROW(anet::rl::env::InitAtari());
    CHECK(envs.GetSingleDiscreteEnvFactory(kClassId) == factory);
    CHECK(views.GetViewCreator(kClassId) == creator);
}

TEST_CASE("Atari factory validates local values without loading ROM resources", "[rfd0117][factory_config]")
{
    anet::test::LogCaptureGuard logs;
    const auto entry = GENERATE(std::pair{"frame_skip", "0"},
        std::pair{"repeat_action_probability", "1.1"}, std::pair{"noop_max", "-1"},
        std::pair{"mode", "-2"}, std::pair{"difficulty", "-2"},
        std::pair{"max_episode_frames", "-1"}, std::pair{"game", "Bad-Game"});
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", "missing-rfd0117-rom-directory");
    const std::string prefix = "run.eval.[dormant].env";
    const auto key = prefix + "." + entry.first;
    data.Set(key, entry.second);
    const anet::rl::env::AtariEnvFactory factory;
    CHECK_THROWS_WITH(factory.ValidateConfig(data, anet::rl::RunMode::Eval, prefix),
        Catch::Matchers::ContainsSubstring(key));
}

constexpr char kLifeLossCountKey[] = "life_loss_count";
constexpr char kLivesKey[] = "lives";
constexpr char kBreakoutGame[] = "breakout";
constexpr char kClipMode[] = "clip";
constexpr char kRawMode[] = "raw";

TEST_CASE("Atari distinguishes loss inside the skip window from game completion", "[atari][rfd0221]")
{
    using anet::rl::env::HasLostLife;
    CHECK(HasLostLife(4, 3, false));
    CHECK(HasLostLife(4, 2, false));
    CHECK(HasLostLife(1, 0, true));
    CHECK(HasLostLife(1, 0, false));
    CHECK_FALSE(HasLostLife(3, 0, true));
    CHECK_FALSE(HasLostLife(2, 0, true));
    CHECK_FALSE(HasLostLife(3, 4, false));
    CHECK_FALSE(HasLostLife(3, 3, false));
    CHECK_FALSE(HasLostLife(0, 0, true));
}

TEST_CASE("Atari clips signed game points after adding the life reward", "[atari][rfd0221]")
{
    anet::rl::env::AtariEnvConfig::RewardConfig reward;
    reward.clip.life_loss = 0.5f;
    CHECK(reward.Apply(1, true) == 1.0f);
    CHECK(reward.Apply(0, true) == 0.5f);
    reward.clip.life_loss = -0.5f;
    CHECK(reward.Apply(-1, true) == -1.0f);
    CHECK(reward.Apply(1, true) == 0.5f);
    CHECK(reward.Apply(0, true) == -0.5f);
}

TEST_CASE("Atari validates both reward modes before opening the ROM", "[atari][rfd0221]")
{
    anet::test::LogCaptureGuard logs;
    const anet::rl::env::AtariEnvFactory factory;
    const std::string prefix = "run.eval.[test].env";
    const auto check = [&](const std::string& setting, const std::string& value,
                           const std::string& expected, const std::string& mode) {
        anet::ConfigData data;
        data.Set("AtariEnv.game", kBreakoutGame);
        data.Set("AtariEnv.reward.mode", mode);
        const auto key = prefix + "." + setting;
        data.Set(key, value);
        CAPTURE(key, value, mode);
        const auto displayed = !value.empty() ? value
            : setting == "reward.mode" ? "=''" : "value=\"\"";
        CHECK_THROWS_WITH(factory.ValidateConfig(data, anet::rl::RunMode::Eval, prefix),
            Catch::Matchers::ContainsSubstring(key) && Catch::Matchers::ContainsSubstring(displayed)
            && Catch::Matchers::ContainsSubstring(expected));
    };
    for (const auto* mode : {"sign", "Clip", ""}) check("reward.mode", mode, "raw or clip", kRawMode);
    for (const auto* v : {"1.5", "-1.5"}) check("reward.clip.life_loss", v, "[-1,1]", kRawMode);
    for (const auto* v : {"nan", "inf", "", "bad"}) {
        check("reward.clip.life_loss", v, "", kRawMode);
        check("reward.raw.life_loss", v, "", kClipMode);
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", kBreakoutGame);
    data.Set("AtariEnv.reward.raw.life_loss", 10.0);
    data.Set("AtariEnv.reward.clip.life_loss", 0.5);
    CHECK_NOTHROW(factory.ValidateConfig(data, anet::rl::RunMode::Train, ""));
}

TEST_CASE("Atari factory accepts valid configuration without a ROM", "[rfd0117][factory_config]")
{
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", "missing-rfd0117-rom-directory");
    const anet::rl::env::AtariEnvFactory factory;
    CHECK_NOTHROW(factory.ValidateConfig(data, anet::rl::RunMode::Eval, "run.eval.[dormant].env"));
}

TEST_CASE("Atari RAM catalog records reads for every game without creating an Env", "[rfd0117][ram_catalog]")
{
    anet::test::LogCaptureGuard logs;
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.ram_metric.[pong].[score]", "0x80 max_seen");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:score");
    data.Set("AtariEnv.ram_metric.[breakout].[score]", "0x81 max_seen");
    data.Set("AtariEnv.ram_metric.[breakout].metrics", "2:score");
    data.Set("unread.sentinel", "kept");
    const anet::rl::env::AtariEnvConfig config(data);
    CHECK(config.known_ram_metric_numbers.size() == 2);
    const auto unread = data.GetUnreadKeys();
    REQUIRE(unread.size() == 1);
    CHECK(unread.front().first == "unread.sentinel");
}

#ifdef _WIN32
#include <windows.h>
#endif

// 検証対象の振る舞いは公開APIで読み、friendはALEの初期条件設定に限定する。
class anet::rl::env::AtariEnvTestAccess {
public:
    void SetBreakoutScore(AtariEnv& env) const
    {
        // FIRE 前に得点を変え、次の ALE フレームで生の報酬として読ませる。
        env.ale_->setRAM(77, 0x42);
    }

    void SetBreakoutLivesToZero(AtariEnv& env) const
    {
        // Breakout は次のフレームで RAM 57 の残機を読み、0 なら終了する。
        env.ale_->setRAM(57, 0);
    }

    void PrepareLifeLossNoopCompletion(AtariEnv& env) const
    {
        const auto actions = env.ale_->getMinimalActionSet();
        uint32_t state = 1;
        for (int frame = 0; frame < 300; ++frame) {
            state = 1664525u * state + 1013904223u;
            env.ale_->act(actions[state % actions.size()]);
            if (env.ale_->game_over(false)) env.ale_->reset_game();
        }
        env.ale_->setRAM(0x53, 1);
        env.ale_->setRAM(0x47, 3);
    }
};

constexpr char kAtariFrameFixture[] = "src/core/base/testdata/rfd0099/frames_210x160.u8";
constexpr char kRamMetricKey[] = "ram_metric";
constexpr char kGameScoreKey[] = "game_score";
constexpr char kGameStepsKey[] = "game_steps";
constexpr char kLastRewardStepsKey[] = "last_reward_steps";
constexpr char kSinceRewardStepsKey[] = "since_reward_steps";

namespace {

    // 2026-10-24の高速化前の実装を固定したテスト参照。式と積算順を変更しない。
    class PixelAreaReferenceResizer final {
    public:
        PixelAreaReferenceResizer(int source_height, int source_width, int destination_size,
            const std::string& mode);
        torch::Tensor Resize(const uint8_t* source) const;
    private:
        struct PixelWeight {
            int index;
            int overlap;
        };
    private:
        static std::vector<std::vector<PixelWeight>> MakeWeights(int source_size, int destination_size);
    private:
        int source_height_;
        int source_width_;
        int destination_size_;
        bool pixel_area_;
        std::vector<std::vector<PixelWeight>> horizontal_weights_;
        std::vector<std::vector<PixelWeight>> vertical_weights_;
    };

    PixelAreaReferenceResizer::PixelAreaReferenceResizer(
        int source_height, int source_width, int destination_size, const std::string& mode)
        : source_height_(source_height)
        , source_width_(source_width)
        , destination_size_(destination_size)
        , pixel_area_(mode == "pixel_area")
    {
        // 設定に依存する検証と重みの準備は構築時に完了させる。
        if (source_height <= 0 || source_width <= 0 || destination_size <= 0) {
            ANET_SYSTEM_ERROR("PixelAreaReferenceResizer requires positive dimensions. source_height="
                << source_height << ", source_width=" << source_width
                << ", destination_size=" << destination_size << ". Expected dimensions > 0.");
        }
        if (mode != "adaptive_average" && mode != "pixel_area") {
            ANET_SYSTEM_ERROR("PixelAreaReferenceResizer mode='" << mode
                << "'. Expected adaptive_average or pixel_area.");
        }
        if (pixel_area_) {
            if (destination_size > std::min(source_height, source_width)) {
                ANET_SYSTEM_ERROR("PixelAreaReferenceResizer pixel_area destination_size=" << destination_size
                    << ". Expected <= " << std::min(source_height, source_width) << ".");
            }
            horizontal_weights_ = MakeWeights(source_width, destination_size);
            vertical_weights_ = MakeWeights(source_height, destination_size);
        }
    }

    std::vector<std::vector<PixelAreaReferenceResizer::PixelWeight>> PixelAreaReferenceResizer::MakeWeights(
        int source_size, int destination_size)
    {
        // 境界を出力サイズ倍した整数格子へ写し、正規化前の重なり幅を誤差なく保持する。
        std::vector<std::vector<PixelWeight>> result(destination_size);
        for (int destination = 0; destination < destination_size; ++destination) {
            const int64_t begin = static_cast<int64_t>(destination) * source_size;
            const int64_t end = static_cast<int64_t>(destination + 1) * source_size;
            const int first = static_cast<int>(begin / destination_size);
            const int last = static_cast<int>((end + destination_size - 1) / destination_size);
            for (int source = first; source < last; ++source) {
                const int64_t overlap = std::min(end, static_cast<int64_t>(source + 1) * destination_size)
                    - std::max(begin, static_cast<int64_t>(source) * destination_size);
                result[destination].push_back({.index = source, .overlap = static_cast<int>(overlap)});
            }
        }
        return result;
    }

    torch::Tensor PixelAreaReferenceResizer::Resize(const uint8_t* source) const
    {
        ANET_PROFILE_SCOPE(resize);
        if (source == nullptr) {
            ANET_SYSTEM_ERROR("PixelAreaReferenceResizer source=null. Expected a non-null grayscale image.");
        }
        if (!pixel_area_) {
            // 現行方式のfloat32 area補間とuint8への戻し方をそのまま保つ。
            auto input = torch::from_blob(
                const_cast<uint8_t*>(source), {1, 1, source_height_, source_width_},
                torch::TensorOptions().dtype(torch::kUInt8));
            auto resized = torch::nn::functional::interpolate(
                input.to(torch::kFloat32),
                torch::nn::functional::InterpolateFuncOptions()
                    .size(std::vector<int64_t>{destination_size_, destination_size_})
                    .mode(torch::kArea));
            return resized.squeeze(0).round().clamp(0, 255).to(torch::kUInt8).contiguous();
        }

        // 正規化前の整数の和を横→縦へ渡し、途中の除算と丸めを避ける。
        std::vector<int64_t> horizontal(static_cast<size_t>(source_height_) * destination_size_, 0);
        for (int y = 0; y < source_height_; ++y) {
            for (int x = 0; x < destination_size_; ++x) {
                int64_t value = 0;
                for (const auto& weight : horizontal_weights_[x]) {
                    value += static_cast<int64_t>(source[y * source_width_ + weight.index]) * weight.overlap;
                }
                horizontal[y * destination_size_ + x] = value;
            }
        }
        auto output = torch::empty({1, destination_size_, destination_size_},
            torch::TensorOptions().dtype(torch::kUInt8));
        auto* pixels = output.data_ptr<uint8_t>();
        // 各軸の重みの和は元の辺長。両軸分を最後に一度だけ正規化する。
        const int64_t divisor = static_cast<int64_t>(source_height_) * source_width_;
        for (int y = 0; y < destination_size_; ++y) {
            for (int x = 0; x < destination_size_; ++x) {
                int64_t value = 0;
                for (const auto& weight : vertical_weights_[y]) {
                    value += horizontal[weight.index * destination_size_ + x] * weight.overlap;
                }
                // 商と余りなら数学的な半整数を正確に識別でき、浮動小数誤差が入らない。
                const int64_t integer = value / divisor;
                const int64_t twice_remainder = 2 * (value % divisor);
                const int64_t rounded = integer + (twice_remainder > divisor
                    || (twice_remainder == divisor && integer % 2 != 0));
                pixels[y * destination_size_ + x] = static_cast<uint8_t>(rounded);
            }
        }
        return output;
    }


    std::optional<std::filesystem::path> FindRom(const std::string& game)
    {
#ifdef _WIN32
        char* env_value = nullptr;
        size_t env_size = 0;
        if (_dupenv_s(&env_value, &env_size, "ATARI_ROM_DIR") != 0 || env_value == nullptr) {
            return std::nullopt;
        }
        const std::string rom_dir(env_value);
        std::free(env_value);
#else
        const char* rom_dir = std::getenv("ATARI_ROM_DIR");
        if (rom_dir == nullptr || std::string(rom_dir).empty()) {
            return std::nullopt;
        }
#endif
        if (rom_dir.empty()) return std::nullopt;
        const auto path = std::filesystem::path(rom_dir) / (game + ".bin");
        return std::filesystem::exists(path) ? std::optional(path) : std::nullopt;
    }

    void SetupUtf8Console()
    {
#ifdef _WIN32
        SetConsoleCP(CP_UTF8);
        SetConsoleOutputCP(CP_UTF8);
#endif
        std::setlocale(LC_CTYPE, ".UTF-8");
    }

    int64_t AuxInt64(const std::shared_ptr<const anet::rl::SingleStepResult>& result, const std::string& key)
    {
        const auto aux = result->GetAuxData();
        return aux.at(key).item<int64_t>();
    }

    float AuxFloat(const std::shared_ptr<const anet::rl::SingleStepResult>& result, const std::string& key)
    {
        const auto aux = result->GetAuxData();
        return aux.at(key).item<float>();
    }

} // namespace

TEST_CASE("InitAtari registers the public SingleDiscreteEnv factory", "[atari][factory]")
{
    anet::rl::env::InitAtari();

    const auto factory = anet::rl::EnvRepository::Instance()
        .GetSingleDiscreteEnvFactory("AtariEnv");

    REQUIRE(factory);
    CHECK(factory->GetTargetEnvClassId() == "AtariEnv");
    CHECK(factory->GetDefaultConfigPrefix() == "AtariEnv");
}

TEST_CASE("AtariEnvConfig exposes the v5 default contract", "[atari][config]")
{
    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");

    const anet::rl::env::AtariEnvConfig config(config_data);

    CHECK(config.game == "pong");
    CHECK(config.rom_dir.empty());
    CHECK(config.screen_size == 84);
    CHECK(config.frame_skip == 4);
    CHECK(config.max_pool);
    CHECK(config.repeat_action_probability == Catch::Approx(0.25f));
    CHECK(config.noop_max == 0);
    CHECK_FALSE(config.fire_reset);
    CHECK_FALSE(config.episodic_life);
    CHECK(config.reward.mode == anet::rl::env::AtariEnvConfig::RewardConfig::Mode::Clip);
    CHECK(config.reward.raw.life_loss == 0.0f);
    CHECK(config.reward.clip.life_loss == 0.0f);
    CHECK_FALSE(config.full_action_space);
    CHECK(config.mode == -1);
    CHECK(config.difficulty == -1);
    CHECK(config.max_episode_frames == 108000);
    CHECK(config.retain_rgb_frame);
    CHECK_FALSE(config.display_screen);
    CHECK_FALSE(config.sound);
}

TEST_CASE("AtariEnv fails fast on invalid current config values", "[atari][config]")
{
    anet::rl::env::AtariEnvFactory factory;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    const auto check_invalid = [&](const anet::ConfigData& config_data, const std::string& message) {
        CHECK_THROWS_WITH(
            factory.CreateSingleEnv(
                config_data, torch::Device(torch::kCPU), "invalid-atari", 1,
                anet::rl::RunMode::Train),
            Catch::Matchers::ContainsSubstring(message));
    };

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "Pong");
    check_invalid(config_data, "AtariEnv.game must be a non-empty snake_case ROM stem");

    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.screen_size", 0);
    check_invalid(config_data, "AtariEnv.screen_size must be > 0");

    config_data.Set("AtariEnv.screen_size", 84);
    config_data.Set("AtariEnv.frame_skip", 0);
    check_invalid(config_data, "AtariEnv.frame_skip must be >= 1");

    config_data.Set("AtariEnv.frame_skip", 4);
    config_data.Set("AtariEnv.repeat_action_probability", -0.01);
    check_invalid(config_data, "AtariEnv.repeat_action_probability must be in [0,1]");
    config_data.Set("AtariEnv.repeat_action_probability", 1.01);
    check_invalid(config_data, "AtariEnv.repeat_action_probability must be in [0,1]");
    config_data.Set("AtariEnv.repeat_action_probability", 0.25);
    config_data.Set("AtariEnv.noop_max", -1);
    check_invalid(config_data, "AtariEnv.noop_max must be >= 0");

    config_data.Set("AtariEnv.noop_max", 0);
    config_data.Set("AtariEnv.mode", -2);
    check_invalid(config_data, "AtariEnv.mode must be >= -1");

    config_data.Set("AtariEnv.mode", -1);
    config_data.Set("AtariEnv.difficulty", -2);
    check_invalid(config_data, "AtariEnv.difficulty must be >= -1");

    config_data.Set("AtariEnv.difficulty", -1);
    config_data.Set("AtariEnv.max_episode_frames", -1);
    check_invalid(config_data, "AtariEnv.max_episode_frames must be >= 0");
}

TEST_CASE("AtariEnv does not fall back from an invalid explicit ROM directory", "[atari][config][rom]")
{
    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", "missing-explicit-rom-directory");

    anet::rl::env::AtariEnvFactory factory;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    CHECK_THROWS_WITH(
        factory.CreateSingleEnv(
            config_data, torch::Device(torch::kCPU), "missing-atari-rom", 1,
            anet::rl::RunMode::Train),
        Catch::Matchers::ContainsSubstring("missing-explicit-rom-directory")
            && Catch::Matchers::ContainsSubstring("Set AtariEnv.rom_dir or ATARI_ROM_DIR"));
}

TEST_CASE("HumanNormalizedScore reproduces the Nature 2015 normalized DQN column", "[atari][hns]")
{
    using anet::rl::env::HnsBaseline;
    using anet::rl::env::HumanNormalizedScore;

    // Mnih et al. 2015 Extended Data Table 2 の DQN スコアを入れると、
    // 同表の "Normalized DQN (% Human)" 列が再現される。転記の検算。
    // 表の掲載値は小数第 1 位までの丸めなので margin を置く。
    struct Case { const char* game; float dqn; float expected; };
    const std::vector<Case> cases{
        { "breakout",          401.2f,  1327.2f },
        { "pong",               18.9f,   132.0f },
        { "boxing",             71.8f,  1707.9f },
        { "video_pinball",   42684.0f,  2539.4f },
        { "robotank",           51.6f,   509.0f },
        { "montezuma_revenge",   0.0f,     0.0f },
        { "venture",           380.0f,    32.0f },
        { "asteroids",        1629.0f,     7.3f },
        { "gravitar",          306.7f,     5.3f },
        { "double_dunk",       -18.1f,    17.1f },
    };
    for (const auto& c : cases) {
        const auto hns = HumanNormalizedScore(c.game, c.dqn, HnsBaseline::Nature49);
        REQUIRE(hns.has_value());
        INFO("game=" << c.game);
        CHECK(*hns == Catch::Approx(c.expected).margin(1.0));
    }
}

TEST_CASE("HumanNormalizedScore uses distinct baselines for the 57 and 49 game tables", "[atari][hns]")
{
    using anet::rl::env::HnsBaseline;
    using anet::rl::env::HumanNormalizedScore;

    // Pong の human は 57 表 14.6 / 49 表 9.3 で、同じ生スコアでも HNS が大きく違う。
    const auto pong57 = HumanNormalizedScore("pong", 7.0f, HnsBaseline::Dqn57);
    const auto pong49 = HumanNormalizedScore("pong", 7.0f, HnsBaseline::Nature49);
    REQUIRE(pong57.has_value());
    REQUIRE(pong49.has_value());
    CHECK(*pong57 == Catch::Approx(78.5f).margin(0.5));
    CHECK(*pong49 == Catch::Approx(92.3f).margin(0.5));

    // Breakout の human は 30.5 / 31.8。
    const auto breakout57 = HumanNormalizedScore("breakout", 119.0f, HnsBaseline::Dqn57);
    REQUIRE(breakout57.has_value());
    CHECK(*breakout57 == Catch::Approx(407.3f).margin(0.5));
}

TEST_CASE("HumanNormalizedScore reports missing games instead of guessing", "[atari][hns]")
{
    using anet::rl::env::HnsBaseline;
    using anet::rl::env::HumanNormalizedScore;

    // ALE には 104 ゲームあるが、標準表は 57 / 49 しか covers しない。
    CHECK_FALSE(HumanNormalizedScore("casino", 100.0f, HnsBaseline::Dqn57).has_value());
    CHECK_FALSE(HumanNormalizedScore("casino", 100.0f, HnsBaseline::Nature49).has_value());

    // 57 表のみに載る 8 ゲームは、49 表では未登録になる。
    for (const char* game : { "berzerk", "defender", "phoenix", "pitfall",
                              "skiing", "solaris", "surround", "yars_revenge" }) {
        INFO("game=" << game);
        CHECK(HumanNormalizedScore(game, 0.0f, HnsBaseline::Dqn57).has_value());
        CHECK_FALSE(HumanNormalizedScore(game, 0.0f, HnsBaseline::Nature49).has_value());
    }
}

TEST_CASE("PixelwiseMax returns the maximum value for every pixel", "[atari][preprocess]")
{
    const std::vector<uint8_t> first{ 0, 200, 30, 255 };
    const std::vector<uint8_t> second{ 10, 20, 40, 254 };
    std::vector<uint8_t> output;

    anet::rl::env::atari::PixelwiseMax(first, second, output);

    CHECK(output == std::vector<uint8_t>{ 10, 200, 40, 255 });
}

TEST_CASE("RollingMaxPool uses only the final two frames of one step", "[atari][preprocess]")
{
    anet::rl::env::atari::RollingMaxPool pool;
    pool.Push({ 250, 1 });
    pool.Push({ 2, 100 });
    pool.Push({ 3, 4 });
    std::vector<uint8_t> output;

    pool.Finish(output);

    CHECK(output == std::vector<uint8_t>{ 3, 100 });
}

TEST_CASE("RollingMaxPool uses its sole frame and fresh steps do not retain prior frames", "[atari][preprocess]")
{
    anet::rl::env::atari::RollingMaxPool first_step;
    first_step.Push({ 250, 200 });
    std::vector<uint8_t> first_output;
    first_step.Finish(first_output);

    anet::rl::env::atari::RollingMaxPool second_step;
    second_step.Push({ 1, 2 });
    std::vector<uint8_t> second_output;
    second_step.Finish(second_output);

    CHECK(first_output == std::vector<uint8_t>{ 250, 200 });
    CHECK(second_output == std::vector<uint8_t>{ 1, 2 });
}

TEST_CASE("GrayscaleResizer preserves adaptive average and uint8 rounding", "[atari][preprocess]")
{
    const std::vector<uint8_t> source{
        0, 1, 10, 11,
        2, 2, 12, 12,
        100, 101, 200, 201,
        102, 103, 202, 204,
    };

    const anet::rl::env::atari::GrayscaleResizer resizer(4, 4, 2, anet::rl::env::atari::ResizeMode::AdaptiveAverage);
    const auto output = resizer.Resize(source.data());

    CHECK(output.sizes().vec() == std::vector<int64_t>{ 1, 2, 2 });
    CHECK(output.dtype() == torch::kUInt8);
    CHECK(output[0][0][0].item<uint8_t>() == 1);
    CHECK(output[0][0][1].item<uint8_t>() == 11);
    CHECK(output[0][1][0].item<uint8_t>() == 102);
    CHECK(output[0][1][1].item<uint8_t>() == 202);
}

TEST_CASE("InterleavedRgbToChw preserves adjacent RGB pixel channels", "[atari][preprocess][rgb]")
{
    // 1画素だけではplanar/interleavedを区別できないため、隣接2画素を固定する。
    const std::vector<uint8_t> source{
        10, 20, 30,
        40, 50, 60,
    };

    const auto output = anet::rl::env::atari::InterleavedRgbToChw(
        source.data(), 1, 2);

    REQUIRE(output.sizes().vec() == std::vector<int64_t>{ 3, 1, 2 });
    CHECK(output.dtype() == torch::kUInt8);
    CHECK(output.is_contiguous());
    CHECK(output[0][0][0].item<uint8_t>() == 10);
    CHECK(output[0][0][1].item<uint8_t>() == 40);
    CHECK(output[1][0][0].item<uint8_t>() == 20);
    CHECK(output[1][0][1].item<uint8_t>() == 50);
    CHECK(output[2][0][0].item<uint8_t>() == 30);
    CHECK(output[2][0][1].item<uint8_t>() == 60);
}

TEST_CASE("Atari display_screen warns once across ALE instances using a dummy display", "[.][atari][rom][rfd0117_display]")
{
    // SDLのdummy driverを子プロセスの環境で指定し、実際の窓を開かず表示経路を通す。
    constexpr char kSdlVideoDriverEnv[] = "SDL_VIDEODRIVER";
    wxString driver;
    REQUIRE(wxGetEnv(kSdlVideoDriverEnv, &driver));
    REQUIRE(driver == "dummy");
    const auto rom = FindRom("pong");
    REQUIRE(rom.has_value());
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.display_screen", true);
    data.Set("AtariEnv.noop_max", 0);
    anet::rl::env::AtariEnvFactory factory;
    anet::test::LogCaptureGuard logs;
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto env = factory.CreateSingleEnv(data, torch::kCPU, "display-warning", 117,
            anet::rl::RunMode::Eval);
        REQUIRE(env);
    }
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning,
        {"AtariEnv.display_screen=true", "unsupported with worker threads"}));
}

TEST_CASE("AtariEnv exposes Pong spec and reset observation through the public Env seam", "[atari][rom][forwarder]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());

    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-test", 123,
        anet::rl::RunMode::Train);

    const auto spec = env->GetSpec();
    REQUIRE(spec.action_spec.is_discrete);
    CHECK(spec.action_spec.value_labels.size() == 6);
    REQUIRE(spec.state_spec.obs_spec.contains(anet::rl::ObsKeys::kGrid));
    const auto& grid_spec = spec.state_spec.obs_spec.at(anet::rl::ObsKeys::kGrid);
    CHECK(grid_spec.shape == std::vector<int64_t>{ 1, 84, 84 });
    CHECK(grid_spec.dtype == torch::kUInt8);
    CHECK(grid_spec.scale == anet::ValueScale::Scaled);

    const auto reset = env->Reset();
    CHECK(reset->state.episode_start);
    CHECK_NOTHROW(spec.state_spec.AssertObservation(reset->state.obs, false));

    const auto step = env->Step(0);
    CHECK_NOTHROW(spec.state_spec.AssertObservation(step->next_state.obs, false));
    const auto aux = step->GetAuxData();
    REQUIRE(aux.contains("game_score"));
    REQUIRE(aux.contains(kGameStepsKey));
    REQUIRE(aux.contains("game_frames"));
    REQUIRE(aux.contains("lives"));
    CHECK_FALSE(aux.contains(kRamMetricKey));
    CHECK(spec.aux_spec.empty());
    CHECK(aux.at("game_score").dtype() == torch::kFloat32);
    CHECK(aux.at(kGameStepsKey).dtype() == torch::kInt64);
    CHECK(aux.at("game_frames").dtype() == torch::kInt64);
    CHECK(aux.at("lives").dtype() == torch::kInt64);
    CHECK(env->GetScalar("lives").has_value());
}

TEST_CASE("AtariEnv reports a configured RAM metric at game completion", "[atari][rom][ram_metric]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.frame_skip", 1);
    config_data.Set("AtariEnv.max_episode_frames", 2);
    config_data.Set("AtariEnv.repeat_action_probability", 0.0f);
    config_data.Set("AtariEnv.ram_metric.[pong].[score_high]", "0x8D max_seen");
    config_data.Set("AtariEnv.ram_metric.[pong].metrics", "1:score_high");

    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-ram-pong", 123,
        anet::rl::RunMode::Train);
    const auto effective = env->GetConfigData();
    REQUIRE(effective.has_value());
    CHECK(effective->Get("AtariEnv.ram_metric.[pong].[score_high]") == "0x8D max_seen");
    CHECK(effective->Get("AtariEnv.ram_metric.[pong].metrics") == "1:score_high");
    const auto spec = env->GetSpec();
    const auto& ram_spec = spec.aux_spec.at(kRamMetricKey);
    CHECK(ram_spec.labels == std::vector<std::string>{"score_high"});
    CHECK(ram_spec.shape == std::vector<int64_t>{1});
    CHECK(ram_spec.dtype == torch::kFloat32);

    const auto reset = env->Reset();
    REQUIRE(reset->GetAuxData().contains(kRamMetricKey));
    CHECK(reset->GetAuxData().at(kRamMetricKey).dtype() == torch::kFloat32);
    CHECK(reset->GetAuxData().at(kRamMetricKey).sizes() == torch::IntArrayRef({1}));
    CHECK_FALSE(reset->GetAuxData().contains("ram_metric.score_high"));
    CHECK_FALSE(env->GetScalar("ram_metric.[1]").has_value());

    const auto pending = env->Step(0);
    CHECK_FALSE(pending->next_state.truncated);
    CHECK(pending->GetScalar("ram_metric.[1]") == pending->GetAuxData().at(kRamMetricKey).item<float>());
    CHECK_FALSE(pending->GetScalar(kRamMetricKey).has_value());

    const auto completed = env->Step(0);
    REQUIRE(completed->next_state.truncated);
    REQUIRE(completed->GetAuxData().contains(kRamMetricKey));
    CHECK(*completed->GetScalar("ram_metric.[1]") ==
        completed->GetAuxData().at(kRamMetricKey).item<float>());
}

constexpr char kAtariTestGame[] = "pong";
constexpr char kRamRoomsDefinition[] = "0x83 distinct_seen";
constexpr char kRamKeyRiseDefinition[] = "0xC1 bit_rise_count:030";
constexpr char kRamSwordUseDefinition[] = "0xC1 bit_fall_count:0x20";
constexpr char kRamInventoryBindings[] = "1:keys 2:sword";

TEST_CASE("RAM distinct values include the initial value and reset per game", "[atari][ram_metric][config][rfd0126]")
{
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.ram_metric.[pong].[rooms]", kRamRoomsDefinition);
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:rooms");
    const anet::rl::env::AtariEnvConfig config(data);
    anet::rl::env::RamMetricState state{.definition = config.ram_metrics.at(kAtariTestGame).at(1)};
    state.Begin(1);
    CHECK(state.Value() == 1);
    for (const uint8_t value : {0, 1, 2, 6, 2}) state.Observe(value);
    CHECK(state.Value() == 4);
    state.Begin(0);
    for (int value = 1; value <= 255; ++value) state.Observe(static_cast<uint8_t>(value));
    CHECK(state.Value() == 256);
    state.Begin(1);
    CHECK(state.Value() == 1);
    for (int repeat = 0; repeat < 20; ++repeat) {
        state.Observe(2);
        state.Observe(1);
    }
    CHECK(state.Value() == 2);
}

TEST_CASE("RAM rising bits count every masked transition but not initial inventory", "[atari][ram_metric][config][rfd0126]")
{
    const auto entry = GENERATE(std::array<int, 4>{0, 2, 1, 0},
        std::array<int, 4>{2, 6, 1, 0}, std::array<int, 4>{2, 34, 0, 1},
        std::array<int, 4>{34, 32, 0, 0}, std::array<int, 4>{32, 0, 0, 0},
        std::array<int, 4>{0, 6, 2, 0}, std::array<int, 4>{2, 2, 0, 0});
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.ram_metric.[pong].[keys]", "0xC1 bit_rise_count:30");
    data.Set("AtariEnv.ram_metric.[pong].[sword]", "0xC1 bit_rise_count:32");
    data.Set("AtariEnv.ram_metric.[pong].metrics", kRamInventoryBindings);
    const anet::rl::env::AtariEnvConfig config(data);
    for (int number = 1; number <= 2; ++number) {
        CAPTURE(entry, number);
        anet::rl::env::RamMetricState state{.definition = config.ram_metrics.at(kAtariTestGame).at(number)};
        state.Begin(static_cast<uint8_t>(entry[0]));
        CHECK(state.Value() == 0);
        state.Observe(static_cast<uint8_t>(entry[1]));
        CHECK(state.Value() == entry[number + 1]);
    }
}

TEST_CASE("RAM falling bits count each masked removal", "[atari][ram_metric][config][rfd0126]")
{
    const auto entry = GENERATE(std::array<int, 4>{0, 2, 0, 0},
        std::array<int, 4>{2, 6, 0, 0}, std::array<int, 4>{2, 34, 0, 0},
        std::array<int, 4>{34, 32, 1, 0}, std::array<int, 4>{32, 0, 0, 1},
        std::array<int, 4>{0, 6, 0, 0}, std::array<int, 4>{6, 0, 2, 0});
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.ram_metric.[pong].[keys]", "0xC1 bit_fall_count:30");
    data.Set("AtariEnv.ram_metric.[pong].[sword]", kRamSwordUseDefinition);
    data.Set("AtariEnv.ram_metric.[pong].metrics", kRamInventoryBindings);
    const anet::rl::env::AtariEnvConfig config(data);
    for (int number = 1; number <= 2; ++number) {
        CAPTURE(entry, number);
        anet::rl::env::RamMetricState state{.definition = config.ram_metrics.at(kAtariTestGame).at(number)};
        state.Begin(static_cast<uint8_t>(entry[0]));
        CHECK(state.Value() == 0);
        state.Observe(static_cast<uint8_t>(entry[1]));
        CHECK(state.Value() == entry[number + 1]);
        state.Begin(0);
        CHECK(state.Value() == 0);
    }
}

TEST_CASE("RAM reducer masks preserve accepted spellings and diagnose invalid values", "[atari][ram_metric][config][rfd0126]")
{
    const std::string reducer = GENERATE("bit_rise_count", "bit_fall_count");
    const std::string key = "AtariEnv.ram_metric.[pong].[inventory]";
    anet::test::LogCaptureGuard logs;
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:inventory");
    for (const auto& [mask, expected] : std::vector<std::pair<std::string, int>>{
            {"30", 30}, {"030", 30}, {"0x1E", 30}, {"0x1e", 30},
            {"1", 1}, {"255", 255}, {"0xFF", 255}}) {
        CAPTURE(reducer, mask);
        const auto raw = "0xC1 " + reducer + ":" + mask;
        data.Set(key, raw);
        const anet::rl::env::AtariEnvConfig config(data);
        CHECK(config.ram_metrics.at(kAtariTestGame).at(1).mask == expected);
        CHECK(config.GetScopedConfigData().Get(key) == raw);
    }
    for (const std::string mask : {"0", "000", "0x00", "256", "0x100", "0x1", "0X1E",
            "-1", "+30", "1E", "", "0x", "0xGG", "999999999999999999999999"}) {
        CAPTURE(reducer, mask);
        const auto raw = "0xC1 " + reducer + ":" + mask;
        data.Set(key, raw);
        CHECK_THROWS_WITH(anet::rl::env::AtariEnvConfig(data), Catch::Matchers::ContainsSubstring(
            key + " has invalid reducer '" + reducer + ":" + mask + "' in '" + raw
            + "'; expected " + reducer + ":MASK with MASK in 1..255 or 0x01..0xFF."));
    }
    data.Set(key, "0xC1 unknown");
    CHECK_THROWS_WITH(anet::rl::env::AtariEnvConfig(data), Catch::Matchers::ContainsSubstring(
        key + " has invalid reducer 'unknown' in '0xC1 unknown'; expected max_seen, min_seen, "
        "distinct_seen, inc_count, dec_count, reach_count:N, bit_rise_count:MASK, bit_fall_count:MASK, "
        "last_seen, stay_steps:N, first_seen_steps:N, or change_count:A:B."));
}

TEST_CASE("RAM declarations diagnose the first invalid part before loading ROM", "[atari][ram_metric][config][rfd0220]")
{
    anet::test::LogCaptureGuard logs;
    anet::ConfigData data;
    const std::string key = "AtariEnv.ram_metric.[pong].[test]";
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.rom_dir", "missing-rfd0220-rom-directory");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:test");
    const anet::rl::env::AtariEnvFactory factory;
    const auto check = [&](const std::string& raw, const std::string& detail) {
        CAPTURE(raw);
        data.Set(key, raw);
        CHECK_THROWS_WITH(factory.ValidateConfig(data, anet::rl::RunMode::Train, "AtariEnv"),
            Catch::Matchers::ContainsSubstring(key + detail));
    };
    for (const std::string raw : {"", "0x83 last_seen extra", "83 last_seen",
            "0x83 stay_steps:1 unless 0x83 == 1"}) {
        check(raw, " must be '<0x80..0xFF> <reducer>' or "
            "'<0x80..0xFF> <reducer> when <0x80..0xFF> <op> <0..255>', but was '" + raw + "'.");
    }
    check("0x7F last_seen", " has invalid address '0x7F' in '0x7F last_seen'; expected 0x80..0xFF.");
    constexpr char choices[] = "max_seen, min_seen, distinct_seen, inc_count, dec_count, reach_count:N, "
        "bit_rise_count:MASK, bit_fall_count:MASK, last_seen, stay_steps:N, first_seen_steps:N, or change_count:A:B.";
    for (const std::string reducer : {"unknown", "stay_steps", "first_seen_steps", "change_count", "last_seen:3"}) {
        check("0x83 " + reducer, " has invalid reducer '" + reducer + "' in '0x83 " + reducer + "'; expected " + choices);
    }
    for (const auto& [reducer, name] : {std::pair{"stay_steps:", "stay_steps"},
            {"stay_steps:256", "stay_steps"}, {"first_seen_steps:x", "first_seen_steps"}, {"reach_count:256", "reach_count"}}) {
        const std::string raw = std::string("0x83 ") + reducer;
        check(raw, std::string(" has invalid reducer '") + reducer + "' in '" + raw
            + "'; expected " + name + ":N with N in 0..255.");
    }
    for (const std::string reducer : {"change_count:21", "change_count:1:2:3", "change_count:21:256", "change_count:22:22"}) {
        const auto raw = "0x83 " + reducer;
        check(raw, " has invalid reducer '" + reducer + "' in '" + raw
            + "'; expected change_count:A:B with A and B in 0..255 and A != B.");
    }
    for (const std::string reducer : {"max_seen", "min_seen", "distinct_seen", "last_seen", "first_seen_steps:1"}) {
        const auto raw = "0x83 " + reducer + " when 0x83 == 1";
        check(raw, " has condition on reducer '" + reducer + "' in '" + raw
            + "'; expected a counting reducer: inc_count, dec_count, reach_count:N, bit_rise_count:MASK, "
              "bit_fall_count:MASK, stay_steps:N, or change_count:A:B.");
    }
    check("0x83 dec_count when 0x7F == 1",
        " has invalid condition address '0x7F' in '0x83 dec_count when 0x7F == 1'; expected 0x80..0xFF.");
    check("0x83 dec_count when 0x83 = 1",
        " has invalid condition operator '=' in '0x83 dec_count when 0x83 = 1'; expected ==, !=, <, <=, >, or >=.");
    check("0x83 dec_count when 0x83 == 256",
        " has invalid condition value '256' in '0x83 dec_count when 0x83 == 256'; expected 0..255.");
    for (const std::string raw : {"0x83 last_seen", "0x83 stay_steps:22", "0x83 first_seen_steps:0",
            "0x83 change_count:21:22", "0xBA dec_count when 0x83 == 22",
            "0x83 reach_count:22 when 0xAA < 80", "0x83 stay_steps:2 when 0xC1 != 0",
            "0x83 change_count:21:22 when 0xBA >= 1", "0x83 inc_count when 0x83 > 0",
            "0x83 dec_count when 0x83 <= 255"}) {
        CAPTURE(raw);
        data.Set(key, raw);
        CHECK_NOTHROW(factory.ValidateConfig(data, anet::rl::RunMode::Train, "AtariEnv"));
    }
}

TEST_CASE("RAM first sightings and transitions keep their frame timing", "[atari][ram_metric][rfd0220]")
{
    using anet::rl::env::RamMetricDefinition;
    using anet::rl::env::RamMetricReducer;
    using anet::rl::env::RamMetricState;
    RamMetricState last{.definition = RamMetricDefinition{.reducer = RamMetricReducer::LastSeen}};
    last.Begin(5);
    CHECK(last.Value() == 5);
    last.Observe(5);
    last.Observe(7);
    last.Observe(3);
    CHECK(last.Value() == 3);

    RamMetricState stay1{.definition = RamMetricDefinition{.reducer = RamMetricReducer::StaySteps, .target = 1}};
    RamMetricState stay2{.definition = RamMetricDefinition{.reducer = RamMetricReducer::StaySteps, .target = 2}};
    stay1.Begin(1);
    stay2.Begin(1);
    for (const uint8_t value : {1, 2, 2, 1}) {
        stay1.Observe(value, 1);
        stay2.Observe(value, 1);
    }
    stay1.ObserveStepEnd(1, true);
    stay2.ObserveStepEnd(1, true);
    CHECK(stay1.Value() == 1);
    CHECK(stay2.Value() == 0);

    RamMetricState first{.definition = RamMetricDefinition{.reducer = RamMetricReducer::FirstSeenSteps, .target = 2}};
    first.Begin(1);
    CHECK_FALSE(first.HasValue());
    first.Observe(2, 3);
    first.Observe(1, 4);
    first.Observe(2, 5);
    CHECK(first.Value() == 3);
    first.Begin(1);
    // Step 3 の窓を出た後の補助フレームにも、終えた Step の数を渡す。
    first.Observe(1, 3);
    first.Observe(2, 3);
    CHECK(first.Value() == 3);

    RamMetricState to22{.definition = RamMetricDefinition{.reducer = RamMetricReducer::ChangeCount, .target = 22, .from = 21}};
    RamMetricState to21{.definition = RamMetricDefinition{.reducer = RamMetricReducer::ChangeCount, .target = 21, .from = 22}};
    to22.Begin(21);
    to21.Begin(21);
    for (const auto& [value, step] : {std::pair{21, 1}, {22, 2}, {22, 2}, {21, 2}, {22, 3}}) {
        to22.Observe(static_cast<uint8_t>(value), step);
        to21.Observe(static_cast<uint8_t>(value), step);
    }
    CHECK(to22.Value() == 2);
    CHECK(to21.Value() == 1);
    to22.Begin(22);
    CHECK(to22.Value() == 0);
    to22.Observe(21, 1, false);
    to22.Observe(22, 1, true);
    CHECK(to22.Value() == 1);
}

TEST_CASE("RAM metric reducers distinguish the initial value from transitions", "[atari][ram_metric]")
{
    using anet::rl::env::RamMetricDefinition;
    using anet::rl::env::RamMetricReducer;
    using anet::rl::env::RamMetricState;

    RamMetricState max_seen{.definition = RamMetricDefinition{.reducer = RamMetricReducer::MaxSeen}};
    max_seen.Begin(39);
    max_seen.Observe(35);
    max_seen.Observe(40);
    CHECK(max_seen.Value() == 40);

    RamMetricState min_seen{.definition = RamMetricDefinition{.reducer = RamMetricReducer::MinSeen}};
    min_seen.Begin(39);
    min_seen.Observe(35);
    min_seen.Observe(40);
    CHECK(min_seen.Value() == 35);

    RamMetricState inc_count{.definition = RamMetricDefinition{.reducer = RamMetricReducer::IncCount}};
    inc_count.Begin(39);
    inc_count.Observe(39);
    inc_count.Observe(40);
    inc_count.Observe(39);
    CHECK(inc_count.Value() == 1);

    RamMetricState dec_count{.definition = RamMetricDefinition{.reducer = RamMetricReducer::DecCount}};
    dec_count.Begin(39);
    dec_count.Observe(35);
    dec_count.Observe(0);
    dec_count.Observe(39);
    CHECK(dec_count.Value() == 2);

    RamMetricState reach_count{.definition = RamMetricDefinition{
        .reducer = RamMetricReducer::ReachCount, .target = 0}};
    reach_count.Begin(0);
    reach_count.Observe(0);
    reach_count.Observe(1);
    reach_count.Observe(0);
    reach_count.Observe(0);
    CHECK(reach_count.Value() == 1);
}

TEST_CASE("AtariEnvConfig reads all RAM reducers and shared metric numbers", "[atari][ram_metric][config]")
{
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.ram_metric.[pong].[top]", "0x8D max_seen");
    data.Set("AtariEnv.ram_metric.[pong].[bottom]", "0x8E min_seen");
    data.Set("AtariEnv.ram_metric.[pong].[rise]", "0x8D inc_count");
    data.Set("AtariEnv.ram_metric.[pong].[fall]", "0x8E dec_count");
    data.Set("AtariEnv.ram_metric.[pong].[zero]", "0x8D reach_count:0");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:top 2:bottom 3:rise 4:fall 5:zero");
    data.Set("AtariEnv.ram_metric.[qbert].[round]", "0xE3 inc_count");
    data.Set("AtariEnv.ram_metric.[qbert].metrics", "1:round");
    data.Set("AtariEnv.ram_metric.[breakout].[knowledge_only]", "0xFF min_seen");

    const anet::rl::env::AtariEnvConfig config(data);
    CHECK(config.known_ram_metric_numbers.size() == 5);
    CHECK(config.ram_metrics.at("pong").size() == 5);
    CHECK(config.ram_metrics.at("qbert").size() == 1);
    CHECK_FALSE(config.ram_metrics.contains("breakout"));
    CHECK(config.ram_metrics.at("pong").at(5).reducer == anet::rl::env::RamMetricReducer::ReachCount);
    CHECK(config.ram_metrics.at("pong").at(5).target == 0);
}

TEST_CASE("AtariEnvConfig reports accepted RAM declarations in its effective config", "[atari][ram_metric][config]")
{
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.ram_metric.[pong].[score]", "0x8D max_seen");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:score");
    data.Set("AtariEnv.ram_metric.[qbert].[knowledge_only]", "0xE3 min_seen");

    const anet::rl::env::AtariEnvConfig config(data, "run.eval.[eval_target].env");
    const auto effective = config.GetScopedConfigData();
    CHECK(effective.Get("run.eval.[eval_target].env.ram_metric.[pong].[score]") == "0x8D max_seen");
    CHECK(effective.Get("run.eval.[eval_target].env.ram_metric.[pong].metrics") == "1:score");
    CHECK(effective.Get("run.eval.[eval_target].env.ram_metric.[qbert].[knowledge_only]") == "0xE3 min_seen");
    CHECK(config.ToJson().at("ram_metric.[pong].[score]") == "0x8D max_seen");
    CHECK(config.ToJson().at("ram_metric.[pong].metrics") == "1:score");
}

TEST_CASE("Atari RAM new reducers retain numbered definitions in effective config", "[atari][ram_metric][config][rfd0126]")
{
    constexpr char kProgressBindings[] = "1:rooms 2:keys 3:used";
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.ram_metric.[pong].[rooms]", kRamRoomsDefinition);
    data.Set("AtariEnv.ram_metric.[pong].[keys]", kRamKeyRiseDefinition);
    data.Set("AtariEnv.ram_metric.[pong].[used]", kRamSwordUseDefinition);
    data.Set("AtariEnv.ram_metric.[pong].metrics", kProgressBindings);
    const anet::rl::env::AtariEnvConfig config(data, "run.eval.[eval_target].env");
    CHECK(config.known_ram_metric_numbers == std::set<int64_t>{1, 2, 3});
    REQUIRE(config.ram_metrics.at(kAtariTestGame).size() == 3);
    const auto effective = config.GetScopedConfigData();
    for (const auto& [suffix, raw] : std::vector<std::pair<std::string, std::string>>{
            {"[rooms]", kRamRoomsDefinition}, {"[keys]", kRamKeyRiseDefinition},
            {"[used]", kRamSwordUseDefinition}, {"metrics", kProgressBindings}}) {
        CAPTURE(suffix);
        CHECK(effective.Get("run.eval.[eval_target].env.ram_metric.[pong]." + suffix) == raw);
        CHECK(config.ToJson().at("ram_metric.[pong]." + suffix) == raw);
    }
}

TEST_CASE("Atari RAM evaluation overrides remain unread until the tag check", "[atari][ram_metric][config][rfd0126]")
{
    anet::test::LogCaptureGuard logs;
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("run.eval.[evalg].env.ram_metric.[pong].[top]", "0x8D max_seen");
    const auto tags = data.MakeSubConfigData("run.eval");
    const anet::rl::env::AtariEnvFactory factory;
    CHECK_NOTHROW(anet::rl::env::AtariEnvConfig(data));
    REQUIRE_NOTHROW(factory.ValidateConfig(data, anet::rl::RunMode::Eval, "run.eval.[evalg].env"));
    CHECK_THROWS_WITH(tags.at("evalg").RequireAllKeysRead(),
        Catch::Matchers::ContainsSubstring("Unread config keys in run.eval.[evalg]:")
        && Catch::Matchers::ContainsSubstring("env.ram_metric.[pong].[top] = 0x8D max_seen"));
}

TEST_CASE("AtariEnvConfig rejects malformed RAM definitions before ROM loading", "[atari][ram_metric][config]")
{
    anet::ConfigData base;
    base.Set("AtariEnv.game", "pong");
    base.Set("AtariEnv.ram_metric.[pong].[top]", "0x8D max_seen");
    base.Set("AtariEnv.ram_metric.[pong].metrics", "1:top");
    const std::vector<std::pair<std::string, std::string>> invalid_values{
        {"AtariEnv.ram_metric.[pong].[top]", "128 max_seen"},
        {"AtariEnv.ram_metric.[pong].[top]", "0x00 max_seen"},
        {"AtariEnv.ram_metric.[pong].[top]", "0xGG max_seen"},
        {"AtariEnv.ram_metric.[pong].[top]", "0x8D unknown"},
        {"AtariEnv.ram_metric.[pong].[top]", "0x8D reach_count:256"},
        {"AtariEnv.ram_metric.[pong].[top]", "0x8D reach_count:-1"},
        {"AtariEnv.ram_metric.[qbert].[bad]", "0x00 max_seen"},
        {"AtariEnv.ram_metric.[pong].metrics", "0:top"},
        {"AtariEnv.ram_metric.[pong].metrics", "1x:top"},
        {"AtariEnv.ram_metric.[pong].metrics", "1:top 1:top"},
        {"AtariEnv.ram_metric.[pong].metrics", "1:missing"},
        {"AtariEnv.ram_metric.[pong].metrics", ""},
        {"AtariEnv.ram_metric.[pong].typo", "value"},
        {"AtariEnv.ram_metric.[pong].[bad-label]", "0x8D max_seen"},
        {"AtariEnv.ram_metric.[BadGame].[top]", "0x8D max_seen"},
        {"AtariEnv.ram_metric.[pong].broken.[top]", "0x8D max_seen"},
    };
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    for (const auto& [key, value] : invalid_values) {
        auto data = base;
        data.Set(key, value);
        INFO(key << " = " << value);
        CHECK_THROWS(anet::rl::env::AtariEnvConfig(data));
    }
}

TEST_CASE("AtariEnv distinguishes absent RAM numbers from malformed scalar keys", "[atari][rom][ram_metric]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.max_episode_frames", 1);
    data.Set("AtariEnv.ram_metric.[qbert].[round]", "0xE3 inc_count");
    data.Set("AtariEnv.ram_metric.[qbert].metrics", "2:round");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-absent", 123);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.truncated);
    CHECK(std::isnan(*step->GetScalar("ram_metric.[2]")));
    CHECK(std::isnan(*step->GetScalar("ram_metric.[02]")));
    CHECK_FALSE(step->GetScalar("ram_metric.[3]").has_value());
    for (const std::string key : {"ram_metric.[]", "ram_metric.[0]", "ram_metric.[-1]",
            "ram_metric.[1x]", "ram_metric.[+1]", "ram_metric.[999999999999999999999]"}) {
        INFO(key);
        CHECK_THROWS_WITH(step->GetScalar(key), Catch::Matchers::ContainsSubstring(kRamMetricKey));
    }
}

TEST_CASE("AtariEnv appends numbered RAM values to the game completion log", "[atari][rom][ram_metric][log]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.max_episode_frames", 1);
    data.Set("AtariEnv.ram_metric.[pong].[later]", "0x8E max_seen");
    data.Set("AtariEnv.ram_metric.[pong].[first]", "0x8D max_seen");
    data.Set("AtariEnv.ram_metric.[pong].[zero_count]", "0x8D inc_count");
    data.Set("AtariEnv.ram_metric.[pong].[missing]", "0x8D first_seen_steps:255");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "3:later 1:first 4:zero_count 2:missing");
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-log", 123);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.truncated);
    const auto spec = env->GetSpec();
    CHECK(spec.aux_spec.at(kRamMetricKey).labels == std::vector<std::string>{"first", "missing", "later", "zero_count"});
    const auto ram = step->GetAuxData().at(kRamMetricKey);
    REQUIRE(ram.numel() == 4);
    CHECK(ram[0].item<float>() == 0.0f);
    CHECK(std::isnan(ram[1].item<float>()));
    CHECK(ram[2].item<float>() == 0.0f);
    CHECK(std::isnan(ram[3].item<float>()));
    CHECK(step->GetScalar("ram_metric.[4]") == 0.0f);
    logs.Flush();
    const auto suffix = " ram_metric: first="
        + std::to_string(static_cast<int64_t>(*step->GetScalar("ram_metric.[1]")))
        + " later=" + std::to_string(static_cast<int64_t>(*step->GetScalar("ram_metric.[3]")));
    bool found = false;
    for (const auto& record : logs.Records()) {
        if (record.message.starts_with("ram-log: Game truncated by max_episode_frames.")) {
            found = record.message.ends_with(suffix);
        }
    }
    CHECK(found);
}

TEST_CASE("AtariEnv reports Kung Fu Master progress from the configured RAM bytes", "[atari][rom][ram_metric]")
{
    const auto rom = FindRom("kung_fu_master");
    if (!rom.has_value()) {
        SKIP("kung_fu_master.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "kung_fu_master");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.max_episode_frames", 2);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[kung_fu_master].[floor_clear]", "0x9F inc_count");
    data.Set("AtariEnv.ram_metric.[kung_fu_master].[boss_kill]", "0xCC reach_count:0");
    data.Set("AtariEnv.ram_metric.[kung_fu_master].[boss_hit]", "0xCC dec_count");
    data.Set("AtariEnv.ram_metric.[kung_fu_master].[floor_max]", "0x9F max_seen");
    data.Set("AtariEnv.ram_metric.[kung_fu_master].[boss_hp_min]", "0xCC min_seen");
    data.Set("AtariEnv.ram_metric.[kung_fu_master].metrics",
        "1:floor_clear 2:boss_kill 3:boss_hit 4:floor_max 5:boss_hp_min");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-kfm", 123);
    REQUIRE(env->Step(0)->next_state.done == false);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.truncated);
    CHECK(*step->GetScalar("ram_metric.[1]") == 0.0f);
    CHECK(*step->GetScalar("ram_metric.[2]") == 0.0f);
    CHECK(*step->GetScalar("ram_metric.[3]") == 0.0f);
    CHECK(*step->GetScalar("ram_metric.[4]") == 1.0f);
    CHECK(*step->GetScalar("ram_metric.[5]") == 39.0f);
}

TEST_CASE("AtariEnv counts RAM transitions inside one frame skip window", "[atari][rom][ram_metric]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 100000);
    data.Set("AtariEnv.max_episode_frames", 0);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[pong].[cpu_points]", "0x8D inc_count");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:cpu_points");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-pong-count", 1357);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.done);
    CHECK(*step->GetScalar("ram_metric.[1]") == 21.0f);
    CHECK(step->GetAuxData().at(kRamMetricKey).item<float>() == 21.0f);
}

TEST_CASE("AtariEnv returns the latest RAM score from the configured number", "[atari][rom][ram_metric][rfd0220]")
{
    const auto rom = FindRom("pong");
    if (!rom) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 100000);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[pong].[cpu_points]", "0x8D last_seen");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:cpu_points");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-last-score", 1357);
    CHECK(env->Reset()->GetAuxData().at(kRamMetricKey).item<float>() == 0.0f);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.done);
    CHECK(step->GetScalar("ram_metric.[1]") == 21.0f);
}

TEST_CASE("AtariEnv counts only the last frame of a step for RAM stays", "[atari][rom][ram_metric][rfd0220]")
{
    const auto rom = FindRom("pong");
    if (!rom) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 100000);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[pong].[initial]", "0x8D stay_steps:0");
    data.Set("AtariEnv.ram_metric.[pong].[final]", "0x8D stay_steps:21");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:initial 2:final");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-stay-score", 1357);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.done);
    CHECK(step->GetScalar("ram_metric.[1]") == 0.0f);
    CHECK(step->GetScalar("ram_metric.[2]") == 1.0f);
}

TEST_CASE("AtariEnv reports initial, reached, and missing first RAM steps", "[atari][rom][ram_metric][rfd0220]")
{
    const auto rom = FindRom("pong");
    if (!rom) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 100000);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[pong].[initial]", "0x8D first_seen_steps:0");
    data.Set("AtariEnv.ram_metric.[pong].[reached]", "0x8D first_seen_steps:1");
    data.Set("AtariEnv.ram_metric.[pong].[missing]", "0x8D first_seen_steps:255");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:initial 2:reached 3:missing");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-first-score", 1357);
    const auto step = env->Step(0);
    REQUIRE(step->next_state.done);
    CHECK(step->GetScalar("ram_metric.[1]") == 0.0f);
    CHECK(step->GetScalar("ram_metric.[2]") == 1.0f);
    REQUIRE(step->GetScalar("ram_metric.[3]").has_value());
    CHECK(std::isnan(*step->GetScalar("ram_metric.[3]")));
}

TEST_CASE("AtariEnv applies RAM conditions on the frame that is counted", "[atari][rom][ram_metric][rfd0220]")
{
    const auto rom = FindRom("pong");
    if (!rom) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 100000);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[pong].[scored]", "0x8D change_count:0:1 when 0x8D == 1");
    data.Set("AtariEnv.ram_metric.[pong].[excluded]", "0x8D change_count:0:1 when 0x8D != 1");
    data.Set("AtariEnv.ram_metric.[pong].[stay]", "0x8D stay_steps:21 when 0x8D >= 21");
    data.Set("AtariEnv.ram_metric.[pong].[not_stay]", "0x8D stay_steps:21 when 0x8D < 21");
    data.Set("AtariEnv.ram_metric.[pong].[room_now]", "0x83 last_seen");
    data.Set("AtariEnv.ram_metric.[pong].[room_stay]", "0x83 stay_steps:22");
    data.Set("AtariEnv.ram_metric.[pong].[room_first]", "0x83 first_seen_steps:0");
    data.Set("AtariEnv.ram_metric.[pong].[room_enter]", "0x83 change_count:21:22");
    data.Set("AtariEnv.ram_metric.[pong].[room_loss]", "0xBA dec_count when 0x83 == 22");
    data.Set("AtariEnv.ram_metric.[pong].[reach_left]", "0x83 reach_count:22 when 0xAA < 80");
    data.Set("AtariEnv.ram_metric.[pong].[stay_carrying]", "0x83 stay_steps:2 when 0xC1 != 0");
    data.Set("AtariEnv.ram_metric.[pong].[enter_alive]", "0x83 change_count:21:22 when 0xBA >= 1");
    data.Set("AtariEnv.ram_metric.[pong].metrics",
        "1:scored 2:excluded 3:stay 4:not_stay 5:room_now 6:room_stay 7:room_first 8:room_enter "
        "9:room_loss 10:reach_left 11:stay_carrying 12:enter_alive");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-condition-score", 1357);
    CHECK(env->GetSpec().aux_spec.at(kRamMetricKey).shape == std::vector<int64_t>{12});
    const auto step = env->Step(0);
    REQUIRE(step->next_state.done);
    CHECK(step->GetScalar("ram_metric.[1]") == 1.0f);
    CHECK(step->GetScalar("ram_metric.[2]") == 0.0f);
    CHECK(step->GetScalar("ram_metric.[3]") == 1.0f);
    CHECK(step->GetScalar("ram_metric.[4]") == 0.0f);
}

TEST_CASE("AtariEnv records the game step of the last raw reward", "[atari][rom][rfd0220]")
{
    const auto rom = FindRom("pong");
    if (!rom) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.ram_metric.[pong].[first_point]", "0x8D first_seen_steps:1");
    data.Set("AtariEnv.ram_metric.[pong].[point_transition]", "0x8D change_count:0:1");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:first_point 2:point_transition");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-reward-step", 1357);
    int64_t last_reward = 0;
    bool observed_reward = false;
    for (int64_t number = 1; number <= 1000; ++number) {
        const auto step = env->Step(0);
        if (step->reward != 0.0f) last_reward = number;
        REQUIRE(step->GetScalar(kGameStepsKey) == number);
        REQUIRE(step->GetScalar(kLastRewardStepsKey) == last_reward);
        REQUIRE(step->GetScalar(kSinceRewardStepsKey) == number - last_reward);
        if (last_reward > 0) {
            CHECK(step->GetScalar("ram_metric.[1]") == last_reward);
            CHECK(step->GetScalar("ram_metric.[2]") == 1.0f);
        }
        if (last_reward > 0 && number > last_reward) {
            observed_reward = true;
            break;
        }
    }
    CHECK(observed_reward);
    env->Reset();
    const auto first = env->Step(0);
    CHECK(first->GetScalar(kLastRewardStepsKey) == 0.0f);
    CHECK(first->GetScalar(kSinceRewardStepsKey) == 1.0f);
}

TEST_CASE("AtariEnv keeps RAM counts through life-loss reset and clears them on hard reset", "[atari][rom][ram_metric]")
{
    const auto rom = FindRom("kung_fu_master");
    if (!rom.has_value()) {
        SKIP("kung_fu_master.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }
    anet::ConfigData data;
    data.Set("AtariEnv.game", "kung_fu_master");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 800);
    data.Set("AtariEnv.max_pool", false);
    data.Set("AtariEnv.retain_rgb_frame", false);
    data.Set("AtariEnv.screen_size", 1);
    data.Set("AtariEnv.max_episode_frames", 0);
    data.Set("AtariEnv.episodic_life", true);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[kung_fu_master].[life_loss]", "0x9D dec_count");
    data.Set("AtariEnv.ram_metric.[kung_fu_master].metrics", "1:life_loss");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "ram-soft-reset", 123);

    const auto life_done = env->Step(0);
    REQUIRE(life_done->next_state.done);
    CHECK(std::isnan(*life_done->GetScalar("ram_metric.[1]")));
    CHECK(std::isnan(*life_done->GetScalar(kGameStepsKey)));
    CHECK(std::isnan(*life_done->GetScalar(kLastRewardStepsKey)));
    CHECK(std::isnan(*life_done->GetScalar(kSinceRewardStepsKey)));
    const float before = life_done->GetAuxData().at(kRamMetricKey).item<float>();
    CHECK(before >= 1);

    const auto soft_reset = env->Reset();
    CHECK(soft_reset->GetAuxData().at(kRamMetricKey).item<float>() == before);
    const auto hard_reset = env->Reset();
    CHECK(std::isnan(hard_reset->GetAuxData().at(kRamMetricKey).item<float>()));
}

TEST_CASE("AtariEnv full action space exposes all 18 player-A actions", "[atari][rom][actions]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.full_action_space", true);
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-full-actions", 123,
        anet::rl::RunMode::Train);

    const auto spec = env->GetSpec();
    REQUIRE(spec.action_spec.value_labels.size() == 18);
    CHECK(spec.action_spec.value_labels.front() == "NOOP");
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    CHECK_THROWS(env->Step(-1));
    CHECK_THROWS(env->Step(18));
}

TEST_CASE("AtariEnv exposes an owned RGB frame when retention is enabled", "[atari][rom][rgb]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-rgb", 123,
        anet::rl::RunMode::Train);

    env->Reset();
    const auto first = env->GetTensor("rgb_frame");
    REQUIRE(first.has_value());
    CHECK(first->sizes().vec() == std::vector<int64_t>{ 3, 210, 160 });
    CHECK(first->dtype() == torch::kUInt8);
    CHECK(first->is_contiguous());
    const auto snapshot = first->clone();

    env->Step(0);
    CHECK(torch::equal(*first, snapshot));
    CHECK(env->GetTensor("unknown").has_value() == false);
}

TEST_CASE("AtariEnv omits RGB frame when retention is disabled", "[atari][rom][rgb]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.retain_rgb_frame", false);
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-no-rgb", 123,
        anet::rl::RunMode::Train);

    env->Reset();
    CHECK_FALSE(env->GetTensor("rgb_frame").has_value());
}

TEST_CASE("AtariEnv rejects a mode or difficulty unavailable for the ROM", "[atari][rom][config]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::rl::env::AtariEnvFactory factory;
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    anet::ConfigData mode_config;
    mode_config.Set("AtariEnv.game", "pong");
    mode_config.Set("AtariEnv.rom_dir", rom->parent_path().string());
    mode_config.Set("AtariEnv.mode", 999);
    CHECK_THROWS_WITH(
        factory.CreateSingleEnv(
            mode_config, torch::Device(torch::kCPU), "atari-bad-mode", 1,
            anet::rl::RunMode::Train),
        Catch::Matchers::ContainsSubstring("AtariEnv.mode=999")
            && Catch::Matchers::ContainsSubstring("available="));

    anet::ConfigData difficulty_config;
    difficulty_config.Set("AtariEnv.game", "pong");
    difficulty_config.Set("AtariEnv.rom_dir", rom->parent_path().string());
    difficulty_config.Set("AtariEnv.difficulty", 999);
    CHECK_THROWS_WITH(
        factory.CreateSingleEnv(
            difficulty_config, torch::Device(torch::kCPU), "atari-bad-difficulty", 1,
            anet::rl::RunMode::Train),
        Catch::Matchers::ContainsSubstring("AtariEnv.difficulty=999")
            && Catch::Matchers::ContainsSubstring("available="));
}

TEST_CASE("AtariEnv accepts current config boundary values", "[atari][rom][config]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.screen_size", 1);
    config_data.Set("AtariEnv.frame_skip", 1);
    config_data.Set("AtariEnv.repeat_action_probability", 1.0);
    config_data.Set("AtariEnv.noop_max", 0);
    config_data.Set("AtariEnv.mode", -1);
    config_data.Set("AtariEnv.difficulty", -1);
    config_data.Set("AtariEnv.max_episode_frames", 0);

    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-config-boundaries", 1,
        anet::rl::RunMode::Train);

    CHECK(env->Reset()->state.obs.At(anet::rl::ObsKeys::kGrid).sizes().vec()
        == std::vector<int64_t>{ 1, 1, 1 });
}

TEST_CASE("AtariEnv is reproducible for the same seed and action sequence", "[atari][rom][seed]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    anet::rl::env::AtariEnvFactory factory;
    const auto first = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-seed-a", 9876,
        anet::rl::RunMode::Train);
    const auto second = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-seed-b", 9876,
        anet::rl::RunMode::Train);

    const auto first_reset = first->Reset();
    const auto second_reset = second->Reset();
    CHECK(torch::equal(
        first_reset->state.obs.At(anet::rl::ObsKeys::kGrid),
        second_reset->state.obs.At(anet::rl::ObsKeys::kGrid)));

    const std::vector<int64_t> actions{ 0, 1, 2, 3, 4, 5, 0, 3, 2, 1 };
    for (const auto action : actions) {
        const auto first_step = first->Step(action);
        const auto second_step = second->Step(action);
        CHECK(first_step->reward == second_step->reward);
        CHECK(first_step->next_state.done == second_step->next_state.done);
        CHECK(first_step->next_state.truncated == second_step->next_state.truncated);
        CHECK(torch::equal(
            first_step->next_state.obs.At(anet::rl::ObsKeys::kGrid),
            second_step->next_state.obs.At(anet::rl::ObsKeys::kGrid)));
    }
}

TEST_CASE("AtariEnv reports an ALE-frame limit as truncation with completion metrics", "[atari][rom][terminal]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.frame_skip", 1);
    config_data.Set("AtariEnv.max_episode_frames", 2);
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-truncation", 123,
        anet::rl::RunMode::Train);

    env->Reset();
    const auto first_step = env->Step(0);
    CHECK_FALSE(first_step->next_state.done);
    CHECK_FALSE(first_step->next_state.truncated);
    const auto step = env->Step(0);

    CHECK_FALSE(step->next_state.done);
    CHECK(step->next_state.truncated);
    REQUIRE(step->GetScalar("game_frames").has_value());
    CHECK(*step->GetScalar("game_frames") >= 1.0f);
    CHECK(std::isfinite(*step->GetScalar("game_score")));
    CHECK(*step->GetScalar(kGameStepsKey) == 2.0f);

    env->Reset();
    CHECK_FALSE(env->GetScalar("game_score").has_value());
    const auto next_episode_step = env->Step(0);
    CHECK_FALSE(next_episode_step->next_state.truncated);
    CHECK(next_episode_step->GetScalar("game_score") == AuxFloat(next_episode_step, "game_score"));
}

TEST_CASE("AtariEnv logs one verbose line per completed game with the completion values", "[atari][rom][terminal][log]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData truncated_config;
    truncated_config.Set("AtariEnv.game", "pong");
    truncated_config.Set("AtariEnv.rom_dir", rom->parent_path().string());
    truncated_config.Set("AtariEnv.frame_skip", 1);
    truncated_config.Set("AtariEnv.max_episode_frames", 2);
    // 十分大きい skip 窓なら 1 Step で real game over まで進む。
    anet::ConfigData game_over_config;
    game_over_config.Set("AtariEnv.game", "pong");
    game_over_config.Set("AtariEnv.rom_dir", rom->parent_path().string());
    game_over_config.Set("AtariEnv.frame_skip", 100000);
    game_over_config.Set("AtariEnv.repeat_action_probability", 0.0);
    game_over_config.Set("AtariEnv.max_episode_frames", 0);

    anet::test::LogCaptureGuard logs(wxLOG_Info);
    anet::rl::env::AtariEnvFactory factory;
    const auto truncated = factory.CreateSingleEnv(
        truncated_config, torch::Device(torch::kCPU), "atari-log-truncated", 123,
        anet::rl::RunMode::Train);
    const auto game_over = factory.CreateSingleEnv(
        game_over_config, torch::Device(torch::kCPU), "atari-log-game-over", 1357,
        anet::rl::RunMode::Train);

    const auto game_lines = [&logs](const std::string& name) {
        logs.Flush();
        std::vector<std::string> lines;
        for (const auto& record : logs.Records()) {
            if (!record.message.starts_with(name + ": Game ")) continue;
            CHECK(record.level == wxLOG_Info);
            lines.push_back(record.message);
        }
        return lines;
    };
    // ログの値は trace / metrics が読む完了値と一致しなければならない。
    const auto completion_line = [](const std::string& name, const std::string& head, const auto& result) {
        return name + ": " + head
            + " game_score=" + std::to_string(static_cast<int64_t>(*result->GetScalar("game_score")))
            + " game_steps=" + std::to_string(static_cast<int64_t>(*result->GetScalar(kGameStepsKey)))
            + " game_frames=" + std::to_string(static_cast<int64_t>(*result->GetScalar("game_frames")))
            + " episode_count=1 last_reward_steps="
            + std::to_string(static_cast<int64_t>(*result->GetScalar(kLastRewardStepsKey)))
            + " since_reward_steps=" + std::to_string(static_cast<int64_t>(*result->GetScalar(kSinceRewardStepsKey)))
            + " life_loss_count=" + std::to_string(static_cast<int64_t>(*result->GetScalar(kLifeLossCountKey)));
    };

    truncated->Reset();
    truncated->Step(0);
    CHECK(game_lines("atari-log-truncated").empty());
    const auto truncated_step = truncated->Step(0);
    REQUIRE(truncated_step->next_state.truncated);
    CHECK(truncated_step->GetScalar(kLastRewardStepsKey) == 0.0f);
    CHECK(truncated_step->GetScalar(kSinceRewardStepsKey) == 2.0f);
    const std::vector<std::string> expected_truncated{
        completion_line("atari-log-truncated", "Game truncated by max_episode_frames.", truncated_step) };
    CHECK(game_lines("atari-log-truncated") == expected_truncated);
    // 次のゲームの途中では増えない。
    truncated->Reset();
    truncated->Step(0);
    CHECK(game_lines("atari-log-truncated") == expected_truncated);

    game_over->Reset();
    const auto game_over_step = game_over->Step(0);
    REQUIRE(game_over_step->next_state.done);
    REQUIRE_FALSE(game_over_step->next_state.truncated);
    REQUIRE(game_over_step->reward != 0.0f);
    CHECK(game_over_step->GetScalar(kLastRewardStepsKey) == 1.0f);
    CHECK(game_over_step->GetScalar(kSinceRewardStepsKey) == 0.0f);
    CHECK(game_lines("atari-log-game-over") == std::vector<std::string>{
        completion_line("atari-log-game-over", "Game over.", game_over_step) });
}

TEST_CASE("AtariEnv exposes game_score threshold indicators", "[atari][rom][terminal]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.frame_skip", 1);
    config_data.Set("AtariEnv.max_episode_frames", 2);
    anet::rl::env::AtariEnvFactory factory;
    // 閾値不正の fail-fast を確認するので、wx ログを捕捉してダイアログを出さない。
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    const auto env = factory.CreateSingleEnv(
        config_data, torch::Device(torch::kCPU), "atari-score-threshold", 123,
        anet::rl::RunMode::Train);

    env->Reset();

    // 途中のstepでも、結果が保持する速報スコアから任意閾値を計算できる。
    const auto first = env->Step(0);
    const auto pending = first->GetScalar("game_score.ge.[0]");
    REQUIRE(pending.has_value());
    CHECK(*pending == (*first->GetScalar("game_score") >= 0.0f ? 1.0f : 0.0f));

    const auto step = env->Step(0);
    const auto score = step->GetScalar("game_score");
    REQUIRE(score.has_value());
    REQUIRE(std::isfinite(*score));

    CHECK(*step->GetScalar("game_score.ge.[-1000]") == 1.0f);  // 負の閾値も許す(Pong は -21..21)
    CHECK(*step->GetScalar("game_score.ge.[1000]") == 0.0f);
    CHECK(*step->GetScalar("game_score.ge.[0]") == (*score >= 0.0f ? 1.0f : 0.0f));
    CHECK(*step->GetScalar("game_score.ge.[0.5]") == (*score >= 0.5f ? 1.0f : 0.0f));

    // 前方一致しないキーは未知キーのまま返し、GetScalar の既定経路へ落とす。
    CHECK_FALSE(step->GetScalar("game_score.ge").has_value());
    CHECK_FALSE(step->GetScalar("game_score_ge432").has_value());

    // 前方一致するのに閾値が読めないキーは黙って無視せず停止する。
    CHECK_THROWS_WITH(step->GetScalar("game_score.ge.[]"),
        Catch::Matchers::ContainsSubstring("threshold is empty"));
    CHECK_THROWS_WITH(step->GetScalar("game_score.ge.[abc]"),
        Catch::Matchers::ContainsSubstring("invalid threshold"));
    CHECK_THROWS_WITH(step->GetScalar("game_score.ge.[1x]"),
        Catch::Matchers::ContainsSubstring("invalid threshold"));
}

TEST_CASE("Breakout raw reward changes only on the five lost lives", "[atari][rom][rfd0221]")
{
    const auto rom = FindRom(kBreakoutGame);
    if (!rom) SKIP("breakout.bin is unavailable.");

    anet::ConfigData data;
    data.Set("AtariEnv.game", kBreakoutGame);
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.reward.mode", kRawMode);
    data.Set("AtariEnv.reward.raw.life_loss", 0.0);
    anet::rl::env::AtariEnvFactory factory;
    const auto base = factory.CreateSingleEnv(data, torch::kCPU, "base", 123);
    data.Set("AtariEnv.reward.raw.life_loss", -10.0);
    const auto shaped = factory.CreateSingleEnv(data, torch::kCPU, "shaped", 123);
    base->Reset();
    shaped->Reset();
    auto lives = base->GetScalar(kLivesKey).value();
    REQUIRE(lives == 5);
    int differences = 0;
    for (;;) {
        const auto expected = base->Step(1);
        const auto actual = shaped->Step(1);
        const auto next_lives = expected->GetScalar(kLivesKey).value();
        REQUIRE(actual->reward - expected->reward == (next_lives < lives ? -10.0f : 0.0f));
        differences += actual->reward != expected->reward;
        lives = next_lives;
        REQUIRE_FALSE(expected->next_state.truncated);
        if (expected->next_state.done) break;
    }
    CHECK(differences == 5);
}

TEST_CASE("Atari game counts survive soft resets and exclude games without lives", "[atari][rom][rfd0221]")
{
    using anet::rl::RunMode;
    const auto game = GENERATE(std::string(kBreakoutGame), std::string(kAtariTestGame));
    const bool episodic = GENERATE(false, true);
    const auto rom = FindRom(game);
    if (!rom) SKIP("Configured Atari ROM is unavailable.");
    anet::ConfigData data;
    data.Set("AtariEnv.game", game);
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.episodic_life", episodic);
    data.Set("AtariEnv.reward.mode", kRawMode);
    data.Set("AtariEnv.repeat_action_probability", 0.0);
    anet::rl::env::AtariEnvFactory factory;
    const auto base = factory.CreateSingleEnv(data, torch::kCPU, "raw-base", 42);
    data.Set("AtariEnv.reward.raw.life_loss", -10.0);
    const auto train = factory.CreateSingleEnv(data, torch::kCPU, "raw-train", 42);
    const auto eval = factory.CreateSingleEnv(data, torch::kCPU, "raw-eval", 42, RunMode::Eval);
    data.Set("AtariEnv.reward.mode", kClipMode);
    const auto clip_base = factory.CreateSingleEnv(data, torch::kCPU, "clip-base", 42);
    data.Set("AtariEnv.reward.clip.life_loss", -0.5);
    const auto clip = factory.CreateSingleEnv(data, torch::kCPU, kClipMode, 42);
    CHECK(clip->GetSpec().reward_range == std::make_pair(-1.0f, 1.0f));
    CHECK(clip_base->GetSpec().reward_range == clip->GetSpec().reward_range);
    const std::array envs{base, train, eval, clip_base, clip};
    for (const auto& env : envs) env->Reset();
    int count = 0;
    int clipped_differences = 0;
    int soft_resets = 0;
    for (;;) {
        const auto before = base->GetScalar(kLivesKey).value();
        const auto raw = base->Step(1);
        const auto shaped = train->Step(1);
        const auto evaluated = eval->Step(1);
        const auto sign = clip_base->Step(1);
        const auto fractional = clip->Step(1);
        const bool lost = raw->GetScalar(kLivesKey).value() < before;
        count += lost;
        REQUIRE(shaped->reward == raw->reward + (lost ? -10.0f : 0.0f));
        REQUIRE(evaluated->reward == shaped->reward);
        const float clipped = raw->reward > 0 ? 1.0f : raw->reward < 0 ? -1.0f : 0.0f;
        REQUIRE(sign->reward == clipped);
        REQUIRE(fractional->reward == std::clamp(clipped - (lost ? 0.5f : 0.0f), -1.0f, 1.0f));
        clipped_differences += sign->reward != fractional->reward;
        const bool soft = episodic && raw->next_state.done && raw->GetScalar(kLivesKey).value() > 0;
        for (const auto& step : {raw, shaped, evaluated, sign, fractional}) {
            REQUIRE(step->next_state.done == raw->next_state.done);
            REQUIRE_FALSE(step->next_state.truncated);
            REQUIRE(torch::equal(step->next_state.obs.At(anet::rl::ObsKeys::kGrid),
                raw->next_state.obs.At(anet::rl::ObsKeys::kGrid)));
            for (const auto* key : {kGameScoreKey, kGameStepsKey, kLastRewardStepsKey}) {
                const float v = raw->GetScalar(key).value();
                const float actual = step->GetScalar(key).value();
                REQUIRE((actual == v || (std::isnan(actual) && std::isnan(v))));
            }
            const auto life_count = step->GetScalar(kLifeLossCountKey);
            REQUIRE(life_count.has_value());
            if (soft) REQUIRE(std::isnan(*life_count));
            else REQUIRE(*life_count == count);
        }
        if (!raw->next_state.done) continue;
        for (const auto& env : envs) env->Reset();
        if (!soft) break;
        ++soft_resets;
    }
    CHECK(count == (game == kBreakoutGame ? 5 : 0));
    CHECK(clipped_differences == count);
    CHECK(soft_resets == (episodic && game == kBreakoutGame ? 4 : 0));
    for (const auto& env : envs) CHECK(env->Step(1)->GetScalar(kLifeLossCountKey) == 0.0f);
}

TEST_CASE("AtariEnv clips only the returned reward and keeps raw episode score", "[atari][rom][reward][terminal]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData clipped_config;
    clipped_config.Set("AtariEnv.game", "pong");
    clipped_config.Set("AtariEnv.rom_dir", rom->parent_path().string());
    constexpr int64_t kFrameSkip = 100000;
    clipped_config.Set("AtariEnv.frame_skip", kFrameSkip);
    clipped_config.Set("AtariEnv.repeat_action_probability", 0.0);
    clipped_config.Set("AtariEnv.reward.mode", kClipMode);
    clipped_config.Set("AtariEnv.max_episode_frames", 0);
    auto raw_config = clipped_config;
    raw_config.Set("AtariEnv.reward.mode", kRawMode);

    anet::rl::env::AtariEnvFactory factory;
    const auto clipped = factory.CreateSingleEnv(
        clipped_config, torch::Device(torch::kCPU), "atari-clipped", 1357,
        anet::rl::RunMode::Train);
    const auto raw = factory.CreateSingleEnv(
        raw_config, torch::Device(torch::kCPU), "atari-raw", 1357,
        anet::rl::RunMode::Train);
    clipped->Reset();
    raw->Reset();

    // 十分大きいskip窓でreal game overまで進め、複数点の生報酬を1 Stepへ集約する。
    const auto clipped_step = clipped->Step(0);
    const auto raw_step = raw->Step(0);

    REQUIRE(clipped_step->next_state.done);
    REQUIRE(raw_step->next_state.done);
    CHECK_FALSE(clipped_step->next_state.truncated);
    CHECK_FALSE(raw_step->next_state.truncated);
    REQUIRE(std::abs(raw_step->reward) > 1.0f);
    CHECK(clipped_step->reward == std::copysign(1.0f, raw_step->reward));
    CHECK(AuxFloat(clipped_step, "game_score") == Catch::Approx(raw_step->reward));
    CHECK(AuxFloat(raw_step, "game_score") == Catch::Approx(raw_step->reward));
    CHECK(*clipped_step->GetScalar("game_score") == Catch::Approx(raw_step->reward));
    CHECK(*raw_step->GetScalar("game_score") == Catch::Approx(raw_step->reward));

    // real game overでskip窓を中断し、ALEが実際に進めたframe数を完了値として返す。
    const auto clipped_aux_frames = AuxInt64(clipped_step, "game_frames");
    const auto raw_aux_frames = AuxInt64(raw_step, "game_frames");
    REQUIRE(clipped_aux_frames > 0);
    CHECK(clipped_aux_frames < kFrameSkip);
    CHECK(raw_aux_frames == clipped_aux_frames);
    const auto clipped_scalar_frames = clipped_step->GetScalar("game_frames");
    const auto raw_scalar_frames = raw_step->GetScalar("game_frames");
    REQUIRE(clipped_scalar_frames.has_value());
    REQUIRE(raw_scalar_frames.has_value());
    CHECK(*clipped_scalar_frames == static_cast<float>(clipped_aux_frames));
    CHECK(*raw_scalar_frames == static_cast<float>(raw_aux_frames));
}

TEST_CASE("AtariEnv keeps vectorized and thread-pool batch semantics", "[atari][rom][batch]")
{
    const auto rom = FindRom("pong");
    if (!rom.has_value()) {
        SKIP("pong.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData config_data;
    config_data.Set("AtariEnv.game", "pong");
    config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    config_data.Set("AtariEnv.max_episode_frames", 4);
    auto factory = std::make_shared<anet::rl::env::AtariEnvFactory>();
    anet::rl::VectorizedDiscreteBatchEnv vectorized(
        config_data, factory, "atari-vectorized", 2, torch::Device(torch::kCPU), 123);
    anet::rl::ThreadPoolDiscreteEnv threaded(
        config_data, factory, "atari-threaded", 2, torch::Device(torch::kCPU),
        std::make_shared<anet::PinnedThreadPool>(2, "atari-test-pool"), 123);

    const auto vectorized_reset = vectorized.Reset();
    const auto threaded_reset = threaded.Reset();
    CHECK_NOTHROW(vectorized.GetSpec().state_spec.AssertObservation(vectorized_reset->state.obs, true));
    CHECK_NOTHROW(threaded.GetSpec().state_spec.AssertObservation(threaded_reset->state.obs, true));

    auto actions = std::make_shared<anet::rl::BatchActionInfo>(
        torch::zeros({ 2 }, torch::TensorOptions().dtype(torch::kInt64)));
    const auto vectorized_step = vectorized.Step(actions);
    const auto threaded_step = threaded.Step(actions);
    CHECK(vectorized_step->n_transitions == 2);
    CHECK(threaded_step->n_transitions == 2);
    CHECK(torch::equal(vectorized_step->reward, threaded_step->reward));
    CHECK(torch::equal(
        vectorized_step->next_state.obs.At(anet::rl::ObsKeys::kGrid),
        threaded_step->next_state.obs.At(anet::rl::ObsKeys::kGrid)));
    CHECK(vectorized_step->next_state.truncated.all().item<bool>());
    CHECK(threaded_step->next_state.truncated.all().item<bool>());
    CHECK(vectorized_step->continue_state.episode_start.all().item<bool>());
    CHECK(threaded_step->continue_state.episode_start.all().item<bool>());
}

TEST_CASE("AtariEnv evaluates episodic life only after the full skip window", "[atari][rom][life][log]")
{
    const auto rom = FindRom("breakout");
    if (!rom.has_value()) {
        SKIP("breakout.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    anet::ConfigData skipped_config;
    skipped_config.Set("AtariEnv.game", "breakout");
    skipped_config.Set("AtariEnv.rom_dir", rom->parent_path().string());
    skipped_config.Set("AtariEnv.frame_skip", 4);
    skipped_config.Set("AtariEnv.repeat_action_probability", 0.0);
    skipped_config.Set("AtariEnv.fire_reset", true);
    skipped_config.Set("AtariEnv.episodic_life", true);
    skipped_config.Set("AtariEnv.reward.mode", kRawMode);
    skipped_config.Set("AtariEnv.max_episode_frames", 0);
    skipped_config.Set("AtariEnv.screen_size", 1);
    skipped_config.Set("AtariEnv.max_pool", false);
    skipped_config.Set("AtariEnv.retain_rgb_frame", false);

    auto reference_config = skipped_config;
    reference_config.Set("AtariEnv.frame_skip", 1);
    reference_config.Set("AtariEnv.episodic_life", false);

    anet::rl::env::AtariEnvFactory factory;
    {
        auto full_config = skipped_config;
        full_config.Set("AtariEnv.full_action_space", true);
        const auto full = factory.CreateSingleEnv(
            full_config, torch::Device(torch::kCPU), "atari-breakout-full", 2468,
            anet::rl::RunMode::Train);
        const auto full_spec = full->GetSpec();
        CHECK(full_spec.action_spec.value_labels.size() == 18);
        CHECK(full_spec.action_spec.value_labels[1] == "FIRE");
        CHECK_NOTHROW(full_spec.state_spec.AssertObservation(full->Reset()->state.obs, false));
    }

    const auto skipped = factory.CreateSingleEnv(
        skipped_config, torch::Device(torch::kCPU), "atari-life-skipped", 2468,
        anet::rl::RunMode::Train);
    const auto reference = factory.CreateSingleEnv(
        reference_config, torch::Device(torch::kCPU), "atari-life-reference", 2468,
        anet::rl::RunMode::Train);
    const auto skipped_reset = skipped->Reset();
    reference->Reset();
    const auto skipped_spec = skipped->GetSpec();
    CHECK(skipped_spec.action_spec.value_labels.size() == 4);
    CHECK(skipped_spec.action_spec.value_labels[1] == "FIRE");
    CHECK_NOTHROW(skipped_spec.state_spec.AssertObservation(skipped_reset->state.obs, false));

    anet::test::LogCaptureGuard logs(wxLOG_Info);
    int expected_ends = 0;
    bool observed_life_loss = false;
    for (int window = 0; window < 5000 && !observed_life_loss; ++window) {
        const int64_t action = window == 0 ? 1 : 0; // FIREで開始後はNOOPを維持する。
        const auto before_lives = *reference->GetScalar("lives");
        const auto skipped_step = skipped->Step(action);
        float reference_reward = 0.0f;
        std::shared_ptr<const anet::rl::SingleStepResult> reference_step;
        for (int frame = 0; frame < 4; ++frame) {
            reference_step = reference->Step(action);
            reference_reward += reference_step->reward;
            if (reference_step->next_state.done) break;
        }

        REQUIRE(reference_step);
        CHECK(skipped_step->reward == reference_reward);
        CHECK(AuxInt64(skipped_step, "game_frames") == AuxInt64(reference_step, "game_frames"));

        const auto after_lives = *reference->GetScalar("lives");
        if (!reference_step->next_state.done && after_lives < before_lives) {
            ++expected_ends;
            observed_life_loss = true;
            CHECK(skipped_step->next_state.done);
            CHECK_FALSE(skipped_step->next_state.truncated);
            const auto life_loss_frame = AuxInt64(skipped_step, "game_frames");
            const auto life_loss_score = AuxFloat(skipped_step, "game_score");
            CHECK(life_loss_frame % 4 == 2); // FIRE reset 2 frames (FIRE + action set 3番目) + 完走したskip窓
            CHECK(std::isnan(*skipped_step->GetScalar("game_score")));

            // life-loss後のNOOPはStepで済み、soft resetは実ゲームの集約を維持する。
            // fire_reset=true なので続けてFIRE + action set 3番目が入る（FireResetEnv 同手順、計3フレーム）。
            const auto soft_reset = skipped->Reset();
            const auto reset_aux = soft_reset->GetAuxData();
            CHECK(soft_reset->state.episode_start);
            CHECK(reset_aux.at("game_frames").item<int64_t>() == life_loss_frame + 3);
            CHECK(reset_aux.at("game_score").item<float>() == Catch::Approx(life_loss_score));
            CHECK_FALSE(skipped->GetScalar("game_score").has_value());
        }
    }

    REQUIRE(observed_life_loss);

    // 以後もlife-lossだけでは完了値を確定せず、実ゲーム終了までsoft resetで継続する。
    bool observed_real_game_over = false;
    for (int window = 0; window < 25000 && !observed_real_game_over; ++window) {
        const auto step = skipped->Step(1); // FIREを維持して次のlifeを確実に開始する。
        const auto completed_score = *step->GetScalar("game_score");
        if (step->next_state.done || step->next_state.truncated) ++expected_ends;
        if (step->next_state.done && std::isfinite(completed_score)) {
            observed_real_game_over = true;
            REQUIRE(step->next_state.done);
            CHECK_FALSE(step->next_state.truncated);
            CHECK(completed_score == Catch::Approx(AuxFloat(step, "game_score")));
            break;
        }

        if (step->next_state.done) CHECK(std::isnan(completed_score));
        else CHECK(std::isfinite(completed_score));
        if (step->next_state.done) {
            CHECK_FALSE(step->next_state.truncated);
            const auto reset = skipped->Reset();
            CHECK(reset->state.episode_start);
            CHECK_FALSE(skipped->GetScalar("game_score").has_value());
        } else {
            CHECK_FALSE(step->next_state.truncated);
        }
    }

    CHECK(observed_real_game_over);
    logs.Flush();
    int numbered = 0;
    for (const auto& record : logs.Records()) {
        CHECK_FALSE(record.message.starts_with("atari-life-reference: Life lost."));
        if (!record.message.starts_with("atari-life-skipped: ") || record.message.find("episode_count=") == std::string::npos) continue;
        ++numbered;
        const auto kind = numbered == expected_ends ? "atari-life-skipped: Game over." : "atari-life-skipped: Life lost.";
        CHECK(record.message.starts_with(kind));
        CHECK(record.message.find(" episode_count=" + std::to_string(numbered)) != std::string::npos);
    }
    CHECK(numbered == expected_ends);
}

TEST_CASE("A game restarted during soft reset starts with zero life losses", "[atari][rom][rfd0221][fire_restart]")
{
    const auto rom = FindRom(kBreakoutGame);
    if (!rom) SKIP("breakout.bin is unavailable.");
    anet::ConfigData data;
    data.Set("AtariEnv.game", kBreakoutGame);
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.fire_reset", true);
    data.Set("AtariEnv.episodic_life", true);
    data.Set("AtariEnv.repeat_action_probability", 0.0);
    anet::rl::env::AtariEnv env(anet::rl::env::AtariEnvConfig(data), torch::kCPU, "soft-fire-restart", 2468);
    env.Reset();
    for (int i = 0; i < 5000; ++i) {
        const auto step = env.Step(1);
        if (!step->next_state.done) continue;
        REQUIRE(step->GetScalar(kLivesKey) == 4.0f);
        // 次の FIRE でゲームを終了させ、soft reset の中で実際に再スタートさせる。
        anet::rl::env::AtariEnvTestAccess{}.SetBreakoutLivesToZero(env);
        const auto reset = env.Reset();
        REQUIRE(reset->GetScalar(kLivesKey) == 5.0f);
        REQUIRE(env.Step(0)->GetScalar(kLifeLossCountKey) == 0.0f);
        return;
    }
    FAIL("Breakout did not reach the first life boundary.");
}

TEST_CASE("AtariEnv soft reset applies the fire sequence only when fire_reset is enabled", "[atari][rom][life]")
{
    const auto rom = FindRom("breakout");
    if (!rom.has_value()) {
        SKIP("breakout.bin is unavailable; set ATARI_ROM_DIR to run ROM-dependent tests.");
    }

    // fire_reset=false（v5 既定）ではlife-loss後にStepのNOOP 1回だけが進む。
    // true にすると FIRE + action set 3番目が続き（FireResetEnv 同手順）、計 3 フレームになる。
    const auto make = [&](bool fire_reset) {
        anet::ConfigData config_data;
        config_data.Set("AtariEnv.game", "breakout");
        config_data.Set("AtariEnv.rom_dir", rom->parent_path().string());
        config_data.Set("AtariEnv.frame_skip", 4);
        config_data.Set("AtariEnv.repeat_action_probability", 0.0);
        config_data.Set("AtariEnv.fire_reset", fire_reset);
        config_data.Set("AtariEnv.episodic_life", true);
        config_data.Set("AtariEnv.reward.mode", kRawMode);
        config_data.Set("AtariEnv.max_episode_frames", 0);
        config_data.Set("AtariEnv.screen_size", 1);
        config_data.Set("AtariEnv.max_pool", false);
        config_data.Set("AtariEnv.retain_rgb_frame", false);
        return std::make_shared<anet::rl::env::AtariEnv>(anet::rl::env::AtariEnvConfig(config_data),
            torch::Device(torch::kCPU), fire_reset ? "atari-soft-fire-on" : "atari-soft-fire-off", 2468);
    };

    for (const bool fire_reset : { false, true }) {
        const auto env = make(fire_reset);
        env->Reset();

        bool observed = false;
        for (int window = 0; window < 5000 && !observed; ++window) {
            const int64_t action = window == 0 ? 1 : 0;  // FIREで開始しNOOPを維持する
            const auto step = env->Step(action);
            if (!step->next_state.done) continue;

            observed = true;
            const auto before = AuxInt64(step, "game_frames");
            if (fire_reset) {
                REQUIRE(AuxFloat(step, kGameScoreKey) == 0.0f);
                anet::rl::env::AtariEnvTestAccess{}.SetBreakoutScore(*env);
            }
            const auto reset_aux = env->Reset()->GetAuxData();
            const auto after = reset_aux.at("game_frames").item<int64_t>();
            INFO("fire_reset=" << fire_reset);
            CHECK(after == before + (fire_reset ? 3 : 1));
            if (fire_reset) {
                CHECK(reset_aux.at(kGameScoreKey).item<float>() == 42.0f);
                const auto next = env->Step(0);
                REQUIRE(next->reward == 0.0f);
                CHECK(next->GetScalar(kLastRewardStepsKey) == window + 1);
                CHECK(next->GetScalar(kSinceRewardStepsKey) == 1.0f);
            }
        }
        REQUIRE(observed);
    }
}

int main(int argc, char* argv[])
{
    SetupUtf8Console();

    anet::test::PreparedTestArgs test_args;
    try {
        test_args = anet::test::PrepareTestArgs(argc, argv);
    } catch (const std::exception& e) {
        return anet::test::ReportTestArgsError(e);
    }
    anet::test::SetupTestFailureDialog(test_args.failure_dialog_enabled);

    anet::test::StderrLogGuard log_target_guard;

    Catch::Session session;
    session.configData().showDurations = Catch::ShowDurations::Always;
    return session.run(test_args.Argc(), test_args.Argv());
}

TEST_CASE("Atari life-loss NOOP result retains final game values after automatic reset", "[atari][rom][log][rfd0097_atari]")
{
    const auto rom = FindRom("asterix");
    // 必須受入なのでROMやC++ ALEの条件が欠けた場合はskipしない。
    REQUIRE(rom.has_value());
    anet::ConfigData data;
    data.Set("AtariEnv.game", "asterix");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.repeat_action_probability", 0.0);
    data.Set("AtariEnv.noop_max", 0);
    data.Set("AtariEnv.fire_reset", false);
    data.Set("AtariEnv.episodic_life", true);
    data.Set("AtariEnv.max_episode_frames", 0);
    // Step の最後は 0xC7=2・0x87=47、補助 NOOP の後は 0xC7=1・0x87=48。
    data.Set("AtariEnv.ram_metric.[asterix].[stay_step]", "0xC7 stay_steps:2 when 0x87 == 47");
    data.Set("AtariEnv.ram_metric.[asterix].[stay_noop]", "0xC7 stay_steps:1 when 0x87 == 48");
    data.Set("AtariEnv.ram_metric.[asterix].[first_noop]", "0xC7 first_seen_steps:1");
    data.Set("AtariEnv.ram_metric.[asterix].[last]", "0xC7 last_seen");
    data.Set("AtariEnv.ram_metric.[asterix].[dec_now]", "0xC7 dec_count when 0x87 == 48");
    data.Set("AtariEnv.ram_metric.[asterix].[dec_before]", "0xC7 dec_count when 0x87 == 47");
    data.Set("AtariEnv.ram_metric.[asterix].metrics",
        "1:stay_step 2:stay_noop 3:first_noop 4:last 5:dec_now 6:dec_before");
    class FixtureFactory final : public anet::rl::SingleDiscreteEnvFactory {
    public:
        std::string GetTargetEnvClassId() const override { return "AtariEnv"; }
        std::shared_ptr<anet::rl::SingleDiscreteEnv> CreateSingleEnv(
            const anet::ConfigData& config, const torch::Device& device, const std::string& name,
            std::optional<anet::seed_t>, anet::rl::RunMode mode, const std::string&) override
        {
            // fixtureのALE seedはlane seed変換を経ず1へ固定する。
            child = std::make_shared<anet::rl::env::AtariEnv>(
                anet::rl::env::AtariEnvConfig(config), device, name, 1, mode);
            return child;
        }
    public:
        std::shared_ptr<anet::rl::env::AtariEnv> child;
    };
    auto factory = std::make_shared<FixtureFactory>();
    anet::rl::VectorizedDiscreteBatchEnv env(data, factory, "asterix-noop-completion", 1, torch::Device(torch::kCPU), 1);
    env.Reset();
    anet::rl::env::AtariEnvTestAccess{}.PrepareLifeLossNoopCompletion(*factory->child);
    anet::test::LogCaptureGuard logs(wxLOG_Info);
    const auto step = env.Step(std::make_shared<anet::rl::BatchActionInfo>(torch::zeros({1}, torch::kInt64)));
    REQUIRE(step->next_state.done.item<bool>());
    CHECK_FALSE(step->next_state.truncated.item<bool>());
    CHECK(step->n_episode_end == 1);
    CHECK(step->GetScalar("lives", 0) == 1.0f);
    CHECK(step->GetAuxDataList(0).at(0).at("game_frames").item<int64_t>() == 301);
    REQUIRE(step->GetScalar("game_score", 0).has_value());
    REQUIRE(std::isfinite(*step->GetScalar("game_score", 0)));
    CHECK(step->GetScalar(kGameStepsKey, 0) == 1.0f);
    CHECK(step->GetScalar(kLastRewardStepsKey, 0) == 0.0f);
    CHECK(step->GetScalar(kSinceRewardStepsKey, 0) == 1.0f);
    CHECK(step->GetScalar("ram_metric.[1]", 0) == 1.0f);
    CHECK(step->GetScalar("ram_metric.[2]", 0) == 0.0f);
    CHECK(step->GetScalar("ram_metric.[3]", 0) == 1.0f);
    CHECK(step->GetScalar("ram_metric.[4]", 0) == 1.0f);
    CHECK(step->GetScalar("ram_metric.[5]", 0) == 1.0f);
    CHECK(step->GetScalar("ram_metric.[6]", 0) == 0.0f);
    CHECK(step->GetScalar("game_frames", 0) == 302.0f);
    CHECK(step->continue_state.episode_start.item<bool>());
    logs.Flush();
    int completion_count = 0;
    for (const auto& record : logs.Records()) {
        if (record.message.find("episode_count=") == std::string::npos) continue;
        ++completion_count;
        CHECK(record.level == wxLOG_Info);
        CHECK(record.message.find("Game over.") != std::string::npos);
        CHECK(record.message.find("game_frames=302 episode_count=1") != std::string::npos);
    }
    CHECK(completion_count == 1);
    CHECK_FALSE(env.GetScalar("game_score", 0).has_value());
    const auto aux = step->GetAuxDataList(0).at(0);
    const auto ram = aux.at(kRamMetricKey);
    REQUIRE(ram.numel() == 6);
    CHECK(std::isnan(ram[2].item<float>()));
    CHECK(ram[3].item<float>() == 2.0f);
    REQUIRE(aux.contains("rgb_frame"));
    const auto rgb = aux.at("rgb_frame").clone();
    CHECK_FALSE(torch::equal(rgb, *env.GetTensor("rgb_frame", 0)));
    env.Step(std::make_shared<anet::rl::BatchActionInfo>(torch::zeros({1}, torch::kInt64)));
    CHECK(step->GetScalar("game_frames", 0) == 302.0f);
    CHECK(torch::equal(rgb, step->GetAuxDataList(0).at(0).at("rgb_frame")));
}

TEST_CASE("Atari Step results answer provisional derived and numbered RAM scalars", "[atari][rom][rfd0097_atari_derived]")
{
    const auto rom = FindRom("pong");
    REQUIRE(rom.has_value());
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.max_episode_frames", 2);
    data.Set("AtariEnv.repeat_action_probability", 0.0f);
    data.Set("AtariEnv.ram_metric.[pong].[score_high]", "0x8D max_seen");
    data.Set("AtariEnv.ram_metric.[pong].metrics", "1:score_high");
    data.Set("AtariEnv.ram_metric.[qbert].[round]", "0xE3 inc_count");
    data.Set("AtariEnv.ram_metric.[qbert].metrics", "2:round");
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "derived-result", 1);
    env->Reset();
    const auto first = env->Step(0);
    REQUIRE_FALSE((first->next_state.done || first->next_state.truncated));
    const auto score = first->GetAuxData().at("game_score").item<float>();
    REQUIRE(first->GetScalar("hns57").has_value());
    CHECK(first->GetScalar("hns57") == anet::rl::env::HumanNormalizedScore(
        "pong", score, anet::rl::env::HnsBaseline::Dqn57));
    CHECK(first->GetScalar("hns49") == anet::rl::env::HumanNormalizedScore(
        "pong", score, anet::rl::env::HnsBaseline::Nature49));
    CHECK(first->GetScalar("game_score.ge.[-1000]") == 1.0f);
    CHECK(first->GetScalar("game_score.ge.[1000]") == 0.0f);
    CHECK(first->GetScalar("ram_metric.[1]") ==
        first->GetAuxData().at(kRamMetricKey).item<float>());
    REQUIRE(first->GetScalar("ram_metric.[2]").has_value());
    CHECK(std::isnan(*first->GetScalar("ram_metric.[02]")));
    CHECK_FALSE(first->GetScalar("ram_metric.[3]").has_value());
    const auto last = env->Step(0);
    REQUIRE(last->next_state.truncated);
    CHECK(last->GetScalar("game_frames") == 2.0f);
    env->Reset();
    CHECK(first->GetScalar("game_frames") == 1.0f);
    CHECK(last->GetScalar("game_frames") == 2.0f);
    for (const auto& key : {"game_score", "hns57", "game_score.ge.[0]", "ram_metric.[1]"})
        CHECK_FALSE(env->GetScalar(key).has_value());
}

TEST_CASE("Atari factory reports the default resize mode with its Reset observation", "[atari][rfd0099][resize-config]")
{
    // 工場からResetまで通し、実効設定と観測契約を同時に確認する。
    const auto rom = FindRom("pong");
    REQUIRE(rom.has_value());
    anet::ConfigData data;
    data.Set("AtariEnv.game", "pong");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    anet::rl::env::AtariEnvFactory factory;
    const auto env = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "rfd0099-default", 123);
    const auto reset = env->Reset();
    CHECK_NOTHROW(env->GetSpec().state_spec.AssertObservation(reset->state.obs, false));
    const auto effective = env->GetConfigData();
    REQUIRE(effective.has_value());
    REQUIRE(effective->Has("AtariEnv.resize_mode"));
    CHECK(effective->Get("AtariEnv.resize_mode") == "adaptive_average");
}

TEST_CASE("GrayscaleResizer uses pixel overlap for fractional downsampling", "[atari][rfd0099][resize-area]")
{
    // 3→2の境界をまたぐ画素で、等重みのadaptive平均との違いを固定する。
    const std::vector<uint8_t> source{0, 0, 90, 0, 0, 90, 90, 90, 90};
    const anet::rl::env::atari::GrayscaleResizer resizer(3, 3, 2, anet::rl::env::atari::ResizeMode::PixelArea);
    const auto output = resizer.Resize(source.data());
    CHECK(output.sizes().vec() == std::vector<int64_t>{1, 2, 2});
    CHECK(output.dtype() == torch::kUInt8);
    CHECK(output.is_contiguous());
    CHECK(output.flatten().to(torch::kInt64).equal(torch::tensor({0, 60, 60, 80}, torch::kInt64)));
}

TEST_CASE("Pixel area matches each fixed OpenCV reference image", "[atari][rfd0099][resize-golden]")
{
    // 同じ入力と最終uint8期待値を読み、画像ごとに許容を判定する。
    const auto directory = std::filesystem::path(ANET_SOURCE_DIR) / "src/core/base/testdata/rfd0099";
    const auto read = [](const std::filesystem::path& path) {
        std::ifstream stream(path, std::ios::binary);
        REQUIRE(stream.good());
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(stream), {});
    };
    const auto frames = read(directory / "frames_210x160.u8");
    const auto expected = read(directory / "expected_84x84.u8");
    REQUIRE(frames.size() == 24 * 210 * 160);
    REQUIRE(expected.size() == 24 * 84 * 84);
    const anet::rl::env::atari::GrayscaleResizer area(210, 160, 84, anet::rl::env::atari::ResizeMode::PixelArea);
    const anet::rl::env::atari::GrayscaleResizer adaptive(210, 160, 84, anet::rl::env::atari::ResizeMode::AdaptiveAverage);
    int maximum_error = 0;
    int total_mismatches = 0;
    bool differs_from_adaptive = false;
    for (int frame = 0; frame < 24; ++frame) {
        CAPTURE(frame);
        const auto actual = area.Resize(frames.data() + frame * 210 * 160);
        const auto existing = adaptive.Resize(frames.data() + frame * 210 * 160);
        const auto* pixels = actual.data_ptr<uint8_t>();
        const auto* old_pixels = existing.data_ptr<uint8_t>();
        int mismatches = 0;
        int error = 0;
        for (int pixel = 0; pixel < 84 * 84; ++pixel) {
            const int reference = expected[frame * 84 * 84 + pixel];
            error = std::max(error, std::abs(static_cast<int>(pixels[pixel]) - reference));
            mismatches += pixels[pixel] != reference;
            differs_from_adaptive |= old_pixels[pixel] != reference;
        }
        INFO("mismatches=" << mismatches << ", max_error=" << error);
        CHECK(error <= 1);
        CHECK(mismatches * 1000 <= 84 * 84);
        maximum_error = std::max(maximum_error, error);
        total_mismatches += mismatches;
    }
    CHECK(differs_from_adaptive);
    std::cout << "RFD0099 golden: frames=24 max_error=" << maximum_error
        << " mismatches=" << total_mismatches << "/" << 24 * 84 * 84 << std::endl;
}

TEST_CASE("Atari resize configuration rejects unknown modes at reading", "[atari][rfd0099][resize-invalid-mode]")
{
    // 共通値と評価個別値の両方で、利用者が直すキーと指定値を診断する。
    for (const auto& prefix : {std::string("AtariEnv"), std::string("run.eval.[eval_panel].env")}) {
        for (const auto& value : {std::string("unknown"), std::string("")}) {
            const std::string key = prefix + ".resize_mode";
            CAPTURE(key, value);
            anet::ConfigData data;
            data.Set("AtariEnv.game", "pong");
            data.Set(key, value);
            anet::test::LogCaptureGuard logs(wxLOG_Info);
            CHECK_THROWS_WITH(anet::rl::env::AtariEnvConfig(data, prefix == "AtariEnv" ? "" : prefix),
                Catch::Matchers::ContainsSubstring(key)
                && Catch::Matchers::ContainsSubstring("'" + value + "'")
                && Catch::Matchers::ContainsSubstring("adaptive_average")
                && Catch::Matchers::ContainsSubstring("pixel_area"));
        }
    }
}

TEST_CASE("Pixel area rejects invalid sizes with the responsible configuration key", "[atari][rfd0099][resize-invalid-size]")
{
    // ROMを読む前に、型・範囲と評価個別の指定箇所を診断する。
    anet::rl::env::AtariEnvFactory factory;
    for (const auto& prefix : {std::string("AtariEnv"), std::string("run.eval.[eval_panel].env")}) {
        for (const auto& value : {std::string("0"), std::string("-1"), std::string("161"), std::string("84.5")}) {
            const std::string key = prefix + ".screen_size";
            CAPTURE(key, value);
            anet::ConfigData data;
            data.Set("AtariEnv.game", "pong");
            data.Set("AtariEnv.resize_mode", "pixel_area");
            data.Set(key, value);
            anet::test::LogCaptureGuard logs(wxLOG_Info);
            const auto create = [&] {
                return factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "invalid-size", 1,
                    anet::rl::RunMode::Train, prefix == "AtariEnv" ? "" : prefix);
            };
            if (value == "161") {
                CHECK_THROWS_WITH(create(), Catch::Matchers::ContainsSubstring(key) && Catch::Matchers::ContainsSubstring(value)
                    && Catch::Matchers::ContainsSubstring("AtariEnv.resize_mode='pixel_area'"));
            } else {
                CHECK_THROWS_WITH(create(), Catch::Matchers::ContainsSubstring(key) && Catch::Matchers::ContainsSubstring(value));
            }
        }
    }
}

TEST_CASE("Atari resize configuration inherits common values and keeps explicit overrides", "[atari][rfd0099][resize-profile][config]")
{
    // 継承と評価個別の上書きを合成入力で確認し、出荷設定の実験値には依存しない。
    constexpr char kCommonMode[] = "pixel_area";
    constexpr char kPanelMode[] = "adaptive_average";
    anet::ConfigData data;
    data.Set("AtariEnv.game", kAtariTestGame);
    data.Set("AtariEnv.resize_mode", kCommonMode);
    data.Set("run.eval.[eval_panel].env.resize_mode", kPanelMode);
    const anet::rl::env::AtariEnvConfig common(data);
    CHECK(common.GetScopedConfigData().Get("AtariEnv.resize_mode") == kCommonMode);
    CHECK(common.resize_mode == anet::rl::env::atari::ResizeMode::PixelArea);
    const anet::rl::env::AtariEnvConfig panel(data, "run.eval.[eval_panel].env");
    CHECK(panel.resize_mode == anet::rl::env::atari::ResizeMode::AdaptiveAverage);
    CHECK(panel.GetScopedConfigData().Get("run.eval.[eval_panel].env.resize_mode") == kPanelMode);
    const anet::rl::env::AtariEnvConfig inherited(data, "run.eval.[eval_target].env");
    CHECK(inherited.resize_mode == anet::rl::env::atari::ResizeMode::PixelArea);
}

TEST_CASE("Pixel area preserves numeric rules and all supported sizes", "[atari][rfd0099][resize-boundary]")
{
    using anet::rl::env::atari::GrayscaleResizer;
    // 半整数と途中丸めを、二進で正確な重みになる入力で固定する。
    const std::vector<std::vector<uint8_t>> examples{{0, 1, 0, 1}, {1, 2, 1, 2}, {2, 3, 2, 3}, {0, 1, 0, 2}};
    const std::vector<int> rounded{0, 2, 2, 1};
    const GrayscaleResizer half(2, 2, 1, anet::rl::env::atari::ResizeMode::PixelArea);
    for (size_t i = 0; i < examples.size(); ++i) {
        CAPTURE(i);
        CHECK(half.Resize(examples[i].data()).item<uint8_t>() == rounded[i]);
    }

    // 元画面の大きさでも半整数を保つ。浮動小数の逐次積算では128.5が129へ化けた。
    std::vector<uint8_t> native_half(210 * 160);
    const GrayscaleResizer native_average(210, 160, 1, anet::rl::env::atari::ResizeMode::PixelArea);
    for (int base : {0, 1, 2, 126, 127, 128, 129, 254}) {
        CAPTURE(base);
        for (bool horizontal : {false, true}) {
            CAPTURE(horizontal);
            for (int y = 0; y < 210; ++y) {
                for (int x = 0; x < 160; ++x) {
                    native_half[y * 160 + x] = static_cast<uint8_t>(
                        base + (horizontal ? x >= 80 : y >= 105));
                }
            }
            CHECK(native_average.Resize(native_half.data()).item<uint8_t>() == base + base % 2);
        }
    }
    const GrayscaleResizer native_fractional(210, 160, 84, anet::rl::env::atari::ResizeMode::PixelArea);
    for (int base : {126, 127, 128, 129}) {
        CAPTURE(base);
        std::fill(native_half.begin(), native_half.end(), static_cast<uint8_t>(base));
        // 左上の重みは42/200と38/200。6×42−4×38=100で平均がbase+0.5。
        native_half[0] = static_cast<uint8_t>(base + 6);
        native_half[1] = static_cast<uint8_t>(base - 4);
        CHECK(native_fractional.Resize(native_half.data()).data_ptr<uint8_t>()[0] == base + base % 2);
    }

    // 小さい非整数比では、区間を整数格子へ拡大した独立な面積計算と照合する。
    std::vector<uint8_t> source(5 * 7);
    for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<uint8_t>((17 * i) % 256);
    for (int size = 1; size <= 5; ++size) {
        const GrayscaleResizer area(5, 7, size, anet::rl::env::atari::ResizeMode::PixelArea);
        const auto actual = area.Resize(source.data());
        const auto* pixels = actual.data_ptr<uint8_t>();
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                int numerator = 0;
                for (int sy = 0; sy < 5; ++sy) {
                    const int height = std::max(0, std::min((y + 1) * 5, (sy + 1) * size) - std::max(y * 5, sy * size));
                    for (int sx = 0; sx < 7; ++sx) {
                        const int width = std::max(0, std::min((x + 1) * 7, (sx + 1) * size) - std::max(x * 7, sx * size));
                        numerator += source[sy * 7 + sx] * height * width;
                    }
                }
                const int expected = numerator / 35 + ((numerator % 35) * 2 > 35);
                CAPTURE(size, y, x);
                CHECK(pixels[y * size + x] == expected);
            }
        }
    }

    // 定数保持が正規化を、入力範囲の保持が非負の重みを外から確かめる。
    std::vector<uint8_t> constant(210 * 160, 17);
    for (int size = 1; size <= 160; ++size) {
        CAPTURE(size);
        const GrayscaleResizer area(210, 160, size, anet::rl::env::atari::ResizeMode::PixelArea);
        const auto image = area.Resize(constant.data());
        CHECK(image.sizes().vec() == std::vector<int64_t>{1, size, size});
        CHECK(image.min().item<uint8_t>() == 17);
        CHECK(image.max().item<uint8_t>() == 17);
    }
    for (int size : {1, 84, 160}) {
        const GrayscaleResizer area(210, 160, size, anet::rl::env::atari::ResizeMode::PixelArea);
        for (size_t i = 0; i < constant.size(); ++i) constant[i] = i % 2 ? 203 : 17;
        const auto image = area.Resize(constant.data());
        CHECK(image.min().item<uint8_t>() >= 17);
        CHECK(image.max().item<uint8_t>() <= 203);
    }
    const GrayscaleResizer existing(210, 160, 161, anet::rl::env::atari::ResizeMode::AdaptiveAverage);
    CHECK(existing.Resize(constant.data()).sizes().vec() == std::vector<int64_t>{1, 161, 161});

    // 整数倍の箱平均は既存方式と一致し、入力は借用しても結果は独立して所有する。
    const std::vector<uint8_t> box{0, 1, 10, 11, 2, 2, 12, 12, 100, 101, 200, 201, 102, 103, 202, 204};
    const GrayscaleResizer area_box(4, 4, 2, anet::rl::env::atari::ResizeMode::PixelArea);
    const GrayscaleResizer existing_box(4, 4, 2, anet::rl::env::atari::ResizeMode::AdaptiveAverage);
    CHECK(torch::equal(area_box.Resize(box.data()), existing_box.Resize(box.data())));
    auto borrowed = std::vector<uint8_t>{7, 7, 7, 7};
    const auto owned = half.Resize(borrowed.data());
    std::fill(borrowed.begin(), borrowed.end(), 0);
    CHECK(owned.item<uint8_t>() == 7);
}

TEST_CASE("Atari Reset and Step apply resize mode without changing the emulator", "[atari][rfd0099][resize-env]")
{
    // 同じseedと行動を与え、公開RGBは一致したまま観測だけが方式で変わることを確認する。
    const auto rom = FindRom("qbert");
    REQUIRE(rom.has_value());
    anet::ConfigData data;
    data.Set("AtariEnv.game", "qbert");
    data.Set("AtariEnv.rom_dir", rom->parent_path().string());
    data.Set("AtariEnv.resize_mode", "pixel_area");
    data.Set("AtariEnv.frame_skip", 1);
    data.Set("AtariEnv.max_pool", false);
    data.Set("AtariEnv.noop_max", 30);
    data.Set("run.eval.[eval_panel].env.resize_mode", "adaptive_average");
    anet::rl::env::AtariEnvFactory factory;
    const auto area = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "rfd0099-area", 13);
    const auto panel = factory.CreateSingleEnv(data, torch::Device(torch::kCPU), "rfd0099-panel", 13,
        anet::rl::RunMode::Eval1, "run.eval.[eval_panel].env");
    CHECK(area->GetConfigData()->Get("AtariEnv.resize_mode") == "pixel_area");
    CHECK(panel->GetConfigData()->Get("run.eval.[eval_panel].env.resize_mode") == "adaptive_average");
    const auto rgb_equal = [&] {
        const auto a = area->GetTensor("rgb_frame");
        const auto b = panel->GetTensor("rgb_frame");
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        CHECK(torch::equal(*a, *b));
    };
    bool reset_differs = false;
    for (int repeat = 0; repeat < 4; ++repeat) {
        const auto a = area->Reset();
        const auto b = panel->Reset();
        rgb_equal();
        reset_differs |= !torch::equal(a->state.obs.Get(anet::rl::ObsKeys::kGrid).value(),
            b->state.obs.Get(anet::rl::ObsKeys::kGrid).value());
    }
    CHECK(reset_differs);
    bool step_differs = false;
    for (int step = 0; step < 32; ++step) {
        const auto a = area->Step(0);
        const auto b = panel->Step(0);
        rgb_equal();
        CHECK(a->next_state.done == b->next_state.done);
        CHECK(a->next_state.truncated == b->next_state.truncated);
        step_differs |= !torch::equal(a->next_state.obs.Get(anet::rl::ObsKeys::kGrid).value(),
            b->next_state.obs.Get(anet::rl::ObsKeys::kGrid).value());
        if (a->next_state.done || a->next_state.truncated) {
            area->Reset();
            panel->Reset();
        }
    }
    CHECK(step_differs);
}

TEST_CASE("Pixel area optimization preserves the fixed integer reference", "[.][rfd0099-perf-exact]")
{
    using anet::rl::env::atari::GrayscaleResizer;
    // 各サイズの参照と実装を再利用し、呼び出しを繰り返したときの作業領域も検査する。
    std::vector<PixelAreaReferenceResizer> reference;
    std::vector<GrayscaleResizer> actual;
    reference.reserve(160);
    actual.reserve(160);
    for (int size = 1; size <= 160; ++size) {
        reference.emplace_back(210, 160, size, "pixel_area");
        actual.emplace_back(210, 160, size, anet::rl::env::atari::ResizeMode::PixelArea);
    }
    int comparisons = 0;
    int64_t pixels = 0;
    const auto compare = [&](const uint8_t* input) {
        for (int size = 1; size <= 160; ++size) {
            CAPTURE(size);
            const auto expected = reference[size - 1].Resize(input);
            const auto output = actual[size - 1].Resize(input);
            REQUIRE(torch::equal(expected, output));
            ++comparisons;
            pixels += size * size;
        }
    };

    // 固定24枚はS=84だけでなく、対応する全160サイズで比較する。
    const auto path = std::filesystem::path(ANET_SOURCE_DIR) / kAtariFrameFixture;
    std::ifstream stream(path, std::ios::binary);
    REQUIRE(stream.good());
    const std::vector<uint8_t> frames(std::istreambuf_iterator<char>(stream), {});
    REQUIRE(frames.size() == 24 * 210 * 160);
    for (int image = 0; image < 24; ++image) {
        CAPTURE(image);
        compare(frames.data() + image * 210 * 160);
    }

    // 乱数1000枚とS=1..160の直積をすべて比較し、特定の縮小率だけの一致にしない。
    std::mt19937 random(20261024);
    std::vector<uint8_t> input(210 * 160);
    for (int image = 0; image < 1000; ++image) {
        CAPTURE(image);
        for (auto& pixel : input) pixel = static_cast<uint8_t>(random());
        compare(input.data());
    }
    // 定数・縦縞・横縞・市松模様も全サイズで確認する。
    for (int pattern = 0; pattern < 5; ++pattern) {
        CAPTURE(pattern);
        for (int y = 0; y < 210; ++y) {
            for (int x = 0; x < 160; ++x) {
                const bool high = pattern == 1 || (pattern == 2 && x % 2)
                    || (pattern == 3 && y % 2) || (pattern == 4 && (x + y) % 2);
                input[y * 160 + x] = high ? 255 : 0;
            }
        }
        compare(input.data());
    }
    // 32bitに収まらない任意寸法も、従来の64bit積算で維持する。
    const std::vector<uint8_t> large(3000 * 3000, 255);
    const PixelAreaReferenceResizer wide_reference(3000, 3000, 1, "pixel_area");
    const GrayscaleResizer wide_actual(3000, 3000, 1, anet::rl::env::atari::ResizeMode::PixelArea);
    REQUIRE(torch::equal(wide_reference.Resize(large.data()), wide_actual.Resize(large.data())));
    CHECK(wide_actual.Resize(large.data()).item<uint8_t>() == 255);
    std::cout << "RFD0099 exact equivalence comparisons=" << comparisons << " pixels=" << pixels
        << " mismatches=0 random_images=1000 sizes=1..160 wide_case=passed" << std::endl;
}

TEST_CASE("RFD0099 resize prototype timings", "[.][rfd0099-resize-probe]")
{
    // 同じ実行体の中で高速化前の参照・現在方式・既定を交互に測る。正式なEnv Step受入ではない。
    const auto path = std::filesystem::path(ANET_SOURCE_DIR) / kAtariFrameFixture;
    std::ifstream stream(path, std::ios::binary);
    REQUIRE(stream.good());
    const std::vector<uint8_t> frames(std::istreambuf_iterator<char>(stream), {});
    REQUIRE(frames.size() == 24 * 210 * 160);
    const PixelAreaReferenceResizer baseline(210, 160, 84, "pixel_area");
    const anet::rl::env::atari::GrayscaleResizer current(210, 160, 84, anet::rl::env::atari::ResizeMode::PixelArea);
    const anet::rl::env::atari::GrayscaleResizer adaptive(210, 160, 84, anet::rl::env::atari::ResizeMode::AdaptiveAverage);
    int checksum = 0;
    const auto time = [&](const auto& resizer, int count) {
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i) {
            const auto output = resizer.Resize(frames.data() + (i % 24) * 210 * 160);
            checksum += output.template data_ptr<uint8_t>()[i % (84 * 84)];
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / count;
    };
    time(baseline, 50);
    time(current, 50);
    time(adaptive, 50);
    std::array<std::vector<double>, 3> samples;
    const std::array<const char*, 3> names{"baseline", "current", "adaptive"};
    // 5巡で開始方式を回し、各方式2000回の平均を1試行として記録する。
    for (int round = 0; round < 5; ++round) {
        for (int offset = 0; offset < 3; ++offset) {
            const int variant = (round + offset) % 3;
            double elapsed = 0;
            if (variant == 0) elapsed = time(baseline, 2000);
            else if (variant == 1) elapsed = time(current, 2000);
            else elapsed = time(adaptive, 2000);
            CHECK(elapsed > 0);
            samples[variant].push_back(elapsed);
            std::cout << "RFD0099 resize probe round=" << round << " variant=" << names[variant]
                << " us=" << elapsed << std::endl;
        }
    }
    for (auto& values : samples) std::sort(values.begin(), values.end());
    std::cout << "RFD0099 resize probe median_baseline_us=" << samples[0][2]
        << " median_current_us=" << samples[1][2] << " median_adaptive_us=" << samples[2][2]
        << " speed_ratio=" << samples[0][2] / samples[1][2] << " checksum=" << checksum
        << " formal_env_acceptance=not_measured" << std::endl;
}
