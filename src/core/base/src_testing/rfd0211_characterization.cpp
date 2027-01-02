#include "anet/test/rfd0211_characterization.hpp"

#include <filesystem>
#include <fstream>
#include <wx/utils.h>

using namespace anet::test;

constexpr char kCaptureDirectoryEnv[] = "ANET_RFD0211_CAPTURE_DIR";
constexpr char kFixtureDirectory[] = "src/core/base/testdata/rfd0211";

std::uint64_t anet::test::HashBytes(std::span<const std::uint8_t> bytes)
{
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

// 型・形・deviceと値の全バイトを対象にする。盤面の各ステップは短い指紋で保存する。
anet::json anet::test::RecordTensor(const torch::Tensor& value)
{
    const auto bytes = value.detach().cpu().contiguous();
    const auto* data = static_cast<const std::uint8_t*>(bytes.const_data_ptr());
    const auto hash = HashBytes({ data, bytes.nbytes() });
    return {{"shape", value.sizes().vec()}, {"dtype", c10::toString(value.scalar_type())},
        {"device", value.device().str()}, {"hash", hash}};
}

void anet::test::CheckRecordedValues(const std::string& name, const anet::json& actual)
{
    // 基準値の採取は明示した作業ディレクトリに限り、通常のテストは固定した値を読む。
    wxString destination;
    if (wxGetEnv(kCaptureDirectoryEnv, &destination)) {
        const auto file = std::filesystem::path(destination.ToStdWstring()) / (name + ".json");
        REQUIRE_FALSE(std::filesystem::exists(file));
        std::ofstream stream(file, std::ios::binary);
        stream << actual.dump(2) << '\n';
        REQUIRE(stream.good());
        return;
    }
    const auto file = std::filesystem::path(kFixtureDirectory) / (name + ".json");
    std::ifstream stream(file);
    REQUIRE(stream.good());
    const auto expected = anet::json::parse(stream);
    REQUIRE(actual == expected);
}
