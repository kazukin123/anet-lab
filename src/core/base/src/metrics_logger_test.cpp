#include "anet/test/catch.hpp"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <wx/arrstr.h>
#include <wx/image.h>
#include <wx/init.h>
#include <wx/utils.h>
#include "anet/graphviz.hpp"
#include "anet/json_util.hpp"
#include "anet/metrics_logger.hpp"
#include "anet/test/util.hpp"
#include "metrics_logger_impl.hpp"

namespace {

// ======================================================
// 動画プロセス
// ======================================================

class ProbeVideoLoggerProcess final : public anet::detail::VideoLoggerProcess {
public:
    explicit ProbeVideoLoggerProcess(int& destruction_count)
        : destruction_count_(destruction_count) {}
    ~ProbeVideoLoggerProcess() override { ++destruction_count_; }
private:
    int& destruction_count_; ///< このテスト呼び出しが所有する破棄回数を借用する。
};


// ======================================================
// メトリクスの出力
// ======================================================

class NullBackend final : public anet::IBackend {
public:
    void Open(const std::filesystem::path&, const std::string&) override {}
    void WriteJsonl(const anet::json&) override {}
    void Flush() override {}
};

class LoggerSnapshotConfig final : public anet::Config {
public:
    int value = 1;
public:
    explicit LoggerSnapshotConfig(const anet::ConfigData& config_data)
        : Config(config_data, "LoggerSnapshot")
    {
        ANET_READ_CONFIG(config_data, value);
    }
};

std::string ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream ifs(path);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

bool ContainsText(const std::string& text, const std::string& pattern)
{
    return text.find(pattern) != std::string::npos;
}


// ======================================================
// JSONL 入出力エラー
// ======================================================

class FailingWriteBuffer final : public std::streambuf {
protected:
    std::streamsize xsputn(const char*, std::streamsize) override
    {
        return 0;
    }
    int_type overflow(int_type) override
    {
        return traits_type::eof();
    }
};

class FailingFlushBuffer final : public std::stringbuf {
protected:
    int sync() override
    {
        return -1;
    }
};

void LogFailure(const std::optional<anet::detail::JsonlIoFailure>& failure)
{
    if (failure) {
        anet::detail::LogJsonlIoFailure(*failure);
    }
}

} // namespace

constexpr char kMetricsJsonl[] = "metrics.jsonl";
constexpr char kDataField[] = "data";
constexpr char kTypeField[] = "type";
constexpr char kTagField[] = "tag";
constexpr char kJsonType[] = "json";

TEST_CASE("MetricsLogger preserves empty JSON objects in both records", "[rfd0214][metrics]")
{
    const auto root = std::filesystem::current_path() / "out/test-tmp/rfd0214-json";
    std::filesystem::remove_all(root);
    anet::MetricsLogger::Reset();
    anet::MetricsLoggerConfig config;
    config.run_name_tmpl = "json_types";
    anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(), config, root);
    const auto input = anet::json::parse(R"({"options":{},"list":[],"none":null,"x":1.23456789,"nested":[{}]})");
    auto expected = input;
    expected["x"] = 1.234568;
    CHECK(anet::round_numbers(anet::json::object()) == anet::json::object());
    CHECK(anet::round_numbers(input) == expected);
    auto logger = anet::MetricsLogger::Instance();
    constexpr char kTypesTag[] = "types";
    logger->Log(kTypesTag, input);
    logger->Flush();
    const auto directory = logger->GetRunDir();
    CHECK(anet::json::parse(ReadTextFile(directory / "json/types.json")).at(kDataField) == expected);
    int records = 0;
    std::istringstream master(ReadTextFile(directory / kMetricsJsonl));
    for (std::string line; std::getline(master, line);) {
        const auto row = anet::json::parse(line);
        if (row.at(kTypeField) == kJsonType && row.at(kTagField) == kTypesTag) {
            CHECK(row.at(kDataField) == expected);
            ++records;
        }
    }
    CHECK(records == 1);
    logger.reset();
    anet::MetricsLogger::Reset();
    std::filesystem::remove_all(root);
}

TEST_CASE("Auxiliary output failures warn once and leave the JSON master available", "[rfd0214][metrics]")
{
#ifdef _WIN32
    // テスト起動時の UTF-8 ロケールを一時的に切り替え、通常の Runner と同じ条件にする。
    struct RestoreCType {
        std::string previous = std::setlocale(LC_CTYPE, nullptr);
        ~RestoreCType() { std::setlocale(LC_CTYPE, previous.c_str()); }
    };
    const RestoreCType restore;
    REQUIRE(std::setlocale(LC_CTYPE, ".932") != nullptr);
#endif
    const auto root = std::filesystem::current_path() / "out/test-tmp/rfd0214-aux" / std::filesystem::path(u8"日本語");
    std::filesystem::remove_all(root);
    anet::MetricsLogger::Reset();
    anet::MetricsLoggerConfig config;
    config.run_name_tmpl = "auxiliary";
    anet::MetricsLogger::Init(std::make_unique<anet::JsonlBackend>(), config, root);
    auto logger = anet::MetricsLogger::Instance();
    const auto run = logger->GetRunDir();
    anet::ConfigData data;
    data.Set("LoggerSnapshot.value", 7);
    const LoggerSnapshotConfig snapshot(data);
    anet::graphviz::Tree graph("probe");
    anet::test::LogCaptureGuard logs;
    SECTION("the same tag shares a warning within a kind and keeps separate warnings across kinds") {
        constexpr char kSharedTag[] = "shared";
        for (const auto* name : {"json/shared.json", "json/shared_4.json", "config/shared.txt"}) {
            std::filesystem::create_directories(run / name);
        }
        logger->Log(kSharedTag, anet::json::object());
        logger->Log(kSharedTag, 4, anet::json::object());
        logger->Log(kSharedTag, data);
        logs.Flush();
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 2);
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {"Metrics JSON file write failed:", kSharedTag}));
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {"Metrics config file write failed:", kSharedTag}));
    }
    SECTION("a failed write is reported once including the path") {
        std::ostringstream stream;
        stream.setstate(std::ios::badbit);
        const auto path = run / "config/failed.txt";
        for (int attempt = 0; attempt < 2; ++attempt) {
            anet::detail::CheckAuxiliaryWrite(stream, path, "config", "failed");
        }
        logs.Flush();
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning,
            {"Metrics config file write failed: operation=write tag=failed path=", "日本語", "failed.txt", "The run continues."}));
    }
    SECTION("healthy paths do not warn") {
        constexpr char kHealthyTag[] = "healthy";
        logger->Log(kHealthyTag, anet::json::object());
        logger->Log(kHealthyTag, snapshot);
        logger->Log(kHealthyTag, data);
        logger->Log(kHealthyTag, 4, anet::json::object());
        logger->Log(kHealthyTag, graph);
        logger->Log(kHealthyTag, 4, graph);
        logs.Flush();
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 0);
    }
    SECTION("open failures are grouped by kind and tag") {
        constexpr char kPlainTag[] = "plain";
        constexpr char kSteppedTag[] = "stepped";
        for (const auto* name : {"json/plain.json", "json/stepped_4.json", "config/settings.txt",
                "config/raw.txt", "dot/graph.dot", "dot/history/history_0000000004.dot"}) {
            std::filesystem::create_directories(run / name);
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            logger->Log(kPlainTag, anet::json::object());
            logger->Log(kSteppedTag, 4, anet::json::object());
            logger->Log("settings", snapshot);
            logger->Log("raw", data);
            logger->Log("graph", graph);
            logger->Log("history", 4, graph);
        }
        logger->Flush();
        logs.Flush();
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 6);
        for (const auto* tag : {kPlainTag, kSteppedTag}) {
            CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {
                "Metrics JSON file write failed: operation=open tag=", tag, "path=", "日本語", "The record is still written to metrics.jsonl. The run continues."}));
        }
        for (const auto* warning : {"config file write failed: operation=open tag=settings",
                "config file write failed: operation=open tag=raw", "DOT file write failed: operation=open tag=graph",
                "DOT file write failed: operation=open tag=history"}) {
            CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, {warning, "path=", "日本語", "The run continues."}));
        }
        std::map<std::string, int> counts;
        std::istringstream master(ReadTextFile(run / kMetricsJsonl));
        for (std::string line; std::getline(master, line);) {
            const auto row = anet::json::parse(line);
            if (row.at(kTypeField) == kJsonType) ++counts[row.at(kTagField).get<std::string>()];
        }
        CHECK(counts[kPlainTag] == 2);
        CHECK(counts[kSteppedTag] == 2);
    }
    logger.reset();
    anet::MetricsLogger::Reset();
    std::filesystem::remove_all(root);
}

TEST_CASE("Jsonl writer logs the first stream I/O failure only", "[metrics][io]")
{
    const std::filesystem::path path = "test-run/metrics.jsonl";
    anet::test::LogCaptureGuard logs;
    bool error_reported = false;

    SECTION("healthy stream does not log an error")
    {
        std::ostringstream stream;

        const auto write_failure = anet::detail::WriteJsonlLine(
            stream, "{\"type\":\"scalar\"}\n", path, error_reported);
        const auto flush_failure = anet::detail::FlushJsonl(stream, path, error_reported);
        LogFailure(write_failure);
        LogFailure(flush_failure);
        logs.Flush();

        CHECK_FALSE(write_failure);
        CHECK_FALSE(flush_failure);
        CHECK(stream.good());
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Error) == 0);
    }

    SECTION("write failure logs once and leaves the stream failed")
    {
        FailingWriteBuffer buffer;
        std::ostream stream(&buffer);

        const auto first_failure = anet::detail::WriteJsonlLine(
            stream, "{\"type\":\"scalar\"}\n", path, error_reported);
        const auto suppressed_failure = anet::detail::FlushJsonl(stream, path, error_reported);
        LogFailure(first_failure);
        LogFailure(suppressed_failure);
        logs.Flush();

        REQUIRE(first_failure);
        CHECK_FALSE(suppressed_failure);
        CHECK(stream.fail());
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Error) == 1);
        CHECK(anet::test::HasRecordContaining(
            logs.Records(),
            wxLOG_Error,
            {
                "Metrics JSONL I/O failed",
                "operation=write",
                "metrics.jsonl",
                "fail=true",
                "bad=true",
                "The run is not stopped",
                "Check free disk space and filesystem health",
                "Further errors for this file are suppressed",
            }));
    }

    SECTION("flush failure logs once after a successful write")
    {
        FailingFlushBuffer buffer;
        std::ostream stream(&buffer);

        const auto write_failure = anet::detail::WriteJsonlLine(
            stream, "{\"type\":\"scalar\"}\n", path, error_reported);
        const auto first_failure = anet::detail::FlushJsonl(stream, path, error_reported);
        const auto suppressed_failure = anet::detail::FlushJsonl(stream, path, error_reported);
        LogFailure(write_failure);
        LogFailure(first_failure);
        LogFailure(suppressed_failure);
        logs.Flush();

        CHECK_FALSE(write_failure);
        REQUIRE(first_failure);
        CHECK_FALSE(suppressed_failure);
        CHECK(stream.fail());
        CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Error) == 1);
        CHECK(anet::test::HasRecordContaining(
            logs.Records(),
            wxLOG_Error,
            {
                "Metrics JSONL I/O failed",
                "operation=flush",
                "metrics.jsonl",
                "fail=true",
                "bad=true",
                "The run is not stopped",
                "Check free disk space and filesystem health",
                "Further errors for this file are suppressed",
            }));
    }
}

TEST_CASE("VideoLogger keeps a notified process alive until its owner deletes it", "[metrics][video][process]")
{
    int destruction_count = 0;
    auto process = std::make_unique<ProbeVideoLoggerProcess>(destruction_count);
    int exit_code = -1;
    bool has_exit_code = false;
    std::string stderr_text;

    // 終了通知が先でも、所有者が手放すまでは状態を読み出せる。
    process->OnTerminate(123, 7);
    CHECK(destruction_count == 0);
    REQUIRE(process->CopyTerminationState(123, &exit_code, &has_exit_code, &stderr_text));
    CHECK(has_exit_code);
    CHECK(exit_code == 7);
    REQUIRE(process->ReleaseOwnership());
    CHECK(destruction_count == 0);
    process.reset();
    CHECK(destruction_count == 1);
}

TEST_CASE("VideoLogger process deletes itself when notification follows ownership release", "[metrics][video][process]")
{
    int destruction_count = 0;
    auto owner = std::make_unique<ProbeVideoLoggerProcess>(destruction_count);

    // 通知前に所有者が手放した場合、通知を受けた側だけが破棄する。
    REQUIRE_FALSE(owner->ReleaseOwnership());
    CHECK(destruction_count == 0);
    auto* process = owner.release();
    process->OnTerminate(123, 0);
    CHECK(destruction_count == 1);
}

TEST_CASE("VideoLogger process rejects termination state for a different pid", "[metrics][video][process]")
{
    int destruction_count = 0;
    auto process = std::make_unique<ProbeVideoLoggerProcess>(destruction_count);
    int exit_code = -1;
    bool has_exit_code = false;
    std::string stderr_text;

    // 他のプロセスの通知として結果を誤認しない。
    CHECK_FALSE(process->CopyTerminationState(123, &exit_code, &has_exit_code, &stderr_text));
    process->OnTerminate(123, 7);
    CHECK_FALSE(process->CopyTerminationState(999, &exit_code, &has_exit_code, &stderr_text));
    CHECK(exit_code == -1);
    CHECK_FALSE(has_exit_code);
    REQUIRE(process->ReleaseOwnership());
    process.reset();
    CHECK(destruction_count == 1);
}

TEST_CASE("VideoLogger checks NVENC eligible video size", "[metrics][video]")
{
    CHECK_FALSE(anet::detail::IsNvencEligibleVideoSize(128, 128));
    CHECK(anet::detail::IsNvencEligibleVideoSize(160, 64));
    CHECK_FALSE(anet::detail::IsNvencEligibleVideoSize(159, 64));
    CHECK_FALSE(anet::detail::IsNvencEligibleVideoSize(160, 63));
    CHECK_FALSE(anet::detail::IsNvencEligibleVideoSize(161, 64));
}

TEST_CASE("VideoLogger resolves configured video codec", "[metrics][video]")
{
    auto small_auto = anet::detail::ResolveVideoCodec("auto", 128, 128, "small.mkv");
    CHECK(small_auto.codec == "libx264");
    CHECK(small_auto.requested_auto);
    CHECK_FALSE(small_auto.nvenc_eligible);

    auto large_auto = anet::detail::ResolveVideoCodec("auto", 512, 512, "large.mkv");
    CHECK(large_auto.codec == "h264_nvenc");
    CHECK(large_auto.requested_auto);
    CHECK(large_auto.nvenc_eligible);

    auto explicit_nvenc = anet::detail::ResolveVideoCodec("h264_nvenc", 160, 64, "nvenc.mkv");
    CHECK(explicit_nvenc.codec == "h264_nvenc");
    CHECK_FALSE(explicit_nvenc.requested_auto);
    CHECK(explicit_nvenc.nvenc_eligible);

    auto explicit_libx264 = anet::detail::ResolveVideoCodec("libx264", 128, 128, "cpu.mkv");
    CHECK(explicit_libx264.codec == "libx264");
    CHECK_FALSE(explicit_libx264.requested_auto);

    auto passthrough = anet::detail::ResolveVideoCodec("mjpeg", 128, 128, "mjpeg.mkv");
    CHECK(passthrough.codec == "mjpeg");
    CHECK_FALSE(passthrough.requested_auto);
}

TEST_CASE("Pinned auto video selection preserves explicit codec requests", "[metrics][video][rfd0117]")
{
    anet::test::LogCaptureGuard logs;
    anet::detail::VideoCodecSelection selection;
    selection.PinSoftwareFallback();
    CHECK(selection.Resolve("auto", 512, 512, "auto.mkv").codec == "libx264");
    CHECK(selection.Resolve("h264_nvenc", 512, 512, "explicit.mkv").codec == "h264_nvenc");
    CHECK(selection.Resolve("mjpeg", 128, 128, "explicit.mkv").codec == "mjpeg");
    CHECK_THROWS(selection.Resolve("h264_nvenc", 128, 128, "invalid.mkv"));
}

TEST_CASE("MetricsLogger reports unread codec keys for manually built settings", "[metrics][video][rfd0194][rfd0194_codec]")
{
    anet::MetricsLoggerConfig config;
    config.video_codec = "h264_nvenc";
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "rfd0194-manual-codec";
    anet::MetricsLogger logger(std::make_unique<NullBackend>(), config, root);
    try {
        logger.Log("small", 0, wxImage(128, 128));
        FAIL("Expected explicit h264_nvenc to reject an ineligible video size");
    } catch (const std::exception& e) {
        const std::string message = e.what();
        CHECK(ContainsText(message, "video_codec (not read from config)=h264_nvenc"));
        CHECK(ContainsText(message, "128x128"));
        CHECK(ContainsText(message, "160x64"));
        CHECK(ContainsText(message, "auto or libx264"));
        CHECK(ContainsText(message, "small.mkv"));
    }
}

TEST_CASE("MetricsLoggerConfig defaults video codec to auto", "[metrics][video]")
{
    const anet::MetricsLoggerConfig config;
    CHECK(config.video_codec == "auto");
}

TEST_CASE("VideoLogger writes large frames in chunks", "[metrics][video]")
{
    constexpr char kTag[] = "large_frame";
    const auto case_id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        ("anet-core-video-large-frame-test-" + std::to_string(case_id));
    std::filesystem::create_directories(root);

    wxImage image(512, 512);
    unsigned char* data = image.GetData();
    REQUIRE(data != nullptr);
    for (int y = 0; y < image.GetHeight(); ++y) {
        for (int x = 0; x < image.GetWidth(); ++x) {
            const int index = (y * image.GetWidth() + x) * 3;
            data[index + 0] = static_cast<unsigned char>(x % 256);
            data[index + 1] = static_cast<unsigned char>(y % 256);
            data[index + 2] = static_cast<unsigned char>((x + y) % 256);
        }
    }

    {
        const auto video_path = root / (std::string(kTag) + ".mkv");
        anet::detail::VideoCodecSelection selection;
        anet::VideoLogger logger(video_path.string(), image.GetWidth(), image.GetHeight(), selection, "libx264", 15);
        logger.WriteFrame(image, kTag);
        logger.WriteFrame(image, kTag);
    }

    std::error_code cleanup_error;
    std::filesystem::remove_all(root, cleanup_error);
}

TEST_CASE("MetricsLogger drops mismatched video frames and warns once per tag", "[metrics][video][frame_size]")
{
    const auto case_id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        ("anet-core-video-frame-size-test-" + std::to_string(case_id));
    constexpr int kVideoSize = 512;
    constexpr int kSmallerSize = 256;
    constexpr char kSmallerTag[] = "smaller_frame";
    constexpr char kInvalidTag[] = "invalid_frame";
    constexpr char kRunName[] = "frame_size";
    const wxImage full(kVideoSize, kVideoSize);
    const wxImage smaller(kSmallerSize, kSmallerSize);

    anet::test::LogCaptureGuard logs;
    anet::log::ResetNotifications();
    {
        anet::MetricsLoggerConfig config;
        config.run_name_tmpl = kRunName;
        config.video_codec = "libx264";
        anet::MetricsLogger logger(std::make_unique<NullBackend>(), config, root);
        logger.Log(kSmallerTag, 0, full);
        logger.Log(kSmallerTag, 1, smaller);
        logger.Log(kSmallerTag, 2, smaller);
        logger.Log(kSmallerTag, 3, full);
        logger.Log(kInvalidTag, 0, full);
        logger.Log(kInvalidTag, 1, wxImage());
        logger.Log(kInvalidTag, 2, wxImage());
    }
    logs.Flush();
    const auto check_warning = [&](const char* tag, const char* actual_size) {
        const auto matches = [&](const auto& record) {
            return record.level == wxLOG_Warning && ContainsText(record.message, tag);
        };
        CHECK(std::ranges::count_if(logs.Records(), matches) == 1);
        CHECK(std::ranges::any_of(logs.Records(), [&](const auto& record) {
            return matches(record) && ContainsText(record.message, "512x512")
                && ContainsText(record.message, actual_size);
        }));
    };
    check_warning(kSmallerTag, "256x256");
    check_warning(kInvalidTag, "0x0");

    // 同期 wxExecute に必要な wx の初期化中は、テストのログの破棄を防ぐため退避する。
    struct RestoreWxLogTarget {
        wxLog* previous = wxLog::SetActiveTarget(nullptr); ///< LogCaptureGuard が所有するログを借用する。
        ~RestoreWxLogTarget() { delete wxLog::SetActiveTarget(previous); }
    } restore_log;
    const wxInitializer wx;
    REQUIRE(wx.IsOk());

    const auto check_recorded_frames = [&](const char* tag, int expected) {
        const auto path = root / "runs" / kRunName / "videos" / (std::string(tag) + ".mkv");
        const auto command = wxString::Format(
            "ffmpeg -hide_banner -loglevel error -i \"%s\" -f framecrc -", wxString(path.wstring()));
        // ロガーが stdin を閉じたあと、ffmpeg が最後のフレームを書き終えるのを待つ。
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        int frames = 0;
        long exit_code = -1;
        do {
            wxArrayString output, errors;
            exit_code = wxExecute(command, output, errors);
            frames = static_cast<int>(std::count_if(output.begin(), output.end(),
                [](const wxString& line) { return line.StartsWith("0,"); }));
            if (exit_code == 0 && frames >= expected) break;
            wxMilliSleep(25);
        } while (std::chrono::steady_clock::now() < deadline);
        CAPTURE(tag);
        CHECK(exit_code == 0);
        CHECK(frames == expected);
    };
    check_recorded_frames(kSmallerTag, 2);
    check_recorded_frames(kInvalidTag, 1);

    std::error_code cleanup_error;
    std::filesystem::remove_all(root, cleanup_error);
}

TEST_CASE("MetricsLogger pins auto video fallback only for the current Run", "[.rfd0117_video_fallback]")
{
    constexpr char kTraceEnvironment[] = "RFD0117_FFMPEG_TRACE";
    constexpr char kOutputEnvironment[] = "RFD0117_VIDEO_TEST_ROOT";
    wxString trace_path;
    wxString root_path;
    REQUIRE(wxGetEnv(kTraceEnvironment, &trace_path));
    REQUIRE(wxGetEnv(kOutputEnvironment, &root_path));
    wxImage small(128, 128);
    small.SetRGB(wxRect(0, 0, 128, 128), 0, 0, 0);
    wxImage large(512, 512);
    large.SetRGB(wxRect(0, 0, 512, 512), 0, 0, 0);
    for (int run = 0; run < 2; ++run) {
        anet::test::LogCaptureGuard logs;
        anet::log::ResetNotifications();
        {
            anet::MetricsLoggerConfig config;
            config.run_name_tmpl = "video_fallback_" + std::to_string(run);
            anet::MetricsLogger logger(std::make_unique<NullBackend>(), config, root_path.ToStdString(wxConvUTF8));
            if (run == 0) logger.Log("small", 0, small);
            logger.Log("large_first", 0, large);
            if (run == 0) logger.Log("large_second", 0, large);
        }
        logs.Flush();
        CHECK(std::ranges::count_if(logs.Records(), [](const auto& record) {
            return record.level == wxLOG_Warning
                && record.message.find("Retrying with libx264") != std::string::npos;
        }) == 1);
    }
    CHECK(ReadTextFile(trace_path.ToStdString(wxConvUTF8)) ==
        "libx264\nh264_nvenc\nlibx264\nlibx264\nh264_nvenc\nlibx264\n");
}

TEST_CASE("MetricsLogger writes ConfigData text file", "[metrics][config][rfd0210]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "anet-core-config-data-test";
    std::filesystem::remove_all(root);

    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<NullBackend>();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "config_data_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, root);

    anet::ConfigData config_data;
    config_data.Set("app.run_name", "run_{t}");
    config_data.Set("run.train.num_envs", "8");
    config_data.Set("StubAgent.batch_size", "128");
    anet::MetricsLogger::Instance()->Log("config_data", config_data);
    const auto filename = anet::MetricsLogger::ConfigDumpFileName("env.a/b:c");
    CHECK(filename == "env.a-b-c.txt");
    anet::MetricsLogger::Instance()->Log("env.a/b:c", config_data);
    CHECK(ReadTextFile(root / "runs" / "config_data_test" / "config" / filename) == config_data.ToPropertiesString());

    const auto config_path = root / "runs" / "config_data_test" / "config" / "config_data.txt";
    REQUIRE(std::filesystem::exists(config_path));
    CHECK(ReadTextFile(config_path) ==
        "app.run_name = run_{t}\n"
        "run.train.num_envs = 8\n"
        "StubAgent.batch_size = 128\n");

    anet::MetricsLogger::Reset();
    std::filesystem::remove_all(root);
}

TEST_CASE("MetricsLogger writes config resolution as JSON metadata", "[metrics][config]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "anet-core-config-resolution-test";
    std::filesystem::remove_all(root);

    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<anet::JsonlBackend>();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "config_resolution_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, root);

    const anet::json resolution = {
        { "schema_version", 1 },
        { "selections", anet::json::array() },
        { "references", anet::json::array() },
    };
    anet::MetricsLogger::Instance()->Log("config_resolution", resolution);
    anet::MetricsLogger::Instance()->Flush();

    const auto run_dir = root / "runs" / "config_resolution_test";
    const auto artifact_path = run_dir / "json" / "config_resolution.json";
    REQUIRE(std::filesystem::exists(artifact_path));
    const auto artifact = anet::json::parse(ReadTextFile(artifact_path));
    CHECK(artifact["type"] == "json");
    CHECK(artifact["tag"] == "config_resolution");
    CHECK(artifact["data"] == resolution);

    anet::json metrics_record;
    int resolution_record_count = 0;
    std::istringstream metrics_stream(ReadTextFile(run_dir / "metrics.jsonl"));
    for (std::string line; std::getline(metrics_stream, line);) {
        const auto record = anet::json::parse(line);
        if (record.value("tag", std::string()) == "config_resolution") {
            metrics_record = record;
            ++resolution_record_count;
        }
    }
    REQUIRE(resolution_record_count == 1);
    CHECK(metrics_record["type"] == "json");
    CHECK(metrics_record["tag"] == "config_resolution");
    CHECK(metrics_record["data"] == resolution);
    CHECK(metrics_record.contains("timestamp"));
    CHECK_FALSE(std::filesystem::exists(run_dir / "config" / "config_resolution.json"));

    anet::MetricsLogger::Reset();
    std::filesystem::remove_all(root);
}

TEST_CASE("MetricsLogger writes individual Config files without run-root config.txt", "[metrics][config]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "anet-core-individual-config-test";
    std::filesystem::remove_all(root);

    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<NullBackend>();
    anet::MetricsLoggerConfig logger_config;
    logger_config.run_name_tmpl = "individual_config_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, root);

    anet::ConfigData config_data;
    config_data.Set("LoggerSnapshot.value", 7);
    const LoggerSnapshotConfig snapshot_config(config_data);
    anet::MetricsLogger::Instance()->Log("logger_settings", snapshot_config);

    const auto run_dir = root / "runs" / "individual_config_test";
    CHECK(std::filesystem::exists(run_dir / "config" / "logger_settings.txt"));
    CHECK_FALSE(std::filesystem::exists(run_dir / "config.txt"));

    anet::MetricsLogger::Reset();
    std::filesystem::remove_all(root);
}

TEST_CASE("MetricsLogger uses configured runs directory", "[metrics][config]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "anet-core-custom-runs-dir-test";
    std::filesystem::remove_all(root);

    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<anet::JsonlBackend>();
    anet::MetricsLoggerConfig logger_config;
    logger_config.runs_dir = "custom-runs";
    logger_config.run_name_tmpl = "custom_runs_dir_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, root);

    const auto run_dir = root / "custom-runs" / "custom_runs_dir_test";
    CHECK(anet::MetricsLogger::Instance()->GetRunDir() == run_dir);
    CHECK(std::filesystem::exists(run_dir / "metrics.jsonl"));

    anet::MetricsLogger::Instance()->LogScalar("test/value", 7, 1.25);
    anet::MetricsLogger::Instance()->Flush();

    anet::MetricsLogger::Reset();
    CHECK(ContainsText(ReadTextFile(run_dir / "metrics.jsonl"), "\"tag\":\"test/value\""));
    std::filesystem::remove_all(root);
}

TEST_CASE("MetricsLogger uses UTF-8 absolute runs directory", "[metrics][config][utf8]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "anet-core-utf8-absolute-runs-dir-test";
    const auto runs_dir = root / std::filesystem::path(u8"日本語 workspace") / "runs";
    std::filesystem::remove_all(root);

    anet::MetricsLogger::Reset();
    auto backend = std::make_unique<anet::JsonlBackend>();
    anet::MetricsLoggerConfig logger_config;
    const auto runs_dir_utf8 = runs_dir.u8string();
    logger_config.runs_dir.assign(
        reinterpret_cast<const char*>(runs_dir_utf8.data()), runs_dir_utf8.size());
    logger_config.run_name_tmpl = "utf8_absolute_runs_dir_test";
    anet::MetricsLogger::Init(std::move(backend), logger_config, root / "ignored-root");

    const auto run_dir = runs_dir / "utf8_absolute_runs_dir_test";
    CHECK(anet::MetricsLogger::Instance()->GetRunDir() == run_dir);
    CHECK(std::filesystem::exists(run_dir / "metrics.jsonl"));

    anet::MetricsLogger::Instance()->LogScalar("test/value", 9, 2.5);
    anet::MetricsLogger::Instance()->Flush();

    anet::MetricsLogger::Reset();
    CHECK(ContainsText(ReadTextFile(run_dir / "metrics.jsonl"), "\"tag\":\"test/value\""));
    std::filesystem::remove_all(root);
}
