#include "anet/test/catch.hpp"

#include "anet/app_util.hpp"
#include "app_util_impl.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <wx/cmdline.h>

#include "anet/test/util.hpp"

static void WriteWorkspaceTestFile(const std::filesystem::path& path, const std::string& text)
{
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

static std::string ReadWorkspaceTestFile(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    return { std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>() };
}

static std::string WorkspaceTestPathToUtf8(const std::filesystem::path& path)
{
    const auto text = path.u8string();
    return { reinterpret_cast<const char*>(text.data()), text.size() };
}

TEST_CASE("app_util exposes executable-based config directory", "[app_util]")
{
    const auto exe_path = anet::GetExecutablePath();

    CHECK_FALSE(exe_path.empty());
    CHECK(anet::GetExecutableDir() == exe_path.parent_path());
    CHECK(anet::GetExecutableConfigDir() == anet::GetExecutableRootDir() / "config");
}

TEST_CASE("app_util resolves portable and user app-data directories", "[app_util]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "app-util-data-dir-test";
    std::filesystem::remove_all(root);
    const auto data_root = root / "data";
    const auto user_root = root / "user";

    SECTION("existing portable appdata wins")
    {
        std::filesystem::create_directories(data_root / "appdata");
        CHECK(anet::internal::ResolveAppDataDir(data_root, user_root) == data_root / "appdata");
        CHECK_FALSE(std::filesystem::exists(user_root));
    }

    SECTION("user mode creates the application directory")
    {
        const auto expected = user_root / "anet-lab" / "runner";
        CHECK(anet::internal::ResolveAppDataDir(data_root, user_root) == expected);
        CHECK(std::filesystem::is_directory(expected));
    }

    SECTION("missing user root fails when portable mode is unavailable")
    {
        CHECK_THROWS_WITH(
            anet::internal::ResolveAppDataDir(data_root, std::nullopt),
            Catch::Matchers::ContainsSubstring("user configuration directory is unavailable"));
    }

    std::filesystem::remove_all(root);
}

TEST_CASE("Relative workspace resolution only reads the data root", "[workspace]")
{
    const auto root = std::filesystem::current_path() / "out/test-tmp/legacy-workspace-test";
    std::filesystem::remove_all(root);
    const auto old_workspace = root / "apps" / "runner" / "workspaces" / "legacy";
    WriteWorkspaceTestFile(old_workspace / "config" / "_main.txt", "# test\n");

    const auto data_root = root / "data";
    const auto config_dir = root / "apps" / "runner" / "config";
    WriteWorkspaceTestFile(config_dir / "_workspace_template.txt", "# template\n");
    const anet::WorkspaceService service(data_root, config_dir, data_root / "appdata");
    CHECK(service.ScanLocalWorkspaces().empty());
    CHECK_FALSE(service.IsResolvable("legacy"));
    CHECK_THROWS(service.Resolve("legacy", false));
    CHECK_FALSE(std::filesystem::exists(data_root));
    CHECK(service.Resolve("legacy", true).root == data_root / "workspaces" / "legacy");
    CHECK_FALSE(std::filesystem::exists(old_workspace / "runs"));
}

TEST_CASE("WorkspaceService trims creates and resolves a local workspace", "[workspace]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "app-util-workspace-resolve-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "$include <DropMerge.txt>\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    const auto workspace = service.Resolve("  trial  ", true);

    CHECK(workspace.input == "trial");
    CHECK(workspace.root == std::filesystem::absolute(root / "data" / "workspaces" / "trial"));
    CHECK(workspace.runs_config_value == (std::filesystem::path("workspaces") / "trial" / "runs").string());
    CHECK(std::filesystem::is_regular_file(workspace.config_file));
    CHECK(std::filesystem::is_directory(workspace.runs_dir));
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService validates new workspace names without side effects", "[workspace][validation]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-name-validation-test";
    std::filesystem::remove_all(root);
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    // 新規名として許可する単一の相対名は、検証だけでは filesystem を変更しない。
    const auto utf8_name = WorkspaceTestPathToUtf8(std::filesystem::path(u8"実験 workspace"));
    for (const auto& input : { std::string("trial"), std::string("  trial  "), utf8_name }) {
        CHECK_FALSE(service.GetNewWorkspaceNameError(input).has_value());
    }

    // workspace path の禁止形式と、新規作成で許可しない path 形式を同じ境界で拒否する。
    for (const auto& input : {
        std::string(""),
        std::string("   "),
        std::string("bad#name"),
        std::string("bad//name"),
        std::string("bad;"),
        std::string(R"(\\server\share)"),
        std::string(R"(//server/share)"),
        std::string("nested/name"),
        std::string(R"(nested\name)"),
        std::string("."),
        std::string(".."),
        std::string("C:relative"),
        WorkspaceTestPathToUtf8(std::filesystem::absolute(root / "missing")),
    }) {
        CHECK(service.GetNewWorkspaceNameError(input).has_value());
    }
    CHECK_FALSE(std::filesystem::exists(root));
}

TEST_CASE("WorkspaceService validates path and creation boundaries", "[workspace]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "app-util-workspace-validation-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "env.class_id = DropMerge\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    for (const auto& input : {
        "",
        "bad#name",
        "bad//name",
        "bad;",
        R"(\\server\share)",
        R"(//server/share)",
        R"(\/server\share)",
        R"(/\server/share)",
        "nested/name",
        R"(nested\name)",
        "C:relative",
    }) {
        CHECK_THROWS(service.Resolve(input, true));
    }
    CHECK_FALSE(std::filesystem::exists(root / "data" / "workspaces" / "nested"));
    CHECK_THROWS(service.Resolve((root / "absolute-missing").string(), true));

    std::filesystem::remove_all(root);
}

TEST_CASE("Workspace availability checks do not create the runs directory", "[workspace][availability]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-availability-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "data" / "workspaces" / "existing" / "config" / "_main.txt", "# test\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    CHECK(service.IsResolvable("existing"));
    CHECK_FALSE(std::filesystem::exists(root / "data" / "workspaces" / "existing" / "runs"));
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService initializes an existing archived local workspace", "[workspace][archive]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-archive-init-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "env.class_id = DropMerge\n");
    const auto workspace_root = root / "data" / "workspaces" / "archive";
    WriteWorkspaceTestFile(workspace_root / "runs" / "old_run" / "artifact.txt", "preserve\n");
    WriteWorkspaceTestFile(workspace_root / "config" / "notes.txt", "preserve config note\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    REQUIRE(service.ScanLocalWorkspaces() == std::vector<std::string>{ "archive" });
    CHECK(service.IsResolvable("archive"));
    CHECK_FALSE(std::filesystem::exists(workspace_root / "config" / "_main.txt"));

    const auto workspace = service.Resolve("archive", true);

    CHECK(workspace.root == std::filesystem::absolute(workspace_root));
    CHECK(ReadWorkspaceTestFile(workspace.config_file) == "env.class_id = DropMerge\n");
    CHECK(ReadWorkspaceTestFile(workspace_root / "runs" / "old_run" / "artifact.txt") == "preserve\n");
    CHECK(ReadWorkspaceTestFile(workspace_root / "config" / "notes.txt") == "preserve config note\n");
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService scans every local workspace directory", "[workspace][archive]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-scan-all-test";
    std::filesystem::remove_all(root);
    const auto workspaces_root = root / "data" / "workspaces";
    WriteWorkspaceTestFile(workspaces_root / "complete" / "config" / "_main.txt", "# complete\n");
    WriteWorkspaceTestFile(workspaces_root / "archive" / "runs" / "old_run" / "metrics.jsonl", "{}\n");
    std::filesystem::create_directories(workspaces_root / "empty");
    WriteWorkspaceTestFile(workspaces_root / "note.txt", "not a workspace directory\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    CHECK(service.ScanLocalWorkspaces()
        == std::vector<std::string>{ "archive", "complete", "empty" });
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService initializes an existing absolute workspace", "[workspace][archive][utf8]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-absolute-init-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "env.class_id = DropMerge\n");
    const auto workspace_root = root / std::filesystem::path(u8"過去 workspace");
    WriteWorkspaceTestFile(workspace_root / "archive.txt", "preserve\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");
    const auto input = WorkspaceTestPathToUtf8(std::filesystem::absolute(workspace_root));

    CHECK(service.IsResolvable(input));
    CHECK_FALSE(std::filesystem::exists(workspace_root / "config" / "_main.txt"));
    CHECK_FALSE(std::filesystem::exists(workspace_root / "runs"));

    const auto workspace = service.Resolve(input, true);

    CHECK(workspace.root == std::filesystem::absolute(workspace_root));
    CHECK(ReadWorkspaceTestFile(workspace.config_file) == "env.class_id = DropMerge\n");
    CHECK(ReadWorkspaceTestFile(workspace_root / "archive.txt") == "preserve\n");
    CHECK(std::filesystem::is_directory(workspace.runs_dir));
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService preserves an existing workspace config", "[workspace][archive]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-existing-config-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "template.value = new\n");
    const auto workspace_root = root / "data" / "workspaces" / "configured";
    WriteWorkspaceTestFile(workspace_root / "config" / "_main.txt", "workspace.value = existing\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    const auto workspace = service.Resolve("configured", true);

    CHECK(ReadWorkspaceTestFile(workspace.config_file) == "workspace.value = existing\n");
    CHECK(std::filesystem::is_directory(workspace.runs_dir));
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService rejects unsafe archive initialization without side effects", "[workspace][archive]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-archive-init-failure-test";
    std::filesystem::remove_all(root);
    const auto workspace_root = root / "data" / "workspaces" / "archive";
    std::filesystem::create_directories(workspace_root);
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    SECTION("creation is disabled")
    {
        WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "env.class_id = DropMerge\n");

        CHECK_THROWS(service.Resolve("archive", false));
        CHECK_FALSE(std::filesystem::exists(workspace_root / "config"));
        CHECK_FALSE(std::filesystem::exists(workspace_root / "runs"));
    }

    SECTION("template is missing")
    {
        CHECK_FALSE(service.IsResolvable("archive"));
        CHECK_THROWS(service.Resolve("archive", true));
        CHECK_FALSE(std::filesystem::exists(workspace_root / "config"));
        CHECK_FALSE(std::filesystem::exists(workspace_root / "runs"));
    }

    SECTION("config path has an invalid type")
    {
        WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "env.class_id = DropMerge\n");
        std::filesystem::create_directories(workspace_root / "config" / "_main.txt");

        CHECK_FALSE(service.IsResolvable("archive"));
        CHECK_THROWS(service.Resolve("archive", true));
        CHECK_FALSE(std::filesystem::exists(workspace_root / "runs"));
    }

    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService persists MRU and last workspace", "[workspace]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" / "app-util-workspace-state-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "runner" / "config" / "_workspace_template.txt", "env.class_id = DropMerge\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    for (int i = 0; i < 12; ++i) {
        service.RecordHistory("workspace " + std::to_string(i));
    }
    service.RecordHistory("workspace 5");
    const auto history = service.LoadHistory();
    REQUIRE(history.size() == 10);
    CHECK(history.front() == "workspace 5");
    CHECK(std::count(history.begin(), history.end(), "workspace 5") == 1);

    const auto workspace = service.Resolve("current", true);
    service.SaveLastWorkspace(workspace);
    std::string saved;
    {
        std::ifstream ifs(root / "appdata" / "last_workspace.txt");
        std::getline(ifs, saved);
    }
    CHECK(std::filesystem::path(saved) == workspace.root);
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService preserves UTF-8 absolute paths in config history and launcher state", "[workspace][utf8]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        std::filesystem::path(u8"app-util-workspace-日本語-test");
    std::filesystem::remove_all(root);
    const auto workspace_root = root / std::filesystem::path(u8"外部 workspace");
    WriteWorkspaceTestFile(workspace_root / "config" / "_main.txt", "workspace.value = valid\n");
    std::filesystem::create_directories(workspace_root / "runs");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    const auto input = WorkspaceTestPathToUtf8(workspace_root);
    const auto workspace = service.Resolve(input, false);
    service.RecordHistory(input);
    service.SaveLastWorkspace(workspace);

    CHECK(workspace.root == std::filesystem::absolute(workspace_root));
    CHECK(workspace.runs_config_value == WorkspaceTestPathToUtf8(std::filesystem::absolute(workspace_root / "runs")));
    CHECK(service.LoadHistory() == std::vector<std::string>{ input });
    std::string saved;
    {
        std::ifstream ifs(root / "appdata" / "last_workspace.txt", std::ios::binary);
        saved.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }
    CHECK(saved == WorkspaceTestPathToUtf8(std::filesystem::absolute(workspace_root)));
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService skips malformed history entries without discarding valid entries", "[workspace][history]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-invalid-history-test";
    std::filesystem::remove_all(root);
    WriteWorkspaceTestFile(root / "appdata" / "history.txt",
        "workspace.history.0 = ;\n"
        "workspace.history.1 = valid\n"
        "workspace.history.2 = \\\\server\\share\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");

    anet::test::LogCaptureGuard logs;
    std::vector<std::string> history;
    CHECK_NOTHROW(history = service.LoadHistory());
    CHECK(history == std::vector<std::string>{ "valid" });
    CHECK(service.LoadHistory() == history);
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 2);
    for (const auto* key : {"workspace.history.0", "workspace.history.2"}) {
        CHECK(std::count_if(logs.Records().begin(), logs.Records().end(), [&](const auto& record) {
            return record.level == wxLOG_Warning && record.message.find(key) != std::string::npos;
        }) == 1);
    }
    std::filesystem::remove_all(root);
}

TEST_CASE("WorkspaceService reports an unreadable history once per path", "[workspace][history][rfd0117]")
{
    const auto root = std::filesystem::current_path() / "out/test-tmp/rfd0117-history-read";
    WriteWorkspaceTestFile(root / "appdata/history.txt", "$include <missing-history.txt>\n");
    anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");
    anet::test::LogCaptureGuard logs;
    CHECK(service.LoadHistory().empty());
    CHECK(service.LoadHistory().empty());
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning,
        {"Workspace history could not be read", "history.txt"}));
    std::filesystem::remove_all(root);
}

TEST_CASE("Unavailable last workspace can fall back through isolated public workspace operations", "[workspace][rfd0117]")
{
    // RunnerAppの起動分岐が使う同じ公開部品を、実workspaceから隔離して確認する。
    const auto root = std::filesystem::current_path() / "out/test-tmp/rfd0117-workspace-fallback";
    WriteWorkspaceTestFile(root / "runner/config/_workspace_template.txt", "env.class_id = CartPoleEnv\n");
    WriteWorkspaceTestFile(root / "appdata/history.txt", "workspace.history.0 = missing-workspace\n");
    const anet::WorkspaceService service(root / "data", root / "runner" / "config", root / "appdata");
    const auto history = service.LoadHistory();
    REQUIRE(history.size() == 1);
    CHECK_THROWS(service.Resolve(history.front(), false));
    const auto fallback = service.Resolve("_default", true);
    CHECK(fallback.input == "_default");
    CHECK(std::filesystem::is_regular_file(fallback.config_file));
    std::filesystem::remove_all(root);
}

#ifdef _WIN32
TEST_CASE("Standard stream redirection warns with the UTF-8 path", "[rfd0214][workspace]")
{
    const auto root = std::filesystem::current_path() / "out/test-tmp" / u8"rfd0214-日本語";
    std::filesystem::create_directories(root / "stdout.log");
    std::filesystem::create_directories(root / "stderr.log");
    anet::test::LogCaptureGuard logs;
    for (int attempt = 0; attempt < 2; ++attempt) {
        anet::StandardStreamLogger logger;
        logger.Start(root);
        logger.LogStatus();
        logger.Stop();
    }
    logs.Flush();
    REQUIRE(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 2);
    for (const auto* stream : {"stdout", "stderr"}) {
        CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning,
            {std::string("Failed to redirect ") + stream + " to ", "日本語", std::string(stream) + ".log"}));
    }
    std::filesystem::remove_all(root);
}

TEST_CASE("Standard stream redirection failures warn once per path", "[workspace][rfd0117][stream_failure]")
{
    // 通常ファイルの代わりに同名directoryを置き、標準ハンドルを変更する前に失敗させる。
    const auto root = std::filesystem::current_path() / "out/test-tmp/rfd0117-stream-failure";
    std::filesystem::create_directories(root / "stdout.log");
    std::filesystem::create_directories(root / "stderr.log");
    anet::test::LogCaptureGuard logs;
    for (int attempt = 0; attempt < 2; ++attempt) {
        anet::StandardStreamLogger logger;
        CHECK_NOTHROW(logger.Start(root));
        logger.LogStatus();
        logger.Stop();
    }
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 2);
    for (const auto* stream : {"stdout", "stderr"}) {
        CHECK(std::count_if(logs.Records().begin(), logs.Records().end(), [&](const auto& record) {
            return record.level == wxLOG_Warning
                && record.message.find(std::string("Failed to redirect ") + stream + " to ") != std::string::npos;
        }) == 1);
    }
    std::filesystem::remove_all(root);
}
#endif

TEST_CASE("Workspace config enforces derived runs directory after AutoMerge", "[workspace]")
{
    anet::WorkspacePaths workspace{
        .input = "trial",
        .root = "trial",
        .config_file = "trial/config/_main.txt",
        .runs_dir = "trial/runs",
        .runs_config_value = R"(workspaces\trial\runs)",
    };
    anet::ConfigData config_data;
    config_data.Set("app.runs_dir", workspace.runs_config_value);
    CHECK_NOTHROW(anet::ValidateWorkspaceRunsDir(config_data, workspace));

    config_data.Set("app.runs_dir", "other-runs");
    CHECK_THROWS_WITH(
        anet::ValidateWorkspaceRunsDir(config_data, workspace),
        Catch::Matchers::ContainsSubstring("Workspace config changed app.runs_dir"));
}

TEST_CASE("Workspace config preserves injected runs directory through selection", "[workspace]")
{
    const auto root = std::filesystem::current_path() / "out" / "test-tmp" /
        "app-util-workspace-runs-invariant-test";
    std::filesystem::remove_all(root);
    const auto common_dir = root / "data" / "config";
    const auto workspace_root = root / "data" / "workspaces" / "trial";
    const auto workspace_config = workspace_root / "config" / "_main.txt";
    WriteWorkspaceTestFile(common_dir / "_main.txt", "app.runs_dir = legacy-runs\n");
    WriteWorkspaceTestFile(workspace_config, "workspace.value = valid\n");
    std::filesystem::create_directories(workspace_root / "runs");

    const anet::WorkspacePaths workspace{
        .input = "trial",
        .root = std::filesystem::absolute(workspace_root),
        .config_file = std::filesystem::absolute(workspace_config),
        .runs_dir = std::filesystem::absolute(workspace_root / "runs"),
        .runs_config_value = (std::filesystem::path("workspaces") / "trial" / "runs").string(),
    };

    CHECK_NOTHROW(anet::CreateWorkspaceConfigManager(workspace, common_dir, nullptr));

    WriteWorkspaceTestFile(workspace_config, "app.runs_dir = direct-override\n");
    CHECK_THROWS(anet::CreateWorkspaceConfigManager(workspace, common_dir, nullptr));

    WriteWorkspaceTestFile(workspace_config,
        "app.$ = app.online\n"
        "app.online.runs_dir = indirect-override\n");
    // ベースからの値は注入済みの個別指定に勝たず、最終出力先を変えない。
    const auto indirect = anet::CreateWorkspaceConfigManager(workspace, common_dir, nullptr);
    CHECK(indirect->GetConfigData().Get("app.runs_dir") == workspace.runs_config_value);

    WriteWorkspaceTestFile(workspace_config, "workspace.value = valid\n");
    const wxCmdLineEntryDesc command_line_description[] = {
        { wxCMD_LINE_PARAM, nullptr, nullptr, "key=value", wxCMD_LINE_VAL_STRING,
            wxCMD_LINE_PARAM_OPTIONAL | wxCMD_LINE_PARAM_MULTIPLE },
        { wxCMD_LINE_NONE },
    };
    wxCmdLineParser command_line(command_line_description, "app.runs_dir=cli-override");
    REQUIRE(command_line.Parse(false) == 0);
    CHECK_THROWS(anet::CreateWorkspaceConfigManager(workspace, common_dir, &command_line));

    std::filesystem::remove_all(root);
}

TEST_CASE("Application config mode bypasses workspace flow for direct config", "[workspace][cli]")
{
    using anet::AppConfigMode;
    using anet::DetermineAppConfigMode;

    CHECK(DetermineAppConfigMode(false, false, false) == AppConfigMode::WorkspaceFlow);
    CHECK(DetermineAppConfigMode(false, false, true) == AppConfigMode::WorkspaceFlow);
    CHECK(DetermineAppConfigMode(true, false, false) == AppConfigMode::DirectConfig);
    CHECK(DetermineAppConfigMode(false, true, false) == AppConfigMode::ExplicitWorkspace);
    CHECK_THROWS_WITH(
        DetermineAppConfigMode(true, true, false),
        Catch::Matchers::ContainsSubstring("--config, --workspace"));
    CHECK_THROWS_WITH(
        DetermineAppConfigMode(true, false, true),
        Catch::Matchers::ContainsSubstring("--config, --select-workspace"));
    CHECK_THROWS_WITH(
        DetermineAppConfigMode(false, true, true),
        Catch::Matchers::ContainsSubstring("--workspace, --select-workspace"));
}


// ======================================================
// AppSound
// ======================================================

constexpr double kSoundTestPeak = 32767.0;

// 波形の性質を測るための、減衰しない正弦波。
constexpr anet::SoundPartial kSteadyPartials[] = {
    { .ratio = 1.0, .gain = 1.0, .decay = 0.0 },
};

// 柔らかい電子ベル。整数比の倍音を弱く重ね、高い成分ほど速く消す。
constexpr anet::SoundPartial kBellPartials[] = {
    { 1.0, 1.00, 4.0 },
    { 2.0, 0.35, 6.0 },
    { 3.0, 0.12, 9.0 },
    { 4.2, 0.06, 14.0 },
};
constexpr anet::SoundTone kBellSound[] = {
    {  880.0,  900, 0.60,   0, kBellPartials },
    { 1318.5, 1100, 0.45, 140, kBellPartials },
};

// 木琴。3 倍と 6 倍付近の成分を、打った瞬間だけ鳴らす。
constexpr anet::SoundPartial kXylophonePartials[] = {
    { 1.0, 1.00, 7.0 },
    { 3.0, 0.35, 16.0 },
    { 6.1, 0.15, 28.0 },
};
constexpr anet::SoundTone kXylophoneSound[] = {
    { 1046.5, 320, 0.70,   0, kXylophonePartials },
    { 1318.5, 320, 0.70, 110, kXylophonePartials },
    { 1568.0, 420, 0.70, 220, kXylophonePartials },
};

// ガラス。整数でない比の成分を、高い音域で長めに残す。
constexpr anet::SoundPartial kGlassPartials[] = {
    { 1.00, 1.00, 5.0 },
    { 2.32, 0.50, 8.0 },
    { 4.25, 0.25, 13.0 },
    { 6.63, 0.10, 20.0 },
};
constexpr anet::SoundTone kGlassSound[] = {
    { 2093.0, 700, 0.50,  0, kGlassPartials },
    { 2637.0, 900, 0.35, 90, kGlassPartials },
};

// 音色を指定しない、既定の音。
constexpr anet::SoundTone kPlainSound[] = {
    { 660.0, 300, 0.70,   0 },
    { 990.0, 450, 0.50, 120 },
};

namespace {

    struct NamedSound {
        const char* name;
        std::span<const anet::SoundTone> tones;   // このファイルの定数の配列を借りる
    };

    struct ParsedSoundWav {
        std::uint32_t format_tag = 0;
        std::uint32_t channel_count = 0;
        std::uint32_t sample_rate = 0;
        std::uint32_t bits_per_sample = 0;

        std::vector<double> samples;   // -1.0～1.0 に直した標本
    };

    /// 再生スレッドで起きたことを順に記録し、テスト本体から待てるようにする。
    class SoundEventLog final {
    public:
        void Add(std::string event)
        {
            {
                std::lock_guard lock(mutex_);
                events_.push_back(std::move(event));
            }
            changed_.notify_all();
        }

        bool WaitFor(const std::string& event)
        {
            std::unique_lock lock(mutex_);
            return changed_.wait_for(lock, std::chrono::seconds(10), [&] {
                return std::find(events_.begin(), events_.end(), event) != events_.end();
            });
        }

        std::vector<std::string> GetEvents()
        {
            std::lock_guard lock(mutex_);
            return events_;
        }
    private:
        std::mutex mutex_;
        std::condition_variable changed_;
        std::vector<std::string> events_;
    };

    /// 音を鳴らさずに、開始・停止・破棄だけを記録する音源。
    class RecordingSoundClip final : public anet::internal::SoundClip {
    public:
        RecordingSoundClip(SoundEventLog& log, std::string name, bool available = true,
            std::shared_future<void> start_gate = {})
            : log_(log), name_(std::move(name)), available_(available), start_gate_(std::move(start_gate))
        {
        }
        ~RecordingSoundClip() override { log_.Add("destroy " + name_); }

        bool Start() const noexcept override
        {
            log_.Add("start " + name_);
            // テストが途中で失敗しても、再生スレッドの終了待ちが固まらないよう上限を置く。
            if (start_gate_.valid()) start_gate_.wait_for(std::chrono::seconds(10));
            return available_;
        }
        void Stop() const noexcept override { log_.Add("stop " + name_); }
    private:
        SoundEventLog& log_;   // テスト本体が所有し、音源より長く生きる
        const std::string name_;
        const bool available_;
        const std::shared_future<void> start_gate_;
    };

} // namespace

constexpr NamedSound kListeningSounds[] = {
    { .name = "plain (default partials)", .tones = kPlainSound },
    { .name = "soft electronic bell", .tones = kBellSound },
    { .name = "xylophone", .tones = kXylophoneSound },
    { .name = "glass", .tones = kGlassSound },
};

static ParsedSoundWav ParseSoundWav(const std::vector<std::uint8_t>& wav)
{
    const auto read_id = [&](size_t at) { return std::string(wav.begin() + at, wav.begin() + at + 4); };
    const auto read_value = [&](size_t at, int byte_count) {
        std::uint32_t value = 0;
        for (int i = 0; i < byte_count; ++i) value |= static_cast<std::uint32_t>(wav[at + i]) << (8 * i);
        return value;
    };

    // ヘッダの大きさの欄が、実際のデータの長さと一致することを先に確かめる。
    REQUIRE(wav.size() >= 44);
    REQUIRE(read_id(0) == "RIFF");
    REQUIRE(read_value(4, 4) == wav.size() - 8);
    REQUIRE(read_id(8) == "WAVE");
    REQUIRE(read_id(12) == "fmt ");
    REQUIRE(read_value(16, 4) == 16);
    REQUIRE(read_id(36) == "data");
    REQUIRE(read_value(40, 4) == wav.size() - 44);

    ParsedSoundWav result{
        .format_tag = read_value(20, 2),
        .channel_count = read_value(22, 2),
        .sample_rate = read_value(24, 4),
        .bits_per_sample = read_value(34, 2),
    };
    CHECK(read_value(28, 4) == result.sample_rate * result.channel_count * result.bits_per_sample / 8);
    CHECK(read_value(32, 2) == result.channel_count * result.bits_per_sample / 8);
    for (size_t at = 44; at < wav.size(); at += 2) {
        result.samples.push_back(static_cast<std::int16_t>(read_value(at, 2)) / kSoundTestPeak);
    }
    return result;
}

static std::vector<double> MakeSoundSamples(std::span<const anet::SoundTone> tones, double volume = 1.0)
{
    return ParseSoundWav(anet::internal::MakeSoundWav(tones, volume)).samples;
}

static double ComputeSoundPeak(std::span<const double> samples)
{
    double peak = 0.0;
    for (const double sample : samples) peak = std::max(peak, std::abs(sample));
    return peak;
}

static double ComputeSoundAmplitude(std::span<const double> samples, double frequency)
{
    // 指定した周波数の成分だけを、1 点のフーリエ変換で取り出す。
    std::complex<double> sum = 0.0;
    for (size_t i = 0; i < samples.size(); ++i) {
        sum += std::polar(samples[i], -2.0 * std::numbers::pi * frequency * static_cast<double>(i) / 44100.0);
    }
    return 2.0 * std::abs(sum) / static_cast<double>(samples.size());
}

static std::span<const double> SliceSoundMs(const std::vector<double>& samples, int begin_ms, int end_ms)
{
    const auto begin = static_cast<size_t>(begin_ms) * 44100 / 1000;
    const auto end = static_cast<size_t>(end_ms) * 44100 / 1000;
    return std::span<const double>(samples).subspan(begin, end - begin);
}

TEST_CASE("AppSound builds mono PCM data that ends with the last tone", "[app_util][app_sound]")
{
    const anet::SoundTone tones[] = { { 660.0, 300, 0.7, 0 }, { 990.0, 450, 0.5, 120 } };
    const auto wav = ParseSoundWav(anet::internal::MakeSoundWav(tones, 1.0));
    CHECK(wav.format_tag == 1);
    CHECK(wav.channel_count == 1);
    CHECK(wav.sample_rate == 44100);
    CHECK(wav.bits_per_sample == 16);
    CHECK(wav.samples.size() == 44100 * 570 / 1000);
}

TEST_CASE("AppSound tones keep their frequency gain and partial mix", "[app_util][app_sound]")
{
    // 端のフェードの分だけ、平均の振幅は指定より数 % 小さくなる。
    const anet::SoundTone steady[] = { { 1000.0, 400, 0.5, 0, kSteadyPartials } };
    const auto samples = MakeSoundSamples(steady);
    CHECK(ComputeSoundPeak(samples) == Catch::Approx(0.5).margin(0.005));
    CHECK(ComputeSoundAmplitude(samples, 1000.0) == Catch::Approx(0.5).margin(0.02));
    CHECK(ComputeSoundAmplitude(samples, 1500.0) < 0.005);

    // 成分の割合は合計で割るので、3:1 は 0.6 と 0.2 になり、音の大きさは gain を超えない。
    constexpr anet::SoundPartial partials[] = { { 1.0, 0.9, 0.0 }, { 2.5, 0.3, 0.0 } };
    const anet::SoundTone mixed[] = { { 1000.0, 400, 0.8, 0, partials } };
    const auto mixed_samples = MakeSoundSamples(mixed);
    CHECK(ComputeSoundPeak(mixed_samples) <= 0.8 + 1.0 / kSoundTestPeak);
    CHECK(ComputeSoundAmplitude(mixed_samples, 1000.0) == Catch::Approx(0.6).margin(0.02));
    CHECK(ComputeSoundAmplitude(mixed_samples, 2500.0) == Catch::Approx(0.2).margin(0.01));
}

TEST_CASE("AppSound plays each tone only between its offset and duration", "[app_util][app_sound]")
{
    const anet::SoundTone tones[] = {
        { 1000.0, 100, 0.5,  50, kSteadyPartials },
        { 2000.0, 100, 0.5, 300, kSteadyPartials },
    };
    const auto samples = MakeSoundSamples(tones);
    REQUIRE(samples.size() == 44100 * 400 / 1000);
    CHECK(ComputeSoundPeak(SliceSoundMs(samples, 0, 50)) == 0.0);
    CHECK(ComputeSoundAmplitude(SliceSoundMs(samples, 50, 150), 1000.0) > 0.4);
    CHECK(ComputeSoundPeak(SliceSoundMs(samples, 150, 300)) == 0.0);
    CHECK(ComputeSoundAmplitude(SliceSoundMs(samples, 300, 400), 2000.0) > 0.4);
}

TEST_CASE("AppSound overlaps tones by adding their waveforms", "[app_util][app_sound]")
{
    const anet::SoundTone first[] = { { 700.0, 200, 0.4, 0 } };
    const anet::SoundTone second[] = { { 1100.0, 100, 0.3, 50 } };
    const anet::SoundTone both[] = { first[0], second[0] };
    const auto first_samples = MakeSoundSamples(first);
    const auto second_samples = MakeSoundSamples(second);
    const auto both_samples = MakeSoundSamples(both);

    // 16 bit への丸めが 3 回入るので、2 段階までのずれは同じとみなす。
    REQUIRE(both_samples.size() == first_samples.size());
    double max_error = 0.0;
    for (size_t i = 0; i < both_samples.size(); ++i) {
        const double added = first_samples[i] + (i < second_samples.size() ? second_samples[i] : 0.0);
        max_error = std::max(max_error, std::abs(both_samples[i] - added));
    }
    CHECK(max_error <= 2.0 / kSoundTestPeak);
}

TEST_CASE("AppSound scales the whole waveform by volume", "[app_util][app_sound]")
{
    const anet::SoundTone tones[] = { { 1000.0, 200, 1.0, 0, kSteadyPartials } };
    CHECK(ComputeSoundPeak(MakeSoundSamples(tones, 1.0)) == Catch::Approx(1.0).margin(0.005));
    CHECK(ComputeSoundPeak(MakeSoundSamples(tones, 0.25)) == Catch::Approx(0.25).margin(0.005));
    CHECK(ComputeSoundPeak(MakeSoundSamples(tones, 0.0)) == 0.0);
}

TEST_CASE("AppSound shrinks loud overlaps instead of cutting their peaks", "[app_util][app_sound]")
{
    const anet::SoundTone one[] = { { 1000.0, 200, 0.5, 0, kSteadyPartials } };
    const std::vector<anet::SoundTone> eight(8, one[0]);
    const auto one_samples = MakeSoundSamples(one);
    const auto eight_samples = MakeSoundSamples(eight);

    // 合計 4.0 の波形が、形を保ったまま 1.0 に収まる。山を切り落とすと、途中の標本がずれる。
    CHECK(ComputeSoundPeak(eight_samples) == Catch::Approx(1.0).margin(0.001));
    REQUIRE(eight_samples.size() == one_samples.size());
    const double ratio = 1.0 / ComputeSoundPeak(one_samples);
    double max_error = 0.0;
    for (size_t i = 0; i < one_samples.size(); ++i) {
        max_error = std::max(max_error, std::abs(eight_samples[i] - one_samples[i] * ratio));
    }
    CHECK(max_error < 0.001);

    // 音量は収めたあとの波形に掛かる。
    CHECK(ComputeSoundPeak(MakeSoundSamples(eight, 0.5)) == Catch::Approx(0.5).margin(0.001));
}

TEST_CASE("AppSound fades both edges and decays by the given speed", "[app_util][app_sound]")
{
    // 減衰しない音でも、両端は 0 から始まって 0 で終わり、段差を作らない。
    const anet::SoundTone steady[] = { { 2000.0, 200, 1.0, 0, kSteadyPartials } };
    const auto steady_samples = MakeSoundSamples(steady);
    CHECK(steady_samples.front() == 0.0);
    CHECK(steady_samples.back() == 0.0);
    CHECK(ComputeSoundPeak(std::span<const double>(steady_samples).first(22)) < 0.1);
    CHECK(ComputeSoundPeak(std::span<const double>(steady_samples).last(44)) < 0.1);
    CHECK(ComputeSoundPeak(SliceSoundMs(steady_samples, 150, 180)) == Catch::Approx(1.0).margin(0.01));

    // フェードより短い音も、両端が 0 のまま鳴る。
    const anet::SoundTone shortest[] = { { 2000.0, 1, 1.0, 0, kSteadyPartials } };
    const auto shortest_samples = MakeSoundSamples(shortest);
    REQUIRE(shortest_samples.size() == 44);
    CHECK(shortest_samples.front() == 0.0);
    CHECK(shortest_samples.back() == 0.0);
    CHECK(ComputeSoundPeak(shortest_samples) > 0.5);

    // decay = 4 の音は、発音時間の半分で exp(-2) 倍になる。
    constexpr anet::SoundPartial decaying_partials[] = { { 1.0, 1.0, 4.0 } };
    const anet::SoundTone decaying[] = { { 2000.0, 1000, 1.0, 0, decaying_partials } };
    const auto decaying_samples = MakeSoundSamples(decaying);
    CHECK(ComputeSoundPeak(SliceSoundMs(decaying_samples, 500, 510)) == Catch::Approx(std::exp(-2.0)).margin(0.005));
}

TEST_CASE("AppSound accepts the documented limits", "[app_util][app_sound]")
{
    // 範囲の両端は有効で、上限の長さの波形まで作れる。
    constexpr anet::SoundPartial limit_partials[] = { { 1000.0, 1.0, 100.0 }, { 1.0, 0.001, 0.0 } };
    const anet::SoundTone limits[] = {
        { 20.0, 10000, 1.0, 0, limit_partials },
        { 20000.0, 1, 0.0, 9999 },
    };
    CHECK(MakeSoundSamples(limits, 1.0).size() == 441000);
    CHECK_NOTHROW(anet::internal::MakeSoundWav(limits, 0.0));
}

TEST_CASE("AppSound rejects invalid definitions when it is constructed", "[app_util][app_sound]")
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const anet::SoundTone valid{ 440.0, 100, 0.5, 0 };
    const auto check_rejected = [](std::span<const anet::SoundTone> tones, double volume, const std::string& name) {
        CAPTURE(name);
        CHECK_THROWS_WITH(anet::AppSound(tones, volume), Catch::Matchers::ContainsSubstring(name));
    };

    SECTION("volume and tone count")
    {
        for (const double volume : { -0.1, 1.1, nan, infinity }) {
            check_rejected(std::span(&valid, 1), volume, "name=volume");
        }
        check_rejected({}, 0.5, "at least one tone");
    }

    SECTION("tone values name the offending tone")
    {
        const auto check_tone = [&](auto change, const std::string& name) {
            anet::SoundTone tones[] = { valid, valid };
            change(tones[1]);
            check_rejected(tones, 0.5, "name=tones[1]." + name);
        };
        for (const double frequency : { -440.0, 0.0, 19.9, 20000.1, nan, infinity }) {
            check_tone([=](auto& tone) { tone.frequency = frequency; }, "frequency");
        }
        for (const int duration_ms : { std::numeric_limits<int>::min(), 0, 10001, std::numeric_limits<int>::max() }) {
            check_tone([=](auto& tone) { tone.duration_ms = duration_ms; }, "duration_ms");
        }
        for (const double gain : { -0.1, 1.1, nan, infinity }) {
            check_tone([=](auto& tone) { tone.gain = gain; }, "gain");
        }
        for (const int offset_ms : { -1, std::numeric_limits<int>::max() }) {
            check_tone([=](auto& tone) { tone.offset_ms = offset_ms; }, "offset_ms");
        }
        check_tone([](auto& tone) { tone.offset_ms = 9901; }, "offset_ms + duration_ms");
    }

    SECTION("partial values name the offending partial")
    {
        const auto check_partial = [&](const anet::SoundPartial& partial, const std::string& name) {
            const anet::SoundPartial partials[] = { { 1.0, 1.0, 4.0 }, partial };
            auto tone = valid;
            tone.partials = partials;
            check_rejected(std::span(&tone, 1), 0.5, "name=tones[0].partials[1]." + name);
        };
        for (const double ratio : { -1.0, 0.0, 0.01, 50.0, nan, infinity }) {
            check_partial({ ratio, 0.5, 4.0 }, "ratio");
        }
        for (const double gain : { -0.1, 0.0, 1.1, nan, infinity }) {
            check_partial({ 2.0, gain, 4.0 }, "gain");
        }
        for (const double decay : { -0.1, 100.1, nan, infinity }) {
            check_partial({ 2.0, 0.5, decay }, "decay");
        }
        auto tone = valid;
        tone.partials = {};
        check_rejected(std::span(&tone, 1), 0.5, "name=tones[0].partials");
    }
}

TEST_CASE("AppSound example timbres stay within their tone gains", "[app_util][app_sound]")
{
    // 試聴用の定義が有効で、重ねても縮める必要の無い大きさであることを、鳴らさずに確かめる。
    for (const auto& sound : kListeningSounds) {
        CAPTURE(sound.name);
        const auto peak = ComputeSoundPeak(MakeSoundSamples(sound.tones));
        CHECK(peak > 0.2);
        CHECK(peak < 1.0);
    }
}

TEST_CASE("AppSound can be created and destroyed on any thread without playing", "[app_util][app_sound]")
{
    // 鳴らさない限り、音声デバイスには触れない。共有する再生部品の作り直しも同時に起こす。
    std::vector<std::thread> threads;
    std::atomic<int> failed = 0;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] {
            try {
                for (int count = 0; count < 10; ++count) {
                    const anet::AppSound sound(kPlainSound, 0.5);
                }
            } catch (...) {
                ++failed;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    CHECK(failed == 0);
}

TEST_CASE("Sound player keeps the playing clip alive until it is stopped", "[app_util][app_sound]")
{
    SoundEventLog log;
    {
        anet::internal::SoundPlayer player;
        auto first = std::make_shared<RecordingSoundClip>(log, "first");
        const std::weak_ptr<RecordingSoundClip> first_alive = first;
        player.Play(first);
        REQUIRE(log.WaitFor("start first"));

        // 利用側が手放しても、鳴っている間は解放しない。
        first.reset();
        CHECK_FALSE(first_alive.expired());
        player.Play(std::make_shared<RecordingSoundClip>(log, "second"));
        REQUIRE(log.WaitFor("start second"));
        CHECK(first_alive.expired());
    }

    // 次の音の前に止めてから解放し、終了時も鳴っている音を止めてから解放する。
    CHECK(log.GetEvents() == std::vector<std::string>{
        "start first", "stop first", "destroy first",
        "start second", "stop second", "destroy second" });
}

TEST_CASE("Sound player returns at once and plays only the latest waiting clip", "[app_util][app_sound]")
{
    SoundEventLog log;
    std::promise<void> gate;
    anet::internal::SoundPlayer player;
    player.Play(std::make_shared<RecordingSoundClip>(log, "slow", true, gate.get_future().share()));
    REQUIRE(log.WaitFor("start slow"));

    // OS の開始処理が戻らない間も、Play は待たずに戻る。待っている要求は後のもので置き換わる。
    player.Play(std::make_shared<RecordingSoundClip>(log, "skipped"));
    player.Play(std::make_shared<RecordingSoundClip>(log, "latest"));
    CHECK(log.GetEvents() == std::vector<std::string>{ "start slow", "destroy skipped" });
    gate.set_value();
    REQUIRE(log.WaitFor("start latest"));
    CHECK(log.GetEvents() == std::vector<std::string>{
        "start slow", "destroy skipped", "stop slow", "destroy slow", "start latest" });
}

TEST_CASE("Sound player restarts the same clip from the beginning", "[app_util][app_sound]")
{
    SoundEventLog log;
    const auto clip = std::make_shared<RecordingSoundClip>(log, "bell");
    const auto next = std::make_shared<RecordingSoundClip>(log, "next");
    anet::internal::SoundPlayer player;
    player.Play(clip);
    REQUIRE(log.WaitFor("start bell"));
    player.Play(clip);
    REQUIRE(log.WaitFor("stop bell"));
    player.Play(next);
    REQUIRE(log.WaitFor("start next"));
    const auto events = log.GetEvents();
    CHECK(std::count(events.begin(), events.end(), "start bell") == std::count(events.begin(), events.end(), "stop bell"));
    CHECK(events.back() == "start next");
}

TEST_CASE("Sound player cancels only the requested clip", "[app_util][app_sound]")
{
    SoundEventLog log;
    const auto other = std::make_shared<RecordingSoundClip>(log, "other");
    const auto last = std::make_shared<RecordingSoundClip>(log, "last");

    SECTION("playing clip stops and an unrelated cancel does not")
    {
        const auto clip = std::make_shared<RecordingSoundClip>(log, "clip");
        anet::internal::SoundPlayer player;
        player.Play(clip);
        REQUIRE(log.WaitFor("start clip"));
        player.Cancel(*other);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(log.GetEvents() == std::vector<std::string>{ "start clip" });
        player.Cancel(*clip);
        CHECK(log.WaitFor("stop clip"));
    }

    SECTION("waiting clip never starts")
    {
        std::promise<void> gate;
        const auto slow = std::make_shared<RecordingSoundClip>(log, "slow", true, gate.get_future().share());
        anet::internal::SoundPlayer player;
        player.Play(slow);
        REQUIRE(log.WaitFor("start slow"));
        player.Play(other);
        player.Cancel(*other);
        gate.set_value();
        player.Play(last);
        REQUIRE(log.WaitFor("start last"));
        CHECK(log.GetEvents() == std::vector<std::string>{ "start slow", "stop slow", "start last" });
    }

    SECTION("clip canceled while it is starting stops afterwards")
    {
        std::promise<void> gate;
        const auto slow = std::make_shared<RecordingSoundClip>(log, "slow", true, gate.get_future().share());
        anet::internal::SoundPlayer player;
        player.Play(slow);
        REQUIRE(log.WaitFor("start slow"));
        player.Cancel(*slow);
        gate.set_value();
        CHECK(log.WaitFor("stop slow"));
    }
}

TEST_CASE("Sound player serializes requests from many threads", "[app_util][app_sound]")
{
    SoundEventLog log;
    {
        anet::internal::SoundPlayer player;
        std::vector<std::thread> threads;
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([&, i] {
                const auto clip = std::make_shared<RecordingSoundClip>(log, std::to_string(i));
                for (int count = 0; count < 200; ++count) player.Play(clip);
                player.Cancel(*clip);
            });
        }
        for (auto& thread : threads) thread.join();
        player.Play(std::make_shared<RecordingSoundClip>(log, "last"));
        REQUIRE(log.WaitFor("start last"));
    }

    // 開始と停止は必ず交互に対になり、止める前の音源は解放されない。
    std::string playing;
    std::string last_started;
    bool ordered = true;
    for (const auto& event : log.GetEvents()) {
        const auto separator = event.find(' ');
        const auto action = event.substr(0, separator);
        const auto name = event.substr(separator + 1);
        if (action == "start") {
            ordered = ordered && playing.empty();
            playing = name;
            last_started = name;
        } else if (action == "stop") {
            ordered = ordered && playing == name;
            playing.clear();
        } else {
            ordered = ordered && playing != name;
        }
    }
    CHECK(ordered);
    CHECK(playing.empty());
    CHECK(last_started == "last");
}

TEST_CASE("Sound player warns once and continues when playback is unavailable", "[app_util][app_sound]")
{
    anet::test::LogCaptureGuard logs;
    SoundEventLog log;
    {
        anet::internal::SoundPlayer player;
        player.Play(std::make_shared<RecordingSoundClip>(log, "missing device 1", false));
        REQUIRE(log.WaitFor("start missing device 1"));
        player.Play(std::make_shared<RecordingSoundClip>(log, "missing device 2", false));
        REQUIRE(log.WaitFor("start missing device 2"));
        player.Play(std::make_shared<RecordingSoundClip>(log, "recovered"));
        CHECK(log.WaitFor("start recovered"));
    }
    logs.Flush();
    CHECK(anet::test::CountRecords(logs.Records(), wxLOG_Warning) == 1);
    CHECK(anet::test::HasRecordContaining(logs.Records(), wxLOG_Warning, { "Failed to play an AppSound" }));
}

// 無音の波形で、実際の wxSound と音声デバイスを通す。デバイスを使うので、既定では実行しない。
TEST_CASE("AppSound silently stresses the real audio backend", "[.][app_sound_device]")
{
    const anet::AppSound shared_sound(kBellSound, 0.0);
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([&, i] {
            for (int count = 0; count < 25; ++count) {
                // 再生の直後から途中までの、いろいろな時点で破棄する。
                const anet::AppSound sound(kXylophoneSound, 0.0);
                sound.Play();
                shared_sound.Play();
                std::this_thread::sleep_for(std::chrono::milliseconds((count * 7 + i * 13) % 40));
            }
        });
    }
    for (auto& thread : threads) thread.join();

    // 呼び出し元は、デバイスの開始や停止を待たない。
    const auto begin = std::chrono::steady_clock::now();
    for (int count = 0; count < 1000; ++count) shared_sound.Play();
    const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - begin;
    std::printf("AppSound::Play average: %.3f us\n", elapsed.count() / 1000);
    CHECK(elapsed.count() / 1000 < 1000.0);
}

// 実際に音を鳴らして、音色を聞き比べる。
TEST_CASE("AppSound plays example timbres for listening", "[.][app_sound_listen]")
{
    for (const auto& sound : kListeningSounds) {
        int length_ms = 0;
        for (const auto& tone : sound.tones) length_ms = std::max(length_ms, tone.offset_ms + tone.duration_ms);
        std::printf("Playing: %s (%d ms)\n", sound.name, length_ms);
        std::fflush(stdout);
        const anet::AppSound app_sound(sound.tones, 0.5);
        app_sound.Play();
        std::this_thread::sleep_for(std::chrono::milliseconds(length_ms + 400));
    }
}
