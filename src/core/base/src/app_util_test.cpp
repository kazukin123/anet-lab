#include "anet/test/catch.hpp"

#include "anet/app_util.hpp"
#include "app_util_impl.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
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
