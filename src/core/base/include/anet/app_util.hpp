// anet/app_util.hpp

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "anet/config.hpp"

namespace anet {

    // ======================================================
    // 実行ファイルとデータの場所
    // ======================================================

    std::filesystem::path GetExecutablePath();
    std::filesystem::path GetExecutableDir();
    std::filesystem::path GetExecutableRootDir();
    std::filesystem::path GetExecutableConfigDir();
    std::filesystem::path GetDataRootDir();
    std::filesystem::path GetAppDataDir();


    // ======================================================
    // Workspace
    // ======================================================

    struct WorkspacePaths {
        std::string input;
        std::filesystem::path root;
        std::filesystem::path config_file;
        std::filesystem::path runs_dir;
        std::string runs_config_value;
    };

    enum class AppConfigMode {
        DirectConfig,
        ExplicitWorkspace,
        WorkspaceFlow,
    };

    AppConfigMode DetermineAppConfigMode(
        bool has_config,
        bool has_workspace,
        bool force_workspace_selection);

    class WorkspaceService final {
    public:
        WorkspaceService(
            std::filesystem::path data_root,
            std::filesystem::path common_config_dir,
            std::filesystem::path app_data_dir);
    public:
        std::optional<std::string> GetNewWorkspaceNameError(
            const std::string& raw_input) const;
        WorkspacePaths Resolve(const std::string& raw_input, bool allow_create) const;
        bool IsResolvable(const std::string& raw_input) const;
        std::vector<std::string> ScanLocalWorkspaces() const;
    public:
        std::vector<std::string> LoadHistory() const;
        void RecordHistory(const std::string& adopted_input) const;
        void SaveLastWorkspace(const WorkspacePaths& workspace) const;
    public:
        const std::filesystem::path& AppDataDir() const { return app_data_dir_; }
    private:
        std::string ValidateAndTrim(const std::string& raw_input) const;
        void CreateWorkspace(const std::filesystem::path& root) const;
    private:
        std::filesystem::path data_root_;
        std::filesystem::path common_config_dir_;
        std::filesystem::path app_data_dir_;
    };

    std::unique_ptr<ConfigManager> CreateWorkspaceConfigManager(
        const WorkspacePaths& workspace,
        const std::filesystem::path& common_config_dir,
        const wxCmdLineParser* cmd_line);

    void ValidateWorkspaceRunsDir(
        const ConfigData& config_data,
        const WorkspacePaths& workspace);


    // ======================================================
    // StandardStreamLogger
    // ======================================================

    class StandardStreamLogger final {
    public:
        StandardStreamLogger();
        ~StandardStreamLogger();

        StandardStreamLogger(const StandardStreamLogger&) = delete;
        StandardStreamLogger& operator=(const StandardStreamLogger&) = delete;

        void Start(const std::filesystem::path& run_dir);
        void LogStatus() const;
        void Flush() const;
        void Stop();
    private:
        struct Impl;
    private:
        std::unique_ptr<Impl> impl_;
    };


    // ======================================================
    // AppSound
    // ======================================================

    /// 音色を作る成分（基音と倍音）1 つ。金属やガラスの響きは、整数でない比と成分ごとの減衰で作る。
    struct SoundPartial {
        double ratio;   ///< SoundTone::frequency に対する周波数の比。正の値で、掛けた周波数が 20～20000 Hz
        double gain;    ///< 成分どうしを混ぜる割合。0 より大きく 1 以下。合計で割って使う
        double decay;   ///< 減衰の速さ。0～100。発音の終わりに exp(-decay) 倍になり、0 は減衰しない
    };

    /// 倍音の無い、なだらかに消える音。SoundTone の既定の音色。
    inline constexpr SoundPartial kPureSoundPartials[] = {
        { .ratio = 1.0, .gain = 1.0, .decay = 4.0 },
    };

    /// 1 つの音。時間をずらして並べると連続した音に、重ねると和音になる。
    struct SoundTone {
        double frequency;   ///< 周波数 Hz。20～20000
        int duration_ms;    ///< 発音時間 ms。1 以上
        double gain;        ///< 音ごとの音量。0.0～1.0
        int offset_ms;      ///< 再生開始位置 ms。0 以上。offset_ms + duration_ms は 10000 以下

        /// 音色。1 つ以上の成分。利用側の配列を借り、AppSound の構築の間だけ読む。
        std::span<const SoundPartial> partials = kPureSoundPartials;
    };

    /**
     * @brief コードで定義した短い通知音・効果音。波形は構築時に 1 回だけ作り、再生のたびに使い回す。
     *
     * - 定義か音量が範囲外なら、構築時に例外を投げる。
     * - Play() はどのスレッドからも呼べる。再生の要求だけを残して戻り、鳴らせなくても例外を投げずに WARN を 1 回出す。
     * - 鳴るのはアプリケーション全体で 1 音だけで、後の Play() が先の再生を打ち切る。
     * - 破棄すると、その音の再生を打ち切る。鳴らし終わるまでオブジェクトを保持すること。
     */
    class AppSound final {
    public:
        /// 重ねた波形の振幅が 1.0 を超えるときは全体を 1.0 に収め、そのあとで volume（0.0～1.0）を掛ける。
        explicit AppSound(std::span<const SoundTone> tones, double volume = 1.0);
        ~AppSound();

        AppSound(const AppSound&) = delete;
        AppSound& operator=(const AppSound&) = delete;

        void Play() const;
    private:
        struct Impl;
    private:
        std::unique_ptr<Impl> impl_;
    };

} // namespace anet
