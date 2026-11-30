// config.cpp

#include "anet/config.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <sstream>
#include <fstream>
#include <type_traits>
#include <utility>
#ifdef _WIN32
#include <Windows.h>
#else
#include <unistd.h>
#endif
#include <wx/string.h>
#include <wx/cmdline.h>
#include "anet/app_util.hpp"
#include "anet/common.hpp"
#include "anet/json_util.hpp"
#include "anet/str_util.hpp"
#include "anet/log.hpp"
#include "config_impl.hpp"

namespace LOG = anet::log;

namespace anet {

    namespace {

    // ======================================================
    // 設定ファイルの読み込み
    // ======================================================

    uint64_t GetCurrentProcessIdValue()
    {
#ifdef _WIN32
        return static_cast<uint64_t>(::GetCurrentProcessId());
#else
        return static_cast<uint64_t>(::getpid());
#endif
    }

    [[noreturn]] void ThrowReadFailure(
        const std::string& key, const std::string& value, const char* expected_type)
    {
        ANET_SYSTEM_ERROR(
            "ConfigData::Read failed. key=" << key
            << " value=\"" << value << "\" expected=" << expected_type);
    }

    std::string TrimConfigValue(const std::string& value)
    {
        const auto first = value.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            return {};
        }
        const auto last = value.find_last_not_of(" \t\r\n");
        return value.substr(first, last - first + 1);
    }

    template<typename T, typename Parser>
    T ParseNumericConfigValue(
        const std::string& key,
        const std::string& raw_value,
        const std::string& parse_value,
        const char* expected_type,
        Parser&& parser)
    {
        // 数値表現を正規化し、既存互換としてカンマ位置を問わず除去する。
        const auto value = anet::ReplaceAll(TrimConfigValue(parse_value), ",", "");
        if (value.empty() || (std::is_unsigned_v<T> && value.front() == '-')) {
            ThrowReadFailure(key, raw_value, expected_type);
        }

        // 変換結果は一旦ローカルへ保持し、全体を正しく解釈できた場合だけ呼出側へ返す。
        size_t parsed_length = 0;
        T parsed{};
        try {
            parsed = parser(value, &parsed_length);
        } catch (const std::exception&) {
            ThrowReadFailure(key, raw_value, expected_type);
        }
        if (parsed_length != value.size()) {
            ThrowReadFailure(key, raw_value, expected_type);
        }
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(parsed)) {
                ThrowReadFailure(key, raw_value, expected_type);
            }
        }
        return parsed;
    }

    template<typename T, typename Parser>
    T ParseNumericConfigValue(
        const std::string& key,
        const std::string& raw_value,
        const char* expected_type,
        Parser&& parser)
    {
        return ParseNumericConfigValue<T>(
            key, raw_value, raw_value, expected_type, std::forward<Parser>(parser));
    }

    bool PathExists(const std::filesystem::path& path)
    {
        std::error_code ec;
        return std::filesystem::exists(path, ec);
    }

    std::filesystem::path NormalizeAbsolutePath(const std::filesystem::path& path)
    {
        std::error_code ec;
        auto absolute_path = path.is_absolute()
            ? path
            : std::filesystem::absolute(path, ec);
        if (ec) {
            absolute_path = path;
        }

        const auto canonical_path = std::filesystem::weakly_canonical(absolute_path, ec);
        if (!ec) {
            return canonical_path.lexically_normal();
        }
        return absolute_path.lexically_normal();
    }

    bool IsPathUnderDirectory(const std::filesystem::path& path, const std::filesystem::path& directory)
    {
        const auto normalized_path = NormalizeAbsolutePath(path);
        const auto normalized_directory = NormalizeAbsolutePath(directory);

        auto path_it = normalized_path.begin();
        for (auto dir_it = normalized_directory.begin(); dir_it != normalized_directory.end(); ++dir_it, ++path_it) {
            if (path_it == normalized_path.end() || *path_it != *dir_it) {
                return false;
            }
        }
        return true;
    }

    std::vector<std::filesystem::path> GetConfigSearchDirs(const ConfigManagerOptions& options)
    {
        if (options.config_search_dirs.has_value()) {
            return *options.config_search_dirs;
        }
        return { GetExecutableConfigDir() };
    }

    std::string FormatPathList(const std::vector<std::filesystem::path>& paths)
    {
        std::ostringstream oss;
        oss << "[";
        bool first = true;
        for (const auto& path : paths) {
            if (!first) {
                oss << ", ";
            }
            oss << path.string();
            first = false;
        }
        oss << "]";
        return oss.str();
    }

    std::optional<std::filesystem::path> ResolveFromConfigSearchDirs(
        const std::filesystem::path& relative_path,
        const ConfigManagerOptions& options)
    {
        if (relative_path.empty() || !relative_path.is_relative()) {
            return std::nullopt;
        }

        for (const auto& config_dir : GetConfigSearchDirs(options)) {
            if (config_dir.empty()) {
                continue;
            }

            const auto candidate = (config_dir / relative_path).lexically_normal();
            if (!IsPathUnderDirectory(candidate, config_dir)) {
                continue;
            }
            if (PathExists(candidate)) {
                return candidate;
            }
        }

        return std::nullopt;
    }

    std::optional<std::filesystem::path> ResolveIncludePath(
        const std::filesystem::path& include_path,
        const std::filesystem::path& parent_dir,
        const ConfigManagerOptions& options)
    {
        if (include_path.empty()) {
            return std::nullopt;
        }
        if (include_path.is_absolute()) {
            return PathExists(include_path) ? std::optional<std::filesystem::path>(include_path) : std::nullopt;
        }

        const auto parent_candidate = (parent_dir / include_path).lexically_normal();
        if (PathExists(parent_candidate)) {
            return parent_candidate;
        }

        return ResolveFromConfigSearchDirs(include_path, options);
    }

    std::filesystem::path ResolveMainConfigPath(
        const std::filesystem::path& file_path,
        const ConfigManagerOptions& options)
    {
        if (file_path.empty()) {
            ANET_SYSTEM_ERROR("ConfigManager: config file path must not be empty.");
            return {};
        }

        if (file_path.is_absolute()) {
            if (PathExists(file_path)) {
                return file_path;
            }
            ANET_SYSTEM_ERROR("ConfigManager: config file not found. path=" << file_path.string());
            return {};
        }

        const auto cwd_candidate = NormalizeAbsolutePath(file_path);
        if (PathExists(cwd_candidate)) {
            return cwd_candidate;
        }

        if (const auto resolved_path = ResolveFromConfigSearchDirs(file_path, options)) {
            return *resolved_path;
        }

        ANET_SYSTEM_ERROR(
            "ConfigManager: config file not found. path=" << file_path.string()
            << " cwd_candidate=" << cwd_candidate.string()
            << " config_search_dirs=" << FormatPathList(GetConfigSearchDirs(options)));
        return {};
    }

    } // namespace

    // run.eval.[greedy].eval_batch_size = 1
    // run.eval.[greedy].run_mode = eval1
    // run.eval.[greedy].env.init.x_range = 0.0
    //   prefix = "run.eval"
    //   key_prefix = "run.eval.["
    //   key_suffix = "]"
    //   tag = greedy
	//   sub_key = eval_batch_size, run_mode, env.init.x_range
	//   value = 1, eval1, 0.0

    void ConfigData::ReadEntry::MarkRead()
    {
        // コピー先の読み取りを元の設定まで届ける。同じ記録は一度だけたどる。
        if (read.exchange(true)) return;
        for (const auto& source : sources) source->MarkRead();
    }

    static std::unordered_set<std::string> FindSelectionSourcePrefixes(
        const std::string& key, const std::string& value)
    {
        std::unordered_set<std::string> prefixes;
        if (!key.ends_with(".$")) return prefixes;
        // プロファイルとカタログを除き、宣言に現れた通常 prefix だけを集める。
        for (const auto& term : anet::Split(value, {">"}, true)) {
            const auto prefix = TrimConfigValue(term);
            if (!prefix.empty() && prefix.find('@') == std::string::npos
                && prefix.find('[') == std::string::npos) {
                prefixes.insert(prefix);
            }
        }
        return prefixes;
    }

    void ConfigData::ReadEntry::MarkInventory()
    {
        // 相対設定で持ち主が宣言した分類も、元の完全キーへ届ける。
        if (inventory.exchange(true)) return;
        for (const auto& source : sources) source->MarkInventory();
    }


    // ======================================================
    // ConfigData
    // ======================================================

    void ConfigData::MarkInventory(const std::string& prefix, const std::vector<std::string>& excluded_prefixes) const
    {
        for (const auto& [key, value] : map_) {
            const auto matches = [&key](const std::string& candidate) {
                return key == candidate || key.starts_with(candidate + ".");
            };
            if (matches(prefix) && std::none_of(excluded_prefixes.begin(), excluded_prefixes.end(), matches)) {
                read_entries_.at(key)->MarkInventory();
            }
        }
    }

    void ConfigData::SetString(const std::string& key, const std::string& value)
    {
        map_.Set(key, value);
        read_entries_.try_emplace(key, std::make_shared<ReadEntry>());
    }

    std::string ConfigData::GetFullKey(const std::string& key) const
    {
        if (key.empty()) {
            ANET_SYSTEM_ERROR("ConfigData::GetFullKey requires a non-empty key.");
        }
        const auto found = full_keys_.find(key);
        if (found != full_keys_.end()) return found->second;
        if (location_.empty()) return key;
        // 読み取り範囲は切り出しと異なり、元の接頭辞をキーに残す。
        if (!scope_prefix_.empty()) {
            if (key == scope_prefix_) return location_;
            if (key.starts_with(scope_prefix_ + ".")) {
                return location_ + key.substr(scope_prefix_.size());
            }
        }
        return location_ + "." + key;
    }

    void ConfigData::MarkRead(const std::string& key) const
    {
        // 不在のキーも、読み口が受け付けるキーの診断へ残す。
        if (read_scope_) {
            std::lock_guard<std::mutex> lock(read_scope_->mutex);
            read_scope_->attempted.insert(key);
        }
        const auto entry = read_entries_.find(key);
        if (entry != read_entries_.end()) entry->second->MarkRead();
    }

    void ConfigData::CopyValueFrom(const std::string& key, const ConfigData& source, const std::string& source_key)
    {
        // Map の走査では読んだと見なさず、実際の読み口へ出典を渡す。
        const auto value = source.map_.find(source_key);
        ANET_CHECK_MSG(value != source.map_.end(), "Missing config source key=" << source.GetFullKey(source_key));
        const auto entry = source.read_entries_.at(source_key);
        const auto full_key = source.GetFullKey(source_key);
        // 上書きで退いた値は、読まれない誤設定として残さない。
        if (Has(key)) MarkRead(key);
        map_.Set(key, (*value).second);
        full_keys_.insert_or_assign(key, full_key);
        read_entries_[key] = entry;
    }

    std::vector<std::pair<std::string, std::string>> ConfigData::GetUnreadKeys() const
    {
        // 出力順は設定の定義順や unordered_map の順に依存させない。
        std::vector<std::pair<std::string, std::string>> unread;
        for (const auto& [key, value] : map_) {
            const auto& entry = read_entries_.at(key);
            if (!entry->read.load() && !entry->inventory.load()) unread.emplace_back(key, value);
        }
        std::sort(unread.begin(), unread.end());
        return unread;
    }

    ConfigData ConfigData::CreateReadScope(const std::string& prefix) const
    {
        ConfigData scope;
        scope.read_scope_ = std::make_shared<ReadScope>();
        scope.location_ = prefix.empty() ? location_ : GetFullKey(prefix);
        scope.scope_prefix_ = prefix.empty() ? scope_prefix_ : prefix;
        // 親の既読状態は引き継がず、今回の読み取りだけを元へ届ける。
        for (const auto& [key, value] : map_) {
            if (!prefix.empty() && key != prefix && !key.starts_with(prefix + ".")) continue;
            scope.map_.Set(key, value);
            scope.full_keys_.emplace(key, GetFullKey(key));
            auto entry = std::make_shared<ReadEntry>();
            entry->sources.push_back(read_entries_.at(key));
            scope.read_entries_.emplace(key, std::move(entry));
        }
        return scope;
    }

    void ConfigData::UseLocationOf(const ConfigData& source)
    {
        location_ = source.location_;
        scope_prefix_ = source.scope_prefix_;
    }

    void ConfigData::RequireAllKeysRead(std::string_view detail) const
    {
        const auto unread = GetUnreadKeys();
        if (unread.empty()) return;
        std::ostringstream message;
        message << "Unread config keys in " << (location_.empty() ? "root" : location_);
        if (!detail.empty()) message << ' ' << detail;
        message << ':';
        for (const auto& [key, value] : unread) message << "\n  " << GetFullKey(key) << " = " << value;
        message << "\nExpected keys read by this component: [";
        if (read_scope_) {
            std::lock_guard<std::mutex> lock(read_scope_->mutex);
            bool first = true;
            for (const auto& key : read_scope_->attempted) {
                if (!first) message << ", ";
                const bool belongs_to_scope = scope_prefix_.empty() || key == scope_prefix_
                    || key.starts_with(scope_prefix_ + ".");
                message << (Has(key) || belongs_to_scope ? GetFullKey(key) : key);
                first = false;
            }
        }
        message << "].";
        ANET_SYSTEM_ERROR(message.str());
    }

    void WarnUnreadConfigKeys(const ConfigData& config_data)
    {
        ANET_PROFILE_FUNC();
        // 読み口と持ち主が分類したあと、実効設定の差だけを一覧する。
        const auto unread = config_data.GetUnreadKeys();
        if (unread.empty()) return;
        std::ostringstream message;
        message << "Unread config keys: " << unread.size()
            << ". These keys were not read by any component.";
        for (const auto& [key, value] : unread) message << '\n' << config_data.GetFullKey(key) << " = " << value;
        LOG::warn_once() << message.str();
    }

    bool ConfigData::Read(const std::string& key, std::string& value, const std::string& value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = (*it).second;
        return true;
    }

    bool ConfigData::Read(const std::string& key, int& value, int value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = ParseNumericConfigValue<int>(
            GetFullKey(key), (*it).second, "int",
            [](const std::string& text, size_t* pos) { return std::stoi(text, pos); });
        return true;
    }

    bool ConfigData::Read(const std::string& key, float& value, float value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = ParseNumericConfigValue<float>(
            GetFullKey(key), (*it).second, "float",
            [](const std::string& text, size_t* pos) { return std::stof(text, pos); });
        return true;
    }

    bool ConfigData::Read(const std::string& key, double& value, double value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = ParseNumericConfigValue<double>(
            GetFullKey(key), (*it).second, "double",
            [](const std::string& text, size_t* pos) { return std::stod(text, pos); });
        return true;
    }

    bool ConfigData::Read(const std::string& key, uint64_t& value, uint64_t value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = ParseNumericConfigValue<uint64_t>(
            GetFullKey(key), (*it).second, "uint64_t",
            [](const std::string& text, size_t* pos) { return std::stoull(text, pos); });
        return true;
    }

    bool ConfigData::Read(const std::string& key, int64_t& value, int64_t value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = ParseNumericConfigValue<int64_t>(
            GetFullKey(key), (*it).second, "int64_t",
            [](const std::string& text, size_t* pos) { return std::stoll(text, pos); });
        return true;
    }

    bool ConfigData::Read(const std::string& key, bool& value, bool value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        const auto v = TrimConfigValue((*it).second);
        if (v == "true" || v == "TRUE" || v == "1" || v == "yes" || v == "on") { value = true; return true; }
        if (v == "false" || v == "FALSE" || v == "0" || v == "no" || v == "off") { value = false; return true; }
        ThrowReadFailure(GetFullKey(key), (*it).second, "bool");
    }

    bool ConfigData::Read(const std::string& key, std::vector<float>& value, std::vector<float> value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        auto str_vec = anet::Split((*it).second, { " ", "　" }, true);
        std::vector<float> parsed_value;
        parsed_value.reserve(str_vec.size());
        for (const auto& token : str_vec) {
            parsed_value.push_back(ParseNumericConfigValue<float>(
                GetFullKey(key), (*it).second, token, "float vector",
                [](const std::string& text, size_t* pos) { return std::stof(text, pos); }));
        }
        value = std::move(parsed_value);
        return true;
    }

    bool ConfigData::Read(const std::string& key, std::vector<int64_t>& value, std::vector<int64_t> value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        auto str_vec = anet::Split((*it).second, { " ", "　" }, true);
        std::vector<int64_t> parsed_value;
        parsed_value.reserve(str_vec.size());
        for (const auto& token : str_vec) {
            parsed_value.push_back(ParseNumericConfigValue<int64_t>(
                GetFullKey(key), (*it).second, token, "int64_t vector",
                [](const std::string& text, size_t* pos) { return std::stoll(text, pos); }));
        }
        value = std::move(parsed_value);
        return true;
    }

    bool ConfigData::Read(const std::string& key, std::vector<std::string>& value, std::vector<std::string> value_if_missing) const
    {
        MarkRead(key);
        auto it = map_.find(key);
        if (it == map_.end()) { value = value_if_missing; return false; }
        value = anet::Split((*it).second, { " ", "　" }, true);
        return true;
    }

    void ConfigData::MergeFromChecked(const ConfigData& other)
    {
        // 同一スコープの重複は、同じ実効値を表している場合だけ一つに畳み込む。
        for (const auto& [key, value] : other.Map()) {
            const auto existing = map_.find(key);
            const auto existing_value = existing == map_.end() ? std::string() : (*existing).second;
            ANET_CHECK_MSG(
                existing == map_.end() || existing_value == value,
                "ConfigData merge conflict. key=" << GetFullKey(key)
                << " existing=\"" << existing_value
                << "\" incoming=\"" << value << "\"");
            if (existing == map_.end()) {
                CopyValueFrom(key, other, key);
            } else {
                auto entry = std::make_shared<ReadEntry>();
                entry->sources = {read_entries_.at(key), other.read_entries_.at(key)};
                if (read_entries_.at(key)->read.load()) entry->MarkRead();
                read_entries_[key] = std::move(entry);
                full_keys_.insert_or_assign(key, other.GetFullKey(key));
            }
        }
    }

    void ConfigData::OverwriteFrom(const ConfigData& other)
    {
        // 後から与えられた設定値を優先し、既存キーの定義順は維持する。
        for (const auto& [key, value] : other.Map()) {
            CopyValueFrom(key, other, key);
        }
    }

    std::string ConfigData::ToPropertiesString() const
    {
        std::ostringstream oss;
        for (const auto& [key, value] : map_) {
            oss << key << " = " << value << '\n';
        }
        return oss.str();
    }

    void ConfigData::SaveProperties(const std::filesystem::path& path) const
    {
        // Properties のコメント・終端記号に再解釈される値は、黙って変形せず拒否する。
        for (const auto& [key, value] : map_) {
            const auto last_non_whitespace = value.find_last_not_of(" \t\r\n");
            const bool has_terminal_semicolon = last_non_whitespace != std::string::npos
                && value[last_non_whitespace] == ';';
            ANET_CHECK_MSG(
                value.find('#') == std::string::npos
                && value.find("//") == std::string::npos
                && !has_terminal_semicolon,
                "ConfigData::SaveProperties rejected an unsafe value. key=" << key
                << " value=\"" << value << "\"");
        }

        // 同一ディレクトリへ一時ファイルを書き、完成後に置換する。
        const auto parent = path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        static std::atomic_uint64_t next_id = 0;
        auto temp_path = path;
        temp_path += ".tmp."
            + std::to_string(GetCurrentProcessIdValue()) + "."
            + std::to_string(next_id.fetch_add(1));
        {
            std::ofstream ofs(temp_path, std::ios::binary | std::ios::trunc);
            ANET_CHECK_MSG(ofs, "ConfigData::SaveProperties failed to open a temporary file. path=" << temp_path.string());
            ofs << ToPropertiesString();
            ofs.flush();
            if (!ofs) {
                ofs.close();
                std::filesystem::remove(temp_path);
                ANET_SYSTEM_ERROR(
                    "ConfigData::SaveProperties failed to write a temporary file. path=" << temp_path.string());
            }
        }

        std::error_code error;
#ifdef _WIN32
        if (!::MoveFileExW(
            temp_path.c_str(),
            path.c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            error = std::error_code(static_cast<int>(::GetLastError()), std::system_category());
        }
#else
        std::filesystem::rename(temp_path, path, error);
#endif
        if (error) {
            std::filesystem::remove(temp_path);
            ANET_SYSTEM_ERROR(
                "ConfigData::SaveProperties failed to replace the destination. path=" << path.string()
                << " error=" << error.message());
        }
    }

    std::unordered_map<std::string, ConfigData> ConfigData::MakeSubConfigData(const std::string& prefix) const
    {
        std::unordered_map<std::string, ConfigData> tag_sub_config;
        const std::string key_prefix = prefix + ".[";
        for (const auto& [key, value] : Map()) {
            if (!key.starts_with(key_prefix)) continue;
            // prefix 自身に括弧がある場合も、その項目の閉じ括弧から相対化する。
            const auto end = key.find(']', key_prefix.size());
            if (end == std::string::npos || end == key_prefix.size()
                || end + 2 >= key.size() || key[end + 1] != '.') continue;
            const auto tag = key.substr(key_prefix.size(), end - key_prefix.size());
            auto [part, inserted] = tag_sub_config.try_emplace(tag);
            if (inserted) part->second.location_ = GetFullKey(key.substr(0, end + 1));
            part->second.CopyValueFrom(key.substr(end + 2), *this, key);
        }

		return tag_sub_config;
    }

    std::unordered_set<std::string> ConfigData::GetSubConfigTags(const std::string& prefix) const
    {
        std::unordered_set<std::string> tags;

        const std::string key_prefix = prefix + ".[";
        for (const auto& [key, value] : Map()) {
            if (!key.starts_with(key_prefix)) continue;
            const auto end = key.find(']', key_prefix.size());
            if (end == std::string::npos || end == key_prefix.size()
                || (end + 1 < key.size() && key[end + 1] != '.')) continue;
            tags.insert(key.substr(key_prefix.size(), end - key_prefix.size()));
        }
        return tags;
    }


    // ======================================================
    // Properties
    // ======================================================

    std::string Properties::Trim(const std::string& s)
    {
        const char* ws = " \t\r\n";
        size_t b = s.find_first_not_of(ws);
        if (b == std::string::npos) return "";
        size_t e = s.find_last_not_of(ws);
        return s.substr(b, e - b + 1);
    }

    std::string NormalizePropertyKey(
        std::string key,
        const std::filesystem::path& filename)
    {
        // Key 部の空白を除去し、視覚区切りの ':' をドット正規形へ落とす。
        key.erase(std::remove_if(key.begin(), key.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        }), key.end());

        // 演算子として取り除かれなかった '?' はキー名として受け付けない。
        if (key.find('?') != std::string::npos) {
            ANET_SYSTEM_ERROR("Properties: invalid assignment operator. key=" << key
                << " path=" << filename.string() << " expected='=' or contiguous '?='");
        }

        const auto colon = key.find(':');
        if (colon == std::string::npos) {
            return key;
        }
        ANET_CHECK_MSG(
            key.find(':', colon + 1) == std::string::npos,
            "Properties: config key contains multiple ':' separators. path="
            << filename.string() << " key=" << key);
        ANET_CHECK_MSG(
            colon > 0 && colon + 1 < key.size(),
            "Properties: config key contains an empty ':' segment. path="
            << filename.string() << " key=" << key);
        key[colon] = '.';
        return key;
    }

    void Properties::Load(const std::filesystem::path& filename, int depth)
    {
        if (depth >= 10) {
            ANET_SYSTEM_ERROR("Properties: include depth limit exceeded. max=10");
        }

        std::ifstream ifs(filename);
        if (!ifs) {
            ANET_SYSTEM_ERROR("Properties: Failed to open requested file. path=" << filename.string()
                << " expected a readable config file.");
        }

        // BOM スキップ
        char bom[3] = { 0 };
        ifs.read(bom, 3);
        if (!(bom[0] == '\xEF' && bom[1] == '\xBB' && bom[2] == '\xBF')) {
            // BOM がなければ読み取り位置を戻す
            ifs.seekg(0);
        }

        // カレントファイルのディレクトリを取得（相対パス解決用）
        std::filesystem::path parent_dir = filename.parent_path();

        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue; // コメント行スキップ

            size_t pos_hash = line.find('#');   // '#' 以降はコメント扱い
            if (pos_hash != std::string::npos)
                line = line.substr(0, pos_hash);

            size_t pos_slash = line.find("//");  // '//' 以降はコメント扱い
            if (pos_slash != std::string::npos)
                line = line.substr(0, pos_slash);

            line = Trim(line);  // 前後の空白除去
            if (line.empty()) continue;

            // ---- $include 処理 ----
            // $とincludeの間にはスペースが入る可能性があるため、先頭から解析
            if (line[0] == '$') {
                std::string s = line.substr(1); // '$'除去

                // 先頭の空白スキップ
                size_t b = s.find_first_not_of(" \t");
                if (b != std::string::npos) {
                    s = s.substr(b);
                    // "include" (case insensitive) チェック
                    if (s.size() >= 7) {
                        std::string prefix = s.substr(0, 7);
                        std::transform(prefix.begin(), prefix.end(), prefix.begin(), ::tolower);

                        if (prefix == "include") {
                            // include以降のパス部分を抽出
                            std::string path_part = s.substr(7);
                            path_part = Trim(path_part); // 前後の空白除去

                            if (path_part.empty()) {
                                ANET_SYSTEM_ERROR("Properties: Empty include path. path=" << filename.string()
                                    << " input=" << line << " expected a nonempty filename.");
                            }

                            // 囲み文字処理
                            char start_char = path_part.front();
                            char end_char = path_part.back();

                            if (start_char == '<' || start_char == '[' || start_char == '(' || start_char == '"') {
                                char expected_end = 0;
                                if (start_char == '<') expected_end = '>';
                                else if (start_char == '[') expected_end = ']';
                                else if (start_char == '(') expected_end = ')';
                                else if (start_char == '"') expected_end = '"';

                                if (end_char == expected_end) {
                                    // 囲み文字を除去
                                    path_part = path_part.substr(1, path_part.size() - 2);
                                    path_part = Trim(path_part); // 中身もトリム
                                } else {
                                    // 囲み文字が閉じられていない場合はエラー
                                    ANET_SYSTEM_ERROR("Properties: Mismatched include brackets. path=" << filename.string()
                                        << " input=" << line << " expected closing bracket=" << expected_end);
                                }
                            }

                            if (path_part.empty()) {
                                ANET_SYSTEM_ERROR("Properties: Empty filename after parsing include. path=" << filename.string()
                                    << " input=" << line << " expected a nonempty filename.");
                            }

                            // include元ファイル基準を優先し、見つからない場合だけconfig search dirを試す。
                            const std::filesystem::path include_path = path_part;
                            const auto resolved_include_path = ResolveIncludePath(include_path, parent_dir, options_);
                            if (!resolved_include_path.has_value()) {
                                ANET_SYSTEM_ERROR("Properties: Failed to open include file. path=" << include_path.string()
                                    << " from=" << filename.string()
                                    << " config_search_dirs=" << FormatPathList(GetConfigSearchDirs(options_))
                                    << " expected a readable config file.");
                            }

                            // 再帰読み込み
                            Load(*resolved_include_path, depth + 1);
                            continue; // 次の行へ
                        }
                    }
                }
            }
            // ---------------------

            // 最初の '=' だけを key/value 境界とし、':' は key 内の糖衣として扱う。
            size_t pos = line.find('=');
            if (pos == std::string::npos)
                continue;

            const bool is_default = pos > 0 && line[pos - 1] == '?';
            std::string key = NormalizePropertyKey(line.substr(0, pos - (is_default ? 1 : 0)), filename);
            if (is_default && (key.ends_with(".$") || key == "$" || key.starts_with("run.@"))) {
                ANET_SYSTEM_ERROR("Properties: default assignment is only allowed for ordinary leaves. key="
                    << key << " file=" << filename.string());
            }
            std::string value = Trim(line.substr(pos + 1));

            // 末尾 ';' を除去
            while (!value.empty() && value.back() == ';')
                value.pop_back();
            value = Trim(value);

            if (!key.empty()) {
                // 上書きで退く宣言も、選ばれない Run の中の宣言も保持する。
                for (const auto& prefix : FindSelectionSourcePrefixes(key, value)) {
                    selection_source_prefixes_.insert(prefix);
                }
                // 個別指定は後続の既定キーでも消さず、同じ強さだけ後勝ちにする。
                if (!is_default || !configData.Has(key) || default_keys_.contains(key)) {
                    configData.Set(key, value);
                    if (is_default) default_keys_.insert(key);
                    else default_keys_.erase(key);
                }
            }
        }
    }


    // ======================================================
    // 設定キーの管理
    // ======================================================

    std::string ConfigFullKeyTable::FormatKeyNotReadFromConfig(const std::string& key)
    {
        if (key.empty()) {
            ANET_SYSTEM_ERROR("ConfigFullKeyTable::FormatKeyNotReadFromConfig requires a non-empty key.");
        }
        return key + " (not read from config)";
    }

    std::string ConfigFullKeyTable::GetFullKey(const std::string& key) const
    {
        if (key.empty()) {
            ANET_SYSTEM_ERROR("ConfigFullKeyTable::GetFullKey requires a non-empty key.");
        }
        const auto found = keys_.find(key);
        return found == keys_.end() ? FormatKeyNotReadFromConfig(key) : found->second;
    }

    bool ConfigFullKeyTable::Contains(const std::string& key) const
    {
        return keys_.contains(key);
    }

    void ConfigFullKeyTable::Set(const std::string& key, std::string full_key)
    {
        keys_.insert_or_assign(key, std::move(full_key));
    }

    ConfigFullKeyTable ConfigFullKeyTable::Extract(const std::string& prefix) const
    {
        if (prefix.empty()) return *this;
        ConfigFullKeyTable result;
        const auto start = prefix + ".";
        for (const auto& [key, full_key] : keys_) {
            if (key.starts_with(start)) result.Set(key.substr(start.size()), full_key);
        }
        return result;
    }

    void ConfigFullKeyTable::CopyFieldFrom(const std::string& key, const ConfigFullKeyTable& source,
        const std::string& source_key)
    {
        const auto found = source.keys_.find(source_key);
        if (found == source.keys_.end()) {
            keys_.erase(key);
        } else {
            keys_.insert_or_assign(key, found->second);
        }
    }


    // ======================================================
    // ---- Config ----
    // ======================================================

    Config::Config(const std::string& default_prefix)
        : default_prefix_(default_prefix)
    {
    }

    Config::Config(const ConfigData& config_data, const std::string& default_prefix)
        : default_prefix_(default_prefix)
    {
    }

    Config::Config(const ConfigData& config_data, const std::string& default_prefix, const std::string& override_prefix)
        : default_prefix_(default_prefix)
        , override_prefix_(override_prefix)
    {
        ;
    }

    ConfigData Config::MakeReadScope(const ConfigData& config_data, const std::string& key) const
    {
        const auto default_key = MakeDefaultConfigKey(key);
        auto scope = config_data.CreateReadScope(default_key);
        if (!override_prefix_.empty()) {
            const auto override_key = MakeOverrideConfigKey(key);
            if (override_key != default_key) scope.MergeFromChecked(config_data.CreateReadScope(override_key));
        }
        return scope;
    }

    ConfigData Config::GetScopedConfigData() const
    {
        // override が指定されたインスタンスは、実際に設定が注入されたスコープを採用する。
        const auto& scope = override_prefix_.empty() ? default_prefix_ : override_prefix_;

        // Config 内部の相対キーを、ダンプや親モジュールで衝突しない完全キーへ戻す。
        ConfigData scoped_config_data;
        for (const auto& [key, value] : my_config_data_.Map()) {
            scoped_config_data.Set(scope.empty() ? key : scope + "." + key, value);
        }
        return scoped_config_data;
    }

    std::string Config::ToString() const
    {
        return ToJson().dump(2);
    }

    std::string Config::ToConfigString() const
    {
        std::ostringstream oss;

        auto json = round_numbers(my_config_json_);
        for (auto kv : my_config_data_.Map()) {
            auto key = kv.first;
            auto value = json[key];
            if (value.is_array()) {
                oss << default_prefix_ << "." << key << " =";
                for (auto& v : value) {
                    if (v.is_string()) {
                        oss << " " << v.get<std::string>();
                    } else {
                        oss << " " << v;
                    }
                }
                oss << std::endl;

                //    json arr = json::array();
                //for (auto& v : j) arr.push_back(round_numbers(v, precision));
            } else if (value.is_string()) {
                oss << default_prefix_ << "." << key << " = " << value.get<std::string>() << std::endl;
            } else {
                oss << default_prefix_ << "." << key << " = " << value << std::endl;
            }
        }

        return oss.str();
    }


    // ======================================================
    // ---- ConfigManager ----
    // ======================================================

    ConfigManager::ConfigManager(
        const std::filesystem::path& filePath,
        const wxCmdLineParser* cmdLine,
        ConfigManagerOptions options)
        : options_(options)
    {
        // ベース読み込み
        LoadFromFile(filePath);

        // 呼出側が確定した設定と追加ファイルを、ベース設定へ順番に重ねる。
        ConfigData config_data(map_);
        config_data.OverwriteFrom(options_.injected_config);
        for (const auto& [key, value] : options_.injected_config.Map()) {
            default_keys_.erase(key);
            for (const auto& prefix : FindSelectionSourcePrefixes(key, value)) {
                selection_source_prefixes_.insert(prefix);
            }
        }
        map_ = config_data.Map();
        for (const auto& overwrite_config_path : options_.overwrite_config_paths) {
            OverwriteFromFile(overwrite_config_path);
        }

        // CLI は一度だけ読み、全キーの第1相と実効 leaf の第2相を resolver 内で適用する。
        const auto cli_overrides = cmdLine
            ? ReadCmdLineOverrides(*cmdLine)
            : ConfigData::MapType{};
        auto resolved = detail::ConfigResolver::Resolve(map_, cli_overrides, default_keys_);
        map_ = std::move(resolved.effective_map);
        default_keys_.clear();
        resolution_json_ = std::move(resolved.resolution_json);
        effective_config_ = ConfigData(map_);
        for (const auto& prefix : selection_source_prefixes_) effective_config_.MarkInventory(prefix);
    }

    void ConfigManager::LoadFromFile(const std::filesystem::path& filePath)
    {
        const auto resolved_path = ResolveMainConfigPath(filePath, options_);
        Properties props(resolved_path, options_);
        map_ = props.ToConfigData().Map();
        default_keys_ = props.DefaultKeys();
        selection_source_prefixes_ = props.SelectionSourcePrefixes();
    }

    void ConfigManager::OverwriteFromFile(const std::filesystem::path& filePath)
    {
        const auto resolved_path = ResolveMainConfigPath(filePath, options_);
        const Properties props(resolved_path, options_);
        selection_source_prefixes_.insert(
            props.SelectionSourcePrefixes().begin(), props.SelectionSourcePrefixes().end());
        // 別ファイル間でも通常入力の強弱を保ったまま合成する。
        const auto config_data = props.ToConfigData();
        for (const auto& [key, value] : config_data.Map()) {
            const bool is_default = props.DefaultKeys().contains(key);
            if (!is_default || !map_.Has(key) || default_keys_.contains(key)) {
                map_.Set(key, value);
                if (is_default) default_keys_.insert(key);
                else default_keys_.erase(key);
            }
        }
    }

    ConfigData::MapType ConfigManager::ReadCmdLineOverrides(const wxCmdLineParser& cmdLine)
    {
        // 例: agent.lr=0.001 をパラメータとして渡す
        // executable agent.lr=0.001 train.max_steps=20000
        ConfigData::MapType overrides;
        const int count = cmdLine.GetParamCount();
        for (int i = 0; i < count; ++i) {
            wxString s = cmdLine.GetParam(i);
            std::string p = std::string(s.mb_str());

            const auto pos = p.find('=');
            if (pos == std::string::npos) continue;
            if (pos > 0 && p[pos - 1] == '?') {
                ANET_SYSTEM_ERROR("ConfigManager: default assignment is not allowed on command line. argument=" << p);
            }

            const std::string key = NormalizePropertyKey(
                p.substr(0, pos),
                "<command-line>");
            const std::string val = p.substr(pos + 1);

            if (!key.empty()) {
                for (const auto& prefix : FindSelectionSourcePrefixes(key, val)) {
                    selection_source_prefixes_.insert(prefix);
                }
                overrides.Set(key, val);
            }
        }
        return overrides;
    }

} // namespace anet
