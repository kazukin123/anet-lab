// anet/str_util.hpp

#pragma once

#include <string>
#include <vector>
#include <algorithm>
#include <cctype>

namespace anet {

    // ----- trim -----
    inline std::string TrimCopy(const std::string & s) {
        const auto is_space = [](unsigned char byte) { return std::isspace(byte) != 0; };
        auto begin = std::find_if_not(s.begin(), s.end(), is_space);
        auto end = std::find_if_not(s.rbegin(), s.rend(), is_space).base();
        if (begin >= end) return "";
        return std::string(begin, end);
    }

    // ----- find: 複数 delimiter のうち最小位置のものを探す -----
    inline std::pair<size_t, size_t> FindDelim(const std::string & s,
        size_t start,
        const std::vector<std::string>&delims)
    {
        size_t pos = std::string::npos;
        size_t len = 0;

        for (const auto& d : delims) {
            size_t p = s.find(d, start);
            if (p != std::string::npos && (pos == std::string::npos || p < pos)) {
                pos = p;
                len = d.length();
            }
        }
        return { pos, len };    // 見つかった位置と、その長さ
    }

    std::vector<std::string> Split(const std::string& s, const std::vector<std::string>& delimiters,bool trim);

    /// `>` と空白で並びを読み、丸括弧で囲んだ部分は一つの名前に保つ。
    std::vector<std::string> SplitPipelineString(const std::string& text);


    // ======================================================
    // 接頭辞と接尾辞
    // ======================================================

    inline bool StartsWith(const std::string& str, const std::string& prefix)
    {
        return str.size() >= prefix.size() && str.compare(0, prefix.size(), prefix) == 0;
    }

    inline bool StartsWith(const std::string& str, const char* prefix)
    {
        return StartsWith(str, std::string(prefix));
    }

    inline bool EndsWith(const std::string& str, const std::string& suffix)
    {
        if (str.size() < suffix.size()) return false;
        return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    inline bool EndsWith(const std::string& str, const char* suffix)
    {
        return EndsWith(str, std::string(suffix));
    }

    inline std::string RemoveSuffix(const std::string& str, const std::string& keyword)
    {
        if (EndsWith(str, keyword)) {
            return str.substr(0, str.size() - keyword.size());
        }
        return str;
    }

    inline std::string RemovePrefix(const std::string& str, const std::string& prefix)
    {
        if (str.rfind(prefix, 0) == 0) { // a の先頭に b がある?
            return str.substr(prefix.size());
        }
        return str; // 先頭にない場合はそのまま
    }


    // ======================================================
    // 文字列の抽出と置換
    // ======================================================

    std::string ExtractBetween(const std::string& src, const char* prefix, const char* suffix);
    std::string ReplaceAll(std::string str, const std::string& from, const std::string& to);


    // ======================================================
    // 文字列の書式と変換
    // ======================================================

    std::string FormatWithCommas(uint64_t value);

    inline std::string ToLower(const std::string& str)
    {
        std::string result = str;
        std::transform(result.begin(), result.end(), result.begin(),
            [](unsigned char c) { return std::tolower(c); });
        return result;
	}
}
