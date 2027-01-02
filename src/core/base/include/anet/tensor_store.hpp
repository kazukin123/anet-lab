#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include "anet/common.hpp"

namespace anet {

    struct LaneTimeIndex {
        int64_t lane;
        int64_t time;
    };

    /// 値を指定しなければ、開始より前を開始の行で埋める。
    struct SeriesFill {
        std::optional<double> constant;
        bool operator==(const SeriesFill&) const = default;
    };

    /// 基準点からの相対位置で列を切り出し、束で使う名前を指定する。
    struct SeriesRange {
        std::string key;
        std::string name;
        int64_t first = 0;
        int64_t last = 0;
        SeriesFill fill;

        bool operator==(const SeriesRange&) const = default;
    };

    /// 範囲付きの列と基準点の観測を組み合わせ、束の spec を作る。
    TensorSpecMap MakeSeriesSpecs(const TensorSpecMap& input_specs, const TensorSpecMap& extra_specs,
        std::span<const SeriesRange> ranges);

    int GetSeriesLookback(std::span<const SeriesRange> ranges);

    enum class SpecMatch { ShapeAndDtype, All };

    void RequireSameSpecs(const TensorSpecMap& expected, const TensorSpecMap& actual,
        SpecMatch match, std::string_view context);

    /// 履歴を持たない呼び出し側が、開始直後の一行から束を作る。
    TensorDict MakeStartSeries(const TensorDict& row, const TensorSpecMap& extra_specs,
        std::span<const SeriesRange> ranges);

    /// 同じキー・型・形・device の lane 一式を時系列にため、指定した位置をまとめて読む。
    class LaneTimeTensorStore {
    public:
        explicit LaneTimeTensorStore(int64_t capacity, bool overwrite_oldest = false, int64_t lane_count = 0);
        LaneTimeTensorStore(const LaneTimeTensorStore&) = delete;
        LaneTimeTensorStore& operator=(const LaneTimeTensorStore&) = delete;
        LaneTimeTensorStore(LaneTimeTensorStore&&) = default;
        LaneTimeTensorStore& operator=(LaneTimeTensorStore&&) = default;

        void Append(const TensorDict& lanes);
        void Append(const TensorDict& lanes, std::span<const uint8_t> history_starts);
        /// rows の各行を対応する lane の次の時刻に書く。各 lane は 1 回につき 1 行まで。
        void AppendRows(const TensorDict& rows, std::span<const int64_t> lane_ids,
            std::span<const uint8_t> history_starts);
        void ReplaceLane(int64_t lane, const TensorDict& rows, std::span<const uint8_t> history_starts);
        void Write(const std::string& key, std::span<const LaneTimeIndex> at, const torch::Tensor& values);
        void AddKey(const std::string& key, const torch::Tensor& row);
        TensorDict Gather(std::span<const LaneTimeIndex> indices) const;
        TensorDict Gather(std::span<const LaneTimeIndex> indices, std::span<const std::string> keys) const;
        TensorDict Take(std::span<const LaneTimeIndex> bases, std::span<const std::string> frame_keys,
            std::span<const SeriesRange> ranges) const;
        int64_t GetLatestTime(int64_t lane) const;
        bool IsHistoryStart(const LaneTimeIndex& at) const;
        /// たまっている範囲の全体を [時刻, lane, ...] の形で返す。保存領域を共有し、複製しない。
        /// 返した値は、次の Append や Clear のあとに中身が変わりうる。
        TensorDict GetAll() const;
        void Clear();
        int64_t GetTimeCount() const;
    private:
        void ConfigureLanes(int64_t lane_count);
        void AppendLanes(const TensorDict& lanes, std::optional<std::span<const uint8_t>> history_starts);
        void PrepareRows(const TensorDict& rows, int64_t row_count, int64_t lane_count, bool has_row_axis);
        torch::Tensor AllocateColumn(int64_t lane_count, torch::IntArrayRef row_shape,
            const torch::Tensor& example, bool zero) const;
        void RequireCanAppend(int64_t time) const;
        void RequireLane(int64_t lane) const;
        int64_t GetPhysicalIndex(const LaneTimeIndex& at) const;
    private:
        int64_t capacity_;
        bool overwrite_oldest_;
        bool has_schema_ = false;
        int64_t lane_count_ = 0;
        std::vector<int64_t> lane_times_;
        std::vector<uint8_t> history_starts_;
        TensorDict storage_;
        std::unordered_set<std::string> optional_keys_;
    };

} // namespace anet
