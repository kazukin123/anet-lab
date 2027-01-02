#include "anet/tensor_store.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "anet/diag.hpp"
#include "anet/profile.hpp"

using namespace anet;

LaneTimeTensorStore::LaneTimeTensorStore(int64_t capacity, bool overwrite_oldest, int64_t lane_count)
    : capacity_(capacity), overwrite_oldest_(overwrite_oldest)
{
    if (capacity <= 0)
        ANET_SYSTEM_ERROR("Invalid tensor store capacity=" << capacity << "; expected integer > 0.");
    if (lane_count < 0)
        ANET_SYSTEM_ERROR("Invalid tensor store lane count=" << lane_count << "; expected >= 0.");
    if (lane_count > 0) ConfigureLanes(lane_count);
}

void LaneTimeTensorStore::ConfigureLanes(int64_t lane_count)
{
    if (lane_count > std::numeric_limits<int64_t>::max() / capacity_)
        ANET_SYSTEM_ERROR("Tensor store lanes=" << lane_count << " and capacity=" << capacity_
            << "; expected their product to fit in int64_t.");
    lane_times_.assign(lane_count, 0);
    history_starts_.assign(lane_count * capacity_, 0);
    lane_count_ = lane_count;
}

void LaneTimeTensorStore::RequireCanAppend(int64_t time) const
{
    if (!overwrite_oldest_ && time >= capacity_)
        ANET_SYSTEM_ERROR("Tensor store time=" << time << " exceeds capacity=" << capacity_ << ".");
    if (time == std::numeric_limits<int64_t>::max())
        ANET_SYSTEM_ERROR("Tensor store time cannot advance beyond " << time << ".");
}

void LaneTimeTensorStore::PrepareRows(const TensorDict& rows, int64_t row_count, int64_t lane_count, bool has_row_axis)
{
    if (rows.empty() && storage_.empty())
        ANET_SYSTEM_ERROR("Invalid tensor store input; expected at least one tensor key.");
    // 上書きや差し替えの前に全列を検査し、不正な入力で残っている行を壊さない。
    size_t required_count = 0;
    for (const auto& [key, value] : rows) {
        if (!value.defined() || value.layout() != torch::kStrided
            || (has_row_axis && (value.dim() == 0 || value.size(0) != row_count)))
            ANET_SYSTEM_ERROR("Invalid tensor store input key=" << key
                << "; expected a strided tensor for " << row_count << " rows.");
        if (!optional_keys_.contains(key)) ++required_count;
        const auto stored = storage_.Get(key);
        if (!stored && !has_schema_) continue;
        const auto row_shape = has_row_axis ? value.sizes().slice(1) : value.sizes();
        if (!stored || stored->sizes().slice(2) != row_shape
            || stored->scalar_type() != value.scalar_type() || stored->device() != value.device())
            ANET_SYSTEM_ERROR("Invalid tensor store input key=" << key << " shape=" << value.sizes()
                << " dtype=" << value.scalar_type() << " device=" << value.device()
                << "; expected the key, shape, dtype and device from the first append.");
    }
    if (has_schema_ && required_count != storage_.size() - optional_keys_.size())
        ANET_SYSTEM_ERROR("Invalid tensor store required key count=" << required_count << "; expected "
            << storage_.size() - optional_keys_.size() << ".");

    if (!has_schema_) {
        TensorDict allocated = storage_;
        for (const auto& [key, value] : rows) {
            if (allocated.Contains(key)) continue;
            const auto row_shape = has_row_axis ? value.sizes().slice(1) : value.sizes();
            allocated.Set(key, AllocateColumn(lane_count, row_shape, value, false));
        }
        if (lane_count_ == 0) ConfigureLanes(lane_count);
        storage_ = std::move(allocated);
        has_schema_ = true;
    }
}

torch::Tensor LaneTimeTensorStore::AllocateColumn(int64_t lane_count, torch::IntArrayRef row_shape,
    const torch::Tensor& example, bool zero) const
{
    std::vector<int64_t> shape{capacity_, lane_count};
    shape.insert(shape.end(), row_shape.begin(), row_shape.end());
    const auto options = example.options().pinned_memory(example.is_pinned());
    return zero ? torch::zeros(shape, options) : torch::empty(shape, options);
}

void LaneTimeTensorStore::Append(const TensorDict& lanes)
{
    AppendLanes(lanes, std::nullopt);
}

void LaneTimeTensorStore::Append(const TensorDict& lanes, std::span<const uint8_t> history_starts)
{
    AppendLanes(lanes, history_starts);
}

void LaneTimeTensorStore::AppendLanes(const TensorDict& lanes, std::optional<std::span<const uint8_t>> history_starts)
{
    auto lane_count = lane_count_;
    if (lane_count == 0) {
        if (lanes.empty() || !lanes.begin()->second.defined() || lanes.begin()->second.dim() == 0
            || lanes.begin()->second.size(0) == 0)
            ANET_SYSTEM_ERROR("Invalid tensor store input; expected at least one tensor with a nonempty lane axis.");
        lane_count = lanes.begin()->second.size(0);
    }
    if (history_starts && history_starts->size() != static_cast<size_t>(lane_count))
        ANET_SYSTEM_ERROR("Tensor store start mark count=" << history_starts->size()
            << "; expected " << lane_count << ".");
    for (const auto time : lane_times_) RequireCanAppend(time);

    torch::NoGradGuard no_grad;
    PrepareRows(lanes, lane_count, lane_count, true);

    // 全 lane の時刻がそろう通常経路では、列ごとに一度で書く。
    const auto first_slot = lane_times_.front() % capacity_;
    const auto same_slot = std::ranges::all_of(lane_times_, [this, first_slot](int64_t time) {
        return time % capacity_ == first_slot;
    });
    for (const auto& [key, stored] : storage_) {
        const auto value = lanes.Get(key);
        if (same_slot) {
            auto target = stored.select(0, first_slot);
            if (value) target.copy_(*value);
            else target.zero_();
            continue;
        }
        for (int64_t lane = 0; lane < lane_count_; ++lane) {
            auto target = stored.select(0, lane_times_[lane] % capacity_).select(0, lane);
            if (value) target.copy_(value->select(0, lane));
            else target.zero_();
        }
    }
    for (int64_t lane = 0; lane < lane_count_; ++lane) {
        const auto slot = lane_times_[lane] % capacity_;
        history_starts_[slot * lane_count_ + lane] = history_starts ? (*history_starts)[lane] : 0;
        ++lane_times_[lane];
    }
}

void LaneTimeTensorStore::AppendRows(const TensorDict& rows, std::span<const int64_t> lane_ids,
    std::span<const uint8_t> history_starts)
{
    ANET_PROFILE_SCOPE(append_rows);
    const auto count = static_cast<int64_t>(lane_ids.size());
    if (history_starts.size() != lane_ids.size() || (rows.empty() && count != 0))
        ANET_SYSTEM_ERROR("Expected one row and start mark per destination, lanes=" << count
            << " marks=" << history_starts.size() << " keys=" << rows.size());
    for (const auto& [key, value] : rows) {
        if (!value.defined() || value.dim() == 0 || value.size(0) != count)
            ANET_SYSTEM_ERROR("Invalid row axis for key=" << key << "; expected rows=" << count);
    }
    if (count == 0) return;

    // 全行が書けることを確認してから初回の列を確定する。
    std::vector<uint8_t> seen(lane_count_);
    std::vector<int64_t> positions;
    positions.reserve(count);
    for (auto lane : lane_ids) {
        RequireLane(lane);
        if (seen[lane]) ANET_SYSTEM_ERROR("Duplicate tensor store lane=" << lane << "; expected distinct lanes.");
        seen[lane] = 1;
        positions.push_back((lane_times_[lane] % capacity_) * lane_count_ + lane);
    }
    for (auto lane : lane_ids) RequireCanAppend(lane_times_[lane]);
    torch::NoGradGuard no_grad;
    PrepareRows(rows, count, lane_count_, true);

    // GetAll のビューは別の列とも共有できる。上書き前に共有した入力だけを退避する。
    std::unordered_set<const void*> destinations;
    for (const auto& [key, stored] : storage_) destinations.insert(stored.storage().data());
    TensorDict snapshots;
    for (const auto& [key, value] : rows) {
        if (destinations.contains(value.storage().data())) snapshots.Set(key, value.clone());
    }
    torch::Tensor indices;
    for (const auto& [key, stored] : storage_) {
        const auto source = snapshots.Contains(key) ? snapshots.Get(key) : rows.Get(key);
        if (stored.is_cpu() && stored.is_contiguous()
            && (!source || (source->is_contiguous() && !source->is_conj() && !source->is_neg()))) {
            const auto bytes = stored.nbytes() / capacity_ / lane_count_;
            if (bytes == 0) continue;
            auto* dest = static_cast<unsigned char*>(stored.mutable_data_ptr());
            const auto* data = source ? static_cast<const unsigned char*>(source->const_data_ptr()) : nullptr;
            for (int64_t i = 0; i < count; ++i) {
                auto* target = dest + positions[i] * bytes;
                if (data) std::memcpy(target, data + i * bytes, bytes);
                else std::memset(target, 0, bytes);
            }
            continue;
        }

        // 同じ device の列で書き込み位置を共有し、GPU へは非同期でまとめて送る。
        if (!indices.defined() || indices.device() != stored.device()) {
            auto host = torch::empty({count}, torch::TensorOptions().dtype(torch::kLong).pinned_memory(stored.is_cuda()));
            std::copy(positions.begin(), positions.end(), host.data_ptr<int64_t>());
            indices = host.to(stored.device(), true);
        }
        auto column = stored.flatten(0, 1);
        if (source) column.index_copy_(0, indices, *source);
        else column.index_fill_(0, indices, 0);
    }
    for (int64_t i = 0; i < count; ++i) {
        history_starts_[positions[i]] = history_starts[i];
        ++lane_times_[lane_ids[i]];
    }
}

void LaneTimeTensorStore::ReplaceLane(int64_t lane, const TensorDict& rows, std::span<const uint8_t> history_starts)
{
    RequireLane(lane);
    const auto count = static_cast<int64_t>(history_starts.size());
    if (count <= 0 || count > capacity_)
        ANET_SYSTEM_ERROR("Invalid tensor store replacement row count=" << count << "; expected [1, " << capacity_
            << "].");

    torch::NoGradGuard no_grad;
    PrepareRows(rows, count, lane_count_, true);
    // 差し替えた lane は、渡された最初の行を時刻 0 として読み直せる。
    for (const auto& [key, stored] : storage_) {
        auto target = stored.narrow(0, 0, count).select(1, lane);
        if (const auto value = rows.Get(key)) target.copy_(*value);
        else target.zero_();
    }
    for (int64_t time = 0; time < count; ++time)
        history_starts_[time * lane_count_ + lane] = history_starts[time];
    lane_times_[lane] = count;
}

void LaneTimeTensorStore::AddKey(const std::string& key, const torch::Tensor& row)
{
    if (lane_count_ == 0 || !row.defined() || row.layout() != torch::kStrided || storage_.Contains(key))
        ANET_SYSTEM_ERROR("Cannot add tensor store key=" << key << "; expected a new strided column with known lanes.");

    // すでに書かれた行も、列を省いた行と同じ値から始める。
    const auto allocated = AllocateColumn(lane_count_, row.sizes(), row, true);
    storage_.Set(key, allocated);
    optional_keys_.insert(key);
}

void LaneTimeTensorStore::Write(const std::string& key, std::span<const LaneTimeIndex> at,
    const torch::Tensor& values)
{
    ANET_PROFILE_SCOPE(write_rows);
    const auto column = storage_.Get(key);
    if (!column || !values.defined() || values.layout() != torch::kStrided || values.dim() == 0
        || values.size(0) != static_cast<int64_t>(at.size()) || values.sizes().slice(1) != column->sizes().slice(2)
        || values.scalar_type() != column->scalar_type() || values.device() != column->device())
        ANET_SYSTEM_ERROR("Invalid tensor store write key=" << key << ", positions=" << at.size()
            << "; expected values with the stored column's shape, dtype and device.");

    // Actor が同じ時刻の全 lane に行動を戻す場合は、位置の転送を省く。
    if (!at.empty() && at.size() == static_cast<size_t>(lane_count_)) {
        const auto time = at.front().time;
        int64_t lane = 0;
        for (const auto& position : at) {
            if (position.time != time || position.lane != lane) break;
            GetPhysicalIndex(position);
            ++lane;
        }
        if (lane == lane_count_) {
            torch::NoGradGuard no_grad;
            column->select(0, time % capacity_).copy_(values);
            return;
        }
    }

    // 全位置を先に確認し、同じ位置が複数あれば指定順で最後の値を残す。
    std::vector<int64_t> indices;
    indices.reserve(at.size());
    std::unordered_map<int64_t, int64_t> last_rows;
    last_rows.reserve(at.size());
    for (size_t row = 0; row < at.size(); ++row) {
        const auto index = GetPhysicalIndex(at[row]);
        indices.push_back(index);
        last_rows.insert_or_assign(index, static_cast<int64_t>(row));
    }
    const auto device = values.device();
    const auto to_device = [device](const std::vector<int64_t>& rows) {
        const auto cpu = torch::tensor(rows, torch::kLong);
        if (device.is_cpu()) return cpu;
        return device.is_cuda() ? cpu.pin_memory().to(device, true) : cpu.to(device);
    };

    auto source = values;
    if (last_rows.size() != indices.size()) {
        indices.clear();
        std::vector<int64_t> rows;
        rows.reserve(last_rows.size());
        for (const auto& [index, row] : last_rows) {
            indices.push_back(index);
            rows.push_back(row);
        }
        source = values.index_select(0, to_device(rows));
    }
    torch::NoGradGuard no_grad;
    column->flatten(0, 1).index_copy_(0, to_device(indices), source);
}

void LaneTimeTensorStore::RequireLane(int64_t lane) const
{
    if (lane < 0 || lane >= lane_count_)
        ANET_SYSTEM_ERROR("Invalid tensor store lane=" << lane << "; expected [0, " << lane_count_ << ").");
}

int64_t LaneTimeTensorStore::GetLatestTime(int64_t lane) const
{
    RequireLane(lane);
    return lane_times_[lane] - 1;
}

int64_t LaneTimeTensorStore::GetPhysicalIndex(const LaneTimeIndex& at) const
{
    RequireLane(at.lane);
    const auto end = lane_times_[at.lane];
    const auto oldest = std::max<int64_t>(0, end - capacity_);
    if (at.time < oldest || at.time >= end)
        ANET_SYSTEM_ERROR("Invalid tensor store index time=" << at.time << " lane=" << at.lane
            << "; expected time in [" << oldest << ", " << end << ").");
    return (at.time % capacity_) * lane_count_ + at.lane;
}

bool LaneTimeTensorStore::IsHistoryStart(const LaneTimeIndex& at) const
{
    return history_starts_[GetPhysicalIndex(at)] != 0;
}

TensorDict LaneTimeTensorStore::Gather(std::span<const LaneTimeIndex> indices) const
{
    std::vector<std::string> keys;
    keys.reserve(storage_.size());
    for (const auto& [key, _] : storage_) keys.push_back(key);
    return Gather(indices, keys);
}

TensorDict LaneTimeTensorStore::Gather(std::span<const LaneTimeIndex> indices, std::span<const std::string> keys) const
{
    // たまっている範囲を確認し、時間軸と lane 軸をまとめた番号を作る。
    std::vector<int64_t> flat_indices;
    flat_indices.reserve(indices.size());
    for (const auto& index : indices) flat_indices.push_back(GetPhysicalIndex(index));
    const auto selection = torch::tensor(flat_indices, torch::kLong);
    // CUDA へは固定メモリから device ごとに一度だけ番号を送る。
    torch::Tensor pinned_selection;
    std::unordered_map<torch::Device, torch::Tensor> device_selections;
    TensorDict result;
    for (const auto& key : keys) {
        const auto column = storage_.Get(key);
        if (!column) ANET_SYSTEM_ERROR("Invalid tensor store read key=" << key << "; expected a stored column.");
        const auto& value = *column;
        const auto device = value.device();
        // どのキーも同じ番号順で選び、元の device 上に結果を得る。
        if (device.is_cpu()) {
            result.Set(key, value.flatten(0, 1).index_select(0, selection));
            continue;
        }
        const auto [pos, inserted] = device_selections.try_emplace(device);
        if (inserted) {
            if (device.is_cuda() && !pinned_selection.defined())
                pinned_selection = selection.pin_memory();
            pos->second = device.is_cuda() ? pinned_selection.to(device, true) : selection.to(device);
        }
        result.Set(key, value.flatten(0, 1).index_select(0, pos->second));
    }
    return result;
}

static int64_t GetRangeLength(const SeriesRange& range)
{
    const auto distance = static_cast<uint64_t>(range.last) - static_cast<uint64_t>(range.first);
    if (range.first > range.last || distance >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        ANET_SYSTEM_ERROR("Invalid series range name=" << range.name << " first=" << range.first
            << " last=" << range.last << "; expected an ordered range with a representable length.");
    return static_cast<int64_t>(distance) + 1;
}

TensorSpecMap anet::MakeSeriesSpecs(const TensorSpecMap& input_specs, const TensorSpecMap& extra_specs,
    std::span<const SeriesRange> ranges)
{
    auto specs = input_specs;
    for (const auto& range : ranges) {
        if (range.key != range.name && input_specs.contains(range.name))
            ANET_SYSTEM_ERROR("Series name=" << range.name << " cannot replace a frame key with column=" << range.key
                << ".");
        // 列の spec は、束の中で付ける名前にかかわらず元の列の名前で引く。
        const auto input = input_specs.find(range.key);
        const auto extra = extra_specs.find(range.key);
        if (input == input_specs.end() && extra == extra_specs.end())
            ANET_SYSTEM_ERROR("Invalid series key=" << range.key << "; expected a supplied column spec.");
        auto spec = input != input_specs.end() ? input->second : extra->second;
        spec.shape.insert(spec.shape.begin(), GetRangeLength(range));
        spec.has_stack_axis = true;
        if (spec.IsDiscrete() && range.fill.constant == -1) spec.min_values = {-1};
        specs.insert_or_assign(range.name, std::move(spec));
    }
    return specs;
}

int anet::GetSeriesLookback(std::span<const SeriesRange> ranges)
{
    int lookback = 0;
    for (const auto& range : ranges) {
        if (range.first > range.last || range.last > 0 || range.first <= -std::numeric_limits<int>::max()) {
            ANET_SYSTEM_ERROR("Invalid series name=" << range.name << " first=" << range.first
                << " last=" << range.last << "; expected an ordered history range ending at or before the base.");
        }
        lookback = std::max(lookback, -static_cast<int>(range.first));
    }
    return lookback;
}

void anet::RequireSameSpecs(const TensorSpecMap& expected, const TensorSpecMap& actual,
    SpecMatch match, std::string_view context)
{
    if (expected.size() != actual.size()) {
        ANET_SYSTEM_ERROR(context << " has " << actual.size() << " keys; expected " << expected.size() << ".");
    }
    for (const auto& [key, spec] : expected) {
        const auto found = actual.find(key);
        if (found == actual.end()) {
            ANET_SYSTEM_ERROR(context << " is missing expected key='" << key << "'.");
        }
        const auto& provided = found->second;
        if (provided.shape != spec.shape || provided.dtype != spec.dtype ||
            (match == SpecMatch::All && (provided.type != spec.type || provided.scale != spec.scale ||
                provided.has_stack_axis != spec.has_stack_axis || provided.num_classes != spec.num_classes ||
                provided.labels != spec.labels || provided.min_values != spec.min_values ||
                provided.max_values != spec.max_values))) {
            ANET_SYSTEM_ERROR(context << " differs from the expected spec for key='" << key << "'.");
        }
    }
}

TensorDict anet::MakeStartSeries(const TensorDict& row, const TensorSpecMap& extra_specs,
    std::span<const SeriesRange> ranges)
{
    if (ranges.empty()) return row;
    if (row.empty() || !row.begin()->second.defined() || row.begin()->second.dim() == 0)
        ANET_SYSTEM_ERROR("Invalid start series frame; expected at least one tensor with a batch axis.");
    const auto& first = row.begin()->second;
    auto result = row;

    // 基準点だけが実データで、それより前は範囲ごとの指定で埋める。
    for (const auto& range : ranges) {
        const auto length = GetRangeLength(range);
        if (range.last > 0)
            ANET_SYSTEM_ERROR("Invalid start series name=" << range.name << " last=" << range.last
                << "; expected a range ending at or before the base.");
        if (const auto source = row.Get(range.key)) {
            if (!source->defined() || source->dim() == 0 || source->size(0) != first.size(0))
                ANET_SYSTEM_ERROR("Invalid start series key=" << range.key << "; expected a frame with "
                    << first.size(0) << " rows.");
            auto shape = source->sizes().vec();
            shape.insert(shape.begin() + 1, length);
            if (range.fill.constant) {
                auto values = torch::full(shape, *range.fill.constant, source->options());
                if (range.last == 0) values.select(1, length - 1).copy_(*source);
                result.Set(range.name, std::move(values));
            } else {
                result.Set(range.name, source->unsqueeze(1).expand(shape));
            }
            continue;
        }
        const auto extra = extra_specs.find(range.key);
        if (extra == extra_specs.end() || range.last == 0 || !range.fill.constant)
            ANET_SYSTEM_ERROR("Invalid start series key=" << range.key
                << "; a missing source requires a column spec and constant padding before the base.");
        std::vector<int64_t> shape{first.size(0), length};
        shape.insert(shape.end(), extra->second.shape.begin(), extra->second.shape.end());
        result.Set(range.name, torch::full(shape, *range.fill.constant, first.options().dtype(extra->second.dtype)));
    }
    return result;
}

TensorDict LaneTimeTensorStore::Take(std::span<const LaneTimeIndex> bases, std::span<const std::string> frame_keys,
    std::span<const SeriesRange> ranges) const
{
    ANET_PROFILE_SCOPE(take_series);
    // 名前を持たない観測は、基準点の行をそのまま返す。
    std::vector<std::string> single_keys;
    for (const auto& key : frame_keys) {
        if (std::ranges::find(ranges, key, &SeriesRange::name) == ranges.end()) single_keys.push_back(key);
    }
    TensorDict result;
    if (!single_keys.empty() || ranges.empty()) {
        result = Gather(bases, single_keys);
    } else {
        // Gather を省く場合も、相対時刻の計算に入る前に基準点を検査する。
        for (const auto& base : bases) GetPhysicalIndex(base);
    }
    for (const auto& range : ranges) {
        const auto length = GetRangeLength(range);
        if (bases.size() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / length))
            ANET_SYSTEM_ERROR("Series range name=" << range.name << " is too large for " << bases.size() << " bases.");
        std::vector<LaneTimeIndex> positions;
        std::vector<uint8_t> padding;
        positions.reserve(bases.size() * length);
        if (range.fill.constant) padding.reserve(positions.capacity());
        bool has_padding = false;

        // 基準点から古い方へ調べ、開始を見つけたら、それより前の行を読まずに埋める。
        for (const auto& base : bases) {
            if (range.last > std::numeric_limits<int64_t>::max() - base.time)
                ANET_SYSTEM_ERROR("Series range name=" << range.name << " overflows at time=" << base.time << ".");
            const auto first = base.time + range.first;
            int64_t start = -1;
            for (auto time = base.time; time >= first; --time) {
                if (!IsHistoryStart({.lane = base.lane, .time = time})) continue;
                start = time;
                break;
            }
            for (int64_t step = 0; step < length; ++step) {
                const auto time = first + step;
                const bool pad = start >= 0 && time < start;
                positions.push_back({.lane = base.lane, .time = pad ? start : time});
                if (range.fill.constant) {
                    padding.push_back(pad);
                    has_padding |= pad;
                }
            }
        }

        // 位置の列をまとめて取り出し、系列の長さを独立した軸にする。
        const std::array<std::string, 1> keys{range.key};
        auto selected = Gather(positions, keys).At(range.key);
        if (has_padding) {
            std::vector<int64_t> mask_shape(selected.dim(), 1);
            mask_shape.front() = selected.size(0);
            auto mask = torch::tensor(padding, torch::kUInt8).to(torch::kBool).reshape(mask_shape);
            if (selected.is_cuda()) mask = mask.pin_memory().to(selected.device(), true);
            else if (!selected.device().is_cpu()) mask = mask.to(selected.device());
            selected.masked_fill_(mask, *range.fill.constant);
        }
        auto shape = selected.sizes().vec();
        shape.front() = length;
        shape.insert(shape.begin(), static_cast<int64_t>(bases.size()));
        result.Set(range.name, selected.reshape(shape));
    }
    return result;
}

TensorDict LaneTimeTensorStore::GetAll() const
{
    const auto count = GetTimeCount();
    if (count == 0)
        ANET_SYSTEM_ERROR("Tensor store is empty; expected at least one appended time.");
    // 保存領域のうち、たまっている時刻の範囲だけを見せる。先頭からの連続した範囲なので、複製は要らない。
    TensorDict result;
    for (const auto& [key, value] : storage_) result.Set(key, value.narrow(0, 0, count));
    return result;
}

int64_t LaneTimeTensorStore::GetTimeCount() const
{
    if (lane_times_.empty()) return 0;
    const auto count = lane_times_.front();
    if (count > capacity_)
        ANET_SYSTEM_ERROR("Tensor store time count=" << count << " exceeds capacity=" << capacity_
            << "; expected a store without overwritten rows.");
    if (!std::ranges::all_of(lane_times_, [count](int64_t time) { return time == count; }))
        ANET_SYSTEM_ERROR("Tensor store lane lengths differ; expected the same row count for all lanes.");
    return count;
}

void LaneTimeTensorStore::Clear()
{
    // 時刻の検査で古い行を隠し、記憶領域は次の書き込みで再利用する。
    std::ranges::fill(lane_times_, 0);
}
