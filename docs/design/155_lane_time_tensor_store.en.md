<!-- translated-from: 155_lane_time_tensor_store.jp.md blob:d0d37d63e6ca73121534bf9b1e5415d2639b1c3a date:2026-12-17 progress:done -->
# LaneTimeTensorStore

## 1. Stored data

`LaneTimeTensorStore` stores tensors such as observations and actions by key. A `lane` and a time identify a row. Time is a sequence number local to each lane. Writing to all lanes advances each by one.

`AppendRows(rows, lane_ids, history_starts)` writes each row to the next time of its corresponding lane in the supplied order. Only zero denotes a false start flag. The lane count must be known for nonempty writes. Each call accepts at most one row per lane. Mismatched row, ID or flag counts, out-of-range or duplicate IDs, insufficient capacity and schema violations fail before any write. If all counts are zero, the schema and lane times stay unchanged.

Capacity is per lane. In a store that permits overwrites, exceeding capacity discards the oldest row in that lane. `ReplaceLane` rewrites the specified lane starting at time 0. `Clear` empties all lanes and reuses the allocated columns.

Columns defined on the first write must retain their shape, dtype and device. `AddKey` fills existing rows of a new column with zeros. Omitting that column from a new row also yields zeros. `Write` updates only the specified columns at previously written positions.

## 2. Reading data

| Operation | Result |
| --- | --- |
| `Gather` | Values at explicit positions, optionally restricted to named columns |
| `GetAll` | A `[time, lane, …]` view when all lanes have the same row count and no rows have been lost to overwrites |
| `Take` | A bundle of series sliced by reference points and relative ranges |
| `IsHistoryStart` | Whether the specified row carries a history start marker |

`SeriesRange` specifies a column key, a name in the bundle, the first and last positions relative to the reference point (0), and a padding rule. For example, taking positions −3 through 0 of `grid` as `grid` gives shape `[number of reference points, 4, …]`. Even the range −1 through −1 adds a stack axis of length 1. For an observation key unused as a bundle name, the bundle includes the single row at the reference point under that key.

`Take` searches backward from the reference point for a history start marker. It pads earlier positions with the first row or a specified constant. Reaching an unwritten or overwritten position before finding the marker raises an error.

## 3. Owner responsibilities

The owner chooses the keys to store, reference points and history start markers. `MakeSeriesSpecs` derives the bundle specs from the single-row specs and ranges. For paths without history, such as visualization, `MakeStartSeries` builds a start-of-episode bundle from one row of observations.

## 4. Tests

The `AppendRows` tests check destination order, history starts, zero filling, unchanged values after rejection, and swaps using views of stored rows on CPU and CUDA.

[tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp) covers overwrites, per-lane replacement, columns added later, updates to existing rows, range padding and agreement between start-of-episode bundles and bundles read from storage.
