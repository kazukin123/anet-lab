<!-- translated-from: 210_metrics_viewer.jp.md blob:2d891e0a6096675a9ec038728ebc4e2bd0fa2422 date:2026-12-25 progress:done -->
# Metrics Viewer

> Primary perspective: concrete application (ingestion, cache DB, range queries, and browser rendering in processing order)

## 1. Introduction

### 1.1 Purpose

This document describes the Java/Spring Boot Metrics Viewer, from ingestion of the Metrics master through the Run-local SQLite cache structure and range query resolution to browser rendering.
It clarifies the boundary with the Runner process, how far the cache can be trusted, and which layer should receive additional responsibilities.

### 1.2 Intended Audience

- Developers modifying the Metrics Viewer server or frontend
- Developers tuning ingestion scheduling, LOD, point budgets, or query concurrency
- Reviewers of cache schema, HTTP API, and interprocess contract compatibility

### 1.3 Scope

This document covers the current `apps/metrics-viewer`. See [Observability](140_observability.en.md) for Runner-side Metrics master generation, Events, and metric registration internals.
[Applications and Tools](160_applications_and_tools.en.md) is authoritative for process boundaries with the Runner GUI and Optuna harness.
See the [Run Analysis Guide](030_user_guide_analysis.en.md) for usage and [Development Environment](040_development_environment.en.md) for build instructions.

Chapter 2 proceeds from the problem to the data flow and terminology definitions, requiring no prior knowledge.
Later chapters use Chapter 2's vocabulary to explain the implementation, so reading Chapter 2 first is recommended.

## 2. Metrics Viewer Overview and Basic Concepts

### 2.1 The Problem

During training, Runner keeps appending numeric values for each **tag**, such as `train/loss`, to files as JSON lines with one point per line.
Each line pairs a **step** (training progress), used on the horizontal axis, with a value. Long Runs can reach millions of points per tag and tens of millions across the Run.

A browser graph, however, is only about 1,000–2,000 pixels wide.
Sending millions of points merely overlaps thousands at each pixel, consuming bandwidth and memory.
Simple thinning, such as keeping one point in every 100, removes isolated spikes—the very events most useful for detecting training anomalies.

Metrics Viewer aims to meet three goals simultaneously:

1. Display an overview immediately, even for Runs with tens of millions of points.
2. Show finer detail when zooming into a range, eventually reaching the raw points themselves.
3. Display the appended portion of a Run continuously while training is still running.

It therefore converts the master file once into a form that avoids repeated full reads, then extracts and sends only the granularity needed for display.
The next section shows this entire flow.

### 2.2 Overall Data Flow

Data flows in one direction through six stages. Upstream data is more precise and heavier; downstream data is coarser and lighter.

```mermaid
flowchart TD
  A["① Metricsマスタ<br/>metrics.jsonl / metrics.jsonl.gz<br/>1行1点のJSON、追記のみ"]
  B["② Metricsキャッシュ<br/>metrics_cache.db（Runフォルダ内のSQLite）<br/>全点 + 集約バケット + tag統計"]
  C["③ LOD page cache<br/>server processのheap<br/>集約バケットの塊"]
  D["④ range応答<br/>HTTP JSON、数値はBase64 binary<br/>1系列あたり数千点"]
  E["⑤ browser DataCache<br/>tabのmemory<br/>系列ごとに詳細windowと概観"]
  F["⑥ Plotly描画"]

  A -->|LoadingThreadが1 blockずつ取り込む| B
  B -->|request時に読み出す| C
  C -->|集約済みバケット| D
  B -->|生点と端の再集約はDBを直接読む| D
  D -->|fetch| E
  E -->|選択中のtagだけ| F
```

Stages 1–5 retain data as follows; stage 6 performs rendering and has no independent data storage.

| Stage | Location | Data unit | Producer | Removal |
|---|---|---|---|---|
| 1. Metrics master | File in the Run folder | One point per line | Runner process | Remains until manually deleted; **the sole source of truth** |
| 2. Metrics cache | File in the Run folder | Ordinal within a tag | Viewer ingestion thread | Fully discarded on inconsistency; rebuildable from stage 1 |
| 3. LOD page cache | Server process heap | Page of 1024 buckets | Range query | Capacity overflow, Run disappearance, generation change |
| 4. Range response | Transport | Three viewport widths | Range query | Consumed per response |
| 5. Browser DataCache | Tab memory | Detail window and compact overview per series | Client app | Capacity eviction, deselection, generation change, tab reload |

Stages 2–5 can all be regenerated from stage 1. Deleting any of them loses speed, not information.
This one-way relationship is the overall design principle; no path writes upstream from downstream.

The detailed chapters for each stage are:

| Stage | Detailed sections |
|---|---|
| 1→2 ingestion | 6.1 (flow), 8.2–8.3 (storage and rebuild conditions) |
| 2 data structure | 8.2 (table definitions) |
| 2→4 range query | 6.2 (flow), 9.3 (point budgets and availability) |
| 3 LOD page cache | 10.1 (lifetime), 10.4 (performance) |
| 4 transport format | 9.5 (binary encoding) |
| 5–6 client | 6.3 (flow), 7.4 (constants and persistent state) |

Metrics Viewer does not connect directly to the Runner process. Its only inputs are Run folders in the `runs` directory.
Moving folders in or out and renaming them are the only ways to register, unregister, or rename visualization targets (the **Run working set**). Display remains limited to this working set; cache maintenance covers every workspace in the configured directory. Runs outside that directory are not tracked.

The process has only two thread groups, coupled solely through SQLite files:

| Group | Thread | Role |
|---|---|---|
| Ingestion | Single `Metrics-LoadingThread` | Sole writer reading stage 1 block by block and writing stage 2 |
| Responses | Tomcat request threads | Open short-lived read connections to stage 2 and assemble stages 3–4 |

HTTP requests never read stage 1. They see only snapshots committed by the ingestion thread.
This separation keeps HTTP responses flowing while a large master is being read.

### 2.3 Three Different Caches

As shown above, three different entities are called caches. Their lifetimes and invalidation conditions differ, so this document consistently distinguishes them.

| Name | Implementation | Work avoided | Lifetime | Capacity control |
|---|---|---|---|---|
| Metrics cache | Run-local SQLite file | Master reparsing and full scans for range searches | Same as the Run folder; survives processes | None (proportional to the master) |
| LOD page cache | LRU on the server heap | Reading buckets from SQLite | Within the process | `cache-memory-mb` |
| Browser DataCache | Client JavaScript Map | HTTP round trips | While selected and within capacity | 64 MiB detail LRU plus about 64 overview bins per series |

SQLite also has a fourth cache, its per-connection page cache, but **the application does not depend on it**.
Metrics Viewer keeps connections short-lived: reads per request and writes per ingestion block, discarding connection-local caches each time.
Connections are not kept open because Windows cannot move or delete open files, which would break the operational contract that moving Run folders in/out registers/unregisters visualization targets.
The application-layer LOD page cache compensates for this.

### 2.4 Master/Cache Dependency

`metrics.jsonl` (or `metrics.jsonl.gz` after migration by the workspace metrics compression tool) is the **Metrics master**.
`metrics_cache.db` is a disposable **Metrics cache** derived from the master; it must not become a second master.

This distinction matters when schemas change or files become corrupt.
The cache assumes that it can be deleted at any time and rebuilt with identical content from the master. Schema-format or source-identity inconsistencies can therefore be resolved by full discard/rebuild without migrations.
Storing information available only in the cache would invalidate that assumption and prevent disposal. [ADR 0015](../adr/0015-metrics-cache-disposable-derivative.md) is authoritative on the details.

If both `metrics.jsonl` and `metrics.jsonl.gz` exist in the same Run folder, select `metrics.jsonl` and warn once per Run.

### 2.5 Tags, Steps, and Ordinals

Distinguish three terms:

- **Tag**: A series name, such as `train/loss`; one tag is one graph's time series.
- **Step**: An integer horizontal-axis coordinate representing training progress, assigned to each point by Runner.
- **Ordinal**: Recording order within one tag; a zero-based sequence number assigned by the Viewer during ingestion.

The **ordinal** provides point identity and order; step is stored only as a coordinate column. Step is not a primary key because it is not unique.
Steps are nondecreasing within a tag, but multiple episodes can legitimately have values at the same step. One measured episode-related tag had 240,109 points at a single step.
Making `(tag, step)` UNIQUE would lose legitimate data through REPLACE.

Consequently, step-range searches map step boundaries to ordinals using binary search, then operate on an ordinal interval.
There is no secondary step index. `[fromStep, toStep]` is a closed interval including both endpoints; its ordinal counterpart is the half-open interval `[ordinalFrom, ordinalTo)`.

### 2.6 LOD: Preparing Coarse Views in Advance

**LOD** (Level of Detail) comes from 3D graphics, where distant objects use coarse models.
Here it means drawing a preaggregated coarse series when viewing a wide range.

#### Why Thinning Is Insufficient

A simple approach keeps one point in every 16. It loses any spike among the other 15 points.
For training metrics, isolated outliers—a momentary loss spike or reward drop—are precisely the information of interest, so this approach is unsuitable.

Instead of discarding points, **aggregate each interval**. Group 4 consecutive points and retain their minimum, maximum, last value, count, and mean.
Keeping minimum and maximum ensures that every spike within the interval appears in the graph. Keeping the last value preserves continuity with the next group.

This aggregation unit is an **LOD bucket**.

#### Bucket Width Is Measured in Ordinals

Bucket width is measured in **ordinals**, such as 16 consecutive points, rather than step spans such as every 1000 steps.
Recording frequency differs by tag; step-based buckets could hold tens of thousands of points for dense tags and leave many empty buckets for sparse tags.
Ordinal-based buckets always contain a fixed number of points for every tag.

#### Building a Hierarchy

Required coarseness changes with zoom, so buckets form a hierarchy.
Groups of 4 points are **level 1**, groups of 4 level-1 buckets are **level 2**, and so on, giving width `4^level`.
The raw, unaggregated points are **level 0**, abbreviated **L0**. Hereafter, both the raw-point layer and its storage table are called L0.

| Level | Points covered by one bucket |
|---:|---:|
| 0 (L0) | 1 (raw point) |
| 1 | 4 |
| 2 | 16 |
| 3 | 64 |
| 4 | 256 |
| 5 | 1,024 |

Reuse stored levels to build common Step bins; display resolution is independent of storage levels.

The hierarchy is append-only. As soon as 4 children are available, write one parent and pass it upward as a child of the next level.
Incomplete buckets therefore do not exist in the DB, and buckets need not be rebuilt whenever points arrive.

#### Three Rendering Points per Bucket

Each bucket yields three rendering candidates: `min`, `max`, and `last`. Display bins yield at most three vertices each; duplicate ordinal candidates are emitted once.
If Step width is 1 and the raw point count fits the cap, return raw points directly. This implements Section 2.1's second goal: eventually reaching the raw points themselves.

#### Statistics Are Not Derived from LOD

Exact per-tag statistics, including mean, variance, minimum, and maximum, are stored separately as **TagStats**.
These are range-independent statistics over all valid committed points, not derived from LOD.
LOD approximates display resolution; reconstructing statistics from it would make results depend on the display Step width and the presence of empty bins.

### 2.7 Common Step Bins and Point Limits

Stored LOD buckets cover ordinals; display bins cover common Step intervals. All Runs of a graph use `[k*w,(k+1)*w)` anchored at Step 0. Width `w` is `max(1,ceil(viewport span / target bins))`, where target bins is the graph width in pixels limited to 256–2000. Run count and selected tag count do not affect it.

Reuse a complete stored bucket if all its points fit in one display bin. Descend through lower LOD levels only for crossing buckets, finally reading L0. Combine means weighted by point count; preserve extrema at their actual Steps, duplicate Steps, and last points. Omit empty bins. Return raw only for Step width 1 when all points fit the cap; otherwise return bin min/max/last and summary arrays.

`maxPoints` and `max-points-per-request` are caps, not fair-share budgets. For raw width 1 that fits the explicit cap, the upper bound is the raw point count, preserving duplicate Steps. Otherwise it is `min(raw points in range, Step bins*3)`. Reject overflow with 422. The client fetches one graph with all its Runs per request, sequentially across graphs.

### 2.8 Viewport and Window

The **viewport** is the step range currently visible on screen. The **window** is the retrieval range the client requests from the server for that viewport.

Rather than requesting only the viewport, the client expands it by one screen on each side, requesting **three screens**.
Small pans then avoid another fetch, reducing time spent with blank graphs.

Only one window is retained per series. A new response replaces it entirely, without incremental merging.
Each range response is self-contained and independent of the previous response, so this simple replacement is sufficient.

Series that share one graph are fetched in one request. Select the Step width from the visible viewport before extending it for prefetch. Align window boundaries to the common bins so panning does not shift the grid. Normal mode renders Plotly only within one scroll viewport before and after the visible area. Retain selected detail windows in a 64 MiB LRU and prefetch nearest graphs while capacity remains; scrolling alone does not discard windows. Fetch compact overviews for all selected tags first, using about 64 common Step bins over each tag's full range and batches of eight graphs. Lightweight SVG exported from the same Plotly figure as details keeps overview lines visible offscreen and while details load. Replace the whole graph when all Runs have matching detail resolution; never mix overview and detail series in one graph. Keep blocks at the configured `Height` (300 px by default) and retain headers and scroll position; replace only the inner content after rendering completes. Screenshot mode fetches all selected graphs sequentially.
If any one series needs refetching, all series of that graph are refetched together. Overview responses also update all Runs atomically. The 64 MiB cap accounts for decoded detail arrays and per-series management overhead; it is not a process-wide limit including SVG, Plotly, or server heap.

Overview SVGs use the bundled Plotly with the same traces/layout as details; there is no handwritten coordinate, axis, or Band renderer. The shared header's Log/percentile controls and legend visibility state apply to both. Overviews remain static images; hover, zoom/pan, and legend clicks are handled by detailed plots. Generate nearest graphs first, one at a time, yielding between jobs. Network queries and detailed rendering do not await SVG generation. Retain one current image per tag and regenerate on data, selection, width, or display-setting changes. Workspace changes invalidate older image jobs.

Keep the previous content until new SVG decoding or detailed rendering completes. Reject late results whose Run selection, cache generation, display settings, or width no longer match. Scroll rendering updates use requestAnimationFrame separately from network debounce.

### 2.9 Metrics Cache Generation

A Run folder with the same name represents different data if its master is replaced. The **Metrics cache generation** identifies this distinction.

A new UUID is issued for every full rebuild and retained across normal appends.
HTTP responses and browser DataCache compare generations to avoid mixing old-generation responses into new-generation graphs.

Do not confuse this with `PRAGMA user_version`. `user_version` identifies the schema format; generation identifies the cache contents.

### 2.10 Ingestion Progress State

`source_meta.state` indicates ingestion progress. Its string values are both persistent and exposed over HTTP, and must not change incompatibly.

| State | Meaning | Next cycle |
|---|---|---|
| `pending` | Cache just created; no block finalized | Continue reading |
| `converting` | At least one block committed; end not yet reached | Continue reading |
| `ready` | Finalized through the observed source end (stream EOF for gzip) | Resume raw input on append; do not read gzip |
| `error` | Fatal source error detected | Do not read until source size/mtime changes |

A **block** is the group of lines ingested in one transaction.
Reading a huge master in one transaction would make the Run unavailable throughout, so ingestion commits progress in blocks of at most 1,000,000 lines.
A one-second soft budget or a pending priority change, workspace switch, or shutdown ends the block after the next complete line. Listing, initialization, commit, and a single long record can exceed the budget; phase timings record their costs.
`converting` represents this partially visible state, shown in the browser with a progress percentage.

## 3. Component Definitions

### 3.1 Server

| Component | Definition |
|---|---|
| `MetricsViewerApplication` | Spring Boot application entry |
| `WorkspaceManager` | Atomically holds the current workspace as an epoch-bearing snapshot; manages query leases, the switch gate, display close-on-zero, and process scheduler shutdown |
| `RunScanner` | Enumerates Run folders containing a Metrics master directly under the snapshot's `<workspace>/runs` and resolves Run IDs to Run directories |
| `MetricsSource` | Value describing the selected master file's kind, size, mtime, and SHA-256 fingerprints at its head and immediately before the committed position |
| `MetricsCacheDatabase` | Manages cache validation, discard/rebuild, `source_meta`, and read/write connection lifecycles |
| `SourceReader` | Abstraction reading only complete newline-terminated lines in blocks; implementations are `RawFileReader` and `GzipSessionReader` |
| `GzipInputSessions` | Retains process-global gzip streams and unread 64KiB decoded buffers until completion, failure, removal, or shutdown |
| `MetricsIngestor` | Finalizes one block's JSONL parsing, L0 writes, LOD appends, `TagStats`, and source position in one transaction |
| `LodIngestWriter` / `LodBucket` | Append-only writer combining each 4 children into a parent in `scalars_lod`, and its bucket value |
| `IngestScheduler` | Process scheduler that performs lightweight checks across workspaces and allocates work to eligible Runs at a 3:1 priority-to-background ratio. Background work rotates through workspaces and Runs. Failed Runs wait for attribute changes before retrying. Appends to caught-up Runs are batched at intervals (§10.5) |
| `LoadingThread` | Single writer thread running `WorkspaceManager.runIngestCycle()`; sleeps only when neither immediately actionable backlog nor a workspace switch remains |
| `MetricsQueryCoordinator` | Integrates process-global fair permits, the latest sequence per query channel, live tickets, workspace epochs, and terminal shutdown; stops checkpoints and running SQL when superseded |
| `MetricsRepository` | Opens one read snapshot per Run and resolves Run metadata and series queries |
| `MetricsQueryPlanner` | Determines availability and validates fixed-resolution vertex caps |
| `MetricsRangeProjector` | Builds raw and LOD projections, reaggregating only partial buckets from lower levels |
| `LodPageCache` | Heap LRU cache holding only completed buckets in pages of 1024. The tail page is reread only when it falls short of the completed-bucket count derived from the snapshot's tag point count |
| `MetricsService` | Handles LoadingThread lifecycle, metrics body/header validation, coordinator execution, snapshot lease acquisition, and HTTP error conversion |
| `MetricsViewerController` | Exposes Run, metrics, priority, configuration, and range statistics REST APIs |
| `RunConfigService` / `ConfigTextReader` | Pins the working set, opens each Run's config TXT, reads it with the framework's line rules, and returns per-Run results |
| `ScalarStatsAccumulator` | Updates count, mean, sum of squared deviations, minimum, maximum, and last value in the same order for ingestion and range statistics |
| `LodExtremeOrder` | Selects the earliest ordinal among equal extrema when writing LOD buckets and aggregating a display range |
| `RangeStatsQuery` | Scans L0 ordinal ranges within the same read snapshot and computes range statistics |
| `WorkspaceController` | Exposes workspace listing/switching APIs and converts malformed JSON to 400 `invalid_request` only within this controller |
| `TagSetStore` | Owns startup validation, initial-file copying, the in-memory list, and serialized file updates |
| `TagSetController` | Exposes tag set listing, creation, update, rename, and deletion, and maps malformed JSON within this controller to 400 |
| `MetricTraceEncoder` | Encodes double/float arrays into little-endian Base64 chunks |
| `RunWarningRegistry` | Suppresses warnings by normalized absolute Run path while the Run remains in registered workspaces |
| `HttpAccessLogFilter` | Logs every request's start, end, and elapsed time at INFO |

### 3.2 Browser

| Component | Definition |
|---|---|
| `MetricsViewerClientApp` | Client app owning Run/tag selection, Run colors, viewports, rendering generations (revisions), and poll timers |
| `DataFetcher` | Handles REST calls, query channels/sequences per browser tab and query type, and cancellation of old requests with AbortController |
| `DataCache` | Holds Run metadata, one detail window and one overview per `(runId, tagKey)`. Each window carries the tag point count, last step, and status at fetch time, used for freshness checks on Reload |
| `OverviewSvgRenderer` | Serially exports shared figures using one workbench Plotly, retains the latest SVG per tag, and publishes only results matching the current model and generation |
| `PlotlyController` | Handles raw/MinMax/Mean/Band rendering, signed-log axes, zoom/pan, scroll lock, and legend state. Manages per-graph data selection, shared display models and frames; replaces changed graph contents after drawing completes |
| `UIController` | Handles the Run and tag lists, filtering and bulk actions, progress display, and static control binding |
| `MainTabBar` | Holds the switch between Graphs and Config, pausing graph updates and interaction while Config is shown. Returning to Graphs fits dimensions and resumes updates |
| `ConfigTableView` | Requests the configuration of the selected Runs and shows the union of keys, differences between Runs, and loading state as a table |
| `KeywordMatcher` | Decides the text filtering shared by Run names, tag keys, and config keys |
| `TagInfoPanel` | Opens a panel from a tag name and shows statistics over the full range and the visible range, per Run and across all Runs. Copying the name uses the same path as the Run info panel |
| `RunInfoPanel` | Hover over or right-click a Run row (press and hold on touchscreens) to see its import status, maximum step, tag and quarantined tag counts, total point count, import and tag issues, and a control for copying the Run name. A single panel sits directly under the document body. Its contents and position update whenever the Run list redraws or ingestion progress changes. If the Clipboard API is unavailable or denied, as can happen over HTTP from another device, the panel copies the selected text instead |
| `TagSetMenu` | Renders the tag set controls, expandable list, editing, confirmation, and keyboard controls. `MetricsViewerClientApp` owns the selected name, fetched list, and per-set unsaved changes |
| `Toast` | Displays temporary error notifications using CSS `.toast` rules |

### 3.3 UI Control Conventions

Browser controls fall into six groups: immediate actions, toggles, cycles, expandable controls, continuous values, and tabs.
Continuous values use `input type="range"`. The other groups use `button` elements distinguished by their labels. Workspace and LOD selectors use `select` to choose one item from a list.

| Type | Label | State |
|---|---|---|
| Tab | Name of the view to switch to (`Graphs`, `Config`) | Mark the selected one with `.active` and `aria-selected="true"` |
| Expandable | Current value and `▾`; fills the remaining row width and truncates only the name | While open, set `.active` and `aria-expanded="true"` together; do not use `aria-pressed` |
| Immediate action | Starts with a verb: `Reload`, `Select All`, `Select Latest`, `Recolor`, `Clear All`, `Reset View`, `Copy Name` | None |
| Toggle | Noun phrase without an initial verb: `Auto Reload`, `Auto Recolor`, `Selected Only`, `Scroll Lock`, `Log`, `Diff Only` | Update `.active` and `aria-pressed` together |
| Cycle | States the current step as is: the graph lower limits `p0–` / `p1–` / `p5–` and upper limits `–p100` / `–p99` / `–p95` | Each press advances to the next step in a fixed order, returning to the first step after the last. Set `.active` and `aria-pressed` ON for every step except the first |
| Continuous value | Place the slider and its current value after the name and colon, as in `Height:`. Hide it at widths of 900 px or less, where the upper-right controls would overlap the left panel header | The slider position and number show the value. Reserve enough width for the longest number and omit the pressed color. During dragging (`input`), update only the number. Redraw once on release (`change`). JavaScript constants supply the range and step |

In each section heading row, place list operations left-aligned after the label.
Only overflowing controls move to the next row (Runs' `Recolor` / `Auto Recolor`).
Sidebar buttons have the same dimensions whether in heading rows, button rows, or global controls.
Pressing a bulk action clears `Selected Only`. Text filters remain, and bulk actions apply only to matching rows. Filters for Run names, tag keys, and config keys split the input on JavaScript `\s` and keep rows in which every word matches as a case-insensitive substring. Runs' `Select All` adds matching Runs to the selection, and `Select Latest` selects only the latest matching Run. Tags' `Select All` and `Clear All` add or remove matching tags. The Runs search box sits below Recolor, and the Tags search box below the tag set; both sit directly above their lists. Runs and Tags filter text persists across workspace switches.
Besides `Reload`, a manual Reload also runs on double-clicking a graph or on two consecutive clicks on the side panel's blank space or a heading. Side panel buttons, input fields, and `Workspace`, as well as Run rows and tag rows, have their own actions and are excluded. Repeated clicks on a Run row trigger solo selection. To treat mouse and touch alike, the side panel detects consecutive clicks by the interval between them.
Disable immediate actions whose prerequisites are absent. Tag set `Save` and `Revert` require a selected set with changes. Disabled text and borders are weaker than `--control-border`.

Indicate on/off only through pressed colors, not label text. Centralize state updates in `setToggleState()`
to keep visual `.active` and semantic `aria-pressed` consistent. Do not use checkboxes.
A cycle has three or more steps that pressed colors alone cannot distinguish, so its label states the current step, and the pressed color shows only that it has left the first step.
It uses a fixed width matching the longest label so that its dimensions and the positions of following elements do not move when the label length changes with the step.

Control borders use one level, `--control-border` (`--control-border-hover` on hover),
weaker than container borders such as `.section` using `--container-border`.
ON colors use `--active-background` / `--active-accent` / `--active-text`.

Tabs are fixed at the upper left of the main area. On screens too narrow to fit them on the same row as the upper-right controls, they move to the row below so both remain operable. Config shows the selected Runs as columns in the same order as the Run list. Keys are the union over successful columns, and rows whose values or key presence differ are highlighted. Keys and values wrap within cells; with many columns, only the table scrolls horizontally. The key column is fixed on the left. The search box and `Diff Only` stay outside the table. On narrow screens, Config moves the side panel above the table so the config table and controls use the screen width. The key column width fits the area available for the table. `Diff Only` and key filtering both apply. A cell without the key shows `(none)`, a column without a config file shows the Japanese label for “no config”, and errors and Runs absent from the working set show `⚠` carrying a message. Configuration is refetched when the selection changes or on manual Reload.

Hovering, clicking, right-clicking, or tapping a tag name in a graph opens the info panel. Browser text selection of tag names in graph headings is suppressed; the tag name in the panel remains selectable for copying. `All` is TagStats. When the horizontal axis includes all points, only `All` is shown. When zoom or pan narrows the visible range, `Viewing (start-end)` is added, and 200 ms after interaction stops, the closed interval of integer steps in the visible range is queried. Each set lists Count, Max, Mean, Min, Std (population standard deviation), and Last. The all-Runs row combines count, mean, and population variance weighted by count. All-Runs Last and cells awaiting ingestion or a query are blank; cells without points show `-`. If any Run in a set is unresolved, that set is also blank in the all-Runs row.

### 3.4 Screenshot Mode

Screenshot mode collapses only the display to produce images for pasting; it does not stop data updates.
The `screenshotModeEnabled` flag is independent of the initialization `Mode`. Users can toggle it during initialization, and completing initialization preserves the flag. If initialization fails, users can leave screenshot mode. Entry is blocked so Reload remains accessible in the side panel.
A fixed spinner in the upper-left corner replaces the hidden side-panel spinner.
Screenshot mode hides the side panel, the Graphs/Config tabs, and floating graph controls (`Height`, LOD, `Reset View`, and `Scroll Lock`), and shows the content of the currently open tab. It moves scrolling to the document and shows a header with Run names.
Auto Reload and manual Reload work as usual; while the side panel is hidden and the Reload button cannot be pressed, double-clicking a graph serves as the Reload entry point.
While the Run list that shows progress is hidden, only the ingestion-progress poll stops.

Because the scrolling element switches between `#main-area` and the document, positions cannot carry over as pixels.
`scrollElement()` returns the current scrolling element, and across redraws and mode switches the viewer
remembers and restores the tagKey of the first visible graph block and the amount by which that block extends above the top of the visible area.
Only when the graph of the remembered tag has disappeared is the position restored in pixels, as a continuation of the same scroller.

## 4. Code Map

| Area | Main files |
|---|---|
| Entry / configuration | [MetricsViewerApplication.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/MetricsViewerApplication.java), [MetricsViewerSettings.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/config/MetricsViewerSettings.java), [application.properties](../../src/apps/metrics-viewer/src/main/resources/application.properties) |
| Scan / source identity | [RunScanner.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/RunScanner.java), [MetricsSource.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsSource.java) |
| cache DB | [MetricsCacheDatabase.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsCacheDatabase.java) |
| Source reading | [SourceReader.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/SourceReader.java), [RawFileReader.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RawFileReader.java), [GzipSessionReader.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/GzipSessionReader.java), [GzipInputSessions.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/GzipInputSessions.java) |
| Ingestion | [MetricsIngestor.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestor.java), [LodIngestWriter.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodIngestWriter.java), [LodBucket.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodBucket.java) |
| workspace / scheduling | [WorkspaceManager.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/WorkspaceManager.java), [IngestScheduler.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/IngestScheduler.java), [LoadingThread.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LoadingThread.java) |
| query | [MetricsQueryCoordinator.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsQueryCoordinator.java), [QueryCancelledException.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/QueryCancelledException.java), [MetricsRepository.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRepository.java), [MetricsQueryPlanner.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsQueryPlanner.java), [MetricsRangeProjector.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRangeProjector.java), [LodPageCache.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodPageCache.java) |
| API | [MetricsService.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsService.java), [MetricsViewerController.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/view/MetricsViewerController.java), [WorkspaceController.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/view/WorkspaceController.java), [view/model](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/view/model), [MetricTraceEncoder.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/util/MetricTraceEncoder.java) |
| browser UI | [index.html](../../src/apps/metrics-viewer/src/main/resources/static/index.html), [metrics-viewer.js](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js), [metrics-viewer.css](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.css) |
| test | [src/test/java](../../src/apps/metrics-viewer/src/test/java/io/github/kazukin123/anetlab/metricsviewer) |
| build | [pom.xml](../../src/apps/metrics-viewer/pom.xml), [checkstyle.xml](../../src/apps/metrics-viewer/checkstyle.xml) |


Tag set code: server `service/TagSetStore.java`, `view/TagSetController.java`, and request/response types in `view/model`; browser `TagSetMenu` in `metrics-viewer.js`; initial file `src/main/resources/initial_tag_sets.json`.

## 5. Static Structure

```mermaid
classDiagram
direction LR

class LoadingThread
class WorkspaceManager
class IngestScheduler
class MetricsIngestor
class SourceReader
class RawFileReader
class GzipSessionReader
class GzipInputSessions
class LodIngestWriter
class MetricsCacheDatabase
class RunScanner
class MetricsService
class MetricsQueryCoordinator
class MetricsRepository
class MetricsQueryPlanner
class MetricsRangeProjector
class LodPageCache
class MetricsViewerController
class WorkspaceController
class MetricsViewerSettings

LoadingThread --> WorkspaceManager
WorkspaceManager *-- IngestScheduler
WorkspaceManager *-- RunScanner
WorkspaceManager *-- MetricsRepository
WorkspaceManager *-- LodPageCache
IngestScheduler *-- GzipInputSessions
IngestScheduler --> MetricsIngestor
IngestScheduler --> MetricsSource
IngestScheduler --> GzipInputSessions
MetricsIngestor --> SourceReader
MetricsIngestor --> LodIngestWriter
MetricsIngestor --> MetricsCacheDatabase
SourceReader <|.. RawFileReader
SourceReader <|.. GzipSessionReader
GzipSessionReader --> GzipInputSessions

MetricsViewerController --> MetricsService
WorkspaceController --> MetricsService
MetricsService --> WorkspaceManager
MetricsService --> LoadingThread
MetricsService --> MetricsQueryCoordinator
WorkspaceManager --> MetricsQueryCoordinator
MetricsRepository --> MetricsCacheDatabase
MetricsRepository --> RunScanner
MetricsRepository *-- MetricsQueryPlanner
MetricsRepository --> MetricsRangeProjector
MetricsRepository ..> MetricsQueryCoordinator : execution token
MetricsRangeProjector --> LodPageCache
MetricsService --> MetricsViewerSettings
MetricsQueryPlanner --> MetricsViewerSettings
LodPageCache --> MetricsViewerSettings
```

`MetricsCacheDatabase` returns separate write and read connections, but they share a lifecycle read-write lock per Run directory.
Only full discard/rebuild takes the write lock; ordinary transactions rely on WAL.

## 6. Main Flows

### 6.1 Block Ingestion

```mermaid
sequenceDiagram
    participant L as LoadingThread
    participant W as WorkspaceManager
    participant S as IngestScheduler
    participant I as MetricsIngestor
    participant R as SourceReader
    participant D as metrics_cache.db

    L->>W: runIngestCycle()
    W->>W: snapshot lease取得
    loop 4 slot（priority 3 : background 1）
        W->>W: 切替gate取得、epoch/shutdown確認
        W->>S: runNextBlock()
        S->>S: 全workspaceの分割検査、処理可能Runを配分
        S->>I: ingestBlock(runId, runDir, source属性)
        I->>I: source/cache属性を検証済み観測と照合
        alt 属性一致かつ前回stateがready/error
            I-->>S: didWork=false, immediateRetry=false
        else
            I->>R: prepare(database)
            R->>D: source fingerprint照合
            alt 不一致
                D->>D: cache全破棄と新generationで再作成
            end
            alt readRequired = false
                I-->>S: didWork=false, immediateRetry=false
            else
                I->>D: BEGIN
                loop 最大1,000,000行 / 1秒 / 早期終了要求
                    I->>R: 64KiB bufferから完全行を抽出
                    I->>I: JSON parse
                    alt type = scalar
                        I->>D: scalars batch（最大4096）
                        I->>D: 子4件のscalars_lod batch（最大4096）
                    else 非scalar
                        I->>D: json_lines batch（4096件 / 1MiB）
                    end
                end
                I->>D: 残りbatch flush、tag_stats UPSERT
                I->>D: source_meta（offset・fingerprint・state）更新
                I->>D: COMMIT
                I-->>S: didWork、次state、immediateRetry
            end
        end
        S->>S: terminal/no-op Runをcycle内でexhausted化
        S-->>W: immediateRetry
        W->>W: 切替gate解放
    end
    W->>W: snapshot lease解放
    alt immediateRetry = false
        L->>L: 最大10秒wait（優先変更・切替・停止でwake）
    end
```

A trailing line without a newline is not exposed outside the block, and the committable offset never advances past the last complete line.
This prevents ingestion of a line while Runner is writing it. For gzip, an unterminated line is considered corrupt and sets `error` only when it remains at stream EOF.

Scalar validation follows the order below. A `null`, nonnumeric, nonfinite, or non-float32-representable value skips only that line and warns once per `(run, tag, reason)`.
If steps regress within a tag, quarantine only that tag as `status='error'`, not the entire master. Continue publishing its pre-quarantine L0, LOD, and `TagStats`; release quarantine only on a full rebuild triggered by source changes.

### 6.2 Range Queries

```mermaid
sequenceDiagram
    participant B as Browser
    participant C as MetricsViewerController
    participant S as MetricsService
    participant Q as MetricsQueryCoordinator
    participant W as WorkspaceManager
    participant R as MetricsRepository
    participant P as MetricsQueryPlanner
    participant J as MetricsRangeProjector
    participant D as metrics_cache.db

    B->>C: POST /api/metrics.json（series配列 + channel/sequence header）
    C->>S: getMetrics(request, channel, sequence)
    S->>S: body/header検証
    S->>Q: run(channel, sequence, work)
    Q->>Q: 同一channelの旧ticketをcancelし、fair permitを最大5秒待つ
    Q->>S: work(execution token)を呼び出す
    S->>W: workspace lease取得
    W-->>S: lease(epoch)
    S->>Q: ticketをworkspace epochへ束縛
    Q-->>S: epoch束縛完了
    S->>R: query(series, execution token)
    loop Runごと
        R->>D: openRead + setAutoCommit(false)
        R->>D: source_meta読み取り
        R->>D: tagとtag_stats読み取り
        R->>D: stepの二分探索でordinal範囲へ写像（tagのstep範囲外の端は点数で決まる）
    end
    R->>P: plan(inputs)
    P-->>R: availability、固定Step幅の必要頂点数上界
    loop ok系列ごと
        R->>J: project(ordinal範囲, Step区間幅, 点数上限)
        alt Step幅=1、raw全点が指定上限内
            J->>D: scalarsをordinal順に読む
        else
            J->>J: Step=0起点の共通Step区間へ射影
            J->>D: 区間内の完成bucketを再利用、跨ぐ部分だけ下位LOD/L0を読む
        end
        J-->>R: raw または lod 射影
    end
    R-->>S: 系列結果
    S-->>Q: lease解放後に系列結果
    Q-->>S: permit返却後に系列結果
    S-->>C: GetMetricsResponse
    C-->>B: Base64 chunk列を含むJSON
```

One read connection per Run is retained from planning through projection completion. The lifecycle read lock excludes full rebuilds, while the SQLite transaction preserves the same snapshot across ordinary ingestion commits.

### 6.3 Client Viewport and Window Replacement

```mermaid
sequenceDiagram
    participant U as User
    participant A as MetricsViewerClientApp
    participant F as DataFetcher
    participant K as DataCache
    participant P as PlotlyController

    A->>F: GET /api/runs.json
    F-->>A: Run/tag metadata
    A->>A: 新規tagを自動active化、最新Runを初期選択
    A->>F: POST /api/runs/prioritize（選択Run）
    A->>A: tagごとのviewportを決定（明示範囲またはstep全域）
    A->>K: needsFetch判定
    A->>F: POST /api/metrics.json（viewport左右1画面を含む3画面window）
    F-->>A: 系列結果
    A->>K: 全系列のgeneration・revision・Step幅を確認してgraphごと一括置換
    A->>P: raw/MinMax/Mean/Bandで再描画

    U->>P: zoom / pan
    P->>A: onViewportChanged(tagKey, range)
    A->>A: revisionを進めて進行中requestをabort、150ms debounce
    A->>F: 新しい3画面windowを要求

    U->>A: Reload
    A->>F: GET /api/runs.json
    F-->>A: Run/tag metadata
    A->>K: isOutdated判定（取得時のtag点数・最終step・statusと比べる）
    A->>F: 古くなったgraphの系列だけPOST /api/metrics.json（無ければ送らない）
    A->>P: 描画keyが変わったgraphの内容を完成時に差し替える
```

Each range is a complete result independent of previous responses; the client replaces whole windows without incremental merging.
If a tag has an explicit viewport and none of the fetched Run windows contains points, draw a graph with axes so users can double-click or pan back.

Manual Reload and Auto Reload refetch metadata and then refetch only graphs containing windows whose contents have become stale since they were fetched. If nothing has changed, `metrics.json` is not sent.
Each window carries the tag point count, last step, and status at the time the fetch was decided, and is considered stale if any of the following applies.

| Condition | Reason |
|---|---|
| No window, a different generation, the visible viewport not covered, or a different requested Step width | Same check as for zoom/pan and selection changes |
| availability other than `ok` / `empty` | Values are not final during ingestion or after a lookup failure |
| The tag's status changed | The issue changed, for example through quarantine |
| The tag's point count changed and the window's right edge is at or beyond the last step at fetch time | Appended points can fall into the window |

Steps within a tag are nondecreasing, so appended points have steps at or beyond the last step at fetch time. Graphs zoomed into a past interval, whose window's right edge does not reach that step, are not refetched even when the point count grows.

Rendering is reconciled per graph. `PlotlyController` looks up blocks by tagKey and retains the outer frame and shared header. The display model's render key includes data windows, overview/detail tier, selected Runs, width, height, LOD display mode, Log, percentiles, axis ranges, Scroll Lock, and legend visibility/colors. An unchanged key skips drawing and updates metadata-derived header warnings.
Legend visibility, axis ranges, and drag mode are read back with `capturePlotState` before drawing. A changed key replaces only the content after SVG decoding or detailed Plotly drawing finishes, retaining the previous display until then. Late results are applied only when the current selection, generation, and display settings still match.
A Plotly redraw takes tens of milliseconds per graph (an earlier full redraw of 137 graphs × 5 Runs measured about five seconds), so limiting the affected graphs determines Reload response time.
Changing `Height` redraws all graphs.

DataFetcher keeps one AbortController for `runs.json` and one for `metrics.json`. A later request from scrolling, zooming, panning, a selection change, or an Auto Reload tick cancels the previous request. Neither `AbortError` nor server response 409 `superseded` triggers a failure notification. `pendingRefreshScope` retains the requested freshness check: `all` for manual Reload and `follow` for Auto Reload. The next `requestVisibleData`, including one that cancelled an earlier request, inherits that scope. Detail windows outside the scope use normal fetch criteria. A pending `all` still applies to all graphs when an Auto Reload fetch follows. Overviews cover the full recorded range and are always checked. A fetch that runs to completion clears the pending request. Distant graphs skipped because the prefetch budget is full wait until the next Reload. After startup or a workspace switch, the first successful metadata fetch selects the latest Run regardless of who requested it.

While any Run is being ingested, poll Run metadata every four seconds. Copy only ingestion progress (`ingest`) to local metadata and update the Run list and information panel. Tags and statistics retain their existing values. Screenshot mode pauses this progress poll. Manual and Auto Reload continue in either mode. Every 30 seconds Auto Reload refreshes the workspace list and metadata, and updates ranges for stale graphs following the latest step. Refresh the workspace list on initial display, focus on the workspace selector, a workspace switch result, manual Reload, or Auto Reload. There is no separate workspace-list timer.

## 7. Configuration Reference

### 7.1 Metrics Viewer Settings

All settings are supplied through `application.properties` or startup arguments (`--key=value`). Numeric settings are validated by
`MetricsViewerSettings`, workspace paths/names by `WorkspaceManager`, and tag set paths/files by `TagSetStore` during construction.
Contract violations abort application startup.

| Key | Default | Valid range | Meaning |
|---|---:|---|---|
| `metricsviewer.tag-sets-file` | `${metricsviewer.workspaces-dir}/metrics_viewer_tag_sets.json` | Local file path | Working tag sets file. Relative paths use the working directory. `TagSetStore` creates missing parents and aborts startup for a directory path, creation failure, or malformed contents |
| `metricsviewer.workspaces-dir` | `../../../data/workspaces` | Local path | Parent directory of workspaces. Both Eclipse's `src/apps/metrics-viewer` and the startup bat's `apps/metrics-viewer/bin` refer to the same `data/workspaces`. UNC roots are rejected at startup |
| `metricsviewer.initial-workspace` | `_default` | Direct child directory name | Initial current workspace; a valid but missing name starts with a warning and an empty Run list |
| `metricsviewer.target-points-per-series` | `8000` | 3 to `max-points-per-request` | Default vertex budget per series when `maxPoints` is omitted |
| `metricsviewer.max-points-per-request` | `500000` | 3 to 1,000,000 | Total vertices allowed per request |
| `metricsviewer.cache-memory-mb` | `256` | Nonnegative and at most 50% of maximum heap | Heap limit for LOD pages (chunks of completed buckets); `0` bypasses page caching and reads individual buckets |
| `metricsviewer.max-concurrent-queries` | `2` | 1 to 4 | Process-global concurrency for `/api/metrics.json`; waits up to five seconds for a coordinator fair permit |

The upper bound for `cache-memory-mb` depends on `Runtime.maxMemory()`. Lowering the startup script's `-Xmx` can cause startup failure solely because of this setting.

### 7.2 Spring / Tomcat / Jackson Settings

| Key | Value | Intent |
|---|---|---|
| `server.port` | `8082` | Default Metrics Viewer port |
| `server.compression.enabled` | `false` | `false` leaves responses uncompressed. `true` compresses responses that meet the target MIME type and minimum size conditions |
| `server.compression.mime-types` / `min-response-size` | JSON types / `512` | Targets when compression is enabled |
| `server.tomcat.connection-timeout` | `600000` | Avoid disconnection while generating large range responses |
| `server.tomcat.keep-alive-timeout` | `600000` | Same as above |
| `server.tomcat.max-keep-alive-requests` | `1000` | Avoid reconnecting during repeated polling |
| `spring.mvc.async.request-timeout` | `600000` | Same as above |
| `spring.jackson.mapper.allow-coercion-of-scalars` | `false` | `false` rejects a string such as `"123"` arriving in a numeric field. `true` accepts convertible strings as numbers |
| `spring.jackson.deserialization.accept-float-as-int` | `false` | `false` rejects a fractional value arriving in an integer field such as step. `true` truncates the fractional part and reads it as an integer |
| `logging.file.path` | `../../../data/logs` | Write logs to `data/logs` at the layout root under either launch method |

Request bodies additionally capture unknown fields with `@JsonAnySetter`; any such field produces `invalid_request`.
`runId` and `tagKey` accept only JSON strings through `StrictStringDeserializer`.

### 7.3 Startup Arguments

The following examples launch from `apps/metrics-viewer/bin`.

| Purpose | Example |
|---|---|
| Visualize default workspaces | `java -Xmx1g -jar metrics-viewer.jar --server.port=8082` |
| Visualize other workspaces | `java -Xmx1g -jar metrics-viewer.jar --metricsviewer.workspaces-dir=<path> --metricsviewer.initial-workspace=<name>` |

[22_metrics_viewer_java.bat](../../apps/22_metrics_viewer_java.bat) sets the working directory to the JAR's location and fixes the port. There is no separate Optuna Viewer launcher; it uses the same workspace selector.

Selecting a different workspace group through startup arguments also creates the default working tag sets file directly in that group's parent directory. Override `metricsviewer.tag-sets-file` to select another location.

### 7.4 Browser Constants and Persistent State

Client constants not supplied by the server are defined at the beginning of [metrics-viewer.js](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js).

| Constant | Value | Meaning |
|---|---:|---|
| `AUTO_RELOAD_INTERVAL_MS` | 30,000 | Workspace-list/metadata refresh interval with Auto Reload ON |
| `INGEST_POLL_INTERVAL_MS` | 4,000 | Progress polling interval while any Run is being ingested |
| `VIEWPORT_DEBOUNCE_MS` | 150 | Debounce before a range request after zoom/pan |
| `RUN_SOLO_INTERVAL_MS` | 350 | Threshold treating repeated clicks on the same Run row as solo selection |
| `SIDE_PANEL_RELOAD_INTERVAL_MS` | 350 | Threshold treating repeated clicks on the side panel's blank space or headings as Reload |
| `HOVER_SCROLL_DELAY_MS` | 300 | Delay from hovering a Tag list entry to scrolling to its graph |
| `GRAPH_SCROLL_LOCK_DRAG_THRESHOLD_PX` | 1 | Movement threshold for turning a mouse drag on a graph into vertical scrolling under scroll lock. Touch swipes are not handled in JS and are left to the browser's standard scrolling, with inertia after the finger lifts |
| `RUN_INFO_SHOW_DELAY_MS` | 300 | Delay after hovering over a Run row. Moving to another row while the panel is open has no delay |
| `RUN_INFO_HIDE_DELAY_MS` | 200 | Delay after leaving both the row and the panel, allowing the pointer to move between them |
| `COPY_FEEDBACK_MS` | 1,200 | Time the `Copy Name` label displays `Copied` |
| `GRAPH_HEIGHT_MIN_PX` / `GRAPH_HEIGHT_MAX_PX` / `GRAPH_HEIGHT_STEP_PX` | 150 / 800 / 50 | Range and step for `Height`. The outer graph block (CSS `--graph-height`) and Plotly layout use the same value |
| `GRAPH_HEIGHT_DEFAULT_PX` | 300 | Graph height when the saved value is missing or invalid |
| `GRAPH_BLOCK_GAP_PX` | 10 | Gap between graph blocks. Matches CSS `margin-bottom` and is used to estimate positions before rendering |

`MetricsViewerClientApp` owns Run colors and resolves them at the start of `refreshLists()`. It first assigns base colors from `RUN_COLORS` in order to uncolored Runs sorted by runId.
With `Auto Recolor` ON, Runs that were not selected at the previous resolution, including the latest Run selected automatically at first display, count as newly selected. In selection order, each receives the color farthest from other selected Run colors. Previously selected Runs keep their colors; a newly selected Run's base color is ignored. Switching from OFF to ON does not itself change colors.
`Recolor` treats all selected Runs as newly selected, ignoring current colors and assigning farthest-point colors in selection order starting at palette color `#2F7DE1`. One selected Run receives `#2F7DE1`.
Solo selection through consecutive clicks on the same Run row treats both clicks as one operation. A previously selected Run keeps its color; a previously unselected Run receives `#2F7DE1` as the sole newly selected Run.
Neither operation changes unselected Run colors. Once all 20 palette colors have been allocated, allocation starts another round.

The browser saves the following thirteen items in `localStorage`. Viewports, legend visibility, Run selection, Run colors, and the Runs `Selected Only` toggle are transient. That toggle starts off each time because only the latest Run is selected at startup. Log settings and percentile limits use tag keys without workspace names and apply to identically named tags across workspaces.

| Key | Contents |
|---|---|
| `anet.metricsviewer.workspace` | Last selected workspace; overwritten by server current if absent from the list |
| `anet.metricsviewer.mainTab` | `graphs` / `config`. The default and unknown values are `graphs` |
| `anet.metricsviewer.activeTags` | Currently selected tag set |
| `anet.metricsviewer.tagSet` | Selected tag set name as a JSON string; absent when deselected. Startup restores only the name and keeps the selection from activeTags |
| `anet.metricsviewer.tagSetDrafts` | Unsaved tag selections of each tag set that is not selected. Saved as a `{"<name>": [tag, ...]}` JSON object in lexicographic order of names and tags; the key is removed when empty. The selected set's changes live in activeTags. An invalid value is discarded entirely with a warning |
| `anet.metricsviewer.knownTags` | All tags ever observed; used to automatically activate only unknown tags |
| `anet.metricsviewer.graphScrollLockEnabled` | Scroll Lock on/off |
| `anet.metricsviewer.autoRecolorEnabled` | `Auto Recolor` on/off; defaults to ON, reading only `"false"` as OFF |
| `anet.metricsviewer.lodDisplayMode` | `MinMax` / `Mean` / `Band` |
| `anet.metricsviewer.logScaleTags` | Tags with signed-log enabled; stored as a lexicographically sorted JSON string array |
| `anet.metricsviewer.percentileBounds` | Per-tag steps for tags whose percentile lower or upper limit is restricted. Stored as a `{"<tagKey>": [lower, upper]}` JSON object in lexicographic tagKey order. The lower limit is 0 / 1 / 5 and the upper limit is 100 / 99 / 95; tags with both unrestricted (0 and 100) are omitted |
| `anet.metricsviewer.tagsSelectedOnly` | Tags `Selected Only` toggle. Only `"true"` enables it. Bulk actions that turn it off also update the saved value |
| `anet.metricsviewer.graphHeight` | Graph height in pixels as an integer string. A noninteger, a value outside 150–800, or a value off the 50 px grid starting at 150 produces a warning and restores 300 px. Otherwise the slider could round to a value different from the actual height |

The Log set and the percentile lower and upper limits are restored independently. If a Log value is not a JSON string array, or a percentile value is not a JSON object or contains even one value that is not a defined step, warn and fall back to empty for each.
`anet.metricsviewer.ignoreOutlierTags` (p5–p95) and `anet.metricsviewer.p1P99Tags` (p1–p99), from before the lower and upper limits were split into two buttons, are deleted without being read.

## 8. Metrics Cache Database Definition

### 8.1 File Identity and Connection Settings

| Item | Value |
|---|---|
| Filename | `metrics_cache.db` directly under the Run directory (with `-wal` and `-shm` when using WAL) |
| `PRAGMA application_id` | `0x414E4554` (`ANET`) |
| `PRAGMA user_version` | `2` (`SCHEMA_VERSION`) |
| Write connection | `busy_timeout=5000`, `journal_mode=WAL`, `synchronous=NORMAL` |
| Read connection | `busy_timeout=5000`, `query_only=ON` |
| Connection lifetime | Short-lived: reads per request, writes per ingestion block |

Connections are not kept open because Windows cannot move or delete open files, which would break the operational contract that moving Run folders in/out registers/unregisters visualization targets.
The lost page cache is replaced by an application-layer LRU (`LodPageCache`) restricted to completed buckets.

### 8.2 Table Definitions

#### `tags`

| Column | Type | Constraints | Meaning |
|---|---|---|---|
| `id` | INTEGER | PRIMARY KEY | Internal tag ID |
| `key` | TEXT | UNIQUE NOT NULL | Tag string |
| `type` | TEXT | NOT NULL CHECK(`'scalar'`) | Currently scalar only |
| `status` | TEXT | NOT NULL CHECK(`'ok'` / `'error'`) | Whether the tag is quarantined |
| `error_code` | TEXT | | Quarantine reason (currently `tag_step_regression`) |
| `error_message` | TEXT | | Human-readable details |
| `error_source_offset` | INTEGER | | Source offset where regression was detected |
| `error_previous_step` | INTEGER | | Previous step |
| `error_step` | INTEGER | | Regressed step |

#### `scalars` (All L0 Points)

| Column | Type | Constraints | Meaning |
|---|---|---|---|
| `tag_id` | INTEGER | NOT NULL | `tags.id` |
| `ordinal` | INTEGER | NOT NULL | Order within the tag, starting at 0 |
| `step` | INTEGER | NOT NULL | Step as a coordinate |
| `value` | REAL | NOT NULL | Only finite values representable as float32 |

PRIMARY KEY `(tag_id, ordinal)`, `WITHOUT ROWID`.

#### `scalars_lod`

| Column | Type | Meaning |
|---|---|---|
| `tag_id` | INTEGER | `tags.id` |
| `level` | INTEGER | At least 1; bucket width is `4^level` |
| `bucket` | INTEGER | `ordinalFrom / 4^level` |
| `cnt` | INTEGER | Point count in the bucket (always `4^level` for complete buckets) |
| `step_first` / `step_last` | INTEGER | First/last step in the bucket |
| `min_ordinal` / `min_step` / `vmin` | INTEGER / INTEGER / REAL | Point attaining the minimum |
| `max_ordinal` / `max_step` / `vmax` | INTEGER / INTEGER / REAL | Point attaining the maximum |
| `vmean` | REAL | Bucket mean, weighted by child counts |
| `vlast` | REAL | Last value in the bucket |

PRIMARY KEY `(tag_id, level, bucket)`, `WITHOUT ROWID`.
Parents are written only when all 4 children exist, so incomplete tail buckets have no rows. Ties are represented by the point with the smaller ordinal.

#### `tag_stats`

| Column | Type | Meaning |
|---|---|---|
| `tag_id` | INTEGER | PRIMARY KEY |
| `count` | INTEGER | Valid committed point count |
| `mean` | REAL | Welford mean |
| `m2` | REAL | Welford second moment; exposed by the API as `variance = m2 / count` and `stdDev` |
| `min_value` / `max_value` | REAL | Value range |
| `min_step` / `max_step` | INTEGER | Step range |
| `last_value` | REAL | Latest value |

`WITHOUT ROWID`. `TagStats` is not derived from LOD; it is updated in the same transaction as range-independent statistics over all committed L0 points.
LOD approximates display resolution, so deriving statistics from it would make results depend on the display level and incomplete buckets.

#### `json_lines`

| Column | Type | Meaning |
|---|---|---|
| `ordinal` | INTEGER | PRIMARY KEY; insertion order of nonscalar lines, not a line number in the entire source |
| `type` | TEXT | Nonscalar record type, such as `meta` / `json` / `video` |
| `tag` / `step` / `timestamp` | TEXT / INTEGER / TEXT | Indexing values extracted only when present |
| `json` | TEXT | Original JSON line unchanged |

The current HTTP API does not read this table. It preserves configuration dumps and metadata lines for external SQL analysis.

#### `source_meta`

A `WITHOUT ROWID` key-value table with `k TEXT PRIMARY KEY` / `v TEXT NOT NULL`.

| Key | Meaning |
|---|---|
| `generation` | Metrics cache generation UUID, reissued on every full rebuild |
| `source_kind` | `jsonl` or `jsonl.gz` |
| `source_size` | Most recently observed master size in bytes |
| `source_mtime` | Most recently observed master modification time in milliseconds |
| `source_head_sha256` | SHA-256 of the first 64 KiB |
| `source_commit_tail_sha256` | SHA-256 of the 64 KiB immediately preceding the committed offset |
| `committed_offset` | Finalized source offset: uncompressed bytes for raw input, consumed compressed-stream bytes for gzip |
| `state` | `pending` / `converting` / `ready` / `error` |
| `error_code` / `error_message` | Present only with `state=error` |

### 8.3 Discard/Rebuild Decisions

Check the following before and after opening the cache file. If any applies, delete the cache together with WAL/SHM and recreate it with a new generation. Log the reason as INFO. Resource and DB-connection failures stop that Run instead of deleting its cache as corrupt.

| Category | Reason codes |
|---|---|
| Format | `application_id_mismatch`, `schema_version_mismatch`, `required_table_missing`, `required_column_missing`, `database_corrupt` |
| Metadata values | `generation_invalid`, `state_invalid`, `source_metadata_invalid` |
| Source identity | `source_kind_changed`, `source_head_changed`, `committed_source_tail_changed`, `source_truncated_below_committed_offset`, `source_truncated_below_previous_size` |
| Gzip-specific | `gzip_conversion_session_missing`, `gzip_source_size_changed`, `gzip_source_mtime_changed` |
| Error recheck | `errored_source_size_changed`, `errored_source_mtime_changed` |

Normal startup does not run `PRAGMA quick_check` / `integrity_check`, whose cost scales with DB size.
It performs only lightweight checks of `application_id`, schema version, required tables/columns, `source_meta`, and source fingerprints,
rebuilding caches found inaccessible or inconsistent.
Corruption in data pages not referenced by these checks is not detected at startup; it is handled as a SQLite error during actual ingestion/querying.
Fingerprint I/O failures are propagated to the caller as `IOException`, not flattened into cache mismatches.

An `error` Run is not reread until its source size or mtime changes. After repairing the source, updating the master in that Run folder triggers an automatic rebuild in the next cycle.

## 9. HTTP API

All APIs are under `/api`; `static/index.html` is served at the root.

### 9.1 Workspace API

`GET /api/workspaces.json` returns the current workspace and available choices. Choices are directories
directly under `metricsviewer.workspaces-dir` containing `runs/` or `config/`, sorted by name.
If current is missing, its name is still returned but is not included in the choices.

On initial display, manual or Auto Reload, and focus on the Workspace field, the name saved in localStorage takes precedence if it is in the list.
If no name is saved or the saved name is not in the list, current is saved as the initial value. If the saved workspace differs from current, the server is switched back to the saved one.
Initial display and Reload fetch Runs only after this restoration finishes. On focus, Runs are refetched only if the displayed workspace changed.
While the POST of a manual switch is in progress, an overlapping Reload is skipped because the switch itself refetches Runs.
Tabs of the same origin share the saved name, while the server's current is shared among connected devices.

```json
{"current":"dm_long","workspaces":["_default","dm_long","dm_opt"]}
```

`POST /api/workspace` uses a closed schema accepting only `{"name":"dm_long"}` and returns
204 No Content on success. The current name returns a 204 no-op before existence checking and does not increment the epoch.
An unknown workspace returns 404 `unknown_workspace`; invalid body types, required fields, or unknown fields return 400
`invalid_request`. Malformed-JSON response conversion is restricted to `WorkspaceController` and `TagSetController`,
without changing parse-failure formats for metrics or prioritize APIs.

If a workspace is externally renamed or deleted after the selector is displayed and switching returns `unknown_workspace`,
the client removes that choice, returns to the previous workspace, refreshes the workspace list, and displays a Toast.
For switch failures other than 404, it retains the choice and returns to the previous workspace.
If the POST succeeds but refreshing the workspace list, metadata, or data fails, it keeps the switched workspace
and displays `Workspace switched, but data refresh failed.` in a Toast.
If there is no valid saved name and server current itself has also disappeared from the list, it does not automatically switch elsewhere;
it displays the current value as a disabled `(missing) <name>` option and shows a Toast once per unchanged missing state.

The client disables the workspace selector only while waiting for `POST /api/workspace`. After the response,
it enables the selector once workspace state and the selector are synchronized, allowing another switch even while
workspace-list, metadata, or data refresh is ongoing. Each switch advances the workspace switch revision. A new switch
aborts older metadata/metrics requests and invalidates all rendering revisions. Older switch generations cannot apply
late list/refresh results, failure displays, or Toasts; only the latest switch generation owns follow-up processing.

Within the gate shared with ingestion cycles, switching creates a new snapshot, atomically swaps current, then retires
the old snapshot. API queries retain their initial snapshot lease until completion, preventing identically named Runs
or caches in different workspaces from mixing during a switch. Old display resources close after the last query lease. The process scheduler retains ingestion state and gzip streams, continuing old-workspace conversion in the background. Priority updates carry the epoch and normalized absolute Run paths; late updates from old epochs are ignored.

### 9.2 `GET /api/runs.json`

Returns metadata for the entire Run working set. Every call scans the runs directory, immediately reflecting folder operations.

```
{ "runs": [ {
    "id": "run_20260612-015116",
    "generation": "0f7c...",              // UUID。cacheが無い間はnull
    "stats": { "maxStep": 2000000 },
    "ingest": { "state": "converting", "percentage": 37,
                "error": { "code": "...", "message": "..." } },   // errorはnullなら省略
    "tags": [ { "key": "train/loss", "type": "scalar", "status": "ok",
                "stats": { "minStep": 0, "maxStep": 2000000, "count": 125000,
                           "lastValue": 0.01, "minValue": 0.0, "maxValue": 1.2,
                           "mean": 0.08, "variance": 0.004, "stdDev": 0.063 } } ]
} ] }
```

- `percentage` is derived from `state`: 0 for `pending`, 100 for `ready`, otherwise `committed_offset / source_size` clamped to 0–99. When `source_size` is 0, it is 0 for `error` and 100 otherwise.
- A Run whose cache cannot yet be opened returns `state=pending`, `generation=null`, and `tags=[]`, without failing the whole request.
- Null `ingest.error`, `tags[].stats`, and `tags[].error` are omitted. `generation` remains null in the response.
- This call also maintains LOD page cache generations, discarding pages for Runs removed from the working set and old pages for Runs whose generation changed.

### 9.3 `POST /api/metrics.json`

Request:

```
{ "series": [ { "runId": "...", "tagKey": "...",
                "fromStep": 0, "toStep": 2000000, "stepBucketWidth": 1000, "maxPoints": 8000 } ] }
```

Required headers:

| Header | Contract |
|---|---|
| `X-Query-Channel` | Nonblank string of 1–128 characters, distinct for each pair of browser tab and query type; not trimmed |
| `X-Query-Sequence` | Nonnegative JavaScript safe integer increasing with each POST within the channel |

When the page is created, the browser uses `crypto.randomUUID()` for its channel if available. Where the API is undefined, such as insecure remote HTTP, it generates a tab-specific channel of at most 128 characters from the time and multiple random fragments, preserving access via `http://<host>:8082`.

`fromStep` / `toStep` are required endpoints of a closed interval and must fit JavaScript's safe-integer range (±9,007,199,254,740,991). `stepBucketWidth` is a required positive safe integer. `maxPoints` is optional and defaults to `target-points-per-series`.

Response, per series:

| Field | Meaning |
|---|---|
| `runId` / `tagKey` / `fromStep` / `toStep` | Echoed request values |
| `generation` | Cache generation used for the response; the client discards results not matching the metadata generation |
| `availability` | `ok` / `pending` / `not_found` / `empty` |
| `pointBudget` | Vertex upper bound at the fixed Step width; 0 unless `ok` |
| `stepBucketWidth` | Common display Step width; null unless `ok`. Storage levels are not exposed |
| `issues` | Array of `{scope, code, message}`; omitted when empty |
| `projection` | `kind = "raw"` or `"lod"` |

`availability` is determined as follows, distinguishing `pending` from definitive values according to whether ingestion continues.

| Situation | Ingesting | Ingestion complete |
|---|---|---|
| Run absent from working set | `not_found` | `not_found` |
| Cache cannot open / query fails | `pending` | `pending` |
| Tag not yet present | `pending` | `not_found` |
| Tag exists but has zero points | `pending` | `empty` |
| No points in range | `pending` | `empty` |
| Points in range | `ok` | `ok` |

In the table, Ingesting means the Metrics cache `state` (`source_meta` in §8.2) is `pending` or `converting`, and Ingestion complete means `ready` or `error`. A Run in `error` makes no further ingestion progress, so definitive values are returned.

`MetricsQueryPlanner` calculates each available series' vertex upper bound. Exceeding an individual `maxPoints` or the total `max-points-per-request` returns 422 without changing Step width.

Error responses:

| Status | Body | Trigger |
|---|---|---|
| 400 | `{"code":"invalid_request","message":...}` | Invalid body; missing, empty, overlong, malformed, or out-of-range query headers |
| 409 | `{"code":"superseded","message":...}` | Stopped by a newer query in the same channel, workspace switch, shutdown, or late sequence |
| 422 | `{"seriesCount":N,"requiredPoints":M,"maxPointsPerRequest":K}` or `{"seriesIndex":I,"requiredPoints":M,"maxPoints":K}` | Fixed-resolution request or series exceeds its cap |
| 503 | `{"code":"query_busy","message":...}` + `Retry-After: 2` | Other channels hold all slots and no permit becomes available within five seconds, or a lease cannot be acquired during shutdown |

### 9.4 `POST /api/runs/prioritize`

Accepts `{"runIds": ["...", "..."]}` and replaces the entire ingestion-priority Run set. Success returns 204 No Content.
Nonexistent Run IDs, empty strings, and unknown fields return 400. The client sends this whenever Run selection changes, serializing calls by waiting for the previous send to finish.

### 9.5 Binary Projection Encoding

Numeric sequences are returned as arrays of Base64 strings containing little-endian binary, not JSON numeric arrays. Each chunk contains 250,000 elements, equivalent to 1 MB for floats.

| Series | Element type |
|---|---|
| `steps`, `minSteps`, `maxSteps` | float64 |
| `values`, `mins`, `maxs`, `means` | float32 |

```
raw : { "kind":"raw", "steps":[...], "values":[...] }
lod : { "kind":"lod",
        "minMax":  { "steps":[...], "values":[...] },
        "summary": { "steps":[...], "mins":[...], "maxs":[...],
                     "means":[...], "minSteps":[...], "maxSteps":[...] } }
```

`minMax` contains each bucket's `min` / `max` / `last` points in ordinal order for a polyline; repeated ordinals collapse to one point.
`summary.steps` contains the left edge of each common Step bin and is used for band rendering and bucket-level hover display.
A line needs two points, so the browser draws a trace with only one vertex as a marker instead of a line. The decision is per trace and does not change the lines of other Runs in the same graph.

### 9.6 Tag Sets API and Persistence

`GET /api/tag-sets.json` returns `{"tagSets":[{"name":string,"tags":[string]}]}`, sorted by UTF-16 code units for both names and tags. POST endpoints `/api/tag-sets/create` and `update` take `{"name":string,"tags":[string]}`; `rename` takes `{"name":string,"newName":string}`; `delete` takes `{"name":string}`. Success returns 200 with the full list.

Validate the closed body schema, names, tags, source existence, destination conflicts, and writing in that order. Errors use ApiError: 400 `invalid_request`, 404 `unknown_tag_set`, 409 `tag_set_exists`, and 500 `tag_sets_write_failed`. Only workspace switching and tag sets convert malformed JSON to 400 `invalid_request`; metrics/prioritize failure formats are unchanged. Names trim Unicode White_Space, contain 1–64 code points, reject control characters, and are case-sensitive. Tags are nonempty strings without control characters or duplicates; their presence in Runs is not checked. A same-name rename returns 200 without writing after source existence is checked.

The working file and bundled `initial_tag_sets.json` are JSON objects mapping names to tag arrays. Validate both at startup, rejecting duplicate keys, wrong types, invalid names/tags, and surrounding whitespace in file keys. Always validate the initial file, copying it only when the working file is absent. Write sorted names/tags, two-space indentation, one tag per line, UTF-8 without BOM, LF, and one trailing newline. Replace from a temporary file in the same directory and publish memory only after success. Read the working file only at startup: external edits, including git operations, remain unseen until restart and are overwritten by UI saves. Serialize server mutations; the last writer wins.

Calling a set replaces the entire selection, including tags absent from the visible list. Save and modification comparisons also use the entire selection, while newly discovered tags remain automatically selected. The indicator's title shows counts of added, removed, and hidden differences. Refresh the list at startup, on opening the menu, after mutations, and before Revert. If the selected name disappears, clear it and show a Toast; apply one's own rename/delete to the name first to avoid a false notification. Startup fetch failure preserves the name and selection without determining modifications. Menu-open failure uses a cached list if available and otherwise stays closed. A failed pre-Revert fetch or failed mutation preserves the selection; 404/409 shows a Toast and refreshes the list.

Unsaved changes are kept per set in the browser and are never sent to the server. Calling another set or Deselect keeps the previously selected set's selection if it differs, and the next call of that set restores it instead of the saved contents. Reselecting the selected set leaves the selection unchanged; only Revert returns to the saved contents. Save As does not keep the original set's changes (they are treated as moved to the new set). Renaming moves the changes to the new name; deletion or disappearance from the list discards them. Each list refresh also discards changes that have become equal to the saved contents. The list also marks sets with kept changes with ` *`; `n/m` counts the saved contents. Newly discovered tags are not added to kept changes.

The menu is fixed directly under body to avoid ancestor overflow clipping. It supports ↑↓, Enter, Esc, Enter/Esc within inputs, and outside clicks. Rows show visible/total tags; Save As shows the total selection and hidden count. The working file is tracked in Git and excluded from the release zip; only the initial file is bundled in the jar.

### 9.7 `POST /api/config.json`

The body accepts only `{"runIds":["run_a","run_b"]}`. Run IDs are nonempty strings, and an empty array is valid. Requests violating types, required fields, or unknown fields return 400 `invalid_request`.

The working set is pinned at the start of the request. For each registered Run, `config/config_data.txt` is opened, read, and closed per request. The response's `runs` follows request order; each element has `runId` and `status`.

| status | Condition and additional fields |
|---|---|
| `ok` | Read successfully. Returns `entries` (pairs of `key` and `value`) in lexicographic key order |
| `missing` | File absent. Returns the searched path in `message` |
| `error` | Read or format error. Returns the path and cause in `message`; format errors include the line number and rule number |
| `not_found` | Run absent from the working set. Returns the Run ID in `message` |

The TXT is read with the line rules of the framework's `Properties::Load`. Invalid UTF-8 byte sequences and `$include` are errors. Default keys set with `?=` can be overridden by explicit assignments. Values are returned as strings.

### 9.8 `POST /api/range-stats.json`

The body is `{"series":[{"runId":"run_a","tagKey":"loss","fromStep":0,"toStep":100}]}`. Required headers, closed step intervals, availability, and the 400/409/503 contracts are the same as §9.3. It uses a query channel separate from graphs and does not return 422 for point caps.

The response's `data` returns, in request order, `runId`, `tagKey`, `fromStep`, `toStep`, `generation`, and `availability`. `ok` entries also carry `count`, `mean`, `variance`, `stdDev`, `minValue`, `maxValue`, `lastValue`, `minStep`, and `maxStep`. Step boundaries map to an ordinal range, and all committed L0 points in it are counted. Variance and standard deviation are population values, and the last value is that of the point with the largest ordinal in the range.

## 10. Lifetime, Concurrency, and Error Boundaries

### 10.1 Lifetime

- `MetricsService` starts `LoadingThread` in `@PostConstruct`. `@PreDestroy` calls `MetricsQueryCoordinator.cancelAll()`, waits up to 30 seconds for `LoadingThread` to stop, then calls `WorkspaceManager.shutdown()`.
- Metrics queries acquire a workspace lease after obtaining a coordinator permit. On completion, they release SQL/connections, the lease, and the permit in that order, closing old resources retired by switching before returning the permit.
- `LoadingThread` is the single daemon writer. When no immediately actionable backlog remains, it waits for at most 10 seconds; priority changes, switches, and shutdown wake it. Unexpected RuntimeExceptions are logged as ERROR and stop the writer.
- `WorkspaceManager.shutdown()` is terminal. Once it begins, new leases and workspace switches immediately fail with `IllegalStateException`; an active cycle stops after safely finishing its current block. Existing leases remain usable, and the last release closes retired display resources exactly once. Writer termination or shutdown closes process ingestion resources independently of query leases.
- For Runs undergoing gzip conversion, `GzipInputSessions` retains decompressed streams between blocks. Moving such a Run folder is unsupported during conversion, including background conversion in unopened workspaces. Streams are released on `ready`, failure, removal from registered workspaces, or shutdown.
- `LodPageCache` retains pages made of completed buckets, including the tail page, and discards them when a Run disappears or its generation changes. Capacity overflow evicts entries by access-order LRU.

### 10.2 Concurrency

| Boundary | Mechanism |
|---|---|
| Full cache discard/rebuild | Per-Run-directory lifecycle write lock |
| Ordinary read/write transactions | Read side of the same lock plus WAL |
| Stable snapshot for one query | One read connection per Run retained with `autoCommit=false` |
| Query concurrency/superseding | `MetricsQueryCoordinator` fair permits (up to five seconds waiting), latest sequence per channel, and identity-bearing live tickets; slot cancellation wakes only waiting threads, while running SQL stops through `Statement.cancel()` and checkpoints |
| Workspace switching and queries | Cancel only the old epoch of `SWITCHED`, after releasing the switch gate; do not cancel `NO_OP` or `UNKNOWN` |
| Ingestion writer | Only one `LoadingThread`; multiple writers are not assumed |
| Workspace switching and ingestion | Release the fair switch gate after every ingestion block; a waiting switch request causes early commit at a complete-line boundary, and subsequent cycles use the new epoch while old-workspace work continues as background |
| Priority-set updates | Validate epochs inside the switch gate and ignore old requests; pending updates request early commit and wake. Older scan results do not remove newly added priorities |

### 10.3 Error and Warning Policy

- Fatal source errors (malformed JSON, missing `type`, `tag`, or `value`, invalid steps, corrupt gzip) roll back the transaction and set the Run to `error`. Do not skip the line and continue.
- Single-point anomalies (`null`, nonnumeric, nonfinite, outside float32 range) skip that point and warn once per `(run, tag, reason)`.
- Step regression quarantines only the affected tag, without hiding other tags' committed data.
- Per-Run read failures in `runs.json` become `pending` rather than exceptions, preventing one corrupt Run from removing the whole list.
- `RunWarningRegistry` owns warning suppression and keys it by normalized absolute Run paths, clearing it when a Run leaves registered workspaces. Identical names across workspaces are independent; reintroduction permits warnings again.

- Read/DB-write failures roll back, release the stream, and retain the post-close source/cache observation and reason in memory. Only that Run stops. Attribute changes, removal/reintroduction, or process restart permit retry; other Runs and queries continue. Normal version changes are INFO; read/write failures are ERROR.

### 10.4 Performance Characteristics

- Ingestion parses streams in blocks of at most 1,000,000 lines, without intermediate Lists. A one-second budget or pending priority/switch/shutdown request ends a block at a complete-line boundary. Atomic listing, initialization, commit, and one long record may exceed the soft budget; phase timings record their costs. In either case, L0, LOD, `TagStats`, and source position share the same commit boundary.
- Fully validated `ready` / `error` Runs retain source/cache attributes in process memory. Polling unchanged attributes avoids fingerprints, Metrics master contents, and SQLite connections. These observations disappear on Run removal or process restart; switching display snapshots preserves them.
- Commit frequency drives write volume for growing Runs more than row volume does. L0 and LOD primary keys start with `tag_id`, so even a single additional point per tag rewrites a distinct 4 KiB page for each tag, once to the WAL and once to the database. Appends to caught-up Runs are therefore batched (§10.5).
  On 2026-12-10, four minutes of appends arriving at about 81 KB/s for a 210-tag Run were replayed into a cache copy at different commit intervals. Process writes were 9.75 MB/s at 0.12 s (close to immediate ingestion), 4.28 MB/s at 1 s, 1.75 MB/s at 5 s, 1.09 MB/s at 10 s and 0.53 MB/s at 30 s. Keeping the connection open at 0.12 s gave 7.16 MB/s.
  On the same day, two-minute trials at about 70 KB/s on a Run with a 1.5 GB Metrics master compared Viewer versions with and without batching. Writes fell from 4.67 to 1.61 MB/s for the selected Run and from 2.99 to 1.12 MB/s for an unselected Run. With batching, p95 time from row arrival to commit was 5.3 s for the selected Run and 9.9 s for the unselected Run.
- Range query cost consists of step binary search, bucket reads, and partial-bucket reaggregation. Lower-level reads are needed for stored buckets crossing display Step bins and partial range edges or tails.
- Edges whose step boundary lies outside the tag's step range (`min_step`–`max_step`) skip the binary search because the ordinal is fixed at 0 or the point count. Autorange windows extend one screen to the left and right, so in full-range display both edges take this path.
- LOD pages are read in units of 1024 buckets and remain on the heap, including the tail page. The number of completed buckets per level is determined from the same snapshot's tag point count as `point count / 4^level` (rounded down), because a parent is written the moment its 4 children are complete.
  Buckets beyond this are reaggregated from lower levels without querying the DB, and a held tail page is reread only when it falls short of the completed-bucket count.
  Completed buckets are never rewritten, so a query on an old snapshot gets the same result even when it uses a page read under a newer snapshot.
  If a read page falls short of the completed-bucket count, this is a cache invariant violation, and that series becomes `query_error`.
- The tail page is also retained because the tail page of a Run that has finished ingestion never fills up; without retention, every single-bucket lookup would reread the whole page. In a request for 616 series from five 100M-step Runs side by side, this accounted for 80% of query time.
- One page occupies at most `1024 × 96` bytes (eight long columns plus four double columns).
- Responses use Base64 binary, so HTTP compression is disabled by default to avoid CPU cost.

### 10.5 All-Workspace Maintenance and Resource Budgets

Inspect every workspace at startup and ten seconds after completing the previous full scan. Each segment handles at most 128 Runs or 50ms and resumes its remaining iterator next time. Directory listing is atomic and timed separately. Unchanged attributes avoid SQLite, fingerprints, and master contents. Initial or changed source/cache/WAL attributes trigger a short header read; old schemas are queued without interpreting old tables. Deletion and full validation happen only when work actually starts. Selected Run attributes are also probed at every block boundary. When a priority set exists, idle wait is at most one second, keeping admitted selected Runs responsive without shortening the ten-second global scan period.

For a caught-up Run (`ready`), the next inspection picks up appends once five seconds have elapsed since the previous block ended. The selected Run gets additional checks every second, giving an ingestion interval of about 5–6 seconds. Other Runs use the workspace scan, roughly every 10 seconds. An append after a longer idle period is picked up on the next check.
Data appended during a block follows the same interval. The observation retains the pre-read source attributes, so the next eligible inspection ingests remaining rows even if appends stop.
`converting` Runs continue reading without delay. Attribute changes for `error` Runs, changes in Metrics master type, replacement or truncation, and cache deletion or replacement bypass the delay. So do cache-only or WAL-only changes when no appends are pending.
Changes in cache or WAL attributes while appends are pending do not end the wait because closing a UI read connection can trigger a checkpoint. If appends remain after the interval, the next inspection ingests them and performs normal cache validation.

Input uses 64KiB buffers; L0, LOD, and non-scalar INSERT batches are limited to 4096 rows. Non-scalar pending strings also flush at 1MiB (UTF-16 character count times two); a single longer record is handled alone. Successful completion flushes batches, statistics, and source metadata in one transaction. Exceptional close never flushes pending batches.

At most sixteen gzip streams are open process-wide. A new background gzip starts only when fewer than four started non-priority streams exist. Selected Runs can start up to the total limit; already-started streams continue when deselected. When the source changes from gzip to raw, release the old gzip stream before ingestion. Slot waits never evict streams, log their reason only on transitions, and report `waitMs` on resumption.

Workspace inspection summaries are INFO on initial inspection and changed results only. Rebuild start/progress/completion logs identify workspace, Run, and generation. Counts use `scope=since_start` and include committed values only. Progress follows a commit at least thirty seconds apart. Gzip percentages are approximate and remain below 100% until EOF validation and final commit. `elapsedMs` includes waiting; `processingMs` measures work. Phase timings separate preparation, reader, parsing, L0, LOD, non-scalar writes, flush/statistics, metadata, commit, and resources. Rates use actual processing time. Ordinary appends are not logged as rebuilds.

Write connections use `PRAGMA cache_size=-16384`, a 16MiB page-cache target, to retain tag-specific L0/LOD pages and reduce spill, addressing the measured commit overhead of short blocks. This connection-local internal value changes neither storage schema nor read connections. SQLite native memory is excluded from JVM heap peaks. See [SQLite cache_size](https://www.sqlite.org/pragma.html#pragma_cache_size).

## 11. Build and Dependencies

### 11.1 Project Coordinates

| Item | Value |
|---|---|
| groupId / artifactId | `io.github.kazukin123.anetlab` / `metrics-viewer` |
| version | `0.1.0-SNAPSHOT` |
| packaging | `jar` (`finalName = metrics-viewer`) |
| Java | 17 (`maven.compiler.release`) |
| encoding | UTF-8 |

### 11.2 Dependencies

| groupId:artifactId | Version | Scope | Purpose |
|---|---|---|---|
| `org.springframework.boot:spring-boot-starter-web` | 3.5.7 | compile | Embedded Tomcat, Spring MVC, Jackson auto-configuration, static resource serving |
| `org.springframework.boot:spring-boot-starter-logging` | 3.5.7 | compile | SLF4J + Logback |
| `com.fasterxml.jackson.core:jackson-databind` | 2.20.1 | compile | Parsing individual JSONL lines and binding API requests/responses |
| `org.xerial:sqlite-jdbc` | 3.53.1.0 | compile | Metrics cache (`jdbc:sqlite:`) |
| `org.webjars.npm:plotly.js-dist-min` | 2.35.3 | compile | Plotly served from within the jar |
| `org.projectlombok:lombok` | 1.18.42 | compile (optional) | View model `@Data` / `@Builder` |
| `org.springframework.boot:spring-boot-devtools` | 3.5.7 | compile (optional) | Development only; restart disabled in `spring-devtools.properties` |
| `org.springframework.boot:spring-boot-starter-test` | 3.5.7 | test | JUnit 5, `@SpringBootTest`, MockMvc |
| `com.microsoft.playwright:playwright` | 1.60.0 | test | Browser display tests; also brings `com.google.gson` transitively |

`jackson-databind` and logging also arrive through starters, but are explicitly declared to pin their versions.

### 11.3 Build Plugins

| Plugin | Version | Configuration |
|---|---|---|
| `spring-boot-maven-plugin` | 3.5.7 | `repackage` generates an executable JAR |
| `maven-compiler-plugin` | 3.15.0 | `release=17`, `parameters=true`, `proc=full`, with lombok as annotation processor |

Java coding conventions are defined in [checkstyle.xml](../../src/apps/metrics-viewer/checkstyle.xml): tab indentation (width 4, continuation 8), maximum line length 120, `FinalLocalVariable`, and standard naming rules. Eclipse settings reside in `.checkstyle` and formatter definitions.

### 11.4 Build and Run

```powershell
Set-Location src\apps\metrics-viewer
mvn -B test
mvn -B package
Set-Location ..\..\..\apps\runner
java -Xmx1g -jar ..\metrics-viewer\bin\metrics-viewer.jar --server.port=8082
```

### 11.5 Frontend Assets

The frontend has no npm or other build step; `src/main/resources/static` is served directly.
Plotly is served from a WebJar included in the jar, so graphs render even where the browser cannot connect externally.

## 12. Tests and Extension Checklist

Tag sets are covered by `TagSetStoreTest`, `TagSetApiIntegrationTest`, and `TagSetPlaywrightTest`. See the [RFD0111 validation README](../../src/core/base/testdata/rfd0111/README.md) for procedures including packaging.

### 12.1 Test Organization

| Area | Main tests |
|---|---|
| Cache DB format and discard/rebuild | `MetricsCacheDatabaseIntegrationTest`, `MetricsCacheIntegrationTest` |
| Ingestion (blocks, gzip, errors, quarantine) | `MetricsIngestorIntegrationTest` |
| Encoding numerical arrays into Base64 chunks | `MetricTraceEncoderTest` |
| LOD construction and projection | `MetricsLodIntegrationTest`, `LodPageCacheTest` |
| scheduling / workspace lifetime | `IngestSchedulerTest`, `CacheMaintenanceTest`, `LoadingThreadTest`, `WorkspaceManagerTest`, `WorkspaceSnapshotIntegrationTest` |
| Query planning and snapshots | `MetricsQueryPlannerTest`, `MetricsRepositorySnapshotIntegrationTest`, `MetricsRepositoryStepRangeIntegrationTest`, `MetricsQueryConcurrencyTest` |
| HTTP API | `MetricsApiIntegrationTest`, `WorkspaceApiIntegrationTest`, `SeriesAvailabilityTest`, `HttpAccessLogFilterTest` |
| Scanning and configuration | `RunScannerTest`, `MetricsViewerSettingsTest`, `ConfigTextReaderTest` |
| Run comparison and offline rendering | `RunComparisonPlaywrightTest` |
| Browser UI | `RunListPlaywrightTest`, `TagListPlaywrightTest`, `MetricsPlotPlaywrightTest`, `GraphInteractionPlaywrightTest`, `ReloadPlaywrightTest`, `SignedLogPlaywrightTest`, `OutlierRangePlaywrightTest`, `WorkspaceSelectorPlaywrightTest` |

Playwright tests launch Microsoft Edge by default. Without Edge, `Assumptions` skips them rather than failing.
Each test opens a fresh context; routes, `localStorage`, and Plotly state are not shared.

### 12.2 Change Checklist

See the [RFD0090 validation README](../../src/core/base/testdata/rfd0090/README.md) for procedures, performance comparisons, and persistent-data equality evidence.

1. Increment `SCHEMA_VERSION` when changing the cache schema. Do not write migrations; test that old caches are silently discarded and rebuilt.
2. The externalName values of `IngestState` and `SeriesAvailability` are persistent and exposed over HTTP. Adding values is allowed; renaming or removing existing values is incompatible.
3. Add new ingestion work to the same transaction. Splitting L0, LOD, `TagStats`, and `source_meta` across commits breaks consistency on crashes.
4. When changing LOD, verify both persistence of completed buckets only and reaggregation of partial edge buckets from lower levels. `LodPageCache` derives the completed-bucket count from the tag point count, so when changing when parents are written, change this derivation as well.
5. Build TagStats from all committed L0 points, and range statistics from all committed L0 points in the specified step range. When changing the framework's line rules for config TXT, update Viewer's `ConfigTextReader` and its verification in the same change.
6. After changing Step resolution or point caps, test width consistency across 1–4 Runs, selection order, zoom/pan/reset/resize, and 422/503 boundaries. See the [validation README](../../src/core/base/testdata/rfd0089/README.md) for RFD0089 procedures.
7. Keep new client state in the client app so it survives Plotly DOM reconstruction during Reload.
   If the input determines a graph's appearance, add it to the shared display model render key (`PlotlyController._graphModel` / `_graphDisplayKey`). State changed directly in Plotly must also be read back with `capturePlotState` and reflected in the model. An input omitted from the model cannot invalidate drawing or reject late results when it changes.
   If the condition affects a window's contents, also reflect it in the Reload freshness check (`DataCache.isOutdated`).
8. For long-running Runs, verify that the same range returns identical results during ingestion (`converting`) and after completion (`ready`).
9. Verify that folder changes are reflected by the next inspection and that raw input handles close after each block. Gzip conversions retain input handles, including background conversions in unopened workspaces; stop Viewer before moving those Run folders.

## 13. Related Documents

- [Run Analysis User Guide](030_user_guide_analysis.en.md)
- [Development Environment](040_development_environment.en.md)
- [Observability](140_observability.en.md)
- [Applications and Tools](160_applications_and_tools.en.md)
- [ADR: Metrics Cache as a Disposable Derivative](../adr/0015-metrics-cache-disposable-derivative.md)
- [Domain Glossary](../../CONTEXT.md)
