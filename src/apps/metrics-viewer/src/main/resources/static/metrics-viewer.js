/* Metrics Viewer: SQLite range cache client */

const API_BASE_URL = "/api";
const AUTO_RELOAD_INTERVAL_MS = 30000;
const INGEST_POLL_INTERVAL_MS = 4000;
const VIEWPORT_DEBOUNCE_MS = 150;
const RANGE_STATS_DEBOUNCE_MS = 200;
const DETAIL_CACHE_BYTES = 64 * 1024 * 1024;
const PREVIEW_BINS = 64;
const RUN_SOLO_INTERVAL_MS = 350;
const SIDE_PANEL_RELOAD_INTERVAL_MS = 350;
const GRAPH_SCROLL_LOCK_DRAG_THRESHOLD_PX = 1;
const HOVER_SCROLL_DELAY_MS = 300;
const RUN_INFO_SHOW_DELAY_MS = 300;
const RUN_INFO_HIDE_DELAY_MS = 200;
const COPY_FEEDBACK_MS = 1200;
const GRAPH_HEIGHT_MIN_PX = 150;
const GRAPH_HEIGHT_MAX_PX = 800;
const GRAPH_HEIGHT_STEP_PX = 50;
const GRAPH_HEIGHT_DEFAULT_PX = 300;
// CSSの.graph-blockのmargin-bottomと同じ。graphを描く前に並びの位置を見積もるときに使う。
const GRAPH_BLOCK_GAP_PX = 10;
const MAX_SAFE_STEP = Number.MAX_SAFE_INTEGER;
const STORAGE_KEY_TAGS = "anet.metricsviewer.activeTags";
const STORAGE_KEY_TAG_SET = "anet.metricsviewer.tagSet";
const STORAGE_KEY_TAG_SET_DRAFTS = "anet.metricsviewer.tagSetDrafts";
const STORAGE_KEY_KNOWN_TAGS = "anet.metricsviewer.knownTags";
const STORAGE_KEY_LOG_SCALE_TAGS = "anet.metricsviewer.logScaleTags";
const STORAGE_KEY_PERCENTILE_BOUNDS = "anet.metricsviewer.percentileBounds";
// p5–p95 / p1–p99の択一トグルだった頃の保存key。読まずに消す。
const DISCARDED_STORAGE_KEYS = Object.freeze([
	"anet.metricsviewer.ignoreOutlierTags",
	"anet.metricsviewer.p1P99Tags"
]);
const STORAGE_KEY_GRAPH_SCROLL_LOCK = "anet.metricsviewer.graphScrollLockEnabled";
const STORAGE_KEY_LOD_MODE = "anet.metricsviewer.lodDisplayMode";
const STORAGE_KEY_WORKSPACE = "anet.metricsviewer.workspace";
const STORAGE_KEY_AUTO_RECOLOR = "anet.metricsviewer.autoRecolorEnabled";
const STORAGE_KEY_TAGS_SELECTED_ONLY = "anet.metricsviewer.tagsSelectedOnly";
const STORAGE_KEY_GRAPH_HEIGHT = "anet.metricsviewer.graphHeight";
const STORAGE_KEY_MAIN_TAB = "anet.metricsviewer.mainTab";
// graph headerの下限・上限ボタンが押すたびに進む段(percent)。先頭が制限なし。
const LOWER_PERCENTILE_STEPS = Object.freeze([0, 1, 5]);
const UPPER_PERCENTILE_STEPS = Object.freeze([100, 99, 95]);

// 初期化の段階。スクリーンショットモードは段階と独立に切り替わるので、ここに含めずフラグで持つ。
const Mode = Object.freeze({
	UNINITIALIZED: "uninitialized",
	META_LOADING: "metaLoading",
	NORMAL: "normal",
	ERROR: "error"
});

const LodDisplayMode = Object.freeze({
	MIN_MAX: "MinMax",
	MEAN: "Mean",
	BAND: "Band"
});

const RUN_COLORS = Object.freeze([
	"#2F7DE1", "#F2C230", "#7A5CFF", "#008B8B", "#F05A28",
	"#C678DD", "#FF9F1C", "#00A99D", "#A3C720", "#E23B4F",
	"#2FBF71", "#E75A9B", "#D1D83B", "#B83280", "#00B36B",
	"#A6761D", "#4656D9", "#C85A17", "#D83BD2", "#A65A2E"
]);

function getRunColors() {
	return RUN_COLORS;
}

function encodePlotlyTraceUidPart(value) {
	const bytes = new TextEncoder().encode(String(value));
	return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

function makePlotlyTraceUid(runId, tagKey, suffix = "") {
	return `mv_${encodePlotlyTraceUidPart(runId)}_${encodePlotlyTraceUidPart(tagKey)}_${suffix}`;
}

function graphId(tagKey) {
	return `graph-${encodePlotlyTraceUidPart(tagKey)}`;
}

function decodeBase64Bytes(input) {
	if (!input) return new Uint8Array(0);
	const chunks = typeof input === "string" ? [input] : input;
	if (!Array.isArray(chunks)) return new Uint8Array(0);
	let totalBytes = 0;
	for (const chunk of chunks) {
		let padding = 0;
		if (chunk.endsWith("==")) padding = 2;
		else if (chunk.endsWith("=")) padding = 1;
		totalBytes += chunk.length * 3 / 4 - padding;
	}
	const bytes = new Uint8Array(totalBytes);
	let offset = 0;
	for (const chunk of chunks) {
		const binary = atob(chunk);
		for (let i = 0; i < binary.length; i++) bytes[offset + i] = binary.charCodeAt(i);
		offset += binary.length;
	}
	return bytes;
}

function base64ToFloat32Array(input) {
	const bytes = decodeBase64Bytes(input);
	const values = new Float32Array(Math.floor(bytes.length / Float32Array.BYTES_PER_ELEMENT));
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	for (let i = 0; i < values.length; i++) values[i] = view.getFloat32(i * 4, true);
	return values;
}

function base64ToFloat64Array(input) {
	const bytes = decodeBase64Bytes(input);
	const values = new Float64Array(Math.floor(bytes.length / Float64Array.BYTES_PER_ELEMENT));
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	for (let i = 0; i < values.length; i++) values[i] = view.getFloat64(i * 8, true);
	return values;
}

function decodeProjection(projection) {
	if (!projection) return null;
	if (projection.kind === "raw") {
		return Object.freeze({
			kind: "raw",
			steps: base64ToFloat64Array(projection.steps),
			values: base64ToFloat32Array(projection.values)
		});
	}
	if (projection.kind !== "lod") return null;
	return Object.freeze({
		kind: "lod",
		minMax: Object.freeze({
			steps: base64ToFloat64Array(projection.minMax?.steps),
			values: base64ToFloat32Array(projection.minMax?.values)
		}),
		summary: Object.freeze({
			steps: base64ToFloat64Array(projection.summary?.steps),
			mins: base64ToFloat32Array(projection.summary?.mins),
			maxs: base64ToFloat32Array(projection.summary?.maxs),
			means: base64ToFloat32Array(projection.summary?.means),
			minSteps: base64ToFloat64Array(projection.summary?.minSteps),
			maxSteps: base64ToFloat64Array(projection.summary?.maxSteps)
		})
	});
}

function clampSafeStep(value) {
	if (!Number.isFinite(value)) return 0;
	return Math.max(-MAX_SAFE_STEP, Math.min(MAX_SAFE_STEP, Math.trunc(value)));
}

// windowを取得した時点のtag metadata。Reloadで取り直しが要るかを、今のmetadataと比べて決める。
function tagVersion(tag) {
	return {
		tagCount: Number(tag?.stats?.count ?? 0),
		tagMaxStep: tag?.stats ? Number(tag.stats.maxStep) : -Infinity,
		tagStatus: tag?.status ?? null
	};
}

function sameRenderKey(left, right) {
	return Array.isArray(left)
			&& Array.isArray(right)
			&& left.length === right.length
			&& left.every((value, index) => value === right[index]);
}

function clamp(value, min, max) {
	return Math.max(min, Math.min(value, max));
}

function formatMetricValue(value) {
	if (!Number.isFinite(value)) return String(value);
	if (value === 0) return "0";
	const absolute = Math.abs(value);
	if (absolute >= 10000 || absolute < 0.001) {
		return value.toExponential(3).replace("e+", "e");
	}
	return String(Number(value.toPrecision(6)));
}

function colorWithAlpha(hex, alpha) {
	const value = hex.replace("#", "");
	const r = Number.parseInt(value.slice(0, 2), 16);
	const g = Number.parseInt(value.slice(2, 4), 16);
	const b = Number.parseInt(value.slice(4, 6), 16);
	return `rgba(${r},${g},${b},${alpha})`;
}

function hexToOklab(hex) {
	// sRGB -> 線形RGB -> OKLab。見え方の近さをユークリッド距離で測れる空間へ移す。
	const value = hex.replace("#", "");
	const toLinear = channel => {
		const scaled = Number.parseInt(channel, 16) / 255;
		return scaled <= 0.04045 ? scaled / 12.92 : ((scaled + 0.055) / 1.055) ** 2.4;
	};
	const r = toLinear(value.slice(0, 2));
	const g = toLinear(value.slice(2, 4));
	const b = toLinear(value.slice(4, 6));
	const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
	const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
	const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
	return [
		0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
	];
}

function oklabDistance(hexA, hexB) {
	const a = hexToOklab(hexA);
	const b = hexToOklab(hexB);
	return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function minColorDistance(color, fixedColors) {
	// 確定済みの色が無い間は制約が無いので +∞ とする。
	let minimum = Infinity;
	for (const fixed of fixedColors) minimum = Math.min(minimum, oklabDistance(color, fixed));
	return minimum;
}

function farthestColorFrom(fixedColors, usedColors) {
	// 未使用色のうち確定済みの色から最も遠いものを選ぶ。同値はRUN_COLORSの並び順で先勝ち。
	let bestColor = null;
	let bestDistance = -1;
	for (const color of getRunColors()) {
		if (usedColors.has(color)) continue;
		const distance = minColorDistance(color, fixedColors);
		if (distance > bestDistance) {
			bestDistance = distance;
			bestColor = color;
		}
	}
	return { color: bestColor, distance: bestDistance };
}

function setToggleState(element, on) {
	if (!element) return;
	element.classList.toggle("active", on);
	element.setAttribute("aria-pressed", on ? "true" : "false");
}

function isUnboundedPercentile(bounds) {
	return bounds.lower === LOWER_PERCENTILE_STEPS[0] && bounds.upper === UPPER_PERCENTILE_STEPS[0];
}

function nextPercentileStep(steps, current) {
	return steps[(steps.indexOf(current) + 1) % steps.length];
}

function isSupersededMetricsError(error) {
	return error?.status === 409 && error?.code === "superseded";
}

// 後から来た要求に打ち切られた要求。失敗ではなく、後の要求が同じ仕事を引き継ぐ。
function isCancelledRequestError(error) {
	return error?.name === "AbortError" || isSupersededMetricsError(error);
}

// Heightスライダーが取れる値。刻みに乗らない値はスライダーが丸めて表示し、実際の高さとずれるので受け付けない。
function isValidGraphHeight(height) {
	return Number.isInteger(height)
			&& height >= GRAPH_HEIGHT_MIN_PX
			&& height <= GRAPH_HEIGHT_MAX_PX
			&& (height - GRAPH_HEIGHT_MIN_PX) % GRAPH_HEIGHT_STEP_PX === 0;
}

function formatCount(value) {
	return Number.isFinite(value) ? value.toLocaleString("en-US") : "-";
}

// 選択範囲をコピーする旧来の経路。Clipboard APIが使えないか拒まれたときの代わりに使う。
function copyTextBySelection(text) {
	const area = document.createElement("textarea");
	area.value = text;
	area.setAttribute("readonly", "");
	area.style.cssText = "position:fixed;left:-9999px;top:0;opacity:0";
	document.body.append(area);
	try {
		area.select();
		if (!document.execCommand("copy")) throw new Error("the browser refused to copy");
	} finally {
		area.remove();
	}
}

function createQueryChannel() {
	if (typeof globalThis.crypto?.randomUUID === "function") {
		return globalThis.crypto.randomUUID();
	}
	return [
		"tab",
		Date.now().toString(36),
		Math.random().toString(36).slice(2),
		Math.random().toString(36).slice(2),
		Math.random().toString(36).slice(2)
	].join("-");
}

class Toast {
	static show(message, durationMs = 2500) {
		const element = document.createElement("div");
		element.className = "toast";
		element.setAttribute("role", "alert");
		element.textContent = message;
		document.body.appendChild(element);
		setTimeout(() => element.remove(), durationMs);
	}
}

class DataFetcher {
	constructor() {
		this.metadataController = null;
		this.metricsController = null;
		this.priorityTail = Promise.resolve();
		this.queryChannel = createQueryChannel();
		this.querySequence = 0;
		this.rangeQueryChannel = this.queryChannel + "-range-stats";
		this.rangeQuerySequence = 0;
	}

	async fetchRuns() {
		if (this.metadataController) this.metadataController.abort();
		this.metadataController = new AbortController();
		const response = await fetch(`${API_BASE_URL}/runs.json`, {
			signal: this.metadataController.signal
		});
		if (!response.ok) throw new Error(`Failed runs.json: ${response.status}`);
		return response.json();
	}

	async fetchConfig(runIds, signal) {
		const response = await fetch(`${API_BASE_URL}/config.json`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ runIds }),
			signal
		});
		if (!response.ok) throw new Error(`Failed config.json: ${response.status}`);
		return response.json();
	}

	async fetchWorkspaces() {
		const response = await fetch(`${API_BASE_URL}/workspaces.json`);
		if (!response.ok) throw new Error(`Failed workspaces.json: ${response.status}`);
		return response.json();
	}

	async fetchTagSets() {
		const response = await fetch(`${API_BASE_URL}/tag-sets.json`);
		if (!response.ok) throw new Error(`Failed tag-sets.json: ${response.status}`);
		return response.json();
	}

	async writeTagSet(operation, body) {
		const response = await fetch(`${API_BASE_URL}/tag-sets/${operation}`, {
			method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
		});
		const payload = await response.json();
		if (!response.ok) {
			const error = new Error(payload.message ?? `Failed tag set ${operation}: ${response.status}`);
			error.status = response.status;
			throw error;
		}
		return payload;
	}

	async switchWorkspace(name) {
		const response = await fetch(`${API_BASE_URL}/workspace`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ name })
		});
		if (!response.ok) {
			const payload = await response.json().catch(() => null);
			const error = new Error(payload?.message ?? `Failed workspace switch: ${response.status}`);
			error.status = response.status;
			error.code = payload?.code ?? null;
			throw error;
		}
	}

	async fetchIngestProgress() {
		const response = await fetch(`${API_BASE_URL}/runs.json`);
		if (!response.ok) throw new Error(`Failed runs.json: ${response.status}`);
		return response.json();
	}

	async fetchMetrics(series) {
		this.abortMetrics();
		this.metricsController = new AbortController();
		return this.fetchSeries("metrics.json", series, this.queryChannel,
				this.querySequence++, this.metricsController.signal);
	}

	async fetchRangeStats(series, signal) {
		return this.fetchSeries("range-stats.json", series, this.rangeQueryChannel,
				this.rangeQuerySequence++, signal);
	}

	async fetchSeries(path, series, channel, sequence, signal) {
		const response = await fetch(`${API_BASE_URL}/${path}`, {
			method: "POST",
			headers: {
				"Content-Type": "application/json",
				"X-Query-Channel": channel,
				"X-Query-Sequence": String(sequence)
			},
			body: JSON.stringify({ series }),
			signal
		});
		if (!response.ok) {
			const body = await response.text();
			let payload = null;
			try {
				payload = JSON.parse(body);
			} catch (_error) {
				// Non-JSON error bodies retain the existing message-only behavior.
			}
			const error = new Error(`Failed ${path}: ${response.status} ${body}`);
			error.status = response.status;
			error.code = payload?.code ?? null;
			throw error;
		}
		return response.json();
	}

	async prioritize(runIds) {
		const send = async () => {
			const response = await fetch(`${API_BASE_URL}/runs/prioritize`, {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ runIds })
			});
			if (!response.ok) throw new Error(`Failed prioritize: ${response.status}`);
		};
		this.priorityTail = this.priorityTail.catch(() => {}).then(send);
		return this.priorityTail;
	}

	abortMetrics() {
		if (this.metricsController) {
			this.metricsController.abort();
			this.metricsController = null;
		}
	}

	abortAll() {
		this.abortMetrics();
		if (this.metadataController) {
			this.metadataController.abort();
			this.metadataController = null;
		}
	}
}

class DataCache {
	constructor() {
		this.runs = new Map();
		this.windows = new Map();
		this.previews = new Map();
	}

	updateRuns(runArray) {
		const next = new Map();
		for (const run of runArray ?? []) next.set(run.id, run);
		for (const [runId, previous] of this.runs) {
			const current = next.get(runId);
			if (!current || current.generation !== previous.generation) this.removeRun(runId);
		}
		this.runs = next;
	}

	// 進捗pollの応答から取り込みの進みだけを写す。tagと統計は手動・Auto Reloadのmetadata取得だけが更新する。
	// 世代が変わったRunはwindowの破棄が要るので触らず、次のmetadata取得に任せる。
	updateIngest(runArray) {
		for (const run of runArray ?? []) {
			const cached = this.runs.get(run.id);
			if (cached && cached.generation === run.generation) this.runs.set(run.id, { ...cached, ingest: run.ingest });
		}
	}

	removeRun(runId) {
		this.runs.delete(runId);
		for (const map of [this.windows, this.previews]) {
			for (const key of map.keys()) if (key.startsWith(`${runId}\u0000`)) map.delete(key);
		}
	}

	clear() {
		this.runs.clear();
		this.windows.clear();
		this.previews.clear();
	}

	getRuns() {
		return Object.fromEntries(this.runs);
	}

	getRun(runId) {
		return this.runs.get(runId) ?? null;
	}

	getRunIds() {
		return [...this.runs.keys()];
	}

	getTag(runId, tagKey) {
		return this.getRun(runId)?.tags?.find(tag => tag.key === tagKey) ?? null;
	}

	getTagKeys(runId) {
		return (this.getRun(runId)?.tags ?? []).map(tag => tag.key);
	}

	getWindow(runId, tagKey) {
		return this.windows.get(this._key(runId, tagKey)) ?? null;
	}

	decodeWindow(result, request) {
		return Object.freeze({
			runId: result.runId,
			tagKey: result.tagKey,
			generation: result.generation,
			fromStep: result.fromStep,
			toStep: result.toStep,
			availability: result.availability,
			pointBudget: result.pointBudget,
			stepBucketWidth: result.stepBucketWidth,
			issues: Object.freeze([...(result.issues ?? [])]),
			projection: decodeProjection(result.projection),
			tagCount: request.tagCount,
			tagMaxStep: request.tagMaxStep,
			tagStatus: request.tagStatus
		});
	}

	// 1 graph分のdecodeがすべて成功した後で一括公開する。
	replaceGraph(results, requests, preview = false) {
		const windows = results.map((result, index) => this.decodeWindow(result, requests[index]));
		const map = preview ? this.previews : this.windows;
		for (const window of windows) map.set(this._key(window.runId, window.tagKey), window);
	}

	windowBytes(window) {
		const bytes = value => ArrayBuffer.isView(value) ? value.byteLength
				: value && typeof value === "object" ? Object.values(value).reduce((sum, item) => sum + bytes(item), 0) : 0;
		return 1024 + bytes(window.projection);
	}

	detailBytes() {
		return [...this.windows.values()].reduce((sum, window) => sum + this.windowBytes(window), 0);
	}

	retainWindows(runIds, tagKeys, nearbyTags) {
		// 選択対象は容量内で保持する。近傍をLRUの末尾へ動かし、遠い古いwindowから解放する。
		for (const map of [this.windows, this.previews]) {
			for (const [key, window] of map) {
				if (!runIds.has(window.runId) || !tagKeys.has(window.tagKey)) map.delete(key);
			}
		}
		for (const [key, window] of [...this.windows]) {
			if (nearbyTags.has(window.tagKey)) { this.windows.delete(key); this.windows.set(key, window); }
		}
		let size = this.detailBytes();
		for (const [key, window] of this.windows) {
			if (size <= DETAIL_CACHE_BYTES) break;
			if (nearbyTags.has(window.tagKey)) continue;
			size -= this.windowBytes(window);
			this.windows.delete(key);
		}
	}

	needsFetch(runId, tagKey, target, viewport, { force = false, refresh = false } = {}) {
		if (force) return true;
		const current = this.getWindow(runId, tagKey);
		if (!current || current.generation !== this.getRun(runId)?.generation) return true;
		if (current.fromStep > viewport.from || current.toStep < viewport.to) return true;
		if (current.availability === "ok" && current.stepBucketWidth !== target.stepBucketWidth) return true;
		return refresh && this.isOutdated(current, this.getTag(runId, tagKey));
	}

	// Reload(手動・Auto)で、取得後にtagが変わってwindowの内容が古くなったかを判定する。
	isOutdated(window, tag) {
		// 取り込み中や照会失敗で値が確定していないwindowは、件数が変わらなくても取り直す。
		if (window.availability !== "ok" && window.availability !== "empty") return true;
		const current = tagVersion(tag);
		if (current.tagStatus !== window.tagStatus) return true;
		if (current.tagCount === window.tagCount) return false;
		// stepはtag内で非減少なので、追記された点のstepは取得時の最終step以上になる。
		// windowの右端がそこへ届いていなければ、追記点はwindowの外にあり内容は変わらない。
		return window.toStep >= window.tagMaxStep;
	}

	_key(runId, tagKey) {
		return `${runId}\u0000${tagKey}`;
	}
}

// グラフのホバー表示。Plotly のラベルは位置も見た目も選べないので、
// ガイド線・系列の点・値の吹き出しをまとめて自前で描く。
class HoverOverlay {
	static TIP_GAP_PX = 10;
	static TOUCH_TIP_LIFT_PX = 14;
	static touchDismissInstalled = false;

	static attach(block, plot, app) {
		return new HoverOverlay(block, plot, app);
	}

	constructor(block, plot, app) {
		this.plot = plot;
		this.app = app;
		this.shownByTouch = false;
		this.root = document.createElement("div");
		this.root.className = "graph-hover-overlay";
		this.root.__mvOverlay = this;
		this.guide = document.createElement("div");
		this.guide.className = "hover-guide";
		this.dots = document.createElement("div");
		this.tip = document.createElement("div");
		this.tip.className = "hover-tip";
		this.root.append(this.guide, this.dots, this.tip);
		block.append(this.root);
		plot.on("plotly_hover", event => this.show(event));
		plot.on("plotly_unhover", event => this._onUnhover(event));
		// タップに plotly_hover は来ない。Plotly はタップを Fx.click として扱い hover を
		// noHoverEvent 付きで呼ぶので、点の情報が届くのは plotly_click だけ。
		// マウスは plotly_hover で足りるうえ、タップ直後には互換マウスイベント由来の
		// plotly_click も続けて届くので、ここで拾うのはタッチ発の分だけにする。
		plot.on("plotly_click", event => {
			if (HoverOverlay.isTouchEvent(event?.event)) this.show(event);
		});
		HoverOverlay.ensureTouchDismiss();
	}

	// タップで出した表示には plotly_unhover が来ないので、グラフ外のタップで閉じる。
	// ページに 1 つあれば足りるため、最初の attach でだけ登録する。
	static ensureTouchDismiss() {
		if (HoverOverlay.touchDismissInstalled) return;
		HoverOverlay.touchDismissInstalled = true;
		document.addEventListener("touchstart", event => {
			for (const root of document.querySelectorAll(".graph-hover-overlay")) {
				if (!root.parentElement?.contains(event.target)) root.__mvOverlay?.hide();
			}
		}, { capture: true, passive: true });
	}

	static isTouchEvent(raw) {
		return Boolean(raw?.changedTouches ?? raw?.touches);
	}

	_onUnhover(event) {
		// タップの直後、ブラウザは互換マウスイベントを送ってくる。その末尾の mouseout で
		// 消すとタップ表示が一瞬で消えるので、タッチで出した表示はタッチ側の操作
		// (グラフ外タップ・ドラッグ)とマウスの再ホバーでだけ閉じる。
		if (this.shownByTouch && !HoverOverlay.isTouchEvent(event?.event)) return;
		this.hide();
	}

	hide() {
		this.shownByTouch = false;
		this.root.style.display = "none";
	}

	show(event) {
		// 先に可視化する。display:none の要素は矩形がすべて 0 で返るため測れない。
		this.root.style.display = "block";
		const frame = this._frame(event);
		this.shownByTouch = Boolean(frame?.touch);
		const rows = frame ? this._rows(event?.points, this._cursorX(frame)) : [];
		if (!rows.length) {
			this.hide();
			return;
		}
		this._renderTip(rows, rows[0].x);
		this._renderDots(rows, frame);
		this._placeGuide(frame);
		this._placeTip(frame);
	}

	_frame(event) {
		// 配置に必要な座標をここで一度だけ測る。値はすべて overlay(=graph-block) 基準。
		const size = this.plot._fullLayout?._size;
		if (!size) return null;
		const rootRect = this.root.getBoundingClientRect();
		const plotRect = this.plot.getBoundingClientRect();
		const pointer = event.event;
		return {
			width: rootRect.width,
			height: rootRect.height,
			areaLeft: plotRect.left - rootRect.left + size.l,
			areaTop: plotRect.top - rootRect.top + size.t,
			areaWidth: size.w,
			areaHeight: size.h,
			// Plotly はタッチでも clientX/clientY をクライアント座標で埋めてくれる。
			pointerX: (pointer?.clientX ?? rootRect.left) - rootRect.left,
			pointerY: (pointer?.clientY ?? rootRect.top) - rootRect.top,
			touch: HoverOverlay.isTouchEvent(pointer)
		};
	}

	_cursorX(frame) {
		// カーソルが指しているデータ座標。系列がそこまで伸びているかの判定に使う。
		const axis = this.plot._fullLayout?.xaxis;
		return Number(axis?.p2d?.(frame.pointerX - frame.areaLeft));
	}

	static coversX(point, cursorX) {
		// 途中で終わっている系列にも Plotly は端の点を返す。別 step の値が混ざるので落とす。
		const xs = point.data?.x;
		if (!Number.isFinite(cursorX) || !xs?.length) return true;
		// 1点だけの系列は幅が無く、カーソルが同じstepへ重ならない。Plotlyが近いと返した点を使う。
		if (xs.length === 1) return true;
		return cursorX >= Number(xs[0]) && cursorX <= Number(xs[xs.length - 1]);
	}

	_rows(points, cursorX) {
		// Band 表示では同じ Run の min/max/mean が別トレースで届くので 1 行にまとめる。
		const byRun = new Map();
		for (const point of points ?? []) {
			if (!HoverOverlay.coversX(point, cursorX)) continue;
			const meta = point.data?.meta ?? {};
			const runId = meta.runId ?? point.data?.name;
			if (!runId) continue;
			if (!byRun.has(runId)) {
				byRun.set(runId, {
					runId,
					color: this.app.runColorMap.get(runId) ?? "#888",
					order: Number.MAX_SAFE_INTEGER
				});
			}
			const row = byRun.get(runId);
			// points の並びは Plotly 任せで安定しないので、凡例と同じトレース順に固定する。
			row.order = Math.min(row.order, Number(point.curveNumber ?? row.order));
			const value = HoverOverlay.pointValue(point);
			if (!Number.isFinite(value)) continue;
			if (meta.role === "band-min") {
				row.min = value;
			} else if (meta.role === "band-max") {
				row.max = value;
			} else {
				row.value = value;
				row.x = Number(point.x);
				row.px = Number(point.xaxis?.l2p?.(point.x));
				row.py = Number(point.yaxis?.l2p?.(point.y));
			}
		}
		const rows = [];
		for (const row of byRun.values()) {
			row.text = HoverOverlay.rowText(row);
			if (row.text) rows.push(row);
		}
		return rows.sort((left, right) => left.order - right.order);
	}

	static pointValue(point) {
		// signed log 表示では y が変換後なので、生値を持つ customdata を優先する。
		const custom = point.customdata;
		if (Array.isArray(custom)) return Number(custom[1]);
		if (custom != null) return Number(custom);
		return Number(point.y);
	}

	static rowText(row) {
		const center = row.value != null ? formatMetricValue(row.value) : null;
		const band = row.min != null && row.max != null
				? `${formatMetricValue(row.min)} – ${formatMetricValue(row.max)}`
				: null;
		return center && band ? `${center} (${band})` : (center ?? band ?? "");
	}

	static tipRow(row) {
		const line = document.createElement("div");
		line.className = "hover-tip-row";
		const swatch = document.createElement("span");
		swatch.className = "hover-tip-swatch";
		swatch.style.background = row.color;
		const name = document.createElement("span");
		name.className = "hover-tip-name";
		name.textContent = row.runId;
		const value = document.createElement("span");
		value.className = "hover-tip-value";
		value.textContent = row.text;
		line.append(swatch, name, value);
		return line;
	}

	_renderTip(rows, step) {
		const header = document.createElement("div");
		header.className = "hover-tip-step";
		header.textContent = Number.isFinite(step) ? `step ${step.toLocaleString()}` : "step -";
		this.tip.replaceChildren(header, ...rows.map(row => HoverOverlay.tipRow(row)));
	}

	_renderDots(rows, frame) {
		// 線だけではどの値を読んでいるか分からないので、各系列の位置に点を打つ。
		const marks = [];
		for (const row of rows) {
			if (!Number.isFinite(row.px) || !Number.isFinite(row.py)) continue;
			if (row.py < 0 || row.py > frame.areaHeight) continue;
			const dot = document.createElement("span");
			dot.className = "hover-dot";
			dot.style.background = row.color;
			dot.style.left = `${Math.round(frame.areaLeft + row.px)}px`;
			dot.style.top = `${Math.round(frame.areaTop + row.py)}px`;
			marks.push(dot);
		}
		this.dots.replaceChildren(...marks);
	}

	_placeGuide(frame) {
		const left = clamp(frame.pointerX, frame.areaLeft, frame.areaLeft + frame.areaWidth);
		this.guide.style.left = `${Math.round(left)}px`;
		this.guide.style.top = `${Math.round(frame.areaTop)}px`;
		this.guide.style.height = `${Math.round(frame.areaHeight)}px`;
	}

	_placeTip(frame) {
		// カーソルの右・縦中央が基準。右に入らなければ左へ回し、最後にブロック内へ収める。
		const rect = this.tip.getBoundingClientRect();
		const gap = HoverOverlay.TIP_GAP_PX;
		const right = frame.pointerX + gap;
		const left = right + rect.width > frame.width ? frame.pointerX - gap - rect.width : right;
		// 指は吹き出しを隠すので、タッチのときだけ上へ逃がす。
		const top = frame.touch
				? frame.pointerY - rect.height - HoverOverlay.TOUCH_TIP_LIFT_PX
				: frame.pointerY - rect.height / 2;
		this.tip.style.left = `${Math.round(clamp(left, 0, frame.width - rect.width))}px`;
		this.tip.style.top = `${Math.round(clamp(top, 0, frame.height - rect.height))}px`;
	}
}

// 概観は同じPlotly描画から作り、画像生成だけを背景で直列実行する。
class OverviewSvgRenderer {
	constructor(priority, onFailure) {
		this.priority = priority;
		this.onFailure = onFailure;
		this.snapshots = new Map();
		this.pending = new Map();
		this.failures = new Map();
		this.epoch = 0;
		this.running = false;
		this.workbench = null;
	}

	request(tagKey, key, figure, isCurrent, publish) {
		const previous = this.snapshots.get(tagKey);
		if (previous && sameRenderKey(previous.key, key)) { Promise.resolve(publish(previous.url)).catch(this.onFailure); return; }
		if (sameRenderKey(this.failures.get(tagKey)?.key, key)) return;
		this.pending.set(tagKey, {tagKey, key, figure, isCurrent, publish, epoch:this.epoch});
		this._drain();
	}

	retain(tagKeys) {
		for (const map of [this.snapshots, this.pending, this.failures]) {
			for (const key of map.keys()) if (!tagKeys.has(key)) map.delete(key);
		}
	}

	clear() {
		this.epoch++;
		this.pending.clear(); this.snapshots.clear(); this.failures.clear();
		if (!this.running && this.workbench) { this.workbench.remove(); this.workbench=null; }
	}

	async _drain() {
		if (this.running) return;
		this.running = true;
		// 呼び出し元がblockと描画keyを公開してから、最初の仕事を開始する。
		await Promise.resolve();
		try {
			while (this.pending.size) {
				let job=null, distance=Infinity;
				for (const candidate of this.pending.values()) {
					const nextDistance=this.priority(candidate.tagKey);
					if (!job || nextDistance<distance) { job=candidate; distance=nextDistance; }
				}
				this.pending.delete(job.tagKey);
				if (job.epoch !== this.epoch || !job.isCurrent()) continue;
				if (!this.workbench) {
					this.workbench=document.createElement("div");
					this.workbench.className="overview-workbench";
					this.workbench.setAttribute("aria-hidden","true");
					this.workbench.style.cssText="position:absolute;left:-100000px;top:0;pointer-events:none";
					document.body.append(this.workbench);
				}
				try {
					// 軸、凡例、Log、Bandを別実装せず、詳細と共通のfigureを描いてexportする。
					await Plotly.newPlot(this.workbench,job.figure.data,job.figure.layout,{staticPlot:true,displayModeBar:false});
					const url=await Plotly.toImage(this.workbench,{format:"svg",width:job.figure.layout.width,height:job.figure.layout.height});
					if (job.epoch === this.epoch && job.isCurrent()) {
						this.failures.delete(job.tagKey);
						this.snapshots.set(job.tagKey,{key:job.key,url});
						await job.publish(url);
					}
				} catch (error) {
					if (job.epoch === this.epoch && job.isCurrent()) {
						const failure=new Error(`Overview render failed: tag=${job.tagKey}; ${error.message}`);
						this.failures.set(job.tagKey,{key:job.key,error:failure});
						this.onFailure(failure);
					}
				} finally { Plotly.purge(this.workbench); }
				// 1件ずつ制御を返し、scroll/選択変更/詳細応答を画像生成待ちにしない。
				await new Promise(resolve=>setTimeout(resolve,0));
			}
		} finally { this.running=false; }
	}
}

class PlotlyController {
	constructor(app) {
		this.app = app;
		this.blocks = new Map();
		this.overviews = new OverviewSvgRenderer(tagKey => {
			const block=this.blocks.get(tagKey);
			const area=document.getElementById("main-area").getBoundingClientRect();
			const rect=block?.getBoundingClientRect();
			return rect ? Math.max(area.top-rect.bottom,rect.top-area.bottom,0) : Infinity;
		}, error => { this.app._setUpdateFailure("metrics",error); this.app._handleQueryError(error); this.app._renderCurrent(); });
	}

	static signedLogValue(value) {
		if (value === 0 || !Number.isFinite(value)) return value;
		return Math.sign(value) * Math.log10(1 + Math.abs(value));
	}

	static signedLogRawValue(value) {
		if (value === 0 || !Number.isFinite(value)) return value;
		return Math.sign(value) * (Math.pow(10, Math.abs(value)) - 1);
	}

	_makeLineTrace(runId, tagKey, steps, values, suffix = "line") {
		const color = this.app.runColorMap.get(runId);
		return {
			type: "scatter",
			x: steps,
			y: values,
			name: runId,
			// 線は2点ないと引けないので、1点だけの系列は点で描く。
			mode: steps.length === 1 ? "markers" : "lines",
			marker: { size: 6, color },
			line: { width: 1.5, color },
			uid: makePlotlyTraceUid(runId, tagKey, suffix),
			meta: { tagKey, runId, role: suffix },
			legendgroup: makePlotlyTraceUid(runId, tagKey, "legend"),
			visible: this.app.isLegendSeriesHidden(tagKey, runId) ? "legendonly" : true,
			opacity: this.app.selectedRuns.length > 1 ? 0.8 : 1.0,
			hoverinfo: "none"
		};
	}

	_makeSeriesTraces(runId, tagKey, window) {
		const projection = window?.projection;
		if (!projection) return [];
		if (projection.kind === "raw") {
			return [this._makeLineTrace(runId, tagKey, projection.steps, projection.values, "raw")];
		}
		if (this.app.lodDisplayMode === LodDisplayMode.MIN_MAX) {
			return [this._makeLineTrace(
					runId,
					tagKey,
					projection.minMax.steps,
					projection.minMax.values,
					"minmax")];
		}
		if (this.app.lodDisplayMode === LodDisplayMode.MEAN) {
			return [this._makeLineTrace(
					runId,
					tagKey,
					projection.summary.steps,
					projection.summary.means,
					"mean")];
		}

		const color = this.app.runColorMap.get(runId);
		const summary = projection.summary;
		const minCustomData = Array.from(
				summary.mins,
				(value, index) => [summary.minSteps[index], value]);
		const maxCustomData = Array.from(
				summary.maxs,
				(value, index) => [summary.maxSteps[index], value]);
		const lower = {
			...this._makeLineTrace(runId, tagKey, summary.steps, summary.mins, "band-min"),
			name: `${runId} min`,
			line: { width: 0, color },
			showlegend: false,
			customdata: minCustomData
		};
		const upper = {
			...this._makeLineTrace(runId, tagKey, summary.steps, summary.maxs, "band-max"),
			name: `${runId} max`,
			line: { width: 0, color },
			fill: "tonexty",
			fillcolor: colorWithAlpha(color, 0.28),
			showlegend: false,
			customdata: maxCustomData
		};
		const mean = {
			...this._makeLineTrace(runId, tagKey, summary.steps, summary.means, "band-mean"),
			name: runId,
			line: { width: 1.5, color }
		};
		return [lower, upper, mean];
	}

	_toDisplayTrace(trace, signedLogScale) {
		if (!signedLogScale) return { ...trace };
		const transformed = new Float32Array(trace.y.length);
		for (let i = 0; i < trace.y.length; i++) {
			const value = Number(trace.y[i]);
			transformed[i] = Number.isFinite(value)
					? PlotlyController.signedLogValue(value)
					: Number.NaN;
		}
		return {
			...trace,
			y: transformed,
			customdata: trace.customdata ?? trace.y
		};
	}

	_toDisplayTraces(traces, signedLogScale) {
		return traces.map(trace => this._toDisplayTrace(trace, signedLogScale));
	}

	_calculateOutlierRange(traces, xRange, lowerPercentile, upperPercentile) {
		// 各Runのraw値でpercentile範囲を求め、線は変えずにY軸の表示範囲だけを制限する。
		const valuesByRun = new Map();
		const xMin = Array.isArray(xRange) ? Math.min(Number(xRange[0]), Number(xRange[1])) : null;
		const xMax = Array.isArray(xRange) ? Math.max(Number(xRange[0]), Number(xRange[1])) : null;
		for (const trace of traces) {
			if (trace.visible === "legendonly" || trace.visible === false) continue;
			const runId = trace.meta?.runId ?? trace.uid;
			if (!valuesByRun.has(runId)) valuesByRun.set(runId, []);
			const values = valuesByRun.get(runId);
			for (let i = 0; i < trace.y.length; i++) {
				const step = Number(trace.x[i]);
				if (xMin != null && (!Number.isFinite(step) || step < xMin || step > xMax)) continue;
				const value = Number(trace.y[i]);
				if (Number.isFinite(value)) values.push(value);
			}
		}
		const boundsByRun = new Map();
		for (const [runId, values] of valuesByRun) {
			if (!values.length) continue;
			values.sort((a, b) => a - b);
			const percentile = p => {
				const index = (values.length - 1) * p;
				const lower = Math.floor(index);
				const upper = Math.ceil(index);
				const weight = index - lower;
				return values[lower] * (1 - weight) + values[upper] * weight;
			};
			boundsByRun.set(runId, [percentile(lowerPercentile), percentile(upperPercentile)]);
		}

		let inputCount = 0;
		let displayedCount = 0;
		let yMin = Infinity;
		let yMax = -Infinity;
		for (const bounds of boundsByRun.values()) {
			yMin = Math.min(yMin, bounds[0]);
			yMax = Math.max(yMax, bounds[1]);
		}
		for (const trace of traces) {
			const runId = trace.meta?.runId ?? trace.uid;
			const bounds = boundsByRun.get(runId);
			const visible = trace.visible !== "legendonly" && trace.visible !== false;
			for (let index = 0; index < trace.y.length; index++) {
				const step = Number(trace.x[index]);
				const value = Number(trace.y[index]);
				const insideX = xMin == null
						|| (Number.isFinite(step) && step >= xMin && step <= xMax);
				if (visible && insideX && Number.isFinite(value)) inputCount++;
				const displayed = insideX
						&& Number.isFinite(value)
						&& bounds
						&& value >= bounds[0]
						&& value <= bounds[1];
				if (visible && displayed) displayedCount++;
			}
		}
		return {
			yRange: Number.isFinite(yMin) && Number.isFinite(yMax) ? [yMin, yMax] : null,
			inputCount,
			displayedCount
		};
	}

	_outlierDisplayRange(outlierRange, signedLogScale) {
		if (!Array.isArray(outlierRange?.yRange)) return null;
		const range = outlierRange.yRange.map(value => signedLogScale
				? PlotlyController.signedLogValue(value)
				: value);
		if (range[0] === range[1]) {
			const padding = Math.max(Math.abs(range[0]) * 0.05, 1e-6);
			return [range[0] - padding, range[1] + padding];
		}
		return range;
	}

	// tagの下限・上限が両方とも制限なしならnullを返し、Y軸はPlotlyのautorangeに任せる。
	_percentileRange(tagKey, traces, xRange) {
		const bounds = this.app.percentileBounds(tagKey);
		if (isUnboundedPercentile(bounds)) return null;
		return this._calculateOutlierRange(traces, xRange, bounds.lower / 100, bounds.upper / 100);
	}

	_setPercentileButtonStates(lowerButton, upperButton, bounds, filterResult) {
		const limitedTitle = `Display each Run's p${bounds.lower}–p${bounds.upper} points`
				+ ` (${filterResult?.displayedCount ?? 0}/${filterResult?.inputCount ?? 0} visible points)`;
		this._setPercentileButtonState(
				lowerButton, `p${bounds.lower}–`, bounds.lower, LOWER_PERCENTILE_STEPS, "lower", limitedTitle);
		this._setPercentileButtonState(
				upperButton, `–p${bounds.upper}`, bounds.upper, UPPER_PERCENTILE_STEPS, "upper", limitedTitle);
	}

	_setPercentileButtonState(button, label, step, steps, side, limitedTitle) {
		const limited = step !== steps[0];
		if (button.textContent !== label) button.textContent = label;
		setToggleState(button, limited);
		button.title = limited
				? limitedTitle
				: `Limit the Y-axis ${side} bound to each Run's percentile`
						+ ` (${steps.map(value => `p${value}`).join(" → ")})`;
	}

	_makeLayout(width, showLegend, signedLogScale, traces, ranges = {}) {
		const layout = {
			margin: { t: 30, b: 20, l: 50, r: 10 },
			height: this.app.graphHeight,
			width,
			autosize: false,
			plot_bgcolor: "#111",
			paper_bgcolor: "#111",
			font: { color: "#ccc" },
			xaxis: { gridcolor: "#444" },
			hovermode: "x",
			yaxis: this._makeYAxis(signedLogScale, traces, ranges),
			showlegend: showLegend,
			legend: { groupclick: "togglegroup" }
		};
		if (Array.isArray(ranges.xRange)) layout.xaxis.range = ranges.xRange.slice();
		if (Object.prototype.hasOwnProperty.call(ranges, "dragMode")) {
			layout.dragmode = ranges.dragMode;
		}
		return layout;
	}

	_makeYAxis(signedLogScale, traces, ranges) {
		const axis = { gridcolor: "#444", type: "linear" };
		if (Array.isArray(ranges.yRange)) axis.range = ranges.yRange.slice();
		else axis.autorange = true;
		if (!signedLogScale) return axis;
		const ticks = this._makeSignedLogTicks(traces, ranges);
		return {
			...axis,
			zeroline: true,
			zerolinecolor: "#666",
			tickmode: "array",
			tickvals: ticks.map(PlotlyController.signedLogValue),
			ticktext: ticks.map(value => formatMetricValue(value))
		};
	}

	_makeSignedLogTicks(traces, ranges) {
		let min = Infinity;
		let max = -Infinity;
		const displayRange = ranges.yRange;
		if (Array.isArray(displayRange)) {
			const raw0 = PlotlyController.signedLogRawValue(Number(displayRange[0]));
			const raw1 = PlotlyController.signedLogRawValue(Number(displayRange[1]));
			min = Math.min(raw0, raw1);
			max = Math.max(raw0, raw1);
		} else {
			for (const trace of traces) {
				for (const raw of trace.y) {
					const value = Number(raw);
					if (!Number.isFinite(value)) continue;
					min = Math.min(min, value);
					max = Math.max(max, value);
				}
			}
		}
		if (!Number.isFinite(min) || !Number.isFinite(max)) return [0];
		const ticks = new Set();
		if (min <= 0 && max >= 0) ticks.add(0);
		const maxAbs = Math.max(Math.abs(min), Math.abs(max));
		if (maxAbs > 0) {
			const minPower = Math.min(0, Math.floor(Math.log10(maxAbs)));
			const maxPower = Math.max(0, Math.floor(Math.log10(maxAbs)));
			for (let power = minPower; power <= maxPower; power++) {
				const value = Math.pow(10, power);
				if (min <= -value && -value <= max) ticks.add(-value);
				if (min <= value && value <= max) ticks.add(value);
			}
		}
		if (ticks.size < 2) {
			ticks.add(min);
			ticks.add(max);
		}
		return [...ticks].sort((a, b) => a - b);
	}

	// データ選択は描画器へ依存させず、同じgraphの全Runがそろった層だけを返す。
	_selectGraphData(tagKey, runIds, cache, nearbyTags) {
		const viewport=this.app._viewportFor(tagKey);
		const width=viewport ? this.app._stepBucketWidth(tagKey,viewport) : null;
		const details=runIds.map(id=>cache.getWindow(id,tagKey));
		const detailReady=nearbyTags.has(tagKey) && runIds.every((id,index)=>
			!cache.getTag(id,tagKey) || (details[index] && details[index].generation===cache.getRun(id)?.generation
				&& (details[index].availability!=="ok" || details[index].stepBucketWidth===width)));
		const previews=runIds.map(id=>cache.previews.get(cache._key(id,tagKey)));
		const target=this.app._previewTarget(tagKey);
		const previewReady=target && runIds.every((id,index)=>
			!cache.getTag(id,tagKey) || (previews[index] && previews[index].generation===cache.getRun(id)?.generation
				&& (previews[index].availability!=="ok" || previews[index].stepBucketWidth===target.stepBucketWidth)));
		const windows=detailReady ? details : previewReady ? previews : [];
		const traces=windows.flatMap((window,index)=>window?.availability==="ok"
			? this._makeSeriesTraces(runIds[index],tagKey,window) : []);
		// 拡大・panした範囲に点が無いときも軸だけのgraphを描く。graphが無いとダブルクリックやpanで戻れない。
		const emptyZoom=detailReady && !traces.length && this.app.explicitViewport(tagKey)!==null;
		return traces.length || emptyZoom ? {tagKey,runIds,windows,traces,preview:!detailReady} : null;
	}

	_graphDisplayKey(tagKey, runIds, width) {
		const viewport=this.app.explicitViewport(tagKey)?.range;
		const yRange=this.app.manualYRange(tagKey);
		const bounds=this.app.percentileBounds(tagKey);
		return [width,this.app.graphHeight,this.app.lodDisplayMode,this.app.logScaleTags.has(tagKey),bounds.lower,bounds.upper,
			viewport?.[0],viewport?.[1],yRange?.[0],yRange?.[1],this.app.graphScrollLockActive(),
			...runIds.flatMap(id=>[id,this.app.isLegendSeriesHidden(tagKey,id),this.app.runColorMap.get(id)])];
	}

	_graphModel(data, block) {
		const width=this._plotWidth(block);
		const displayKey=this._graphDisplayKey(data.tagKey,data.runIds,width);
		return {...data,displayKey,
			key:[data.preview,...displayKey,...this._graphRenderKey(data.tagKey,data.runIds,data.windows,data.runIds.length>1)],
			figure:this._graphPresentation(data.tagKey,data.runIds,data.traces,width)};
	}

	renderBySelection(containerSelector, runIds, tagKeys, cache, nearbyTags) {
		const area=document.querySelector(containerSelector);
		this.capturePlotState(area);
		this.app.pruneLegendVisibility(runIds,tagKeys);
		this.app.prunePlotDragModes(tagKeys);
		this.app.pruneManualYRanges(tagKeys);
		this.overviews.retain(new Set(tagKeys));
		const previous=new Map([...area.querySelectorAll(":scope > .graph-block")].map(b=>[b.dataset.tagKey,b]));
		const sortedRuns=runIds.slice().sort((a,b)=>a.localeCompare(b));
		let cursor=area.firstElementChild;
		// 外枠とheaderを保ち、描画の完成時にだけ内側を差し替える。
		for (const tagKey of runIds.length ? tagKeys : []) {
			let block=previous.get(tagKey);
			if (block) {
				previous.delete(tagKey);
				if (block===cursor) cursor=cursor.nextElementSibling;
				else area.insertBefore(block,cursor);
			} else block=this._createPlaceholder(area,cursor,tagKey);
			this.blocks.set(tagKey,block);
			const data=this._selectGraphData(tagKey,sortedRuns,cache,nearbyTags);
			if (!data) { block.__mvRequestedModel=null; this._renderGraphHeaderInfo(block.querySelector('.graph-header'),tagKey); continue; }
			const model=this._graphModel(data,block);
			if (!block.querySelector('.graph-log-toggle')) {
				block.querySelector('.graph-header').replaceWith(this._createGraphHeader(tagKey,model.figure));
			}
			this._updateGraphHeader(block,model);
			if (sameRenderKey(block.__mvRequestedModel?.key,model.key)) continue;
			block.__mvRequestedModel=model;
			if (model.preview) this._renderOverview(block,model);
			else this._renderDetail(block,model);
		}
		for (const block of previous.values()) this._disposeGraphBlock(block);
		for (const node of [...area.childNodes]) {
			if (!(node instanceof Element && node.classList.contains('graph-block'))) node.remove();
		}
		this._syncPlotWidths([...area.querySelectorAll(':scope > .graph-block')]);
		if (!runIds.length || !tagKeys.length) this._empty(area,runIds.length ? 'No metrics data.' : 'No selection.');
		return runIds.length>0 && tagKeys.length>0;
	}

	_isCurrentModel(block, model) {
		return !this.app.mainTabs.isConfig() && block.isConnected && sameRenderKey(block.__mvRequestedModel?.key,model.key)
			&& sameRenderKey(model.runIds,this.app.selectedRuns.slice().sort((a,b)=>a.localeCompare(b)))
			&& sameRenderKey(model.displayKey,this._graphDisplayKey(model.tagKey,model.runIds,this._plotWidth(block)))
			&& model.runIds.every((id,index)=>!model.windows[index]
				|| model.windows[index].generation===this.app.cache.getRun(id)?.generation);
	}

	_updateGraphHeader(block, model) {
		const header=block.querySelector('.graph-header');
		setToggleState(header.querySelector('.graph-log-toggle'),this.app.logScaleTags.has(model.tagKey));
		this._setPercentileButtonStates(header.querySelector('.graph-lower-percentile'),
			header.querySelector('.graph-upper-percentile'),this.app.percentileBounds(model.tagKey),model.figure.outlierRange);
		this._renderGraphHeaderInfo(header,model.tagKey);
	}

	_commitGraphContent(block, model, node) {
		if (!this._isCurrentModel(block,model)) return false;
		for (const previous of block.querySelectorAll(':scope > .js-plotly-plot, :scope > .graph-preview')) {
			if (previous===node || previous.__mvStage) continue;
			if (previous.classList.contains('js-plotly-plot')) Plotly.purge(previous);
			previous.remove();
		}
		block.querySelector('.graph-hover-overlay')?.remove();
		node.__mvStage=false; delete node.dataset.renderStage;
		node.style.position=''; node.style.top=''; node.style.left=''; node.style.visibility='';
		if (!node.isConnected) block.append(node);
		block.__mvDisplayedModel=model;
		this._updateGraphHeader(block,model);
		return true;
	}

	_renderOverview(block, model) {
		this.overviews.request(model.tagKey,model.key,model.figure,()=>this._isCurrentModel(block,model),async url=>{
			const image=document.createElement('img'); image.className='graph-preview';
			image.alt=`${model.tagKey}: ${model.runIds.join(', ')}`;
			image.style.cssText=`display:block;width:${model.figure.layout.width}px;height:${model.figure.layout.height}px`;
			image.src=url;
			// SVGのdecode完了まで古い表示を残し、画像の読み替えでも空白を作らない。
			await image.decode();
			this._commitGraphContent(block,model,image);
		});
	}

	_renderDetail(block, model) {
		const plot=document.createElement('div');
		plot.__mvStage=true; plot.dataset.renderStage='true';
		plot.style.cssText=`position:absolute;top:${block.querySelector('.graph-header').offsetHeight}px;left:0;visibility:hidden`;
		block.append(plot);
		// 完成前のPlotlyは表示状態の読み戻し対象にせず、完成時に1 graph分を公開する。
		Promise.resolve().then(()=>Plotly.newPlot(plot,model.figure.data,model.figure.layout,
			{displayModeBar:'hover',responsive:false,useResizeHandler:false})).then(()=>{
			if (!this._commitGraphContent(block,model,plot)) { Plotly.purge(plot); plot.remove(); return; }
			plot.id=graphId(model.tagKey);
			plot.__mvRawTraces=model.traces;
			HoverOverlay.attach(block,plot,this.app);
			this._installPlotEvents(plot,block,model.tagKey,model.runIds,model.traces);
		}).catch(error=>{
			Plotly.purge(plot); plot.remove();
			if (this._isCurrentModel(block,model)) {
				this.app._setUpdateFailure('metrics',error); this.app._handleQueryError(error);
			}
		});
	}

	_createPlaceholder(area, before, tagKey) {
		const block = document.createElement("div");
		block.className = "graph-block";
		block.dataset.tagKey = tagKey;
		const header = document.createElement("div");
		header.className = "graph-header";
		const title = document.createElement("div");
		title.className = "graph-title";
		title.textContent = tagKey;
		this.app.tagInfo.bindTitle(title, tagKey);
		header.append(title);
		this._renderGraphHeaderInfo(header, tagKey);
		block.append(header);
		area.insertBefore(block, before);
		return block;
	}

	_graphPresentation(tagKey, runIds, traces, width) {
		const signedLogScale=this.app.logScaleTags.has(tagKey);
		const viewport=this.app.explicitViewport(tagKey);
		const outlierRange=this._percentileRange(tagKey,traces,viewport?.range ?? null);
		const layout=this._makeLayout(width,runIds.length>1,signedLogScale,traces,{
			xRange:viewport?.range ?? null,
			yRange:this.app.manualYRange(tagKey) ?? this._outlierDisplayRange(outlierRange,signedLogScale),
			dragMode:this.app.graphScrollLockActive() ? false : this.app.plotDragMode(tagKey)
		});
		if (layout.dragmode===undefined) delete layout.dragmode;
		return {outlierRange,layout,data:this._toDisplayTraces(traces,signedLogScale)};
	}

	_createGraphHeader(tagKey, presentation) {
		const header=document.createElement("div"); header.className="graph-header";
		const title=document.createElement("div"); title.className="graph-title"; title.textContent=tagKey;
		this.app.tagInfo.bindTitle(title, tagKey);
		const log=document.createElement("button"); log.type="button"; log.className="graph-log-toggle";
		log.textContent="Log"; log.title="Toggle signed log scale";
		setToggleState(log,this.app.logScaleTags.has(tagKey));
		const lower=document.createElement("button"); lower.type="button"; lower.className="graph-lower-percentile";
		const upper=document.createElement("button"); upper.type="button"; upper.className="graph-upper-percentile";
		this._setPercentileButtonStates(lower,upper,this.app.percentileBounds(tagKey),presentation.outlierRange);
		header.append(title,log,lower,upper);
		this._renderGraphHeaderInfo(header,tagKey);
		log.addEventListener("click",event=>{event.stopPropagation();this.app.onToggleLog(tagKey);});
		lower.addEventListener("click",event=>{event.stopPropagation();this.app.onCycleLowerPercentile(tagKey);});
		upper.addEventListener("click",event=>{event.stopPropagation();this.app.onCycleUpperPercentile(tagKey);});
		return header;
	}


	// graphの描画結果を決める入力を並べる。凡例の表示・軸範囲・drag modeはPlotly上で直接変わり、
	// capturePlotStateで描画中のgraphから読み戻すので、使い回すgraphと常に一致しており含めない。
	_graphRenderKey(tagKey, sortedRuns, windows, multiRun) {
		const percentileBounds = this.app.percentileBounds(tagKey);
		const key = [
			this.app.lodDisplayMode,
			this.app.logScaleTags.has(tagKey),
			percentileBounds.lower,
			percentileBounds.upper,
			multiRun
		];
		sortedRuns.forEach((runId, index) => {
			key.push(runId, windows[index], this.app.runColorMap.get(runId));
		});
		return key;
	}

	_disposeGraphBlock(block) {
		for (const plot of block.querySelectorAll(".js-plotly-plot")) Plotly.purge(plot);
		this.blocks.delete(block.dataset.tagKey);
		block.remove();
	}

	_syncPlotWidths(blocks) {
		// 先に全blockの幅を読んでから更新し、layout計算を1回で済ませる。
		const updates = blocks
				.map(block => ({
					plot: block.querySelector(".js-plotly-plot"),
					width: this._plotWidth(block)
				}))
				.filter(({ plot, width }) => plot && !plot.__mvStage && plot._fullLayout?.width !== width);
		for (const { plot, width } of updates) Plotly.relayout(plot, { width });
	}

	// metadataから決まる警告と統計。graphを使い回すときもmetadataを取り直すたびに更新する。
	_renderGraphHeaderInfo(header, tagKey) {
		const issue = [this.app.issueForTag(tagKey),this.overviews.failures.get(tagKey)?.error.message].filter(Boolean).join("\n");
		let warning = header.querySelector(":scope > .graph-warning");
		if (issue) {
			if (!warning) {
				warning = document.createElement("span");
				warning.className = "graph-warning";
				warning.textContent = "⚠";
				header.append(warning);
			}
			if (warning.title !== issue) warning.title = issue;
		} else {
			warning?.remove();
		}
	}

	// 1 tag分のgraph blockを作り、beforeの前へ入れてから描く。幅を測るためDOMへ先に入れる。
	_installPlotEvents(plot, block, tagKey, runIds, traces) {
		const header=block.querySelector('.graph-header');
		const lowerPercentileButton=header.querySelector('.graph-lower-percentile');
		const upperPercentileButton=header.querySelector('.graph-upper-percentile');
		plot.on("plotly_relayout", event => {
			if (plot.__mvUpdatingPlot) return;
			if (this.app.graphScrollLockActive()
					&& Object.prototype.hasOwnProperty.call(event ?? {}, "dragmode")
					&& event.dragmode !== false) {
				Plotly.relayout(plot, { dragmode: false });
				return;
			}
			const xRange = this._readRange(plot.layout?.xaxis, "xaxis", event);
			const yRange = this._readRange(plot.layout?.yaxis, "yaxis", event);
			const xChanged = this._hasRangeEvent(event, "xaxis");
			const yChanged = this._hasRangeEvent(event, "yaxis");
			if (!xChanged && !yChanged) return;
			this.capturePlotState(plot);
			if (yChanged && !plot.__mvResettingView) {
				this.app.setManualYRange(
						tagKey,
						event?.["yaxis.autorange"] ? null : yRange);
			}
			const currentSignedLogScale = this.app.logScaleTags.has(tagKey);
			const currentTraces = this._applyLegendVisibility(traces);
			const currentOutlierRange = this._percentileRange(tagKey, currentTraces, xRange);
			this._setPercentileButtonStates(
					lowerPercentileButton,
					upperPercentileButton,
					this.app.percentileBounds(tagKey),
					currentOutlierRange);
			const nextLayout = this._makeLayout(
					this._plotWidth(block),
					runIds.length > 1,
					currentSignedLogScale,
					currentTraces,
					{
						xRange,
						yRange: this.app.manualYRange(tagKey)
								?? this._outlierDisplayRange(
										currentOutlierRange,
										currentSignedLogScale),
						dragMode: plot.layout?.dragmode ?? plot._fullLayout?.dragmode
					});
			this._reactPlot(
					plot,
					this._toDisplayTraces(
							currentTraces,
							currentSignedLogScale),
					nextLayout);
			if (xChanged) {
				this.app.onViewportChanged(
						tagKey,
						xRange,
						Boolean(event?.["xaxis.autorange"]));
			}
		});
		plot.on("plotly_restyle", () => {
			if (plot.__mvUpdatingPlot) return;
			this.capturePlotState(plot);
			const currentTraces = this._applyLegendVisibility(traces);
			const currentSignedLogScale = this.app.logScaleTags.has(tagKey);
			const currentXRange = Array.isArray(plot.layout?.xaxis?.range)
					? plot.layout.xaxis.range
					: null;
			const currentOutlierRange = this._percentileRange(tagKey, currentTraces, currentXRange);
			this._setPercentileButtonStates(
					lowerPercentileButton,
					upperPercentileButton,
					this.app.percentileBounds(tagKey),
					currentOutlierRange);
			const nextLayout = this._makeLayout(
					this._plotWidth(block),
					runIds.length > 1,
					currentSignedLogScale,
					currentTraces,
					{
						xRange: currentXRange,
						yRange: this.app.manualYRange(tagKey)
								?? this._outlierDisplayRange(
										currentOutlierRange,
										currentSignedLogScale),
						dragMode: plot.layout?.dragmode ?? plot._fullLayout?.dragmode
					});
			this._reactPlot(
					plot,
					this._toDisplayTraces(currentTraces, currentSignedLogScale),
					nextLayout);
		});
	}

	capturePlotState(root) {
		const plots = root?.matches?.(".js-plotly-plot")
				? [root]
				: Array.from(root?.querySelectorAll?.(".js-plotly-plot") ?? []);
		for (const plot of plots) {
			if (plot.__mvStage) continue;
			const tagKey = Array.from(plot.data ?? [])
					.find(trace => typeof trace.meta?.tagKey === "string")?.meta.tagKey;
			const dragMode = plot._fullLayout?.dragmode ?? plot.layout?.dragmode;
			if (typeof tagKey === "string" && typeof dragMode === "string") {
				this.app.setPlotDragMode(tagKey, dragMode);
			}
			for (const trace of plot.data ?? []) {
				if (trace.showlegend === false) continue;
				const traceTagKey = trace.meta?.tagKey;
				const runId = trace.meta?.runId;
				if (typeof traceTagKey !== "string" || typeof runId !== "string") continue;
				this.app.setLegendSeriesHidden(traceTagKey, runId, trace.visible === "legendonly");
			}
		}
	}

	_applyLegendVisibility(traces) {
		return traces.map(trace => ({
			...trace,
			visible: this.app.isLegendSeriesHidden(trace.meta?.tagKey, trace.meta?.runId)
					? "legendonly"
					: true
		}));
	}

	_readRange(axisLayout, axisName, event) {
		const combined = event?.[`${axisName}.range`];
		if (Array.isArray(combined)) return combined.slice();
		const first = event?.[`${axisName}.range[0]`];
		const second = event?.[`${axisName}.range[1]`];
		if (first != null && second != null) return [first, second];
		if (event?.[`${axisName}.autorange`]) return null;
		return Array.isArray(axisLayout?.range) ? axisLayout.range.slice() : null;
	}

	_hasRangeEvent(event, axisName) {
		return Object.keys(event ?? {}).some(key =>
			key === `${axisName}.range`
			|| key === `${axisName}.range[0]`
			|| key === `${axisName}.range[1]`
			|| key === `${axisName}.autorange`);
	}

	_reactPlot(plot, traces, layout) {
		plot.__mvUpdatingPlot = true;
		Promise.resolve(Plotly.react(plot, traces, layout))
				.finally(() => { plot.__mvUpdatingPlot = false; });
	}

	_plotWidth(block) {
		return Math.max(1, Math.floor(block.getBoundingClientRect().width));
	}

	_empty(area, text) {
		const message = document.createElement("div");
		message.style.cssText = "color:#888;padding:12px;";
		message.textContent = text;
		area.append(message);
	}

	applyGraphScrollLock(enabled) {
		for (const plot of document.querySelectorAll(".graph-block .js-plotly-plot")) {
			if (enabled) {
				if (!Object.prototype.hasOwnProperty.call(plot, "__mvScrollLockPreviousDragMode")) {
					const tagKey = Array.from(plot.data ?? [])
							.find(trace => typeof trace.meta?.tagKey === "string")?.meta.tagKey;
					plot.__mvScrollLockPreviousDragMode =
							this.app.plotDragMode(tagKey)
							?? plot.layout?.dragmode
							?? plot._fullLayout?.dragmode
							?? "zoom";
				}
				// 描画のたびに呼ばれるので、使い回したgraphなど既にdrag無効のものへは掛け直さない。
				if (plot._fullLayout?.dragmode === false) continue;
				Plotly.relayout(plot, { dragmode: false });
			} else {
				if (!Object.prototype.hasOwnProperty.call(
						plot,
						"__mvScrollLockPreviousDragMode")) continue;
				const previous = plot.__mvScrollLockPreviousDragMode;
				delete plot.__mvScrollLockPreviousDragMode;
				Plotly.relayout(plot, { dragmode: previous || "zoom" });
			}
		}
	}

	pauseRendering() {
		// 公開済みの絵は保持し、作りかけの描画は Graphs に戻ってから改めて要求する。
		for (const block of this.blocks.values()) {
			block.__mvRequestedModel = block.__mvDisplayedModel ?? null;
		}
	}

	resizeAll() {
		if (this.app.mainTabs.isConfig()) return;
		for (const plot of document.querySelectorAll(".graph-block .js-plotly-plot")) {
			const rectangle = plot.getBoundingClientRect();
			const block = plot.closest(".graph-block");
			Plotly.relayout(plot, {
				width: block ? this._plotWidth(block) : Math.floor(rectangle.width),
				height: Math.floor(rectangle.height)
			});
			Plotly.Plots.resize(plot);
		}
	}

	async resetView() {
		const plots = Array.from(document.querySelectorAll(".graph-block .js-plotly-plot")).filter(plot=>!plot.__mvStage);
		await Promise.all(plots.map(async plot => {
			const rawTraces = this._applyLegendVisibility(plot.__mvRawTraces ?? []);
			const tagKey = rawTraces
					.find(trace => typeof trace.meta?.tagKey === "string")?.meta.tagKey;
			const signedLogScale = this.app.logScaleTags.has(tagKey);
			const outlierRange = this._percentileRange(tagKey, rawTraces, null);
			const block = plot.closest(".graph-block");
			const runCount = new Set(rawTraces
					.map(trace => trace.meta?.runId)
					.filter(runId => typeof runId === "string")).size;
			const layout = this._makeLayout(
					this._plotWidth(block),
					runCount > 1,
					signedLogScale,
					rawTraces,
					{
						yRange: this._outlierDisplayRange(outlierRange, signedLogScale),
						dragMode: plot.layout?.dragmode ?? plot._fullLayout?.dragmode
					});
			if (layout.dragmode === undefined) delete layout.dragmode;
			plot.__mvResettingView = true;
			plot.__mvUpdatingPlot = true;
			try {
				await Plotly.react(
						plot,
						this._toDisplayTraces(rawTraces, signedLogScale),
						layout);
			} finally {
				plot.__mvUpdatingPlot = false;
				plot.__mvResettingView = false;
			}
			const lowerButton = block?.querySelector(".graph-lower-percentile");
			const upperButton = block?.querySelector(".graph-upper-percentile");
			if (lowerButton && upperButton) {
				this._setPercentileButtonStates(
						lowerButton,
						upperButton,
						this.app.percentileBounds(tagKey),
						outlierRange);
			}
		}));
	}
}

// Java側と同じUnicode White_Spaceを使い、JSのtrimの追加文字を含めない。
function normalizeTagSetName(value) {
	const name = value.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, "");
	if (!name || [...name].length > 64 || /\p{Cc}/u.test(name)) {
		throw new Error("Tag set name must contain 1–64 code points without control characters.");
	}
	return name;
}

class TagSetMenu {
	constructor(app) {
		// 親のoverflowで切れない一覧をbody直下に作り、開閉・編集の状態も初期化する。
		this.app = app;
		this.button = document.getElementById("btn-tag-set");
		this.menu = document.createElement("div");
		this.menu.id = "tag-set-menu";
		this.menu.hidden = true;
		this.editor = null;
		this.openRevision = 0;
		document.body.append(this.menu);
		// 常設の操作行をアプリの処理へ接続し、開閉だけはメニューが扱う。
		this.button.addEventListener("click", () => {
			if (!this.menu.hidden) this.close();
			else this.open();
		});
		document.getElementById("btn-tag-set-save").onclick = () => app.saveTagSet();
		document.getElementById("btn-tag-set-revert").onclick = () => app.revertTagSet();
		// 外側の操作で閉じ、キー操作と画面幅の変更も同じ一覧へ反映する。
		document.addEventListener("click", event => {
			if (!this.menu.contains(event.target) && !this.button.contains(event.target)) this.close();
		});
		document.addEventListener("keydown", event => this.onKeyDown(event));
		window.addEventListener("resize", () => { if (!this.menu.hidden) this.position(); });
	}

	onKeyDown(event) {
		if (this.menu.hidden || event.target instanceof HTMLInputElement) return;
		if (event.key === "Escape") {
			event.preventDefault();
			this.close();
			this.button.focus();
		} else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
			// 編集・削除の補助ボタンではなく、呼び出しと下の操作の行を巡る。
			event.preventDefault();
			const rows = [...this.menu.querySelectorAll(".tag-set-name, .tag-set-actions > button")];
			if (!rows.length) return;
			const current = rows.indexOf(document.activeElement);
			const next = current < 0 ? (event.key === "ArrowDown" ? 0 : rows.length - 1)
					: (current + (event.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length;
			rows[next].focus();
		}
	}

	close() {
		this.openRevision++;
		this.menu.hidden = true;
		this.editor = null;
		this.button.classList.remove("active");
		this.button.setAttribute("aria-expanded", "false");
	}

	async open() {
		// 取得失敗では古い一覧を使えるが、一度も取れていなければ開かない。
		const revision = ++this.openRevision;
		try { await this.app.refreshTagSets(); }
		catch (error) { Toast.show(error.message); }
		if (revision !== this.openRevision || this.app.tagSets === null) return;
		this.menu.hidden = false;
		this.button.classList.add("active");
		this.button.setAttribute("aria-expanded", "true");
		this.render();
	}

	position() {
		const bounds = this.button.getBoundingClientRect();
		this.menu.style.width = Math.min(420, window.innerWidth - 16) + "px";
		this.menu.style.left = Math.max(8, Math.min(bounds.left, window.innerWidth - this.menu.offsetWidth - 8)) + "px";
		this.menu.style.top = Math.max(8, Math.min(bounds.bottom + 3, window.innerHeight - this.menu.offsetHeight - 8)) + "px";
	}

	action(text, handler, className = "") {
		const button = document.createElement("button");
		button.textContent = text;
		button.className = className;
		// 行の置換後に、取り外したクリック元を外側クリックと誤認しない。
		button.onclick = event => { event.stopPropagation(); handler(); };
		return button;
	}

	render() {
		if (this.menu.hidden) return;
		// 一覧の再取得でも編集中の値を保ち、名前はHTMLとして解釈しない。
		const hadInputFocus = this.menu.contains(document.activeElement);
		this.menu.replaceChildren();
		for (const info of this.app.tagSets ?? []) {
			const row = document.createElement("div");
			row.className = "tag-set-row";
			row.dataset.name = info.name;
			if (this.editor?.name === info.name && this.editor.kind !== "create") {
				this.renderEditor(row);
			} else {
				const call = this.action(info.name, () => this.app.callTagSet(info), "tag-set-name");
				const count = document.createElement("span");
				count.className = "tag-set-count";
				count.title = "Tags shown in the list / tags in the set";
				const rename = this.action("✎", () => this.edit("rename", info.name));
				rename.title = "Rename tag set";
				const remove = this.action("×", () => this.edit("delete", info.name));
				remove.title = "Delete tag set";
				row.append(call, count, rename, remove);
			}
			this.menu.append(row);
		}
		if (!this.app.tagSets?.length) {
			const empty = document.createElement("div");
			empty.textContent = "No tag sets yet.";
			this.menu.append(empty);
		}
		// 呼び出しの行と、保存・選択解除の操作を区切って並べる。
		const actions = document.createElement("div");
		actions.className = "tag-set-actions";
		if (this.editor?.kind === "create") this.renderEditor(actions);
		else actions.append(this.action("+ Save current selection as…", () => this.edit("create")));
		if (this.app.selectedTagSet !== null) {
			const deselect = this.action("Deselect tag set", () => {
				this.app.deselectTagSet();
				this.close();
			});
			deselect.title = "Keep the current tag selection and stop tracking the tag set";
			actions.append(deselect);
		}
		this.menu.append(actions);
		this.sync();
		this.position();
		if (hadInputFocus) this.menu.querySelector("input")?.focus();
	}

	edit(kind, name = null) {
		this.editor = { kind, name, value: kind === "rename" ? name : "" };
		this.render();
		this.menu.querySelector("input")?.focus();
	}

	renderEditor(container) {
		// 削除は確認文、作成・改名は入力欄にし、編集中の値は再描画に備えて保持する。
		const editor = this.editor;
		const form = document.createElement("div");
		form.className = "tag-set-editor";
		let input = null;
		if (editor.kind === "delete") {
			const label = document.createElement("span");
			label.textContent = `Delete "${editor.name}"?`;
			form.append(label);
		} else {
			input = document.createElement("input");
			input.setAttribute("aria-label", "Tag set name");
			input.value = editor.value;
			input.oninput = () => { editor.value = input.value; };
			form.append(input);
		}
		const submit = async () => {
			const operation = editor.kind;
			try {
				// 作る名前を先に正規化し、操作ごとのbodyを現在の編集内容から組み立てる。
				const name = operation === "delete" ? editor.name : normalizeTagSetName(editor.value);
				const body = operation === "create" ? { name, tags: [...this.app.activeTags] }
						: operation === "rename" ? { name: editor.name, newName: name } : { name };
				if (!await this.app.writeTagSet(operation, body)) return;
				// 保存に成功したときだけ編集を終え、新規保存は閉じて改名・削除は一覧へ戻す。
				this.editor = null;
				if (operation === "create") this.close();
				else this.render();
			} catch (error) { Toast.show(error.message); }
		};
		// Cancelは保存せず編集だけを取り消し、通常の行を描き直す。
		const cancel = () => { this.editor = null; this.render(); };
		form.append(this.action(editor.kind === "create" ? "Save" : editor.kind === "rename" ? "Rename" : "Delete", submit),
				this.action("Cancel", cancel));
		if (input) {
			input.onkeydown = event => {
				if (event.key === "Enter" || event.key === "Escape") {
					// 入力欄の確定・取り消しを、一覧全体のキー操作へ伝播させない。
					event.preventDefault();
					event.stopPropagation();
					if (event.key === "Enter") submit();
					else cancel();
				}
			};
		}
		container.append(form);
		if (editor.kind === "create") {
			// Save Asの入力欄の脇に件数の欄を置き、値はsyncで現在の選択から反映する。
			const summary = document.createElement("span");
			summary.className = "tag-set-save-count";
			input.after(summary);
		}
	}

	sync() {
		// 選択全体との差を操作行へ反映し、Run選択から見える数だけを別に数える。
		const difference = this.app.tagSetDifference();
		const name = this.app.selectedTagSet;
		this.button.querySelector(".tag-set-label").textContent = name ?? "Tag Set";
		this.button.classList.toggle("unselected", name === null);
		this.button.querySelector(".tag-set-modified").textContent = difference?.modified ? " *" : "";
		this.button.title = difference?.modified
				? `Modified: +${difference.added} −${difference.removed}${difference.hidden ? ` (${difference.hidden} not in the list)` : ""}`
				: name ?? "Tag Set";
		document.getElementById("btn-tag-set-save").disabled = !difference?.modified;
		document.getElementById("btn-tag-set-revert").disabled = !difference?.modified;
		const visible = this.app._visibleTagKeys();
		for (const row of this.menu.querySelectorAll(".tag-set-row")) {
			const info = this.app.tagSets?.find(item => item.name === row.dataset.name);
			const call = row.querySelector(".tag-set-name");
			if (call && info) {
				// 選択中の行は今の選択との差、ほかの行は残した変更の有無で印を付ける。
				const modified = info.name === name ? difference?.modified : this.app.tagSetDrafts.has(info.name);
				call.textContent = info.name + (modified ? " *" : "");
				call.classList.toggle("active", info.name === name);
				row.querySelector(".tag-set-count").textContent = `${info.tags.filter(tag => visible.has(tag)).length}/${info.tags.length}`;
			}
		}
		const summary = this.menu.querySelector(".tag-set-save-count");
		if (summary) {
			const hidden = [...this.app.activeTags].filter(tag => !visible.has(tag)).length;
			summary.textContent = `${this.app.activeTags.size} tags${hidden ? ` (${hidden} not in the list)` : ""}`;
		}
	}
}

function ingestPercentage(ingest) {
	const rawPercentage = Number(ingest?.percentage ?? 0);
	return Number.isFinite(rawPercentage)
			? Math.max(0, Math.min(100, rawPercentage))
			: 0;
}

function ingestLabel(ingest) {
	const percentage = ingestPercentage(ingest);
	return percentage >= 100
			? (ingest?.state ?? "ready")
			: `${percentage}% · ${ingest?.state ?? "pending"}`;
}

// Run と tag の情報パネルで同じクリップボード操作を使う。
class NameClipboard {
	constructor() {
		this.clipboardApiRefused = false;
	}

	button(name, kind) {
		const button = document.createElement("button");
		button.type = "button";
		button.className = "run-info-copy";
		button.textContent = "Copy Name";
		button.title = "Copy the " + kind + " name to the clipboard";
		button.onclick = async () => {
			try {
				await this.copy(name);
				button.textContent = "Copied";
				setTimeout(() => { button.textContent = "Copy Name"; }, COPY_FEEDBACK_MS);
			} catch (error) {
				console.warn(error);
				Toast.show("Copy failed: " + error.message);
			}
		};
		return button;
	}

	async copy(text) {
		// 利用できないときは選択範囲のコピーへ切り替え、拒まれたことは最初の1回だけ知らせる。
		if (!this.clipboardApiRefused && window.isSecureContext && navigator.clipboard?.writeText) {
			try {
				await navigator.clipboard.writeText(text);
				return;
			} catch (error) {
				this.clipboardApiRefused = true;
				console.warn("Clipboard API refused to copy; using execCommand from now on", error);
			}
		}
		copyTextBySelection(text);
	}
}

// Run行にマウスを載せるか、右クリック(タッチは長押し)したときに、そのRunの情報を出すパネル。
// Run名は1回のクリックで全体を選べる文字にし、Copy Nameでもコピーできる。
class RunInfoPanel {
	constructor(app) {
		// 一覧の描き直しで消えないよう、パネルはbody直下に1つだけ作る。
		this.app = app;
		this.runId = null;
		this.contentKey = null;
		this.showTimer = null;
		this.hideTimer = null;
		this.panel = document.createElement("div");
		this.panel.id = "run-info-panel";
		this.panel.hidden = true;
		document.body.append(this.panel);
		// パネルの上にいる間は閉じず、離れたら行から離れたときと同じ猶予のあとで閉じる。
		this.panel.addEventListener("pointerenter", () => this._cancelHide());
		this.panel.addEventListener("pointerleave", event => {
			if (event.pointerType === "mouse") this._scheduleHide();
		});
		// 外側の操作、Escape、Run一覧のスクロールで閉じる。Run行の操作では閉じず、出したままにする。
		document.addEventListener("pointerdown", event => {
			if (this.panel.hidden || !(event.target instanceof Element)) return;
			if (this.panel.contains(event.target) || event.target.closest("#run-list .run-row")) return;
			this.hide();
		}, true);
		document.addEventListener("keydown", event => {
			if (event.key === "Escape" && !this.panel.hidden) this.hide();
		});
		document.getElementById("run-list").addEventListener("scroll", () => this.hide(), { passive: true });
	}

	// マウスが行に入った。出ていれば即座に、出ていなければ少し待ってから、その行のRunを出す。
	hoverRow(runId) {
		this._cancelHide();
		clearTimeout(this.showTimer);
		this.showTimer = null;
		if (!this.panel.hidden) {
			this.show(runId);
			return;
		}
		this.showTimer = setTimeout(() => this.show(runId), RUN_INFO_SHOW_DELAY_MS);
	}

	leaveRow() {
		clearTimeout(this.showTimer);
		this.showTimer = null;
		this._scheduleHide();
	}

	show(runId) {
		clearTimeout(this.showTimer);
		this.showTimer = null;
		this._cancelHide();
		const row = this._row(runId);
		if (!row) {
			this.hide();
			return;
		}
		if (this.runId !== runId) this.contentKey = null;
		this.runId = runId;
		this.panel.hidden = false;
		if (this._render()) this._position(row);
	}

	hide() {
		clearTimeout(this.showTimer);
		this.showTimer = null;
		this._cancelHide();
		this.panel.hidden = true;
		this.runId = null;
		this.contentKey = null;
	}

	// 一覧の描き直しと取り込みの進みの更新のあとで、出ているパネルを今の情報と行の位置へ合わせる。
	refresh() {
		if (this.panel.hidden) return;
		const row = this._row(this.runId);
		if (!row) {
			this.hide();
			return;
		}
		if (this._render()) this._position(row);
	}

	_row(runId) {
		// runIdはselectorへ埋め込まず、datasetで突き合わせる。絞り込みで隠れた行は無いものとみなす。
		const row = [...document.querySelectorAll("#run-list .run-row")]
				.find(candidate => candidate.dataset.runId === runId);
		return row && !row.hidden ? row : null;
	}

	_scheduleHide() {
		this._cancelHide();
		this.hideTimer = setTimeout(() => this.hide(), RUN_INFO_HIDE_DELAY_MS);
	}

	_cancelHide() {
		clearTimeout(this.hideTimer);
		this.hideTimer = null;
	}

	_render() {
		const run = this.app.cache.getRun(this.runId);
		if (!run) {
			this.hide();
			return false;
		}
		// 表示する値を先にまとめ、前回と同じなら作り直さない。Run名の選択やCopy Nameの押した表示を、
		// 一覧の描き直しや進みの更新で消さないため。
		const color = this.app.runColorMap.get(this.runId) ?? "#888";
		const fields = this._fields(run);
		const issues = this._issues(run);
		const key = JSON.stringify([this.runId, color, fields, issues]);
		if (key === this.contentKey) return true;
		this.contentKey = key;

		// Run名と色、コピーの操作、値の表、問題の一覧の順に並べる。
		const head = document.createElement("div");
		head.className = "run-info-head";
		const chip = document.createElement("span");
		chip.className = "run-color";
		chip.style.background = color;
		const name = document.createElement("span");
		name.className = "run-info-name";
		name.textContent = this.runId;
		head.append(chip, name);
		const copy = this.app.nameClipboard.button(this.runId, "run");
		const list = document.createElement("dl");
		list.className = "run-info-fields";
		for (const [label, value] of fields) {
			const term = document.createElement("dt");
			term.textContent = label;
			const detail = document.createElement("dd");
			detail.textContent = value;
			list.append(term, detail);
		}
		const children = [head, copy, list];
		if (issues.length) {
			const box = document.createElement("div");
			box.className = "run-info-issues";
			box.textContent = issues.join("\n");
			children.push(box);
		}
		this.panel.replaceChildren(...children);
		return true;
	}

	_fields(run) {
		// runs.jsonのmetadataだけから作る。Run単位の値と、tag統計を足し合わせた値を並べる。
		const tags = run.tags ?? [];
		const quarantined = tags.filter(tag => tag.status === "error").length;
		const points = tags.reduce((sum, tag) => sum + Number(tag.stats?.count ?? 0), 0);
		const maxStep = run.stats?.maxStep;
		return [
			["Status", ingestLabel(run.ingest)],
			["Max step", maxStep == null ? "-" : formatCount(Number(maxStep))],
			["Tags", formatCount(tags.length) + (quarantined ? ` (${quarantined} quarantined)` : "")],
			["Points", formatCount(points)]
		];
	}

	_issues(run) {
		const issues = [];
		if (run.ingest?.error) issues.push(`${run.ingest.error.code}: ${run.ingest.error.message}`);
		for (const tag of run.tags ?? []) {
			if (tag.error) issues.push(`${tag.key}: ${tag.error.code}: ${tag.error.message}`);
		}
		return issues;
	}

	_position(row) {
		// サイドパネルの右に出し、行の上端にそろえて画面の中へ収める。
		const rowRect = row.getBoundingClientRect();
		const side = document.getElementById("side-panel").getBoundingClientRect();
		const width = this.panel.offsetWidth;
		const height = this.panel.offsetHeight;
		const left = Math.min(side.right + 6, window.innerWidth - width - 8);
		this.panel.style.left = `${Math.max(8, left)}px`;
		this.panel.style.top = `${clamp(rowRect.top, 8, Math.max(8, window.innerHeight - height - 8))}px`;
	}
}

const TAG_STATS_COLUMNS = [
	["Count", "count", formatCount],
	["Max", "maxValue", formatMetricValue],
	["Mean", "mean", formatMetricValue],
	["Min", "minValue", formatMetricValue],
	["Std", "stdDev", formatMetricValue],
	["Last", "lastValue", formatMetricValue],
];

class TagInfoPanel {
	constructor(app) {
		this.app = app;
		this.tagKey = null;
		this.showTimer = null;
		this.hideTimer = null;
		this.requestTimer = null;
		this.controller = null;
		this.requestKey = null;
		this.results = new Map();

		this.panel = document.createElement("div");
		this.panel.id = "tag-info-panel";
		this.panel.hidden = true;
		this.name = document.createElement("span");
		this.name.className = "tag-info-name";
		this.controls = document.createElement("div");
		this.status = document.createElement("div");
		this.status.setAttribute("role", "status");
		this.table = document.createElement("table");
		this.panel.append(this.name, this.controls, this.status, this.table);
		document.body.append(this.panel);

		// 開いた tag の plot 上で始めるドラッグはパネルを閉じない。
		document.addEventListener("pointerdown", event => {
			if (this.panel.hidden || !(event.target instanceof Element)) return;
			const currentGraph = this.currentGraph();
			if (this.panel.contains(event.target)
					|| (currentGraph?.contains(event.target) && event.target.closest(".graph-title, .nsewdrag"))) return;
			this.hide();
		}, true);
		document.addEventListener("pointerover", event => {
			if (this.panel.hidden || event.pointerType !== "mouse" || !(event.target instanceof Element)) return;
			if (this.panel.contains(event.target) || this.currentGraph()?.contains(event.target)
					|| event.target.closest('.dragcover')) {
				clearTimeout(this.hideTimer);
			} else {
				this.scheduleHide();
			}
		});
		document.addEventListener("keydown", event => {
			if (event.key === "Escape") this.hide();
		});
		document.getElementById("main-area").addEventListener("scroll", () => this.hide(), { passive: true });
		window.addEventListener("scroll", () => this.hide(), { passive: true });
		window.addEventListener("resize", () => this.refresh());
	}

	bindTitle(title, tagKey) {
		title.tabIndex = 0;
		title.setAttribute("role", "button");
		title.addEventListener("pointerenter", event => {
			if (event.pointerType !== "mouse") return;
			clearTimeout(this.showTimer);
			this.showTimer = setTimeout(() => this.show(tagKey), RUN_INFO_SHOW_DELAY_MS);
		});
		title.addEventListener("pointerleave", () => clearTimeout(this.showTimer));
		title.addEventListener("contextmenu", event => {
			event.preventDefault();
			if (event.pointerType !== "touch") this.show(tagKey);
		});
		title.addEventListener("keydown", event => {
			if (event.key === "Enter" || event.key === " ") {
				event.preventDefault();
				this.show(tagKey);
			}
		});

		// ブラウザがタップとして確定した click だけを受け取り、グラフの Reload へ伝播させない。
		title.addEventListener("click", event => {
			event.stopPropagation();
			this.show(tagKey);
		});
	}

	currentGraph() {
		return this.app.plotly.blocks.get(this.tagKey);
	}

	show(tagKey) {
		clearTimeout(this.showTimer);
		clearTimeout(this.hideTimer);
		if (this.tagKey !== tagKey) {
			this.cancelRequest();
			this.requestKey = null;
			this.tagKey = tagKey;
			this.name.textContent = tagKey;
			this.controls.replaceChildren(this.app.nameClipboard.button(tagKey, "tag"));
		}
		this.panel.hidden = false;
		this.refresh();
	}

	hide() {
		clearTimeout(this.showTimer);
		clearTimeout(this.hideTimer);
		this.cancelRequest();
		this.tagKey = null;
		this.requestKey = null;
		this.panel.hidden = true;
	}

	scheduleHide() {
		clearTimeout(this.hideTimer);
		this.hideTimer = setTimeout(() => this.hide(), RUN_INFO_HIDE_DELAY_MS);
	}

	cancelRequest() {
		clearTimeout(this.requestTimer);
		this.controller?.abort();
		this.controller = null;
	}

	refresh(delay = 0) {
		if (this.panel.hidden) return;
		const title = this.currentGraph()?.querySelector(".graph-title");
		if (!title?.isConnected || this.app.mainTabs.isConfig()) {
			this.hide();
			return;
		}

		// 表示範囲の整数 step が全データを含むときは All の集計で足りる。
		this.viewport = this.app._viewportFor(this.tagKey);
		this.range = null;
		if (this.viewport && !this.viewport.autorange) {
			const fromStep = Math.max(-MAX_SAFE_STEP, Math.ceil(this.viewport.from));
			const toStep = Math.min(MAX_SAFE_STEP, Math.floor(this.viewport.to));
			const full = this.app._fullViewportFor(this.tagKey);
			if (!full || fromStep > full.from || toStep < full.to) {
				this.range = { fromStep, toStep };
			}
		}
		this.runs = this.app.selectedRuns.slice().sort().reverse().map(id => this.app.cache.getRun(id));
		const requestKey = JSON.stringify([this.tagKey, this.range, ...this.runs.map(run => [
			run.id, run.generation, run.ingest?.state, run.ingest?.percentage,
			this.app.cache.getTag(run.id, this.tagKey)?.stats?.count
		])]);
		if (requestKey !== this.requestKey) {
			this.cancelRequest();
			this.requestKey = requestKey;
			this.results = new Map();
			this.status.textContent = "";
			if (this.range && this.range.fromStep <= this.range.toStep) {
				this.requestTimer = setTimeout(() => this.load(), delay);
			}
		}
		this.render(title);
	}

	async load() {
		const controller = new AbortController();
		this.controller = controller;
		const tagKey = this.tagKey;
		const series = this.runs.map(run => ({ runId: run.id, tagKey, ...this.range }));
		try {
			const payload = await this.app.fetcher.fetchRangeStats(series, controller.signal);
			if (this.controller !== controller) return;
			// 世代が食い違う結果は、現在の Run の全期間統計と混ぜない。
			this.results = new Map(payload.data.filter(result =>
				result.generation == null || result.generation === this.app.cache.getRun(result.runId)?.generation
			).map(result => [result.runId, result]));
			this.refresh();
		} catch (error) {
			if (this.controller === controller && !isCancelledRequestError(error)) {
				this.status.textContent = error.message;
			}
		} finally {
			if (this.controller === controller) this.controller = null;
		}
	}

	viewStats(runId) {
		if (this.range.fromStep > this.range.toStep) return null;
		const result = this.results.get(runId);
		if (!result || result.availability === "pending") return undefined;
		return result.availability === "ok" ? result : null;
	}

	render(title) {

		const head = document.createElement("thead");
		const groups = head.insertRow();
		groups.append(this.cell("th", "Run"), this.cell("th", "All"));
		groups.cells[0].rowSpan = 2;
		groups.cells[1].colSpan = TAG_STATS_COLUMNS.length;
		if (this.range) {
			const { fromStep, toStep } = this.range;
			const [from, to] = fromStep <= toStep
					? [fromStep, toStep] : [this.viewport.from, this.viewport.to];
			const viewing = this.cell("th", "Viewing (" + formatCount(from) + "-" + formatCount(to) + ")");
			viewing.colSpan = TAG_STATS_COLUMNS.length;
			viewing.className = "tag-view-range";
			groups.append(viewing);
		}
		const labels = head.insertRow();
		const columns = this.range ? [...TAG_STATS_COLUMNS, ...TAG_STATS_COLUMNS] : TAG_STATS_COLUMNS;
		for (const [label] of columns) {
			labels.append(this.cell("th", label));
		}

		// undefined は取り込み・応答待ち、null は点なしを表す。
		const all = [];
		const views = [];
		const body = document.createElement("tbody");
		for (const run of this.runs) {
			const allStats = this.app.cache.getTag(run.id, this.tagKey)?.stats
					?? (["pending", "converting"].includes(run.ingest?.state) ? undefined : null);
			all.push(allStats);
			const stats = [allStats];
			if (this.range) {
				const viewStats = this.viewStats(run.id);
				views.push(viewStats);
				stats.push(viewStats);
			}
			const row = this.addStatsRow(body, run.id, ...stats);
			row.dataset.runId = run.id;
			const chip = document.createElement("span");
			chip.className = "run-color";
			chip.style.background = this.app.runColorMap.get(run.id);
			row.cells[0].prepend(chip, " ");
		}
		const combined = [this.combine(all)];
		if (this.range) combined.push(this.combine(views));
		this.addStatsRow(body, "All runs", ...combined);
		this.table.replaceChildren(head, body);
		const rect = title.getBoundingClientRect();
		this.panel.style.left = Math.max(8, Math.min(rect.left, window.innerWidth - this.panel.offsetWidth - 8)) + "px";
		this.panel.style.top = Math.max(8, Math.min(rect.bottom + 4, window.innerHeight - this.panel.offsetHeight - 8)) + "px";
	}

	cell(type, text) {
		const cell = document.createElement(type);
		cell.textContent = text;
		return cell;
	}

	addStatsRow(body, name, ...groups) {
		const row = body.insertRow();
		row.append(this.cell("th", name));
		for (const stats of groups) {
			for (const [, field, format] of TAG_STATS_COLUMNS) {
				const value = stats?.[field];
				const text = value == null ? (stats === null ? "-" : "") : format(value);
				row.append(this.cell("td", text));
			}
		}
		return row;
	}

	combine(rows) {
		if (rows.includes(undefined)) return undefined;
		let count = 0;
		let mean = 0;
		let m2 = 0;
		let minValue = Infinity;
		let maxValue = -Infinity;

		// Run 内の分散と、Run 間の平均の差の両方を件数で重み付けする。
		for (const stats of rows) {
			if (!stats || stats.count <= 0) continue;
			const nextCount = stats.count;
			if (count === 0) {
				mean = stats.mean;
				m2 = stats.variance * nextCount;
			} else {
				const delta = stats.mean - mean;
				const combinedCount = count + nextCount;
				mean += delta * nextCount / combinedCount;
				m2 += stats.variance * nextCount + delta * delta * count * nextCount / combinedCount;
			}
			count += nextCount;
			minValue = Math.min(minValue, stats.minValue);
			maxValue = Math.max(maxValue, stats.maxValue);
		}
		if (count === 0) return null;
		return { count, mean, stdDev: Math.sqrt(Math.max(0, m2 / count)), minValue, maxValue };
	}
}

class KeywordMatcher {
	constructor(input) {
		this.words = input.toLowerCase().split(/\s+/).filter(Boolean);
	}

	matches(text) {
		const key = text.toLowerCase();
		return this.words.every(word => key.includes(word));
	}
}

class MainTabBar {
	constructor(app) {
		this.app = app;
		this.name = "graphs";
		this.graphs = document.getElementById("main-area");
		this.config = document.getElementById("config-area");
		this.buttons = [...document.querySelectorAll("#main-tabs [role=tab]")];
		this.anchor = null;
	}

	bind() {
		for (const button of this.buttons) {
			button.onclick = () => this.select(button.dataset.tab);
			button.onkeydown = event => {
				if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
				event.preventDefault();
				const next = event.key === "Home" ? this.buttons[0]
						: event.key === "End" ? this.buttons.at(-1)
						: this.buttons.find(item => item !== button);
				this.select(next.dataset.tab);
				next.focus();
			};
		}
		this.select(localStorage.getItem(STORAGE_KEY_MAIN_TAB) === "config" ? "config" : "graphs");
	}

	isConfig() {
		return this.name === "config";
	}

	select(name) {
		if (name === this.name) return;
		if (name === "config") this.anchor = this.app._captureScrollAnchor();
		this.name = name;
		localStorage.setItem(STORAGE_KEY_MAIN_TAB, name);
		const config = this.isConfig();
		this.graphs.hidden = config;
		this.config.hidden = !config;
		document.body.classList.toggle("config-tab", config);
		for (const button of this.buttons) {
			const active = button.dataset.tab === name;
			button.classList.toggle("active", active);
			button.setAttribute("aria-selected", String(active));
			button.tabIndex = active ? 0 : -1;
		}

		// 設定の表示中は寸法を測らない。グラフを再表示してから保留された描画を行う。
		if (config) {
			this.app.fetcher.abortMetrics();
			this.app.plotly.pauseRendering();
			this.app.tagInfo.hide();
			this.app.configTable.sync();
		} else {
			this.app._restoreScrollAnchor(this.anchor);
			this.app._renderCurrent();
			this.app.plotly.resizeAll();
			this.app.requestVisibleData().catch(error => this.app._handleQueryError(error));
		}
	}
}

class ConfigTableView {
	constructor(app) {
		this.app = app;
		this.table = document.getElementById("config-table");
		this.status = document.getElementById("config-status");
		this.filter = document.getElementById("config-filter");
		this.diff = document.getElementById("btn-config-diff");
		this.diffOnly = false;
		this.controller = null;
		this.key = null;
		this.runs = null;
		this.colorKey = null;
		this.loadFailed = false;
		this.filter.oninput = () => this.renderRows();
		this.diff.onclick = () => {
			this.diffOnly = !this.diffOnly;
			setToggleState(this.diff, this.diffOnly);
			this.renderRows();
		};
	}

	sync({ reload = false } = {}) {
		const runIds = this.app.selectedRuns.slice().sort().reverse();
		const key = JSON.stringify([this.app.currentWorkspace, runIds]);
		const colorKey = JSON.stringify(runIds.map(id => this.app.runColorMap.get(id)));

		// workspace と選択が変わったら、前の要求が遅れて返っても表に反映しない。
		if (reload || this.key !== key) {
			this.controller?.abort();
			this.controller = null;
			this.key = key;
			this.runs = null;
			this.loadFailed = false;
		}
		if (!this.app.mainTabs.isConfig()) return;
		if (this.runs) {
			if (this.colorKey !== colorKey) this.render();
			return;
		}
		if (this.controller || this.loadFailed) return;
		this.table.hidden = true;
		this.status.hidden = false;
		this.status.textContent = runIds.length ? "Loading…" : "Select runs";
		if (runIds.length === 0) return;

		const controller = new AbortController();
		this.controller = controller;
		this.app.fetcher.fetchConfig(runIds, controller.signal).then(payload => {
			if (this.controller !== controller) return;
			this.runs = payload.runs.map(run => ({
				...run, values: new Map(run.entries?.map(entry => [entry.key, entry.value]))
			}));
			this.render();
		}).catch(error => {
			if (this.controller === controller) {
				// Auto Reload の周期では設定を取り直さず、次の手動操作まで失敗を表示する。
				this.loadFailed = true;
				this.status.textContent = error.message;
			}
		}).finally(() => {
			if (this.controller === controller) this.controller = null;
		});
	}

	render() {
		const header = this.table.tHead.rows[0];
		header.replaceChildren(this.createHeading("Key"));
		this.table.style.setProperty("--config-run-count", this.runs.length);
		this.colorKey = JSON.stringify(this.runs.map(run => this.app.runColorMap.get(run.runId)));
		for (const run of this.runs) {
			const cell = this.createHeading(run.runId);
			if (run.status !== "not_found") {
				const color = document.createElement("span");
				color.className = "run-color";
				color.style.background = this.app.runColorMap.get(run.runId);
				cell.prepend(color, " ");
			}
			if (run.status === "missing") cell.append(" 設定なし");
			if (run.status === "error" || run.status === "not_found") {
				const warning = document.createElement("span");
				warning.textContent = " ⚠";
				warning.title = run.message;
				cell.append(warning);
			}
			header.append(cell);
		}
		this.renderRows();
		this.table.hidden = false;
		this.status.hidden = true;
	}

	createHeading(text) {
		const cell = document.createElement("th");
		cell.textContent = text;
		return cell;
	}

	renderRows() {
		if (!this.runs) return;
		const available = this.runs.filter(run => run.status === "ok");
		const keys = new Set(available.flatMap(run => [...run.values.keys()]));
		const matcher = new KeywordMatcher(this.filter.value);
		const rows = document.createDocumentFragment();
		for (const key of [...keys].sort()) {
			if (!matcher.matches(key)) continue;
			// Map の undefined はキーが無い場合だけなので、空文字とも区別できる。
			const different = new Set(available.map(run => run.values.get(key))).size > 1;
			if (this.diffOnly && !different) continue;
			const row = document.createElement("tr");
			row.classList.toggle("config-different", different);
			row.append(this.createHeading(key));
			for (const run of this.runs) {
				const cell = document.createElement("td");
				if (run.status === "ok") {
					const value = run.values.get(key);
					cell.textContent = value ?? "(none)";
					cell.classList.toggle("config-none", value === undefined);
				}
				row.append(cell);
			}
			rows.append(row);
		}
		this.table.tBodies[0].replaceChildren(rows);
	}
}

class UIController {
	constructor(app) {
		this.app = app;
		this.lastRunClick = { runId: null, at: -Infinity };
		this.runMatcher = new KeywordMatcher("");
		this.tagMatcher = new KeywordMatcher("");
	}

	setLoadingSpinner(active) {
		for (const spinner of document.querySelectorAll(".loading-spinner")) {
			spinner.classList.toggle("active", active);
		}
	}

	renderUpdateStatus(failures) {
		const status = document.getElementById("update-status");
		const details = [];
		if (failures.metadata) details.push(`Metadata: ${failures.metadata}`);
		if (failures.metrics) details.push(`Metrics: ${failures.metrics}`);
		status.hidden = details.length === 0;
		status.textContent = details.length ? "Update failed" : "";
		status.title = details.join("\n");
	}

	renderWorkspaceSelector(workspaces, current) {
		const selector = document.getElementById("workspace-selector");
		const names = [...new Set(workspaces ?? [])].sort();
		const options = names.map(name => {
			const option = document.createElement("option");
			option.value = name;
			option.textContent = name;
			return option;
		});
		if (current && !names.includes(current)) {
			const missing = document.createElement("option");
			missing.value = current;
			missing.textContent = `(missing) ${current}`;
			missing.disabled = true;
			options.unshift(missing);
		}
		selector.replaceChildren(...options);
		selector.value = current ?? "";
	}

	setWorkspaceBusy(busy) {
		document.getElementById("workspace-selector").disabled = busy;
	}

	applyMode(mode) {
		document.body.classList.remove("uninitialized", "metaLoading", "error");
		if (mode === Mode.UNINITIALIZED) document.body.classList.add("uninitialized");
		if (mode === Mode.META_LOADING) document.body.classList.add("metaLoading");
		if (mode === Mode.ERROR) document.body.classList.add("error");
	}

	renderRunList(runs, selectedRunIds, runColorMap) {
		const list = document.getElementById("run-list");
		list.replaceChildren();
		// Run色はMetricsViewerClientApp._applyRunColorsが解決済みで、ここでは引くだけ。
		const runIds = Object.keys(runs).sort();
		for (const runId of runIds.reverse()) {
			const run = runs[runId];
			const row = document.createElement("div");
			row.className = `run-row ${run.ingest?.state ?? "pending"}`;
			row.classList.toggle("active", selectedRunIds.includes(runId));
			row.dataset.runId = runId;
			row.hidden = !this.runMatcher.matches(runId)
					|| (this.app.showSelectedRunsOnly && !selectedRunIds.includes(runId));
			// 取り込みの状態と問題の一覧はRunInfoPanelが出す。行には要約の⚠だけを付ける。
			const quarantineCount = (run.tags ?? []).filter(tag => tag.status === "error").length;

			const chip = document.createElement("span");
			chip.className = "run-color";
			chip.style.background = runColorMap.get(runId);
			const name = document.createElement("span");
			name.className = "run-name";
			name.textContent = runId;
			row.append(chip, name);
			this._applyRunProgress(row, run.ingest);
			if (run.ingest?.error || quarantineCount > 0) {
				const warning = document.createElement("span");
				warning.className = "run-warning";
				warning.textContent = quarantineCount > 0 ? `⚠${quarantineCount}` : "⚠";
				row.append(warning);
			}
			list.append(row);
		}
	}

	updateRunProgress(runs) {
		const runsById = new Map(runs.map(run => [run.id, run]));
		let needsPolling = false;
		for (const row of document.querySelectorAll("#run-list .run-row")) {
			const run = runsById.get(row.dataset.runId);
			if (!run) continue;
			needsPolling = this._applyRunProgress(row, run.ingest) || needsPolling;
		}
		return needsPolling;
	}

	_applyRunProgress(row, ingest) {
		const percentage = ingestPercentage(ingest);
		const active = ["pending", "converting"].includes(ingest?.state);
		row.style.setProperty("--ingest-progress", percentage < 100 ? `${percentage}%` : "0%");

		let progress = row.querySelector(".run-progress");
		if (active && percentage < 100) {
			if (!progress) {
				progress = document.createElement("span");
				progress.className = "run-progress";
				const warning = row.querySelector(".run-warning");
				row.insertBefore(progress, warning);
			}
			progress.textContent = `${percentage}%`;
		} else {
			progress?.remove();
		}
		return active;
	}

	bindRunListEvents() {
		const list = document.getElementById("run-list");
		for (const row of list.querySelectorAll(".run-row")) {
			// 情報パネルはマウスのhoverで出す。タッチのタップは選択の切り替えだけにし、長押しで出す。
			row.addEventListener("pointerenter", event => {
				if (event.pointerType === "mouse") this.app.runInfo.hoverRow(row.dataset.runId);
			});
			row.addEventListener("pointerleave", event => {
				if (event.pointerType === "mouse") this.app.runInfo.leaveRow();
			});
			row.addEventListener("contextmenu", event => {
				event.preventDefault();
				this.app.runInfo.show(row.dataset.runId);
			});
			row.addEventListener("click", () => {
				const runId = row.dataset.runId;
				const now = performance.now();
				const solo = this.lastRunClick.runId === runId
						&& now - this.lastRunClick.at <= RUN_SOLO_INTERVAL_MS;
				this.lastRunClick = { runId, at: now };
				if (solo) {
					this.app.soloRun(runId);
					return;
				}
				const selected = new Set(this.app.selectedRuns);
				if (selected.has(runId)) selected.delete(runId);
				else selected.add(runId);
				this.app.setSelectedRuns([...selected]);
			});
		}
		document.getElementById("btn-select-all-runs").onclick = () => {
			this.app.showSelectedRunsOnly = false;
			const matching = this.app.cache.getRunIds().filter(id => this.runMatcher.matches(id));
			this.app.setSelectedRuns(this.runMatcher.words.length
					? [...this.app.selectedRuns, ...matching] : matching);
		};
		document.getElementById("btn-latest-only").onclick = () => {
			this.app.showSelectedRunsOnly = false;
			const latest = this.app.cache.getRunIds().filter(id => this.runMatcher.matches(id)).sort().at(-1);
			this.app.setSelectedRuns(latest ? [latest] : []);
		};
		const filter = document.getElementById("btn-selected-only-runs");
		setToggleState(filter, this.app.showSelectedRunsOnly);
		filter.onclick = () => {
			this.app.showSelectedRunsOnly = !this.app.showSelectedRunsOnly;
			this.app.refreshLists();
		};
	}

	renderTagList(tagKeys) {
		const list = document.getElementById("tag-list");
		list.replaceChildren();
		for (const tagKey of tagKeys.slice().sort()) {
			const item = document.createElement("li");
			item.dataset.tagKey = tagKey;
			item.classList.toggle("active", this.app.activeTags.has(tagKey));
			item.hidden = !this.tagMatcher.matches(tagKey)
					|| (this.app.showSelectedTagsOnly && !this.app.activeTags.has(tagKey));
			const label = document.createElement("span");
			label.className = "tag-label";
			label.textContent = tagKey;
			item.append(label);
			const issue = this.app.issueForTag(tagKey);
			if (issue) {
				const warning = document.createElement("span");
				warning.className = "tag-warning";
				warning.textContent = " ⚠";
				warning.title = issue;
				item.append(warning);
			}
			list.append(item);
		}
	}

	bindTagListEvents() {
		const list = document.getElementById("tag-list");
		let hoverTimer = null;
		const clearHover = () => {
			if (hoverTimer) clearTimeout(hoverTimer);
			hoverTimer = null;
		};
		const startHover = item => {
			clearHover();
			if (this.app.mainTabs.isConfig() || HOVER_SCROLL_DELAY_MS <= 0
					|| !item.classList.contains("active")) return;
			hoverTimer = setTimeout(() => {
				// 概観や読み込み待ちでも移動できるよう、詳細描画に依存しない外枠を探す。
				[...document.querySelectorAll("#main-area > .graph-block")]
						.find(block => block.dataset.tagKey === item.dataset.tagKey)
						?.scrollIntoView({ behavior: "instant", block: "start" });
			}, HOVER_SCROLL_DELAY_MS);
		};
		for (const item of list.querySelectorAll("li")) {
			item.addEventListener("click", () => {
				const tagKey = item.dataset.tagKey;
				if (this.app.activeTags.has(tagKey)) this.app.activeTags.delete(tagKey);
				else this.app.activeTags.add(tagKey);
				this.app.onTagSelectionChanged();
				if (this.app.activeTags.has(tagKey)) startHover(item);
				else clearHover();
			});
			item.addEventListener("mouseenter", () => startHover(item));
			item.addEventListener("mouseleave", clearHover);
		}
		document.getElementById("btn-select-all").onclick = () => {
			this.app.setShowSelectedTagsOnly(false);
			for (const item of list.querySelectorAll("li")) {
				if (this.tagMatcher.matches(item.dataset.tagKey)) this.app.activeTags.add(item.dataset.tagKey);
			}
			this.app.onTagSelectionChanged();
		};
		document.getElementById("btn-clear-all").onclick = () => {
			this.app.setShowSelectedTagsOnly(false);
			for (const item of list.querySelectorAll("li")) {
				if (this.tagMatcher.matches(item.dataset.tagKey)) this.app.activeTags.delete(item.dataset.tagKey);
			}
			this.app.onTagSelectionChanged();
		};
		const filter = document.getElementById("btn-selected-only");
		setToggleState(filter, this.app.showSelectedTagsOnly);
		filter.onclick = () => {
			this.app.setShowSelectedTagsOnly(!this.app.showSelectedTagsOnly);
			this.app.refreshLists();
		};
	}

	bindStaticControls() {
		// 文字の入力では選択を変えず、既存の行の表示だけを更新する。
		document.getElementById("run-filter").oninput = event => {
			this.runMatcher = new KeywordMatcher(event.target.value);
			for (const row of document.querySelectorAll("#run-list .run-row")) {
				row.hidden = !this.runMatcher.matches(row.dataset.runId)
						|| (this.app.showSelectedRunsOnly && !row.classList.contains("active"));
			}
			this.app.runInfo.refresh();
		};
		document.getElementById("tag-filter").oninput = event => {
			this.tagMatcher = new KeywordMatcher(event.target.value);
			for (const row of document.querySelectorAll("#tag-list li")) {
				row.hidden = !this.tagMatcher.matches(row.dataset.tagKey)
						|| (this.app.showSelectedTagsOnly && !row.classList.contains("active"));
			}
		};
		const workspaceSelector = document.getElementById("workspace-selector");
		workspaceSelector.onfocus = () => this.app.onWorkspaceSelectorFocused();
		workspaceSelector.onchange = event => {
			this.app.onWorkspaceChanged(event.target.value);
		};
		document.getElementById("btn-reload").onclick = () => this.app.onReload();
		document.getElementById("btn-recolor-runs").onclick = () => this.app.onRecolorRuns();
		document.getElementById("btn-auto-recolor").onclick =
				() => this.app.onToggleAutoRecolor(!this.app.autoRecolorEnabled);
		document.getElementById("btn-auto-reload").onclick = () => this.app.onToggleAutoReload();
		document.getElementById("btn-graph-scroll-lock").onclick =
				() => this.app.onToggleGraphScrollLock();
		document.getElementById("btn-reset-view").onclick =
				() => this.app.onResetView().catch(error => console.error(error));
		document.getElementById("btn-screenshot").onclick = () => this.app.onToggleScreenshot();
		document.getElementById("btn-screenshot-toggle").onclick =
				() => this.app.onToggleScreenshot();
		const lodMode = document.getElementById("lod-display-mode");
		lodMode.value = this.app.lodDisplayMode;
		lodMode.onchange = () => this.app.onLodDisplayModeChanged(lodMode.value);
		// 範囲はJSの定数を正とする。ドラッグ中は数字だけを追い、全graphの描き直しは離したときに1回だけ行う。
		const graphHeight = document.getElementById("graph-height");
		graphHeight.min = String(GRAPH_HEIGHT_MIN_PX);
		graphHeight.max = String(GRAPH_HEIGHT_MAX_PX);
		graphHeight.step = String(GRAPH_HEIGHT_STEP_PX);
		graphHeight.oninput = () => {
			document.getElementById("graph-height-value").textContent = graphHeight.value;
		};
		graphHeight.onchange = () => this.app.onGraphHeightChanged(Number(graphHeight.value));
		window.addEventListener("resize", () => {
			this.app.plotly.resizeAll();
			this.app.onGraphVisibilityChanged();
		});
		document.getElementById("main-area").addEventListener("scroll",
				() => this.app.onGraphVisibilityChanged(), { passive: true });
		window.addEventListener("scroll", () => this.app.onGraphVisibilityChanged(), { passive: true });

		const mainArea = document.getElementById("main-area");
		const graphDblClickReloadHandler = event => {
			if (event.detail !== 2) return;
			if (!(event.target instanceof Element)) return;
			if (event.target.closest("button,select") || !event.target.closest(".graph-block")) return;
			this.app.onReload();
		};
		mainArea.addEventListener("click", graphDblClickReloadHandler);
		mainArea.__mvGraphDblClickReloadHandler = graphDblClickReloadHandler;
		this.bindSidePanelReload();
		this.bindGraphScrollLockDrag(mainArea);
	}

	// 左パネルの余白と見出しを続けて2回押すとReloadする。マウスとタッチを同じに扱うため、clickの間隔で数える。
	bindSidePanelReload() {
		let lastClickAt = -Infinity;
		document.getElementById("side-panel").addEventListener("click", event => {
			// 自分の操作を持つ部品とRun行・tag行は除く。行は押すと一覧ごと作り直されて親から外れるので、行だけで見分ける。
			if (event.target.closest("button,input,select,label[for],.run-row,li")) {
				lastClickAt = -Infinity;
				return;
			}
			// 3回目を次の1回目として数え、続けて押してもReloadを重ねない。
			const now = performance.now();
			const reload = now - lastClickAt <= SIDE_PANEL_RELOAD_INTERVAL_MS;
			lastClickAt = reload ? -Infinity : now;
			if (reload) this.app.onReload();
		});
	}

	// Scroll Lock 中、グラフ上のマウスの drag を縦 scroll へ回す。
	// タッチのスワイプはここで扱わない。CSS の touch-action: pan-y と dragmode:false で
	// browser の標準 scroll に任せ、指を離したあとの慣性を browser に付けさせる。
	// JS で scrollTop を動かすと touchmove を preventDefault するため、慣性が出ない。
	bindGraphScrollLockDrag(mainArea) {
		const state = { active: false, scrolling: false, startY: 0, lastY: 0 };
		const reset = () => {
			state.active = false;
			state.scrolling = false;
		};
		const isGraphTarget = target => target instanceof Element
				&& Boolean(target.closest(".js-plotly-plot"))
				&& !target.closest(".modebar");
		const begin = (target, clientY) => {
			if (!this.app.graphScrollLockActive() || !isGraphTarget(target)) return;
			state.active = true;
			state.startY = clientY;
			state.lastY = clientY;
		};
		const move = (event, clientY) => {
			if (!state.active || !this.app.graphScrollLockActive()) return;
			const total = clientY - state.startY;
			if (!state.scrolling && Math.abs(total) < GRAPH_SCROLL_LOCK_DRAG_THRESHOLD_PX) return;
			state.scrolling = true;
			const delta = state.lastY - clientY;
			state.lastY = clientY;
			this.app.scrollElement().scrollTop += delta;
			if (event.cancelable) event.preventDefault();
			event.stopPropagation();
		};
		mainArea.addEventListener("mousedown", event => {
			if (event.button === 0) begin(event.target, event.clientY);
		}, true);
		document.addEventListener("mousemove", event => {
			if ((event.buttons & 1) === 1) move(event, event.clientY);
		}, true);
		document.addEventListener("mouseup", reset, true);
	}
}

class MetricsViewerClientApp {
	constructor() {
		this.fetcher = new DataFetcher();
		this.cache = new DataCache();
		this.plotly = new PlotlyController(this);
		this.ui = new UIController(this);
		this.nameClipboard = new NameClipboard();
		this.runInfo = new RunInfoPanel(this);
		this.tagInfo = new TagInfoPanel(this);
		this.configTable = new ConfigTableView(this);
		this.mainTabs = new MainTabBar(this);
		this.mode = Mode.UNINITIALIZED;
		this.screenshotModeEnabled = false;
		this.selectedRuns = [];
		this.activeTags = new Set();
		this.knownTags = new Set();
		this.tagSets = null;
		this.selectedTagSet = null;
		// 名前 -> 選択中でないタグセットの未保存のtag選択。選択中のセットの分はactiveTagsが持つ。
		this.tagSetDrafts = new Map();
		this.tagSetsRevision = 0;
		this.tagSetWriteTail = Promise.resolve();
		this.tagSetMenu = new TagSetMenu(this);
		this.logScaleTags = new Set();
		// tagKey -> { lower, upper }(percent)。下限・上限とも制限なしのtagは入れない。
		this.percentileBoundsByTag = new Map();
		this.hiddenLegendSeries = new Map();
		this.plotDragModes = new Map();
		this.manualYRanges = new Map();
		this.runColorMap = new Map();
		// 直前にRun色を解決したときの選択中Run。Autoはここに無い選択中Runを新しく選んだRunとして色を配る。
		this.lastColoredSelection = new Set();
		this.viewports = new Map();
		this.autoRecolorEnabled = true;
		this.graphScrollLockEnabled = false;
		this.lodDisplayMode = LodDisplayMode.MIN_MAX;
		this.graphHeight = GRAPH_HEIGHT_DEFAULT_PX;
		this.showSelectedTagsOnly = false;
		this.showSelectedRunsOnly = false;
		this.autoReloadEnabled = false;
		this.autoReloadTimer = null;
		this.ingestPollTimer = null;
		this.polling = false;
		this.initialSelectionApplied = false;
		this.queryRevision = 0;
		this.metricsRequestRevision = 0;
		// Reloadの「古くなったwindowを取り直す」指示のうち、まだ済んでいない分の範囲。
		// null(無し) / "follow"(最新へ追従中のgraphだけ。Auto Reload) / "all"(全graph。手動Reload)。
		// 最後まで走った取得が下ろし、打ち切られたら次の取得が同じ範囲で引き継ぐ。
		this.pendingRefreshScope = null;
		this.graphVisibilityTimer = null;
		this.graphRenderFrame = null;
		this.metadataRevision = 0;
		this.viewportDebounceTimer = null;
		this.updateFailures = { metadata: null, metrics: null };
		this.currentWorkspace = null;
		this.workspaces = [];
		this.workspaceRefresh = null;
		this.workspacePostPending = false;
		this.workspaceSwitchRevision = 0;
		this.missingWorkspaceNotified = null;
	}

	async init() {
		this._loadState();
		this.ui.bindStaticControls();
		this.mainTabs.bind();
		this._applyGraphHeight();
		this.tagSetMenu.sync();
		this._syncGraphScrollLockUi();
		this._syncAutoRecolorUi();
		this.setMode(Mode.META_LOADING);
		try {
			if (!await this._refreshWorkspaceList()) return;
			try { await this.refreshTagSets(); }
			catch (error) { Toast.show(error.message); }
			await this.refreshMetadata({ requestData: false });
			this.setMode(Mode.NORMAL);
			await this.requestVisibleData({ force: true });
		} catch (error) {
			if (!isCancelledRequestError(error)) {
				console.error(error);
				this.setMode(Mode.ERROR);
				Toast.show(`System error: ${error.message}`);
			}
		}
	}

	_applyWorkspaceList(workspaces, current) {
		this.workspaces = [...new Set(workspaces ?? [])].sort();
		this.currentWorkspace = current;
		if (current) localStorage.setItem(STORAGE_KEY_WORKSPACE, current);
		else localStorage.removeItem(STORAGE_KEY_WORKSPACE);
		this.ui.renderWorkspaceSelector(this.workspaces, current);

		// 現在値だけが外部リネームで消えた場合は、勝手に別 workspace へ切り替えず通知する。
		const currentIsMissing = !!current && !this.workspaces.includes(current);
		if (currentIsMissing && this.missingWorkspaceNotified !== current) {
			this.missingWorkspaceNotified = current;
			Toast.show(`Current workspace "${current}" no longer exists.`);
		} else if (!currentIsMissing) {
			this.missingWorkspaceNotified = null;
		}
	}

	async _refreshWorkspaceList() {
		// フォーカスとReloadが重なっても、同じ一覧と復元結果を待ってRun取得を続ける。
		if (this.workspaceRefresh) return this.workspaceRefresh;
		// 手動切替のPOST中は、切替側が一覧とRunを取り直すので両方とも見送る。
		if (this.workspacePostPending) return false;
		const refresh = this._syncWorkspace(this.workspaceSwitchRevision);
		this.workspaceRefresh = refresh;
		try {
			return await refresh;
		} finally {
			if (this.workspaceRefresh === refresh) this.workspaceRefresh = null;
		}
	}

	async _syncWorkspace(switchRevision) {
		const payload = await this.fetcher.fetchWorkspaces();
		if (switchRevision !== this.workspaceSwitchRevision) return false;
		const workspaces = Array.isArray(payload?.workspaces) ? payload.workspaces : [];
		const serverCurrent = typeof payload?.current === "string" ? payload.current : null;
		// 保存先が未設定か削除済みのときだけ、サーバーの選択で初期化する。
		const saved = localStorage.getItem(STORAGE_KEY_WORKSPACE);
		const current = saved && workspaces.includes(saved) ? saved : serverCurrent;
		// 別の端末で切り替わった場合も、Runを取得する前に保存先へ戻す。
		if (current && current !== serverCurrent) {
			this.workspacePostPending = true;
			this.ui.setWorkspaceBusy(true);
			try {
				await this.fetcher.switchWorkspace(current);
			} finally {
				this.workspacePostPending = false;
				this.ui.setWorkspaceBusy(false);
			}
		}
		// 別タブでの保存や削除で表示先が変わると、旧Runの応答や選択を引き継げない。
		if (this.currentWorkspace && current !== this.currentWorkspace) {
			this.fetcher.abortAll();
			this.metadataRevision++;
			this._bumpQueryRevision();
			this._resetWorkspaceState();
		}
		this._applyWorkspaceList(workspaces, current);
		return true;
	}

	async onWorkspaceChanged(name) {
		if (this.workspacePostPending || !name || name === this.currentWorkspace) return;
		this.workspacePostPending = true;
		const switchRevision = ++this.workspaceSwitchRevision;
		const previous = this.currentWorkspace;
		this.ui.setWorkspaceBusy(true);
		this.fetcher.abortAll();
		this.workspaceRefresh = null;
		this.metadataRevision++;
		this._bumpQueryRevision();
		let switchError = null;

		// workspace POSTが確定するまでは直列化し、応答後の同期状態反映までを1世代として扱う。
		try {
			try {
				await this.fetcher.switchWorkspace(name);
			} catch (error) {
				switchError = error;
			}
			if (switchRevision !== this.workspaceSwitchRevision) return;

			if (!switchError) {
				this._resetWorkspaceState();
				this._applyWorkspaceList(this.workspaces, name);
			} else if (switchError.code === "unknown_workspace") {
				this.workspaces = this.workspaces.filter(workspace => workspace !== name);
				this._applyWorkspaceList(this.workspaces, previous);
			} else {
				this.ui.renderWorkspaceSelector(this.workspaces, previous);
			}
		} finally {
			if (switchRevision === this.workspaceSwitchRevision) {
				this.workspacePostPending = false;
				this.ui.setWorkspaceBusy(false);
			}
		}

		if (switchRevision !== this.workspaceSwitchRevision) return;
		if (switchError?.code === "unknown_workspace") {
			try {
				await this._refreshWorkspaceList();
			} catch (refreshError) {
				if (switchRevision !== this.workspaceSwitchRevision) return;
				this._handleQueryError(refreshError);
			}
			if (switchRevision !== this.workspaceSwitchRevision) return;
			Toast.show(`Workspace "${name}" no longer exists. Workspace list was refreshed.`);
			return;
		}
		if (switchError) {
			this._handleQueryError(switchError);
			Toast.show("Workspace switch failed.");
			return;
		}

		// refresh中の再切替を許可し、古い世代は描画・失敗表示・通知を更新しない。
		try {
			await this._refreshWorkspaceList();
			if (switchRevision !== this.workspaceSwitchRevision) return;
			await this.refreshMetadata({ requestData: false });
			if (switchRevision !== this.workspaceSwitchRevision) return;
			await this.requestVisibleData({ force: true });
			if (switchRevision !== this.workspaceSwitchRevision) return;
		} catch (error) {
			if (switchRevision !== this.workspaceSwitchRevision) return;
			// Auto Reloadやスクロールの取得に打ち切られたのは失敗ではない。初回のRun選択とgraphの取得は、
			// 打ち切った側の取得が引き継ぐ(refreshMetadataは初回の選択を、まだ済んでいなければどの呼び出しでも行う)。
			if (isCancelledRequestError(error)) return;
			this.ui.renderWorkspaceSelector(this.workspaces, name);
			this._handleQueryError(error);
			Toast.show("Workspace switched, but data refresh failed.");
		}
	}

	async onWorkspaceSelectorFocused() {
		try {
			const previous = this.currentWorkspace;
			if (await this._refreshWorkspaceList() && previous !== this.currentWorkspace) {
				await this.refreshMetadata();
			}
		} catch (error) {
			if (isCancelledRequestError(error)) return;
			this._handleQueryError(error);
			Toast.show("Workspace list refresh failed.");
		}
	}

	_resetWorkspaceState() {
		this.tagInfo.hide();
		this.plotly.overviews.clear();
		this.cache.clear();
		this.selectedRuns = [];
		this.configTable.sync();
		this.runColorMap.clear();
		this.lastColoredSelection.clear();
		this.viewports.clear();
		this.hiddenLegendSeries.clear();
		this.manualYRanges.clear();
		this.initialSelectionApplied = false;
		if (this.ingestPollTimer) clearInterval(this.ingestPollTimer);
		this.ingestPollTimer = null;
		this.polling = false;
	}

	setMode(mode) {
		this.mode = mode;
		this.ui.applyMode(mode);
	}

	async refreshMetadata({ requestData = true } = {}) {
		const revision = ++this.metadataRevision;
		let metadataSucceeded = false;
		this.ui.setLoadingSpinner(true);
		try {
			const payload = await this.fetcher.fetchRuns();
			if (revision !== this.metadataRevision) return;
			metadataSucceeded = true;
			this._setUpdateFailure("metadata", null);
			const runs = Array.isArray(payload?.runs) ? payload.runs : [];
			const previousSelection = this.selectedRuns.join("\u0000");
			const previousGenerations = new Map(
					this.selectedRuns.map(runId => [runId, this.cache.getRun(runId)?.generation]));
			this.cache.updateRuns(runs);
			const runIds = this.cache.getRunIds();
			for (const runId of this.runColorMap.keys()) {
				if (!runIds.includes(runId)) this.runColorMap.delete(runId);
			}
			// 初回の選択は、起動とworkspace切替のあとで最初に成功したmetadata取得が行う。
			// 起動や切替の取得がAuto Reloadなどに打ち切られても、打ち切った側の取得で選ばれる。
			if (!this.initialSelectionApplied) {
				const latest = runIds.slice().sort().at(-1);
				this.selectedRuns = latest ? [latest] : [];
				this.initialSelectionApplied = true;
			} else {
				this.selectedRuns = this.selectedRuns.filter(runId => runIds.includes(runId));
			}
			const generationChanged = this.selectedRuns.some(runId =>
				previousGenerations.has(runId)
					&& previousGenerations.get(runId) !== this.cache.getRun(runId)?.generation);
			if (previousSelection !== this.selectedRuns.join("\u0000") || generationChanged) {
				this._bumpQueryRevision();
				this.fetcher.prioritize(this.selectedRuns).catch(error => console.warn(error));
			}

			this._activateNewVisibleTags();
			this.refreshLists();
			this._renderCurrent();
			this._syncIngestPoller();
			if (requestData) await this.requestVisibleData();
		} catch (error) {
			if (!metadataSucceeded && revision === this.metadataRevision) {
				this._setUpdateFailure("metadata", error);
			}
			throw error;
		} finally {
			if (revision === this.metadataRevision) this.ui.setLoadingSpinner(false);
		}
	}

	refreshLists() {
		this._applyRunColors();
		this.ui.renderRunList(this.cache.getRuns(), this.selectedRuns, this.runColorMap);
		this.ui.bindRunListEvents();
		this.ui.renderTagList([...this._visibleTagKeys()]);
		this.ui.bindTagListEvents();
		this.tagSetMenu.sync();
		this.runInfo.refresh();
		this.configTable.sync();
	}

	setShowSelectedTagsOnly(enabled) {
		this.showSelectedTagsOnly = enabled;
		localStorage.setItem(STORAGE_KEY_TAGS_SELECTED_ONLY, enabled ? "true" : "false");
	}

	_applyRunColors() {
		// (a) まだ色を持たないRunへ基本色を配る。runId昇順の先着順で、既存の割り当ては動かさない。
		for (const runId of this.cache.getRunIds().sort()) {
			if (this.runColorMap.has(runId)) continue;
			this.runColorMap.set(
					runId,
					getRunColors()[this.runColorMap.size % getRunColors().length]);
		}
		// (b) AutoがONなら、新しく選んだRun(前回の解決時に選択されていなかったRun)へ最良の色を配る。
		//     選択中だったRunの色は変えない。基本色はRun listの並び順でたまたま付いた色なので見ない。
		if (this.autoRecolorEnabled) {
			this._assignBestColors(
					this.selectedRuns.filter(runId => !this.lastColoredSelection.has(runId)));
		}
		// 解決のたびに記録し直す。続けて呼ぶと新しく選んだRunが無く色は変わらないので、
		// 毎回の描画で走ってよい。
		this.lastColoredSelection = new Set(this.selectedRuns);
	}

	onRecolorRuns() {
		// 現在の色を無視し、選択中Runをすべて新しく選んだものとしてpaletteの最良の組を配り直す。
		this._assignBestColors(this.selectedRuns);
		this.refreshLists();
		this._renderCurrent();
	}

	onToggleAutoRecolor(enabled) {
		this.autoRecolorEnabled = enabled;
		localStorage.setItem(STORAGE_KEY_AUTO_RECOLOR, enabled ? "true" : "false");
		this._syncAutoRecolorUi();
		this.refreshLists();
		this._renderCurrent();
	}

	_syncAutoRecolorUi() {
		setToggleState(document.getElementById("btn-auto-recolor"), this.autoRecolorEnabled);
	}

	// targetRunsへ選択順に、ほかの選択中Runの色から最も離れた色を配る。targetRuns以外の色は変えない。
	_assignBestColors(targetRuns) {
		const targets = new Set(targetRuns);
		const fixed = [];
		const used = new Set();
		// 変えない色を先にすべて確定させる。Select Allは選択をrunId順へ並べ直すので、
		// 選択順の後ろにある選択中Runの色とも重ならないよう、対象より前に置く。
		for (const runId of this.selectedRuns) {
			if (targets.has(runId)) continue;
			const color = this.runColorMap.get(runId);
			fixed.push(color);
			used.add(color);
		}
		for (const runId of this.selectedRuns) {
			if (!targets.has(runId)) continue;
			// paletteを使い切ったら次のラウンドを始める。ラウンド内では配る色が必ず相異なる。
			if (used.size === getRunColors().length) {
				fixed.length = 0;
				used.clear();
			}
			const chosen = farthestColorFrom(fixed, used).color;
			this.runColorMap.set(runId, chosen);
			fixed.push(chosen);
			used.add(chosen);
		}
	}

	soloRun(runId) {
		// solo選択は同じ行の2回目のclickで成立し、今の選択は1回目のclickでこのRunだけ反転している。
		// 2回のclickを1つの操作として色を決めるため、このRunの前回の選択を1回目の前の状態へ戻す。
		// 元から選択中だったRunは色を保ち、選択していなかったRunは新しく選んだRunとして色を取る。
		// 空選択からのsoloや3回目以降のclickで、すでにこのRunだけを選んでいるなら何もしない。
		if (this.selectedRuns.length === 1 && this.selectedRuns[0] === runId) return;
		if (this.selectedRuns.includes(runId)) this.lastColoredSelection.delete(runId);
		else this.lastColoredSelection.add(runId);
		this.setSelectedRuns([runId]);
	}

	setSelectedRuns(runIds) {
		this.selectedRuns = [...new Set(runIds)].filter(runId => this.cache.getRun(runId));
		this._bumpQueryRevision();
		this._activateNewVisibleTags();
		this.refreshLists();
		this._renderCurrent();
		this.fetcher.prioritize(this.selectedRuns).catch(error => console.warn(error));
		this.requestVisibleData().catch(error => this._handleQueryError(error));
	}

	onTagSelectionChanged() {
		this._saveSets();
		this._bumpQueryRevision();
		this.refreshLists();
		this._renderCurrent();
		this.requestVisibleData().catch(error => this._handleQueryError(error));
	}

	callTagSet(info) {
		// 選択中のセットを選び直しても未保存の変更は消さない。保存済みへ戻すのはRevertだけ。
		if (info.name === this.selectedTagSet) {
			this.tagSetMenu.close();
			return;
		}
		// 離れるセットの変更を残し、呼ぶセットに残した変更があれば保存済みの中身より優先する。
		this._stashTagSetDraft();
		const draft = this.tagSetDrafts.get(info.name);
		this.tagSetDrafts.delete(info.name);
		this._saveTagSetDrafts();
		this._applyTagSetSelection(info.name, draft ?? info.tags);
	}

	_applyTagSetSelection(name, tags) {
		// 選択全体を置き換えてセットを選び、既存の永続化・描画経路へ渡す。
		this.activeTags = new Set(tags);
		this.selectTagSet(name);
		this.tagSetMenu.close();
		this.onTagSelectionChanged();
	}

	deselectTagSet() {
		// 外したセットの変更は残し、tagの選択はそのまま保つ。
		this._stashTagSetDraft();
		this.selectTagSet(null);
	}

	_stashTagSetDraft() {
		// 選択中のセットの差をそのセットの変更として残す。差が無ければ残っていた分も消す。
		const name = this.selectedTagSet;
		if (name === null) return;
		if (this.tagSetDifference()?.modified) this.tagSetDrafts.set(name, [...this.activeTags]);
		else this.tagSetDrafts.delete(name);
		this._saveTagSetDrafts();
	}

	_pruneTagSetDrafts() {
		// 一覧から消えたセットの分と、保存済みと同じ中身になった分を捨てる。
		let changed = false;
		for (const [name, tags] of this.tagSetDrafts) {
			const info = this.tagSets.find(item => item.name === name);
			const saved = info ? new Set(info.tags) : null;
			if (!saved || (saved.size === tags.length && tags.every(tag => saved.has(tag)))) {
				this.tagSetDrafts.delete(name);
				changed = true;
			}
		}
		if (changed) this._saveTagSetDrafts();
	}

	selectTagSet(name) {
		this.selectedTagSet = name;
		if (name === null) localStorage.removeItem(STORAGE_KEY_TAG_SET);
		else localStorage.setItem(STORAGE_KEY_TAG_SET, JSON.stringify(name));
		this.tagSetMenu.sync();
	}

	tagSetDifference() {
		const info = this.tagSets?.find(item => item.name === this.selectedTagSet);
		if (!info) return null;
		const saved = new Set(info.tags);
		const added = [...this.activeTags].filter(tag => !saved.has(tag));
		const removed = [...saved].filter(tag => !this.activeTags.has(tag));
		const visible = this._visibleTagKeys();
		return { added: added.length, removed: removed.length, modified: added.length + removed.length > 0,
			hidden: [...added, ...removed].filter(tag => !visible.has(tag)).length };
	}

	applyTagSets(payload) {
		// 応答の形を確かめてから、差の比較に使う一覧を差し替える。
		if (!Array.isArray(payload?.tagSets)) throw new Error("Invalid tag sets response");
		this.tagSets = payload.tagSets;
		// 選択名が消えていれば、タグの選択を保ったまま名前を外して知らせる。
		if (this.selectedTagSet !== null && !this.tagSets.some(info => info.name === this.selectedTagSet)) {
			const missing = this.selectedTagSet;
			this.selectTagSet(null);
			Toast.show(`Tag set "${missing}" no longer exists.`);
		}
		this._pruneTagSetDrafts();
		// 一覧と選択名の整合が取れたあとで、操作行と開いている一覧を更新する。
		this.tagSetMenu.sync();
		this.tagSetMenu.render();
	}

	async refreshTagSets() {
		// 古いGETが更新応答を上書きしないよう、一覧取得に独立した世代を持たせる。
		const revision = ++this.tagSetsRevision;
		const payload = await this.fetcher.fetchTagSets();
		if (revision !== this.tagSetsRevision) return false;
		this.applyTagSets(payload);
		return true;
	}

	async writeTagSet(operation, body) {
		const write = async () => {
			try {
				const payload = await this.fetcher.writeTagSet(operation, body);
				this.tagSetsRevision++;
				// 自分の改名・削除は消失判定より先に選択名へ反映する。
				if (operation === "create") this.selectTagSet(body.name);
				if (operation === "rename" && this.selectedTagSet === body.name) this.selectTagSet(body.newName);
				if (operation === "delete" && this.selectedTagSet === body.name) this.selectTagSet(null);
				// 残した変更も同じ操作に合わせる。Save Asでは元のセットの変更を新しいセットへ移したとみなし残さない。
				const draft = this.tagSetDrafts.get(body.name);
				this.tagSetDrafts.delete(body.name);
				if (operation === "rename" && draft) this.tagSetDrafts.set(body.newName, draft);
				this._saveTagSetDrafts();
				this.applyTagSets(payload);
				return true;
			} catch (error) {
				Toast.show(error.message);
				if (error.status === 404 || error.status === 409) {
					try { await this.refreshTagSets(); }
					catch (refreshError) { Toast.show(refreshError.message); }
				}
				return false;
			}
		};
		this.tagSetWriteTail = this.tagSetWriteTail.then(write, write);
		return this.tagSetWriteTail;
	}

	saveTagSet() {
		if (this.tagSetDifference()?.modified) {
			return this.writeTagSet("update", { name: this.selectedTagSet, tags: [...this.activeTags] });
		}
	}

	async revertTagSet() {
		// 操作開始時の選択名を覚え、戻す差がある場合だけ取得へ進む。
		const name = this.selectedTagSet;
		if (!this.tagSetDifference()?.modified) return;
		try {
			// 最新の一覧を取得し、取得中に選択が変わっていれば古い要求で上書きしない。
			if (!await this.refreshTagSets() || this.selectedTagSet !== name) return;
			// 取り直した保存済みの中身で選択全体と表示を戻す。
			const info = this.tagSets.find(item => item.name === name);
			if (info) this._applyTagSetSelection(info.name, info.tags);
		} catch (error) { Toast.show(error.message); }
	}

	onViewportChanged(tagKey, range, autorange) {
		if (autorange || !Array.isArray(range)) {
			this.viewports.set(tagKey, { autorange: true });
		} else {
			const from = Math.min(Number(range[0]), Number(range[1]));
			const to = Math.max(Number(range[0]), Number(range[1]));
			this.viewports.set(tagKey, { autorange: false, from, to });
		}
		if (this.tagInfo.tagKey === tagKey) this.tagInfo.refresh(RANGE_STATS_DEBOUNCE_MS);
		this._bumpQueryRevision();
		clearTimeout(this.viewportDebounceTimer);
		this.viewportDebounceTimer = setTimeout(() => {
			this.requestVisibleData().catch(error => this._handleQueryError(error));
		}, VIEWPORT_DEBOUNCE_MS);
	}

	onToggleLog(tagKey) {
		if (this.logScaleTags.has(tagKey)) this.logScaleTags.delete(tagKey);
		else this.logScaleTags.add(tagKey);
		this.manualYRanges.delete(tagKey);
		this._saveGraphDisplaySets();
		this._renderCurrent();
	}

	onCycleLowerPercentile(tagKey) {
		const bounds = this.percentileBounds(tagKey);
		this._setPercentileBounds(tagKey, {
			lower: nextPercentileStep(LOWER_PERCENTILE_STEPS, bounds.lower),
			upper: bounds.upper
		});
	}

	onCycleUpperPercentile(tagKey) {
		const bounds = this.percentileBounds(tagKey);
		this._setPercentileBounds(tagKey, {
			lower: bounds.lower,
			upper: nextPercentileStep(UPPER_PERCENTILE_STEPS, bounds.upper)
		});
	}

	_setPercentileBounds(tagKey, bounds) {
		if (isUnboundedPercentile(bounds)) this.percentileBoundsByTag.delete(tagKey);
		else this.percentileBoundsByTag.set(tagKey, bounds);
		this._saveGraphDisplaySets();
		this._renderCurrent();
	}

	percentileBounds(tagKey) {
		return this.percentileBoundsByTag.get(tagKey)
				?? { lower: LOWER_PERCENTILE_STEPS[0], upper: UPPER_PERCENTILE_STEPS[0] };
	}

	onLodDisplayModeChanged(mode) {
		if (!Object.values(LodDisplayMode).includes(mode)) return;
		this.lodDisplayMode = mode;
		localStorage.setItem(STORAGE_KEY_LOD_MODE, mode);
		this._renderCurrent();
	}

	onGraphHeightChanged(height) {
		if (!isValidGraphHeight(height)) return;
		// 外枠の高さを変えるとスクロール位置がずれるので、先頭に見えているgraphを基準に戻す。
		const anchor = this._captureScrollAnchor();
		this.graphHeight = height;
		localStorage.setItem(STORAGE_KEY_GRAPH_HEIGHT, String(height));
		this._applyGraphHeight();
		this._restoreScrollAnchor(anchor);
		// 高さは描画keyに入っているので全graphが描き直しになる。見える範囲が変わったgraphの取得も続けて行う。
		this._renderCurrent();
		this.requestVisibleData().catch(error => this._handleQueryError(error));
	}

	// 外枠(CSS)とPlotlyのlayoutの高さを同じ値から決め、操作部の表示もそろえる。
	_applyGraphHeight() {
		document.documentElement.style.setProperty("--graph-height", `${this.graphHeight}px`);
		document.getElementById("graph-height").value = String(this.graphHeight);
		document.getElementById("graph-height-value").textContent = String(this.graphHeight);
	}

	// graphを描く前に、並びの中の位置を見積もるときの1枚分の縦幅。
	_graphPitch() {
		return this.graphHeight + GRAPH_BLOCK_GAP_PX;
	}

	// refresh=trueはReload(手動・Auto)用で、取得後にtagが変わったwindowも取り直す。
	async requestVisibleData({
		force = false, eligibleRunIds = null, followOnly = false, refresh = false
	} = {}) {
		const revision = this.queryRevision;
		const requestRevision = ++this.metricsRequestRevision;
		this.fetcher.abortMetrics();
		const current = () => revision === this.queryRevision && requestRevision === this.metricsRequestRevision;
		// Reloadの取り直しの指示を、範囲(全graphの"all"か、最新へ追従中のgraphだけの"follow")ごと残す。
		// 前の取り直しがスクロールやAuto Reloadの取得に打ち切られていれば、この取得が同じ範囲で続きを行う。
		if (refresh) {
			this.pendingRefreshScope = !followOnly || this.pendingRefreshScope === "all" ? "all" : "follow";
		}
		if (this.mainTabs.isConfig()) return;
		const refreshScope = this.pendingRefreshScope;
		const refreshing = refreshScope !== null;
		// 最後まで走った取得が指示を下ろす。Runで絞った取得は範囲を判定しきれないので残す。
		// 容量で遠いgraphの先読みを止めた分は、従来どおり次のReloadまで取り直さない(指示を残し続けないため)。
		const settlesRefresh = refreshing && !eligibleRunIds;
		const groups = [];
		const nearby = this._nearbyTags();
		const tags = this._visibleSelectedTags();
		const rank = tag => {
			const blocks = [...document.querySelectorAll("#main-area > .graph-block")];
			const block = blocks.find(b => b.dataset.tagKey === tag);
			const area = document.getElementById("main-area").getBoundingClientRect();
			const rect = block?.getBoundingClientRect();
			return rect ? Math.max(area.top - rect.bottom, rect.top - area.bottom, 0) : tags.indexOf(tag) * this._graphPitch();
		};
		const ordered = tags.slice().sort((a, b) => rank(a) - rank(b));
		if (!this.screenshotModeEnabled && tags.some(tag => !nearby.has(tag))) {
			const previews = [];
			for (const tagKey of ordered) {
				const target = this._previewTarget(tagKey);
				if (!target) continue;
				const runIds = this.selectedRuns.filter(runId => this.cache.getTag(runId, tagKey));
				if (!runIds.some(runId => {
					const window = this.cache.previews.get(this.cache._key(runId, tagKey));
					return !window || window.stepBucketWidth !== target.stepBucketWidth
						|| window.fromStep > target.fromStep || window.toStep < target.toStep
						// 概観は全記録範囲を描くので、指示の範囲(follow / all)によらず古さを判定する。
						|| (refreshing && this.cache.isOutdated(window, this.cache.getTag(runId, tagKey)));
				})) continue;
				previews.push({ preview: true,
					series: runIds.map(runId => ({runId, tagKey, ...target, maxPoints:3*(PREVIEW_BINS+2)})),
					contexts: runIds.map(runId => ({runId, tagKey, generation:this.cache.getRun(runId).generation,
						...tagVersion(this.cache.getTag(runId, tagKey))})) });
			}
			// 概観は小さいbatchで先に届け、遠いタグも詳細取得前から線を表示する。
			for (let i=0; i<previews.length; i+=8) groups.push({preview:true,
				series:previews.slice(i,i+8).flatMap(g => g.series), contexts:previews.slice(i,i+8).flatMap(g => g.contexts)});
		}
		for (const tagKey of ordered) {
			const viewport = this._viewportFor(tagKey);
			if (!viewport) continue;
			const following = this._isFollowing(tagKey, viewport);
			// 追従中に限る取得(Auto Reload)は追従中のgraphだけを見る。全graphの取り直しが残っていれば全graphを見る。
			if (followOnly && refreshScope !== "all" && !following) continue;
			// 古さの判定は、取り直しの指示の範囲に入るgraphだけに掛ける。範囲の外は通常の取得と同じ判定にする。
			const refreshTag = refreshScope === "all" || (refreshScope === "follow" && following);
			const target = this._windowFor(viewport, this._stepBucketWidth(tagKey, viewport));
			const runIds = this.selectedRuns.filter(runId => this.cache.getTag(runId, tagKey));
			if (eligibleRunIds && !runIds.some(runId => eligibleRunIds.has(runId))) continue;
			if (!runIds.some(runId => this.cache.needsFetch(runId, tagKey, target, viewport,
					{force, refresh: refreshTag}))) continue;
			const maxPoints = 3 * (Math.floor(target.toStep / target.stepBucketWidth)
					- Math.floor(target.fromStep / target.stepBucketWidth) + 1);
			groups.push({
				background: !nearby.has(tagKey),
				series: runIds.map(runId => ({runId, tagKey, ...target, maxPoints})),
				contexts: runIds.map(runId => ({runId, tagKey,
					generation: this.cache.getRun(runId).generation,
					...tagVersion(this.cache.getTag(runId, tagKey))}))
			});
		}
		if (!groups.length) {
			// 取り直すwindowが無ければ、Reloadの取り直しはここで済んでいる。
			if (settlesRefresh) this.pendingRefreshScope = null;
			this.ui.setLoadingSpinner(false);
			return;
		}

		this.ui.setLoadingSpinner(true);
		try {
			// 全tagを共有予算へ詰め込まず、graphごとに順次照会する。
			for (const group of groups) {
				if (!current()) return;
				// 先読みは残容量内だけ。画面内の要求は優先し、容量超過時は遠いLRUを解放する。
				if (group.background && !this.screenshotModeEnabled) {
					const needed = group.series.reduce((sum, series) => sum + series.maxPoints*28 + 1024, 0);
					if (this.cache.detailBytes() + needed > DETAIL_CACHE_BYTES) break;
				}
				const payload = await this.fetcher.fetchMetrics(group.series);
				if (!current()) return;
				const bySeries = new Map((payload.data ?? []).map(result => [`${result.runId}\u0000${result.tagKey}`, result]));
				const results = group.series.map(series => bySeries.get(`${series.runId}\u0000${series.tagKey}`));
				const valid = group.contexts.every((expected, index) => {
					const result = results[index], series = group.series[index];
					return result && result.tagKey === expected.tagKey
						&& this.selectedRuns.includes(expected.runId) && this.activeTags.has(expected.tagKey)
						&& this.cache.getRun(expected.runId)?.generation === expected.generation
						&& result.generation === expected.generation
						&& (result.availability !== "ok" || result.stepBucketWidth === series.stepBucketWidth);
				});
				if (!valid) continue;
				this.cache.replaceGraph(results, group.contexts, group.preview);
				this._renderCurrent();
			}
			if (current()) {
				if (settlesRefresh) this.pendingRefreshScope = null;
				this._setUpdateFailure("metrics", null);
			}
		} catch (error) {
			if (current()) this._setUpdateFailure("metrics", error);
			throw error;
		} finally {
			if (current()) this.ui.setLoadingSpinner(false);
		}
	}

	_previewTarget(tagKey) {
		const stats = this.selectedRuns.map(id => this.cache.getTag(id, tagKey)?.stats).filter(Boolean);
		if (!stats.length) return null;
		const from = Math.min(...stats.map(s => Number(s.minStep)));
		const to = Math.max(...stats.map(s => Number(s.maxStep)));
		const stepBucketWidth = Math.max(1, Math.ceil((to - from + 1) / PREVIEW_BINS));
		return {fromStep:clampSafeStep(Math.floor(from / stepBucketWidth) * stepBucketWidth),
			toStep:clampSafeStep((Math.floor(to / stepBucketWidth)+1)*stepBucketWidth-1), stepBucketWidth};
	}

	_stepBucketWidth(tagKey, viewport) {
		const block = [...document.querySelectorAll("#main-area > .graph-block")]
				.find(block => block.dataset.tagKey === tagKey);
		const pixels = block?.getBoundingClientRect().width ?? document.getElementById("main-area").clientWidth;
		const targetBins = Math.max(256, Math.min(2000, Math.floor(pixels)));
		return Math.max(1, Math.ceil(viewport.width / targetBins));
	}

	_nearbyTags() {
		const tags = this._visibleSelectedTags();
		if (this.screenshotModeEnabled) return new Set(tags);
		const area = document.getElementById("main-area");
		const bounds = area.getBoundingClientRect();
		const blocks = [...area.querySelectorAll(":scope > .graph-block")];
		if (!blocks.length) return new Set(tags.slice(0, Math.ceil(bounds.height * 2 / this._graphPitch())));
		return new Set(blocks.filter(block => {
			const rect = block.getBoundingClientRect();
			return rect.bottom >= bounds.top - bounds.height && rect.top <= bounds.bottom + bounds.height;
		}).map(block => block.dataset.tagKey));
	}

	onGraphVisibilityChanged() {
		if (this.graphRenderFrame===null) this.graphRenderFrame=requestAnimationFrame(()=>{
			this.graphRenderFrame=null; this._renderCurrent();
		});
		clearTimeout(this.graphVisibilityTimer);
		this.graphVisibilityTimer = setTimeout(() => {
			this.requestVisibleData().catch(error => this._handleQueryError(error));
		}, VIEWPORT_DEBOUNCE_MS);
	}

	_viewportFor(tagKey) {
		const explicit = this.viewports.get(tagKey);
		if (explicit && !explicit.autorange) {
			return {
				from: explicit.from,
				to: explicit.to,
				width: Math.max(1, explicit.to - explicit.from),
				autorange: false
			};
		}
		return this._fullViewportFor(tagKey);
	}

	_fullViewportFor(tagKey) {
		let min = Infinity;
		let max = -Infinity;
		for (const runId of this.selectedRuns) {
			const stats = this.cache.getTag(runId, tagKey)?.stats;
			if (!stats) continue;
			min = Math.min(min, Number(stats.minStep));
			max = Math.max(max, Number(stats.maxStep));
		}
		if (!Number.isFinite(min) || !Number.isFinite(max)) return null;
		return { from: min, to: max, width: Math.max(1, max - min), autorange: true };
	}

	_windowFor(viewport, stepBucketWidth) {
		// prefetchを含めても表示粒度は変えない。両端を区間境界へそろえてpan時の再集約差を防ぐ。
		return {
			fromStep: clampSafeStep(Math.floor((viewport.from - viewport.width) / stepBucketWidth) * stepBucketWidth),
			toStep: clampSafeStep((Math.floor((viewport.to + viewport.width) / stepBucketWidth) + 1) * stepBucketWidth - 1),
			stepBucketWidth
		};
	}

	explicitViewport(tagKey) {
		const viewport = this.viewports.get(tagKey);
		if (!viewport || viewport.autorange) return null;
		return { range: [viewport.from, viewport.to] };
	}

	_isFollowing(tagKey, viewport = this._viewportFor(tagKey)) {
		if (!viewport) return false;
		if (viewport.autorange) return true;
		let latest = -Infinity;
		for (const runId of this.selectedRuns) {
			const tag = this.cache.getTag(runId, tagKey);
			if (tag?.stats) latest = Math.max(latest, Number(tag.stats.maxStep));
		}
		return Number.isFinite(latest)
				&& Math.abs(latest - viewport.to) <= viewport.width * 0.05;
	}

	_visibleTagKeys() {
		const tags = new Set();
		for (const runId of this.selectedRuns) {
			for (const tagKey of this.cache.getTagKeys(runId)) tags.add(tagKey);
		}
		return tags;
	}

	_visibleSelectedTags() {
		const visible = this._visibleTagKeys();
		return [...this.activeTags].filter(tag => visible.has(tag)).sort();
	}

	_activateNewVisibleTags() {
		let changed = false;
		for (const tagKey of this._visibleTagKeys()) {
			if (!this.knownTags.has(tagKey)) {
				this.knownTags.add(tagKey);
				this.activeTags.add(tagKey);
				changed = true;
			}
		}
		if (changed) this._saveSets();
	}

	issueForTag(tagKey) {
		const issues = [];
		for (const runId of this.selectedRuns) {
			const run = this.cache.getRun(runId);
			if (run?.ingest?.error) {
				issues.push(`${runId}: ${run.ingest.error.code}: ${run.ingest.error.message}`);
			}
			const tag = this.cache.getTag(runId, tagKey);
			if (tag?.error) issues.push(`${runId}: ${tag.error.code}: ${tag.error.message}`);
			for (const issue of this.cache.getWindow(runId, tagKey)?.issues ?? []) {
				issues.push(`${runId}: ${issue.code}: ${issue.message}`);
			}
		}
		return issues.length ? issues.join("\n") : null;
	}

	isLegendSeriesHidden(tagKey, runId) {
		return this.hiddenLegendSeries.get(tagKey)?.has(runId) ?? false;
	}

	setLegendSeriesHidden(tagKey, runId, hidden) {
		if (!hidden) {
			const runIds = this.hiddenLegendSeries.get(tagKey);
			runIds?.delete(runId);
			if (runIds?.size === 0) this.hiddenLegendSeries.delete(tagKey);
			return;
		}
		let runIds = this.hiddenLegendSeries.get(tagKey);
		if (!runIds) {
			runIds = new Set();
			this.hiddenLegendSeries.set(tagKey, runIds);
		}
		runIds.add(runId);
	}

	pruneLegendVisibility(runIds, tagKeys) {
		const selectedRuns = new Set(runIds);
		const selectedTags = new Set(tagKeys);
		for (const [tagKey, hiddenRuns] of this.hiddenLegendSeries) {
			if (!selectedTags.has(tagKey)) {
				this.hiddenLegendSeries.delete(tagKey);
				continue;
			}
			for (const runId of hiddenRuns) {
				if (!selectedRuns.has(runId)) hiddenRuns.delete(runId);
			}
			if (hiddenRuns.size === 0) this.hiddenLegendSeries.delete(tagKey);
		}
	}

	plotDragMode(tagKey) {
		return this.plotDragModes.get(tagKey);
	}

	setPlotDragMode(tagKey, dragMode) {
		this.plotDragModes.set(tagKey, dragMode);
	}

	prunePlotDragModes(tagKeys) {
		const selectedTags = new Set(tagKeys);
		for (const tagKey of this.plotDragModes.keys()) {
			if (!selectedTags.has(tagKey)) this.plotDragModes.delete(tagKey);
		}
	}

	manualYRange(tagKey) {
		const range = this.manualYRanges.get(tagKey);
		return Array.isArray(range) ? range.slice() : null;
	}

	setManualYRange(tagKey, range) {
		if (!Array.isArray(range)) {
			this.manualYRanges.delete(tagKey);
			return;
		}
		this.manualYRanges.set(tagKey, range.slice());
	}

	pruneManualYRanges(tagKeys) {
		const selectedTags = new Set(tagKeys);
		for (const tagKey of this.manualYRanges.keys()) {
			if (!selectedTags.has(tagKey)) this.manualYRanges.delete(tagKey);
		}
	}

	async onResetView() {
		this.hiddenLegendSeries.clear();
		this.manualYRanges.clear();
		for (const tagKey of this._visibleSelectedTags()) {
			this.viewports.set(tagKey, { autorange: true });
		}
		this._bumpQueryRevision();
		clearTimeout(this.viewportDebounceTimer);
		await this.plotly.resetView();
		this.tagInfo.refresh();
		await this.requestVisibleData();
	}

	// スクリーンショットモードでは #main-area の overflow が visible になり、
	// スクロールはドキュメント側で起きる。
	scrollElement() {
		return this.screenshotModeEnabled
				? (document.scrollingElement ?? document.documentElement)
				: document.getElementById("main-area");
	}

	_scrollViewportTop() {
		const scroller = this.scrollElement();
		return scroller === document.documentElement || scroller === document.body
				? 0
				: scroller.getBoundingClientRect().top;
	}

	// スクロール主体が入れ替わっても、graphの並びは同じでpixel座標だけがずれる。
	// 先頭に見えているgraph blockとそのはみ出し量で覚え、blockを基準に戻す。
	_captureScrollAnchor() {
		const anchor = { tagKey: null, offset: 0, scrollTop: this.scrollElement().scrollTop };
		const viewportTop = this._scrollViewportTop();
		for (const block of document.querySelectorAll("#main-area .graph-block")) {
			const rectangle = block.getBoundingClientRect();
			if (rectangle.bottom <= viewportTop) continue;
			anchor.tagKey = block.dataset.tagKey;
			anchor.offset = rectangle.top - viewportTop;
			break;
		}
		return anchor;
	}

	_restoreScrollAnchor(anchor) {
		const scroller = this.scrollElement();
		const block = [...document.querySelectorAll("#main-area .graph-block")]
				.find(candidate => candidate.dataset.tagKey === anchor.tagKey);
		// 基準にしたtagが消えたときだけ、同じスクローラの続きとしてpixelで戻す。
		if (!block) {
			scroller.scrollTop = anchor.scrollTop;
			return;
		}
		const viewportTop = this._scrollViewportTop();
		// 位置が変わっていない場合は代入せず、進行中のスムーズスクロールを妨げない。
		const delta = block.getBoundingClientRect().top - viewportTop - anchor.offset;
		if (delta !== 0) scroller.scrollTop += delta;
	}

	_renderCurrent() {
		if (this.mainTabs.isConfig()) return;
		const anchor = this._captureScrollAnchor();
		const nearby = this._nearbyTags();
		this.cache.retainWindows(new Set(this.selectedRuns), new Set(this._visibleSelectedTags()), nearby);
		this.plotly.renderBySelection(
				"#main-area",
				this.selectedRuns.slice(),
				this._visibleSelectedTags(),
				this.cache, nearby);
		this._restoreScrollAnchor(anchor);
		this._syncGraphScrollLockUi();
		this.tagInfo.refresh();
	}

	_bumpQueryRevision() {
		this.queryRevision++;
		this.fetcher.abortMetrics();
	}

	_syncIngestPoller() {
		const needsPolling = this.cache.getRunIds().some(runId =>
			["pending", "converting"].includes(this.cache.getRun(runId)?.ingest?.state));
		if (needsPolling && !this.ingestPollTimer) {
			this.ingestPollTimer = setInterval(() => this._pollIngest(), INGEST_POLL_INTERVAL_MS);
		} else if (!needsPolling && this.ingestPollTimer) {
			clearInterval(this.ingestPollTimer);
			this.ingestPollTimer = null;
		}
	}

	async _pollIngest() {
		if (this.polling || this.screenshotModeEnabled) return;
		this.polling = true;
		const metadataRevision = this.metadataRevision;
		try {
			const payload = await this.fetcher.fetchIngestProgress();
			if (metadataRevision !== this.metadataRevision) return;
			this._setUpdateFailure("metadata", null);
			const runs = Array.isArray(payload?.runs) ? payload.runs : [];
			// 進みだけを手元のmetadataへ写し、行の表示と情報パネルを同じ値にそろえる。
			this.cache.updateIngest(runs);
			const needsPolling = this.ui.updateRunProgress(runs);
			this.runInfo.refresh();
			this.tagInfo.refresh();
			if (!needsPolling && this.ingestPollTimer) {
				clearInterval(this.ingestPollTimer);
				this.ingestPollTimer = null;
			}
		} catch (error) {
			if (metadataRevision === this.metadataRevision) {
				this._setUpdateFailure("metadata", error);
			}
			this._handleQueryError(error);
		} finally {
			this.polling = false;
		}
	}

	onToggleGraphScrollLock() {
		this.graphScrollLockEnabled = !this.graphScrollLockEnabled;
		localStorage.setItem(
				STORAGE_KEY_GRAPH_SCROLL_LOCK,
				this.graphScrollLockEnabled ? "true" : "false");
		this._syncGraphScrollLockUi();
	}

	graphScrollLockActive() {
		return this.graphScrollLockEnabled || this.screenshotModeEnabled;
	}

	_syncGraphScrollLockUi() {
		document.body.classList.toggle("graph-scroll-locked", this.graphScrollLockActive());
		setToggleState(
				document.getElementById("btn-graph-scroll-lock"),
				this.graphScrollLockEnabled);
		if (!this.mainTabs.isConfig()) this.plotly.applyGraphScrollLock(this.graphScrollLockActive());
	}

	onToggleAutoReload() {
		this.autoReloadEnabled = !this.autoReloadEnabled;
		setToggleState(document.getElementById("btn-auto-reload"), this.autoReloadEnabled);
		if (this.autoReloadEnabled) {
			this.autoReloadTimer = setInterval(async () => {
				try {
					// 手動切替と重なった周期は、切替側が新しいRunを取得する。
					if (!await this._refreshWorkspaceList()) return;
					await this.refreshMetadata({ requestData: false });
					await this.requestVisibleData({ refresh: true, followOnly: true });
				} catch (error) {
					this._handleQueryError(error);
				}
			}, AUTO_RELOAD_INTERVAL_MS);
		} else {
			clearInterval(this.autoReloadTimer);
			this.autoReloadTimer = null;
		}
	}

	async onReload() {
		try {
			// 手動切替が優先されたときは、切替前のRunを再取得しない。
			if (!await this._refreshWorkspaceList()) return;
			await this.refreshMetadata({ requestData: false });
			// metadataが取れたら初期化は済んでいる。初期化の失敗のあとや、初期化の取得が打ち切られたあとでも通常へ戻す。
			if (this.mode !== Mode.NORMAL) this.setMode(Mode.NORMAL);
			// 取得後にtagが変わったgraphだけを取り直す。変化が無ければmetrics.jsonは送らない。
			this.configTable.sync({ reload: true });
			await this.requestVisibleData({ refresh: true });
		} catch (error) {
			// 重いReloadの最中のスクロールなどで、後から来た取得に打ち切られたのは失敗ではない。
			// 取り直しの指示はpendingRefreshScopeに残り、打ち切った側の取得が続きを行う。
			if (isCancelledRequestError(error)) return;
			this._handleQueryError(error);
			Toast.show("Reload failed.");
		}
	}

	// スクリーンショットモードは初期化の段階と独立に切り替える。初期化中も切り替えられ、初期化の完了はモードを変えない。
	// 初期化の失敗中は、復帰の入口であるside panelのReloadを隠さないよう入るのだけを止め、抜けるのは許す。
	onToggleScreenshot() {
		if (this.mode === Mode.ERROR && !this.screenshotModeEnabled) return;
		const anchor = this._captureScrollAnchor();
		this.screenshotModeEnabled = !this.screenshotModeEnabled;
		const enabled = this.screenshotModeEnabled;
		document.body.classList.toggle("screenshot-mode", enabled);
		document.documentElement.classList.toggle("screenshot-mode", enabled);
		// 左パネルが隠れるので、Run行に結び付いた情報パネルも閉じる。
		this.runInfo.hide();
		this.tagInfo.hide();
		this._syncGraphScrollLockUi();
		document.getElementById("btn-screenshot-toggle").textContent = enabled ? "➡" : "⬅";
		const header = document.getElementById("screenshot-header");
		header.textContent = this.selectedRuns.length === 1
				? `Metrics Viewer — ${this.selectedRuns[0]}`
				: "Metrics Viewer";
		header.style.display = enabled ? "block" : "none";
		this._restoreScrollAnchor(anchor);
		this._renderCurrent();
		this.requestVisibleData().catch(error => this._handleQueryError(error));
		setTimeout(() => this.plotly.resizeAll(), 300);
	}

	_loadState() {
		// 名前だけを復元し、タグ選択は従来のactiveTagsから独立に戻す。
		try {
			const stored = localStorage.getItem(STORAGE_KEY_TAG_SET);
			if (stored !== null) {
				const name = JSON.parse(stored);
				if (typeof name !== "string" || name !== normalizeTagSetName(name)) throw new Error("expected a tag set name JSON string");
				this.selectedTagSet = name;
			}
		} catch (error) {
			console.warn(`Failed to load ${STORAGE_KEY_TAG_SET}`, error);
			this.selectTagSet(null);
		}
		// 選択中のセットの変更はactiveTagsから戻すので、同じ名前の分は持たない。
		this.tagSetDrafts = this._loadTagSetDrafts();
		if (this.tagSetDrafts.delete(this.selectedTagSet)) this._saveTagSetDrafts();
		this.activeTags = this._loadSet(STORAGE_KEY_TAGS);
		this.knownTags = this._loadSet(STORAGE_KEY_KNOWN_TAGS);
		this.logScaleTags = this._loadSet(STORAGE_KEY_LOG_SCALE_TAGS);
		this.percentileBoundsByTag = this._loadPercentileBounds();
		for (const key of DISCARDED_STORAGE_KEYS) localStorage.removeItem(key);
		this.graphScrollLockEnabled =
				localStorage.getItem(STORAGE_KEY_GRAPH_SCROLL_LOCK) === "true";
		// 既定ONなので、明示的に "false" が入っているときだけOFFとして読む。
		this.autoRecolorEnabled = localStorage.getItem(STORAGE_KEY_AUTO_RECOLOR) !== "false";
		const storedMode = localStorage.getItem(STORAGE_KEY_LOD_MODE);
		if (Object.values(LodDisplayMode).includes(storedMode)) this.lodDisplayMode = storedMode;
		this.showSelectedTagsOnly = localStorage.getItem(STORAGE_KEY_TAGS_SELECTED_ONLY) === "true";
		this.graphHeight = this._loadGraphHeight();
	}

	// 保存形式は整数の文字列(px)。整数でない値、範囲の外の値、刻みに乗らない値は警告して既定へ戻す。
	_loadGraphHeight() {
		const stored = localStorage.getItem(STORAGE_KEY_GRAPH_HEIGHT);
		if (stored === null) return GRAPH_HEIGHT_DEFAULT_PX;
		const height = Number(stored);
		if (!/^\d+$/.test(stored) || !isValidGraphHeight(height)) {
			console.warn(`Failed to load ${STORAGE_KEY_GRAPH_HEIGHT}: expected an integer`
					+ ` from ${GRAPH_HEIGHT_MIN_PX} to ${GRAPH_HEIGHT_MAX_PX} in steps of ${GRAPH_HEIGHT_STEP_PX},`
					+ ` got ${JSON.stringify(stored)}`);
			return GRAPH_HEIGHT_DEFAULT_PX;
		}
		return height;
	}

	_loadSet(key) {
		try {
			const stored = localStorage.getItem(key);
			if (!stored) return new Set();
			const values = JSON.parse(stored);
			if (!Array.isArray(values) || values.some(value => typeof value !== "string")) {
				throw new Error("expected a JSON string array");
			}
			return new Set(values);
		} catch (error) {
			console.warn(`Failed to load ${key}`, error);
			return new Set();
		}
	}

	// 保存形式は {"<tagKey>": [lower, upper], ...}。段に無い値が1つでもあれば全体を捨てる。
	_loadPercentileBounds() {
		const key = STORAGE_KEY_PERCENTILE_BOUNDS;
		try {
			const stored = localStorage.getItem(key);
			if (!stored) return new Map();
			const entries = JSON.parse(stored);
			if (entries === null || typeof entries !== "object" || Array.isArray(entries)) {
				throw new Error("expected a JSON object");
			}
			const boundsByTag = new Map();
			for (const [tagKey, value] of Object.entries(entries)) {
				const [lower, upper] = Array.isArray(value) && value.length === 2 ? value : [];
				if (!LOWER_PERCENTILE_STEPS.includes(lower) || !UPPER_PERCENTILE_STEPS.includes(upper)) {
					throw new Error(`unexpected percentile bounds for tag ${tagKey}`);
				}
				const bounds = { lower, upper };
				if (!isUnboundedPercentile(bounds)) boundsByTag.set(tagKey, bounds);
			}
			return boundsByTag;
		} catch (error) {
			console.warn(`Failed to load ${key}`, error);
			return new Map();
		}
	}

	// 保存形式は {"<タグセット名>": [tag, ...], ...}。不正な項目が1つでもあれば全体を捨てる。
	_loadTagSetDrafts() {
		const key = STORAGE_KEY_TAG_SET_DRAFTS;
		try {
			const stored = localStorage.getItem(key);
			if (!stored) return new Map();
			const entries = JSON.parse(stored);
			if (entries === null || typeof entries !== "object" || Array.isArray(entries)) {
				throw new Error("expected a JSON object");
			}
			const drafts = new Map();
			for (const [name, tags] of Object.entries(entries)) {
				if (name !== normalizeTagSetName(name)) throw new Error(`unexpected tag set name ${name}`);
				if (!Array.isArray(tags) || tags.some(tag => typeof tag !== "string")) {
					throw new Error(`expected a JSON string array for tag set ${name}`);
				}
				drafts.set(name, [...new Set(tags)]);
			}
			return drafts;
		} catch (error) {
			console.warn(`Failed to load ${key}`, error);
			localStorage.removeItem(key);
			return new Map();
		}
	}

	_saveTagSetDrafts() {
		if (this.tagSetDrafts.size === 0) {
			localStorage.removeItem(STORAGE_KEY_TAG_SET_DRAFTS);
			return;
		}
		const names = [...this.tagSetDrafts.keys()].sort();
		localStorage.setItem(
				STORAGE_KEY_TAG_SET_DRAFTS,
				JSON.stringify(Object.fromEntries(names.map(name => [name, [...this.tagSetDrafts.get(name)].sort()]))));
	}

	_saveSets() {
		localStorage.setItem(STORAGE_KEY_TAGS, JSON.stringify([...this.activeTags]));
		localStorage.setItem(STORAGE_KEY_KNOWN_TAGS, JSON.stringify([...this.knownTags]));
	}

	_saveGraphDisplaySets() {
		localStorage.setItem(
				STORAGE_KEY_LOG_SCALE_TAGS,
				JSON.stringify([...this.logScaleTags].sort()));
		const percentileTagKeys = [...this.percentileBoundsByTag.keys()].sort();
		localStorage.setItem(
				STORAGE_KEY_PERCENTILE_BOUNDS,
				JSON.stringify(Object.fromEntries(percentileTagKeys.map(tagKey => {
					const bounds = this.percentileBoundsByTag.get(tagKey);
					return [tagKey, [bounds.lower, bounds.upper]];
				}))));
	}

	_setUpdateFailure(kind, error) {
		if (isCancelledRequestError(error)) return;
		this.updateFailures[kind] = error ? (error.message ?? String(error)) : null;
		this.ui.renderUpdateStatus(this.updateFailures);
	}

	_handleQueryError(error) {
		if (isCancelledRequestError(error)) return;
		console.error(error);
	}
}

let app = null;
window.addEventListener("load", () => {
	app = new MetricsViewerClientApp();
	app.init();
});
