package io.github.kazukin123.anetlab.metricsviewer.view;

import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.GENERATION;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.RUN_IDS;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.TAG_A;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.TAG_B;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.TAG_KEY;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.legendStateLodMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.legendStateMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.legendStateRunsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.lodMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.metricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.mixedSampleCountMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.mixedSampleCountRunsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.rawSeriesJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.runJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.runJsonWithGeneration;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.runsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.singleBucketLodMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.singleSampleMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.singleSampleRunsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.statsWarningMetricsJson;
import static io.github.kazukin123.anetlab.metricsviewer.view.MetricsViewerPlaywrightTestData.statsWarningRunsJson;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;

import com.fasterxml.jackson.databind.JsonNode;
import com.microsoft.playwright.Page;
import com.microsoft.playwright.options.WaitUntilState;

@SpringBootTest(
		webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
		properties = "metricsviewer.workspaces-dir=target/playwright-test-empty-workspaces")
class MetricsPlotPlaywrightTest extends MetricsViewerPlaywrightTestSupport {

	@Test
	void base64ChunksAreConcatenatedInOrderForStepsAndValues() {
		page.navigate(baseUrl);
		for (String type : List.of("Float64", "Float32")) {
			final Object decoded = page.evaluate("""
					type => {
						const arrayType = type === 'Float64' ? Float64Array : Float32Array;
						const encode = xs => btoa(String.fromCharCode(...new Uint8Array(new arrayType(xs).buffer)));
						const chunks = [encode([1.25, -2.5]), encode([4.75])];
						const result = type === 'Float64' ? base64ToFloat64Array(chunks) : base64ToFloat32Array(chunks);
						return Array.from(result);
					}
					""", type);
			assertEquals(List.of(1.25, -2.5, 4.75), decoded);
		}
	}

	@Test
	void paletteColorsRenderForRunChipsAndInitialTrace() throws Exception {
		page.route("**/api/runs.json", route -> fulfillJson(route, runsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, metricsJson()));

		page.navigate(baseUrl + "/?paletteTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		page.waitForFunction("document.querySelectorAll('#run-list .run-color').length === 11",
				null, new Page.WaitForFunctionOptions().setTimeout(30000));
		page.waitForFunction("document.querySelectorAll('.js-plotly-plot path.js-line').length > 0",
				null, new Page.WaitForFunctionOptions().setTimeout(30000));

		final List<Map<String, String>> chips = readRunChips(page);
		assertEquals(RUN_IDS.size(), chips.size());
		assertTrue(chips.stream().allMatch(chip -> chip.get("color").startsWith("rgb(")));

		final String selectedRunId = readActiveRunIds(page).get(0);
		// 未選択Runは基本色を先着順に持つので互いに異なる。選択中Runは新しく選んだRunとして
		// palette先頭の色を取り直すため、未選択Runと同じ色になってよい。
		assertEquals(RUN_IDS.size() - 1, chips.stream()
				.filter(chip -> !selectedRunId.equals(chip.get("runId")))
				.map(chip -> chip.get("color"))
				.distinct()
				.count());
		final String selectedChipColor = chips.stream()
				.filter(chip -> selectedRunId.equals(chip.get("runId")))
				.findFirst()
				.orElseThrow()
				.get("color");
		assertEquals(selectedChipColor, readTraceColor(page, selectedRunId));
	}

	@Test
	void plotWidthDoesNotCreateHorizontalMainAreaOverflow() throws Exception {
		page.route("**/api/runs.json", route -> fulfillJson(route, runsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, metricsJson()));

		page.navigate(baseUrl + "/?horizontalOverflowTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		page.waitForFunction("document.querySelector('.js-plotly-plot .main-svg') !== null",
				null, new Page.WaitForFunctionOptions().setTimeout(30000));

		@SuppressWarnings("unchecked")
		final Map<String, Number> widths = (Map<String, Number>) page.evaluate("""
				() => {
					const main = document.getElementById('main-area');
					const graph = document.querySelector('.graph-block');
					const svg = document.querySelector('.js-plotly-plot .main-svg');
					if (!main || !graph || !svg) throw new Error('graph layout not ready');
					return {
						mainClient: main.clientWidth,
						mainScroll: main.scrollWidth,
						graphWidth: graph.getBoundingClientRect().width,
						svgWidth: svg.getBoundingClientRect().width
					};
				}
				""");
		assertTrue(
				widths.get("mainScroll").doubleValue()
						<= widths.get("mainClient").doubleValue(),
				"Plotly must not create horizontal main-area overflow: " + widths);
		assertTrue(
				widths.get("svgWidth").doubleValue()
						<= widths.get("graphWidth").doubleValue() + 1.0,
				"Plotly SVG must fit its graph block: " + widths);
	}

	@Test
	void lodDisplayModesReuseOneProjectionAndPersistTheSelection() {
		final AtomicInteger metricsRequests = new AtomicInteger();
		page.route("**/api/runs.json", route -> fulfillJson(
				route,
				"{\"runs\":[" + runJson("run_lod_ui", 31, TAG_KEY) + "]}"));
		page.route("**/api/metrics.json", route -> {
			metricsRequests.incrementAndGet();
			fulfillJson(route, lodMetricsJson());
		});
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?lodModeTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		page.waitForFunction("""
				() => {
					const plot = document.querySelector('.js-plotly-plot');
					return plot?.data?.length === 1
						&& JSON.stringify(Array.from(plot.data[0].x))
							=== JSON.stringify([2,8,15,18,25,31]);
				}
				""");
		assertEquals(1, metricsRequests.get());

		page.selectOption("#lod-display-mode", "Mean");
		page.waitForFunction("""
				() => {
					const plot = document.querySelector('.js-plotly-plot');
					return plot?.data?.length === 1
						&& JSON.stringify(Array.from(plot.data[0].y))
							=== JSON.stringify([3,4]);
				}
				""");
		assertEquals(1, metricsRequests.get());

		page.selectOption("#lod-display-mode", "Band");
		page.waitForFunction("""
				() => {
					const plot = document.querySelector('.js-plotly-plot');
					return plot?.data?.length === 3
						&& plot.data[1].fill === 'tonexty'
						&& plot.data[1].fillcolor.endsWith(',0.28)');
				}
				""");
		assertEquals(1, metricsRequests.get());

		page.reload(new Page.ReloadOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		page.waitForFunction("document.querySelector('#lod-display-mode')?.value === 'Band'");
		page.waitForFunction("document.querySelector('.js-plotly-plot')?.data?.length === 3");
		assertEquals(2, metricsRequests.get());
	}

	@Test
	void singleSampleSeriesIsDrawnAsAMarkerInTheRunColor() {
		page.route("**/api/runs.json", route -> fulfillJson(route, singleSampleRunsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, singleSampleMetricsJson()));
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?singleSampleTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForDrawnMarkers(page, 1);

		// 背景に紛れず、どのRunの点か読めること。
		final String markerColor = (String) page.evaluate(
				"getComputedStyle(document.querySelector('.scatterlayer path.point')).fill");
		assertEquals(readRunChips(page).get(0).get("color"), markerColor);
	}

	@Test
	void singleBucketProjectionStaysVisibleInEveryLodDisplayMode() {
		page.route("**/api/runs.json", route -> fulfillJson(route, singleSampleRunsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, singleBucketLodMetricsJson()));
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?singleBucketTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForDrawnMarkers(page, 1);

		page.selectOption("#lod-display-mode", "Mean");
		page.waitForFunction("document.querySelector('.js-plotly-plot')?.data?.[0]?.meta?.role === 'mean'");
		waitForDrawnMarkers(page, 1);

		// Bandはmin/max/meanの3 traceに分かれる。幅の無いbandは塗れないので点で残す。
		page.selectOption("#lod-display-mode", "Band");
		page.waitForFunction("document.querySelector('.js-plotly-plot')?.data?.length === 3");
		waitForDrawnMarkers(page, 3);
	}

	@Test
	void multiRunGraphDrawsMarkersOnlyForTheSingleSampleRun() {
		page.route("**/api/runs.json", route -> fulfillJson(route, mixedSampleCountRunsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, mixedSampleCountMetricsJson()));
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?mixedSampleCountTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		// Select AllのhandlerはRun一覧を描くときに結び付くので、一覧が出てから押す。
		waitForRunRows(page, 2);
		page.click("#btn-select-all-runs");
		waitForDrawnMarkers(page, 1);

		page.waitForFunction("""
				() => {
					const plot = document.querySelector('.js-plotly-plot');
					const modes = new Map(Array.from(plot?.data ?? []).map(trace => [trace.meta.runId, trace.mode]));
					return modes.get('run_many') === 'lines'
						&& modes.get('run_single') === 'markers'
						&& plot.querySelectorAll('.scatterlayer path.js-line').length === 1;
				}
				""");
	}

	@Test
	void legendVisibilitySurvivesRedrawsAndResetViewShowsAllAndAutoscales() {
		final AtomicInteger metricsRequests = new AtomicInteger();
		page.route("**/api/runs.json", route -> fulfillJson(route, legendStateRunsJson()));
		page.route("**/api/metrics.json", route -> {
			metricsRequests.incrementAndGet();
			fulfillJson(route, legendStateMetricsJson());
		});
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?legendStateTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		// Select AllのhandlerはRun一覧を描くときに結び付くので、一覧が出てから押す。
		waitForRunRows(page, 2);
		page.click("#btn-select-all-runs");
		waitForGraphCount(page, 2);
		waitForSeriesTrace(page, TAG_A, "run_a", true);

		clickLegendSeries(page, TAG_A, "run_a");
		waitForSeriesTrace(page, TAG_A, "run_a", false);
		assertTrue(isSeriesVisible(page, TAG_B, "run_a"));

		final int requestsBeforeRangeResponse = metricsRequests.get();
		page.evaluate("""
				async () => {
					await Plotly.relayout(document.getElementById(graphId('tag/a')), {'xaxis.range':[0.5,1.5]});
					await app.requestVisibleData({force:true});
				}
				""");
		waitForSeriesTrace(page, TAG_A, "run_a", false);
		page.waitForCondition(() -> metricsRequests.get() > requestsBeforeRangeResponse);
		waitForSeriesTrace(page, TAG_A, "run_a", false);

		final int requestsBeforeReload = metricsRequests.get();
		page.evaluate("async () => { await app.onReload(); }");
		assertEquals(requestsBeforeReload,metricsRequests.get());
		waitForSeriesTrace(page, TAG_A, "run_a", false);

		page.evaluate("""
				() => document.getElementById(graphId('tag/a'))
					.closest('.graph-block').querySelector('.graph-log-toggle').click()
				""");
		waitForSeriesTrace(page, TAG_A, "run_a", false);
		page.selectOption("#lod-display-mode", "Mean");
		waitForSeriesTrace(page, TAG_A, "run_a", false);

		page.evaluate("""
				async () => {
					await app.refreshMetadata({requestData: false});
					await app.requestVisibleData({force: true, followOnly: true});
				}
				""");
		waitForSeriesTrace(page, TAG_A, "run_a", false);

		final int requestsBeforeAxes = metricsRequests.get();
		page.evaluate("""
				async () => Promise.all([
					Plotly.relayout(document.getElementById(graphId('tag/a')), {
						'xaxis.range': [0.5, 1.5],
						'yaxis.range': [0.5, 1.5],
						dragmode: 'pan'
					}),
					Plotly.relayout(document.getElementById(graphId('tag/b')), {
						'xaxis.range': [1, 1.5],
						'yaxis.range': [4.5, 5.5]
					})
				])
				""");
		page.evaluate("async () => { await app.requestVisibleData(); }");
		assertEquals(requestsBeforeAxes,metricsRequests.get());
		page.evaluate("""
				() => {
					const main = document.getElementById('main-area');
					main.style.flex = 'none';
					main.style.height = '400px';
					main.scrollTop = 100;
				}
				""");
		page.click("#btn-reset-view");
		waitForSeriesTrace(page, TAG_A, "run_a", true);
		assertEquals(true, page.evaluate("""
				() => ['tag/a', 'tag/b'].every(tagKey => {
					const plot = document.getElementById(graphId(tagKey));
					return app.explicitViewport(tagKey) === null
						&& plot._fullLayout.xaxis.autorange === true
						&& plot._fullLayout.yaxis.autorange === true;
				})
				"""));
		assertEquals("pan", page.evaluate("""
				() => document.getElementById(graphId('tag/a'))._fullLayout.dragmode
				"""));
		assertEquals(100, ((Number) page.evaluate(
				"() => document.getElementById('main-area').scrollTop")).intValue());

		clickLegendSeries(page, TAG_A, "run_a");
		waitForSeriesTrace(page, TAG_A, "run_a", false);
		page.evaluate("() => app.setSelectedRuns(['run_b'])");
		page.evaluate("() => app.setSelectedRuns(['run_a', 'run_b'])");
		waitForSeriesTrace(page, TAG_A, "run_a", true);

		clickLegendSeries(page, TAG_A, "run_a");
		waitForSeriesTrace(page, TAG_A, "run_a", false);
		page.evaluate("""
				() => {
					app.activeTags.delete('tag/a');
					app.onTagSelectionChanged();
					app.activeTags.add('tag/a');
					app.onTagSelectionChanged();
				}
				""");
		waitForSeriesTrace(page, TAG_A, "run_a", true);
	}

	@Test
	void bandLegendTogglesAllRunTracesAndResetViewIsHiddenInScreenshotMode() {
		page.route("**/api/runs.json", route -> fulfillJson(route, legendStateRunsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, legendStateLodMetricsJson()));
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?bandLegendStateTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		// Select AllのhandlerはRun一覧を描くときに結び付くので、一覧が出てから押す。
		waitForRunRows(page, 2);
		page.click("#btn-select-all-runs");
		page.selectOption("#lod-display-mode", "Band");
		page.waitForFunction("""
				() => document.getElementById(graphId('tag/a'))?.data?.length === 6
				""");

		clickLegendSeries(page, TAG_A, "run_a");
		page.waitForFunction("""
				() => document.getElementById(graphId('tag/a')).data
					.filter(trace => trace.meta?.runId === 'run_a')
					.every(trace => trace.visible === 'legendonly')
				""");
		page.click("#btn-graph-scroll-lock");
		waitForPlotlyDragModeFalse(page);
		page.click("#btn-reset-view");
		page.waitForFunction("""
				() => Array.from(document.querySelectorAll('.js-plotly-plot'))
					.flatMap(plot => Array.from(plot.data ?? []))
					.every(trace => trace.visible !== 'legendonly')
				""");
		assertTrue(isGraphScrollLockButtonActive(page));
		waitForPlotlyDragModeFalse(page);

		page.setViewportSize(320, 720);
		assertEquals("Reset View", page.textContent("#btn-reset-view"));
		assertEquals(true, page.evaluate("""
				() => {
					const controls = document.getElementById('floating-controls');
					const bounds = controls.getBoundingClientRect();
					const tops = Array.from(controls.children)
						.filter(child => child.getClientRects().length > 0)
						.map(child => child.getBoundingClientRect().top);
					return bounds.left >= 0
						&& bounds.right <= window.innerWidth
						&& Math.max(...tops) - Math.min(...tops) < 1;
				}
				"""));
		assertEquals(false, page.evaluate("""
				() => document.getElementById('floating-loading-spinner').getClientRects().length > 0
				"""));

		page.click("#btn-screenshot-toggle");
		assertEquals("none", page.evaluate("""
				() => getComputedStyle(document.getElementById('btn-reset-view')).display
				"""));
		// 左パネルが消えるので、Reload中の表示は普段と同じ左上に重ねたスピナーが受け持つ。
		assertEquals(true, page.evaluate("""
				() => {
					const spinner = document.getElementById('floating-loading-spinner');
					const bounds = spinner.getBoundingClientRect();
					return spinner.getClientRects().length > 0 && bounds.left <= 16 && bounds.top <= 16;
				}
				"""));
	}

	@Test
	void tagPanelCombinesTagStatsAndGraphHeaderShowsRunAndTagIssues() {
		page.route("**/api/runs.json", route -> fulfillJson(route, statsWarningRunsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, statsWarningMetricsJson()));
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?statsWarningTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		// Select AllのhandlerはRun一覧を描くときに結び付くので、一覧が出てから押す。
		waitForRunRows(page, 2);
		page.click("#btn-select-all-runs");
		waitForMultiRunGraph(page);
		page.waitForFunction("document.querySelector('.graph-warning') !== null");

		page.locator(".graph-title").hover();
		final var all = page.locator("#tag-info-panel tbody tr:last-child td");
		com.microsoft.playwright.assertions.PlaywrightAssertions.assertThat(all).hasText(
				new String[] {"4", "11", "5", "-1", "5.09902", ""});
		assertTrue(page.getAttribute(".graph-warning", "title").contains("invalid_json"));
		assertTrue(page.getAttribute(".graph-warning", "title").contains("tag_step_regression"));
		assertEquals("⚠1", page.textContent(
				"#run-list .run-row[data-run-id='run_stats_b'] .run-warning"));
		assertTrue(page.textContent("#tag-list li[data-tag-key='" + TAG_KEY + "']")
				.contains("⚠"));
	}

	@Test
	void zoomUsesTheCoarsePlotImmediatelyThenRequestsOneThreeViewportWindow() throws Exception {
		final List<String> requests = Collections.synchronizedList(new ArrayList<>());
		page.route("**/api/runs.json", route -> fulfillJson(
				route,
				"{\"runs\":[" + runJson("run_lod_ui", 31000, TAG_KEY) + "]}"));
		page.route("**/api/metrics.json", route -> {
			requests.add(route.request().postData());
			fulfillJson(route, lodMetricsJson());
		});
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?zoomRefinementTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForGraph(page);
		page.evaluate("""
				() => Plotly.relayout(
					document.querySelector('.js-plotly-plot'),
					{'xaxis.range': [8000, 12000]})
				""");
		page.waitForCondition(() -> requests.size() >= 2);

		assertTrue(requests.size() >= 2);
		final JsonNode second = new com.fasterxml.jackson.databind.ObjectMapper()
				.readTree(requests.get(1))
				.path("series")
				.get(0);
		final long width=second.path("stepBucketWidth").asLong();
		assertTrue(width>0 && width<new com.fasterxml.jackson.databind.ObjectMapper().readTree(requests.get(0)).path("series").get(0).path("stepBucketWidth").asLong());
		assertTrue(second.path("fromStep").asLong()<=4000 && second.path("fromStep").asLong()>4000-width);
		assertTrue(second.path("toStep").asLong()>=16000 && second.path("toStep").asLong()<16000+width);
	}

	@Test
	void staleGenerationResponseIsDiscardedUntilMetadataAndProjectionMatch() {
		final String nextGeneration = "00000000-0000-0000-0000-000000000002";
		final AtomicInteger runsRequests = new AtomicInteger();
		page.route("**/api/runs.json", route -> {
			final String generation = runsRequests.incrementAndGet() == 1
					? GENERATION
					: nextGeneration;
			fulfillJson(
					route,
					"{\"runs\":["
							+ runJsonWithGeneration(
									"run_generation",
									2,
									generation,
									TAG_KEY)
							+ "]}");
		});
		page.route("**/api/metrics.json", route -> fulfillJson(
				route,
				"{\"data\":["
						+ rawSeriesJson(
								"run_generation",
								TAG_KEY,
								nextGeneration,
								new double[] {0, 1, 2},
								new float[] {1, 2, 3})
						+ "]}"));
		page.route("**/api/runs/prioritize", MetricsViewerPlaywrightTestSupport::fulfillNoContent);

		page.navigate(baseUrl + "/?staleGenerationTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		page.waitForFunction("""
				() => app?.mode === 'normal'
					&& !document.getElementById('loading-spinner')?.classList.contains('active')
				""");
		assertTrue(Boolean.TRUE.equals(page.evaluate("""
				() => app.cache.getWindow('run_generation', 'palette/test') === null
					&& document.querySelector('.js-plotly-plot') === null
				""")));

		page.click("#btn-reload");
		waitForGraph(page);
		assertTrue(Boolean.TRUE.equals(page.evaluate("""
				() => app.cache.getWindow('run_generation', 'palette/test')?.generation
					=== '00000000-0000-0000-0000-000000000002'
				""")));
	}

	@Test
	void plotlyPngDownloadWorksForSlashTagKeys() {
		page.route("**/api/runs.json", route -> fulfillJson(route, runsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, metricsJson()));

		page.navigate(baseUrl + "/?plotlyPngDownloadTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForGraph(page);

		final String traceUid = readFirstTraceUid(page);
		assertTrue(traceUid.startsWith("mv_"));
		assertFalse(traceUid.contains("/"));

		final String imagePrefix = renderFirstPlotPngPrefix(page);
		assertEquals("data:image/png;base64,", imagePrefix);
	}

	@Test
	void plotlyModeBarShowsAutoscaleAndResetAxes() {
		page.route("**/api/runs.json", route -> fulfillJson(route, runsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, metricsJson()));

		page.navigate(baseUrl + "/?plotlyModeBarTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForGraph(page);

		final List<String> buttonTitles = readModeBarButtonTitles(page);
		assertTrue(buttonTitles.contains("Autoscale"));
		assertTrue(buttonTitles.contains("Reset axes"));
	}

	@Test
	void plotlyModeBarStaysAboveGraphStats() {
		page.route("**/api/runs.json", route -> fulfillJson(route, runsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, metricsJson()));

		page.navigate(baseUrl + "/?plotlyModeBarZOrderTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForGraph(page);

		final Boolean modeBarOnTop = (Boolean) page.evaluate("""
				() => {
					const header = document.querySelector('.graph-header');
					header.style.maxWidth = 'none';
					header.style.width = '100%';
					const button = document.querySelector('.modebar-btn');
					const rect = button.getBoundingClientRect();
					const hit = document.elementFromPoint(
						rect.left + rect.width / 2, rect.top + rect.height / 2);
					return Boolean(hit && hit.closest('.modebar'));
				}
				""");
		assertTrue(modeBarOnTop);
	}

	@Test
	void plotlyModeBarStaysBelowFloatingControls() {
		page.route("**/api/runs.json", route -> fulfillJson(route, runsJson()));
		page.route("**/api/metrics.json", route -> fulfillJson(route, metricsJson()));

		page.navigate(baseUrl + "/?plotlyModeBarFloatingTest=" + System.nanoTime(),
				new Page.NavigateOptions().setWaitUntil(WaitUntilState.DOMCONTENTLOADED));
		waitForGraph(page);

		final Boolean floatingControlsOnTop = (Boolean) page.evaluate("""
				() => {
					// グラフが #floating-controls の下へ潜り込む状況を再現する
					document.getElementById('main-area').style.paddingTop = '0px';
					const target = document.getElementById('btn-reset-view');
					const rect = target.getBoundingClientRect();
					const hit = document.elementFromPoint(
						rect.left + rect.width / 2, rect.top + rect.height / 2);
					return Boolean(hit && hit.closest('#floating-controls'));
				}
				""");
		assertTrue(floatingControlsOnTop);
	}
}
