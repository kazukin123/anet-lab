package io.github.kazukin123.anetlab.metricsviewer.service;

import io.github.kazukin123.anetlab.metricsviewer.view.model.TagStats;
import lombok.Getter;

@Getter
final class ScalarStatsAccumulator {

	private long count;
	private double mean;
	private double m2;
	private double minValue;
	private double maxValue;
	private double lastValue;

	ScalarStatsAccumulator() {
		this(0, 0, 0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 0);
	}

	ScalarStatsAccumulator(long count, double mean, double m2, double minValue, double maxValue, double lastValue) {
		this.count = count;
		this.mean = mean;
		this.m2 = m2;
		this.minValue = minValue;
		this.maxValue = maxValue;
		this.lastValue = lastValue;
	}

	void add(double value) {
		// 更新前の平均との差を取り、更新後の平均との差との積を偏差平方和に足す。
		final double delta = value - mean;
		++count;
		mean += delta / count;
		m2 += delta * (value - mean);
		minValue = Math.min(minValue, value);
		maxValue = Math.max(maxValue, value);
		lastValue = value;
	}

	TagStats toTagStats(long minStep, long maxStep) {
		final double variance = count == 0L ? 0.0 : Math.max(0.0, m2 / count);
		return TagStats.builder()
				.count(count).minStep(minStep).maxStep(maxStep)
				.minValue(minValue).maxValue(maxValue).lastValue(lastValue)
				.mean(mean).variance(variance).stdDev(Math.sqrt(variance))
				.build();
	}
}
