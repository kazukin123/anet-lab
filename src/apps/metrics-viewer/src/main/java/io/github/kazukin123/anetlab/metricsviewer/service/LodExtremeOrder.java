package io.github.kazukin123.anetlab.metricsviewer.service;

final class LodExtremeOrder {

	private LodExtremeOrder() {
	}

	static boolean precedesMinimum(LodBucket candidate, double value, long ordinal) {
		return candidate.minValue() < value
				|| (candidate.minValue() == value && candidate.minOrdinal() < ordinal);
	}

	static boolean precedesMaximum(LodBucket candidate, double value, long ordinal) {
		return candidate.maxValue() > value
				|| (candidate.maxValue() == value && candidate.maxOrdinal() < ordinal);
	}
}
