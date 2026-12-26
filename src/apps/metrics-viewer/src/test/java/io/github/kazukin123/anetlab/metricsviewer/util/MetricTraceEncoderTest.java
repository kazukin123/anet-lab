package io.github.kazukin123.anetlab.metricsviewer.util;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;
import java.util.List;

import org.junit.jupiter.api.Test;

class MetricTraceEncoderTest {

	@Test
	void encodesTheLastValueInASecondLittleEndianChunk() {
		double[] steps = new double[250_001];
		float[] values = new float[250_001];
		steps[249_999] = 17.25;
		steps[250_000] = 35.5;
		values[249_999] = -2.25f;
		values[250_000] = 1.5f;

		List<String> stepChunks = MetricTraceEncoder.encodeDoubleArray(steps);
		List<String> valueChunks = MetricTraceEncoder.encodeFloatArray(values);
		assertEquals(2, stepChunks.size());
		assertEquals(2, valueChunks.size());
		ByteBuffer stepFirst = decode(stepChunks.get(0));
		ByteBuffer valueFirst = decode(valueChunks.get(0));
		ByteBuffer stepLast = decode(stepChunks.get(1));
		ByteBuffer valueLast = decode(valueChunks.get(1));
		assertEquals(250_000 * Double.BYTES, stepFirst.remaining());
		assertEquals(250_000 * Float.BYTES, valueFirst.remaining());
		assertEquals(Double.BYTES, stepLast.remaining());
		assertEquals(Float.BYTES, valueLast.remaining());
		assertEquals(17.25, stepFirst.getDouble(249_999 * Double.BYTES));
		assertEquals(-2.25f, valueFirst.getFloat(249_999 * Float.BYTES));
		assertEquals(35.5, stepLast.getDouble());
		assertEquals(1.5f, valueLast.getFloat());
	}

	private static ByteBuffer decode(String text) {
		return ByteBuffer.wrap(Base64.getDecoder().decode(text)).order(ByteOrder.LITTLE_ENDIAN);
	}
}
