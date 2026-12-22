package dev.pocketvision.core

/** Fixed-size rolling window with p50/p95, allocation-free after construction. */
class RollingStats(private val capacity: Int = 120) {
    private val values = FloatArray(capacity)
    private val sorted = FloatArray(capacity)
    private var count = 0
    private var head = 0

    fun add(v: Float) {
        values[head] = v
        head = (head + 1) % capacity
        if (count < capacity) count++
    }

    val size: Int get() = count

    fun percentile(p: Float): Float {
        if (count == 0) return Float.NaN
        System.arraycopy(values, 0, sorted, 0, count)
        java.util.Arrays.sort(sorted, 0, count)
        val pos = p * (count - 1)
        val lo = pos.toInt()
        val hi = minOf(lo + 1, count - 1)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
    }

    fun mean(): Float {
        if (count == 0) return Float.NaN
        var s = 0f
        for (i in 0 until count) s += values[i]
        return s / count
    }
}

/** Frames per second from frame timestamps (ms) over a sliding window. */
class FpsMeter(private val window: Int = 30) {
    private val stamps = LongArray(window)
    private var count = 0
    private var head = 0

    fun tick(nowMs: Long) {
        stamps[head] = nowMs
        head = (head + 1) % window
        if (count < window) count++
    }

    fun fps(): Float {
        if (count < 2) return 0f
        val newest = stamps[(head - 1 + window) % window]
        val oldest = stamps[(head - count + window) % window]
        val span = newest - oldest
        return if (span <= 0) 0f else (count - 1) * 1000f / span
    }
}
