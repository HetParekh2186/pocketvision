package dev.pocketvision.core

import kotlin.math.max
import kotlin.math.min

enum class DistanceBand { NEAR, MEDIUM, FAR, UNKNOWN }

data class Obstacle(
    /** Metres if metric or calibrated, otherwise null. */
    val meters: Float?,
    val band: DistanceBand,
    /** Raw robust-nearest value in model units (disparity for relative models). */
    val raw: Float,
    val className: String?,
)

/**
 * Nearest obstacle in a central region of interest.
 *
 * Relative models output disparity (bigger = nearer) with an unknown scale, so metres need either
 * a metric model or a one-tap calibration (stand 1 m from a wall, tap "calibrate"): then
 * meters = scale / disparity. Without either, distance is shown as near / medium / far bands
 * (the spec's fallback). A high percentile instead of the max keeps single noisy pixels from
 * triggering warnings.
 */
class ObstacleMath(
    var metric: Boolean = false,
    var scale: Float? = null,
    private val roiFraction: Float = 0.3f,
    private val percentile: Float = 0.95f,
) {
    private var scratch = FloatArray(0)

    fun nearest(depth: FloatArray, seg: ByteArray?, width: Int, height: Int): Obstacle {
        val rw = max(1, (width * roiFraction).toInt())
        val rh = max(1, (height * roiFraction).toInt())
        val x0 = (width - rw) / 2
        val y0 = (height - rh) / 2
        if (scratch.size < rw * rh) scratch = FloatArray(rw * rh)
        var n = 0
        val counts = IntArray(Classes.COUNT)
        for (y in y0 until y0 + rh) {
            for (x in x0 until x0 + rw) {
                val i = y * width + x
                val cls = seg?.get(i)?.toInt()?.and(0xFF) ?: Classes.WALL
                if (cls < Classes.COUNT && !Classes.isObstacle(cls)) continue
                if (cls < Classes.COUNT) counts[cls]++
                val v = depth[i]
                if (v.isFinite() && v > 0f) scratch[n++] = v
            }
        }
        if (n == 0) return Obstacle(null, DistanceBand.UNKNOWN, 0f, null)
        // Metric depth: nearest = low percentile. Disparity: nearest = high percentile.
        val q = if (metric) 1f - percentile else percentile
        val raw = quickSelect(scratch, n, ((n - 1) * q).toInt())
        val meters = when {
            metric -> raw
            scale != null -> scale!! / raw
            else -> null
        }
        val top = counts.indices.maxByOrNull { counts[it] }?.takeIf { counts[it] > 0 }
        return Obstacle(meters, band(meters, raw), raw, top?.let { Classes.NAMES[it] })
    }

    /** Calibrate a relative model: the current nearest obstacle is `knownMeters` away. */
    fun calibrate(current: Obstacle, knownMeters: Float = 1f) {
        if (!metric && current.raw > 0f) scale = current.raw * knownMeters
    }

    private var refDisparity = 0f

    private fun band(meters: Float?, raw: Float): DistanceBand {
        if (meters != null) {
            return when {
                meters < NEAR_M -> DistanceBand.NEAR
                meters < MEDIUM_M -> DistanceBand.MEDIUM
                else -> DistanceBand.FAR
            }
        }
        // Uncalibrated: compare to a slowly-updated scene reference (EMA of the robust nearest value).
        refDisparity = if (refDisparity == 0f) raw else 0.98f * refDisparity + 0.02f * raw
        val r = raw / max(refDisparity, 1e-6f)
        return when {
            r > 1.5f -> DistanceBand.NEAR
            r > 0.8f -> DistanceBand.MEDIUM
            else -> DistanceBand.FAR
        }
    }

    companion object {
        const val NEAR_M = 1.0f
        const val MEDIUM_M = 2.5f

        /** k-th smallest of a[0 until n], in place, no allocation. */
        fun quickSelect(a: FloatArray, n: Int, k: Int): Float {
            var lo = 0
            var hi = n - 1
            val kk = min(max(k, 0), n - 1)
            while (lo < hi) {
                val pivot = a[(lo + hi) ushr 1]
                var i = lo
                var j = hi
                while (i <= j) {
                    while (a[i] < pivot) i++
                    while (a[j] > pivot) j--
                    if (i <= j) {
                        val t = a[i]; a[i] = a[j]; a[j] = t
                        i++; j--
                    }
                }
                if (kk <= j) hi = j else if (kk >= i) lo = i else return a[kk]
            }
            return a[kk]
        }
    }
}
