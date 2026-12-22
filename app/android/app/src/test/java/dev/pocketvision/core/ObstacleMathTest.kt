package dev.pocketvision.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ObstacleMathTest {
    private val w = 20
    private val h = 20

    private fun scene(bg: Float, box: Float, cls: Int = Classes.WALL): Pair<FloatArray, ByteArray> {
        val d = FloatArray(w * h) { bg }
        val s = ByteArray(w * h) { Classes.WALL.toByte() }
        for (y in 8 until 12) for (x in 8 until 12) { d[y * w + x] = box; s[y * w + x] = cls.toByte() }
        return d to s
    }

    @Test
    fun relativeUncalibratedGivesBandOnly() {
        val (d, s) = scene(0.2f, 2.0f)
        val o = ObstacleMath().nearest(d, s, w, h)
        assertNull(o.meters)
        assertEquals(2.0f, o.raw, 1e-6f)
    }

    @Test
    fun calibrationTurnsDisparityIntoMetres() {
        val math = ObstacleMath()
        val (d, s) = scene(0.5f, 0.5f)
        math.calibrate(math.nearest(d, s, w, h), 1f)
        // Twice the disparity -> half the distance.
        val (d2, s2) = scene(1.0f, 1.0f)
        val o = math.nearest(d2, s2, w, h)
        assertEquals(0.5f, o.meters!!, 1e-4f)
        assertEquals(DistanceBand.NEAR, o.band)
    }

    @Test
    fun metricModelUsesLowPercentileOfDepth() {
        val (d, s) = scene(3f, 0.8f, Classes.PERSON)
        val o = ObstacleMath(metric = true).nearest(d, s, w, h)
        assertEquals(0.8f, o.meters!!, 1e-6f)
        assertEquals(DistanceBand.NEAR, o.band)
    }

    @Test
    fun floorAndCeilingAreNotObstacles() {
        val d = FloatArray(w * h) { 5f }
        val s = ByteArray(w * h) { Classes.FLOOR.toByte() }
        val o = ObstacleMath().nearest(d, s, w, h)
        assertEquals(DistanceBand.UNKNOWN, o.band)
    }

    @Test
    fun quickSelectMatchesSort() {
        val a = floatArrayOf(5f, 1f, 4f, 2f, 3f, 9f, 0f)
        for (k in a.indices) {
            val sorted = a.sortedArray()
            assertEquals(sorted[k], ObstacleMath.quickSelect(a.copyOf(), a.size, k), 0f)
        }
    }
}
