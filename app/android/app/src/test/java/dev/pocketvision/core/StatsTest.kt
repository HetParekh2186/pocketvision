package dev.pocketvision.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StatsTest {
    @Test
    fun percentilesOverWindow() {
        val s = RollingStats(100)
        for (i in 1..100) s.add(i.toFloat())
        assertEquals(50.5f, s.percentile(0.5f), 1e-4f)
        assertEquals(95.05f, s.percentile(0.95f), 1e-3f)
        assertEquals(50.5f, s.mean(), 1e-4f)
    }

    @Test
    fun windowEvictsOldValues() {
        val s = RollingStats(10)
        for (i in 1..1000) s.add(if (i <= 990) 1000f else 1f)
        assertEquals(1f, s.percentile(0.95f), 0f)
        assertEquals(10, s.size)
    }

    @Test
    fun emptyIsNaN() {
        assertTrue(RollingStats().percentile(0.5f).isNaN())
    }

    @Test
    fun fpsFromTimestamps() {
        val f = FpsMeter(30)
        for (i in 0 until 30) f.tick(i * 33L)
        assertEquals(30.3f, f.fps(), 0.1f)
    }

    @Test
    fun csvRowMatchesHeader() {
        val row = BenchmarkCsv.row(3, 100.0, 1.0, 9.5, 0.5, 11.0, "GPU", 0, 40.0, 60.0, 88)
        assertEquals(BenchmarkCsv.HEADER.split(',').size, row.split(',').size)
        assertTrue(row.startsWith("3,100.000,1.000,9.500"))
    }
}
