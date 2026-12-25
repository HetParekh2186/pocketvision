package dev.pocketvision.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FloorEdgeTest {
    private val w = 40
    private val h = 40

    private fun seg(floorRowsFromBottom: Int, fillAbove: Int = Classes.WALL): ByteArray =
        ByteArray(w * h) { i -> if (i / w >= h - floorRowsFromBottom) Classes.FLOOR.toByte() else fillAbove.toByte() }

    @Test
    fun longFloorRunIsClear() {
        val s = FloorEdge().analyze(seg(30), w, h)
        assertEquals(FloorWarning.NONE, s.warning)
        assertEquals(1f, s.clearFraction, 1e-6f)
    }

    @Test
    fun floorEndingCloseWarns() {
        val s = FloorEdge().analyze(seg(8), w, h)
        assertEquals(FloorWarning.FLOOR_ENDS, s.warning)
        assertTrue(s.clearFraction < 0.35f)
    }

    @Test
    fun noFloorWarns() {
        assertEquals(FloorWarning.NO_FLOOR, FloorEdge().analyze(seg(0), w, h).warning)
    }

    @Test
    fun stairsTakePriority() {
        val s = seg(30)
        for (y in h - 12 until h - 8) for (x in 0 until w) s[y * w + x] = Classes.STAIRS.toByte()
        assertEquals(FloorWarning.STAIRS_AHEAD, FloorEdge().analyze(s, w, h).warning)
    }

    @Test
    fun feetAtBottomIgnored() {
        val s = seg(30)
        for (y in h - 3 until h) for (x in 0 until w) s[y * w + x] = Classes.PERSON.toByte()
        assertEquals(FloorWarning.NONE, FloorEdge().analyze(s, w, h).warning)
    }

    @Test
    fun oneNoisyRowTolerated() {
        val s = seg(30)
        for (x in 0 until w) s[(h - 8) * w + x] = Classes.PERSON.toByte()
        assertEquals(FloorWarning.NONE, FloorEdge().analyze(s, w, h).warning)
    }
}
