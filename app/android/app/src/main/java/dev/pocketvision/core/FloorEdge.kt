package dev.pocketvision.core

enum class FloorWarning { NONE, STAIRS_AHEAD, FLOOR_ENDS, NO_FLOOR }

data class FloorStatus(
    /** Fraction of the walking corridor (bottom-centre) rows that are floor, from the bottom up. */
    val clearFraction: Float,
    val floorShare: Float,
    val warning: FloorWarning,
)

/**
 * Walkable-floor check on the segmentation map.
 *
 * The walking corridor is the bottom-centre band of the image. Scanning rows upward, the floor
 * "ends" once more than [gapTolerance] of the image height in a row has fewer than [rowFloorMin]
 * of corridor pixels as floor, so one noisy row does not end it. The bottom [skipBottom] rows are
 * ignored: they hold the user's feet and the frame edge. A short clear run means a wall/drop/object
 * is close ahead. Stairs pixels in the corridor raise STAIRS_AHEAD first because that is the
 * dangerous case.
 */
class FloorEdge(
    private val corridorWidth: Float = 0.4f,
    private val corridorHeight: Float = 0.5f,
    private val rowFloorMin: Float = 0.5f,
    private val minClear: Float = 0.35f,
    private val stairsMin: Float = 0.05f,
    private val skipBottom: Float = 0.1f,
    private val gapTolerance: Float = 0.04f,
) {
    fun analyze(seg: ByteArray, width: Int, height: Int): FloorStatus {
        val cw = maxOf(1, (width * corridorWidth).toInt())
        val x0 = (width - cw) / 2
        val skip = minOf(height - 1, (height * skipBottom).toInt())
        val rows = maxOf(1, minOf(height - skip, (height * corridorHeight).toInt()))
        val maxGap = maxOf(1, (height * gapTolerance).toInt())
        var clearRows = 0
        var gap = 0
        var ended = false
        var floor = 0
        var stairs = 0
        var total = 0
        for (r in 0 until rows) {
            val y = height - 1 - skip - r
            var rowFloor = 0
            for (x in x0 until x0 + cw) {
                when (seg[y * width + x].toInt() and 0xFF) {
                    Classes.FLOOR -> rowFloor++
                    Classes.STAIRS -> stairs++
                }
            }
            floor += rowFloor
            total += cw
            if (!ended) {
                if (rowFloor >= rowFloorMin * cw) {
                    clearRows = r + 1
                    gap = 0
                } else if (++gap > maxGap) {
                    ended = true
                }
            }
        }
        val clear = clearRows.toFloat() / rows
        val share = floor.toFloat() / total
        val warning = when {
            stairs.toFloat() / total >= stairsMin -> FloorWarning.STAIRS_AHEAD
            share < 0.05f -> FloorWarning.NO_FLOOR
            clear < minClear -> FloorWarning.FLOOR_ENDS
            else -> FloorWarning.NONE
        }
        return FloorStatus(clear, share, warning)
    }
}
