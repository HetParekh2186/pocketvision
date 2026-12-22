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
 * The walking corridor is the bottom-centre band of the image. Scanning rows upward from the
 * bottom, the floor "ends" at the first row where fewer than [rowFloorMin] of corridor pixels are
 * floor. A short clear run means a wall/drop/object is close ahead. Stairs pixels in the lower
 * corridor raise STAIRS_AHEAD first because that is the dangerous case.
 */
class FloorEdge(
    private val corridorWidth: Float = 0.4f,
    private val corridorHeight: Float = 0.5f,
    private val rowFloorMin: Float = 0.5f,
    private val minClear: Float = 0.35f,
    private val stairsMin: Float = 0.05f,
) {
    fun analyze(seg: ByteArray, width: Int, height: Int): FloorStatus {
        val cw = maxOf(1, (width * corridorWidth).toInt())
        val x0 = (width - cw) / 2
        val rows = maxOf(1, (height * corridorHeight).toInt())
        var clearRows = 0
        var ended = false
        var floor = 0
        var stairs = 0
        var total = 0
        for (r in 0 until rows) {
            val y = height - 1 - r
            var rowFloor = 0
            for (x in x0 until x0 + cw) {
                when (seg[y * width + x].toInt() and 0xFF) {
                    Classes.FLOOR -> rowFloor++
                    Classes.STAIRS -> stairs++
                }
            }
            floor += rowFloor
            total += cw
            if (!ended && rowFloor >= rowFloorMin * cw) clearRows++ else ended = true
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
