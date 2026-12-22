package dev.pocketvision.core

/** The 12 classes, in the exact order of pocketvision/data/labels.py. Changing it breaks models. */
object Classes {
    val NAMES = listOf(
        "floor", "wall", "ceiling", "door", "window", "table",
        "chair", "sofa", "bed", "person", "stairs", "other",
    )
    const val FLOOR = 0
    const val WALL = 1
    const val CEILING = 2
    const val PERSON = 9
    const val STAIRS = 10
    const val COUNT = 12

    /** RGB palette, same as PALETTE in labels.py. */
    val PALETTE: IntArray = intArrayOf(
        76, 175, 80, 158, 158, 158, 224, 224, 224, 121, 85, 72, 3, 169, 244, 255, 152, 0,
        255, 235, 59, 156, 39, 176, 233, 30, 99, 244, 67, 54, 0, 188, 212, 96, 125, 139,
    )

    /** Classes that count as an obstacle in the walking path. */
    fun isObstacle(c: Int): Boolean = c != FLOOR && c != CEILING
}
