package dev.pocketvision.core

/** One row per frame; the column set is parsed by pocketvision/bench/device.py. */
object BenchmarkCsv {
    const val HEADER = "frame,t_ms,preprocess_ms,model_ms,postprocess_ms,frame_ms,compute_unit," +
        "thermal_status,java_heap_mb,native_heap_mb,battery_pct"

    fun row(
        frame: Int, tMs: Double, preMs: Double, modelMs: Double, postMs: Double, frameMs: Double,
        unit: String, thermal: Int, javaHeapMb: Double, nativeHeapMb: Double, batteryPct: Int,
    ): String = buildString {
        append(frame).append(',')
        append(fmt(tMs)).append(',').append(fmt(preMs)).append(',').append(fmt(modelMs)).append(',')
        append(fmt(postMs)).append(',').append(fmt(frameMs)).append(',').append(unit).append(',')
        append(thermal).append(',').append(fmt(javaHeapMb)).append(',').append(fmt(nativeHeapMb)).append(',')
        append(batteryPct)
    }

    private fun fmt(v: Double) = String.format(java.util.Locale.US, "%.3f", v)
}
