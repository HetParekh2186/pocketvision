package dev.pocketvision.bench

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.os.SystemClock
import android.util.Log
import dev.pocketvision.core.BenchmarkCsv
import dev.pocketvision.core.FloorEdge
import dev.pocketvision.core.ObstacleMath
import dev.pocketvision.ml.PerceptionModel
import dev.pocketvision.ml.Preprocessor
import java.io.File
import java.nio.ByteBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Benchmark mode: plays the fixed recorded video (adb push bench.mp4 to
 * /sdcard/Android/data/dev.pocketvision/files/bench/bench.mp4) instead of the camera, runs
 * [frames] frames (looping the video for sustained runs) and writes one CSV row per frame.
 *
 * Video decode happens outside the timed region; frame_ms covers preprocess -> model ->
 * post-processing -> overlay submit, which is what the live camera path does per frame.
 * Pull results with: adb pull /sdcard/Android/data/dev.pocketvision/files/bench/
 */
class BenchmarkRunner(
    private val context: Context,
    private val model: PerceptionModel,
    private val onFrame: (depth: FloatArray, seg: ByteArray, w: Int, h: Int, startNanos: Long) -> Unit,
    private val onProgress: (done: Int, total: Int) -> Unit,
) {
    val cancelled = AtomicBoolean(false)

    fun videoFile(): File = File(context.getExternalFilesDir("bench"), "bench.mp4")

    fun run(frames: Int): File {
        val video = videoFile()
        require(video.exists()) { "missing ${video.absolutePath}; adb push your 60 s benchmark video there" }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val out = File(context.getExternalFilesDir("bench"), "${model.source.name}_${model.unit.name}_$stamp.csv")
        val state = DeviceState(context)
        val pre = Preprocessor(model.inputWidth, model.inputHeight)
        val obstacle = ObstacleMath()
        val floor = FloorEdge()
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(video.absolutePath)
        val count = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)?.toInt() ?: 0
        require(count > 0) { "could not read frame count from ${video.name}" }
        var rgba: ByteBuffer? = null
        val t0 = SystemClock.elapsedRealtimeNanos()
        out.bufferedWriter().use { w ->
            w.appendLine(BenchmarkCsv.HEADER)
            for (i in 0 until frames) {
                if (cancelled.get()) break
                val bmp: Bitmap = retriever.getFrameAtIndex(i % count) ?: continue
                val bytes = bmp.byteCount
                if (rgba == null || rgba!!.capacity() != bytes) rgba = ByteBuffer.allocateDirect(bytes)
                rgba!!.rewind()
                bmp.copyPixelsToBuffer(rgba!!) // ARGB_8888 is RGBA in memory
                val start = SystemClock.elapsedRealtimeNanos()
                pre.process(rgba!!, bmp.width, bmp.height, bmp.rowBytes, 0, model.input)
                val tPre = SystemClock.elapsedRealtimeNanos()
                model.run()
                val tModel = SystemClock.elapsedRealtimeNanos()
                obstacle.nearest(model.depth, model.segIds, model.outWidth, model.outHeight)
                floor.analyze(model.segIds, model.outWidth, model.outHeight)
                onFrame(model.depth, model.segIds, model.outWidth, model.outHeight, start)
                val end = SystemClock.elapsedRealtimeNanos()
                bmp.recycle()
                w.appendLine(
                    BenchmarkCsv.row(
                        i, (end - t0) / 1e6, (tPre - start) / 1e6, (tModel - tPre) / 1e6, (end - tModel) / 1e6,
                        (end - start) / 1e6, model.unit.name, state.thermal(), state.javaHeapMb(),
                        state.nativeHeapMb(), state.batteryPct(),
                    ),
                )
                if (i % 50 == 0) onProgress(i, frames)
            }
        }
        retriever.release()
        Log.i("Benchmark", "wrote ${out.absolutePath}")
        return out
    }
}
