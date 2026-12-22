package dev.pocketvision.bench

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import dev.pocketvision.ml.PerceptionModel
import dev.pocketvision.ml.Preprocessor
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * On-device accuracy: run eval images through the exact on-phone path and save raw outputs, so
 * `pv device-eval` can score them offline against the same ground truth as the Python eval.
 *   in : files/eval/<id>.jpg     (pushed by scripts/push_eval_images.sh)
 *   out: files/eval_out/<model>/<id>.depth.f32, <id>.seg.u8, meta.txt
 */
class EvalExporter(private val context: Context, private val model: PerceptionModel) {
    fun run(onProgress: (Int, Int) -> Unit = { _, _ -> }): File {
        val inDir = File(context.getExternalFilesDir(null), "eval")
        val images = inDir.listFiles { f -> f.extension.lowercase() in setOf("jpg", "png") }.orEmpty().sortedBy { it.name }
        require(images.isNotEmpty()) { "no images in ${inDir.absolutePath}" }
        val outDir = File(context.getExternalFilesDir(null), "eval_out/${model.source.name}").apply { mkdirs() }
        val pre = Preprocessor(model.inputWidth, model.inputHeight)
        val depthBytes = ByteBuffer.allocate(4 * model.depth.size).order(ByteOrder.LITTLE_ENDIAN)
        images.forEachIndexed { i, f ->
            val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
            val bmp = BitmapFactory.decodeFile(f.absolutePath, opts)
            val buf = ByteBuffer.allocateDirect(bmp.byteCount)
            bmp.copyPixelsToBuffer(buf)
            pre.process(buf, bmp.width, bmp.height, bmp.rowBytes, 0, model.input)
            model.run()
            depthBytes.clear()
            depthBytes.asFloatBuffer().put(model.depth)
            File(outDir, "${f.nameWithoutExtension}.depth.f32").writeBytes(depthBytes.array())
            File(outDir, "${f.nameWithoutExtension}.seg.u8").writeBytes(model.segIds)
            bmp.recycle()
            onProgress(i + 1, images.size)
        }
        File(outDir, "meta.txt").writeText(
            "width=${model.outWidth}\nheight=${model.outHeight}\ninput_width=${model.inputWidth}\n" +
                "input_height=${model.inputHeight}\nunit=${model.unit.name}\ncrop=center\n",
        )
        return outDir
    }
}
