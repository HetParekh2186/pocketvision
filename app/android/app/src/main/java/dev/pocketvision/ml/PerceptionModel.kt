package dev.pocketvision.ml

import android.content.Context
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

enum class ComputeUnit(val label: String) { GPU("GPU"), NNAPI("NPU (NNAPI)"), CPU("CPU") }

/** Where a model file lives: bundled asset or a file pushed to the app's files dir. */
data class ModelSource(val name: String, val asset: String? = null, val file: File? = null) {
    override fun toString() = name
}

/**
 * LiteRT wrapper for the exported PocketVision graph.
 *
 * Input  : 1 x H x W x 3 float32, raw RGB in [0, 255] (normalisation is inside the model).
 * Outputs: depth 1 x h x w x 1 float32 (relative disparity), seg 1 x h x w x 1 float32 class ids
 *          (argmax export) at stride 4 by default; the shader upsamples.
 * All buffers are allocated once; run() does not allocate.
 */
class PerceptionModel(context: Context, val source: ModelSource, preferred: ComputeUnit = ComputeUnit.GPU) : AutoCloseable {
    private var gpu: GpuDelegate? = null
    private var nnapi: NnApiDelegate? = null
    val interpreter: Interpreter
    val unit: ComputeUnit
    val inputHeight: Int
    val inputWidth: Int
    val outHeight: Int
    val outWidth: Int
    val input: ByteBuffer
    val depth: FloatArray
    val segIds: ByteArray
    private val depthBuf: ByteBuffer
    private val segBuf: ByteBuffer
    private val depthIndex: Int
    private val segIndex: Int
    private val depthQ: Quant
    private val inputs: Array<Any>
    private val outputs: HashMap<Int, Any>
    private val segQ: Quant

    /** Output tensor element type + affine dequantisation (float outputs: identity). */
    private class Quant(val type: DataType, val scale: Float, val zero: Int) {
        val bytes = if (type == DataType.FLOAT32) 4 else 1
        fun read(buf: ByteBuffer, i: Int): Float = when (type) {
            DataType.FLOAT32 -> buf.getFloat(4 * i)
            DataType.UINT8 -> ((buf.get(i).toInt() and 0xFF) - zero) * scale
            else -> (buf.get(i).toInt() - zero) * scale
        }
        companion object {
            fun of(t: DataType, scale: Float, zero: Int): Quant {
                require(t == DataType.FLOAT32 || t == DataType.INT8 || t == DataType.UINT8) { "unsupported output type $t" }
                return Quant(t, if (scale == 0f) 1f else scale, zero)
            }
        }
    }

    init {
        val buffer = load(context, source)
        val (interp, u) = create(buffer, preferred)
        interpreter = interp
        unit = u
        val inShape = interpreter.getInputTensor(0).shape() // [1, H, W, 3]
        inputHeight = inShape[1]
        inputWidth = inShape[2]
        input = ByteBuffer.allocateDirect(4 * inputHeight * inputWidth * 3).order(ByteOrder.nativeOrder())
        // Output order follows the export (depth, seg); fall back to names if the converter reordered.
        val names = (0 until interpreter.outputTensorCount).map { interpreter.getOutputTensor(it).name() }
        depthIndex = names.indexOfFirst { it.contains("depth", true) }.takeIf { it >= 0 } ?: 0
        segIndex = if (depthIndex == 0) 1 else 0
        val outShape = interpreter.getOutputTensor(depthIndex).shape() // [1, h, w, 1]
        outHeight = outShape[1]
        outWidth = outShape[2]
        val segChannels = interpreter.getOutputTensor(segIndex).shape().last()
        require(segChannels == 1) { "app expects the argmax seg export (export.seg_output=argmax), got $segChannels channels" }
        // INT8 exports can quantise output tensors as well: read raw and dequantise.
        val dT = interpreter.getOutputTensor(depthIndex)
        val sT = interpreter.getOutputTensor(segIndex)
        depthQ = Quant.of(dT.dataType(), dT.quantizationParams().scale, dT.quantizationParams().zeroPoint)
        segQ = Quant.of(sT.dataType(), sT.quantizationParams().scale, sT.quantizationParams().zeroPoint)
        depthBuf = ByteBuffer.allocateDirect(depthQ.bytes * outHeight * outWidth).order(ByteOrder.nativeOrder())
        segBuf = ByteBuffer.allocateDirect(segQ.bytes * outHeight * outWidth).order(ByteOrder.nativeOrder())
        depth = FloatArray(outHeight * outWidth)
        segIds = ByteArray(outHeight * outWidth)
        inputs = arrayOf(input)
        outputs = hashMapOf(depthIndex to depthBuf, segIndex to segBuf)
        Log.i(TAG, "loaded ${source.name} on ${unit.label}: in ${inputWidth}x$inputHeight out ${outWidth}x$outHeight")
    }

    private fun create(model: MappedByteBuffer, preferred: ComputeUnit): Pair<Interpreter, ComputeUnit> {
        val order = when (preferred) {
            ComputeUnit.GPU -> listOf(ComputeUnit.GPU, ComputeUnit.NNAPI, ComputeUnit.CPU)
            ComputeUnit.NNAPI -> listOf(ComputeUnit.NNAPI, ComputeUnit.GPU, ComputeUnit.CPU)
            ComputeUnit.CPU -> listOf(ComputeUnit.CPU)
        }
        for (u in order) {
            try {
                val opts = Interpreter.Options()
                when (u) {
                    ComputeUnit.GPU -> {
                        val compat = CompatibilityList()
                        if (!compat.isDelegateSupportedOnThisDevice) continue
                        gpu = GpuDelegate(compat.bestOptionsForThisDevice).also { opts.addDelegate(it) }
                    }
                    ComputeUnit.NNAPI -> nnapi = NnApiDelegate().also { opts.addDelegate(it) }
                    ComputeUnit.CPU -> opts.setNumThreads(4).setUseXNNPACK(true)
                }
                return Interpreter(model, opts) to u
            } catch (e: Exception) {
                Log.w(TAG, "${u.label} delegate failed, falling back: ${e.message}")
                gpu?.close(); gpu = null
                nnapi?.close(); nnapi = null
            }
        }
        error("could not create an interpreter for ${source.name}")
    }

    /** Runs the model on [input] (already filled) and decodes outputs into [depth] and [segIds]. */
    fun run() {
        input.rewind()
        depthBuf.rewind()
        segBuf.rewind()
        interpreter.runForMultipleInputsOutputs(inputs, outputs)
        for (i in depth.indices) depth[i] = depthQ.read(depthBuf, i)
        for (i in segIds.indices) segIds[i] = (segQ.read(segBuf, i) + 0.5f).toInt().toByte()
    }

    override fun close() {
        interpreter.close()
        gpu?.close()
        nnapi?.close()
    }

    companion object {
        private const val TAG = "PerceptionModel"

        fun load(context: Context, source: ModelSource): MappedByteBuffer {
            if (source.file != null) {
                FileInputStream(source.file).channel.use { ch -> return ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size()) }
            }
            val fd = context.assets.openFd(source.asset!!)
            FileInputStream(fd.fileDescriptor).channel.use { ch ->
                return ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }

        /** Bundled assets/models/\*.tflite plus files pushed to <files>/models (adb push). */
        fun discover(context: Context): List<ModelSource> {
            val assets = context.assets.list("models").orEmpty().filter { it.endsWith(".tflite") }
                .map { ModelSource(it.removeSuffix(".tflite"), asset = "models/$it") }
            val pushed = File(context.getExternalFilesDir(null), "models").listFiles { f -> f.name.endsWith(".tflite") }
                .orEmpty().map { ModelSource(it.nameWithoutExtension + " (pushed)", file = it) }
            return (assets + pushed).sortedBy { order(it.name) }
        }

        private fun order(name: String) = when {
            "int8" in name -> 0
            "fp16" in name -> 1
            else -> 2
        }
    }
}
