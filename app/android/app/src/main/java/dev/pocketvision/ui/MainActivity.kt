package dev.pocketvision.ui

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.PixelFormat
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import dev.pocketvision.R
import dev.pocketvision.bench.BenchmarkRunner
import dev.pocketvision.bench.EvalExporter
import dev.pocketvision.core.DistanceBand
import dev.pocketvision.core.FloorEdge
import dev.pocketvision.core.FloorWarning
import dev.pocketvision.core.FpsMeter
import dev.pocketvision.core.Obstacle
import dev.pocketvision.core.ObstacleMath
import dev.pocketvision.core.RollingStats
import dev.pocketvision.databinding.ActivityMainBinding
import dev.pocketvision.ml.ComputeUnit
import dev.pocketvision.ml.ModelSource
import dev.pocketvision.ml.PerceptionModel
import dev.pocketvision.ml.Preprocessor
import dev.pocketvision.render.OverlayMode
import dev.pocketvision.render.OverlayRenderer
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.max

/**
 * Live view: camera feed with depth / segmentation / walkable-floor overlay, blend slider,
 * nearest-obstacle distance, floor-edge warning, stats overlay and a live model switcher.
 * Long-press the stats overlay for benchmark mode and on-device eval export.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var renderer: OverlayRenderer
    private val inference: ExecutorService = Executors.newSingleThreadExecutor()

    // Owned by the inference thread.
    private var model: PerceptionModel? = null
    private var pre: Preprocessor? = null
    private val obstacle = ObstacleMath()
    private val floor = FloorEdge()
    private var lastObstacle: Obstacle? = null

    // Stats (written on the inference / GL threads, read on the UI thread).
    private val modelMs = RollingStats()
    private val preMs = RollingStats()
    private val frameMs = RollingStats()
    private val fps = FpsMeter()
    @Volatile private var benchmarking = false
    private var models: List<ModelSource> = emptyList()
    private var preferredUnit = ComputeUnit.GPU

    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else binding.status.text = getString(R.string.camera_denied)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        renderer = OverlayRenderer { start, drawn ->
            frameMs.add((drawn - start) / 1e6f)
            fps.tick(drawn / 1_000_000)
        }
        binding.overlay.apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            holder.setFormat(PixelFormat.TRANSLUCENT)
            setZOrderMediaOverlay(true)
            setRenderer(renderer)
            renderMode = android.opengl.GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        binding.root.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> updateCrop() }

        binding.modeGroup.addOnButtonCheckedListener { _, id, checked ->
            if (!checked) return@addOnButtonCheckedListener
            renderer.mode = when (id) {
                R.id.modeSeg -> OverlayMode.SEGMENTATION
                R.id.modeFloor -> OverlayMode.FLOOR
                else -> OverlayMode.DEPTH
            }
        }
        binding.blend.addOnChangeListener { _, value, _ -> renderer.alpha = value }
        binding.calibrate.setOnClickListener {
            val o = lastObstacle
            if (o == null || o.raw <= 0f) {
                toast(getString(R.string.calibrate_none))
            } else {
                inference.execute { obstacle.calibrate(o, 1f) }
                toast(getString(R.string.calibrate_done))
            }
        }
        binding.stats.setOnLongClickListener { showToolsMenu(); true }

        models = PerceptionModel.discover(this)
        if (models.isEmpty()) {
            binding.status.text = getString(R.string.no_models, getExternalFilesDir("models")?.absolutePath)
        }
        binding.modelPicker.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, models)
        binding.modelPicker.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) = switchModel(models[pos])
            override fun onNothingSelected(p: AdapterView<*>?) = Unit
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permission.launch(Manifest.permission.CAMERA)
        }
        binding.root.post(statsTicker)
    }

    /** Swap models live on the inference thread so no frame sees a half-closed interpreter. */
    private fun switchModel(source: ModelSource) {
        inference.execute {
            model?.close()
            model = null
            try {
                val m = PerceptionModel(this, source, preferredUnit)
                pre = Preprocessor(m.inputWidth, m.inputHeight)
                obstacle.metric = "metric" in source.name
                model = m
                runOnUiThread { binding.status.text = ""; updateCrop(); maybeRunFromIntent() }
            } catch (e: Exception) {
                runOnUiThread { binding.status.text = getString(R.string.model_failed, source.name, e.message) }
            }
        }
    }

    private var frameW = 0
    private var frameH = 0

    @SuppressLint("UnsafeOptInUsageError")
    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also { it.surfaceProvider = binding.preview.surfaceProvider }
            val selector = ResolutionSelector.Builder()
                .setResolutionStrategy(ResolutionStrategy(android.util.Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build()
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                // Drop frames rather than queue them: the overlay never lags the camera.
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(inference, ::analyze)
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(image: ImageProxy) {
        val m = model
        val p = pre
        if (m == null || p == null || benchmarking) {
            image.close()
            return
        }
        val start = SystemClock.elapsedRealtimeNanos()
        val plane = image.planes[0]
        val rot = image.imageInfo.rotationDegrees
        val uprightW = if (rot % 180 == 0) image.width else image.height
        val uprightH = if (rot % 180 == 0) image.height else image.width
        if (uprightW != frameW || uprightH != frameH) {
            frameW = uprightW
            frameH = uprightH
            runOnUiThread { updateCrop() }
        }
        p.process(plane.buffer, image.width, image.height, plane.rowStride, rot, m.input)
        image.close()
        val tPre = SystemClock.elapsedRealtimeNanos()
        m.run()
        val tModel = SystemClock.elapsedRealtimeNanos()
        val o = obstacle.nearest(m.depth, m.segIds, m.outWidth, m.outHeight)
        val f = floor.analyze(m.segIds, m.outWidth, m.outHeight)
        renderer.floorWarning = f.warning != FloorWarning.NONE
        renderer.submit(m.depth, m.segIds, m.outWidth, m.outHeight, start)
        preMs.add((tPre - start) / 1e6f)
        modelMs.add((tModel - tPre) / 1e6f)
        lastObstacle = o
        latestFloor = f.warning
    }

    @Volatile private var latestFloor = FloorWarning.NONE

    /** Map the model's centre crop onto the FILL_CENTER preview so the overlay lines up. */
    private fun updateCrop() {
        val p = pre ?: return
        val vw = binding.preview.width.toFloat()
        val vh = binding.preview.height.toFloat()
        if (vw <= 0 || vh <= 0 || frameW == 0) return
        val scale = max(vw / frameW, vh / frameH)
        renderer.setCrop(p.cropFracW * frameW * scale / vw, p.cropFracH * frameH * scale / vh)
    }

    private val statsTicker = object : Runnable {
        private var ticks = 0

        override fun run() {
            val m = model
            binding.stats.text = String.format(
                Locale.US,
                "%.1f fps\nmodel  p50 %.1f  p95 %.1f ms\nframe  p50 %.1f  p95 %.1f ms\nprep   %.1f ms\n%s",
                fps.fps(), modelMs.percentile(0.5f), modelMs.percentile(0.95f),
                frameMs.percentile(0.5f), frameMs.percentile(0.95f), preMs.percentile(0.5f),
                m?.unit?.label ?: "–",
            )
            val o = lastObstacle
            binding.distance.text = when {
                o == null || o.band == DistanceBand.UNKNOWN -> "–"
                o.meters != null -> String.format(Locale.US, "%.1f m%s", o.meters, o.className?.let { "  $it" } ?: "")
                else -> getString(
                    when (o.band) {
                        DistanceBand.NEAR -> R.string.band_near
                        DistanceBand.MEDIUM -> R.string.band_medium
                        else -> R.string.band_far
                    },
                )
            }
            val warn = latestFloor
            binding.warning.visibility = if (warn == FloorWarning.NONE) View.GONE else View.VISIBLE
            binding.warning.text = when (warn) {
                FloorWarning.STAIRS_AHEAD -> getString(R.string.warn_stairs)
                FloorWarning.FLOOR_ENDS -> getString(R.string.warn_floor_ends)
                FloorWarning.NO_FLOOR -> getString(R.string.warn_no_floor)
                FloorWarning.NONE -> ""
            }
            if (++ticks % 8 == 0) { // every 2 s, for headless runs: adb logcat -s PocketVisionStats
                Log.d("PocketVisionStats", binding.stats.text.toString().replace("\n", " | ") + " | dist " + binding.distance.text + " | warn " + warn)
            }
            binding.root.postDelayed(this, 250)
        }
    }

    private var intentHandled = false

    /**
     * Scriptable benchmark for the protocol (no touching the phone between runs):
     *   adb shell am start -n dev.pocketvision/.ui.MainActivity --ei benchmark 1050 [--es model final_int8]
     *   adb shell am start -n dev.pocketvision/.ui.MainActivity --ez eval_export true
     */
    private fun maybeRunFromIntent() {
        if (intentHandled) return
        val wanted = intent.getStringExtra("model")
        if (wanted != null) {
            val idx = models.indexOfFirst { it.name == wanted }
            if (idx >= 0 && idx != binding.modelPicker.selectedItemPosition) {
                binding.modelPicker.setSelection(idx) // reloads, then calls back here
                return
            }
        }
        intentHandled = true
        val frames = intent.getIntExtra("benchmark", 0)
        if (frames > 0) runBenchmark(frames)
        if (intent.getBooleanExtra("eval_export", false)) runEvalExport()
    }

    private fun showToolsMenu() {
        val items = arrayOf(
            getString(R.string.bench_1000),
            getString(R.string.bench_10min),
            getString(R.string.eval_export),
            getString(R.string.unit_switch, preferredUnit.next().label),
        )
        AlertDialog.Builder(this).setTitle(R.string.tools).setItems(items) { _, which ->
            when (which) {
                0 -> runBenchmark(1050) // 50 warm-up + 1000 measured
                1 -> runBenchmark(30 * 60 * 10) // ~10 min at 30 fps
                2 -> runEvalExport()
                3 -> {
                    preferredUnit = preferredUnit.next()
                    models.getOrNull(binding.modelPicker.selectedItemPosition)?.let { switchModel(it) }
                }
            }
        }.show()
    }

    private fun ComputeUnit.next() = ComputeUnit.entries[(ordinal + 1) % ComputeUnit.entries.size]

    private fun runBenchmark(frames: Int) {
        inference.execute {
            val m = model ?: return@execute
            benchmarking = true
            try {
                val runner = BenchmarkRunner(this, m, { d, s, w, h, t -> renderer.submit(d, s, w, h, t) }) { done, total ->
                    runOnUiThread { binding.status.text = getString(R.string.bench_progress, done, total) }
                }
                val out = runner.run(frames)
                Log.i("PocketVisionBench", "DONE ${out.absolutePath}")
                runOnUiThread { binding.status.text = getString(R.string.bench_done, out.absolutePath) }
            } catch (e: Exception) {
                Log.e("PocketVisionBench", "FAILED ${e.message}")
                runOnUiThread { binding.status.text = e.message }
            } finally {
                benchmarking = false
            }
        }
    }

    private fun runEvalExport() {
        inference.execute {
            val m = model ?: return@execute
            benchmarking = true
            try {
                val out = EvalExporter(this, m).run { i, n -> runOnUiThread { binding.status.text = "eval $i/$n" } }
                Log.i("PocketVisionBench", "DONE ${out.absolutePath}")
                runOnUiThread { binding.status.text = getString(R.string.bench_done, out.absolutePath) }
            } catch (e: Exception) {
                runOnUiThread { binding.status.text = e.message }
            } finally {
                benchmarking = false
            }
        }
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    override fun onResume() {
        super.onResume()
        binding.overlay.onResume()
    }

    override fun onPause() {
        binding.overlay.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        inference.execute { model?.close() }
        inference.shutdown()
        super.onDestroy()
    }
}
