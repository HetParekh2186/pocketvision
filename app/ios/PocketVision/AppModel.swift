import AVFoundation
import PocketVisionCore
import SwiftUI
import UIKit

@MainActor
final class AppModel: ObservableObject {
    @Published var models: [ModelSource] = []
    @Published var selected = "" { didSet { if selected != oldValue { reload() } } }
    @Published var compute: ComputeChoice = .all { didSet { if compute != oldValue { reload() } } }
    @Published var mode: OverlayMode = .depth { didSet { renderer?.mode = mode } }
    @Published var blend: Float = 0.6 { didSet { renderer?.alpha = blend } }
    @Published var stats = ""
    @Published var distance = "–"
    @Published var warning = ""
    @Published var status = ""
    @Published var plan = ""

    let processor = FrameProcessor()
    let camera = CameraController()
    var renderer: OverlayRenderer? {
        didSet {
            renderer?.mode = mode
            renderer?.alpha = blend
            let p = processor
            renderer?.onDrawn = { start, drawn in
                p.frameMs.add(Float((drawn - start) * 1000))
                p.fps.tick(drawn)
            }
            processor.renderer = renderer
        }
    }
    var viewSize: CGSize = .zero { didSet { updateCrop() } }
    private var timer: Timer?
    private var started = false

    func start() {
        guard !started else { return }
        started = true
        UIDevice.current.isBatteryMonitoringEnabled = true
        UIApplication.shared.isIdleTimerDisabled = true
        models = ModelStore.discover()
        if models.isEmpty {
            status = "No models found. Copy an .mlpackage into Files > On My iPhone > PocketVision > models."
        }
        selected = models.first?.name ?? ""
        AVCaptureDevice.requestAccess(for: .video) { granted in
            Task { @MainActor in
                if granted { self.startCamera() } else { self.status = "Camera permission is needed for the live view." }
            }
        }
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { _ in
            Task { @MainActor in self.tick() }
        }
    }

    private func startCamera() {
        let p = processor
        camera.onFrame = { pb, t in p.process(pb, start: t) }
        do {
            try camera.configure(queue: processor.queue)
            camera.start()
            updateCrop()
        } catch {
            status = "Camera: \(error.localizedDescription)"
        }
    }

    func reload() {
        guard let source = models.first(where: { $0.name == selected }) else { return }
        let choice = compute
        let p = processor
        status = "Loading \(source.name) (\(choice.rawValue))…"
        plan = ""
        p.queue.async {
            do {
                let m = try p.load(source, choice: choice)
                Task { @MainActor in
                    self.status = ""
                    self.updateCrop()
                    self.plan = await m.computePlanSummary()
                }
            } catch {
                Task { @MainActor in self.status = "Could not load \(source.name): \(error.localizedDescription)" }
            }
        }
    }

    /// Map the model's centre crop onto the aspect-fill preview so the overlay lines up.
    func updateCrop() {
        guard let m = processor.model, viewSize.width > 0 else { return }
        let fw = camera.uprightSize.width, fh = camera.uprightSize.height
        let aspect = CGFloat(m.inputWidth) / CGFloat(m.inputHeight)
        let cw = min(fw, fh * aspect), ch = cw / aspect
        let scale = max(viewSize.width / fw, viewSize.height / fh)
        renderer?.halfSize = SIMD2(Float(cw * scale / viewSize.width), Float(ch * scale / viewSize.height))
    }

    func calibrate() {
        let p = processor
        p.queue.async {
            if let o = p.lastObstacle { p.obstacle.calibrate(o, knownMeters: 1) }
        }
        status = "Calibrated: the centre obstacle is now 1.0 m"
    }

    func runBenchmark(frames: Int) {
        let p = processor
        camera.stop() // no camera load during the benchmark
        status = "Benchmark starting…"
        p.queue.async {
            p.benchmarking = true
            defer { p.benchmarking = false }
            do {
                let url = try BenchmarkRunner.run(processor: p, frames: frames) { i, n in
                    Task { @MainActor in self.status = "benchmark \(i) / \(n)" }
                }
                Task { @MainActor in self.status = "Saved Files > PocketVision > bench > \(url.lastPathComponent)" }
            } catch {
                Task { @MainActor in self.status = error.localizedDescription }
            }
            Task { @MainActor in self.camera.start() }
        }
    }

    /// Time every compute unit back to back (bare prediction and the full Vision path).
    func runComputeSweep() {
        guard let source = models.first(where: { $0.name == selected }) else { return }
        let p = processor
        camera.stop()
        status = "Compute sweep starting…"
        p.queue.async {
            p.benchmarking = true
            defer { p.benchmarking = false }
            do {
                let (_, summary) = try ComputeSweep.run(source: source) { msg in
                    Task { @MainActor in self.status = msg }
                }
                Task { @MainActor in self.status = summary }
            } catch {
                Task { @MainActor in self.status = error.localizedDescription }
            }
            Task { @MainActor in self.camera.start() }
        }
    }

    func runEvalExport() {
        let p = processor
        p.queue.async {
            p.benchmarking = true
            defer { p.benchmarking = false }
            do {
                let url = try EvalExporter.run(processor: p) { i, n in Task { @MainActor in self.status = "eval \(i) / \(n)" } }
                Task { @MainActor in self.status = "Saved Files > PocketVision > eval_out > \(url.lastPathComponent)" }
            } catch {
                Task { @MainActor in self.status = error.localizedDescription }
            }
        }
    }

    private func tick() {
        let p = processor
        let unit = p.model?.choice.rawValue ?? "–"
        stats = String(format: "%.1f fps\nmodel  p50 %.1f  p95 %.1f ms\nframe  p50 %.1f  p95 %.1f ms\n%@",
                       p.fps.fps(), p.modelMs.percentile(0.5), p.modelMs.percentile(0.95),
                       p.frameMs.percentile(0.5), p.frameMs.percentile(0.95), unit)
        if let o = p.lastObstacle, o.band != .unknown {
            if let m = o.meters {
                distance = String(format: "%.1f m", m) + (o.className.map { "  \($0)" } ?? "")
            } else {
                distance = o.band.rawValue
            }
        } else {
            distance = "–"
        }
        warning = p.lastWarning.rawValue
        if let err = p.lastError, status.isEmpty { status = err }
    }
}
