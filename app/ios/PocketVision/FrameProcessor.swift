import CoreVideo
import Foundation
import PocketVisionCore
import QuartzCore

/// Everything that runs per frame, serialised on one queue: model, obstacle + floor logic, overlay submit.
final class FrameProcessor {
    let queue = DispatchQueue(label: "dev.pocketvision.inference", qos: .userInteractive)
    private(set) var model: PerceptionModel?
    let obstacle = ObstacleMath()
    let floorEdge = FloorEdge()
    let modelMs = RollingStats()
    let frameMs = RollingStats()
    let fps = FpsMeter()
    var renderer: OverlayRenderer?
    var benchmarking = false
    private(set) var lastObstacle: Obstacle?
    private(set) var lastWarning: FloorWarning = .none
    private(set) var lastError: String?

    /// Must be called on `queue`.
    func load(_ source: ModelSource, choice: ComputeChoice) throws -> PerceptionModel {
        model = nil
        let m = try PerceptionModel(source: source, choice: choice)
        obstacle.metric = source.name.contains("metric")
        model = m
        return m
    }

    /// Live camera path. Called on `queue` by the camera delegate.
    func process(_ pb: CVPixelBuffer, start: Double) {
        guard let m = model, !benchmarking else { return }
        do {
            try m.run(pb, orientation: .right) // portrait, back camera
        } catch {
            lastError = "\(error)"
            return
        }
        modelMs.add(Float((CACurrentMediaTime() - start) * 1000))
        postprocess(m, start: start)
    }

    func postprocess(_ m: PerceptionModel, start: Double) {
        let o = obstacle.nearest(depth: m.depth, seg: m.seg, width: m.outW, height: m.outH)
        let f = floorEdge.analyze(seg: m.seg, width: m.outW, height: m.outH)
        renderer?.floorWarning = f.warning != .none
        renderer?.submit(depth: m.depth, seg: m.seg, width: m.outW, height: m.outH, start: start)
        lastObstacle = o
        lastWarning = f.warning
    }
}
