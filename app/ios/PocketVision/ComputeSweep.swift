import CoreML
import CoreVideo
import Foundation
import QuartzCore

/// Compute-unit sweep: for each ComputeChoice, load the model fresh and time
///   * `load_ms`: MLModel load (includes the first-time ANE/GPU compile for that unit),
///   * `predict`: bare `MLModel.prediction` on a ready model-sized input (pure inference),
///   * `vision`: the app's real per-frame path (Vision crop/scale of a 720x1280 camera-sized
///     buffer + inference + output copy), i.e. what the live "model" number measures.
/// The difference between the two is fixed Vision/IO overhead, which dominates for a small model.
/// No camera runs meanwhile. Writes Documents/bench/sweep_<model>_<time>.json.
enum ComputeSweep {
    struct Timing: Codable { let p50: Double; let p95: Double; let mean: Double; let n: Int }
    struct Row: Codable { let unit: String; let load_ms: Double; let predict: Timing; let vision: Timing }
    struct Report: Codable {
        let model: String; let device: String; let input: String
        let warmup: Int; let thermal_start: Int; let thermal_end: Int; let rows: [Row]
    }

    static func run(source: ModelSource, warmup: Int = 50, runs: Int = 300,
                    progress: @escaping (String) -> Void) throws -> (URL, String) {
        let thermalStart = DeviceState.thermal()
        var rows: [Row] = []
        var input = ""
        for choice in ComputeChoice.allCases {
            progress("sweep: \(choice.rawValue) loading")
            let t = CACurrentMediaTime()
            let m = try PerceptionModel(source: source, choice: choice)
            let loadMs = (CACurrentMediaTime() - t) * 1000
            input = "\(m.inputWidth)x\(m.inputHeight)"

            let pixelFormat = m.mlModel.modelDescription.inputDescriptionsByName["image"]?
                .imageConstraint?.pixelFormatType ?? kCVPixelFormatType_32BGRA
            let modelInput = try MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(pixelBuffer: try buffer(m.inputWidth, m.inputHeight, pixelFormat)),
            ])
            progress("sweep: \(choice.rawValue) predict")
            let predict = try time(warmup: warmup, runs: runs) { _ = try m.mlModel.prediction(from: modelInput) }

            let camera = try buffer(720, 1280, kCVPixelFormatType_32BGRA)
            progress("sweep: \(choice.rawValue) vision")
            let vision = try time(warmup: warmup, runs: runs) { try m.run(camera, orientation: .up) }
            rows.append(Row(unit: choice.rawValue, load_ms: loadMs, predict: predict, vision: vision))
        }
        let report = Report(model: source.name, device: DeviceState.model, input: input, warmup: warmup,
                            thermal_start: thermalStart, thermal_end: DeviceState.thermal(), rows: rows)

        let dir = ModelStore.documents.appendingPathComponent("bench", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let url = dir.appendingPathComponent("sweep_\(source.name)_\(stamp).json")
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(report).write(to: url)

        var summary = "predict p50 / vision p50 (ms)\n"
        for r in rows { summary += String(format: "%@  %.2f / %.2f\n", r.unit, r.predict.p50, r.vision.p50) }
        summary += "Saved Files > PocketVision > bench > \(url.lastPathComponent)"
        return (url, summary)
    }

    private static func time(warmup: Int, runs: Int, _ body: () throws -> Void) throws -> Timing {
        for _ in 0..<warmup { try body() }
        var ms = [Double]()
        ms.reserveCapacity(runs)
        for _ in 0..<runs {
            let s = CACurrentMediaTime()
            try body()
            ms.append((CACurrentMediaTime() - s) * 1000)
        }
        ms.sort()
        func pct(_ q: Double) -> Double { ms[min(ms.count - 1, Int(q * Double(ms.count - 1) + 0.5))] }
        return Timing(p50: pct(0.5), p95: pct(0.95), mean: ms.reduce(0, +) / Double(ms.count), n: ms.count)
    }

    /// A mid-grey test buffer; latency does not depend on image content.
    private static func buffer(_ w: Int, _ h: Int, _ format: OSType) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:],
                                    kCVPixelBufferMetalCompatibilityKey as String: true]
        guard CVPixelBufferCreate(nil, w, h, format, attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else {
            throw NSError(domain: "PocketVision", code: 6, userInfo: [NSLocalizedDescriptionKey: "pixel buffer \(w)x\(h)"])
        }
        CVPixelBufferLockBaseAddress(pb, [])
        if let base = CVPixelBufferGetBaseAddress(pb) {
            memset(base, 128, CVPixelBufferGetDataSize(pb))
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        return pb
    }
}
