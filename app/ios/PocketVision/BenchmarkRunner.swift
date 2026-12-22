import AVFoundation
import Foundation
import PocketVisionCore
import QuartzCore
import Vision

/// Benchmark mode: plays the fixed recorded video (Files app -> On My iPhone -> PocketVision ->
/// bench.mp4 or bench.mov) instead of the camera, runs N frames (looping for sustained runs) and
/// writes one CSV row per frame to Documents/bench/. Same columns as the Android app.
///
/// Vision does crop/scale inside the model call, so preprocess_ms is 0 and model_ms includes it.
/// Video decode is outside the timed region.
enum BenchmarkRunner {
    static func videoURL() -> URL? {
        ["bench.mp4", "bench.mov", "bench/bench.mp4"].map { ModelStore.documents.appendingPathComponent($0) }
            .first { FileManager.default.fileExists(atPath: $0.path) }
    }

    static func run(processor: FrameProcessor, frames: Int, progress: @escaping (Int, Int) -> Void) throws -> URL {
        guard let m = processor.model else { throw NSError(domain: "PocketVision", code: 2, userInfo: [NSLocalizedDescriptionKey: "no model loaded"]) }
        guard let video = videoURL() else {
            throw NSError(domain: "PocketVision", code: 3, userInfo: [NSLocalizedDescriptionKey: "Put bench.mp4 in Files > On My iPhone > PocketVision"])
        }
        let dir = ModelStore.documents.appendingPathComponent("bench", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let out = dir.appendingPathComponent("\(m.source.name)_\(m.choice.rawValue.replacingOccurrences(of: "+", with: ""))_\(stamp).csv")
        var csv = BenchmarkCsv.header + "\n"
        csv.reserveCapacity(frames * 90)

        let asset = AVURLAsset(url: video)
        guard let track = asset.tracks(withMediaType: .video).first else {
            throw NSError(domain: "PocketVision", code: 4, userInfo: [NSLocalizedDescriptionKey: "no video track"])
        }
        let orientation = orientationOf(track.preferredTransform)
        var reader = try makeReader(asset, track)
        let t0 = CACurrentMediaTime()
        var i = 0
        while i < frames {
            guard let sample = reader.1.copyNextSampleBuffer() else {
                reader.0.cancelReading()
                reader = try makeReader(asset, track) // loop the video for sustained runs
                continue
            }
            guard let pb = CMSampleBufferGetImageBuffer(sample) else { continue }
            let start = CACurrentMediaTime()
            try m.run(pb, orientation: orientation)
            let tModel = CACurrentMediaTime()
            processor.postprocess(m, start: start)
            let end = CACurrentMediaTime()
            csv += BenchmarkCsv.row(frame: i, tMs: (end - t0) * 1000, preMs: 0, modelMs: (tModel - start) * 1000,
                                    postMs: (end - tModel) * 1000, frameMs: (end - start) * 1000, unit: m.choice.rawValue,
                                    thermal: DeviceState.thermal(), appMemoryMb: DeviceState.footprintMB(),
                                    batteryPct: DeviceState.batteryPct()) + "\n"
            if i % 50 == 0 { progress(i, frames) }
            i += 1
        }
        reader.0.cancelReading()
        try csv.write(to: out, atomically: true, encoding: .utf8)
        return out
    }

    private static func makeReader(_ asset: AVAsset, _ track: AVAssetTrack) throws -> (AVAssetReader, AVAssetReaderTrackOutput) {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        reader.startReading()
        return (reader, output)
    }

    private static func orientationOf(_ t: CGAffineTransform) -> CGImagePropertyOrientation {
        switch Int((atan2(t.b, t.a) * 180 / .pi).rounded()) {
        case 90: return .right
        case -90: return .left
        case 180, -180: return .down
        default: return .up
        }
    }
}

/// On-device accuracy: run Documents/eval/*.png (staged by `pv push-eval --no-push`, copied in with
/// the Files app) through the exact on-phone path and write raw outputs for `pv device-eval`.
enum EvalExporter {
    static func run(processor: FrameProcessor, progress: @escaping (Int, Int) -> Void) throws -> URL {
        guard let m = processor.model else { throw NSError(domain: "PocketVision", code: 2, userInfo: [NSLocalizedDescriptionKey: "no model loaded"]) }
        let inDir = ModelStore.documents.appendingPathComponent("eval")
        let images = ((try? FileManager.default.contentsOfDirectory(at: inDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { ["png", "jpg", "jpeg"].contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !images.isEmpty else {
            throw NSError(domain: "PocketVision", code: 5, userInfo: [NSLocalizedDescriptionKey: "Put eval images in Files > PocketVision > eval"])
        }
        let outDir = ModelStore.documents.appendingPathComponent("eval_out/\(m.source.name)", isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        for (k, url) in images.enumerated() {
            try m.run(VNImageRequestHandler(url: url, options: [:]))
            let id = url.deletingPathExtension().lastPathComponent
            let depthData = m.depth.withUnsafeBufferPointer { Data(buffer: $0) } // little-endian float32
            try depthData.write(to: outDir.appendingPathComponent("\(id).depth.f32"))
            try Data(m.seg).write(to: outDir.appendingPathComponent("\(id).seg.u8"))
            progress(k + 1, images.count)
        }
        let meta = "width=\(m.outW)\nheight=\(m.outH)\ninput_width=\(m.inputWidth)\ninput_height=\(m.inputHeight)\nunit=\(m.choice.rawValue)\ncrop=center\ndevice=\(DeviceState.model)\n"
        try meta.write(to: outDir.appendingPathComponent("meta.txt"), atomically: true, encoding: .utf8)
        return outDir
    }
}
