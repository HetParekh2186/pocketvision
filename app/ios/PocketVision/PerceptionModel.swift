import CoreML
import Foundation
import Vision

/// Which compute units Core ML may use. Comparing ANE+CPU against GPU+CPU is how you show the
/// Neural Engine is actually doing the work (alongside the MLComputePlan op breakdown).
enum ComputeChoice: String, CaseIterable, Identifiable {
    case all = "ALL", neuralEngine = "ANE+CPU", gpu = "GPU+CPU", cpu = "CPU"
    var id: String { rawValue }
    var units: MLComputeUnits {
        switch self {
        case .all: return .all
        case .neuralEngine: return .cpuAndNeuralEngine
        case .gpu: return .cpuAndGPU
        case .cpu: return .cpuOnly
        }
    }
}

struct ModelSource: Identifiable, Hashable {
    let name: String
    let url: URL // .mlpackage or .mlmodelc
    var id: String { name }
}

enum ModelStore {
    /// Bundled Models/ folder (CI copies the release's .mlpackage files there) + Documents/models
    /// (drop models in via the Files app, no rebuild needed).
    static func discover() -> [ModelSource] {
        var dirs: [URL] = []
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("Models") { dirs.append(bundled) }
        dirs.append(documents.appendingPathComponent("models"))
        var out: [ModelSource] = []
        for dir in dirs {
            let items = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? []
            for url in items where ["mlpackage", "mlmodelc"].contains(url.pathExtension) {
                out.append(ModelSource(name: url.deletingPathExtension().lastPathComponent, url: url))
            }
        }
        // int8 first (the fastest), then fp16, then the rest
        func rank(_ n: String) -> Int { n.contains("int8") ? 0 : (n.contains("fp16") ? 1 : 2) }
        return out.sorted { (rank($0.name), $0.name) < (rank($1.name), $1.name) }
    }

    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    /// Compile .mlpackage -> .mlmodelc once and cache it in Application Support.
    static func compiled(_ url: URL) throws -> URL {
        if url.pathExtension == "mlmodelc" { return url }
        let cacheDir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("compiled", isDirectory: true)
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let dst = cacheDir.appendingPathComponent(url.deletingPathExtension().lastPathComponent + ".mlmodelc")
        let srcDate = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        let dstDate = (try? dst.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        if FileManager.default.fileExists(atPath: dst.path) && dstDate >= srcDate { return dst }
        let tmp = try MLModel.compileModel(at: url)
        try? FileManager.default.removeItem(at: dst)
        try FileManager.default.moveItem(at: tmp, to: dst)
        return dst
    }
}

enum PerceptionError: Error { case noResults, badOutput(String) }

/// Core ML model run through Vision: Vision centre-crops and scales the camera pixel buffer to the
/// model's image input on the GPU, so there is no per-pixel CPU preprocessing.
/// Outputs: depth (relative disparity) and seg (class ids, argmax export), both 1x1xhxw.
final class PerceptionModel {
    let source: ModelSource
    let choice: ComputeChoice
    let compiledURL: URL
    let mlModel: MLModel
    let inputWidth: Int
    let inputHeight: Int
    private let request: VNCoreMLRequest
    private(set) var outW = 0
    private(set) var outH = 0
    private(set) var depth: [Float] = []
    private(set) var seg: [UInt8] = []
    private var segF: [Float] = []

    init(source: ModelSource, choice: ComputeChoice) throws {
        self.source = source
        self.choice = choice
        compiledURL = try ModelStore.compiled(source.url)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = choice.units
        mlModel = try MLModel(contentsOf: compiledURL, configuration: cfg)
        let constraint = mlModel.modelDescription.inputDescriptionsByName["image"]?.imageConstraint
        inputWidth = constraint?.pixelsWide ?? 256
        inputHeight = constraint?.pixelsHigh ?? 256
        request = VNCoreMLRequest(model: try VNCoreMLModel(for: mlModel))
        request.imageCropAndScaleOption = .centerCrop
    }

    func run(_ pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) throws {
        try run(VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:]))
    }

    func run(_ handler: VNImageRequestHandler) throws {
        try handler.perform([request])
        guard let results = request.results as? [VNCoreMLFeatureValueObservation], !results.isEmpty else {
            throw PerceptionError.noResults
        }
        for r in results {
            guard let arr = r.featureValue.multiArrayValue else { continue }
            if r.featureName == "depth" {
                try read(arr, into: &depth)
            } else if r.featureName == "seg" {
                try read(arr, into: &segF)
                if seg.count != segF.count { seg = [UInt8](repeating: 0, count: segF.count) }
                for i in 0..<segF.count { seg[i] = UInt8(clamping: Int(segF[i] + 0.5)) }
            }
        }
    }

    /// Copy the last two dims of an MLMultiArray into a dense [Float], honouring strides (ANE
    /// outputs are often padded) and fp16 / fp32 storage.
    private func read(_ a: MLMultiArray, into out: inout [Float]) throws {
        let shape = a.shape.map { $0.intValue }
        let strides = a.strides.map { $0.intValue }
        guard shape.count >= 2 else { throw PerceptionError.badOutput("rank \(shape.count)") }
        let h = shape[shape.count - 2], w = shape[shape.count - 1]
        let sy = strides[strides.count - 2], sx = strides[strides.count - 1]
        if out.count != h * w { out = [Float](repeating: 0, count: h * w) }
        outH = h
        outW = w
        switch a.dataType {
        case .float32:
            a.withUnsafeBufferPointer(ofType: Float.self) { p in
                for y in 0..<h { for x in 0..<w { out[y * w + x] = p[y * sy + x * sx] } }
            }
        case .double:
            a.withUnsafeBufferPointer(ofType: Double.self) { p in
                for y in 0..<h { for x in 0..<w { out[y * w + x] = Float(p[y * sy + x * sx]) } }
            }
        case .float16:
            #if arch(arm64)
            a.withUnsafeBufferPointer(ofType: Float16.self) { p in
                for y in 0..<h { for x in 0..<w { out[y * w + x] = Float(p[y * sy + x * sx]) } }
            }
            #else
            for y in 0..<h { for x in 0..<w { out[y * w + x] = a[[0, 0, y, x] as [NSNumber]].floatValue } }
            #endif
        default:
            throw PerceptionError.badOutput("dtype \(a.dataType.rawValue)")
        }
    }

    /// Which device Core ML plans to run each op on ("compute-unit share" without Xcode Instruments).
    func computePlanSummary() async -> String {
        guard #available(iOS 17.4, *) else { return "compute plan needs iOS 17.4" }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = choice.units
        guard let plan = try? await MLComputePlan.load(contentsOf: compiledURL, configuration: cfg) else {
            return "compute plan unavailable"
        }
        guard case let .program(program) = plan.modelStructure, let main = program.functions["main"] else {
            return "compute plan: not an ML program"
        }
        var ane = 0, gpu = 0, cpu = 0
        func visit(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                if let usage = plan.deviceUsage(for: op) {
                    switch usage.preferred {
                    case .neuralEngine: ane += 1
                    case .gpu: gpu += 1
                    case .cpu: cpu += 1
                    @unknown default: break
                    }
                }
                for b in op.blocks { visit(b) }
            }
        }
        visit(main.block)
        let total = max(1, ane + gpu + cpu)
        return String(format: "ops: ANE %d%%  GPU %d%%  CPU %d%%  (%d)", 100 * ane / total, 100 * gpu / total, 100 * cpu / total, total)
    }
}
