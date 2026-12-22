import MetalKit
import QuartzCore

enum OverlayMode: Int, CaseIterable, Identifiable {
    case depth = 0, classes = 1, floor = 2
    var id: Int { rawValue }
    var label: String { ["Depth", "Classes", "Floor"][rawValue] }
}

private struct Uniforms {
    var scale: SIMD2<Float>
    var alpha: Float
    var warn: Float
    var mode: Int32
}

/// Draws model outputs over the camera preview. All per-pixel work is in Shaders.metal; the CPU
/// only normalises the small output map (e.g. 64x64). submit() may be called from any thread.
final class OverlayRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private var depthTex: MTLTexture?
    private var segTex: MTLTexture?
    private let lock = NSLock()
    private var backDepth: [UInt8] = []
    private var backSeg: [UInt8] = []
    private var w = 0, h = 0
    private var backStart: Double = 0
    private var dirty = false

    var mode: OverlayMode = .depth
    var alpha: Float = 0.6
    var floorWarning = false
    var halfSize = SIMD2<Float>(1, 1)
    /// (frame start, GPU finished drawing) in CACurrentMediaTime seconds.
    var onDrawn: ((Double, Double) -> Void)?

    init?(view: MTKView) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else { return nil }
        self.device = device
        self.queue = queue
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "overlay_vertex")
        desc.fragmentFunction = library.makeFunction(name: "overlay_fragment")
        desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
        guard let p = try? device.makeRenderPipelineState(descriptor: desc) else { return nil }
        pipeline = p
        super.init()
        view.device = device
        view.isOpaque = false
        view.layer.isOpaque = false
        view.backgroundColor = .clear
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        view.preferredFramesPerSecond = 60
        view.delegate = self
    }

    func submit(depth: [Float], seg: [UInt8], width: Int, height: Int, start: Double) {
        lock.lock(); defer { lock.unlock() }
        let n = width * height
        if backDepth.count != n { backDepth = [UInt8](repeating: 0, count: n) }
        var lo = Float.greatestFiniteMagnitude, hi = -Float.greatestFiniteMagnitude
        for v in depth { lo = min(lo, v); hi = max(hi, v) }
        let range = hi - lo < 1e-6 ? 1 : hi - lo
        for i in 0..<n { backDepth[i] = UInt8(clamping: Int((depth[i] - lo) / range * 255)) }
        backSeg = seg
        w = width
        h = height
        backStart = start
        dirty = true
    }

    private func texture(_ existing: MTLTexture?, _ width: Int, _ height: Int) -> MTLTexture? {
        if let t = existing, t.width == width, t.height == height { return t }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: width, height: height, mipmapped: false)
        d.usage = .shaderRead
        return device.makeTexture(descriptor: d)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        var start: Double = 0
        lock.lock()
        if dirty, w > 0 {
            depthTex = texture(depthTex, w, h)
            segTex = texture(segTex, w, h)
            let region = MTLRegionMake2D(0, 0, w, h)
            backDepth.withUnsafeBytes { depthTex?.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: w) }
            backSeg.withUnsafeBytes { segTex?.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: w) }
            start = backStart
            dirty = false
        }
        lock.unlock()
        guard let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
              let cmd = queue.makeCommandBuffer(), let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        if let d = depthTex, let s = segTex {
            var u = Uniforms(scale: halfSize, alpha: alpha, warn: floorWarning ? 1 : 0, mode: Int32(mode.rawValue))
            enc.setRenderPipelineState(pipeline)
            enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
            enc.setFragmentTexture(d, index: 0)
            enc.setFragmentTexture(s, index: 1)
            enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        }
        enc.endEncoding()
        cmd.present(drawable)
        if start > 0, let cb = onDrawn {
            cmd.addCompletedHandler { _ in cb(start, CACurrentMediaTime()) }
        }
        cmd.commit()
    }
}
