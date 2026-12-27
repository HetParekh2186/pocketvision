import AVFoundation
import MetalKit
import SwiftUI

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspectFill
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

struct OverlayView: UIViewRepresentable {
    let model: AppModel

    func makeUIView(context: Context) -> MTKView {
        let v = MTKView()
        v.colorPixelFormat = .bgra8Unorm
        v.framebufferOnly = true
        model.renderer = OverlayRenderer(view: v)
        return v
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}
}

struct Pill: ViewModifier {
    var color: Color = .black.opacity(0.6)
    func body(content: Content) -> some View {
        content.padding(.horizontal, 10).padding(.vertical, 6)
            .background(color, in: RoundedRectangle(cornerRadius: 12))
            .foregroundStyle(.white)
    }
}

struct ContentView: View {
    @StateObject private var model = AppModel()
    @State private var showTools = false

    var body: some View {
        GeometryReader { geo in
            ZStack {
                CameraPreview(session: model.camera.session).ignoresSafeArea()
                OverlayView(model: model).ignoresSafeArea().allowsHitTesting(false)

                VStack(spacing: 8) {
                    Image(systemName: "plus").font(.system(size: 34, weight: .light)).foregroundStyle(.white)
                    Text(model.distance).font(.title2.bold()).modifier(Pill())
                }

                VStack {
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(model.stats).font(.system(size: 12, design: .monospaced))
                            if !model.plan.isEmpty { Text(model.plan).font(.system(size: 11, design: .monospaced)) }
                        }
                        .modifier(Pill())
                        .onLongPressGesture { showTools = true }
                        Spacer()
                        if !model.warning.isEmpty {
                            Label(model.warning, systemImage: "exclamationmark.triangle.fill")
                                .font(.headline).modifier(Pill(color: Color(red: 0.86, green: 0.24, blue: 0.24).opacity(0.9)))
                        }
                    }
                    .padding(.horizontal)
                    Spacer()
                    if !model.status.isEmpty {
                        Text(model.status).font(.footnote).multilineTextAlignment(.center).modifier(Pill())
                    }
                    controls
                }
            }
            .onAppear {
                model.viewSize = geo.size
                model.start()
            }
            .onChange(of: geo.size) { _, s in model.viewSize = s }
        }
        .confirmationDialog("Benchmark tools", isPresented: $showTools) {
            Button("Compute sweep: time ALL / ANE / GPU / CPU") { model.runComputeSweep() }
            Button("Benchmark: 1000 frames (fixed video)") { model.runBenchmark(frames: 1050) }
            Button("Sustained run: 10 minutes (fixed video)") { model.runBenchmark(frames: 30 * 60 * 10) }
            Button("On-device eval: export outputs") { model.runEvalExport() }
            Button("Cancel", role: .cancel) {}
        }
        .preferredColorScheme(.dark)
        .statusBarHidden()
    }

    private var controls: some View {
        VStack(spacing: 10) {
            Picker("Overlay", selection: $model.mode) {
                ForEach(OverlayMode.allCases) { Text($0.label).tag($0) }
            }
            .pickerStyle(.segmented)
            HStack {
                Text("Blend")
                Slider(value: $model.blend, in: 0...1)
            }
            HStack {
                Picker("Model", selection: $model.selected) {
                    ForEach(model.models) { Text($0.name).tag($0.name) }
                }
                Picker("Compute", selection: $model.compute) {
                    ForEach(ComputeChoice.allCases) { Text($0.rawValue).tag($0) }
                }
                Spacer()
                Button("Calibrate 1 m") { model.calibrate() }.buttonStyle(.bordered)
            }
        }
        .padding()
        .background(.black.opacity(0.75))
        .foregroundStyle(.white)
    }
}
