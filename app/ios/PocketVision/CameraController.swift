import AVFoundation
import QuartzCore

/// Back camera -> BGRA pixel buffers on the inference queue. Late frames are dropped, not queued,
/// so the overlay never lags the camera.
final class CameraController: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    var onFrame: ((CVPixelBuffer, Double) -> Void)?
    /// Upright frame size (portrait), for overlay alignment.
    private(set) var uprightSize = CGSize(width: 720, height: 1280)

    func configure(queue: DispatchQueue) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .hd1280x720
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(domain: "PocketVision", code: 1, userInfo: [NSLocalizedDescriptionKey: "no back camera"])
        }
        let input = try AVCaptureDeviceInput(device: device)
        if session.canAddInput(input) { session.addInput(input) }
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) { session.addOutput(output) }
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        uprightSize = CGSize(width: CGFloat(min(dims.width, dims.height)), height: CGFloat(max(dims.width, dims.height)))
    }

    func start() { DispatchQueue.global(qos: .userInitiated).async { self.session.startRunning() } }
    func stop() { session.stopRunning() }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        onFrame?(pb, CACurrentMediaTime())
    }
}
