public enum DistanceBand: String { case near = "NEAR", medium = "MEDIUM", far = "FAR", unknown = "–" }

public struct Obstacle: Equatable {
    /// Metres if metric or calibrated, otherwise nil.
    public let meters: Float?
    public let band: DistanceBand
    /// Robust-nearest value in model units (disparity for relative models).
    public let raw: Float
    public let className: String?
}

/// Nearest obstacle in a central region of interest. Same logic as the Android app's ObstacleMath.kt:
/// relative models output disparity (bigger = nearer) with unknown scale, so metres need a metric
/// model or a one-tap calibration (meters = scale / disparity); otherwise near / medium / far bands.
public final class ObstacleMath {
    public var metric: Bool
    public var scale: Float?
    private let roiFraction: Float
    private let percentile: Float
    private var scratch: [Float] = []
    private var refDisparity: Float = 0

    public static let nearMeters: Float = 1.0
    public static let mediumMeters: Float = 2.5

    public init(metric: Bool = false, scale: Float? = nil, roiFraction: Float = 0.3, percentile: Float = 0.95) {
        self.metric = metric
        self.scale = scale
        self.roiFraction = roiFraction
        self.percentile = percentile
    }

    public func nearest(depth: [Float], seg: [UInt8]?, width: Int, height: Int) -> Obstacle {
        let rw = max(1, Int(Float(width) * roiFraction))
        let rh = max(1, Int(Float(height) * roiFraction))
        let x0 = (width - rw) / 2
        let y0 = (height - rh) / 2
        if scratch.count < rw * rh { scratch = [Float](repeating: 0, count: rw * rh) }
        var n = 0
        var counts = [Int](repeating: 0, count: Classes.count)
        for y in y0..<(y0 + rh) {
            for x in x0..<(x0 + rw) {
                let i = y * width + x
                let cls = seg.map { Int($0[i]) } ?? Classes.wall
                if cls < Classes.count && !Classes.isObstacle(cls) { continue }
                if cls < Classes.count { counts[cls] += 1 }
                let v = depth[i]
                if v.isFinite && v > 0 { scratch[n] = v; n += 1 }
            }
        }
        if n == 0 { return Obstacle(meters: nil, band: .unknown, raw: 0, className: nil) }
        let q = metric ? 1 - percentile : percentile
        let raw = ObstacleMath.quickSelect(&scratch, n, Int(Float(n - 1) * q))
        let meters: Float? = metric ? raw : scale.map { $0 / raw }
        var top: Int?
        if let m = counts.max(), m > 0 { top = counts.firstIndex(of: m) }
        return Obstacle(meters: meters, band: band(meters, raw), raw: raw, className: top.map { Classes.names[$0] })
    }

    /// Calibrate a relative model: the current nearest obstacle is `knownMeters` away.
    public func calibrate(_ current: Obstacle, knownMeters: Float = 1) {
        if !metric && current.raw > 0 { scale = current.raw * knownMeters }
    }

    private func band(_ meters: Float?, _ raw: Float) -> DistanceBand {
        if let m = meters {
            return m < ObstacleMath.nearMeters ? .near : (m < ObstacleMath.mediumMeters ? .medium : .far)
        }
        // Uncalibrated: compare to a slowly-updated scene reference (EMA of the robust nearest value).
        refDisparity = refDisparity == 0 ? raw : 0.98 * refDisparity + 0.02 * raw
        let r = raw / max(refDisparity, 1e-6)
        return r > 1.5 ? .near : (r > 0.8 ? .medium : .far)
    }

    /// k-th smallest of a[0..<n], in place, no allocation.
    public static func quickSelect(_ a: inout [Float], _ n: Int, _ k: Int) -> Float {
        var lo = 0
        var hi = n - 1
        let kk = min(max(k, 0), n - 1)
        while lo < hi {
            let pivot = a[(lo + hi) / 2]
            var i = lo
            var j = hi
            while i <= j {
                while a[i] < pivot { i += 1 }
                while a[j] > pivot { j -= 1 }
                if i <= j { a.swapAt(i, j); i += 1; j -= 1 }
            }
            if kk <= j { hi = j } else if kk >= i { lo = i } else { return a[kk] }
        }
        return a[kk]
    }
}
