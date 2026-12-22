import Foundation

/// Fixed-size rolling window with percentiles; no allocation after init.
public final class RollingStats {
    private var values: [Float]
    private var sorted: [Float]
    private var head = 0
    public private(set) var count = 0
    private let capacity: Int
    private let lock = NSLock()

    public init(capacity: Int = 120) {
        self.capacity = capacity
        values = [Float](repeating: 0, count: capacity)
        sorted = values
    }

    public func add(_ v: Float) {
        lock.lock(); defer { lock.unlock() }
        values[head] = v
        head = (head + 1) % capacity
        if count < capacity { count += 1 }
    }

    public func percentile(_ p: Float) -> Float {
        lock.lock(); defer { lock.unlock() }
        if count == 0 { return .nan }
        for i in 0..<count { sorted[i] = values[i] }
        sorted[0..<count].sort()
        let pos = p * Float(count - 1)
        let lo = Int(pos)
        let hi = min(lo + 1, count - 1)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - Float(lo))
    }

    public func mean() -> Float {
        lock.lock(); defer { lock.unlock() }
        if count == 0 { return .nan }
        var s: Float = 0
        for i in 0..<count { s += values[i] }
        return s / Float(count)
    }
}

/// Frames per second from frame timestamps (seconds) over a sliding window.
public final class FpsMeter {
    private var stamps: [Double]
    private var head = 0
    private var count = 0
    private let window: Int
    private let lock = NSLock()

    public init(window: Int = 30) {
        self.window = window
        stamps = [Double](repeating: 0, count: window)
    }

    public func tick(_ t: Double) {
        lock.lock(); defer { lock.unlock() }
        stamps[head] = t
        head = (head + 1) % window
        if count < window { count += 1 }
    }

    public func fps() -> Float {
        lock.lock(); defer { lock.unlock() }
        if count < 2 { return 0 }
        let newest = stamps[(head - 1 + window) % window]
        let oldest = stamps[(head - count + window) % window]
        let span = newest - oldest
        return span <= 0 ? 0 : Float(Double(count - 1) / span)
    }
}

/// One row per frame; same columns as the Android app, parsed by pocketvision/bench/device.py.
public enum BenchmarkCsv {
    public static let header = "frame,t_ms,preprocess_ms,model_ms,postprocess_ms,frame_ms,compute_unit," +
        "thermal_status,java_heap_mb,native_heap_mb,battery_pct"

    public static func row(frame: Int, tMs: Double, preMs: Double, modelMs: Double, postMs: Double, frameMs: Double,
                           unit: String, thermal: Int, appMemoryMb: Double, batteryPct: Int) -> String {
        // java_heap_mb has no iOS equivalent (0); native_heap_mb carries the app's physical footprint.
        let f = { (v: Double) in String(format: "%.3f", locale: Locale(identifier: "en_US_POSIX"), v) }
        return "\(frame),\(f(tMs)),\(f(preMs)),\(f(modelMs)),\(f(postMs)),\(f(frameMs)),\(unit),\(thermal),0,\(f(appMemoryMb)),\(batteryPct)"
    }
}
