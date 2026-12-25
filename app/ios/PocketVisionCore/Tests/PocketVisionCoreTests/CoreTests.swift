import XCTest
@testable import PocketVisionCore

final class ObstacleMathTests: XCTestCase {
    let w = 20, h = 20

    func scene(bg: Float, box: Float, cls: Int = Classes.wall) -> ([Float], [UInt8]) {
        var d = [Float](repeating: bg, count: w * h)
        var s = [UInt8](repeating: UInt8(Classes.wall), count: w * h)
        for y in 8..<12 { for x in 8..<12 { d[y * w + x] = box; s[y * w + x] = UInt8(cls) } }
        return (d, s)
    }

    func testUncalibratedRelativeGivesBandOnly() {
        let (d, s) = scene(bg: 0.2, box: 2.0)
        let o = ObstacleMath().nearest(depth: d, seg: s, width: w, height: h)
        XCTAssertNil(o.meters)
        XCTAssertEqual(o.raw, 2.0, accuracy: 1e-6)
    }

    func testCalibrationGivesMetres() {
        let m = ObstacleMath()
        let (d, s) = scene(bg: 0.5, box: 0.5)
        m.calibrate(m.nearest(depth: d, seg: s, width: w, height: h), knownMeters: 1)
        let (d2, s2) = scene(bg: 1.0, box: 1.0)
        let o = m.nearest(depth: d2, seg: s2, width: w, height: h)
        XCTAssertEqual(o.meters!, 0.5, accuracy: 1e-4)
        XCTAssertEqual(o.band, .near)
    }

    func testMetricUsesLowPercentile() {
        let (d, s) = scene(bg: 3, box: 0.8, cls: Classes.person)
        let o = ObstacleMath(metric: true).nearest(depth: d, seg: s, width: w, height: h)
        XCTAssertEqual(o.meters!, 0.8, accuracy: 1e-6)
        XCTAssertEqual(o.band, .near)
    }

    func testFloorIsNotAnObstacle() {
        let d = [Float](repeating: 5, count: w * h)
        let s = [UInt8](repeating: UInt8(Classes.floor), count: w * h)
        XCTAssertEqual(ObstacleMath().nearest(depth: d, seg: s, width: w, height: h).band, .unknown)
    }

    func testQuickSelectMatchesSort() {
        let a: [Float] = [5, 1, 4, 2, 3, 9, 0]
        for k in 0..<a.count {
            var c = a
            XCTAssertEqual(ObstacleMath.quickSelect(&c, c.count, k), a.sorted()[k])
        }
    }
}

final class FloorEdgeTests: XCTestCase {
    let w = 40, h = 40

    func seg(_ floorRows: Int) -> [UInt8] {
        (0..<(w * h)).map { $0 / w >= h - floorRows ? UInt8(Classes.floor) : UInt8(Classes.wall) }
    }

    func testClear() { XCTAssertEqual(FloorEdge().analyze(seg: seg(30), width: w, height: h).warning, .none) }
    func testFloorEnds() { XCTAssertEqual(FloorEdge().analyze(seg: seg(8), width: w, height: h).warning, .floorEnds) }

    func testFeetAtBottomIgnored() {
        var s = seg(30)
        for y in (h - 3)..<h { for x in 0..<w { s[y * w + x] = UInt8(Classes.person) } }
        XCTAssertEqual(FloorEdge().analyze(seg: s, width: w, height: h).warning, .none)
    }

    func testOneNoisyRowTolerated() {
        var s = seg(30)
        for x in 0..<w { s[(h - 8) * w + x] = UInt8(Classes.person) }
        XCTAssertEqual(FloorEdge().analyze(seg: s, width: w, height: h).warning, .none)
    }
    func testNoFloor() { XCTAssertEqual(FloorEdge().analyze(seg: seg(0), width: w, height: h).warning, .noFloor) }

    func testStairsPriority() {
        var s = seg(30)
        for y in (h - 12)..<(h - 8) { for x in 0..<w { s[y * w + x] = UInt8(Classes.stairs) } }
        XCTAssertEqual(FloorEdge().analyze(seg: s, width: w, height: h).warning, .stairsAhead)
    }
}

final class StatsTests: XCTestCase {
    func testPercentiles() {
        let s = RollingStats(capacity: 100)
        for i in 1...100 { s.add(Float(i)) }
        XCTAssertEqual(s.percentile(0.5), 50.5, accuracy: 1e-4)
        XCTAssertEqual(s.percentile(0.95), 95.05, accuracy: 1e-3)
        XCTAssertEqual(s.mean(), 50.5, accuracy: 1e-4)
    }

    func testFps() {
        let f = FpsMeter(window: 30)
        for i in 0..<30 { f.tick(Double(i) * 0.033) }
        XCTAssertEqual(f.fps(), 30.3, accuracy: 0.1)
    }

    func testCsvMatchesHeader() {
        let row = BenchmarkCsv.row(frame: 3, tMs: 100, preMs: 0, modelMs: 9.5, postMs: 0.5, frameMs: 11,
                                   unit: "ALL", thermal: 0, appMemoryMb: 60, batteryPct: 88)
        XCTAssertEqual(row.split(separator: ",").count, BenchmarkCsv.header.split(separator: ",").count)
        XCTAssertTrue(row.hasPrefix("3,100.000,0.000,9.500"))
    }
}
