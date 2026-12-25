public enum FloorWarning: String {
    case none = "", stairsAhead = "Stairs ahead", floorEnds = "Floor ends ahead", noFloor = "No walkable floor"
}

public struct FloorStatus: Equatable {
    public let clearFraction: Float
    public let floorShare: Float
    public let warning: FloorWarning
}

/// Walkable-floor check on the segmentation map (same as FloorEdge.kt). Scans the bottom-centre
/// corridor upward; the floor "ends" once more than `gapTolerance` of the image height in a row
/// has too few floor pixels. The bottom `skipBottom` rows are ignored: they hold the user's feet
/// and the frame edge, and one bad row there used to end the scan before it started.
public struct FloorEdge {
    let corridorWidth: Float
    let corridorHeight: Float
    let rowFloorMin: Float
    let minClear: Float
    let stairsMin: Float
    let skipBottom: Float
    let gapTolerance: Float

    public init(corridorWidth: Float = 0.4, corridorHeight: Float = 0.5, rowFloorMin: Float = 0.5,
                minClear: Float = 0.35, stairsMin: Float = 0.05, skipBottom: Float = 0.1,
                gapTolerance: Float = 0.04) {
        self.corridorWidth = corridorWidth
        self.corridorHeight = corridorHeight
        self.rowFloorMin = rowFloorMin
        self.minClear = minClear
        self.stairsMin = stairsMin
        self.skipBottom = skipBottom
        self.gapTolerance = gapTolerance
    }

    public func analyze(seg: [UInt8], width: Int, height: Int) -> FloorStatus {
        let cw = max(1, Int(Float(width) * corridorWidth))
        let x0 = (width - cw) / 2
        let skip = min(height - 1, Int(Float(height) * skipBottom))
        let rows = max(1, min(height - skip, Int(Float(height) * corridorHeight)))
        let maxGap = max(1, Int(Float(height) * gapTolerance))
        var clearRows = 0
        var gap = 0
        var ended = false
        var floor = 0
        var stairs = 0
        var total = 0
        for r in 0..<rows {
            let y = height - 1 - skip - r
            var rowFloor = 0
            for x in x0..<(x0 + cw) {
                switch Int(seg[y * width + x]) {
                case Classes.floor: rowFloor += 1
                case Classes.stairs: stairs += 1
                default: break
                }
            }
            floor += rowFloor
            total += cw
            if !ended {
                if Float(rowFloor) >= rowFloorMin * Float(cw) {
                    clearRows = r + 1
                    gap = 0
                } else {
                    gap += 1
                    if gap > maxGap { ended = true }
                }
            }
        }
        let clear = Float(clearRows) / Float(rows)
        let share = Float(floor) / Float(total)
        let warning: FloorWarning
        if Float(stairs) / Float(total) >= stairsMin { warning = .stairsAhead }
        else if share < 0.05 { warning = .noFloor }
        else if clear < minClear { warning = .floorEnds }
        else { warning = .none }
        return FloorStatus(clearFraction: clear, floorShare: share, warning: warning)
    }
}
