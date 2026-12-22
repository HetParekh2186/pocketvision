public enum FloorWarning: String {
    case none = "", stairsAhead = "Stairs ahead", floorEnds = "Floor ends ahead", noFloor = "No walkable floor"
}

public struct FloorStatus: Equatable {
    public let clearFraction: Float
    public let floorShare: Float
    public let warning: FloorWarning
}

/// Walkable-floor check on the segmentation map (same as FloorEdge.kt). Scans the bottom-centre
/// corridor upward; the floor "ends" at the first row with too few floor pixels.
public struct FloorEdge {
    let corridorWidth: Float
    let corridorHeight: Float
    let rowFloorMin: Float
    let minClear: Float
    let stairsMin: Float

    public init(corridorWidth: Float = 0.4, corridorHeight: Float = 0.5, rowFloorMin: Float = 0.5,
                minClear: Float = 0.35, stairsMin: Float = 0.05) {
        self.corridorWidth = corridorWidth
        self.corridorHeight = corridorHeight
        self.rowFloorMin = rowFloorMin
        self.minClear = minClear
        self.stairsMin = stairsMin
    }

    public func analyze(seg: [UInt8], width: Int, height: Int) -> FloorStatus {
        let cw = max(1, Int(Float(width) * corridorWidth))
        let x0 = (width - cw) / 2
        let rows = max(1, Int(Float(height) * corridorHeight))
        var clearRows = 0
        var ended = false
        var floor = 0
        var stairs = 0
        var total = 0
        for r in 0..<rows {
            let y = height - 1 - r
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
            if !ended && Float(rowFloor) >= rowFloorMin * Float(cw) { clearRows += 1 } else { ended = true }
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
