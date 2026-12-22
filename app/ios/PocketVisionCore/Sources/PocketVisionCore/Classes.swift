/// The 12 classes, in the exact order of pocketvision/data/labels.py. Changing it breaks models.
public enum Classes {
    public static let names = [
        "floor", "wall", "ceiling", "door", "window", "table",
        "chair", "sofa", "bed", "person", "stairs", "other",
    ]
    public static let floor = 0
    public static let wall = 1
    public static let ceiling = 2
    public static let person = 9
    public static let stairs = 10
    public static let count = 12

    /// RGB palette, same as PALETTE in labels.py.
    public static let palette: [UInt8] = [
        76, 175, 80, 158, 158, 158, 224, 224, 224, 121, 85, 72, 3, 169, 244, 255, 152, 0,
        255, 235, 59, 156, 39, 176, 233, 30, 99, 244, 67, 54, 0, 188, 212, 96, 125, 139,
    ]

    /// Classes that count as an obstacle in the walking path.
    public static func isObstacle(_ c: Int) -> Bool { c != floor && c != ceiling }
}
