// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "PocketVisionCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "PocketVisionCore", targets: ["PocketVisionCore"])],
    targets: [
        .target(name: "PocketVisionCore"),
        .testTarget(name: "PocketVisionCoreTests", dependencies: ["PocketVisionCore"]),
    ]
)
