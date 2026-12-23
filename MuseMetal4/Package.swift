// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MuseMetal4",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "MuseMetal4", targets: ["MuseMetal4"]),
        .executable(name: "muse-cli", targets: ["muse-cli"]),
    ],
    targets: [
        .target(
            name: "MuseMetal4",
            swiftSettings: [
                .unsafeFlags(["-strict-concurrency=complete"]),
                .define("DIRECT_RESEARCH"),
            ]
        ),
        .executableTarget(
            name: "muse-cli",
            dependencies: ["MuseMetal4"],
            swiftSettings: [
                .unsafeFlags(["-strict-concurrency=complete"]),
            ]
        ),
    ],
    swiftLanguageModes: [.v6]
)
