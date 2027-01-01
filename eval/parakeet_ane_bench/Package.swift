// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "ParakeetAneBench",
    platforms: [
        .macOS(.v14),
    ],
    dependencies: [
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            exact: "0.18.8",
            traits: []
        ),
    ],
    targets: [
        .executableTarget(
            name: "ParakeetAneBench",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            path: "Sources/ParakeetAneBench"
        ),
    ]
)
