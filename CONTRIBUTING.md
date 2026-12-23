# Contributing

Issues and pull requests are welcome, especially benchmark measurements from other Apple Silicon Macs (M3 Max, M4 Max, M5 Max, Mac Studio) using the prompts and verification harness in `benchmarks/`.

## Guidelines

1. Keep `MuseMetal4` free of Python, MLX, or Node.js runtime dependencies.
2. Include exact hardware model, unified memory size, macOS and Xcode versions, and full decode vs visible throughput when reporting benchmark changes.
3. Verify `swift build -c release` and shader compilation (`scripts/build_metallib.zsh`) before submitting a PR.
4. Preserve upstream MIT notices in `PiMuseApp/` (`PiMuseApp/PiSwift/LICENSE`); contributions to this repository are licensed under `MITNC-1.0` (`LICENSE`).
