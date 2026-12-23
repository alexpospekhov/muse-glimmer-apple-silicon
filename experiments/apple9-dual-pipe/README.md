# Apple9 dual-pipeline negative result (13.87 to 21.45 TFLOP/s synthetic vs -17.1% full decode)

This folder preserves the Metal 4 shaders behind our rejected 40-core Apple9 GPU dual-pipeline MLP experiment on a 48 GB M3 Max MacBook Pro.

## Summary of measured receipts

- **Synthetic GPU counter probe (`benchmarks/e1576_counters.tsv`):** Pure `simdgroup_mma` drove FP32 utilization to 98.6% and left FP16 at 0.0% (13.87 TFLOP/s profiler replay). Splitting SIMD groups between `simdgroup_mma` and `half4` vector FMAs drove both pipelines to 76.8% concurrently (21.45 TFLOP/s profiler replay, zero register spills, 0.0 max absolute error vs dyadic FP64).
- **Isolated 52-layer check (`DualBankV4.metal`):** Eight-position gate and up projections across all 52 layers dropped from 18.30 ms to 16.24 ms.
- **Full 4-run ABBA decode (`benchmarks/e1577_abba.json`):** Running original, experimental, experimental, and original builds (4,374 exact post-first IDs per run) yielded 66.09, 51.62, 50.00, and 57.09 IDs/s, a 17.1% loss in pooled decode throughput (61.26 to 50.79 IDs/s) for the experimental build. Mean GPU clocks were lower in both experimental runs (696 and 688 MHz vs 947 and 790 MHz); fixed-clock causality remains untested.

We retained the original single-pipe `Shaders/MuseMetal4Variants.metal` kernels for the shipped build.
