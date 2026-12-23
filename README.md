# Muse Glimmer 1.5 30B for Apple Silicon

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-DC2626?style=flat-square" alt="MITNC-1.0 License"></a>
  <img src="https://img.shields.io/badge/Swift-6.4-F97316?style=flat-square&logo=swift&logoColor=white" alt="Swift 6.4">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-111827?style=flat-square&logo=apple&logoColor=white" alt="Apple Silicon">
  <a href="https://huggingface.co/alexpospekhov/Muse-Glimmer-1.5-30B-Apple-Silicon-Metal4"><img src="https://img.shields.io/badge/Hugging%20Face-Weights%20(SHA256)-F59E0B?style=flat-square" alt="Hugging Face Weight Banks"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#measured-benchmarks-on-m3-max">Benchmarks</a> ·
  <a href="#native-coding-agent">PiMuseApp</a> ·
  <a href="./experiments/apple9-dual-pipe/README.md">Dual-Pipe Study</a> ·
  <a href="https://huggingface.co/blog/alexpospekhov/muse-glimmer-30b-apple-silicon">Technical Article</a>
</p>

---

Native Swift 6.4 and Metal 4 inference engine and PiSwift coding agent for Meta's dense 30B Transformer **Muse Glimmer 1.5** on Apple Silicon. It runs the 2-bit Hadamard-rotated JANGH2 MLP, lossless lane-packed Q8 attention and output head, and 5-layer DFlash-2 speculative drafter directly on Metal 4 with no Python, MLX, or Node.js at runtime.

On a three-year-old 48 GB M3 Max MacBook Pro under greedy decoding, low reasoning effort, and fresh context per prompt, the engine averaged 78.16 post-first token IDs/s across 14 English prompts over 21 minutes. That post-first figure counts hidden reasoning tokens and end markers, with 252/252 exact matches to the quantized reference. A two-bullet bug summary averaged 106.75 IDs/s and a three-sentence short story averaged 45.65 IDs/s. Counting only visible output over total request time including prefill gave 11.81 tokens/s across the panel.

https://github.com/user-attachments/assets/e02eb39a-d8b6-42f6-b2a6-226be23a4b05

*Separate 45-second real-time capture on a 48 GB M3 Max running the native Swift coding agent. The table-generation turn averaged 109.66 tokens/s.*

## Included components

| Component | Path | License | Role |
| --- | --- | --- | --- |
| Metal 4 runtime and CLI | [MuseMetal4](./MuseMetal4/) | MITNC-1.0 | Standalone SwiftPM library and muse-cli |
| Native coding agent | [PiMuseApp](./PiMuseApp/) | MITNC-1.0 + MIT | Native pi-coding-agent TUI with 2-line GPU HUD |
| Metal 4.1 shaders | [Shaders](./Shaders/) | MITNC-1.0 | Flattened Metal 4.1 variant and base kernels |
| Offline bank packers | [scripts](./scripts/) | MITNC-1.0 | Rebuild MLP and Q8 banks via Python and NumPy |
| Rejected dual-pipe study | [experiments](./experiments/apple9-dual-pipe/) | MITNC-1.0 | Apple9 F32+F16 synthetic probe vs ABBA regression |

## Quickstart

Requires an Apple Silicon Mac on macOS 26+ with Swift 6.4. All measurements below were recorded on a 48 GB M3 Max running macOS 27.3 and Xcode 27.3; smaller memory configurations have not been tested.

### 1. Download donor weights and pre-packed Metal 4 banks

```zsh
git clone https://github.com/alexpospekhov/muse-glimmer-apple-silicon.git
cd muse-glimmer-apple-silicon

hf download OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2 \
  --revision e937ba1ff7043485ab9b244a96e372ce455aa6f3 \
  --local-dir ./models/jangh2
hf download alexpospekhov/Muse-Glimmer-1.5-30B-Apple-Silicon-Metal4 \
  --local-dir ./models/metal4-banks
(cd ./models/metal4-banks && shasum -a 256 -c SHA256SUMS)
```

The pinned JANGH2 checkout supplies the base safetensors shards and dflash2/model.safetensors. The Metal 4 banks package includes the precompiled Muse.metallib and Variants.metallib libraries verified by SHA256SUMS.

If you prefer to build the 10.5 GB lossless banks offline using Python 3 and NumPy instead of downloading them, fetch only the small assets metadata folder first and run both packers:

```zsh
hf download alexpospekhov/Muse-Glimmer-1.5-30B-Apple-Silicon-Metal4 \
  --include "assets/*" --local-dir ./models/metal4-banks
python3 scripts/pack_mma.py --src ./models/jangh2 --assets ./models/metal4-banks/assets --out ./models/metal4-banks/Muse-MMA-v1
python3 scripts/pack_q8_bank.py --src ./models/jangh2 --assets ./models/metal4-banks/assets --out ./models/metal4-banks/q8-bank
```

To recompile the Metal 4.1 shaders from source with full Xcode installed, build into Shaders/build so the checksummed files in models/metal4-banks/assets stay untouched:

```zsh
zsh scripts/build_metallib.zsh ./Shaders/build
```

### 2. Build and run muse-cli or pi-coding-agent

Both executables default to adaptive B8/B16 DFlash-2 verification, greedy decoding at temperature 0, low reasoning effort, and the 128,000-token English draft shortlist for ASCII prompts.

```zsh
# Option A: Standalone Metal 4 CLI
(cd MuseMetal4 && swift build -c release -j 8)
PI_MUSE_MODEL_DIR="$PWD/models/jangh2" \
PI_MUSE_ROOT="$PWD/models/metal4-banks" \
  ./MuseMetal4/.build/release/muse-cli -p "Summarize five software bugs in two bullets."

# Option B: Native Swift coding agent with live GPU HUD and SSD KV cache
(cd PiMuseApp/PiSwiftTui && swift build -c release -j 8 --product pi-coding-agent)
PI_MUSE_MODEL_DIR="$PWD/models/jangh2" \
PI_MUSE_ROOT="$PWD/models/metal4-banks" \
  ./PiMuseApp/PiSwiftTui/.build/release/pi-coding-agent \
  --offline --provider apple-coreai --model muse-glimmer-1.5-30b-metal4
```

## Measured benchmarks on M3 Max

All measurements come from synchronous on-device receipts archived in [benchmarks](./benchmarks/) and documented in [BENCHMARKS.md](./BENCHMARKS.md). Decode rates count post-first token IDs/s including hidden reasoning and end markers.

| Test scope | Decode rate | Visible or task metric | Notes |
| --- | --- | --- | --- |
| EN14 sustained (14 x 18, 21 min) | 78.16 post-first IDs/s | 11.81 visible tokens/s | 252/252 exact to quantized ref |
| Fastest prompt (bug summary) | 106.75 IDs/s (7.25/round) | 15.63 visible tokens/s | Cleared 100 IDs/s in 16/18 runs |
| Slowest prompt (crane story) | 45.65 IDs/s (2.97/round) | 15.94 visible tokens/s | 65.05 ms/round vs 67.91 summary |
| Cold restart SSD KV (2 turns) | 101.53 / 97.33 tokens/s | 88.3 ms post-load (288 MB) | Reused 1,379/1,402 on 1 JSON |
| Separate 20-task agent suite | 82.8 median tokens/s | 16/20 passed | 1 BFCL example avg 128.3 tok/s |

![M3 Max bandwidth arithmetic for 100 tokens/s](./assets/01-bandwidth.png)

![One verification round on bug summary vs crane operator story](./assets/02-verify.png)

## Architecture and memory behavior

In JANGH2, the 52 feed-forward layers occupy 5.18 GB at 2 bits; adding 8-bit attention, output head, and metadata totals 11.32 GB. Checking 8 or 16 DFlash-2 candidates together reuses each loaded weight tile across the block rather than pulling in extra MoE experts.

Two lossless SIMD-lane banks eliminate runtime repacking: `Muse-MMA-v1` at 4.8 GB stores 2-bit codes in Apple9 8x8 fragment order, and `q8-bank` at 5.7 GB packs 260 Q8 attention projections plus the 202,048-row output head with a 128,000-token English shortlist permutation in `order.bin`.

Muse pairs 39 local sliding-window layers of 2,048 tokens with 13 global NoPE layers. Global KV starts at 32,768 positions, or 0.81 GiB, and grows on demand when idle by copying the populated prefix into a larger buffer and updating one Metal residency set. That growth is a prefix copy rather than zero-copy, and machine-wide wired memory differs from process footprint. Active target and drafter KV state can also persist to SSD in `.m4apc` snapshots so cold restarts reuse the cached prefix after model load.

## Native coding agent

The interactive agent in [PiMuseApp](./PiMuseApp/README.md) adapts [xibbon/PiSwift](https://github.com/xibbon/PiSwift), PiSwiftTui, and MiniTui, the MIT-licensed Swift port of Mario Zechner's pi-coding-agent, to run PiSwiftMuse directly in-process with no Node.js or HTTP bridge. Beyond wiring the Metal 4 decoder and official function-call protocol, the adaptation adds dynamic 32K to 524K global KV growth, project-keyed SSD KV persistence, a zero-sudo 2-line IOKit GPU utilization and thermal HUD, and bundled JSON model metadata that removes -Onone from Release Swift builds, cutting compile stalls from over 180 s to 76.9 s and shrinking the binary from 76.1 MB to 69 MB. See [PiMuseApp/README.md](./PiMuseApp/README.md) for the full breakdown of upstream origins and engineering changes.

## Negative results preserved

- **Apple9 F32+F16 dual-pipe MLP:** Driving FP32 matrix and FP16 vector pipes concurrently raised synthetic profiler replay from 13.87 to 21.45 TFLOP/s and cut isolated 52-layer 8-position gate and up projections from 18.30 to 16.24 ms. In full 4-run ABBA decode at 66.09, 51.62, 50.00, and 57.09 IDs/s, pooled decode throughput dropped 17.1%, from 61.26 to 50.79 IDs/s, alongside lower GPU clocks at 696 and 688 MHz vs 947 and 790 MHz. Fixed-clock causality remains untested, so original kernels were retained; shaders and receipts live in `experiments/apple9-dual-pipe/`.
- **Post-hoc block skipping:** Bypassing full Transformer block 34, which produced the smallest relative residual shift among the 52 blocks on our sample, changed 5 of 63 next-token choices on CPU BF16 weights in `benchmarks/e130_block34_summary.json`. Retraining a different architecture remains untested.

## Limitations

- Text-only inference; the vision tower is not wired in v1.0.
- The 524,288-token logical cap sets ring geometry and dynamic KV growth limits; it does not establish a full 524K context evaluation.
- Benchmarks on M3 Max cannot be ranked directly against Meta's 55.6 tokens/s M5 Max figure, which used a 128-token input, batch size 1, fixed 8-position verification, and acceptance rates from separate reasoning and agent traces; weights, prompts, and verification schedules differ.
- All measurements were recorded on one 48 GB M3 Max MacBook Pro with 11.32 GB of main weight matrices and 0.81 GiB initial global KV; smaller unified-memory Macs remain untested.

## License and citation

All original code, Metal 4 shaders, packers, benchmarks, documentation, and `PiMuseApp/` adaptations are source-available under the MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`) in [LICENSE](./LICENSE). Upstream `xibbon/PiSwift`, `xibbon/PiSwiftTui`, and `xibbon/MiniTui` files retain their original MIT License notices in [PiMuseApp/PiSwift/LICENSE](./PiMuseApp/PiSwift/LICENSE). Full upstream attributions for Meta and OsaurusAI live in [NOTICE](./NOTICE), and citation metadata lives in [CITATION.cff](./CITATION.cff).
