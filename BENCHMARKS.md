# Muse Glimmer 1.5 30B benchmarks on M3 Max

All measurements below were recorded synchronously on one 48 GB Apple M3 Max MacBook Pro (16 CPU cores, 40-core Apple9 GPU, 400 GB/s peak memory bandwidth, macOS 27.3, Xcode 27.3, Swift 6.4, Metal 4). Raw JSON and TSV receipts live in [benchmarks](./benchmarks/).

## 1. Sustained 14-prompt English panel (252 runs, 21 minutes)

Protocol (`benchmarks/e1474_report.json`): 14 short English prompts repeated 18 times each with fresh context between requests, greedy decoding, low reasoning effort, adaptive B8/B16 DFlash-2 verification, and a 128,000-token English draft shortlist. Post-first decode throughput counts all emitted token IDs after the first token, including hidden reasoning tokens and end markers.

| Metric | All 252 runs | Last 10 minutes (118 runs) |
| --- | --- | --- |
| Post-first decode throughput | 78.16 IDs/s | 77.93 IDs/s |
| Visible throughput (incl. prefill) | 11.81 tokens/s | 11.79 tokens/s |
| Median time to first visible token | 4,828.9 ms | 4,840.4 ms |
| Quantized reference parity | 252/252 exact | 118/118 exact |
| Whole-chip gross energy | 5.083 J/visible ID | 5.086 J/visible ID |
| Peak GPU temp / busy clock | 91.9 C / 1,239 MHz | 90.8 C / 1,233 MHz |

### Fastest vs slowest prompt on the same Mac

| Prompt (18-run mean) | Round cost | IDs/round | Decode IDs/s | Visible tok/s |
| --- | --- | --- | --- | --- |
| Crane operator museum story | 65.05 ms | 2.97 | 45.65 | 15.94 |
| Two-bullet bug fix summary | 67.91 ms | 7.25 | 106.75 | 15.63 |

The bug summary cleared 100 IDs/s in 16 of 18 runs and finished in 2.11 s on average (first visible word at 1.87 s). The crane story took 5.33 s (first visible word at 2.78 s). Both delivered roughly 16 visible tokens/s when prompt processing and hidden reasoning are counted.

A separate profiling trace reproduced both answers token for token: Round 15 of the summary checked 16 positions in 111.90 ms and advanced 16 IDs in one pass, while Round 65 of the story verified 8 positions in 71.35 ms across all 52 layers and advanced 1 ID (` win`), requiring another full 52-layer pass for `ch`.

## 2. Upper-bound calculation vs dual-pipe GPU experiment

In a separate timed profiling trace of the 14 prompts, verification consumed 84.3% of decode time, with the 52 MLP blocks alone taking 60.5% of timed verifier GPU dispatches. In a separate paper calculation holding every token decision fixed and setting all non-verification work to zero, the ceiling was 92.69 IDs/s.

| Stage | Receipt | Measured result |
| --- | --- | --- |
| Synthetic Apple9 probe | `benchmarks/e1576_counters.tsv` | 13.87 -> 21.45 TFLOP/s replay (F32+F16 76.8%) |
| Isolated 52-layer G8 MLP | `experiments/apple9-dual-pipe/` | 18.30 ms -> 16.24 ms on real JANGH2 weights |
| Full 4-run ABBA decode | `benchmarks/e1577_abba.json` | 61.26 -> 50.79 IDs/s pooled (-17.1%) |

| Run | Build | Mean GPU clock | Post-first IDs/s | Exact digests |
| --- | --- | --- | --- | --- |
| 1 | Original | 947.3 MHz | 66.09 | 14/14 |
| 2 | Experimental | 696.0 MHz | 51.62 | 14/14 |
| 3 | Experimental | 688.0 MHz | 50.00 | 14/14 |
| 4 | Original | 790.3 MHz | 57.09 | 14/14 |

GPU clocks varied across runs, so fixed-clock causality remains untested. We retained the original kernels.

## 3. Agent persistence, separate evaluation, and block-skip check

In a separate cold-process SSD KV restore test, after model load the agent restored 288 MB of KV state in 88.3 ms, reused 1,379 of 1,402 prompt tokens, and completed two turns reading `benchmarks/e1577_abba.json` at 101.53 and 97.33 tokens/s.

In a separate 20-task coding-agent evaluation using dynamic 32K growing global KV (prefix copy into a larger buffer updating one residency set; not zero-copy), the agent passed 16 of 20 tasks at 82.8 median tokens/s, with one BFCL example averaging 128.3 tokens/s. The 524,288 logical cap does not establish a full-window test.

The separate 45-second Ghostty capture ran at normal speed; its table-generation turn averaged 109.66 tokens/s.

On CPU BF16 weights (`benchmarks/e130_block34_summary.json`), bypassing full Transformer block 34 (the smallest relative residual update among the 52 blocks on our sample) changed 5 of 63 next-token predictions under both direct and centered final-norm conventions. Retraining a different architecture remains untested.

## Reproducibility scope

The shipped `muse-cli` and `pi-coding-agent` binaries run the exact production R444 Metal 4 schedule (adaptive B8/B16 DFlash-2, greedy temperature 0 default, low reasoning effort default, 128,000-token English shortlist, dynamic 32K global KV, and `.m4apc` SSD KV persistence). Historical multi-run harness logs for the 21-minute panel, ABBA comparison, synthetic GPU counters, and CPU BF16 block-skip check are archived verbatim in `benchmarks/` alongside the standalone `experiments/apple9-dual-pipe/` shaders.

## Hardware context note

Meta reports 55.6 tokens/s for Muse Glimmer 1.5 on an M5 Max using a 128-token input, batch size 1, fixed 8-position verification, and acceptance rates averaged across separate reasoning and agent traces. Quantization, prompts, and verification schedules differ, so our M3 Max figures are not a matched chip-to-chip speedup claim.
