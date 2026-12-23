# Pushing Meta’s Muse Glimmer 30B past 100 tokens/s on a three-year-old MacBook Pro

[Meta reports 55.6 tokens per second](https://research.meta.ai/blog/muse-glimmer-1-5) for [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), a dense 30B Transformer, on Apple’s M5 Max using a 128-token input, batch size one, eight verification positions, and acceptance rates averaged from separate reasoning and agent traces. I wanted to sustain 100 tokens/s on my three-year-old 48 GB M3 Max using a decoder written in Swift 6.4 and Metal 4.

Some prompts crossed 100. On a two-bullet bug summary, Muse averaged 106.75 token IDs/s and cleared 100 in 16 of 18 runs. Across the full 14-prompt English panel over 21 minutes, it stopped at **78.16 post-first token IDs/s**, with 252 of 252 outputs matching my quantized reference. Trying to close the remaining 21.8 tokens/s showed which bottlenecks belong to the runtime and which were fixed before training ended.

https://github.com/user-attachments/assets/e02eb39a-d8b6-42f6-b2a6-226be23a4b05

*Separate 45-second real-time capture on a 48 GB M3 Max running the native Swift coding agent. The table-generation turn averaged 109.66 tokens/s.*

At 20 tokens/s, a thousand tokens of agent reasoning and tool calls take 50 seconds, long enough to switch terminals and lose context. At 100 tokens/s, they take ten seconds. Ten milliseconds per token was my target.

Before writing a line of Metal, the arithmetic said that target was out of reach. In [OsaurusAI’s JANGH2 checkpoint](https://huggingface.co/OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2), the 2-bit feed-forward weights across all 52 layers occupy 5.18 GB. Adding 8-bit attention projections, the 202,048-row output head, and quantization metadata brings the main weight matrices to 11.32 GB. Reading those matrices once per token at 100 tokens/s would demand **1,132 GB/s** of memory bandwidth. My [40-core M3 Max](https://support.apple.com/en-us/117736) peaks at **400 GB/s**, leaving a 732 GB/s deficit under one-token-per-read arithmetic.

![M3 Max peak of 400 GB/s versus 1,132 GB/s required if the main matrices are read once per token](./assets/01-bandwidth.png)

## Dense weight reuse under speculative decoding

Moving work across CPU, GPU, and Neural Engine cannot add bandwidth because all three share the same 400 GB/s unified memory bus. The only way past 400 GB/s is to amortize each weight read across multiple tokens.

In speculative decoding, a small [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) drafts candidate tokens in parallel and the 30B model checks them in one forward pass. On my earlier port of [Inkling-2-Mini](https://huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon), a 128-expert mixture of experts, longer drafts worked against me: expanding verification from four positions to eight raised distinct experts loaded per sampled layer from 21.7 to 33.1.

Muse is dense, reversing that tradeoff. Position five uses the exact same feed-forward matrices as positions one through four. Once a weight tile sits in registers, the GPU multiplies it against eight or sixteen candidate positions without fetching extra matrices from DRAM. The catch is paying the full block check even when only one guess survives.

I built the text decoder in Swift 6.4 and Metal 4 with zero Python or MLX at runtime, packing both the 2-bit JANGH2 MLP weights (`Muse-MMA-v1`, 4.8 GB) and the 261 Q8 attention and head projections (`q8-bank`, 5.7 GB) into Apple9 8x8 SIMD-group lane order with zero re-quantization. Inside `Shaders/MuseMetal4Variants.metal`, each lane fetches a `half2` pair of candidate activations in one load, decodes four 2-bit JANGH2 weights per byte through a 256-entry `half4` lookup table, and accumulates both gate and up projections in `simdgroup_multiply_accumulate`:

```metal
// Shaders/MuseMetal4Variants.metal (2-bit JANGH2 MLP, paired load)
#pragma unroll
for (uint j = 0; j < 4; j++) {
    simdgroup_half8x8 v[2];
    half2 z0 = ((device const half2*)x)[(base / 8 + 2 * j + 0) * 32 + lane];
    v[0].thread_elements()[0] = z0[0]; v[0].thread_elements()[1] = z0[1];
    half2 z1 = ((device const half2*)x)[(base / 8 + 2 * j + 1) * 32 + lane];
    v[1].thread_elements()[0] = z1[0]; v[1].thread_elements()[1] = z1[1];
    #pragma unroll
    for (uint t = 0; t < Tiles; t++) {
        half4 ga = lut[(a[t] >> (j * 8)) & 255];
        half4 ua = Pair ? lut[(b[t] >> (j * 8)) & 255] : 0.h;
        #pragma unroll
        for (uint h = 0; h < 2; h++) {
            simdgroup_half8x8 w;
            w.thread_elements()[0] = ga[2 * h];
            w.thread_elements()[1] = ga[2 * h + 1];
            simdgroup_multiply_accumulate(g[t], w, v[h], g[t]);
            if (Pair) {
                w.thread_elements()[0] = ua[2 * h];
                w.thread_elements()[1] = ua[2 * h + 1];
                simdgroup_multiply_accumulate(u[t], w, v[h], u[t]);
            }
        }
    }
}
```

Packing activation pairs into adjacent memory slots kept the 8-position verification kernel around 49 ms in isolated checks, with sub-1% variance across layout variants. Next I measured how many tokens Muse kept per round on real prompts.

## Two prompts, a 2.34x decode gap, and the visible-token paradox

I ran 14 short English prompts 18 times each over 21 minutes with fresh context between requests, greedy decoding, low reasoning effort, adaptive 8/16-position verification, and a 128,000-token English draft shortlist. Post-first decode counts every emitted token ID after the first token, including hidden reasoning and end markers. Visible throughput divides only the tokens displayed on screen by total request wall time, including prefill.

Here are the slowest and fastest prompts on the exact same machine:

| Prompt (18-run mean) | Round cost (IDs) | Decode IDs/s | Visible tok/s |
| --- | --- | --- | --- |
| Crane operator museum story | 65.05 ms (2.97) | 45.65 | 15.94 |
| Two-bullet bug fix summary | 67.91 ms (7.25) | 106.75 | 15.63 |

The bug summary cleared 100 IDs/s in 16 of 18 runs despite costing slightly more per round than the story, because Muse kept 7.25 tokens per round instead of 2.97 and finished in 16 rounds instead of 66.

A separate profiling trace reproduced both answers token for token so I could inspect exact round cost. Round 15 of the summary checked a 16-position block in 111.90 ms and advanced 16 tokens in one pass (about 7.0 ms per token), from the last three letters of *testers* through most of the second bullet. Round 65 of the story checked an 8-position block in 71.35 ms across all 52 layers and kept one token: a space and the letters *win*. Finishing *winch* required another full pass through all 52 layers.

![Round 15 of the bug summary advanced 16 tokens while Round 65 of the crane story advanced one token](./assets/02-verify.png)

Now check the last column. The summary decoded 2.34x faster than the story after the first token, yet both delivered roughly 16 visible tokens/s to the reader, 15.63 versus 15.94. The summary finished in 2.11 seconds on average, and for the first 1.87 seconds the screen stayed blank during prompt processing and hidden reasoning. The story took 5.33 seconds total with 2.78 seconds to the first visible word, emitting 85 visible tokens versus 33. Across all 14 prompts, post-first decode averaged 78.16 IDs/s, holding 77.93 over the final 10 minutes, while visible throughput averaged 11.81 tokens/s.

Those two rows explain why I do not treat 78.16 versus Meta’s 55.6 on M5 Max as a hardware ranking. Changing the prompt on one Mac moved decode throughput by 2.34x, and Meta used different weights, a 128-token input, fixed eight-position checks, and separate task traces.

## The faster Metal kernel that lost 17.1%

In a separate timed profiling trace of the 14 prompts, target verification consumed 84.3% of decode time, with the 52 MLP blocks alone taking 60.5% of timed verifier GPU dispatches. In a separate paper calculation holding every token decision fixed and setting all non-verification work to zero, the ceiling was 92.69 IDs/s. Making the drafter free could not reach 100.

I looked inside the GPU counters on Apple9. In a synthetic matrix benchmark, pure `simdgroup_multiply_accumulate` pegged FP32 utilization at 98.6% while leaving FP16 at 0.0%, reaching 13.87 TFLOP/s in profiler replay. Splitting SIMD groups between matrix multiplies and `half4` vector FMAs drove both pipes to 76.8% concurrently, lifting synthetic replay to **21.45 TFLOP/s** (+55%).

![Synthetic Apple9 GPU counter replay jumped from 13.87 to 21.45 TFLOP/s when FP32 and FP16 ran together](./assets/03-gpu-counters.png)

On actual JANGH2 weights across all 52 layers, isolated eight-position gate and up projections fell from 18.30 ms to 16.24 ms.

Then I timed the full decoder in a separate four-run ABBA comparison on the 14 prompts, placing the original build first and last and generating the exact same 4,374 post-first IDs in every run:

![Four-run ABBA full decoder test: original runs at 66.09 and 57.09 IDs/s bracket experimental runs at 51.62 and 50.00](./assets/04-decoder.png)

Pooling decode time by build, the experimental kernels **lost 17.1% in full decode throughput**, dropping from 61.26 to 50.79 IDs/s. Mean GPU clocks were lower in both middle runs, 696 MHz and 688 MHz versus 947 MHz and 790 MHz for the original build. Because frequency was not locked, these four runs do not isolate causality on their own. The engineering call was clear: I threw out the new kernels and kept the original build. The shaders and raw ABBA logs live in `experiments/apple9-dual-pipe/` for anyone testing on a Mac Studio or M4/M5 Max.

## Turning the kept runtime into a daily coding agent

With the original kernels retained, host overhead and cold prompt waits mattered more than another half-millisecond inside Metal. Most local setups run an agent in Node.js or Python talking to a separate inference server over localhost HTTP. Instead, I adapted [xibbon/PiSwift](https://github.com/xibbon/PiSwift), `PiSwiftTui`, and `MiniTui`, the MIT-licensed Swift port of Mario Zechner’s [pi-coding-agent](https://github.com/badlogic/pi-mono) (`pi-mono`), which upstream only talks to cloud APIs, and wired `PiSwiftMuse` directly into the same process. That gave me one native binary with direct `MTLBuffer` access and zero Node.js, Python, or HTTP bridge.

Adapting `PiSwift` for a local 30B Metal 4 engine required three concrete changes inside the host itself. First, I implemented Muse’s native `chat_template` router for `to=self` reasoning, `to=user` answers, and `<atem:function_calls>` tool calls, paired with a zero-reset repetition loop guard and updatable TUI tool cards so streamed tool headers do not freeze empty. Second, I replaced upstream’s 23,847-line static `ModelsData.swift` dictionary literal with a bundled `models-data.json` file, removing the `-Onone` workaround that had stalled Swift 6.4 Release builds past 180 s; full Release WMO `-O` dropped to 76.9 s and the binary shrank from 76.1 MB to 69 MB. Third, I added a zero-`sudo` two-line IOKit HUD reading `IOAccelerator` GPU utilization and Apple Silicon HID temperature, which immediately exposed why background `xcodebuild` runs were dropping M3 Max GPU clocks from 1,398 MHz to 800 MHz and cutting decode speed by 43%. Full adaptation details live in [PiMuseApp/README.md](https://github.com/alexpospekhov/muse-glimmer-apple-silicon/blob/main/PiMuseApp/README.md).

Memory layout mattered just as much. Muse combines 39 local sliding-window layers of 2,048 tokens with 13 global attention layers. Preallocating all 13 global layers at the 524,288 logical cap reserves 13.0 GiB of empty KV memory at startup and crowds a 48 GB laptop.

Instead, the Swift runtime initializes global KV at 32,768 positions, or 0.81 GiB, and grows when idle by allocating a larger buffer, copying the populated prefix into it, and updating one Metal residency set. That growth is a prefix copy rather than zero-copy, and machine-wide wired memory differs from process footprint. The agent also saves active target and drafter KV state to SSD in `.m4apc` snapshots keyed by project directory.

To test cold restarts, I restarted the Swift coding agent from scratch and asked Muse to read the JSON file containing the four ABBA runs. After model load, the fresh process restored 288 MB of KV state from SSD in 88.3 ms and reused 1,379 of 1,402 prompt tokens. Turn one decoded at **101.53 tokens/s** to call the file reader; turn two ingested the file contents and returned all four rates to three decimal places at **97.33 tokens/s**. Muse did not make the kernel decision; it read the results file I had already acted on.

## How this was measured and open limits

Source code for the standalone `MuseMetal4` library, native `PiMuseApp` coding agent, offline lossless packers, and primary receipts lives in [alexpospekhov/muse-glimmer-apple-silicon](https://github.com/alexpospekhov/muse-glimmer-apple-silicon) under [MITNC-1.0](https://github.com/the-shop/mitnc) (`LicenseRef-MITNC-1.0`, with upstream MIT notices preserved in `PiMuseApp/`). Pre-packed Metal 4 banks (`Muse-MMA-v1` and `q8-bank`, 10.5 GB total) with `SHA256SUMS` live in [alexpospekhov/Muse-Glimmer-1.5-30B-Apple-Silicon-Metal4](https://huggingface.co/alexpospekhov/Muse-Glimmer-1.5-30B-Apple-Silicon-Metal4) under `MITNC-1.0` alongside [OsaurusAI’s JANGH2 checkpoint](https://huggingface.co/OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2) inside the [Muse Glimmer 1.5 30B for Apple Silicon collection](https://huggingface.co/collections/alexpospekhov/muse-glimmer-15-30b-for-apple-silicon-6b2b93f120d78c844d93f5b9).

All measurements ran on one 48 GB M3 Max MacBook Pro (40-core GPU) on macOS 27.3, Xcode 27.3, and Swift 6.4. Five tests stay separate and should not be blended: the 21-minute panel at 78.16 IDs/s, the 4-run ABBA check at -17.1%, the cold SSD restore at 88.3 ms and 101.53 / 97.33 tokens/s, the 45-second Ghostty video at 109.66 tokens/s on its table turn, and a separate 20-task coding-agent evaluation where the agent passed 16 of 20 tasks at 82.8 median tokens/s with one function-calling example averaging 128.3 tokens/s. The 524,288 logical cap sets ring geometry and growth limits rather than establishing a full-window test, and v1.0 is text-only without the vision tower.

## Whose limit did I find?

I missed my sustained target. Across the full English panel, Muse averaged 5.47 new token IDs every 70 milliseconds. Reaching 100 IDs/s at that round cost required seven.

Early in the project, I tested whether the trained model could be slimmed down post-hoc. On Meta’s BF16 weights on CPU, Block 34 produced the smallest relative residual shift among the 52 full Transformer blocks on my sample, yet bypassing just that single block still changed 5 of 63 next-token choices. That aligns with [LayerSkip](https://huggingface.co/papers/2404.16710): skipping layers in a model trained to use all of them degrades output, whereas training early layers to predict next tokens changes what early exit can buy. Retraining a different architecture remains untested here.

Inside Xcode, I could choose which two activations sat side by side in a Metal register lane and whether global KV started at 32K or 512K. Before I opened the editor, someone else chose 52 dense layers, feed-forward widths of 19,968, and a training objective that never priced a 70-millisecond round on a laptop.

How much of what we treat as the limit of Apple Silicon comes from testing the same family of architectures on it? If we started from the physical cost of a correct answer on the laptop sitting on this desk and worked backwards into training, what would we build?

Would it even be a Transformer?
