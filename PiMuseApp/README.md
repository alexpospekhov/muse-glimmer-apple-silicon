# PiMuseApp: native Swift coding agent for Muse Glimmer 1.5 30B

`PiMuseApp/` adapts [xibbon/PiSwift](https://github.com/xibbon/PiSwift), `xibbon/PiSwiftTui`, and `xibbon/MiniTui`, the MIT-licensed native Swift port of Mario Zechner's `pi-coding-agent` (`pi-mono`). We stripped out unrelated local backends and wired `PiSwiftMuse` directly in-process so Muse Glimmer 1.5 30B runs inside a single compiled Swift binary with no Node.js, Python, or HTTP proxy overhead.

## What we adapted and what it changes

| Adaptation | Upstream behavior | Measured impact on 48 GB M3 Max |
| --- | --- | --- |
| In-process Metal 4 provider | Remote HTTP / Node runtime | Direct MTLBuffer access and native tool-call stream |
| Dynamic 32K -> 524K KV | Static 13.0 GiB global KV | Wired memory fell from 37.7 GB to 21.6-24.8 GB |
| Project `.m4apc` SSD KV | Cold prefill on restart | Restored 288 MB in 88.3 ms; reused 1,379/1,402 tokens |
| Bundled `models-data.json` | 23,847-line literal (`-Onone`) | Release WMO `-O` in 76.9 s; binary 76.1 -> 69 MB |
| Zero-`sudo` 2-line GPU HUD | No silicon telemetry | Caught `xcodebuild` dropping GPU 1,398 -> 800 MHz (-43%) |

## Engineering notes

### 1. Direct in-process Metal 4 and Muse chat protocol

`PiSwiftMuse` runs inside the agent process on a dedicated high-QoS P-core dispatch queue (`AppleMuseProvider.swift`). `MuseChatProtocol.swift` implements the exact `OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2` chat template, routing `to=self` thinking tokens, `to=commentary` and `to=user` visible text, and multi-line `<atem:function_calls>` tool invocations with lossless UTF-8 streaming. Running in-process removes JSON/HTTP round-trip overhead and lets the agent manage KV buffers directly.

### 2. Dynamic growing global KV (not zero-copy)

Muse pairs 39 local sliding-window layers (2,048 tokens) with 13 global NoPE layers. Preallocating all 13 global layers for the 524,288 logical cap pinned 13.0 GiB of empty buffers at launch, pushing machine-wide wired memory to 37.7 GB on a 48 GB MacBook Pro. `DirectDecoder.ensureGlobalCapacity` starts global KV at 32,768 positions (0.81 GiB) and doubles capacity on demand when idle by allocating a new buffer, copying the populated prefix into it, and updating one `MTLResidencySet` (not zero-copy; shrinking back to 32K on `reset()`). Machine-wide wired memory differs from process footprint, and the 524,288 cap does not establish a full-window test.

### 3. Project-keyed `.m4apc` SSD KV persistence

Active target and DFlash-2 drafter KV buffers persist per working directory in dual tiers: `_sys` (up to 2,048 tokens, reusable by any new prompt via arbitrary rewind) and `_sess` (beyond 2,048 tokens, exact append continuation). In a cold-restart test after model load, restoring 288 MB took 88.3 ms and reused 1,379 of 1,402 prompt tokens. On load errors, the runtime rolls back KV state atomically rather than leaving partial buffers resident.

### 4. Removing `-Onone` from `PiSwiftAI`

Upstream `ModelsData.swift` contained 23,847 lines of static Swift dictionary literals across 1,660 models, triggering O(N^2) Swift 6.4 WMO compile stalls above 180 s and forcing `-Onone` on `PiSwiftAI`. Moving the catalog into `Resources/models-data.json` decoded once in a 123-line `ModelsData.swift` restored full `-O` Release compilation in 76.9 s, shrank `pi-coding-agent` from 76.1 MB to 69 MB, and preserved 1,660/1,660 catalog parity.

### 5. Zero-`sudo` 2-line Apple Silicon HUD

`CoreAIHudComponent.swift` and `CoreAILiveTelemetry.swift` add a compact 2-line telemetry bar showing context usage, active prefix cache, live and average decode speed, acceptance factor, TTFT, wired memory, and zero-`sudo` IOKit `IOAccelerator` GPU utilization plus Apple Silicon HID temperature. Guarding `dt >= 0.15 s` removed spurious peak spikes from 1 ms DFlash-2 batch callbacks. On a laptop, live GPU utilization and temperature immediately expose background contention: concurrent `xcodebuild` compiles dropped M3 Max GPU clocks from 1,398 MHz to 800 MHz and cut decode speed by 43%.

### 6. Reliability hardening and optional HTTP server

The agent also adds a zero-reset n-gram repetition loop guard for greedy DFlash-2 runs, deferred/updatable TUI tool cards when streaming tool headers, strict explicit model resolution, and an optional in-process OpenAI-compatible HTTP/SSE server (`--serve 8090`) with 1 Hz idle Metal residency keepalive.

## Build and run

```zsh
(cd PiMuseApp/PiSwiftTui && swift build -c release -j 8 --product pi-coding-agent)
PI_MUSE_MODEL_DIR="$PWD/models/jangh2" \
PI_MUSE_ROOT="$PWD/models/metal4-banks" \
  ./PiMuseApp/PiSwiftTui/.build/release/pi-coding-agent \
  --offline --provider apple-coreai --model muse-glimmer-1.5-30b-metal4
```

## License

Our `PiSwiftMuse` provider, Apple Silicon HUD, dynamic KV persistence, and adaptations are licensed under the root MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`) in [../LICENSE](../LICENSE). Upstream `xibbon/PiSwift`, `xibbon/PiSwiftTui`, and `xibbon/MiniTui` retain their original MIT License notices ([PiSwift/LICENSE](./PiSwift/LICENSE), [PiSwiftTui/LICENSE](./PiSwiftTui/LICENSE), [MiniTui/LICENSE](./MiniTui/LICENSE)).
