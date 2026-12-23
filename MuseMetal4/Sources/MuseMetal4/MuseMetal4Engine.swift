import Foundation
import Metal

public struct MuseGenerationStats: Sendable {
    public let promptTokens: Int
    public let cachedTokens: Int
    public let generatedTokens: Int
    public let rounds: Int
    public let usedSpeculative: Bool
    public let usedEnglishShortlist: Bool
    public let firstTokenMs: Double
    public let wallMs: Double
    public let decodeTPS: Double
    public let stopReason: String
}

/// Pure Swift 6.4 + Metal 4 engine facade for Muse Glimmer 1.5 30B (JANGH2 + Q8 packed + DFlash2).
/// Zero Python, zero MLX, zero Node.js, zero HTTP proxy.
///
/// Concurrency invariant: all mutable Metal/KV state (`decoder`, `draft`, `lastTokens`, `lastWasSpec`)
/// is serialized by `stateLock`. Callers must not re-enter mutating engine methods from `onToken`/`shouldStop`.
@available(macOS 26.0, *)
public final class MuseMetal4Engine: @unchecked Sendable {
    public let tokenizer: MuseTokenizer
    public let chatEncoder: MuseChatEncoder
    public let maxContextCap: Int
    public let loadTimeMs: Double
    public let resolvedPaths: MuseResolvedPaths

    private let stateLock = NSRecursiveLock()
    private let decoder: DirectDecoder
    private let draft: MuseDraft
    private var lastTokens: [UInt32] = []
    private var lastWasSpec = false

    public init(baseUrl: String? = nil, maxContext: Int? = nil) throws {
        let t0 = CFAbsoluteTimeGetCurrent()
        let envCtx = ProcessInfo.processInfo.environment["MUSE_CONTEXT"].flatMap(Int.init)
        // Must be a power of 2 for masked ring-buffer attention (contextFold5 / foldPrefill / serialTarget).
        // Default 524,288 (512K) with dynamic global KV growth starting at 32K (0.81 GiB) -> low wired footprint
        // during normal sessions and automatic 2x growth (32K -> 64K -> 128K -> 256K -> 512K) on demand.
        let rawCap = max(4096, min(524_288, maxContext ?? envCtx ?? 524_288))
        var pow2 = 4096
        while pow2 * 2 <= rawCap { pow2 *= 2 }
        let cap = pow2
        self.maxContextCap = cap

        let paths = MusePaths.resolve(baseUrl: baseUrl)
        self.resolvedPaths = paths
        let assets = paths.assetsDir
        let variants = paths.variantsMetallib
        let tok = try MuseTokenizer(assets: assets)
        self.tokenizer = tok
        self.chatEncoder = MuseChatEncoder(tokenizer: tok)

        let d = try DirectDecoder(
            assets: assets,
            model: paths.modelDir,
            depth: 52,
            maxRows: 64,
            limit: cap,
            variants: variants,
            packedQ8Dir: paths.packedQ8Dir,
            zipBaseDir: paths.zipBaseDir
        )
        try d.configureResearch("matrix")
        let df = try MuseDraft(target: d, assets: assets)
        let t = d.transport

        // Populate exact JANGH2 LUT tables (identical to r444/main.swift)
        for levels in [
            [Float16]([-1.5104438066482544, -0.45283123850822449, 0.45283123850822449, 1.5104438066482544]),
            [Float16]([-5.86328125, -1.7578125, 1.7578125, 5.86328125]),
        ] {
            let buf = try t.allocate(512)
            let ptr = buf.buffer.contents().advanced(by: buf.offset).assumingMemoryBound(to: Float16.self)
            for i in 0 ..< 256 {
                for k in 0 ..< 4 { ptr[4 * i + k] = levels[(i >> (2 * k)) & 3] }
            }
            t.tables419.append(buf)
        }
        t.refreshResidency()

        // Configure verified r444 production schedule
        t.splitVerification = true
        t.parallelO = false
        t.speedDraft = true
        t.k4 = true
        t.useLUT = true
        t.qparts = [256: 8, 4096: 8, 6656: 8]
        t.experiment = true
        t.layout = 1
        t.splitMode = 5
        t.parallelDraft = true
        t.fold = 5
        t.prefillHeads = 2
        t.joinMode = 5
        t.flow = 1
        t.draftTiles = (2, 0)
        t.tilePolicy = (3, 2, 2, 4)
        t.ingestMode = 3
        t.mode428 = 3

        _ = try df.prepareEnglish(tok)
        try df.stageLanes(validate: false)
        t.laneMode = 3
        t.wideTile = 2
        df.promptTile = 64
        df.amplitude = 0.5
        df.afterSecond = true
        df.adaptive = true
        df.gain = 0
        df.useTree = true
        df.conditioned = true
        df.combineNext = true
        df.enabled397 = false // Safe multi-turn mode (no <2048 research assert!)
        d.packedPrefill = true

        self.decoder = d
        self.draft = df
        self.loadTimeMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    }

    public func pingMetalResidency() {
        stateLock.withLock {
            decoder.transport.pingResidency()
        }
    }

    public var currentKVPosition: Int {
        stateLock.withLock {
            decoder.position
        }
    }

    public var currentCommittedTokens: [UInt32] {
        stateLock.withLock {
            decoder.cachedCommittedTokens
        }
    }

    /// Compute the safe non-negative new-token budget for generation.
    /// Returns `0` when `maxNewTokens <= 0` or when the prompt leaves no room in `maxContextCap`.
    internal static func computeAllowedNewTokens(maxNewTokens: Int, promptCount: Int, maxContextCap: Int) -> Int {
        guard maxNewTokens > 0 else { return 0 }
        let room = maxContextCap - promptCount - 2
        guard room > 0 else { return 0 }
        return min(maxNewTokens, room)
    }

    /// Compute exact append-only reusable prefix length for AR mode (`DirectDecoder` without rewind).
    /// Requires `lastTokens` to match `decoderPosition` 1:1 and be a strict prefix of `promptTokens`.
    internal static func arReusablePrefixLength(
        lastTokens: [UInt32],
        decoderPosition: Int,
        promptTokens: [UInt32]
    ) -> Int {
        guard !lastTokens.isEmpty,
              decoderPosition == lastTokens.count,
              lastTokens.count < promptTokens.count else {
            return 0
        }
        for i in 0 ..< lastTokens.count {
            if lastTokens[i] != promptTokens[i] {
                return 0
            }
        }
        return lastTokens.count
    }

    /// Pure AR-mode state machine helper keeping `lastTokens` 1:1 with tokens actually fed into `DirectDecoder`'s KV cache.
    internal struct ARSessionState: Sendable, Equatable {
        private(set) var lastTokens: [UInt32] = []

        mutating func beginTurn(decoderPosition: Int, promptTokens: [UInt32]) -> Int {
            let reuse = MuseMetal4Engine.arReusablePrefixLength(
                lastTokens: lastTokens,
                decoderPosition: decoderPosition,
                promptTokens: promptTokens
            )
            if reuse == 0 {
                lastTokens.removeAll(keepingCapacity: true)
            } else {
                lastTokens = Array(promptTokens.prefix(reuse))
            }
            return reuse
        }

        mutating func recordFedChunk(_ tokens: [UInt32]) {
            lastTokens.append(contentsOf: tokens)
        }

        mutating func recordFedToken(_ token: UInt32) {
            lastTokens.append(token)
        }

        mutating func reset() {
            lastTokens.removeAll(keepingCapacity: true)
        }
    }

    internal enum ZeroResetAction: Equatable, Sendable {
        case escape
        case stopLoopGuard
    }

    internal static func resolveZeroResetAction(
        escapes: Int,
        maxEscapes: Int,
        canEscape: Bool
    ) -> ZeroResetAction {
        guard escapes <= maxEscapes, canEscape else {
            return .stopLoopGuard
        }
        return .escape
    }

    /// Compute the exact number of reusable prefix tokens given a saved KV state at `savedPos`.
    /// - When `savedPos <= 2048`: neither 2048-slot local target rings nor DFlash2 rings have wrapped -> any common prefix up to `newTokens.count - 1` is 100% exact.
    /// - When `savedPos > 2048`: ring buffers hold `[savedPos - 2048 ..< savedPos]` -> exact reuse holds iff `common >= savedPos` (pure append, zero rewind).
    public static func reusablePrefixLength(savedTokens: [UInt32], savedPos: Int, newTokens: [UInt32]) -> Int {
        guard savedPos > 0, savedTokens.count == savedPos, !newTokens.isEmpty else { return 0 }
        let common = zip(savedTokens, newTokens).prefix(while: { $0.0 == $0.1 }).count
        let limit = min(common, newTokens.count - 1)
        if savedPos <= 2048 {
            return limit
        }
        return limit >= savedPos ? savedPos : 0
    }

    /// Fast header-only peek (<0.1 ms) of a `.m4apc` SSD KV snapshot.
    public static func peekAPCTokens(url: URL) -> (position: Int, tokens: [UInt32])? {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return nil }
        defer { close(fd) }

        var header = [UInt8](repeating: 0, count: 24)
        guard Self.readExact(fd: fd, dst: &header, count: 24) else { return nil }
        guard String(decoding: header[0..<8], as: UTF8.self) == "M4APC001" else { return nil }

        let pos = Int(header.withUnsafeBytes { UInt32(littleEndian: $0.load(fromByteOffset: 8, as: UInt32.self)) })
        let tLayers = Int(header.withUnsafeBytes { UInt32(littleEndian: $0.load(fromByteOffset: 12, as: UInt32.self)) })
        let dLayers = Int(header.withUnsafeBytes { UInt32(littleEndian: $0.load(fromByteOffset: 16, as: UInt32.self)) })
        guard pos > 0, pos <= 1_048_576, tLayers == 52, dLayers == 5 else { return nil }

        var tokens = [UInt32](repeating: 0, count: pos)
        let ok = tokens.withUnsafeMutableBytes { buf in
            Self.readExact(fd: fd, dst: buf.baseAddress!, count: pos * 4)
        }
        return ok ? (pos, tokens) : nil
    }

    private static func writeExact(fd: Int32, src: UnsafeRawPointer, count: Int) -> Bool {
        var written = 0
        while written < count {
            let chunk = min(count - written, 64 * 1024 * 1024)
            let n = write(fd, src.advanced(by: written), chunk)
            if n <= 0 {
                if errno == EINTR { continue }
                return false
            }
            written += n
        }
        return true
    }

    private static func readExact(fd: Int32, dst: UnsafeMutableRawPointer, count: Int) -> Bool {
        var got = 0
        while got < count {
            let chunk = min(count - got, 64 * 1024 * 1024)
            let n = read(fd, dst.advanced(by: got), chunk)
            if n <= 0 {
                if n < 0 && errno == EINTR { continue }
                return false
            }
            got += n
        }
        return true
    }

    /// Save active Target (52L) + DFlash2 (5L) KV state directly from Metal shared buffers to `.m4apc` on SSD (zero intermediate copies).
    public func saveAPCToDisk(url: URL) throws -> (tokens: Int, bytes: Int, saveMs: Double) {
        try stateLock.withLock {
            try saveAPCToDiskLocked(url: url)
        }
    }

    private func saveAPCToDiskLocked(url: URL) throws -> (tokens: Int, bytes: Int, saveMs: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let pos = decoder.position
        let committed = decoder.cachedCommittedTokens
        guard pos > 0, committed.count == pos, draft.currentOffset == pos else {
            throw Failure("No synced target+draft KV state to save (pos=\(pos), committed=\(committed.count), draft=\(draft.currentOffset))")
        }
        let targetLayers = decoder.layers
        let draftCaches = draft.draftLayerCaches
        guard targetLayers.count == 52, draftCaches.count == 5 else {
            throw Failure("Unexpected layer counts for .m4apc save")
        }

        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tmpURL = url.appendingPathExtension("tmp.\(getpid())")
        let fd = open(tmpURL.path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        guard fd >= 0 else { throw Failure("Cannot create \(tmpURL.path)") }
        var ok = false
        defer {
            close(fd)
            if !ok { try? FileManager.default.removeItem(at: tmpURL) }
        }

        var header = [UInt8](repeating: 0, count: 24)
        header.replaceSubrange(0..<8, with: "M4APC001".utf8)
        let meta: [UInt32] = [UInt32(pos).littleEndian, UInt32(52).littleEndian, UInt32(5).littleEndian, 0]
        meta.withUnsafeBytes { mb in
            for i in 0..<16 { header[8 + i] = mb[i] }
        }
        var totalBytes = 0
        guard header.withUnsafeBytes({ Self.writeExact(fd: fd, src: $0.baseAddress!, count: 24) }) else {
            throw Failure("Failed writing .m4apc header")
        }
        totalBytes += 24

        let tokBytes = pos * 4
        guard committed.withUnsafeBytes({ Self.writeExact(fd: fd, src: $0.baseAddress!, count: tokBytes) }) else {
            throw Failure("Failed writing .m4apc tokens")
        }
        totalBytes += tokBytes

        for l in targetLayers {
            let slots = l.local ? min(pos, 2048) : pos
            let nBytes = slots * 512 * 4
            let ptr = l.kv.buffer.contents().advanced(by: l.kv.offset)
            guard Self.writeExact(fd: fd, src: ptr, count: nBytes) else {
                throw Failure("Failed writing target KV slice")
            }
            totalBytes += nBytes
        }

        let dSlots = min(pos, 2048)
        let dBytes = dSlots * 2048 * 4
        for cache in draftCaches {
            let ptr = cache.buffer.contents().advanced(by: cache.offset)
            guard Self.writeExact(fd: fd, src: ptr, count: dBytes) else {
                throw Failure("Failed writing draft KV slice")
            }
            totalBytes += dBytes
        }

        ok = true
        if rename(tmpURL.path, url.path) != 0 {
            ok = false
            throw Failure("Failed atomic rename to \(url.path)")
        }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (pos, totalBytes, ms)
    }

    internal static func loadAPCFile(
        url: URL,
        maxContextCap: Int,
        targetLayerIsLocal: [Bool],
        draftLayerCount: Int = 5,
        targetSlotBytes: Int = 512 * 4,
        draftSlotBytes: Int = 2048 * 4,
        readBytes: (Int32, UnsafeMutableRawPointer, Int) -> Bool = { fd, dst, count in
            MuseMetal4Engine.readExact(fd: fd, dst: dst, count: count)
        },
        prepareTargetCapacity: ((_ pos: Int) throws -> Void)? = nil,
        readTargetSlice: (_ layerIndex: Int, _ byteCount: Int, _ fd: Int32) -> Bool,
        readDraftSlice: (_ layerIndex: Int, _ byteCount: Int, _ fd: Int32) -> Bool,
        commit: (_ pos: Int, _ tokens: [UInt32]) -> Void,
        rollback: () -> Void
    ) throws -> (tokens: [UInt32], bytes: Int, loadMs: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        var committed = false
        defer {
            if !committed {
                rollback()
            }
        }

        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw Failure("Cannot open \(url.path)") }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else { throw Failure("Cannot stat \(url.path)") }

        var header = [UInt8](repeating: 0, count: 24)
        guard header.withUnsafeMutableBytes({ readBytes(fd, $0.baseAddress!, 24) }),
              String(decoding: header[0..<8], as: UTF8.self) == "M4APC001" else {
            throw Failure("Invalid .m4apc header")
        }
        let pos = Int(header.withUnsafeBytes { UInt32(littleEndian: $0.load(fromByteOffset: 8, as: UInt32.self)) })
        let tLayers = Int(header.withUnsafeBytes { UInt32(littleEndian: $0.load(fromByteOffset: 12, as: UInt32.self)) })
        let dLayers = Int(header.withUnsafeBytes { UInt32(littleEndian: $0.load(fromByteOffset: 16, as: UInt32.self)) })
        guard pos > 0, pos <= maxContextCap, tLayers == targetLayerIsLocal.count, dLayers == draftLayerCount else {
            throw Failure("Incompatible .m4apc dimensions (pos=\(pos), cap=\(maxContextCap), tLayers=\(tLayers), dLayers=\(dLayers))")
        }

        let expectedTargetBytes = targetLayerIsLocal.reduce(0) { $0 + ($1 ? min(pos, 2048) : pos) * targetSlotBytes }
        let expectedDraftBytes = draftLayerCount * min(pos, 2048) * draftSlotBytes
        let expectedTotal = 24 + pos * 4 + expectedTargetBytes + expectedDraftBytes
        guard Int(st.st_size) == expectedTotal else {
            throw Failure("Truncated .m4apc file (got \(st.st_size), expected \(expectedTotal))")
        }

        var tokens = [UInt32](repeating: 0, count: pos)
        guard tokens.withUnsafeMutableBytes({ readBytes(fd, $0.baseAddress!, pos * 4) }) else {
            throw Failure("Failed reading .m4apc tokens")
        }

        if let prepareTargetCapacity {
            try prepareTargetCapacity(pos)
        }

        for (i, isLocal) in targetLayerIsLocal.enumerated() {
            let slots = isLocal ? min(pos, 2048) : pos
            let nBytes = slots * targetSlotBytes
            guard readTargetSlice(i, nBytes, fd) else {
                throw Failure("Failed reading target KV slice \(i)")
            }
        }

        let dSlots = min(pos, 2048)
        let dBytes = dSlots * draftSlotBytes
        for i in 0 ..< draftLayerCount {
            guard readDraftSlice(i, dBytes, fd) else {
                throw Failure("Failed reading draft KV slice \(i)")
            }
        }

        commit(pos, tokens)
        committed = true
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return (tokens, expectedTotal, ms)
    }

    /// Restore Target (52L) + DFlash2 (5L) KV state directly from `.m4apc` on SSD into Metal shared buffers (zero intermediate copies).
    /// Rolls back engine KV/metadata via `reset()` on ANY validation or mid-read error before throwing.
    public func loadAPCFromDisk(url: URL) throws -> (tokens: [UInt32], bytes: Int, loadMs: Double) {
        try stateLock.withLock {
            let targetLayerFlags = decoder.layers.map(\.local)
            let draftCaches = draft.draftLayerCaches
            return try Self.loadAPCFile(
                url: url,
                maxContextCap: maxContextCap,
                targetLayerIsLocal: targetLayerFlags,
                draftLayerCount: draftCaches.count,
                prepareTargetCapacity: { pos in
                    try self.decoder.ensureGlobalCapacity(pos)
                },
                readTargetSlice: { idx, nBytes, fd in
                    let l = self.decoder.layers[idx]
                    let ptr = l.kv.buffer.contents().advanced(by: l.kv.offset)
                    return Self.readExact(fd: fd, dst: ptr, count: nBytes)
                },
                readDraftSlice: { idx, dBytes, fd in
                    let cache = draftCaches[idx]
                    let ptr = cache.buffer.contents().advanced(by: cache.offset)
                    return Self.readExact(fd: fd, dst: ptr, count: dBytes)
                },
                commit: { pos, tokens in
                    decoder.restoreDiskState(position: pos, committed: tokens)
                    draft.restoreDiskOffset(pos)
                    lastWasSpec = true
                    lastTokens = tokens
                },
                rollback: {
                    resetLocked()
                }
            )
        }
    }

    private func resetLocked() {
        draft.reset()
        lastTokens.removeAll(keepingCapacity: true)
        lastWasSpec = false
    }

    public func reset() {
        stateLock.withLock {
            resetLocked()
        }
    }

    /// Generate streaming tokens from `promptTokens`.
    /// - Uses fast `r444` DFlash2 adaptive B8/B16 speculative decoding (~50-80+ IDs/s!) across the FULL 16K context
    ///   (2048-slot sliding ring in DFlash2 matching the 39 local target layers + exact cross-turn KV prefix reuse) when `temperature <= 0.05`.
    ///   Automatically switches DFlash2 to full 202K vocabulary when non-ASCII/Cyrillic characters are present!
    /// - Seamlessly falls back to `DirectDecoder` AR + full `temp`/`top_p`/`repeat_penalty` sampling when `temperature > 0.05` or `PI_MUSE_NO_SPEC=1`.
    public func generateStream(
        promptTokens: [UInt32],
        maxNewTokens: Int,
        temperature: Float,
        topP: Float,
        repeatPenalty: Float,
        isMostlyASCII: Bool,
        shouldStop: () -> Bool,
        onToken: (UInt32) -> Void
    ) throws -> MuseGenerationStats {
        try stateLock.withLock {
            try generateStreamLocked(
                promptTokens: promptTokens,
                maxNewTokens: maxNewTokens,
                temperature: temperature,
                topP: topP,
                repeatPenalty: repeatPenalty,
                isMostlyASCII: isMostlyASCII,
                shouldStop: shouldStop,
                onToken: onToken
            )
        }
    }

    private func generateStreamLocked(
        promptTokens: [UInt32],
        maxNewTokens: Int,
        temperature: Float,
        topP: Float,
        repeatPenalty: Float,
        isMostlyASCII: Bool,
        shouldStop: () -> Bool,
        onToken: (UInt32) -> Void
    ) throws -> MuseGenerationStats {
        let t0 = CFAbsoluteTimeGetCurrent()
        let allowedNew = Self.computeAllowedNewTokens(
            maxNewTokens: maxNewTokens,
            promptCount: promptTokens.count,
            maxContextCap: maxContextCap
        )
        guard allowedNew > 0 else {
            return MuseGenerationStats(
                promptTokens: promptTokens.count,
                cachedTokens: 0,
                generatedTokens: 0,
                rounds: 0,
                usedSpeculative: false,
                usedEnglishShortlist: false,
                firstTokenMs: 0,
                wallMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
                decodeTPS: 0,
                stopReason: "length"
            )
        }
        let disableSpec = ProcessInfo.processInfo.environment["PI_MUSE_NO_SPEC"] == "1"

        // Path A: Fast r444 DFlash2 speculative decoding across full context + exact cross-turn KV reuse + zero-reset repetition loop escape!
        if !disableSpec && temperature <= 0.05 && promptTokens.count + 2 < maxContextCap {
            let specMaxNew = allowedNew
            let useEng = isMostlyASCII && ProcessInfo.processInfo.environment["PI_MUSE_FULL_VOCAB"] != "1"
            draft.english = useEng
            draft.rankMode = useEng ? 6 : 0
            draft.enabled397 = useEng
            var useCached = lastWasSpec && ProcessInfo.processInfo.environment["PI_MUSE_NO_CACHE"] != "1"
            if !useCached {
                draft.reset()
            }
            lastWasSpec = false

            var curPrompt = promptTokens
            var totalEmitted = 0
            var totalRounds = 0
            var initialCached = 0
            var firstTokenMs: Double = 0
            var finalStop = "length"
            var emittedAll: [UInt32] = []
            emittedAll.reserveCapacity(min(specMaxNew, 1024))
            var escapes = 0
            let maxEscapes = 3

            while totalEmitted < specMaxNew && !shouldStop() {
                let remain = specMaxNew - totalEmitted
                var loopTriggered = false
                let segReport = try withoutActuallyEscaping(onToken) { escOnToken in
                    try withoutActuallyEscaping(shouldStop) { escShouldStop in
                        try draft.generate(
                            tokens: curPrompt,
                            width: 8,
                            maxNew: remain,
                            tokenizer: tokenizer,
                            cached: useCached,
                            visible: nil,
                            onToken: { id in
                                totalEmitted += 1
                                emittedAll.append(id)
                                if firstTokenMs == 0 {
                                    firstTokenMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                                }
                                escOnToken(id)
                                if id < 200_000 && !loopTriggered && Self.hasRepetitionLoop(emittedAll) {
                                    loopTriggered = true
                                }
                            },
                            shouldStop: { loopTriggered || escShouldStop() }
                        )
                    }
                }
                if totalRounds == 0 {
                    initialCached = draft.reused
                }
                totalRounds += segReport.rounds
                finalStop = segReport.stop

                guard loopTriggered && !shouldStop() && totalEmitted < specMaxNew else {
                    break
                }
                escapes += 1
                // Zero-reset penalty escape: break greedy repetition attractor with 8 penalized AR tokens
                // while keeping both Target KV and DFlash2 KV 100% synced, then resume fast DFlash2!
                let syncedPos = decoder.position
                var committed = decoder.cachedCommittedTokens
                let canEscape = syncedPos > 0 && committed.count == syncedPos && draft.currentOffset == syncedPos
                    && emittedAll.last != nil && syncedPos + 10 < maxContextCap
                if Self.resolveZeroResetAction(escapes: escapes, maxEscapes: maxEscapes, canEscape: canEscape) == .stopLoopGuard {
                    finalStop = "loop_guard"
                    break
                }
                guard var curTok = emittedAll.last else {
                    finalStop = "loop_guard"
                    break
                }
                var escapedEOS = false
                for _ in 0 ..< min(8, specMaxNew - totalEmitted) {
                    let logits = try decoder.forward([curTok], capture: nil)
                    try draft.ingest(1)
                    committed.append(curTok)
                    let nextTok = Self.sample(
                        logits: logits,
                        temperature: 0.80,
                        topP: 0.90,
                        repeatPenalty: 1.40,
                        recent: Array(emittedAll.suffix(96))
                    )
                    totalEmitted += 1
                    totalRounds += 1
                    emittedAll.append(nextTok)
                    onToken(nextTok)
                    if nextTok == MuseChatEncoder.eosId || nextTok == MuseChatEncoder.eotId {
                        finalStop = "eos"
                        escapedEOS = true
                        break
                    }
                    if shouldStop() {
                        finalStop = "aborted"
                        escapedEOS = true
                        break
                    }
                    curTok = nextTok
                }
                decoder.restoreDiskState(position: decoder.position, committed: committed)
                draft.restoreDiskOffset(decoder.position)
                if escapedEOS {
                    break
                }
                if totalEmitted >= specMaxNew {
                    finalStop = "length"
                    break
                }
                curPrompt = committed + [curTok]
                useCached = true
            }

            lastWasSpec = true
            let specCommitted = decoder.cachedCommittedTokens
            lastTokens = specCommitted.count == decoder.position ? specCommitted : []
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let postMs = max(0.001, wallMs - firstTokenMs)
            let tps = totalEmitted > 1 ? Double(totalEmitted - 1) * 1000.0 / postMs : 0.0
            return MuseGenerationStats(
                promptTokens: promptTokens.count,
                cachedTokens: initialCached,
                generatedTokens: totalEmitted,
                rounds: totalRounds,
                usedSpeculative: true,
                usedEnglishShortlist: useEng,
                firstTokenMs: firstTokenMs,
                wallMs: wallMs,
                decodeTPS: tps,
                stopReason: finalStop
            )
        }

        // Path B: Sampling AR path on DirectDecoder with exact append-only KV prefix reuse
        lastWasSpec = false
        var arState = ARSessionState(lastTokens: lastTokens)
        let reuseCount = arState.beginTurn(decoderPosition: decoder.position, promptTokens: promptTokens)
        if reuseCount == 0 {
            decoder.reset()
        }
        lastTokens = arState.lastTokens

        var idx = reuseCount
        var logits: [Float] = []
        var greedyFirst: UInt32? = nil
        let useGreedy = temperature <= 0.05 && repeatPenalty <= 1.001

        do {
            while idx < promptTokens.count {
                if shouldStop() {
                    lastTokens = arState.lastTokens
                    return MuseGenerationStats(
                        promptTokens: promptTokens.count, cachedTokens: reuseCount, generatedTokens: 0,
                        rounds: 0, usedSpeculative: false, usedEnglishShortlist: false,
                        firstTokenMs: 0, wallMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
                        decodeTPS: 0, stopReason: "aborted"
                    )
                }
                let avail = min(64, promptTokens.count - idx, idx < 256 ? 256 - idx : promptTokens.count - idx)
                let step: Int = avail >= 64 ? 64 : (avail >= 32 ? 32 : min(16, promptTokens.count - idx))
                let chunk = Array(promptTokens[idx ..< (idx + step)])
                let isFinal = (idx + step == promptTokens.count)
                if useGreedy {
                    greedyFirst = try decoder.greedyStep(chunk, final: isFinal)
                } else {
                    if !isFinal {
                        _ = try decoder.greedyStep(chunk, final: false)
                    } else {
                        logits = try decoder.forward(chunk, capture: nil)
                    }
                }
                arState.recordFedChunk(chunk)
                lastTokens = arState.lastTokens
                idx += step
            }

            var recent: [UInt32] = Array(promptTokens.suffix(64))
            var emitted = 0
            var firstMs = 0.0
            var stopReason = "length"
            var nextId: UInt32 = greedyFirst ?? Self.sample(logits: logits, temperature: temperature, topP: topP, repeatPenalty: repeatPenalty, recent: recent)

            for step in 0 ..< allowedNew {
                if step == 0 { firstMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 }
                emitted += 1
                onToken(nextId)
                if nextId == MuseChatEncoder.eosId || nextId == MuseChatEncoder.eotId {
                    stopReason = "eos"
                    break
                }
                if shouldStop() {
                    stopReason = "aborted"
                    break
                }
                recent.append(nextId)
                if recent.count > 64 { recent.removeFirst() }
                if step + 1 < allowedNew {
                    let fedToken = nextId
                    if useGreedy {
                        guard let g = try decoder.greedyStep([fedToken], final: true) else { throw Failure("AR greedy nil") }
                        nextId = g
                    } else {
                        let sc = try decoder.forward([fedToken], capture: nil)
                        nextId = Self.sample(logits: sc, temperature: temperature, topP: topP, repeatPenalty: repeatPenalty, recent: recent)
                    }
                    arState.recordFedToken(fedToken)
                    lastTokens = arState.lastTokens
                }
            }
            lastTokens = arState.lastTokens
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let postMs = max(0.001, wallMs - firstMs)
            let tps = emitted > 1 ? Double(emitted - 1) * 1000.0 / postMs : 0.0
            return MuseGenerationStats(
                promptTokens: promptTokens.count,
                cachedTokens: reuseCount,
                generatedTokens: emitted,
                rounds: emitted,
                usedSpeculative: false,
                usedEnglishShortlist: false,
                firstTokenMs: firstMs,
                wallMs: wallMs,
                decodeTPS: tps,
                stopReason: stopReason
            )
        } catch {
            resetLocked()
            throw error
        }
    }

    /// Detect degenerate greedy repetition loops (10 identical tokens in a row, or any non-constant 3..32-token n-gram repeated 3x consecutively).
    internal static func hasRepetitionLoop(_ toks: [UInt32]) -> Bool {
        let len = toks.count
        if len >= 10 {
            let last = toks[len - 1]
            var same = true
            for k in 2 ... 10 where toks[len - k] != last { same = false; break }
            if same { return true }
        }
        let maxN = min(32, len / 3)
        guard maxN >= 3 else { return false }
        for n in 3 ... maxN {
            var match = true
            var allSame = true
            let a = len - n
            let b = len - 2 * n
            let c = len - 3 * n
            let first = toks[a]
            for j in 0 ..< n {
                let v = toks[a + j]
                if v != first { allSame = false }
                if toks[b + j] != v || toks[c + j] != v {
                    match = false
                    break
                }
            }
            if match && !allSame { return true }
        }
        return false
    }

    private static func sample(
        logits: [Float],
        temperature: Float,
        topP: Float,
        repeatPenalty: Float,
        recent: [UInt32]
    ) -> UInt32 {
        guard !logits.isEmpty else { return MuseChatEncoder.eotId }
        if temperature <= 0.05 && repeatPenalty <= 1.001 {
            var best = 0
            for i in 1 ..< logits.count where logits[i] > logits[best] { best = i }
            return UInt32(best)
        }
        let recentSet = Set(recent)
        let invT = 1.0 / max(0.05, temperature)
        // Gather top-64 candidates after repeat penalty
        var top: [(score: Float, id: Int)] = []
        top.reserveCapacity(65)
        var minScore: Float = -Float.infinity
        for i in 0 ..< logits.count {
            var s = logits[i]
            if !s.isFinite { continue }
            if repeatPenalty > 1.001 && i < 200_000 && recentSet.contains(UInt32(i)) {
                s = s > 0 ? s / repeatPenalty : s * repeatPenalty
            }
            if top.count < 64 || s > minScore {
                top.append((s, i))
                if top.count > 64 {
                    top.sort { $0.score > $1.score }
                    top.removeLast()
                    minScore = top.last!.score
                }
            }
        }
        top.sort { $0.score > $1.score }
        guard let first = top.first else { return MuseChatEncoder.eotId }
        let maxS = first.score
        var probs = [Float]()
        probs.reserveCapacity(top.count)
        var sumP: Float = 0
        for item in top {
            let p = exp((item.score - maxS) * invT)
            probs.append(p)
            sumP += p
        }
        guard sumP > 0 else { return UInt32(first.id) }
        var cum: Float = 0
        var cut = top.count
        for i in 0 ..< probs.count {
            probs[i] /= sumP
            cum += probs[i]
            if cum >= topP { cut = i + 1; break }
        }
        let renorm = probs[0 ..< cut].reduce(0, +)
        let r = Float.random(in: 0 ..< renorm)
        var acc: Float = 0
        for i in 0 ..< cut {
            acc += probs[i]
            if r <= acc { return UInt32(top[i].id) }
        }
        return UInt32(top[cut - 1].id)
    }
}
