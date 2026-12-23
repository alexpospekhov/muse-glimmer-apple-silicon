import Darwin
import Foundation
import Testing
@testable import PiSwiftAI
@testable import PiSwiftMuse

#if os(macOS)
@Suite("PiSwiftMuse KV Ring, APC Rollback, Zero-Reset, AR & MaxTokens")
struct PiSwiftMuseTests {
    @available(macOS 26.0, *)
    @Test("Ring-buffer reuse boundary at 2047, 2048, and 2049 tokens")
    func ringBufferBoundary2047_2048_2049() {
        let base2047: [UInt32] = (0 ..< 2047).map { UInt32($0 + 1) }
        let base2048: [UInt32] = (0 ..< 2048).map { UInt32($0 + 1) }
        let base2049: [UInt32] = (0 ..< 2049).map { UInt32($0 + 1) }

        // 2047 (<= 2048): partial rewind, exact same, and append all behave safely
        let partial2047 = Array(base2047.prefix(1500)) + [999_001]
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2047, savedPos: 2047, newTokens: partial2047) == 1500)
        #expect(DirectDecoder.reusablePrefix(base2047, partial2047, batch: 16, position: 2047) == 1500)
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2047, savedPos: 2047, newTokens: base2047) == 2046)
        #expect(DirectDecoder.reusablePrefix(base2047, base2047, batch: 16, position: 2047) == 2046)
        let append2047 = base2047 + [999_002, 999_003]
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2047, savedPos: 2047, newTokens: append2047) == 2047)
        #expect(DirectDecoder.reusablePrefix(base2047, append2047, batch: 16, position: 2047) == 2047)

        // 2048 (== 2048, exact boundary before wrap): partial rewind & append both valid
        let partial2048 = Array(base2048.prefix(1024)) + [888_001]
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2048, savedPos: 2048, newTokens: partial2048) == 1024)
        #expect(DirectDecoder.reusablePrefix(base2048, partial2048, batch: 16, position: 2048) == 1024)
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2048, savedPos: 2048, newTokens: base2048) == 2047)
        #expect(DirectDecoder.reusablePrefix(base2048, base2048, batch: 16, position: 2048) == 2047)
        let append2048 = base2048 + [888_002]
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2048, savedPos: 2048, newTokens: append2048) == 2048)
        #expect(DirectDecoder.reusablePrefix(base2048, append2048, batch: 16, position: 2048) == 2048)

        // 2049 (> 2048, ring has wrapped): ANY rewind (even 2048 common or identical prompt) MUST return 0; pure append MUST return 2049
        let partial2049 = Array(base2049.prefix(2048)) + [777_001]
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2049, savedPos: 2049, newTokens: partial2049) == 0)
        #expect(DirectDecoder.reusablePrefix(base2049, partial2049, batch: 16, position: 2049) == 0)
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2049, savedPos: 2049, newTokens: base2049) == 0)
        #expect(DirectDecoder.reusablePrefix(base2049, base2049, batch: 16, position: 2049) == 0)
        let append2049 = base2049 + [777_002]
        #expect(MuseMetal4Engine.reusablePrefixLength(savedTokens: base2049, savedPos: 2049, newTokens: append2049) == 2049)
        #expect(DirectDecoder.reusablePrefix(base2049, append2049, batch: 16, position: 2049) == 2049)
    }

    @available(macOS 26.0, *)
    @Test("max_tokens <= 0 is safely guarded in MuseMetal4Engine and AppleMuseRuntime")
    func maxTokensNonPositiveGuarded() async throws {
        // Engine guard returns 0 (never negative) so 0..<allowedNew can never trap
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: 0, promptCount: 32, maxContextCap: 131_072) == 0)
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: -1, promptCount: 32, maxContextCap: 131_072) == 0)
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: -99_999, promptCount: 32, maxContextCap: 131_072) == 0)
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: Int.min, promptCount: 32, maxContextCap: 131_072) == 0)
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: 128, promptCount: 131_071, maxContextCap: 131_072) == 0)
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: 128, promptCount: 100, maxContextCap: 131_072) == 128)
        #expect(MuseMetal4Engine.computeAllowedNewTokens(maxNewTokens: 10_000, promptCount: 131_000, maxContextCap: 131_072) == 70)

        // Provider guard throws clean 400 error on <= 0
        for bad in [0, -1, -500] {
            #expect(throws: Error.self) {
                _ = try AppleMuseRuntime.validateAndComputeMaxTokens(
                    requestedMaxTokens: bad,
                    promptCount: 16,
                    maxContextCap: 131_072
                )
            }
        }
        let ok = try AppleMuseRuntime.validateAndComputeMaxTokens(
            requestedMaxTokens: 256,
            promptCount: 16,
            maxContextCap: 131_072
        )
        #expect(ok == 256)

        // End-to-end provider stream rejects non-positive maxTokens before loading engine (never traps)
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("piswift-muse-maxtok-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let museModel = Model(
            id: "muse-glimmer-1.5-30b-metal4",
            name: "Muse Test",
            api: .appleCoreAI,
            provider: KnownProvider.appleCoreAI.rawValue,
            baseUrl: tmpDir.path,
            reasoning: true,
            input: [.text],
            cost: ModelCost(input: 0, output: 0, cacheRead: 0, cacheWrite: 0),
            contextWindow: 131_072,
            maxTokens: 8_192
        )
        let stream = streamAppleCoreAI(
            model: museModel,
            context: TranscriptContext(messages: [.user(UserMessage(content: .text("hi"), timestamp: 0))]),
            options: StreamOptions(maxTokens: -5),
            reasoning: nil
        )
        let result = await stream.result()
        #expect(result.stopReason == .error)
        #expect(result.errorMessage?.contains("Invalid max_tokens (-5)") == true)
    }

    private static func makeSyntheticAPCData(
        magic: String = "M4APC001",
        pos: Int,
        targetLayers: [Bool],
        draftLayers: Int = 5,
        targetSlotBytes: Int = 16,
        draftSlotBytes: Int = 32,
        tokens: [UInt32],
        fillByte: UInt8 = 0xAB
    ) -> Data {
        var data = Data()
        var header = [UInt8](repeating: 0, count: 24)
        let magicBytes = Array(magic.utf8.prefix(8))
        for i in 0 ..< magicBytes.count { header[i] = magicBytes[i] }
        let meta: [UInt32] = [
            UInt32(pos).littleEndian,
            UInt32(targetLayers.count).littleEndian,
            UInt32(draftLayers).littleEndian,
            0,
        ]
        meta.withUnsafeBytes { mb in
            for i in 0 ..< 16 { header[8 + i] = mb[i] }
        }
        data.append(contentsOf: header)
        tokens.withUnsafeBytes { data.append($0.bindMemory(to: UInt8.self)) }
        for isLocal in targetLayers {
            let slots = isLocal ? min(pos, 2048) : pos
            data.append(Data(repeating: fillByte, count: slots * targetSlotBytes))
        }
        let dSlots = min(pos, 2048)
        for _ in 0 ..< draftLayers {
            data.append(Data(repeating: fillByte ^ 0x55, count: dSlots * draftSlotBytes))
        }
        return data
    }

    @available(macOS 26.0, *)
    @Test("Corrupted or mid-read-failing .m4apc rolls back state via reset() before throwing")
    func corruptedAPCRollsBackViaReset() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("piswift-muse-apc-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let targetLocal = [true, true, true, false]
        let draftLayers = 5
        let targetSlotBytes = 16
        let draftSlotBytes = 32

        let validTokens: [UInt32] = [10, 20, 30, 40]
        let validData = Self.makeSyntheticAPCData(
            pos: 4, targetLayers: targetLocal, draftLayers: draftLayers,
            targetSlotBytes: targetSlotBytes, draftSlotBytes: draftSlotBytes,
            tokens: validTokens, fillByte: 0x7E
        )
        let validURL = tmpDir.appendingPathComponent("valid.m4apc")
        try validData.write(to: validURL)

        var activePos = 100
        var activeTokens: [UInt32] = Array(repeating: 7, count: 100)
        var rollbackCount = 0
        var targetBufs = targetLocal.map { _ in [UInt8](repeating: 0x11, count: 4 * targetSlotBytes) }
        var draftBufs = (0 ..< draftLayers).map { _ in [UInt8](repeating: 0x22, count: 4 * draftSlotBytes) }

        // 1. Valid load commits cleanly without rolling back
        let loaded = try MuseMetal4Engine.loadAPCFile(
            url: validURL,
            maxContextCap: 4096,
            targetLayerIsLocal: targetLocal,
            draftLayerCount: draftLayers,
            targetSlotBytes: targetSlotBytes,
            draftSlotBytes: draftSlotBytes,
            readTargetSlice: { idx, nBytes, fd in
                targetBufs[idx].withUnsafeMutableBytes { buf in
                    read(fd, buf.baseAddress!, nBytes) == nBytes
                }
            },
            readDraftSlice: { idx, dBytes, fd in
                draftBufs[idx].withUnsafeMutableBytes { buf in
                    read(fd, buf.baseAddress!, dBytes) == dBytes
                }
            },
            commit: { pos, toks in
                activePos = pos
                activeTokens = toks
            },
            rollback: {
                rollbackCount += 1
                activePos = 0
                activeTokens = []
            }
        )
        #expect(loaded.tokens == validTokens)
        #expect(activePos == 4)
        #expect(activeTokens == validTokens)
        #expect(rollbackCount == 0)
        #expect(targetBufs[0].allSatisfy { $0 == 0x7E })

        // 2. Mid-read I/O failure AFTER partially overwriting targetBufs[0] and targetBufs[1] MUST roll back metadata!
        var layersTouched = 0
        #expect(throws: Error.self) {
            _ = try MuseMetal4Engine.loadAPCFile(
                url: validURL,
                maxContextCap: 4096,
                targetLayerIsLocal: targetLocal,
                draftLayerCount: draftLayers,
                targetSlotBytes: targetSlotBytes,
                draftSlotBytes: draftSlotBytes,
                readTargetSlice: { idx, nBytes, fd in
                    if idx == 2 { return false } // simulate mid-read I/O failure after mutating layers 0 and 1
                    layersTouched += 1
                    return targetBufs[idx].withUnsafeMutableBytes { buf in
                        read(fd, buf.baseAddress!, nBytes) == nBytes
                    }
                },
                readDraftSlice: { _, _, _ in true },
                commit: { pos, toks in
                    activePos = pos
                    activeTokens = toks
                },
                rollback: {
                    rollbackCount += 1
                    activePos = 0
                    activeTokens = []
                }
            )
        }
        #expect(layersTouched == 2)
        #expect(rollbackCount == 1)
        #expect(activePos == 0)
        #expect(activeTokens.isEmpty)

        // 3. Truncated file MUST roll back active state before throwing
        activePos = 4
        activeTokens = validTokens
        let truncatedURL = tmpDir.appendingPathComponent("truncated.m4apc")
        try validData.prefix(validData.count - 10).write(to: truncatedURL)
        #expect(throws: Error.self) {
            _ = try MuseMetal4Engine.loadAPCFile(
                url: truncatedURL,
                maxContextCap: 4096,
                targetLayerIsLocal: targetLocal,
                draftLayerCount: draftLayers,
                targetSlotBytes: targetSlotBytes,
                draftSlotBytes: draftSlotBytes,
                readTargetSlice: { _, _, _ in true },
                readDraftSlice: { _, _, _ in true },
                commit: { pos, toks in activePos = pos; activeTokens = toks },
                rollback: { rollbackCount += 1; activePos = 0; activeTokens = [] }
            )
        }
        #expect(rollbackCount == 2)
        #expect(activePos == 0)
        #expect(activeTokens.isEmpty)

        // 4. Bad magic header MUST roll back active state before throwing
        activePos = 4
        activeTokens = validTokens
        let badMagicURL = tmpDir.appendingPathComponent("badmagic.m4apc")
        try Self.makeSyntheticAPCData(
            magic: "BADMAGIC", pos: 4, targetLayers: targetLocal, draftLayers: draftLayers,
            targetSlotBytes: targetSlotBytes, draftSlotBytes: draftSlotBytes, tokens: validTokens
        ).write(to: badMagicURL)
        #expect(throws: Error.self) {
            _ = try MuseMetal4Engine.loadAPCFile(
                url: badMagicURL,
                maxContextCap: 4096,
                targetLayerIsLocal: targetLocal,
                draftLayerCount: draftLayers,
                targetSlotBytes: targetSlotBytes,
                draftSlotBytes: draftSlotBytes,
                readTargetSlice: { _, _, _ in true },
                readDraftSlice: { _, _, _ in true },
                commit: { pos, toks in activePos = pos; activeTokens = toks },
                rollback: { rollbackCount += 1; activePos = 0; activeTokens = [] }
            )
        }
        #expect(rollbackCount == 3)
        #expect(activePos == 0)
        #expect(activeTokens.isEmpty)
    }

    @available(macOS 26.0, *)
    @Test("Zero-Reset repetition threshold (9 vs 10 identical tokens) and loop_guard stopReason")
    func zeroResetThresholdAndLoopGuardStopReason() {
        // 9 identical tokens MUST NOT trip the 3-gram check before reaching the 10-token repeat threshold
        let nineSame = [UInt32](repeating: 42, count: 9)
        #expect(MuseMetal4Engine.hasRepetitionLoop(nineSame) == false)

        // 10 identical tokens MUST trip the single-token repeat guard
        let tenSame = [UInt32](repeating: 42, count: 10)
        #expect(MuseMetal4Engine.hasRepetitionLoop(tenSame) == true)

        // Genuine 3-token cycle repeated 3x consecutively MUST trip the n-gram guard
        let threeGramCycle: [UInt32] = [10, 20, 30, 10, 20, 30, 10, 20, 30]
        #expect(MuseMetal4Engine.hasRepetitionLoop(threeGramCycle) == true)

        // Non-repeating suffix with identical prefix of 9 followed by a new token is clean
        let nineThenDifferent: [UInt32] = [UInt32](repeating: 42, count: 9) + [99]
        #expect(MuseMetal4Engine.hasRepetitionLoop(nineThenDifferent) == false)

        // Zero-Reset escape policy: attempts 1..3 escape; attempt 4 or !canEscape returns stopLoopGuard (maps to "loop_guard", never "eos")
        #expect(MuseMetal4Engine.resolveZeroResetAction(escapes: 1, maxEscapes: 3, canEscape: true) == .escape)
        #expect(MuseMetal4Engine.resolveZeroResetAction(escapes: 3, maxEscapes: 3, canEscape: true) == .escape)
        #expect(MuseMetal4Engine.resolveZeroResetAction(escapes: 4, maxEscapes: 3, canEscape: true) == .stopLoopGuard)
        #expect(MuseMetal4Engine.resolveZeroResetAction(escapes: 1, maxEscapes: 3, canEscape: false) == .stopLoopGuard)
    }

    @available(macOS 26.0, *)
    @Test("AR-mode lastTokens stays 1:1 with decoder KV position across generated tokens and multi-turn reuse")
    func arLastTokensTracksGeneratedTokensFedToKV() {
        var state = MuseMetal4Engine.ARSessionState()
        var decoderPos = 0

        // Turn 1: prompt [1, 2, 3], generate 3 tokens [10, 11, 12] -> [10, 11] fed into KV, 12 emitted last (not fed)
        let prompt1: [UInt32] = [1, 2, 3]
        let reuse1 = state.beginTurn(decoderPosition: decoderPos, promptTokens: prompt1)
        #expect(reuse1 == 0)
        state.recordFedChunk(prompt1)
        decoderPos += prompt1.count
        // step 0: emit 10, feed 10
        state.recordFedToken(10)
        decoderPos += 1
        // step 1: emit 11, feed 11
        state.recordFedToken(11)
        decoderPos += 1
        // step 2: emit 12 (final step -> not fed into decoder)
        #expect(state.lastTokens == [1, 2, 3, 10, 11])
        #expect(state.lastTokens.count == decoderPos)

        // Turn 2: continuation prompt includes all Turn 1 tokens [1, 2, 3, 10, 11, 12] + new user tokens [90, 91]
        let prompt2: [UInt32] = [1, 2, 3, 10, 11, 12, 90, 91]
        let reuse2 = state.beginTurn(decoderPosition: decoderPos, promptTokens: prompt2)
        // Must reuse ALL 5 tokens in KV ([1, 2, 3, 10, 11]) and only feed [12, 90, 91] (never re-feeding 10, 11!)
        #expect(reuse2 == 5)
        let newSlice = Array(prompt2[reuse2...])
        #expect(newSlice == [12, 90, 91])
        state.recordFedChunk(newSlice)
        decoderPos += newSlice.count
        #expect(state.lastTokens == prompt2)
        #expect(state.lastTokens.count == decoderPos)

        // Turn 3: diverging prompt MUST trigger full reset (reuse == 0)
        let prompt3: [UInt32] = [1, 2, 3, 999]
        let reuse3 = state.beginTurn(decoderPosition: decoderPos, promptTokens: prompt3)
        #expect(reuse3 == 0)
        #expect(state.lastTokens.isEmpty)

        // Mismatched decoderPosition vs lastTokens.count MUST refuse reuse
        state.recordFedChunk([1, 2, 3])
        #expect(MuseMetal4Engine.arReusablePrefixLength(lastTokens: state.lastTokens, decoderPosition: 99, promptTokens: [1, 2, 3, 4]) == 0)
    }

    @available(macOS 26.0, *)
    @Test("MusePaths.resolve honors explicit baseUrl without falling back to global museRoot")
    func musePathsHonorsExplicitBaseUrl() {
        let customRoot = "/tmp/custom-muse-root"
        let resolvedRoot = MusePaths.resolve(
            baseUrl: customRoot,
            env: [:],
            fileExists: { _ in false }
        )
        #expect(resolvedRoot.museRoot.path == customRoot)
        #expect(resolvedRoot.assetsDir.path == "\(customRoot)/NativeMuse/Assets")
        #expect(resolvedRoot.variantsMetallib.path == "\(customRoot)/r444/Variants.metallib")
        #expect(resolvedRoot.packedQ8Dir.path == "\(customRoot)/r101/bank")
        #expect(resolvedRoot.cacheDir.path == "\(customRoot)/cache")

        let customWeights = "/tmp/custom-muse-jang"
        let resolvedWeights = MusePaths.resolve(
            baseUrl: customWeights,
            env: [:],
            fileExists: { path in
                path == "\(customWeights)/model-00001-of-00004.safetensors"
            }
        )
        #expect(resolvedWeights.modelDir.path == customWeights)
    }

    @available(macOS 26.0, *)
    @Test("AppleMuseRuntime.mapStopReason preserves loop_guard as non-normal .length instead of .stop")
    func mapStopReasonPreservesLoopGuard() {
        #expect(AppleMuseRuntime.mapStopReason("loop_guard", cancelled: false, hasToolCalls: false) == .length)
        #expect(AppleMuseRuntime.mapStopReason("length", cancelled: false, hasToolCalls: false) == .length)
        #expect(AppleMuseRuntime.mapStopReason("eos", cancelled: false, hasToolCalls: false) == .stop)
        #expect(AppleMuseRuntime.mapStopReason("aborted", cancelled: false, hasToolCalls: false) == .aborted)
        #expect(AppleMuseRuntime.mapStopReason("eos", cancelled: true, hasToolCalls: false) == .aborted)
        #expect(AppleMuseRuntime.mapStopReason("eos", cancelled: false, hasToolCalls: true) == .toolUse)
    }

    @available(macOS 26.0, *)
    @Test("DirectDecoder dynamic global KV capacity grows 32K -> 64K -> 128K -> 256K -> 512K")
    func dynamicGlobalKVCapacityGrowth() {
        #expect(DirectDecoder.nextGlobalCapacity(current: 32_768, needed: 16_000, limit: 524_288) == 32_768)
        #expect(DirectDecoder.nextGlobalCapacity(current: 32_768, needed: 32_768, limit: 524_288) == 32_768)
        #expect(DirectDecoder.nextGlobalCapacity(current: 32_768, needed: 32_769, limit: 524_288) == 65_536)
        #expect(DirectDecoder.nextGlobalCapacity(current: 65_536, needed: 100_000, limit: 524_288) == 131_072)
        #expect(DirectDecoder.nextGlobalCapacity(current: 131_072, needed: 200_000, limit: 524_288) == 262_144)
        #expect(DirectDecoder.nextGlobalCapacity(current: 32_768, needed: 400_000, limit: 524_288) == 524_288)
        #expect(DirectDecoder.nextGlobalCapacity(current: 32_768, needed: 524_288, limit: 524_288) == 524_288)
    }
}
#endif
