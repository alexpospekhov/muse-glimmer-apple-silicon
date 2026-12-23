import Foundation
import os
#if os(macOS)
import PiSwiftMuse
#endif

#if os(macOS)
@available(macOS 26.0, *)
actor AppleMuseRuntime {
    static let shared = AppleMuseRuntime()
    /// Dedicated high-QoS P-core queue so sync-bound Metal 4 dispatch/wait loops never land on E-cores or stall Swift Concurrency's cooperative pool.
    private static let gpuQueue = DispatchQueue(label: "com.piswift.muse.metal4", qos: .userInteractive)

    private var engine: MuseMetal4Engine?
    private var loadedBaseUrl: String?
    private var inFlightLoad: Task<MuseMetal4Engine, Error>?
    private var inFlightLoadBaseUrl: String?
    private var activeCount: Int = 0
    private var turnSeq: UInt64 = 0
    private let signposter = OSSignposter(subsystem: "com.piswift.muse", category: "AppleSilicon")

    private static func normalizeBaseUrl(_ raw: String?) -> String? {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func sanitizeCacheName(_ raw: String) -> String {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .map { ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") ? $0 : "_" }
        let s = String(cleaned)
        return s.isEmpty ? "default" : s
    }

    internal static func validateAndComputeMaxTokens(
        requestedMaxTokens: Int?,
        promptCount: Int,
        maxContextCap: Int
    ) throws -> Int {
        if let req = requestedMaxTokens, req <= 0 {
            throw NSError(
                domain: "AppleMuse",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Invalid max_tokens (\(req)): must be a positive integer (> 0)."]
            )
        }
        let remaining = maxContextCap - promptCount - 2
        guard remaining > 0 else {
            throw NSError(
                domain: "AppleMuse",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Prompt length (\(promptCount) tokens) leaves no room in Muse context window (\(maxContextCap))."]
            )
        }
        let allowed = min(requestedMaxTokens ?? 2048, remaining)
        guard allowed > 0 else {
            throw NSError(
                domain: "AppleMuse",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Invalid max_tokens budget (allowed=\(allowed))."]
            )
        }
        return allowed
    }

    public func pingResidencyIfIdle() -> Bool {
        guard activeCount == 0, inFlightLoad == nil, let eng = engine else { return false }
        eng.pingMetalResidency()
        return true
    }

    public func prewarmIfNeeded(baseUrl: String? = nil) async throws {
        _ = try await ensureLoaded(baseUrl: baseUrl)
    }

    public func listDiskAPCs(baseUrl: String? = nil) -> [(name: String, bytes: Int)] {
        let dir = MusePaths.resolve(baseUrl: Self.normalizeBaseUrl(baseUrl) ?? loadedBaseUrl).cacheDir
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]
        ) else { return [] }
        return items.compactMap { url in
            guard url.pathExtension == "m4apc" else { return nil }
            let sz = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return (url.deletingPathExtension().lastPathComponent, sz)
        }.sorted { $0.name < $1.name }
    }

    public func cacheStatus(baseUrl: String? = nil) -> (activeTokens: Int, diskFiles: [(name: String, bytes: Int)], autoEnabled: Bool, cwdCacheName: String) {
        let files = listDiskAPCs(baseUrl: baseUrl)
        return (
            engine?.currentKVPosition ?? 0,
            files,
            CoreAILiveTelemetry.shared.getAutoProjectCache(),
            CoreAILiveTelemetry.projectCacheName(modelTag: "muse15_m4")
        )
    }

    internal static func mapStopReason(_ raw: String, cancelled: Bool, hasToolCalls: Bool) -> StopReason {
        if raw == "aborted" || cancelled {
            return .aborted
        } else if hasToolCalls {
            return .toolUse
        } else if raw == "length" || raw == "loop_guard" {
            return .length
        } else {
            return .stop
        }
    }

    public func saveDiskAPC(name: String, baseUrl: String? = nil) async throws -> (path: String, tokens: Int, bytes: Int, saveMs: Double) {
        guard let eng = engine else {
            throw NSError(domain: "AppleMuse", code: 201, userInfo: [NSLocalizedDescriptionKey: "Muse engine not loaded"])
        }
        if let requested = Self.normalizeBaseUrl(baseUrl) {
            let expected = MusePaths.resolve(baseUrl: requested)
            let loadedModelDir = eng.resolvedPaths.modelDir.standardizedFileURL.path
            let loadedRoot = eng.resolvedPaths.museRoot.standardizedFileURL.path
            if expected.modelDir.standardizedFileURL.path != loadedModelDir
                || expected.museRoot.standardizedFileURL.path != loadedRoot {
                throw NSError(
                    domain: "AppleMuse",
                    code: 409,
                    userInfo: [NSLocalizedDescriptionKey: "Loaded Muse model (\(loadedModelDir)) does not match requested baseUrl (\(requested))."]
                )
            }
        }
        let safe = Self.sanitizeCacheName(name)
        let dir = eng.resolvedPaths.cacheDir
        let url = dir.appendingPathComponent("\(safe).m4apc")
        return try await withCheckedThrowingContinuation { cont in
            Self.gpuQueue.async {
                do {
                    let saved = try eng.saveAPCToDisk(url: url)
                    cont.resume(returning: (url.path, saved.tokens, saved.bytes, saved.saveMs))
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    public func loadDiskAPC(name: String, baseUrl: String? = nil) async throws -> (path: String, tokens: Int, bytes: Int, loadMs: Double) {
        let normalized = Self.normalizeBaseUrl(baseUrl)
        if let dir = normalized, !FileManager.default.fileExists(atPath: dir) {
            throw NSError(
                domain: "AppleMuse",
                code: 404,
                userInfo: [NSLocalizedDescriptionKey: "Requested Muse model directory does not exist: \(dir)."]
            )
        }
        let eng = try await ensureLoaded(baseUrl: normalized)
        let safe = Self.sanitizeCacheName(name)
        let url = eng.resolvedPaths.cacheDir.appendingPathComponent("\(safe).m4apc")
        return try await withCheckedThrowingContinuation { cont in
            Self.gpuQueue.async {
                do {
                    let loaded = try eng.loadAPCFromDisk(url: url)
                    cont.resume(returning: (url.path, loaded.tokens.count, loaded.bytes, loaded.loadMs))
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    private func ensureLoaded(baseUrl: String?) async throws -> MuseMetal4Engine {
        let normalized = Self.normalizeBaseUrl(baseUrl)
        if let eng = engine, loadedBaseUrl == normalized { return eng }
        if let existing = inFlightLoad, inFlightLoadBaseUrl == normalized {
            return try await existing.value
        }
        if let otherInFlight = inFlightLoad {
            _ = try? await otherInFlight.value
        }
        if let eng = engine, loadedBaseUrl == normalized { return eng }
        if loadedBaseUrl != normalized {
            engine = nil
            loadedBaseUrl = nil
        }

        let sp = signposter.beginInterval("load_muse_metal4")
        defer { signposter.endInterval("load_muse_metal4", sp) }

        let badge = "Muse 1.5 30B · M4"
        CoreAILiveTelemetry.shared.markLoading(badge: badge, maxContext: 524_288)

        let task = Task<MuseMetal4Engine, Error>.detached(priority: .userInteractive) {
            let eng = try MuseMetal4Engine(baseUrl: normalized)
            fputs(String(format: "[Muse Metal4 Ready] %@ loaded in %.1f ms (ctx=%d, root=%@)\n",
                         badge, eng.loadTimeMs, eng.maxContextCap, eng.resolvedPaths.museRoot.path), stderr)
            CoreAILiveTelemetry.shared.markReady(badge: badge, maxContext: eng.maxContextCap)
            return eng
        }
        inFlightLoad = task
        inFlightLoadBaseUrl = normalized
        do {
            let eng = try await task.value
            self.engine = eng
            self.loadedBaseUrl = normalized
            self.inFlightLoad = nil
            self.inFlightLoadBaseUrl = nil
            return eng
        } catch {
            self.inFlightLoad = nil
            self.inFlightLoadBaseUrl = nil
            throw error
        }
    }

    func run(
        model: Model,
        context: TranscriptContext,
        options: StreamOptions?,
        reasoning: ThinkingLevel?,
        stream: AssistantMessageEventStream
    ) async {
        activeCount += 1
        defer { activeCount -= 1 }
        do {
            let requestedDir = model.baseUrl.trimmingCharacters(in: .whitespacesAndNewlines)
            if !requestedDir.isEmpty && !FileManager.default.fileExists(atPath: requestedDir) {
                throw NSError(
                    domain: "AppleMuse",
                    code: 404,
                    userInfo: [NSLocalizedDescriptionKey: "Requested Muse model directory does not exist: \(requestedDir). Refusing to silently fall back to another engine/model."]
                )
            }
            if let reqMax = options?.maxTokens, reqMax <= 0 {
                throw NSError(
                    domain: "AppleMuse",
                    code: 400,
                    userInfo: [NSLocalizedDescriptionKey: "Invalid max_tokens (\(reqMax)): must be a positive integer (> 0)."]
                )
            }
            let eng = try await ensureLoaded(baseUrl: requestedDir.isEmpty ? nil : requestedDir)
            turnSeq &+= 1
            let responseId = "muse_\(turnSeq)"
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                Self.gpuQueue.async {
                    do {
                        try self.executeTurn(model: model, eng: eng, responseId: responseId, context: context, options: options, reasoning: reasoning, stream: stream)
                        cont.resume()
                    } catch {
                        cont.resume(throwing: error)
                    }
                }
            }
        } catch {
            let msg = AssistantMessage(
                content: [], api: model.api, provider: model.provider, model: model.id,
                usage: Usage(input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0),
                stopReason: .error, errorMessage: "Muse Metal 4 error: \(error)"
            )
            stream.push(.error(reason: .error, error: msg))
            stream.end()
        }
    }

    private static func convertTools(_ tools: [AITool]?) -> [MuseToolSpec] {
        guard let tools else { return [] }
        return tools.map { t in
            let rawDict = t.parameters.mapValues { $0.value }
            let jsonStr: String
            if let data = try? JSONSerialization.data(withJSONObject: rawDict, options: [.sortedKeys]),
               let s = String(data: data, encoding: .utf8) {
                jsonStr = s
            } else {
                jsonStr = "{}"
            }
            return MuseToolSpec(name: t.name, description: t.description, parametersJSON: jsonStr)
        }
    }

    private static func convertTurns(_ context: TranscriptContext) -> (turns: [MuseChatTurn], rawText: String) {
        var turns: [MuseChatTurn] = []
        var rawText = ""
        for msg in context.messages {
            switch msg {
            case .system(let sm):
                let txt = getSystemMessageText(sm)
                if !txt.isEmpty {
                    turns.append(.system(txt))
                    rawText += txt
                }
            case .user(let u):
                let txt: String
                switch u.content {
                case .text(let s): txt = s
                case .blocks(let blks):
                    txt = blks.compactMap { b -> String? in
                        if case .text(let tc) = b { return tc.text }
                        return nil
                    }.joined(separator: "\n")
                }
                turns.append(.user(txt))
                rawText += txt

            case .assistant(let a):
                var thParts: [String] = []
                var txParts: [String] = []
                var tcs: [MuseToolCallRecord] = []
                for blk in a.content {
                    switch blk {
                    case .thinking(let th): thParts.append(th.thinking)
                    case .text(let tx): txParts.append(tx.text)
                    case .toolCall(let tc):
                        let args: [(String, String)] = tc.arguments.keys.sorted().map { k in
                            let val = tc.arguments[k]?.value
                            if let s = val as? String { return (k, s) }
                            if let b = val as? Bool { return (k, b ? "true" : "false") }
                            if let v = val, JSONSerialization.isValidJSONObject(v),
                               let d = try? JSONSerialization.data(withJSONObject: v),
                               let js = String(data: d, encoding: .utf8) {
                                return (k, js)
                            }
                            return (k, val.map { "\($0)" } ?? "null")
                        }
                        tcs.append(MuseToolCallRecord(name: tc.name, arguments: args))
                    default: break
                    }
                }
                let th = thParts.isEmpty ? nil : thParts.joined(separator: "\n")
                let tx = txParts.isEmpty ? nil : txParts.joined(separator: "\n")
                turns.append(.assistant(thinking: th, text: tx, toolCalls: tcs))

            case .toolResult(let tr):
                let body = tr.content.compactMap { b -> String? in
                    if case .text(let tc) = b { return tc.text }
                    return nil
                }.joined(separator: "\n")
                turns.append(.tool(name: tr.toolName, content: body))
            }
        }
        return (turns, rawText)
    }

    private static func finalizeToolCall(callId: String, recipientHint: String?, raw: String, tools: [AITool]) -> ToolCall {
        guard let parsed = MuseAtemToolParser.parse(recipientHint: recipientHint, rawBody: raw) else {
            return ToolCall(
                id: callId,
                name: recipientHint ?? "unknown",
                arguments: [:],
                argumentsError: "Malformed <atem:function_calls> payload from Muse Glimmer."
            )
        }
        let propSchema = (tools.first(where: { $0.name == parsed.name })?.parameters["properties"]?.value as? [String: Any]) ?? [:]
        var argsDict: [String: AnyCodable] = [:]
        for (k, v) in parsed.rawArguments {
            let declaredType = (propSchema[k] as? [String: Any])?["type"] as? String
            if declaredType == "string" || (parsed.name == "bash" && k == "command") {
                argsDict[k] = AnyCodable(v)
                continue
            }
            if let d = v.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: d, options: [.fragmentsAllowed]) {
                argsDict[k] = AnyCodable(obj)
            } else {
                argsDict[k] = AnyCodable(v)
            }
        }
        return ToolCall(id: callId, name: parsed.name, arguments: argsDict)
    }

    private nonisolated func executeTurn(
        model: Model,
        eng: MuseMetal4Engine,
        responseId: String,
        context: TranscriptContext,
        options: StreamOptions?,
        reasoning: ThinkingLevel?,
        stream: AssistantMessageEventStream
    ) throws {
        let effort: String
        switch reasoning {
        case .medium: effort = "medium"
        case .high: effort = "high"
        case .xhigh, .max: effort = "xhigh"
        default: effort = ProcessInfo.processInfo.environment["MUSE_EFFORT"] ?? "medium"
        }

        let tools = getCurrentTools(context.messages)
        let museTools = Self.convertTools(tools)
        let (turns, rawUserText) = Self.convertTurns(context)
        let promptTokens = try eng.chatEncoder.encode(
            turns: turns,
            tools: museTools,
            reasoningEffort: effort,
            addGenerationPrompt: true
        )

        // Check whether prompt is predominantly ASCII (enables 128K English shortlist; Cyrillic/multilingual auto-switches to full 202K vocab)
        var nonASCII = 0
        for scalar in rawUserText.unicodeScalars where scalar.value > 127 { nonASCII += 1 }
        let isMostlyASCII = nonASCII < 4

        // Default greedy (0.0) for fast DFlash2 speculative decoding unless user explicitly requests temperature > 0
        let temp: Float
        if let t = options?.temperature, t.isFinite {
            temp = max(0.0, Float(t))
        } else if let envT = ProcessInfo.processInfo.environment["PI_MUSE_TEMPERATURE"].flatMap(Float.init), envT.isFinite {
            temp = max(0.0, envT)
        } else {
            temp = 0.0
        }
        let maxTok = try Self.validateAndComputeMaxTokens(
            requestedMaxTokens: options?.maxTokens,
            promptCount: promptTokens.count,
            maxContextCap: eng.maxContextCap
        )
        let signal = options?.signal

        var partial = AssistantMessage(
            content: [], api: model.api, provider: model.provider, model: model.id,
            responseId: responseId,
            usage: Usage(input: promptTokens.count, output: 0, cacheRead: 0, cacheWrite: promptTokens.count, totalTokens: promptTokens.count),
            stopReason: .pending
        )
        stream.push(.start(partial: partial))

        enum Phase { case header, thinking, text, toolCall(String), needStart }
        var phase: Phase = .header
        var headerTokens: [UInt32] = []
        var openBlockIdx: Int? = nil
        var utf8 = MuseUTF8StreamDecoder()
        var toolBuf = ""
        var toolCounter = 0
        var hasToolCalls = false
        var genCount = 0
        var thinkCount = 0

        func flushUTF8() {
            let tail = utf8.flush()
            if !tail.isEmpty { appendDelta(tail) }
        }

        func appendDelta(_ s: String) {
            guard !s.isEmpty else { return }
            switch phase {
            case .thinking:
                if openBlockIdx == nil {
                    openBlockIdx = partial.content.count
                    partial.content.append(.thinking(ThinkingContent(thinking: "")))
                    stream.push(.thinkingStart(contentIndex: openBlockIdx!, partial: partial))
                }
                let idx = openBlockIdx!
                if case .thinking(var th) = partial.content[idx] {
                    th.thinking += s
                    partial.content[idx] = .thinking(th)
                    stream.push(.thinkingDelta(contentIndex: idx, delta: s, partial: partial))
                }
            case .text:
                if openBlockIdx == nil {
                    openBlockIdx = partial.content.count
                    partial.content.append(.text(TextContent(text: "")))
                    stream.push(.textStart(contentIndex: openBlockIdx!, partial: partial))
                }
                let idx = openBlockIdx!
                if case .text(var tx) = partial.content[idx] {
                    tx.text += s
                    partial.content[idx] = .text(tx)
                    stream.push(.textDelta(contentIndex: idx, delta: s, partial: partial))
                }
            case .toolCall(let hint):
                if openBlockIdx == nil {
                    toolCounter += 1
                    openBlockIdx = partial.content.count
                    partial.content.append(.toolCall(ToolCall(id: "call_muse_\(toolCounter)", name: hint, arguments: [:])))
                    stream.push(.toolCallStart(contentIndex: openBlockIdx!, partial: partial))
                }
                toolBuf += s
                stream.push(.toolCallDelta(contentIndex: openBlockIdx!, delta: s, partial: partial))
            case .header, .needStart:
                break
            }
        }

        func closeOpenBlock() {
            flushUTF8()
            guard let idx = openBlockIdx else { return }
            openBlockIdx = nil
            switch partial.content[idx] {
            case .thinking(let th):
                stream.push(.thinkingEnd(contentIndex: idx, content: th.thinking, partial: partial))
            case .text(let tx):
                stream.push(.textEnd(contentIndex: idx, content: tx.text, partial: partial))
            case .toolCall(let tc):
                let raw = toolBuf
                toolBuf = ""
                let callId = "call_muse_\(toolCounter)"
                let finalCall = Self.finalizeToolCall(callId: callId, recipientHint: tc.name.isEmpty ? nil : tc.name, raw: raw, tools: tools)
                partial.content[idx] = .toolCall(finalCall)
                hasToolCalls = true
                stream.push(.toolCallEnd(contentIndex: idx, toolCall: finalCall, partial: partial))
            default: break
            }
        }

        // Auto-restore cwd .m4apc SSD KV cache on cold launch (or when in-RAM prefix has 0 overlap)
        let useDiskCache = CoreAILiveTelemetry.shared.getAutoProjectCache()
            && ProcessInfo.processInfo.environment["PI_MUSE_NO_DISK_CACHE"] != "1"
        let projKey = CoreAILiveTelemetry.projectCacheName(modelTag: "muse15_m4")
        let diskCacheDir = eng.resolvedPaths.cacheDir
        let sysCacheURL = diskCacheDir.appendingPathComponent("\(projKey)_sys.m4apc")
        let sessCacheURL = diskCacheDir.appendingPathComponent("\(projKey)_sess.m4apc")

        var preCached = MuseMetal4Engine.reusablePrefixLength(
            savedTokens: eng.currentCommittedTokens,
            savedPos: eng.currentKVPosition,
            newTokens: promptTokens
        )
        if useDiskCache && temp <= 0.05 && preCached < 256 {
            var bestURL: URL? = nil
            var bestReuse = preCached
            for candidateURL in [sessCacheURL, sysCacheURL] where FileManager.default.fileExists(atPath: candidateURL.path) {
                if let peeked = MuseMetal4Engine.peekAPCTokens(url: candidateURL) {
                    let usable = MuseMetal4Engine.reusablePrefixLength(
                        savedTokens: peeked.tokens,
                        savedPos: peeked.position,
                        newTokens: promptTokens
                    )
                    if usable > bestReuse && usable >= 256 {
                        bestReuse = usable
                        bestURL = candidateURL
                    }
                }
            }
            if let url = bestURL {
                do {
                    let (restored, bytes, loadMs) = try eng.loadAPCFromDisk(url: url)
                    preCached = bestReuse
                    fputs(String(format: "[Muse Auto-APC] Restored '%@' (%d/%d tok, %.1f MB) from SSD in %.1f ms\n",
                                 url.deletingPathExtension().lastPathComponent, bestReuse, restored.count,
                                 Double(bytes) / (1024.0 * 1024.0), loadMs), stderr)
                } catch {
                    preCached = 0
                    fputs("[Muse Auto-APC] Failed to restore '\(url.lastPathComponent)' from SSD (engine KV rolled back): \(error)\n", stderr)
                }
            }
        }

        let turnT0 = CFAbsoluteTimeGetCurrent()
        var startedDecode = false
        CoreAILiveTelemetry.shared.beginPrefill(
            promptTokens: promptTokens.count,
            cachedPrefix: preCached,
            maxContext: eng.maxContextCap
        )

        let stats = try eng.generateStream(
            promptTokens: promptTokens,
            maxNewTokens: maxTok,
            temperature: temp,
            topP: 0.95,
            repeatPenalty: 1.0,
            isMostlyASCII: isMostlyASCII,
            shouldStop: { signal?.isCancelled == true },
            onToken: { tok in
                if tok == MuseChatEncoder.eosId || tok == MuseChatEncoder.eotId {
                    closeOpenBlock()
                    return
                }
                if !startedDecode {
                    startedDecode = true
                    CoreAILiveTelemetry.shared.beginDecode(ttftMs: (CFAbsoluteTimeGetCurrent() - turnT0) * 1000.0)
                }
                genCount += 1
                if genCount == 1 || genCount % 4 == 0 {
                    CoreAILiveTelemetry.shared.updateDecode(
                        generated: genCount,
                        rounds: max(1, genCount / 6),
                        totalAccepted: genCount,
                        draftMs: 0,
                        verifyMs: 0,
                        blockK: 8
                    )
                }
                if tok == MuseChatEncoder.eomId {
                    closeOpenBlock()
                    headerTokens.removeAll(keepingCapacity: true)
                    phase = .needStart
                    return
                }
                if tok == MuseChatEncoder.startId {
                    closeOpenBlock()
                    headerTokens.removeAll(keepingCapacity: true)
                    phase = .header
                    return
                }
                if tok == MuseChatEncoder.messageId {
                    let hdr = ((try? eng.tokenizer.decode(headerTokens[...])) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    headerTokens.removeAll(keepingCapacity: true)
                    // Header forms: "to=self", "assistant to=self", "to=user", "to=commentary", "to=bash", etc.
                    let target: String
                    if let r = hdr.range(of: "to=") {
                        target = String(hdr[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    } else {
                        target = hdr
                    }
                    if target == "self" || target == "thought" {
                        phase = .thinking
                    } else if target == "user" || target == "commentary" || target.isEmpty {
                        phase = .text
                    } else {
                        toolBuf = ""
                        phase = .toolCall(target)
                    }
                    return
                }
                if tok < 200_000 {
                    switch phase {
                    case .header:
                        if headerTokens.count < 64 { headerTokens.append(tok) }
                    case .thinking:
                        thinkCount += 1
                        if let bytes = try? eng.tokenizer.visibleBytes(tok) {
                            appendDelta(utf8.append(bytes))
                        }
                    case .text, .toolCall:
                        if let bytes = try? eng.tokenizer.visibleBytes(tok) {
                            appendDelta(utf8.append(bytes))
                        }
                    case .needStart:
                        break
                    }
                }
            }
        )

        closeOpenBlock()
        CoreAILiveTelemetry.shared.markTurnComplete(generated: genCount)
        let stopReason = Self.mapStopReason(
            stats.stopReason,
            cancelled: signal?.isCancelled == true,
            hasToolCalls: hasToolCalls
        )
        partial.stopReason = stopReason
        partial.usage = Usage(
            input: stats.promptTokens - stats.cachedTokens,
            output: genCount,
            cacheRead: stats.cachedTokens,
            cacheWrite: stats.promptTokens - stats.cachedTokens,
            reasoning: thinkCount > 0 ? thinkCount : nil,
            totalTokens: stats.promptTokens + genCount
        )
        fputs(String(format: "[Muse Metal4] prompt=%d cached=%d gen=%d spec=%@ eng=%@ ttft=%.0fms tps=%.2f stop=%@\n",
                     stats.promptTokens, stats.cachedTokens, genCount,
                     stats.usedSpeculative ? "DF2" : "AR",
                     stats.usedEnglishShortlist ? "128k" : "202k",
                     stats.firstTokenMs, stats.decodeTPS, stats.stopReason), stderr)

        // Auto-persist .m4apc SSD KV cache for instant cold restarts in the same project cwd!
        if useDiskCache && stats.usedSpeculative && stats.stopReason != "aborted" && eng.currentKVPosition >= 256 {
            let pos = eng.currentKVPosition
            let targetURL = pos <= 2048 ? sysCacheURL : sessCacheURL
            let alreadySame: Bool
            if FileManager.default.fileExists(atPath: targetURL.path),
               let peeked = MuseMetal4Engine.peekAPCTokens(url: targetURL),
               peeked.position == pos,
               peeked.tokens == eng.currentCommittedTokens {
                alreadySame = true
            } else {
                alreadySame = false
            }
            if !alreadySame {
                do {
                    let (savedToks, bytes, saveMs) = try eng.saveAPCToDisk(url: targetURL)
                    fputs(String(format: "[Muse Auto-APC] Saved '%@' (%d tok, %.1f MB) to SSD in %.1f ms\n",
                                 targetURL.deletingPathExtension().lastPathComponent, savedToks,
                                 Double(bytes) / (1024.0 * 1024.0), saveMs), stderr)
                } catch {
                    fputs("[Muse Auto-APC] Failed to save '\(targetURL.lastPathComponent)' to SSD: \(error)\n", stderr)
                }
            }
        }
        if stopReason == .aborted {
            stream.push(.error(reason: .aborted, error: partial))
        } else {
            stream.push(.done(reason: stopReason, message: partial))
        }
        stream.end()
    }
}

@available(macOS 26.0, *)
public func museSaveDiskAPC(name: String, baseUrl: String? = nil) async throws -> (path: String, tokens: Int, bytes: Int, saveMs: Double) {
    try await AppleMuseRuntime.shared.saveDiskAPC(name: name, baseUrl: baseUrl)
}

@available(macOS 26.0, *)
public func museLoadDiskAPC(name: String, baseUrl: String? = nil) async throws -> (path: String, tokens: Int, bytes: Int, loadMs: Double) {
    try await AppleMuseRuntime.shared.loadDiskAPC(name: name, baseUrl: baseUrl)
}

@available(macOS 26.0, *)
public func museCacheStatus(baseUrl: String? = nil) async -> (activeTokens: Int, diskFiles: [(name: String, bytes: Int)], autoEnabled: Bool, cwdCacheName: String) {
    await AppleMuseRuntime.shared.cacheStatus(baseUrl: baseUrl)
}
#endif
