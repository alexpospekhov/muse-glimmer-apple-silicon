import Darwin
import Foundation
import Network
import PiSwiftAI
import Synchronization

/// Zero-dependency native Apple Silicon OpenAI-compatible HTTP/SSE server powered by `Network.framework` (`NWListener`)
/// and in-process `AppleMuseRuntime` (Muse Glimmer 1.5 30B Metal 4 + JANGH2 + DFlash2 + `.m4apc` SSD KV).
/// Usage: `pi-coding-agent --serve [port]` or `pi-coding-agent serve [--port 8090] [--host 127.0.0.1] [--model muse-glimmer-1.5-30b-metal4]`
enum CoreAIOpenAIServer {
    private static let activeInferenceRequests = Mutex<Int>(0)

    private struct ShutdownState {
        var triggered = false
        var continuation: CheckedContinuation<Void, Never>?
    }

    struct Config: Sendable {
        var host: String = "127.0.0.1"
        var port: UInt16 = 8090
        var defaultModelId: String = "muse-glimmer-1.5-30b-metal4"
        var explicitModelId: Bool = false
    }

    internal enum ModelResolutionError: LocalizedError, Sendable, Equatable {
        case unknownModel(id: String)
        case unavailableModel(id: String, path: String)
        case noAvailableDefaultModel

        var errorDescription: String? {
            switch self {
            case .unknownModel(let id):
                return "Unknown Apple Core AI model '\(id)'. Refusing to silently fall back to another engine/model (set PI_COREAI_ALLOW_FALLBACK=1 to opt in)."
            case .unavailableModel(let id, let path):
                return "Requested Apple Core AI model '\(id)' is unavailable on disk at \(path). Refusing to silently fall back to another engine/model (set PI_COREAI_ALLOW_FALLBACK=1 to opt in)."
            case .noAvailableDefaultModel:
                return "No available Apple Core AI model directory found on disk."
            }
        }
    }

    static func parseConfig(_ args: [String]) -> Config {
        var cfg = Config()
        var i = 0
        while i < args.count {
            let a = args[i]
            if a == "--serve" {
                if i + 1 < args.count, !args[i + 1].hasPrefix("-"), let p = UInt16(args[i + 1]) {
                    cfg.port = p; i += 2; continue
                }
                i += 1; continue
            } else if a.hasPrefix("--serve=") {
                let v = String(a.dropFirst("--serve=".count))
                if let p = UInt16(v) { cfg.port = p }
                else if v.hasPrefix(":"), let p = UInt16(v.dropFirst()) { cfg.port = p }
            } else if (a == "--port" || a == "-p"), i + 1 < args.count, let p = UInt16(args[i + 1]) {
                cfg.port = p; i += 2; continue
            } else if a.hasPrefix("--port="), let p = UInt16(a.dropFirst("--port=".count)) {
                cfg.port = p
            } else if a == "--host", i + 1 < args.count {
                cfg.host = args[i + 1]; i += 2; continue
            } else if a.hasPrefix("--host=") {
                cfg.host = String(a.dropFirst("--host=".count))
            } else if a == "--model", i + 1 < args.count {
                cfg.defaultModelId = args[i + 1]; cfg.explicitModelId = true; i += 2; continue
            } else if a.hasPrefix("--model=") {
                cfg.defaultModelId = String(a.dropFirst("--model=".count)); cfg.explicitModelId = true
            } else if a.hasPrefix(":"), let p = UInt16(a.dropFirst()) {
                cfg.port = p
            } else if let p = UInt16(a) {
                cfg.port = p
            }
            i += 1
        }
        return cfg
    }

    static func run(args: [String]) async {
        let cfg = parseConfig(args)

        let resolvedDefault: Model
        do {
            resolvedDefault = try resolveModel(cfg.defaultModelId, explicitRequest: cfg.explicitModelId)
        } catch {
            fputs("[CoreAI Serve] \(error.localizedDescription)\n", stderr)
            Darwin.exit(1)
        }
        fputs("[CoreAI Serve] Starting native Network.framework OpenAI API on http://\(cfg.host):\(cfg.port)/v1 (default: \(resolvedDefault.id))\n", stderr)
        fputs("[CoreAI Serve] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions (stream + tools + ANE vision + APC)\n", stderr)

        guard let nwPort = NWEndpoint.Port(rawValue: cfg.port) else {
            fputs("[CoreAI Serve] Invalid port: \(cfg.port)\n", stderr)
            Darwin.exit(1)
        }
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        if cfg.host == "127.0.0.1" || cfg.host == "localhost" {
            params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: nwPort)
        } else {
            params.requiredLocalEndpoint = NWEndpoint.hostPort(host: NWEndpoint.Host(cfg.host), port: nwPort)
        }

        let listener: NWListener
        do {
            listener = try NWListener(using: params)
        } catch {
            fputs("[CoreAI Serve] Failed to bind \(cfg.host):\(cfg.port): \(error)\n", stderr)
            Darwin.exit(1)
        }

        let queue = DispatchQueue(label: "com.piswift.coreai.http", qos: .userInitiated)
        listener.stateUpdateHandler = { state in
            switch state {
            case .ready:
                fputs("[CoreAI Serve] Ready on http://\(cfg.host):\(cfg.port)/v1 (0 Python / 0 MLX)\n", stderr)
            case .failed(let err):
                fputs("[CoreAI Serve] Listener failed: \(err)\n", stderr)
                Darwin.exit(1)
            default:
                break
            }
        }
        listener.newConnectionHandler = { conn in
            conn.start(queue: queue)
            Task {
                await handleConnection(conn, defaultModelId: resolvedDefault.id)
            }
        }
        listener.start(queue: queue)

        // 1 Hz zero-work Metal residency keepalive while idle so macOS 27 Metal 4 does not evict the 23 GB
        // residency set after 1.5 s of idle (+225–260 ms cold wake-up penalty between HTTP turns).
        #if os(macOS)
        let keepaliveTask: Task<Void, Never>?
        if #available(macOS 26.0, *) {
            keepaliveTask = Task.detached(priority: .utility) {
                while !Task.isCancelled {
                    do {
                        try await Task.sleep(for: .seconds(1))
                    } catch {
                        break
                    }
                    guard !Task.isCancelled else { break }
                    let isIdle = activeInferenceRequests.withLock { $0 == 0 }
                    if isIdle {
                        _ = await coreAIPingResidency()
                    }
                }
            }
        } else {
            keepaliveTask = nil
        }
        #endif

        // Run until SIGINT/SIGTERM, then cancel keepalive and listener cleanly
        let sigQueue = DispatchQueue(label: "com.piswift.coreai.http.signals")
        let shutdownState = Mutex(ShutdownState())
        var signalSources: [DispatchSourceSignal] = []
        for sig in [SIGINT, SIGTERM] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: sigQueue)
            src.setEventHandler {
                let cont = shutdownState.withLock { state -> CheckedContinuation<Void, Never>? in
                    state.triggered = true
                    let c = state.continuation
                    state.continuation = nil
                    return c
                }
                cont?.resume()
            }
            src.resume()
            signalSources.append(src)
        }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let alreadyTriggered = shutdownState.withLock { state -> Bool in
                if state.triggered { return true }
                state.continuation = cont
                return false
            }
            if alreadyTriggered { cont.resume() }
        }
        for src in signalSources { src.cancel() }
        signal(SIGINT, SIG_DFL)
        signal(SIGTERM, SIG_DFL)
        #if os(macOS)
        keepaliveTask?.cancel()
        _ = await keepaliveTask?.value
        #endif
        listener.cancel()
    }

    internal static func resolveModel(
        _ requestedId: String?,
        explicitRequest: Bool = false,
        allowFallback: Bool? = nil,
        env: [String: String] = ProcessInfo.processInfo.environment,
        availableModels: [Model]? = nil,
        fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) }
    ) throws -> Model {
        let all = availableModels ?? getModels(provider: .appleCoreAI)
        let fallbackAllowed = allowFallback ?? (env["PI_COREAI_ALLOW_FALLBACK"] == "1")
        let trimmedReq = requestedId?.trimmingCharacters(in: .whitespacesAndNewlines)

        if let req = trimmedReq, !req.isEmpty {
            if let exact = all.first(where: { $0.id == req }) {
                if exact.baseUrl.isEmpty || fileExists(exact.baseUrl) {
                    return exact
                }
                if explicitRequest && !fallbackAllowed {
                    throw ModelResolutionError.unavailableModel(id: exact.id, path: exact.baseUrl)
                }
            } else if explicitRequest && !fallbackAllowed {
                throw ModelResolutionError.unknownModel(id: req)
            }
        }

        let fallbackOrder = [
            "muse-glimmer-1.5-30b-metal4",
        ]
        for candidateId in fallbackOrder {
            if let m = all.first(where: { $0.id == candidateId && ($0.baseUrl.isEmpty || fileExists($0.baseUrl)) }) {
                return m
            }
        }
        if let anyAvailable = all.first(where: { $0.baseUrl.isEmpty || fileExists($0.baseUrl) }) {
            return anyAvailable
        }
        throw ModelResolutionError.noAvailableDefaultModel
    }

    private struct HTTPRequest: Sendable {
        let method: String
        let path: String
        let body: Data
    }

    private static func readHTTPRequest(_ conn: NWConnection) async -> HTTPRequest? {
        var buffer = Data()
        let sep = Data("\r\n\r\n".utf8)
        var headerEnd: Int? = nil
        var contentLength = 0

        while true {
            let chunk: Data? = await withCheckedContinuation { cont in
                conn.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, isComplete, error in
                    if error != nil { cont.resume(returning: nil); return }
                    if let data, !data.isEmpty { cont.resume(returning: data); return }
                    cont.resume(returning: isComplete ? Data() : nil)
                }
            }
            guard let chunk, !chunk.isEmpty else { break }
            buffer.append(chunk)
            if headerEnd == nil, let range = buffer.range(of: sep) {
                headerEnd = range.upperBound
                let headerStr = String(decoding: buffer[..<range.lowerBound], as: UTF8.self)
                for line in headerStr.split(separator: "\r\n").dropFirst() {
                    let low = line.lowercased()
                    if low.hasPrefix("content-length:") {
                        contentLength = Int(low.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)) ?? 0
                    }
                }
            }
            if let hEnd = headerEnd, buffer.count - hEnd >= contentLength {
                break
            }
        }
        guard let hEnd = headerEnd else { return nil }
        let headerStr = String(decoding: buffer[..<(hEnd - 4)], as: UTF8.self)
        guard let firstLine = headerStr.split(separator: "\r\n").first else { return nil }
        let parts = firstLine.split(separator: " ")
        guard parts.count >= 2 else { return nil }
        let method = String(parts[0])
        let rawPath = String(parts[1])
        let path = rawPath.split(separator: "?", maxSplits: 1).first.map(String.init) ?? rawPath
        let body = Data(buffer[hEnd ..< min(buffer.count, hEnd + contentLength)])
        return HTTPRequest(method: method, path: path, body: body)
    }

    private static func sendRaw(_ conn: NWConnection, _ data: Data) async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            conn.send(content: data, completion: .contentProcessed { _ in
                cont.resume()
            })
        }
    }

    private static func sendJSON(_ conn: NWConnection, status: String = "200 OK", obj: Any) async {
        let body = (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data("{}".utf8)
        let hdr = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
        var out = Data(hdr.utf8)
        out.append(body)
        await sendRaw(conn, out)
    }

    private static func handleConnection(_ conn: NWConnection, defaultModelId: String) async {
        defer { conn.cancel() }
        guard let req = await readHTTPRequest(conn) else { return }

        if req.method == "OPTIONS" {
            let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n"
            await sendRaw(conn, Data(hdr.utf8))
            return
        }

        if req.method == "GET" && (req.path == "/health" || req.path == "/") {
            let snap = CoreAILiveTelemetry.shared.snapshot()
            var pinnedSlots = 0
            var activeToks = 0
            #if os(macOS)
            if defaultModelId.hasPrefix("muse-glimmer") {
                if #available(macOS 26.0, *) {
                    let st = await museCacheStatus()
                    activeToks = st.activeTokens
                }
            } else {
                #if canImport(CoreAI)
                if #available(macOS 27.0, *) {
                    let st = await coreAICacheStatus()
                    pinnedSlots = st.pinnedSlots
                    activeToks = st.activeTokens
                }
                #endif
            }
            #endif
            let vMode = CoreAILiveTelemetry.shared.getVisionResolution()
            await sendJSON(conn, obj: [
                "status": "ok",
                "engine": "apple-coreai",
                "model": defaultModelId,
                "badge": snap.runtimeBadge,
                "wired_gb": (snap.wiredMemGB * 10).rounded() / 10,
                "vision_mode": vMode == 0 ? "auto" : "\(vMode)",
                "last_vision_res": snap.lastVisionRes,
                "apc_active_tokens": activeToks,
                "apc_pinned_lru_slots": pinnedSlots,
            ])
            return
        }

        if req.path.hasPrefix("/v1/coreai/cache") {
            await handleCacheEndpoint(conn, method: req.method, path: req.path, body: req.body, defaultModelId: defaultModelId)
            return
        }

        if req.method == "GET" && req.path == "/v1/models" {
            let now = Int(Date().timeIntervalSince1970)
            let models = getModels(provider: .appleCoreAI)
                .filter { $0.baseUrl.isEmpty || FileManager.default.fileExists(atPath: $0.baseUrl) }
                .map { m -> [String: Any] in
                    ["id": m.id, "object": "model", "created": now, "owned_by": "apple-coreai"]
                }
            await sendJSON(conn, obj: ["object": "list", "data": models])
            return
        }

        if req.method == "POST" && req.path == "/v1/chat/completions" {
            await handleChatCompletions(conn, body: req.body, defaultModelId: defaultModelId)
            return
        }

        await sendJSON(conn, status: "404 Not Found", obj: ["error": ["message": "Not found: \(req.method) \(req.path)"]])
    }

    internal enum MaxTokensValidationError: LocalizedError, Sendable, Equatable {
        case invalidValue(field: String, message: String)

        var errorDescription: String? {
            switch self {
            case .invalidValue(_, let message): return message
            }
        }
    }

    internal enum CacheBackend: Sendable, Equatable {
        case muse(modelId: String, baseUrl: String?)
        case qwen4(modelId: String, modelDir: String?)
    }

    internal static func isMuseModel(_ model: Model) -> Bool {
        model.id.hasPrefix("muse-glimmer")
    }

    internal static func parseValidatedMaxTokens(_ json: [String: Any], defaultValue: Int = 4096) throws -> Int {
        for field in ["max_tokens", "max_completion_tokens"] {
            guard let raw = json[field], !(raw is NSNull) else { continue }
            guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
                throw MaxTokensValidationError.invalidValue(
                    field: field,
                    message: "Invalid '\(field)': must be a positive integer (> 0)."
                )
            }
            if CFNumberIsFloatType(num) {
                guard let parsed = Int(exactly: num.doubleValue), parsed > 0 else {
                    throw MaxTokensValidationError.invalidValue(
                        field: field,
                        message: "Invalid '\(field)' (\(raw)): must be a positive integer (> 0)."
                    )
                }
                return parsed
            }
            guard num.compare(NSNumber(value: 0)) == .orderedDescending,
                  num.compare(NSNumber(value: Int.max)) != .orderedDescending else {
                throw MaxTokensValidationError.invalidValue(
                    field: field,
                    message: "Invalid '\(field)' (\(raw)): must be a positive integer (> 0)."
                )
            }
            return num.intValue
        }
        return defaultValue
    }

    internal static func resolveCacheBackend(
        explicitModelId: String?,
        defaultModelId: String,
        env: [String: String] = ProcessInfo.processInfo.environment,
        availableModels: [Model]? = nil,
        fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) }
    ) throws -> CacheBackend {
        let trimmed = explicitModelId?.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasExplicit = (trimmed?.isEmpty == false)
        let m = try resolveModel(
            hasExplicit ? trimmed : defaultModelId,
            explicitRequest: hasExplicit,
            env: env,
            availableModels: availableModels,
            fileExists: fileExists
        )
        let dir = m.baseUrl.trimmingCharacters(in: .whitespacesAndNewlines)
        let optDir: String? = dir.isEmpty ? nil : dir
        if isMuseModel(m) {
            return .muse(modelId: m.id, baseUrl: optDir)
        }
        return .qwen4(modelId: m.id, modelDir: optDir)
    }

    private static func handleCacheEndpoint(_ conn: NWConnection, method: String, path: String, body: Data, defaultModelId: String) async {
        #if os(macOS)
        do {
            let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] ?? [:]
            let explicitModel = (json["model"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            if method == "GET" && path == "/v1/coreai/cache" {
                let backend = try resolveCacheBackend(explicitModelId: explicitModel, defaultModelId: defaultModelId)
                switch backend {
                case .muse(_, let baseUrl):
                    if #available(macOS 26.0, *) {
                        let st = await museCacheStatus(baseUrl: baseUrl)
                        let files = st.diskFiles.map { ["name": $0.name, "bytes": $0.bytes] as [String: Any] }
                        await sendJSON(conn, obj: [
                            "backend": "muse-m4apc",
                            "active_tokens": st.activeTokens,
                            "auto_project_cache": st.autoEnabled,
                            "cwd_cache_name": st.cwdCacheName,
                            "disk_files": files,
                        ])
                        return
                    }
                case .qwen4:
                    #if canImport(CoreAI)
                    if #available(macOS 27.0, *) {
                        let st = await coreAICacheStatus()
                        let files = st.diskFiles.map { ["name": $0.name, "bytes": $0.bytes] as [String: Any] }
                        await sendJSON(conn, obj: [
                            "backend": "qwen4-q4apc",
                            "active_tokens": st.activeTokens,
                            "pinned_lru_slots": st.pinnedSlots,
                            "rolling_snapshots": st.rollingSnapshots,
                            "auto_project_cache": st.autoEnabled,
                            "cwd_cache_name": st.cwdCacheName,
                            "disk_files": files,
                        ])
                        return
                    }
                    #endif
                }
            }

            let scope = (json["scope"] as? String) ?? "active"
            if method == "POST" && path == "/v1/coreai/cache/save" {
                let backend = try resolveCacheBackend(explicitModelId: explicitModel, defaultModelId: defaultModelId)
                switch backend {
                case .muse(_, let baseUrl):
                    if #available(macOS 26.0, *) {
                        let name = (json["name"] as? String) ?? CoreAILiveTelemetry.projectCacheName(modelTag: "muse15_m4")
                        let r = try await museSaveDiskAPC(name: name, baseUrl: baseUrl)
                        await sendJSON(conn, obj: [
                            "status": "saved", "backend": "muse-m4apc", "name": name, "scope": "active", "path": r.path,
                            "tokens": r.tokens, "bytes": r.bytes, "save_ms": (r.saveMs * 10).rounded() / 10,
                        ])
                        return
                    }
                case .qwen4:
                    #if canImport(CoreAI)
                    if #available(macOS 27.0, *) {
                        let name = (json["name"] as? String) ?? CoreAILiveTelemetry.projectCacheName()
                        let r = try await coreAISaveDiskAPC(name: name, scope: scope)
                        await sendJSON(conn, obj: [
                            "status": "saved", "backend": "qwen4-q4apc", "name": name, "scope": scope, "path": r.path,
                            "tokens": r.tokens, "bytes": r.bytes, "save_ms": (r.saveMs * 10).rounded() / 10,
                        ])
                        return
                    }
                    #endif
                }
            }

            if method == "POST" && path == "/v1/coreai/cache/load" {
                let backend = try resolveCacheBackend(explicitModelId: explicitModel, defaultModelId: defaultModelId)
                switch backend {
                case .muse(_, let baseUrl):
                    if #available(macOS 26.0, *) {
                        let name = (json["name"] as? String) ?? CoreAILiveTelemetry.projectCacheName(modelTag: "muse15_m4")
                        let r = try await museLoadDiskAPC(name: name, baseUrl: baseUrl)
                        await sendJSON(conn, obj: [
                            "status": "loaded", "backend": "muse-m4apc", "name": name, "path": r.path,
                            "tokens": r.tokens, "bytes": r.bytes, "load_ms": (r.loadMs * 10).rounded() / 10,
                        ])
                        return
                    }
                case .qwen4(_, let mDir):
                    #if canImport(CoreAI)
                    if #available(macOS 27.0, *) {
                        let name = (json["name"] as? String) ?? CoreAILiveTelemetry.projectCacheName()
                        let r = try await coreAILoadDiskAPC(name: name, modelDir: mDir)
                        await sendJSON(conn, obj: [
                            "status": "loaded", "backend": "qwen4-q4apc", "name": name, "path": r.path,
                            "tokens": r.tokens, "bytes": r.bytes, "load_ms": (r.loadMs * 10).rounded() / 10,
                        ])
                        return
                    }
                    #endif
                }
            }
        } catch let err as ModelResolutionError {
            let (status, code): (String, String)
            switch err {
            case .unknownModel:
                (status, code) = ("404 Not Found", "model_not_found")
            case .unavailableModel, .noAvailableDefaultModel:
                (status, code) = ("503 Service Unavailable", "model_unavailable")
            }
            await sendJSON(conn, status: status, obj: [
                "error": ["message": err.localizedDescription, "type": "invalid_request_error", "code": code],
            ])
            return
        } catch {
            await sendJSON(conn, status: "500 Internal Server Error", obj: ["error": ["message": error.localizedDescription]])
            return
        }
        #endif
        await sendJSON(conn, status: "404 Not Found", obj: ["error": ["message": "Unsupported cache endpoint: \(method) \(path)"]])
    }

    private static func handleChatCompletions(_ conn: NWConnection, body: Data, defaultModelId: String) async {
        guard let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
              let rawMessages = json["messages"] as? [[String: Any]] else {
            await sendJSON(conn, status: "400 Bad Request", obj: ["error": ["message": "Invalid JSON or missing 'messages'"]])
            return
        }

        let rawRequestedModel = (json["model"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasExplicitModel = (rawRequestedModel?.isEmpty == false)
        let model: Model
        do {
            model = try resolveModel(hasExplicitModel ? rawRequestedModel : defaultModelId, explicitRequest: hasExplicitModel)
        } catch let err as ModelResolutionError {
            let (status, code): (String, String)
            switch err {
            case .unknownModel:
                (status, code) = ("404 Not Found", "model_not_found")
            case .unavailableModel, .noAvailableDefaultModel:
                (status, code) = ("503 Service Unavailable", "model_unavailable")
            }
            await sendJSON(conn, status: status, obj: [
                "error": ["message": err.localizedDescription, "type": "invalid_request_error", "code": code],
            ])
            return
        } catch {
            await sendJSON(conn, status: "500 Internal Server Error", obj: ["error": ["message": error.localizedDescription]])
            return
        }
        let isStream = (json["stream"] as? Bool) ?? false
        let jsonNumber: (String) -> Double? = { key in
            guard let n = json[key] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
            let d = n.doubleValue
            return d.isFinite ? d : nil
        }
        let temperature = jsonNumber("temperature")
        var samplingParams: SamplingParams = [:]
        for key in ["top_p", "repetition_penalty", "repeat_penalty", "presence_penalty"] {
            if let v = jsonNumber(key) { samplingParams[key] = AnyCodable(v) }
        }
        let maxTokens: Int
        do {
            maxTokens = try parseValidatedMaxTokens(json, defaultValue: 4096)
        } catch let err as MaxTokensValidationError {
            await sendJSON(conn, status: "400 Bad Request", obj: [
                "error": [
                    "message": err.localizedDescription,
                    "type": "invalid_request_error",
                    "code": "invalid_max_tokens",
                ],
            ])
            return
        } catch {
            await sendJSON(conn, status: "400 Bad Request", obj: ["error": ["message": error.localizedDescription]])
            return
        }

        let reasoning: PiSwiftAI.ThinkingLevel?
        switch (json["reasoning_effort"] as? String)?.lowercased() {
        case "low", "minimal": reasoning = .low
        case "medium": reasoning = .medium
        case "high": reasoning = .high
        case "xhigh", "max": reasoning = .xhigh
        default: reasoning = nil
        }

        var tools: [AITool] = []
        if let rawTools = json["tools"] as? [[String: Any]] {
            for rt in rawTools {
                guard let fn = rt["function"] as? [String: Any],
                      let name = fn["name"] as? String else { continue }
                let desc = (fn["description"] as? String) ?? ""
                let paramsRaw = (fn["parameters"] as? [String: Any]) ?? [:]
                let params = paramsRaw.mapValues { AnyCodable($0) }
                tools.append(AITool(name: name, description: desc, parameters: params))
            }
        }

        var systemTexts: [String] = []
        var piMessages: [Message] = []
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)

        for m in rawMessages {
            let role = (m["role"] as? String) ?? "user"
            switch role {
            case "system", "developer":
                if let s = m["content"] as? String, !s.isEmpty { systemTexts.append(s) }
            case "user":
                if let s = m["content"] as? String {
                    piMessages.append(.user(UserMessage(content: .text(s), timestamp: nowMs)))
                } else if let parts = m["content"] as? [[String: Any]] {
                    var blocks: [ContentBlock] = []
                    for p in parts {
                        let ptype = (p["type"] as? String) ?? ""
                        if ptype == "text", let t = p["text"] as? String {
                            blocks.append(.text(TextContent(text: t)))
                        } else if ptype == "image_url",
                                  let iu = p["image_url"] as? [String: Any],
                                  let urlStr = iu["url"] as? String,
                                  urlStr.hasPrefix("data:"),
                                  let comma = urlStr.firstIndex(of: ",") {
                            let meta = String(urlStr[urlStr.index(urlStr.startIndex, offsetBy: 5) ..< comma])
                            let mime = meta.split(separator: ";").first.map(String.init) ?? "image/png"
                            let b64 = String(urlStr[urlStr.index(after: comma)...])
                            blocks.append(.image(ImageContent(data: b64, mimeType: mime)))
                        }
                    }
                    piMessages.append(.user(UserMessage(content: .blocks(blocks), timestamp: nowMs)))
                }
            case "assistant":
                var blocks: [ContentBlock] = []
                if let s = m["content"] as? String, !s.isEmpty {
                    blocks.append(.text(TextContent(text: s)))
                }
                if let tcs = m["tool_calls"] as? [[String: Any]] {
                    for tc in tcs {
                        guard let fn = tc["function"] as? [String: Any],
                              let name = fn["name"] as? String else { continue }
                        let id = (tc["id"] as? String) ?? "call_\(UUID().uuidString.prefix(8))"
                        let argStr = (fn["arguments"] as? String) ?? "{}"
                        let argObj = (try? JSONSerialization.jsonObject(with: Data(argStr.utf8))) as? [String: Any] ?? [:]
                        blocks.append(.toolCall(ToolCall(id: id, name: name, arguments: argObj.mapValues { AnyCodable($0) })))
                    }
                }
                piMessages.append(.assistant(AssistantMessage(
                    content: blocks, api: .appleCoreAI, provider: "apple-coreai", model: model.id,
                    usage: Usage(input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0),
                    stopReason: .stop, timestamp: nowMs
                )))
            case "tool":
                let tcId = (m["tool_call_id"] as? String) ?? "call_0"
                let tName = (m["name"] as? String) ?? "tool"
                let text = (m["content"] as? String) ?? ""
                piMessages.append(.toolResult(ToolResultMessage(
                    toolCallId: tcId, toolName: tName, content: [.text(TextContent(text: text))],
                    isError: false, timestamp: nowMs
                )))
            default:
                break
            }
        }

        let context = Context(
            systemPrompt: systemTexts.isEmpty ? nil : systemTexts.joined(separator: "\n\n"),
            messages: piMessages,
            tools: tools.isEmpty ? nil : tools
        )
        let options = SimpleStreamOptions(
            temperature: temperature,
            samplingParams: samplingParams.isEmpty ? nil : samplingParams,
            maxTokens: maxTokens,
            reasoning: reasoning
        )
        activeInferenceRequests.withLock { $0 += 1 }
        defer { activeInferenceRequests.withLock { $0 -= 1 } }
        let evStream: AssistantMessageEventStream
        do {
            evStream = try PiSwiftAI.streamSimple(model: model, context: context, options: options)
        } catch {
            await sendJSON(conn, status: "500 Internal Server Error", obj: ["error": ["message": error.localizedDescription]])
            return
        }

        let cmplId = "chatcmpl-\(UUID().uuidString.prefix(12).lowercased())"
        let created = Int(Date().timeIntervalSince1970)

        if isStream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
            await sendRaw(conn, Data(hdr.utf8))
            await streamSSEEvents(cmplId: cmplId, created: created, modelId: model.id, evStream: evStream) { chunkData in
                await sendRaw(conn, chunkData)
            }
            return
        }

        let finalMsg = await evStream.result()
        let (status, payload) = buildCompletionResponse(cmplId: cmplId, created: created, modelId: model.id, finalMsg: finalMsg)
        await sendJSON(conn, status: status, obj: payload)
    }

    internal static func openAIFinishReason(for message: AssistantMessage?) -> String {
        switch message?.stopReason {
        case .toolUse: return "tool_calls"
        case .length: return "length"
        case .stop: return "stop"
        case .aborted: return "aborted"
        case .deferred: return "deferred"
        case .error, .pending, .none: return "error"
        }
    }

    internal static func serializeToolCallArguments(_ call: ToolCall) -> String {
        let argsObj: [String: Any] = call.arguments.mapValues { $0.value }
        return (try? JSONSerialization.data(withJSONObject: argsObj, options: [.sortedKeys]))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
    }

    internal static func buildCompletionResponse(
        cmplId: String,
        created: Int,
        modelId: String,
        finalMsg: AssistantMessage
    ) -> (status: String, body: [String: Any]) {
        if finalMsg.stopReason == .error || finalMsg.stopReason == .pending {
            let msg = finalMsg.errorMessage ?? "Inference error"
            return ("500 Internal Server Error", [
                "error": [
                    "message": msg,
                    "type": "server_error",
                    "code": "error",
                    "finish_reason": "error",
                ],
            ])
        }
        if finalMsg.stopReason == .aborted {
            let msg = finalMsg.errorMessage ?? "Request aborted"
            return ("499 Client Closed Request", [
                "error": [
                    "message": msg,
                    "type": "cancelled",
                    "code": "aborted",
                    "finish_reason": "aborted",
                ],
            ])
        }

        var textOut = ""
        var thinkOut = ""
        var toolCallsOut: [[String: Any]] = []
        for blk in finalMsg.content {
            switch blk {
            case .text(let tc): textOut += tc.text
            case .thinking(let th): thinkOut += th.thinking
            case .toolCall(let call):
                toolCallsOut.append([
                    "id": call.id,
                    "type": "function",
                    "function": [
                        "name": call.name,
                        "arguments": serializeToolCallArguments(call),
                    ],
                ])
            default: break
            }
        }
        var msgObj: [String: Any] = ["role": "assistant", "content": textOut]
        if !thinkOut.isEmpty { msgObj["reasoning_content"] = thinkOut }
        if !toolCallsOut.isEmpty { msgObj["tool_calls"] = toolCallsOut }
        let finReason = openAIFinishReason(for: finalMsg)
        let u = finalMsg.usage
        return ("200 OK", [
            "id": cmplId, "object": "chat.completion", "created": created, "model": modelId,
            "choices": [["index": 0, "message": msgObj, "finish_reason": finReason]],
            "usage": [
                "prompt_tokens": u.input + u.cacheRead,
                "completion_tokens": u.output,
                "total_tokens": u.totalTokens,
                "prompt_tokens_details": ["cached_tokens": u.cacheRead],
            ],
        ])
    }

    internal static func streamSSEEvents(
        cmplId: String,
        created: Int,
        modelId: String,
        evStream: AssistantMessageEventStream,
        emit: @Sendable (Data) async -> Void
    ) async {
        func sendChunk(_ obj: [String: Any]) async {
            if let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) {
                var line = Data("data: ".utf8)
                line.append(d)
                line.append(Data("\n\n".utf8))
                await emit(line)
            }
        }

        var finalMsg: AssistantMessage? = nil
        var nextToolCallIndex = 0
        var emittedToolCallIds: Set<String> = []

        func emitToolCall(_ call: ToolCall) async {
            guard !emittedToolCallIds.contains(call.id) else { return }
            emittedToolCallIds.insert(call.id)
            let idx = nextToolCallIndex
            nextToolCallIndex += 1
            let chunk: [String: Any] = [
                "id": cmplId, "object": "chat.completion.chunk", "created": created, "model": modelId,
                "choices": [[
                    "index": 0,
                    "delta": [
                        "tool_calls": [[
                            "index": idx,
                            "id": call.id,
                            "type": "function",
                            "function": [
                                "name": call.name,
                                "arguments": serializeToolCallArguments(call),
                            ],
                        ]],
                    ],
                    "finish_reason": NSNull(),
                ]],
            ]
            await sendChunk(chunk)
        }

        for await ev in evStream {
            switch ev {
            case .textDelta(_, let delta, _):
                let chunk: [String: Any] = [
                    "id": cmplId, "object": "chat.completion.chunk", "created": created, "model": modelId,
                    "choices": [["index": 0, "delta": ["content": delta], "finish_reason": NSNull()]],
                ]
                await sendChunk(chunk)
            case .thinkingDelta(_, let delta, _):
                let chunk: [String: Any] = [
                    "id": cmplId, "object": "chat.completion.chunk", "created": created, "model": modelId,
                    "choices": [["index": 0, "delta": ["reasoning_content": delta], "finish_reason": NSNull()]],
                ]
                await sendChunk(chunk)
            case .toolCallEnd(_, let call, _):
                await emitToolCall(call)
            case .done(_, let msg):
                finalMsg = msg
            case .error(_, let msg):
                finalMsg = msg
            default:
                break
            }
        }

        if let msg = finalMsg, msg.stopReason != .error, msg.stopReason != .aborted {
            for blk in msg.content {
                if case .toolCall(let call) = blk {
                    await emitToolCall(call)
                }
            }
        }

        let finReason = openAIFinishReason(for: finalMsg)
        var finChunk: [String: Any] = [
            "id": cmplId, "object": "chat.completion.chunk", "created": created, "model": modelId,
            "choices": [["index": 0, "delta": [:] as [String: Any], "finish_reason": finReason]],
        ]
        if let msg = finalMsg, msg.stopReason == .error || msg.stopReason == .aborted {
            finChunk["error"] = [
                "message": msg.errorMessage ?? (msg.stopReason == .aborted ? "Request aborted" : "Inference error"),
                "type": msg.stopReason == .aborted ? "cancelled" : "server_error",
                "code": finReason,
            ]
        } else if finalMsg == nil {
            finChunk["error"] = [
                "message": "Stream ended without terminal event",
                "type": "server_error",
                "code": "error",
            ]
        }
        if let u = finalMsg?.usage {
            finChunk["usage"] = [
                "prompt_tokens": u.input + u.cacheRead,
                "completion_tokens": u.output,
                "total_tokens": u.totalTokens,
                "prompt_tokens_details": ["cached_tokens": u.cacheRead],
            ]
        }
        await sendChunk(finChunk)
        await emit(Data("data: [DONE]\n\n".utf8))
    }
}
