import Foundation
import os
#if os(macOS)
import PiSwiftMuse
#endif

/// Streams responses in-process from our native Apple Silicon Metal 4 engine for Muse Glimmer 1.5 30B
/// (zero Python, zero MLX, zero Node.js, direct unified memory + `.m4apc` SSD KV persistence).
public func streamAppleCoreAI(
    model: Model,
    context: TranscriptContext,
    options: StreamOptions?,
    reasoning: ThinkingLevel?
) -> AssistantMessageEventStream {
    let stream = AssistantMessageEventStream()
    #if os(macOS)
    if #available(macOS 26.0, *) {
        Task.detached(priority: .userInitiated) {
            await AppleMuseRuntime.shared.run(
                model: model, context: context, options: options, reasoning: reasoning, stream: stream
            )
        }
        return stream
    }
    #endif
    let msg = AssistantMessage(
        content: [], api: model.api, provider: model.provider, model: model.id,
        usage: Usage(input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0),
        stopReason: .error, errorMessage: "Muse Metal 4 on-device inference requires macOS 26+ on Apple Silicon."
    )
    stream.push(.error(reason: .error, error: msg))
    stream.end()
    return stream
}

#if os(macOS)
@available(macOS 26.0, *)
public func coreAISaveDiskAPC(name: String, scope: String = "active") async throws -> (path: String, tokens: Int, bytes: Int, saveMs: Double) {
    try await AppleMuseRuntime.shared.saveDiskAPC(name: name, baseUrl: nil)
}

@available(macOS 26.0, *)
public func coreAILoadDiskAPC(name: String, modelDir: String? = nil) async throws -> (path: String, tokens: Int, bytes: Int, loadMs: Double) {
    try await AppleMuseRuntime.shared.loadDiskAPC(name: name, baseUrl: modelDir)
}

@available(macOS 26.0, *)
public func coreAIListDiskAPCs() async -> [(name: String, bytes: Int)] {
    let st = await AppleMuseRuntime.shared.cacheStatus(baseUrl: nil)
    return st.diskFiles
}

@available(macOS 26.0, *)
public func coreAIClearDiskAPCs() async -> Int {
    let dir = MusePaths.resolve().cacheDir
    guard let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else {
        return 0
    }
    var removed = 0
    for f in files where f.pathExtension == "m4apc" {
        if (try? FileManager.default.removeItem(at: f)) != nil { removed += 1 }
    }
    return removed
}

@available(macOS 26.0, *)
public func coreAICacheStatus() async -> (activeTokens: Int, pinnedSlots: Int, rollingSnapshots: Int, diskFiles: [(name: String, bytes: Int)], autoEnabled: Bool, cwdCacheName: String) {
    let st = await AppleMuseRuntime.shared.cacheStatus(baseUrl: nil)
    return (st.activeTokens, 0, 0, st.diskFiles, st.autoEnabled, st.cwdCacheName)
}

@available(macOS 26.0, *)
public func coreAIPrewarm(model: Model? = nil) async {
    _ = try? await AppleMuseRuntime.shared.prewarmIfNeeded(baseUrl: model?.baseUrl)
}

@available(macOS 26.0, *)
@discardableResult
public func coreAIPingResidency() async -> Bool {
    await AppleMuseRuntime.shared.pingResidencyIfIdle()
}
#endif
