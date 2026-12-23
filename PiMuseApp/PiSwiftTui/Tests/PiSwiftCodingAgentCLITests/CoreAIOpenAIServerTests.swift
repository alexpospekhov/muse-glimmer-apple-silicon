import Foundation
import PiSwiftAI
import Synchronization
import Testing
@testable import PiSwiftCodingAgentCLI

@Suite("CoreAIOpenAIServer Model Resolution & SSE Parity")
struct CoreAIOpenAIServerTests {
    private static func sampleModels() -> [Model] {
        [
            Model(
                id: "qwen4-35b-a3b-coreai-v10",
                name: "Qwen4 V10",
                api: .appleCoreAI,
                provider: "apple-coreai",
                baseUrl: "/models/qwen4_coreai_v10",
                reasoning: true,
                input: [.text, .image],
                cost: ModelCost(input: 0, output: 0, cacheRead: 0, cacheWrite: 0),
                contextWindow: 524_288,
                maxTokens: 32_768
            ),
            Model(
                id: "qwen4-35b-a3b-coreai-v10-unbound",
                name: "Qwen4 Metal4 Unbound",
                api: .appleCoreAI,
                provider: "apple-coreai",
                baseUrl: "/models/qwen4_metal4_unbound",
                reasoning: true,
                input: [.text, .image],
                cost: ModelCost(input: 0, output: 0, cacheRead: 0, cacheWrite: 0),
                contextWindow: 524_288,
                maxTokens: 32_768
            ),
            Model(
                id: "muse-glimmer-1.5-30b-metal4",
                name: "Muse 1.5 Metal4",
                api: .appleCoreAI,
                provider: "apple-coreai",
                baseUrl: "/models/MuseGlimmer",
                reasoning: true,
                input: [.text],
                cost: ModelCost(input: 0, output: 0, cacheRead: 0, cacheWrite: 0),
                contextWindow: 131_072,
                maxTokens: 8_192
            ),
        ]
    }

    @Test("Explicit unavailable or unknown model fails instead of falling back to another engine")
    func explicitModelRefusesSilentFallback() throws {
        let models = Self.sampleModels()
        let onlyUnboundExists: (String) -> Bool = { $0 == "/models/qwen4_metal4_unbound" }

        #expect(throws: CoreAIOpenAIServer.ModelResolutionError.unavailableModel(
            id: "qwen4-35b-a3b-coreai-v10",
            path: "/models/qwen4_coreai_v10"
        )) {
            _ = try CoreAIOpenAIServer.resolveModel(
                "qwen4-35b-a3b-coreai-v10",
                explicitRequest: true,
                env: [:],
                availableModels: models,
                fileExists: onlyUnboundExists
            )
        }

        #expect(throws: CoreAIOpenAIServer.ModelResolutionError.unknownModel(id: "nonexistent-engine")) {
            _ = try CoreAIOpenAIServer.resolveModel(
                "nonexistent-engine",
                explicitRequest: true,
                env: [:],
                availableModels: models,
                fileExists: onlyUnboundExists
            )
        }

        // Opt-in fallback explicitly allows fallback to the available engine
        let optedIn = try CoreAIOpenAIServer.resolveModel(
            "qwen4-35b-a3b-coreai-v10",
            explicitRequest: true,
            env: ["PI_COREAI_ALLOW_FALLBACK": "1"],
            availableModels: models,
            fileExists: onlyUnboundExists
        )
        #expect(optedIn.id == "qwen4-35b-a3b-coreai-v10-unbound")

        // Non-explicit default selection picks the first available model cleanly
        let implicitDefault = try CoreAIOpenAIServer.resolveModel(
            nil,
            explicitRequest: false,
            env: [:],
            availableModels: models,
            fileExists: onlyUnboundExists
        )
        #expect(implicitDefault.id == "qwen4-35b-a3b-coreai-v10-unbound")
    }

    private struct ReassembledSSE {
        var content = ""
        var reasoning = ""
        var toolCalls: [(id: String, name: String, arguments: String)] = []
        var finishReason: String?
        var errorCode: String?
        var sawDoneSentinel = false
    }

    private static func runAndReassembleSSE(
        modelId: String,
        feed: @Sendable (AssistantMessageEventStream) -> Void
    ) async throws -> ReassembledSSE {
        let stream = AssistantMessageEventStream()
        feed(stream)

        let rawChunks = Mutex<[Data]>([])
        await CoreAIOpenAIServer.streamSSEEvents(
            cmplId: "chatcmpl-test",
            created: 1_700_000_000,
            modelId: modelId,
            evStream: stream
        ) { data in
            rawChunks.withLock { $0.append(data) }
        }

        let wire = rawChunks.withLock { $0 }.map { String(decoding: $0, as: UTF8.self) }.joined()
        var out = ReassembledSSE()
        var callsByIndex: [Int: (id: String, name: String, arguments: String)] = [:]

        for block in wire.components(separatedBy: "\n\n") where !block.isEmpty {
            guard block.hasPrefix("data: ") else { continue }
            let payload = String(block.dropFirst("data: ".count))
            if payload == "[DONE]" {
                out.sawDoneSentinel = true
                continue
            }
            let obj = try #require(
                try JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any]
            )
            if let err = obj["error"] as? [String: Any] {
                out.errorCode = err["code"] as? String
            }
            if let choices = obj["choices"] as? [[String: Any]], let first = choices.first {
                if let delta = first["delta"] as? [String: Any] {
                    if let c = delta["content"] as? String { out.content += c }
                    if let r = delta["reasoning_content"] as? String { out.reasoning += r }
                    if let tcs = delta["tool_calls"] as? [[String: Any]] {
                        for tc in tcs {
                            let idx = try #require(tc["index"] as? Int)
                            var cur = callsByIndex[idx] ?? ("", "", "")
                            if let id = tc["id"] as? String { cur.id = id }
                            if let fn = tc["function"] as? [String: Any] {
                                if let name = fn["name"] as? String { cur.name += name }
                                if let args = fn["arguments"] as? String { cur.arguments += args }
                            }
                            callsByIndex[idx] = cur
                        }
                    }
                }
                if let fin = first["finish_reason"] as? String {
                    out.finishReason = fin
                }
            }
        }
        out.toolCalls = callsByIndex.keys.sorted().compactMap { callsByIndex[$0] }
        return out
    }

    @Test("Non-streaming and SSE produce identical text, tool_calls, JSON arguments, and finish_reason for 0, 1, and 2 tool calls")
    func nonStreamingMatchesSSEAcrossToolCallCounts() async throws {
        let modelId = "qwen4-35b-a3b-coreai-v10-unbound"
        let usage = Usage(input: 40, output: 12, cacheRead: 10, cacheWrite: 30, totalTokens: 62)

        for count in [0, 1, 2] {
            var blocks: [ContentBlock] = [
                .thinking(ThinkingContent(thinking: "plan ")),
                .text(TextContent(text: "hello")),
            ]
            var calls: [ToolCall] = []
            if count >= 1 {
                let c1 = ToolCall(
                    id: "call_coreai_1",
                    name: "read",
                    arguments: ["path": AnyCodable("README.md"), "limit": AnyCodable(50)]
                )
                calls.append(c1)
                blocks.append(.toolCall(c1))
            }
            if count >= 2 {
                let c2 = ToolCall(
                    id: "call_coreai_2",
                    name: "bash",
                    arguments: ["command": AnyCodable("git status"), "timeout": AnyCodable(30)]
                )
                calls.append(c2)
                blocks.append(.toolCall(c2))
            }
            let stopReason: StopReason = count == 0 ? .stop : .toolUse
            let finalMsg = AssistantMessage(
                content: blocks,
                api: .appleCoreAI,
                provider: "apple-coreai",
                model: modelId,
                usage: usage,
                stopReason: stopReason
            )

            let (httpStatus, nonStreamBody) = CoreAIOpenAIServer.buildCompletionResponse(
                cmplId: "chatcmpl-test",
                created: 1_700_000_000,
                modelId: modelId,
                finalMsg: finalMsg
            )
            #expect(httpStatus == "200 OK")
            let nsChoices = try #require(nonStreamBody["choices"] as? [[String: Any]])
            let nsFirst = try #require(nsChoices.first)
            let nsMsg = try #require(nsFirst["message"] as? [String: Any])
            let nsFin = try #require(nsFirst["finish_reason"] as? String)
            let nsCalls = (nsMsg["tool_calls"] as? [[String: Any]]) ?? []

            let immutableCalls = calls
            let sse = try await Self.runAndReassembleSSE(modelId: modelId) { s in
                s.push(.start(partial: finalMsg))
                s.push(.thinkingDelta(contentIndex: 0, delta: "plan ", partial: finalMsg))
                s.push(.textDelta(contentIndex: 1, delta: "hello", partial: finalMsg))
                for (i, call) in immutableCalls.enumerated() {
                    let idx = 2 + i
                    s.push(.toolCallStart(contentIndex: idx, partial: finalMsg))
                    s.push(.toolCallDelta(contentIndex: idx, delta: "<function=\(call.name)>", partial: finalMsg))
                    s.push(.toolCallEnd(contentIndex: idx, toolCall: call, partial: finalMsg))
                }
                s.push(.done(reason: stopReason, message: finalMsg))
                s.end()
            }

            #expect(sse.sawDoneSentinel)
            #expect(sse.content == "hello")
            #expect(sse.reasoning == "plan ")
            #expect(sse.content == (nsMsg["content"] as? String))
            #expect(sse.reasoning == (nsMsg["reasoning_content"] as? String))
            #expect(sse.finishReason == (count == 0 ? "stop" : "tool_calls"))
            #expect(sse.finishReason == nsFin)
            #expect(sse.toolCalls.count == count)
            #expect(nsCalls.count == count)
            for (idx, (sseCall, nsCall)) in zip(sse.toolCalls, nsCalls).enumerated() {
                let fn = try #require(nsCall["function"] as? [String: Any])
                let nsArgsStr = try #require(fn["arguments"] as? String)
                #expect(sseCall.id == (nsCall["id"] as? String))
                #expect(sseCall.name == (fn["name"] as? String))
                #expect(sseCall.arguments == nsArgsStr)

                let sseDecoded = try #require(
                    try JSONSerialization.jsonObject(with: Data(sseCall.arguments.utf8)) as? [String: Any]
                )
                let nsDecoded = try #require(
                    try JSONSerialization.jsonObject(with: Data(nsArgsStr.utf8)) as? [String: Any]
                )
                if idx == 0 {
                    #expect(sseCall.id == "call_coreai_1")
                    #expect(sseCall.name == "read")
                    #expect(sseDecoded.count == 2)
                    #expect(sseDecoded["path"] as? String == "README.md")
                    #expect(sseDecoded["limit"] as? Int == 50)
                    #expect(nsDecoded.count == 2)
                    #expect(nsDecoded["path"] as? String == "README.md")
                    #expect(nsDecoded["limit"] as? Int == 50)
                } else if idx == 1 {
                    #expect(sseCall.id == "call_coreai_2")
                    #expect(sseCall.name == "bash")
                    #expect(sseDecoded.count == 2)
                    #expect(sseDecoded["command"] as? String == "git status")
                    #expect(sseDecoded["timeout"] as? Int == 30)
                    #expect(nsDecoded.count == 2)
                    #expect(nsDecoded["command"] as? String == "git status")
                    #expect(nsDecoded["timeout"] as? Int == 30)
                }
            }
        }
    }

    @Test("max_tokens and max_completion_tokens reject non-positive or invalid values with HTTP 400 validation error")
    func maxTokensValidationRejectsNonPositive() throws {
        #expect(try CoreAIOpenAIServer.parseValidatedMaxTokens([:]) == 4096)
        #expect(try CoreAIOpenAIServer.parseValidatedMaxTokens(["max_tokens": NSNull()]) == 4096)
        #expect(try CoreAIOpenAIServer.parseValidatedMaxTokens(["max_tokens": 128]) == 128)
        #expect(try CoreAIOpenAIServer.parseValidatedMaxTokens(["max_completion_tokens": 256]) == 256)

        for badPayload: [String: Any] in [
            ["max_tokens": 0],
            ["max_tokens": -1],
            ["max_tokens": -500],
            ["max_tokens": false],
            ["max_tokens": true],
            ["max_tokens": "64"],
            ["max_tokens": 12.5],
            ["max_tokens": Double(Int.max)],
            ["max_tokens": 9223372036854775808.0],
            ["max_tokens": Double.infinity],
            ["max_tokens": UInt64.max],
            ["max_completion_tokens": 0],
            ["max_completion_tokens": -10],
            ["max_tokens": 0, "max_completion_tokens": 100],
        ] {
            #expect(throws: CoreAIOpenAIServer.MaxTokensValidationError.self) {
                _ = try CoreAIOpenAIServer.parseValidatedMaxTokens(badPayload)
            }
        }
    }

    @Test("Cache endpoints route Muse models to Muse .m4apc backend instead of Qwen4 .q4apc loader")
    func cacheBackendRoutesMuseExplicitly() throws {
        let models = Self.sampleModels()
        let allExist: (String) -> Bool = { _ in true }

        let museExplicit = try CoreAIOpenAIServer.resolveCacheBackend(
            explicitModelId: "muse-glimmer-1.5-30b-metal4",
            defaultModelId: "qwen4-35b-a3b-coreai-v10",
            env: [:],
            availableModels: models,
            fileExists: allExist
        )
        #expect(museExplicit == .muse(modelId: "muse-glimmer-1.5-30b-metal4", baseUrl: "/models/MuseGlimmer"))

        let museDefault = try CoreAIOpenAIServer.resolveCacheBackend(
            explicitModelId: nil,
            defaultModelId: "muse-glimmer-1.5-30b-metal4",
            env: [:],
            availableModels: models,
            fileExists: allExist
        )
        #expect(museDefault == .muse(modelId: "muse-glimmer-1.5-30b-metal4", baseUrl: "/models/MuseGlimmer"))

        let qwenExplicit = try CoreAIOpenAIServer.resolveCacheBackend(
            explicitModelId: "qwen4-35b-a3b-coreai-v10-unbound",
            defaultModelId: "muse-glimmer-1.5-30b-metal4",
            env: [:],
            availableModels: models,
            fileExists: allExist
        )
        #expect(qwenExplicit == .qwen4(modelId: "qwen4-35b-a3b-coreai-v10-unbound", modelDir: "/models/qwen4_metal4_unbound"))
    }

    @Test("Error and aborted outcomes are distinguished from normal stop in both HTTP and SSE")
    func errorAndAbortedDistinguishedFromStop() async throws {
        let modelId = "qwen4-35b-a3b-coreai-v10-unbound"
        let usage = Usage(input: 10, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 10)

        let errMsg = AssistantMessage(
            content: [], api: .appleCoreAI, provider: "apple-coreai", model: modelId,
            usage: usage, stopReason: .error, errorMessage: "Engine load failed"
        )
        let (errStatus, errBody) = CoreAIOpenAIServer.buildCompletionResponse(
            cmplId: "chatcmpl-err", created: 1, modelId: modelId, finalMsg: errMsg
        )
        #expect(errStatus == "500 Internal Server Error")
        #expect((errBody["error"] as? [String: Any])?["code"] as? String == "error")

        let sseErr = try await Self.runAndReassembleSSE(modelId: modelId) { s in
            s.push(.error(reason: .error, error: errMsg))
            s.end()
        }
        #expect(sseErr.finishReason == "error")
        #expect(sseErr.finishReason != "stop")
        #expect(sseErr.errorCode == "error")

        let abortMsg = AssistantMessage(
            content: [], api: .appleCoreAI, provider: "apple-coreai", model: modelId,
            usage: usage, stopReason: .aborted, errorMessage: "Client disconnected"
        )
        let (abortStatus, abortBody) = CoreAIOpenAIServer.buildCompletionResponse(
            cmplId: "chatcmpl-abort", created: 1, modelId: modelId, finalMsg: abortMsg
        )
        #expect(abortStatus == "499 Client Closed Request")
        #expect((abortBody["error"] as? [String: Any])?["code"] as? String == "aborted")

        let sseAbort = try await Self.runAndReassembleSSE(modelId: modelId) { s in
            s.push(.error(reason: .aborted, error: abortMsg))
            s.end()
        }
        #expect(sseAbort.finishReason == "aborted")
        #expect(sseAbort.finishReason != "stop")
        #expect(sseAbort.errorCode == "aborted")
    }
}
