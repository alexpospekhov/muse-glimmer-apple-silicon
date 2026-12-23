import Foundation
import MiniTui
import PiSwiftAI
import PiSwiftAgent
import PiSwiftCodingAgent
import Testing
@testable import PiSwiftCodingAgentTui

@MainActor @Suite(.serialized) struct ToolCallPlaceholderTests {
    init() {
        setCapabilities(TerminalCapabilities(images: nil, trueColor: true, hyperlinks: false))
    }

    private func makeMode() -> InteractiveMode {
        let session = t3aSession()
        let tui = TUI(terminal: ToolTestTerminal())
        let editor = CustomEditor(ui: tui, theme: getEditorTheme(), keybindings: .inMemory())
        let mode = InteractiveMode(session: session, tui: tui, editor: editor)
        return mode
    }

    private func makeAssistant(content: [ContentBlock], stopReason: StopReason = .pending, errorMessage: String? = nil) -> AssistantMessage {
        AssistantMessage(
            content: content,
            api: .appleCoreAI,
            provider: "apple-coreai",
            model: "qwen4-35b-a3b-coreai-v10-swift-apple",
            usage: Usage(input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15),
            stopReason: stopReason,
            errorMessage: errorMessage
        )
    }

    @Test func emptyToolCallStartThenReadToolCallEndRendersSingleReadCard() {
        let mode = makeMode()
        let callId = "call_coreai_1"
        let emptyCall = ToolCall(id: callId, name: "", arguments: [:])
        let startMsg = makeAssistant(content: [.toolCall(emptyCall)], stopReason: .pending)

        mode.handleAgentEvent(.agentStart)
        mode.handleAgentEvent(.messageStart(message: .assistant(startMsg)))
        mode.handleAgentEvent(.messageUpdate(
            message: .assistant(startMsg),
            assistantMessageEvent: .toolCallStart(contentIndex: 0, partial: startMsg)
        ))

        let finalCall = ToolCall(id: callId, name: "read", arguments: ["path": AnyCodable("README.md")])
        let endMsg = makeAssistant(content: [.toolCall(finalCall)], stopReason: .toolUse)
        mode.handleAgentEvent(.messageUpdate(
            message: .assistant(endMsg),
            assistantMessageEvent: .toolCallEnd(contentIndex: 0, toolCall: finalCall, partial: endMsg)
        ))
        mode.handleAgentEvent(.messageEnd(message: .assistant(endMsg)))
        mode.handleAgentEvent(.toolExecutionStart(toolCallId: callId, toolName: "read", args: finalCall.arguments))

        let toolCards = mode.chatContainer.children.compactMap { $0 as? ToolExecutionComponent }
        #expect(toolCards.count == 1)
        let rendered = toolTestText(mode.chatContainer)
        #expect(rendered.contains("read"))
        #expect(rendered.contains("README.md"))
    }

    @Test func emptyToolCallStartThenBashToolCallEndRendersSingleBashCardAndTimer() {
        let mode = makeMode()
        let callId = "call_coreai_2"
        let emptyCall = ToolCall(id: callId, name: "", arguments: [:])
        let startMsg = makeAssistant(content: [.toolCall(emptyCall)], stopReason: .pending)

        mode.handleAgentEvent(.agentStart)
        mode.handleAgentEvent(.messageStart(message: .assistant(startMsg)))
        mode.handleAgentEvent(.messageUpdate(
            message: .assistant(startMsg),
            assistantMessageEvent: .toolCallStart(contentIndex: 0, partial: startMsg)
        ))

        let finalCall = ToolCall(id: callId, name: "bash", arguments: ["command": AnyCodable("echo ok")])
        let endMsg = makeAssistant(content: [.toolCall(finalCall)], stopReason: .toolUse)
        mode.handleAgentEvent(.messageUpdate(
            message: .assistant(endMsg),
            assistantMessageEvent: .toolCallEnd(contentIndex: 0, toolCall: finalCall, partial: endMsg)
        ))
        mode.handleAgentEvent(.messageEnd(message: .assistant(endMsg)))
        mode.handleAgentEvent(.toolExecutionStart(toolCallId: callId, toolName: "bash", args: finalCall.arguments))
        mode.handleAgentEvent(.toolExecutionUpdate(
            toolCallId: callId,
            toolName: "bash",
            args: finalCall.arguments,
            partialResult: AgentToolResult(content: [], details: nil)
        ))

        let toolCards = mode.chatContainer.children.compactMap { $0 as? ToolExecutionComponent }
        #expect(toolCards.count == 1)
        let rendered = toolTestText(mode.chatContainer)
        #expect(rendered.contains("$ echo ok"))
        #expect(rendered.contains("Elapsed"))
    }

    @Test func abortAfterEmptyToolCallStartLeavesNoEmptyPlaceholderCard() {
        let mode = makeMode()
        let callId = "call_coreai_abort"
        let emptyCall = ToolCall(id: callId, name: "", arguments: [:])
        let startMsg = makeAssistant(content: [.toolCall(emptyCall)], stopReason: .pending)

        mode.handleAgentEvent(.agentStart)
        mode.handleAgentEvent(.messageStart(message: .assistant(startMsg)))
        mode.handleAgentEvent(.messageUpdate(
            message: .assistant(startMsg),
            assistantMessageEvent: .toolCallStart(contentIndex: 0, partial: startMsg)
        ))

        let abortedMsg = makeAssistant(content: [.toolCall(emptyCall)], stopReason: .aborted, errorMessage: "Cancelled")
        mode.handleAgentEvent(.messageEnd(message: .assistant(abortedMsg)))

        let toolCards = mode.chatContainer.children.compactMap { $0 as? ToolExecutionComponent }
        #expect(toolCards.isEmpty)
    }
}
