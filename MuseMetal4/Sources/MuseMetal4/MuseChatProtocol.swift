import Foundation

public struct MuseToolSpec: Sendable {
    public let name: String
    public let description: String
    public let parametersJSON: String

    public init(name: String, description: String, parametersJSON: String) {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
    }
}

public struct MuseToolCallRecord: Sendable {
    public let name: String
    public let arguments: [(key: String, value: String)]

    public init(name: String, arguments: [(key: String, value: String)]) {
        self.name = name
        self.arguments = arguments
    }
}

public enum MuseChatTurn: Sendable {
    case system(String)
    case user(String)
    case assistant(thinking: String?, text: String?, toolCalls: [MuseToolCallRecord])
    case tool(name: String, content: String)
}

public struct MuseParsedToolCall: Sendable {
    public let name: String
    public let rawArguments: [(key: String, value: String)]
    public let nonStringJSONKeys: Set<String>

    public init(name: String, rawArguments: [(key: String, value: String)], nonStringJSONKeys: Set<String> = []) {
        self.name = name
        self.rawArguments = rawArguments
        self.nonStringJSONKeys = nonStringJSONKeys
    }
}

/// Lossless incremental UTF-8 decoder (prevents split Cyrillic/emoji U+FFFD artifacts across BPE tokens).
public struct MuseUTF8StreamDecoder: Sendable {
    private var pending: [UInt8] = []
    public init() {}

    public mutating func append(_ data: Data) -> String {
        guard !data.isEmpty else { return "" }
        pending.append(contentsOf: data)
        let n = pending.count
        var i = 0
        while i < n {
            let b = pending[i]
            let seqLen: Int
            if b < 0x80 { seqLen = 1 }
            else if (b & 0xE0) == 0xC0 { seqLen = 2 }
            else if (b & 0xF0) == 0xE0 { seqLen = 3 }
            else if (b & 0xF8) == 0xF0 { seqLen = 4 }
            else { i += 1; continue }
            if i + seqLen > n { break }
            i += seqLen
        }
        guard i > 0 else { return "" }
        let out = String(decoding: pending[0 ..< i], as: UTF8.self)
        pending.removeFirst(i)
        return out
    }

    public mutating func flush() -> String {
        guard !pending.isEmpty else { return "" }
        let out = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: true)
        return out
    }
}

/// Exact Swift 6.4 port of official `OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2/chat_template.jinja`.
/// Uses live system date by default (override via `MUSE_PIN_DATE=YYYY-MM-DD` for research reproducibility).
public struct MuseChatEncoder: Sendable {
    public static let bosId: UInt32 = 200_000
    public static let eosId: UInt32 = 200_001
    public static let eomId: UInt32 = 200_007
    public static let eotId: UInt32 = 200_008
    public static let startId: UInt32 = 200_022
    public static let messageId: UInt32 = 200_023

    public let tokenizer: MuseTokenizer

    public init(tokenizer: MuseTokenizer) {
        self.tokenizer = tokenizer
    }

    private static func esc(_ s: String) -> String {
        s.replacingOccurrences(of: "<|", with: "< |")
            .replacingOccurrences(of: "<image>", with: "< image>")
            .replacingOccurrences(of: "<video>", with: "< video>")
    }

    private static func escHeader(_ s: String) -> String {
        esc(s).replacingOccurrences(of: "\r", with: " ").replacingOccurrences(of: "\n", with: " ")
    }

    private static func escAttr(_ s: String) -> String {
        escHeader(s)
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&#39;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    private static func jsonQuote(_ s: String) -> String {
        if let d = try? JSONSerialization.data(withJSONObject: [s]),
           let arr = String(data: d, encoding: .utf8),
           arr.count >= 2 {
            return String(arr.dropFirst().dropLast())
        }
        return "\"\(s)\""
    }

    private static func currentDateString() -> String {
        if let pinned = ProcessInfo.processInfo.environment["MUSE_PIN_DATE"], !pinned.isEmpty {
            return pinned
        }
        let fmt = DateFormatter()
        fmt.calendar = Calendar(identifier: .gregorian)
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyy-MM-dd"
        return fmt.string(from: Date())
    }

    private static func renderToolDefs(_ tools: [MuseToolSpec]) -> String {
        var out = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        out += "Here are the functions available in JSONSchema format:\n"
        out += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas"
        for t in tools {
            var schema = t.parametersJSON.trimmingCharacters(in: .whitespacesAndNewlines)
            if schema.isEmpty || schema == "{}" {
                schema = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
            } else if !schema.contains("\"additionalProperties\"") && schema.hasSuffix("}") {
                schema = String(schema.dropLast()) + ", \"additionalProperties\": false}"
            }
            out += "\n{\"name\": \(esc(jsonQuote(t.name))), \"description\": \(esc(jsonQuote(t.description))), \"parameters\": \(esc(schema))}"
        }
        out += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        out += "to=example_tool_name_1.example_function_name_1\n\n"
        out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        out += "</atem:invoke>\n</atem:function_calls>\n\n"
        out += "Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
        return out
    }

    private static func renderValidRecipients(_ tools: [MuseToolSpec]) -> String {
        var recipients = ["\"self\"", "\"commentary\""]
        var out = "Use the appropriate recipient for each message:\n\n"
        out += "- \"self\": private reasoning and tool planning.\n"
        out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
        if let first = tools.first {
            recipients.append("\"[func_name] (e.g., \(escHeader(first.name)))\"")
            out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
        }
        recipients.append("\"user\"")
        out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
        out += "\n# Valid recipients: \(recipients.joined(separator: ", "))."
        return out
    }

    private static func renderAtem(_ tc: MuseToolCallRecord) -> String {
        var out = "<atem:function_calls>\n<atem:invoke name=\"\(escAttr(tc.name))\">\n"
        for (k, v) in tc.arguments {
            out += "<atem:parameter name=\"\(escAttr(k))\">\(esc(v))</atem:parameter>\n"
        }
        out += "</atem:invoke>\n</atem:function_calls>"
        return out
    }

    public func encode(
        turns: [MuseChatTurn],
        tools: [MuseToolSpec] = [],
        reasoningEffort: String = "low",
        addGenerationPrompt: Bool = true
    ) throws -> [UInt32] {
        let strengthMap: [String: Int] = ["off": 8, "low": 8, "medium": 32, "high": 256, "xhigh": 512]
        let strength = strengthMap[reasoningEffort] ?? 8

        var instructions: String? = nil
        var rest = turns
        if let first = turns.first, case .system(let sysText) = first {
            instructions = Self.esc(sysText)
                .replacingOccurrences(of: "Reasoning effort", with: "Reasoning strength")
                .replacingOccurrences(of: "Reasoning Effort", with: "Reasoning Strength")
                .replacingOccurrences(of: "reasoning effort", with: "reasoning strength")
                .replacingOccurrences(of: "REASONING EFFORT", with: "REASONING STRENGTH")
            rest = Array(turns.dropFirst())
        }

        var sysParts: [String] = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
            "Current date: \(Self.currentDateString()).",
        ]
        if let ins = instructions, !ins.isEmpty { sysParts.append(ins) }
        if !tools.isEmpty { sysParts.append(Self.renderToolDefs(tools)) }
        if !(instructions?.lowercased().contains("reasoning strength:") ?? false) {
            sysParts.append("Reasoning strength: \(strength).")
        }
        sysParts.append(Self.renderValidRecipients(tools))

        var ids: [UInt32] = [Self.bosId, Self.startId]
        ids.reserveCapacity(4096)
        ids.append(contentsOf: try tokenizer.encodeText("system"))
        ids.append(Self.messageId)
        ids.append(contentsOf: try tokenizer.encodeText(sysParts.joined(separator: "\n\n")))
        ids.append(Self.eotId)

        for turn in rest {
            switch turn {
            case .system(let s):
                ids.append(Self.startId)
                ids.append(contentsOf: try tokenizer.encodeText("system"))
                ids.append(Self.messageId)
                ids.append(contentsOf: try tokenizer.encodeText(Self.esc(s)))
                ids.append(Self.eotId)

            case .user(let s):
                ids.append(Self.startId)
                ids.append(contentsOf: try tokenizer.encodeText("user"))
                ids.append(Self.messageId)
                ids.append(contentsOf: try tokenizer.encodeText(Self.esc(s)))
                ids.append(Self.eotId)

            case .tool(let name, let content):
                ids.append(Self.startId)
                ids.append(contentsOf: try tokenizer.encodeText("tool \(Self.escHeader(name))"))
                ids.append(Self.messageId)
                ids.append(contentsOf: try tokenizer.encodeText("<tool_output name=\"\(Self.escAttr(name))\">\n\(Self.esc(content))\n</tool_output>"))
                ids.append(Self.eotId)

            case .assistant(let thinking, let text, let toolCalls):
                if let th = thinking, !th.isEmpty {
                    ids.append(Self.startId)
                    ids.append(contentsOf: try tokenizer.encodeText("assistant to=self"))
                    ids.append(Self.messageId)
                    ids.append(contentsOf: try tokenizer.encodeText(Self.esc(th)))
                    ids.append(Self.eomId)
                }
                if !toolCalls.isEmpty {
                    if let body = text, !body.isEmpty {
                        ids.append(Self.startId)
                        ids.append(contentsOf: try tokenizer.encodeText("assistant to=commentary"))
                        ids.append(Self.messageId)
                        ids.append(contentsOf: try tokenizer.encodeText(Self.esc(body)))
                        ids.append(Self.eomId)
                    }
                    for (idx, tc) in toolCalls.enumerated() {
                        ids.append(Self.startId)
                        ids.append(contentsOf: try tokenizer.encodeText("assistant to=\(Self.escHeader(tc.name))"))
                        ids.append(Self.messageId)
                        ids.append(contentsOf: try tokenizer.encodeText(Self.renderAtem(tc)))
                        ids.append(idx + 1 == toolCalls.count ? Self.eotId : Self.eomId)
                    }
                } else {
                    ids.append(Self.startId)
                    ids.append(contentsOf: try tokenizer.encodeText("assistant to=user"))
                    ids.append(Self.messageId)
                    if let body = text, !body.isEmpty {
                        ids.append(contentsOf: try tokenizer.encodeText(Self.esc(body)))
                    }
                    ids.append(Self.eotId)
                }
            }
        }

        if addGenerationPrompt {
            ids.append(Self.startId)
            ids.append(contentsOf: try tokenizer.encodeText("assistant"))
        }
        return ids
    }
}

/// Parser for Muse Glimmer `<atem:function_calls>` tool payloads (and JSON fallback).
public enum MuseAtemToolParser {
    private static func unescapeAttr(_ s: String) -> String {
        s.replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&#39;", with: "'")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&amp;", with: "&")
    }

    public static func parse(recipientHint: String?, rawBody: String) -> MuseParsedToolCall? {
        let trimmed = rawBody.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        // 1. Canonical <atem:invoke name="...">...</atem:invoke>
        if let invStart = trimmed.range(of: "<atem:invoke"),
           let nameKey = trimmed.range(of: "name=\"", range: invStart.upperBound ..< trimmed.endIndex),
           let nameEnd = trimmed[nameKey.upperBound...].firstIndex(of: "\""),
           let tagClose = trimmed[nameEnd...].firstIndex(of: ">") {
            let name = unescapeAttr(String(trimmed[nameKey.upperBound ..< nameEnd])).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return nil }
            let bodyStart = trimmed.index(after: tagClose)
            let bodyEnd = trimmed.range(of: "</atem:invoke>", options: .backwards)?.lowerBound ?? trimmed.endIndex
            guard bodyEnd >= bodyStart else { return nil }
            let inner = String(trimmed[bodyStart ..< bodyEnd])

            var args: [(String, String)] = []
            var cursor = inner.startIndex
            while let pStart = inner.range(of: "<atem:parameter", range: cursor ..< inner.endIndex) {
                guard let pkStart = inner.range(of: "name=\"", range: pStart.upperBound ..< inner.endIndex),
                      let pkEnd = inner[pkStart.upperBound...].firstIndex(of: "\""),
                      let pTagEnd = inner[pkEnd...].firstIndex(of: ">") else { break }
                let key = unescapeAttr(String(inner[pkStart.upperBound ..< pkEnd])).trimmingCharacters(in: .whitespacesAndNewlines)
                let valStart = inner.index(after: pTagEnd)
                guard let pClose = inner.range(of: "</atem:parameter>", range: valStart ..< inner.endIndex) else { break }
                let val = String(inner[valStart ..< pClose.lowerBound])
                if !key.isEmpty { args.append((key, val)) }
                cursor = pClose.upperBound
            }
            return MuseParsedToolCall(name: name, rawArguments: args)
        }

        // 2. JSON fallback if recipientHint is a tool name
        if let data = trimmed.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let name = (obj["name"] as? String) ?? recipientHint ?? ""
            guard !name.isEmpty else { return nil }
            let dict = (obj["arguments"] as? [String: Any]) ?? obj
            var args: [(String, String)] = []
            var nonString = Set<String>()
            for (k, v) in dict where k != "name" {
                if let s = v as? String {
                    args.append((k, s))
                } else if let b = v as? Bool {
                    args.append((k, b ? "true" : "false")); nonString.insert(k)
                } else if v is NSNull {
                    args.append((k, "null")); nonString.insert(k)
                } else if let jd = try? JSONSerialization.data(withJSONObject: v), let js = String(data: jd, encoding: .utf8) {
                    args.append((k, js)); nonString.insert(k)
                } else {
                    args.append((k, "\(v)")); nonString.insert(k)
                }
            }
            return MuseParsedToolCall(name: name, rawArguments: args, nonStringJSONKeys: nonString)
        }
        return nil
    }
}
