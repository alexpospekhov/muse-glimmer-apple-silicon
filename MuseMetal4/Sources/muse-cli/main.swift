import Foundation
import MuseMetal4

@main
struct MuseCLI {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.isEmpty || args.contains("--help") || args.contains("-h") {
            printUsage()
            return
        }

        if #available(macOS 26.0, *) {
            do {
                try run(args: args)
            } catch {
                fputs("error: \(error)\n", stderr)
                exit(1)
            }
        } else {
            fputs("error: MuseMetal4 requires macOS 26+ on Apple Silicon.\n", stderr)
            exit(1)
        }
    }

    @available(macOS 26.0, *)
    static func run(args: [String]) throws {
        var modelDir: String?
        var banksDir: String?
        var maxTokens = 512
        var effort = "low"
        var promptText: String?
        var checkOnly = false

        var i = 0
        while i < args.count {
            let a = args[i]
            switch a {
            case "--model-dir":
                guard i + 1 < args.count else { throw NSError(domain: "muse-cli", code: 2) }
                modelDir = args[i + 1]; i += 2
            case "--banks-dir":
                guard i + 1 < args.count else { throw NSError(domain: "muse-cli", code: 2) }
                banksDir = args[i + 1]; i += 2
            case "--max-tokens":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { throw NSError(domain: "muse-cli", code: 2) }
                maxTokens = v; i += 2
            case "--effort":
                guard i + 1 < args.count else { throw NSError(domain: "muse-cli", code: 2) }
                effort = args[i + 1]; i += 2
            case "-p", "--prompt":
                guard i + 1 < args.count else { throw NSError(domain: "muse-cli", code: 2) }
                promptText = args[i + 1]; i += 2
            case "check", "--check":
                checkOnly = true; i += 1
            default:
                if promptText == nil && !a.hasPrefix("-") {
                    promptText = a
                }
                i += 1
            }
        }

        if let m = modelDir { setenv("PI_MUSE_MODEL_DIR", m, 1) }
        if let b = banksDir { setenv("PI_MUSE_ROOT", b, 1) }

        let resolved = MusePaths.resolve()
        if checkOnly {
            print("modelDir:         \(resolved.modelDir.path)")
            print("banksRoot:        \(resolved.museRoot.path)")
            print("assetsDir:        \(resolved.assetsDir.path)")
            print("variantsMetallib: \(resolved.variantsMetallib.path)")
            print("packedQ8Dir:      \(resolved.packedQ8Dir.path)")
            print("mmaBaseDir:       \(resolved.zipBaseDir.path)")
            return
        }

        guard let prompt = promptText, !prompt.isEmpty else {
            printUsage()
            return
        }

        let engine = try MuseMetal4Engine()
        fputs(String(format: "[muse-cli] Loaded in %.1f ms (ctx=%d)\n", engine.loadTimeMs, engine.maxContextCap), stderr)

        let promptTokens = try engine.chatEncoder.encode(
            turns: [.user(prompt)],
            tools: [],
            reasoningEffort: effort
        )
        let isASCII = prompt.unicodeScalars.allSatisfy { $0.value < 128 }
        var inUserText = false
        var headerBuf: [UInt32] = []
        var inHeader = false

        let stats = try engine.generateStream(
            promptTokens: promptTokens,
            maxNewTokens: maxTokens,
            temperature: 0.0,
            topP: 0.95,
            repeatPenalty: 1.0,
            isMostlyASCII: isASCII,
            shouldStop: { false },
            onToken: { tok in
                if tok == MuseChatEncoder.startId {
                    inHeader = true; inUserText = false; headerBuf.removeAll(keepingCapacity: true)
                    return
                }
                if tok == MuseChatEncoder.messageId {
                    inHeader = false
                    let hdr = (try? engine.tokenizer.decode(headerBuf[...])) ?? ""
                    inUserText = hdr.contains("to=user") || hdr.contains("to=commentary") || hdr.isEmpty
                    headerBuf.removeAll(keepingCapacity: true)
                    return
                }
                if tok == MuseChatEncoder.eomId || tok == MuseChatEncoder.eosId || tok == MuseChatEncoder.eotId {
                    inUserText = false; inHeader = false
                    return
                }
                if inHeader {
                    if headerBuf.count < 64 { headerBuf.append(tok) }
                } else if inUserText, tok < 200_000, let bytes = try? engine.tokenizer.visibleBytes(tok) {
                    FileHandle.standardOutput.write(bytes)
                }
            }
        )
        FileHandle.standardOutput.write(Data("\n".utf8))
        fputs(String(
            format: "[muse-cli] prompt=%d cached=%d gen=%d rounds=%d ttft=%.0fms decode=%.2f tok/s stop=%@\n",
            stats.promptTokens, stats.cachedTokens, stats.generatedTokens,
            stats.rounds, stats.firstTokenMs, stats.decodeTPS, stats.stopReason
        ), stderr)
    }

    static func printUsage() {
        print("""
        muse-cli — Pure Swift 6.4 + Metal 4 engine for Muse Glimmer 1.5 30B

        Usage:
          muse-cli check [--model-dir PATH] [--banks-dir PATH]
          muse-cli -p "Your prompt" [--model-dir PATH] [--banks-dir PATH] [--max-tokens 512] [--effort low]

        Environment variables:
          PI_MUSE_MODEL_DIR   Directory with OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2 shards + dflash2/
          PI_MUSE_ROOT        Directory with Metal 4 banks (Muse-MMA-v1/, q8-bank/, assets/)
          MUSE_CONTEXT        Logical context window power-of-2 (default: 524288, starts at 32K)
          MUSE_VERIFY_SHA=1   Enable full SHA-256 verification on startup
        """)
    }
}
