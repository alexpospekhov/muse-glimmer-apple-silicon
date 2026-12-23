import Foundation
import MiniTui
import PiSwiftAI
import PiSwiftCodingAgent

public enum CoreAIHudMode: String, Sendable {
    case grid
    case compact
    case off

    public static func fromEnvironment() -> CoreAIHudMode {
        let raw = (ProcessInfo.processInfo.environment["COREAI_HUD_MODE"] ?? "grid")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return CoreAIHudMode(rawValue: raw) ?? .grid
    }
}

/// Native 2-line real-time CoreAI telemetry HUD rendered directly above the TUI editor
/// from in-process `CoreAILiveTelemetry.shared` (zero HTTP polling, zero subprocesses).
public final class CoreAIHudComponent: Component {
    private var session: AgentSession
    public var mode: CoreAIHudMode
    private var spinIdx: Int = 0

    private static let reset = "\u{1B}[0m"
    private static let bold = "\u{1B}[1m"
    private static let dim = "\u{1B}[2m"
    private static let cyan = "\u{1B}[38;5;51m"
    private static let green = "\u{1B}[38;5;48m"
    private static let amber = "\u{1B}[38;5;220m"
    private static let red = "\u{1B}[38;5;203m"
    private static let magenta = "\u{1B}[38;5;177m"
    private static let gray = "\u{1B}[38;5;244m"

    private static let sep = "\(dim)\(gray) │ \(reset)"
    private static let spinnerFrames = ["◐", "◓", "◑", "◒"]
    private static let sparkBlocks = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"]

    public init(session: AgentSession, mode: CoreAIHudMode = .fromEnvironment()) {
        self.session = session
        self.mode = mode
    }

    public func setSession(_ session: AgentSession) {
        self.session = session
    }

    public func advanceSpinner() {
        spinIdx = (spinIdx + 1) & 3
    }

    public func invalidate() {}

    public func isVisible(snapshot: CoreAILiveSnapshot? = nil) -> Bool {
        guard mode != .off else { return false }
        let snap = snapshot ?? CoreAILiveTelemetry.shared.snapshot()
        return session.agent.state.model.api == .appleCoreAI || snap.active
    }

    private func resolvedBadge(_ snap: CoreAILiveSnapshot) -> String {
        if snap.active && !snap.runtimeBadge.isEmpty {
            return snap.runtimeBadge
        }
        let id = session.agent.state.model.id.lowercased()
        if id.contains("v8") {
            return "CoreAI V8 524K · DF2"
        }
        return "CoreAI V9 524K · DF2-Q4"
    }

    public func windowTitle(snapshot: CoreAILiveSnapshot? = nil) -> String? {
        let snap = snapshot ?? CoreAILiveTelemetry.shared.snapshot()
        guard isVisible(snapshot: snap) else { return nil }
        let badge = resolvedBadge(snap)
        switch snap.state {
        case "loading":
            return "◐ Loading · \(badge)"
        case "prefill":
            return "◐ Prefill \(Self.fmtK(snap.prefillDoneTokens))/\(Self.fmtK(snap.promptTokens)) · \(badge)"
        case "decoding":
            let tps = snap.liveTokPerSec > 0 ? snap.liveTokPerSec : snap.avgTokPerSec
            return tps > 0
                ? "⚡ \(String(format: "%.1f", tps)) t/s · \(badge)"
                : "● Decoding · \(badge)"
        default:
            let tps = snap.liveTokPerSec > 0 ? snap.liveTokPerSec : snap.avgTokPerSec
            if tps > 0 {
                return "⚡ \(String(format: "%.1f", tps)) t/s · \(badge)"
            }
            return "✓ \(badge)"
        }
    }

    public func render(width: Int) -> [String] {
        let snap = CoreAILiveTelemetry.shared.snapshot()
        guard isVisible(snapshot: snap), width > 4 else { return [] }

        let line2 = renderTelemetryLine(snap: snap, width: width)
        if mode == .compact {
            return [line2]
        }
        let line1 = renderSystemLine(snap: snap, width: width)
        return [line1, line2]
    }

    private func renderSystemLine(snap: CoreAILiveSnapshot, width: Int) -> String {
        let badge = Self.rpad(resolvedBadge(snap), 18)
        let modelCtx = max(1, session.agent.state.model.contextWindow)
        let maxCtx = snap.maxContextTokens > 0 ? snap.maxContextTokens : modelCtx
        let sessionCtx = session.getContextUsage()?.tokens ?? 0
        let usedCtx = max(snap.contextUsedTokens, sessionCtx)
        let ctxPct = min(100.0, Double(usedCtx) * 100.0 / Double(max(1, maxCtx)))
        let ctxStr = "\(Self.pad(Self.fmtK(usedCtx), 4))/\(Self.rpad(Self.fmtK(maxCtx), 4))"

        let apcStr = snap.apcCachedTokens > 0
            ? "\(Self.green)\(Self.pad(Self.fmtK(snap.apcCachedTokens), 4))\(Self.reset)"
            : "\(Self.gray)\(Self.pad("0", 4))\(Self.reset)"

        let isActiveWork = snap.state == "decoding" || snap.state == "prefill"
        let gpuPctStr: String
        if snap.gpuUtilPct >= 0 {
            let color = Self.gpuColor(snap.gpuUtilPct, active: isActiveWork)
            gpuPctStr = "\(color)\(Self.pad("\(snap.gpuUtilPct)%", 4))\(Self.reset)"
        } else {
            gpuPctStr = "\(Self.gray) --%\(Self.reset)"
        }

        let tempStr: String
        if snap.socTempC > 0 {
            let tInt = Int(snap.socTempC.rounded())
            let bang = snap.thermalState >= 2 ? "!" : ""
            tempStr = " \(Self.tempColor(snap.socTempC, thermalState: snap.thermalState))\(tInt)°C\(bang)\(Self.reset)"
        } else if snap.thermalState >= 2 {
            tempStr = " \(Self.bold)\(Self.red)THRM!\(Self.reset)"
        } else if snap.thermalState == 1 {
            tempStr = " \(Self.amber)WARM\(Self.reset)"
        } else {
            tempStr = ""
        }

        let wiredGB = snap.wiredMemGB
        let totalSuffix = snap.totalMemGB >= 1 ? "\(Self.gray)/\(Int(snap.totalMemGB.rounded()))G\(Self.reset)" : ""
        let wireStr = wiredGB > 0
            ? "\(Self.memColor(wiredGB))\(Self.pad(String(format: "%.1fG", wiredGB), 5))\(Self.reset)\(totalSuffix)"
            : "\(Self.gray)  -- \(Self.reset)"

        let swapSeg: String
        if snap.swapUsedGB >= 0.3 {
            swapSeg = Self.sep + "\(Self.dim)SWP\(Self.reset) \(Self.swapColor(snap.swapUsedGB))\(String(format: "%.1fG", snap.swapUsedGB))\(Self.reset)"
        } else {
            swapSeg = ""
        }

        let raw = " \(Self.bold)\(Self.cyan)\(badge)\(Self.reset)"
            + Self.sep + "\(Self.dim)CTX\(Self.reset) \(Self.ctxColor(ctxPct))\(ctxStr)\(Self.reset)"
            + Self.sep + "\(Self.dim)APC\(Self.reset) \(apcStr)"
            + Self.sep + "\(Self.dim)GPU\(Self.reset) \(gpuPctStr)\(tempStr)"
            + Self.sep + "\(Self.dim)WIRE\(Self.reset) \(wireStr)"
            + swapSeg

        return truncateToWidth(raw, maxWidth: width, ellipsis: "")
    }

    private func renderTelemetryLine(snap: CoreAILiveSnapshot, width: Int) -> String {
        let spin = Self.spinnerFrames[spinIdx & 3]

        if snap.state == "loading" {
            let tag = "\(Self.bold)\(Self.amber)\(spin) LOADING \(Self.reset)"
            let raw = " \(tag)"
                + Self.sep + "\(Self.dim)ELAP\(Self.reset) \(Self.amber)\(Self.fmtMs(snap.elapsedMs))\(Self.reset)"
                + Self.sep + "\(Self.dim)MODEL\(Self.reset) \(Self.cyan)\(resolvedBadge(snap))\(Self.reset)"
            return truncateToWidth(raw, maxWidth: width, ellipsis: "")
        }

        if snap.state == "prefill" {
            let tag = "\(Self.bold)\(Self.magenta)\(spin) PREFILL \(Self.reset)"
            let rateStr = snap.prefillTokPerSec > 0 ? String(format: "%.1f", snap.prefillTokPerSec) : "--"
            let raw = " \(tag)"
                + Self.sep + "\(Self.dim)TOK\(Self.reset) \(Self.magenta)\(Self.pad(Self.fmtK(snap.prefillDoneTokens), 5))/\(Self.rpad(Self.fmtK(snap.promptTokens), 5))\(Self.reset)"
                + Self.sep + "\(Self.dim)RATE\(Self.reset) \(Self.cyan)\(Self.pad(rateStr, 5)) t/s\(Self.reset)"
                + Self.sep + "\(Self.dim)ELAP\(Self.reset) \(Self.amber)\(Self.fmtMs(snap.elapsedMs))\(Self.reset)"
                + Self.sep + "\(Self.dim)APC\(Self.reset) \(Self.green)\(Self.pad(Self.fmtK(snap.apcCachedTokens), 5))\(Self.reset)"
            return truncateToWidth(raw, maxWidth: width, ellipsis: "")
        }

        let tag: String
        if snap.state == "decoding" {
            tag = "\(Self.bold)\(Self.green)● DECODE  \(Self.reset)"
        } else {
            tag = "\(Self.cyan)✓ READY   \(Self.reset)"
        }

        let liveVal = snap.liveTokPerSec > 0 ? snap.liveTokPerSec : snap.avgTokPerSec
        let liveStr = liveVal > 0 ? String(format: "%.1f", liveVal) : "--"
        let avgStr = snap.avgTokPerSec > 0 ? String(format: "%.1f", snap.avgTokPerSec) : "--"
        let accBase = snap.meanAcceptLen > 0 ? String(format: "%.1f×", snap.meanAcceptLen) : "--"
        let accStr = (snap.meanAcceptLen > 0 && snap.activeBlockK < 8) ? "\(accBase)·\(snap.activeBlockK)" : accBase
        let spark = Self.renderSparkline(snap.sparkHistory, slots: 10)
        let aneSeg = snap.visionAneMs > 0
            ? Self.sep + "\(Self.dim)ANE\(Self.reset) \(Self.cyan)\(Self.fmtMs(snap.visionAneMs))\(Self.reset)"
            : ""

        let raw = " \(tag)"
            + Self.sep + "\(Self.dim)LIVE\(Self.reset) \(Self.bold)\(Self.tpsColor(liveVal))\(Self.pad(liveStr, 5)) t/s\(Self.reset)"
            + Self.sep + "\(Self.dim)AVG\(Self.reset) \(Self.tpsColor(snap.avgTokPerSec))\(Self.pad(avgStr, 5))\(Self.reset)"
            + Self.sep + "\(Self.dim)ACC\(Self.reset) \(Self.magenta)\(Self.pad(accStr, 5))\(Self.reset)"
            + Self.sep + "\(Self.dim)TTFT\(Self.reset) \(Self.amber)\(Self.fmtMs(snap.ttftMs))\(Self.reset)"
            + Self.sep + "\(Self.dim)TOK\(Self.reset) \(Self.cyan)\(Self.pad("\(snap.generatedTokens)", 4))\(Self.reset)"
            + aneSeg
            + Self.sep + spark

        return truncateToWidth(raw, maxWidth: width, ellipsis: "")
    }

    private static func pad(_ s: String, _ n: Int) -> String {
        let count = s.count
        if count >= n { return s }
        return String(repeating: " ", count: n - count) + s
    }

    private static func rpad(_ s: String, _ n: Int) -> String {
        let count = s.count
        if count >= n { return String(s.prefix(n)) }
        return s + String(repeating: " ", count: n - count)
    }

    private static func fmtK(_ n: Int) -> String {
        if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1_000_000.0) }
        if n >= 10_000 { return "\(Int((Double(n) / 1000.0).rounded()))k" }
        if n >= 1_000 { return String(format: "%.1fk", Double(n) / 1000.0) }
        return "\(n)"
    }

    private static func fmtMs(_ ms: Double) -> String {
        if ms <= 0 { return "  --  " }
        if ms < 1000 { return pad("\(Int(ms.rounded()))ms", 6) }
        return pad(String(format: "%.2fs", ms / 1000.0), 6)
    }

    private static func tpsColor(_ tps: Double) -> String {
        if tps >= 75 { return green }
        if tps >= 45 { return cyan }
        if tps > 0 { return amber }
        return gray
    }

    private static func memColor(_ gb: Double) -> String {
        if gb >= 36 { return red }
        if gb >= 28 { return amber }
        return cyan
    }

    private static func swapColor(_ gb: Double) -> String {
        if gb >= 2.0 { return red }
        if gb >= 0.5 { return amber }
        return green
    }

    private static func gpuColor(_ pct: Int, active: Bool) -> String {
        guard active else { return gray }
        if pct >= 75 { return green }
        if pct >= 45 { return amber }
        return red
    }

    private static func tempColor(_ tempC: Double, thermalState: Int) -> String {
        if thermalState >= 2 || tempC >= 88 { return "\(bold)\(red)" }
        if thermalState == 1 || tempC >= 75 { return amber }
        return green
    }

    private static func ctxColor(_ pct: Double) -> String {
        if pct >= 85 { return red }
        if pct >= 65 { return amber }
        return cyan
    }

    private static func renderSparkline(_ values: [Double], slots: Int) -> String {
        let recent = values.suffix(slots)
        let padCount = max(0, slots - recent.count)
        var out = padCount > 0 ? "\(gray)\(String(repeating: "·", count: padCount))\(reset)" : ""
        for v in recent {
            let norm = max(0.0, min(1.0, v / 140.0))
            let idx = min(sparkBlocks.count - 1, Int((norm * Double(sparkBlocks.count - 1)).rounded()))
            out += "\(tpsColor(v))\(sparkBlocks[idx])\(reset)"
        }
        return out
    }
}
