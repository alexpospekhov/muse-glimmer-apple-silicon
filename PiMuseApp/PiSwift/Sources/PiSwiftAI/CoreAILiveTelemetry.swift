import Darwin
import Foundation
#if os(macOS)
import ImageIO
import IOKit
#endif
import Synchronization

/// Real-time in-process telemetry snapshot for the native Swift CoreAI TUI HUD (zero HTTP polling, zero allocations on hot path).
public struct CoreAILiveSnapshot: Sendable {
    public var active: Bool = false
    public var state: String = "idle" // "loading" | "prefill" | "decoding" | "ready" | "idle"
    public var runtimeBadge: String = "CoreAI V9 524K · DF2-Q4"
    public var requestId: Int = 0
    public var promptTokens: Int = 0
    public var prefillDoneTokens: Int = 0
    public var prefillTokPerSec: Double = 0
    public var generatedTokens: Int = 0
    public var liveTokPerSec: Double = 0
    public var avgTokPerSec: Double = 0
    public var peakTokPerSec: Double = 0
    public var meanAcceptLen: Double = 0
    public var draftMs: Double = 0
    public var verifyMs: Double = 0
    public var ttftMs: Double = 0
    public var elapsedMs: Double = 0
    public var apcCachedTokens: Int = 0
    public var maxContextTokens: Int = 524_288
    public var contextUsedTokens: Int = 0
    public var sessionTurns: Int = 0
    public var sessionTokens: Int = 0
    public var sessionDecodeMs: Double = 0
    public var physFootprintGB: Double = 0
    public var wiredMemGB: Double = 0
    public var totalMemGB: Double = 0
    public var swapUsedGB: Double = 0
    public var gpuUtilPct: Int = -1
    public var socTempC: Double = 0
    public var thermalState: Int = 0
    public var sparkHistory: [Double] = []
    public var visionAneMs: Double = 0
    public var activeBlockK: Int = 8
    public var lastVisionRes: Int = 384

    public init() {}
}

/// Thread-safe global in-process telemetry store backed by Swift 6 `Synchronization.Mutex`.
public final class CoreAILiveTelemetry: Sendable {
    public static let shared = CoreAILiveTelemetry()

    private struct InternalState: Sendable {
        var snap = CoreAILiveSnapshot()
        var reqStartSec: Double = 0
        var decodeStartSec: Double = 0
        var samples: [(t: Double, gen: Int)] = []
        var lastMemSampleSec: Double = 0
        // 0 = auto (>= 1200 px -> 512x512 crisp OCR, else 384x384 fast ANE), 384 = force 384, 512 = force 512
        var visionResolution: Int = {
            switch ProcessInfo.processInfo.environment["PI_COREAI_VISION_RES"] {
            case "384": return 384
            case "512": return 512
            default: return 0
            }
        }()
        // Automatic cwd-keyed persistent SSD .q4apc project cache (restore on cold start, save system+tools prefix)
        var autoProjectCache: Bool = {
            let v = ProcessInfo.processInfo.environment["PI_COREAI_AUTO_CACHE"]?.lowercased()
            return v != "0" && v != "false" && v != "off"
        }()
    }

    private let state = Mutex(InternalState())

    private init() {}

    public func getAutoProjectCache() -> Bool {
        state.withLock { $0.autoProjectCache }
    }

    public func setAutoProjectCache(_ enabled: Bool) {
        state.withLock { $0.autoProjectCache = enabled }
    }

    /// Deterministic, filesystem-safe SSD `.q4apc` cache stem for a workspace directory (`proj_<basename>_<8hex>`, or `proj_<modelTag>_<basename>_<8hex>` for non-default bundles).
    public static func projectCacheName(
        for cwd: String = FileManager.default.currentDirectoryPath,
        modelTag: String = ""
    ) -> String {
        let normalized = URL(fileURLWithPath: cwd).standardizedFileURL.path
        let base = URL(fileURLWithPath: normalized).lastPathComponent
        let cleanBase = String(
            base.prefix(24).map { ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") ? $0 : "_" }
        )
        let cleanTag = String(
            modelTag.prefix(16).map { ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") ? $0 : "_" }
        )
        // Pure Swift 64-bit FNV-1a hash (zero extra framework linkage)
        var hash: UInt64 = 14_695_981_039_346_656_037
        for b in normalized.utf8 {
            hash ^= UInt64(b)
            hash &*= 1_099_511_628_211
        }
        let shortHex = String(format: "%08x", UInt32(truncatingIfNeeded: hash ^ (hash >> 32)))
        let stem = cleanBase.isEmpty ? "root" : cleanBase
        return cleanTag.isEmpty ? "proj_\(stem)_\(shortHex)" : "proj_\(cleanTag)_\(stem)_\(shortHex)"
    }

    public func getVisionResolution() -> Int {
        state.withLock { $0.visionResolution }
    }

    public func setVisionResolution(_ res: Int) {
        let clamped: Int = (res == 512) ? 512 : ((res == 384) ? 384 : 0)
        state.withLock { $0.visionResolution = clamped }
    }

    public func setLastVisionResolution(_ res: Int) {
        state.withLock { $0.snap.lastVisionRes = res }
    }

    /// Resolve effective ANE Vision resolution (`384` or `512`). In `auto` (`0`), inspects image headers
    /// via `CGImageSourceCopyPropertiesAtIndex` (< 0.1 ms, no decode): `max(w, h) >= 1200 px` escalates to `512×512`.
    public static func resolveVisionResolution(mode: Int, imageBlobs: [Data]) -> Int {
        if mode == 384 || mode == 512 { return mode }
        #if os(macOS)
        for blob in imageBlobs {
            guard let src = CGImageSourceCreateWithData(blob as CFData, nil),
                  let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] else { continue }
            let w = (props[kCGImagePropertyPixelWidth] as? Int) ?? 0
            let h = (props[kCGImagePropertyPixelHeight] as? Int) ?? 0
            if max(w, h) >= 1200 { return 512 }
        }
        #endif
        return 384
    }

    public func snapshot() -> CoreAILiveSnapshot {
        let now = CFAbsoluteTimeGetCurrent()
        return state.withLock { st in
            if now - st.lastMemSampleSec >= 0.8 {
                let (physGB, wiredGB, totalGB, swapGB) = Self.sampleMemoryGB()
                let (gpuPct, tempC, thrm) = Self.sampleSiliconStats()
                st.snap.physFootprintGB = physGB
                st.snap.wiredMemGB = wiredGB
                st.snap.totalMemGB = totalGB
                st.snap.swapUsedGB = swapGB
                st.snap.gpuUtilPct = gpuPct
                st.snap.socTempC = tempC
                st.snap.thermalState = thrm
                st.lastMemSampleSec = now
            }
            if st.snap.state == "prefill" || st.snap.state == "loading" {
                st.snap.elapsedMs = max(0, (now - st.reqStartSec) * 1000.0)
            }
            return st.snap
        }
    }

    public func markLoading(badge: String, maxContext: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        let (physGB, wiredGB, totalGB, swapGB) = Self.sampleMemoryGB()
        let (gpuPct, tempC, thrm) = Self.sampleSiliconStats()
        state.withLock { st in
            st.snap.active = true
            st.snap.state = "loading"
            st.snap.runtimeBadge = badge
            st.snap.maxContextTokens = maxContext
            st.snap.physFootprintGB = physGB
            st.snap.wiredMemGB = wiredGB
            st.snap.totalMemGB = totalGB
            st.snap.swapUsedGB = swapGB
            st.snap.gpuUtilPct = gpuPct
            st.snap.socTempC = tempC
            st.snap.thermalState = thrm
            st.reqStartSec = now
            st.lastMemSampleSec = now
        }
    }

    public func markReady(badge: String, maxContext: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        let (physGB, wiredGB, totalGB, swapGB) = Self.sampleMemoryGB()
        let (gpuPct, tempC, thrm) = Self.sampleSiliconStats()
        state.withLock { st in
            st.snap.active = true
            st.snap.state = "ready"
            st.snap.runtimeBadge = badge
            st.snap.maxContextTokens = maxContext
            st.snap.physFootprintGB = physGB
            st.snap.wiredMemGB = wiredGB
            st.snap.totalMemGB = totalGB
            st.snap.swapUsedGB = swapGB
            st.snap.gpuUtilPct = gpuPct
            st.snap.socTempC = tempC
            st.snap.thermalState = thrm
            st.lastMemSampleSec = now
        }
    }

    public func beginPrefill(promptTokens: Int, cachedPrefix: Int, maxContext: Int, visionMs: Double = 0) {
        let now = CFAbsoluteTimeGetCurrent()
        state.withLock { st in
            st.snap.active = true
            st.snap.requestId += 1
            st.snap.state = "prefill"
            st.snap.promptTokens = promptTokens
            st.snap.prefillDoneTokens = cachedPrefix
            st.snap.apcCachedTokens = cachedPrefix
            st.snap.maxContextTokens = maxContext
            st.snap.contextUsedTokens = promptTokens
            st.snap.elapsedMs = 0
            st.snap.visionAneMs = visionMs
            st.reqStartSec = now
            st.samples.removeAll(keepingCapacity: true)
            st.snap.sparkHistory.removeAll(keepingCapacity: true)
        }
    }

    public func updatePrefill(doneTokens: Int, deltaProcessed: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        state.withLock { st in
            let dt = max(now - st.reqStartSec, 1e-4)
            st.snap.prefillDoneTokens = doneTokens
            st.snap.elapsedMs = dt * 1000.0
            st.snap.prefillTokPerSec = Double(max(0, deltaProcessed)) / dt
        }
    }

    public func beginDecode(ttftMs: Double) {
        let now = CFAbsoluteTimeGetCurrent()
        state.withLock { st in
            st.snap.state = "decoding"
            st.snap.ttftMs = ttftMs
            st.snap.generatedTokens = 0
            st.snap.liveTokPerSec = 0
            st.snap.avgTokPerSec = 0
            st.snap.peakTokPerSec = 0
            st.snap.meanAcceptLen = 0
            st.decodeStartSec = now
            st.samples = [(now, 0)]
        }
    }

    public func updateDecode(generated: Int, rounds: Int, totalAccepted: Int, draftMs: Double, verifyMs: Double, blockK: Int = 8) {
        let now = CFAbsoluteTimeGetCurrent()
        state.withLock { st in
            let dtAll = max(now - st.decodeStartSec, 1e-4)
            let avgTps = Double(generated) / dtAll
            st.snap.generatedTokens = generated
            st.snap.contextUsedTokens = st.snap.promptTokens + generated
            st.snap.avgTokPerSec = avgTps
            st.snap.activeBlockK = blockK
            if rounds > 0 {
                st.snap.meanAcceptLen = Double(totalAccepted) / Double(rounds)
            }
            if draftMs > 0 { st.snap.draftMs = draftMs }
            if verifyMs > 0 { st.snap.verifyMs = verifyMs }

            if st.samples.last?.gen != generated {
                st.samples.append((now, generated))
            }
            while st.samples.count > 2 && (now - st.samples[0].t) > 1.2 {
                st.samples.removeFirst()
            }
            if dtAll >= 0.15 {
                var inst = avgTps
                if st.samples.count >= 2 {
                    let wDt = st.samples.last!.t - st.samples[0].t
                    let wDg = st.samples.last!.gen - st.samples[0].gen
                    if wDt >= 0.20 && wDg > 0 {
                        inst = Double(wDg) / wDt
                    }
                }
                if inst > 0 && inst < 2000 {
                    let alpha = 0.28
                    let ema = st.snap.liveTokPerSec > 0 ? (alpha * inst + (1.0 - alpha) * st.snap.liveTokPerSec) : inst
                    st.snap.liveTokPerSec = ema
                    if generated >= 8 && ema > st.snap.peakTokPerSec {
                        st.snap.peakTokPerSec = ema
                    }
                    st.snap.sparkHistory.append(ema)
                    if st.snap.sparkHistory.count > 20 {
                        st.snap.sparkHistory.removeFirst()
                    }
                }
            }
        }
    }

    public func markTurnComplete(generated: Int) {
        let now = CFAbsoluteTimeGetCurrent()
        let (physGB, wiredGB, totalGB, swapGB) = Self.sampleMemoryGB()
        let (gpuPct, tempC, thrm) = Self.sampleSiliconStats()
        state.withLock { st in
            let decMs = max(0, (now - st.decodeStartSec) * 1000.0)
            st.snap.state = "ready"
            st.snap.generatedTokens = generated
            st.snap.contextUsedTokens = st.snap.promptTokens + generated
            if decMs > 1 && generated > 0 {
                let avg = Double(generated) * 1000.0 / decMs
                st.snap.avgTokPerSec = avg
                if st.snap.liveTokPerSec <= 0 { st.snap.liveTokPerSec = avg }
                if avg > st.snap.peakTokPerSec { st.snap.peakTokPerSec = avg }
                st.snap.sessionTurns += 1
                st.snap.sessionTokens += generated
                st.snap.sessionDecodeMs += decMs
            }
            st.snap.physFootprintGB = physGB
            st.snap.wiredMemGB = wiredGB
            st.snap.totalMemGB = totalGB
            st.snap.swapUsedGB = swapGB
            st.snap.gpuUtilPct = gpuPct
            st.snap.socTempC = tempC
            st.snap.thermalState = thrm
            st.lastMemSampleSec = now
        }
    }

    /// Ultra-fast native Darwin memory sampler (0 subprocesses):
    /// - `physGB`: this process `task_vm_info.phys_footprint` (KV + buffers)
    /// - `wiredGB`: host `vm_statistics64.wire_count` (reflects GPU/CoreAI wired weights on Apple Silicon UMA)
    /// - `totalGB`: host physical unified memory (`ProcessInfo.processInfo.physicalMemory`)
    /// - `swapGB`: this process `task_vm_info.compressed` (true per-process swap/compression, not whole-Mac swap)
    private static func sampleMemoryGB() -> (physGB: Double, wiredGB: Double, totalGB: Double, swapGB: Double) {
        let gib = 1024.0 * 1024.0 * 1024.0
        let totalGB = Double(ProcessInfo.processInfo.physicalMemory) / gib
        var physGB = 0.0
        var procCompressedGB = 0.0
        var vmInfo = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if kr == KERN_SUCCESS {
            physGB = Double(vmInfo.phys_footprint) / gib
            procCompressedGB = Double(vmInfo.compressed) / gib
        }

        var wiredGB = 0.0
        var pageSize: vm_size_t = 16384
        host_page_size(mach_host_self(), &pageSize)
        var hostVM = vm_statistics64_data_t()
        var hostCount = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let hkr = withUnsafeMutablePointer(to: &hostVM) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(hostCount)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &hostCount)
            }
        }
        if hkr == KERN_SUCCESS {
            wiredGB = Double(UInt64(hostVM.wire_count) * UInt64(pageSize)) / gib
        }
        return (physGB, wiredGB, totalGB, procCompressedGB)
    }

    #if os(macOS)
    private struct HIDThermalAPI: @unchecked Sendable {
        typealias CreateFn = @convention(c) (CFAllocator?) -> CFTypeRef?
        typealias SetMatchingFn = @convention(c) (CFTypeRef, CFDictionary) -> Void
        typealias CopyServicesFn = @convention(c) (CFTypeRef) -> CFArray?
        typealias CopyPropertyFn = @convention(c) (CFTypeRef, CFString) -> CFTypeRef?
        typealias CopyEventFn = @convention(c) (CFTypeRef, Int64, Int32, Int64) -> CFTypeRef?
        typealias GetFloatFn = @convention(c) (CFTypeRef, Int32) -> Double

        let create: CreateFn
        let setMatching: SetMatchingFn
        let copyServices: CopyServicesFn
        let copyProperty: CopyPropertyFn
        let copyEvent: CopyEventFn
        let getFloat: GetFloatFn

        static let shared: HIDThermalAPI? = {
            guard let h = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY) else { return nil }
            guard let pCreate = dlsym(h, "IOHIDEventSystemClientCreate"),
                  let pMatch = dlsym(h, "IOHIDEventSystemClientSetMatching"),
                  let pCopySvc = dlsym(h, "IOHIDEventSystemClientCopyServices"),
                  let pCopyProp = dlsym(h, "IOHIDServiceClientCopyProperty"),
                  let pCopyEvt = dlsym(h, "IOHIDServiceClientCopyEvent"),
                  let pGetFloat = dlsym(h, "IOHIDEventGetFloatValue") else { return nil }
            return HIDThermalAPI(
                create: unsafeBitCast(pCreate, to: CreateFn.self),
                setMatching: unsafeBitCast(pMatch, to: SetMatchingFn.self),
                copyServices: unsafeBitCast(pCopySvc, to: CopyServicesFn.self),
                copyProperty: unsafeBitCast(pCopyProp, to: CopyPropertyFn.self),
                copyEvent: unsafeBitCast(pCopyEvt, to: CopyEventFn.self),
                getFloat: unsafeBitCast(pGetFloat, to: GetFloatFn.self)
            )
        }()
    }

    private static func sampleSoCTempC() -> Double {
        guard let api = HIDThermalAPI.shared,
              let client = api.create(kCFAllocatorDefault) else { return 0 }
        let match: [String: Any] = ["PrimaryUsagePage": 0xFF00, "PrimaryUsage": 5]
        api.setMatching(client, match as CFDictionary)
        guard let services = api.copyServices(client) as? [AnyObject] else { return 0 }
        var gpuTemps: [Double] = []
        var dieTemps: [Double] = []
        for svc in services {
            let name = (api.copyProperty(svc, "Product" as CFString) as? String) ?? ""
            guard let evt = api.copyEvent(svc, 15, 0, 0) else { continue }
            let val = api.getFloat(evt, 15 << 16)
            guard val > 15.0 && val < 125.0 else { continue }
            if name.contains("GPU MTR Temp") || name.contains("PMU tdie") {
                if name.contains("GPU") { gpuTemps.append(val) } else { dieTemps.append(val) }
            }
        }
        let pool = !gpuTemps.isEmpty ? gpuTemps : dieTemps
        guard !pool.isEmpty else { return 0 }
        return pool.reduce(0, +) / Double(pool.count)
    }

    private static func sampleGPUUtilPct() -> Int {
        var iter: io_iterator_t = 0
        guard let match = IOServiceMatching("IOAccelerator"),
              IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) == KERN_SUCCESS else {
            return -1
        }
        defer { IOObjectRelease(iter) }
        var maxUtil = -1
        while true {
            let service = IOIteratorNext(iter)
            if service == 0 { break }
            defer { IOObjectRelease(service) }
            guard let unmanaged = IORegistryEntryCreateCFProperty(
                service, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0
            ) else { continue }
            let val = unmanaged.takeRetainedValue()
            if let dict = val as? [String: Any] {
                if let util = (dict["Device Utilization %"] as? NSNumber)?.intValue {
                    maxUtil = max(maxUtil, util)
                } else if let util = (dict["Renderer Utilization %"] as? NSNumber)?.intValue {
                    maxUtil = max(maxUtil, util)
                }
            }
        }
        return maxUtil
    }
    #endif

    /// Zero-sudo Apple Silicon GPU utilization (`IOAccelerator`), SoC die temperature (`°C`), and thermal state.
    private static func sampleSiliconStats() -> (gpuUtilPct: Int, socTempC: Double, thermalState: Int) {
        let thrm = ProcessInfo.processInfo.thermalState.rawValue
        #if os(macOS)
        return (sampleGPUUtilPct(), sampleSoCTempC(), thrm)
        #else
        return (-1, 0, thrm)
        #endif
    }
}
