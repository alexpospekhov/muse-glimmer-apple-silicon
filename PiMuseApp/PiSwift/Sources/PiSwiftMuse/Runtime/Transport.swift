import Darwin
import Foundation
import Metal
import Synchronization

struct Failure: Error, CustomStringConvertible {
  let description: String
  init(_ reason: String) { description = reason }
}

func check(_ condition: Bool, _ reason: String) throws {
  if !condition { throw Failure(reason) }
}

struct Params {
  var rows: UInt32 = 0
  var cols: UInt32 = 0
  var n: UInt32
  var base: UInt32
  var window: UInt32 = 0
  var capacity: UInt32 = 1
  var flags: UInt32 = 0
  var reserved: UInt32 = 0
}

struct View {
  let buffer: MTLBuffer
  var offset: Int = 0
  var quantBits: UInt32 = 0
  var address: UInt64 { buffer.gpuAddress + UInt64(offset) }
}

@available(macOS 26.0, *)
final class Transport {
  let counters: MTL4CounterHeap
  var profile = false
  var layout = 0
  var packedCalls = 0
  var joinMode = 0
  var loads443 = 0, stores443 = 0
  var submissions = 0, ingestMode = 0, ingestCalls = 0, inContext = false
  var packedFC: View?
  var laneMode = 0, laneCalls = 0
  var laneViews = [UInt64: (View, Bool)]()
  var flow = 0, bridges = 0
  var combined = 0, normalized = 0, stagedInNorm = 0
  let unified = ProcessInfo.processInfo.environment["MUSE_ORIGINAL_Q8"] != "1"
  var splitMode = 0
  var extraFolds = 0
  private var waiting: (gate: Bool, count: Int, s: View, u: View, next: UInt64)?
  private var partials: View!
  var tables419 = [View]()
  var writers428 = 0, mode428 = 3
  var scaled426 = false, all426 = 0
  var tick397 = false, count397 = 0
  var changed = 0
  var fold = 0, wideTile = 0, wideCalls = 0
  var folded = 0
  var prefillHeads = 0
  var parallelDraft = false
  var prepCalls = 0
  var draftCalls = 0
  var qparts = [Int: Int]()
  var draftTiles = (0, 0)
  var speedDraft = false
  var experiment = false
  var variant = 0
  var fusion = false
  // gate, down, Q8, head. Zero selects the archived R18 kernels.
  var tilePolicy = (0, 0, 0, 0)
  var parts = 0
  var useLUT = false
  var parallelO = false
  var k4 = false
  var splitVerification = false
  var edges = false
  var gpuSpan = 0.0
  var startEncode: UInt64 = 0
  var cpuEncode = 0.0
  var cpuWait = 0.0
  var fenceWait = 0.0
  var calls = 0
  var barriers = 0
  var labels = [String]()
  var timings = [String: [Double]]()
  var q2Tile = false
  var q8Tile = false
  var matrixQ8 = false
  var partition = false
  var paired = false
  var parallelSiblings = false
  var wideNorm = false
  var timestampHz: UInt64 { device.queryTimestampFrequency() }
  let device: MTLDevice
  private let queue: MTL4CommandQueue
  private let allocator: MTL4CommandAllocator
  private let command: MTL4CommandBuffer
  private let args: MTL4ArgumentTable
  private let resident: MTLResidencySet
  private let event: MTLSharedEvent
  private var fence: UInt64 = 0
  private var pipelines: [String: MTLComputePipelineState] = [:]
  private let params: MTLBuffer
  private var cursor = 0
  private var encoder: MTL4ComputeCommandEncoder?

  init(_ libraryURL: URL, variants: URL? = nil) throws {
    guard let dev = MTLCreateSystemDefaultDevice(),
      let q = dev.makeMTL4CommandQueue(),
      let a = dev.makeCommandAllocator(),
      let cb = dev.makeCommandBuffer(),
      let ev = dev.makeSharedEvent(),
      let pb = dev.makeBuffer(length: 256 * 2048, options: .storageModeShared)
    else { throw Failure("Metal 4 initialization") }
    device = dev
    let heap = MTL4CounterHeapDescriptor()
    heap.type = .timestamp
    heap.count = 4096
    counters = try dev.makeCounterHeap(descriptor: heap)
    queue = q
    command = cb
    allocator = a
    event = ev
    params = pb
    let descriptor = MTL4ArgumentTableDescriptor()
    descriptor.maxBufferBindCount = 8
    descriptor.initializeBindings = true
    args = try dev.makeArgumentTable(descriptor: descriptor)
    resident = try dev.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    resident.addAllocation(pb)
    let lib = try dev.makeLibrary(URL: libraryURL)
    for name in [
      "embed", "affine8", "h32", "q2", "norm", "qknorm", "swiglu", "gqa", "commit", "pick",
      "winner", "embedding4", "fractional4", "accept", "rtn", "rtn_embed", "gqa4",
    ] {
      guard let fn = lib.makeFunction(name: "muse_" + name) else { throw Failure(name) }
      let p = try dev.makeComputePipelineState(function: fn)
      try check(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 128, name)
      pipelines[name] = p
    }
    if let variants {
      let extra = try dev.makeLibrary(URL: variants)
      partials = try allocate(19968 * 64 * 2 * 2)
      for name in [
        "validNarrow222", "validWide222", "draftPack", "draftUnpackCheck", "mma_draftLane2",
        "mma_draftLane4", "englishTop",
        "mma_englishHead", "foldInGate2", "foldInGate4", "foldInDown2", "foldInDown4",
        "singlePacked", "mma_nativeH8v0", "mma_nativeH8v1", "mma_nativeH16v0", "mma_nativeH16v1",
        "mma_nativeQ8v0", "mma_nativeQ8v1", "mma_nativeQ16v0", "mma_nativeQ16v1",
        "mma_stripsJ", "mma_stripsG", "mma_stripsD", "mma_stripsQ", "mma_stripsH", "mma_join8",
        "mma_join16", "joinedNorm",
        "mma_join8v2", "mma_join8v3", "mma_join16v2", "mma_join16v3",
        "bridge1", "bridge2", "bridge3", "bridge4",
        "draftScale",
        "prefillPair",
        "rank128", "rank256", "rank512", "rankMerge0", "rankMerge1", "rankLast0", "rankLast1",
        "mma_pairDraft1", "mma_pairDraft2", "mma_pairDraft4", "ad_q2x4", "ad_rms", "ad_pair",
        "ad_q8x4", "ad_tap", "ad_dlinear",
        "ad_dconv", "ad_drope", "ad_dcommit", "ad_dattn", "siblingScore", "treeTop4", "ad_dtop",
        "ad_dmarkov",
        "quarterMarkov",
        "mma_d4p8", "mma_q8p2", "mma_q8p4", "mma_q8p8", "mma_q8p16", "mma_lut_pair", "mma_lut_down",
        "mma_g1", "mma_g2", "mma_g3", "mma_g4", "mma_d1", "mma_d2", "mma_d3", "mma_d4",
        "paired_norm", "context4", "context8", "context16",
        "mma_nqT1", "mma_nqT2", "mma_nqT4", "mma_nhT1", "mma_nhT2", "mma_nhT4", "mma_qT4",
        "mma_hT4",
        "mma_gateT1", "mma_gateT2", "mma_downT1", "mma_downT2", "mma_downT4",
        "mma_qT1", "mma_qT2", "mma_hT1", "mma_hT2",
        "mma_draftM7T1", "mma_draftM7T2", "mma_draftM7T4", "mma_draftQ4T2", "mma_draftQ4T4",
        "serialTarget1", "serialTarget2", "serialTarget4",
        "draftParallel1", "draftParallel2", "draftParallel3", "draftParallel4",
        "serialDraft1", "serialDraft2", "serialDraft4",
        "foldPrefill1", "foldPrefill2", "foldPrefill4",
        "contextFold1", "contextFold2", "contextFold3", "contextFold4",
        "contextFold5", "contextFold6", "contextFold7", "contextFold8",
        "branchNorm", "contextTree", "branchAccept", "branchTaps",
        "mma_coef442G8v2", "mma_coef442D8v2", "mma_coef442G16v1", "mma_coef442D16v1",
        "packedGate442v1", "packedGate442v2", "packedDown442v1", "packedDown442v2", "margin430",
        "packedGate427", "packedDown427", "mma_coefG16v2", "mma_coefD16v2",
        "mma_coefG8v2",
        "mma_coefD8v2", "mma_smallReadG8v2", "mma_smallReadD8v2",
        "mma_smallReadG16v2", "mma_smallReadD16v2",
        "mma_bankG8v2", "mma_bankD8v2", "mma_bankG16v2",
        "mma_bankD16v2", "mma_bankG8v4",
        "mma_bankD8v4", "mma_bankG16v4", "mma_bankD16v4", "foldBankG2", "foldBankG4", "foldBankD2",
        "foldBankD4",
        "tileNorm1", "tileDown1", "mma_blockG8v1", "mma_blockD8v1", "mma_blockG16v1",
        "mma_blockD16v1", "tileNorm2", "tileDown2", "mma_blockG8v2", "mma_blockD8v2",
        "mma_blockG16v2", "mma_blockD16v2", "tileNorm3", "tileDown3", "mma_blockG8v3",
        "mma_blockD8v3", "mma_blockG16v3", "mma_blockD16v3", "tileNorm4", "tileDown4",
        "mma_blockG8v4", "mma_blockD8v4", "mma_blockG16v4", "mma_blockD16v4", "tileNorm5",
        "tileDown5", "mma_blockG8v5", "mma_blockD8v5", "mma_blockG16v5", "mma_blockD16v5",
        "tileNorm6", "tileDown6", "mma_blockG8v6", "mma_blockD8v6", "mma_blockG16v6",
        "mma_blockD16v6", "mma_gateT3", "mma_pair16", "mma_down16", "mma_q8wide", "mma_q4wide",
        "mma_headwide",
        "mma_gate", "mma_down", "mma_affine", "mma_gate4", "mma_down4",
        "table1", "table2", "table4", "table8", "zip1", "zip2", "zip4", "zip8", "down1", "down2",
        "down4", "down8",
      ] {
        guard let function = extra.makeFunction(name: name) else { throw Failure(name) }
        let p = try dev.makeComputePipelineState(function: function)
        let minThreads = (name == "mma_q8p16" || name == "context16") ? 512 : 256
        try check(
          p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= minThreads, name)
        pipelines[name] = p
      }
    }
  }

  func register(_ buffer: MTLBuffer) { resident.addAllocation(buffer) }

  var isIdle: Bool { encoder == nil && event.signaledValue >= fence }

  func allocateUnregistered(_ floats: Int) throws -> MTLBuffer {
    guard let buf = device.makeBuffer(length: floats * 4, options: .storageModeShared)
    else { throw Failure("Allocation failed for \(floats) elements") }
    return buf
  }

  func swapAllocations(removing oldBuffers: [MTLBuffer], adding newBuffers: [MTLBuffer]) {
    for b in oldBuffers { resident.removeAllocation(b) }
    for b in newBuffers { resident.addAllocation(b) }
    resident.commit()
  }

  func allocate(_ floats: Int) throws -> View {
    guard let buf = device.makeBuffer(length: floats * 4, options: .storageModeShared)
    else { throw Failure("Allocation failed for \(floats) elements") }
    register(buf)
    return View(buffer: buf)
  }

  func refreshResidency() { resident.commit() }


  func pingResidency() {
    guard encoder == nil && event.signaledValue >= fence else { return }
    allocator.reset()
    command.beginCommandBuffer(allocator: allocator)
    command.useResidencySet(resident)
    command.endCommandBuffer()
    queue.commit([command])
    fence += 1
    queue.signalEvent(event, value: fence)
    _ = event.wait(untilSignaledValue: fence, timeoutMS: 5000)
  }

  func seal() {
    resident.commit()
    queue.addResidencySet(resident)
  }

  func begin() throws {
    try check(encoder == nil && event.signaledValue >= fence, "busy command allocator")
    startEncode = DispatchTime.now().uptimeNanoseconds
    calls = 0
    barriers = 0
    gpuSpan = 0
    cursor = 0
    labels.removeAll(keepingCapacity: true)
    if profile || edges { counters.invalidateCounterRange(0..<4096) }
    allocator.reset()
    command.beginCommandBuffer(allocator: allocator)
    command.useResidencySet(resident)
    guard let e = command.makeComputeCommandEncoder() else { throw Failure("encoder") }
    encoder = e
    e.setArgumentTable(args)
    if edges { e.writeTimestamp(granularity: .precise, counterHeap: counters, index: 0) }
    e.barrier(afterQueueStages: .dispatch, beforeStages: .dispatch, visibilityOptions: .device)
  }

  func run(_ name: String, _ p: Params, _ inputs: [View], _ threads: Int, sibling: Bool = false)
    throws
  {
    let tiled = q2Tile && name == "q2"
    let q8 = q8Tile && p.n > 1 && name == "affine8" && p.flags == 0
    let wide = wideNorm && name == "norm"
    let tiledDraft = speedDraft && name == "ad_dlinear" && p.n == 8
    let matrixDraft = tiledDraft || partition && name == "ad_dlinear" && (3...8).contains(p.n)
    let useMatrix =
      matrixDraft || (matrixQ8 && name == "affine8" && ((partition ? 3 : 2)...8).contains(p.n))
    let splitK = k4 && (name == "mma_gate" || name == "mma_down")
    let qpart =
      tiledDraft
      ? 8
      : (useMatrix && name == "affine8" && p.n == 8 && p.flags == 0)
        ? qparts[Int(p.rows), default: 1] : 1
    let tablePair = useLUT && splitK && p.n == 8
    let sel = tablePair ? (name == "mma_gate" ? variant / 10 : variant % 10) : 0
    let two = sel == 1 || sel == 4
    let full = p.n > 8 && p.n <= 64
    let ff16 = full && splitK
    let proj16 = full && (name == "affine8" || name == "ad_dlinear")
    let isHead = proj16 && name == "affine8" && p.flags & 1 != 0
    let chosen: String
    if ff16 {
      chosen = name == "mma_gate" ? "mma_pair16" : "mma_down16"
    } else if proj16 {
      chosen = isHead ? "mma_headwide" : name == "affine8" ? "mma_q8wide" : "mma_q4wide"
    } else {
      chosen = ""
    }
    let narrow = p.n == 8 && name == "affine8" && useMatrix
    let narrowHead = narrow && p.flags & 1 != 0
    let activeTile: Int
    let draftQ4 = tiledDraft && draftTiles.0 > 0
    let shortHead = p.n == 7 && p.flags & 1 != 0 && name == "affine8" && draftTiles.1 > 0
    if draftQ4 {
      activeTile = laneMode == 4 ? 4 : draftTiles.0
    } else if shortHead {
      activeTile = draftTiles.1
    } else if narrow {
      activeTile = narrowHead ? 2 : tilePolicy.2
    } else if p.n >= 16 && ff16 {
      activeTile = name == "mma_gate" ? tilePolicy.0 : tilePolicy.1
    } else if p.n >= 16 && proj16 && name == "affine8" {
      activeTile = isHead ? tilePolicy.3 : tilePolicy.2
    } else {
      activeTile = 0
    }
    let key =
      draftQ4
      ? "mma_draftQ4"
      : shortHead
        ? "mma_draftM7"
        : narrow ? (narrowHead ? "mma_nh" : "mma_nq") : ff16 ? name : (isHead ? "mma_h" : "mma_q")
    let original =
      activeTile > 0
      ? key + "T" + String(activeTile)
      : !chosen.isEmpty
        ? chosen
        : sel > 0
          ? (name == "mma_gate" ? "mma_g" : "mma_d") + String(sel)
          : tiledDraft
            ? "mma_d4p8"
            : qpart > 1
              ? "mma_q8p" + String(qpart)
              : tablePair
                ? (name == "mma_gate" ? "mma_lut_pair" : "mma_lut_down")
                : splitK
                  ? name + "4"
                  : useMatrix
                    ? (matrixDraft ? "mma_draft" : "mma_affine")
                    : (tiled ? "ad_q2x4" : (wide ? "ad_rms" : (q8 ? "ad_q8x4" : name)))
    let tree = name == "contextTree"
    let useFold =
      fold > 0 && parts == 8 && (tree || name == "context8") && p.capacity.nonzeroBitCount == 1
      && p.base >= 32 && (1...64).contains(p.n)
    let pre =
      prefillHeads > 0 && (name == "gqa" || name == "gqa4") && p.capacity.nonzeroBitCount == 1
    let companion = parallelDraft && name == "ad_dattn" && p.base >= 32 && p.n >= 8
    let draftHeads = p.base >= 1024 ? 4 : 2
    let partial = pre && name == "gqa4"
    let substitute = pre || companion
    let heads = companion ? [0, 1, 2, 1, 2][draftHeads] : (partial ? prefillHeads : 1)
    let splitCount = companion ? (draftHeads > 2 ? 8 : 4) : 1
    let label = partial ? "foldPrefill" : "serialTarget"
    var kernel =
      companion
      ? "draftParallel" + String(draftHeads)
      : pre ? label + String(heads) : (useFold ? "contextFold" + String(fold) : original)
    if layout > 0 && fusion && k4 && (p.n == 8 || p.n >= 16) {
      if name == "paired_norm" {
        if parts == 0 {
          try check(layout == 1, "input layout")
          kernel = "prefillPair"
        } else {
          kernel = "tileNorm" + String(layout)
        }
        changed += 1
      }
      if name == "h32" && p.cols == 19968 {
        kernel = "tileDown" + String(layout)
        changed += 1
      }
      if splitK {
        kernel = "mma_block" + (name == "mma_gate" ? "G" : "D") + String(p.n) + "v" + String(layout)
        changed += 1
      }
    }
    if let z = waiting {
      try check(
        fusion && inputs[0].address == z.next
          && (z.gate ? (name == "h32" && p.cols == 19968) : (wide && p.flags == 2)),
        "partial consumer")
      kernel = (z.gate ? "foldInGate" : "foldInDown") + String(z.count)
      if !z.gate && inputs.count == 7 {
        try check(flow > 0 && z.count == 2 && inputs[4].address == z.s.address, "norm merge ABI")
        kernel = "bridge" + String(flow)
        bridges += 1
      }
    }
    var banks = 1
    if splitMode > 0 && splitK && fusion && layout == 1 && (p.n == 8 || p.n >= 16) {
      let which = (splitMode - 1) / 2
      if which == 2 || which == (name == "mma_gate" ? 0 : 1) {
        try check(splitMode == 5, "unexpected bank policy")
        banks = 2
        kernel = "mma_bank" + (name == "mma_gate" ? "G" : "D") + String(p.n) + "v" + String(banks)
        if scaled426 {
          kernel = "mma_smallRead" + (name == "mma_gate" ? "G" : "D") + String(p.n) + "v2"
          all426 += 1
          if tick397 && mode428 & (name == "mma_gate" ? 1 : 2) != 0 {
            kernel = "mma_coef" + (name == "mma_gate" ? "G" : "D") + String(p.n) + "v2"
            if ingestMode == 3 {
              kernel =
                "mma_coef442" + (name == "mma_gate" ? "G" : "D") + String(p.n)
                + (p.n == 8 ? "v2" : "v1")
              loads443 += 1
            }
            count397 += 1
          }
        }
        extraFolds += 1
      }
    }
    var lanes: View?
    if draftQ4 && laneMode > 0, let (v, ffn) = laneViews[inputs[1].address],
      laneMode >= 3 || laneMode == (ffn ? 1 : 2)
    {
      kernel = "mma_draftLane" + String(activeTile)
      lanes = v
      laneCalls += 1
    }
    var packGrid = 0
    var packThreads = 0
    if name == "ad_dlinear" && p.n == 16 && wideTile > 0, let (v, _) = laneViews[inputs[1].address]
    {
      try check(
        [1, 2, 4].contains(wideTile) && Int(p.rows) % (8 * wideTile) == 0 && p.cols % 512 == 0,
        "pair draft")
      kernel = "mma_pairDraft" + String(wideTile)
      lanes = v
      packGrid = Int(p.rows) / (8 * wideTile)
      packThreads = 256
      wideCalls += 1
    }
    if inContext && name == "ad_dlinear" && ingestMode > 0 {
      let dense = p.cols == 33280
      try check(
        (1...16).contains(p.n) && (dense ? p.rows == 6656 : (p.rows == 1024 && p.cols == 6656)),
        "context shape")
      if ingestMode & (dense ? 1 : 2) != 0 {
        guard let bank = dense ? packedFC : laneViews[inputs[1].address]?.0 else {
          throw Failure("missing context bank")
        }
        lanes = bank
        kernel = p.n > 8 ? "validWide222" : "validNarrow222"
        packGrid = Int(p.rows) / 16
        packThreads = 256
        ingestCalls += 1
      }
    }
    if name.hasPrefix("mma_join") {
      try check(
        unified && p.cols == 6656 && inputs.count == 6 && (p.n == 8 || p.n >= 16), "combined shape")
      packThreads = 256
      packGrid = 8704 / 16
      packedCalls += 4
      combined += 1
    }
    if name == "joinedNorm" {
      normalized += 1
      if p.flags & 2 != 0 { stagedInNorm += 1 }
    }
    if unified && (name == "affine8" || name == "mma_englishHead") {
      try check(
        p.n > 0 && p.n <= 64 && p.rows % 32 == 0 && p.cols % 64 == 0, "packed projection shape")
      let head = p.flags & 1 != 0
      try check(
        (!head && (p.rows == 4096 || p.rows == 256 || p.rows == 6656))
          || (head
            && (p.rows == 202048
              || name == "mma_englishHead" && p.rows == 128000 && (p.n == 7 || p.n == 15))),
        "packed rows")
      if p.n == 1 {
        kernel = "singlePacked"
        packThreads = 128
        packGrid = Int(p.rows) / 4
      } else {
        let high = p.n > 8
        let tail = p.n != 8 && p.n != 16
        let tiles = high && head ? 4 : 2
        packThreads = head || p.n < 8 ? 32 : 256
        packGrid = Int(p.rows) / (8 * tiles)
        kernel = "mma_native" + (head ? "H" : "Q") + (high ? "16" : "8") + (tail ? "v1" : "v0")
      }
      packedCalls += 1
    }

    let strips = p.n > 16 ? Int(p.n) / 16 : 1
    if strips > 1 && name != "accept" {
      try check(
        (p.n == 32 || p.n == 64) && fusion && flow == 1 && (parts == 8 || parts == 0)
          && joinMode == 5 && unified, "linear strips")
      if name.hasPrefix("mma_join") {
        kernel = "mma_stripsJ"
      } else if name == "affine8" {
        kernel = p.flags & 1 != 0 ? "mma_stripsH" : "mma_stripsQ"
      } else if banks > 1 {
        kernel = name == "mma_gate" ? "mma_stripsG" : "mma_stripsD"
      }
      packGrid *= strips
    }
    if scaled426 && tick397 && fusion && (p.n == 8 || p.n == 16) {
      if kernel == "tileNorm1" && mode428 & 1 != 0 {
        kernel = "packedGate427"
        if ingestMode == 3 {
          kernel = "packedGate442" + (p.n == 8 ? "v2" : "v1")
          stores443 += 1
        }
        writers428 += 1
      }
      if kernel == "foldInGate2" && mode428 & 2 != 0 {
        kernel = "packedDown427"
        if ingestMode == 3 {
          kernel = "packedDown442" + (p.n == 8 ? "v2" : "v1")
          stores443 += 1
        }
        writers428 += 1
      }
    }
    if tick397 && name == "winner" { kernel = "margin430" }
    let sharing = useFold ? [1, 1, 1, 1, 1, 2, 2, 4, 4][fold] : 1
    var meta = p
    if pre {
      try check(inputs.count == 6 && (!partial || p.base >= 256), "prefill")
      prepCalls += 1
      meta.flags = 0
    }
    if companion {
      try check(inputs.count == 5, "draft attention")
      draftCalls += 1
    }
    if useFold {
      meta.flags = tree ? 1 : 0
      try check(inputs.count == (tree ? 7 : 6), "attention inputs")
      folded += 1
    }
    guard let e = encoder, let pipe = pipelines[kernel], inputs.count <= 7,
      cursor + 256 <= params.length, threads > 0, threads % 32 == 0
    else {
      throw Failure("missing pipeline or parameters for " + kernel + " at width " + String(p.n))
    }
    calls += 1
    // O reads attention output. The preceding commit already carries a barrier after GQA.
    // Commit reads K/V and writes the staged bank, disjoint from O.
    let independentO = parallelO && name == "affine8" && p.rows == 6656 && p.cols == 4096
    if cursor > 0 && !(parallelSiblings && (sibling || independentO) && !profile) {
      barriers += 1
      e.barrier(
        afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
    }
    params.contents().advanced(by: cursor).storeBytes(of: meta, as: Params.self)
    args.setAddress(params.gpuAddress + UInt64(cursor), index: 0)
    cursor += 256
    for (i, v) in inputs.enumerated() { args.setAddress(v.address, index: i + 1) }
    if let v = lanes { args.setAddress(v.address, index: 2) }
    if (useFold && !tree) || partial {
      // Bind valid unused read-only storage. The linear path ignores ancestry.
      args.setAddress(inputs[0].address, index: 7)
    }
    let pairCount = waiting?.gate == true
    if let z = waiting {
      args.setAddress(partials.address, index: 1)
      args.setAddress(z.s.address, index: z.gate ? 3 : 5)
      if z.gate { args.setAddress(z.u.address, index: 4) }
      waiting = nil
    }
    if banks > 1 { args.setAddress(partials.address, index: 6) }
    if kernel.hasPrefix("mma_smallRead") || kernel.hasPrefix("mma_coef") {
      args.setAddress(tables419[1].address, index: 5)
    }
    e.setComputePipelineState(pipe)
    let group =
      packGrid > 0
      ? packThreads
      : banks > 1
        ? 128 / banks
        : substitute
          ? (partial ? 128 : 32 * splitCount)
          : draftQ4
            ? 256
            : shortHead
              ? 32
              : narrow && activeTile > 0
                ? (narrowHead ? 32 : 256)
                : proj16
                  ? (isHead ? 32 : 256)
                  : name == "paired_norm"
                    ? 256
                    : name.hasPrefix("context")
                      ? 32 * parts
                      : qpart > 1 ? qpart * 32 : wide ? 256 : (threads % 128 == 0 ? 128 : 32)
    if profile {
      e.writeTimestamp(granularity: .precise, counterHeap: counters, index: 2 * labels.count)
    }
    let kTiles = p.n == 8 ? 2 : activeTile
    if banks > 1 {
      try check(
        (p.n == 8 || p.n >= 16) && kTiles == (p.n >= 16 && name == "mma_gate" ? 3 : 2)
          && threads % (32 * kTiles) == 0, "split launch shape")
    }
    e.dispatchThreadgroups(
      threadgroupsPerGrid: MTLSize(
        width: packGrid > 0
          ? packGrid
          : banks > 1
            ? threads / 32 / kTiles * banks * strips
            : substitute
              ? 32 / heads
              : activeTile > 0
                ? (ff16 ? threads / 32 : Int(p.rows) / 8) / activeTile
                : proj16
                  ? Int(p.rows) / 8
                  : name == "paired_norm"
                    ? 1
                    : name.hasPrefix("context")
                      ? 32 / sharing
                      : two
                        ? threads / 64
                        : qpart > 1
                          ? Int(p.rows) / 8
                          : wide ? 1 : threads * (splitK ? 4 : 1) / group / (useMatrix ? 8 : 1),
        height: packGrid > 0
          ? 1
          : pairCount
            ? Int(p.n) / 2
            : (kernel.hasPrefix("mma_") || name.hasPrefix("zip") || name.hasPrefix("table")
              || name.hasPrefix("down"))
              ? 1
              : (tiled || q8 || name == "ad_pair" || name == "fractional4" || name == "ad_dlinear"
                || name == "rtn")
                ? (Int(p.n) + 3) / 4 : Int(p.n), depth: 1),
      threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
    if profile {
      e.writeTimestamp(granularity: .precise, counterHeap: counters, index: 2 * labels.count + 1)
      labels.append("\(kernel).\(p.rows).\(name == "norm" ? 6656 : p.cols).\(p.window)")
    }
    if banks > 1 { waiting = (name == "mma_gate", banks, inputs[2], inputs[3], inputs[5].address) }
  }

  func finish() throws {
    try check(waiting == nil, "unconsumed partials")
    guard let e = encoder else { throw Failure("missing encoder") }
    if edges { e.writeTimestamp(granularity: .precise, counterHeap: counters, index: 1) }
    e.endEncoding()
    encoder = nil
    command.endCommandBuffer()
    let errorText = Mutex<String?>(nil)
    let feedback = DispatchSemaphore(value: 0)
    let options = MTL4CommitOptions()
    options.addFeedbackHandler { result in
      let message = result.error.map { String(describing: $0) }
      errorText.withLock { $0 = message }
      feedback.signal()
    }
    let submitted = DispatchTime.now().uptimeNanoseconds
    cpuEncode = Double(submitted - startEncode) / 1e6
    queue.commit([command], options: options)
    submissions += 1
    fence += 1
    queue.signalEvent(event, value: fence)
    try check(feedback.wait(timeout: .now() + 30) == .success, "GPU completion timeout")
    let completed = DispatchTime.now().uptimeNanoseconds
    cpuWait = Double(completed - submitted) / 1e6
    if let message = errorText.withLock({ $0 }) { throw Failure(message) }
    try check(event.wait(untilSignaledValue: fence, timeoutMS: 30000), "GPU fence timeout")
    fenceWait = Double(DispatchTime.now().uptimeNanoseconds - completed) / 1e6
    if edges {
      guard let b = try counters.resolveCounterRange(0..<2) else { throw Failure("edges") }
      gpuSpan = try b.withUnsafeBytes { raw in
        let x = raw.loadUnaligned(as: UInt64.self)
        let y = raw.loadUnaligned(fromByteOffset: 8, as: UInt64.self)
        try check(y >= x && y != UInt64.max && timestampHz > 0, "invalid edges")
        return Double(y - x) * 1000 / Double(timestampHz)
      }
    }
    if profile && !labels.isEmpty {
      guard let data = try counters.resolveCounterRange(0..<(labels.count * 2)) else {
        throw Failure("timestamp resolution")
      }
      let hz = timestampHz
      try check(hz > 0 && data.count >= labels.count * 16, "unavailable Metal counters")
      try data.withUnsafeBytes { raw in
        let first = raw.loadUnaligned(as: UInt64.self)
        let end = raw.loadUnaligned(fromByteOffset: labels.count * 16 - 8, as: UInt64.self)
        gpuSpan = Double(end - first) * 1000 / Double(hz)
        for (i, label) in labels.enumerated() {
          let a = raw.loadUnaligned(fromByteOffset: i * 16, as: UInt64.self)
          let b = raw.loadUnaligned(fromByteOffset: i * 16 + 8, as: UInt64.self)
          try check(b >= a && b != UInt64.max, "invalid GPU timestamp")
          timings[label, default: []].append(1000 * Double(b - a) / Double(hz))
        }
      }
    }
  }
}
