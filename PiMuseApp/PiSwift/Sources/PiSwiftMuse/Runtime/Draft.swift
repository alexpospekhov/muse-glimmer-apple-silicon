import Darwin
import Foundation
import Metal

@available(macOS 26.0, *)
private struct DraftBank {
  let buffer: MTLBuffer
  let tensors: [String: Binding]
  struct Manifest: Decodable {
    let size: Int
    let revision: String
    let tensors: [String: Binding]
  }
  init(_ t: Transport, _ assets: URL, modelDir: URL = modelFolder) throws {
    let manifest = try JSONDecoder().decode(
      Manifest.self, from: Data(contentsOf: assets.appending(path: "draft.json")))
    try check(
      manifest.revision == "41947b09305414df491efc958ad1ddd82c66e4f676e91a5652faac6dbabcc862"
        && manifest.size == 1_708_565_856 && manifest.tensors.count == 175, "unsupported draft")
    tensors = manifest.tensors
    let fd = open(
      modelDir.appending(path: "dflash2/model.safetensors").path, O_RDONLY | O_NOFOLLOW)
    guard fd >= 0 else { throw Failure("draft file") }
    defer { close(fd) }
    var st = stat()
    try check(fstat(fd, &st) == 0 && st.st_size == manifest.size, "draft size")
    let page = Int(getpagesize())
    let len = (manifest.size + page - 1) / page * page
    guard let ptr = mmap(nil, len, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
      throw Failure("draft mapping")
    }
    guard
      let result = t.device.makeBuffer(
        bytesNoCopy: ptr, length: len, options: .storageModeShared,
        deallocator: { address, n in munmap(address, n) })
    else {
      munmap(ptr, len)
      throw Failure("draft Metal buffer")
    }
    buffer = result
    t.register(result)
  }
  func view(_ key: String, _ dims: [Int], _ dtype: String = "BF16") throws -> View {
    guard let b = tensors[key] else { throw Failure("missing draft " + key) }
    try b.validate(size: 1_708_565_856, dims: dims, type: dtype)
    return View(buffer: buffer, offset: b.offset)
  }
  func weights(_ k: String, _ m: Int, _ n: Int) throws -> [View] {
    return try [
      view(k + ".weight", [m, n / 8], "U32"), view(k + ".scales", [m, n / 64]),
      view(k + ".biases", [m, n / 64]),
    ]
  }
}

@available(macOS 26.0, *)
private struct DraftStep {
  let norm, base: View
  let dynamic: [View]
  init(_ b: DraftBank, _ block: String, _ which: String, _ key: String) throws {
    norm = try b.view(block + key + ".weight", [6656])
    let conv = block + which + "_conv."
    base = try b.view(conv + "base_kernel", [2, 2, 6656])
    dynamic = try b.weights(conv + "kernel_projection", 1664, 6656)
  }
}

@available(macOS 26.0, *)
private struct DraftLayer {
  let q, k, v, o, gate, up, down: [View]
  let qnorm, knorm, cache: View
  let att, mlp: DraftStep
  init(_ i: Int, _ b: DraftBank, _ t: Transport) throws {
    let s = "layers.\(i)."
    let a = s + "self_attn."
    q = try b.weights(a + "q_proj", 4096, 6656)
    k = try b.weights(a + "k_proj", 1024, 6656)
    v = try b.weights(a + "v_proj", 1024, 6656)
    o = try b.weights(a + "o_proj", 6656, 4096)
    qnorm = try b.view(a + "q_norm.weight", [128])
    knorm = try b.view(a + "k_norm.weight", [128])
    gate = try b.weights(s + "mlp.gate_proj", 19968, 6656)
    up = try b.weights(s + "mlp.up_proj", 19968, 6656)
    down = try b.weights(s + "mlp.down_proj", 6656, 19968)
    att = try DraftStep(b, s, "attention", "input_layernorm")
    mlp = try DraftStep(b, s, "mlp", "post_attention_layernorm")
    cache = try t.allocate(2048 * 2048)
  }
}

@available(macOS 26.0, *)
public final class MuseDraft {
  private let target: DirectDecoder
  private let layers: [DraftLayer]
  private let fc, selector: [View]
  private let preNorm, finalNorm, pred, succ: View
  private let k, v, dyn, projected, top, stage, path: View
  private var offset = 0
  private(set) var reused = 0
  var source: [UInt32] = []
  var hints = 0
  var confirmed = 0
  var promptTile = 16
  var tiles = [Int]()
  static func tileSize(_ index: Int, _ end: Int, _ limit: Int) -> Int {
    let available = min(limit, end - index, index < 256 ? 256 - index : end - index)
    if available >= 64 { return 64 }
    if available >= 32 { return 32 }
    return min(16, end - index)
  }
  // Seven independent distributions. Allocate the seven available proposal
  // nodes by cumulative negative log probability, expanding parents first.
  var english = false
  var englishCalls = 0
  var scaleCalls = 0, layerCalls = 0
  var afterSecond = false
  var amplitude: Float = 1
  var rankMode = 0, newSelections = 0
  var trigger431 = 0, extra431 = 0, packed431 = 0, replay8 = 0, replay16 = 0
  var cost431 = 0.0, gap431 = Float(0), changed431 = false
  let cutoff431 = Float(0.002)

  var enabled397 = false
  var kept = [Int]()
  var adaptive = false
  private var extraFraction = 0.0
  private(set) var decisions = [Int]()
  func stageLanes(validate: Bool) throws {
    let t = target.transport
    try check(t.laneViews.isEmpty && t.laneMode == 0, "already staged")
    var jobs = [(Params, [View], View)]()
    var size = 0
    let begin = DispatchTime.now().uptimeNanoseconds
    func stage(_ src: [View], _ m: Int, _ k: Int, _ ffn: Bool = false) throws {
      try check(
        m % 32 == 0 && k % 256 == 0 && src.count == 3 && t.laneViews[src[0].address] == nil,
        "draft shape")
      let bytes = m * k / 16 * 9
      let view = try t.allocate(bytes / 4)
      size += bytes
      t.laneViews[src[0].address] = (view, ffn)
      jobs.append((Params(rows: UInt32(m), cols: UInt32(k), n: 1, base: 0), src, view))
    }
    for l in layers {
      try stage(l.q, 4096, 6656)
      try stage(l.k, 1024, 6656)
      try stage(l.v, 1024, 6656)
      try stage(l.o, 6656, 4096)
      try stage(l.gate, 19968, 6656, true)
      try stage(l.up, 19968, 6656, true)
      try stage(l.down, 6656, 19968, true)
      try stage(l.att.dynamic, 1664, 6656)
      try stage(l.mlp.dynamic, 1664, 6656)
    }
    try stage(fc, 6656, 33280)
    t.packedFC = t.laneViews.removeValue(forKey: fc[0].address)?.0
    try check(t.packedFC != nil && size == 1_499_996_160 && jobs.count == 46, "context coverage")
    let fail = try t.allocate(1)
    fail.buffer.contents().storeBytes(of: UInt32(0), as: UInt32.self)
    t.refreshResidency()
    try t.begin()
    for (p, src, view) in jobs {
      try t.run("draftPack", p, src + [view], Int(p.rows) * Int(p.cols) / 16)
    }
    try t.finish()
    let end = DispatchTime.now().uptimeNanoseconds
    if validate {
      try t.begin()
      for (p, src, view) in jobs {
        try t.run("draftUnpackCheck", p, src + [view, fail], Int(p.rows) * Int(p.cols) / 16)
      }
      try t.finish()
      try check(fail.buffer.contents().load(as: UInt32.self) == 0, "bad lane pack")
    }
    let stop = DispatchTime.now().uptimeNanoseconds
    museLogLine(
      "laneBytes=\(size) packMS=\(Double(end-begin)/1e6) validated=\(validate) checkMS=\(Double(stop-end)/1e6)"
    )
  }
  func selection(_ width: Int) -> Data {
    var data = Data(bytes: top.buffer.contents(), count: (width - 1) * 16 * 4)
    data.append(Data(bytes: edge.buffer.contents(), count: (width - 1) * 256 * 4))
    return data
  }

  private var englishIndex: View?
  private var englishRows = 0
  func prepareEnglish(_ tok: MuseTokenizer) throws -> [UInt32] {
    var include = [Bool](repeating: true, count: 202048)
    for i in 4096..<200000 {
      let bytes = try tok.visibleBytes(UInt32(i))
      include[i] =
        bytes.count == 1 || bytes.allSatisfy { $0 < 128 }
        || bytes.range(of: Data([0xe2, 0x80])) != nil
    }
    var pad = (1024 - include.filter { $0 }.count % 1024) % 1024
    for i in 0..<200000 where !include[i] && pad > 0 {
      include[i] = true
      pad -= 1
    }
    let ids = include.indices.filter { include[$0] }.map { UInt32($0) }
    try check(ids.count == 128000 && pad == 0, "map extent")
    let view = try target.transport.allocate(ids.count)
    ids.withUnsafeBytes {
      view.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
    }
    target.transport.refreshResidency()
    englishIndex = view
    englishRows = ids.count
    return ids
  }
  private func englishHead(_ p: Params, _ x: View) throws {
    guard let index = englishIndex else { throw Failure("map absent") }
    try check(
      (p.n == 7 || p.n == 15) && p.cols == 6656 && p.flags == 1 && englishRows % 1024 == 0,
      "list shape")
    let t = target.transport
    var m = p
    m.rows = UInt32(englishRows)
    m.window = UInt32(englishRows / 1024)
    try t.run(
      "mma_englishHead", m, [x] + target.head + [target.logits, index], englishRows / 8 * 32)
    let rows = Int(p.n)
    try check(rankMode == 0 || rankMode == 6, "rank mode")
    let second = View(buffer: stage.buffer, offset: stage.offset + rows * 250 * 16 * 8)
    try check(stage.buffer.length >= second.offset + rows * 8 * 16 * 8, "rank storage")
    try selectCandidates(t, rankMode, target.logits, index, stage, second, top, rows)
    if rankMode == 6 { newSelections += 1 }
    englishCalls += 1
  }

  var conditioned = false
  private let edge: View
  private func conditionalTree(_ anchor: UInt32, _ width: Int) throws -> [UInt32] {
    struct Child {
      let cost: Double
      let parent, index: Int
    }
    let table = top.buffer.contents().assumingMemoryBound(to: UInt32.self)
    let scores = edge.buffer.contents().assumingMemoryBound(to: Float.self)
    var ids = [anchor]
    var depth = [0]
    var rank = [0]
    var total = [0.0]
    parents = [-1]
    var heap = [Child]()
    heap.reserveCapacity((width - 1) * 4)
    for j in 0..<(width - 1) {
      let offset = depth[j] * 256 + 16 * rank[j]
      var topRanks = [Int]()
      for k in 0..<16 {
        let h = scores[offset + k]
        try check(h.isFinite && table[16 * depth[j] + k] < 202048, "conditional candidates")
        if let idx = topRanks.firstIndex(where: { h > scores[offset + $0] }) {
          topRanks.insert(k, at: idx)
          if topRanks.count > 4 { topRanks.removeLast() }
        } else if topRanks.count < 4 {
          topRanks.append(k)
        }
      }
      let peak = scores[offset + topRanks[0]]
      let delta = topRanks.map { 4 * Double(peak - scores[offset + $0]) }
      let norm = log(delta.reduce(0) { $0 + exp(-$1) })
      for (i, r) in topRanks.enumerated() {
        heap.append(Child(cost: total[j] + norm + delta[i], parent: j, index: r))
      }
      var best = 0
      for i in 1..<heap.count where heap[i].cost < heap[best].cost { best = i }
      let selected = heap.remove(at: best)
      let prev = selected.parent
      ids.append(table[16 * depth[prev] + selected.index])
      depth.append(depth[prev] + 1)
      rank.append(selected.index)
      total.append(selected.cost)
      parents.append(prev)
    }
    if width == 16 && adaptive {
      var first = 0.0
      var extra = 0.0
      for i in 0..<8 {
        first += exp(-total[i])
        extra += exp(-total[i + 8])
      }
      extraFraction = extra / first
    }
    if parents.indices.allSatisfy({ parents[$0] == $0 - 1 }) {
      parents.removeAll(keepingCapacity: true)
    }
    return ids
  }

  var useTree = false
  var branched = 0
  var diverted = 0
  private(set) var parents = [Int]()
  private func proposeTree(_ anchor: UInt32) throws -> [UInt32] {
    let table = top.buffer.contents().assumingMemoryBound(to: UInt32.self)
    let scores = target.logits.buffer.contents().assumingMemoryBound(to: Float.self)
    var costs = [Double]()
    var labels = [UInt32]()
    costs.reserveCapacity(28)
    labels.reserveCapacity(28)
    for i in 0..<7 {
      var sum = 0.0
      for r in 0..<4 {
        let id = table[4 * i + r]
        try check(id < 202048, "invalid top four")
        labels.append(id)
        let delta =
          4 * Double(scores[i * 202048 + Int(table[4 * i])] - scores[i * 202048 + Int(id)])
        try check(delta >= 0 && delta.isFinite, "invalid gap")
        costs.append(delta)
        sum += exp(-delta)
      }
      let norm = log(sum)
      for r in 0..<4 { costs[4 * i + r] += norm }
    }
    var ids = [anchor]
    parents = [-1]
    var depth = [0]
    var score = [0.0]
    var next = [0]
    for _ in 1..<8 {
      var best = Double.infinity
      var winner = 0
      for j in ids.indices where next[j] < 4 && depth[j] < 7 {
        let value = score[j] + costs[4 * depth[j] + next[j]]
        if value < best {
          best = value
          winner = j
        }
      }
      try check(best.isFinite, "no tree frontier")
      ids.append(labels[depth[winner] * 4 + next[winner]])
      next[winner] += 1
      next.append(0)
      score.append(best)
      depth.append(depth[winner] + 1)
      parents.append(winner)
    }
    if parents == [-1, 0, 1, 2, 3, 4, 5, 6] { parents.removeAll(keepingCapacity: true) }
    return ids
  }

  var gain = 100
  private var valid = true

  public init(target: DirectDecoder, assets: URL) throws {
    try check(
      target.weights.rotated && target.layers.count == 52 && target.position == 0
        && (2...512).contains(target.maxRows), "draft requires empty JANGH2 target")
    self.target = target
    let t = target.transport
    let b = try DraftBank(t, assets, modelDir: target.weights.root)
    layers = try (0..<5).map { try DraftLayer($0, b, t) }
    fc = try b.weights("fc", 6656, 5 * 6656)
    selector = try b.weights("candidate_selector.hidden_projection", 256, 6656)
    preNorm = try b.view("hidden_norm.weight", [6656])
    finalNorm = try b.view("norm.weight", [6656])
    pred = try b.view("candidate_selector.predecessor_codebook", [202048, 256])
    succ = try b.view("candidate_selector.successor_codebook", [202048, 256])
    let count = target.maxRows
    k = try t.allocate(count * 1024)
    v = try t.allocate(count * 1024)
    dyn = try t.allocate(count * 1664)
    projected = try t.allocate(count * 256)
    stage = try t.allocate(count * 3168)
    top = try t.allocate(count * 16)
    path = try t.allocate(count)
    edge = try t.allocate(15 * 256)
    t.refreshResidency()
    target.captureDraft = true
    target.fixedWideNorm = true
  }

  public func captureTarget(_ enabled: Bool) {
    target.captureDraft = enabled
    target.fixedWideNorm = true
  }

  var draftLayerCaches: [View] { layers.map { $0.cache } }
  var currentOffset: Int { offset }
  func restoreDiskOffset(_ pos: Int) {
    offset = pos
    prepared = nil
    valid = true
  }
  public func reset() {
    target.reset()
    offset = 0
    prepared = nil
  }

  private func linear(
    _ p: Params, _ w: [View], _ x: View, _ y: View, _ rows: Int, _ cols: Int = 6656
  ) throws {
    var m = p
    m.rows = UInt32(rows)
    m.cols = UInt32(cols)
    try target.transport.run("ad_dlinear", m, [x] + w + [y], rows * 32)
  }
  private func norm(_ p: Params, _ x: View, _ w: View, _ y: View) throws {
    var m = p
    m.flags = 3
    try target.transport.run("norm", m, [x, w, x, y], 32)
  }
  private func keys(_ p: Params, _ l: DraftLayer, _ x: View) throws {
    try linear(p, l.k, x, k, 1024)
    try linear(p, l.v, x, v, 1024)
    var m = p
    m.cols = 1024
    try target.transport.run("ad_drope", m, [k, l.knorm], 256)
  }
  // Only the committed prefix enters the drafter's context cache.
  var combineNext = false
  var pairedCalls = 0, decodeSubmits = 0
  private var prepared: (UInt32, Int)?
  private func appendNext(_ n: Int, _ sourceTaps: View, _ anchor: UInt32, _ width: Int) throws {
    let t = target.transport
    let s = target.scratch
    try check(
      english && conditioned && gain == 0 && useTree && (width == 8 || width == 16),
      "fused forecast")
    t.inContext = true
    defer { t.inContext = false }
    for start in stride(from: 0, to: n, by: 16) {
      let p = Params(n: UInt32(min(16, n - start)), base: UInt32(offset + start))
      let source = View(
        buffer: sourceTaps.buffer, offset: sourceTaps.offset + start * 33280 * 4)
      try linear(p, fc, source, s.u, 6656, 33280)
      try norm(p, s.u, preNorm, s.x)
      for l in layers {
        try keys(p, l, s.x)
        try t.run("ad_dcommit", p, [k, v, l.cache], 1024)
      }
    }
    t.inContext = false
    var p = Params(n: UInt32(width), base: UInt32(offset + n))
    let ids = s.ids.buffer.contents().assumingMemoryBound(to: UInt32.self)
    ids[0] = anchor
    for i in 1..<width { ids[i] = 201818 }
    try t.run("embed", p, [s.ids] + target.embed + [s.u], 6656)
    try t.run("norm", p, [s.u, preNorm, s.u, s.x], 32)
    if amplitude != 1 {
      var adjust = p
      adjust.flags = amplitude.bitPattern
      adjust.reserved = amplitude.bitPattern
      try t.run("draftScale", adjust, [s.x], 6656)
      scaleCalls += 1
    }
    func prepare(_ step: DraftStep, _ src: View) throws {
      try norm(p, src, step.norm, s.u)
      try linear(p, step.dynamic, s.u, dyn, 1664)
      var m = p
      m.flags = 0
      try t.run("ad_dconv", m, [s.u, step.base, dyn, src, s.a], 6656)
    }

    func combine(_ step: DraftStep, _ residual: View, _ out: View) throws {
      var m = p
      m.flags = 1
      try t.run("ad_dconv", m, [s.u, step.base, dyn, residual, out], 6656)
    }
    for (i, l) in layers.enumerated() {
      try prepare(l.att, s.x)
      try linear(p, l.q, s.a, s.q, 4096)
      p.cols = 4096
      try t.run("ad_drope", p, [s.q, l.qnorm], 1024)
      try keys(p, l, s.a)
      try t.run("ad_dattn", p, [s.q, k, v, l.cache, s.attn], 1024)
      try linear(p, l.o, s.attn, s.u, 6656, 4096)
      try combine(l.att, s.x, s.h)
      try prepare(l.mlp, s.h)
      try linear(p, l.gate, s.a, s.gate, 19968)
      try linear(p, l.up, s.a, s.up, 19968)
      try t.run("swiglu", p, [s.gate, s.up, s.act], 19968)
      try linear(p, l.down, s.act, s.u, 6656, 19968)
      try combine(l.mlp, s.h, s.x)
      if afterSecond && i == 1 {
        var a = p
        a.flags = Float(0.75).bitPattern
        a.reserved = a.flags
        try t.run("draftScale", a, [s.x], 6656)
        layerCalls += 1
      }
    }
    p.n = UInt32(width - 1)
    try norm(p, View(buffer: s.x.buffer, offset: 6656 * 4), finalNorm, s.u)
    try linear(p, selector, s.u, projected, 256)
    p.rows = 202048
    p.cols = 6656
    p.flags = 1
    if english {
      try englishHead(p, s.u)
    } else {
      try t.run("affine8", p, [s.u] + target.head + [target.logits], 202048 * 32)
      p.flags = 0
      try t.run("ad_dtop", p, [target.logits, top, stage], 198 * 32)
      p.flags = 1
      try t.run("ad_dtop", p, [target.logits, stage, top], 32)
    }
    p.n = 1
    p.reserved = anchor
    try t.run(
      "siblingScore", p, [target.logits, top, projected, pred, succ, edge], (width - 1) * 256 * 32
    )

  }
  public func ingest(_ n: Int) throws {
    try check(
      valid && n > 0 && n <= target.maxRows && offset + n == target.position, "draft position")
    valid = false
    let t = target.transport
    let s = target.scratch
    try t.begin()
    t.inContext = true
    defer { t.inContext = false }
    for start in stride(from: 0, to: n, by: 16) {
      let p = Params(n: UInt32(min(16, n - start)), base: UInt32(offset + start))
      let source = View(
        buffer: target.tapBuffer.buffer, offset: target.tapBuffer.offset + start * 33280 * 4)
      try linear(p, fc, source, s.u, 6656, 33280)
      try norm(p, s.u, preNorm, s.x)
      for l in layers {
        try keys(p, l, s.x)
        try t.run("ad_dcommit", p, [k, v, l.cache], 1024)
      }
    }
    try t.finish()
    offset += n
    valid = true
  }

  public func propose(anchor: UInt32, width: Int, capture: ((Int, Data) -> Void)? = nil) throws
    -> [UInt32]
  {
    try check(
      valid && target.position == offset && offset > 0 && anchor < 202048 && width >= 2
        && width <= min(target.maxRows, 16), "draft input")
    valid = false
    if let key = prepared {
      try check(key.0 == anchor && key.1 == width && capture == nil, "prepared forecast mismatch")
      prepared = nil
      let result = try conditionalTree(anchor, width)
      valid = true
      return result
    }
    let t = target.transport
    let s = target.scratch
    var p = Params(n: UInt32(width), base: UInt32(offset))
    let ids = s.ids.buffer.contents().assumingMemoryBound(to: UInt32.self)
    ids[0] = anchor
    for i in 1..<width { ids[i] = 201818 }
    try t.begin()
    try t.run("embed", p, [s.ids] + target.embed + [s.u], 6656)
    try t.run("norm", p, [s.u, preNorm, s.u, s.x], 32)
    if amplitude != 1 {
      var adjust = p
      adjust.flags = amplitude.bitPattern
      adjust.reserved = amplitude.bitPattern
      try t.run("draftScale", adjust, [s.x], 6656)
      scaleCalls += 1
    }
    func prepare(_ step: DraftStep, _ src: View) throws {
      try norm(p, src, step.norm, s.u)
      try linear(p, step.dynamic, s.u, dyn, 1664)
      var m = p
      m.flags = 0
      try t.run("ad_dconv", m, [s.u, step.base, dyn, src, s.a], 6656)
    }

    func combine(_ step: DraftStep, _ residual: View, _ out: View) throws {
      var m = p
      m.flags = 1
      try t.run("ad_dconv", m, [s.u, step.base, dyn, residual, out], 6656)
    }
    for (i, l) in layers.enumerated() {
      try prepare(l.att, s.x)
      try linear(p, l.q, s.a, s.q, 4096)
      p.cols = 4096
      try t.run("ad_drope", p, [s.q, l.qnorm], 1024)
      try keys(p, l, s.a)
      try t.run("ad_dattn", p, [s.q, k, v, l.cache, s.attn], 1024)
      try linear(p, l.o, s.attn, s.u, 6656, 4096)
      try combine(l.att, s.x, s.h)
      try prepare(l.mlp, s.h)
      try linear(p, l.gate, s.a, s.gate, 19968)
      try linear(p, l.up, s.a, s.up, 19968)
      try t.run("swiglu", p, [s.gate, s.up, s.act], 19968)
      try linear(p, l.down, s.act, s.u, 6656, 19968)
      try combine(l.mlp, s.h, s.x)
      if afterSecond && i == 1 {
        var a = p
        a.flags = Float(0.75).bitPattern
        a.reserved = a.flags
        try t.run("draftScale", a, [s.x], 6656)
        layerCalls += 1
      }
      if let capture {
        try t.finish()
        capture(i, Data(bytes: s.x.buffer.contents(), count: width * 6656 * 4))
        try t.begin()
      }
    }
    p.n = UInt32(width - 1)
    try norm(p, View(buffer: s.x.buffer, offset: 6656 * 4), finalNorm, s.u)
    let result: [UInt32]
    if conditioned && useTree && gain == 0 && (width == 8 || width == 16) && offset >= 32 {
      try linear(p, selector, s.u, projected, 256)
      p.rows = 202048
      p.cols = 6656
      p.flags = 1
      if english {
        try englishHead(p, s.u)
      } else {
        try t.run("affine8", p, [s.u] + target.head + [target.logits], 202048 * 32)
        p.flags = 0
        try t.run("ad_dtop", p, [target.logits, top, stage], 198 * 32)
        p.flags = 1
        try t.run("ad_dtop", p, [target.logits, stage, top], 32)
      }
      p.n = 1
      p.reserved = anchor
      try t.run(
        "siblingScore", p, [target.logits, top, projected, pred, succ, edge], (width - 1) * 256 * 32
      )
      try t.finish()
      result = try conditionalTree(anchor, width)
    } else if useTree && gain == 0 && width == 8 && offset >= 32 {
      p.rows = 202048
      p.cols = 6656
      p.flags = 1
      try t.run("affine8", p, [s.u] + target.head + [target.logits], 202048 * 32)
      p.flags = 0
      try t.run("treeTop4", p, [target.logits, top, stage], 198 * 32)
      p.flags = 1
      try t.run("treeTop4", p, [target.logits, stage, top], 32)
      try t.finish()
      result = try proposeTree(anchor)
    } else if gain == 0 {
      // Select each position from the full draft vocabulary. Only the target can commit.
      p.rows = 202048
      p.cols = 6656
      p.flags = 1
      try t.run("affine8", p, [s.u] + target.head + [target.logits], 202048 * 32)
      try t.run("pick", p, [target.logits, target.strips], 198 * 32)
      try t.run("winner", p, [target.logits, target.strips, target.chosen], 32)
      try t.finish()
      let idsOut = target.chosen.buffer.contents().assumingMemoryBound(to: UInt32.self)
      result = [anchor] + Array(UnsafeBufferPointer(start: idsOut, count: width - 1))

    } else {
      try linear(p, selector, s.u, projected, 256)
      p.rows = 202048
      p.cols = 6656
      p.flags = 1
      try t.run("affine8", p, [s.u] + target.head + [target.logits], 202048 * 32)
      p.flags = 0
      try t.run("ad_dtop", p, [target.logits, top, stage], 198 * 32)
      p.flags = 1
      try t.run("ad_dtop", p, [target.logits, stage, top], 32)
      p.rows = p.n
      p.n = 1
      p.reserved = anchor
      try t.run(
        gain == 25 ? "quarterMarkov" : "ad_dmarkov", p,
        [target.logits, top, projected, pred, succ, path], 32)
      try t.finish()
      result = Array(
        UnsafeBufferPointer(
          start: path.buffer.contents().assumingMemoryBound(to: UInt32.self), count: width))

    }
    try check(result.first == anchor && result.allSatisfy { $0 < 202048 }, "invalid draft")
    valid = true
    return result
  }
}

public struct DraftReport: Codable {
  public let tokens: Int
  public let wallMS, firstTokenMS: Double
  public let firstVisibleMS: Double?
  public let draftMS, verifyMS, commitMS, ingestMS: Double
  public let rounds, accepted, drafted: Int
  public let stop, answer: String
  public let widths: [Int]
}

@available(macOS 26.0, *)
extension MuseDraft {
  // Emit only the target's greedy choices, including the mismatch correction.
  public func generate(
    tokens: [UInt32], width: Int, maxNew: Int, tokenizer: MuseTokenizer,
    cached: Bool = false, visible: ((Data) -> Void)? = nil,
    onToken: ((UInt32) -> Void)? = nil, shouldStop: (() -> Bool)? = nil
  ) throws -> DraftReport {
    try check(
      valid && !tokens.isEmpty && maxNew > 0 && width >= 2 && width <= min(16, target.maxRows)
        && tokens.count + maxNew <= target.limit && target.fastGreedy, "limits or schedule")
    try check(
      [16, 32, 64].contains(promptTile) && target.maxRows >= promptTile,
      "isolated width runner")
    let start = DispatchTime.now().uptimeNanoseconds
    if cached {
      reused = try target.startJoint(tokens, ingested: offset)
      offset = reused
    } else {
      reset()
      reused = 0
    }
    func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6 }
    englishCalls = 0
    newSelections = 0
    scaleCalls = 0
    layerCalls = 0
    kept = []
    decisions.removeAll(keepingCapacity: true)
    branched = 0
    diverted = 0
    hints = 0
    confirmed = 0
    let sourceIndex = SourceIndex(source)
    var emitted = [UInt32]()
    var cooldown = 0
    var anchor: UInt32 = 0
    var ingest = 0.0
    var proposal = 0.0
    var verify = 0.0
    var commit = 0.0
    var parser = RecipientParser()
    var firstVisible: Double?
    var count = 0
    var accepted = 0
    var drafted = 0
    var stop = "length"
    var widths = [Int]()
    try check(tokens.count + maxNew <= target.limit, "draft target limit")
    var committed = tokens
    trigger431 = 0
    extra431 = 0
    packed431 = 0
    replay8 = 0
    replay16 = 0
    cost431 = 0
    gap431 = 0
    changed431 = false
    var history431 = [UInt32]()
    func emit(_ id: UInt32) throws -> Bool {
      if enabled397 { history431.append(id) }
      count += 1
      if !source.isEmpty { emitted.append(id) }
      onToken?(id)
      if id == 200001 || id == 200008 {
        stop = "eos"
        return true
      }
      if let visible {
        let before = parser.visible.count
        try parser.consume(id, decode: tokenizer.decode)
        if parser.visible.count > before { visible(try tokenizer.visibleBytes(id)) }
        if firstVisible == nil && !parser.visible.isEmpty { firstVisible = ms() }
      }
      if shouldStop?() == true { stop = "aborted"; return true }
      return count >= maxNew
    }
    tiles.removeAll(keepingCapacity: true)
    var index = reused
    while index < tokens.count {
      let end = index + Self.tileSize(index, tokens.count, promptTile)
      tiles.append(end - index)
      defer { index = end }
      let chunk = Array(tokens[index..<end])
      if let token = try target.greedyStep(chunk, final: end == tokens.count) { anchor = token }
      let t = ms()
      try self.ingest(chunk.count)
      ingest += ms() - t
    }
    target.transport.scaled426 = true
    defer { target.transport.scaled426 = false }
    target.transport.tick397 = enabled397
    defer { target.transport.tick397 = false }
    pairedCalls = 0
    let submitted = target.transport.submissions
    try check(prepared == nil, "no old forecast")
    let first = ms()
    var done = try emit(anchor)
    while !done {
      var w = min(width, maxNew - count)
      if w == 1 {
        let t = ms()
        guard let last = try target.greedyStep([anchor], final: true) else {
          throw Failure("AR tail")
        }
        verify += ms() - t
        try self.ingest(1)
        committed.append(anchor)
        done = try emit(last)
        break
      }
      let p = ms()
      let hint = cooldown == 0 && maxNew - count >= 16 ? sourceIndex.continuation(emitted, 15) : nil
      parents.removeAll(keepingCapacity: true)
      let candidate: [UInt32]
      if let hint {
        candidate = [anchor] + hint
        w = candidate.count
        hints += 1
      } else {
        if adaptive && english && conditioned && w == 8 && source.isEmpty && (kept.last ?? 0) >= 8
          && maxNew - count >= 16 && offset >= 32
        {
          extraFraction = 0
          let wide = try propose(anchor: anchor, width: 16)
          try check(wide.count == 16 && extraFraction.isFinite, "wide proposal")
          if extraFraction >= 0.75 {
            w = 16
            candidate = wide
            decisions.append(2)
          } else {
            // The best-first frontier emits parents before children. Restrict to
            // the existing leading nodes without changing their physical indices.
            candidate = Array(wide.prefix(8))
            if !parents.isEmpty {
              parents = Array(parents.prefix(8))
              if parents.indices.allSatisfy({ parents[$0] == $0 - 1 }) { parents = [] }
            }
            decisions.append(1)
          }
        } else {
          candidate = try propose(anchor: anchor, width: w)
          decisions.append(0)
        }
        cooldown = max(0, cooldown - 1)
      }
      proposal += ms() - p
      drafted += w - 1
      widths.append(w)
      let v = ms()
      let branching = !parents.isEmpty
      if branching {
        try target.stageTree(parents)
        branched += 1
      }
      var truth = try diagnosticVerify(target, candidate, widths.count)
      if target.transport.tick397 {
        let info = target.chosen.buffer.contents().assumingMemoryBound(to: UInt32.self)
        var node = 0
        while true {
          let gap = Float(bitPattern: info[2 * w + node])
          try check(gap.isFinite && gap >= 0, "candidate confidence")
          if gap < cutoff431 {
            // Before any token from this block has reached the consumer.
            trigger431 = count
            gap431 = gap
            let startRecovery = ms()
            let before = target.position
            try target.resolveBlock(0)
            target.transport.tick397 = false
            if reused == 0 && before < 2048 && before == tokens.count + history431.count - 1 && before == offset {
              target.rewindForProbe(tokens.count)
              offset = tokens.count
              var j = 0
              while j + 1 < history431.count {
                let n = min(16, history431.count - 1 - j)
                let b = n <= 8 ? 8 : 16
                let input = Array(history431[j..<(j + n)]) + Array(repeating: UInt32(0), count: b - n)
                let out = try diagnosticVerify(target, input, widths.count)
                try check(
                  out.prefix(n).elementsEqual(history431[(j + 1)...(j + n)]), "past token mismatch")
                try target.resolveBlock(n)
                try self.ingest(n)
                if n == 8 { replay8 += 1 }
                if n == 16 { replay16 += 1 }
                extra431 += 1
                j += n
              }
              try check(target.position == before && offset == before, "restored prefix")
            }
            if branching { try target.stageTree(parents) }
            let fresh = try diagnosticVerify(target, candidate, widths.count)
            changed431 = fresh[node] != truth[node]
            truth = fresh
            extra431 += 1
            cost431 = ms() - startRecovery
            break
          }
          let next = truth[node]
          if next == 200001 || next == 200008 { break }
          if branching {
            guard
              let child = ((node + 1)..<w).first(where: {
                parents[$0] == node && candidate[$0] == next
              })
            else { break }
            node = child
          } else {
            guard node + 1 < w && candidate[node + 1] == next else { break }
            node += 1
          }
        }
        packed431 += 1
      }

      verify += ms() - v
      var keep = 0
      var path = [Int]()
      var row = 0
      while true {
        keep += 1
        if branching { path.append(row) }
        anchor = truth[row]
        let next: Int?
        if branching {
          next = ((row + 1)..<w).first { parents[$0] == row && candidate[$0] == anchor }
        } else {
          next = row + 1 < w && candidate[row + 1] == anchor ? row + 1 : nil
        }
        if next != nil { accepted += 1 }
        done = try emit(anchor)
        guard !done, let child = next else { break }
        row = child
      }
      if branching && path.last != keep - 1 { diverted += 1 }
      if hint != nil {
        confirmed += keep
        if keep < 5 { cooldown = 1 }
      }
      if branching {
        for r in path { committed.append(candidate[r]) }
      } else {
        committed.append(contentsOf: candidate[0..<keep])
      }
      let c = ms()
      kept.append(keep)
      let remain = maxNew - count
      if combineNext && !done && source.isEmpty && adaptive && english && useTree && conditioned
        && gain == 0 && width == 8 && remain >= 8 && offset + keep >= 32
      {
        try check(
          valid && prepared == nil && target.position == offset && keep <= 16, "combined state")
        let nextWidth = keep >= 8 && remain >= 16 ? 16 : 8
        valid = false
        try target.resolveThen(keep, path: path) { taps in
          try self.appendNext(keep, taps, anchor, nextWidth)
        }
        offset += keep
        try check(target.position == offset, "published position")
        prepared = (anchor, nextWidth)
        pairedCalls += 1
        valid = true
        // Charge this whole call to the non-verification total. Never
        // interpret component time as isolated proposal or commit speed.
        proposal += ms() - c
      } else {
        try target.resolveBlock(keep, path: path)
        commit += ms() - c
        let t = ms()
        try self.ingest(keep)
        ingest += ms() - t
      }
    }
    try check(prepared == nil, "unused prediction")
    decodeSubmits = target.transport.submissions - submitted

    if committed.count == target.position && offset == target.position {
      target.remember(committed, batch: target.maxRows)
    }
    return DraftReport(
      tokens: count, wallMS: ms(), firstTokenMS: first, firstVisibleMS: firstVisible,
      draftMS: proposal, verifyMS: verify, commitMS: commit, ingestMS: ingest,
      rounds: widths.count, accepted: accepted, drafted: drafted, stop: stop,
      answer: try tokenizer.decode(parser.visible[...]), widths: widths)
  }
}

// Proposals are hints only. Never commit any hint without a full target evaluation.
struct SourceIndex {
  let source: [UInt32]
  private var ends = [UInt64: [Int]]()
  static func key(_ a: UInt32, _ b: UInt32) -> UInt64 { (UInt64(a) << 32) | UInt64(b) }
  init(_ ids: [UInt32]) {
    source = ids
    if ids.count > 4 {
      for end in 4..<ids.count {
        ends[Self.key(ids[end - 2], ids[end - 1]), default: []].append(end)
      }
    }
  }
  func continuation(_ seen: [UInt32], _ limit: Int) -> [UInt32]? {
    let n = seen.count
    guard n >= 4, limit >= 8, let offsets = ends[Self.key(seen[n - 2], seen[n - 1])] else {
      return nil
    }
    var best = 3
    var choice: Int?
    for end in offsets.reversed() {
      guard end + limit <= source.count else { continue }
      var shared = 2
      while shared < min(16, min(n, end)) && seen[n - shared - 1] == source[end - shared - 1] {
        shared += 1
      }
      if shared > best {
        best = shared
        choice = end
      }
      if best == 16 { break }
    }
    guard let j = choice else { return nil }
    let result = Array(source[j..<(j + limit)])
    return result.allSatisfy { $0 < 200000 } ? result : nil
  }
}

// Scores are bounded by the draft softcap. The 128k source map is strictly ascending.
@available(macOS 26.0, *)
func selectCandidates(
  _ t: Transport, _ mode: Int, _ scores: View, _ index: View,
  _ stage: View, _ second: View, _ out: View, _ rows: Int
) throws {
  var p = Params(rows: 128000, n: UInt32(rows), base: 0, window: 125)
  if mode == 0 {
    try t.run("englishTop", p, [scores, index, stage], 125 * 32)
    p.flags = 1
    try t.run("englishTop", p, [scores, stage, out], 32)
    return
  }
  let chunk = [128, 256, 512][(mode - 1) / 2]
  let stripes = 128000 / chunk
  let lists = (stripes + 31) / 32
  try check(
    lists <= 32 && stage.buffer.length - stage.offset >= stripes * rows * 16 * 8
      && second.buffer.length - second.offset >= lists * rows * 16 * 8, "selector scratch")
  let suffix = String((mode - 1) % 2)
  p.window = UInt32(stripes)
  try t.run("rank" + String(chunk), p, [scores, index, stage], stripes * 32)
  try t.run("rankMerge" + suffix, p, [stage, second], lists * 32)
  p.window = UInt32(lists)
  try t.run("rankLast" + suffix, p, [second, out], 32)
}
