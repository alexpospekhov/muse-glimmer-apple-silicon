import Foundation
import Metal

@available(macOS 26.0, *)
struct Layer {
  let local: Bool
  var capacity: Int
  let norms: [View]
  let q, k, v, g, o, gate, up, down: [View]
  var kv: View

  init(_ i: Int, _ w: Weights, _ t: Transport, _ limit: Int, initialGlobalCapacity: Int) throws {
    let path = "model.layers.\(i)."
    let a = path + "self_attn."
    local = i % 4 != 3
    capacity = local ? min(limit, 2048) : min(limit, initialGlobalCapacity)
    norms = try ["input", "post_attention", "pre_feedforward", "post_feedforward"].map {
      try w.view(path + $0 + "_layernorm.weight", [6656])
    }
    q = try w.affine(a + "q_proj", 4096, 6656)
    k = try w.affine(a + "k_proj", 256, 6656)
    v = try w.affine(a + "v_proj", 256, 6656)
    g = try w.affine(a + "gate_proj", 4096, 6656)
    o = try w.affine(a + "o_proj", 6656, 4096)
    gate = try w.h2(path + "mlp.gate_proj", 19968, 6656)
    up = try w.h2(path + "mlp.up_proj", 19968, 6656)
    down = try w.h2(path + "mlp.down_proj", 6656, 19968)
    kv = try t.allocate(capacity * 512)
  }
}

@available(macOS 26.0, *)
struct Scratch {
  let ids, x, u, a, h, q, k, v, g, attn, rot, gate, up, act, rotDown: View
  init(_ t: Transport, _ count: Int) throws {
    ids = try t.allocate(count)
    x = try t.allocate(count * 6656)
    u = try t.allocate(count * 6656)
    a = try t.allocate(count * 6656)
    h = try t.allocate(count * 6656)
    q = try t.allocate(count * 4096)
    k = try t.allocate(count * 256)
    v = try t.allocate(count * 256)
    g = try t.allocate(count * 4096)
    attn = try t.allocate(count * 4096)
    rot = try t.allocate(count * 6656)
    gate = try t.allocate(count * 19968)
    up = try t.allocate(count * 19968)
    act = try t.allocate(count * 19968)
    rotDown = try t.allocate(count * 19968)
  }
}

@available(macOS 26.0, *)
public final class DirectDecoder {
  let transport: Transport
  let weights: Weights
  var layers: [Layer]
  let scratch: Scratch
  let embed: [View]
  let head: [View]
  let norm: View
  let logits: View
  var tapBuffer: View
  private let treeRoute: View
  private var spareTap: View
  private var treeParents = [Int]()
  func stageTree(_ parents: [Int]) throws {
    let count = parents.count
    try check(
      (count == 8 || count == 16) && count <= maxRows && parents[0] == (-1) && position >= 32
        && pending == 0 && !transaction && treeParents.isEmpty, "tree stage")
    var routes = [SIMD4<UInt32>](repeating: .zero, count: count)
    for i in 1..<count {
      let j = parents[i]
      try check(j >= 0 && j < i, "parent order")
      var entry = routes[j]
      let depth = Int(entry.x) + 1
      entry.x = UInt32(depth)
      entry[1 + depth / 8] |= UInt32(i) << (4 * (depth % 8))
      routes[i] = entry
    }
    routes.withUnsafeBytes {
      treeRoute.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
    }
    treeParents = parents
  }
  var captureDraft = false
  private let staged: [View]
  func snapshot(_ n: Int) -> Data {
    var data = Data()
    for v in staged { data.append(Data(bytes: v.buffer.contents(), count: n * 512 * 4)) }
    return data
  }
  private var transaction = false
  private var pending = 0
  let strips, chosen: View
  var adaptiveRows = false
  var splitAttention = false
  var fastLayout = ""
  var fixedWideNorm = false
  var fastGreedy = false
  public var metaWeightOnly = false
  private var needsHead = true
  private var pickOnly = false
  let maxRows, limit, initialGlobalCapacity: Int
  public private(set) var globalCapacity: Int
  public private(set) var position = 0
  var cachedCommittedTokens: [UInt32] { cachedPrompt }
  func restoreDiskState(position pos: Int, committed: [UInt32]) {
    treeParents = []
    pending = 0
    failed = false
    position = pos
    cachedPrompt = committed
    cachedBatch = maxRows
    cachedWeightMode = metaWeightOnly
    cachedNorm = fixedWideNorm
  }
  var layersPerPass = 4
  var lastOnly = false
  private var failed = false
  private var cachedPrompt: [UInt32] = []
  private var cachedBatch = 0
  private var cachedWeightMode = false
  private var cachedNorm = false

  public init(
    assets: URL, model: URL = modelFolder, depth: Int, maxRows: Int, limit: Int,
    variants: URL? = nil, packedQ8Dir: URL? = nil, zipBaseDir: URL? = nil
  ) throws {
    try check(
      (1...52).contains(depth) && (1...512).contains(maxRows)
        && (maxRows...1_048_576).contains(limit), "unsupported dimensions")
    let t = try Transport(assets.appending(path: "Muse.metallib"), variants: variants)
    let w = try Weights(
      t, assets: assets, model: model,
      fractional: model.standardizedFileURL.path == fractionalFolder.standardizedFileURL.path,
      packedQ8Dir: packedQ8Dir,
      zipBaseDir: zipBaseDir)
    self.maxRows = maxRows
    self.limit = limit
    let envInit = ProcessInfo.processInfo.environment["MUSE_CONTEXT_INIT"].flatMap(Int.init)
    let minInit = max(4096, maxRows)
    let rawInit = max(minInit, min(limit, envInit ?? 32_768))
    var initPow2 = minInit
    while initPow2 * 2 <= rawInit { initPow2 *= 2 }
    let initCap = min(limit, initPow2)
    self.initialGlobalCapacity = initCap
    self.globalCapacity = initCap
    transport = t
    weights = w
    scratch = try Scratch(t, maxRows)
    layers = try (0..<depth).map {
      try Layer($0, w, t, limit, initialGlobalCapacity: initCap)
    }
    embed = try w.affine("model.embed_tokens", 202048, 6656)
    head = depth == 52 ? try w.affine("lm_head", 202048, 6656) : []
    norm = depth == 52 ? try w.view("model.norm.weight", [6656]) : scratch.x
    logits = try t.allocate(depth == 52 ? maxRows * 202048 : 1)
    strips = try t.allocate(198 * maxRows)
    chosen = try t.allocate(3 * maxRows)
    staged = try (0..<depth).map { _ in try t.allocate(512 * maxRows) }
    tapBuffer = try t.allocate(5 * 6656 * maxRows)
    spareTap = try t.allocate(5 * 6656 * maxRows)
    treeRoute = try t.allocate(64)
    t.seal()
  }

  public static func nextGlobalCapacity(current: Int, needed: Int, limit: Int) -> Int {
    guard needed > current else { return current }
    var cap = max(4096, current)
    while cap < needed && cap < limit {
      cap = min(limit, cap * 2)
    }
    return min(limit, max(cap, needed))
  }

  /// Dynamically grows the 13 global NoPE layers (`32K → 64K → 128K → 256K → 512K`)
  /// atomically via Metal 4 residency swap, preserving linear KV slots `0..<position`.
  public func ensureGlobalCapacity(_ needed: Int) throws {
    try check(needed <= limit, "context exceeds limit (\(needed) > \(limit))")
    guard needed > globalCapacity else { return }
    try check(transport.isIdle, "cannot grow KV cache while GPU command is in flight")
    let newCap = Self.nextGlobalCapacity(current: globalCapacity, needed: needed, limit: limit)
    let globalIndices = layers.indices.filter { !layers[$0].local }
    var newBuffers: [MTLBuffer] = []
    newBuffers.reserveCapacity(globalIndices.count)
    for _ in globalIndices {
      newBuffers.append(try transport.allocateUnregistered(newCap * 512))
    }
    let copyBytes = min(position, globalCapacity) * 2048
    var oldBuffers: [MTLBuffer] = []
    oldBuffers.reserveCapacity(globalIndices.count)
    for (idx, layerIdx) in globalIndices.enumerated() {
      let oldBuf = layers[layerIdx].kv.buffer
      let newBuf = newBuffers[idx]
      if copyBytes > 0 {
        newBuf.contents().copyMemory(from: oldBuf.contents(), byteCount: copyBytes)
      }
      oldBuffers.append(oldBuf)
    }
    transport.swapAllocations(removing: oldBuffers, adding: newBuffers)
    for (idx, layerIdx) in globalIndices.enumerated() {
      layers[layerIdx].kv = View(buffer: newBuffers[idx])
      layers[layerIdx].capacity = newCap
    }
    globalCapacity = newCap
  }

  private func shrinkGlobalCapacityIfOversized() {
    guard position == 0, globalCapacity > initialGlobalCapacity, transport.isIdle else { return }
    let targetCap = initialGlobalCapacity
    let globalIndices = layers.indices.filter { !layers[$0].local }
    var newBuffers: [MTLBuffer] = []
    newBuffers.reserveCapacity(globalIndices.count)
    for _ in globalIndices {
      guard let buf = try? transport.allocateUnregistered(targetCap * 512) else { return }
      newBuffers.append(buf)
    }
    let oldBuffers = globalIndices.map { layers[$0].kv.buffer }
    transport.swapAllocations(removing: oldBuffers, adding: newBuffers)
    for (idx, layerIdx) in globalIndices.enumerated() {
      layers[layerIdx].kv = View(buffer: newBuffers[idx])
      layers[layerIdx].capacity = targetCap
    }
    globalCapacity = targetCap
  }

  public func reset() {
    treeParents = []
    position = 0
    pending = 0
    failed = false
    cachedPrompt.removeAll(keepingCapacity: true)
    shrinkGlobalCapacityIfOversized()
  }
  // Reuse only untouched full tiles within this decoder instance. No disk or cross-user state.
  static func reusablePrefix(_ old: [UInt32], _ new: [UInt32], batch: Int, position: Int) -> Int {
    guard batch > 0 && position >= old.count && !new.isEmpty else { return 0 }
    let common = zip(old, new).prefix(while: { $0.0 == $0.1 }).count
    let limit = min(common, new.count - 1)
    if position <= 2048 {
      return limit
    }
    return limit >= position ? position : 0
  }
  // Exact cross-turn KV prefix reuse across both target (local 2048 ring + global 16K) and draft (2048 ring).
  var reuseCeiling = Int.max
  func startJoint(_ ids: [UInt32], ingested: Int) throws -> Int {
    try check(
      !failed && !transaction && pending == 0 && captureDraft && fixedWideNorm, "joint state")
    let ready =
      cachedBatch == maxRows && cachedNorm && ingested >= cachedPrompt.count && ingested <= position
      && (position <= 2048 || ingested == position) && cachedWeightMode == metaWeightOnly
    let n = ready ? Self.reusablePrefix(cachedPrompt, ids, batch: 16, position: position) : 0
    cachedPrompt = []
    position = min(n, reuseCeiling)
    return position
  }
  func startRequest(_ tokens: [UInt32], batch: Int) throws -> Int {
    try check(!failed && !transaction && pending == 0 && !captureDraft, "invalid prefix state")
    let valid =
      cachedBatch == batch && cachedWeightMode == metaWeightOnly && cachedNorm == fixedWideNorm
    let skip =
      valid ? Self.reusablePrefix(cachedPrompt, tokens, batch: batch, position: position) : 0
    position = skip
    cachedPrompt = []
    return skip
  }
  func remember(_ prompt: [UInt32], batch: Int) {
    if position < prompt.count || failed || pending > 0 {
      cachedPrompt = []
      return
    }
    cachedPrompt = prompt
    cachedBatch = batch
    cachedWeightMode = metaWeightOnly
    cachedNorm = fixedWideNorm
  }
  public func verifyBlock(_ tokens: [UInt32]) throws -> [UInt32] {
    try check(
      !transaction && pending == 0 && !head.isEmpty && tokens.count <= 16, "invalid draft state")
    try check(
      treeParents.isEmpty
        || (tokens.count == treeParents.count && transport.parts == 8 && captureDraft),
      "tree config")
    transaction = true
    pickOnly = true
    defer {
      transaction = false
      pickOnly = false
    }
    _ = try forward(tokens)
    let values = chosen.buffer.contents().assumingMemoryBound(to: UInt32.self)
    let result = Array(UnsafeBufferPointer(start: values, count: tokens.count))
    if !result.allSatisfy({ $0 < 202048 }) {
      failed = true
      throw Failure("invalid verifier output")
    }
    return result
  }

  public func resolveBlock(_ accepted: Int, path: [Int] = []) throws {
    try resolveThen(accepted, path: path) { _ in }
  }
  // This closure is encoding-only. Neither cache position is published until
  // the command has completed successfully. Gathered taps may still be pending.
  func resolveThen(_ accepted: Int, path: [Int], follow: (View) throws -> Void) throws {
    let tree = !treeParents.isEmpty
    try check(tree ? path.count == accepted : path.isEmpty, "path count")
    var packed = SIMD2<UInt32>.zero
    for (j, row) in path.enumerated() {
      try check(
        row >= 0 && row < treeParents.count && treeParents[row] == (j == 0 ? -1 : path[j - 1]),
        "nonancestor")
      packed[j / 8] |= UInt32(row) << (4 * (j % 8))
    }
    try check(!failed && pending > 0 && accepted >= 0 && accepted <= pending, "invalid commit")
    if accepted > 0 {
      failed = true
      try transport.begin()
      for (i, l) in layers.enumerated() {
        let p = Params(
          n: UInt32(accepted), base: UInt32(position), capacity: UInt32(l.capacity),
          flags: packed.y, reserved: packed.x)
        try transport.run(
          tree ? "branchAccept" : "accept", p, [staged[i], l.kv], 128, sibling: i > 0)
      }
      if tree {
        try transport.run(
          "branchTaps", Params(n: UInt32(accepted), base: 0, flags: packed.y, reserved: packed.x),
          [tapBuffer, spareTap], 8320)
      }
      try follow(tree ? spareTap : tapBuffer)
      try transport.finish()
      if tree { swap(&tapBuffer, &spareTap) }
      failed = false
      position += accepted
    }
    treeParents = []
    pending = 0
  }
  public func configureResearch(_ policy: String) throws {
    cachedPrompt = []
    let layout = ["table", "zip", "mma", "matrix", "part"].contains(policy)
    try check(
      weights.rotated || !(layout || ["paired", "joint", "q8", "split"].contains(policy)),
      "JANG-only policy")
    if policy == "zip" { try weights.loadZip() }
    if ["mma", "matrix", "part"].contains(policy) { try weights.loadZip(mma: true) }
    transport.partition = policy == "part"
    transport.matrixQ8 = policy == "matrix" || transport.partition
    fastLayout = transport.matrixQ8 ? "mma" : (layout ? policy : "")
    try check(
      [
        "base", "tile", "norm", "schedule", "last", "adaptive", "greedy", "paired", "q8",
        "parallel", "joint", "split", "table", "zip", "mma", "matrix", "part",
      ].contains(policy),
      "unknown schedule")
    transport.q2Tile = policy != "base"
    transport.wideNorm = ["norm", "schedule", "last"].contains(policy)
    splitAttention = policy == "split" || layout
    adaptiveRows =
      splitAttention
      || ["adaptive", "greedy", "paired", "q8", "parallel", "joint"].contains(policy)
    transport.paired = splitAttention || ["paired", "joint"].contains(policy)
    transport.q8Tile = ["q8", "joint"].contains(policy)
    transport.parallelSiblings = ["parallel", "joint", "mma", "matrix", "part"].contains(policy)
    layersPerPass = ["schedule", "last"].contains(policy) ? 52 : 4
    lastOnly = policy == "last" || adaptiveRows
    fastGreedy = adaptiveRows && policy != "adaptive"
  }

  var packedPrefill = false
  func greedyStep(_ tokens: [UInt32], final: Bool) throws -> UInt32? {
    let t = transport
    let enable =
      packedPrefill && t.unified && t.layout == 1 && t.splitMode == 5 && t.flow == 1
      && t.joinMode == 5 && !transaction && [8, 16, 32, 64].contains(tokens.count)
    let old = t.fusion
    let variant = t.variant
    if tokens.count > 16 {
      try check(enable && (position >= 256 || position + tokens.count <= 256), "prefill boundary")
    }
    if enable {
      try check(!old && t.parts == 0 && t.k4 && t.prefillHeads == 2, "unsafe prefill state")
      t.fusion = true
      t.variant = tokens.count == 8 ? 11 : 1
    }
    defer {
      t.fusion = old
      t.variant = variant
    }
    try check(fastGreedy && !head.isEmpty && lastOnly, "greedy only on full depth")
    needsHead = final
    pickOnly = final
    defer {
      needsHead = true
      pickOnly = false
    }
    _ = try forward(tokens)
    if !final { return nil }
    let id = chosen.buffer.contents().load(as: UInt32.self)
    try check(id < 202048, "nonfinite token score")
    return id
  }
  func rewindForProbe(_ value: Int) {
    precondition(value >= 0 && value <= position && position <= 2048)
    position = value
  }

  public func forward(_ tokens: [UInt32], capture: ((String, Data) -> Void)? = nil) throws
    -> [Float]
  {
    try check(
      !tokens.isEmpty && tokens.count <= maxRows && position + tokens.count <= limit
        && tokens.allSatisfy { $0 < 202048 }, "token count, vocabulary or context")
    try ensureGlobalCapacity(position + tokens.count)
    let s = scratch
    let t = transport
    let tree = !treeParents.isEmpty
    try check(!tree || transaction, "tree requires staging")
    if adaptiveRows {
      t.wideNorm = fixedWideNorm || tokens.count == 1 || !fastLayout.isEmpty
      layersPerPass = tokens.count == 1 || !fastLayout.isEmpty ? 52 : 4
    }
    try check(!failed && layersPerPass > 0 && pending == 0, "invalid or failed session")
    failed = true
    var p = Params(n: UInt32(tokens.count), base: UInt32(position))
    func project(
      _ x: View, _ y: View, _ w: [View], _ rows: Int, _ cols: Int,
      q2: Bool = false, tail: Bool = false, sibling: Bool = false
    ) throws {
      var meta = p
      meta.rows = UInt32(rows)
      meta.cols = UInt32(cols)
      meta.flags = tail ? 1 : 0
      if weights.fractional && metaWeightOnly { meta.flags |= 2 }
      if weights.localRTN { meta.reserved = w[0].quantBits }
      let fn =
        weights.localRTN ? "rtn" : (weights.fractional ? "fractional4" : (q2 ? "q2" : "affine8"))
      try t.run(fn, meta, [x] + w + [y], rows * 32, sibling: sibling)
    }
    func rms(_ x: View, _ y: View, _ w: View? = nil, _ res: View? = nil) throws {
      var meta = p
      meta.flags = res != nil ? 2 : w != nil ? 1 : 0
      try t.run("norm", meta, [x, w ?? weights.lut, res ?? x, y], 32)
    }
    func read(_ name: String, _ view: View, _ stride: Int) {
      capture?(name, Data(bytes: view.buffer.contents(), count: tokens.count * stride * 4))
    }
    tokens.withUnsafeBytes { src in
      s.ids.buffer.contents().copyMemory(from: src.baseAddress!, byteCount: src.count)
    }
    try t.begin()
    try t.run(
      weights.localRTN ? "rtn_embed" : (weights.fractional ? "embedding4" : "embed"), p,
      [s.ids] + embed + [s.u], 6656)
    try rms(s.u, s.x)
    if capture != nil {
      try t.finish()
      read("embed", s.x, 6656)
      try t.begin()
    }
    for (i, l) in layers.enumerated() {
      p.capacity = UInt32(l.capacity)
      p.window = l.local ? 2048 : 0
      let linked =
        t.flow > 0 && t.fusion && t.unified && (transaction || packedPrefill) && t.splitMode == 5
        && (p.n == 8 || p.n == 16 || p.n == 32 || p.n == 64)
      if !linked || i == 0 { try rms(s.x, s.u, l.norms[0]) }
      // Never use joined transactional K/V staging for prefill.
      let mode =
        t.unified && (p.n == 8 || p.n == 16 || p.n == 32 || p.n == 64)
        ? (transaction ? t.joinMode : (linked ? 3 : 0)) : 0
      let together = mode == 1 || mode == 3 || mode >= 5
      let normed = mode >= 2
      let stageHere = mode >= 4
      if together {
        var a = p
        a.cols = 6656
        let span = 6656 * 17 / 16
        try check(
          l.k[0].address == l.q[0].address + UInt64(4096 * span)
            && l.v[0].address == l.q[0].address + UInt64(4352 * span)
            && l.g[0].address == l.q[0].address + UInt64(4608 * span), "QKVG contiguity")
        try t.run(
          "mma_join" + String(p.n)
            + (linked && i > 0 && (t.flow == 2 || t.flow == 3) ? "v" + String(t.flow) : ""),
          a, [s.u, l.q[0], s.q, s.k, s.v, s.g], 544 * 256)
      } else {
        try project(s.u, s.q, l.q, 4096, 6656)
        // Same read-only input and independent output storage. The first dispatch
        // carries the barrier after normalization. The following QK norm joins all.
        try project(s.u, s.k, l.k, 256, 6656, sibling: true)
        try project(s.u, s.v, l.v, 256, 6656, sibling: true)
        try project(s.u, s.g, l.g, 4096, 6656, sibling: true)
      }
      if normed {
        var a = p
        a.flags = (tree ? 1 : 0) + (stageHere ? 2 : 0)
        try t.run("joinedNorm", a, [s.q, s.k, s.v, staged[i], treeRoute], mode == 6 ? 1152 : 1088)
        p.cols = 256
      } else {
        p.cols = 4096
        try t.run(tree ? "branchNorm" : "qknorm", p, tree ? [s.q, treeRoute] : [s.q], 1024)
        p.cols = 256
        try t.run(
          tree ? "branchNorm" : "qknorm", p, tree ? [s.k, treeRoute] : [s.k], 64, sibling: true)
      }
      let split = splitAttention && p.base >= 256
      if tree {
        try t.run("contextTree", p, [s.q, s.k, s.v, s.g, l.kv, s.attn, treeRoute], 8192)
      } else if t.parts > 0 && p.base >= 32 {
        try t.run(
          "context" + String(t.parts), p, [s.q, s.k, s.v, s.g, l.kv, s.attn], 1024 * t.parts)
      } else {
        try t.run(
          split ? "gqa4" : "gqa", p, [s.q, s.k, s.v, s.g, l.kv, s.attn], split ? 4096 : 1024)
      }
      var dst = p
      if transaction {
        dst.base = 0
        dst.capacity = UInt32(maxRows)
      }
      if !stageHere { try t.run("commit", dst, [s.k, s.v, transaction ? staged[i] : l.kv], 256) }
      try project(s.attn, s.a, l.o, 6656, 4096)
      p.cols = 6656
      if t.fusion {
        try t.run("paired_norm", p, [s.a, s.x, l.norms[1], l.norms[2], s.h, s.rot], 256)
      } else {
        try rms(s.a, s.h, l.norms[1], s.x)
        try rms(s.h, s.u, l.norms[2])
        try t.run("h32", p, [s.u, s.rot], 6656)
      }
      try check(
        fastLayout == "mma"
          && (tokens.count <= 16
            || (!transaction && packedPrefill && [32, 64].contains(tokens.count)))
          && t.k4, "compact schedule required")
      let matrix = weights.rotated
      let fast =
        !fastLayout.isEmpty
        && (fastLayout == "mma" ? [2, 4] : [1, 2, 4, 8]).contains(tokens.count)
      if matrix {
        try t.run(
          t.partition ? "mma_gate4" : "mma_gate", p,
          [s.rot, weights.matrix[i], l.gate[1], l.up[1], weights.table, s.act],
          19968 * (t.partition ? 16 : 4))
      } else if fast {
        let gate = fastLayout == "zip" ? weights.zipped[i] : l.gate[0]
        try t.run(
          (fastLayout == "mma" ? "table" : fastLayout) + String(tokens.count), p,
          [s.rot, gate, l.gate[1], l.up[0], l.up[1], weights.table, s.act], 19968 * 32)
      } else if !weights.rotated {
        try project(s.u, s.gate, l.gate, 19968, 6656)
        try project(s.u, s.up, l.up, 19968, 6656, sibling: true)
        try t.run("swiglu", p, [s.gate, s.up, s.act], 19968)
      } else if t.paired {
        var pair = p
        pair.rows = 19968
        try t.run(
          "ad_pair", pair, [s.rot, l.gate[0], l.gate[1], l.up[0], l.up[1], weights.lut, s.act],
          19968 * 32)
      } else {
        try project(s.rot, s.gate, l.gate, 19968, 6656, q2: true)
        try project(s.rot, s.up, l.up, 19968, 6656, q2: true, sibling: true)
        try t.run("swiglu", p, [s.gate, s.up, s.act], 19968)
      }
      p.cols = 19968
      if weights.rotated { try t.run("h32", p, [s.act, s.rotDown], 19968) }
      if matrix {
        let down = View(buffer: weights.matrix[i].buffer, offset: 66_453_504)
        try t.run(
          t.partition ? "mma_down4" : "mma_down", p,
          [s.rotDown, down, l.down[1], l.down[1], weights.table, s.a], 6656 * (t.partition ? 16 : 4)
        )
      } else if fast {
        try t.run(
          "down" + String(tokens.count), p, [s.rotDown, l.down[0], l.down[1], weights.table, s.a],
          6656 * 32)
      } else {
        try project(weights.rotated ? s.rotDown : s.act, s.a, l.down, 6656, 19968, q2: true)
      }
      if linked && i + 1 < layers.count {
        var b = p
        b.flags = 2
        try t.run(
          "norm", b, [s.a, l.norms[3], s.h, s.x, l.down[1], layers[i + 1].norms[0], s.u], 32)
      } else {
        try rms(s.a, s.x, l.norms[3], s.h)
      }
      if captureDraft, let tap = [1, 13, 25, 37, 49].firstIndex(of: i) {
        var meta = p
        meta.flags = UInt32(tap)
        try t.run("ad_tap", meta, [s.x, tapBuffer], 6656)
      }
      if capture != nil || ((i + 1) % layersPerPass == 0 && layersPerPass < layers.count) {
        try t.finish()
        let name = "l\(i)"
        read(name, s.x, 6656)
        read(name + ".attn", s.h, 6656)
        read(name + ".k", s.k, 256)
        read(name + ".v", s.v, 256)
        if weights.rotated { read(name + ".rot", s.rot, 6656) }
        read(name + ".act", s.act, 19968)
        try t.begin()
      }
    }
    let one = lastOnly && capture == nil && !transaction
    if !head.isEmpty && needsHead {
      if one {
        p.n = 1
        try rms(View(buffer: s.x.buffer, offset: (tokens.count - 1) * 6656 * 4), s.u, norm)
      } else {
        try rms(s.x, s.u, norm)
      }
      try project(s.u, logits, head, 202048, 6656, tail: true)
      if pickOnly {
        try t.run("pick", p, [logits, strips], 198 * 32)
        try t.run("winner", p, [logits, strips, chosen], 32)
      }
    }
    try t.finish()
    if transaction { pending = tokens.count } else { position += tokens.count }
    failed = false
    guard !head.isEmpty && needsHead && !pickOnly else { return [] }
    read("logits", logits, 202048)
    let values = logits.buffer.contents().assumingMemoryBound(to: Float.self)
    return Array(
      UnsafeBufferPointer(start: values + (one ? 0 : tokens.count - 1) * 202048, count: 202048))
  }
}

@available(macOS 26.0, *)
extension DirectDecoder {
  // Test-only ring continuity. Retain just the rows that can be overwritten
  // during each fork. All host access follows successful GPU completion.
  public func checkRing(prefix: [UInt32], boundaries: [Int]) throws -> Int {
    try check(
      fastGreedy && layers.count == 52 && maxRows >= 8 && !captureDraft
        && boundaries == boundaries.sorted() && !boundaries.isEmpty
        && boundaries.allSatisfy {
          $0 >= 8 && $0 + 9 <= prefix.count && $0 + 9 <= limit
        }, "ring parameters")
    reset()
    fixedWideNorm = true
    defer {
      reset()
      fixedWideNorm = false
    }
    var passed = 0
    for boundary in boundaries {
      while position < boundary {
        let end = min(position + 8, boundary)
        _ = try greedyStep(Array(prefix[position..<end]), final: false)
      }
      let proposals = Array(prefix[boundary..<boundary + 8])
      func row(_ layer: Layer, _ n: Int) -> UnsafeMutableRawPointer {
        layer.kv.buffer.contents().advanced(by: ((boundary + n) % layer.capacity) * 2048)
      }
      func snapshot() -> [Data] {
        layers.flatMap { layer in (0..<9).map { Data(bytes: row(layer, $0), count: 2048) } }
      }
      let saved = snapshot()
      func restore() {
        for (index, layer) in layers.enumerated() {
          for token in 0..<9 {
            saved[index * 9 + token].withUnsafeBytes { raw in
              row(layer, token).copyMemory(from: raw.baseAddress!, byteCount: 2048)
            }
          }
        }
        position = boundary
      }
      var ar = [[Float]]()
      for id in prefix[boundary..<boundary + 9] { ar.append(try forward([id])) }
      let good = snapshot()
      restore()
      for width in [2, 4, 8] {
        for n in 0...width {
          let ids = try verifyBlock(Array(proposals.prefix(width)))
          try check(position == boundary && snapshot() == saved, "uncommitted write")
          for (j, id) in ids.enumerated() {
            let logits = ar[j]
            try check(
              logits.indices.max(by: { logits[$0] < logits[$1] }) == Int(id),
              "verification top mismatch at \(boundary+j)")
          }
          try resolveBlock(n)
          let committed = snapshot()
          for i in committed.indices {
            try check(
              committed[i] == (i % 9 < n ? good[i] : saved[i]),
              "slot mismatch layer \(i/9) at \(boundary), n=\(n)")
          }
          let next = try forward([prefix[boundary + n]])
          try check(next == ar[n], "continuation mismatch at \(boundary+n)")
          restore()
          passed += 1
        }
      }
      let s = "boundary=\(boundary) cumulative_cases=\(passed) exact\n"
      FileHandle.standardOutput.write(Data(s.utf8))
    }
    return passed
  }
}
