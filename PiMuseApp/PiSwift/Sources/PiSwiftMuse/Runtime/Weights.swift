import CryptoKit
import Darwin
import Foundation
import Metal

public let localRevision = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa-rtn468-g64-v1"
public let localFolder = FileManager.default.homeDirectoryForCurrentUser.appending(
  path: ".cache/muse-glimmer/Muse-Glimmer-1.5-30B-RTN468-v1",
  directoryHint: .isDirectory)

public let revision = "e937ba1ff7043485ab9b244a96e372ce455aa6f3"
public let fractionalRevision = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
public let fractionalFolder = FileManager.default.homeDirectoryForCurrentUser.appending(
  path: ".cache/muse-glimmer/Muse-Glimmer-1.5-30B-INT4",
  directoryHint: .isDirectory)
public let modelFolder = FileManager.default.homeDirectoryForCurrentUser.appending(
  path: ".cache/muse-glimmer/jangh2",
  directoryHint: .isDirectory)

struct Binding: Codable {
  let shard, offset, bytes: Int
  let shape: [Int]
  let dtype: String

  func validate(size: Int, dims: [Int], type: String) throws {
    let bytesPerValue = type == "U32" ? 4 : (type == "U8" ? 1 : 2)
    try check(shape == dims && type == dtype && !dims.isEmpty, "wrong type or shape")
    var count = bytesPerValue
    for dim in dims {
      try check(dim > 0 && count <= Int.max / dim, "invalid dimension")
      count *= dim
    }
    try check(
      bytes == count && offset >= 0 && offset % bytesPerValue == 0 && bytes <= size
        && offset <= size - bytes, "invalid tensor range")
  }
}

struct Layout: Codable {
  let revision: String
  let files: [String]
  let sizes: [Int]
  let tensors: [String: Binding]
  let levels: [Float]
}

@available(macOS 26.0, *)
final class Weights {
  let layout: Layout
  private var ranges = [String: View]()
  private let transport: Transport
  let root: URL
  private let packedQ8Dir: URL
  private let zipBaseDir: URL
  let lut: View
  let table: View
  private(set) var zipped: [View] = []
  let fractional: Bool
  let localRTN: Bool
  var rotated: Bool { !fractional && !localRTN }

  init(
    _ t: Transport,
    assets: URL,
    model: URL,
    fractional: Bool = false,
    packedQ8Dir: URL? = nil,
    zipBaseDir: URL? = nil
  ) throws {
    self.fractional = fractional
    let pilot = model.standardizedFileURL.path == localFolder.standardizedFileURL.path
    localRTN = pilot
    root = model
    transport = t
    self.packedQ8Dir = packedQ8Dir ?? MusePaths.packedQ8Dir
    self.zipBaseDir = zipBaseDir ?? MusePaths.defaultZipBaseDir
    let header = try Data(
      contentsOf: assets.appending(
        path: pilot ? "layout-rtn.json" : (fractional ? "layout-int4.json" : "layout.json")))
    if pilot {
      struct Ready: Decodable { let layout, pin: String }
      let ready = try JSONDecoder().decode(
        Ready.self, from: Data(contentsOf: model.appending(path: "READY.json")))
      try check(
        ready.pin == localRevision
          && ready.layout == SHA256.hash(data: header).map { String(format: "%02x", $0) }.joined(),
        "stale layout")
    }
    layout = try JSONDecoder().decode(Layout.self, from: header)
    let fileCount = pilot ? 54 : 4
    try check(
      layout.revision == (pilot ? localRevision : (fractional ? fractionalRevision : revision))
        && layout.files.count == fileCount
        && layout.sizes.count == fileCount
        && layout.levels.count == (fractional || pilot ? 0 : 4)
        && layout.levels.allSatisfy(\.isFinite),
      "unsupported revision")
    try check(!pilot && !fractional, "compact requires JANG")
    lut = try t.allocate(4)
    table = try t.allocate(1024)
    try mapText()
    if t.unified { try loadPacked() }
    try loadZip(mma: true)
    let values = table.buffer.contents().assumingMemoryBound(to: Float.self)
    for b in 0..<256 {
      for k in 0..<4 { values[4 * b + k] = layout.levels[(b >> (2 * k)) & 3] }
    }
    layout.levels.withUnsafeBytes { ptr in
      lut.buffer.contents().copyMemory(from: ptr.baseAddress!, byteCount: 16)
    }
  }

  private struct PackedFile: Decodable {
    let name, digest: String
    let bytes: Int
  }
  private struct PackedIndex: Decodable {
    let revision, order: String
    let files: [PackedFile]
    let bytes, matrices: Int
  }
  private var q8 = [String: View]()
  private var rowIDs: View?
  private func loadPacked() throws {
    let dir = packedQ8Dir
    let raw = try Data(contentsOf: dir.appending(path: "ready.json"))
    func hex(_ h: SHA256.Digest) -> String { h.map { String(format: "%02x", $0) }.joined() }
    try check(
      hex(SHA256.hash(data: raw))
        == "1d2fd875845646cff4983122fa548c86c910121b08baf845ac51050dea6e138b",
      "unrecognized Q8 layout")
    let info = try JSONDecoder().decode(PackedIndex.self, from: raw)
    try check(
      info.revision == revision && info.files.count == 53 && info.bytes == 6_136_006_656
        && info.matrices == 261, "Q8 manifest")
    let verifySHA = ProcessInfo.processInfo.environment["MUSE_VERIFY_SHA"] == "1"
    func checked(_ name: String, _ length: Int, _ digest: String) throws -> MTLBuffer {
      let b = try mapFile(dir, name, length)
      if verifySHA {
        var hash = SHA256()
        hash.update(bufferPointer: UnsafeRawBufferPointer(start: b.contents(), count: length))
        try check(hex(hash.finalize()) == digest, "Q8 payload checksum " + name)
      }
      return b
    }
    rowIDs = View(buffer: try checked("order.bin", 202048 * 4, info.order))
    for (i, f) in info.files.enumerated() {
      try check(f.name == "\(i).bin", "unexpected packed path")
      let buffer = try checked(f.name, f.bytes, f.digest)
      let group: [(String, Int, Int)] =
        i == 52
        ? [("lm_head", 202048, 6656)]
        : [
          ("q", 4096, 6656), ("k", 256, 6656), ("v", 256, 6656), ("gate", 4096, 6656),
          ("o", 6656, 4096),
        ]
      var offset = 0
      for (tag, rows, cols) in group {
        let key = i == 52 ? tag : "model.layers.\(i).self_attn.\(tag)_proj"
        let count = rows * cols * 17 / 16
        try check(
          offset % 16 == 0 && offset + count <= f.bytes
            && layout.tensors[key + ".weight"]?.shape == [rows, cols / 4], "Q8 geometry")
        q8[key] = View(buffer: buffer, offset: offset)
        offset += count
      }
      try check(offset == f.bytes, "Q8 range")
    }
    try check(q8.count == 261, "Q8 coverage")
  }
  private func replaced(_ name: String) -> Bool {
    if name.hasPrefix("lm_head.") { return true }
    return name.contains(".self_attn.")
      && [".weight", ".scales", ".biases"].contains { name.hasSuffix("_proj" + $0) }
  }

  private func mapText() throws {
    let page = Int(getpagesize())
    for shard in layout.files.indices {
      let name = layout.files[shard]
      let size = layout.sizes[shard]
      try check(
        name == String(format: "model-%05d-of-%05d.safetensors", shard + 1, 4), "shard name")
      let bindings = layout.tensors.filter {
        $0.value.shard == shard && !$0.key.hasSuffix(".tq2_packed")
          && !(transport.unified && replaced($0.key))
      }.sorted { $0.value.offset < $1.value.offset }
      var windows = [(Int, Int)]()
      for (_, t) in bindings {
        try t.validate(size: size, dims: t.shape, type: t.dtype)
        let lo = t.offset / page * page
        let hi = (t.offset + t.bytes + page - 1) / page * page
        if let last = windows.last, lo <= last.1 {
          windows[windows.count - 1] = (last.0, max(hi, last.1))
        } else {
          windows.append((lo, hi))
        }
      }
      for (lo, hi) in windows {
        let buf = try mapFile(root, name, size, start: lo, length: hi - lo)
        for (key, t) in bindings where t.offset >= lo && t.offset + t.bytes <= hi {
          ranges[key] = View(buffer: buf, offset: t.offset - lo)
        }
      }
    }
    try check(ranges.count == (transport.unified ? 368 : 1151), "incomplete compact bindings")
  }

  private(set) var matrix: [View] = []
  func loadZip(mma: Bool = false) throws {
    if mma ? !matrix.isEmpty : !zipped.isEmpty { return }
    let dir = zipBaseDir.appending(
      path: mma ? "Muse-MMA-v1" : "Muse-ZipGate-v1")
    struct Identity: Decodable {
      let source, digest: String
      let layers: Int
    }
    let ready = try JSONDecoder().decode(
      Identity.self, from: Data(contentsOf: dir.appending(path: "READY.json")))
    try check(
      rotated && ready.layers == 52 && ready.source == revision
        && ready.digest
          == (mma
            ? "231616cb472a0f020332f0f65ed0b88b16855a7f11db771cfa838e7f80ac0915"
            : "7e085d2727bdd8da4d977e10a3395b8c3d78b0c7f99b87add439253e614ef1cd"),
      "invalid zip identity")
    let verifySHA = ProcessInfo.processInfo.environment["MUSE_VERIFY_SHA"] == "1"
    var hash = SHA256()
    let views = try (0..<52).map { i in
      let bytes = mma ? 99_680_256 : 66_453_504
      let b = try mapFile(dir, "\(i).bin", bytes)
      if verifySHA {
        hash.update(bufferPointer: UnsafeRawBufferPointer(start: b.contents(), count: bytes))
      }
      return View(buffer: b)
    }
    if verifySHA {
      try check(
        hash.finalize().map { String(format: "%02x", $0) }.joined() == ready.digest, "zip hash")
    }
    if mma { matrix = views } else { zipped = views }
    transport.refreshResidency()
  }

  private func mapFile(_ root: URL, _ name: String, _ size: Int, start: Int = 0, length: Int? = nil)
    throws -> MTLBuffer
  {
    let fd = open(root.appending(path: name).path, O_RDONLY | O_NOFOLLOW)
    guard fd >= 0 else { throw Failure("cannot open " + name) }
    defer { close(fd) }
    var st = stat()
    try check(fstat(fd, &st) == 0 && st.st_size == size && size > 0, "wrong shard size")
    let n = Int(getpagesize())
    let rounded = length ?? (((size + n - 1) / n) * n)
    try check(
      start >= 0 && start % n == 0 && rounded > 0 && rounded % n == 0
        && start + rounded <= ((size + n - 1) / n) * n, "mapped range")
    try check(rounded <= transport.device.maxBufferLength, "shard exceeds maxBufferLength")
    guard let ptr = mmap(nil, rounded, PROT_READ, MAP_PRIVATE, fd, off_t(start)), ptr != MAP_FAILED
    else { throw Failure("mapping " + name) }
    guard
      let b = transport.device.makeBuffer(
        bytesNoCopy: ptr, length: rounded, options: .storageModeShared,
        deallocator: { address, length in munmap(address, length) })
    else {
      munmap(ptr, rounded)
      throw Failure("no-copy buffer " + name)
    }
    transport.register(b)
    return b
  }

  func view(_ name: String, _ dims: [Int], _ type: String = "BF16") throws -> View {
    guard let b = layout.tensors[name], layout.sizes.indices.contains(b.shard)
    else { throw Failure("unknown tensor " + name) }
    do { try b.validate(size: layout.sizes[b.shard], dims: dims, type: type) } catch {
      throw Failure("invalid binding " + name + " " + String(describing: b.shape))
    }
    guard let v = ranges[name] else { throw Failure("unmapped " + name) }
    return v
  }

  func affine(_ key: String, _ rows: Int, _ cols: Int) throws -> [View] {
    if transport.unified && key != "model.embed_tokens" {
      guard let v = q8[key], let order = rowIDs,
        layout.tensors[key + ".weight"]?.shape == [rows, cols / 4]
      else { throw Failure("unknown packed projection " + key) }
      // Affine ABI uses three input slots. Codes and metadata share one buffer.
      // The final slot is a valid unused read-only alias.
      return [v, order, order]
    }
    if localRTN {
      let protected =
        key == "lm_head" || key == "model.embed_tokens" || key == "model.layers.51.self_attn.v_proj"
      let bits = protected ? 8 : (key.hasSuffix(".v_proj") || key.hasSuffix(".o_proj") ? 6 : 4)
      var v = try view(key + ".codes", [rows, cols * bits / 8], "U8")
      v.quantBits = UInt32(bits)
      return try [
        v, view(key + ".scale", [rows, cols / 64], "F16"),
        view(key + ".min", [rows, cols / 64], "F16"),
      ]
    }
    if fractional {
      try check(cols % 256 == 0, "g256 input width")
      let codes = try view(key + ".weight_packed", [rows, cols / 2], "U8")
      try check(codes.offset % 4 == 0, "fractional word alignment")
      return try [
        codes, view(key + ".weight_scale", [rows, cols / 256], "F16"),
        view(key + ".weight_offset", [rows, cols / 256], "F16"),
      ]
    }
    return try [
      view(key + ".weight", [rows, cols / 4], "U32"),
      view(key + ".scales", [rows, cols / 64]), view(key + ".biases", [rows, cols / 64]),
    ]
  }

  func h2(_ key: String, _ rows: Int, _ cols: Int) throws -> [View] {
    let fields = key.split(separator: ".")
    guard fields.count == 5, let idx = Int(fields[2]), matrix.indices.contains(idx),
      let part = ["gate_proj", "up_proj", "down_proj"].firstIndex(of: String(fields[4]))
    else { throw Failure("invalid matrix key") }
    try check(rows * cols / 4 == 33_226_752, "sidecar dimensions")
    return [
      View(buffer: matrix[idx].buffer, offset: part * 33_226_752),
      try view(key + ".tq2_scales", [1, rows], "F16"), lut,
    ]
  }
}
