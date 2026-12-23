import Foundation

public final class MuseTokenizer: @unchecked Sendable {
  private struct Templates: Decodable {
    struct Example: Decodable {
      let prompt, effort: String
      let ids: [UInt32]
    }
    let revision, regex, date: String
    let frames: [String: [[UInt32]]]
    let special: [String: UInt32]
    let cases: [Example]
  }
  private let frames: Templates
  private let regex: NSRegularExpression
  private var ids = [Data: UInt32]()
  private var bytes = [Data]()
  private var ranks = [UInt64: (Int, UInt32)]()

  static func key(_ a: UInt32, _ b: UInt32) -> UInt64 {
    (UInt64(a) << 32) | UInt64(b)
  }

  public init(assets: URL) throws {
    frames = try JSONDecoder().decode(
      Templates.self, from: Data(contentsOf: assets.appending(path: "frames.json")))
    try check(
      frames.revision == revision && frames.special["<|eot|>"] == 200008, "template revision")
    regex = try NSRegularExpression(pattern: frames.regex)
    let data = try Data(contentsOf: assets.appending(path: "bytes.bpe"), options: .mappedIfSafe)
    var cursor = 0
    func word() throws -> UInt32 {
      try check(cursor + 4 <= data.count, "truncated BPE")
      defer { cursor += 4 }
      return data.withUnsafeBytes {
        UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: cursor, as: UInt32.self))
      }
    }
    let n = try word()
    let count = try word()
    try check(n == 200000 && count == 439802, "BPE header")
    ids.reserveCapacity(Int(n))
    bytes.reserveCapacity(Int(n))
    for i in 0..<n {
      let len = Int(try word())
      try check(len > 0 && cursor + len <= data.count, "vocab bounds")
      let d = data.subdata(in: cursor..<cursor + len)
      cursor += len
      ids[d] = i
      bytes.append(d)
    }
    ranks.reserveCapacity(Int(count))
    for i in 0..<Int(count) {
      let a = try word()
      let b = try word()
      let c = try word()
      try check(a < n && b < n && c < n, "merge ID")
      ranks[Self.key(a, b)] = (i, c)
    }
    try check(cursor == data.count && ids.count == Int(n), "BPE mismatch")
  }

  public func encodeText(_ s: String) throws -> [UInt32] {
    let ns = s as NSString
    var end = 0
    var result = [UInt32]()
    for m in regex.matches(in: s, range: NSRange(location: 0, length: ns.length)) {
      try check(m.range.location == end, "regex coverage")
      end = NSMaxRange(m.range)
      let data = Data(ns.substring(with: m.range).utf8)
      if let id = ids[data] {
        result.append(id)
        continue
      }
      var part = try data.map { byte -> UInt32 in
        guard let id = ids[Data([byte])] else { throw Failure("byte alphabet") }
        return id
      }
      while part.count > 1 {
        var best = Int.max
        var index = 0
        var merged: UInt32 = 0
        for j in 1..<part.count {
          if let (rank, target) = ranks[Self.key(part[j - 1], part[j])], rank < best {
            best = rank
            index = j
            merged = target
          }
        }
        if best == Int.max { break }
        part[index - 1] = merged
        part.remove(at: index)
      }
      result += part
    }
    try check(end == ns.length, "incomplete tokenization")
    return result
  }

  public func chat(_ s: String, effort: String) throws -> [UInt32] {
    guard let frame = frames.frames[effort], frame.count == 2 else {
      throw Failure("invalid effort")
    }
    let body = s.replacingOccurrences(of: "<|", with: "< |").replacingOccurrences(
      of: "<image>", with: "< image>"
    )
    .replacingOccurrences(of: "<video>", with: "< video>")
    return try frame[0] + encodeText(body) + frame[1]
  }

  public func verify() throws -> Int {
    for e in frames.cases {
      try check(
        try chat(e.prompt, effort: e.effort) == e.ids,
        "BPE mismatch for " + e.effort + " " + e.prompt)
    }
    return frames.cases.count
  }

  public func decode(_ tokens: ArraySlice<UInt32>) throws -> String {
    var result = Data()
    for t in tokens {
      try check(t < bytes.count, "unexpected special token")
      result.append(bytes[Int(t)])
    }
    return String(decoding: result, as: UTF8.self)
  }

  public func visibleBytes(_ token: UInt32) throws -> Data {
    try check(token < bytes.count, "unexpected special token")
    return bytes[Int(token)]
  }

  public func conversation(_ history: [(String, String)], prompt: String, effort: String) throws
    -> [UInt32]
  {
    guard let frame = frames.frames[effort], frame.count == 2 else {
      throw Failure("invalid effort")
    }
    var tokens = frame[0]
    func body(_ s: String) throws -> [UInt32] {
      let all = try chat(s, effort: effort)
      return Array(all.dropFirst(frame[0].count).dropLast(frame[1].count))
    }
    for (question, answer) in history {
      tokens += try body(question)
      tokens += [200008, 200022] + (try encodeText("assistant to=user")) + [200023]
      tokens += try body(answer)
      tokens += [200008, 200022] + (try encodeText("user")) + [200023]
    }
    return try tokens + body(prompt) + frame[1]
  }
}
