import Foundation

@available(macOS 26.0, *)
public protocol TextEngine: AnyObject {
  var position: Int { get }
  func reset()
  func forward(_ tokens: [UInt32], capture: ((String, Data) -> Void)?) throws -> [Float]
}
@available(macOS 26.0, *)
extension DirectDecoder: TextEngine {}

public struct Generation: Codable {
  public let inputCount, generatedCount: Int
  public let cachedCount: Int
  public let firstTokenMS, wallMS: Double
  public let firstVisibleMS: Double?
  public let decodeTPS: Double?
  public let answer, stop: String
}

public struct RecipientParser {
  private enum State { case header, hidden, answer, needStart }
  private var state = State.header
  private var header = [UInt32]()
  public private(set) var visible = [UInt32]()

  public init() {}
  public mutating func consume(_ id: UInt32, decode: (ArraySlice<UInt32>) throws -> String) throws {
    if id == 200007 {
      state = .needStart
      header.removeAll()
    } else if id == 200022 {
      header.removeAll()
      state = .header
    } else if id == 200023 {
      guard case .header = state else { state = .hidden; return }
      let target = try decode(header[...]).trimmingCharacters(in: .whitespacesAndNewlines)
      state = (target == "to=user" || target == "assistant to=user") ? .answer : .hidden
    } else if id < 200000 {
      switch state {
      case .header:
        try check(header.count < 64, "missing recipient delimiter")
        header.append(id)
      case .answer: visible.append(id)
      case .hidden, .needStart: break
      }
    } else {
      return
    }
  }
}

@available(macOS 26.0, *)
public func generate(
  _ model: any TextEngine, tokenizer: MuseTokenizer, tokens: [UInt32],
  maxNew: Int, batch: Int, onToken: ((UInt32) -> Void)? = nil,
  reusePrefix: Bool = false, onVisible: ((Data) -> Void)? = nil
) throws -> Generation {
  try check(!tokens.isEmpty && maxNew > 0 && batch > 0, "invalid length")
  let t0 = DispatchTime.now().uptimeNanoseconds
  func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 }
  var scores = [Float]()
  let engine = model as? DirectDecoder
  var cached = 0
  if reusePrefix, let engine {
    cached = try engine.startRequest(tokens, batch: batch)
  } else {
    model.reset()
  }
  let gpu = engine?.fastGreedy == true ? engine : nil
  var chosen: UInt32?
  for start in stride(from: cached, to: tokens.count, by: batch) {
    let end = min(tokens.count, start + batch)
    let chunk = Array(tokens[start..<end])
    if let gpu {
      chosen = try gpu.greedyStep(chunk, final: end == tokens.count)
    } else {
      scores = try model.forward(chunk, capture: nil)
    }
  }
  var parser = RecipientParser()
  var first = 0.0
  var visible: Double?
  var count = 0
  var stop = "length"
  for step in 0..<maxNew {
    let id: UInt32
    if let chosen {
      id = chosen
    } else {
      try check(scores.count == 202048, "missing logits")
      var best = 0
      for i in scores.indices {
        guard scores[i].isFinite else { throw Failure("nonfinite logits") }
        if scores[i] > scores[best] { best = i }
      }
      id = UInt32(best)
    }
    onToken?(id)
    count += 1
    if step == 0 { first = ms() }
    if id == 200001 || id == 200008 {
      stop = "eos"
      break
    }
    let visibleCount = parser.visible.count
    try parser.consume(id, decode: tokenizer.decode)
    if parser.visible.count > visibleCount, let onVisible {
      onVisible(try tokenizer.visibleBytes(id))
    }
    if visible == nil && !parser.visible.isEmpty { visible = ms() }
    if step + 1 < maxNew {
      if let gpu {
        chosen = try gpu.greedyStep([id], final: true)
      } else {
        scores = try model.forward([id], capture: nil)
      }
    }
  }
  let elapsed = ms()
  if reusePrefix { engine?.remember(tokens, batch: batch) }
  return Generation(
    inputCount: tokens.count, generatedCount: count, cachedCount: cached, firstTokenMS: first,
    wallMS: elapsed,
    firstVisibleMS: visible,
    decodeTPS: count > 1 ? Double(count - 1) * 1000 / (elapsed - first) : nil,
    answer: try tokenizer.decode(parser.visible[...]), stop: stop)
}
