import Foundation

// Loaded from bundled Resources/models-data.json (generated from the pinned upstream catalog)
// so PiSwiftAI compiles with full Release -O WMO instead of requiring -Onone for 23,847 lines
// of static dictionary literals.

/// Generation timestamp shared by all built-in provider catalogs (seconds since 1970).
internal let builtinModelDataGeneratedAt: Double? = 1795189132.383

private struct NullableThinkingLevelMap: Decodable {
    let values: ThinkingLevelMap

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DynamicKey.self)
        var map: ThinkingLevelMap = [:]
        map.reserveCapacity(container.allKeys.count)
        for key in container.allKeys {
            guard let level = ModelThinkingLevel(rawValue: key.stringValue) else { continue }
            if try container.decodeNil(forKey: key) {
                map.updateValue(nil, forKey: level)
            } else {
                let mapped = try container.decode(String.self, forKey: key)
                map.updateValue(mapped, forKey: level)
            }
        }
        self.values = map
    }

    private struct DynamicKey: CodingKey {
        let stringValue: String
        let intValue: Int? = nil
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }
}

private struct BundledCatalogModel: Decodable {
    let id: String
    let name: String
    let api: Api
    let provider: Provider
    let baseUrl: String
    let reasoning: Bool
    let input: [ModelInput]
    let inputLimits: ModelInputLimits?
    let cost: ModelCost
    let promptCache: ModelPromptCache?
    let contextWindow: Int
    let maxTokens: Int
    let samplingParams: SamplingParams?
    let samplingParamsByThinkingLevel: SamplingParamsByThinkingLevel?
    let headers: ProviderHeaders?
    let compat: OpenAICompat?
    let thinkingLevelMap: NullableThinkingLevelMap?

    func toModel() -> Model {
        Model(
            id: id,
            name: name,
            api: api,
            provider: provider,
            baseUrl: baseUrl,
            reasoning: reasoning,
            input: input,
            cost: cost,
            contextWindow: contextWindow,
            maxTokens: maxTokens,
            samplingParams: samplingParams,
            headers: headers,
            compat: compat,
            thinkingLevelMap: thinkingLevelMap?.values,
            inputLimits: inputLimits,
            promptCache: promptCache,
            samplingParamsByThinkingLevel: samplingParamsByThinkingLevel
        )
    }
}

private final class ModelsDataBundleAnchor {}

private func resolveModelsDataURL() -> URL? {
    let bundleName = "PiSwift_PiSwiftAI.bundle"
    var candidateDirs: [URL] = []
    if let execDir = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent() {
        candidateDirs.append(execDir)
    }
    candidateDirs.append(Bundle.main.bundleURL)
    if let resDir = Bundle.main.resourceURL {
        candidateDirs.append(resDir)
    }
    let anchorBundle = Bundle(for: ModelsDataBundleAnchor.self)
    if let anchorRes = anchorBundle.resourceURL {
        candidateDirs.append(anchorRes)
    }
    candidateDirs.append(anchorBundle.bundleURL.deletingLastPathComponent())

    for dir in candidateDirs {
        let bundleURL = dir.appendingPathComponent(bundleName, isDirectory: true)
        if let bundle = Bundle(url: bundleURL),
           let url = bundle.url(forResource: "models-data", withExtension: "json") {
            return url
        }
    }

    return Bundle.module.url(forResource: "models-data", withExtension: "json")
}

private func loadBundledModelsData() -> [String: [String: Model]] {
    guard let url = resolveModelsDataURL() else {
        preconditionFailure("Missing PiSwiftAI resource: models-data.json")
    }
    do {
        let data = try Data(contentsOf: url)
        let decoded = try JSONDecoder().decode([String: [String: BundledCatalogModel]].self, from: data)
        return decoded.mapValues { models in
            models.mapValues { $0.toModel() }
        }
    } catch {
        preconditionFailure("Failed to decode PiSwiftAI models-data.json: \(error)")
    }
}

internal let ModelsData: [String: [String: Model]] = loadBundledModelsData()
