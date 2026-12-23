import Foundation

public struct MuseResolvedPaths: Sendable, Equatable {
    public let museRoot: URL
    public let assetsDir: URL
    public let variantsMetallib: URL
    public let packedQ8Dir: URL
    public let modelDir: URL
    public let zipBaseDir: URL
    public let cacheDir: URL
}

public enum MusePaths {
    private static var defaultHomeBase: URL {
        FileManager.default.homeDirectoryForCurrentUser.appending(
            path: ".cache/muse-glimmer", directoryHint: .isDirectory
        )
    }

    public static var museRoot: URL {
        if let env = ProcessInfo.processInfo.environment["PI_MUSE_ROOT"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return defaultHomeBase.appending(path: "metal4-banks", directoryHint: .isDirectory)
    }

    public static var assetsDir: URL {
        museRoot.appending(path: "assets", directoryHint: .isDirectory)
    }

    public static var variantsMetallib: URL {
        museRoot.appending(path: "assets/Variants.metallib", directoryHint: .notDirectory)
    }

    public static var packedQ8Dir: URL {
        museRoot.appending(path: "q8-bank", directoryHint: .isDirectory)
    }

    public static var defaultModelDir: URL {
        if let env = ProcessInfo.processInfo.environment["PI_MUSE_MODEL_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return modelFolder
    }

    public static var defaultZipBaseDir: URL {
        if let env = ProcessInfo.processInfo.environment["PI_MUSE_ZIP_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return museRoot
    }

    /// Resolve all Muse runtime paths, honoring an explicit `baseUrl` directory and environment overrides
    /// (`PI_MUSE_ROOT`, `PI_MUSE_MODEL_DIR`, `PI_MUSE_ZIP_DIR`, `PI_MUSE_CACHE_DIR`).
    public static func resolve(
        baseUrl: String? = nil,
        env: [String: String] = ProcessInfo.processInfo.environment,
        fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) }
    ) -> MuseResolvedPaths {
        let defaultRoot: URL = {
            if let e = env["PI_MUSE_ROOT"], !e.isEmpty {
                return URL(fileURLWithPath: e, isDirectory: true)
            }
            return defaultHomeBase.appending(path: "metal4-banks", directoryHint: .isDirectory)
        }()
        let fallbackModelDir: URL = {
            if let e = env["PI_MUSE_MODEL_DIR"], !e.isEmpty {
                return URL(fileURLWithPath: e, isDirectory: true)
            }
            return modelFolder
        }()
        let fallbackZipDir: URL = {
            if let e = env["PI_MUSE_ZIP_DIR"], !e.isEmpty {
                return URL(fileURLWithPath: e, isDirectory: true)
            }
            return defaultRoot
        }()

        let trimmed = baseUrl?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let explicitBase: URL? = trimmed.isEmpty ? nil : URL(fileURLWithPath: trimmed, isDirectory: true)

        let shardName = "model-00001-of-00004.safetensors"
        let baseIsWeightsDir = explicitBase.map { fileExists($0.appending(path: shardName).path) } ?? false

        let root: URL
        if let base = explicitBase, !baseIsWeightsDir {
            root = base
        } else {
            root = defaultRoot
        }

        func pickExisting(_ candidates: [URL], fallback: URL) -> URL {
            for candidate in candidates where fileExists(candidate.path) {
                return candidate
            }
            return fallback
        }

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let assets: URL
        let variants: URL
        let packedQ8: URL
        let resolvedModelDir: URL
        let resolvedZipBaseDir: URL

        if let base = explicitBase, baseIsWeightsDir {
            resolvedModelDir = base
            assets = pickExisting(
                [
                    base.appending(path: "assets", directoryHint: .isDirectory),
                    base.appending(path: "Assets", directoryHint: .isDirectory),
                    root.appending(path: "assets", directoryHint: .isDirectory),
                    root.appending(path: "NativeMuse/Assets", directoryHint: .isDirectory),
                ],
                fallback: root.appending(path: "assets", directoryHint: .isDirectory)
            )
            variants = pickExisting(
                [
                    base.appending(path: "assets/Variants.metallib", directoryHint: .notDirectory),
                    base.appending(path: "Variants.metallib", directoryHint: .notDirectory),
                    root.appending(path: "assets/Variants.metallib", directoryHint: .notDirectory),
                    root.appending(path: "Variants.metallib", directoryHint: .notDirectory),
                    cwd.appending(path: "Shaders/build/Variants.metallib", directoryHint: .notDirectory),
                ],
                fallback: root.appending(path: "assets/Variants.metallib", directoryHint: .notDirectory)
            )
            packedQ8 = pickExisting(
                [
                    base.appending(path: "q8-bank", directoryHint: .isDirectory),
                    base.appending(path: "bank", directoryHint: .isDirectory),
                    root.appending(path: "q8-bank", directoryHint: .isDirectory),
                    root.appending(path: "bank", directoryHint: .isDirectory),
                ],
                fallback: root.appending(path: "q8-bank", directoryHint: .isDirectory)
            )
            resolvedZipBaseDir = pickExisting(
                [
                    base,
                    root,
                    base.appending(path: "NativeMuse", directoryHint: .isDirectory),
                ].filter { fileExists($0.appending(path: "Muse-MMA-v1").path) },
                fallback: fallbackZipDir
            )
        } else {
            assets = pickExisting(
                [
                    root.appending(path: "assets", directoryHint: .isDirectory),
                    root.appending(path: "Assets", directoryHint: .isDirectory),
                    root.appending(path: "NativeMuse/Assets", directoryHint: .isDirectory),
                ],
                fallback: root.appending(path: "assets", directoryHint: .isDirectory)
            )
            variants = pickExisting(
                [
                    root.appending(path: "assets/Variants.metallib", directoryHint: .notDirectory),
                    root.appending(path: "Variants.metallib", directoryHint: .notDirectory),
                    root.appending(path: "r444/Variants.metallib", directoryHint: .notDirectory),
                    cwd.appending(path: "Shaders/build/Variants.metallib", directoryHint: .notDirectory),
                ],
                fallback: root.appending(path: "assets/Variants.metallib", directoryHint: .notDirectory)
            )
            packedQ8 = pickExisting(
                [
                    root.appending(path: "q8-bank", directoryHint: .isDirectory),
                    root.appending(path: "bank", directoryHint: .isDirectory),
                    root.appending(path: "r101/bank", directoryHint: .isDirectory),
                ],
                fallback: root.appending(path: "q8-bank", directoryHint: .isDirectory)
            )
            let nestedModelCandidates = [
                root.appending(path: "jangh2", directoryHint: .isDirectory),
                root.appending(path: "weights", directoryHint: .isDirectory),
                root.appending(path: "Muse-Glimmer-1.5-30B-JANGH2", directoryHint: .isDirectory),
            ].filter { fileExists($0.appending(path: shardName).path) }
            resolvedModelDir = nestedModelCandidates.first ?? fallbackModelDir

            let nestedZipCandidates = [
                root,
                root.appending(path: "NativeMuse", directoryHint: .isDirectory),
            ].filter { fileExists($0.appending(path: "Muse-MMA-v1").path) }
            resolvedZipBaseDir = nestedZipCandidates.first ?? fallbackZipDir
        }

        let cache: URL
        if let envCache = env["PI_MUSE_CACHE_DIR"], !envCache.isEmpty {
            cache = URL(fileURLWithPath: envCache, isDirectory: true)
        } else {
            cache = root.appending(path: "cache", directoryHint: .isDirectory)
        }

        return MuseResolvedPaths(
            museRoot: root,
            assetsDir: assets,
            variantsMetallib: variants,
            packedQ8Dir: packedQ8,
            modelDir: resolvedModelDir,
            zipBaseDir: resolvedZipBaseDir,
            cacheDir: cache
        )
    }
}

func museLogLine(_ s: String) {
    FileHandle.standardError.write(Data(("[MuseMetal4] " + s + "\n").utf8))
}

@available(macOS 26.0, *)
func diagnosticVerify(_ d: DirectDecoder, _ ids: [UInt32], _ round: Int) throws -> [UInt32] {
    let t = d.transport
    if t.experiment {
        t.fusion = true
        t.variant = ids.count == 8 ? 11 : 1
        t.parts = 8
    }
    defer {
        t.fusion = false
        t.variant = 0
        t.parts = 0
    }
    return try d.verifyBlock(ids)
}
