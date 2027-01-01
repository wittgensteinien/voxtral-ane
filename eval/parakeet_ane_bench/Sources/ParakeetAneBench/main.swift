import Darwin
import FluidAudio
import Foundation

struct AsrModelsBox: @unchecked Sendable {
    let models: AsrModels
}

struct RunMetric: Codable {
    let index: Int
    let start_unix: Double
    let end_unix: Double
    let wall_seconds: Double
    let processing_time: Double
    let rtf: Double
    let rtfx: Double
    let text: String
    let confidence: Float
    let token_count: Int
}

struct PowerBurstMetric: Codable {
    let count: Int
    let start_unix: Double
    let end_unix: Double
    let total_seconds: Double
    let mean_wall_seconds: Double
    let texts_identical: Bool
}

struct BenchCaseReport: Codable {
    let schema: String
    let model: String
    let fluidaudio_version: String
    let encoder_precision: String
    let case_name: String
    let audio_seconds: Double
    let model_cache_dir: String
    let model_cache_bytes: Int64
    let load_seconds: Double
    let cold_wall_seconds: Double
    let warmup_wall_seconds: Double
    let warmup_text: String
    let runs_requested: Int
    let runs: [RunMetric]
    let median_wall_seconds: Double
    let min_wall_seconds: Double
    let max_wall_seconds: Double
    let median_rtf: Double
    let median_rtfx: Double
    let texts_identical_across_runs: Bool
    let text: String
    let power_burst: PowerBurstMetric?
    let max_rss_bytes: Int64
}

struct ManifestClipInput: Codable {
    let name: String?
    let wav: String
    let duration_seconds: Double?
    let transcript: String?
    let kind: String?
}

struct ManifestInput: Codable {
    let clips: [String: ManifestClipInput]
}

struct BatchClipMetric: Codable {
    let clip: String
    let wav: String
    let audio_seconds: Double
    let wall_seconds: Double
    let processing_time: Double
    let rtf: Double
    let rtfx: Double
    let text: String
    let confidence: Float
    let token_count: Int
    let truth: String?
}

struct BatchReport: Codable {
    let schema: String
    let model: String
    let fluidaudio_version: String
    let encoder_precision: String
    let model_cache_dir: String
    let model_cache_bytes: Int64
    let load_seconds: Double
    let warmup_seconds: Double
    let total_audio_seconds: Double
    let total_wall_seconds: Double
    let overall_rtf: Double
    let overall_rtfx: Double
    let median_clip_wall_seconds: Double
    let median_clip_rtf: Double
    let median_clip_rtfx: Double
    let max_rss_bytes: Int64
    let clips: [BatchClipMetric]
}

func currentMaxRssBytes() -> Int64 {
    var usage = rusage()
    guard getrusage(RUSAGE_SELF, &usage) == 0 else { return 0 }
    // On macOS, ru_maxrss is reported in bytes.
    return Int64(usage.ru_maxrss)
}

func directorySizeBytes(_ url: URL) -> Int64 {
    let fm = FileManager.default
    guard let enumerator = fm.enumerator(
        at: url,
        includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
        options: [],
        errorHandler: nil
    ) else {
        return 0
    }
    var total: Int64 = 0
    for case let fileURL as URL in enumerator {
        if let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
           vals.isRegularFile == true,
           let size = vals.fileSize {
            total += Int64(size)
        }
    }
    return total
}

func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0.0 }
    let sorted = values.sorted()
    let mid = sorted.count / 2
    if sorted.count % 2 == 0 {
        return (sorted[mid - 1] + sorted[mid]) / 2.0
    }
    return sorted[mid]
}

func writeJSON<T: Encodable>(_ value: T, to path: String) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(value)
    let outURL = URL(fileURLWithPath: path)
    try FileManager.default.createDirectory(
        at: outURL.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )
    try data.write(to: outURL, options: [.atomic])
}

func parseFlag(_ args: [String], _ name: String) -> String? {
    guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}

func maskHome(_ path: String) -> String {
    let home = NSHomeDirectory()
    if !home.isEmpty && path.hasPrefix(home) {
        return "~" + path.dropFirst(home.count)
    }
    return path
}

func runOne(
    manager: AsrManager,
    box: AsrModelsBox,
    wavURL: URL
) async throws -> (result: ASRResult, startUnix: Double, endUnix: Double, wallSeconds: Double) {
    try await manager.loadModels(box.models)
    var decoderState = TdtDecoderState.make(decoderLayers: await manager.decoderLayerCount)
    let startUnix = Date().timeIntervalSince1970
    let t0 = ContinuousClock.now
    let result = try await manager.transcribe(wavURL, decoderState: &decoderState, language: nil)
    let elapsed = t0.duration(to: .now)
    let endUnix = Date().timeIntervalSince1970
    let wallSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
    return (result, startUnix, endUnix, wallSeconds)
}

@main
struct ParakeetAneBench {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let command = args.first else {
            fputs("Usage: parakeet-ane-bench <download|bench-case|batch-manifest> [options]\n", stderr)
            exit(2)
        }
        do {
            switch command {
            case "download":
                try await handleDownload()
            case "bench-case":
                try await handleBenchCase(Array(args.dropFirst()))
            case "batch-manifest":
                try await handleBatchManifest(Array(args.dropFirst()))
            default:
                fputs("Unknown command: \(command)\n", stderr)
                exit(2)
            }
        } catch {
            fputs("Error: \(error)\n", stderr)
            exit(1)
        }
    }

    static func handleDownload() async throws {
        let t0 = ContinuousClock.now
        let models = try await AsrModels.downloadAndLoad(version: .v3)
        let elapsed = t0.duration(to: .now)
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        let cacheDir = AsrModels.defaultCacheDirectory(for: .v3)
        let sizeBytes = directorySizeBytes(cacheDir)
        let _ = models
        print("cache_dir=\(maskHome(cacheDir.path))")
        print("cache_bytes=\(sizeBytes)")
        print(String(format: "cache_mib=%.2f", Double(sizeBytes) / (1024.0 * 1024.0)))
        print(String(format: "download_and_load_seconds=%.3f", seconds))
    }

    static func handleBenchCase(_ args: [String]) async throws {
        guard let wavPath = parseFlag(args, "--wav"),
              let caseName = parseFlag(args, "--case"),
              let outputPath = parseFlag(args, "--output") else {
            fputs("bench-case requires --wav, --case, --output\n", stderr)
            exit(2)
        }
        let runsRequested = Int(parseFlag(args, "--runs") ?? "10") ?? 10
        let powerBurstMinSeconds = Double(parseFlag(args, "--power-burst-min-seconds") ?? "0") ?? 0.0
        let parentStartUnix = Double(parseFlag(args, "--parent-start-unix") ?? "") ?? Date().timeIntervalSince1970

        let tLoad0 = ContinuousClock.now
        let models = try await AsrModels.downloadAndLoad(version: .v3)
        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        let loadElapsed = tLoad0.duration(to: .now)
        let loadSeconds = Double(loadElapsed.components.seconds) + Double(loadElapsed.components.attoseconds) * 1e-18
        let box = AsrModelsBox(models: models)

        let cacheDir = AsrModels.defaultCacheDirectory(for: .v3)
        let cacheBytes = directorySizeBytes(cacheDir)
        let wavURL = URL(fileURLWithPath: wavPath)

        // Warmup run (excluded from hot median; defines cold_wall_seconds)
        let warmup = try await runOne(manager: manager, box: box, wavURL: wavURL)
        let coldWallSeconds = warmup.endUnix - parentStartUnix
        let audioSeconds = warmup.result.duration

        // Hot runs for latency distribution
        var runMetrics: [RunMetric] = []
        runMetrics.reserveCapacity(runsRequested)
        for i in 0..<runsRequested {
            let run = try await runOne(manager: manager, box: box, wavURL: wavURL)
            let rtf = audioSeconds > 0 ? run.wallSeconds / audioSeconds : 0.0
            let rtfx = run.wallSeconds > 0 ? audioSeconds / run.wallSeconds : 0.0
            runMetrics.append(
                RunMetric(
                    index: i,
                    start_unix: run.startUnix,
                    end_unix: run.endUnix,
                    wall_seconds: run.wallSeconds,
                    processing_time: run.result.processingTime,
                    rtf: rtf,
                    rtfx: rtfx,
                    text: run.result.text,
                    confidence: run.result.confidence,
                    token_count: run.result.tokenTimings?.count ?? 0
                )
            )
        }

        // Optional sustained hot burst for accurate powermetrics alignment
        var burstMetric: PowerBurstMetric? = nil
        if powerBurstMinSeconds > 0.0 {
            let burstStartUnix = Date().timeIntervalSince1970
            let tBurst0 = ContinuousClock.now
            var burstCount = 0
            var burstTexts = Set<String>()
            while true {
                let run = try await runOne(manager: manager, box: box, wavURL: wavURL)
                burstCount += 1
                burstTexts.insert(run.result.text)
                let elapsed = tBurst0.duration(to: .now)
                let secs = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
                if secs >= powerBurstMinSeconds && burstCount >= 3 {
                    let burstEndUnix = Date().timeIntervalSince1970
                    burstMetric = PowerBurstMetric(
                        count: burstCount,
                        start_unix: burstStartUnix,
                        end_unix: burstEndUnix,
                        total_seconds: secs,
                        mean_wall_seconds: secs / Double(burstCount),
                        texts_identical: burstTexts.count == 1
                    )
                    break
                }
            }
        }

        let walls = runMetrics.map(\.wall_seconds)
        let medWall = median(walls)
        let minWall = walls.min() ?? 0.0
        let maxWall = walls.max() ?? 0.0
        let medRtf = audioSeconds > 0 ? medWall / audioSeconds : 0.0
        let medRtfx = medWall > 0 ? audioSeconds / medWall : 0.0
        let uniqueTexts = Set(runMetrics.map(\.text))

        let report = BenchCaseReport(
            schema: "parakeet-ane-bench/1",
            model: "parakeet-tdt-0.6b-v3-coreml",
            fluidaudio_version: "0.18.8",
            encoder_precision: "int8",
            case_name: caseName,
            audio_seconds: audioSeconds,
            model_cache_dir: maskHome(cacheDir.path),
            model_cache_bytes: cacheBytes,
            load_seconds: loadSeconds,
            cold_wall_seconds: coldWallSeconds,
            warmup_wall_seconds: warmup.wallSeconds,
            warmup_text: warmup.result.text,
            runs_requested: runsRequested,
            runs: runMetrics,
            median_wall_seconds: medWall,
            min_wall_seconds: minWall,
            max_wall_seconds: maxWall,
            median_rtf: medRtf,
            median_rtfx: medRtfx,
            texts_identical_across_runs: uniqueTexts.count == 1,
            text: runMetrics.first?.text ?? warmup.result.text,
            power_burst: burstMetric,
            max_rss_bytes: currentMaxRssBytes()
        )
        try writeJSON(report, to: outputPath)
        print(
            String(
                format: "case=%@ audio=%.2fs median=%.4fs rtf=%.4f rtfx=%.1fx rss=%.1fMiB",
                caseName,
                audioSeconds,
                medWall,
                medRtf,
                medRtfx,
                Double(report.max_rss_bytes) / (1024.0 * 1024.0)
            )
        )
    }

    static func handleBatchManifest(_ args: [String]) async throws {
        guard let manifestPath = parseFlag(args, "--manifest"),
              let outputPath = parseFlag(args, "--output") else {
            fputs("batch-manifest requires --manifest, --output\n", stderr)
            exit(2)
        }
        let manifestURL = URL(fileURLWithPath: manifestPath)
        let manifestDir = manifestURL.deletingLastPathComponent()
        let data = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(ManifestInput.self, from: data)
        let sortedNames = manifest.clips.keys.sorted()
        guard !sortedNames.isEmpty else {
            fputs("Manifest has no clips\n", stderr)
            exit(1)
        }

        let tLoad0 = ContinuousClock.now
        let models = try await AsrModels.downloadAndLoad(version: .v3)
        let manager = AsrManager(config: .default)
        try await manager.loadModels(models)
        let loadElapsed = tLoad0.duration(to: .now)
        let loadSeconds = Double(loadElapsed.components.seconds) + Double(loadElapsed.components.attoseconds) * 1e-18
        let box = AsrModelsBox(models: models)

        let cacheDir = AsrModels.defaultCacheDirectory(for: .v3)
        let cacheBytes = directorySizeBytes(cacheDir)

        // Warmup on first clip (excluded from measured pass)
        let firstClip = manifest.clips[sortedNames[0]]!
        let firstURL = manifestDir.appendingPathComponent(firstClip.wav)
        let warmup = try await runOne(manager: manager, box: box, wavURL: firstURL)

        var clipMetrics: [BatchClipMetric] = []
        clipMetrics.reserveCapacity(sortedNames.count)
        var totalAudio = 0.0
        var totalWall = 0.0

        for name in sortedNames {
            let clip = manifest.clips[name]!
            let wavURL = manifestDir.appendingPathComponent(clip.wav)
            let run = try await runOne(manager: manager, box: box, wavURL: wavURL)
            let dur = run.result.duration
            let rtf = dur > 0 ? run.wallSeconds / dur : 0.0
            let rtfx = run.wallSeconds > 0 ? dur / run.wallSeconds : 0.0
            totalAudio += dur
            totalWall += run.wallSeconds
            clipMetrics.append(
                BatchClipMetric(
                    clip: name,
                    wav: clip.wav,
                    audio_seconds: dur,
                    wall_seconds: run.wallSeconds,
                    processing_time: run.result.processingTime,
                    rtf: rtf,
                    rtfx: rtfx,
                    text: run.result.text,
                    confidence: run.result.confidence,
                    token_count: run.result.tokenTimings?.count ?? 0,
                    truth: clip.transcript
                )
            )
        }

        let walls = clipMetrics.map(\.wall_seconds)
        let rtfs = clipMetrics.map(\.rtf)
        let rtfxs = clipMetrics.map(\.rtfx)
        let report = BatchReport(
            schema: "parakeet-ane-batch/1",
            model: "parakeet-tdt-0.6b-v3-coreml",
            fluidaudio_version: "0.18.8",
            encoder_precision: "int8",
            model_cache_dir: maskHome(cacheDir.path),
            model_cache_bytes: cacheBytes,
            load_seconds: loadSeconds,
            warmup_seconds: warmup.wallSeconds,
            total_audio_seconds: totalAudio,
            total_wall_seconds: totalWall,
            overall_rtf: totalAudio > 0 ? totalWall / totalAudio : 0.0,
            overall_rtfx: totalWall > 0 ? totalAudio / totalWall : 0.0,
            median_clip_wall_seconds: median(walls),
            median_clip_rtf: median(rtfs),
            median_clip_rtfx: median(rtfxs),
            max_rss_bytes: currentMaxRssBytes(),
            clips: clipMetrics
        )
        try writeJSON(report, to: outputPath)
        print(
            String(
                format: "batch clips=%d audio=%.1fs wall=%.2fs rtfx=%.1fx rss=%.1fMiB",
                clipMetrics.count,
                totalAudio,
                totalWall,
                report.overall_rtfx,
                Double(report.max_rss_bytes) / (1024.0 * 1024.0)
            )
        )
    }
}
