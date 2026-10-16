import Foundation

/// Talks to the PowerGovernor app's command-line surface so the assistant can
/// report — and optionally moderate — the thermals of a sustained model load.
///
/// On this machine a full-GPU llama-server run is the longest sustained load
/// the laptop ever sees, and the 5600M and the CPU package share one cooling
/// system. PowerGovernor already owns SMC access, fan reads, and the PL1/PL2
/// profiles; this client borrows those rather than opening the SMC a second
/// time from an unprivileged app.
///
/// Two rules shape everything here:
///
/// 1. **Read-only unless asked.** Nothing changes a system setting unless the
///    user turned on "Keep Cool While Engine Runs", and whatever was in place
///    before is put back when the engine stops.
/// 2. **Every call is time-bounded.** A PowerGovernor older than its control
///    surface does not reject an unknown verb — it falls through and launches a
///    second menu-bar instance. Unbounded, a telemetry read would hang the app
///    and leave that instance running.
final class PowerGovernor {
    static let shared = PowerGovernor()

    struct Thermals {
        var cpuCelsius: Double?
        var gpuCelsius: Double?
        var fanRPMs: [Int]
        var cpuWatts: Double?
        var gpuWatts: Double?

        /// A single status-menu line, naming only what the SMC actually
        /// reported. Nil when it reported nothing worth showing.
        var menuText: String? {
            var parts: [String] = []
            if let cpu = cpuCelsius { parts.append(String(format: "CPU %.0f°", cpu)) }
            if let gpu = gpuCelsius { parts.append(String(format: "GPU %.0f°", gpu)) }
            if !fanRPMs.isEmpty {
                let average = fanRPMs.reduce(0, +) / fanRPMs.count
                parts.append("Fans \(average) rpm")
            }
            return parts.isEmpty ? nil : parts.joined(separator: "  ·  ")
        }
    }

    /// User-visible switch for the one thing here that writes.
    static let keepCoolDefaultsKey = "keepCoolWhileEngineRuns"

    private let queue = DispatchQueue(label: "assistant.powergovernor")
    private let timeout: TimeInterval = 15
    /// The profile to hand back when the engine stops. Non-nil only while this
    /// app is the one holding a changed profile.
    private var heldProfile: String?

    private(set) lazy var executablePath: String? = Self.discover()

    var isAvailable: Bool { executablePath != nil }

    private static func discover() -> String? {
        if let override = ProcessInfo.processInfo.environment["POWER_GOVERNOR"],
           FileManager.default.isExecutableFile(atPath: override) {
            return override
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/Applications/PowerGovernor.app/Contents/MacOS/PowerGovernor",
            "/Applications/PowerGovernor.app/Contents/MacOS/PowerGovernor"
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    // MARK: - Reading

    /// Reads thermals off the main thread and calls back on it. Never throws
    /// and never blocks the UI: an unavailable or unresponsive PowerGovernor
    /// simply reports nothing.
    func readThermals(_ completion: @escaping (Thermals?) -> Void) {
        queue.async {
            let output = self.run(["--hardware-status"])
            let thermals = output.map(Self.parseThermals)
            DispatchQueue.main.async { completion(thermals) }
        }
    }

    static func parseThermals(_ report: String) -> Thermals {
        var thermals = Thermals(cpuCelsius: nil, gpuCelsius: nil, fanRPMs: [], cpuWatts: nil, gpuWatts: nil)
        for line in report.split(separator: "\n") {
            if line.hasPrefix("temps=") {
                // temps=CPU:56.8, GPU:54.9, Battery:38.2
                for sensor in line.dropFirst("temps=".count).components(separatedBy: ", ") {
                    let pair = sensor.components(separatedBy: ":")
                    guard pair.count == 2, let value = Double(pair[1]) else { continue }
                    if pair[0] == "CPU" { thermals.cpuCelsius = value }
                    if pair[0] == "GPU" { thermals.gpuCelsius = value }
                }
            } else if line.hasPrefix("fans=") {
                // fans=Fan 1:4007, Fan 2:4006 — a fan whose RPM is "-" is skipped
                // rather than counted as a stopped fan.
                for fan in line.dropFirst("fans=".count).components(separatedBy: ", ") {
                    guard let rpm = fan.components(separatedBy: ":").last.flatMap({ Int($0) }) else { continue }
                    thermals.fanRPMs.append(rpm)
                }
            } else if line.hasPrefix("cpuWatts=") {
                // cpuWatts=3.95 gpuWatts=6.00 gpuActivity=3.0
                for field in line.components(separatedBy: " ") {
                    let pair = field.components(separatedBy: "=")
                    guard pair.count == 2, let value = Double(pair[1]) else { continue }
                    if pair[0] == "cpuWatts" { thermals.cpuWatts = value }
                    if pair[0] == "gpuWatts" { thermals.gpuWatts = value }
                }
            }
        }
        return thermals
    }

    private func currentProfile() -> String? {
        guard let output = run(["--status"]) else { return nil }
        for line in output.split(separator: "\n") where line.hasPrefix("acProfile=") {
            return String(line.dropFirst("acProfile=".count))
        }
        return nil
    }

    // MARK: - Holding a profile

    /// Asks for `profile` while the engine is loaded, remembering what to put
    /// back. Does nothing unless the user enabled it.
    ///
    /// A profile that cannot be read is a profile that cannot be restored, so
    /// this refuses rather than leaving the machine clamped after the app
    /// quits — the same rule the benchmark harness follows.
    func holdCoolProfile(_ profile: String = "cool", log: @escaping (String) -> Void) {
        guard isAvailable, heldProfile == nil else { return }
        guard UserDefaults.standard.bool(forKey: Self.keepCoolDefaultsKey) else { return }
        queue.async {
            guard let previous = self.currentProfile() else {
                log("power: current profile unreadable; not changing one it could not restore")
                return
            }
            guard previous != profile else {
                log("power: already on the \(profile) profile")
                return
            }
            guard self.run(["--profile", profile]) != nil else {
                log("power: PowerGovernor refused the \(profile) profile")
                return
            }
            self.heldProfile = previous
            log("power: held \(profile) for the engine (was \(previous))")
        }
    }

    /// Hands the profile back. Synchronous, because the one caller that must
    /// not miss it is app termination, where an async hop would never run.
    func releaseProfile(log: (String) -> Void) {
        queue.sync {
            guard let previous = self.heldProfile else { return }
            self.heldProfile = nil
            if self.run(["--profile", previous]) != nil {
                log("power: restored the \(previous) profile")
            } else {
                log("power: could not restore \(previous); set it from the PowerGovernor menu")
            }
        }
    }

    // MARK: - Bounded invocation

    /// Runs PowerGovernor and returns its stdout, or nil if it failed or did
    /// not answer within `timeout`. A process that outlives the bound is killed:
    /// an old build would otherwise sit there as a stray menu-bar app.
    private func run(_ arguments: [String]) -> String? {
        guard let path = executablePath else { return nil }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            return nil
        }

        // Read on a second thread: a process that fills the pipe buffer while
        // we wait on it would deadlock against a plain waitUntilExit.
        var data = Data()
        let reader = DispatchWorkItem { data = pipe.fileHandleForReading.readDataToEndOfFile() }
        DispatchQueue.global().async(execute: reader)

        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            usleep(50_000)
        }
        if process.isRunning {
            process.terminate()
            usleep(200_000)
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            _ = reader.wait(timeout: .now() + 1)
            return nil
        }
        _ = reader.wait(timeout: .now() + 1)
        guard process.terminationStatus == 0 else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
