import AppKit
import Cocoa
import Carbon.HIToolbox
import ServiceManagement

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private var engineProcess: Process?
    private let palette = PaletteController()
    private let chat = ChatController()

    private let summarizeSystem = "You are an expert editor. Summarize the user's text into a concise paragraph that preserves the key points. Respond with only the summary."
    private let rewriteSystem = "You are an expert editor. Rewrite the user's text to be clearer, tighter, and more polished. Keep the meaning and language. Respond with only the rewritten text."
    private let completeSystem = "You are an expert writer. Continue the user's text naturally where it leaves off. Respond with only the continuation, no commentary."

    func applicationDidFinishLaunching(_ notification: Notification) {
        log("launch")
        setupStatusBar()
        launchEngine()
        NSApp.servicesProvider = self
        NSUpdateDynamicServices()
        installHotkeys()
        updateMenu()
        log("servicesProvider set; hotkeys registered via Carbon (no Accessibility required)")
    }

    private func log(_ s: String) {
        let path = "/tmp/assistant.log"
        let line = "\(Date()) [assistant] \(s)\n"
        var existing = (try? String(contentsOfFile: path)) ?? ""
        existing += line
        try? existing.write(toFile: path, atomically: true, encoding: String.Encoding.utf8)
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopEngine()
    }

    // MARK: - Status bar

    private func setupStatusBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            if let img = NSImage(systemSymbolName: "sparkles", accessibilityDescription: "Assistant") {
                img.isTemplate = true
                btn.image = img
            }
            btn.action = #selector(statusClicked)
            btn.target = self
        }
        updateMenu()
    }

    private func updateMenu() {
        let menu = NSMenu()
        // Primary: Option+Space (like Raycast/Alfred, never a system default). Keep Cmd+Shift+Space as alias.
        menu.addItem(NSMenuItem(title: "Quick Ask  (⌥Space or ⌘⇧Space)", action: #selector(showPalette), keyEquivalent: ""))
        menu.addItem(withTitle: "Open Chat", action: #selector(showChat), keyEquivalent: "")
        menu.addItem(withTitle: "Ask from Clipboard", action: #selector(askFromClipboard), keyEquivalent: "")
        menu.addItem(.separator())
        let loginEnabled = SMAppService.mainApp.status == .enabled
        let loginItem = NSMenuItem(title: "Start at Login", action: #selector(toggleLoginItem), keyEquivalent: "")
        loginItem.state = loginEnabled ? .on : .off
        menu.addItem(loginItem)
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit", action: #selector(quit), keyEquivalent: "q")
        statusItem.menu = menu
    }

    @objc private func statusClicked() {
        // menu shows automatically; nothing else needed
    }

    @objc private func showPalette() { palette.show() }
    @objc private func showChat() { palette.hide(); chat.show() }
    @objc private func askFromClipboard() {
        let t = NSPasteboard.general.string(forType: .string) ?? ""
        log("askFromClipboard: text length \(t.count)")
        if !t.isEmpty { palette.hide(); chat.askWithContext(t) }
    }
    @objc private func quit() { NSApp.terminate(nil) }

    /// Toggles the app as a login item via `SMAppService` (macOS 13+) so the
    /// engine — and the model it loads — can be warm before the user ever
    /// invokes Quick Ask, instead of paying the ~15-30s cold-load on first use.
    @objc private func toggleLoginItem() {
        do {
            if SMAppService.mainApp.status == .enabled {
                try SMAppService.mainApp.unregister()
                log("login item disabled")
            } else {
                try SMAppService.mainApp.register()
                log("login item enabled")
            }
        } catch {
            log("login item toggle failed: \(error)")
        }
        updateMenu()
    }

    // MARK: - Engine lifecycle

    private func enginePath() -> String? {
        guard let exe = Bundle.main.executableURL else { return nil }
        let dir = exe.deletingLastPathComponent()
        let primary = dir.appendingPathComponent("assistant-core").path
        if FileManager.default.fileExists(atPath: primary) { return primary }
        // Dev fallback: rust-core/target/release/assistant-core
        let fallback = dir.appendingPathComponent("../../rust-core/target/release/assistant-core").path
        if FileManager.default.fileExists(atPath: fallback) { return fallback }
        return nil
    }

    private func launchEngine() {
        guard let path = enginePath() else {
            NSLog("[assistant] assistant-core not found next to binary")
            return
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.standardOutput = nil
        proc.standardError = nil
        do {
            try proc.run()
            engineProcess = proc
            EngineClient.shared.waitUntilReady { ready in
                NSLog("[assistant] model ready: \(ready)")
            }
        } catch {
            NSLog("[assistant] failed to launch engine: \(error)")
        }
    }

    private func stopEngine() {
        if let proc = engineProcess, proc.isRunning {
            proc.terminate()
        }
        // Ensure the model server is gone too.
        let killer = Process()
        killer.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        killer.arguments = ["-f", "llama-server"]
        try? killer.run()
    }

    // MARK: - Services

    @objc func processText(_ pboard: NSPasteboard, userData: String?, error: NSErrorPointer) {
        guard let text = pboard.string(forType: .string), !text.isEmpty else { return }
        let action = userData ?? "ask"
        log("processText action=\(action) textLen=\(text.count)")
        switch action {
        case "ask":
            DispatchQueue.main.async { self.palette.hide(); self.chat.askWithContext(text) }
        case "summarize", "rewrite", "complete":
            let system = action == "summarize" ? summarizeSystem
                : action == "rewrite" ? rewriteSystem : completeSystem
            let out = EngineClient.shared.completeSync(message: text, system: system)
            log("processText transform done len=\(out.count)")
            pboard.clearContents()
            pboard.setString(out, forType: .string)
        default:
            break
        }
    }

    // MARK: - Global hotkeys
    // Primary: Option+Space (⌥Space) — like Raycast/Alfred, not a macOS default.
    // Aliases kept: Cmd+Shift+Space (⌘⇧Space) and Option+Shift+C (⌥⇧C).
    // Registered via Carbon's RegisterEventHotKey (see HotkeyManager), which
    // — unlike NSEvent global monitors — has never required Accessibility, so
    // these work immediately on every launch, even after an ad-hoc rebuild.
    private func installHotkeys() {
        let keySpace: UInt32 = 49
        let keyC: UInt32 = 8
        let optSpaceOK = HotkeyManager.shared.register(keyCode: keySpace, modifiers: UInt32(optionKey)) { [weak self] in
            self?.log("hotkey ⌥Space")
            self?.palette.show()
        }
        let cmdShiftSpaceOK = HotkeyManager.shared.register(keyCode: keySpace, modifiers: UInt32(cmdKey | shiftKey)) { [weak self] in
            self?.log("hotkey ⌘⇧Space")
            self?.palette.show()
        }
        let optShiftCOK = HotkeyManager.shared.register(keyCode: keyC, modifiers: UInt32(optionKey | shiftKey)) { [weak self] in
            self?.log("hotkey ⌥⇧C")
            let clip = NSPasteboard.general.string(forType: .string) ?? ""
            self?.palette.show(prefill: clip)
        }
        log("carbon hotkeys registered: ⌥Space=\(optSpaceOK) ⌘⇧Space=\(cmdShiftSpaceOK) ⌥⇧C=\(optShiftCOK)")
    }
}
