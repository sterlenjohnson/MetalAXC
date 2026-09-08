import Cocoa

final class PalettePanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
    override func cancelOperation(_ sender: Any?) {
        NotificationCenter.default.post(name: .palettePanelCancel, object: self)
    }
}

extension Notification.Name {
    static let palettePanelCancel = Notification.Name("palettePanelCancel")
}

/// Floating Ask palette — Apple Intelligence / Liquid Glass edition.
/// Glass pill input with sparkles, frosted card for the answer, rainbow edge glow.
final class PaletteController: NSObject {
    let panel: NSPanel
    private let inputField: PaletteField
    private let outputView: NSTextView!
    private let statusLabel: NSTextField!
    private let card: NSVisualEffectView!
    private var streaming = false
    private var thinkingTimer: Timer?
    private var thinkingDots = 0

    override init() {
        let rect = NSRect(x: 0, y: 0, width: 640, height: 260)
        panel = PalettePanel(contentRect: rect,
                             styleMask: [.borderless, .nonactivatingPanel],
                             backing: .buffered,
                             defer: true)
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isFloatingPanel = true
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = true
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true

        inputField = PaletteField(frame: .zero)
        outputView = NSTextView()
        statusLabel = NSTextField(labelWithString: "")
        card = NSVisualEffectView(frame: .zero)

        super.init()
        NotificationCenter.default.addObserver(forName: .palettePanelCancel, object: panel, queue: .main) { [weak self] _ in self?.hide() }

        let content = NSView(frame: rect)
        content.wantsLayer = true

        // --- Branding row ---
        let brand = NSTextField(labelWithString: "  ✦  Apple Intelligence  —  Ask anything")
        brand.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        brand.textColor = NSColor.secondaryLabelColor
        brand.frame = NSRect(x: 18, y: rect.height - 22, width: rect.width - 36, height: 14)
        brand.alignment = .left

        // --- Input pill: vibrant glass ---
        let pill = NSVisualEffectView(frame: .zero)
        pill.material = .popover
        pill.blendingMode = .withinWindow
        pill.state = .active
        pill.appearance = NSAppearance(named: .aqua)
        pill.wantsLayer = true
        pill.layer?.cornerRadius = 14
        pill.layer?.masksToBounds = true
        pill.layer?.borderWidth = 0.5
        pill.layer?.borderColor = NSColor.white.withAlphaComponent(0.5).cgColor
        let pillPad: CGFloat = 14
        pill.frame = NSRect(x: pillPad, y: rect.height - 62, width: rect.width - 2 * pillPad, height: 38)
        pill.autoresizingMask = [.width, .minYMargin]

        // Sparkles icon inside pill
        let icon = NSImageView(frame: NSRect(x: 10, y: 8, width: 22, height: 22))
        if let img = NSImage(systemSymbolName: "sparkles", accessibilityDescription: nil) {
            let cfg = NSImage.SymbolConfiguration(pointSize: 14, weight: .medium)
            icon.image = img.withSymbolConfiguration(cfg)
            icon.contentTintColor = NSColor.systemPurple
        }
        pill.addSubview(icon)

        inputField.placeholderString = "Ask anything —  ↵ send   ·   Esc to close"
        inputField.bezelStyle = .roundedBezel
        inputField.font = NSFont.systemFont(ofSize: 15, weight: .regular)
        inputField.textColor = NSColor.labelColor
        inputField.drawsBackground = false
        inputField.isBordered = false
        inputField.focusRingType = .none
        inputField.target = self
        inputField.action = #selector(send)
        inputField.delegate = self
        inputField.onEscape = { [weak self] in self?.hide() }
        // inside pill, inset after icon
        inputField.frame = NSRect(x: 36, y: 7, width: pill.frame.width - 46, height: 24)
        inputField.autoresizingMask = [.width, .height]
        pill.addSubview(inputField)

        // --- Answer card: frosted, rounded ---
        card.material = .popover
        card.blendingMode = .withinWindow
        card.state = .active
        card.appearance = NSAppearance(named: .aqua)
        card.wantsLayer = true
        card.layer?.cornerRadius = 12
        card.layer?.masksToBounds = true
        card.layer?.borderWidth = 0.5
        card.layer?.borderColor = NSColor.white.withAlphaComponent(0.45).cgColor
        // subtle inner shadow via layer shadow is enough
        let cardPad: CGFloat = 14
        card.frame = NSRect(x: cardPad, y: 28, width: rect.width - 2 * cardPad, height: rect.height - 62 - cardPad - 28)
        card.autoresizingMask = [.width, .height]

        outputView.isEditable = false
        outputView.isSelectable = true
        outputView.font = NSFont.systemFont(ofSize: 13.5)
        outputView.textColor = NSColor.labelColor
        outputView.drawsBackground = false
        outputView.backgroundColor = .clear
        outputView.textContainerInset = NSSize(width: 12, height: 10)

        statusLabel.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.frame = NSRect(x: cardPad + 4, y: 8, width: rect.width - 2 * cardPad - 8, height: 14)
        statusLabel.alignment = .left

        let scroll = NSScrollView(frame: .zero)
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.documentView = outputView
        scroll.frame = NSRect(x: 6, y: 6, width: card.frame.width - 12, height: card.frame.height - 12)
        scroll.autoresizingMask = [.width, .height]
        card.addSubview(scroll)

        content.addSubview(brand)
        content.addSubview(pill)
        content.addSubview(card)
        content.addSubview(statusLabel)
        panel.contentView = content
        // Light Liquid Glass shell + rainbow ring + specular highlight
        Glow.apply(to: panel, content: content, radius: 16, borderWidth: 2.4, style: .light)
        // Keep pill/card above the glow's VEView (which is .below)
        content.addSubview(pill, positioned: .above, relativeTo: nil)
        content.addSubview(card, positioned: .above, relativeTo: nil)
        content.addSubview(brand, positioned: .above, relativeTo: nil)
    }

    func show(prefill: String? = nil) {
        if let p = prefill, !p.isEmpty {
            inputField.stringValue = p
        }
        panel.orderFrontRegardless()
        panel.center()
        panel.makeKeyAndOrderFront(nil)
        panel.makeFirstResponder(inputField)
        ScreenGlow.shared.flash(duration: 2.6)
    }

    func hide() {
        panel.orderOut(nil)
        if streaming { stopThinking() }
        ScreenGlow.shared.hide()
    }

    @objc private func send() {
        guard !streaming else { return }
        let q = inputField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        streaming = true
        inputField.stringValue = ""
        outputView.string = ""
        startThinking()

        EngineClient.shared.streamChat(message: q, maxTokens: 600,
            onToken: { [weak self] t in
                guard let self else { return }
                if self.thinkingTimer != nil { self.stopThinking(); self.outputView.string = "" }
                self.outputView.string += t
                self.outputView.scrollToEndOfDocument(nil)
            },
            onDone: { [weak self] full in
                guard let self else { return }
                self.stopThinking()
                self.streaming = false
                if full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    self.statusLabel.stringValue = "⚠️ No response"
                    self.statusLabel.textColor = .systemOrange
                } else {
                    self.statusLabel.stringValue = "✓ Copied to clipboard — ⌘V to paste"
                    self.statusLabel.textColor = .systemGreen
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(full, forType: .string)
                }
            })
    }

    private func startThinking() {
        stopThinking()
        thinkingDots = 0
        statusLabel.textColor = .systemPurple
        statusLabel.stringValue = "✦ Thinking"
        ScreenGlow.shared.show()
        thinkingTimer = Timer.scheduledTimer(withTimeInterval: 0.32, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.thinkingDots = (self.thinkingDots + 1) % 4
            let dots = String(repeating: ".", count: self.thinkingDots)
            self.statusLabel.stringValue = "✦ Thinking\(dots)"
        }
    }
    private func stopThinking() {
        thinkingTimer?.invalidate()
        thinkingTimer = nil
        ScreenGlow.shared.hide()
    }
}

/// NSTextField that reports Escape so the palette can close itself.
final class PaletteField: NSTextField {
    var onEscape: (() -> Void)?
    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 {
            onEscape?()
            return
        }
        super.keyDown(with: event)
    }
    override func cancelOperation(_ sender: Any?) {
        onEscape?()
    }
}

// MARK: - Esc handling via field editor delegate
extension PaletteController: NSTextFieldDelegate {
    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
            hide()
            return true
        }
        return false
    }
}
