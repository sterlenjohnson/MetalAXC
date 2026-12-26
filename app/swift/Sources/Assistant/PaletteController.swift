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

/// Quick Ask: one frosted panel, nothing between the reader and the words.
///
/// This used to nest three frosted containers — the panel, a glass "pill"
/// around the input, and a bordered card around the answer — each with the same
/// material, the same white hairline, and its own rounded radius. Three shells
/// to hold two pieces of text. The prose now sits directly on the panel, the
/// input is marked by a single rule rather than boxed, and the only structure
/// left is the hairline dividing the two and the readout strip along the
/// bottom (see `ReadoutStrip`).
final class PaletteController: NSObject {
    let panel: NSPanel
    private let inputField: PaletteField
    private let outputView: NSTextView
    private let statusLabel: NSTextField
    private let readout = ReadoutStrip()
    private let inputRule = NSView()
    private let scroll = NSScrollView()
    private var shell: Glow.Shell?
    private var streaming = false
    /// Screen y of the panel's top edge, held fixed as the panel grows so the
    /// input line never moves out from under the cursor.
    private var panelTop: CGFloat = 0

    private static let inputRowHeight: CGFloat = 48
    /// Opens at the height of the input line and the readout, and grows to make
    /// room for an answer. A fixed tall panel is two-thirds empty until you ask
    /// something, which reads as a box waiting to be filled rather than a
    /// question waiting to be typed.
    private static let collapsedHeight: CGFloat = inputRowHeight + Metric.readoutHeight
    private static let expandedHeight: CGFloat = 320

    override init() {
        let rect = NSRect(x: 0, y: 0, width: 640, height: Self.expandedHeight)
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

        super.init()
        NotificationCenter.default.addObserver(forName: .palettePanelCancel, object: panel, queue: .main) { [weak self] _ in self?.hide() }

        let content = NSView(frame: rect)
        content.wantsLayer = true

        // --- Input row: a rule and a caret, not a box ---
        let rowY = rect.height - Self.inputRowHeight
        inputRule.wantsLayer = true
        inputRule.layer?.backgroundColor = NSColor.traceSilver.withAlphaComponent(0.55).cgColor
        inputRule.frame = NSRect(x: Metric.gutter, y: rowY + 13, width: Metric.ruleWidth, height: 22)
        inputRule.autoresizingMask = [.minYMargin]

        inputField.placeholderString = "ask"
        inputField.font = Type.input
        inputField.textColor = .labelColor
        inputField.drawsBackground = false
        inputField.isBordered = false
        inputField.focusRingType = .none
        inputField.target = self
        inputField.action = #selector(send)
        inputField.delegate = self
        inputField.onEscape = { [weak self] in self?.hide() }
        inputField.frame = NSRect(x: Metric.gutter + Metric.ruleIndent, y: rowY + 12,
                                  width: rect.width - Metric.gutter * 2 - Metric.ruleIndent, height: 24)
        inputField.autoresizingMask = [.width, .minYMargin]

        let divider = NSView(frame: NSRect(x: 0, y: rowY, width: rect.width, height: Metric.hairline))
        divider.wantsLayer = true
        divider.layer?.backgroundColor = NSColor.traceSilver.withAlphaComponent(0.22).cgColor
        divider.autoresizingMask = [.width, .minYMargin]

        // --- Answer: prose on the panel itself ---
        outputView.isEditable = false
        outputView.isSelectable = true
        outputView.drawsBackground = false
        outputView.backgroundColor = .clear
        outputView.textContainerInset = NSSize(width: Metric.gutter, height: 14)
        outputView.textContainer?.lineFragmentPadding = 0
        outputView.textContainer?.widthTracksTextView = true

        scroll.frame = NSRect(x: 0, y: Metric.readoutHeight, width: rect.width,
                              height: rowY - Metric.readoutHeight)
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.documentView = outputView
        scroll.autoresizingMask = [.width, .height]

        // Status sits in the prose register, above the readout, and is empty
        // until there is something true to say.
        statusLabel.font = Type.meta
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.frame = NSRect(x: Metric.gutter, y: Metric.readoutHeight + 4,
                                   width: rect.width - Metric.gutter * 2, height: 14)
        statusLabel.autoresizingMask = [.width]

        readout.frame = NSRect(x: 0, y: 0, width: rect.width, height: Metric.readoutHeight)
        readout.autoresizingMask = [.width]

        panel.contentView = content
        shell = Glow.apply(to: panel, content: content, radius: Metric.panelRadius)
        for v in [inputRule, inputField, divider, scroll, statusLabel, readout] as [NSView] {
            content.addSubview(v, positioned: .above, relativeTo: nil)
        }
        showPlaceholder()
    }

    /// An empty panel is an invitation to act, so it names what the thing is
    /// for rather than sitting blank or apologising for having no content.
    private func showPlaceholder() {
        setProse("Ask the model on this machine anything. The answer is copied to the clipboard when it finishes.",
                 color: .tertiaryLabelColor)
    }

    private func setProse(_ text: String, color: NSColor = .labelColor) {
        outputView.textStorage?.setAttributedString(NSAttributedString(string: text, attributes: [
            .font: Type.body,
            .foregroundColor: color,
            .paragraphStyle: Type.prose(),
        ]))
    }

    private func appendProse(_ text: String) {
        outputView.textStorage?.append(NSAttributedString(string: text, attributes: [
            .font: Type.body,
            .foregroundColor: NSColor.labelColor,
            .paragraphStyle: Type.prose(),
        ]))
    }

    func show(prefill: String? = nil) {
        if let p = prefill, !p.isEmpty {
            inputField.stringValue = p
        }
        // Sit where the expanded panel would be centred, then open collapsed
        // from that same top edge, so growing pushes downward into empty space.
        let visible = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame ?? .zero
        panelTop = visible.midY + Self.expandedHeight / 2
        var frame = panel.frame
        frame.origin.x = visible.midX - frame.width / 2
        panel.setFrame(frame, display: false)
        setPanelHeight(Self.collapsedHeight, animated: false)
        showPlaceholder()
        statusLabel.stringValue = ""
        panel.orderFrontRegardless()
        panel.makeKeyAndOrderFront(nil)
        panel.makeFirstResponder(inputField)
        // Deliberately no screen glow here: opening a window is not the engine
        // working, and a full-display ring on every ⌥Space spends the signal.
    }

    func hide() {
        panel.orderOut(nil)
        if streaming { finishStreaming() }
        ScreenGlow.shared.hide()
    }

    private func setPanelHeight(_ height: CGFloat, animated: Bool) {
        var frame = panel.frame
        frame.origin.y = panelTop - height
        frame.size.height = height
        let animate = animated && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        panel.setFrame(frame, display: true, animate: animate)
        scroll.isHidden = height <= Self.collapsedHeight
        statusLabel.isHidden = scroll.isHidden
    }

    @objc private func send() {
        guard !streaming else { return }
        let q = inputField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        streaming = true
        inputField.stringValue = ""
        setProse("")
        statusLabel.stringValue = ""
        setPanelHeight(Self.expandedHeight, animated: true)
        beginStreaming()

        EngineClient.shared.streamChat(message: q, maxTokens: 600,
            onToken: { [weak self] t in
                guard let self else { return }
                self.readout.countToken()
                self.appendProse(t)
                self.outputView.scrollToEndOfDocument(nil)
            },
            onDone: { [weak self] full in
                guard let self else { return }
                self.finishStreaming()
                if full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    // Say what happened and what to do, in the interface's voice.
                    self.setProse("The engine returned nothing. Press ↵ to send it again.",
                                  color: .secondaryLabelColor)
                    self.statusLabel.stringValue = ""
                } else {
                    self.statusLabel.stringValue = "Copied — ⌘V to paste"
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(full, forType: .string)
                }
            })
    }

    /// Cyan, the breathing ring, and the screen glow all switch on together and
    /// only here — they are one signal with one meaning.
    private func beginStreaming() {
        readout.begin()
        shell?.isActive = true
        inputRule.layer?.backgroundColor = NSColor.diodeCyan.cgColor
        ScreenGlow.shared.show()
    }

    private func finishStreaming() {
        streaming = false
        readout.end()
        shell?.isActive = false
        inputRule.layer?.backgroundColor = NSColor.traceSilver.withAlphaComponent(0.55).cgColor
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
