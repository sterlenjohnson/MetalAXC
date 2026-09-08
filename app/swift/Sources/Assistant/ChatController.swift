import Cocoa

/// Apple Intelligence — Chat with sidebar history + bubble transcript (working streaming)
final class ChatController {
    let window: NSWindow
    private let sidebar: NSVisualEffectView
    private let rightView: NSView
    private let transcript: NSTextView
    private let scroll: NSScrollView
    private let inputField: NSTextField
    private let sendButton: NSButton
    private let historyStack: NSStackView

    private let copyButton = NSButton(title: "⧉", target: nil, action: nil)
    private let retryButton = NSButton(title: "↻", target: nil, action: nil)
    private let summarizeButton = NSButton(title: "✦", target: nil, action: nil)
    private let searchButton = NSButton(title: "🔍", target: nil, action: nil)
    private let thinkingSpinner = NSProgressIndicator()
    private let thinkingLabel = NSTextField(labelWithString: "Thinking…")
    private var thinkingTimer: Timer?
    private var thinkingDots = 0
    private var streaming = false

    private var lastUserText = ""
    private var lastAssistantFull = ""
    private var currentAssistantText = ""

    init() {
        let rect = NSRect(x: 0, y: 0, width: 900, height: 640)
        window = NSWindow(contentRect: rect,
                          styleMask: [.titled, .closable, .resizable, .miniaturizable],
                          backing: .buffered,
                          defer: false)
        window.title = "Apple Intelligence"
        // Native title/subtitle text would otherwise be drawn by AppKit over
        // the custom in-content header below (fullSizeContentView extends our
        // header up into the titlebar area) — hide it, matching PaletteController.
        window.titleVisibility = .hidden
        window.center()
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 760, height: 480)
        window.titlebarAppearsTransparent = true
        window.styleMask.insert(.fullSizeContentView)

        let content = NSView(frame: rect)
        content.autoresizingMask = [.width, .height]
        window.contentView = content

        // Sidebar 220
        sidebar = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: 220, height: rect.height))
        sidebar.material = .sidebar
        sidebar.blendingMode = .withinWindow
        sidebar.state = .active
        sidebar.autoresizingMask = [.height, .maxXMargin]
        sidebar.wantsLayer = true

        let sideTitle = NSTextField(labelWithString: "History")
        sideTitle.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        sideTitle.textColor = .secondaryLabelColor
        sideTitle.frame = NSRect(x: 14, y: rect.height - 32, width: 180, height: 14)
        sideTitle.autoresizingMask = [.width, .minYMargin]

        let sideSub = NSTextField(labelWithString: "On-device • Private")
        sideSub.font = NSFont.systemFont(ofSize: 10, weight: .regular)
        sideSub.textColor = .tertiaryLabelColor
        sideSub.frame = NSRect(x: 14, y: rect.height - 46, width: 180, height: 12)
        sideSub.autoresizingMask = [.width, .minYMargin]

        historyStack = NSStackView(frame: NSRect(x: 10, y: 80, width: 200, height: rect.height - 120))
        historyStack.orientation = .vertical
        historyStack.alignment = .leading
        historyStack.spacing = 6
        historyStack.distribution = .gravityAreas
        historyStack.autoresizingMask = [.width, .height]

        let shortFrame = NSRect(x: 14, y: 36, width: 192, height: 34)
        let shortBox = NSTextField(wrappingLabelWithString: "⌥Space — Quick Ask\n⌘⇧Space — alias  •  ⌥⇧C — clipboard")
        shortBox.font = NSFont.systemFont(ofSize: 10)
        shortBox.textColor = .secondaryLabelColor
        shortBox.frame = shortFrame
        shortBox.autoresizingMask = [.width, .maxYMargin]

        sidebar.addSubview(sideTitle)
        sidebar.addSubview(sideSub)
        sidebar.addSubview(historyStack)
        sidebar.addSubview(shortBox)

        // Right main
        rightView = NSView(frame: NSRect(x: 220, y: 0, width: rect.width - 220, height: rect.height))
        rightView.autoresizingMask = [.width, .height]
        rightView.wantsLayer = true

        // Right header
        let headerH: CGFloat = 44
        let header = NSVisualEffectView(frame: NSRect(x: 0, y: rect.height - headerH, width: rightView.frame.width, height: headerH))
        header.material = .headerView
        header.blendingMode = .withinWindow
        header.state = .active
        header.autoresizingMask = [.width, .minYMargin]

        let sparkle = NSImageView(frame: NSRect(x: 14, y: 10, width: 24, height: 24))
        if let img = NSImage(systemSymbolName: "sparkles", accessibilityDescription: nil) {
            sparkle.image = img.withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: 16, weight: .medium))
            sparkle.contentTintColor = .systemPurple
        }
        let hTitle = NSTextField(labelWithString: "Apple Intelligence")
        hTitle.font = NSFont.systemFont(ofSize: 13, weight: .semibold)
        hTitle.frame = NSRect(x: 44, y: 22, width: 220, height: 16)
        let hSub = NSTextField(labelWithString: "Liquid Glass • Ternary 8B • Vulkan")
        hSub.font = NSFont.systemFont(ofSize: 10)
        hSub.textColor = .secondaryLabelColor
        hSub.frame = NSRect(x: 44, y: 8, width: 260, height: 12)
        header.addSubview(sparkle)
        header.addSubview(hTitle)
        header.addSubview(hSub)
        let hHair = NSView(frame: NSRect(x: 0, y: 0, width: header.frame.width, height: 1))
        hHair.wantsLayer = true
        let hg = CAGradientLayer()
        hg.frame = hHair.bounds
        hg.colors = [NSColor.systemBlue.cgColor, NSColor.systemPurple.cgColor, NSColor.systemPink.cgColor, NSColor.systemTeal.cgColor]
        hg.startPoint = CGPoint(x: 0, y: 0.5); hg.endPoint = CGPoint(x: 1, y: 0.5)
        hHair.layer = hg
        hHair.autoresizingMask = [.width, .maxYMargin]
        header.addSubview(hHair)

        // Transcript scroll
        scroll = NSScrollView(frame: NSRect(x: 0, y: 56, width: rightView.frame.width, height: rect.height - headerH - 56))
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = false
        scroll.borderType = .noBorder
        scroll.drawsBackground = false
        scroll.autoresizingMask = [.width, .height]

        transcript = NSTextView()
        transcript.isEditable = false
        transcript.isSelectable = true
        transcript.drawsBackground = false
        transcript.backgroundColor = .clear
        transcript.textContainerInset = NSSize(width: 18, height: 16)
        transcript.textContainer?.lineFragmentPadding = 0
        transcript.textContainer?.widthTracksTextView = true
        transcript.font = NSFont.systemFont(ofSize: 13.5)
        scroll.documentView = transcript

        // Input bar
        let inputH: CGFloat = 38
        let inputBar = NSVisualEffectView(frame: NSRect(x: 10, y: 10, width: rightView.frame.width - 20, height: inputH))
        inputBar.material = .popover
        inputBar.blendingMode = .withinWindow
        inputBar.state = .active
        inputBar.wantsLayer = true
        inputBar.layer?.cornerRadius = 12
        inputBar.layer?.masksToBounds = true
        inputBar.layer?.borderWidth = 0.5
        inputBar.layer?.borderColor = NSColor.white.withAlphaComponent(0.4).cgColor
        inputBar.autoresizingMask = [.width, .maxYMargin]

        inputField = NSTextField(frame: NSRect(x: 12, y: 8, width: inputBar.frame.width - 52, height: 22))
        inputField.placeholderString = "Message Apple Intelligence…"
        inputField.bezelStyle = .roundedBezel
        inputField.isBordered = false
        inputField.drawsBackground = false
        inputField.focusRingType = .none
        inputField.font = NSFont.systemFont(ofSize: 14)
        inputField.autoresizingMask = [.width, .height]

        sendButton = NSButton(frame: NSRect(x: inputBar.frame.width - 36, y: 6, width: 28, height: 28))
        sendButton.bezelStyle = .circular
        sendButton.title = "↑"
        sendButton.font = NSFont.systemFont(ofSize: 14, weight: .bold)
        sendButton.wantsLayer = true
        sendButton.layer?.cornerRadius = 14
        sendButton.layer?.backgroundColor = NSColor.controlAccentColor.cgColor
        sendButton.contentTintColor = .white
        sendButton.autoresizingMask = [.minXMargin, .height]

        inputField.target = self
        inputField.action = #selector(sendFromInput)
        sendButton.target = self
        sendButton.action = #selector(sendFromInput)

        inputBar.addSubview(inputField)
        inputBar.addSubview(sendButton)

        // Chips
        let chipBar = NSView(frame: NSRect(x: 10, y: 54, width: rightView.frame.width - 20, height: 24))
        chipBar.autoresizingMask = [.width, .maxYMargin]
        let chips = [copyButton, retryButton, summarizeButton, searchButton]
        for b in chips {
            b.bezelStyle = .rounded
            b.font = NSFont.systemFont(ofSize: 11, weight: .medium)
            b.controlSize = .small
            b.isBordered = false
            b.wantsLayer = true
            b.layer?.cornerRadius = 12
            b.layer?.backgroundColor = NSColor.quaternaryLabelColor.withAlphaComponent(0.22).cgColor
            b.contentTintColor = .secondaryLabelColor
        }
        copyButton.title = "⧉ Copy"; copyButton.target = self; copyButton.action = #selector(copyLast)
        retryButton.title = "↻ Retry"; retryButton.target = self; retryButton.action = #selector(retryLast)
        summarizeButton.title = "✦ Summarize"; summarizeButton.target = self; summarizeButton.action = #selector(summarizeLast); summarizeButton.contentTintColor = .systemPurple
        searchButton.title = "🔍 Search"; searchButton.target = self; searchButton.action = #selector(searchLast); searchButton.contentTintColor = .systemBlue
        var cx: CGFloat = 0
        for b in chips {
            b.frame = NSRect(x: cx, y: 0, width: 84, height: 22)
            cx += 90
            chipBar.addSubview(b)
        }

        thinkingSpinner.style = .spinning
        thinkingSpinner.controlSize = .small
        thinkingSpinner.isDisplayedWhenStopped = false
        thinkingLabel.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        thinkingLabel.textColor = .systemPurple
        thinkingLabel.isHidden = true
        thinkingSpinner.isHidden = true
        thinkingSpinner.frame = NSRect(x: rightView.frame.width - 120, y: 56 + 6, width: 16, height: 16)
        thinkingLabel.frame = NSRect(x: rightView.frame.width - 100, y: 56 + 6, width: 90, height: 16)
        thinkingSpinner.autoresizingMask = [.minXMargin, .maxYMargin]
        thinkingLabel.autoresizingMask = [.minXMargin, .maxYMargin]

        rightView.addSubview(header)
        rightView.addSubview(scroll)
        rightView.addSubview(chipBar)
        rightView.addSubview(inputBar)
        rightView.addSubview(thinkingSpinner)
        rightView.addSubview(thinkingLabel)

        content.addSubview(sidebar)
        content.addSubview(rightView)

        // Liquid Glass shell
        Glow.apply(to: window, content: content, radius: 14, borderWidth: 2.4, style: .light)

        reloadHistory()
    }

    // MARK: - History sidebar
    private var history: [(user: String, assistant: String)] = []

    private func reloadHistory(){
        for v in historyStack.arrangedSubviews { historyStack.removeArrangedSubview(v); v.removeFromSuperview() }
        if history.isEmpty {
            let empty = NSTextField(labelWithString: "No history yet")
            empty.font = NSFont.systemFont(ofSize: 11); empty.textColor = .tertiaryLabelColor
            historyStack.addArrangedSubview(empty)
            return
        }
        for (i, h) in history.enumerated() {
            let b = NSButton(title: h.user.prefix(22) + (h.user.count>22 ? "…" : ""), target: self, action: #selector(selectHistory(_:)))
            b.tag = i
            b.bezelStyle = .rounded
            b.font = NSFont.systemFont(ofSize: 11, weight: .regular)
            b.alignment = .left
            b.isBordered = false
            b.wantsLayer = true
            b.layer?.cornerRadius = 8
            b.layer?.backgroundColor = (i==history.count-1) ? NSColor.controlAccentColor.withAlphaComponent(0.12).cgColor : NSColor.clear.cgColor
            b.contentTintColor = (i==history.count-1) ? .labelColor : .secondaryLabelColor
            b.frame = NSRect(x: 0, y: 0, width: 200, height: 22)
            historyStack.addArrangedSubview(b)
        }
    }
    @objc private func selectHistory(_ sender: NSButton){
        let idx = sender.tag
        guard idx < history.count else { return }
        renderFullTranscript()
        let h = history[idx]
        lastUserText = h.user
        lastAssistantFull = h.assistant
    }

    // MARK: - Transcript rendering (bubbles via attributed string)
    private func renderFullTranscript(){
        let attr = NSMutableAttributedString()
        for (i, h) in history.enumerated() {
            appendBubble(to: attr, text: h.user, isUser: true)
            appendBubble(to: attr, text: h.assistant, isUser: false)
        }
        transcript.textStorage?.setAttributedString(attr)
        scrollToBottom()
    }

    private func appendBubble(to attr: NSMutableAttributedString, text: String, isUser: Bool){
        let bubblePara = NSMutableParagraphStyle()
        bubblePara.lineSpacing = 3
        bubblePara.paragraphSpacing = 6
        bubblePara.headIndent = isUser ? 40 : 8
        bubblePara.tailIndent = isUser ? -8 : -40
        bubblePara.firstLineHeadIndent = bubblePara.headIndent

        let metaPara = NSMutableParagraphStyle()
        metaPara.paragraphSpacing = 2
        metaPara.headIndent = isUser ? 40 : 8
        metaPara.tailIndent = isUser ? -8 : -40

        // Meta label
        let metaColor: NSColor = isUser ? NSColor.systemBlue : NSColor.systemPurple
        attr.append(NSAttributedString(string: isUser ? "◉  You\n" : "✦  Apple Intelligence\n", attributes: [
            .font: NSFont.systemFont(ofSize: 10, weight: .semibold),
            .foregroundColor: metaColor,
            .paragraphStyle: metaPara
        ]))

        // Bubble text with background
        let bubbleAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 13.5),
            .foregroundColor: isUser ? NSColor.white : NSColor.labelColor,
            .backgroundColor: isUser ? NSColor.systemBlue : NSColor.systemPurple.withAlphaComponent(0.08),
            .paragraphStyle: bubblePara
        ]
        // simple **bold** parsing
        let result = markdownAttributed(text, baseAttrs: bubbleAttrs)
        attr.append(result)
        attr.append(NSAttributedString(string: "\n\n"))
    }

    private func markdownAttributed(_ text: String, baseAttrs: [NSAttributedString.Key: Any]) -> NSAttributedString {
        let boldAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.boldSystemFont(ofSize: 13.5),
            .foregroundColor: baseAttrs[.foregroundColor]!,
            .backgroundColor: baseAttrs[.backgroundColor]!,
            .paragraphStyle: baseAttrs[.paragraphStyle]!
        ]
        let codeAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12.5, weight: .regular),
            .foregroundColor: baseAttrs[.foregroundColor]!,
            .backgroundColor: NSColor.quaternaryLabelColor.withAlphaComponent(0.22),
            .paragraphStyle: baseAttrs[.paragraphStyle]!
        ]
        let result = NSMutableAttributedString()
        let ns = text as NSString
        let pattern = "(\\*\\*(.+?)\\*\\*)|(`([^`]+)`)"
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return NSAttributedString(string: text, attributes: baseAttrs)
        }
        var last = 0
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let full = m.range(at: 0)
            if full.location > last {
                result.append(NSAttributedString(string: ns.substring(with: NSRange(location: last, length: full.location - last)), attributes: baseAttrs))
            }
            if m.range(at: 2).location != NSNotFound { // **bold**
                result.append(NSAttributedString(string: ns.substring(with: m.range(at: 2)), attributes: boldAttrs))
            } else if m.range(at: 4).location != NSNotFound { // `code`
                result.append(NSAttributedString(string: ns.substring(with: m.range(at: 4)), attributes: codeAttrs))
            }
            last = full.location + full.length
        }
        if last < ns.length {
            result.append(NSAttributedString(string: ns.substring(from: last), attributes: baseAttrs))
        }
        if result.length == 0 {
            result.append(NSAttributedString(string: text, attributes: baseAttrs))
        }
        return result
    }

    // MARK: - Streaming
    private func renderWithPlaceholder(_ placeholder: String? = nil){
        let attr = NSMutableAttributedString()
        // Render history first
        for h in history {
            appendBubble(to: attr, text: h.user, isUser: true)
            appendBubble(to: attr, text: h.assistant, isUser: false)
        }
        // Current user
        if !lastUserText.isEmpty {
            appendBubble(to: attr, text: lastUserText, isUser: true)
        }
        // Current assistant (streaming or placeholder)
        let body = placeholder ?? currentAssistantText
        if !body.isEmpty || placeholder != nil {
            appendBubble(to: attr, text: body, isUser: false)
        }
        transcript.textStorage?.setAttributedString(attr)
        scrollToBottom()
    }

    private func scrollToBottom(){
        guard let doc = scroll.documentView else { return }
        let h = max(doc.frame.height, transcript.frame.height + 32)
        doc.setFrameSize(NSSize(width: scroll.contentSize.width, height: h))
        scroll.contentView.scroll(to: NSPoint(x: 0, y: max(0, h - scroll.contentSize.height)))
        scroll.reflectScrolledClipView(scroll.contentView)
    }

    // MARK: - Window show
    func show(initialText: String? = nil) {
        window.level = .floating
        window.orderFrontRegardless()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        ScreenGlow.shared.flash(duration: 2.2)
        if let t = initialText, !t.isEmpty {
            askWithContext(t)
        } else {
            window.makeFirstResponder(inputField)
        }
    }
    func askWithContext(_ text: String) {
        window.level = .floating
        window.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        inputField.stringValue = text
        window.makeFirstResponder(inputField)
        ScreenGlow.shared.flash(duration: 2.2)
        EngineClient.shared.waitUntilReady(timeout: 60) { [weak self] _ in self?.send(text: text) }
    }
    func append(role: String, text: String) {
        if role == "You" { lastUserText = text } else { currentAssistantText = text }
        renderWithPlaceholder()
    }

    @objc private func sendFromInput(){
        let t = inputField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        inputField.stringValue = ""
        send(text: t)
    }

    func send(text: String){
        guard !streaming else { return }
        streaming = true
        lastUserText = text
        currentAssistantText = ""
        startThinking()
        renderWithPlaceholder("…")
        scrollToBottom()

        let priorTurns: [[String: String]] = history.flatMap {
            [["role": "user", "content": $0.user], ["role": "assistant", "content": $0.assistant]]
        }
        EngineClient.shared.streamChat(message: text, maxTokens: 900, history: priorTurns,
            onToken: { [weak self] tok in
                guard let self else { return }
                if self.thinkingTimer != nil { self.stopThinking() }
                self.currentAssistantText += tok
                self.renderWithPlaceholder()
            },
            onDone: { [weak self] full in
                guard let self else { return }
                self.stopThinking()
                self.streaming = false
                if full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    self.currentAssistantText = "⚠️ No response — press ↵ to retry"
                    self.renderWithPlaceholder()
                } else {
                    self.lastAssistantFull = full
                    self.currentAssistantText = full
                    self.history.append((user: self.lastUserText, assistant: full))
                    self.reloadHistory()
                    self.renderFullTranscript()
                }
                self.currentAssistantText = ""
                self.window.makeFirstResponder(self.inputField)
            })
    }

    private func startThinking(){
        stopThinking()
        thinkingDots = 0
        thinkingLabel.stringValue = "✦ Thinking"
        thinkingLabel.isHidden = false
        thinkingSpinner.isHidden = false
        thinkingSpinner.startAnimation(nil)
        ScreenGlow.shared.show()
        thinkingTimer = Timer.scheduledTimer(withTimeInterval: 0.32, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.thinkingDots = (self.thinkingDots+1)%4
            self.thinkingLabel.stringValue = "✦ Thinking" + String(repeating: ".", count: self.thinkingDots)
            self.renderWithPlaceholder("✦ Thinking" + String(repeating: ".", count: self.thinkingDots))
        }
    }
    private func stopThinking(){
        thinkingTimer?.invalidate(); thinkingTimer=nil
        thinkingLabel.isHidden = true; thinkingSpinner.isHidden = true; thinkingSpinner.stopAnimation(nil)
        ScreenGlow.shared.hide()
    }

    @objc private func copyLast(){ guard !lastAssistantFull.isEmpty else { return }; let pb=NSPasteboard.general; pb.clearContents(); pb.setString(lastAssistantFull, forType: .string) }
    @objc private func retryLast(){ guard !lastUserText.isEmpty else { return }; send(text: lastUserText) }
    @objc private func summarizeLast(){ let t=lastAssistantFull.isEmpty ? lastUserText : lastAssistantFull; guard !t.isEmpty else { return }; send(text: "Summarize this in a concise paragraph:\n\n\(t)") }
    @objc private func searchLast(){
        let q = lastUserText.trimmingCharacters(in: .whitespacesAndNewlines); guard !q.isEmpty else { return }
        streaming=true; lastUserText="🔍 \(q)"; currentAssistantText=""; startThinking()
        renderWithPlaceholder("…")
        EngineClient.shared.searchAndChat(query: q, onToken: { [weak self] tok in
            guard let self else { return }
            if self.thinkingTimer != nil { self.stopThinking() }
            self.currentAssistantText+=tok; self.renderWithPlaceholder()
        }, onDone: { [weak self] full in
            guard let self else { return }
            self.stopThinking(); self.streaming=false
            if full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { self.currentAssistantText = "⚠️ No results — try another query"; self.renderWithPlaceholder() }
            else { self.lastAssistantFull=full; self.currentAssistantText=full; self.history.append((user: "🔍 \(q)", assistant: full)); self.reloadHistory(); self.renderFullTranscript() }
            self.currentAssistantText=""; self.window.makeFirstResponder(self.inputField)
        })
    }
}