import Cocoa

private extension NSTouchBarItem.Identifier {
    static let aiCopy = NSTouchBarItem.Identifier("com.appleintel.assistant.touchbar.copy")
    static let aiRetry = NSTouchBarItem.Identifier("com.appleintel.assistant.touchbar.retry")
    static let aiSummarize = NSTouchBarItem.Identifier("com.appleintel.assistant.touchbar.summarize")
    static let aiSearch = NSTouchBarItem.Identifier("com.appleintel.assistant.touchbar.search")
}

extension NSAttributedString.Key {
    /// Marks a run of transcript text as belonging to a turn that should be
    /// drawn with a left rule in this color. Read by `TranscriptTextView`.
    static let turnRule = NSAttributedString.Key("assistantTurnRule")
}

/// Draws the per-turn left rules behind the text.
///
/// The transcript used to distinguish turns with `.backgroundColor` on the
/// attributed runs — which does not make bubbles, it makes a ragged stack of
/// line-box rectangles whose width follows each line's text. Rules are both
/// truer to the structure (they mark a span, not a shape) and let the "You" /
/// "Assistant" captions above every turn go away entirely.
final class TranscriptTextView: NSTextView {
    override func drawBackground(in rect: NSRect) {
        super.drawBackground(in: rect)
        guard let lm = layoutManager, let tc = textContainer, let ts = textStorage, ts.length > 0 else { return }
        let origin = textContainerOrigin
        ts.enumerateAttribute(.turnRule, in: NSRange(location: 0, length: ts.length)) { value, range, _ in
            guard let color = value as? NSColor, range.length > 0 else { return }
            let glyphRange = lm.glyphRange(forCharacterRange: range, actualCharacterRange: nil)
            let bounds = lm.boundingRect(forGlyphRange: glyphRange, in: tc)
            let ruleRect = NSRect(x: origin.x,
                                  y: bounds.minY + origin.y,
                                  width: Metric.ruleWidth,
                                  height: bounds.height)
            guard ruleRect.intersects(rect) else { return }
            color.setFill()
            ruleRect.fill()
        }
    }
}

/// The chat window: a transcript in one prose register, and the machine's own
/// facts in a readout strip along the bottom (`ReadoutStrip`).
///
/// The custom in-content header that used to sit here — a cpu mark, the app's
/// name, and "Ternary 8B, running on Vulkan" — is gone. The title bar already
/// names the window, and the readout states the hardware more precisely and in
/// one place, so the header was repeating both.
final class ChatController {
    let window: NSWindow
    private let sidebar: NSVisualEffectView
    private let rightView: NSView
    private let transcript: TranscriptTextView
    private let scroll: NSScrollView
    private let inputField: NSTextField
    private let sendButton: NSButton
    private let historyStack: NSStackView
    private let readout = ReadoutStrip()

    private let copyButton = NSButton()
    private let retryButton = NSButton()
    private let summarizeButton = NSButton()
    private let searchButton = NSButton()
    private var streaming = false

    private var lastUserText = ""
    private var lastAssistantFull = ""
    private var currentAssistantText = ""

    private static let sidebarWidth: CGFloat = 200
    private static let inputRowHeight: CGFloat = 52
    private static let actionRowHeight: CGFloat = 28
    /// Bottom of the transcript: everything stacked below it.
    private static let readoutY: CGFloat = inputRowHeight + Metric.hairline + actionRowHeight

    init() {
        let rect = NSRect(x: 0, y: 0, width: 900, height: 640)
        window = NSWindow(contentRect: rect,
                          styleMask: [.titled, .closable, .resizable, .miniaturizable],
                          backing: .buffered,
                          defer: false)
        window.title = "Assistant"
        window.center()
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 720, height: 460)
        window.titlebarAppearsTransparent = true

        let content = NSView(frame: rect)
        content.autoresizingMask = [.width, .height]
        window.contentView = content

        // MARK: Sidebar

        sidebar = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: Self.sidebarWidth, height: rect.height))
        sidebar.material = .sidebar
        sidebar.blendingMode = .behindWindow
        sidebar.state = .followsWindowActiveState
        sidebar.autoresizingMask = [.height, .maxXMargin]
        sidebar.wantsLayer = true

        let sideTitle = NSTextField(labelWithString: "Threads")
        sideTitle.font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        sideTitle.textColor = .secondaryLabelColor
        sideTitle.frame = NSRect(x: Metric.gutter, y: rect.height - 30, width: 160, height: 14)
        sideTitle.autoresizingMask = [.minYMargin]

        historyStack = NSStackView(frame: NSRect(x: Metric.gutter - 4, y: 72,
                                                 width: Self.sidebarWidth - Metric.gutter * 2 + 8,
                                                 height: rect.height - 118))
        historyStack.orientation = .vertical
        historyStack.alignment = .leading
        historyStack.spacing = 2
        historyStack.distribution = .gravityAreas
        historyStack.autoresizingMask = [.width, .height]

        // Shortcuts, set in the readout face because they are literal keys to
        // press, not prose — the one other place monospace is warranted.
        let shortcuts = NSTextField(labelWithString: "")
        shortcuts.attributedStringValue = NSAttributedString(
            string: "⌥space   quick ask\n⌘⇧space  quick ask\n⌥⇧c      + clipboard",
            attributes: [
                .font: Type.readout(10),
                .foregroundColor: NSColor.tertiaryLabelColor,
                .paragraphStyle: {
                    let p = NSMutableParagraphStyle(); p.lineHeightMultiple = 1.3; return p
                }(),
            ])
        shortcuts.frame = NSRect(x: Metric.gutter, y: 14, width: Self.sidebarWidth - Metric.gutter, height: 54)
        shortcuts.autoresizingMask = [.maxYMargin]

        sidebar.addSubview(sideTitle)
        sidebar.addSubview(historyStack)
        sidebar.addSubview(shortcuts)

        // MARK: Main column

        rightView = NSView(frame: NSRect(x: Self.sidebarWidth, y: 0,
                                         width: rect.width - Self.sidebarWidth, height: rect.height))
        rightView.autoresizingMask = [.width, .height]
        rightView.wantsLayer = true

        // MARK: Transcript

        let transcriptBottom = Self.readoutY + Metric.readoutHeight
        scroll = NSScrollView(frame: NSRect(x: 0, y: transcriptBottom, width: rightView.frame.width,
                                            height: rect.height - transcriptBottom))
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder
        scroll.drawsBackground = false
        scroll.autoresizingMask = [.width, .height]

        transcript = TranscriptTextView(frame: NSRect(origin: .zero, size: scroll.contentSize))
        transcript.isEditable = false
        transcript.isSelectable = true
        transcript.drawsBackground = false
        transcript.backgroundColor = .clear
        transcript.textContainerInset = NSSize(width: Metric.gutter, height: 20)
        transcript.textContainer?.lineFragmentPadding = 0
        transcript.isVerticallyResizable = true
        transcript.isHorizontallyResizable = false
        transcript.autoresizingMask = [.width]
        transcript.minSize = NSSize(width: 0, height: 0)
        transcript.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        scroll.documentView = transcript

        // Bottom-up: input row, action row, readout strip, then the transcript
        // fills whatever is left.
        let inputBar = NSView(frame: NSRect(x: 0, y: 0, width: rightView.frame.width, height: Self.inputRowHeight))
        inputBar.autoresizingMask = [.width, .maxYMargin]

        inputField = NSTextField(frame: NSRect(x: Metric.gutter, y: 14,
                                               width: inputBar.frame.width - Metric.gutter * 2 - 36, height: 24))
        inputField.placeholderString = "Ask the model on this machine"
        inputField.isBordered = false
        inputField.drawsBackground = false
        inputField.focusRingType = .none
        inputField.font = Type.input
        inputField.autoresizingMask = [.width]

        sendButton = NSButton(frame: NSRect(x: inputBar.frame.width - Metric.gutter - 26, y: 12, width: 26, height: 26))
        sendButton.isBordered = false
        sendButton.title = ""
        sendButton.image = Icon.tinted("arrow.up", pointSize: 13, weight: .semibold, color: .secondaryLabelColor)
        sendButton.imagePosition = .imageOnly
        sendButton.setAccessibilityLabel("Send message")
        sendButton.autoresizingMask = [.minXMargin]

        inputField.target = self
        inputField.action = #selector(sendFromInput)
        sendButton.target = self
        sendButton.action = #selector(sendFromInput)

        let inputDivider = NSView(frame: NSRect(x: 0, y: Self.inputRowHeight, width: rightView.frame.width, height: Metric.hairline))
        inputDivider.wantsLayer = true
        inputDivider.layer?.backgroundColor = NSColor.traceSilver.withAlphaComponent(0.22).cgColor
        inputDivider.autoresizingMask = [.width, .maxYMargin]

        inputBar.addSubview(inputField)
        inputBar.addSubview(sendButton)

        // Action row: quiet text buttons, one weight and one color. These used
        // to be four filled pills in three different tints, which implied a
        // hierarchy between Copy, Retry, Summarize and Search that doesn't
        // exist — they are four equal things you can do to the last answer.
        let actionRow = NSView(frame: NSRect(x: 0, y: Self.inputRowHeight + Metric.hairline,
                                             width: rightView.frame.width, height: Self.actionRowHeight))
        actionRow.autoresizingMask = [.width, .maxYMargin]
        func styleAction(_ b: NSButton, symbol: String, title: String, action: Selector) {
            b.isBordered = false
            b.bezelStyle = .inline
            b.image = Icon.tinted(symbol, pointSize: 10.5, weight: .medium, color: .secondaryLabelColor)
            b.imagePosition = .imageLeading
            b.attributedTitle = NSAttributedString(string: " " + title, attributes: [
                .font: NSFont.systemFont(ofSize: 11, weight: .medium),
                .foregroundColor: NSColor.secondaryLabelColor,
            ])
            b.target = self
            b.action = action
            b.sizeToFit()
        }
        styleAction(copyButton, symbol: "doc.on.doc", title: "Copy", action: #selector(copyLast))
        styleAction(retryButton, symbol: "arrow.counterclockwise", title: "Retry", action: #selector(retryLast))
        styleAction(summarizeButton, symbol: "text.append", title: "Summarize", action: #selector(summarizeLast))
        styleAction(searchButton, symbol: "magnifyingglass", title: "Search the web", action: #selector(searchLast))
        var ax = Metric.gutter
        for b in [copyButton, retryButton, summarizeButton, searchButton] {
            b.frame = NSRect(x: ax, y: 4, width: b.frame.width, height: 20)
            ax += b.frame.width + 16
            actionRow.addSubview(b)
        }

        readout.frame = NSRect(x: 0, y: Self.readoutY, width: rightView.frame.width, height: Metric.readoutHeight)
        readout.autoresizingMask = [.width, .maxYMargin]


        rightView.addSubview(scroll)
        rightView.addSubview(readout)
        rightView.addSubview(actionRow)
        rightView.addSubview(inputDivider)
        rightView.addSubview(inputBar)

        let sidebarEdge = NSView(frame: NSRect(x: Self.sidebarWidth - Metric.hairline, y: 0,
                                               width: Metric.hairline, height: rect.height))
        sidebarEdge.wantsLayer = true
        sidebarEdge.layer?.backgroundColor = NSColor.traceSilver.withAlphaComponent(0.3).cgColor
        sidebarEdge.autoresizingMask = [.height, .maxXMargin]

        content.addSubview(sidebar)
        content.addSubview(sidebarEdge)
        content.addSubview(rightView)

        // The measure is clamped rather than tracking the view, so widening the
        // window buys whitespace instead of unreadably long lines.
        scroll.contentView.postsBoundsChangedNotifications = true
        scroll.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(forName: NSView.frameDidChangeNotification,
                                               object: scroll, queue: .main) { [weak self] _ in
            self?.clampMeasure()
        }
        clampMeasure()

        window.touchBar = makeTouchBar()
        reloadHistory()
        renderFullTranscript()
    }

    private func clampMeasure() {
        let available = scroll.contentSize.width - transcript.textContainerInset.width * 2
        let width = max(240, min(Type.measure, available))
        transcript.textContainer?.size = NSSize(width: width, height: CGFloat.greatestFiniteMagnitude)
        transcript.frame.size.width = scroll.contentSize.width
    }

    // MARK: - Touch Bar
    // The 2019 16" MacBook Pro has a physical Touch Bar (not a touchscreen —
    // Macs don't have one). Surface the same quick actions as the action row so
    // they're reachable without moving focus to the trackpad/mouse. Built with
    // pre-populated templateItems rather than a delegate, since the item set
    // here is fixed (no user customization panel needed).
    private func makeTouchBar() -> NSTouchBar {
        // The Touch Bar's bezel is always dark regardless of system Light/Dark
        // Mode, so these take a fixed light tint rather than a label color.
        func item(_ id: NSTouchBarItem.Identifier, symbol: String, title: String, action: Selector) -> NSCustomTouchBarItem {
            let b = NSButton(title: title, target: self, action: action)
            b.image = Icon.tinted(symbol, pointSize: 14, weight: .medium, color: .white)
            b.imagePosition = .imageLeading
            b.bezelColor = NSColor.black.withAlphaComponent(0.3)
            let touchItem = NSCustomTouchBarItem(identifier: id)
            touchItem.view = b
            return touchItem
        }
        let copy = item(.aiCopy, symbol: "doc.on.doc", title: "Copy", action: #selector(copyLast))
        let retry = item(.aiRetry, symbol: "arrow.counterclockwise", title: "Retry", action: #selector(retryLast))
        let summarize = item(.aiSummarize, symbol: "text.append", title: "Summarize", action: #selector(summarizeLast))
        let search = item(.aiSearch, symbol: "magnifyingglass", title: "Search", action: #selector(searchLast))

        let bar = NSTouchBar()
        bar.defaultItemIdentifiers = [.aiCopy, .aiRetry, .fixedSpaceSmall, .aiSummarize, .aiSearch]
        bar.templateItems = [copy, retry, summarize, search]
        return bar
    }

    // MARK: - History sidebar
    private var history: [(user: String, assistant: String)] = []

    private func reloadHistory() {
        for v in historyStack.arrangedSubviews { historyStack.removeArrangedSubview(v); v.removeFromSuperview() }
        if history.isEmpty {
            // An empty list points at the way in rather than reporting absence.
            let empty = NSTextField(wrappingLabelWithString: "Ask something to start a thread.")
            empty.font = Type.meta
            empty.textColor = .tertiaryLabelColor
            empty.preferredMaxLayoutWidth = historyStack.frame.width
            historyStack.addArrangedSubview(empty)
            return
        }
        for (i, h) in history.enumerated().reversed() {
            let isCurrent = (i == history.count - 1)
            let b = NSButton(title: "", target: self, action: #selector(selectHistory(_:)))
            b.tag = i
            b.isBordered = false
            b.alignment = .left
            b.attributedTitle = NSAttributedString(
                string: h.user.prefix(26) + (h.user.count > 26 ? "…" : ""),
                attributes: [
                    .font: NSFont.systemFont(ofSize: 11.5, weight: isCurrent ? .semibold : .regular),
                    .foregroundColor: isCurrent ? NSColor.labelColor : NSColor.secondaryLabelColor,
                ])
            b.frame = NSRect(x: 0, y: 0, width: historyStack.frame.width, height: 22)
            historyStack.addArrangedSubview(b)
        }
    }

    @objc private func selectHistory(_ sender: NSButton) {
        let idx = sender.tag
        guard idx < history.count else { return }
        renderFullTranscript()
        let h = history[idx]
        lastUserText = h.user
        lastAssistantFull = h.assistant
    }

    // MARK: - Transcript rendering
    //
    // Two registers, distinguished by a rule rather than a caption or a bubble:
    // the question is marked with a silver rule and set in the secondary color,
    // and the answer runs flush in the primary color, because the answer is
    // what you came back to re-read. While tokens are arriving the live turn
    // takes a cyan rule — the same signal as the window border and the readout's
    // rate, appearing exactly where the new text lands.

    private func renderFullTranscript() {
        let attr = NSMutableAttributedString()
        for h in history {
            appendTurn(to: attr, text: h.user, isUser: true)
            appendTurn(to: attr, text: h.assistant, isUser: false)
        }
        transcript.textStorage?.setAttributedString(attr)
        scrollToBottom()
    }

    private func appendTurn(to attr: NSMutableAttributedString, text: String, isUser: Bool, live: Bool = false) {
        let para = Type.prose(indent: Metric.ruleIndent)
        // Spacing *between* the paragraphs of one answer. The gap between turns
        // is a separate short run below — applying the inter-turn gap here would
        // also apply it inside every multi-paragraph answer and tear it apart.
        para.paragraphSpacing = 8
        let attrs: [NSAttributedString.Key: Any] = [
            .font: Type.body,
            .foregroundColor: isUser ? NSColor.secondaryLabelColor : NSColor.labelColor,
            .paragraphStyle: para,
        ]
        // Models separate paragraphs with a blank line. Rendering that literally
        // stacks an empty line's height on top of the paragraph spacing and tears
        // the answer in half, so the blank lines collapse and the spacing above
        // does the work instead.
        let cleaned = text
            .replacingOccurrences(of: "\n{2,}", with: "\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let body = markdownAttributed(cleaned, baseAttrs: attrs)
        if isUser {
            body.addAttribute(.turnRule, value: NSColor.userRule,
                              range: NSRange(location: 0, length: body.length))
        } else if live {
            body.addAttribute(.turnRule, value: NSColor.diodeCyan,
                              range: NSRange(location: 0, length: body.length))
        }
        attr.append(body)

        // A question sits close to its answer; the next question starts further
        // down. The separator carries no rule, so the rule stops with the text.
        var sepAttrs = attrs
        sepAttrs[.font] = NSFont.systemFont(ofSize: isUser ? 5 : 14)
        attr.append(NSAttributedString(string: "\n", attributes: sepAttrs))
    }

    private func markdownAttributed(_ text: String, baseAttrs: [NSAttributedString.Key: Any]) -> NSMutableAttributedString {
        var boldAttrs = baseAttrs
        boldAttrs[.font] = Type.bodyBold
        var codeAttrs = baseAttrs
        codeAttrs[.font] = NSFont.monospacedSystemFont(ofSize: Type.bodySize - 1, weight: .regular)
        codeAttrs[.foregroundColor] = NSColor.diodeCyan

        let result = NSMutableAttributedString()
        let ns = text as NSString
        let pattern = "(\\*\\*(.+?)\\*\\*)|(`([^`]+)`)"
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return NSMutableAttributedString(string: text, attributes: baseAttrs)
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

    private func renderWithPlaceholder(_ placeholder: String? = nil) {
        let attr = NSMutableAttributedString()
        for h in history {
            appendTurn(to: attr, text: h.user, isUser: true)
            appendTurn(to: attr, text: h.assistant, isUser: false)
        }
        if !lastUserText.isEmpty {
            appendTurn(to: attr, text: lastUserText, isUser: true)
        }
        let body = placeholder ?? currentAssistantText
        if !body.isEmpty || placeholder != nil {
            appendTurn(to: attr, text: body, isUser: false, live: streaming)
        }
        transcript.textStorage?.setAttributedString(attr)
        scrollToBottom()
    }

    private func scrollToBottom() {
        transcript.layoutManager?.ensureLayout(for: transcript.textContainer!)
        transcript.sizeToFit()
        transcript.frame.size.width = scroll.contentSize.width
        transcript.scrollToEndOfDocument(nil)
    }

    // MARK: - Window show

    func show(initialText: String? = nil) {
        window.orderFrontRegardless()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        if let t = initialText, !t.isEmpty {
            askWithContext(t)
        } else {
            window.makeFirstResponder(inputField)
        }
    }

    func askWithContext(_ text: String) {
        window.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        inputField.stringValue = text
        window.makeFirstResponder(inputField)
        EngineClient.shared.waitUntilReady(timeout: 60) { [weak self] _ in self?.send(text: text) }
    }

    func append(role: String, text: String) {
        if role == "You" { lastUserText = text } else { currentAssistantText = text }
        renderWithPlaceholder()
    }

    @objc private func sendFromInput() {
        let t = inputField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        inputField.stringValue = ""
        send(text: t)
    }

    /// llama-server runs with `--ctx-size 8192` (see `app/rust-core/src/main.rs`),
    /// and the VRAM envelope forbids growing that. The whole history is resent
    /// every turn, so an unbounded transcript eventually overruns the context and
    /// the server silently drops the oldest messages — including the system prompt.
    /// Keep a sliding window of recent turns instead: oldest turns fall off first,
    /// so the surviving prefix still matches `cache_prompt`'s KV cache until the
    /// window actually shifts.
    ///
    /// Budgeted in characters (~4 chars/token is a safe over-estimate for English)
    /// rather than real tokens, since the client has no tokenizer.
    private func recentTurnsWithinBudget() -> [[String: String]] {
        // 8192 ctx − 900 reply − system prompt and the new user message ≈ 3000
        // tokens of headroom for history. 4 chars/token → ~12000 characters.
        let charBudget = 12_000
        var turns: [[String: String]] = []
        var used = 0
        for h in history.reversed() {
            let cost = h.user.count + h.assistant.count
            if used + cost > charBudget { break }
            used += cost
            turns.insert(["role": "assistant", "content": h.assistant], at: 0)
            turns.insert(["role": "user", "content": h.user], at: 0)
        }
        return turns
    }

    func send(text: String) {
        guard !streaming else { return }
        lastUserText = text
        currentAssistantText = ""
        beginStreaming()
        renderWithPlaceholder("…")

        let priorTurns = recentTurnsWithinBudget()
        EngineClient.shared.streamChat(message: text, maxTokens: 900, history: priorTurns,
            onToken: { [weak self] tok in
                guard let self else { return }
                self.readout.countToken()
                self.currentAssistantText += tok
                self.renderWithPlaceholder()
            },
            onDone: { [weak self] full in
                guard let self else { return }
                self.finishStreaming()
                if full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    self.currentAssistantText = "The engine returned nothing. Press ↵ to send it again."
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

    /// The readout's rate, the live turn's cyan rule and the screen glow switch
    /// on together and only here — one signal, one meaning: tokens are arriving.
    private func beginStreaming() {
        streaming = true
        readout.begin()
        ScreenGlow.shared.show()
    }

    private func finishStreaming() {
        streaming = false
        readout.end()
        ScreenGlow.shared.hide()
    }

    @objc private func copyLast() {
        guard !lastAssistantFull.isEmpty else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(lastAssistantFull, forType: .string)
    }

    @objc private func retryLast() {
        guard !lastUserText.isEmpty else { return }
        send(text: lastUserText)
    }

    @objc private func summarizeLast() {
        let t = lastAssistantFull.isEmpty ? lastUserText : lastAssistantFull
        guard !t.isEmpty else { return }
        send(text: "Summarize this in a concise paragraph:\n\n\(t)")
    }

    @objc private func searchLast() {
        let q = lastUserText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, !streaming else { return }
        lastUserText = "Search: \(q)"
        currentAssistantText = ""
        beginStreaming()
        renderWithPlaceholder("…")
        EngineClient.shared.searchAndChat(query: q, onToken: { [weak self] tok in
            guard let self else { return }
            self.readout.countToken()
            self.currentAssistantText += tok
            self.renderWithPlaceholder()
        }, onDone: { [weak self] full in
            guard let self else { return }
            self.finishStreaming()
            if full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                self.currentAssistantText = "No results came back. Try different words."
                self.renderWithPlaceholder()
            } else {
                self.lastAssistantFull = full
                self.currentAssistantText = full
                self.history.append((user: "Search: \(q)", assistant: full))
                self.reloadHistory()
                self.renderFullTranscript()
            }
            self.currentAssistantText = ""
            self.window.makeFirstResponder(self.inputField)
        })
    }
}
