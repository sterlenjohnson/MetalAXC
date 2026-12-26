import Cocoa

/// The instrumentation strip: this UI's one bold element.
///
/// Apple's assistants hide the machine behind a rainbow that means only
/// "something is happening." This project exists *because* of the machine —
/// a discrete 5600M whose Metal path is silently broken, driven over
/// Vulkan/MoltenVK inside a hard 8 GB VRAM envelope — so the hardware facts
/// are stated plainly instead of decorated over.
///
/// Every field here is a truth the app actually knows: the backend and quant
/// come from `llama-server`'s own launch arguments in `app/rust-core/src/main.rs`,
/// and the rate is measured client-side from SSE token arrivals. Nothing is
/// estimated for effect — there is deliberately no VRAM gauge, because no VRAM
/// telemetry is plumbed through the engine today.
final class ReadoutStrip: NSView {
    private let backendField = NSTextField(labelWithString: "")
    private let modelField = NSTextField(labelWithString: "")
    private let contextField = NSTextField(labelWithString: "")
    private let rateField = NSTextField(labelWithString: "")
    private let rule = NSView()

    private var firstTokenAt: Date?
    private var tokenCount = 0
    private var rateTimer: Timer?

    /// Facts, matching `llama-server`'s launch arguments. Update together with
    /// `rust-core`'s `MODEL`/`--device`/`--ctx-size` if those change.
    static let backend = "VULKAN0"
    static let model = "BONSAI-8B Q2_0"
    static let context = "8K CTX"

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true

        rule.wantsLayer = true
        rule.layer?.backgroundColor = NSColor.traceSilver.withAlphaComponent(0.3).cgColor
        addSubview(rule)

        // The backend is the one hardware fact worth a color of its own.
        set(backendField, Self.backend, color: .signalVermilion, weight: .semibold)
        set(modelField, Self.model, color: .secondaryLabelColor)
        set(contextField, Self.context, color: .tertiaryLabelColor)
        for f in [backendField, modelField, contextField] { addSubview(f) }

        rateField.alignment = .right
        addSubview(rateField)
        showIdleRate()
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    /// Tracked monospace. The letterspacing is what keeps a dense row of
    /// abbreviations legible at 10.5pt.
    private func set(_ field: NSTextField, _ text: String, color: NSColor, weight: NSFont.Weight = .medium) {
        field.attributedStringValue = NSAttributedString(string: text, attributes: [
            .font: Type.readout(weight: weight),
            .foregroundColor: color,
            .kern: 0.6,
        ])
        field.sizeToFit()
    }

    // MARK: - Layout

    override func layout() {
        super.layout()
        rule.frame = NSRect(x: 0, y: bounds.height - Metric.hairline, width: bounds.width, height: Metric.hairline)
        let y = (bounds.height - backendField.frame.height) / 2
        var x = Metric.gutter
        for f in [backendField, modelField, contextField] {
            f.frame.origin = NSPoint(x: x, y: y)
            x += f.frame.width + 18
        }
        let rateWidth = max(rateField.frame.width, 80)
        rateField.frame = NSRect(x: bounds.width - Metric.gutter - rateWidth, y: y,
                                 width: rateWidth, height: backendField.frame.height)
    }

    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: Metric.readoutHeight)
    }

    // MARK: - Live rate
    //
    // Counted from SSE deltas rather than `llama-server`'s own `timings`, which
    // `rust-core` does not request. llama.cpp emits one delta per token, so the
    // count is accurate; the clock starts at the *first* token so queueing and
    // prompt processing don't drag the generation rate down.

    func begin() {
        firstTokenAt = nil
        tokenCount = 0
        rateField.attributedStringValue = NSAttributedString(string: "waiting", attributes: [
            .font: Type.readout(),
            .foregroundColor: NSColor.tertiaryLabelColor,
            .kern: 0.6,
        ])
        rateField.sizeToFit()
        needsLayout = true
        rateTimer?.invalidate()
        rateTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            self?.refreshRate()
        }
    }

    func countToken() {
        if firstTokenAt == nil { firstTokenAt = Date() }
        tokenCount += 1
    }

    /// Leaves the final measured rate on screen — the last thing you asked it
    /// to do is worth still being able to read — but drops it back to the
    /// resting color, since cyan means "running."
    func end() {
        rateTimer?.invalidate()
        rateTimer = nil
        if let rate = currentRate() {
            renderRate(rate, live: false)
        } else {
            showIdleRate()
        }
    }

    private func currentRate() -> Double? {
        guard let start = firstTokenAt, tokenCount > 1 else { return nil }
        let elapsed = Date().timeIntervalSince(start)
        guard elapsed > 0.2 else { return nil }
        return Double(tokenCount - 1) / elapsed
    }

    private func refreshRate() {
        guard let rate = currentRate() else { return }
        renderRate(rate, live: true)
    }

    private func renderRate(_ rate: Double, live: Bool) {
        rateField.attributedStringValue = NSAttributedString(
            string: String(format: "%.1f tok/s", rate),
            attributes: [
                .font: Type.readout(weight: live ? .semibold : .medium),
                .foregroundColor: live ? NSColor.diodeCyan : NSColor.secondaryLabelColor,
                .kern: 0.6,
            ])
        rateField.sizeToFit()
        needsLayout = true
    }

    private func showIdleRate() {
        rateField.attributedStringValue = NSAttributedString(string: "idle", attributes: [
            .font: Type.readout(),
            .foregroundColor: NSColor.tertiaryLabelColor,
            .kern: 0.6,
        ])
        rateField.sizeToFit()
        needsLayout = true
    }
}
