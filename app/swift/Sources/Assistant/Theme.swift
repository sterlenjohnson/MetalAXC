import Cocoa

/// This app's own accent system — not Apple's. The UI used to reuse Apple's
/// actual Siri/Apple-Intelligence rainbow and the literal glyph/name of that
/// feature, even though the whole point of this project is that Apple's
/// on-device path doesn't run here: Metal is silently broken on the 5600M
/// (see CLAUDE.md), so everything goes through Vulkan/MoltenVK instead.
///
/// The design follows from that: Apple's assistants hide the machine, and this
/// one is *about* the machine — abandoned hardware, a hard 8 GB VRAM ceiling,
/// a hand-patched Vulkan path. So the UI reads as bench instrumentation rather
/// than frosted glass, and color is rationed to carry meaning:
///
/// - `diodeCyan`/`diodeGlow` appear **only while tokens are arriving.** At rest
///   there is no cyan anywhere in the UI. An always-on signal signals nothing.
/// - `traceSilver` is every resting hairline.
/// - `signalVermilion` is reserved for the backend/hardware fact itself.
/// - `boardNavy` lives in the app icon, not as a panel fill — a dark panel with
///   one bright accent would fight Light Mode and is its own cliché.
extension NSColor {
    /// PCB-substrate ink. App icon field only.
    static let boardNavy = NSColor(srgbRed: 0x10/255, green: 0x1C/255, blue: 0x30/255, alpha: 1)
    /// Etched trace-line metal. Every resting hairline and rule.
    static let traceSilver = NSColor(srgbRed: 0xAE/255, green: 0xB8/255, blue: 0xC4/255, alpha: 1)
    /// The one signature glow — means "tokens are arriving," never decorative.
    /// Used on borders/shadows over blurred vibrant material, so it stays
    /// the same bright hue regardless of Light/Dark Mode.
    static let diodeGlow = NSColor(srgbRed: 0x4F/255, green: 0xE3/255, blue: 0xD6/255, alpha: 1)

    /// Same signal, adapted for text and icon tints where flat-background
    /// contrast matters: the bright glow hue reads fine on dark vibrancy but
    /// is far too pale for Light Mode text, so this dims to a deep teal
    /// there — the same light/dark split Apple's own systemTeal makes.
    static let diodeCyan = NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            ? NSColor(srgbRed: 0x4F/255, green: 0xE3/255, blue: 0xD6/255, alpha: 1)
            : NSColor(srgbRed: 0x0B/255, green: 0x7A/255, blue: 0x72/255, alpha: 1)
    }
    /// Vulkan's own brand red. Reserved for the backend/hardware fact itself
    /// (the readout strip's backend field), not used as general decoration.
    static let signalVermilion = NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            ? NSColor(srgbRed: 0xE0/255, green: 0x5C/255, blue: 0x4C/255, alpha: 1)
            : NSColor(srgbRed: 0xA8/255, green: 0x2F/255, blue: 0x24/255, alpha: 1)
    }

    /// The rule that marks a human turn in the transcript. Deliberately not
    /// `systemBlue` (Apple's generic accent, and a second brand color fighting
    /// the cyan) — the human register is defined by structure, so this is just
    /// the resting hairline metal at full strength.
    static var userRule: NSColor { .traceSilver }
}

/// One type scale, used everywhere. Hierarchy is carried by weight and space
/// rather than by large size jumps, because every surface here is small.
enum Type {
    /// Machine readouts only — backend, quant, context, live rate, code spans.
    /// Monospace-as-small-label is normally a templated tell; it earns its place
    /// here because these values are numeric and update in place, where
    /// proportional digits visibly jitter. It appears nowhere else.
    static func readout(_ size: CGFloat = 10.5, weight: NSFont.Weight = .medium) -> NSFont {
        NSFont.monospacedSystemFont(ofSize: size, weight: weight)
    }
    static let meta = NSFont.systemFont(ofSize: 11, weight: .regular)
    static let bodySize: CGFloat = 13.5
    static let body = NSFont.systemFont(ofSize: bodySize)
    static let bodyBold = NSFont.systemFont(ofSize: bodySize, weight: .semibold)
    static let input = NSFont.systemFont(ofSize: 15, weight: .regular)

    /// Prose paragraph style: generous leading and a measure capped near 72
    /// characters. `indent` is the left inset that marks which register a turn
    /// belongs to (see `Metric.ruleIndent`).
    static func prose(indent: CGFloat = 0) -> NSMutableParagraphStyle {
        let p = NSMutableParagraphStyle()
        p.lineHeightMultiple = 1.38
        p.paragraphSpacing = 2
        p.headIndent = indent
        p.firstLineHeadIndent = indent
        return p
    }

    /// ~72 characters at the body size — the comfortable measure for a
    /// sans-serif. The transcript's text container is clamped to this even in a
    /// wide window, so resizing gains whitespace rather than unreadable lines.
    static let measure: CGFloat = 640
}

/// Shared metrics. One radius family, one rule weight, one rhythm.
enum Metric {
    static let panelRadius: CGFloat = 14
    static let hairline: CGFloat = 1
    /// Weight of the left rule that marks a transcript turn.
    static let ruleWidth: CGFloat = 2
    /// Text inset from that rule.
    static let ruleIndent: CGFloat = 14
    static let gutter: CGFloat = 16
    static let readoutHeight: CGFloat = 26
}
