import Cocoa

/// Crisp, correctly-tinted SF Symbol icons.
///
/// The UI used to embed raw Unicode glyphs (⧉ ↻ ✦ ◉ 🔍) directly into text
/// runs alongside system-font labels. SF Pro doesn't cover most of those code
/// points, so AppKit silently substitutes a fallback font for just that one
/// character — same string, two different fonts glued together, which is
/// what read as "font issues." SF Symbols render as real vector glyphs at
/// the surrounding text's size and take an explicit tint, so there's no
/// fallback and no color mismatch (🔍 in particular is emoji-presentation —
/// a fixed-color glyph that ignores any text color entirely).
enum Icon {
    /// A template SF Symbol filled with `color`. NSButton's `contentTintColor`
    /// only reliably tints a handful of control styles, so we bake the tint
    /// into the image itself.
    static func tinted(_ symbolName: String, pointSize: CGFloat, weight: NSFont.Weight = .medium, color: NSColor) -> NSImage? {
        guard let base = NSImage(systemSymbolName: symbolName, accessibilityDescription: nil),
              let sized = base.withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: pointSize, weight: weight)) else {
            return nil
        }
        let size = sized.size
        let img = NSImage(size: size)
        img.lockFocus()
        sized.draw(in: NSRect(origin: .zero, size: size))
        color.set()
        NSRect(origin: .zero, size: size).fill(using: .sourceAtop)
        img.unlockFocus()
        return img
    }

    /// An inline icon + text run, baseline-aligned — for labels that used to
    /// embed a Unicode glyph directly in the string (e.g. "✦ Apple Intelligence").
    static func label(_ symbolName: String, _ text: String, pointSize: CGFloat, weight: NSFont.Weight = .semibold, color: NSColor) -> NSAttributedString {
        let result = NSMutableAttributedString()
        if let img = tinted(symbolName, pointSize: pointSize, weight: weight, color: color) {
            let attachment = NSTextAttachment()
            attachment.image = img
            attachment.bounds = CGRect(x: 0, y: (pointSize - img.size.height) / 2 - 1, width: img.size.width, height: img.size.height)
            result.append(NSAttributedString(attachment: attachment))
            result.append(NSAttributedString(string: " ", attributes: [.font: NSFont.systemFont(ofSize: pointSize, weight: weight)]))
        }
        result.append(NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: pointSize, weight: weight),
            .foregroundColor: color
        ]))
        return result
    }
}
