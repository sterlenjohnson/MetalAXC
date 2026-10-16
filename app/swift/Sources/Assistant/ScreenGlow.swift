import Cocoa

/// Full-screen edge glow, shown only while the local engine is generating.
///
/// It used to `flash()` for a couple of seconds every time a window opened,
/// which meant a breathing ring around the whole display on every ⌥Space
/// whether or not anything was running — so it stopped meaning "working" and
/// became decoration. It now switches on and off with the readout's rate and
/// the panel border, as one signal, and is dialled well down: this is a
/// peripheral cue for when the window is behind something, not the main event.
/// The readout strip is where this UI spends its boldness.
final class ScreenGlow {
    static let shared = ScreenGlow()
    private var windows: [NSWindow] = []

    private init() {}

    func show() {
        if !windows.isEmpty {
            for w in windows { w.alphaValue = 1 }
            return
        }
        for screen in NSScreen.screens {
            let w = makeWindow(for: screen)
            w.orderFrontRegardless()
            w.alphaValue = 0
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.35
                w.animator().alphaValue = 1
            }
            windows.append(w)
        }
    }

    func hide() {
        let ws = windows
        windows = []
        guard !ws.isEmpty else { return }
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.45
            for w in ws { w.animator().alphaValue = 0 }
        }, completionHandler: {
            for w in ws { w.orderOut(nil) }
        })
    }

    private func makeWindow(for screen: NSScreen) -> NSWindow {
        let frame = screen.frame
        let win = NSWindow(contentRect: frame,
                           styleMask: .borderless,
                           backing: .buffered,
                           defer: false)
        win.backgroundColor = .clear
        win.isOpaque = false
        win.hasShadow = false
        win.ignoresMouseEvents = true
        // above normal windows but not above the palette itself (.floating)
        win.level = .screenSaver
        win.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle]
        win.isReleasedWhenClosed = false
        win.alphaValue = 0

        let content = NSView(frame: NSRect(origin: .zero, size: frame.size))
        content.wantsLayer = true
        content.layer?.backgroundColor = NSColor.clear.cgColor

        let thickness: CGFloat = 5
        let gradient = CAGradientLayer()
        gradient.frame = content.bounds
        gradient.colors = [
            NSColor.diodeGlow.withAlphaComponent(0.22).cgColor,
            NSColor.diodeGlow.withAlphaComponent(0.6).cgColor,
            NSColor.diodeGlow.withAlphaComponent(0.22).cgColor,
        ]
        gradient.startPoint = CGPoint(x: 0, y: 0.5)
        gradient.endPoint = CGPoint(x: 1, y: 0.5)
        gradient.locations = [0, 0.5, 1.0]

        // Hollow rectangle — just the screen's perimeter.
        let outer = NSBezierPath(rect: content.bounds)
        let inner = NSBezierPath(rect: content.bounds.insetBy(dx: thickness, dy: thickness))
        let path = CGMutablePath()
        path.addPath(outer.cgPath)
        path.addPath(inner.cgPath)
        let mask = CAShapeLayer()
        mask.path = path
        mask.fillRule = .evenOdd
        gradient.mask = mask
        gradient.masksToBounds = false

        content.layer?.shadowColor = NSColor.diodeGlow.cgColor
        content.layer?.shadowRadius = 14
        content.layer?.shadowOpacity = 0.3
        content.layer?.shadowOffset = .zero
        content.layer?.masksToBounds = false
        content.layer?.addSublayer(gradient)

        // The same breathing pulse the panel border uses, so the screen edge and
        // the window read as one signal. Holds steady under Reduce Motion.
        Glow.addBreathingPulse(to: gradient)

        win.contentView = content
        return win
    }
}
