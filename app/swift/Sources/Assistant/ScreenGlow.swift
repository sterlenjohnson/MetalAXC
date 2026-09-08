import Cocoa

/// Full-screen edge glow that mimics Apple Intelligence / Siri on iOS 18/macOS 15:
/// an iridescent, softly-blurred rainbow ring that wraps the perimeter of the
/// display while the assistant is listening / thinking. See research:
/// "elegant glowing light that wraps around the edge of the screen when Siri
/// is active" (apple.com/newsroom) — a shimmering edge-to-edge rainbow, not an orb.
final class ScreenGlow {
    static let shared = ScreenGlow()
    private var windows: [NSWindow] = []
    private var hideWork: DispatchWorkItem?

    private init() {}

    /// Show a soft rainbow border around every screen for `duration` seconds.
    /// If already visible, the timer is extended.
    func flash(duration: TimeInterval = 2.8) {
        show()
        hideWork?.cancel()
        let w = DispatchWorkItem { [weak self] in self?.hide() }
        hideWork = w
        DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: w)
    }

    func show() {
        if !windows.isEmpty {
            // already visible — just bump alpha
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
        hideWork?.cancel()
        hideWork = nil
        let ws = windows
        windows = []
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

        // Rainbow edge ring — thick soft border around the screen perimeter.
        let thickness: CGFloat = 10
        let blur: CGFloat = 22

        let container = NSView(frame: content.bounds)
        container.wantsLayer = true
        container.autoresizingMask = [.width, .height]
        // inner clear, outer gradient
        let gradient = CAGradientLayer()
        gradient.frame = container.bounds
        gradient.colors = [
            NSColor.systemBlue.cgColor,
            NSColor.systemPurple.cgColor,
            NSColor.systemPink.cgColor,
            NSColor.systemOrange.cgColor,
            NSColor.systemTeal.cgColor,
            NSColor.systemBlue.cgColor,
        ]
        gradient.startPoint = CGPoint(x: 0, y: 0.5)
        gradient.endPoint = CGPoint(x: 1, y: 0.5)
        gradient.locations = [0, 0.2, 0.4, 0.6, 0.8, 1.0] as [NSNumber]

        // Mask to a hollow rectangle (just the edge)
        let outer = NSBezierPath(rect: container.bounds)
        let inner = NSBezierPath(rect: container.bounds.insetBy(dx: thickness, dy: thickness))
        let path = CGMutablePath()
        path.addPath(outer.cgPath)
        path.addPath(inner.cgPath)
        let mask = CAShapeLayer()
        mask.path = path
        mask.fillRule = .evenOdd
        gradient.mask = mask
        // soft blur on the edge
        gradient.masksToBounds = false

        // Wrap in a view so we can blur via CIFilter (fallback: just opacity)
        container.layer?.addSublayer(gradient)
        // faint outer glow via shadow
        container.layer?.shadowColor = NSColor.systemPurple.cgColor
        container.layer?.shadowRadius = blur
        container.layer?.shadowOpacity = 0.55
        container.layer?.shadowOffset = .zero
        container.layer?.masksToBounds = false

        // Add a subtle animated shimmer by cycling hue
        let shimmer = CABasicAnimation(keyPath: "opacity")
        shimmer.fromValue = 0.75
        shimmer.toValue = 1.0
        shimmer.duration = 1.1
        shimmer.autoreverses = true
        shimmer.repeatCount = .infinity
        gradient.add(shimmer, forKey: "shimmer")

        content.addSubview(container)
        win.contentView = content
        return win
    }
}
