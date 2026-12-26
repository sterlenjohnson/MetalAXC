import Cocoa

/// The panel shell: one frosted vibrant surface, one border, one meaning.
///
/// This used to stack a `.popover` blur, a white "Liquid Glass" specular
/// gradient, and a cyan ring that breathed permanently — so the border the
/// comment called "the mark of a live engine" was also the border shown while
/// nothing was happening. A signal that is always on carries no information.
///
/// Now the ring rests as a `traceSilver` hairline and only lights and breathes
/// while tokens are arriving (`Shell.isActive`). The specular wash is gone; it
/// was decoration, and the material underneath already reads as glass. The
/// ring also reflows on resize, which the fixed-bounds version did not.
enum Glow {
    /// Handle to a panel's border so callers can flip it between resting and
    /// generating. Held by the controller that owns the window.
    final class Shell {
        private let ring = CAGradientLayer()
        private let mask = CAShapeLayer()
        private weak var content: NSView?
        private let radius: CGFloat
        private let borderWidth: CGFloat

        /// True only while the engine is producing tokens.
        var isActive: Bool = false {
            didSet {
                guard isActive != oldValue else { return }
                applyState()
            }
        }

        init(content: NSView, radius: CGFloat, borderWidth: CGFloat) {
            self.content = content
            self.radius = radius
            self.borderWidth = borderWidth

            ring.startPoint = CGPoint(x: 0, y: 0.5)
            ring.endPoint = CGPoint(x: 1, y: 0.5)
            ring.locations = [0, 0.5, 1.0]
            mask.fillRule = .evenOdd
            ring.mask = mask
            content.layer?.addSublayer(ring)

            reflow()
            applyState()

            content.postsFrameChangedNotifications = true
            NotificationCenter.default.addObserver(
                forName: NSView.frameDidChangeNotification, object: content, queue: .main
            ) { [weak self] _ in self?.reflow() }
        }

        deinit { NotificationCenter.default.removeObserver(self) }

        /// Re-cuts the hollow rounded-rect border path for the current size.
        func reflow() {
            guard let content else { return }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            ring.frame = content.bounds
            let outer = NSBezierPath(roundedRect: content.bounds, xRadius: radius, yRadius: radius)
            let inner = NSBezierPath(
                roundedRect: content.bounds.insetBy(dx: borderWidth, dy: borderWidth),
                xRadius: max(0, radius - borderWidth),
                yRadius: max(0, radius - borderWidth)
            )
            let path = CGMutablePath()
            path.addPath(outer.cgPath)
            path.addPath(inner.cgPath)
            mask.path = path
            CATransaction.commit()
        }

        private func applyState() {
            let color: NSColor = isActive ? .diodeGlow : .traceSilver
            let edgeAlpha: CGFloat = isActive ? 0.45 : 0.28
            let midAlpha: CGFloat = isActive ? 1.0 : 0.28
            ring.colors = [
                color.withAlphaComponent(edgeAlpha).cgColor,
                color.withAlphaComponent(midAlpha).cgColor,
                color.withAlphaComponent(edgeAlpha).cgColor,
            ]
            if isActive {
                addBreathingPulse(to: ring)
            } else {
                ring.removeAnimation(forKey: "breathe")
                ring.opacity = 1
            }
        }
    }

    /// Frosted vibrant background plus a resting border. No forced appearance,
    /// so the panel follows the system's light/dark setting like every native
    /// Apple panel.
    @discardableResult
    static func apply(to window: NSWindow, content: NSView, radius: CGFloat, borderWidth: CGFloat = 1.5) -> Shell {
        content.wantsLayer = true
        content.layer?.cornerRadius = radius
        content.layer?.masksToBounds = true
        content.layer?.backgroundColor = NSColor.clear.cgColor

        let vev = NSVisualEffectView(frame: content.bounds)
        vev.autoresizingMask = [.width, .height]
        vev.material = .popover
        vev.blendingMode = .behindWindow
        vev.state = .active
        vev.wantsLayer = true
        vev.layer?.cornerRadius = radius
        content.addSubview(vev, positioned: .below, relativeTo: nil)

        window.hasShadow = true
        return Shell(content: content, radius: radius, borderWidth: borderWidth)
    }

    /// A slow opacity breathe rather than a hue-cycling marquee — reads as
    /// instrumentation quietly indicating "running," not a decorative animation.
    /// Respects Reduce Motion: the ring still lights, it just holds steady.
    static func addBreathingPulse(to layer: CALayer) {
        guard !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else {
            layer.opacity = 1
            return
        }
        let anim = CABasicAnimation(keyPath: "opacity")
        anim.fromValue = 0.6
        anim.toValue = 1.0
        anim.duration = 2.4
        anim.autoreverses = true
        anim.repeatCount = .infinity
        anim.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        layer.add(anim, forKey: "breathe")
    }
}
