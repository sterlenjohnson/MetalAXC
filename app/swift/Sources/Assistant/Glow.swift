import Cocoa

/// Apple-Intelligence / Galaxy-AI style visuals: a frosted vibrant panel with a
/// multicolor glowing border and a soft outer glow.
enum Glow {
    enum Style {
        case dark  // chat outer frame
        case light // palette - Type to Siri light
        case edge  // screen edge
    }

    static func apply(to window: NSWindow, content: NSView, radius: CGFloat, borderWidth: CGFloat = 2.2) {
        apply(to: window, content: content, radius: radius, borderWidth: borderWidth, style: .dark)
    }

    static func apply(to window: NSWindow, content: NSView, radius: CGFloat, borderWidth: CGFloat, style: Style) {
        content.wantsLayer = true
        content.layer?.cornerRadius = radius
        content.layer?.masksToBounds = true
        content.layer?.backgroundColor = NSColor.clear.cgColor

        // Frosted vibrant background
        let vev = NSVisualEffectView(frame: content.bounds)
        vev.autoresizingMask = [.width, .height]
        switch style {
        case .dark:
            vev.material = .popover
            vev.appearance = NSAppearance(named: .darkAqua)
        case .light:
            vev.material = .hudWindow
            vev.appearance = NSAppearance(named: .aqua)
            // light translucency - boost vibrancy
            vev.alphaValue = 0.92
        case .edge:
            vev.material = .popover
            vev.appearance = NSAppearance(named: .darkAqua)
            vev.alphaValue = 0.55
        }
        vev.blendingMode = .behindWindow
        vev.state = .active
        vev.wantsLayer = true
        vev.layer?.cornerRadius = radius
        content.addSubview(vev, positioned: .below, relativeTo: nil)

        // Liquid Glass specular highlight — subtle top shine like visionOS/Tahoe
        let highlight = CAGradientLayer()
        highlight.frame = CGRect(x: 0, y: content.bounds.height * 0.55, width: content.bounds.width, height: content.bounds.height * 0.45)
        highlight.colors = [NSColor.white.withAlphaComponent(0.28).cgColor, NSColor.white.withAlphaComponent(0.0).cgColor]
        highlight.startPoint = CGPoint(x: 0.5, y: 1)
        highlight.endPoint = CGPoint(x: 0.5, y: 0)
        highlight.cornerRadius = radius
        highlight.masksToBounds = true
        // clip highlight to the same rounded rect
        let hlMask = CAShapeLayer()
        hlMask.path = NSBezierPath(roundedRect: content.bounds, xRadius: radius, yRadius: radius).cgPath
        highlight.mask = hlMask
        highlight.opacity = 0.55
        content.layer?.addSublayer(highlight)

        // Multicolor gradient border ring — Apple Intelligence rainbow
        let gradient = CAGradientLayer()
        gradient.frame = content.bounds
        gradient.colors = [
            NSColor.systemBlue.cgColor,
            NSColor.systemPurple.cgColor,
            NSColor.systemPink.cgColor,
            NSColor.systemOrange.cgColor,
            NSColor.systemTeal.cgColor,
            NSColor.systemBlue.cgColor,
        ]
        // angled rainbow like iOS Siri edge
        gradient.startPoint = CGPoint(x: 0, y: 0.5)
        gradient.endPoint = CGPoint(x: 1, y: 0.5)
        // smooth rainbow distribution
        gradient.locations = [0, 0.22, 0.45, 0.66, 0.85, 1.0] as [NSNumber]

        let outer = NSBezierPath(roundedRect: content.bounds, xRadius: radius, yRadius: radius)
        let inner = NSBezierPath(
            roundedRect: content.bounds.insetBy(dx: borderWidth, dy: borderWidth),
            xRadius: max(0, radius - borderWidth),
            yRadius: max(0, radius - borderWidth)
        )
        let path = CGMutablePath()
        path.addPath(outer.cgPath)
        path.addPath(inner.cgPath)
        let mask = CAShapeLayer()
        mask.path = path
        mask.fillRule = .evenOdd
        gradient.mask = mask
        // subtle animation — slowly shift
        let anim = CABasicAnimation(keyPath: "transform.rotation.z")
        anim.fromValue = 0
        anim.toValue = Double.pi * 2
        anim.duration = 12
        anim.repeatCount = .infinity
        anim.isRemovedOnCompletion = false
        // don't rotate the whole gradient (would clip), keep static but shimmer via colors
        content.layer?.addSublayer(gradient)
        window.hasShadow = true
    }
}
