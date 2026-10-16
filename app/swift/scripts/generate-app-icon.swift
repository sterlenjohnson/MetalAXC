#!/usr/bin/env swift
import AppKit

// Draws the app icon procedurally (same idiom as Icons.swift's vector glyph
// drawing) instead of shipping a rasterized image: a circuit-board field
// carrying a plain apple silhouette with one seam of Diode Cyan cut through
// it — this app's whole premise in one mark. It exists because Apple's own
// on-device path (Metal) is broken on this machine's GPU, so everything
// here runs through a workaround (Vulkan/MoltenVK) instead; the crack is
// that workaround made visible, not decoration. See Theme.swift for the
// palette and CLAUDE.md for the Metal-correctness-bug background.
//
// Usage: swift generate-app-icon.swift <output .iconset dir>
// Then:  iconutil -c icns <output .iconset dir> -o AppIcon.icns

let boardNavy = NSColor(srgbRed: 0x10/255, green: 0x1C/255, blue: 0x30/255, alpha: 1)
let traceSilver = NSColor(srgbRed: 0xAE/255, green: 0xB8/255, blue: 0xC4/255, alpha: 1)
let diodeGlow = NSColor(srgbRed: 0x4F/255, green: 0xE3/255, blue: 0xD6/255, alpha: 1)
let appleWhite = NSColor(srgbRed: 0xF2/255, green: 0xF5/255, blue: 0xF7/255, alpha: 1)

/// Body only (no stem — the stem is drawn separately, after the top notch
/// cut, so the notch doesn't eat into it).
func appleBodyPath(in rect: NSRect) -> NSBezierPath {
    let path = NSBezierPath()
    let w = rect.width, h = rect.height
    // Two overlapping lobes (bigger right lobe, classic apple asymmetry),
    // solid-filled together so the overlap reads as one silhouette.
    let leftLobe = NSRect(x: rect.minX, y: rect.minY, width: w * 0.62, height: h * 0.86)
    let rightLobe = NSRect(x: rect.minX + w * 0.30, y: rect.minY, width: w * 0.70, height: h * 0.90)
    path.appendOval(in: leftLobe)
    path.appendOval(in: rightLobe)
    return path
}

func stemPath(in rect: NSRect) -> NSBezierPath {
    let w = rect.width, h = rect.height
    let stem = NSRect(x: rect.midX - w * 0.025, y: rect.minY + h * 0.83, width: w * 0.05, height: h * 0.14)
    return NSBezierPath(roundedRect: stem, xRadius: w * 0.02, yRadius: w * 0.02)
}

/// The dip between the two lobes at the top — carved out afterward with the
/// background color, since the two filled ovals alone read more like a
/// rounded blob than a recognizable apple without it. Sized to the lobes'
/// actual shoulder line (~0.86-0.90h), not the stem above it.
func topNotchPath(in rect: NSRect) -> NSBezierPath {
    let w = rect.width, h = rect.height
    let notch = NSBezierPath()
    let baseY = rect.minY + h * 0.80
    let tipY = rect.minY + h * 0.90
    notch.move(to: NSPoint(x: rect.midX - w * 0.09, y: baseY))
    notch.curve(to: NSPoint(x: rect.midX + w * 0.015, y: tipY),
                controlPoint1: NSPoint(x: rect.midX - w * 0.04, y: baseY + h * 0.03),
                controlPoint2: NSPoint(x: rect.midX - w * 0.02, y: tipY - h * 0.02))
    notch.curve(to: NSPoint(x: rect.midX + w * 0.11, y: baseY),
                controlPoint1: NSPoint(x: rect.midX + w * 0.05, y: tipY - h * 0.02),
                controlPoint2: NSPoint(x: rect.midX + w * 0.08, y: baseY + h * 0.03))
    notch.close()
    return notch
}

func leafPath(in rect: NSRect) -> NSBezierPath {
    let w = rect.width, h = rect.height
    let leaf = NSBezierPath()
    let base = NSPoint(x: rect.midX + w * 0.02, y: rect.maxY - h * 0.02)
    leaf.move(to: base)
    leaf.curve(to: NSPoint(x: base.x + w * 0.30, y: base.y + h * 0.10),
               controlPoint1: NSPoint(x: base.x + w * 0.06, y: base.y + h * 0.16),
               controlPoint2: NSPoint(x: base.x + w * 0.20, y: base.y + h * 0.18))
    leaf.curve(to: base,
               controlPoint1: NSPoint(x: base.x + w * 0.16, y: base.y + h * 0.02),
               controlPoint2: NSPoint(x: base.x + w * 0.06, y: base.y - h * 0.02))
    leaf.close()
    return leaf
}

/// A jagged seam standing in for the bite — this app's workaround made
/// visible, not Apple's own notch.
func crackPath(in rect: NSRect) -> NSBezierPath {
    let w = rect.width, h = rect.height
    let pts: [NSPoint] = [
        NSPoint(x: rect.minX + w * 0.58, y: rect.maxY - h * 0.06),
        NSPoint(x: rect.minX + w * 0.42, y: rect.maxY - h * 0.34),
        NSPoint(x: rect.minX + w * 0.60, y: rect.maxY - h * 0.50),
        NSPoint(x: rect.minX + w * 0.38, y: rect.minY + h * 0.18),
    ]
    let path = NSBezierPath()
    path.move(to: pts[0])
    for p in pts.dropFirst() { path.line(to: p) }
    return path
}

func drawIcon(size: CGFloat) -> NSImage {
    let image = NSImage(size: NSSize(width: size, height: size))
    image.lockFocus()
    let ctx = NSGraphicsContext.current!.cgContext

    // Board Navy field, full bleed — macOS clips every app icon to its
    // standard squircle + system drop shadow, so no manual masking here.
    boardNavy.setFill()
    NSRect(x: 0, y: 0, width: size, height: size).fill()

    // Corner trace ticks — reads at 1024/512/256, recedes to nothing by
    // 32/16, which is correct: fine PCB detail shouldn't survive to menu-bar
    // scale, only the silhouette + crack should.
    let tick = size * 0.16
    let inset = size * 0.10
    traceSilver.withAlphaComponent(0.55).setStroke()
    let strokeW = max(1, size * 0.006)
    for (dx, dy, hx, hy) in [(inset, size - inset, 1.0, -1.0), (size - inset, size - inset, -1.0, -1.0),
                              (inset, inset, 1.0, 1.0), (size - inset, inset, -1.0, 1.0)] {
        let p = NSBezierPath()
        p.lineWidth = strokeW
        p.move(to: NSPoint(x: dx, y: dy))
        p.line(to: NSPoint(x: dx + tick * hx, y: dy))
        p.move(to: NSPoint(x: dx, y: dy))
        p.line(to: NSPoint(x: dx, y: dy + tick * hy))
        p.stroke()
    }

    // Apple silhouette, centered, ~64% of the frame — Big Sur icon grids
    // keep content inset from the full canvas so it doesn't crowd the
    // system's own corner mask/shadow.
    let appleRect = NSRect(x: size * 0.24, y: size * 0.16, width: size * 0.52, height: size * 0.62)
    let body = appleBodyPath(in: appleRect)
    appleWhite.setFill()
    body.fill()
    boardNavy.setFill()
    topNotchPath(in: appleRect).fill()
    appleWhite.setFill()
    stemPath(in: appleRect).fill()

    let leaf = leafPath(in: appleRect)
    appleWhite.withAlphaComponent(0.9).setFill()
    leaf.fill()

    // Clip the crack + diode to the apple silhouette so the seam reads as
    // cut *through* the fruit rather than floating over it.
    ctx.saveGState()
    body.addClip()
    let crack = crackPath(in: appleRect)
    crack.lineWidth = size * 0.028
    crack.lineJoinStyle = .round
    crack.lineCapStyle = .round
    ctx.setShadow(offset: .zero, blur: size * 0.05, color: diodeGlow.withAlphaComponent(0.9).cgColor)
    diodeGlow.setStroke()
    crack.stroke()
    ctx.restoreGState()

    // A single diode at the crack's midpoint — the "engine live" glow.
    let diodeCenter = NSPoint(x: appleRect.minX + appleRect.width * 0.60, y: appleRect.minY + appleRect.height * 0.50)
    let diodeR = size * 0.024
    ctx.saveGState()
    ctx.setShadow(offset: .zero, blur: size * 0.06, color: diodeGlow.cgColor)
    diodeGlow.setFill()
    NSBezierPath(ovalIn: NSRect(x: diodeCenter.x - diodeR, y: diodeCenter.y - diodeR, width: diodeR * 2, height: diodeR * 2)).fill()
    ctx.restoreGState()

    image.unlockFocus()
    return image
}

func pngData(_ image: NSImage, pixels: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                                bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: pixels, height: pixels)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    image.draw(in: NSRect(x: 0, y: 0, width: pixels, height: pixels), from: .zero, operation: .copy, fraction: 1)
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

// MARK: - Entry point

let args = CommandLine.arguments
guard args.count > 1 else {
    FileHandle.standardError.write("usage: swift generate-app-icon.swift <output .iconset dir>\n".data(using: .utf8)!)
    exit(1)
}
let outDir = args[1]
try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

let variants: [(String, Int)] = [
    ("icon_16x16", 16), ("icon_16x16@2x", 32),
    ("icon_32x32", 32), ("icon_32x32@2x", 64),
    ("icon_128x128", 128), ("icon_128x128@2x", 256),
    ("icon_256x256", 256), ("icon_256x256@2x", 512),
    ("icon_512x512", 512), ("icon_512x512@2x", 1024),
]

for (name, px) in variants {
    // Redraw the vector at each target size rather than resampling a single
    // bitmap, so small sizes stay crisp instead of blurry.
    let img = drawIcon(size: CGFloat(px))
    let data = pngData(img, pixels: px)
    let path = (outDir as NSString).appendingPathComponent("\(name).png")
    try? data.write(to: URL(fileURLWithPath: path))
    print("wrote \(path) (\(px)x\(px))")
}
