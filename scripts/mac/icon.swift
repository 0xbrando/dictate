import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
for pt in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let size = pt * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size, bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        let transform = NSAffineTransform()
        transform.scale(by: CGFloat(size) / 1024)
        transform.concat()
        let body = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 190, yRadius: 190)
        NSGradient(starting: NSColor(srgbRed: 0.19, green: 0.84, blue: 0.81, alpha: 1),
                   ending: NSColor(srgbRed: 0.16, green: 0.24, blue: 0.75, alpha: 1))!.draw(in: body, angle: -64)
        NSColor.white.setFill()
        for (index, h) in [166, 326, 508, 326, 166].enumerated() {
            let rect = NSRect(x: 251 + 112 * index, y: 512 - h / 2, width: 74, height: h)
            NSBezierPath(roundedRect: rect, xRadius: 37, yRadius: 37).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        let filename = "icon_\(pt)x\(pt)" + (scale == 2 ? "@2x" : "") + ".png"
        try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent(filename))
    }
}
