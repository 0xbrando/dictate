"""Native pop-ups with a coloured symbol tile, and plain symbols for the menu."""

from __future__ import annotations

import AppKit


def _white(glyph: AppKit.NSImage) -> AppKit.NSImage:
    """Tint the whole symbol, which keeps cut-out parts such as clock hands see-through."""
    def draw(rect) -> bool:
        glyph.drawInRect_(rect)
        AppKit.NSColor.whiteColor().set()
        AppKit.NSRectFillUsingOperation(rect, AppKit.NSCompositingOperationSourceAtop)
        return True

    return AppKit.NSImage.imageWithSize_flipped_drawingHandler_(glyph.size(), False, draw)


def tile(symbol: str, color: str, size: int) -> AppKit.NSImage:
    """Draw a white SF Symbol on a rounded square, like the icons in iOS Settings."""
    base = getattr(AppKit.NSColor, f"system{color}Color")()
    glyph = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)
    if glyph is not None:
        glyph = _white(glyph.imageWithSymbolConfiguration_(
            AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                size * 0.5, AppKit.NSFontWeightMedium
            )
        ))

    def draw(rect) -> bool:
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, size * 0.24, size * 0.24)
        top = base.blendedColorWithFraction_ofColor_(0.22, AppKit.NSColor.whiteColor()) or base
        AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(top, base).drawInBezierPath_angle_(path, -90)
        if glyph is not None:
            w, h = glyph.size()
            fit = min(1.0, size * 0.68 / max(w, h))
            w, h = w * fit, h * fit
            glyph.drawInRect_(AppKit.NSMakeRect((size - w) / 2, (size - h) / 2, w, h))
        return True

    return AppKit.NSImage.imageWithSize_flipped_drawingHandler_((size, size), False, draw)


def _alert_icon(symbol: str, color: str) -> AppKit.NSImage:
    """A 52-point tile in the 64-point space macOS gives it: level with the text, with room above the title."""
    art = tile(symbol, color, 52)

    def draw(_rect) -> bool:
        art.drawInRect_(AppKit.NSMakeRect(2, 12, 52, 52))
        return True

    return AppKit.NSImage.imageWithSize_flipped_drawingHandler_((64, 64), False, draw)


def add_icon(menu_item: AppKit.NSMenuItem, symbol: str) -> None:
    """Give a menu row a plain symbol, centred so that the text in every row lines up."""
    glyph = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None)

    def draw(_rect) -> bool:
        w, h = glyph.size()
        glyph.drawInRect_(AppKit.NSMakeRect((20 - w) / 2, (16 - h) / 2, w, h))
        return True

    image = AppKit.NSImage.imageWithSize_flipped_drawingHandler_((20, 16), False, draw)
    image.setTemplate_(True)  # macOS picks the colour: light, dark or highlighted
    menu_item.setImage_(image)
    if menu_item.respondsToSelector_("setPreferredImageVisibility:"):
        menu_item.setPreferredImageVisibility_(1)  # macOS 27 hides menu icons unless told they're wanted


def _run(title: str, message: str, icon: tuple[str, str], ok: str, cancel: str | None,
         destructive: bool = False, field: AppKit.NSTextField | None = None,
         take_keyboard: bool = True) -> bool:
    alert = AppKit.NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(message)
    alert.setIcon_(_alert_icon(*icon))
    alert.addButtonWithTitle_(ok).setHasDestructiveAction_(destructive)
    if cancel:
        alert.addButtonWithTitle_(cancel).setKeyEquivalent_("\x1b")  # Escape
    if field is not None:
        alert.setAccessoryView_(field)
        alert.window().setInitialFirstResponder_(field)

    window = alert.window()
    window.setLevel_(AppKit.NSModalPanelWindowLevel)
    if take_keyboard:
        # Dictate can't become the front app, so ask for the keyboard the way Spotlight does.
        window.setStyleMask_(window.styleMask() | AppKit.NSWindowStyleMaskNonactivatingPanel)
        timer = AppKit.NSTimer.timerWithTimeInterval_repeats_block_(
            0.05, False, lambda _timer: window.makeKeyAndOrderFront_(None)
        )
        AppKit.NSRunLoop.mainRunLoop().addTimer_forMode_(timer, AppKit.NSModalPanelRunLoopMode)
    return alert.runModal() == AppKit.NSAlertFirstButtonReturn


def confirm(title: str, message: str, icon: tuple[str, str], ok: str, cancel: str,
            destructive: bool = False, take_keyboard: bool = True) -> bool:
    """Ask a question. True means the first button was pressed."""
    return _run(title, message, icon, ok, cancel, destructive, take_keyboard=take_keyboard)


def warn(title: str, message: str) -> None:
    _run(title, message, ("exclamationmark.triangle.fill", "Orange"), "OK", None)


def ask_text(title: str, message: str, icon: tuple[str, str], ok: str,
             text: str = "", placeholder: str = "") -> str | None:
    """Ask for one line of text. None means it was cancelled."""
    from rumps.text_field import Editing  # adds Command-V and friends, which need a menu bar otherwise

    field = Editing.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 228, 28))
    field.setBezelStyle_(AppKit.NSTextFieldRoundedBezel)
    field.setUsesSingleLineMode_(True)
    field.setStringValue_(text)
    field.setPlaceholderString_(placeholder)
    return field.stringValue().strip() if _run(title, message, icon, ok, "Cancel", field=field) else None
