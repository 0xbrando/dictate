"""Tests for the iOS-style pop-ups and menu icons."""

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import AppKit
import pytest

from dictate import popups

SOURCE = "".join(Path(popups.__file__).with_name(name).read_text() for name in ("menubar.py", "popups.py"))
ICONS = sorted(set(re.findall(r'"(?!status")([a-z0-9.]+)", "([A-Z][a-z]+)"', SOURCE)))


@pytest.mark.parametrize("symbol, color", ICONS)
def test_every_icon_exists_and_draws(symbol, color):
    """macOS returns nothing for an unknown symbol, which would leave a blank tile."""
    assert AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, None) is not None
    assert popups.tile(symbol, color).TIFFRepresentation() is not None


def test_menu_icons_stay_visible_on_macos_27():
    item = AppKit.NSMenuItem.alloc().init()
    popups.add_tile(item, "mic.fill", "Blue")
    assert item.image() is not None
    if item.respondsToSelector_("preferredImageVisibility"):
        assert item.preferredImageVisibility() == 1


@pytest.fixture
def mac():
    """A stand-in for macOS, so no window opens."""
    with patch("dictate.popups.AppKit") as kit, patch("dictate.popups._alert_icon"):
        kit.NSAlertFirstButtonReturn = 1000
        kit.NSWindowStyleMaskNonactivatingPanel = 128
        kit.alert = kit.NSAlert.alloc.return_value.init.return_value
        kit.alert.window.return_value.styleMask.return_value = 1
        yield kit


@pytest.mark.parametrize("button, answer", [(1000, True), (1001, False)])
def test_confirm_returns_the_answer(mac, button, answer):
    mac.alert.runModal.return_value = button
    assert popups.confirm("Title", "Message", ("mic.fill", "Blue"), "Yes", "No") is answer


def test_a_popup_that_opens_by_itself_does_not_take_the_keyboard(mac):
    """Otherwise an Enter meant for another app would answer it."""
    popups.confirm("Title", "Message", ("mic.fill", "Blue"), "Yes", "No", take_keyboard=False)
    mac.NSTimer.timerWithTimeInterval_repeats_block_.assert_not_called()
    popups.confirm("Title", "Message", ("mic.fill", "Blue"), "Yes", "No")
    mac.NSTimer.timerWithTimeInterval_repeats_block_.assert_called_once()


@pytest.mark.parametrize("button, answer", [(1000, "OpenClaw"), (1001, None)])
def test_ask_text_returns_the_text_or_none(mac, button, answer):
    mac.alert.runModal.return_value = button
    editing = MagicMock()
    editing.Editing.alloc.return_value.initWithFrame_.return_value.stringValue.return_value = " OpenClaw "
    with patch.dict("sys.modules", {"rumps.text_field": editing}):
        assert popups.ask_text("Title", "Message", ("mic.fill", "Blue"), "Add") == answer
