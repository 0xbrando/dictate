#!/bin/bash
# Build on Apple Silicon with uv's managed CPython, Xcode and the macOS SDK.
set -euo pipefail
cd "$(dirname "$0")/.."
python="$(uv python find --managed-python 3.12)"
version=$("$python" -c 'from dictate import __version__; print(__version__)')
out="${OUTPUT_DIR:-$PWD/dist}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
dmg="$out/Dictate-v$version-arm64.dmg"
if [[ -e "$out/Dictate.app" || -e "$dmg" ]]; then
    echo "Choose an empty OUTPUT_DIR to keep previous builds intact." >&2
    exit 1
fi
work=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -rf "$work"' EXIT
if [[ -z "${SWIFT_HELPER:-}" ]]; then
    swift build -c release --package-path swift-stt
    SWIFT_HELPER="$(swift build -c release --package-path swift-stt --show-bin-path)/dictate-stt"
fi
export SWIFT_HELPER
mkdir -p "$work/volume" "$work/Dictate.iconset"
app="$work/volume/Dictate.app"
"$python" setup_app.py "$app"
swift scripts/mac/icon.swift "$work/Dictate.iconset"
iconutil -c icns "$work/Dictate.iconset" -o "$app/Contents/Resources/Dictate.icns"
identity="${SIGN_IDENTITY:--}"
flags=(--force --sign "$identity")
if [[ "$identity" != "-" ]]; then flags+=(--options runtime --timestamp); fi
while IFS= read -r -d '' binary; do
    codesign "${flags[@]}" "$binary"
done < <(find "$app/Contents" -type f \( -name '*.so' -o -name '*.dylib' -o -name dictate-stt \) -print0)
if [[ "$identity" != "-" ]]; then flags+=(--entitlements scripts/mac/audio.plist); fi
codesign "${flags[@]}" "$app"
codesign --verify --deep --strict "$app"
"$app/Contents/MacOS/Dictate" --check-app
ln -s /Applications "$work/volume/Applications"
hdiutil create -quiet -format UDZO -volname Dictate -srcfolder "$work/volume" "$work/Dictate.dmg"
if [[ "$identity" != "-" ]]; then
    codesign --timestamp --sign "$identity" "$work/Dictate.dmg"
    if [[ -n "${NOTARY_PROFILE:-}" ]]; then
        xcrun notarytool submit "$work/Dictate.dmg" --keychain-profile "$NOTARY_PROFILE" --wait
        xcrun stapler staple "$work/Dictate.dmg"
        xcrun stapler validate "$work/Dictate.dmg"
    fi
fi
hdiutil verify -quiet "$work/Dictate.dmg"
mv "$app" "$out/Dictate.app"
mv "$work/Dictate.dmg" "$dmg"
if [[ "$identity" == "-" || -z "${NOTARY_PROFILE:-}" ]]; then
    echo "Local test build only. Not notarized." >&2
fi
echo "$dmg"
