# Release Dictate

The [Homebrew formula](../Formula/dictate.rb) lives in this repository. It installs Python dependencies from PyPI in a virtual environment and builds the Swift helper. Test on an Apple Silicon Mac with macOS 14 or later and Xcode 16 or later.

## Check the release build

1. Set the same version in `pyproject.toml` and `dictate/__init__.py`.
2. Move the unreleased notes in [the changelog](../CHANGELOG.md) under that version.
3. Run `python -m pytest tests/ -q`.
4. Build the helper with `swift build -c release --package-path swift-stt`.
5. Build the wheel and source archive with `python -m build` in a clean checkout.
6. Run `python -m twine check dist/*`.
7. Install the wheel in a fresh virtual environment.
8. Check `dictate --version` and `python -m pip check`.
9. From outside the checkout, run `python -c "import dictate.transcribe, dictate.menubar"`.
10. Try a short dictation, a locked recording and a paste into a blank note.

## Publish the reviewed version

1. Merge the reviewed release change.
2. Tag the tested commit `vX.Y.Z`, using the release version.
3. Publish the checked wheel and source archive to PyPI. Keep credentials outside the repository.
4. Attach the same artifacts to the GitHub release.
5. Download the GitHub source archive for the tag.
6. Run `shasum -a 256` on that archive. The formula needs the GitHub archive checksum.
7. Update the URL and checksum in `Formula/dictate.rb` in a follow-up pull request.

## Check the tap

Use a clean test machine after the formula change merges. The tap needs the explicit URL because it lives in the main repository.

```bash
brew tap 0xbrando/dictate https://github.com/0xbrando/dictate
brew install --build-from-source 0xbrando/dictate/dictate
brew test 0xbrando/dictate/dictate
dictate --version
dictate-stt check
```

Confirm that the tap and PyPI both install the intended version before announcing it.

## App bundle work

The supported Homebrew install uses the formula. A cask still needs a signed, notarized app with a working speech helper.

1. Install managed Python with `uv python install 3.12`. Run `scripts/build-app.sh` with an empty `OUTPUT_DIR` (default `dist`). It builds the helper, embeds Python, checks the app and creates a local test DMG. For distribution, set `SIGN_IDENTITY` to a Developer ID Application identity and `NOTARY_PROFILE` to a configured notarytool Keychain profile before building.
2. Test `open dist/Dictate.app` and check that the app finds the helper.
3. After signing, notarization and clean-machine testing, attach the final DMG to the GitHub release.
4. Compute its checksum with `shasum -a 256 dist/Dictate-vX.Y.Z-arm64.dmg`.
5. Put the version and checksum in the proposed `Cask/dictate.rb`.
6. Test `brew install --cask ./Cask/dictate.rb` before documenting a cask install.
