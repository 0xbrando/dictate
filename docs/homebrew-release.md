# Release Dictate

The [Homebrew formula](../Formula/dictate.rb) lives in this repository. It installs Python dependencies from PyPI in a virtual environment and builds the Swift helper. Test on an Apple Silicon Mac with macOS 14 or later and Xcode 16 or later.

## Check the release build

1. Set the same version in `pyproject.toml` and `dictate/__init__.py`.
2. Move the unreleased notes in [the changelog](../CHANGELOG.md) under that version.
3. Run `python -m pytest tests/ -q`.
4. Build the helper with `swift build --disable-automatic-resolution -c release --package-path swift-stt`.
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

Build from a clean checkout of the reviewed tag. Keep the signing key in Keychain. Never put credentials in the repository or pass an Apple password to the build script.

1. Install managed Python with `uv python install 3.12`.
2. Run `scripts/build-app.sh` with an empty output directory. The default is `dist`. Without signing settings this creates a local test image only.
3. Mount the image and drag Dictate into Applications on a clean test Mac. Check first launch, model setup, the shortcut, microphone access and pasting. Test the Neural Engine helper too.
4. For distribution, set `SIGN_IDENTITY` to the [Developer ID Application](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/) identity and `NOTARY_PROFILE` to the Keychain profile for [notarization](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution).
5. Run `OUTPUT_DIR=dist/release scripts/build-app.sh`. This compiles the helper from the locked Swift dependencies, signs the app and submits the disk image to Apple. Wait for ticket validation and Gatekeeper assessment to pass.
6. Test the downloaded image on a clean Mac. Confirm that Gatekeeper accepts the app without an override.
7. Publish the verified image and its SHA-256 checksum together. Use that checksum when testing a Homebrew cask.

### Verify permission continuity

Keep one active copy when testing. Rebuilding an ad hoc preview can change its identity even when the bundle ID is unchanged. Use **Open Settings** beside **Accessibility** to check the running copy.

For a signed update, compare the [designated requirements](https://developer.apple.com/documentation/xcode/creating-distribution-signed-code-for-the-mac/) of both builds with `codesign -d -r- /path/to/Dictate.app`. Grant Microphone and Accessibility to the first version on the test Mac, then update in place using the same signing team and bundle ID. Confirm the shortcut, dictation and paste still work without a second prompt.

### Updating Mac dependencies

Review the changes to the pinned versions and hashes in `scripts/mac/` before building. Generate the runtime lock on Apple Silicon from the project dependencies. The build lock covers setuptools and wheel in a separate environment.

```sh
uv pip compile --python 3.12 --generate-hashes --no-header --no-annotate --upgrade pyproject.toml -o scripts/mac/requirements.lock
printf 'setuptools>=84.1.0\nwheel\n' | uv pip compile --python 3.12 --generate-hashes --no-header --no-annotate --upgrade - -o scripts/mac/build.lock
uvx pip-audit --disable-pip --require-hashes -r scripts/mac/build.lock
uvx pip-audit --disable-pip --require-hashes -r scripts/mac/requirements.lock
```

Repeat the build and first-launch checks whenever a lock changes.
