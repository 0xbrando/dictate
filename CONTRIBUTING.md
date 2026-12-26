# Contributing to Dictate

If something broke, [open an issue](https://github.com/0xbrando/dictate/issues/new/choose) with the shortest example that shows it. For a transcription bug, include what you said and what appeared. Use made-up names and phrases. [Report security issues privately](SECURITY.md).

## Run the source version

Use an Apple Silicon Mac and Python 3.11 or later. Quit any running copy of Dictate before starting this one. If you're working on a pull request, start a branch from `main`.

```bash
git clone https://github.com/0xbrando/dictate.git
cd dictate
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest tests/ -q
dictate --foreground
```

See [first-run permissions](README.md#your-first-dictation) if the shortcut or paste doesn't work.

## Build the speech helper

For the Neural Engine path, use macOS 14 or later with Xcode 16 or later. From the repository root, run the following.

```bash
swift build -c release --package-path swift-stt
swift-stt/.build/release/dictate-stt check
```

The source checkout can find the binary there. For a separate Python installation, put the binary on your `PATH`. To test a sample, run `swift-stt/.build/release/dictate-stt transcribe recording.wav`. The app uses `dictate-stt serve` to keep the model loaded between clips.

## Where to look

| If you're changing… | Start here |
| --- | --- |
| Commands, startup or diagnostics | [menubar_main.py](dictate/menubar_main.py) |
| Menu items, shortcuts or Recent | [menubar.py](dictate/menubar.py) |
| Preferences and defaults | [presets.py](dictate/presets.py) and [config.py](dictate/config.py) |
| Recording and silence detection | [audio.py](dictate/audio.py) |
| Speech recognition or cleanup | [transcribe.py](dictate/transcribe.py) |
| Text server connections | [api_http.py](dictate/api_http.py) and [llm_discovery.py](dictate/llm_discovery.py) |
| Copying and pasting | [output.py](dictate/output.py) |

## Before you open a pull request

1. Keep the change focused. Explain what a user will notice and how to check it.
2. Add a regression test for a bug or cover the new behavior. Mock the menu and keyboard in unit tests. For a shortcut or microphone change, also describe what you tried on a Mac.
3. Run `python -m pytest tests/ -q`. If you changed the Swift helper, build it too.
4. Check the diff for private text, device names and local paths.

Follow the surrounding Python style and Ruff settings. Use type hints and document public methods. For background processes use `subprocess.Popen` because forking after AppKit starts can break macOS apps.

Maintainers can follow the [release checklist](docs/homebrew-release.md).
