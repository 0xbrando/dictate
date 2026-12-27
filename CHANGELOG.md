# Changelog

All notable changes to Dictate are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- **Smart Mic** is optional. Approve your wired microphones in priority order and optionally add the built-in mic as a backup. Dictate checks the device before each recording and skips the built-in mic when the laptop lid is closed.
- Dictate reads the selected mic’s buffer size and supports native capture rates before converting speech locally. A disconnected mic no longer causes an automatic switch to a Bluetooth headset.
- Dictate drains pending audio when you release the shortcut. **Finish Last Word (+200 ms)** optionally includes up to 200 ms of additional speech. Text cleanup keeps the original if the edit cuts off the ending.
- Recording cues use the native macOS player. Soft Pop plays about 10 dB quieter during active playback. Bluetooth outputs skip cues and sound previews. The system volume stays unchanged.
- After a returning user restores microphone and shortcut permissions, Dictate resumes setup with the saved model.

## [2.6.0] - 2026-12-26

- The standalone Mac preview checks permissions, shows model progress and lets you skip setup at any step.
- Pick a shortcut and sound, then compare cleanup models on a practice sentence. Practice stays out of the clipboard and Recent. The selected model carries over to everyday dictation.
- Dictate warms up local models during startup and listens for the shortcut while the practice window is active.
- Mac builds verify dependency hashes and check for private files and local build paths. Distribution builds require Developer ID signing and notarization.

## [2.5.7] - 2026-12-26

- The experimental Mac app includes its own runtime, speech helper and private practice window. The Python and Homebrew installs use the Terminal guide and TextEdit.

- The waveform stays in the Mac menu bar. Click a failed model status to retry. Dictate waits for the speech model before recording.
- Setup, `dictate status` and `dictate doctor` now show the speech engine Dictate can use. Opening Dictate again skips duplicate downloads.
- Successful pastes no longer put your words in macOS notifications. You can still find them in **Recent**.
- Qwen3-ASR uses the input language you selected. Short clips in local server mode pick up language and writing style changes without a restart.

- **Try Dictate…** checks paste access and opens TextEdit on request. The shorter terminal guide shows your shortcut and no longer announces success after a failed model download.

- Text cleanup now accepts only servers on this Mac. Dictate ignores `DICTATE_ALLOW_REMOTE_API` and skips cleanup for blocked addresses or model names containing `cloud`. Universal Clipboard still works through macOS.
- Debug logs no longer show transcript previews or cleanup results. Adding or removing a dictionary entry no longer logs the word.
- An empty cleanup result now shows **Ready (cleanup skipped)** and keeps the original words.

## [2.5.6] - 2026-12-25

### Added
- `dictate config set api_model NAME` chooses the model on your own LLM server, so text
  cleanup works with Ollama.

### Fixed
- Parakeet and Whisper no longer need FFmpeg, a separate program Dictate never installed or
  mentioned. Without it, Whisper didn't load, and Parakeet said it was ready and then failed
  on every dictation.
- Parakeet works again with current MLX versions, where every dictation failed with "There is
  no Stream in current thread". Dictate uses Parakeet when the Neural Engine helper is missing.
- Dictated requests such as "write me a Python function" are typed as you said them. The
  cleanup model could answer, refuse or translate them and type that instead. When Dictate
  notices this, it uses your own words and the menu says cleanup was skipped. **Fast** still
  gets it wrong more often than the other two models.
- Cleanup adds missing punctuation and capital letters more reliably. **Fast** no longer
  turns most text lowercase.
- Deleting a model in **Manage Models** frees its disk space. With recent versions of the
  Hugging Face library, it left the large files behind.
- **Manage Models** shows the real size of each model. It used to show double.
- Deleting the cleanup model you are using switches to another one you have. It used to
  switch to **API Server** every time.
- Dictate remembers your microphone by name. It used to save a position in a list, so
  unplugging another device could make it record from the wrong one. If your microphone is
  missing when Dictate starts, it uses the macOS default and says so under **Input Device**.
  If you chose a microphone before this version, Dictate asks once whether it's the right one.
- The menu no longer says it is downloading models at every launch when nothing is downloading.
  A real download says how big it is and that it only happens once, and its percentage no
  longer jumps to 99% and stays there.
- `dictate doctor` checks whether pasting is allowed.
- `dictate update` no longer installs unreleased code from GitHub when an update fails, and
  Homebrew and uv copies are told the right command. `dictate update --github` still works.

### Changed
- The default speech engine uses Parakeet Ultra. In our tests it made fewer mistakes than
  Parakeet v3 with background noise, in long recordings and in Spanish, at the same speed.
  It is about 600 MB and downloads in the background while v3 keeps working. Dictate
  switches to it the next time you open the app.
- **Quality** uses Qwen3.5 4B instead of Qwen2.5 3B, whose license does not allow commercial
  use. If you use **Quality**, the default on Max and Ultra chips, the next launch downloads
  about 3.1 GB before you can dictate. To skip that, choose **Balanced** before you update.
  The old model stays on disk until you delete it: **Manage Models > Old Quality (3B)**.
- Pop-ups share one look: the same size, a clear icon and shorter wording. Menu rows have
  plain icons too.
- `mlx-lm` 0.31.3 or later is now required.
- Dictate no longer keeps a hidden copy of recent dictation in memory. **Recent** is the
  only list, and **Clear Recent** empties it.

## [2.5.5] - 2026-12-25

### Fixed
- Pausing after you spoke could freeze recording, push-to-talk and Quit until you
  force-quit Dictate.
- Long dictation no longer loses its ending. If a cleanup model stops partway, your
  words are typed as spoken and the menu says cleanup was skipped.
- "Sure," and "Of course," stay when you said them first, and still go when the
  cleanup model added them.
- A cleanup model that cannot load no longer stops dictation. Your words are typed
  without cleanup, and the menu says so.
- Whisper keeps working while another speech engine loads.
- If the Neural Engine helper crashes, Dictate restarts it and tries the same
  recording once more. If that fails too, the menu shows an error.

### Changed
- `mlx-lm` 0.20.4 or later is now required.
- The README no longer lists `DICTATE_` variables that the app ignores. Use the menu
  or `dictate config set`. `DICTATE_ALLOW_REMOTE_API` still works.

## [2.5.4] - 2026-09-07

### Added
- Email, Slack, Technical, Tweet and Raw writing styles.

### Fixed
- Dictate reports when macOS blocks pasting, and keeps the text in Recent.
- Model downloads no longer fail with `'ProgressTqdm' has no attribute 'get_lock'`.
- Multilingual text from the Neural Engine helper is decoded correctly when Dictate
  is opened from Finder.
- Speech engine fallbacks pick a compatible model, and cleanup models are not loaded
  when cleanup is off.
- Homebrew installs all Python dependencies.

### Changed
- Remote cleanup servers are blocked unless you set `DICTATE_ALLOW_REMOTE_API=1`.
- FluidAudio is updated to 0.15.6.

## [2.5.3] - 2026-05-08

### Changed
- Removed the stale cask template until a real DMG/notarization flow is ready.

## [2.5.2] - 2026-05-08

### Fixed
- `dictate config set device_id` now works as advertised, including `auto` to
  follow the macOS default input.
- `dictate devices`, `dictate status`, and the menu bar mic picker now clearly
  distinguish Dictate's selected input from the macOS default input.

### Changed
- Quality presets now use clearer Fast/Balanced/Quality labels in the app and
  README, with explicit guidance that only selected models download.
- Homebrew cask metadata and app bundle versioning now track the current release
  plan instead of stale 2.4.x values.
- Added an experimental Homebrew Formula that installs Dictate from source and
  builds the Swift ANE helper.
- README and Homebrew release notes now document the tested `brew install`
  source install path.

## [2.5.1] - 2026-05-08

### Added
- Persistent `dictate-stt serve` mode for the Swift ANE helper.
- Local-first roadmap documenting the recommended engine stack: FluidAudio/ANE,
  Qwen3-ASR, Parakeet MLX, then Whisper fallback.

### Changed
- ANE transcription now keeps FluidAudio/CoreML models warm instead of launching
  and reloading the Swift helper for every dictation.
- README and launch banner now describe the fully local FluidAudio/ANE path and
  localhost-only API server policy more clearly.
- MLX-unavailable guidance now suggests ANE/raw dictation or a localhost LLM
  server before any remote endpoint.

### Fixed
- `dictate status` no longer crashes when MLX/Metal is unavailable.
- First-launch STT fallback now correctly selects Parakeet when the ANE helper is
  missing, rather than optional Qwen3-ASR.
- Swift helper JSON responses are flushed immediately so persistent mode does
  not block waiting for `ready` or transcription results.

### Added
- `dictate config` CLI — view, set, and reset preferences from the command line
  - 11 configurable keys with validation and aliases (e.g., `quality speedy`)
  - Show, set, reset, and path subcommands
- `dictate stats` CLI — usage statistics dashboard
  - Tracks dictations, words, characters, audio duration
  - Writing style breakdown with bar chart visualization
  - Stats automatically recorded during dictation
- `dictate doctor` — diagnostic tool for troubleshooting
  - Checks macOS version, Apple Silicon, Python, microphone, models,
    disk space, accessibility, Parakeet, LLM endpoint, duplicate instances
  - Clear pass/warn/fail output with actionable suggestions
- `dictate status` — system info and model cache overview
- `dictate devices` — list available audio input devices with default marker
- `dictate update --check` — check for updates without installing
- `dictate update --github` — force install from GitHub repository
- Shell completions for bash and zsh (tab-complete commands, config keys, values)
- 5 new writing styles: Email, Slack/Chat, Technical, Tweet, Raw (total: 8)
- Updated `--help` with all commands, update flags, and config examples
- CLI Commands section in README with key reference table

### Changed
- `dictate update` now tries PyPI first, falls back to GitHub if unavailable
- Update command shows colored output with version comparison (before → after)

### Fixed
- Test regex mismatch for output fallback error message
- NameError crash when running `dictate status` (function was missing)

## [2.4.1] - 2026-02-10

### Fixed
- Add space between consecutive dictation pastes — no more words running together

## [2.4.0] - 2026-02-09

### Added
- Colored launch banner with usage guide, tips, and commands on first run
- Strip `<think>` tags from reasoning model output — clean text from any LLM
- SEO keywords in pyproject.toml for better discoverability

### Changed
- Polished screenshots with rounded corners and "100% local" tagline
- Menu bar icon screenshot added to install section
- Docs overhaul

## [2.3.1] - 2026-02-07

### Fixed
- Replace `os.fork()` with `subprocess.Popen` for daemonization — fixes crash on macOS with ObjC runtime
- Sync `__version__` and pyproject.toml version strings
- Security: fix 6 medium issues from audit (endpoint validation, plist hardening)

## [2.3.0] - 2026-02-06

### Added
- Auto update check on launch — notifies when a new version is available
- `dictate update` command for one-step upgrades

### Fixed
- Status item no longer greyed out after model reload
- Reorder Advanced menu — toggles at top, grouped by category

## [2.2.1] - 2026-02-05

### Fixed
- macOS platform guard — prevents confusing install on Linux/Windows
- Restore `dictate` command entry point after package rename
- Smaller status dots using Unicode symbols

## [2.2.0] - 2026-02-04

### Added
- Manage Models menu — view cache size, delete models, open cache folder
- Model download progress now visible in Quality menu

## [2.1.0] - 2026-02-03

### Added
- Colored status dots: green (ready), red (error/paused), yellow (loading)
- Simple top-level menu layout with Advanced nested submenu
- Parakeet set as default STT engine for speed

### Changed
- Package renamed to `dictate-mlx` for PyPI
- README updated with `pip install` instructions and new menu layout

### Fixed
- Hardened error handling across 5 modules
- Daemonize on launch — close terminal, Dictate keeps running

## [2.0.0] - 2026-01-28

### Added
- Push-to-talk voice dictation — hold key, speak, release, text appears
- 100% local processing using Apple Silicon MLX
- Dual STT engines: Whisper Large V3 Turbo (99+ languages) and Parakeet TDT 0.6B (English, 4-8x faster)
- LLM cleanup with smart skip for clean short phrases
- Quality presets: Draft (fast), Balanced, Quality, Max
- Writing styles: Clean, Formal, Bullets
- Personal dictionary for domain-specific terms
- Customizable push-to-talk key (Left/Right Control, Right Command, Option)
- Lock recording mode — press Space while holding PTT for hands-free
- Auto-paste into active window via clipboard
- Hardware auto-detection for optimal defaults on M1/M2/M3/M4
- LLM endpoint discovery for local models (Ollama, LM Studio, vLLM)
- Singleton lock — prevents duplicate instances
- Sound feedback on record start/stop
- Pause/resume from menu bar
- Launch at login option
- Recent transcriptions in menu bar
- 274 tests

### Security
- Endpoint validation and plist generation hardening
- Model repository allowlist (mlx-community/ prefix only)

[2.4.1]: https://github.com/0xbrando/dictate/compare/v2.4.0...v2.4.1
[2.4.0]: https://github.com/0xbrando/dictate/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/0xbrando/dictate/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/0xbrando/dictate/compare/v2.2.1...v2.3.0
[2.2.1]: https://github.com/0xbrando/dictate/compare/v2.2.0...v2.2.1
[2.2.0]: https://github.com/0xbrando/dictate/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/0xbrando/dictate/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/0xbrando/dictate/releases/tag/v2.0.0
