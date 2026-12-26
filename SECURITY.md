# Security and privacy

[Report a security issue privately on GitHub](https://github.com/0xbrando/dictate/security/advisories/new). Please keep it out of public issues. Include the version, what happened, how to reproduce it with sample data and who could be affected. If you have a fix in mind, include it.

We acknowledge reports within 48 hours and aim to fix critical issues within seven days. We support 2.6.x, 2.5.x and 2.4.x. Earlier versions are unsupported.

## Where your dictation goes

- Speech recognition runs on the Mac. Whisper and MLX Parakeet receive audio samples in memory. Engines that need a WAV file use a private temporary directory and remove the file after processing.
- Built-in cleanup runs on the Mac. The optional API Server setting gives a separate program the transcript and cleanup instructions. Use a server you trust to process them locally.
- Starting with 2.5.7, Dictate restricts text requests, model discovery and the server check to loopback. It disables proxies and redirects for these requests. Earlier releases can allow remote cleanup with `DICTATE_ALLOW_REMOTE_API=1`. Dictate 2.5.7 and later ignore it. Blocked settings leave the original transcript intact.
- Dictate copies text to the macOS clipboard and pastes into the active app. Clipboard managers and [Universal Clipboard](https://support.apple.com/en-us/102430) can share or retain it. Clearing **Recent** removes the in-memory list of up to ten entries. It doesn't clear other copies.
- Preferences, your personal dictionary and usage totals live in `~/Library/Application Support/Dictate/`. Stats count words, characters, audio duration and styles. Logs are under `~/Library/Logs/Dictate/`. Review them before sharing.

## Network and permissions

Dictate downloads models from Hugging Face and may check for newer copies when loading them. MLX models come from `mlx-community/`. The Neural Engine helper uses `FluidInference/`. Update commands also need network access. Dictate has no usage telemetry.

Microphone permission lets Dictate record. Accessibility lets it detect the push-to-talk key and paste. **Launch at Login** is optional.

## What to report

Please report unexpected disclosure of audio, clipboard contents or transcripts, unauthorized model sources, code execution and privilege escalation. Physical access attacks, abuse of macOS Accessibility itself and attacks that require modifying the installed package are outside scope.

Earlier fixes included model source restrictions and input checks in 2.0.0, then endpoint validation, login item handling and dependency pinning in 2.3.1.
