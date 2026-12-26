# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 2.5.x   | ✅        |
| 2.4.x   | ✅        |
| < 2.4   | ❌        |

## Architecture

Dictate is designed with security as a first principle:

- **Local processing** — no audio or text leaves your machine unless you turn on a remote text server
- **Few network calls** — model downloads from Hugging Face, a check there for a newer copy when a model loads, updates you ask for, and the text server you choose, which must be on your Mac unless you set `DICTATE_ALLOW_REMOTE_API=1`
- **Model repository allowlist** — only `mlx-community/` models accepted; the Neural Engine helper downloads Parakeet from `FluidInference/`
- **No telemetry, no analytics, no tracking**
- **System access** — Microphone to hear you, Accessibility for the push-to-talk key and pasting, the clipboard to paste, and a login item if you turn on Launch at Login

## Reporting a Vulnerability

If you discover a security vulnerability, please report it responsibly:

1. **Do NOT open a public issue**
2. Open a [private security advisory](https://github.com/0xbrando/dictate/security/advisories/new) on GitHub
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

We will acknowledge receipt within 48 hours and aim to release a fix within 7 days for critical issues.

## Past Security Fixes

- **v2.3.1** — Fixed 6 medium-severity issues: endpoint validation hardening, plist generation security, dependency pinning
- **v2.0.0** — Model repository allowlist, input sanitization

## Scope

The following are **in scope**:
- Code execution via crafted input
- Model loading from unauthorized sources
- Clipboard data leaks
- Privilege escalation

The following are **out of scope**:
- Physical access attacks
- Accessibility permission abuse (macOS system-level)
- Attacks requiring modifying the installed package
