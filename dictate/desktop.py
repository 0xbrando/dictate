"""Entry point for the self-contained Mac application."""
import sys
from pathlib import Path


def main() -> int:
    from dictate import __version__
    if sys.argv[1:] == ["--version"]:
        print(f"Dictate {__version__}")
        return 0

    sys.frozen = True
    from dictate import menubar_main
    if sys.argv[1:] == ["--check-app"]:
        import subprocess
        import AVFoundation
        import mlx.core as mx
        import mlx_lm
        import mlx_whisper
        import parakeet_mlx
        from dictate import menubar, welcome
        from dictate.transcribe import ANETranscriber

        helper = Path(sys.executable).with_name("dictate-stt")
        if ANETranscriber._find_binary() != str(helper) or mx.sum(mx.array([1, 2])).item() != 3:
            return 1
        subprocess.run([str(helper), "check"], check=True)
        print(f"Dictate {__version__} · bundled speech and cleanup libraries loaded")
        return 0

    # Finder can add arguments. Never forward them to the package management CLI.
    sys.argv[1:] = ["--foreground", "--setup"] if sys.argv[1:] == ["--setup"] else ["--foreground"]
    return menubar_main.main()


if __name__ == "__main__":
    raise SystemExit(main())
