"""Build an isolated arm64 app using uv's relocatable CPython distribution."""
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from dictate import __version__

root = Path(__file__).resolve().parent
contents = Path(sys.argv[1]).resolve() / "Contents"
mac = contents / "MacOS"
resources = contents / "Resources"
frameworks = contents / "Frameworks"
runtime = resources / "runtime"
lib = runtime / "lib/python3.12"
python = Path(sys.base_prefix)
for directory in (mac, frameworks, resources):
    directory.mkdir(parents=True, exist_ok=True)

info = dict(
    CFBundleName="Dictate", CFBundleDisplayName="Dictate", CFBundleExecutable="Dictate",
    CFBundleIdentifier="com.0xbrando.dictate", CFBundleVersion=__version__,
    CFBundleShortVersionString=__version__, CFBundlePackageType="APPL",
    CFBundleIconFile="Dictate.icns", LSUIElement=True, LSMinimumSystemVersion="14.0",
    NSHighResolutionCapable=True,
    NSMicrophoneUsageDescription="Dictate records while you use your shortcut. Speech is processed on this Mac.",
)
(contents / "Info.plist").write_bytes(plistlib.dumps(info))
shutil.copytree(python / "lib/python3.12", lib, ignore=shutil.ignore_patterns(
    "__pycache__", "site-packages", "ensurepip", "idlelib", "tkinter", "_tkinter.*"))
shutil.copy2(python / "lib/libpython3.12.dylib", frameworks)
subprocess.run(["xcrun", "clang", "-arch", "arm64", "-mmacosx-version-min=14.0", "-O2",
                "-I", python / "include/python3.12", root / "scripts/mac/main.m", "-framework", "Foundation",
                "-L", frameworks, "-lpython3.12", "-Wl,-rpath,@executable_path/../Frameworks",
                "-o", mac / "Dictate"], check=True)
site = lib / "site-packages"
subprocess.run(["uv", "pip", "install", "--python", sys.executable, "--target", site,
                "--link-mode", "copy", "--no-sources", str(root), "pyobjc-framework-AVFoundation"], check=True)
# Console scripts reference the build Mac. The app has its own native launcher.
shutil.rmtree(site / "bin", ignore_errors=True)
for pattern in ("*.dist-info/direct_url.json", "*.dist-info/uv_cache.json"):
    for path in site.glob(pattern):
        path.unlink()
for directory in site.rglob("__pycache__"):
    shutil.rmtree(directory)
shutil.copy2(os.environ["SWIFT_HELPER"], mac / "dictate-stt")
for name in ("LICENSE", "LICENSES.md"):
    shutil.copy2(root / name, resources)
