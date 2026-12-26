# Dictate · Local voice dictation for Mac

Hold <kbd>Left Control</kbd>, say what you want to write, then let go. Dictate pastes the text wherever you're typing on your Mac.

![A black desk microphone beside a laptop in blue and purple light](https://raw.githubusercontent.com/0xbrando/dictate/main/assets/desk-mic.jpg)

Dictate runs on Apple Silicon. It downloads the models you choose and runs them on your Mac. You don't need an account or an API key.

[Install](#install) · [Use two Macs](#use-two-macs) · [Privacy](#privacy) · [Troubleshooting](#troubleshooting) · [Command reference](docs/guide.md)

## How fast is it?

“Can you move the meeting to Friday? I’ll bring my laptop and the microphone.”

Dictate processed this **4.24-second** recording on an M5 Max.

| What ran on the Mac | Median time |
| --- | ---: |
| Speech recognition alone | **40 ms** |
| Speech recognition and Fast cleanup | **170 ms** |
| Speech recognition and Balanced cleanup | **228 ms** |

Ten runs per setting with models already loaded. I used one synthetic English clip and the Parakeet v3 speech helper. These times exclude recording, loading models and pasting. [See the method and individual timings](docs/speed.md).

## Fast or Balanced?

**Quality** chooses the model that edits your words. **Fast** uses the least memory. **Balanced** takes a little longer and is a good starting point for everyday punctuation and grammar. **Quality (4B)** uses the largest built-in model for more involved rewrites.

**Writing Style** decides what comes out. Say “pick up the mic call Sam and send the notes” and the same model can give you either version.

| Clean Up | Bullet Points |
| --- | --- |
| Pick up the mic, call Sam and send the notes. | • Pick up the mic<br>• Call Sam<br>• Send the notes |

Choose **Professional** for a more formal rewrite, or **Raw** to skip editing entirely.

## Install

You'll need an M-series Mac and several GB of space for the models. Pick one install method.

### Python

Use Python 3.11 or later. Run these commands in Terminal.

```bash
python3 -m venv ~/.venvs/dictate
source ~/.venvs/dictate/bin/activate
python -m pip install --upgrade dictate-mlx
dictate
```

To start Dictate from a new Terminal window later, run `~/.venvs/dictate/bin/dictate`.

### Homebrew

This builds the Apple Neural Engine helper. You'll need macOS 14 or later and Xcode 16 or later.

```bash
brew tap 0xbrando/dictate https://github.com/0xbrando/dictate
brew install dictate
dictate
```

Both methods install published releases. For the code in this checkout, [install from source](CONTRIBUTING.md#run-the-source-version).

## Your first dictation

![Dictate terminal showing the Left Control shortcut and hands-free recording](https://raw.githubusercontent.com/0xbrando/dictate/main/assets/terminal.png)

**Trying the source version?** Click the waveform and choose **Try Dictate…**. It checks whether Dictate can paste and offers to open TextEdit for a practice sentence. If you're using a published version without that menu item, follow the steps below.

<img src="https://raw.githubusercontent.com/0xbrando/dictate/main/assets/menubar-icon.png" width="187" alt="Three Mac menu bar icons. Dictate is the waveform on the left.">

1. Open **System Settings**, then **Privacy & Security**.
2. Allow **Microphone** for the app you launched Dictate from, usually Terminal.
3. Allow **Accessibility** for the same app so Dictate can hear the shortcut and paste.
4. Quit and reopen Dictate after changing permissions.
5. Click the waveform in the menu bar and wait for **Ready**. The first download can take a few minutes.
6. Click in a blank note.
7. Hold <kbd>Left Control</kbd> while you speak.
8. Release the key to paste.

For a longer note, press <kbd>Space</kbd> while holding <kbd>Left Control</kbd>. You can let go of both keys. Tap <kbd>Left Control</kbd> again to finish.

## Use two Macs

If you have a laptop next to a Mac Studio, try this with a blank note open on the laptop.

1. Dictate into the note on the laptop.
2. Click where you want the text on the Studio.
3. Press <kbd>⌘</kbd> + <kbd>V</kbd> before you copy anything else.

Dictate copies the text to the first Mac's clipboard when it pastes. [Apple's Universal Clipboard](https://support.apple.com/en-us/102430) makes it available briefly on nearby devices signed in to the same Apple Account with Wi-Fi, Bluetooth and Handoff on. You only need Dictate on the Mac where you speak.

If you miss the window, select the line in **Recent** on the first Mac. That pastes it there again and puts it back on the clipboard.

## What to change first

| If you want to… | Open the waveform menu and choose… |
| --- | --- |
| Switch from a laptop mic to a desk mic | **Input Device**. Choose **Follow System Default** to follow macOS. |
| Use a different key | **Advanced...** then **Push-to-Talk Key** |
| Keep what you said without rewriting | **Writing Style** then **Raw** |
| Turn a spoken list into notes | **Writing Style** then **Bullet Points** |
| Help the model spell a name | **Advanced...** then **Personal Dictionary** |
| Translate after you finish speaking | **Advanced...** then **Output Language** |
| Paste an earlier dictation | **Recent**, which holds up to 10 entries |
| Start Dictate when you sign in | **Advanced...** then **Launch at Login** |

If Dictate mishears you, check **Input Device** and **Input Language** first. [The guide](docs/guide.md) covers speech engines, writing styles, model sizes and local servers.

## Privacy

Speech recognition and the built-in cleanup models run on your Mac. Dictate contacts Hugging Face to download models and check for newer copies. You can also ask Dictate to check for updates.

**In this source version**, Dictate only connects to a text server on this Mac. Older releases can allow remote cleanup through `DICTATE_ALLOW_REMOTE_API=1`. This version ignores that setting. If you run your own server, check where it processes requests. For sensitive work, use a built-in model or **Raw**.

The clipboard is separate from processing. Universal Clipboard, clipboard managers and the app you paste into can have a copy. **Recent** stores entries in memory. **Clear Recent** clears that list only. To keep clipboard contents on one Mac, turn off Handoff and check your clipboard manager's sync settings.

## Troubleshooting

**Nothing happens when I hold the key.** Check **Accessibility** and the key under **Advanced...**. Run `dictate doctor` for a permissions and model check.

**It records but nothing appears.** Click in an editable field and try <kbd>⌘</kbd> + <kbd>V</kbd>. If the text is missing, check **Recent**. Run `dictate devices` to see which microphone macOS can use.

**The menu says “Ready (cleanup skipped)”.** Dictate kept the original transcript. This can happen when the model doesn't respond or tries to answer your question instead of tidying it. Check **Quality** if it happens repeatedly.

If you use Dictate, a star on [GitHub](https://github.com/0xbrando/dictate) helps other Mac users find it.

For a bug, [open an issue](https://github.com/0xbrando/dictate/issues/new/choose) with a made-up example. [Report security problems privately](SECURITY.md).

[Contributing](CONTRIBUTING.md) · [Release notes](CHANGELOG.md) · [MIT license](LICENSE) · [Dependencies and model licenses](LICENSES.md)
