# Dictate · Local voice dictation for Mac

Dictate is a push-to-talk app for Apple Silicon Macs. Click where you’d normally type. Hold <kbd>Left Control</kbd>, speak, then let go. Dictate pastes your words right there.

**With the built-in models, your audio and transcript stay on your Mac during processing.** You don’t need an account or an API key. If you use Apple’s Universal Clipboard, [nearby devices can paste the result too](#use-two-macs).

[Install](#install) · [First dictation](#your-first-dictation) · [Speed](#how-fast-is-it) · [RAM](#how-much-ram-do-i-need) · [Smart cleanup](#smart-cleanup) · [Languages](#speaking-more-than-one-language) · [Sounds](#choose-your-sounds) · [Privacy](#privacy) · [Troubleshooting](#troubleshooting) · [Full guide](docs/guide.md)

![A black desk microphone beside a laptop in blue and purple light](https://raw.githubusercontent.com/0xbrando/dictate/main/assets/desk-mic.jpg)

## Install

You’ll need an **Apple Silicon Mac (M1 or newer)** and about **10 GB of free space** for setup and model downloads. If you have 8 GB of RAM, start with **Fast**. For 16 GB or more, try **Balanced**. [See memory measurements](#how-much-ram-do-i-need).

Choose one install method. **Python** is the simplest way to get started if you already have Python installed. **Homebrew** also builds the speech helper for Apple’s Neural Engine.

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

Both methods install published releases. The [standalone Mac app](#your-first-dictation) is still a preview. To try changes on the main branch before the next release, [install from source](CONTRIBUTING.md#run-the-source-version).

## Your first dictation

Look for the little waveform at the top of your screen. Click it to see whether Dictate is ready.

![Dictate launch instructions beside the open waveform menu showing Ready, Writing Style, Quality and Try Dictate](https://raw.githubusercontent.com/0xbrando/dictate/main/assets/first-run.png)

If you see **Try Dictate…**, choose it. It checks whether Dictate can paste and offers to open TextEdit so you can try a sentence. Older releases may skip this step.

<details>
<summary>See the three-step Mac app walkthrough (preview)</summary>

The standalone Mac app is still in development. Python and Homebrew use the Terminal setup above.

**1. Allow the microphone and shortcut**

Dictate checks which permissions you’ve already granted. Microphone lets it hear you. Accessibility lets it detect your shortcut and paste into other apps.

<img src="https://raw.githubusercontent.com/0xbrando/dictate/main/assets/setup-permissions.png" width="520" alt="Dictate recognizes microphone access and offers to open Accessibility settings">

**2. Pick a cleanup model**

Start with **Balanced** for everyday writing. **Fast** uses less memory and may miss some edits. Dictate shows what’s already on your Mac before you download anything.

<img src="https://raw.githubusercontent.com/0xbrando/dictate/main/assets/setup-model.png" width="520" alt="Balanced (2B) selected and already available on this Mac">

**3. Try a sentence**

Pick a shortcut and a sound, or choose **Silent**. Hold the key, speak and release it to see your words and processing time. Switch **Cleanup** and repeat the sentence to compare models. The model you leave selected also handles everyday dictation. Your practice text stays out of Recent and the clipboard.

<img src="https://raw.githubusercontent.com/0xbrando/dictate/main/assets/welcome.png" width="520" alt="Practice box with Fast cleanup, Left Control and Soft Pop selected">

Already know your way around? Choose **Skip for now** to use your current settings. Dictate downloads any missing models. You can reopen the walkthrough from **Try Dictate…** in the waveform menu.

</details>

### Give Dictate permission

1. Open **System Settings**, then **Privacy & Security**.
2. Allow **Microphone** for the app you launched Dictate from, usually Terminal.
3. Allow **Accessibility** for the same app so Dictate can hear the shortcut and paste.
4. Quit and reopen Dictate after changing permissions.

### Try a sentence

1. Click the waveform in the menu bar and wait for **Ready**. The first download can take a few minutes.
2. Click in a blank note.
3. Hold <kbd>Left Control</kbd> and say “Can we move the meeting to Friday?”
4. Let go. The sentence should appear in your note.

For a longer note, press <kbd>Space</kbd> while holding <kbd>Left Control</kbd>. You can let go of both keys. Tap <kbd>Left Control</kbd> again to finish.

## How fast is it?

“Can you move the meeting to Friday? I’ll bring my laptop and the microphone.”

Dictate processed this **4.24-second** recording on an M5 Max.

| What ran on the Mac | Median time |
| --- | ---: |
| Speech recognition alone | **40 ms** |
| Speech recognition and Fast cleanup | **170 ms** |
| Speech recognition and Balanced cleanup | **228 ms** |

Ten runs per setting with models already loaded. I used one synthetic English clip and the Parakeet v3 speech helper. These times exclude recording, loading models and pasting. [See the method and individual timings](docs/speed.md).

## Smart cleanup

Say “Can we move the meeting to Friday?” If your speech engine gets it right, Dictate can paste that sentence straight away, even with **Balanced (2B)** selected.

Your speech engine always goes first. In **Clean Up**, Dictate checks transcripts of up to eight words for capitalization, punctuation and common filler words at the start. If the text passes, Dictate skips the editing model for that clip. Longer sentences and rougher drafts go to the editor you picked.

Translation and styles like **Bullet Points** still use the editor. Choose **Raw** to skip editing altogether.

## How much RAM do I need?

On an **8 GB Mac**, I’d start with **Fast**. If you usually have a lot of apps open, turn off **LLM Cleanup** under **Advanced...** to use speech recognition alone. With **16 GB or more**, I’d start with **Balanced**.

I measured peak memory on an M5 Max using the same short sentence.

| Parakeet v3 on MLX | Peak memory |
| --- | ---: |
| Speech recognition alone | 2.6 GB |
| With Fast cleanup | 4.1 GB |
| With Balanced cleanup | 4.3 GB |

These are [measurements from one Mac](docs/speed.md#memory). I haven’t tested the minimum RAM needed. macOS and your other apps need memory too. The speed test above used the Neural Engine helper.

## Fast or Balanced?

Open **Quality** to pick the model that edits your words. **Fast** uses the least memory of the built-in editors. **Balanced** uses a slightly larger model for everyday punctuation and grammar. Try **Quality (4B)** for more involved rewrites.

**Writing Style** decides what comes out. Say “pick up the mic call Sam and send the notes” and the same model can give you either version.

| Clean Up | Bullet Points |
| --- | --- |
| Pick up the mic, call Sam and send the notes. | • Pick up the mic<br>• Call Sam<br>• Send the notes |

Choose **Professional** for a more formal rewrite, or **Raw** to skip editing entirely.

## Speaking more than one language?

Open **Advanced...** and choose **Input Language**. Leave it on **Auto-detect** if you switch languages. If you always speak English and use Whisper, choose **English**. On the [same short recording](docs/speed.md#input-language), Whisper took 121 ms with English selected and 212 ms with automatic detection. Parakeet already handles its supported languages automatically.

**Output Language** controls what gets pasted. For example, to speak English and write in Spanish, choose **Clean Up** under **Writing Style**, turn on **LLM Cleanup** in **Advanced...** and set **Output Language** to **Spanish**. Switch back to **Same as input** when you’re done. Check names, numbers and times before sending a translation.

## Choose your sounds

You can hear when Dictate starts and stops recording without looking up at the menu bar. Click the waveform, open **Advanced...**, then choose **Sounds**.

**Soft Pop** is the default. Pick a sound to hear it. Try **Subtle Click** for a lighter cue or **Marimba** for a more distinct one. You can also choose **Chime**, **Warm Harmonic**, **Simple Beep** or **None**.

**Watching a video while you dictate?** In the [source version](CONTRIBUTING.md#run-the-source-version), Soft Pop plays about 10 dB quieter when your Mac’s audio output is active. Your video keeps its own volume. Some apps keep audio active while paused, so you may still hear the quieter cue.

The source version also plays all cues through macOS and tries to match the default microphone’s existing audio buffer size. These changes are [unreleased](CHANGELOG.md#unreleased) and aren’t in 2.6.0.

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

If Dictate mishears you, check **Input Device** first. You’ll find **Input Language** under **Advanced...**. [The guide](docs/guide.md) covers speech engines, writing styles, model sizes and local servers.

## Privacy

Speech recognition and the built-in cleanup models run on your Mac. Dictate contacts Hugging Face to download models and check for newer copies. You can also ask Dictate to check for updates.

**Starting with 2.5.7**, Dictate keeps dictated text out of macOS notifications and only connects to a text server on this Mac. Older releases can allow remote cleanup through `DICTATE_ALLOW_REMOTE_API=1`. This version ignores that setting. If you run your own server, check where it processes requests. For sensitive work, use a built-in model or **Raw**.

The clipboard is separate from processing. Universal Clipboard, clipboard managers and the app you paste into can have a copy. **Recent** stores entries in memory. **Clear Recent** clears that list only. To keep clipboard contents on one Mac, turn off Handoff and check your clipboard manager's sync settings.

## Troubleshooting

**Playback skips when I press the shortcut.** Temporarily choose **Advanced...** then **Sounds** then **None**. Try the same video again, then restore your preferred sound. If the skip persists with cues off, try another microphone under **Input Device**. When reporting the issue, mention whether it happens on press, during speech or on release. You don’t need to share a recording.

**A download stopped.** Check your connection and disk space. From 2.5.7 onward, select **Click to retry** in the waveform menu if it appears. If cleanup is unavailable, you can still dictate. Run `dictate doctor` to see which speech engine will load.

**Nothing happens when I hold the key.** Check **Accessibility** and the key under **Advanced...**. Run `dictate doctor` for a permissions and model check.

**It records but nothing appears.** Click in an editable field and try <kbd>⌘</kbd> + <kbd>V</kbd>. If the text is missing, check **Recent**. Run `dictate devices` to see which microphone macOS can use.

**The menu says “Ready (cleanup skipped)”.** Dictate kept the original transcript. This can happen when the model doesn't respond or tries to answer your question instead of tidying it. Check **Quality** if it happens repeatedly.

If you use Dictate, a star on [GitHub](https://github.com/0xbrando/dictate) helps other Mac users find it.

For a bug, [open an issue](https://github.com/0xbrando/dictate/issues/new/choose) with a made-up example. [Report security problems privately](SECURITY.md).

[Contributing](CONTRIBUTING.md) · [Release notes](CHANGELOG.md) · [MIT license](LICENSE) · [Dependencies and model licenses](LICENSES.md)
