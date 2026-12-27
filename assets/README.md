# Dictate images

[Desk microphone](desk-mic.jpg) is a wide crop of [Erick Chévez’s photograph on Unsplash](https://unsplash.com/photos/a-microphone-sitting-next-to-a-laptop-computer-fx5kOmJ2wjU). The photo is available under the [Unsplash License](https://unsplash.com/license).

The [header](dictate-waveform.png) pairs the app icon with a stylized waveform from the [synthetic speed test](../docs/speed.md). The transparent background works in light and dark themes.

The [demo](dictate-demo.mp4) includes open captions. The [WebVTT file](dictate-demo.vtt) contains the same narration. The [preview](dictate-demo.png) shows a staged chat with the [measured recognition time](../docs/speed.md#the-dinner-message).

The [waveform menu](dictate-menu.png) shows the native menu with no personal dictations visible.

[Terminal setup](first-run.png) shows the output of `_show_launch` with the default shortcut and cached models. Refresh it when launch instructions or the displayed version change.

[Permissions](setup-permissions.png), [model choice](setup-model.png) and [practice](welcome.png) show the standalone Mac preview with example permission states. The practice window shows a single warm run of the [synthetic sample](../docs/speed.md) with Parakeet v3 on MLX and Balanced cleanup. Keep personal dictations out of these images.

`terminal.png` and `menubar-icon.png` are older views of the same steps.

`banner.png` is a terminal screenshot from 2.5.0. It shows a custom key, an old timing and a microphone name. Keep it out of current setup instructions.

## Optional app icon

[setup_app.py](../setup_app.py) uses `assets/dictate.icns` if it exists. To build one from a 1024 × 1024 PNG, run these commands inside `assets` with a file named `icon-1024.png`.

```bash
mkdir dictate.iconset
for size in 16 32 128 256 512; do
    sips -z $size $size icon-1024.png --out dictate.iconset/icon_${size}x${size}.png
    sips -z $((size*2)) $((size*2)) icon-1024.png --out dictate.iconset/icon_${size}x${size}@2x.png
done
iconutil -c icns dictate.iconset
```
