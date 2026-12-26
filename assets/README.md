# Dictate images

[Desk microphone](desk-mic.jpg) is a wide crop of [Erick Chévez’s photograph on Unsplash](https://unsplash.com/photos/a-microphone-sitting-next-to-a-laptop-computer-fx5kOmJ2wjU). The photo is available under the [Unsplash License](https://unsplash.com/license).

[first-run.png](first-run.png) pairs the launch output from `_show_launch` with a capture of the native Dictate menu. The preview uses the default shortcut, cached models, the [idle waveform](../dictate/icons.py) and an empty Recent list. Refresh it when the menu or launch instructions change.

[Permissions](setup-permissions.png), [model choice](setup-model.png) and [practice](welcome.png) show the standalone Mac app preview. The native windows use example permission states and a sample sentence. Capture only the window and leave personal dictations out of the images.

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
