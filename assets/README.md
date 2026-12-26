# Dictate images

[Desk microphone](desk-mic.jpg) is a wide crop of [Erick Chévez’s photograph on Unsplash](https://unsplash.com/photos/a-microphone-sitting-next-to-a-laptop-computer-fx5kOmJ2wjU). The photo is available under the [Unsplash License](https://unsplash.com/license).

[terminal.png](terminal.png) renders the launch output with cached models and the default key. Refresh it when the shortcuts or launch instructions change.

[menubar-icon.png](menubar-icon.png) shows the waveform on the left of the Mac menu bar. The [README](../README.md) uses it to help people find Dictate. The app draws its own waveform in [icons.py](../dictate/icons.py).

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
