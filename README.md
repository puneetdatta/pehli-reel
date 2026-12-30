# Pehli Reel

Turns your raw phone clips into a finished vertical (9:16) reel with captions. It runs on your own computer. Your videos are not uploaded anywhere, and no account is needed.

Free and open source under the MIT license.

## Download

Ready-made builds are on the [Releases page](../../releases/latest):

- **Windows 10 / 11**: `PehliReel-windows.zip`
- **Mac, Apple chip (M1 or newer)**: `PehliReel-mac.zip`. Intel Macs are not supported.

Builds are not code-signed. On Windows choose **More info > Run anyway**.

## Run from source

You need Python 3.12 and [FFmpeg](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe`) on your PATH.

```powershell
pip install -r requirements.txt
python desktop.py
```

`desktop.py` opens the app in its own window. `server.py` is the local web server behind it, `pipeline.py` does the editing and captions, and `page.html` is the interface.

## Build the app yourself

```powershell
python build.py
```

This makes a PyInstaller folder in `~/pehli-reel-build` (override with the `PEHLI_BUILD` environment variable).

## Contributing

Issues and pull requests are welcome. Please open an issue first for larger changes.

## Licenses

Pehli Reel is MIT licensed (see `LICENSE`). Builds bundle FFmpeg, which is a separate program under the GNU GPL v3; see `FFMPEG-LICENSE.txt` in the build and <https://ffmpeg.org>.
