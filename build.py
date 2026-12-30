"""Make the downloadable app. Run on the system you are building for:
    Windows:  python build.py      -> PehliReel-windows.zip
    Mac:      python3 build.py     -> PehliReel-mac.zip   (not yet tried on a Mac)
Needs ffmpeg and ffprobe on PATH; copies of them go inside the app."""
import json
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

VERSION = "0.2.0"
APP = Path(__file__).parent
OUT = Path(os.environ.get("PEHLI_BUILD", Path.home() / "pehli-reel-build"))  # outside any synced folder

NOTICE = """Pehli Reel - test version

Before starting: extract the whole zip into a folder (right-click, Extract All).
If Windows says it protected your PC, click More info, then Run anyway. This test build is not signed.
On a Mac: if it is blocked, open System Settings, Privacy & Security, and click Open Anyway.

To start: open PehliReel{exe}. The first time, it asks to download a speech model (about 490 MB).
Your videos stay on this computer, in the folder pehli-reel-data in your user folder.

This app runs FFmpeg as a separate program to edit video. The FFmpeg build included is licensed
under the GNU GPL v3; see FFMPEG-LICENSE.txt. FFmpeg source: https://ffmpeg.org/download.html
"""


def mac_tools(tools, folder):
    """Copy ffmpeg and ffprobe with their libraries into a folder of their own. PyInstaller would mix
    them up with the libraries of the same name inside the Python packages."""
    libs = folder / "libs"
    libs.mkdir(parents=True)
    queue = []
    for tool in tools:
        real = Path(os.path.realpath(tool))
        shutil.copy(real, folder / real.name)
        queue.append((folder / real.name, real))
    copied = {}
    while queue:
        target, origin = queue.pop()
        target.chmod(0o755)
        listed = subprocess.run(["otool", "-L", str(origin)], check=True, capture_output=True, text=True).stdout
        for line in listed.splitlines()[1:]:
            ref = line.strip().split(" (")[0]
            if ref.startswith(("/usr/lib/", "/System/")):
                continue
            name = Path(ref).name
            if ref.startswith("@loader_path"):
                source = origin.parent / ref[len("@loader_path/"):]
            elif ref.startswith("@rpath"):
                places = [origin.parent, Path("/opt/homebrew/lib"), Path("/usr/local/lib")]
                source = next((p / name for p in places if (p / name).exists()), None)
                if source is None:
                    sys.exit(f"Cannot find {ref}, needed by {origin}")
            else:
                source = Path(ref)
            if name == origin.name:  # a library lists itself first
                continue
            if name not in copied:
                copied[name] = libs / name
                shutil.copy(os.path.realpath(source), copied[name])
                queue.append((copied[name], Path(os.path.realpath(source))))
            prefix = "@loader_path/" if target.parent == libs else "@loader_path/libs/"
            subprocess.run(["install_name_tool", "-change", ref, prefix + name, str(target)], check=True)
    for file in [*copied.values(), *(folder / Path(t).name for t in tools)]:
        subprocess.run(["codesign", "--force", "--sign", "-", str(file)], check=True)


def main():
    tools = []
    for name in ("ffmpeg", "ffprobe"):
        found = shutil.which(name)
        if not found:
            sys.exit(f"{name} is not on PATH.")
        tools.append(found)
    sep = os.pathsep
    args = [sys.executable, "-m", "PyInstaller", str(APP / "desktop.py"), "--noconfirm", "--clean",
            "--windowed", "--onedir", "--name", "PehliReel",
            "--distpath", str(OUT / "dist"), "--workpath", str(OUT / "work"), "--specpath", str(OUT),
            "--add-data", f"{APP / 'page.html'}{sep}.",
            "--collect-data", "faster_whisper", "--collect-data", "cv2",
            "--collect-binaries", "ctranslate2", "--collect-binaries", "onnxruntime"]
    if sys.platform != "darwin":
        for tool in tools:
            args += ["--add-binary", f"{tool}{sep}bin"]
    for unused in ("torch", "tensorflow", "matplotlib", "pandas", "scipy", "IPython", "tkinter"):
        args += ["--exclude-module", unused]
    subprocess.run(args, check=True)

    mac = sys.platform == "darwin"
    folder = OUT / "release" / "PehliReel"
    shutil.rmtree(OUT / "release", ignore_errors=True)
    if mac:
        shutil.copytree(OUT / "dist" / "PehliReel.app", folder / "PehliReel.app", symlinks=True)
        mac_tools(tools, folder / "PehliReel.app" / "Contents" / "Resources" / "ff")
        plist = folder / "PehliReel.app" / "Contents" / "Info.plist"
        info = plistlib.loads(plist.read_bytes())
        info.update(CFBundleShortVersionString=VERSION, CFBundleVersion=VERSION,
                    CFBundleIdentifier="in.pehlireel.app")
        plist.write_bytes(plistlib.dumps(info))
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(folder / "PehliReel.app")], check=True)
    else:
        shutil.copytree(OUT / "dist" / "PehliReel", folder)
    if not mac:  # .NET otherwise refuses DLLs that arrived in a downloaded zip
        (folder / "PehliReel.exe.config").write_text(
            '<?xml version="1.0" encoding="utf-8"?>\n<configuration><runtime>'
            '<loadFromRemoteSources enabled="true"/></runtime></configuration>\n', encoding="utf-8")
    (folder / "READ ME.txt").write_text(NOTICE.format(exe=".app" if mac else ".exe"), encoding="utf-8")
    licence = Path(tools[0]).parent.parent / "LICENSE"
    if not licence.exists():  # Homebrew on a Mac names it differently
        licence = Path(os.path.realpath(tools[0])).parent.parent / "COPYING.GPLv3"
    if licence.exists():
        shutil.copyfile(licence, folder / "FFMPEG-LICENSE.txt")
    else:
        print("WARNING: add FFMPEG-LICENSE.txt by hand before sharing this build.")
    name = OUT / ("PehliReel-mac" if mac else "PehliReel-windows")
    if mac:  # ditto keeps the links and permissions a Mac app needs
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(folder), f"{name}.zip"], check=True)
    else:
        shutil.make_archive(str(name), "zip", OUT / "release")
    print(f"Built {name}.zip ({Path(f'{name}.zip').stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
