"""Desktop app: starts the engine on this computer and shows it in its own window."""
import multiprocessing
import os
import sys
import threading
from pathlib import Path

HOME = Path.home() / "pehli-reel-data"
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))


def prepare():
    """Must run before the other imports."""
    HOME.mkdir(parents=True, exist_ok=True)
    # A windowed app has no console. On a Mac its output exists but goes nowhere.
    silent_mac = sys.platform == "darwin" and getattr(sys, "frozen", False) and not sys.stdout.isatty()
    if sys.stdout is None or sys.stderr is None or silent_mac:
        path = HOME / "app.log"
        # Added to, not replaced: a second copy must not wipe the running copy's log.
        mode = "w" if path.exists() and path.stat().st_size > 1_000_000 else "a"
        log = open(path, mode, encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    bin_dir = BUNDLE / "bin"
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        bin_dir = Path(sys.executable).parents[1] / "Resources" / "ff"
    if bin_dir.exists():  # use the ffmpeg shipped with the app
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def already_running():
    if sys.platform != "win32":
        return False
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    global _lock  # held until the app exits
    _lock = kernel.CreateMutexW(None, False, "PehliReelApp")
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        return False
    ctypes.windll.user32.MessageBoxW(None, "Pehli Reel is already open.", "Pehli Reel", 0x40)
    return True


def modern_web_view():
    """Windows without WebView2 falls back to the old Internet Explorer engine, which cannot run the page."""
    if sys.platform != "win32":
        return True
    from webview.platforms import winforms
    return winforms.renderer != "mshtml"


LOADING = ("<body style='background:#0e0b16;color:#f4f1fb;font:18px Segoe UI,sans-serif;display:grid;"
           "place-items:center;height:90vh'><p>Getting ready. The first start takes a little longer.</p></body>")


def main():
    prepare()
    if already_running():
        return
    from werkzeug.serving import make_server

    import estimate
    import pipeline
    import server

    server.DATA.mkdir(parents=True, exist_ok=True)
    web = make_server("127.0.0.1", 0, server.app, threaded=True)  # port 0: any free port
    url = f"http://127.0.0.1:{web.server_port}/"
    threading.Thread(target=web.serve_forever, daemon=True).start()
    try:
        import webview

        if not modern_web_view():
            raise RuntimeError("WebView2 is not installed")
        window = webview.create_window("Pehli Reel", html=LOADING, width=1180, height=860, min_size=(420, 640),
                                       background_color="#0e0b16")

        def closing():
            if server.busy():
                return window.create_confirmation_dialog(
                    "Pehli Reel", "Work is still going on. Close and stop it?")
            if server.unsaved:
                return window.create_confirmation_dialog(
                    "Pehli Reel", "Your reel is not saved to your Videos folder yet. Close anyway?")
            return True

        def start():
            estimate.benchmark(server.DATA)  # once, before the page asks for a time
            window.load_url(url)
            if "--check" in sys.argv:  # build test: load the page, then close
                window.events.loaded += lambda: (print("window loaded", url, flush=True), window.destroy())

        window.events.closing += closing
        webview.start(start)
    except Exception as error:  # no usable web view: use the normal browser
        print("window unavailable:", error)
        import webbrowser
        stop = threading.Event()
        server.quit_app = stop.set
        estimate.benchmark(server.DATA)
        webbrowser.open(url)
        stop.wait()
    finally:
        pipeline.stop_all()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
    sys.stdout.flush()
    os._exit(0)  # do not wait for a half-finished download or transcription
