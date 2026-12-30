"""The app's engine. Listens on 127.0.0.1 only; videos never leave this computer."""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

import estimate
import pipeline

DATA = Path(os.environ.get("PEHLI_DATA", Path.home() / "pehli-reel-data" / "jobs"))
# PyInstaller unpacks data files into sys._MEIPASS.
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
VIDEOS = Path.home() / ("Movies" if sys.platform == "darwin" else "Videos") / "Pehli Reel"
# Download size in bytes, used only to show progress.
MODEL_BYTES = {"small": 486_000_000, "medium": 1_530_000_000}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3
status = {}
downloads = {}
unsaved = set()  # finished reels not yet copied to the Videos folder
quit_app = None  # set when the app is running in a normal browser and needs its own Quit button
one_at_a_time = threading.Lock()


def job_dir(job_id):
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        abort(404)
    return DATA / job_id


def busy():
    return any(s.get("state") == "working" for s in [*status.values(), *downloads.values()])


def stored():
    if not DATA.exists():
        return []
    return [d for d in DATA.iterdir() if d.is_dir() and re.fullmatch(r"[0-9a-f]{12}", d.name)]


def work(job_id, fn):
    timing = {}

    def progress(message):
        status[job_id] = {"state": "working", "message": message, **timing}

    def expect(seconds):
        timing.setdefault("started", time.time())
        timing["expected"] = seconds
        status[job_id].update(timing)

    status[job_id] = {"state": "working", "message": "Waiting for the previous reel"}
    with one_at_a_time:
        try:
            fn(progress, expect)
            unsaved.add(job_id)
            status[job_id] = {"state": "done", "message": "Done"}
        except Exception as e:
            app.logger.exception("job %s failed", job_id)
            status[job_id] = {"state": "error", "message": str(e)[-600:]}
            if not (DATA / job_id / "reel.mp4").exists():  # nothing to keep from a failed first try
                shutil.rmtree(DATA / job_id, ignore_errors=True)


@app.before_request
def same_machine_only():
    # Refuse requests sent by other web pages or through a rebound domain name.
    if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
        abort(403)
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and origin != f"http://{request.host}":
        abort(403)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="These files are over 2 GB together. Pick shorter clips."), 413


@app.get("/")
def home():
    return send_file(HERE / "page.html")


def model_folder(name):
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE) / f"models--Systran--faster-whisper-{name}"


def model_ready(name):
    return any(model_folder(name).glob("snapshots/*/model.bin"))


@app.get("/system")
def system():
    factor = estimate.benchmark(DATA)
    speed = "fast" if factor < 0.7 else "average" if factor < 1.5 else "slow"
    return jsonify(cores=os.cpu_count(), os={"Darwin": "Mac"}.get(platform.system(), platform.system()),
                   speed=speed, runs=estimate.load(DATA)["runs"],
                   models={name: model_ready(name) for name in MODEL_BYTES},
                   stored=sum(f.stat().st_size for d in stored() for f in d.rglob("*") if f.is_file()),
                   browser=quit_app is not None)


@app.post("/delete-all")
def delete_all():
    if any(s.get("state") == "working" for s in status.values()):
        return jsonify(error="Wait for the reel to finish first."), 409
    for folder in stored():
        shutil.rmtree(folder, ignore_errors=True)
    status.clear()
    unsaved.clear()
    return jsonify(ok=not stored())


@app.post("/quit")
def quit_route():
    if quit_app is None:
        abort(404)
    threading.Timer(0.5, quit_app).start()
    return jsonify(ok=True)


@app.get("/estimate")
def get_estimate():
    a = request.args
    model = "medium" if a.get("model") == "medium" else "small"
    raw = min(max(a.get("raw", 0, type=float), 0), 3600)
    total = estimate.seconds(DATA, raw, model, a.get("clips", 1, type=int), a.get("reference") == "1",
                             a.get("max", 60, type=int), language=a.get("language", "hi"))
    low, high = estimate.spread(DATA)  # wider until this computer has made a reel of its own
    return jsonify(low=total * low, high=total * high)


@app.post("/setup/<name>")
def setup(name):
    """Fetch the speech model once, so later reels work without internet."""
    if name not in MODEL_BYTES:
        abort(404)
    if downloads.get(name, {}).get("state") != "working":
        if shutil.disk_usage(Path.home()).free < MODEL_BYTES[name] * 1.3:
            return jsonify(error="Not enough free disk space."), 507
        downloads[name] = {"state": "working"}
        # A stopped download cannot be continued; remove its leftovers.
        for part in model_folder(name).glob("blobs/*.incomplete"):
            part.unlink(missing_ok=True)

        def fetch():
            try:
                from faster_whisper.utils import download_model
                download_model(name)
                downloads[name] = {"state": "done"}
            except Exception:
                app.logger.exception("model download failed")
                downloads[name] = {"state": "error"}

        threading.Thread(target=fetch, daemon=True).start()
    return jsonify(ok=True)


@app.get("/setup/<name>")
def setup_status(name):
    if name not in MODEL_BYTES:
        abort(404)
    if model_ready(name):
        return jsonify(state="done", share=1)
    got = sum(f.stat().st_size for f in model_folder(name).glob("blobs/*") if f.is_file())
    return jsonify(state=downloads.get(name, {}).get("state", "none"),
                   share=min(got / MODEL_BYTES[name], 0.99))


@app.post("/make")
def make():
    files = [f for f in request.files.getlist("clips") if f.filename]
    if not 1 <= len(files) <= 5:
        return jsonify(error="Choose 1 to 5 video clips."), 400
    job_id = uuid.uuid4().hex[:12]
    job = DATA / job_id
    job.mkdir(parents=True)

    def save(f, stem):
        ext = Path(f.filename).suffix.lower()
        path = job / (stem + (ext if re.fullmatch(r"\.[a-z0-9]{2,5}", ext) else ".mp4"))
        f.save(path)
        return path

    sources = [save(f, f"source{i}") for i, f in enumerate(files)]
    ref = request.files.get("reference")
    reference = save(ref, "reference") if ref and ref.filename else None
    brief = request.form.get("brief", "")[:500]
    hook = request.form.get("hook", "")[:80]
    language = request.form.get("language") if request.form.get("language") in ("hi", "en") else None
    model = "medium" if request.form.get("model") == "medium" else "small"
    style = request.form.get("style")
    mirror = "mirror" in request.form

    def run(progress, expect):
        pipeline.make_reel(job, sources, brief, hook, reference, model, language, progress, mirror, expect, style)

    status[job_id] = {"state": "working", "message": "Starting"}
    threading.Thread(target=work, args=(job_id, run), daemon=True).start()
    return jsonify(id=job_id)


@app.get("/status/<job_id>")
def get_status(job_id):
    job = job_dir(job_id)
    s = dict(status.get(job_id) or {"state": "error", "message": "Unknown job. Please upload again."})
    if "started" in s:
        s["elapsed"] = time.time() - s.pop("started")
    if s["state"] == "done":
        plan = json.loads((job / "plan.json").read_text(encoding="utf-8"))
        s["plan"] = {k: plan[k] for k in ("hook", "style", "captions", "notes", "coach")}
    return jsonify(s)


@app.post("/redo/<job_id>")
def redo(job_id):
    job = job_dir(job_id)
    if not (job / "plan.json").exists():
        abort(404)
    body = request.get_json()
    plan = json.loads((job / "plan.json").read_text(encoding="utf-8"))
    plan["hook"] = str(body.get("hook", ""))[:80]
    if body.get("style") in pipeline.STYLES:
        plan["style"] = body["style"]
    texts = body.get("captions", [])
    if len(texts) == len(plan["captions"]):
        for c, t in zip(plan["captions"], texts):
            c["text"] = str(t)[:120]

    def run(progress, expect):
        expect(5 + sum(s["end"] - s["start"] for s in plan["segments"]) * estimate.rate(estimate.load(DATA), "render"))
        progress("Making the reel")
        (job / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        names = sorted(p.name for p in job.glob("clip*.mp4"))
        pipeline.render(job, names, plan)

    status[job_id] = {"state": "working", "message": "Making the reel"}
    threading.Thread(target=work, args=(job_id, run), daemon=True).start()
    return jsonify(id=job_id)


@app.get("/before/<job_id>")
def before(job_id):
    """The first raw clip, in a form every browser can play."""
    path = job_dir(job_id) / "clip0.mp4"
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.post("/delete/<job_id>")
def delete(job_id):
    job = job_dir(job_id)
    if status.get(job_id, {}).get("state") == "working":
        return jsonify(error="Wait for the reel to finish first."), 409
    try:
        if job.exists():
            shutil.rmtree(job)
    except OSError:
        return jsonify(error="A video is still open."), 409
    status.pop(job_id, None)
    unsaved.discard(job_id)
    return jsonify(ok=True)


@app.post("/save/<job_id>")
def save_reel(job_id):
    """Copy the reel to the Videos folder and show it there."""
    source = job_dir(job_id) / "reel.mp4"
    if not source.exists():
        abort(404)
    VIDEOS.mkdir(parents=True, exist_ok=True)
    target = VIDEOS / f"reel-{time.strftime('%Y-%m-%d-%H%M%S')}.mp4"
    shutil.copyfile(source, target)
    unsaved.discard(job_id)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(target)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
    return jsonify(path=str(target))


@app.get("/reel/<job_id>")
def reel(job_id):
    path = job_dir(job_id) / "reel.mp4"
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    app.run(host="127.0.0.1", port=8765, threaded=True)
