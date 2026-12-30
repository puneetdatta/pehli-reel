"""How long a reel will take on THIS computer. Starts from a short speed test, then learns from real runs."""
import json
import statistics
import subprocess
import time
from pathlib import Path

# Seconds of work per second of video, measured on a 4-core i5-8250U laptop.
BASE = {"prepare": 0.6, "listen_small": 1.2, "listen_medium": 3.5, "listen_small_en": 0.4, "listen_medium_en": 1.1, "render": 0.7, "coach": 0.15}
BASE_BENCH = 0.92  # seconds the speed test takes on that laptop
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def load(data):
    try:
        return json.loads((Path(data) / "speed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"factor": None, "seen": {}, "runs": 0}


def save(data, state):
    Path(data).mkdir(parents=True, exist_ok=True)
    (Path(data) / "speed.json").write_text(json.dumps(state), encoding="utf-8")


def benchmark(data):
    """Encode a few seconds of generated video and compare with the reference laptop."""
    state = load(data)
    if state["factor"]:
        return state["factor"]
    times = []
    for _ in range(2):  # the first start of a new program is slowed by antivirus scanning
        began = time.time()
        p = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=4",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-f", "null", "-"],
                           stdin=subprocess.DEVNULL, capture_output=True, creationflags=NO_WINDOW)
        if p.returncode:
            return 1.0
        times.append(time.time() - began)
    state = load(data)
    state["factor"] = round(min(max(min(times) / BASE_BENCH, 0.25), 4.0), 2)
    save(data, state)
    return state["factor"]


def usual(state, stage):
    """What this stage should cost on this computer, before any real run."""
    return BASE[stage] * (state["factor"] or 1.0)


def rate(state, stage):
    """Middle value of the last few runs, so one slow run (a busy laptop) does not mislead."""
    seen = state.get("seen", {}).get(stage)
    return statistics.median(seen) if seen else usual(state, stage)


def listen_stage(model, language):
    return f"listen_{model}_en" if language == "en" else f"listen_{model}"


def seconds(data, raw, model="small", clips=1, reference=False, max_seconds=60, speech=None, output=None,
            language="hi", listen_rate=None):
    """Total for one reel. speech, output and listen_rate replace the guesses once they are known."""
    state = load(data)
    speech = raw if speech is None else speech
    output = min(raw, max_seconds) if output is None else output
    listen = listen_rate or rate(state, listen_stage(model, language))
    total = 8 + 2 * clips + (15 * (state["factor"] or 1.0) if reference else 0)
    total += raw * (rate(state, "prepare") + rate(state, "coach"))
    total += speech * listen + output * rate(state, "render")
    return total


def spread(data):
    """How far the shown range reaches below and above the estimate."""
    return (0.75, 1.5) if load(data)["runs"] else (0.65, 1.8)


def learn(data, stage, units, took):
    """Remember a real measurement. Very short runs are too noisy, and wild ones are limited."""
    if units < 8:
        return
    state = load(data)
    base = usual(state, stage)
    new = round(min(max(took / units, base * 0.4), base * 3), 3)
    seen = state.setdefault("seen", {})
    seen[stage] = (seen.get(stage, []) + [new])[-5:]
    save(data, state)


def finished(data):
    state = load(data)
    state["runs"] += 1
    save(data, state)
