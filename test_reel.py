"""End-to-end test with real Hindi speech over generated pictures.
Usage: python test_reel.py <speech audio file> <work folder>"""
import sys
from pathlib import Path

import pipeline

speech, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def clip(name, video, audio_args, extra=()):
    path = out / name
    pipeline.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", video, *audio_args,
                  "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", *extra, str(path)])
    return path


# Landscape with speech, portrait 25 fps with speech, dark silent b-roll.
sources = [
    clip("a.mp4", "testsrc2=s=1280x720:r=30:d=14", ["-t", "14", "-i", str(speech)]),
    clip("b.mp4", "smptebars=s=720x1280:r=25:d=10", ["-ss", "14", "-t", "10", "-i", str(speech)]),
    clip("c.mp4", "color=c=0x101010:s=1080x1920:r=30:d=5", []),
]
reel_dir = out / "job"
plan = pipeline.make_reel(reel_dir, sources, "fast, big captions, 20 sec", language="hi")

info = pipeline.probe(reel_dir / "reel.mp4")
v = next(s for s in info["streams"] if s["codec_type"] == "video")
a = next(s for s in info["streams"] if s["codec_type"] == "audio")
planned = sum(s["end"] - s["start"] for s in plan["segments"])
checks = {
    "size is 1080x1920": (v["width"], v["height"]) == (1080, 1920),
    "30 fps": v["r_frame_rate"] == "30/1",
    "sound and picture within 0.1s": abs(float(v["duration"]) - float(a["duration"])) < 0.1,
    "length matches plan": abs(float(v["duration"]) - planned) < 0.2,
    "within 20s": planned <= 20.01,
    "has Hindi captions": any("\u0900" <= ch <= "\u097f" for c in plan["captions"] for ch in c["text"]),
    "captions in order": all(x["end"] <= y["start"] + 0.01 for x, y in zip(plan["captions"], plan["captions"][1:])),
}
loud = pipeline.run(["ffmpeg", "-i", str(reel_dir / "reel.mp4"), "-af", "ebur128", "-f", "null", "-"]).stderr
lufs = float(loud.rsplit("I:", 1)[1].split()[0])
checks[f"loudness {lufs} LUFS is near -14"] = abs(lufs + 14) <= 2

# Unit checks on the cutting rules.
w = lambda t, s, e: {"w": t, "s": s, "e": e}
segs = pipeline.speech_segments([w("a", 0, .5), w("um", .6, .8), w("b", .9, 1.4), w("c", 3, 3.5)], .6, 4)
checks["filler and silence cut"] = len(segs) == 3
two = [{"words": [w("आज", 0, 1), w("हम", 1, 2), w("बात", 2, 3), w("करेंगे", 3, 4)]} for _ in range(2)]
checks["repeated take removed"] = len(pipeline.drop_retakes(two)[1]) == 1
steps = [{"words": [w(t, i, i + 1) for i, t in enumerate(("step", n, "is", "open", "the", "app"))]}
         for n in ("one", "two")]
checks["numbered steps kept"] = not pipeline.drop_retakes(steps)[1]
long_words = [w("x", i, i + .9) for i in range(40)]
opts = {"pace": "medium", "style": "bold", "max_seconds": 30, "zoom": False}
cut = pipeline.make_plan([{"duration": 5, "words": [w("a", 0, 4.8)]}, {"duration": 41, "words": long_words}], opts)
checks["long line is trimmed, not dropped"] = 28 <= sum(s["end"] - s["start"] for s in cut["segments"]) <= 30
many = {"style": "bold", "hook": "", "captions": [],
        "segments": [{"clip": 0, "start": i * .2, "end": i * .2 + .2, "zoom": 1.0} for i in range(60)]}
pipeline.render(reel_dir, ["clip0.mp4"], many)
got = float(next(s for s in pipeline.probe(reel_dir / "reel.mp4")["streams"] if s["codec_type"] == "video")["duration"])
checks[f"60 cuts render without drift ({got:.3f}s of 12s)"] = abs(got - 12) < 0.05

filled, missed = pipeline.fill_gaps([w("a", 0, 1), w("b", 30, 31)], [(0, 31)])
checks["untranscribed speech is kept"] = (round(missed) == 29 and
    sum(s["end"] - s["start"] for s in pipeline.speech_segments(filled, .6, 31)) > 30)

for name, ok in checks.items():
    print("PASS" if ok else "FAIL", name)
print("hook:", plan["hook"])
print("captions:", " | ".join(c["text"] for c in plan["captions"]))
print("notes:", plan["notes"])
print("coach:", [(c["clip"], c["score"]) for c in plan["coach"]])
sys.exit(0 if all(checks.values()) else 1)
