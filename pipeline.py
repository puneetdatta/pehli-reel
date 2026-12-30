"""Raw clips + brief -> edit plan (JSON) -> finished 9:16 reel. All local, no paid APIs."""
import difflib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import estimate

W, H, FPS = 1080, 1920, 30
# Silence longer than this (seconds) is cut.
PACE = {"fast": 0.35, "medium": 0.6, "calm": 1.0}
FILLERS = {"um", "umm", "uh", "uhh", "hmm", "अं", "उम", "उम्म", "अम्म", "हम्म"}
NUMBERS = set("one two three four five six seven eight nine ten first second third fourth fifth "
              "एक दो तीन चार पांच पाँच छह सात आठ नौ दस पहला पहली दूसरा दूसरी तीसरा तीसरी चौथा चौथी".split())
INVENTED = {"thanks for watching", "thank you for watching", "please subscribe", "subtitles by the amaraorg community"}
# ASS colours are &HAABBGGRR.
STYLES = {
    "story": dict(size=76, colour="&H00FFFFFF", outline=5, box=1),
    "bold": dict(size=92, colour="&H0000E5FF", outline=7, box=1),
    "clean": dict(size=70, colour="&H00FFFFFF", outline=4, box=1),
    "boxed": dict(size=72, colour="&H00FFFFFF", outline=14, box=3),
}
_models = {}
_cascade = None
_running = set()
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# A font with both Hindi and English letters that ships with the system.
FONT = "Kohinoor Devanagari" if sys.platform == "darwin" else "Nirmala UI"


def call(args, cwd=None):
    """Run ffmpeg without a console window, and remember it so closing the app can stop it."""
    p = subprocess.Popen(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    _running.add(p)
    try:
        out, err = p.communicate()
    finally:
        _running.discard(p)
    return p.returncode, out, err


def stop_all():
    for p in list(_running):
        p.kill()


def run(args, cwd=None):
    code, out, err = call(args, cwd)
    out, err = out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
    if code:
        raise RuntimeError(f"{args[0]} failed: {err[-1500:]}")
    return subprocess.CompletedProcess(args, code, out, err)

def probe(path):
    out = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]).stdout
    return json.loads(out)


def normalise(src, dst, mirror=False):
    """Any phone video -> 1080x1920, 30 fps constant, stereo 48 kHz. Crop follows the face."""
    try:
        info = probe(src)
    except RuntimeError:
        raise ValueError("One of the files could not be opened as a video. Please pick it again.")
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("One of the files has no video in it.")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    vf = []
    if video.get("color_transfer") in ("arib-std-b67", "smpte2084"):
        vf.append("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,"
                  "zscale=t=bt709:m=bt709:r=tv")
    fx = face_x(src)
    if mirror:
        vf.append("hflip")
        fx = 1 - fx
    vf.append(f"scale={W}:{H}:force_original_aspect_ratio=increase")
    vf.append(f"crop={W}:{H}:x='max(0,min(iw-{W},iw*{fx:.3f}-{W}/2))':y=(ih-{H})/2")
    vf.append(f"fps={FPS},setsar=1,format=yuv420p")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0", "-vf", ",".join(vf),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-ar", "48000", "-ac", "2"]
    if has_audio:
        cmd += ["-af", "aresample=async=1:first_pts=0"]  # keep late or gappy phone audio in place
    else:
        cmd.append("-shortest")
    run(cmd + [str(dst)])
    return has_audio


def sample_frames(path, n=12):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / n))
        ok, frame = cap.read()
        if ok:
            yield frame
    cap.release()


def face_cascade():
    """Loaded from text, because OpenCV cannot open a path with non-English letters on Windows."""
    global _cascade
    if _cascade is None:
        xml = (Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml").read_text(encoding="utf-8")
        store = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        _cascade = cv2.CascadeClassifier()
        if not _cascade.read(store.getFirstTopLevelNode()):
            raise RuntimeError("The face finder could not be loaded.")
    return _cascade


def find_face(gray):
    cascade = face_cascade()
    faces = cascade.detectMultiScale(gray, 1.15, 6, minSize=(gray.shape[1] // 12,) * 2)
    return max(faces, key=lambda f: f[2] * f[3]) if len(faces) else None


def face_x(path):
    """Median horizontal face position, 0..1. 0.5 when no face is found."""
    xs = []
    for frame in sample_frames(path, 8):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = find_face(gray)
        if face is not None:
            xs.append((face[0] + face[2] / 2) / gray.shape[1])
    return float(np.median(xs)) if xs else 0.5


def pcm(path):
    """Mono 16 kHz samples, decoded by ffmpeg."""
    raw = call(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])[1]
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def coach(path, has_audio):
    """Score one normalised clip and list what to fix, worst first."""
    light, sharp, faces, n = [], [], [], 0
    for frame in sample_frames(path):
        small = cv2.resize(frame, (360, 640))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        n += 1
        light.append(gray.mean())
        face = find_face(gray)
        region = gray
        if face is not None:
            x, y, w, h = face
            faces.append(((x + w / 2) / 360, (y + h / 2) / 640, w / 360))
            region = gray[y:y + h, x:x + w]
        sharp.append(cv2.Laplacian(region, cv2.CV_64F).var())
    tips, score = [], 100

    def add(points, tip):
        nonlocal score
        score -= points
        tips.append((points, tip))

    bright = float(np.mean(light)) if light else 0
    if bright < 70:
        add(25, "The picture is dark. Face a window or put a lamp in front of you, not behind.")
    elif bright > 190:
        add(15, "The picture is washed out. Step out of direct sun or lower the light.")
    if sharp and np.median(sharp) < 40:
        add(20, "The picture looks soft. Wipe the lens and tap your face on screen to focus.")
    if not faces or len(faces) < n * 0.4:
        add(10, "A face is rarely visible. For talking videos, keep your face toward the camera.")
    else:
        cx, cy, fw = np.median(np.array(faces), axis=0)
        if fw < 0.2:
            add(10, "You are far away. Move closer so head and shoulders fill the frame.")
        if abs(cx - 0.5) > 0.18:
            add(10, "You are off to one side. Put your face in the middle.")
        if cy > 0.55:
            add(10, "Your face sits low in the picture. Tilt the phone down a little, or move it lower, to centre yourself.")
    if not has_audio:
        add(30, "This clip has no sound.")
    else:
        a = pcm(path)

        if len(a) >= 800:
            blocks = a[:len(a) // 800 * 800].reshape(-1, 800)
            db = 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) + 1e-6)
            loud, floor = np.percentile(db, 90), np.percentile(db, 10)
            if loud < -30:
                add(20, "Your voice is quiet. Bring the phone or mic closer.")
            if np.mean(np.abs(a) > 0.99) > 0.001:
                add(15, "The sound is distorting. Move the mic a little further away.")
            if loud - floor < 15 and loud >= -30:
                add(15, "There is background noise. Record in a quieter room and switch off the fan.")
    return {"score": max(score, 0), "tips": [t for _, t in sorted(tips, reverse=True)][:3]}


def ass_colour(bgr):
    b, g, r = (int(v) for v in bgr)
    return f"&H00{b:02X}{g:02X}{r:02X}"


def text_rows(gray):
    """Heights (0..1) of wide, thin, text-like strips in the lower half of a frame."""
    h, w = gray.shape
    edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    mask = cv2.threshold(edges, 80, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, w // 20), np.uint8))
    found = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, cw, ch = cv2.boundingRect(c)
        centred = abs((x + cw / 2) / w - 0.5) < 0.15
        if centred and 0.2 < cw / w < 0.95 and 0.012 < ch / h < 0.06 and y / h > 0.55:
            found.append((y + ch) / h)
    return found


def reference_style(path):
    """What can be read from a reference reel on this computer: cutting speed, how close the face is,
    how much of it is full-screen cards (and their colour), and how high the captions sit."""
    seconds = float(probe(path)["format"]["duration"])
    err = run(["ffmpeg", "-i", str(path), "-vf", "select='gt(scene,0.3)',showinfo", "-an", "-f", "null", "-"]).stderr
    shot = seconds / (err.count("pts_time:") + 1)
    faces, cards, rows, frames = [], [], [], 0
    for frame in sample_frames(path, 30):
        frame = cv2.resize(frame, (360, 640))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames += 1
        rows += text_rows(gray)
        face = find_face(gray)
        if face is not None and face[2] > 360 * 0.18:
            faces.append(face[2] / 360)
        else:
            # A card is a frame that is mostly one flat colour.
            q = (frame // 32).reshape(-1, 3)
            values, counts = np.unique(q, axis=0, return_counts=True)
            top = values[counts.argmax()]
            if counts.max() > 0.35 * len(q):
                cards.append(frame.reshape(-1, 3)[(q == top).all(axis=1)].mean(axis=0))
    card_share = len(cards) / max(frames, 1)
    look = {
        "pace": "fast" if shot < 2.5 else "medium" if shot < 5 else "calm",
        "face_width": float(np.median(faces)) if faces else None,
        "card_share": round(min(card_share, 0.35), 2) if card_share >= 0.15 else 0,
        "card_colour": None,
        "caption_height": None,
    }
    if look["card_share"]:
        light = max(cards, key=lambda c: c.sum())
        look["card_colour"] = [int(v) for v in light]
    if len(rows) >= 5:
        look["caption_height"] = round(float(np.clip(np.median(rows), 0.62, 0.86)), 2)
    notes = [f"From your reference: shot changes about every {shot:.1f}s, captions light up word by word."]
    if look["card_share"]:
        notes.append(f"About {card_share:.0%} of it is full-screen cards, so yours gets text cards in its colour.")
    notes.append("Pictures, graphics, fonts and music in the reference are not copied.")
    return look, notes


def speech_regions(samples):
    """Where somebody is talking, judged from the sound alone, in seconds."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    found = get_speech_timestamps(samples, VadOptions(min_silence_duration_ms=300, max_speech_duration_s=20))
    return [(r["start"] / 16000, r["end"] / 16000) for r in found]


def chunked(regions, longest=20.0):
    """Join neighbouring regions into pieces short enough to transcribe reliably."""
    out = []
    for s, e in regions:
        if out and e - out[-1][0] <= longest and s - out[-1][1] < 1.0:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def transcribe(path, model_name, language, regions=None, heard=None):
    from faster_whisper import WhisperModel
    if model_name not in _models:
        try:  # no internet needed once the model is on this computer
            _models[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8", local_files_only=True)
        except Exception:
            _models[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8")
    model = _models[model_name]
    samples = pcm(path)
    words = []
    pieces = chunked(speech_regions(samples) if regions is None else regions)
    for index, (start, end) in enumerate(pieces):
        piece = samples[int(max(0, start - 0.2) * 16000):int((end + 0.2) * 16000)]
        lang = language
        if lang != "en":  # Hinglish: people switch language between sentences
            probs = dict(model.detect_language(piece)[2])
            lang = "en" if probs.get("en", 0) > probs.get("hi", 0) + probs.get("ur", 0) else "hi"
        # A clip that starts mid-word can send the model into a repeating loop. One retry and a length
        # limit (generous for Hindi) stop that from taking many times longer than normal.
        segments, _ = model.transcribe(piece, language=lang, word_timestamps=True,
                                       condition_on_previous_text=False, temperature=[0.0, 0.4],
                                       max_new_tokens=min(400, int(len(piece) / 16000 * 32) + 48))
        offset = max(0, start - 0.2)
        for seg in segments:
            # The model invents these sign-offs over breaths and pauses. Keep one only at the very end.
            if index < len(pieces) - 1 and norm(seg.text) in INVENTED:
                continue
            for w in seg.words or []:
                text = w.word.strip()
                if not text:
                    continue
                if text[0] in ".,%" and words:  # "3" + ".0" belongs together
                    words[-1]["w"] += text
                    words[-1]["e"] = offset + float(w.end)
                else:
                    words.append({"w": text, "s": offset + float(w.start), "e": offset + float(w.end)})
        if heard:
            heard(end - start)
    return words


def fill_gaps(words, regions):
    """Speech the model could not write down is kept in the reel, just without a caption."""
    missing, out = 0.0, list(words)
    for start, end in regions:
        cursor = start
        for w in sorted([w for w in words if w["e"] > start and w["s"] < end], key=lambda w: w["s"]) + [None]:
            upto = end if w is None else w["s"]
            if upto - cursor > 1.0:
                out.append({"w": "", "s": cursor, "e": upto})
                missing += upto - cursor
            if w is not None:
                cursor = max(cursor, w["e"])
    return sorted(out, key=lambda w: w["s"]), missing


def parse_brief(brief):
    b = brief.lower()
    pace = "fast" if re.search(r"fast|quick|energetic|tez|तेज़|तेज", b) else \
           "calm" if re.search(r"calm|slow|relaxed|aaram|आराम|धीरे", b) else "medium"
    style = "boxed" if re.search(r"box", b) else \
            "clean" if re.search(r"clean|simple|minimal|professional|sober", b) else "bold"
    m = re.search(r"(\d{2,3})\s*(s\b|sec|second|सेकंड)", b)
    return {"pace": pace, "style": style, "max_seconds": int(m.group(1)) if m else 60,
            "zoom": "no zoom" not in b}


def norm(text):
    return re.sub(r"[^\w\u0900-\u097F ]", "", text.lower()).strip()


def speech_segments(words, gap, duration):
    """Group words into keep-segments, cutting silences and standalone fillers."""
    groups, cur, fillers = [], [], []
    for w in words:
        if norm(w["w"]) in FILLERS:
            fillers.append(w)
            if cur:
                groups.append(cur)
                cur = []
            continue
        if cur and w["s"] - cur[-1]["e"] > gap:
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        start = max(0.0, g[0]["s"] - 0.1)
        end = min(duration, g[-1]["e"] + 0.18)
        start = max([start] + [f["e"] for f in fillers if f["e"] <= g[0]["s"] + 0.01])
        end = min([end] + [f["s"] for f in fillers if f["s"] >= g[-1]["e"] - 0.01])
        if out:
            start = max(start, out[-1]["end"])
        start, end = round(start * FPS) / FPS, round(end * FPS) / FPS
        if end - start >= 0.2:
            out.append({"start": start, "end": end, "words": g})
    return out


def drop_retakes(segments):
    """When a line is said twice in a row, keep the later take."""
    kept, dropped = [], []
    for seg in segments:
        if kept:
            a = norm(" ".join(w["w"] for w in kept[-1]["words"]))
            b = norm(" ".join(w["w"] for w in seg["words"]))
            differing = set(a.split()) ^ set(b.split()[:len(a.split())])
            numbered = any(t in NUMBERS or any(c.isdigit() for c in t) for t in differing)
            if (len(a.split()) >= 3 and b and not numbered
                    and difflib.SequenceMatcher(None, a, b[:len(a) + 8]).ratio() > 0.8):
                kept.pop()
                dropped.append(a)
        kept.append(seg)
    return kept, dropped


def make_plan(clips, opts, hook=""):
    """clips: [{file, duration, words}]. Rule-based; an AI planner can return the same shape."""
    notes, segments = [], []
    any_speech = any(c["words"] for c in clips)
    for i, c in enumerate(clips):
        segs = speech_segments(c["words"], PACE[opts["pace"]], c["duration"])
        if not segs:  # silent b-roll: a short piece from the middle
            length = min(3.0 if any_speech else 8.0, c["duration"])
            start = round((c["duration"] - length) / 2 * FPS) / FPS
            segs = [{"start": start, "end": start + length, "words": []}]
        for s in segs:
            s["clip"] = i
        segments += segs
    segments, retakes = drop_retakes(segments)
    if retakes:
        said = "; ".join(f'"{t}"' for t in retakes)
        notes.append(f"Removed an earlier take of: {said}. The later one was kept.")
    total, kept = 0.0, []
    for s in segments:
        length = s["end"] - s["start"]
        left = opts["max_seconds"] - total
        if length > left + 1e-6:
            fits = [w for w in s["words"] if w["e"] - s["start"] <= left]
            if fits or not s["words"]:
                end = min(s["start"] + left, fits[-1]["e"] + 0.1) if fits else s["start"] + left
                s["end"], s["words"] = int(end * FPS) / FPS, fits
                if s["end"] - s["start"] >= 0.2:
                    total += s["end"] - s["start"]
                    kept.append(s)
            notes.append(f"Stopped at {total:.0f}s to stay within {opts['max_seconds']}s. The rest was left out.")
            break
        total += length
        kept.append(s)
    for n, s in enumerate(kept):
        s["zoom"] = 1.12 if opts["zoom"] and n % 2 else 1.0
    if not hook:
        said = [w["w"] for s in kept for w in s["words"] if w["w"]]
        hook = " ".join(said[:5]).rstrip(",.।?!")
    raw = sum(c["duration"] for c in clips)
    notes.insert(0, f"{raw:.0f}s of raw footage became {total:.0f}s.")
    return {"style": opts["style"], "hook": hook, "segments": kept,
            "captions": captions(kept), "notes": notes}


def captions(segments):
    """Short caption lines timed on the finished reel."""
    lines, offset = [], 0.0
    for s in segments:
        length, group = s["end"] - s["start"], []
        for i, w in enumerate(s["words"]):
            if w["w"]:
                group.append(w)
            last = i == len(s["words"]) - 1
            if group and (last or not w["w"] or len(group) == 4
                          or len(" ".join(x["w"] for x in group)) > 20 or w["w"][-1:] in tuple(".।?!")):
                start = offset + max(0.0, group[0]["s"] - s["start"])
                end = offset + min(length, group[-1]["e"] - s["start"] + 0.1)
                if lines:
                    start = max(start, lines[-1]["end"])
                if end > start:
                    lines.append({"start": round(start, 2), "end": round(end, 2),
                                  "text": " ".join(x["w"] for x in group),
                                  "word_ends": [round(offset + x["e"] - s["start"], 2) for x in group]})
                group = []
        offset += length
    return lines


def ass_time(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def clean(text):
    return re.sub(r"[{}\\\r\n]", " ", text).strip()


def karaoke(line):
    """Each word lights up when it is said. Edited lines are spread evenly."""
    words = clean(line["text"]).split()
    ends = line.get("word_ends", [])
    if len(ends) != len(words):
        step = (line["end"] - line["start"]) / max(len(words), 1)
        ends = [line["start"] + step * (i + 1) for i in range(len(words))]
    out, last = [], line["start"]
    for word, t in zip(words, ends):
        t = min(max(t, last), line["end"])
        out.append(f"{{\\k{int(round((t - last) * 100))}}}{word}")
        last = t
    return " ".join(out)


def upright(text):
    """Georgia has no Hindi letters, and slanted Hindi looks wrong: use the Hindi font, upright."""
    return f"{{\\fn{FONT}\\i0}}" if re.search(r"[\u0900-\u097F]", text) else ""


def cards(plan, total):
    """Spread full-screen text cards over the reel, leaving the opening on the face."""
    share = plan.get("look", {}).get("card_share", 0)
    lines = [c for c in plan["captions"] if c["start"] > 3 and clean(c["text"])]
    if not share or not lines:
        return []
    count = max(1, int(total * share / 2.2))
    picked, last_end = [], 0.0
    for i in range(count):
        target = 3 + (total - 3) * (i + 0.5) / count
        c = min(lines, key=lambda x: abs(x["start"] - target))
        if c["start"] >= last_end + 1:
            last_end = min(total, max(c["end"], c["start"] + 1.5))
            picked.append((c["start"], last_end, clean(c["text"])))
    return picked


def write_ass(plan, path):
    st = STYLES[plan["style"]]
    fmt = ("Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,"
           "Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
           "MarginL,MarginR,MarginV,Encoding")

    def style(name, size, colour, outline, box, align, margin):
        back = "&H80000000"
        edge = back if box == 3 else "&H00000000"
        upcoming = "&H00B0B0B0" if story and name == "Cap" else colour
        return (f"Style: {name},{FONT},{size},{colour},{upcoming},{edge},{back},-1,0,0,0,100,100,0,0,"
                f"{box},{outline},0,{align},70,70,{margin},1")

    look = plan.get("look") or {}
    story = plan["style"] == "story"
    height = look.get("caption_height")
    margin = int(H * (1 - height)) if height else 430
    ink, paper = "&H00121A26", "&H00DCEBF2"
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0", "",
             "[V4+ Styles]", fmt,
             style("Cap", st["size"], st["colour"], st["outline"], st["box"], 2, margin),
             style("Hook", 82, "&H00FFFFFF", 18, 3, 8, 230),
             # Paper label: dark italic words on a cream box.
             f"Style: Paper,Georgia,78,{ink},{ink},{paper},{paper},0,-1,0,0,100,100,0,0,3,20,0,8,90,90,230,1",
             f"Style: Card,Georgia,104,{ink},{ink},&H00000000,&H00000000,-1,-1,0,0,100,100,0,0,1,0,0,5,110,110,0,1",
             "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"]
    total = sum(s["end"] - s["start"] for s in plan["segments"])
    if clean(plan["hook"]):
        lines.append(f"Dialogue: 3,{ass_time(0)},{ass_time(min(2.8, total))},{'Paper' if story else 'Hook'},"
                     f",0,0,0,,{upright(plan['hook']) if story else ''}{clean(plan['hook'])}")
    colour = look.get("card_colour")
    for start, end, text in cards(plan, total):
        fill = ass_colour(colour)[4:] if colour else "DCEBF2"
        ink_on_card = ink if not colour or sum(colour) > 300 else "&H00DCEBF2"
        lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Card,,0,0,0,,"
                     f"{{\\an7\\pos(0,0)\\1c&H{fill}&\\bord0\\p1}}m 0 0 l {W} 0 {W} {H} 0 {H}")
        lines.append(f"Dialogue: 2,{ass_time(start)},{ass_time(end)},Card,,0,0,0,,"
                     f"{{\\c{ink_on_card}&\\fad(150,0)}}{upright(text)}{text}")
    covered = cards(plan, total)
    for c in plan["captions"]:
        if clean(c["text"]) and not any(a <= c["start"] < b for a, b, _ in covered):
            text = karaoke(c) if story else clean(c["text"])
            lines.append(f"Dialogue: 3,{ass_time(c['start'])},{ass_time(c['end'])},Cap,,0,0,0,,{text}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def render(job, clip_files, plan):
    """job: folder holding the normalised clips. Writes reel.mp4 there."""
    job = Path(job)
    write_ass(plan, job / "captions.ass")
    graph, joins, inputs = [], "", []
    for n, s in enumerate(plan["segments"]):
        length = s["end"] - s["start"]
        frames = round(length * FPS)
        inputs += ["-threads", "1", "-ss", f"{s['start']:.6f}", "-t", f"{length + 0.1:.6f}",
                   "-i", clip_files[s["clip"]]]
        z = ""
        if s["zoom"] > 1:
            z = f",crop={int(W / s['zoom']) // 2 * 2}:{int(H / s['zoom']) // 2 * 2},scale={W}:{H},setsar=1"
        graph.append(f"[{n}:v]trim=end_frame={frames},setpts=PTS-STARTPTS{z}[v{n}]")
        graph.append(f"[{n}:a]asetpts=PTS-STARTPTS,apad,atrim=0:{length:.6f},afade=t=in:d=0.01,"
                     f"afade=t=out:st={max(0, length - 0.01):.6f}:d=0.01[a{n}]")
        joins += f"[v{n}][a{n}]"
    graph.append(f"{joins}concat=n={len(plan['segments'])}:v=1:a=1[vc][ac]")
    graph.append("[vc]ass=captions.ass[vout]")
    graph.append("[ac]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]")
    (job / "graph.txt").write_text(";\n".join(graph), encoding="utf-8")
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-/filter_complex", "graph.txt",
         "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "reel.mp4"], cwd=job)
    return job / "reel.mp4"


def make_reel(job, sources, brief="", hook="", reference=None, model="small", language=None, progress=print,
              mirror=False, expect=None, style=None):
    job = Path(job)
    job.mkdir(parents=True, exist_ok=True)
    data = job.parent
    began = time.time()
    opts = parse_brief(brief)
    raw = 0.0
    for src in sources:
        try:
            raw += float(probe(src)["format"]["duration"])
        except (RuntimeError, KeyError, ValueError):
            pass  # normalise() reports the bad file

    def forecast(**known):
        if expect:
            expect(estimate.seconds(data, raw, model, len(sources), bool(reference), opts["max_seconds"],
                                    language=language or "hi", **known))

    estimate.benchmark(data)
    forecast()
    extra, look = [], {}
    if reference:
        progress("Reading the reference reel")
        look, extra = reference_style(reference)
        opts["pace"], opts["style"] = look["pace"], "story"
    if style in STYLES:
        opts["style"] = style
    clips, names, advice = [], [], []
    spent = {"prepare": 0.0, "listen": 0.0, "coach": 0.0}
    speech, heard, listened = 0.0, 0.0, 0.0
    for i, src in enumerate(sources):
        progress(f"Preparing clip {i + 1} of {len(sources)}")
        name = f"clip{i}.mp4"
        t = time.time()
        has_audio = normalise(src, job / name, mirror)
        spent["prepare"] += time.time() - t
        duration = float(probe(job / name)["format"]["duration"])
        progress(f"Listening to clip {i + 1} of {len(sources)}")
        words = []
        if has_audio:
            regions = speech_regions(pcm(job / name))
            talk = sum(e - s for s, e in regions)
            speech += talk
            heard += duration
            # Real speech so far, plus a guess for the clips not yet heard.
            forecast(speech=speech + max(raw - heard, 0))
            t = time.time()

            def on_piece(length):
                # Once some speech is done, use how fast this computer is really going today.
                nonlocal listened
                listened += length
                so_far = spent["listen"] + time.time() - t
                if listened >= 8:
                    forecast(speech=speech + max(raw - heard, 0), listen_rate=so_far / listened)

            words, missed = fill_gaps(transcribe(job / name, model, language, regions, on_piece), regions)
            spent["listen"] += time.time() - t
            if missed:
                extra.append(f"Clip {i + 1}: about {missed:.0f}s of speech could not be captioned. It was kept.")
        clips.append({"file": name, "duration": duration, "words": words})
        names.append(name)
        progress(f"Coaching notes for clip {i + 1}")
        t = time.time()
        advice.append({"clip": i + 1, **coach(job / name, has_audio)})
        spent["coach"] += time.time() - t
    plan = make_plan(clips, opts, hook)
    plan["notes"] += extra
    plan["coach"] = advice
    plan["look"] = look
    plan["timing"] = {k: round(v, 1) for k, v in spent.items()}
    if len(advice) > 1:
        best = max(advice, key=lambda a: a["score"])
        if best["score"] > min(a["score"] for a in advice):
            plan["notes"].append(f"Clip {best['clip']} has the best set-up. Record like that next time.")
    (job / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    output = sum(s["end"] - s["start"] for s in plan["segments"])
    forecast(speech=speech, output=output, listen_rate=spent["listen"] / speech if speech >= 8 else None)
    progress("Making the reel")
    t = time.time()
    render(job, names, plan)
    estimate.learn(data, "render", output, time.time() - t)
    estimate.learn(data, "prepare", raw, spent["prepare"])
    estimate.learn(data, estimate.listen_stage(model, language or "hi"), speech, spent["listen"])
    estimate.learn(data, "coach", raw, spent["coach"])
    estimate.finished(data)
    took = time.time() - began
    plan["notes"].append(f"This took {took / 60:.1f} minutes to make." if took >= 90 else
                         f"This took {took:.0f} seconds to make.")
    (job / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    progress("Done")
    return plan