"""Make the `ap-inputs` files: 3 synthetic presenter images (SDXL) + voice.wav (Chatterbox's
built-in synthetic voice). No real person's face or voice is used.

    python scripts/make_inputs.py faces --per-presenter 4
    python scripts/make_inputs.py voice
    python scripts/make_inputs.py pick --choose p1=2 p3=4     # optional: override the automatic pick

Output: $AP_OUT/ap-inputs/{p1.png,p2.png,p3.png,voice.wav,contact_sheet.jpg} and candidates/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from greeting.config import PATHS  # noqa: E402
from greeting.runner import run_worker  # noqa: E402

OUT = PATHS.out / "ap-inputs"
CAND = OUT / "candidates"

STYLE = ("professional studio headshot photograph, head and shoulders, facing the camera straight on, "
         "looking directly into the lens, neutral relaxed expression, lips closed, "
         "plain light grey background, soft even studio lighting, sharp focus, natural skin texture, "
         "85mm lens, corporate presenter")
PRESENTERS = {
    "p1": "a friendly Indian woman in her early 30s with dark hair tied back, wearing a navy blazer, ",
    "p2": "a friendly Indian woman in her late 20s with shoulder-length dark hair, wearing a white blouse, ",
    "p3": "a friendly Indian woman in her 40s with short dark hair, wearing a maroon kurta, ",
}
NEGATIVE = ("open mouth, teeth, smiling broadly, hands, glasses, sunglasses, hat, earphones, tilted head, "
            "side view, profile, looking away, shadows on face, busy background, text, watermark, logo, "
            "cartoon, illustration, 3d render, blurry, deformed, extra limbs")
VOICE_TEXT = ("Hello, and welcome. I am really happy to be speaking with you today. "
              "We have put together a short message to help you settle in, "
              "and to introduce you to the people you will be working with. "
              "Take your time, and enjoy the rest of your day.")


def face_score(path: str) -> tuple[float, dict]:
    """Higher is better: exactly one face, centred, a good size, eyes level."""
    img = cv2.imread(path)
    if img is None:
        return -1.0, {"reason": "unreadable"}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml.exists():
        return 0.0, {"reason": "no face detector; keep first"}
    faces = cv2.CascadeClassifier(str(xml)).detectMultiScale(gray, 1.1, 6, minSize=(w // 8, w // 8))
    if len(faces) != 1:
        return -1.0, {"reason": f"{len(faces)} faces"}
    x, y, fw, fh = faces[0]
    centre = 1 - abs((x + fw / 2) / w - 0.5) * 2          # 1 = perfectly centred
    size = fw / w
    size_ok = 1 - min(1, abs(size - 0.38) / 0.2)            # best around 38 % of the width
    sharp = min(1.0, cv2.Laplacian(gray[y:y + fh, x:x + fw], cv2.CV_64F).var() / 300)
    score = 0.45 * centre + 0.35 * size_ok + 0.2 * sharp
    return round(score, 3), {"face_w": round(size, 2), "centre": round(centre, 2), "sharp": round(sharp, 2)}


def contact_sheet(rows: dict[str, list[str]], chosen: dict[str, str], dest: Path):
    tiles = []
    for pid, paths in rows.items():
        row = []
        for p in paths:
            im = cv2.resize(cv2.imread(p), (256, 256))
            if p == chosen.get(pid):
                cv2.rectangle(im, (0, 0), (255, 255), (0, 200, 0), 8)
            cv2.putText(im, Path(p).stem, (6, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            row.append(im)
        tiles.append(np.hstack(row))
    width = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, width - t.shape[1]), (0, 0))) for t in tiles]
    cv2.imwrite(str(dest), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def finalize(chosen: dict[str, str]):
    for pid, p in chosen.items():
        im = cv2.imread(p)
        cv2.imwrite(str(OUT / f"{pid}.png"), cv2.resize(im, (768, 768), interpolation=cv2.INTER_AREA))


def cmd_faces(a):
    W = PATHS.weights
    items = [{"id": pid, "prompt": desc + STYLE, "seeds": [1000 * (i + 1) + k for k in range(a.per_presenter)]}
             for i, (pid, desc) in enumerate(PRESENTERS.items())]
    job = {"model_dir": str(W / "sdxl-base"), "vae_dir": str(W / "sdxl-vae-fp16-fix"),
           "out_dir": str(CAND), "steps": a.steps, "guidance": 6.0, "size": 1024,
           "negative": NEGATIVE, "items": items}
    res = run_worker("imagegen", "w_imagegen", job, OUT / "job", gpu=a.gpu)
    rows: dict[str, list[str]] = {}
    scores = {}
    for im in res["images"]:
        rows.setdefault(im["id"], []).append(im["path"])
        scores[im["path"]] = face_score(im["path"])
    chosen = {pid: max(paths, key=lambda p: scores[p][0]) for pid, paths in rows.items()}
    finalize(chosen)
    contact_sheet(rows, chosen, OUT / "contact_sheet.jpg")
    (OUT / "picks.json").write_text(json.dumps({"chosen": chosen, "scores": scores}, indent=2))
    for pid, p in chosen.items():
        print(pid, "<-", Path(p).name, scores[p])
    print("contact sheet:", OUT / "contact_sheet.jpg")


def cmd_pick(a):
    picks = json.loads((OUT / "picks.json").read_text())
    for c in a.choose:                       # e.g. p1=2 means the 2nd candidate of p1
        pid, n = c.split("=")
        cands = sorted(CAND.glob(f"{pid}_seed*.png"), key=lambda p: int(p.stem.split("seed")[1]))
        picks["chosen"][pid] = str(cands[int(n) - 1])
    finalize(picks["chosen"])
    (OUT / "picks.json").write_text(json.dumps(picks, indent=2))
    rows = {pid: [str(p) for p in sorted(CAND.glob(f"{pid}_seed*.png"),
                                         key=lambda p: int(p.stem.split("seed")[1]))] for pid in PRESENTERS}
    contact_sheet(rows, picks["chosen"], OUT / "contact_sheet.jpg")
    print(json.dumps(picks["chosen"], indent=2))


def cmd_voice(a):
    from greeting import audio as A
    from greeting.weights import paths as wpaths

    job = {"voice_ref": None, "chatterbox_dir": wpaths()["chatterbox"], "asr_model": None,
           "out_dir": str(OUT / "voice_takes"), "transcribe": False, "long_text": True, "pause_s": 0.35,
           "items": [{"id": "voice", "text": VOICE_TEXT, "seeds": [11]}]}
    res = run_worker("tts", "w_tts", job, OUT / "job", gpu=a.gpu)
    y = A.load(res["takes"][0]["wav"], sr=24000)
    A.save(OUT / "voice.wav", A.trim(y, 24000), sr=24000)
    print("voice.wav:", round(len(y) / 24000, 1), "s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("faces"); f.add_argument("--per-presenter", type=int, default=4)
    f.add_argument("--steps", type=int, default=30); f.add_argument("--gpu", type=int, default=0)
    v = sub.add_parser("voice"); v.add_argument("--gpu", type=int, default=1)
    p = sub.add_parser("pick"); p.add_argument("--choose", nargs="+", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"faces": cmd_faces, "voice": cmd_voice, "pick": cmd_pick}[a.cmd](a)


if __name__ == "__main__":
    main()
