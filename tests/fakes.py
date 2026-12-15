"""Synthetic presenter + fake model backends so the pipeline runs on a CPU."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from greeting import audio as A
from greeting.config import Settings
from greeting.video import read_frames, split_presenter, write_video

SIZE = 256
# the checks fall back to a centre box when no face is detected; draw the mouth inside it
MOUTH = (110, 128, 146, 150)   # x0, y0, x1, y1


def speechlike(seconds: float, seed: int = 0, sr: int = A.SR) -> np.ndarray:
    """Syllable-like bursts: 4 Hz amplitude modulation of a harmonic tone."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    env = np.clip(np.sin(2 * np.pi * (3.5 + rng.random()) * t), 0, None) ** 1.5
    tone = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate([140, 280, 420, 560]))
    return (0.25 * env * tone).astype(np.float32)


def draw_frames(env: np.ndarray, base: list[np.ndarray] | None = None, n: int | None = None) -> list[np.ndarray]:
    n = n or len(env)
    out = []
    e = env / (env.max() + 1e-9)
    for i in range(n):
        if base is not None:
            f = base[i].copy()
        else:
            f = np.full((SIZE, SIZE, 3), 200, np.uint8)
            cv2.ellipse(f, (128, 106), (64, 80), 0, 0, 360, (150, 170, 210), -1)
            cv2.circle(f, (105, 90), 6, (40, 40, 40), -1)
            cv2.circle(f, (151, 90), 6, (40, 40, 40), -1)
        x0, y0, x1, y1 = MOUTH
        cv2.rectangle(f, (x0, y0), (x1, y1), (150, 170, 210), -1)
        open_px = int(2 + 18 * (e[i] if i < len(e) else 0))
        cy = (y0 + y1) // 2
        cv2.rectangle(f, (x0 + 4, cy - open_px // 2), (x1 - 4, cy + open_px // 2), (20, 20, 60), -1)
        out.append(f)
    return out


def make_presenter(tmp: Path, s: Settings) -> Path:
    greet = A.fit_greeting(speechlike(1.0, 1), s)[0]
    rest = speechlike(4.0, 2)
    full = np.concatenate([greet, rest])
    wav = A.save(tmp / "script.wav", full)
    env = A.rms_envelope(full, A.SR, s.fps)
    frames = draw_frames(env)
    vid = write_video(tmp / "presenter.mp4", frames, wav, s.fps)
    pdir = tmp / "presenter"
    meta = split_presenter(vid, pdir, s)
    meta["lipsync_threshold"] = 0.2
    (pdir / "meta.json").write_text(json.dumps(meta))
    return pdir


class FakeTTS:
    """Says the name unless it is in `mumble`; says it slowly if in `slow`."""

    def __init__(self, mumble=(), slow=(), sr=24000):
        self.mumble, self.slow, self.sr = set(mumble), set(slow), sr
        self.calls = 0

    def __call__(self, items, out_dir):
        self.calls += 1
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        takes = []
        for it in items:
            name = it["text"].removeprefix("Hi ").split(",")[0]
            for seed in it["seeds"]:
                secs = 3.4 if name in self.slow else 1.3 + 0.1 * (seed % 3)
                y = np.pad(speechlike(secs, seed), (1600, 3200))
                p = A.save(out_dir / f"{it['id']}_s{seed}.wav", y)
                said = "Hi, um." if name in self.mumble else f"Hi {name.replace('-', '')}."
                takes.append({"id": it["id"], "seed": seed, "wav": str(p), "transcript": said})
        return takes


class FakeLips:
    """Redraws the mouth from the greeting audio. Fails the first attempt for ids in `fail_first`."""

    def __init__(self, presenter_dir: Path, work: Path, s: Settings, fail_first=()):
        self.pdir, self.work, self.s = Path(presenter_dir), Path(work), s
        self.fail_first = set(fail_first)
        self.base = read_frames(self.pdir / "intro.mp4")

    def __call__(self, tasks, attempt):
        out = {}
        for t in tasks:
            if attempt == 1 and t["id"] in self.fail_first:
                out[t["id"]] = None
                continue
            y = A.load(t["audio"])
            frames = draw_frames(A.rms_envelope(y, A.SR, self.s.fps), self.base, self.s.intro_frames)
            p = write_video(self.work / f"{t['id']}_a{attempt}.mp4", frames, t["audio"], self.s.fps)
            out[t["id"]] = str(p)
        return out
