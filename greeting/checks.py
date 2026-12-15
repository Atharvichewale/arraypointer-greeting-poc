"""Quality checks run on every name video before it is delivered.

lipsync_score is a light, dependency-free proxy (mouth-region darkness vs speech
energy). Calibrate its threshold in notebook 01 on the presenter video itself;
for the final report, run SyncNet (LSE-C/LSE-D) as well.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from . import audio as A
from . import errors
from .config import SETTINGS, Settings
from .video import probe, read_frames

_CASCADE = None


def _face_box(frame: np.ndarray) -> tuple[int, int, int, int]:
    global _CASCADE
    if _CASCADE is None:
        xml = Path(getattr(cv2, "data", None).haarcascades if hasattr(cv2, "data") else "") / \
            "haarcascade_frontalface_default.xml"
        _CASCADE = cv2.CascadeClassifier(str(xml)) if xml.exists() else False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(64, 64)) if _CASCADE else []
    if len(faces) == 0:
        h, w = gray.shape
        return w // 4, h // 6, w // 2, h // 2          # centre guess for a head-and-shoulders shot
    return tuple(int(v) for v in max(faces, key=lambda b: b[2] * b[3]))


def mouth_openness(frames: list[np.ndarray]) -> np.ndarray:
    x, y, w, h = _face_box(frames[0])
    # mouth ~ lower third of the face box, middle half horizontally
    x0, x1 = x + w // 4, x + 3 * w // 4
    y0, y1 = y + int(h * 0.62), min(frames[0].shape[0], y + int(h * 0.95))
    rois = [cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    t = np.percentile(rois[0], 20)
    return np.array([np.clip(t - r, 0, None).mean() for r in rois], dtype=np.float32)


def lipsync_score(frames: list[np.ndarray], wav: np.ndarray, fps: int = 25, max_lag: int = 2) -> float:
    """Best Pearson correlation between mouth openness and speech energy (lag +/- max_lag frames)."""
    m = mouth_openness(frames)
    e = A.rms_envelope(wav, A.SR, fps)
    n = min(len(m), len(e))
    if n < 10:
        return 0.0
    m, e = m[:n], e[:n]
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        a = m[max(0, lag): n + min(0, lag)]
        b = e[max(0, -lag): n - max(0, lag)]
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        best = max(best, float(np.corrcoef(a, b)[0, 1]))
    return best


def _gray_small(f: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_AREA)


def join_ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(_gray_small(a), _gray_small(b)))


@dataclass
class CheckResult:
    ok: bool
    code: str | None
    metrics: dict = field(default_factory=dict)


def run_checks(final_video: str | Path, greeting_wav: str | Path, presenter_dir: str | Path,
               meta: dict, s: Settings = SETTINGS, check_join: bool = True) -> CheckResult:
    pdir = Path(presenter_dir)
    n = s.intro_frames
    frames = read_frames(final_video, 0, n + 1)
    g = A.load(greeting_wav)
    m: dict = {}

    # 1. lip-sync on the greeting slot
    m["lipsync"] = round(lipsync_score(frames[:n], g, s.fps), 3)
    thr = meta.get("lipsync_threshold", s.lipsync_min_corr)
    if m["lipsync"] < thr:
        return CheckResult(False, errors.LIPSYNC_FAIL, m)

    # 2. join: the cut should look no worse than the cut in the original presenter video
    #    (skipped when the whole video was generated in one piece: there is no cut)
    if check_join:
        orig_last = read_frames(pdir / "intro.mp4", n - 1, 1)[0]
        rest_first = read_frames(pdir / "rest.mp4", 0, 1)[0]
        m["join_ssim"] = round(join_ssim(frames[n - 1], frames[n]), 4)
        m["join_ssim_orig"] = round(join_ssim(orig_last, rest_first), 4)
        if m["join_ssim"] < m["join_ssim_orig"] - s.join_ssim_drop_max:
            return CheckResult(False, errors.JOIN_FAIL, m)

    # 3. loudness of the greeting speech vs the presenter's speech
    speech = A.trim(g)
    m["greeting_lufs"] = round(A.loudness(speech), 2) if len(speech) else float("-inf")
    m["loudness_diff_lu"] = round(abs(m["greeting_lufs"] - meta["rest_lufs"]), 2)
    if not np.isfinite(m["loudness_diff_lu"]) or m["loudness_diff_lu"] > s.loudness_tol_lu:
        return CheckResult(False, errors.LOUDNESS_FAIL, m)

    # 4. audio/video drift of the delivered file
    p = probe(final_video)
    m["av_drift_s"] = round(abs(p.get("audio_duration", 0) - p.get("video_duration", 0)), 4)
    if m["av_drift_s"] > s.av_drift_max_s:
        return CheckResult(False, errors.AV_DRIFT_FAIL, m)
    return CheckResult(True, None, m)
