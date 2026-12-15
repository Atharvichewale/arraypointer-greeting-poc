"""Audio helpers: trimming, fitting the greeting into the intro slot, loudness."""
from __future__ import annotations

import subprocess
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from . import errors
from .config import SETTINGS, Settings

SR = 16000  # working sample rate for everything that goes into the lip model


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        from scipy.signal import resample_poly

        g = gcd(int(file_sr), int(sr))
        y = resample_poly(y, sr // g, int(file_sr) // g).astype(np.float32)
    return y


def save(path: str | Path, y: np.ndarray, sr: int = SR) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
    return Path(path)


def duration(y: np.ndarray, sr: int = SR) -> float:
    return len(y) / sr


def speech_bounds(y: np.ndarray, sr: int = SR, thresh_db: float = -40.0,
                  frame_ms: float = 20.0) -> tuple[int, int]:
    """Sample indices of the first and last frame louder than thresh_db below peak."""
    if len(y) == 0:
        return 0, 0
    hop = max(1, int(sr * frame_ms / 1000))
    n = len(y) // hop
    if n == 0:
        return 0, len(y)
    frames = y[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    active = np.where(db > thresh_db)[0]
    if len(active) == 0:
        return 0, 0
    start = max(0, active[0] * hop - hop)          # keep one frame of lead-in
    end = min(len(y), (active[-1] + 2) * hop)       # and one frame of tail
    return int(start), int(end)


def trim(y: np.ndarray, sr: int = SR) -> np.ndarray:
    s, e = speech_bounds(y, sr)
    return y[s:e]


def atempo(y: np.ndarray, factor: float, sr: int = SR) -> np.ndarray:
    """Speed up (factor>1) or slow down speech without changing pitch (ffmpeg atempo)."""
    if abs(factor - 1.0) < 1e-3:
        return y
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.wav", Path(d) / "out.wav"
        save(src, y, sr)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter:a",
                        f"atempo={factor:.5f}", "-ar", str(sr), "-ac", "1", str(dst)], check=True)
        return load(dst, sr)


def loudness(y: np.ndarray, sr: int = SR) -> float:
    import pyloudnorm as pyln

    meter = pyln.Meter(sr, block_size=0.4 if len(y) >= 0.4 * sr else len(y) / sr * 0.99)
    return float(meter.integrated_loudness(y.astype(np.float64)))


def match_loudness(y: np.ndarray, target_lufs: float, sr: int = SR) -> np.ndarray:
    cur = loudness(y, sr)
    if not np.isfinite(cur):
        return y
    gain = 10 ** ((target_lufs - cur) / 20)
    out = y * gain
    peak = np.abs(out).max()
    if peak > 0.98:                      # avoid clipping; tiny loudness loss is acceptable
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def fit_greeting(take: np.ndarray, s: Settings = SETTINGS, sr: int = SR) -> tuple[np.ndarray, dict]:
    """Return audio of exactly the intro length: speech, then held pause.

    Raises GreetingError(GREETING_TOO_LONG) if the speech cannot fit even after
    speeding it up by the allowed maximum.
    """
    speech = trim(take, sr)
    g = duration(speech, sr)
    max_speech = min(s.greeting_max_s, s.intro_s - s.min_tail_pause_s)
    stretch = 1.0
    if g > max_speech:
        stretch = g / max_speech
        if stretch > 1.0 + s.max_stretch:
            raise errors.GreetingError(errors.GREETING_TOO_LONG, f"{g:.2f}s")
        speech = atempo(speech, stretch, sr)
        # atempo is not sample-exact; hard-limit to the window
        speech = speech[: int(max_speech * sr)]
    total = int(round(s.intro_s * sr))
    out = np.zeros(total, dtype=np.float32)
    out[: len(speech)] = speech[:total]
    # 10 ms fade-out to avoid clicks at the end of speech
    f = min(len(speech), int(0.01 * sr))
    if f > 0:
        out[len(speech) - f: len(speech)] *= np.linspace(1, 0, f, dtype=np.float32)
    info = {"speech_s": round(duration(speech, sr), 3), "raw_speech_s": round(g, 3),
            "stretch": round(stretch, 4), "short": g < s.greeting_min_s}
    return out, info


def cut_after(y: np.ndarray, t_end: float, sr: int = SR, search_s: float = 0.15) -> np.ndarray:
    """Cut just after time t_end, at the quietest 10 ms point within +/- search_s
    (word timings from ASR are only accurate to ~0.1 s)."""
    hop = max(1, int(0.01 * sr))
    lo = max(0, int((t_end - search_s * 0.5) * sr))
    hi = min(len(y), int((t_end + search_s) * sr))
    if hi - lo <= hop:
        return y[: min(len(y), int(t_end * sr))]
    seg = y[lo:hi]
    n = len(seg) // hop
    rms = np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    # first quiet frame at/after the ASR end time; otherwise the quietest frame in the window
    times = (lo + np.arange(n) * hop) / sr
    quiet = np.where((rms < 0.1 * (rms.max() + 1e-9)) & (times >= t_end - 0.03))[0]
    k = int(quiet[0]) if len(quiet) else int(np.argmin(rms))
    cut = lo + k * hop + hop // 2
    out = y[:cut].copy()
    f = min(len(out), int(0.03 * sr))                 # 30 ms fade-out
    if f > 0:
        out[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return out


def rms_envelope(y: np.ndarray, sr: int = SR, fps: int = 25) -> np.ndarray:
    hop = sr // fps
    n = len(y) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = y[: n * hop].reshape(n, hop)
    return np.sqrt((frames ** 2).mean(axis=1)).astype(np.float32)
