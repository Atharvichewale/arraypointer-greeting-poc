"""Video helpers built on ffmpeg + OpenCV."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import audio as A
from .config import SETTINGS, Settings


def probe(path: str | Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    res = {"duration": float(info["format"].get("duration", 0.0))}
    for st in info["streams"]:
        if st["codec_type"] == "video":
            num, den = st.get("avg_frame_rate", "0/1").split("/")
            res.update(width=int(st["width"]), height=int(st["height"]),
                       fps=float(num) / float(den) if float(den) else 0.0,
                       video_duration=float(st.get("duration", res["duration"])),
                       nb_frames=int(st["nb_frames"]) if st.get("nb_frames", "").isdigit() else None)
        elif st["codec_type"] == "audio":
            res.update(audio_duration=float(st.get("duration", res["duration"])),
                       sample_rate=int(st.get("sample_rate", 0)))
    return res


def read_frames(path: str | Path, start: int = 0, count: int | None = None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i >= start:
            frames.append(fr)
            if count is not None and len(frames) >= count:
                break
        i += 1
    cap.release()
    return frames


def write_video(path: str | Path, frames: list[np.ndarray], wav: str | Path | None,
                fps: int = 25, crf: int = 18, preset: str = "veryfast") -> Path:
    """Encode BGR frames (+ optional wav) to H.264/AAC mp4."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if wav is not None:
        cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")
    return path


def extract_wav(video: str | Path, wav: str | Path, sr: int = A.SR) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1",
                    "-ar", str(sr), str(wav)], check=True)
    return Path(wav)


def split_presenter(full_video: str | Path, out_dir: str | Path, s: Settings = SETTINGS) -> dict:
    """Split the presenter video into the greeting slot (intro) and the unchanged rest.

    Writes intro.mp4 (near-lossless, input for the lip model), intro_original.wav,
    rest.mp4 and rest.wav, plus meta.json.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(full_video)
    if len(frames) <= s.intro_frames:
        raise ValueError(f"video has {len(frames)} frames; need more than {s.intro_frames}")
    full_wav = extract_wav(full_video, out / "full.wav")
    y = A.load(full_wav)
    cut = int(round(s.intro_frames / s.fps * A.SR))
    A.save(out / "intro_original.wav", y[:cut])
    A.save(out / "rest.wav", y[cut:])
    write_video(out / "intro.mp4", frames[: s.intro_frames], out / "intro_original.wav", s.fps, crf=12)
    write_video(out / "rest.mp4", frames[s.intro_frames:], out / "rest.wav", s.fps, crf=18)
    # loudness of the presenter's speech in the rest of the video = target for greetings
    rest_speech = A.trim(y[cut: cut + 10 * A.SR])
    meta = {"intro_frames": s.intro_frames, "fps": s.fps, "total_frames": len(frames),
            "height": frames[0].shape[0], "width": frames[0].shape[1],
            "rest_lufs": A.loudness(rest_speech)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def conform_frames(frames: list[np.ndarray], n: int, fallback: list[np.ndarray]) -> list[np.ndarray]:
    """Force exactly n frames: drop extras, or fill missing ones from the original intro."""
    frames = list(frames[:n])
    while len(frames) < n:
        frames.append(fallback[len(frames)])
    return frames


def blend_tail(named: list[np.ndarray], original: list[np.ndarray], k: int) -> list[np.ndarray]:
    """Cross-fade the last k frames of the named intro back to the original intro frames,
    so the frame at the cut is (almost) exactly the original one."""
    out = list(named)
    n = len(out)
    for j in range(k):
        i = n - k + j
        if i < 0:
            continue
        alpha = (j + 1) / (k + 1)          # weight of the original frame
        out[i] = cv2.addWeighted(original[i], alpha, out[i], 1 - alpha, 0)
    return out


def assemble(named_intro: list[np.ndarray], greeting_wav: str | Path, presenter_dir: str | Path,
             out_path: str | Path, s: Settings = SETTINGS) -> Path:
    pdir = Path(presenter_dir)
    original = read_frames(pdir / "intro.mp4")
    named = conform_frames(named_intro, s.intro_frames, original)
    named = blend_tail(named, original, s.crossfade_frames)
    rest = read_frames(pdir / "rest.mp4")
    g = A.load(greeting_wav)
    r = A.load(pdir / "rest.wav")
    n_intro = int(round(s.intro_frames / s.fps * A.SR))
    g = np.pad(g, (0, max(0, n_intro - len(g))))[:n_intro]
    # make the audio exactly as long as the video so the file has no drift
    n_total = int(round((len(named) + len(rest)) / s.fps * A.SR))
    full = np.concatenate([g, r])
    full = np.pad(full, (0, max(0, n_total - len(full))))[:n_total]
    tmp_wav = Path(out_path).with_suffix(".wav")
    A.save(tmp_wav, full)
    write_video(out_path, named + rest, tmp_wav, s.fps, crf=20)
    tmp_wav.unlink(missing_ok=True)
    return Path(out_path)
