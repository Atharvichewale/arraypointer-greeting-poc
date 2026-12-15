"""MuseTalk 1.5 driver: redraws only the mouth on the intro frames for a batch of names.

MuseTalk's own scripts.inference loads the models once and then loops over every
task in the YAML file, so one call = one model load for the whole batch.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import PATHS
from .runner import run_in_env

# Different blending settings per attempt (MuseTalk 1.5 is single-step and
# deterministic, so a "new seed" means a new voice take + new blending params).
ATTEMPT_PARAMS = [
    {"extra_margin": 10, "parsing_mode": "jaw"},
    {"extra_margin": 15, "parsing_mode": "jaw"},
    {"extra_margin": 5, "parsing_mode": "raw"},
]


def musetalk_repo() -> Path:
    return PATHS.repos / "MuseTalk"


def run_batch(tasks: list[dict], presenter_dir: str | Path, work_dir: str | Path,
              attempt: int, gpu: int = 0, batch_size: int = 16) -> tuple[dict, dict]:
    """tasks: [{"id": key, "audio": fitted_wav}]. Returns ({id: mp4 or None}, run_info)."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    intro = work / "intro.mp4"
    if not intro.exists():
        shutil.copy(Path(presenter_dir) / "intro.mp4", intro)
    res_dir = work / f"res_a{attempt}"
    lines = []
    for i, t in enumerate(tasks):
        # MuseTalk names temp folders after the audio file, so make it unique per task
        a = work / "audio" / f"{t['id']}_a{attempt}.wav"
        a.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(t["audio"], a)
        lines += [f"task_{i}:", f'  video_path: "{intro}"', f'  audio_path: "{a}"',
                  f'  result_name: "{t["id"]}_a{attempt}.mp4"']
    cfg = work / f"tasks_a{attempt}.yaml"
    cfg.write_text("\n".join(lines) + "\n")
    p = ATTEMPT_PARAMS[min(attempt - 1, len(ATTEMPT_PARAMS) - 1)]
    args = ["-m", "scripts.inference", "--inference_config", cfg, "--result_dir", res_dir,
            "--unet_model_path", "models/musetalkV15/unet.pth",
            "--unet_config", "models/musetalkV15/musetalk.json", "--version", "v15",
            "--use_float16", "--use_saved_coord", "--saved_coord",
            "--batch_size", str(batch_size), "--extra_margin", str(p["extra_margin"]),
            "--parsing_mode", p["parsing_mode"]]
    info = run_in_env("musetalk", args, cwd=musetalk_repo(), gpu=gpu, log=work / f"musetalk_a{attempt}.log")
    out = {}
    for t in tasks:
        f = res_dir / "v15" / f"{t['id']}_a{attempt}.mp4"
        out[t["id"]] = str(f) if f.exists() else None
    return out, info
