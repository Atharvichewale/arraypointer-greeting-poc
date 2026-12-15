"""Paths and thresholds for the greeting-video PoC.

Everything can be overridden with environment variables so the same code runs
on Kaggle (/kaggle/...) and on a local machine.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_out() -> Path:
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/out")
    return Path.cwd() / "out"


@dataclass
class Paths:
    # Big, throw-away things (venvs, cloned model repos, weights) live here.
    # On Kaggle /tmp is on the large local disk and does not count against the
    # 20 GB /kaggle/working limit.
    root: Path = field(default_factory=lambda: Path(os.environ.get("AP_ROOT", "/tmp/ap")))
    out: Path = field(default_factory=lambda: Path(os.environ.get("AP_OUT", str(_default_out()))))
    repo: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def envs(self) -> Path:
        return self.root / "envs"

    @property
    def repos(self) -> Path:
        return self.root / "repos"

    @property
    def weights(self) -> Path:
        # Point AP_WEIGHTS at an attached Kaggle Dataset to run with Internet off.
        return Path(os.environ.get("AP_WEIGHTS", str(self.root / "weights")))

    @property
    def presenter(self) -> Path:
        return self.out / "presenter"

    @property
    def names(self) -> Path:
        return self.out / "names"

    @property
    def work(self) -> Path:
        return self.root / "work"

    def python(self, env: str) -> Path:
        return self.envs / env / "bin" / "python"


@dataclass
class Settings:
    fps: int = 25
    # Length of the greeting slot at the start of the presenter video.
    # 70 frames at 25 fps = 2.8 s: up to 2.5 s of speech + at least 0.3 s pause.
    intro_frames: int = 70
    greeting_min_s: float = 1.2
    greeting_max_s: float = 2.5
    min_tail_pause_s: float = 0.3
    max_stretch: float = 0.08          # speech may be sped up by at most 8 %
    takes_per_round: int = 3           # best of 3 voice takes
    max_voice_rounds: int = 3          # up to 3 rounds of new takes
    max_lip_attempts: int = 3          # up to 3 lip-sync attempts
    name_match_min: int = 80           # sound-alike score (names.phonetic) for "name heard"
    loudness_tol_lu: float = 2.0
    av_drift_max_s: float = 0.040
    join_ssim_drop_max: float = 0.03   # named join may be at most this much worse than the original join
    lipsync_min_corr: float = 0.25     # mouth-opening vs speech-energy correlation (calibrate in notebook 01)
    crossfade_frames: int = 3
    greeting_template: str = "Hi {name},"
    # Chatterbox is unstable on very short text, so it says a longer sentence and we
    # keep only "Hi <name>," (cut after the name using Whisper word timings).
    carrier_suffix: str = " it is really nice to meet you."
    generic_greeting: str = "Hi there,"

    @property
    def intro_s(self) -> float:
        return self.intro_frames / self.fps


PATHS = Paths()
SETTINGS = Settings()
