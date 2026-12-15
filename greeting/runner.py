"""Run a command inside one of the per-model virtual environments.

Each model has conflicting pins (MuseTalk: torch 2.0.1; Chatterbox: torch 2.6;
Ditto: torch 2.5.1), so each gets its own venv under $AP_ROOT/envs/<name>.
The core pipeline talks to them through JSON files and subprocesses.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .config import PATHS


def _nvidia_lib_dirs(env: str) -> list[str]:
    pattern = str(PATHS.envs / env / "lib" / "python3*" / "site-packages" / "nvidia" / "*" / "lib")
    return sorted(glob.glob(pattern))


def env_vars(env: str, gpu: int | None) -> dict:
    e = dict(os.environ)
    libs = _nvidia_lib_dirs(env)
    if libs:  # lets onnxruntime-gpu find the cuDNN/cuBLAS that came with torch
        e["LD_LIBRARY_PATH"] = ":".join(libs + [e.get("LD_LIBRARY_PATH", "")])
    if gpu is not None:
        e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    e["PYTHONPATH"] = ":".join([str(PATHS.repo), e.get("PYTHONPATH", "")])
    # Jupyter sets MPLBACKEND to its inline backend, which the model venvs don't have;
    # matplotlib (imported by mediapipe, mmpose, ...) then refuses to load.
    e["MPLBACKEND"] = "Agg"
    e.setdefault("HF_HUB_OFFLINE", "1" if os.environ.get("AP_OFFLINE") == "1" else "0")
    e.setdefault("PYTHONUNBUFFERED", "1")
    return e


class GpuMonitor:
    """Polls nvidia-smi and records peak memory used (MiB) on the chosen GPU."""

    def __init__(self, gpu: int | None, every_s: float = 0.5):
        self.gpu, self.every = gpu, every_s
        self.peak_mib = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                q = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
                if self.gpu is not None:
                    q += ["-i", str(self.gpu)]
                out = subprocess.run(q, capture_output=True, text=True, timeout=5).stdout
                vals = [int(v) for v in out.split() if v.strip().isdigit()]
                if vals:
                    self.peak_mib = max(self.peak_mib, max(vals))
            except Exception:
                pass
            self._stop.wait(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=2)


def run_in_env(env: str, args: list[str], cwd: str | Path | None = None, gpu: int | None = 0,
               log: str | Path | None = None, timeout: float | None = None) -> dict:
    """Run `<env python> <args...>`. Returns {'returncode', 'seconds', 'peak_gpu_mib'}."""
    py = PATHS.python(env)
    if not py.exists():
        raise FileNotFoundError(f"venv '{env}' not found at {py}. Run setup/install.sh {env}")
    cmd = [str(py)] + [str(a) for a in args]
    t0 = time.time()
    fh = open(log, "a") if log else None
    try:
        with GpuMonitor(gpu) as mon:
            p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env_vars(env, gpu),
                               stdout=fh or None, stderr=subprocess.STDOUT if fh else None,
                               timeout=timeout)
    finally:
        if fh:
            fh.close()
    return {"returncode": p.returncode, "seconds": round(time.time() - t0, 1),
            "peak_gpu_mib": mon.peak_mib}


def run_worker(env: str, worker: str, job: dict, job_dir: str | Path, gpu: int | None = 0,
               cwd: str | Path | None = None, timeout: float | None = None) -> dict:
    """Run greeting/workers/<worker>.py with a JSON job; returns its JSON result."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    jp, rp = job_dir / f"{worker}_job.json", job_dir / f"{worker}_result.json"
    rp.unlink(missing_ok=True)
    jp.write_text(json.dumps(job, indent=2))
    script = PATHS.repo / "greeting" / "workers" / f"{worker}.py"
    info = run_in_env(env, [script, jp, rp], cwd=cwd, gpu=gpu, log=job_dir / f"{worker}.log",
                      timeout=timeout)
    if info["returncode"] != 0 or not rp.exists():
        tail = ""
        lp = job_dir / f"{worker}.log"
        if lp.exists():
            tail = "\n".join(lp.read_text(errors="ignore").splitlines()[-30:])
        raise RuntimeError(f"worker {worker} failed (rc={info['returncode']}). Log tail:\n{tail}")
    res = json.loads(rp.read_text())
    res["_run"] = info
    return res
