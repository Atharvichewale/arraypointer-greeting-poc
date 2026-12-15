"""Per-request name video: name -> voice -> checks -> lips -> checks -> deliver.

Works on a batch of names so each model is loaded once per stage. Every name
ends as one record: status ok / cached / failed (+ error code). Records hold a
keyed hash of the name, never the name itself.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import audio as A
from . import errors, names
from .checks import run_checks
from .config import PATHS, SETTINGS, Settings
from .video import assemble, read_frames


@dataclass
class Take:
    wav: str            # fitted, loudness-matched greeting audio (exact intro length)
    name_score: int
    speech_s: float
    stretch: float


@dataclass
class State:
    name: names.Name
    row: int
    pool: list[Take] = field(default_factory=list)
    voice_rounds: int = 0
    lip_attempts: int = 0
    last_code: str | None = None
    heard_but_long: bool = False
    metrics: dict = field(default_factory=dict)
    done: bool = False


# Backends are swappable so the logic can be tested on CPU without models.
TTSBackend = Callable[[list[dict], Path], list[dict]]        # items -> takes [{id, seed, wav, transcript}]
LipBackend = Callable[[list[dict], int], dict]                # tasks, attempt -> {id: mp4 or None}


def default_tts(voice_ref: str, weights: dict) -> TTSBackend:
    from .runner import run_worker

    def _tts(items, out_dir):
        job = {"voice_ref": voice_ref, "chatterbox_dir": weights.get("chatterbox"),
               "asr_model": weights.get("whisper", "openai/whisper-small"),
               "out_dir": str(out_dir), "items": items, "transcribe": True, "word_timestamps": True,
               "temperature": 0.6}
        return run_worker("tts", "w_tts", job, out_dir, gpu=weights.get("tts_gpu", 1))["takes"]
    return _tts


def default_lips(presenter_dir: str, work_dir: str, gpu: int = 0) -> LipBackend:
    from .lipsync import run_batch

    def _lips(tasks, attempt):
        out, _info = run_batch(tasks, presenter_dir, work_dir, attempt, gpu=gpu)
        return out
    return _lips


def default_ditto_full(presenter_dir: str, image: str, work_dir: str, weights: dict, gpu: int = 0,
                       gpus: list[int] | None = None) -> LipBackend:
    """Ditto makes the WHOLE video per name (greeting + script audio): no splice, no seam.

    Ditto's own lip-sync, jaw and head motion follow the name. Each attempt uses a new
    diffusion seed, so retries give genuinely different motion. With gpus=[0, 1] the batch
    is split across both GPUs and run in parallel (one Ditto process per GPU).
    """
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    from .config import PATHS
    from .runner import run_worker

    pdir, work = Path(presenter_dir), Path(work_dir)
    rest = A.load(pdir / "rest.wav")

    def _lips(tasks, attempt):
        items = []
        for t in tasks:
            wav = work / f"{t['id']}_a{attempt}.wav"
            A.save(wav, np.concatenate([A.load(t["audio"]), rest]))
            items.append({"id": t["id"], "image": image, "audio": str(wav),
                          "out": str(work / f"{t['id']}_a{attempt}.mp4"), "seed": 1000 * attempt + 7})
        use = [g for g in (gpus or [gpu])][: max(1, len(items))]
        shards = [items[i::len(use)] for i in range(len(use))]

        def _one(k):
            job = {"data_root": weights["ditto_root"], "cfg_pkl": weights["ditto_cfg"], "items": shards[k]}
            try:
                return run_worker("ditto", "w_ditto", job, work / f"job_a{attempt}_g{use[k]}", gpu=use[k],
                                  cwd=PATHS.repos / "ditto-talkinghead")
            except RuntimeError as e:                 # one GPU failing must not lose the other's work
                print(str(e)[-1500:])
                return {"results": [{"id": it["id"], "ok": False, "out": it["out"]} for it in shards[k]]}

        with ThreadPoolExecutor(len(use)) as ex:
            results = list(ex.map(_one, range(len(use))))
        _lips.last = results
        return {r["id"]: (r["out"] if r["ok"] else None) for res in results for r in res["results"]}

    _lips.full_video = True
    return _lips


def _voice_round(states: list[State], tts: TTSBackend, work: Path, rest_lufs: float,
                 s: Settings, log: list) -> None:
    items = []
    for st in states:
        st.voice_rounds += 1
        base = st.voice_rounds * 100
        items.append({"id": st.name.key,
                      "text": s.greeting_template.format(name=st.name.spoken) + s.carrier_suffix,
                      "seeds": [base + i for i in range(1, s.takes_per_round + 1)]})
    _voice_round.calls = getattr(_voice_round, "calls", 0) + 1
    rdir = work / f"tts_call{_voice_round.calls}"
    t0 = time.time()
    takes = tts(items, rdir)
    log.append({"stage": "tts", "n_names": len(items), "seconds": round(time.time() - t0, 1)})
    by_key = {st.name.key: st for st in states}
    for t in takes:
        st = by_key.get(t["id"])
        if st is None:
            continue
        y = A.load(t["wav"])
        if t.get("words"):
            ok, score, end, nxt = names.locate(t["words"], st.name, s.name_match_min)
            if not ok or end is None:
                continue
            y = A.cut_after(y, end, t_next=nxt)  # keep "Hi <name>," only: cut in the pause before "it"
        else:
            ok, score = names.heard_ok(t.get("transcript") or "", st.name, s.name_match_min)
            if not ok:
                continue
        try:
            fitted, info = A.fit_greeting(y, s)
        except errors.GreetingError:
            st.heard_but_long = True
            continue
        fitted = A.match_loudness(fitted, rest_lufs)
        p = Path(t["wav"]).with_name(Path(t["wav"]).stem + "_fit.wav")
        A.save(p, fitted)
        st.pool.append(Take(str(p), score, info["speech_s"], info["stretch"]))
    for st in states:
        # best first: clearly heard, no stretching, speech length near the middle of the window
        st.pool.sort(key=lambda k: (-k.name_score, k.stretch, abs(k.speech_s - 1.8)))


def process(raw_names: list[str], presenter_dir: str | Path, out_dir: str | Path,
            tts: TTSBackend, lips: LipBackend, pronunciations: dict | None = None,
            s: Settings = SETTINGS) -> tuple[list[dict], list[dict]]:
    """Returns (records, stage_log)."""
    pdir, out = Path(presenter_dir), Path(out_dir)
    meta = json.loads((pdir / "meta.json").read_text())
    videos = out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []
    records: list[dict] = []
    states: dict[str, State] = {}
    t_start = time.time()

    # 1. names (refused before any GPU time)
    for row, raw in enumerate(raw_names):
        try:
            n = names.parse(raw, pronunciations)
        except errors.GreetingError as e:
            records.append({"row": row, "key": None, "status": "failed", "code": e.code})
            continue
        if (videos / f"{n.key}.mp4").exists():
            records.append({"row": row, "key": n.key, "status": "cached", "code": None})
            continue
        if n.key in states:                       # duplicate within this batch
            records.append({"row": row, "key": n.key, "status": "duplicate", "code": None})
            continue
        states[n.key] = State(n, row)

    # 2. voice: rounds of best-of-N takes until each name has a usable take
    pending = list(states.values())
    while pending:
        need = [st for st in pending if not st.pool and st.voice_rounds < s.max_voice_rounds]
        if not need:
            break
        _voice_round(need, tts, work, meta["rest_lufs"], s, log)
        pending = [st for st in pending if not st.pool]
    for st in states.values():
        if not st.pool:
            st.done = True
            st.last_code = errors.GREETING_TOO_LONG if st.heard_but_long else errors.NAME_NOT_CLEAR

    # 3. lips + checks, with retries
    for attempt in range(1, s.max_lip_attempts + 1):
        active = [st for st in states.values() if not st.done]
        if not active:
            break
        # make sure every active name has a fresh take for this attempt if possible
        refill = [st for st in active if not st.pool and st.voice_rounds < s.max_voice_rounds]
        if refill:
            _voice_round(refill, tts, work, meta["rest_lufs"], s, log)
        tasks, chosen = [], {}
        for st in active:
            if st.pool:
                chosen[st.name.key] = st.pool.pop(0)
            elif st.metrics.get("_last_take"):
                chosen[st.name.key] = st.metrics["_last_take"]     # reuse best take with new params
            else:
                st.done, st.last_code = True, st.last_code or errors.NAME_NOT_CLEAR
                continue
            st.metrics["_last_take"] = chosen[st.name.key]
            tasks.append({"id": st.name.key, "audio": chosen[st.name.key].wav})
        if not tasks:
            break
        t0 = time.time()
        produced = lips(tasks, attempt)
        log.append({"stage": f"lips_a{attempt}", "n_names": len(tasks), "seconds": round(time.time() - t0, 1)})

        t0 = time.time()
        for task in tasks:
            st = states[task["id"]]
            st.lip_attempts = attempt
            mp4 = produced.get(task["id"])
            if not mp4:
                st.last_code = errors.LIP_MODEL_FAIL
                continue
            cand = work / "final" / f"{task['id']}_a{attempt}.mp4"
            full = getattr(lips, "full_video", False)
            try:
                if full:                                   # whole video already made (Ditto mode)
                    cand.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(mp4, cand)
                else:                                      # splice the redrawn greeting onto the rest
                    assemble(read_frames(mp4), task["audio"], pdir, cand, s)
                res = run_checks(cand, task["audio"], pdir, meta, s, check_join=not full)
            except Exception as e:                     # treat any assembly error as a model failure
                st.last_code, st.metrics["error"] = errors.LIP_MODEL_FAIL, str(e)[:300]
                continue
            st.metrics.update(res.metrics)
            if res.ok:
                shutil.move(str(cand), videos / f"{task['id']}.mp4")
                st.done, st.last_code = True, None
            else:
                st.last_code = res.code
        log.append({"stage": f"checks_a{attempt}", "n_names": len(tasks), "seconds": round(time.time() - t0, 1)})

    for st in states.values():
        ok = (videos / f"{st.name.key}.mp4").exists()
        m = {k: v for k, v in st.metrics.items() if not k.startswith("_")}
        take = st.metrics.get("_last_take")
        if take:
            m.update(name_score=take.name_score, speech_s=take.speech_s, stretch=take.stretch)
        records.append({"row": st.row, "key": st.name.key, "status": "ok" if ok else "failed",
                        "code": None if ok else (st.last_code or errors.LIP_MODEL_FAIL),
                        "voice_rounds": st.voice_rounds, "lip_attempts": st.lip_attempts, **m})
    records.sort(key=lambda r: r["row"])
    log.append({"stage": "total", "n_names": len(raw_names), "seconds": round(time.time() - t_start, 1)})
    return records, log


def summarize(records: list[dict]) -> dict:
    from collections import Counter

    counted = [r for r in records if r["status"] in ("ok", "failed")]
    ok = sum(r["status"] == "ok" for r in counted)
    return {"requests": len(counted), "ok": ok,
            "success_rate": round(ok / len(counted), 4) if counted else None,
            "failures_by_code": dict(Counter(r["code"] for r in counted if r["status"] == "failed")),
            "cached": sum(r["status"] == "cached" for r in records),
            "duplicates": sum(r["status"] == "duplicate" for r in records)}
