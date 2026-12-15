"""Phase 2: turn one presenter image + script into the presenter video (once per presenter).

    python scripts/presenter.py voice   --script data/script.txt --voice-ref inputs/voice.wav
    python scripts/presenter.py video   --model ditto --images inputs/p1.png inputs/p2.png inputs/p3.png
    python scripts/presenter.py metrics --images inputs/p1.png inputs/p2.png inputs/p3.png
    python scripts/presenter.py split   --video out/presenter/ditto/p1.mp4

The script audio is built as: generic greeting ("Hi there,") fitted into the
fixed greeting slot (2.8 s), then the rest of the script. Because the slot length
is fixed, the split point is known exactly and no silence detection is needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from greeting import audio as A  # noqa: E402
from greeting.checks import lipsync_score  # noqa: E402
from greeting.config import PATHS, SETTINGS  # noqa: E402
from greeting.runner import run_worker  # noqa: E402
from greeting.video import probe, read_frames, split_presenter  # noqa: E402
from greeting.weights import paths as wpaths  # noqa: E402

P = PATHS.presenter


def cmd_voice(a):
    w = wpaths()
    text = Path(a.script).read_text().strip()
    job = {"voice_ref": a.voice_ref, "chatterbox_dir": w["chatterbox"], "asr_model": w["whisper"],
           "out_dir": str(P / "voice"), "transcribe": False, "long_text": True, "pause_s": 0.3,
           "items": [{"id": "greeting", "text": SETTINGS.generic_greeting, "seeds": [7]},
                     {"id": "script", "text": text, "seeds": [7]}]}
    res = run_worker("tts", "w_tts", job, P / "voice", gpu=a.gpu)
    takes = {t["id"]: t["wav"] for t in res["takes"]}
    greet, _ = A.fit_greeting(A.load(takes["greeting"]))
    rest = A.trim(A.load(takes["script"]))
    greet = A.match_loudness(greet, A.loudness(rest[: 10 * A.SR]))
    full = np.concatenate([greet, rest])
    out = A.save(P / "script.wav", full)
    print(f"script audio: {out}  ({A.duration(full):.1f}s; greeting slot {SETTINGS.intro_s}s)")
    print(f"tts run: {res['_run']}")


def cmd_video(a):
    w = wpaths()
    audio = a.audio or str(P / "script.wav")
    items = [{"id": Path(i).stem, "image": str(Path(i).resolve()), "audio": audio,
              "out": str(P / a.model / f"{Path(i).stem}.mp4")} for i in a.images]
    if a.model == "ditto":
        job = {"data_root": w["ditto_root"], "cfg_pkl": w["ditto_cfg"], "items": items}
        res = run_worker("ditto", "w_ditto", job, P / "ditto" / "job", gpu=a.gpu,
                         cwd=PATHS.repos / "ditto-talkinghead")
    elif a.model == "echomimic":
        job = {"weights": {"model_name": w["emv3_model"], "transformer_path": w["emv3_transformer"],
                           "wav2vec_model_dir": w["emv3_wav2vec"]},
               "sample_size": [a.size, a.size], "partial_video_length": a.chunk, "steps": a.steps,
               "items": items}
        res = run_worker("echomimic", "w_echomimic", job, P / "echomimic" / "job", gpu=a.gpu,
                         cwd=PATHS.repos / "echomimic_v3", timeout=a.timeout)
    else:
        raise SystemExit("model must be ditto or echomimic")
    for r in res["results"]:
        r["peak_gpu_mib_nvsmi"] = res["_run"]["peak_gpu_mib"]
    (P / a.model / "runs.json").write_text(json.dumps(res, indent=2))
    for r in res["results"]:
        print(f"{r['id']}: ok={r['ok']} {r['seconds']}s torch_peak={r['torch_peak_mib']}MiB"
              + (f"\n{r['error']}" if r["error"] else ""))
    print(f"nvidia-smi peak for the batch: {res['_run']['peak_gpu_mib']} MiB")


def cmd_metrics(a):
    rows, id_items = [], []
    script = A.load(P / "script.wav")
    for model in ("ditto", "echomimic"):
        runs_p = P / model / "runs.json"
        runs = {r["id"]: r for r in json.loads(runs_p.read_text())["results"]} if runs_p.exists() else {}
        for img in a.images:
            vid = P / model / f"{Path(img).stem}.mp4"
            if not vid.exists():
                continue
            frames = read_frames(vid)
            pr = probe(vid)
            r = runs.get(Path(img).stem, {})
            rows.append({"model": model, "image": Path(img).stem, "frames": len(frames),
                         "seconds": r.get("seconds"), "torch_peak_mib": r.get("torch_peak_mib"),
                         "nvsmi_peak_mib": r.get("peak_gpu_mib_nvsmi"),
                         "lipsync_proxy": round(lipsync_score(frames, script, SETTINGS.fps), 3),
                         "av_drift_s": round(abs(pr.get("audio_duration", 0) - pr.get("video_duration", 0)), 3),
                         "resolution": f"{pr.get('width')}x{pr.get('height')}"})
            id_items.append({"id": f"{model}/{Path(img).stem}", "image": str(Path(img).resolve()),
                             "video": str(vid)})
    if not rows:
        raise SystemExit("No presenter videos found in out/presenter/ditto or out/presenter/echomimic. "
                         "Run the Ditto cell first and check that it printed ok=True.")
    if id_items:
        try:
            ident = run_worker("tts", "w_identity", {"items": id_items, "every": 25}, P / "identity", gpu=a.gpu)
            by = {r["id"]: r for r in ident["results"]}
        except RuntimeError as e:          # keep the other metrics even if this one fails
            print("WARNING: identity check failed; identity columns left empty.\n", str(e)[-1500:])
            by = {}
        for row in rows:
            r = by.get(f"{row['model']}/{row['image']}", {})
            row.update(identity_min=r.get("min_sim"), identity_mean=r.get("mean_sim"),
                       no_face_frames=r.get("no_face"))
    out = P / "presenter_metrics.csv"
    if rows:
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    for r in rows:
        print(r)
    print("->", out)


def cmd_split(a):
    dest = P / "selected"
    meta = split_presenter(a.video, dest)
    # calibrate the lip-sync check on the presenter's own greeting slot
    base = lipsync_score(read_frames(dest / "intro.mp4"), A.load(dest / "intro_original.wav"), SETTINGS.fps)
    meta["lipsync_baseline"] = round(base, 3)
    meta["lipsync_threshold"] = round(max(0.1, min(SETTINGS.lipsync_min_corr, 0.6 * base)), 3) if base > 0 \
        else SETTINGS.lipsync_min_corr
    meta["source_video"] = str(a.video)
    (dest / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("voice"); v.add_argument("--script", required=True); v.add_argument("--voice-ref", required=True)
    v.add_argument("--gpu", type=int, default=0)
    vi = sub.add_parser("video"); vi.add_argument("--model", required=True, choices=["ditto", "echomimic"])
    vi.add_argument("--images", nargs="+", required=True); vi.add_argument("--audio")
    vi.add_argument("--gpu", type=int, default=0); vi.add_argument("--size", type=int, default=512)
    vi.add_argument("--chunk", type=int, default=65); vi.add_argument("--steps", type=int, default=20)
    vi.add_argument("--timeout", type=float, default=3 * 3600)
    m = sub.add_parser("metrics"); m.add_argument("--images", nargs="+", required=True)
    m.add_argument("--gpu", type=int, default=0)
    s = sub.add_parser("split"); s.add_argument("--video", required=True)
    a = ap.parse_args()
    {"voice": cmd_voice, "video": cmd_video, "metrics": cmd_metrics, "split": cmd_split}[a.cmd](a)


if __name__ == "__main__":
    main()
