"""Phase 3/4: make name videos for a list of names and record the results.

    python scripts/run_names.py --names data/test_names.csv --voice-ref inputs/voice.wav --limit 200
    python scripts/run_names.py --names data/test_names.csv --voice-ref inputs/voice.wav --single 10

--single N additionally times N names one at a time (latency as with "GPU kept on").
Outputs in $AP_OUT/names/<run>/: videos/<key>.mp4, records.csv, summary.json, stage_log.json.
A separate key_map.csv (row -> name -> key) is written ONLY for the PoC reviewers;
delete it after review. The pipeline itself never logs names.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from greeting import names as N  # noqa: E402
from greeting.config import PATHS, SETTINGS  # noqa: E402
from greeting.netmon import NetMonitor, is_public  # noqa: E402
from greeting.pipeline import default_ditto_full, default_lips, default_tts, process, summarize  # noqa: E402
from greeting.weights import paths as wpaths  # noqa: E402


def read_names(path: str, limit: int | None) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r["name"] for r in csv.DictReader(f) if r.get("name")]
    return rows[:limit] if limit else rows


def find_presenter_image(presenter_dir: str) -> str:
    """The photo the presenter video was made from: <stem>.png/.jpg from the source video name."""
    import glob

    meta = json.loads((Path(presenter_dir) / "meta.json").read_text())
    stem = Path(meta.get("source_video", "p1.mp4")).stem
    for pat in (f"/kaggle/input/**/{stem}.png", f"/kaggle/input/**/{stem}.jpg", f"**/{stem}.png"):
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    raise SystemExit(f"presenter photo {stem}.png not found; pass --image /path/to/{stem}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--voice-ref", required=True)
    ap.add_argument("--presenter", default=str(PATHS.presenter / "selected"))
    ap.add_argument("--pron", default=str(PATHS.repo / "data" / "pronunciations.csv"))
    ap.add_argument("--run", default=time.strftime("run_%Y%m%d_%H%M"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--single", type=int, default=0, help="also time N names one at a time")
    ap.add_argument("--lip-gpu", type=int, default=0)
    ap.add_argument("--tts-gpu", type=int, default=1)
    ap.add_argument("--mode", choices=["musetalk", "ditto"], default="musetalk",
                    help="musetalk: redraw lips on the 2.8 s greeting slot and splice; "
                         "ditto: Ditto makes the whole video per name (no splice)")
    ap.add_argument("--ditto-gpus", default="0,1", help="GPUs to split Ditto work across (ditto mode)")
    ap.add_argument("--image", help="presenter photo for --mode ditto (default: found from the presenter video name)")
    a = ap.parse_args()

    out = PATHS.names / a.run
    out.mkdir(parents=True, exist_ok=True)
    raw = read_names(a.names, a.limit)
    pron = N.load_pronunciations(a.pron)
    w = wpaths() | {"tts_gpu": a.tts_gpu}
    tts = default_tts(a.voice_ref, w)
    if a.mode == "ditto":
        image = a.image or find_presenter_image(a.presenter)
        print("presenter image:", image)
        make_lips = lambda d: default_ditto_full(a.presenter, image, str(d / "work" / "ditto"), w, gpu=a.lip_gpu,
                                                     gpus=[int(g) for g in a.ditto_gpus.split(",")])  # noqa: E731
    else:
        make_lips = lambda d: default_lips(a.presenter, str(d / "work" / "musetalk"), gpu=a.lip_gpu)  # noqa: E731
    lips = make_lips(out)

    with NetMonitor() as net:
        records, log = process(raw, a.presenter, out, tts, lips, pron, SETTINGS)

    single = []
    if a.single:
        # latency per request: fresh names, one per call, models re-loaded each call
        # (upper bound; a kept-loaded server would be faster)
        for i, nm in enumerate(raw[: a.single]):
            sub = out / "single" / f"n{i}"
            t0 = time.time()
            recs, _ = process([nm], a.presenter, sub, tts, make_lips(sub), pron, SETTINGS)
            single.append({"i": i, "seconds": round(time.time() - t0, 1), "status": recs[0]["status"],
                           "code": recs[0]["code"]})

    fields = sorted({k for r in records for k in r}, key=lambda k: (k not in ("row", "key", "status", "code"), k))
    with open(out / "records.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(records)
    with open(out / "key_map.csv", "w", newline="") as f:      # reviewers only; delete after review
        wr = csv.writer(f)
        wr.writerow(["row", "name", "key"])
        for r in records:
            wr.writerow([r["row"], raw[r["row"]], r.get("key")])

    summ = summarize(records)
    total = next((x["seconds"] for x in log if x["stage"] == "total"), None)
    summ.update(batch_seconds=total,
                seconds_per_name_in_batch=round(total / max(1, summ["requests"]), 1) if total else None,
                single_runs=single,
                outbound_public_during_run=[r for r in net.new_remote if is_public(r)],
                outbound_private_count=sum(not is_public(r) for r in net.new_remote))
    if single:
        secs = sorted(s["seconds"] for s in single)
        summ["single_p50_s"] = secs[len(secs) // 2]
        summ["single_p95_s"] = secs[min(len(secs) - 1, int(round(0.95 * (len(secs) - 1))))]
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    (out / "stage_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
