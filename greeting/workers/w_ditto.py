"""Ditto image-to-video worker. Runs inside the `ditto` venv with cwd = Ditto repo.

The models are loaded ONCE per job (StreamSDK.__init__) and reused for every item
(StreamSDK.setup/close start and stop the worker threads per video).

Job JSON:
{"data_root": ".../ditto_pytorch", "cfg_pkl": ".../v0.4_hubert_cfg_pytorch.pkl",
 "items": [{"id": "img1", "image": "...png", "audio": "...wav", "out": "...mp4", "seed": 1024}]}
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.getcwd())


def main(job_path, result_path):
    job = json.loads(Path(job_path).read_text())
    import torch
    from inference import run, seed_everything
    from stream_pipeline_offline import StreamSDK

    t_load = time.time()
    sdk = StreamSDK(job["cfg_pkl"], job["data_root"])
    load_s = round(time.time() - t_load, 1)

    results = []
    for item in job["items"]:
        Path(item["out"]).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            seed_everything(item.get("seed", 1024))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            run(sdk, item["audio"], item["image"], item["out"])
            ok = Path(item["out"]).exists()
            err = None if ok else "no output written"
        except Exception:
            ok, err = False, traceback.format_exc()[-2000:]
        results.append({
            "id": item["id"], "ok": ok, "error": err, "out": item["out"],
            "seconds": round(time.time() - t0, 1),
            "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
        })
        print(f"{item['id']}: ok={ok} {results[-1]['seconds']}s", flush=True)
    Path(result_path).write_text(json.dumps({"results": results, "model_load_s": load_s}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
