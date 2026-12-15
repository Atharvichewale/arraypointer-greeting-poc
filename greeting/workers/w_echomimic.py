"""EchoMimicV3 (preview) image-to-video worker. Runs inside the `echomimic` venv
with cwd = EchoMimicV3 repo. EXPERIMENTAL on a 16 GB T4.

Changes vs the repo's infer_preview.py, all done from outside (no repo edits):
  * fp16 instead of bf16 (T4 has no native bf16),
  * model CPU offload instead of `pipeline.to("cuda")` (the umT5-XXL text
    encoder alone does not fit next to the transformer in 16 GB),
  * smaller chunks (partial_video_length) and 512 px output,
  * our image/audio/prompt instead of the demo list.

Job JSON:
{"weights": {"model_name": ".../Wan2.1-Fun-V1.1-1.3B-InP",
             "transformer_path": ".../transformer/diffusion_pytorch_model.safetensors",
             "wav2vec_model_dir": ".../wav2vec2-base-960h"},
 "sample_size": [512, 512], "partial_video_length": 65, "steps": 20, "seed": 43,
 "items": [{"id": "img1", "image": "...png", "audio": "...wav", "out": "...mp4",
            "prompt": "A person is speaking to the camera."}]}
"""
import glob
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.getcwd())


def main(job_path, result_path):
    job = json.loads(Path(job_path).read_text())
    import torch
    import infer_preview as ip

    # route .to(device) through model CPU offload
    Pipe = ip.WanFunInpaintAudioPipeline
    _orig_to = Pipe.to

    def _offload_to(self, *a, **k):
        if torch.cuda.is_available():
            self.enable_model_cpu_offload()
            return self
        return _orig_to(self, *a, **k)

    Pipe.to = _offload_to

    results = []
    for item in job["items"]:
        base = Path(job_path).parent / f"emv3_{item['id']}"
        for sub in ("imgs", "audios", "prompts"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy(item["image"], base / "imgs" / f"{item['id']}.png")
        shutil.copy(item["audio"], base / "audios" / f"{item['id']}.wav")
        (base / "prompts" / f"{item['id']}.txt").write_text(item.get("prompt", "A person is speaking to the camera."))
        save_root = base / "out"

        W = job.get("weights", {})

        class Cfg(ip.Config):
            def __init__(self):
                super().__init__()
                self.model_name = W["model_name"]
                self.transformer_path = W["transformer_path"]
                self.wav2vec_model_dir = W["wav2vec_model_dir"]
                self.weight_dtype = torch.float16
                self.sample_size = list(job.get("sample_size", [512, 512]))
                self.partial_video_length = int(job.get("partial_video_length", 65))
                self.num_inference_steps = int(job.get("steps", 20))
                self.seed = int(job.get("seed", 43))
                self.enable_teacache = True
                self.base_dir = str(base) + "/"
                self.test_name_list = [item["id"]]
                self.save_path = str(save_root)

        ip.Config = Cfg
        t0 = time.time()
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ip.main()
            found = sorted(glob.glob(str(save_root / "*" / f"{item['id']}_audio.mp4")))
            ok = bool(found)
            if ok:
                Path(item["out"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(found[-1], item["out"])
            err = None if ok else "no output written"
        except Exception:
            ok, err = False, traceback.format_exc()[-2000:]
        results.append({
            "id": item["id"], "ok": ok, "error": err, "out": item["out"],
            "seconds": round(time.time() - t0, 1),
            "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
        })
    Path(result_path).write_text(json.dumps({"results": results}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
