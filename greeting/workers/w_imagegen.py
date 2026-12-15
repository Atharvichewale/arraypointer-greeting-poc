"""SDXL portrait generator for synthetic presenters. Runs inside the `imagegen` venv.

Job JSON:
{"model_dir": ".../sdxl-base", "vae_dir": ".../sdxl-vae-fp16-fix", "out_dir": "...",
 "steps": 30, "guidance": 6.0, "size": 1024, "negative": "...",
 "items": [{"id": "p1", "prompt": "...", "seeds": [1, 2, 3, 4]}]}
Result: {"images": [{"id", "seed", "path", "seconds"}]}
"""
import json
import sys
import time
from pathlib import Path

import torch


def main(job_path, result_path):
    job = json.loads(Path(job_path).read_text())
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained(job["vae_dir"], torch_dtype=dtype)   # fp16-safe VAE (no black images)
    pipe = StableDiffusionXLPipeline.from_pretrained(job["model_dir"], vae=vae, torch_dtype=dtype,
                                                     use_safetensors=True,
                                                     variant="fp16" if dev == "cuda" else None)
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    size = int(job.get("size", 1024))
    imgs = []
    for it in job["items"]:
        for seed in it["seeds"]:
            t0 = time.time()
            g = torch.Generator(device=dev).manual_seed(int(seed))
            img = pipe(prompt=it["prompt"], negative_prompt=job.get("negative", ""),
                       num_inference_steps=int(job.get("steps", 30)),
                       guidance_scale=float(job.get("guidance", 6.0)),
                       width=size, height=size, generator=g).images[0]
            p = out / f"{it['id']}_seed{seed}.png"
            img.save(p)
            imgs.append({"id": it["id"], "seed": seed, "path": str(p), "seconds": round(time.time() - t0, 1)})
            print(f"{p.name} {imgs[-1]['seconds']}s", flush=True)
    Path(result_path).write_text(json.dumps({"images": imgs}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
