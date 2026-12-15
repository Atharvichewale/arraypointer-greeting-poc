"""Download model weights into $AP_WEIGHTS (default $AP_ROOT/weights) and link
them where the model repos expect them.

    python setup/fetch_weights.py chatterbox whisper musetalk ditto
    python setup/fetch_weights.py echomimic        # ~20 GB, optional

To run later with Internet off, copy the weights folder into a private Kaggle
Dataset and set AP_WEIGHTS=/kaggle/input/<dataset>/weights before running.
"""
from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from greeting.config import PATHS  # noqa: E402

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

W = PATHS.weights


def chatterbox():
    d = W / "chatterbox"
    for f in ["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"]:
        hf_hub_download("ResembleAI/chatterbox", f, local_dir=d)


def whisper():
    snapshot_download("openai/whisper-small", local_dir=W / "whisper-small",
                      allow_patterns=["*.json", "*.txt", "model.safetensors", "*.model"])


def ditto():
    snapshot_download("digital-avatar/ditto-talkinghead", local_dir=W / "ditto",
                      allow_patterns=["ditto_cfg/*", "ditto_pytorch/**"])


def musetalk():
    m = W / "musetalk"
    snapshot_download("TMElyralab/MuseTalk", local_dir=m,
                      allow_patterns=["musetalkV15/musetalk.json", "musetalkV15/unet.pth"])
    snapshot_download("stabilityai/sd-vae-ft-mse", local_dir=m / "sd-vae",
                      allow_patterns=["config.json", "diffusion_pytorch_model.bin"])
    snapshot_download("openai/whisper-tiny", local_dir=m / "whisper",
                      allow_patterns=["config.json", "pytorch_model.bin", "preprocessor_config.json"])
    snapshot_download("yzd-v/DWPose", local_dir=m / "dwpose", allow_patterns=["dw-ll_ucoco_384.pth"])
    fp = m / "face-parse-bisent"
    fp.mkdir(parents=True, exist_ok=True)
    if not (fp / "79999_iter.pth").exists():
        subprocess.run([sys.executable, "-m", "gdown", "--id", "154JgKpzCPW82qINcVieuPH3fZ2e0P812",
                        "-O", str(fp / "79999_iter.pth")], check=False)
        if not (fp / "79999_iter.pth").exists():
            print("!! face-parse weight (79999_iter.pth) failed to download from Google Drive.\n"
                  "   Download it by hand from the MuseTalk README link and put it in", fp)
    if not (fp / "resnet18-5c106cde.pth").exists():
        urllib.request.urlretrieve("https://download.pytorch.org/models/resnet18-5c106cde.pth",
                                   fp / "resnet18-5c106cde.pth")
    link(m, PATHS.repos / "MuseTalk" / "models")


def sdxl():
    """SDXL base 1.0 (CreativeML OpenRAIL++-M) + fp16-safe VAE, for synthetic presenter faces."""
    snapshot_download("stabilityai/stable-diffusion-xl-base-1.0", local_dir=W / "sdxl-base",
                      allow_patterns=["model_index.json", "*/config.json", "*/*.txt", "*/*.json",
                                      "unet/diffusion_pytorch_model.fp16.safetensors",
                                      "text_encoder/model.fp16.safetensors",
                                      "text_encoder_2/model.fp16.safetensors",
                                      "vae/diffusion_pytorch_model.fp16.safetensors"])
    snapshot_download("madebyollin/sdxl-vae-fp16-fix", local_dir=W / "sdxl-vae-fp16-fix",
                      allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])


def echomimic():
    e = W / "echomimic"
    snapshot_download("alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP", local_dir=e / "Wan2.1-Fun-V1.1-1.3B-InP")
    snapshot_download("facebook/wav2vec2-base-960h", local_dir=e / "wav2vec2-base-960h",
                      allow_patterns=["*.json", "*.txt", "pytorch_model.bin", "model.safetensors"])
    snapshot_download("BadToBest/EchoMimicV3", local_dir=e / "emv3", allow_patterns=["transformer/*"])


def link(target: Path, at: Path):
    """Point a repo's hard-coded models folder at our weights folder."""
    if not at.parent.exists():
        print(f"(repo {at.parent} not cloned yet; run setup/install.sh first, then re-run this to link)")
        return
    if at.is_symlink() or at.exists():
        if at.is_symlink():
            at.unlink()
        else:
            print(f"{at} exists and is not a link; leaving it alone")
            return
    at.symlink_to(target, target_is_directory=True)
    print(f"linked {at} -> {target}")


JOBS = {"chatterbox": chatterbox, "whisper": whisper, "ditto": ditto,
        "musetalk": musetalk, "echomimic": echomimic, "sdxl": sdxl,
        # use when the weights come from an attached Kaggle Dataset (no download)
        "link": lambda: link(W / "musetalk", PATHS.repos / "MuseTalk" / "models")}

if __name__ == "__main__":
    wanted = sys.argv[1:] or ["chatterbox", "whisper", "musetalk", "ditto"]
    W.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        print(f"=== {name}")
        JOBS[name]()
    if os.environ.get("AP_WEIGHTS"):
        print("note: AP_WEIGHTS is set; weights went to", W)
    print("done ->", W)
