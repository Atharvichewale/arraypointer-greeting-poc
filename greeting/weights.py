"""Where each model's weights live under PATHS.weights (see setup/fetch_weights.py)."""
from .config import PATHS


def paths() -> dict:
    W = PATHS.weights
    return {
        "chatterbox": str(W / "chatterbox"),
        "whisper": str(W / "whisper-small"),
        "ditto_root": str(W / "ditto" / "ditto_pytorch"),
        "ditto_cfg": str(W / "ditto" / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"),
        "emv3_model": str(W / "echomimic" / "Wan2.1-Fun-V1.1-1.3B-InP"),
        "emv3_transformer": str(W / "echomimic" / "emv3" / "transformer" / "diffusion_pytorch_model.safetensors"),
        "emv3_wav2vec": str(W / "echomimic" / "wav2vec2-base-960h"),
    }
