#!/usr/bin/env bash
# Create one isolated venv per model, because their pinned versions clash.
#   bash setup/install.sh core tts musetalk ditto      # what the PoC needs
#   bash setup/install.sh echomimic                    # optional, heavy
# Venvs, model repos and weights go to $AP_ROOT (default /tmp/ap, the large
# local disk on Kaggle). Re-running is safe: finished envs are skipped.
set -euo pipefail

AP_ROOT="${AP_ROOT:-/tmp/ap}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENVS="$AP_ROOT/envs"; REPOS="$AP_ROOT/repos"
mkdir -p "$ENVS" "$REPOS"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300

command -v uv >/dev/null 2>&1 || pip install -q uv
command -v ffmpeg >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq ffmpeg)

# Pinned upstream commits (checked 2026-12-15)
MUSETALK_COMMIT=c7513c27150a86d8c11222a5058940269fd06196
DITTO_COMMIT=c3e47eee2e626500017a0556b470d6d4182f85e8
ECHOMIMIC_COMMIT=7e89489ca51c0d008fc1963ec6c03fc5bd0b9397

clone() {  # name url commit
  if [ ! -d "$REPOS/$1/.git" ]; then git clone -q "$2" "$REPOS/$1"; fi
  git -C "$REPOS/$1" checkout -q "$3"
}

mkvenv() {  # name python-version
  if [ -f "$ENVS/$1/.done" ]; then echo "[$1] already installed"; return 1; fi
  rm -rf "$ENVS/$1"; uv venv -q -p "$2" "$ENVS/$1"; return 0
}

pipi() { uv pip install -q -p "$ENVS/$ENV/bin/python" "$@"; }

# Packages added after the first release; installed into existing envs too (fast no-op if present)
extras() {
  case "$1" in
    tts)       echo '"setuptools<81" "opencv-python-headless<4.12" pillow requests' ;;
    ditto)     echo 'einops "setuptools<81"' ;;
    musetalk)  echo '"setuptools<81"' ;;
    echomimic) echo '"setuptools<81"' ;;
  esac
}
fix_existing() {
  local pk; pk="$(extras "$ENV")"
  if [ -n "$pk" ]; then echo "[$ENV] ensuring: $pk"; eval pipi $pk; fi
}

for ENV in "$@"; do
  echo "=== installing $ENV"
  case "$ENV" in
    core)
      mkvenv core 3.10 || continue
      pipi -r "$HERE/setup/requirements-core.txt"
      ;;
    tts)
      mkvenv tts 3.11 || { fix_existing; continue; }
      # setuptools<81 provides pkg_resources, needed by Chatterbox's Perth watermarker
      pipi "chatterbox-tts==0.1.7" "torchvision==0.21.0" "setuptools<81" "opencv-python-headless<4.12" pillow requests
      pipi --no-deps "facenet-pytorch==2.6.0"          # identity-drift metric (MIT)
      "$ENVS/tts/bin/python" -c "import perth; assert perth.PerthImplicitWatermarker is not None, 'Perth watermarker failed to import'"
      ;;
    ditto)
      clone ditto-talkinghead https://github.com/antgroup/ditto-talkinghead "$DITTO_COMMIT"
      mkvenv ditto 3.10 || { fix_existing; continue; }
      pipi torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
      pipi "numpy<2" librosa tqdm filetype imageio imageio-ffmpeg opencv-python-headless \
           scikit-image scipy cython "setuptools<81" colored einops "onnxruntime-gpu==1.20.2" "mediapipe==0.10.21"
      ;;
    musetalk)
      clone MuseTalk https://github.com/TMElyralab/MuseTalk "$MUSETALK_COMMIT"
      mkvenv musetalk 3.10 || { fix_existing; continue; }
      pipi torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
      pipi diffusers==0.30.2 accelerate==0.28.0 numpy==1.23.5 opencv-python-headless==4.9.0.80 \
           soundfile==0.12.1 transformers==4.39.2 huggingface_hub==0.30.2 librosa==0.11.0 \
           einops==0.8.1 omegaconf ffmpeg-python "imageio[ffmpeg]" requests gdown "setuptools<81"
      # MMLab: prebuilt mmcv for torch 2.0 / CUDA 11.8; mmpose/mmdet without the
      # unbuildable 'chumpy' dependency (not used at inference time).
      pipi mmengine==0.10.7
      pipi "mmcv==2.0.1" --find-links https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
      pipi --no-deps "mmdet==3.1.0" "mmpose==1.1.0"
      pipi json_tricks munkres "xtcocotools==1.14.3" pycocotools shapely terminaltables matplotlib scipy six
      ;;
    echomimic)
      clone echomimic_v3 https://github.com/antgroup/echomimic_v3 "$ECHOMIMIC_COMMIT"
      mkvenv echomimic 3.10 || { fix_existing; continue; }
      pipi torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
      # repo requirements minus gradio/tensorboard (not needed here)
      pipi Pillow einops safetensors timm tomesd torchdiffeq torchsde decord datasets "numpy<2" \
           scikit-image opencv-python-headless omegaconf SentencePiece albumentations \
           "imageio[ffmpeg]" "imageio[pyav]" beautifulsoup4 ftfy func_timeout onnxruntime \
           "accelerate>=0.25.0" "diffusers>=0.30.1,<0.33" "transformers>=4.46.2,<4.50" \
           "moviepy==2.2.1" librosa "setuptools<81"
      # face box for the IP mask (repo uses RetinaFace on TensorFlow; CPU build is enough)
      pipi "retina-face==0.0.17" "tensorflow-cpu==2.15.0"
      ;;
    *) echo "unknown env: $ENV (core|tts|ditto|musetalk|echomimic)"; exit 1 ;;
  esac
  touch "$ENVS/$ENV/.done"
  echo "[$ENV] done"
done
