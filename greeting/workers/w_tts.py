"""Chatterbox TTS + Whisper ASR worker. Runs inside the `tts` venv.

Job JSON:
{
  "voice_ref": "/path/voice.wav",        # presenter voice sample (consented or synthetic)
  "chatterbox_dir": "/path or null",     # local weights; null = download from HF
  "asr_model": "/path/to/whisper or HF id",
  "out_dir": "/path",
  "items": [{"id": "abc", "text": "Hi Atharv,", "seeds": [1,2,3]}],
  "long_text": false,                    # true: split into sentences and join with pauses
  "pause_s": 0.25,
  "exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8,
  "transcribe": true
}
Result JSON: {"takes": [{"id","seed","wav","seconds","transcript"}], "sr": 24000}
"""
import json
import re
import sys
import time
from pathlib import Path

import torch
import torchaudio


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def main(job_path, result_path):
    job = json.loads(Path(job_path).read_text())
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    import perth

    if perth.PerthImplicitWatermarker is None:   # the watermark must stay on (PoC privacy rule)
        raise SystemExit("Perth watermarker unavailable: install 'setuptools<81' in the tts venv "
                         "(re-run: bash setup/install.sh tts)")
    from chatterbox.tts import ChatterboxTTS

    if job.get("chatterbox_dir"):
        model = ChatterboxTTS.from_local(job["chatterbox_dir"], device)
    else:
        model = ChatterboxTTS.from_pretrained(device=device)
    model.prepare_conditionals(job["voice_ref"], exaggeration=job.get("exaggeration", 0.5))
    sr = model.sr
    kw = dict(exaggeration=job.get("exaggeration", 0.5), cfg_weight=job.get("cfg_weight", 0.5),
              temperature=job.get("temperature", 0.8))

    takes = []
    for item in job["items"]:
        for seed in item["seeds"]:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            t0 = time.time()
            if job.get("long_text"):
                pause = torch.zeros(1, int(job.get("pause_s", 0.25) * sr))
                chunks = []
                for sent in split_sentences(item["text"]):
                    chunks += [model.generate(sent, **kw).cpu(), pause]
                wav = torch.cat(chunks[:-1], dim=1)
            else:
                wav = model.generate(item["text"], **kw).cpu()
            path = out_dir / f"{item['id']}_s{seed}.wav"
            torchaudio.save(str(path), wav, sr)
            takes.append({"id": item["id"], "seed": seed, "wav": str(path),
                          "seconds": round(time.time() - t0, 2), "transcript": None})

    if job.get("transcribe", True) and takes:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from transformers import pipeline

        asr = pipeline("automatic-speech-recognition", model=job["asr_model"],
                       device=0 if device == "cuda" else -1,
                       torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        words_mode = bool(job.get("word_timestamps"))
        for t in takes:
            kw = {"return_timestamps": "word"} if words_mode else {}
            r = asr(t["wav"], generate_kwargs={"language": "english", "task": "transcribe"}, **kw)
            t["transcript"] = r["text"].strip()
            if words_mode:
                t["words"] = [{"text": c["text"].strip(), "start": c["timestamp"][0], "end": c["timestamp"][1]}
                              for c in r.get("chunks", [])]

    Path(result_path).write_text(json.dumps({"takes": takes, "sr": sr}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
