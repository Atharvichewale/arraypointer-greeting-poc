# ArrayPointer Greeting Videos – PoC (Kaggle)

From one presenter image and one fixed script, this makes a talking-presenter video once. Then, for each request, it redraws the presenter's lips so the video says that person's first name. Everything runs on open-source models on Kaggle's free **GPU T4 x2**.

```
ONCE PER PRESENTER (notebook 01)                EVERY NAME (notebook 02)
image + script ─► Chatterbox voice ─► Ditto      name ─► Chatterbox "Hi <name>," (best of 3)
                  (or EchoMimicV3) ─► video       ─► Whisper: name heard? ─► fit 1.2–2.5 s
                  ─► split: 2.8 s greeting slot   ─► MuseTalk 1.5 redraws the mouth on the slot
                     + unchanged rest             ─► checks (lip-sync, join, loudness, A/V drift)
                                                  ─► join with the rest ─► deliver, or retry ≤3 ─► error code
```

## Run it on Kaggle

1. **Notebook 00** (`notebooks/00_make_inputs.ipynb`): makes the inputs for you. SDXL generates 3 synthetic presenter faces and Chatterbox's built-in synthetic voice produces `voice.wav`. Import it into Kaggle (File → Import Notebook → GitHub), set *GPU T4 x2* and Internet *On*, run it, then choose *Save Version*.
   *(Or skip it and upload your own private Dataset `ap-inputs` with `p1.png`, `p2.png`, `p3.png` and `voice.wav`.)*
2. **Notebook 01** (`notebooks/01_presenter_video.ipynb`): set *GPU T4 x2* and Internet *On*, attach notebook 00's output (Add Input → Your Work), then run it. When you're done, choose *Save Version*.
3. **Notebook 02** (`02_name_videos.ipynb`): attach notebook 00's and notebook 01's outputs. Run the 5-name smoke test, then the 200-name run (use *Save & Run All* so it runs in the background).
4. **Notebook 03** (`03_review_and_report.ipynb`, CPU only): builds the blind-review packs and `poc_report.csv`.

Each notebook starts by cloning this repo and running `setup/install.sh`, which creates one venv per model under `/tmp/ap/envs`. Expect about 10–15 minutes on a fresh session.

## Layout

| Path | What |
|---|---|
| `greeting/names.py` | first name, title removal, pronunciation list, keyed hash (names are never logged) |
| `greeting/audio.py` | trim, fit into the greeting slot (≤8 % speed-up), loudness matching |
| `greeting/video.py` | split presenter video, cross-fade back at the cut, assemble final mp4 |
| `greeting/checks.py` | lip-sync proxy, join SSIM vs. original cut, loudness ±2 LU, A/V drift < 40 ms |
| `greeting/pipeline.py` | batch pipeline with voice rounds, lip retries, error codes, cache |
| `greeting/lipsync.py` | MuseTalk 1.5 driver (one model load per batch) |
| `greeting/workers/` | scripts that run inside the model venvs (Chatterbox+Whisper, Ditto, EchoMimicV3, identity) |
| `greeting/netmon.py` | records new outbound connections during a run (PoC question 7) |
| `scripts/make_inputs.py` | synthetic presenter faces (SDXL) + synthetic voice sample |
| `scripts/presenter.py` | `voice` → `video` → `metrics` → `split` |
| `scripts/run_names.py` | name batch + single-name latency + summary |
| `scripts/make_review_set.py` | blind-review folders with hidden answer keys |
| `setup/install.sh`, `setup/fetch_weights.py` | venvs (pinned commits) and weights |
| `data/` | 200 test names (Indian + international), pronunciation list, sample script |
| `tests/` | CPU tests with a synthetic presenter and fake models: `pytest -q` |

## Error codes
`name_empty`, `name_too_long` (refused before GPU), `name_not_clear`, `greeting_too_long`, `lipsync_fail`, `join_fail`, `loudness_fail`, `av_drift_fail`, `lip_model_fail`.

## Known limits of this PoC
- **Speed on Kaggle.** The T4 is slower than the L4 in the cost plan, so treat Kaggle timings as an upper bound. `--single` latency also reloads models on every call, which a kept-loaded server wouldn't.
- **The lip-sync check is a proxy.** It correlates how dark the mouth area is with speech energy. Its threshold is calibrated on the presenter's own greeting slot when the video is split. For the final report, also score SyncNet (LSE-C/LSE-D).
- **MuseTalk 1.5 always gives the same output for the same input.** So a retry uses the next-best voice take plus different blending settings rather than a new random seed.
- **EchoMimicV3 on a 16 GB T4 is experimental.** It runs in fp16 with CPU offload and small chunks.
- **Privacy.** Kaggle is a shared cloud. Use only synthetic presenters and test names here, never real employee names.

## Licence watch (check before production)
- **Ditto**: the code is Apache-2.0. But its `ditto_pytorch/aux_models` include `det_10g.onnx` and `2d106det.onnx`, which are InsightFace detector/landmark models. These are non-commercial: the same issue that excluded LivePortrait in the concept. They would need replacing or licensing.
- **MuseTalk**: the code is MIT. Its pipeline also uses the DWPose, face-parsing, SD-VAE and Whisper weights, so check each one.
- **SDXL base 1.0** (CreativeML OpenRAIL++-M): commercial use is allowed, subject to the licence's use restrictions.
- **Chatterbox** (MIT) keeps its Perth audio watermark, which is left on. **EchoMimicV3** weights: check the model card.
