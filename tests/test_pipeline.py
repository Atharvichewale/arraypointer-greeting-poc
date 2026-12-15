"""End-to-end pipeline on a synthetic presenter with fake TTS / lip backends (CPU only)."""
import json

from greeting import errors, names
from greeting.config import Settings
from greeting.netmon import NetMonitor, established
from greeting.pipeline import process, summarize
from greeting.video import probe, read_frames
from tests.fakes import FakeLips, FakeTTS, make_presenter


def test_end_to_end(tmp_path):
    s = Settings()
    pdir = make_presenter(tmp_path, s)
    meta = json.loads((pdir / "meta.json").read_text())
    assert meta["intro_frames"] == 70

    tts = FakeTTS(mumble={"Zzyx"}, slow={"Slowpoke"})
    key = lambda n: names.parse(n).key  # noqa: E731
    lips = FakeLips(pdir, tmp_path / "lips", s, fail_first={key("Priya")})
    raw = ["Dr. Atharv Chewale", "Priya", "Zzyx", "Slowpoke", "", "atharv", "Mr Dr"]
    out = tmp_path / "run"
    with NetMonitor() as net:
        records, log = process(raw, pdir, out, tts, lips, {}, s)

    by_row = {r["row"]: r for r in records}
    assert by_row[0]["status"] == "ok", by_row[0]
    assert by_row[1]["status"] == "ok" and by_row[1]["lip_attempts"] == 2      # retried after a model failure
    assert by_row[2]["code"] == errors.NAME_NOT_CLEAR and by_row[2]["voice_rounds"] == s.max_voice_rounds
    assert by_row[3]["code"] == errors.GREETING_TOO_LONG
    assert by_row[4]["code"] == errors.NAME_EMPTY
    assert by_row[5]["status"] == "duplicate"
    assert by_row[6]["code"] == errors.NAME_EMPTY

    # delivered file: right length, no drift, join frame matches the original cut
    vid = out / "videos" / f"{key('Atharv')}.mp4"
    p = probe(vid)
    total = meta["total_frames"]
    assert abs(p["video_duration"] - total / s.fps) < 0.05
    assert abs(p["audio_duration"] - p["video_duration"]) < s.av_drift_max_s
    assert len(read_frames(vid)) == total
    assert by_row[0]["join_ssim"] >= by_row[0]["join_ssim_orig"] - s.join_ssim_drop_max
    assert by_row[0]["loudness_diff_lu"] <= s.loudness_tol_lu

    # no name in any record or log
    blob = json.dumps(records) + json.dumps(log)
    for n in ["Atharv", "Priya", "Zzyx", "Slowpoke"]:
        assert n not in blob

    summ = summarize(records)
    assert summ["ok"] == 2 and summ["duplicates"] == 1
    assert summ["failures_by_code"][errors.NAME_EMPTY] == 2

    # second run: cached, no new TTS calls
    calls = tts.calls
    records2, _ = process(["Atharv"], pdir, out, tts, lips, {}, s)
    assert records2[0]["status"] == "cached" and tts.calls == calls
    assert isinstance(net.new_remote, list) and isinstance(established(), set)


def test_lipsync_check_catches_frozen_mouth(tmp_path):
    """If the lip model returns the original intro (mouth not following the name), the check fails."""
    from greeting.checks import lipsync_score
    from greeting import audio as A
    from tests.fakes import speechlike

    s = Settings()
    pdir = make_presenter(tmp_path, s)
    intro = read_frames(pdir / "intro.mp4")
    other = A.fit_greeting(speechlike(1.9, seed=99), s)[0]          # different rhythm from the intro
    matched = A.load(pdir / "intro_original.wav")
    assert lipsync_score(intro, matched) > 0.5
    assert lipsync_score(intro, other) < lipsync_score(intro, matched)


def test_composite_removes_whole_frame_colour_drift(tmp_path):
    """MuseTalk output is slightly darker everywhere; only the mouth area may come from it."""
    import numpy as np
    from greeting.video import composite_mouth
    from tests.fakes import MOUTH

    s = Settings()
    pdir = make_presenter(tmp_path, s)
    orig = read_frames(pdir / "intro.mp4")
    named = []
    for i, f in enumerate(orig):
        g = (f.astype(np.int16) - 4).clip(0, 255).astype(np.uint8)      # whole frame 4 levels darker
        x0, y0, x1, y1 = MOUTH
        g[y0:y1, x0:x1] = 30 if i % 4 < 2 else 200                       # mouth changes
        named.append(g)
    out = composite_mouth(named, orig)
    wall = [abs(float(o[:40].mean()) - float(b[:40].mean())) for o, b in zip(out, orig)]
    assert max(wall) < 0.5                                               # background = original
    x0, y0, x1, y1 = MOUTH
    assert abs(float(out[0][y0 + 5:y1 - 5, x0 + 5:x1 - 5].mean()) - float(orig[0][y0 + 5:y1 - 5, x0 + 5:x1 - 5].mean())) > 20


def test_full_video_mode_skips_splice_and_join(tmp_path):
    """Ditto mode: the backend returns the whole video; no splice and no join check."""
    from greeting.video import assemble

    s = Settings()
    pdir = make_presenter(tmp_path, s)
    inner = FakeLips(pdir, tmp_path / "lips", s)

    def full(tasks, attempt):
        out = {}
        for t, (k, mp4) in zip(tasks, inner(tasks, attempt).items()):
            dest = tmp_path / "full" / f"{k}_a{attempt}.mp4"
            out[k] = str(assemble(read_frames(mp4), t["audio"], pdir, dest, s))
        return out
    full.full_video = True

    records, _ = process(["Kavya", "Rutuja"], pdir, tmp_path / "run", FakeTTS(), full, {}, s)
    assert all(r["status"] == "ok" for r in records), records
    assert all("join_ssim" not in r for r in records)


def test_ditto_backend_splits_across_gpus(tmp_path, monkeypatch):
    import greeting.runner as R
    from greeting import audio as A
    from greeting.pipeline import default_ditto_full
    from tests.fakes import speechlike

    s = Settings()
    pdir = make_presenter(tmp_path, s)
    calls = []

    def fake_worker(env, worker, job, job_dir, gpu=0, cwd=None, timeout=None):
        calls.append((gpu, [it["id"] for it in job["items"]]))
        return {"results": [{"id": it["id"], "ok": gpu == 0 or it["id"] != "n3", "out": it["out"]}
                            for it in job["items"]]}

    monkeypatch.setattr(R, "run_worker", fake_worker)
    g = A.save(tmp_path / "g.wav", A.fit_greeting(speechlike(1.0), s)[0])
    lips = default_ditto_full(str(pdir), "p1.png", str(tmp_path / "d"), {"ditto_root": "r", "ditto_cfg": "c"},
                              gpus=[0, 1])
    out = lips([{"id": f"n{i}", "audio": str(g)} for i in range(5)], 1)
    assert sorted(c[0] for c in calls) == [0, 1]                      # both GPUs used
    assert sorted(sum((c[1] for c in calls), [])) == [f"n{i}" for i in range(5)]
    assert out["n3"] is None and out["n0"] is not None                  # failures map back per name
    assert lips.full_video
