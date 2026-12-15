import numpy as np
import pytest

from greeting import audio as A
from greeting import errors, names
from greeting.config import Settings
from tests.fakes import speechlike


@pytest.mark.parametrize("raw,first", [
    ("Atharv Chewale", "Atharv"),
    ("Dr. Priya Sharma", "Priya"),
    ("  mr   kshitij ", "Kshitij"),
    ("Smt. Lakshmi", "Lakshmi"),
    ("Seo-yeon Kim", "Seo-yeon"),
    ("O'Brien, Sean", "O'Brien"),
])
def test_first_name(raw, first):
    assert names.first_name(raw) == first


def test_empty_and_titles_only():
    for raw in ["", "   ", "Dr. Mr.", None]:
        with pytest.raises(errors.GreetingError) as e:
            names.first_name(raw)
        assert e.value.code == errors.NAME_EMPTY


def test_pronunciation_and_key():
    pron = {"kshitij": "Kshi-tij"}
    n = names.parse("Mr Kshitij Rao", pron)
    assert (n.display, n.spoken) == ("Kshitij", "Kshi-tij")
    assert n.key == names.parse("kshitij", pron).key           # case-insensitive, stable
    assert "Kshitij" not in n.key and len(n.key) == 20


def test_too_long_refused_before_gpu():
    with pytest.raises(errors.GreetingError) as e:
        names.parse("Venkatanarasimharajuvaripeta")
    assert e.value.code == errors.NAME_TOO_LONG


def test_heard_ok():
    n = names.parse("Kshitij", {"kshitij": "Kshi-tij"})
    assert names.heard_ok("Hi Kshitij.", n)[0]
    assert names.heard_ok("Hi, Kshi tij!", n)[0]
    assert names.heard_ok("Hi Kshitig,", n)[0]          # small ASR spelling slip is fine
    assert not names.heard_ok("Hi there.", n)[0]


def test_fit_short_and_exact_length():
    s = Settings()
    y = np.pad(speechlike(1.0), (8000, 8000))
    out, info = A.fit_greeting(y, s)
    assert len(out) == int(round(s.intro_s * A.SR))
    assert info["stretch"] == 1.0 and info["short"]
    assert np.abs(out[-int(0.3 * A.SR):]).max() < 1e-6        # pause held to the end


def test_fit_stretches_up_to_8_percent():
    s = Settings()
    y = speechlike(2.6)                                       # 2.6 s > 2.5 s max -> ~4 % faster
    out, info = A.fit_greeting(y, s)
    assert 1.0 < info["stretch"] <= 1.08
    assert info["speech_s"] <= s.greeting_max_s + 0.01


def test_fit_too_long():
    with pytest.raises(errors.GreetingError) as e:
        A.fit_greeting(speechlike(3.2), Settings())
    assert e.value.code == errors.GREETING_TOO_LONG


def test_loudness_match():
    y = speechlike(2.0) * 0.1
    out = A.match_loudness(y, -20.0)
    assert abs(A.loudness(out) - (-20.0)) < 0.5


def test_sound_alike_matching():
    pron = {"rutuja": "Ru-tu-ja"}
    ok = [("Rutuja", "Hi, Rootuja!"), ("Katarzyna", "Hi Katazena!"), ("Lakshmanan", "Gilakshmanan.")]
    bad = [("Lakshmanan", "We'll see you in the next video."), ("Jiahui", "Good job!"), ("Kavya", "Hi, Gabyo!")]
    for n, t in ok:
        assert names.heard_ok(t, names.parse(n, pron))[0], (n, t)
    for n, t in bad:
        assert not names.heard_ok(t, names.parse(n, pron))[0], (n, t)


def test_locate_name_in_word_timings():
    n = names.parse("Rutuja", {"rutuja": "Ru-tu-ja"})
    w = lambda *xs: [{"text": t, "start": a, "end": b} for t, a, b in xs]  # noqa: E731
    found, score, end, nxt = names.locate(w(("Hi", 0.0, 0.3), ("Rootuja,", 0.32, 0.9), ("it", 1.1, 1.2)), n)
    assert found and end == 0.9 and nxt == 1.1
    assert not names.locate(w(("Next", 0, .3), ("slide,", .3, .6), ("Utuja.", .6, 1.0)), n)[0]


def test_cut_after_finds_the_pause():
    sr = A.SR
    # "name" with a short internal dip (stop consonant), then a 0.2 s pause, then the next word
    name = np.concatenate([speechlike(0.4), np.zeros(int(0.03 * sr), np.float32), speechlike(0.4, 5)])
    y = np.concatenate([name, np.zeros(int(0.2 * sr), np.float32), speechlike(1.0, 3)])
    name_end = len(name) / sr                     # 0.83 s
    # ASR says the name ends 0.15 s too early, next word starts at the right place
    out = A.cut_after(y, name_end - 0.15, t_next=name_end + 0.2)
    assert name_end <= len(out) / sr <= name_end + 0.2, len(out) / sr   # cut inside the pause
