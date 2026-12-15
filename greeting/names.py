"""Turn a raw name field into (display name, spoken name)."""
from __future__ import annotations

import csv
import hashlib
import hmac
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import errors

TITLES = {
    "mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "madam", "shri", "sri",
    "smt", "kumari", "km", "er", "adv", "ca", "capt", "col", "maj", "lt", "rev",
}

# Rough speaking-rate guard used *before* any GPU time is spent.
# ~13 characters per second is a fast but natural rate for a single name.
MAX_SPOKEN_CHARS = 24


@dataclass(frozen=True)
class Name:
    display: str   # what appears on screen / in logs never (we log only the hash)
    spoken: str    # what the TTS is asked to say
    key: str       # stable, non-reversible id for cache + logs


def load_pronunciations(path: str | Path | None) -> dict[str, str]:
    """CSV with columns name,spoken (case-insensitive match on name)."""
    if not path or not Path(path).exists():
        return {}
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = (row.get("name") or "").strip()
            s = (row.get("spoken") or "").strip()
            if n and s:
                out[n.casefold()] = s
    return out


def first_name(raw: str) -> str:
    """First word of the name field with titles removed."""
    if raw is None:
        raw = ""
    text = unicodedata.normalize("NFC", str(raw)).strip()
    # split on whitespace and commas; keep hyphens/apostrophes inside names
    words = [w for w in re.split(r"[\s,]+", text) if w]
    for w in words:
        bare = w.strip(".").casefold()
        if bare in TITLES:
            continue
        cleaned = re.sub(r"[^\w'\-]", "", w, flags=re.UNICODE).strip("-'")
        if cleaned:
            return cleaned[:1].upper() + cleaned[1:]
    raise errors.GreetingError(errors.NAME_EMPTY)


def name_key(display: str) -> str:
    """HMAC of the name so caches/logs never hold the name itself.

    Set AP_NAME_SALT to a secret (Kaggle Secret) to make keys non-guessable.
    """
    salt = os.environ.get("AP_NAME_SALT", "poc-default-salt").encode()
    return hmac.new(salt, display.casefold().encode("utf-8"), hashlib.sha256).hexdigest()[:20]


def parse(raw: str, pronunciations: dict[str, str] | None = None) -> Name:
    display = first_name(raw)
    spoken = (pronunciations or {}).get(display.casefold(), display)
    if len(spoken.replace("-", "")) > MAX_SPOKEN_CHARS:
        raise errors.GreetingError(errors.NAME_TOO_LONG)
    return Name(display=display, spoken=spoken, key=name_key(display))


_PHON = [("ph", "f"), ("sh", "s"), ("kh", "k"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("gh", "g"),
         ("ch", "c"), ("ck", "c"), ("q", "c"), ("k", "c"), ("x", "cs"), ("w", "v"), ("z", "s"), ("y", "i"),
         ("oo", "u"), ("ou", "u"), ("ee", "i"), ("ea", "i"), ("aa", "a"), ("h", "")]


def phonetic(text: str) -> str:
    """Rough sound-alike key: 'Rootuja' == 'Rutuja', 'Katazena' ~ 'Katarzyna', 'Kavya' ~ 'Cavia'."""
    t = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode())
    for a, b in _PHON:
        t = t.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", t)           # collapse doubled letters


def _targets(name: Name) -> set[str]:
    return {phonetic(name.display), phonetic(name.spoken)} - {""}


def heard_ok(transcript: str, name: Name, min_score: int = 80) -> tuple[bool, int]:
    """Did the ASR transcript contain the name (compared by sound, not spelling)?"""
    from rapidfuzz import fuzz

    words = [w for w in re.split(r"[^\w']+", transcript.casefold()) if w]
    cands = {phonetic("".join(words[i:j])) for i in range(len(words)) for j in range(i + 1, min(len(words), i + 3) + 1)}
    best = 0
    for target in _targets(name):
        for c in cands:
            if c:
                best = max(best, int(fuzz.ratio(target, c)))
    return best >= min_score, best


def locate(words: list[dict], name: Name, min_score: int = 80) -> tuple[bool, int, float | None, float | None]:
    """Find the name in ASR word timings [{'text','start','end'}].

    Returns (found, score, end_time_of_name, start_time_of_next_word). The name must start at word 1 or 2,
    right after the greeting, so takes like "Next slide, <name>" are rejected.
    """
    from rapidfuzz import fuzz

    ws = [w for w in words[:5] if w.get("text") and w.get("end") is not None]
    best, best_end, best_next = 0, None, None
    for i in range(min(2, len(ws))):          # name must start as word 1 or 2 ("Hi <name>")
        for j in range(i + 1, min(len(ws), i + 3) + 1):
            c = phonetic("".join(w["text"] for w in ws[i:j]))
            if not c:
                continue
            for target in _targets(name):
                sc = int(fuzz.ratio(target, c))
                if sc > best:
                    best, best_end = sc, float(ws[j - 1]["end"])
                    best_next = float(ws[j]["start"]) if j < len(ws) and ws[j].get("start") is not None else None
    return best >= min_score, best, best_end, best_next
