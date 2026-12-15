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


def heard_ok(transcript: str, name: Name, min_score: int = 85) -> tuple[bool, int]:
    """Did the ASR transcript contain the name (or its respelling)?"""
    from rapidfuzz import fuzz

    t = re.sub(r"[^\w\s]", " ", transcript.casefold())
    words = t.split()
    targets = {name.display.casefold(), name.spoken.casefold().replace("-", ""),
               name.spoken.casefold().replace("-", " ")}
    best = 0
    for target in targets:
        n = max(1, len(target.split()))
        # compare against every window of n words, plus the whole transcript
        cands = [" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))]
        cands += ["".join(words[i:i + 2]) for i in range(max(0, len(words) - 1))]
        for c in cands:
            best = max(best, int(fuzz.ratio(target.replace(" ", ""), c.replace(" ", ""))))
    return best >= min_score, best
