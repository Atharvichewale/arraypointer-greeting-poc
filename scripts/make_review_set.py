"""Build blind-review packs.

    # Test 1: presenter videos vs today's fal.ai video, sources hidden
    python scripts/make_review_set.py presenter --videos out/presenter/ditto/*.mp4 out/presenter/echomimic/*.mp4 falai.mp4

    # Test 4: is the join noticed? (20 random finished name videos)
    python scripts/make_review_set.py join --run out/names/run_xxx --n 20

Writes review/<kind>/ with clips renamed to random ids, plus answer_key.csv
(keep the key away from reviewers) and form_questions.txt to paste into a form.
"""
from __future__ import annotations

import argparse
import csv
import random
import secrets
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from greeting.config import PATHS  # noqa: E402


def pack(files: list[Path], kind: str, questions: list[str]) -> Path:
    d = PATHS.out / "review" / kind
    d.mkdir(parents=True, exist_ok=True)
    random.shuffle(files)
    with open(d / "answer_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "source"])
        for p in files:
            cid = "clip_" + secrets.token_hex(3)
            shutil.copy(p, d / f"{cid}.mp4")
            w.writerow([cid, str(p)])
    (d / "form_questions.txt").write_text("\n".join(questions) + "\n")
    print("review pack ->", d)
    return d


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("presenter"); p.add_argument("--videos", nargs="+", required=True)
    j = sub.add_parser("join"); j.add_argument("--run", required=True); j.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.kind == "presenter":
        pack([Path(v) for v in a.videos], "presenter", [
            "For each clip, rate 1-5: How natural does the presenter look? (lips, eyes, teeth, head motion)",
            "For each clip: Did the face change or drift at any point? (yes/no + time)",
            "For each clip: Compared with a normal company greeting video, is it worse / same / better?",
        ])
    else:
        vids = sorted((Path(a.run) / "videos").glob("*.mp4"))
        pack(random.sample(vids, min(a.n, len(vids))), "join", [
            "Watch each clip once. Did you notice an edit, jump or glitch anywhere? (yes/no)",
            "If yes: roughly when (seconds)?",
            "Was the first name said correctly? (yes/no)",
        ])


if __name__ == "__main__":
    main()
