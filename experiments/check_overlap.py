"""Plagiarism self-check: word n-gram overlap between the paper text and every source we read.

Flags any run of >= N identical words (default 7) shared with a background paper.
Usage: python experiments/check_overlap.py [N]
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def latex_to_text(t: str) -> str:
    t = re.sub(r"%.*", " ", t)
    t = re.sub(r"\\(cite|ref|label|input|includegraphics|bnq)\*?(\[[^\]]*\])?\{[^}]*\}(\{[^}]*\})?", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = re.sub(r"[{}$\\~^_&]", " ", t)
    return t


def words(t: str):
    return re.findall(r"[a-z0-9]+", t.lower())


paper = ""
for f in sorted((ROOT / "Publish_Paper" / "sections").glob("*.tex")):
    paper += latex_to_text(f.read_text()) + " "
pw = words(paper)
pg = {}
for i in range(len(pw) - N + 1):
    pg.setdefault(tuple(pw[i:i + N]), i)

sources = list((ROOT / "Background_Study").glob("*.md"))
worst = 0
for src in sources:
    sw = words(src.read_text(errors="ignore"))
    sg = {tuple(sw[i:i + N]) for i in range(len(sw) - N + 1)}
    hits = sorted({pg[g] for g in pg if g in sg})
    # merge consecutive hits into spans
    spans, start, prev = [], None, None
    for h in hits:
        if start is None:
            start = prev = h
        elif h == prev + 1:
            prev = h
        else:
            spans.append((start, prev + N))
            start = prev = h
    if start is not None:
        spans.append((start, prev + N))
    shared = sum(e - s for s, e in spans)
    worst = max(worst, shared)
    print(f"{src.name[:60]:60s} shared {N}+-word spans: {len(spans):2d}  words: {shared:4d}  ({100 * shared / len(pw):.1f}% of paper)")
    for s, e in spans:
        print("     >>", " ".join(pw[s:e]))
print(f"\npaper words: {len(pw)}; largest overlap with one source: {worst} words ({100 * worst / len(pw):.1f}%)")
