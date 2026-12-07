"""Build clean, de-leaked, evidence-aware 2,000-sample v2 dataset + OOC image-text pairs."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import normalize_bengali  # noqa: E402

RAW_FAKE = ROOT / "data" / "raw" / "fake_raw.jsonl"
RAW_REAL = ROOT / "data" / "raw" / "real_raw.jsonl"
IMAGES_DIR = ROOT / "data" / "images"
PROCESSED_DIR = ROOT / "data" / "processed"

MAX_TEXT_CHARS = 450
MAX_EVIDENCE_CHARS = 600
MIN_TEXT_CHARS = 30
MIN_EVIDENCE_CHARS = 35

BRAND_PATTERNS = [
    r"রিউমর\s*স্ক্যানার(?:\s*টিম(?:ের)?)?(?:\s*অনুসন্ধানে)?",
    r"ফ্যাক্ট[ওও]য়াচ(?:\s*টিম(?:ের)?)?",
    r"ফ্যাক্টওয়াচ(?:\s*টিম(?:ের)?)?",
    r"ডিসমিসল্যাব(?:\s*টিম(?:ের)?)?",
    r"বুম\s*বিডি",
    r"প্রথম\s*আলো(?:\s*প্রতিবেদক)?",
    r"বিবিসি\s*বাংলা",
    r"ডেইলি\s*স্টার(?:\s*বাংলা)?",
    r"ঢাকা\s*পোস্ট(?:\s*প্রতিবেদক)?",
]

BOILERPLATE_PATTERNS = [
    r"বিস্তারিত.*$",
    r"আরও\s*প[ড়ড়]ুন.*$",
    r"ছবি\s*[:：]\s*(?:প্রথম\s*আলো|সংগৃহীত|ফাইল\s*ছবি|বিবিসি|ডেইলি\s*স্টার|ঢাকা\s*পোস্ট)",
    r"ফাইল\s*ছবি",
]

VERDICT_WORDS_RE = re.compile(
    r"(?:ভুয়া|ভুয়া|গুজব|মিথ্যা|বিকৃত|সম্পাদিত|ভিত্তিহীন|বিভ্রান্তিকর)"
)

ARCHIVE_SENTENCE_RE = re.compile(
    r"[^।.!?]*(?:পোস্ট\s*দেখুন|আর্কাইভ|লিঙ্ক\s*দেখুন|এখানে\s*\()[^।.!?]*[।.!?]?"
)

FAKE_FRAMING_PATTERNS = [
    r"সামাজিক\s*যোগাযোগ\s*মাধ্যমে",
    r"সামাজিক\s*যোগাযোগমাধ্যমে",
    r"শীর্ষক\s*দাবিতে",
    r"দাবি\s*করা\s*হয়েছে[।,:\s]*",
    r"দাবি\s*করা\s*হচ্ছে[।,:\s]*",
    r"দাবি\s*করে",
    r"দাবিতে",
    r"প্রচার\s*করা\s*হয়েছে[।,:\s]*",
    r"প্রচার\s*করা\s*হচ্ছে[।,:\s]*",
    r"ছড়ানো\s*হয়েছে[।,:\s]*",
    r"ছড়ানো\s*হচ্ছে[।,:\s]*",
    r"প্রচারিত",
    r"ফটোকার্ড\s*প্রচার",
    r"ভিডিও\s*প্রচার",
    r"ছবি\s*প্রচার",
    r"দাবি\s*প্রচার",
    r"প্রচার",
    r"সম্প্রতি[,।:\s]*",
    r"ভাইরাল\s*হওয়া\s*কিছু\s*পোস্টে",
    r"এআই\s*ছবি\s*দিয়ে",
    r"শিরোনামে",
    r"ফটোকার্ড",
]

HEADLINE_LEAKAGE_PATTERNS = [
    r"শিরোনামে\s+.{0,40}?\s+নামে\s+(?:ভুয়া|ভুয়া|মিথ্যা|বিকৃত|গুজব)?\s*ফটোকার্ড\s*প্রচার",
    r"(?:ভুয়া|ভুয়া|মিথ্যা|বিকৃত|বিভ্রান্তিকর|সম্পাদিত)?\s*ফটোকার্ড\s*প্রচার",
    r"(?:শীর্ষক|নামের|এই)?\s*(?:দাবিটি|দাবি|খবরটি|খবর|তথ্যটি|তথ্য|ভিডিওটি|ছবিটি)?\s*(?:ভুয়া|ভুয়া|গুজব|মিথ্যা|সঠিক\s+নয়|সত্য\s+নয়|বিকৃত|বিভ্রান্তিকর)\s*$",
    r"\b(?:fake|rumor|hoax|false|misleading)\b",
]


def truncate_bengali(text: str, max_chars: int) -> str:
    """Truncate text cleanly at a sentence or word boundary."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_sep = max(cut.rfind("।"), cut.rfind("."))
    if last_sep >= 120:
        return cut[: last_sep + 1].strip()
    last_space = cut.rfind(" ")
    return (cut[:last_space] if last_space > 30 else cut).strip()


def strip_brands(text: str) -> str:
    """Remove publisher/fact-checker names and boilerplate."""
    t = normalize_bengali(text)
    for pat in BRAND_PATTERNS + BOILERPLATE_PATTERNS:
        t = re.sub(pat, " ", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def clean_headline(text: str, is_fake: bool) -> str:
    t = strip_brands(text)
    if is_fake:
        t = VERDICT_WORDS_RE.sub(" ", t)
        for pat in HEADLINE_LEAKAGE_PATTERNS + FAKE_FRAMING_PATTERNS:
            t = re.sub(pat, " ", t, flags=re.IGNORECASE)
        t = VERDICT_WORDS_RE.sub(" ", t)
    t = re.sub(r"[\s\-–—:|,‘’'\"“”]+$", "", t)
    t = re.sub(r"^[\s\-–—:|,]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_claim_text(text: str, is_fake: bool) -> str:
    pre_meta = strip_brands(text)
    if is_fake:
        pre_meta = VERDICT_WORDS_RE.sub(" ", pre_meta)
        pre_meta = ARCHIVE_SENTENCE_RE.sub(" ", pre_meta)
        pre_meta = re.sub(r"\s+", " ", pre_meta).strip()
        t = pre_meta
        for pat in FAKE_FRAMING_PATTERNS:
            t = re.sub(pat, " ", t, flags=re.IGNORECASE)
        t = VERDICT_WORDS_RE.sub(" ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if len(t) < MIN_TEXT_CHARS and len(pre_meta) >= MIN_TEXT_CHARS:
            t = pre_meta
    else:
        t = pre_meta
    t = re.sub(r"^[,।:\s\-–—]+", "", t).strip()
    return truncate_bengali(t, MAX_TEXT_CHARS)


def clean_evidence_text(text: str) -> str:
    """Keep factual evidence wording intact; strip only brand names & archive links."""
    t = strip_brands(text)
    t = ARCHIVE_SENTENCE_RE.sub(" ", t)
    t = re.sub(r"^[,।:\s\-–—]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return truncate_bengali(t, MAX_EVIDENCE_CHARS)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_image(rel_path: str) -> bool:
    full_path = ROOT / "data" / rel_path
    if not full_path.exists():
        return False
    try:
        with Image.open(full_path) as img:
            return img.size[0] >= 100 and img.size[1] >= 100
    except Exception:
        return False


def process_class(
    raw_records: list[dict[str, Any]], is_fake: bool, target_n: int = 1000
) -> list[dict[str, Any]]:
    """Clean, deduplicate, and sample up to target_n while preserving source diversity."""
    cleaned: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_headlines: set[str] = set()

    for rec in raw_records:
        url = (rec.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        img_path = rec.get("image_path") or ""
        if not verify_image(img_path):
            continue

        hl = clean_headline(rec.get("raw_title") or "", is_fake=is_fake)
        if len(hl) < 10:
            hl = strip_brands(rec.get("raw_title") or "")
            if is_fake:
                hl = VERDICT_WORDS_RE.sub(" ", hl)
                hl = re.sub(r"\s+", " ", hl).strip()

        txt = clean_claim_text(rec.get("raw_claim_text") or "", is_fake=is_fake)
        ev = clean_evidence_text(rec.get("raw_evidence_text") or "")

        if (
            len(hl) < 10
            or len(txt) < MIN_TEXT_CHARS
            or len(ev) < MIN_EVIDENCE_CHARS
        ):
            continue

        norm_hl = re.sub(r"\W+", "", hl)
        if not norm_hl or norm_hl in seen_headlines:
            continue

        seen_urls.add(url)
        seen_headlines.add(norm_hl)
        cleaned.append(
            {
                "id": rec["id"],
                "headline": hl,
                "text": txt,
                "evidence": ev,
                "image_path": img_path,
                "label": 0 if is_fake else 1,
                "label_name": "Fake" if is_fake else "Real",
                "source": rec.get("source", ""),
                "date": rec.get("date", ""),
                "url": url,
            }
        )

    if len(cleaned) < target_n:
        raise RuntimeError(
            f"Insufficient clean samples for is_fake={is_fake}: {len(cleaned)} < {target_n}"
        )

    # Preserve diversity: keep all items from smaller sources and trim only the largest source(s)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for row in cleaned:
        by_src.setdefault(row["source"], []).append(row)

    selected_by_src = {src: list(items) for src, items in by_src.items()}
    total = sum(len(v) for v in selected_by_src.values())
    while total > target_n:
        largest_src = max(selected_by_src, key=lambda s: len(selected_by_src[s]))
        selected_by_src[largest_src].pop()
        total -= 1

    selected: list[dict[str, Any]] = []
    for items in selected_by_src.values():
        selected.extend(items)
    return selected


def build_ooc_split(split_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create balanced 50/50 matched vs out-of-context pairs strictly within one split."""
    rng = random.Random(seed)
    rows = split_df.to_dict("records")
    n = len(rows)
    out: list[dict[str, Any]] = []

    for r in rows:
        out.append(
            {
                "pair_id": f"{r['id']}_match",
                "orig_id": r["id"],
                "img_source_id": r["id"],
                "headline": r["headline"],
                "text": r["text"],
                "image_path": r["image_path"],
                "label": r["label"],
                "source": r["source"],
                "image_match": 1,
            }
        )

    for i, r in enumerate(rows):
        cand_indices = [j for j in range(n) if j != i]
        j = rng.choice(cand_indices)
        donor = rows[j]
        out.append(
            {
                "pair_id": f"{r['id']}_mismatch",
                "orig_id": r["id"],
                "img_source_id": donor["id"],
                "headline": r["headline"],
                "text": r["text"],
                "image_path": donor["image_path"],
                "label": r["label"],
                "source": r["source"],
                "image_match": 0,
            }
        )

    ooc_df = pd.DataFrame(out).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return ooc_df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fake_raw = load_jsonl(RAW_FAKE)
    real_raw = load_jsonl(RAW_REAL)

    fake_clean = process_class(fake_raw, is_fake=True, target_n=1000)
    real_clean = process_class(real_raw, is_fake=False, target_n=1000)

    df = pd.DataFrame(fake_clean + real_clean)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Prune extra buffer images
    keep_imgs = {Path(p).name for p in df["image_path"]}
    pruned = 0
    for f in IMAGES_DIR.glob("*"):
        if f.is_file() and f.name not in keep_imgs:
            f.unlink()
            pruned += 1

    # Stratified split on source + label (merge rare strata <8 into label-only to avoid split errors)
    raw_strat = df["source"] + "_" + df["label"].astype(str)
    counts = raw_strat.value_counts()
    strat_key = raw_strat.where(raw_strat.map(counts) >= 8, "other_" + df["label"].astype(str))
    train_df, temp_df = train_test_split(
        df, test_size=600, stratify=strat_key, random_state=42
    )
    strat_temp = strat_key.loc[temp_df.index]
    counts_temp = strat_temp.value_counts()
    strat_temp = strat_temp.where(strat_temp.map(counts_temp) >= 4, "other_" + temp_df["label"].astype(str))
    val_df, test_df = train_test_split(
        temp_df, test_size=300, stratify=strat_temp, random_state=42
    )

    cols = [
        "id",
        "headline",
        "text",
        "evidence",
        "image_path",
        "label",
        "label_name",
        "source",
        "date",
        "url",
    ]
    df[cols].to_csv(PROCESSED_DIR / "dataset.csv", index=False)
    train_df[cols].to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df[cols].to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df[cols].to_csv(PROCESSED_DIR / "test.csv", index=False)

    ooc_train = build_ooc_split(train_df, seed=42)
    ooc_val = build_ooc_split(val_df, seed=43)
    ooc_test = build_ooc_split(test_df, seed=44)

    ooc_train.to_csv(PROCESSED_DIR / "ooc_train.csv", index=False)
    ooc_val.to_csv(PROCESSED_DIR / "ooc_val.csv", index=False)
    ooc_test.to_csv(PROCESSED_DIR / "ooc_test.csv", index=False)

    generate_clean_ooc_splits(train_df, val_df, test_df)

    print(
        f"Saved dataset.csv ({len(df)} rows: Fake={(df['label']==0).sum()}, Real={(df['label']==1).sum()}) | pruned={pruned}",
        flush=True,
    )
    print(
        f"Splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}",
        flush=True,
    )
    print(
        f"OOC splits: train={len(ooc_train)}, val={len(ooc_val)}, test={len(ooc_test)}",
        flush=True,
    )


def generate_clean_ooc_splits(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    """Create Clean News Photo OOC splits (label == 1 only) within each split."""
    clean_train = build_ooc_split(train_df[train_df["label"] == 1], seed=101)
    clean_val = build_ooc_split(val_df[val_df["label"] == 1], seed=102)
    clean_test = build_ooc_split(test_df[test_df["label"] == 1], seed=103)

    clean_train.to_csv(PROCESSED_DIR / "clean_ooc_train.csv", index=False)
    clean_val.to_csv(PROCESSED_DIR / "clean_ooc_val.csv", index=False)
    clean_test.to_csv(PROCESSED_DIR / "clean_ooc_test.csv", index=False)
    print(
        f"Clean OOC splits: train={len(clean_train)}, val={len(clean_val)}, test={len(clean_test)}",
        flush=True,
    )


if __name__ == "__main__":
    if "--only-clean-ooc" in sys.argv:
        generate_clean_ooc_splits(
            pd.read_csv(PROCESSED_DIR / "train.csv"),
            pd.read_csv(PROCESSED_DIR / "val.csv"),
            pd.read_csv(PROCESSED_DIR / "test.csv"),
        )
    else:
        main()
