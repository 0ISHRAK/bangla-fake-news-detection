"""Build the debiased BanJachai-26 dataset from data/raw_BanJachai-26 (see Publish_Paper/notes/data_audit_and_fix_plan.md).

Fixes applied (IDs refer to the fix plan):
  F1  fake items = the claim AS IT CIRCULATED (quoted post text / "X দাবিতে" clause),
      extracted from the fact-check; never the fact-checker's narration or title.
      real items = the lead sentence of a news report. ONE cleaning function for both.
  F2  every fake is paired with a real report published within +-7 days on the
      most similar topic (TF-IDF cosine), from Prothom Alo or Daily Star Bangla.
  F3  evidence for BOTH classes is retrieved with BM25 from the same neutral pool of
      news paragraphs (own article excluded, only articles published <= claim date + 1 day).
      The fact-check / article-continuation text is kept separately as "oracle" evidence.
  F4  images are resized + centre-cropped to 224x224, metadata stripped, duplicates removed
      (average hash). Clean OOC pairs (real items only) get random AND hard negatives.
  F5  splits: random (pair-grouped, 70/15/15), leave-one-fact-checker-out, temporal.

Usage: python src/build_dataset_BanJachai26.py
Output: data/processed_BanJachai-26/*.csv, data/images_BanJachai-26/*.jpg, data/processed_BanJachai-26/build_report.json
"""

from __future__ import annotations

import io
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import create_session, fetch_with_retry, normalize_bengali  # noqa: E402

RAW = ROOT / "data" / "raw_BanJachai-26"
OUT = ROOT / "data" / "processed_BanJachai-26"
IMG = ROOT / "data" / "images_BanJachai-26"
SEED = 42
TOK = r"[ঀ-৿]+"

SPLIT_MARKERS = ("রিউমর স্ক্যানার", "ডিসমিসল্যাব", "অনুসন্ধানে", "যাচাইয়ে", "যাচাইয়ে",
                 "রিভার্স ইমেজ", "প্রকৃতপক্ষে", "মূলত,", "তথ্যসূত্র", "ফ্যাক্টচেক")
BOILER = ("দেখুন", "আর্কাইভ", "এখানে", "প্রচারিত কিছু পোস্ট")
FACTCHECK_WORDS = re.compile(r"গুজব|ভুয়া|ভুয়া|মিথ্যা|ফ্যাক্টচেক|ফ্যাক্ট চেক|অপপ্রচার|বিভ্রান্তিকর|সত্যতা যাচাই")
BRANDS = re.compile(r"রিউমর\s*স্ক্যানার|ডিসমিসল্যাব|প্রথম\s*আলো|ডেইলি\s*স্টার|ঢাকা\s*পোস্ট|বিবিসি\s*বাংলা")
CLAIM_CUE = re.compile(r"ক্যাপশন|শিরোনাম|শীর্ষক|ফটোকার্ড|দাবি|লেখা|পোস্ট|বক্তব্য|মন্তব্য|উল্লেখ|প্রচার|ছড়ি")
QUOTE = re.compile(r"[‘“\"]([^’”\"]{12,400})[’”\"]")
WEEKDAY_DATE = re.compile(
    r"\(?\s*(?:শনি|রবি|সোম|মঙ্গল|বুধ|বৃহস্পতি|শুক্র)বার\s*\)?|"
    r"\(\s*[০-৯0-9]{1,2}\s*(?:জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|জুলাই|আগস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর)\s*\)"
)


# publisher house-style spellings that act as a label shortcut (newspapers vs social media);
# mapped to ONE form in both classes (claims and evidence)
ORTHO = [("তাঁ", "তা"), ("যাঁ", "যা"), ("ওঁ", "ও"), ("গ্রেপ্তার", "গ্রেফতার"), ("সঙ্গে", "সাথে"),
         ("কী", "কি"), ("হলো", "হল"), ("দেওয়া", "দেয়া"), ("নেওয়া", "নেয়া")]


def ortho(t: str) -> str:
    for a, b in ORTHO:
        t = t.replace(a, b)
    return t


# ----------------------------------------------------------------------------- text
def clean_claim(t: str) -> str:
    """The SAME cleaning for fake and real claims."""
    t = ortho(normalize_bengali(t).replace("\u200c", "").replace("\u200d", ""))
    t = re.sub(r"#\S+", " ", t)                       # hashtags
    t = re.sub(r"[A-Za-z][A-Za-z0-9_.\-']*", " ", t)  # Latin-script tokens
    t = BRANDS.sub(" ", t)
    t = WEEKDAY_DATE.sub(" ", t)                      # weekday / (dd month) cues
    t = re.sub(r"[|•►▶✅❌🔴]+", " ", t)
    t = re.sub(r"[^ঀ-৿0-9\s,।?!:;\-–—'()]", " ", t)  # emojis/symbols
    t = re.sub(r"\s+", " ", t).strip(" ,;:-–—")
    words = t.split()
    if len(words) > 45:
        t = " ".join(words[:45])
    return t


def n_bn_words(t: str) -> int:
    return len(re.findall(TOK, t))


def claim_zone(paras: list[str]) -> list[str]:
    zone = []
    for i, p in enumerate(paras):
        if i > 0 and any(m in p for m in SPLIT_MARKERS):
            break
        if not any(b in p for b in BOILER):
            zone.append(p)
    return zone[:3]


def extract_fake_claim(rec: dict) -> tuple[str, str]:
    """Return (claim, method) for the circulated claim of a fact-check, or ('', '')."""
    zone = claim_zone(rec["paras"])[:2]
    text = " ".join(zone)
    # 1) quoted post text next to a claim cue word (caption, photocard, "শীর্ষক", "দাবি", ...)
    cands = []
    for m in QUOTE.finditer(text):
        q = m.group(1)
        before, after = text[max(0, m.start() - 45): m.start()], text[m.end(): m.end() + 30]
        if re.match(r"\s*(?:নামের|নামে|শীর্ষক\s+(?:পেজ|অ্যাকাউন্ট)|পেজ|অ্যাকাউন্ট|চ্যানেল|গ্রুপ)", after):
            continue
        if n_bn_words(q) < 4:
            continue
        if CLAIM_CUE.search(before) or CLAIM_CUE.search(after):
            cands.append(q)
    if cands:
        return max(cands, key=n_bn_words), "quote"
    # 2) "দাবি করা হয়েছে/হচ্ছে, X।"
    m = re.search(r"(?:দাবি\s*করা\s*(?:হয়েছে|হচ্ছে|হয়)|লেখা\s*(?:হয়েছে|ছিল))\s*[,:]\s*([^।]{15,300})।", text)
    if m and n_bn_words(m.group(1)) >= 4:
        return m.group(1), "said"
    # 3) "X দাবিতে / শীর্ষক দাবিতে"
    m = re.search(r"([^।,]{15,250}?)\s+(?:শীর্ষক\s+)?দাবিতে", text)
    if m:
        x = re.sub(r"^\s*(?:সম্প্রতি|গত\s+\S+\s+\S+|(?:এরই|এর|এই\s+ঘটনার|এমন\s+প্রেক্ষাপটে)\s+(?:পরি)?প্রেক্ষিতে|তবে\s+এরই\s+মাঝে|শীর্ষক)\s*,?\s*", "", m.group(1))
        if n_bn_words(x) >= 5 and not re.search(r"ভিডিও|ছবি|অ্যাকাউন্ট|সংবাদমাধ্যম", x[:12]):
            return x, "claim_clause"
    return "", ""


def first_sentence(p: str) -> str:
    p = re.sub(r"^[^,।]{0,40}?,\s*[০-৯0-9]{1,2}\s+\S+\s*(?:\([^)]*\))?\s*[-–—:]\s*", "", p)  # dateline
    s = re.split(r"(?<=[।?!])\s+", p)[0]
    return s


def oracle_fake(rec: dict) -> str:
    paras = rec["paras"]
    idx = next((i for i, p in enumerate(paras) if i > 0 and any(m in p for m in SPLIT_MARKERS)), None)
    ev = " ".join(p for p in paras[idx: idx + 3] if not any(b in p for b in BOILER)) if idx else ""
    return ortho(normalize_bengali(BRANDS.sub(" ", ev)))[:600]


# ----------------------------------------------------------------------------- BM25
class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.cv = CountVectorizer(token_pattern=TOK)
        tf = self.cv.fit_transform(docs).tocsc().astype(np.float32)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log((n - df + 0.5) / (df + 0.5) + 1).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        data = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        self.W = __import__("scipy.sparse", fromlist=["csr_matrix"]).csr_matrix((data, (tf.row, tf.col)), shape=tf.shape)

    def scores(self, queries: list[str]):
        q = self.cv.transform(queries)
        q.data[:] = 1
        return (q @ self.W.T).toarray()


# ----------------------------------------------------------------------------- images
def ahash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float32)
    bits = (g > g.mean()).ravel()
    return int("".join("1" if x else "0" for x in bits), 2)


def fetch_image(args) -> tuple[str, int | None]:
    item_id, urls = args
    if (IMG / f"{item_id}.jpg").exists():  # already downloaded in an earlier build
        return item_id, ahash(Image.open(IMG / f"{item_id}.jpg"))
    sess = create_session()
    for u in urls[:3]:
        if not u.startswith("http") or u.lower().split("?")[0].endswith((".svg", ".gif")):
            continue
        r = fetch_with_retry(sess, u, timeout=20, retries=2)
        if r is None:
            continue
        try:
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            continue
        if min(im.size) < 150:
            continue
        s = 224 / min(im.size)
        im = im.resize((max(224, round(im.width * s)), max(224, round(im.height * s))), Image.BICUBIC)
        l, t = (im.width - 224) // 2, (im.height - 224) // 2
        im = im.crop((l, t, l + 224, t + 224))
        im.save(IMG / f"{item_id}.jpg", "JPEG", quality=90)  # no EXIF written
        return item_id, ahash(im)
    return item_id, None


# ----------------------------------------------------------------------------- main
def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    report: dict = {}

    # ---- fake claims
    fakes_raw = load(RAW / "fake_factchecks.jsonl")
    fakes, methods = [], Counter()
    seen = set()
    for i, r in enumerate(fakes_raw):
        c, how = extract_fake_claim(r)
        c = clean_claim(c)
        key = re.sub(r"\s+", "", c)[:60]
        if n_bn_words(c) < 4 or key in seen:
            continue
        seen.add(key)
        methods[how] += 1
        fakes.append({"id": f"f{i:05d}", "claim": c, "label": 0, "source": r["source"], "date": r["date"],
                      "url": r["url"], "ctx": r["title"] + " " + " ".join(claim_zone(r["paras"])),
                      "oracle_evidence": oracle_fake(r), "images": r.get("images", []), "method": how})
    report["fake_raw"] = len(fakes_raw)
    report["fake_with_claim"] = len(fakes)
    report["fake_extraction_methods"] = dict(methods)

    # ---- real pool
    reals_raw = load(RAW / "real_prothomalo.jsonl") + load(RAW / "real_dailystar.jsonl")
    # Daily Star pages carry no date: use the sitemap <lastmod> (saved by scrape_BanJachai26.py)
    sm = RAW / "dailystar_sitemap_2026.xml"
    if sm.exists():
        lastmod = dict(re.findall(r"<loc>([^<]+)</loc>\s*<lastmod>([0-9-]{10})", sm.read_text()))
        for r in reals_raw:
            if r["source"] == "dailystar_bangla" and not r.get("date"):
                r["date"] = lastmod.get(r["url"], "")
    pool = []
    for j, r in enumerate(reals_raw):
        if not r.get("date") or not r.get("paras"):
            continue
        lead = first_sentence(r["paras"][0])
        if FACTCHECK_WORDS.search(r["title"] + " " + lead) or "fact" in (r.get("section") or "").lower():
            continue  # avoid label noise: news about rumours
        c = clean_claim(lead)
        if not 4 <= n_bn_words(c):
            continue
        pool.append({"id": f"r{j:05d}", "claim": c, "label": 1, "source": r["source"], "date": r["date"][:10],
                     "url": r["url"], "ctx": r["title"] + " " + " ".join(r["paras"][:3]),
                     "oracle_evidence": ortho(normalize_bengali(" ".join(r["paras"][1:4])))[:600],
                     "images": r.get("images", []), "method": "lead", "paras": r["paras"]})
    report["real_pool"] = len(pool)
    report["real_pool_by_source"] = dict(Counter(p["source"] for p in pool))

    # ---- F2: time- and topic-matched pairing (greedy, highest similarity first)
    vec = TfidfVectorizer(token_pattern=TOK, sublinear_tf=True, min_df=2, max_df=0.3)
    vec.fit([x["ctx"] for x in fakes + pool])
    S_ctx = linear_kernel(vec.transform([f["ctx"] for f in fakes]), vec.transform([p["ctx"] for p in pool]))
    # also match the short texts themselves (fake claim vs real title + lead claim)
    S_claim = linear_kernel(vec.transform([f["claim"] for f in fakes]),
                            vec.transform([p["ctx"].split(" ")[0] and (p["claim"] + " " + p["ctx"][:200]) for p in pool]))
    S = 0.5 * S_ctx + 0.5 * S_claim
    fd = np.array([date.fromisoformat(f["date"]).toordinal() for f in fakes])
    pdt = np.array([date.fromisoformat(p["date"]).toordinal() for p in pool])
    S[np.abs(fd[:, None] - pdt[None, :]) > 7] = -1
    order = np.dstack(np.unravel_index(np.argsort(-S, axis=None), S.shape))[0]
    def grams(t: str, n: int = 4) -> set:
        t = re.sub(r"\s+", " ", t)
        return {t[i: i + n] for i in range(len(t) - n + 1)}

    def near_copy(f: dict, p: dict) -> bool:
        """the real lead quotes the fake claim (news about a viral post): cross-label near-duplicate"""
        a = grams(f["claim"])
        return len(a & grams(p["claim"])) / max(1, len(a)) > 0.5

    used_f, used_p, pairs, n_copy = set(), set(), [], 0
    for fi, pi in order:
        if S[fi, pi] <= 0.02:
            break
        if fi in used_f or pi in used_p:
            continue
        if near_copy(fakes[fi], pool[pi]):
            n_copy += 1
            continue
        used_f.add(fi)
        used_p.add(pi)
        pairs.append((fi, pi, float(S[fi, pi])))
    report["pairs"] = len(pairs)
    report["rejected_near_copy_candidates"] = n_copy
    report["pair_similarity_mean"] = float(np.mean([s for *_, s in pairs]))

    # ---- F3: BM25 evidence from neutral paragraph pool (same for both classes)
    passages, p_art, p_date = [], [], []
    for p in pool:
        for para in p["paras"][:6]:
            passages.append(ortho(BRANDS.sub(" ", para))[:500])
            p_art.append(p["url"])
            p_date.append(date.fromisoformat(p["date"]).toordinal())
    p_art, p_date = np.array(p_art), np.array(p_date)
    bm = BM25(passages)

    rows = []
    for k, (fi, pi, sim) in enumerate(pairs):
        for item in (fakes[fi], pool[pi]):
            rows.append({**{x: item[x] for x in ("id", "claim", "label", "source", "date", "url", "oracle_evidence", "method")},
                         "pair_id": f"p{k:04d}", "pair_sim": round(sim, 4), "_images": item["images"]})
    df = pd.DataFrame(rows)
    sc = bm.scores(df["claim"].tolist())
    ev = []
    for i, r in df.iterrows():
        s = sc[i].copy()
        s[(p_art == r["url"]) | (p_date > date.fromisoformat(r["date"]).toordinal() + 1)] = -1
        top = np.argsort(-s)[:2]
        ev.append(" ".join(passages[t] for t in top if s[t] > 0)[:600])
    df["evidence"] = ev
    df["label_name"] = df["label"].map({0: "Fake", 1: "Real"})

    # ---- F4: images
    if "--dry" in sys.argv:  # text-only check, no downloads
        res = {i: k for k, i in enumerate(df["id"])}
    else:
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = dict(ex.map(fetch_image, zip(df["id"], df["_images"])))
    df["ahash"] = df["id"].map(res)
    n_before = len(df)
    df = df[df["ahash"].notna()]
    dup = df["ahash"].duplicated(keep="first")
    df = df[~dup]
    keep_pairs = df.groupby("pair_id")["label"].nunique()
    df = df[df["pair_id"].isin(keep_pairs[keep_pairs == 2].index)].copy()
    df["image_path"] = "images_BanJachai-26/" + df["id"] + ".jpg"
    report["dropped_no_image_or_duplicate"] = n_before - len(df)

    # ---- F5: splits
    pairs_ids = sorted(df["pair_id"].unique())
    rng.shuffle(pairs_ids)
    n = len(pairs_ids)
    split_of = {p: ("train" if i < 0.7 * n else "val" if i < 0.85 * n else "test") for i, p in enumerate(pairs_ids)}
    df["split_random"] = df["pair_id"].map(split_of)
    fake_src = df[df.label == 0].set_index("pair_id")["source"]
    df["fact_checker"] = df["pair_id"].map(fake_src)
    fake_date = df[df.label == 0].set_index("pair_id")["date"]
    df["split_temporal"] = df["pair_id"].map(lambda p: "train" if fake_date[p] < "2026-10-01" else "test")
    df = df.drop(columns=["_images", "ahash"])
    df = df.sort_values(["pair_id", "label"]).reset_index(drop=True)
    if "--dry" in sys.argv:
        df.to_csv(OUT / "dataset_BanJachai-26_dry.csv", index=False)
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return
    df.to_csv(OUT / "dataset_BanJachai-26.csv", index=False)

    # ---- clean OOC (real items only): random + hard negatives
    real = df[df.label == 1].reset_index(drop=True)
    tv = TfidfVectorizer(token_pattern=TOK, sublinear_tf=True).fit(real["claim"])
    simR = linear_kernel(tv.transform(real["claim"]))
    np.fill_diagonal(simR, -1)
    ooc = []
    for i, r in real.iterrows():
        same = real.index[real["split_random"] == r["split_random"]].to_numpy()
        same = same[same != i]
        rand_j = rng.choice(list(same))
        hard_j = same[np.argmax(simR[i, same])]
        base = {"orig_id": r["id"], "headline": r["claim"], "split": r["split_random"]}
        ooc.append({**base, "image_path": r["image_path"], "image_match": 1, "neg_type": "none"})
        ooc.append({**base, "image_path": real.loc[rand_j, "image_path"], "image_match": 0, "neg_type": "random"})
        ooc.append({**base, "image_path": real.loc[hard_j, "image_path"], "image_match": 0, "neg_type": "hard"})
    pd.DataFrame(ooc).to_csv(OUT / "ooc_BanJachai-26.csv", index=False)

    report["final_items"] = len(df)
    report["final_by_label_source"] = {f"{a}|{b}": int(c) for (a, b), c in df.groupby(["label_name", "source"]).size().items()}
    report["split_random"] = {k: int(v) for k, v in df["split_random"].value_counts().items()}
    report["split_temporal"] = {k: int(v) for k, v in df["split_temporal"].value_counts().items()}
    report["fact_checker_pairs"] = {k: int(v) for k, v in df[df.label == 0]["source"].value_counts().items()}
    report["date_range"] = {lab: [df[df.label_name == lab]["date"].min(), df[df.label_name == lab]["date"].max()] for lab in ("Fake", "Real")}
    report["claim_words_mean"] = {lab: float(df[df.label_name == lab]["claim"].str.split().str.len().mean()) for lab in ("Fake", "Real")}
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
