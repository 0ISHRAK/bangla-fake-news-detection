"""Shared data loading, evaluation protocols and metrics for all experiments.

Protocols (train / val / test):
  v2-random      original (naive) split of data/processed  -> reproduces the first notebook
  BanJachai-26-random      debiased BanJachai-26 data, pair-grouped random 70/15/15 split
  BanJachai-26-lofo-rs2dl  train on Rumor Scanner pairs, test on Dismislab pairs (leave-one-fact-checker-out)
  BanJachai-26-lofo-dl2rs  train on Dismislab pairs, test on Rumor Scanner pairs
  BanJachai-26-temporal    train on pairs from Jun-Sep 2026, test on Oct-Nov 2026
Cross-dataset test sets (evaluation only):
  BanJachai-26-test        the BanJachai-26-random test split (used to test models trained on v2)
  bfn2-test      a balanced 2,000-item sample of BanFakeNews-2.0 (Shibu et al., 2025)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "Publish_Paper" / "results"
RES.mkdir(parents=True, exist_ok=True)
TOK = r"[ঀ-৿]+"
SEEDS = [13, 21, 42, 87, 100]
NEWSSTYLE = "ফটোকার্ড|নামে ভুয়া|নামে ভুয়া|সংবাদমাধ্যমের নামে|শিরোনামে"


def _v2() -> dict[str, pd.DataFrame]:
    out = {}
    for s in ("train", "val", "test"):
        d = pd.read_csv(ROOT / "data" / "processed" / f"{s}.csv").fillna("")
        d["claim"] = d["headline"] + " । " + d["text"]
        d["oracle_evidence"] = d["evidence"]
        d["image_full"] = d["image_path"].map(lambda p: str(ROOT / "data" / p))
        out[s] = d.reset_index(drop=True)
    return out


def load_banjachai26() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data" / "processed_BanJachai-26" / "dataset_BanJachai-26.csv").fillna("")
    d["image_full"] = d["image_path"].map(lambda p: str(ROOT / "data" / p))
    return d


def _carve_val(train: pd.DataFrame, seed: int = 42, frac: float = 0.12):
    pairs = np.array(sorted(set(train["pair_id"].astype(str))))
    tr_p, va_p = train_test_split(pairs, test_size=frac, random_state=seed)
    return train[train.pair_id.isin(tr_p)].reset_index(drop=True), train[train.pair_id.isin(va_p)].reset_index(drop=True)


def load_bfn2(n_per_class: int = 1000, seed: int = 42, exclude_ids: set | None = None) -> pd.DataFrame:
    """Balanced sample of BanFakeNews-2.0; claim = headline + first 40 words of content."""
    p = ROOT / "data" / "external" / "BanFakeNews-2.0_All60K.csv"
    d = pd.read_csv(p).fillna("")
    cols = {c.lower(): c for c in d.columns}
    head = d[cols.get("headline", list(d.columns)[0])].astype(str)
    content = d[cols["content"]].astype(str) if "content" in cols else ""
    lab = d[cols["label"]].astype(int)
    df = pd.DataFrame({"claim": head + " । " + content.str.split().str[:40].str.join(" "),
                       # BanFakeNews uses 1 = authentic, 0 = fake (same convention as ours)
                       "label": lab})
    df = df[df.claim.str.len() > 20]
    if exclude_ids is not None:
        df = df[~df.index.isin(exclude_ids)]
    s = pd.concat([g.sample(n=min(n_per_class, len(g)), random_state=seed) for _, g in df.groupby("label")])
    return s.reset_index()


def protocol(name: str, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if name == "v2-random":
        v = _v2()
        return v["train"], v["val"], v["test"]
    d = load_banjachai26()
    if name == "BanJachai-26-random":
        return tuple(d[d.split_random == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if name in ("BanJachai-26-lofo-rs2dl", "BanJachai-26-lofo-dl2rs"):
        src, tgt = ("rumorscanner", "dismislab") if name.endswith("rs2dl") else ("dismislab", "rumorscanner")
        tr, va = _carve_val(d[d.fact_checker == src], seed)
        return tr, va, d[d.fact_checker == tgt].reset_index(drop=True)
    if name == "BanJachai-26-newsstyle":
        # register control: fakes that imitate a news outlet (fake photocards / headlines attributed to media)
        raw = {}
        for line in (ROOT / "data" / "raw_BanJachai-26" / "fake_factchecks.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            raw[r["url"]] = r["title"]
        fk = d[d.label == 0]
        ns = fk.url.map(raw).fillna("").str.contains(NEWSSTYLE)
        test_pairs = set(fk[ns.to_numpy()].pair_id)
        tr, va = _carve_val(d[~d.pair_id.isin(test_pairs)], seed)
        return tr, va, d[d.pair_id.isin(test_pairs)].reset_index(drop=True)
    if name == "BanJachai-26-temporal":
        tr, va = _carve_val(d[d.split_temporal == "train"], seed)
        return tr, va, d[d.split_temporal == "test"].reset_index(drop=True)
    if name == "bfn2-train":  # for the BanFakeNews-2.0 -> BanJachai-26 direction
        b = load_bfn2(1500, seed=7)
        tr, va = train_test_split(b, test_size=0.12, stratify=b.label, random_state=seed)
        return tr.reset_index(drop=True), va.reset_index(drop=True), d[d.split_random == "test"].reset_index(drop=True)
    raise ValueError(name)


def eval_sets(train_protocol: str) -> dict[str, pd.DataFrame]:
    """Extra test sets for cross-dataset evaluation of a model trained under train_protocol."""
    extra = {}
    if train_protocol == "v2-random" and (ROOT / "data" / "processed_BanJachai-26" / "dataset_BanJachai-26.csv").exists():
        extra["BanJachai-26-test"] = protocol("BanJachai-26-random")[2]
    if train_protocol == "BanJachai-26-random":
        extra["v2-test"] = protocol("v2-random")[2]
        try:
            extra["bfn2-test"] = load_bfn2(1000, seed=42)
        except FileNotFoundError:
            pass
    return extra


def metrics(y, pred, prob=None, n_boot: int = 1000, seed: int = 0) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    out = {"n": int(len(y)), "acc": float(accuracy_score(y, pred)), "f1": float(f1_score(y, pred, average="macro"))}
    if prob is not None and len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, prob))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(f1_score(y[i], pred[i], average="macro"))
    out["f1_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def save_json(obj, name: str) -> None:
    (RES / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1))


def append_jsonl(rec: dict, name: str) -> None:
    with (RES / name).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


SENSATIONAL = ["ভয়াবহ", "চাঞ্চল্যকর", "অবিশ্বাস্য", "ব্রেকিং", "জরুরি", "সাবধান", "শেয়ার", "ভাইরাল",
               "লজ্জা", "ধিক", "হায়", "দেখুন", "অবশেষে", "সর্বনাশ", "বিস্ফোরক", "গোপন", "ফাঁস"]


def handcrafted(texts: pd.Series) -> np.ndarray:
    t = texts.fillna("")
    words = t.str.split().str.len().clip(lower=1)
    return np.c_[
        np.log1p(t.str.len()), np.log1p(words),
        t.str.count("!"), t.str.count(r"\?"), t.str.count("[‘’\"“”']"),
        t.str.count("[০-৯0-9]") / t.str.len().clip(lower=1),
        t.map(lambda s: sum(w in s for w in SENSATIONAL)),
        t.str.count(",") / words,
    ].astype(float)


CUE_LEXICON = re.compile(r"ভিডিও|ছবি|ফেসবুক|দাবি|প্রচার|ছড়ি|ভাইরাল|পোস্ট|শনিবার|রবিবার|সোমবার|মঙ্গলবার|বুধবার|"
                         r"বৃহস্পতিবার|শুক্রবার|জানা|অনুসন্ধান|প্রকৃতপক্ষে|এআই|দৃশ্য")
