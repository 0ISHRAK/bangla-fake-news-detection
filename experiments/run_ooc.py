"""Out-of-context (OOC) image-text relevance with SigLIP-2 (real news items only).

Zero-shot: SigLIP-2 pair logit, threshold tuned on the validation split.
Linear probe: logistic regression on frozen features [img*txt, |img-txt|, cos] trained on the train split.
Test sets: BanJachai-26 random negatives, BanJachai-26 hard (topic-similar) negatives, and the original v2 clean-OOC test.
Writes Publish_Paper/results/ooc.jsonl.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, ROOT, append_jsonl, metrics  # noqa: E402

NAME = "google/siglip2-base-patch16-224"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def embed(model, proc, texts, images, bs=32):
    I, T = [], []
    for i in range(0, len(texts), bs):
        ims = [Image.open(p).convert("RGB") for p in images[i: i + bs]]
        x = proc(text=texts[i: i + bs], images=ims, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(DEV)
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            ie = model.get_image_features(pixel_values=x["pixel_values"])
            te = model.get_text_features(input_ids=x["input_ids"])
        I.append(torch.nn.functional.normalize(ie.float(), dim=-1).cpu())
        T.append(torch.nn.functional.normalize(te.float(), dim=-1).cpu())
    return torch.cat(I).numpy(), torch.cat(T).numpy()


def feats(I, T):
    cos = (I * T).sum(1, keepdims=True)
    return np.hstack([I * T, np.abs(I - T), cos])


def main():
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(NAME, torch_dtype=torch.float16 if DEV.type == "cuda" else torch.float32).to(DEV).eval()
    proc = AutoProcessor.from_pretrained(NAME)
    scale, bias = float(model.logit_scale.exp()), float(model.logit_bias)

    ooc = pd.read_csv(ROOT / "data" / "processed_BanJachai-26" / "ooc_BanJachai-26.csv")
    ooc["img"] = ooc["image_path"].map(lambda p: str(ROOT / "data" / p))
    cache_f = Path.home() / ".cache" / "bfn_models" / "siglip2_ooc_embeddings.npz"
    v2 = pd.read_csv(ROOT / "data" / "processed" / "clean_ooc_test.csv").fillna("")
    v2v = pd.read_csv(ROOT / "data" / "processed" / "clean_ooc_val.csv").fillna("")
    parts = {s: ooc[ooc.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    parts["v2test"], parts["v2val"] = v2.reset_index(drop=True), v2v.reset_index(drop=True)
    for k in ("v2test", "v2val"):
        parts[k]["img"] = parts[k]["image_path"].map(lambda p: str(ROOT / "data" / p))
        parts[k]["image_match"] = parts[k]["image_match"].astype(int)
    if cache_f.exists():
        z = np.load(cache_f)
        cache = {k: (parts[k], z[f"{k}_I"], z[f"{k}_T"]) for k in parts}
    else:
        cache = {k: (d, *embed(model, proc, d["headline"].tolist(), d["img"].tolist())) for k, d in parts.items()}
        np.savez(cache_f, **{f"{k}_{x}": v for k, (_, I, T) in cache.items() for x, v in (("I", I), ("T", T))})

    def logit(I, T):
        return (I * T).sum(1) * scale + bias

    def tune(y, s):
        ths = np.quantile(s, np.linspace(0.02, 0.98, 97))
        return max(ths, key=lambda t: f1_score(y, (s >= t).astype(int), average="macro"))

    dtr, Itr, Ttr = cache["train"]
    # class-balanced probe (train has 2 mismatches per match)
    probe = LogisticRegression(max_iter=5000, C=0.5, class_weight="balanced").fit(feats(Itr, Ttr), dtr["image_match"])
    dv, Iv, Tv = cache["val"]
    dt, It, Tt = cache["test"]
    for neg in ("random", "hard"):
        mv = dv.neg_type.isin(["none", neg]).to_numpy()   # thresholds tuned on the val subset with the same negatives
        m = dt.neg_type.isin(["none", neg]).to_numpy()
        y, yv = dt.loc[m, "image_match"].to_numpy(), dv.loc[mv, "image_match"].to_numpy()
        th = tune(yv, logit(Iv[mv], Tv[mv]))
        s = logit(It[m], Tt[m])
        append_jsonl({"data": "BanJachai-26", "negatives": neg, "model": "SigLIP-2 zero-shot", **metrics(y, (s >= th).astype(int), s)}, "ooc.jsonl")
        thp = tune(yv, probe.predict_proba(feats(Iv[mv], Tv[mv]))[:, 1])
        pp = probe.predict_proba(feats(It[m], Tt[m]))[:, 1]
        append_jsonl({"data": "BanJachai-26", "negatives": neg, "model": "SigLIP-2 + linear probe", **metrics(y, (pp >= thp).astype(int), pp)}, "ooc.jsonl")
    d2v, I2v, T2v = cache["v2val"]
    d2, I2, T2 = cache["v2test"]
    th_v2 = tune(d2v["image_match"], logit(I2v, T2v))
    s = logit(I2, T2)
    append_jsonl({"data": "v2", "negatives": "random", "model": "SigLIP-2 zero-shot",
                  **metrics(d2["image_match"], (s >= th_v2).astype(int), s)}, "ooc.jsonl")
    print(pd.read_json(RES / "ooc.jsonl", lines=True)[["data", "negatives", "model", "f1", "auc", "n"]].to_string())


if __name__ == "__main__":
    (RES / "ooc.jsonl").unlink(missing_ok=True)
    main()
