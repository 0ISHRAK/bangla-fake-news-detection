"""BiLSTM / CNN (trained from scratch) and transformer fine-tuning (BanglaBERT, mBERT, XLM-R).

Usage:
  python experiments/run_neural.py MODEL PROTOCOL [--input claim|claim+oracle|claim+retrieved] [--seeds 13,21,42]
MODEL in: bilstm, cnn, banglabert, mbert, xlmr
Each run appends one line per test set to Publish_Paper/results/neural.jsonl and saves
test predictions (seed 42) to Publish_Paper/results/preds/ for McNemar tests.

GPU note (GTX 1650, 4 GB): transformers use fp16 autocast, batch 16, and FROZEN word-embedding
matrices (the 250k-token XLM-R embedding alone would not fit with AdamW states). Same for all three
models, so the comparison stays fair.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, TOK, append_jsonl, eval_sets, metrics, protocol  # noqa: E402

HF = {"banglabert": "csebuetnlp/banglabert", "mbert": "bert-base-multilingual-cased", "xlmr": "FacebookAI/xlm-roberta-base"}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# fp16 autocast is ~3x SLOWER than fp32 on the GTX 1650 (TU117, measured: 2.25 vs 0.73 s/step), so AMP is off
USE_AMP = False
PRED = RES / "preds"
PRED.mkdir(exist_ok=True)


def set_seed(s: int) -> None:
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def texts(df, inp):
    a = df["claim"].tolist()
    if inp == "claim":
        return a, None
    b = df["oracle_evidence" if inp == "claim+oracle" else "evidence"].fillna("").tolist()
    return a, b


# ----------------------------------------------------------------------------- from-scratch models
class Vocab:
    def __init__(self, docs, min_freq=2, max_size=30000):
        c = Counter(w for d in docs for w in re.findall(TOK, d))
        self.itos = ["<pad>", "<unk>"] + [w for w, n in c.most_common(max_size) if n >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, docs, L):
        out = np.zeros((len(docs), L), dtype=np.int64)
        for i, d in enumerate(docs):
            ids = [self.stoi.get(w, 1) for w in re.findall(TOK, d)][:L]
            out[i, : len(ids)] = ids
        return torch.tensor(out)


class BiLSTM(nn.Module):
    def __init__(self, V, E=200, H=128):
        super().__init__()
        self.emb = nn.Embedding(V, E, padding_idx=0)
        self.rnn = nn.LSTM(E, H, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.out = nn.Linear(4 * H, 2)

    def forward(self, x):
        h, _ = self.rnn(self.drop(self.emb(x)))
        mask = (x > 0).unsqueeze(-1).float()
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = (h - 1e4 * (1 - mask)).max(1).values
        return self.out(self.drop(torch.cat([mean, mx], -1)))


class TextCNN(nn.Module):
    def __init__(self, V, E=200, F=128, ks=(2, 3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(V, E, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(E, F, k, padding=k // 2) for k in ks)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(F * len(ks), 2)

    def forward(self, x):
        e = self.drop(self.emb(x)).transpose(1, 2)
        return self.out(self.drop(torch.cat([torch.relu(c(e)).max(-1).values for c in self.convs], -1)))


def run_scratch(kind, tr, va, tests, inp, seed):
    set_seed(seed)
    def join(df):
        a, b = texts(df, inp)
        return a if b is None else [x + " " + y for x, y in zip(a, b)]

    L = 64 if inp == "claim" else 160
    vocab = Vocab(join(tr))
    Xtr, ytr = vocab.encode(join(tr), L), torch.tensor(tr["label"].to_numpy())
    Xva = vocab.encode(join(va), L)
    model = (BiLSTM if kind == "bilstm" else TextCNN)(len(vocab.itos)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state = -1, None
    for ep in range(15):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 32):
            b = perm[i: i + 32]
            loss = nn.functional.cross_entropy(model(Xtr[b].to(DEV)), ytr[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        f = f1_score(va["label"], predict_scratch(model, Xva)[0], average="macro")
        if f > best:
            best, best_state = f, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {name: predict_scratch(model, vocab.encode(join(df), L)) for name, df in tests.items()}, best


@torch.no_grad()
def predict_scratch(model, X):
    model.eval()
    ps = []
    for i in range(0, len(X), 256):
        ps.append(torch.softmax(model(X[i: i + 256].to(DEV)), -1)[:, 1].cpu())
    p = torch.cat(ps).numpy()
    return (p >= 0.5).astype(int), p


# ----------------------------------------------------------------------------- transformers
def run_transformer(kind, tr, va, tests, inp, seed, epochs=3, lr=2e-5, bs=16):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(HF[kind])
    model = AutoModelForSequenceClassification.from_pretrained(HF[kind], num_labels=2).to(DEV)
    model.get_input_embeddings().weight.requires_grad_(False)
    L = 96 if inp == "claim" else 192
    pad_id = tok.pad_token_id

    def enc(df):
        # sort-free dynamic padding: tokenise without padding, pad per batch in batches()
        a, b = texts(df, inp)
        e = tok(a, b, truncation="only_second" if b is not None else True, max_length=L)
        return e["input_ids"]

    Etr, ytr = enc(tr), torch.tensor(tr["label"].to_numpy())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * ((len(ytr) + bs - 1) // bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP and DEV.type == "cuda")
    Eva = enc(va)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), bs):
            b = perm[i: i + bs]
            ids, att = pad([Etr[j] for j in b.tolist()], pad_id)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=USE_AMP and DEV.type == "cuda"):
                out = model(input_ids=ids.to(DEV), attention_mask=att.to(DEV), labels=ytr[b].to(DEV))
            opt.zero_grad()
            scaler.scale(out.loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
        f = f1_score(va["label"], predict_tf(model, Eva, pad_id)[0], average="macro")
        if f > best:
            best, best_state = f, {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = {name: predict_tf(model, enc(df), pad_id) for name, df in tests.items()}
    return res, best, (model, tok)


def pad(seqs, pad_id):
    L = max(len(x) for x in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, x in enumerate(seqs):
        ids[i, : len(x)] = torch.tensor(x)
        att[i, : len(x)] = 1
    return ids, att


@torch.no_grad()
def predict_tf(model, E, pad_id):
    model.eval()
    ps = []
    for i in range(0, len(E), 64):
        ids, att = pad(E[i: i + 64], pad_id)
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=USE_AMP and DEV.type == "cuda"):
            lo = model(input_ids=ids.to(DEV), attention_mask=att.to(DEV)).logits
        ps.append(torch.softmax(lo.float(), -1)[:, 1].cpu())
    p = torch.cat(ps).numpy()
    return (p >= 0.5).astype(int), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("protocol")
    ap.add_argument("--input", default="claim")
    ap.add_argument("--seeds", default="13,21,42,87,100")
    ap.add_argument("--save", default="", help="directory to save the seed-42 model (for LIME)")
    ap.add_argument("--bs", type=int, default=16, help="batch size (8 for claim+evidence pairs on a 4 GB GPU)")
    a = ap.parse_args()
    for seed in [int(s) for s in a.seeds.split(",")]:
        tr, va, te = protocol(a.protocol, seed=42)
        tests = {"test": te, **(eval_sets(a.protocol) if a.input == "claim" else {})}
        t0 = time.time()
        if a.model in ("bilstm", "cnn"):
            res, vf = run_scratch(a.model, tr, va, tests, a.input, seed)
        else:
            res, vf, (model, tok) = run_transformer(a.model, tr, va, tests, a.input, seed, bs=a.bs)
            if a.save and seed == 42:
                model.save_pretrained(a.save)
                tok.save_pretrained(a.save)
            del model
            torch.cuda.empty_cache()
        for tname, (pred, prob) in res.items():
            rec = {"protocol": a.protocol, "test": tname, "model": a.model, "input": a.input, "seed": seed,
                   "val_f1": float(vf), "secs": round(time.time() - t0, 1), **metrics(tests[tname]["label"], pred, prob)}
            append_jsonl(rec, "neural.jsonl")
            print(rec, flush=True)
            if seed == 42:
                np.save(PRED / f"{a.protocol}__{tname}__{a.model}__{a.input}.npy", pred)


if __name__ == "__main__":
    main()
