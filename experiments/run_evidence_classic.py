"""RQ2 evidence (CPU): TF-IDF + LR on claim only, claim + retrieved evidence, claim + oracle evidence.
Claim (word+char TF-IDF, as in run_classic) and evidence (word TF-IDF) get separate vocabularies (concatenated features), like a sentence pair.
Writes Publish_Paper/results/evidence_classic.jsonl."""
from __future__ import annotations

import sys
from pathlib import Path

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, TOK, append_jsonl, metrics, protocol  # noqa: E402
from run_classic import tfidf  # same claim features as the main table (word + char n-grams)  # noqa: E402

OUT = "evidence_classic.jsonl"
(RES / OUT).unlink(missing_ok=True)
for p in ("v2-random", "BanJachai-26-random", "BanJachai-26-lofo-rs2dl", "BanJachai-26-temporal"):
    tr, _, te = protocol(p)
    vc = tfidf().fit(tr["claim"])
    inputs = {"claim": None, "claim+oracle": "oracle_evidence"}
    if "evidence" in tr and p.startswith("BanJachai-26"):
        inputs["claim+retrieved"] = "evidence"
    for name, col in inputs.items():
        if col is None:
            Xtr, Xte = vc.transform(tr["claim"]), vc.transform(te["claim"])
        else:
            ve = TfidfVectorizer(token_pattern=TOK, ngram_range=(1, 2), sublinear_tf=True).fit(tr[col])
            Xtr = hstack([vc.transform(tr["claim"]), ve.transform(tr[col])]).tocsr()
            Xte = hstack([vc.transform(te["claim"]), ve.transform(te[col])]).tocsr()
        m = LogisticRegression(max_iter=3000, C=4.0).fit(Xtr, tr["label"])
        rec = {"protocol": p, "input": name, "model": "TF-IDF+LR", **metrics(te["label"], m.predict(Xte), m.predict_proba(Xte)[:, 1])}
        append_jsonl(rec, OUT)
        print(p, name, round(rec["f1"], 3))
