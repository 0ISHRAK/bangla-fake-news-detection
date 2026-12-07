"""Classic ML models, hybrid handcrafted-feature model and shortcut (artefact) baselines.

Writes Publish_Paper/results/classic.jsonl (one record per model x protocol x test set),
plus predictions for McNemar tests in Publish_Paper/results/preds/.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RES, TOK, append_jsonl, eval_sets, handcrafted, metrics, protocol  # noqa: E402

OUT = "classic.jsonl"
PRED = RES / "preds"
PRED.mkdir(exist_ok=True)


def tfidf():
    return FeatureUnion([
        ("w", TfidfVectorizer(token_pattern=TOK, ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=50000)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=80000)),
    ])


def models(seed):
    return {
        "LR": LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced"),
        "SVM": LinearSVC(C=0.5, class_weight="balanced"),
        "NB": ComplementNB(alpha=0.3),
        "RF": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed, class_weight="balanced"),
    }


def score(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def run_protocol(pname: str) -> None:
    tr, va, te = protocol(pname)
    tests = {"test": te, **eval_sets(pname)}
    vec = tfidf().fit(tr["claim"])
    Xtr = vec.transform(tr["claim"])
    seeds = [42] if pname != "v2-random" and not pname.startswith("BanJachai-26-random") else [13, 21, 42, 87, 100]
    for mname in ("LR", "SVM", "NB", "RF"):
        for seed in (seeds if mname == "RF" else [42]):
            m = models(seed)[mname].fit(Xtr, tr["label"])
            for tname, tdf in tests.items():
                X = vec.transform(tdf["claim"])
                p = m.predict(X)
                rec = {"protocol": pname, "test": tname, "model": mname, "seed": seed, **metrics(tdf["label"], p, score(m, X))}
                append_jsonl(rec, OUT)
                if seed == 42:
                    np.save(PRED / f"{pname}__{tname}__{mname}.npy", p)
    # hybrid: TF-IDF + handcrafted features (proposal RQ2)
    sc = StandardScaler().fit(handcrafted(tr["claim"]))
    hx = lambda d: csr_matrix(sc.transform(handcrafted(d["claim"])))  # noqa: E731
    m = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced").fit(hstack([Xtr, hx(tr)]).tocsr(), tr["label"])
    for tname, tdf in tests.items():
        X = hstack([vec.transform(tdf["claim"]), hx(tdf)]).tocsr()
        p = m.predict(X)
        np.save(PRED / f"{pname}__{tname}__LR+handcrafted.npy", p)
        append_jsonl({"protocol": pname, "test": tname, "model": "LR+handcrafted", "seed": 42,
                      **metrics(tdf["label"], p, m.predict_proba(X)[:, 1])}, OUT)
    # handcrafted only (style floor)
    m = LogisticRegression(max_iter=5000).fit(sc.transform(handcrafted(tr["claim"])), tr["label"])
    for tname, tdf in tests.items():
        X = sc.transform(handcrafted(tdf["claim"]))
        append_jsonl({"protocol": pname, "test": tname, "model": "Shortcut: style-only", "seed": 42,
                      **metrics(tdf["label"], m.predict(X), m.predict_proba(X)[:, 1])}, OUT)
    # single best cue word (decision stump on presence of one word, chosen on train)
    cv = TfidfVectorizer(token_pattern=TOK, use_idf=False, norm=None, binary=True, min_df=10).fit(tr["claim"])
    B = cv.transform(tr["claim"]).toarray().astype(bool)
    y = tr["label"].to_numpy()
    acc_present_fake = ((~B) == y[:, None]).mean(0)  # word present -> fake
    acc_present_real = (B == y[:, None]).mean(0)
    j1, j2 = acc_present_fake.argmax(), acc_present_real.argmax()
    word, rule_fake = (cv.get_feature_names_out()[j1], True) if acc_present_fake[j1] >= acc_present_real[j2] else (cv.get_feature_names_out()[j2], False)
    for tname, tdf in tests.items():
        has = tdf["claim"].str.contains(word, regex=False).to_numpy()
        p = (~has).astype(int) if rule_fake else has.astype(int)
        append_jsonl({"protocol": pname, "test": tname, "model": f"Shortcut: one word ({word})", "seed": 42,
                      **metrics(tdf["label"], p)}, OUT)
    # evidence-only and image-size floors (where available)
    if "oracle_evidence" in tr:
        ve = TfidfVectorizer(token_pattern=TOK, ngram_range=(1, 2), sublinear_tf=True).fit(tr["oracle_evidence"])
        m = LogisticRegression(max_iter=3000).fit(ve.transform(tr["oracle_evidence"]), tr["label"])
        p = m.predict(ve.transform(te["oracle_evidence"]))
        append_jsonl({"protocol": pname, "test": "test", "model": "Shortcut: oracle-evidence only", "seed": 42, **metrics(te["label"], p)}, OUT)
    if "evidence" in tr and pname.startswith("BanJachai-26"):
        ve = TfidfVectorizer(token_pattern=TOK, ngram_range=(1, 2), sublinear_tf=True).fit(tr["evidence"])
        m = LogisticRegression(max_iter=3000).fit(ve.transform(tr["evidence"]), tr["label"])
        p = m.predict(ve.transform(te["evidence"]))
        append_jsonl({"protocol": pname, "test": "test", "model": "Shortcut: retrieved-evidence only", "seed": 42, **metrics(te["label"], p)}, OUT)

    def wh(d):
        s = [Image.open(f).size for f in d["image_full"]]
        return np.array([[w, h, w / h] for w, h in s])
    rf = RandomForestClassifier(300, random_state=0).fit(wh(tr), tr["label"])
    append_jsonl({"protocol": pname, "test": "test", "model": "Shortcut: image width/height", "seed": 42,
                  **metrics(te["label"], rf.predict(wh(te)))}, OUT)


if __name__ == "__main__":
    if len(sys.argv) == 1:  # full run starts from scratch; a single protocol is appended
        (RES / OUT).unlink(missing_ok=True)
    for p in sys.argv[1:] or ["v2-random", "BanJachai-26-random", "BanJachai-26-lofo-rs2dl", "BanJachai-26-lofo-dl2rs", "BanJachai-26-temporal"]:
        print("==", p, flush=True)
        run_protocol(p)
    df = pd.read_json(RES / OUT, lines=True)
    print(df.groupby(["protocol", "test", "model"])[["f1", "acc"]].mean().round(3).to_string())
