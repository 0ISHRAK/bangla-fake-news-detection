"""Explainability (proposal RQ: which words drive the decision?).

1) SHAP (LinearExplainer) for TF-IDF + LR trained on the naive v2 split vs the debiased BanJachai-26 split.
2) LIME for fine-tuned BanglaBERT (seed-42 models saved by run_neural.py --save).
Both report the "cue share": the fraction of attribution mass on source/genre cue words
(CUE_LEXICON in common.py: ভিডিও, ছবি, ফেসবুক, দাবি, weekdays, ...).
Outputs: Publish_Paper/results/explain.json and Publish_Paper/figures/shap_top_words.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import CUE_LEXICON, RES, ROOT, TOK, protocol, save_json  # noqa: E402

FIG = ROOT / "Publish_Paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def shap_part(out):
    import shap
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tops = {}
    for p in ("v2-random", "BanJachai-26-random"):
        tr, _, te = protocol(p)
        vec = TfidfVectorizer(token_pattern=TOK, sublinear_tf=True, min_df=2)
        Xtr, Xte = vec.fit_transform(tr["claim"]), vec.transform(te["claim"])
        lr = LogisticRegression(max_iter=3000, C=4.0).fit(Xtr, tr["label"])
        ex = shap.LinearExplainer(lr, shap.maskers.Independent(Xtr, max_samples=500))
        sv = ex.shap_values(Xte)
        sv = sv.toarray() if hasattr(sv, "toarray") else np.asarray(sv)
        names = vec.get_feature_names_out()
        imp = np.abs(sv).mean(0)
        direction = np.sign(lr.coef_[0])
        cue = np.array([bool(CUE_LEXICON.search(w)) for w in names])
        order = np.argsort(-imp)[:15]
        tops[p] = [(names[i], float(imp[i]), "real" if direction[i] > 0 else "fake") for i in order]
        out[f"shap_{p}"] = {"cue_share_all": float(imp[cue].sum() / imp.sum()),
                            "cue_in_top20": int(cue[np.argsort(-imp)[:20]].sum()), "top15": tops[p]}
    plot_shap(tops)


def plot_shap(tops):
    import json as _json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bangla_render import put_label
    gl_path = Path(__file__).parent / "glosses.json"
    gloss = _json.loads(gl_path.read_text()) if gl_path.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2))
    for ax, p, title in zip(axes, ("v2-random", "BanJachai-26-random"), ("(a) naive data", "(b) BanJachai-26")):
        w = tops[p][:10][::-1]
        vals = [x[1] for x in w]
        ax.barh(range(len(w)), vals, color=["#c0392b" if x[2] == "fake" else "#2471a3" for x in w])
        ax.set_yticks(range(len(w)))
        ax.set_yticklabels([""] * len(w))
        for i, x in enumerate(w):
            put_label(ax, x[0], (-0.04, i), xycoords=("axes fraction", "data"), zoom=0.18)
            ax.text(x[1] + max(vals) * 0.02, i, gloss.get(x[0], ""), va="center", fontsize=7, style="italic")
        ax.set_xlim(0, max(vals) * 2.1)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("mean |SHAP value|", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        ax.locator_params(axis="x", nbins=3)
    fig.text(0.5, -0.02, "red: towards fake;  blue: towards real", ha="center", fontsize=7.5)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG / "shap_top_words.pdf", bbox_inches="tight")
    fig.savefig(FIG / "shap_top_words.png", dpi=300, bbox_inches="tight")
    save_json(tops, "shap_tops.json")


def lime_part(out, n_items=30, n_samples=200):
    import torch
    from lime.lime_text import LimeTextExplainer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for p in ("v2-random", "BanJachai-26-random"):
        mdir = Path.home() / ".cache" / "bfn_models" / f"banglabert_{p}"
        if not mdir.exists():
            continue
        tok = AutoTokenizer.from_pretrained(mdir)
        model = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()

        @torch.no_grad()
        def f(texts):
            ps = []
            for i in range(0, len(texts), 64):
                x = tok(texts[i: i + 64], truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
                ps.append(torch.softmax(model(**x).logits.float(), -1).cpu().numpy())
            return np.vstack(ps)
        _, _, te = protocol(p)
        te = te.sample(n_items, random_state=0)
        ex = LimeTextExplainer(class_names=["fake", "real"], split_expression=r"\s+", bow=True, random_state=0)
        cue_hits, total, examples = 0, 0, []
        for t in te["claim"]:
            e = ex.explain_instance(t, f, num_features=5, num_samples=n_samples)
            words = [w for w, _ in e.as_list()]
            cue_hits += sum(bool(CUE_LEXICON.search(w)) for w in words)
            total += len(words)
            if len(examples) < 3:
                examples.append({"text": t[:200], "top": e.as_list()})
        out[f"lime_{p}"] = {"items": n_items, "cue_share_top5": cue_hits / max(total, 1), "examples": examples}
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        import json
        plot_shap(json.loads((RES / "shap_tops.json").read_text()))
        sys.exit()
    res = {}
    shap_part(res)
    if "--lime" in sys.argv:
        lime_part(res)
    save_json(res, "explain.json")
    print({k: {kk: vv for kk, vv in v.items() if kk != "examples" and kk != "top15"} for k, v in res.items()})
