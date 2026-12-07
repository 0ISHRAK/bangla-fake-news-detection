"""Generate every LaTeX table and number macro of the paper from the result files.

Inputs : data/processed*/, Publish_Paper/results/{classic,neural,ooc}.jsonl, explain.json, mcnemar.json,
         Publish_Paper/notes/claim_extraction_audit.csv
Outputs: Publish_Paper/tables/*.tex, Publish_Paper/numbers.tex
Every number in the paper's text comes from numbers.tex or a table generated here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, ROOT, protocol  # noqa: E402

TAB = ROOT / "Publish_Paper" / "tables"
TAB.mkdir(exist_ok=True)
NUM: dict[str, str] = {}


def f2(x):
    return f"{x:.2f}"


def ms(vals):
    """mean (std) for multi-seed, plain for single."""
    vals = [v for v in vals if v == v]
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f}\\,{{\\scriptsize$\\pm${np.std(vals):.3f}}}"


def data_table():
    rep = json.loads((ROOT / "data" / "processed_BanJachai-26" / "build_report.json").read_text())
    v2 = pd.concat(protocol("v2-random"))
    bj26 = pd.read_csv(ROOT / "data" / "processed_BanJachai-26" / "dataset_BanJachai-26.csv")
    aud = pd.read_csv(ROOT / "Publish_Paper" / "notes" / "claim_extraction_audit.csv")
    NUM.update({
        "NPairs": f"{rep['final_items'] // 2:,}", "NItems": f"{rep['final_items']:,}", "NFakeRaw": f"{rep['fake_raw']:,}",
        "NFakeClaim": f"{rep['fake_with_claim']:,}", "NRealPool": f"{rep['real_pool']:,}",
        "NAudit": str(len(aud)), "AuditPrec": f"{(aud.judgement == 'circulated claim').sum()}",
        "PairSim": f"{rep['pair_similarity_mean']:.2f}",
    })
    w = lambda s: s.str.split().str.len().mean()  # noqa: E731
    rows = [
        ("Items (fake / real)", f"{(v2.label == 0).sum():,} / {(v2.label == 1).sum():,}", f"{(bj26.label == 0).sum():,} / {(bj26.label == 1).sum():,}"),
        ("Fake sources", "RS 822, DL 178", f"RS {rep['final_by_label_source']['Fake|rumorscanner']}, DL {rep['final_by_label_source']['Fake|dismislab']}"),
        ("Real sources", "PA 442, DS 308, DP 238, BBC 12", f"PA {rep['final_by_label_source']['Real|prothomalo']}, DS {rep['final_by_label_source']['Real|dailystar_bangla']}"),
        ("Fake text", "fact-check title + narration", "circulated claim"),
        ("Real text", "headline + lead paragraph", "lead sentence"),
        ("Cleaning", "fake class only", "identical for both"),
        ("Dates (fake / real)", "Jun--Nov / 26--28 Nov", "Jun--Nov / Jun--Nov"),
        ("Words per claim (F / R)", f"{w(v2[v2.label == 0].claim):.1f} / {w(v2[v2.label == 1].claim):.1f}",
         f"{w(bj26[bj26.label == 0].claim):.1f} / {w(bj26[bj26.label == 1].claim):.1f}"),
        ("Evidence", "debunk vs.\\ same article", "BM25, one news pool"),
        ("Images", "raw (shape differs)", "224$\\times$224, de-duplicated"),
    ]
    body = "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in rows)
    (TAB / "data.tex").write_text(r"""\begin{table}[t]
\centering
\caption{The naive dataset vs.\ BanJachai-26. RS = Rumor Scanner, DL = Dismislab, PA = Prothom Alo, DS = Daily Star Bangla, DP = Dhaka Post.}
\label{tab:data}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{p{2.3cm}p{3.3cm}p{2.5cm}}
\toprule
 & \textbf{Naive} & \textbf{BanJachai-26} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def audit_table():
    c = pd.read_json(RES / "classic.jsonl", lines=True)
    c = c[c.test == "test"]

    def get(p, model_prefix):
        r = c[(c.protocol == p) & (c.model.str.startswith(model_prefix))]
        return r.f1.mean() if len(r) else float("nan"), (r.model.iloc[0] if len(r) else "")
    rows = [
        ("One cue word (decision stump)", "Shortcut: one word"),
        ("8 style statistics", "Shortcut: style-only"),
        ("Image width / height", "Shortcut: image width/height"),
        ("Oracle evidence only (TF-IDF+LR)", "Shortcut: oracle-evidence only"),
        ("Retrieved evidence only (TF-IDF+LR)", "Shortcut: retrieved-evidence only"),
        ("Full claim, TF-IDF + LR", "LR"),
    ]
    lines = []
    for name, pref in rows:
        a, ma = get("v2-random", pref)
        b, mb = get("BanJachai-26-random", pref)
        lines.append(f"{name} & {'--' if a != a else f2(a)} & {'--' if b != b else f2(b)} \\\\")
        key = pref.replace("Shortcut: ", "").replace(" ", "").replace("/", "").replace("-", "")
        if a == a:
            NUM[f"A{key}Vtwo"] = f2(a)
        if b == b:
            NUM[f"A{key}Jachai"] = f2(b)
        if pref.startswith("Shortcut: one word"):  # Bangla words cannot go into pdfLaTeX macros: logged only
            print("stump words:", ma, "|", mb)
    (TAB / "audit.tex").write_text(r"""\begin{table}[t]
\centering
\caption{Shortcut audit: macro-F1 of artefact baselines on the test split.}
\label{tab:audit}
\small
\begin{tabular}{lcc}
\toprule
Artefact baseline & Naive & BanJachai-26 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def main_table():
    c = pd.read_json(RES / "classic.jsonl", lines=True)
    n = pd.read_json(RES / "neural.jsonl", lines=True)
    n = n[n.input == "claim"]
    cols = [("v2-random", "test", "v2"), ("BanJachai-26-random", "test", "BanJachai-26"), ("BanJachai-26-lofo-rs2dl", "test", "RS$\\to$DL"),
            ("BanJachai-26-lofo-dl2rs", "test", "DL$\\to$RS"), ("BanJachai-26-temporal", "test", "Temporal"), ("BanJachai-26-newsstyle", "test", "News-style"),
            ("v2-random", "BanJachai-26-test", "v2$\\to$BanJachai-26"), ("BanJachai-26-random", "v2-test", "BanJachai-26$\\to$v2"),
            ("BanJachai-26-random", "bfn2-test", "BanJachai-26$\\to$BFN2")]
    models = [("LR", "c"), ("SVM", "c"), ("NB", "c"), ("RF", "c"), ("LR+handcrafted", "c"),
              ("bilstm", "n"), ("cnn", "n"), ("banglabert", "n"), ("mbert", "n"), ("xlmr", "n")]
    pretty = {"LR+handcrafted": "LR + handcrafted", "bilstm": "BiLSTM", "cnn": "CNN", "banglabert": "BanglaBERT",
              "mbert": "mBERT", "xlmr": "XLM-R"}
    lines, best = [], {}
    for m, kind in models:
        df = c if kind == "c" else n
        cells = []
        for p, t, _ in cols:
            v = df[(df.model == m) & (df.protocol == p) & (df.test == t)].f1.tolist()
            cells.append(ms(v))
            if v:
                best[(m, p, t)] = np.mean(v)
        lines.append(pretty.get(m, m) + " & " + " & ".join(cells) + " \\\\")
        if m in ("LR+handcrafted", "cnn"):
            lines.append("\\midrule")
    for (m, p, t), v in best.items():
        key = {"v2-random|test": "Vtwo", "BanJachai-26-random|test": "Jachai", "BanJachai-26-lofo-rs2dl|test": "RSDL", "BanJachai-26-lofo-dl2rs|test": "DLRS",
               "BanJachai-26-temporal|test": "Temp", "v2-random|BanJachai-26-test": "VtwoJachai", "BanJachai-26-random|bfn2-test": "BFN",
               "BanJachai-26-newsstyle|test": "NS", "BanJachai-26-random|v2-test": "JachaiVtwo"}[f"{p}|{t}"]
        mk = {"LR+handcrafted": "LRH", "banglabert": "BB", "mbert": "MB", "xlmr": "XR", "bilstm": "BL", "cnn": "CNN"}.get(m, m)
        NUM[f"F{mk}{key}"] = f2(v)
    (TAB / "main.tex").write_text(r"""\begin{table*}[t]
\centering
\caption{Macro-F1 on the test sets (mean$\pm$std or seed 42).
RS$\to$DL, DL$\to$RS: leave-one-fact-checker-out. Temporal: train Jun--Sep, test Oct--Nov. BJ-26 (BJ): BanJachai-26; N: naive dataset. News-style: 129 news-imitating pairs. A$\to$B: train on A, test on B (BFN2: BanFakeNews-2.0). --: not run.}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lccccccccc}
\toprule
Model & Naive & BJ-26 & RS$\to$DL & DL$\to$RS & Temporal & News-style & N$\to$BJ & BJ$\to$N & BJ$\to$BFN2 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def evidence_ooc_table():
    ev = pd.read_json(RES / "evidence_classic.jsonl", lines=True)
    n = pd.read_json(RES / "neural.jsonl", lines=True)
    colab = json.loads((RES / "colab_v2_run.json").read_text())
    names = {"v2-random": "naive random", "BanJachai-26-random": "BJ-26 random", "BanJachai-26-lofo-rs2dl": "BJ-26 RS$\\to$DL", "BanJachai-26-temporal": "BJ-26 temporal"}
    keys = {"v2-random": "Vtworandom", "BanJachai-26-random": "Jachairandom", "BanJachai-26-lofo-rs2dl": "JachaiRsdl", "BanJachai-26-temporal": "Jachaitemporal"}
    rows = []
    for p, lab in names.items():
        cells = []
        for inp in ("claim", "claim+retrieved", "claim+oracle"):
            v = ev[(ev.protocol == p) & (ev.input == inp)].f1.tolist()
            cells.append(f2(v[0]) if v else "--")
            if v:
                NUM[f"EvLR{keys[p]}{inp.replace('claim+', '').replace('claim', 'Claim').capitalize()}"] = f2(v[0])
        rows.append(f"TF-IDF+LR, {lab} & " + " & ".join(cells) + " \\\\")
    bb = n[(n.model == "banglabert") & (n.test == "test") & (n.protocol == "BanJachai-26-random")]
    c3 = bb[bb.input == "claim"].f1.tolist()
    r3 = bb[bb.input == "claim+retrieved"].f1.tolist()
    rows.append(f"BanglaBERT, naive random$^\\ast$ & {f2(colab['banglabert_claim']['f1'])} & -- & {f2(colab['banglabert_evidence_nli']['f1'])} \\\\")
    rows.append(f"BanglaBERT, BJ-26 random & {f2(np.mean(c3)) if c3 else '--'} & {f2(np.mean(r3)) if r3 else '--'} & -- \\\\")
    if r3:
        NUM["EvBBJachaiRetrieved"] = f2(np.mean(r3))
    NUM["ColabBBVtwo"] = f2(colab["banglabert_claim"]["f1"])
    NUM["ColabNLIVtwo"] = f2(colab["banglabert_evidence_nli"]["f1"])
    NUM["ColabCrossVtwo"] = f2(colab["banglabert_nli_unseen_dismislab_dhakapost"]["f1"])
    o = pd.read_json(RES / "ooc.jsonl", lines=True) if (RES / "ooc.jsonl").exists() and (RES / "ooc.jsonl").stat().st_size else pd.DataFrame()
    orows = []
    for _, r in o.iterrows():
        orows.append(f"{ {'v2': 'naive', 'BanJachai-26': 'BJ-26'}[r['data']]} & {r['negatives']} & {r['model'].replace('SigLIP-2 ', '').replace('+ ', '')} & {r['f1']:.2f} & {r.get('auc', float('nan')):.2f} \\\\")
        NUM[f"Ooc{r['data'].replace('v2', 'Vtwo').replace('BanJachai-26', 'Jachai')}{r['negatives'].capitalize()}{'Zs' if 'zero' in r['model'] else 'Probe'}"] = f2(r["f1"])
        NUM[f"OocAuc{r['data'].replace('v2', 'Vtwo').replace('BanJachai-26', 'Jachai')}{r['negatives'].capitalize()}{'Zs' if 'zero' in r['model'] else 'Probe'}"] = f2(r["auc"])
    ft = colab["siglip2_finetuned_clean_ooc"]
    orows.append(f"naive$^\\ast$ & random & fine-tuned & {ft['f1']:.2f} & {ft['auc']:.2f} \\\\")
    NUM["ColabOocFt"] = f2(ft["f1"])
    NUM["ColabOocFtAuc"] = f2(ft["auc"])
    (TAB / "evidence_ooc.tex").write_text(r"""\begin{table}[t]
\centering
\caption{(a) Evidence (macro-F1). Oracle = fact-checker's text (upper bound). (b) SigLIP-2 out-of-context detection on real news items. BJ-26: BanJachai-26. $^\ast$Colab run, seed 42.}
\label{tab:evooc}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccc}
\toprule
(a) Model, data & claim & + retrieved & + oracle \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}\\[4pt]
\begin{tabular}{lllcc}
\toprule
(b) Data & Negatives & Model & F1 & AUC \\
\midrule
""" + "\n".join(orows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def error_numbers():
    p = RES / "errors.json"
    if not p.exists():
        return
    e = json.loads(p.read_text())
    tag = {"banglabert__claim": "BB", "LR": "LR", "xlmr__claim": "XR"}
    for k, v in e.items():
        t = tag[k]
        NUM[f"Err{t}AccPol"] = f"{100 * v['acc_political']['True']:.0f}\\%"
        NUM[f"Err{t}AccNonPol"] = f"{100 * v['acc_political']['False']:.0f}\\%"
        NUM[f"Err{t}AccMedia"] = f"{100 * v['acc_media']['True']:.0f}\\%"
        NUM[f"Err{t}AccFake"] = f"{100 * v['acc_by_label']['fake']:.0f}\\%"
        NUM[f"Err{t}AccReal"] = f"{100 * v['acc_by_label']['real']:.0f}\\%"
        for meth, a in v["acc_fake_by_method"].items():
            NUM[f"Err{t}Meth{meth.replace('_', '').capitalize()}"] = f"{100 * a:.0f}\\%"


def explain_numbers():
    p = RES / "explain.json"
    if not p.exists():
        return
    e = json.loads(p.read_text())
    lime = {k: v for k, v in e.items() if k.startswith("lime")}
    if lime:
        v2 = next(v for k, v in lime.items() if "v2" in k)
        bj26 = next(v for k, v in lime.items() if "BanJachai-26" in k)
        NUM["LimeSentence"] = (f"LIME on BanglaBERT ({bj26['items']} random test claims, top-5 tokens each) agrees: cue words make up "
                               f"{round(v2['cue_share_top5'] * v2['items'] * 5)} of the {v2['items'] * 5} top tokens on the naive data and only {round(bj26['cue_share_top5'] * bj26['items'] * 5)} of {bj26['items'] * 5} on BanJachai-26.")
    else:
        NUM["LimeSentence"] = ""
    for k, v in e.items():
        tag = ("Shap" if k.startswith("shap") else "Lime") + ("Vtwo" if "v2" in k else "Jachai")
        share = v.get("cue_share_all", v.get("cue_share_top5"))
        NUM[f"{tag}Cue"] = f"{100 * share:.0f}\\%"
        if "cue_in_top20" in v:
            NUM[f"{tag}CueTop"] = str(v["cue_in_top20"])
    m = RES / "mcnemar.json"
    if m.exists():
        for k, v in json.loads(m.read_text()).items():
            NUM[f"Mc{k}"] = f"$p={v:.2f}$" if v >= 0.001 else "$p<0.001$"


if __name__ == "__main__":
    data_table()
    for fn in (audit_table, main_table, evidence_ooc_table, explain_numbers, error_numbers):
        try:
            fn()
        except Exception as ex:  # tables whose results are not ready yet
            print("skip", fn.__name__, ex)
    # any number macro used in the text but not produced (run missing) becomes "--" and is reported
    import re as _re
    used = set()
    for f in (ROOT / "Publish_Paper" / "sections").glob("*.tex"):
        used |= set(_re.findall(r"\\((?:F|A|Ev|Ooc|Mc|Err|Shap|Lime|Colab|N)[A-Z][A-Za-z]*)", f.read_text()))
    known_latex = {"Novelty", "NFakeRaw"}
    for k in sorted(used - set(NUM)):
        if k not in known_latex:
            print("MISSING NUMBER:", k)
            NUM[k] = "--"
    (ROOT / "Publish_Paper" / "numbers.tex").write_text(
        "% generated by experiments/make_tables.py -- do not edit by hand\n" +
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n")
    print(len(NUM), "numbers;", sorted(NUM))
