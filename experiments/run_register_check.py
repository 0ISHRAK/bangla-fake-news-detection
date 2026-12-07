"""Register check (news-style fakes, BanFakeNews-2.0 prediction rates) -> Publish_Paper/results/register_check.json
Uses saved seed-42 predictions; CPU only."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import NEWSSTYLE, ROOT, load_bfn2, protocol  # noqa: E402

P = ROOT / "Publish_Paper" / "results" / "preds"
raw = {}
for line in (ROOT / "data" / "raw_BanJachai-26" / "fake_factchecks.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    raw[r["url"]] = r["title"]
out = {}
_, _, te = protocol("BanJachai-26-random")
y = te.label.to_numpy()
ns = te.url.map(raw).fillna("").str.contains(NEWSSTYLE).to_numpy() & (y == 0)
b = load_bfn2(1000, seed=42)
_, _, ns_te = protocol("BanJachai-26-newsstyle")
yn = ns_te.label.to_numpy()
for m in ("banglabert__claim", "LR", "SVM", "xlmr__claim"):
    r = {}
    f = P / f"BanJachai-26-random__test__{m}.npy"
    if f.exists():
        ok = np.load(f) == y
        r.update(random_split_newsstyle_fakes_n=int(ns.sum()), random_split_newsstyle_fakes_acc=float(ok[ns].mean()),
                 random_split_other_fakes_acc=float(ok[(y == 0) & ~ns].mean()))
    f = P / f"BanJachai-26-random__bfn2-test__{m}.npy"
    if f.exists():
        p = np.load(f)
        r.update(bfn2_share_pred_real_on_real=float((p[b.label == 1] == 1).mean()),
                 bfn2_share_pred_real_on_fake=float((p[b.label == 0] == 1).mean()))
    f = P / f"BanJachai-26-newsstyle__test__{m}.npy"
    if f.exists():
        p = np.load(f)
        r.update(newsstyle_protocol_acc_fake=float((p[yn == 0] == 0).mean()),
                 newsstyle_protocol_acc_real=float((p[yn == 1] == 1).mean()), newsstyle_protocol_n_fake=int((yn == 0).sum()))
    out[m] = r
    print(m, {k: round(v, 3) for k, v in r.items()})
(ROOT / "Publish_Paper" / "results" / "register_check.json").write_text(json.dumps(out, indent=1))
