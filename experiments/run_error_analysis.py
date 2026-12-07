"""Error analysis of seed-42 predictions on the BanJachai-26 random test split -> Publish_Paper/results/errors.json"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, protocol, save_json  # noqa: E402

_, _, te = protocol("BanJachai-26-random")
POL = re.compile("আওয়ামী|বিএনপি|জামায়াত|জামাত|হাসিনা|এনসিপি|ছাত্রলীগ|শিবির|তারেক|ইউনূস|নির্বাচন|যুবদল|ছাত্রদল")
MEDIA = re.compile("দৃশ্য|ভিডিও|ছবি|ফটো")
te = te.assign(political=te.claim.str.contains(POL), media=te.claim.str.contains(MEDIA))
out = {}
for name in ("banglabert__claim", "LR", "xlmr__claim"):
    f = RES / "preds" / f"BanJachai-26-random__test__{name}.npy"
    if not f.exists():
        continue
    ok = np.load(f) == te.label.to_numpy()
    d = te.assign(ok=ok)
    r = {"acc": float(ok.mean())}
    for col in ("political", "media"):
        r[f"acc_{col}"] = {str(k): float(v) for k, v in d.groupby(col).ok.mean().items()}
        r[f"n_{col}"] = {str(k): int(v) for k, v in d.groupby(col).size().items()}
    r["acc_by_label"] = {("fake" if k == 0 else "real"): float(v) for k, v in d.groupby("label").ok.mean().items()}
    r["acc_fake_by_method"] = {k: float(v) for k, v in d[d.label == 0].groupby("method").ok.mean().items()}
    r["acc_by_source"] = {k: float(v) for k, v in d.groupby("source").ok.mean().items()}
    r["errors_sample"] = d[~d.ok].sample(min(8, (~d.ok).sum()), random_state=0)[["label", "claim"]].values.tolist()
    out[name] = r
save_json(out, "errors.json")
for k, v in out.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != "errors_sample"})
