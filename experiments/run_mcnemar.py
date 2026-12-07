"""McNemar tests (exact binomial on discordant pairs) between models on the same test set (seed-42 predictions).
Writes Publish_Paper/results/mcnemar.json with p-values; keys are LaTeX-macro-safe (no digits)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, protocol, save_json  # noqa: E402

P = RES / "preds"
COMPARE = [
    ("BBvsLRJachai", "BanJachai-26-random__test__banglabert__claim", "BanJachai-26-random__test__LR"),
    ("BBvsXRJachai", "BanJachai-26-random__test__banglabert__claim", "BanJachai-26-random__test__xlmr__claim"),
    ("BBvsMBJachai", "BanJachai-26-random__test__banglabert__claim", "BanJachai-26-random__test__mbert__claim"),
    ("BBvsLRVtwo", "v2-random__test__banglabert__claim", "v2-random__test__LR"),
    ("LRHvsLRJachai", "BanJachai-26-random__test__LR+handcrafted", "BanJachai-26-random__test__LR"),
    ("RetvsClaimJachai", "BanJachai-26-random__test__banglabert__claim+retrieved", "BanJachai-26-random__test__banglabert__claim"),
]
out = {}
for key, a, b in COMPARE:
    fa, fb = P / f"{a}.npy", P / f"{b}.npy"
    if not (fa.exists() and fb.exists()):
        print("missing", key)
        continue
    y = protocol(a.split("__")[0])[2]["label"].to_numpy()
    ca, cb = np.load(fa) == y, np.load(fb) == y
    tab = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
    out[key] = float(mcnemar(tab, exact=True).pvalue)
    print(key, tab, out[key])
save_json(out, "mcnemar.json")
