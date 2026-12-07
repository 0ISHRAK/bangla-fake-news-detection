"""Copy the generated numbers, tables, figures and references of Publish_Paper into the BLP (ACL format) copy.

Run after make_tables.py. The ACL text block is narrower than the IEEE one, so the tables are scaled to fit.
The text of Publish_Paper_BLP/main.tex is separate and is not touched.
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, DST = ROOT / "Publish_Paper", ROOT / "Publish_Paper_BLP"
(DST / "tables").mkdir(parents=True, exist_ok=True)
(DST / "figures").mkdir(exist_ok=True)

shutil.copy(SRC / "numbers.tex", DST / "numbers.tex")
for name in ("pipeline.pdf", "shap_top_words.pdf", "examples.pdf"):
    shutil.copy(SRC / "figures" / name, DST / "figures" / name)
for f in (SRC / "tables").glob("*.tex"):
    t = f.read_text()
    width = r"\textwidth" if r"\begin{table*}" in t else r"\columnwidth"
    t = re.sub(r"(\\begin\{tabular\}.*?\\end\{tabular\})",
               lambda m: "\\resizebox{" + width + "}{!}{%\n" + m.group(1) + "}", t, flags=re.S)
    (DST / "tables" / f.name).write_text(t)
bib = (SRC / "references.bib").read_text()
(DST / "references.bib").write_text(bib.split("@IEEEtranBSTCTL")[0].rstrip() + "\n")
print("synced to", DST)
