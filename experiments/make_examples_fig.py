"""Fig.: one naive fake headline vs two BanJachai-26 pairs (Bangla rendered with libraqm, with English glosses)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bangla_render import bangla_image
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

OUT = Path(__file__).resolve().parent.parent / "Publish_Paper" / "figures"
ROWS = [
    ("(a) naive fake", "#c0392b", "মতিঝিলে আ.লীগের সংঘাত ভিন্ন ঘটনার",
     "'Motijheel A. League clash different incident's' (fact-check title with verdict words cut out)"),
    ("(b) BJ-26 fake", "#c0392b", "ইন্দোনেশিয়ার আগ্নেয়গিরির ফের অগ্নুৎপাত, ছাই উঠল ৫০ হাজার ফুট উচ্চতায়।",
     "'Indonesian volcano erupts again, ash rises to 50,000 feet.' (Dismislab, 8 Sep)"),
    ("     BJ-26 real", "#2471a3", "আগ্নেয়গিরির অগ্ন্যুৎপাতের কারণে ইন্দোনেশিয়ার ... পাঁচটি বিমানবন্দরে ৩০১টি ফ্লাইট স্থগিত করা হয়েছে।",
     "'Due to the eruption, 301 flights were suspended at five Indonesian airports.' (Prothom Alo, 6 Sep)"),
    ("(c) BJ-26 fake", "#c0392b", "গভীর রাতে বাঁশখালীতে নিষিদ্ধ সংগঠন ছাত্রলীগের মশাল মিছিল",
     "'Late-night torch rally of the banned Chhatra League in Banshkhali' (Rumor Scanner, 17 Aug)"),
    ("     BJ-26 real", "#2471a3", "চট্টগ্রামের বাঁশখালীতে মশালমিছিল করেছেন কার্যক্রম নিষিদ্ধ আওয়ামী লীগ।",
     "'The banned Awami League held a torch rally in Banshkhali, Chattogram.' (Prothom Alo, 14 Aug)"),
]
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.set_xlim(0, 1)
ax.set_ylim(0, len(ROWS) * 2)
ax.axis("off")
for i, (tag, col, bn, en) in enumerate(ROWS):
    y = len(ROWS) * 2 - 1 - 2 * i
    ax.text(0.0, y + 0.35, tag, fontsize=6.2, weight="bold", color=col, va="center")
    maxw = 0.79 * 3.5 * fig.dpi  # available width in display pixels
    z = 0.16
    lines = [bn]
    if bangla_image(bn, size=40).shape[1] * z > maxw:  # wrap into two lines
        w = bn.split()
        lines = [" ".join(w[: len(w) // 2]), " ".join(w[len(w) // 2:])]
    for k, ln in enumerate(lines):
        img = bangla_image(ln, size=40)
        dy = 0.0 if len(lines) == 1 else (0.28 if k == 0 else -0.12)
        ax.add_artist(AnnotationBbox(OffsetImage(img, zoom=min(z, maxw / img.shape[1])), (0.2, y + 0.3 + dy),
                                     frameon=False, box_alignment=(0, 0.5), pad=0))
    ax.text(0.2, y - 0.5, en, fontsize=4.9, style="italic", va="center", wrap=True)
    if i in (0, 2):
        ax.axhline(y - 1.0, color="#bbbbbb", lw=0.5)
fig.savefig(OUT / "examples.pdf", bbox_inches="tight")
fig.savefig(OUT / "examples.png", dpi=300, bbox_inches="tight")
print("saved")
