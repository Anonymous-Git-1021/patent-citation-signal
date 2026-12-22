import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

boxes = [
 ("OpenAlex", "(field-stratified\nsample)", "83,898", "Industry-\naffiliated papers\noversampled"),
 ("With\naffiliation\ninformation", "", "58,620", "28,456 industry;\n30,164 others\n≈95 fields"),
 ("Reliance\non Science", "(patent–paper\nlinks)", "37,208", "citation pairs\n(confidence\nscore = 10);\n27,767 industry-\ncoauthored"),
 ("Lens", "(assignee\nnames)", "31,906 /\n31,956", "records\nretrieved /\nrequested"),
 ("Audit sample", "(two raters)", "500 pairs", "494 labeled by\nboth raters"),
]
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")
w, gap, ydiv = 0.168, 0.04, 0.55
for i, (t, sub, num, desc) in enumerate(boxes):
    x0 = i * (w + gap); xc = x0 + w / 2
    ax.add_patch(FancyBboxPatch((x0, 0.04), w, 0.92, boxstyle="round,pad=0,rounding_size=0.02",
                                fc="white", ec="black", lw=2))
    ax.plot([x0, x0 + w], [ydiv, ydiv], color="black", lw=1.6)
    ax.text(xc, 0.84 if sub else 0.79, t, ha="center", va="center", fontsize=12, fontweight="bold")
    if sub: ax.text(xc, 0.64, sub, ha="center", va="center", fontsize=10, style="italic")
    ax.text(xc, 0.40, num, ha="center", va="center", fontsize=15, fontweight="bold", linespacing=1.1)
    ax.text(xc, 0.21, desc, ha="center", va="center", fontsize=9.5)
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x0 + w + gap, ydiv), xytext=(x0 + w, ydiv),
                    arrowprops=dict(arrowstyle="-|>", lw=2, color="black"))
fig.savefig("fig02_sample_flow.png", dpi=300, bbox_inches="tight")
fig.savefig("fig02_sample_flow.pdf", bbox_inches="tight")
print("저장: fig02_sample_flow.png / .pdf")
