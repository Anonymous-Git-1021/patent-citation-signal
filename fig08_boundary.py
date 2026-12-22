import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

fig = plt.figure(figsize=(15, 5.2))
gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1], hspace=0.45, wspace=0.28)
axA = fig.add_subplot(gs[:, 0]); axB = fig.add_subplot(gs[0, 1])
axB2 = fig.add_subplot(gs[1, 1]); axC = fig.add_subplot(gs[:, 2])

# (a) Table 5 panel A (pooled PPML, same-firm excluded); labels use the table's rounded multiples
dom = ["Health", "Life", "Physical"]
pat_b, pat_se, pat_lab = np.array([1.282, 0.593, 0.408]), np.array([0.136, 0.155, 0.178]), [3.61, 1.81, 1.50]
sci_b, sci_se = np.array([0.293, 0.003, 0.051]), np.array([0.056, 0.059, 0.043])
x = np.arange(3); w = 0.36
for xs, b, se, hatch, fc, lab in [(x - w/2, sci_b, sci_se, "///", "white", "Scientific"),
                                 (x + w/2, pat_b, pat_se, "", "black", "Patent (excl. same-firm)")]:
    mult, lo, hi = np.exp(b), np.exp(b - 1.96*se), np.exp(b + 1.96*se)
    axA.bar(xs, mult - 1, bottom=1, width=w, color=fc, edgecolor="black", hatch=hatch, label=lab)
    axA.errorbar(xs, mult, yerr=[mult - lo, hi - mult], fmt="none", ecolor="gray", capsize=4, lw=1.5)
    if lab.startswith("Patent"):
        for xi, h, t in zip(xs, hi, pat_lab): axA.text(xi, h * 1.08, f"{t:.2f}×", ha="center", fontweight="bold")
axA.set_yscale("log", base=2); axA.set_ylim(0.8, 8); axA.set_yticks([1, 2, 4, 8])
axA.yaxis.set_major_formatter(ScalarFormatter()); axA.minorticks_off()
axA.axhline(1, color="black", lw=1); axA.set_xticks(x); axA.set_xticklabels(dom)
axA.set_ylabel("Multiple, exp(β)"); axA.set_title("a  Field domain (P1)", loc="left")
axA.legend(frameon=False, loc="upper right")

# (b) Table 5 panels B and C
win = [2, 3, 5, 8, 12, 15]
allc = [3.36, 3.47, 3.14, 2.79, 2.56, 2.44]; exc = [2.41, 2.48, 2.35, 2.21, 2.14, 2.08]
axB.plot(win, allc, "o-", color="black", lw=2, label="All citations")
axB.plot(win, exc, "s--", color="black", mfc="white", lw=2, label="Excl. same-firm")
axB.set_xlim(1, 16); axB.set_xticks(win); axB.set_ylim(1, 4)
axB.set_xlabel("Cumulative citation window (years)"); axB.set_ylabel("Multiple, exp(β)")
axB.set_title("b  Citation window", loc="left"); axB.legend(frameon=False)
ends = [2, 5, 8, 12, 15]; absd = [0.005, 0.063, 0.139, 0.240, 0.164]
axB2.bar(ends, absd, width=1.8, color="lightgray", edgecolor="black")
for e, v in zip(ends, absd): axB2.text(e, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
axB2.set_xlim(1, 16); axB2.set_xticks(ends); axB2.set_ylim(0, 0.3)
axB2.set_xlabel("End of non-cumulative interval (years)"); axB2.set_ylabel("Abs. diff.\n(cit./paper)")

# (c) Table 5 panel D
cats = ["≤25", "25–50", "50–75", ">75"]
axC.plot(cats, [1.55, 1.85, 2.15, 3.13], "o-", color="black", lw=3, label="All papers")
axC.plot(cats, [1.48, 1.54, 2.18, 2.02], "s--", color="dimgray", lw=2, label="With university")
axC.plot(cats, [1.63, 2.94, 2.11, 3.70], "^:", color="gray", mfc="white", lw=2, label="Without university")
axC.set_ylim(1, 4); axC.set_xlabel("Industry-author share (%)"); axC.set_ylabel("Multiple, exp(β)")
axC.set_title("c  Industry share (P2)", loc="left"); axC.legend(frameon=False)

for a in (axA, axB, axB2, axC):
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.savefig("fig08_boundary.png", dpi=300, bbox_inches="tight")
fig.savefig("fig08_boundary.pdf", bbox_inches="tight")
print("saved: fig08_boundary.png / .pdf")
