import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Serif"
fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

NAVY = "#12284c"

def box(x, y, w, h, fc, ec=NAVY, ls="-", lw=1.8, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))

def arrow(p0, p1, ls="-", lw=1.8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16,
                                 color=NAVY, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

def txt(x, y, s, size=12, weight="normal", style="normal", color="black", ha="center"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, fontstyle=style,
            color=color, ha=ha, va="center", linespacing=1.3)

# Title
box(18, 55, 56, 4.2, NAVY, r=1)
txt(46, 57.1, "Theoretical Background and Research Questions", 16, "bold", color="white")

# Left: Industry co-authorship
box(1, 24, 14, 8, "#dbe9f7")
txt(8, 28, "Industry\nCo-authorship", 13, "bold")

# Decomposition container
box(19, 12, 38, 40, "white", lw=2)

# Three components
box(21, 38, 34, 12, NAVY)
txt(38, 46.3, "Researcher Composition", 14, "bold", color="white")
txt(38, 41.6, "stable researcher characteristics\n(adjusted via author fixed effects)", 10.5, style="italic", color="white")

box(21, 25, 34, 11, "#4a77a8")
txt(38, 33.2, "Same-firm Citations", 14, "bold", color="white")
txt(38, 28.2, "(audited firm-name matching)", 10.5, style="italic", color="white")

box(21, 13.5, 34, 9.5, "#dbe9f7")
txt(38, 20.3, "Residual Association", 14, "bold")
txt(38, 16.3, "(after adjusting for the first two components;\nconsistent with open spillover)", 10, style="italic")

# Arrows from industry co-authorship
arrow((15.2, 29), (20.6, 44)); arrow((15.2, 28), (20.6, 30.5)); arrow((15.2, 27), (20.6, 18))

# H2 bracket (decomposition) on the right of the container
ax.plot([58.2, 59.5, 59.5, 58.2], [50, 50, 13.5, 13.5], color=NAVY, lw=1.8)
txt(66, 33.5, "H2", 18, "bold", color=NAVY)
txt(66, 28.5, "Decomposition of the\npatent-citation premium", 10.5, style="italic", color=NAVY)

# Exploratory moderators
box(66, 49.5, 27, 8, "#eef4fb", ls="--", lw=1.4)
txt(79.5, 53.5, "Exploratory moderators of\npatent-citation association\nP1 field domain;\nP2 industry-author share", 9.5, style="italic")

# Technological impact
box(70, 33, 18, 10, "#fdf3dc")
txt(79, 39.5, "Technological\nimpact", 14, "bold")
txt(79, 35, "patent citations", 11, style="italic")
arrow((79, 49.2), (79, 43.4), ls="--", lw=1.4)
arrow((60, 36), (69.6, 38))          # H2 -> patent citations only

# Scientific impact (no H2 arrow: decomposition applies to patent citations)
box(70, 17, 18, 10, "#fdf3dc")
txt(79, 23.5, "Scientific\nimpact", 14, "bold")
txt(79, 19, "scientific citations", 11, style="italic")

# H1 bracket spanning both outcomes
ax.plot([89.5, 91, 91, 89.5], [43, 43, 17, 17], color=NAVY, lw=1.8)
txt(95, 36, "H1", 18, "bold", color=NAVY)
txt(95, 28.5, "Both associations\npositive; patent\nassociation stronger", 9.5, style="italic", color=NAVY, ha="center")

# Additional analysis
box(22, 1, 54, 7.5, "#eef4fb", ls="--", lw=1.4)
box(39, 8.2, 20, 2.6, NAVY, r=0.8)
txt(49, 9.5, "Additional analysis", 10.5, "bold", "italic", "white")
txt(49, 5.6, "Patent–Science Citation Asymmetry", 14, "bold")
txt(49, 2.6, "Change in asymmetry after excluding same-firm citations", 10.5, style="italic")
ax.plot([20, 20], [12, 4.8], color=NAVY, lw=1.4, ls="--")
arrow((20, 4.8), (21.6, 4.8), ls="--", lw=1.4)

fig.savefig("fig01_concept.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("fig01_concept.pdf", bbox_inches="tight", facecolor="white")
print("saved: fig01_concept.png / .pdf")
