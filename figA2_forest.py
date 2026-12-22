import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("results_v3/s3_field_coefs.csv")
d = d.dropna(subset=["b_ext", "se_ext"]).sort_values("b_ext", ascending=False).reset_index(drop=True)
mk = {"Health": ("o", "#111111"), "Life": ("s", "white"), "Physical": ("^", "#777777")}

fig, ax = plt.subplots(figsize=(5.2, 7.5))
ax.axvspan(-0.469, 2.282, color="#ebebeb", zorder=0)
ax.axvline(0.907, color="k", ls="--", lw=1.3)
ax.axvline(0, color="k", lw=1.2)
for i, r in d.iterrows():
    m, c = mk.get(str(r["domain"]), ("o", "#111111"))
    ax.errorbar(r["b_ext"], len(d) - i, xerr=1.96 * r["se_ext"], fmt=m, mfc=c, mec="black",
                ecolor="#777777", lw=.8, ms=4, mew=1, zorder=3)
ax.plot([], [], "k--", label="REML mean 0.907")
ax.fill_between([], [], [], color="#ebebeb", label="Prediction interval")
for k, (m, c) in mk.items():
    ax.plot([], [], m, mfc=c, mec="black", label=k)
ax.set_yticks([])
ax.set_ylabel(f"{len(d)} subfields, ordered by coefficient (rank not interpreted)")
ax.set_xlabel("Patent coefficient, same-firm citations excluded (log points)")
ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(.5, 1.08))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig("figA2_field_forest.png", dpi=300)
plt.savefig("figA2_field_forest.pdf")
print("저장 완료:", len(d), "개 분야")
