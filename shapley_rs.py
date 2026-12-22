import numpy as np, pandas as pd
OUT = "results_author_selfcite"

point = pd.read_csv(f"{OUT}/decomp_common.csv")["계수"].to_numpy()
boot = pd.read_csv(f"{OUT}/decomp_boot.csv")[["B1","B2","B3","B4"]].to_numpy()

def shapley(b):
    B1, B2, B3, B4 = b.T
    total = B1 - B4
    res = ((B1 - B3) + (B2 - B4)) / 2
    firm = ((B1 - B2) + (B3 - B4)) / 2
    return {"total_change": total,
            "researcher_change": res, "samefirm_change": firm,
            "researcher_share": res / total, "samefirm_share": firm / total}

p, b = shapley(point), shapley(boot)
rows = [(k, p[k], *np.percentile(b[k], [2.5, 97.5])) for k in p]
t = pd.DataFrame(rows, columns=["component","estimate","ci_low","ci_high"])

print("point B1-B4:", point.round(3))
print("bootstrap replications:", len(boot))
print(t.round(3).to_string(index=False))
t.to_csv(f"{OUT}/shapley.csv", index=False)
