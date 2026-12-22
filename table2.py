import pandas as pd, numpy as np
d = pd.read_parquet("d_selfcite.parquet")
T = "has_company"
V = [("Scientific citations","cited_by"),
     ("Patent citations (all)","n_pat_all"),
     ("Patent citations (excl. same-firm, medium rule)","n_ext_medium"),
     ("Industry-author share","share_co"),
     ("Number of countries","n_countries"),
     ("Log authors","log_auth"),
     ("Log references","log_refs"),
     ("Open access (%)","is_oa")]
g = {"Full": d, "Industry": d[d[T]==1], "Not co-authored": d[d[T]==0]}
def f(x, col):
    return f"{100*x[col].mean():.1f}" if col=="is_oa" else f"{x[col].mean():.3f} ({x[col].std():.3f})"
rows = [[n]+[f(x,c) for x in g.values()] for n,c in V]
for n,c in [("Share zero, patent (all) (%)","n_pat_all"),("Share zero, patent (excl.) (%)","n_ext_medium")]:
    rows.append([n]+[f"{100*(x[c]==0).mean():.1f}" for x in g.values()])
out = pd.DataFrame(rows, columns=["Variable"]+[f"{k} (N={len(x):,})" for k,x in g.items()])
print(out.to_string(index=False)); out.to_csv("table2_panelB.csv", index=False)
print("\n점검: n_pat_all - self_medium == n_ext_medium 일치율:", ((d.n_pat_all-d.self_medium).clip(lower=0)==d.n_ext_medium).mean().round(4))
print("n_pat_all 합", int(d.n_pat_all.sum()), "| n_pat_strict 합", int(d.n_pat_strict.sum()), "| n_ext_medium 합", int(d.n_ext_medium.sum()))
