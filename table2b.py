import pandas as pd, numpy as np
d = pd.read_parquet("d_selfcite.parquet"); T = "has_company"
d["ind_share"] = d.n_company_authors / d.n_auth.replace(0, np.nan)
print("n_pat_strict 합", int(d.n_pat_strict.sum()), "| self_medium 합", int(d.self_medium.sum()), "| n_ext_medium 합", int(d.n_ext_medium.sum()))
print("n_pat_strict - self_medium == n_ext_medium 일치율:", ((d.n_pat_strict-d.self_medium).clip(lower=0)==d.n_ext_medium).mean().round(4))
g = {"Full": d, "Industry": d[d[T]==1], "Not co-authored": d[d[T]==0]}
fm = lambda x,c: f"{x[c].mean():.3f} ({x[c].std():.3f})"
rows = []
for n,c in [("Patent citations (all)","n_pat_strict"),("Patent citations (excl. same-firm)","n_ext_medium")]:
    rows.append([n]+[fm(x,c) for x in g.values()])
    rows.append([f"  share zero (%)"]+[f"{100*(x[c]==0).mean():.1f}" for x in g.values()])
rows.append(["Industry-author share (industry papers only)", "", fm(g["Industry"],"ind_share"), "0 by definition"])
out = pd.DataFrame(rows, columns=["Variable"]+list(g)); print(out.to_string(index=False))
print("\n가중 평균(w), 참고:", {c: round(np.average(d[c], weights=d.w),3) for c in ["cited_by","n_pat_strict","n_ext_medium"]})
