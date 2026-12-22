# fig11_firm_exclusion.py
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf, os, warnings
warnings.filterwarnings("ignore"); os.makedirs("fig_data", exist_ok=True)
P = pd.read_parquet("panel_with_ids.parquet")
d = P[(P.authors_capped == 0) & P.year.notna() & (P.n_inst.fillna(0) > 0) & (P.domain != "Social")].copy()
d["year"] = d.year.astype(int); d["sid"] = d.sid.astype(int)
d["log_auth"] = np.log1p(d.n_auth); d["log_refs"] = np.log1p(d.n_refs)
d["company_ids"] = d.company_ids.map(lambda x: list(x) if isinstance(x, (list, tuple, np.ndarray)) else [])
CT = "n_countries + log_auth + log_refs + is_oa + C(year) + C(sid)"
ppml = lambda g: smf.glm(f"n_pat_strict ~ has_company + {CT}", data=g, family=sm.families.Poisson()).fit(
    cov_type="cluster", cov_kwds={"groups": g.sid.values}).params["has_company"]
ex = d[d.has_company == 1].explode("company_ids").dropna(subset=["company_ids"])
firm = ex.groupby("company_ids").agg(n_papers=("oaid", "nunique")).sort_values("n_papers", ascending=False)
base = ppml(d); rng = np.random.default_rng(42); rows = [dict(share=0, k=0, rule="baseline", n_co=int(d.has_company.sum()), b=base, sd=np.nan)]
for q in (.01, .05, .10, .25):
    k = max(1, int(len(firm) * q)); top = set(firm.index[:k])
    dk = d[~d.company_ids.map(lambda L: bool(top & set(L)))]
    rows.append(dict(share=q, k=k, rule="most_papers", n_co=int(dk.has_company.sum()), b=ppml(dk), sd=np.nan))
    bs, ns = [], []
    for _ in range(20):
        t = set(rng.choice(firm.index, size=k, replace=False))
        dk = d[~d.company_ids.map(lambda L: bool(t & set(L)))]; bs.append(ppml(dk)); ns.append(int(dk.has_company.sum()))
    rows.append(dict(share=q, k=k, rule="random", n_co=float(np.mean(ns)), b=float(np.mean(bs)), sd=float(np.std(bs, ddof=1))))
R = pd.DataFrame(rows); R.to_csv("fig_data/fig11_firm_exclusion.csv", index=False); print(R.round(4).to_string(index=False))