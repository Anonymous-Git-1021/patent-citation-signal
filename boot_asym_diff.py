import argparse, numpy as np, pandas as pd
from pyfixest.estimation import fepois
from joblib import Parallel, delayed

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--author", default="author")
ap.add_argument("--year", default="year")
ap.add_argument("--treat", default="has_company")
ap.add_argument("--sci", default="cited_by")
ap.add_argument("--pat-all", dest="pat_all", default="n_pat")
ap.add_argument("--pat-excl", dest="pat_excl", default="n_ext")
ap.add_argument("--controls", default="n_countries,log_auth,log_refs,is_oa")
ap.add_argument("--prefilter", action="store_true")
ap.add_argument("--reps", type=int, default=500)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--out", default="boot_asym_diff.csv")
a = ap.parse_args()
CTRL = a.controls.split(",")

def stack_fit(df, pat_col):
    base = df[[a.author, a.year, a.treat] + CTRL].copy()
    s = base.copy(); s["y"] = df[a.sci].values;   s["patent"] = 0
    p = base.copy(); p["y"] = df[pat_col].values; p["patent"] = 1
    L = pd.concat([s, p], ignore_index=True)
    if a.prefilter:
        sums = L.pivot_table(index=a.author, columns="patent", values="y", aggfunc="sum")
        keep = sums.index[(sums[0] > 0) & (sums[1] > 0)]
        L = L[L[a.author].isin(keep)].copy()
    L["T_pat"] = L[a.treat] * L["patent"]
    rhs = [a.treat, "T_pat"]
    for c in CTRL:
        L[c + "_pat"] = L[c] * L["patent"]; L[c + "_sci"] = L[c] * (1 - L["patent"])
        rhs += [c + "_pat", c + "_sci"]
    L["a_k"] = L[a.author].astype(str) + "_" + L["patent"].astype(str)
    L["y_k"] = L[a.year].astype(str) + "_" + L["patent"].astype(str)
    fit = fepois("y ~ " + " + ".join(rhs) + " | a_k + y_k", data=L, vcov="iid")
    return float(fit.coef()["T_pat"])

def estimate(df):
    x, y = stack_fit(df, a.pat_all), stack_fit(df, a.pat_excl)
    return x, y, x - y

def one_rep(groups, ids, seed):
    rng = np.random.default_rng(seed)
    draw = rng.choice(len(ids), size=len(ids), replace=True)
    parts = []
    for i, j in enumerate(draw):
        g = groups[ids[j]].copy(); g[a.author] = f"b{i}"; parts.append(g)
    try: return estimate(pd.concat(parts, ignore_index=True))
    except Exception: return (np.nan, np.nan, np.nan)

df = pd.read_parquet(a.data) if a.data.endswith(".parquet") else pd.read_csv(a.data)
pt = estimate(df)
print(f"[점추정] 전체 인용 {pt[0]:.3f} | 동일기업 제외 {pt[1]:.3f} | 변화량 {pt[2]:.3f}", flush=True)
if a.reps > 0:
    groups = {k: v for k, v in df.groupby(a.author)}; ids = list(groups.keys())
    seeds = np.random.SeedSequence(a.seed).generate_state(a.reps)
    res = Parallel(n_jobs=a.jobs)(delayed(one_rep)(groups, ids, int(s)) for s in seeds)
    out = pd.DataFrame(res, columns=["phi_all", "phi_excl", "diff"]); out.to_csv(a.out, index=False)
    ok = out.dropna(); print(f"[부트스트랩] 유효 {len(ok)}/{a.reps}")
    for c, lab in [("phi_all", "전체 인용"), ("phi_excl", "동일기업 제외"), ("diff", "변화량")]:
        lo, hi = np.percentile(ok[c], [2.5, 97.5]); print(f"  {lab}: 95% 구간 [{lo:.3f}, {hi:.3f}]")
    print(f"  변화량 > 0 비율: {(ok['diff'] > 0).mean():.3f}")
