from common_review import *
P = pd.read_parquet('results_author_selfcite/X_rs.parquet'); P['year'] = P.year.astype(int); rows = []
P["anyp"] = (P.n_ext > 0).astype(float); P["logp"] = np.log1p(P.n_ext)
for tr in ["auth_company", "has_company"]:
    g = P.groupby(["author", "year"]).agg(D=(tr, "max"), anyp=("anyp", "mean"), logp=("logp", "mean")).reset_index()
    a = g.groupby("author")
    for c in ["year", "D", "anyp", "logp"]:
        g[c+"1"] = a[c].shift(1); g[c+"2"] = a[c].shift(2)
    au = pd.factorize(g.author)[0]; n = au.max()+1
    for y in ["anyp", "logp"]:
        for kind in ["effect", "placebo"]:
            ok = g.year - g.year1 == 1
            dy = g[y] - g[y+"1"]
            if kind == "placebo":
                ok &= (g.year1 - g.year2 == 1) & (g.D1 == g.D2)
                dy = g[y+"1"] - g[y+"2"]
            s = g[ok]; dy = dy[ok].to_numpy(); a_ = au[ok.to_numpy()]
            yr = pd.factorize(s.year)[0]; T = yr.max()+1
            cell = (s.D1*2 + s.D).astype(int).to_numpy(); code = yr*4 + cell
            def est(w):
                num = np.bincount(code, w*dy, T*4).reshape(T, 4)
                den = np.bincount(code, w, T*4).reshape(T, 4)
                m = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
                wj = den[:, 1]*(den[:, 0] > 0); wl = den[:, 2]*(den[:, 3] > 0)
                return (wj @ (m[:, 1]-m[:, 0]) + wl @ (m[:, 3]-m[:, 2])) / (wj.sum()+wl.sum())
            point = est(np.ones(len(dy)))
            rng = np.random.default_rng(42)
            boot = [est(np.bincount(rng.integers(0, n, n), minlength=n)[a_].astype(float)) for _ in range(500)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(treatment=tr, outcome=y, kind=kind, est=point, lo=lo, hi=hi,
                             switchers=int(np.isin(cell, [1, 2]).sum())))
R = pd.DataFrame(rows); R.to_csv("results_review/m15_sub_n_ext.csv", index=False)
print(R.round(4).to_string(index=False))
