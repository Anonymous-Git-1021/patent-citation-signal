from common_review import *
d = pd.read_parquet('results_author_selfcite/X_rs.parquet').reset_index(drop=True); rows = []
num = ["n_countries", "log_auth", "log_refs", "is_oa"]
F = pd.get_dummies(d[["year", "sid"]].astype(str), drop_first=True, dtype=float)
dm = lambda M: (M - M.groupby(d.author).transform("mean")).to_numpy(float)
T = dm(d[["has_company"]]); Z = dm(pd.concat([d[num], F], axis=1))
for y in ["n_pat", "n_ext"]:
    Y = dm((d[[y]] > 0).astype(float))[:, 0]
    def reg(M):
        b = np.linalg.lstsq(M, Y, rcond=None)[0]; e = Y - M @ b
        return b[0], 1 - (e @ e) / (Y @ Y)
    b0, r0 = reg(T); b1, r1 = reg(np.column_stack([T, Z]))
    for k in [1.3, 2.0]:
        rmax = min(k*r1, 1)
        delta = b1*(r1-r0) / ((b0-b1)*(rmax-r1))
        star = b1 - (b0-b1)*(rmax-r1)/(r1-r0)
        rows.append(dict(outcome=y, rmax_mult=k, b_short=b0, b_long=b1, r2_short=r0, r2_long=r1,
                         delta_approx=delta, beta_star_delta1=star))
R = pd.DataFrame(rows); R.to_csv("results_review/m18_oster_1019.csv", index=False)
print(R.round(4).to_string(index=False))
