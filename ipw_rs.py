import os, numpy as np, pandas as pd
from joblib import Parallel, delayed

OUT = "results_author_selfcite"
BOOT = int(os.environ.get("BOOT", 500)); NJOBS = int(os.environ.get("NJOBS", 4)); SEED = 42
XV = ["has_company", "n_countries", "log_auth", "log_refs", "is_oa"]

X = pd.read_parquet(f"{OUT}/X_rs.parquet")
s = X.groupby("author")[["n_pat", "n_ext"]].transform("sum")
C = X[(s.n_pat > 0) & (s.n_ext > 0)]

# ---------- 모집단: 전체 switcher (select_authors.py와 같은 필터) ----------
P = pd.read_parquet("results_author_fe_v2/panel_author_paper.parquet")
P = P[(P.authors_capped == 0) & P.year.notna() & P.sid.notna() & (P.n_auth >= 1)]
n = P.groupby("author").oaid.transform("size"); P = P[(n >= 3) & (n <= n.quantile(.995))].copy()
g = P.groupby("author").auth_company.agg(["min", "max"])
P = P[P.author.isin(g.index[(g["min"] == 0) & (g["max"] == 1)])]
P["lc"] = np.log1p(P.cited_by); P["lr"] = np.log1p(P.n_refs); P["la"] = np.log(P.n_auth)
A = P.groupby("author").agg(np_=("oaid", "size"), share=("has_company", "mean"), lc=("lc", "mean"),
     lr=("lr", "mean"), la=("la", "mean"), nc=("n_countries", "mean"), oa=("is_oa", "mean"), yr=("year", "mean"))
A["np_"] = np.log(A.np_)
fld = P.groupby("author").field.agg(lambda v: v.mode().iat[0] if v.notna().any() else "NA")
in_c = A.index.isin(C.author.unique())
fld = fld.where(fld.map(fld[in_c].value_counts()).fillna(0) >= 30, "Other")
Z = pd.concat([(A - A.mean()) / A.std(), pd.get_dummies(fld, drop_first=True, dtype=float)], axis=1)
Z = Z.loc[A.index].astype(float)
print(f"switcher {len(A):,}명 | 분해 표본 중 포함 {in_c.sum():,}명", flush=True)

def logit(M, y):
    M = np.column_stack([np.ones(len(M)), M]); b = np.zeros(M.shape[1])
    R = 1e-4 * np.eye(M.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(M @ b, -30, 30)))
        step = np.linalg.solve((M * (p * (1 - p))[:, None]).T @ M + R, M.T @ (y - p) - R @ b)
        b += step
        if np.abs(step).max() < 1e-8: break
    return 1 / (1 + np.exp(-np.clip(M @ b, -30, 30)))

def weights(Zm, flag):
    w = 1 / logit(Zm, flag.astype(float))[flag]
    w = np.minimum(w, np.quantile(w, .99))
    return w / w.mean()

def demean(M, codes, w):
    M = M.copy(); den = [np.bincount(c, w) for c in codes]
    for _ in range(5000):
        big = 0
        for c, d in zip(codes, den):
            for j in range(M.shape[1]):
                m = np.bincount(c, w * M[:, j]) / d
                M[:, j] -= m[c]; big = max(big, np.abs(m).max())
        if big < 1e-8: return M
    raise RuntimeError("demean 미수렴")

def ppml(d, y, fe):
    while True:  # 결과 합이 0인 고정효과 집단 제거
        n0 = len(d)
        for f in fe: d = d[d.groupby(f)[y].transform("sum") > 0]
        if len(d) == n0: break
    codes = [pd.factorize(d[f])[0] for f in fe]
    Y = d[y].to_numpy(float); M0 = d[XV].to_numpy(float); w = d.w.to_numpy(float)
    mu = (Y + Y.mean()) / 2; eta = np.log(mu); old = np.full(len(XV), np.inf)
    for _ in range(200):
        z = eta + (Y - mu) / mu; W = w * mu
        M = demean(np.column_stack([z, M0]), codes, W); q = np.sqrt(W)
        b = np.linalg.lstsq(M[:, 1:] * q[:, None], M[:, 0] * q, rcond=None)[0]
        eta = np.clip(z - (M[:, 0] - M[:, 1:] @ b), -30, 30); mu = np.exp(eta)
        if np.abs(b - old).max() < 1e-7: return b[0]
        old = b
    raise RuntimeError("PPML 미수렴")

def lpm(d, y, fe):
    codes = [pd.factorize(d[f])[0] for f in fe]
    M = demean(np.column_stack([(d[y] > 0).to_numpy(float), d[XV].to_numpy(float)]), codes, np.ones(len(d)))
    return np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0][0]

SPEC = [("n_pat", ["year", "sid"]), ("n_ext", ["year", "sid"]),
        ("n_pat", ["author", "year"]), ("n_ext", ["author", "year"])]

def decomp(d):
    B1, B2, B3, B4 = [ppml(d, y, fe) for y, fe in SPEC]
    res = ((B1 - B3) + (B2 - B4)) / 2
    return dict(B1=B1, B2=B2, B3=B3, B4=B4, researcher_share=res / (B1 - B4))

def extensive(d):
    return {f"LPM_{y}_{'authorFE' if 'author' in fe else 'pooled'}": lpm(d, y, fe) for y, fe in SPEC}

# ---------- 점추정 ----------
w = pd.Series(weights(Z.to_numpy(), in_c), index=A.index[in_c])
Cw = C.assign(w=C.author.map(w)); assert Cw.w.notna().all()
point = {**{f"raw_{k}": v for k, v in decomp(C.assign(w=1.0)).items()},
         **{f"ipw_{k}": v for k, v in decomp(Cw).items()}, **extensive(X)}
print("\n[재현 확인] 비가중 B1~B4:", [round(point[f"raw_B{i}"], 3) for i in range(1, 5)])

# ---------- 균형표 (표준화 평균차) ----------
wm = np.average(Z[in_c], axis=0, weights=w); sd = Z.std().to_numpy()
bal = pd.DataFrame({"smd_raw": (Z[in_c].mean().to_numpy() - Z.mean().to_numpy()) / sd,
                    "smd_ipw": (wm - Z.mean().to_numpy()) / sd}, index=Z.columns)
print(bal.round(3).to_string()); bal.to_csv(f"{OUT}/ipw_balance.csv")

# ---------- 저자 부트스트랩 (가중치도 매번 재추정) ----------
grp = dict(tuple(X.groupby("author"))); com = set(C.author)
def one(seed):
    idx = np.random.default_rng(seed).integers(0, len(A), len(A))
    ids = A.index[idx]; flag = ids.isin(com)
    try:
        wb = weights(Z.to_numpy()[idx], flag)
        d = pd.concat([grp[a].assign(author=f"{a}#{i}", w=wb[i]) for i, a in enumerate(ids[flag])], ignore_index=True)
        e = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(a for a in ids if a in grp)], ignore_index=True)
        return {**{f"raw_{k}": v for k, v in decomp(d.assign(w=1.0)).items()},
                **{f"ipw_{k}": v for k, v in decomp(d).items()}, **extensive(e)}
    except Exception as err:
        return {"error": str(err)}

B = pd.DataFrame(Parallel(n_jobs=NJOBS)(delayed(one)(SEED + i) for i in range(BOOT)))
if "error" in B:
    print("실패:", B.error.notna().sum(), B.error.dropna().unique()[:3]); B = B[B.error.isna()]
t = pd.DataFrame([(k, v, B[k].quantile(.025), B[k].quantile(.975)) for k, v in point.items()],
                 columns=["estimand", "estimate", "ci_low", "ci_high"])
print(f"\n유효 {len(B)}회"); print(t.round(4).to_string(index=False))
t.to_csv(f"{OUT}/ipw_extensive.csv", index=False)
