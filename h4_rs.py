import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyfixest as pf
from joblib import Parallel, delayed

OUT = "results_author_selfcite"
BOOT = int(os.environ.get("BOOT", 200)); NJOBS = int(os.environ.get("NJOBS", 4)); SEED = 42
CTRL = "n_countries + log_auth + log_refs + is_oa"
T = "has_company"
X = pd.read_parquet(f"{OUT}/X_rs.parquet")
s = X.groupby("author")[["cited_by", "n_pat", "n_ext"]].transform("sum")
C = X[(s.cited_by > 0) & (s.n_pat > 0) & (s.n_ext > 0)].copy()   # 두 결과 모두 양수인 저자만
print(f"공통 표본: 저자 {C.author.nunique():,}명, 행 {len(C):,}", flush=True)

def stack(d, yb):
    st = pd.concat([d.assign(y=d.cited_by, tech=0), d.assign(y=d[yb], tech=1)], ignore_index=True)
    st["T_tech"] = st[T] * st.tech
    st["year_t"] = st.year.astype(str) + "_" + st.tech.astype(str)
    st["sid_t"] = st.sid.astype(str) + "_" + st.tech.astype(str)
    st["author_t"] = st.author.astype(str) + "_" + st.tech.astype(str)
    return st

def fit(st, fe):
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try: return pf.fepois(f"y ~ {T} + T_tech + {CTRL} | {fe}", data=st, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last

def asym(d, yb):
    """합동 비대칭 A_pooled, 저자FE 비대칭 A_fe (차이 = 특허 − 학술)"""
    st = stack(d, yb)
    a = float(fit(st, "year_t + sid_t").coef()["T_tech"])
    b = float(fit(st, "author_t + year_t").coef()["T_tech"])
    return a, b

rows = []
for yb, lab in [("n_pat", "특허(전체)−학술"), ("n_ext", "특허(자기인용제외)−학술")]:
    a, b = asym(C, yb); rows.append(dict(비교=lab, 합동_비대칭=a, 저자FE_비대칭=b, 축소=a - b))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False), flush=True)
R.to_csv(f"{OUT}/h4_point.csv", index=False)

# 저자 재표집 부트스트랩: 축소량(합동 − 저자FE)과 H4의 핵심 수량
au = C.author.unique(); grp = {a: g for a, g in C.groupby("author")}
def one(seed):
    rng = np.random.default_rng(seed); pick = rng.choice(au, len(au), replace=True)
    d = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(pick)], ignore_index=True)
    try:
        a1, b1 = asym(d, "n_pat"); a2, b2 = asym(d, "n_ext"); return [a1, b1, a2, b2]
    except Exception: return [np.nan] * 4
if BOOT > 0:
    B = np.array(Parallel(n_jobs=NJOBS)(delayed(one)(SEED + i) for i in range(BOOT)))
    B = B[np.isfinite(B).all(axis=1)]; print(f"\n[부트스트랩] 유효 {len(B)}회")
    q = lambda v: f"{v.mean():+.3f} [{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]"
    a1, b1, a2, b2 = B.T
    for lab, v in [("합동 비대칭(전체 인용)", a1), ("저자FE 비대칭(전체 인용)", b1),
                   ("합동 비대칭(자기인용 제외)", a2), ("저자FE 비대칭(자기인용 제외)", b2),
                   ("H4: 합동(전체) − 저자FE(제외)", a1 - b2), ("저자FE만의 축소 (합동−저자FE, 전체)", a1 - b1)]:
        print(f"  {lab}: {q(v)}")
    pd.DataFrame(B, columns=["A_pool_all", "A_fe_all", "A_pool_ext", "A_fe_ext"]).to_csv(f"{OUT}/h4_boot.csv", index=False)
print("\n완료")
