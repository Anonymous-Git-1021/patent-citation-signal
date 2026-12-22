import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyfixest as pf
from joblib import Parallel, delayed

OUT = "results_author_selfcite"
BOOT = int(os.environ.get("BOOT", 100)); NJOBS = int(os.environ.get("NJOBS", 4)); SEED = 42
CTRL = "n_countries + log_auth + log_refs + is_oa"
T = "has_company"
X = pd.read_parquet(f"{OUT}/X_rs.parquet")
print(f"표본 저자 {X.author.nunique():,}명, 행 {len(X):,}", flush=True)

def stack(d, ya, yb):
    s = pd.concat([d.assign(y=d[ya], tech=0), d.assign(y=d[yb], tech=1)], ignore_index=True)
    s = s[s.groupby(["author", "tech"]).y.transform("sum") > 0].copy()
    s["T_tech"] = s[T] * s.tech
    s["author_t"] = s.author.astype(str) + "_" + s.tech.astype(str)
    s["year_t"] = s.year.astype(str) + "_" + s.tech.astype(str)
    return s

def fit(s):
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try: return pf.fepois(f"y ~ {T} + T_tech + {CTRL} | author_t + year_t", data=s, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last

def diff(d, ya, yb):
    m = fit(stack(d, ya, yb))
    return float(m.coef()["T_tech"]), float(m.se()["T_tech"]), float(m.pvalue()["T_tech"]), float(m.coef()[T])

# ---------- 1) 사전 지정 하위집단 (3개): Medicine / Engineering / 기타 ----------
X["grp"] = np.where(X.field == "Medicine", "Medicine", np.where(X.field == "Engineering", "Engineering", "Other"))
rows = []
for g, d in [("전체", X)] + list(X.groupby("grp")):
    sw = d.groupby("author")[T].agg(["min", "max"]); nsw = int(((sw["min"] == 0) & (sw["max"] == 1)).sum())
    for ya, yb, lab in [("cited_by", "n_pat", "특허(전체)−학술"), ("cited_by", "n_ext", "특허(자기인용제외)−학술"), ("n_pat", "n_ext", "제외−전체")]:
        try:
            dd, se, p, b0 = diff(d, ya, yb)
            rows.append(dict(집단=g, switcher=nsw, 비교=lab, 기준계수=b0, 차이=dd, se=se, p=p))
        except Exception as e: print("실패", g, lab, str(e)[:70])
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/asym2_groups.csv", index=False)
print("\n[하위집단 (사전 지정 3개, 탐색적, 다중 비교 주의)]"); print(R.round(3).to_string(index=False), flush=True)

# ---------- 2) 군집 부트스트랩: 저자 재표집 ----------
au = X.author.unique(); grp = {a: g for a, g in X.groupby("author")}
def one(seed):
    rng = np.random.default_rng(seed); pick = rng.choice(au, len(au), replace=True)
    d = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(pick)], ignore_index=True)
    try: return diff(d, "cited_by", "n_ext")[0], diff(d, "n_pat", "n_ext")[0]
    except Exception: return (np.nan, np.nan)
if BOOT > 0:
    res = np.array(Parallel(n_jobs=NJOBS)(delayed(one)(SEED + i) for i in range(BOOT)))
    res = res[np.isfinite(res).all(axis=1)]
    for j, lab in enumerate(["비대칭(특허 자기인용제외 − 학술)", "자기인용 제외 효과(제외 − 전체)"]):
        v = res[:, j]; print(f"[부트스트랩] {lab}: 유효 {len(v)}회 | 평균 {v.mean():.3f} | 95% [{np.percentile(v,2.5):.3f}, {np.percentile(v,97.5):.3f}] | 양(+) 비율 {np.mean(v>0):.3f}")
    pd.DataFrame(res, columns=["asym_ext", "excl_effect"]).to_csv(f"{OUT}/asym2_boot.csv", index=False)
print("\n완료")
