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
s = X.groupby("author")[["n_pat", "n_ext"]].transform("sum")
C = X[(s.n_pat > 0) & (s.n_ext > 0)].copy()
print(f"공통 표본: 저자 {C.author.nunique():,}명, 행 {len(C):,}, 처치 논문 {int(C[T].sum()):,}편", flush=True)

def fit(y, fe, d):
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try: return pf.fepois(f"{y} ~ {T} + {CTRL} | {fe}", data=d, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last

def ame(y, fe, d):
    """처치 논문의 평균 기대 증가 = mean(mu_i) * (1 - exp(-b)). mu_i는 적합값"""
    m = fit(y, fe, d)
    b = float(m.coef()[T])
    mu = np.asarray(m.predict(type="response"))
    keep = np.asarray(m._data[T]) == 1 if hasattr(m, "_data") else None
    if keep is None or len(keep) != len(mu):
        # 보조 경로: 적합에 쓰인 행의 인덱스로 처치 여부를 찾는다
        idx = m._data.index if hasattr(m, "_data") else d.index
        keep = d.loc[idx, T].to_numpy() == 1
    mu_t = mu[keep]
    base = float(mu_t.mean())
    return b, base, base * (1 - np.exp(-b))

SPECS = [("① 합동·전체", "n_pat", "year + sid"), ("② 합동·자기인용 제외", "n_ext", "year + sid"),
         ("③ 저자FE·전체", "n_pat", "author + year"), ("④ 저자FE·자기인용 제외", "n_ext", "author + year")]
ACAD = [("합동·학술", "cited_by", "year + sid"), ("저자FE·학술", "cited_by", "author + year")]

def run(d):
    r = {}
    for lab, y, fe in SPECS + ACAD:
        b, base, a = ame(y, fe, d); r[lab] = (b, base, a)
    return r

pt = run(C)
rows = [dict(모형=k, 계수=v[0], 배수=np.exp(v[0]), 처치논문_예측평균=v[1], AME=v[2]) for k, v in pt.items()]
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/ame_point.csv", index=False)
print("\n[점추정: 처치 논문당 기대 증가 건수 (AME)]"); print(R.round(3).to_string(index=False), flush=True)

if BOOT > 0:
    au = C.author.unique(); grp = {a: g for a, g in C.groupby("author")}
    def one(seed):
        rng = np.random.default_rng(seed); pick = rng.choice(au, len(au), replace=True)
        d = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(pick)], ignore_index=True)
        try:
            r = run(d); return [r[k][2] for k, _, _ in SPECS + ACAD]
        except Exception: return [np.nan] * 6
    B = np.array(Parallel(n_jobs=NJOBS)(delayed(one)(SEED + i) for i in range(BOOT)))
    B = B[np.isfinite(B).all(axis=1)]; print(f"\n[부트스트랩] 유효 {len(B)}회")
    names = [k for k, _, _ in SPECS + ACAD]
    q = lambda v: f"{v.mean():.3f} [{np.percentile(v,2.5):.3f}, {np.percentile(v,97.5):.3f}]"
    for j, n in enumerate(names): print(f"  AME {n}: {q(B[:, j])}")
    print(f"  특허 AME 감소 (① − ④): {q(B[:,0]-B[:,3])}")
    print(f"  보정 후 특허 − 학술 AME (④ − 저자FE·학술): {q(B[:,3]-B[:,5])}")
    pd.DataFrame(B, columns=names).to_csv(f"{OUT}/ame_boot.csv", index=False)
print("\n완료")
