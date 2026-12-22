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

def fit(y, fe, d):
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try: return pf.fepois(f"{y} ~ {T} + {CTRL} | {fe}", data=d, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last

def four(d):
    """B1 합동·전체, B2 합동·제외, B3 저자FE·전체, B4 저자FE·제외"""
    r = {}
    for k, y, fe in [("B1", "n_pat", "year + sid"), ("B2", "n_ext", "year + sid"),
                     ("B3", "n_pat", "author + year"), ("B4", "n_ext", "author + year")]:
        m = fit(y, fe, d); r[k] = float(m.coef()[T]); r[k + "_se"] = float(m.se()[T])
    return r

def common(d):  # 네 모형 모두에서 같은 저자만: 전체·제외 인용 합이 모두 양수
    s = d.groupby("author")[["n_pat", "n_ext"]].transform("sum")
    return d[(s.n_pat > 0) & (s.n_ext > 0)]

def table(r, tag):
    B1, B2, B3, B4 = r["B1"], r["B2"], r["B3"], r["B4"]
    tot = B1 - B4
    rows = [("① 합동·전체 인용", B1, r["B1_se"]), ("② 합동·자기인용 제외", B2, r["B2_se"]),
            ("③ 저자FE·전체 인용", B3, r["B3_se"]), ("④ 저자FE·자기인용 제외", B4, r["B4_se"])]
    t = pd.DataFrame(rows, columns=["단계", "계수", "se"]); t["배수"] = np.exp(t.계수)
    print(f"\n[{tag}]"); print(t.round(3).to_string(index=False))
    for lab, a, b in [("경로 A 1단계 자기인용 제거 (①→②)", B1, B2), ("경로 A 2단계 저자FE (②→④)", B2, B4),
                      ("경로 B 1단계 저자FE (①→③)", B1, B3), ("경로 B 2단계 자기인용 제거 (③→④)", B3, B4)]:
        print(f"  {lab}: 계수 변화 {b - a:+.3f} (총 감소 {tot:.3f} 중 {100*(a-b)/tot:.0f}%)")
    return t

res = {}
for tag, d in [("전체 표본(모형별 표본 상이)", X), ("공통 표본(네 모형 동일 저자)", common(X))]:
    print(f"\n{tag}: 저자 {d.author.nunique():,}명, 행 {len(d):,}", flush=True)
    r = four(d); res[tag] = r; table(r, tag).to_csv(f"{OUT}/decomp_{'all' if '전체' in tag else 'common'}.csv", index=False)

# ---------- 부트스트랩: 공통 표본 기준 단계별 변화량 ----------
if BOOT > 0:
    d0 = common(X); au = d0.author.unique(); grp = {a: g for a, g in d0.groupby("author")}
    def one(seed):
        rng = np.random.default_rng(seed); pick = rng.choice(au, len(au), replace=True)
        d = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(pick)], ignore_index=True)
        try:
            r = four(d); return [r["B1"], r["B2"], r["B3"], r["B4"]]
        except Exception: return [np.nan] * 4
    B = np.array(Parallel(n_jobs=NJOBS)(delayed(one)(SEED + i) for i in range(BOOT)))
    B = B[np.isfinite(B).all(axis=1)]; print(f"\n[부트스트랩] 유효 {len(B)}회 (공통 표본, 저자 재표집)")
    q = lambda v: f"{v.mean():+.3f} [{np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f}]"
    b1, b2, b3, b4 = B.T
    for lab, v in [("④ 저자FE·제외 계수", b4), ("총 감소 (①−④)", b1 - b4), ("자기인용 제거 (①−②)", b1 - b2),
                   ("자기인용 제거 (③−④)", b3 - b4), ("저자FE (②−④)", b2 - b4), ("저자FE (①−③)", b1 - b3),
                   ("저자 선택 몫 비율 (①−③)/(①−④)", (b1 - b3) / (b1 - b4))]:
        print(f"  {lab}: {q(v)}")
    pd.DataFrame(B, columns=["B1", "B2", "B3", "B4"]).to_csv(f"{OUT}/decomp_boot.csv", index=False)
print("\n완료")
