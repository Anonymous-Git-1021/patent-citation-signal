import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyfixest as pf

OUT = "results_author_selfcite"
BOOT = int(os.environ.get("BOOT", 0))
SEED = 42
CTRL = "n_countries + log_auth + log_refs + is_oa"
X = pd.read_parquet(f"{OUT}/X_rs.parquet")
print(f"표본 저자 {X.author.nunique():,}명, 행 {len(X):,}")

def stack(d, ya, yb, T):
    s = pd.concat([d.assign(y=d[ya], tech=0), d.assign(y=d[yb], tech=1)], ignore_index=True)
    s = s[s.groupby(["author", "tech"]).y.transform("sum") > 0].copy()
    s["T_tech"] = s[T] * s.tech
    s["author_t"] = s.author.astype(str) + "_" + s.tech.astype(str)
    s["year_t"] = s.year.astype(str) + "_" + s.tech.astype(str)
    return s

def fit_stack(s, T):
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try:
            return pf.fepois(f"y ~ {T} + T_tech + {CTRL} | author_t + year_t", data=s, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last

def one(d, T, ya, yb):
    m = fit_stack(stack(d, ya, yb, T), T)
    return float(m.coef()[T]), float(m.coef()["T_tech"]), float(m.se()["T_tech"]), float(m.pvalue()["T_tech"])

rows = []
for T, tl in [("has_company", "논문에 기업 저자 존재"), ("auth_company", "저자 본인 소속이 기업")]:
    for yb, lab in [("n_pat", "특허(전체 인용)"), ("n_ext", "특허(자기 인용 제외)")]:
        try:
            b0, diff, se, p = one(X, T, "cited_by", yb)
            rows.append(dict(검정="A 비대칭", 처치=tl, 비교=f"{lab} − 학술", 기준계수=b0, 차이=diff, se=se, p=p))
        except Exception as e: print("실패 A", T, yb, str(e)[:80])
    try:
        b0, diff, se, p = one(X, T, "n_pat", "n_ext")
        rows.append(dict(검정="B 제외 효과", 처치=tl, 비교="자기 인용 제외 − 전체", 기준계수=b0, 차이=diff, se=se, p=p))
    except Exception as e: print("실패 B", T, str(e)[:80])
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/asym_rs.csv", index=False)
print("\n[저자 FE 쌓은 모형: 차이 = 두 번째 결과 − 첫 번째 결과 (저자 군집 SE)]")
print(R.round(3).to_string(index=False))

if BOOT > 0:
    rng = np.random.default_rng(SEED); au = X.author.unique(); grp = {a: g for a, g in X.groupby("author")}
    diffs = []
    for b in range(BOOT):
        pick = rng.choice(au, len(au), replace=True)
        d = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(pick)], ignore_index=True)
        try: diffs.append(one(d, "has_company", "n_pat", "n_ext")[1])
        except Exception: continue
        if (b + 1) % 20 == 0: print(f"  부트스트랩 {b + 1}/{BOOT}", flush=True)
    diffs = np.array(diffs)
    print(f"\n[부트스트랩] 유효 {len(diffs)}회 | 평균 {diffs.mean():.3f} | 95% [{np.percentile(diffs, 2.5):.3f}, {np.percentile(diffs, 97.5):.3f}]")
