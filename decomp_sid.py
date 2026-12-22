import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyfixest as pf
from joblib import Parallel, delayed

OUT = "results_author_selfcite"
BOOT = int(os.environ.get("BOOT", 500)); NJOBS = int(os.environ.get("NJOBS", 4)); SEED = 42
CTRL = "n_countries + log_auth + log_refs + is_oa"; T = "has_company"
SPEC = {"B1": ("n_pat", "year + sid"), "B2": ("n_ext", "year + sid"),
        "B3": ("n_pat", "author + year"), "B4": ("n_ext", "author + year"),
        "B3s": ("n_pat", "author + year + sid"), "B4s": ("n_ext", "author + year + sid")}

def fit(y, fe, d):
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try: return pf.fepois(f"{y} ~ {T} + {CTRL} | {fe}", data=d, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last

def common(d):
    s = d.groupby("author")[["n_pat", "n_ext"]].transform("sum")
    return d[(s.n_pat > 0) & (s.n_ext > 0)]

def derived(b):
    a, s = b["B1"] - b["B4"], b["B1"] - b["B4s"]
    return {"총감소_기존": a, "총감소_분야추가": s,
            "저자몫_기존": (b["B1"] - b["B3"]) / a,
            "저자몫_분야추가(저자FE 먼저)": (b["B1"] - b["B3s"]) / s,
            "저자몫_분야추가(자기인용 먼저)": (b["B2"] - b["B4s"]) / s,
            "자기인용제거_분야추가(B3s-B4s)": b["B3s"] - b["B4s"],
            "분야추가 효과(B3s-B3)": b["B3s"] - b["B3"],
            "분야추가 효과(B4s-B4)": b["B4s"] - b["B4"]}

X = pd.read_parquet(f"{OUT}/X_rs.parquet")
d0 = common(X)
print(f"공통 표본: 저자 {d0.author.nunique():,}명, 행 {len(d0):,}, sid 결측 {d0.sid.isna().sum()}", flush=True)

point, rows = {}, []
for k, (y, fe) in SPEC.items():
    m = fit(y, fe, d0)
    b, se = float(m.coef()[T]), float(m.se()[T]); point[k] = b
    rows.append([k, y, fe, b, se, np.exp(b), int(m._N)])
t = pd.DataFrame(rows, columns=["모형", "결과변수", "고정효과", "계수", "se", "배수", "사용 관측치"])
print(t.round(3).to_string(index=False), flush=True)
t.to_csv(f"{OUT}/decomp_sid.csv", index=False)

for k, v in {"B1": 0.741, "B2": 0.571, "B3": 0.361, "B4": 0.210}.items():
    print(f"재현 확인 {k}: {point[k]:.3f} (원고 {v:.3f}) {'OK' if abs(point[k]-v) < 0.0015 else '불일치'}")

au = d0.author.unique(); grp = {a: g for a, g in d0.groupby("author")}
def one(seed):
    rng = np.random.default_rng(seed); pick = rng.choice(au, len(au), replace=True)
    d = pd.concat([grp[a].assign(author=f"{a}#{i}") for i, a in enumerate(pick)], ignore_index=True)
    try: return {k: float(fit(y, fe, d).coef()[T]) for k, (y, fe) in SPEC.items()}
    except Exception: return None

res = Parallel(n_jobs=NJOBS, verbose=5)(delayed(one)(SEED + i) for i in range(BOOT))
B = pd.DataFrame([r for r in res if r is not None])
B.to_csv(f"{OUT}/decomp_sid_boot.csv", index=False)
print(f"\n[부트스트랩] 유효 {len(B)}/{BOOT}회")
D = pd.DataFrame([derived(r) for r in B.to_dict("records")])
for name, pt, boot in [(k, point[k], B[k]) for k in SPEC] + [(k, v, D[k]) for k, v in derived(point).items()]:
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  {name}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("\n완료")
