import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, pyfixest as pf
d = pd.read_parquet("d_selfcite.parquet").reset_index(drop=True)
print("열 목록:", [c for c in d.columns if "id" in c.lower() or c in ("oaid","pid")])
d["pid"] = d.index.astype(str)   # 논문당 1행이므로 행 번호가 논문 ID
CTRL = "n_countries + log_auth + log_refs + is_oa"
T = "has_company"
def asym(yb, label):
    st = pd.concat([d.assign(y=d.cited_by, tech=0), d.assign(y=d[yb], tech=1)], ignore_index=True)
    st["T_tech"] = st[T] * st.tech
    st["year_t"] = st.year.astype(str) + "_" + st.tech.astype(str)
    st["sid_t"] = st.sid.astype(str) + "_" + st.tech.astype(str)
    m = pf.fepois(f"y ~ {T} + T_tech + {CTRL} | year_t + sid_t", data=st, vcov={"CRV1": "pid"})
    for k in (T, "T_tech"):
        print(f"{label:<14} {k:<8} b={m.coef()[k]:.3f} se={m.se()[k]:.3f} x{np.exp(m.coef()[k]):.2f}")
    print(f"  N(stacked)={len(st):,}")
asym("n_pat_strict", "전체 인용")
asym("n_ext_medium", "동일기업 제외")
