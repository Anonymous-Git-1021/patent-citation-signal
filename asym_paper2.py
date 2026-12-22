import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, pyfixest as pf
d = pd.read_parquet("d_selfcite.parquet").reset_index(drop=True)
d["pid"] = d.index.astype(str)
T = "has_company"
CT = ["n_countries", "log_auth", "log_refs", "is_oa"]
def asym(yb, label, split):
    st = pd.concat([d.assign(y=d.cited_by, tech=0), d.assign(y=d[yb], tech=1)], ignore_index=True)
    st["T_tech"] = st[T] * st.tech
    st["year_t"] = st.year.astype(str) + "_" + st.tech.astype(str)
    st["sid_t"] = st.sid.astype(str) + "_" + st.tech.astype(str)
    rhs = [T, "T_tech"] + CT
    if split:
        for c in CT:
            st[c + "_tech"] = st[c] * st.tech
            rhs.append(c + "_tech")
    m = pf.fepois(f"y ~ {' + '.join(rhs)} | year_t + sid_t", data=st, vcov={"CRV1": "pid"})
    b, se = m.coef(), m.se()
    print(f"{label:<14} 통제변수 {'성과별 분리' if split else '공유':<8} "
          f"T={b[T]:.3f} ({se[T]:.3f}) | 비대칭 T_tech={b['T_tech']:.3f} ({se['T_tech']:.3f}) "
          f"| 구간 [{b['T_tech']-1.96*se['T_tech']:.3f}, {b['T_tech']+1.96*se['T_tech']:.3f}] "
          f"| 특허 연관 x{np.exp(b[T]+b['T_tech']):.2f}")
for yb, lab in [("n_pat_strict", "전체 인용"), ("n_ext_medium", "동일기업 제외")]:
    for split in (False, True):
        asym(yb, lab, split)
