import numpy as np, pandas as pd, pyfixest as pf, warnings
warnings.filterwarnings("ignore")
MIN_PAPERS, TRIM_Q = 3, 0.995          # 원 스크립트 기본값 (30~31행)

# 단계 4 표본 (원 스크립트 163~167행과 동일)
X = pd.read_parquet("results_author_fe_v2/panel_author_paper.parquet")
X = X[(X.authors_capped == 0) & X.year.notna() & X.sid.notna() & (X.n_auth >= 1)].copy()
X["year"] = X.year.astype(int); X["sid"] = X.sid.astype(int)
X["log_auth"] = np.log1p(X.n_auth); X["log_refs"] = np.log1p(X.n_refs)
npap = X.groupby("author").oaid.transform("size"); cap = npap.quantile(TRIM_Q)
X = X[(npap >= MIN_PAPERS) & (npap <= cap)].copy()
print("표본:", X.author.nunique(), len(X), "(기대: 14120, 722745)")
CTRL = "n_countries + log_auth + log_refs + is_oa"

def tidy(fit, var):
    return dict(b=float(fit.coef()[var]), se=float(fit.se()[var]), N=int(fit._N))

rows = []
for T in ["has_company", "auth_company"]:          # auth_company는 기존 값 재현 확인용
    for lab, kind in [("Mundlak", "mund"), ("저자 FE", "fe")]:
        s = X.copy(); s["share_T"] = s.groupby("author")[T].transform("mean")
        st = pd.concat([s.assign(y=s.cited_by, tech=0), s.assign(y=s.n_pat, tech=1)], ignore_index=True)
        if kind == "fe": st = st[st.groupby(["author", "tech"]).y.transform("sum") > 0]
        st["T_tech"] = st[T] * st.tech; st["sh_tech"] = st.share_T * st.tech
        st["year_t"] = st.year.astype(str) + "_" + st.tech.astype(str)
        st["sid_t"] = st.sid.astype(str) + "_" + st.tech.astype(str)
        st["author_t"] = st.author.astype(str) + "_" + st.tech.astype(str)
        ct = []
        for c in ["n_countries","log_auth","log_refs","is_oa"]:
            st[c+"_t"] = st[c] * st.tech; ct.append(c+"_t")
        CT = CTRL + " + " + " + ".join(ct)
        if kind == "mund":
            f = f"y ~ {T} + T_tech + share_T + sh_tech + {CT} | year_t + sid_t"
        else:
            f = f"y ~ {T} + T_tech + {CT} | author_t + year_t"
        fit = pf.fepois(f, data=st, vcov={"CRV1": "author"})
        a, b = tidy(fit, T), tidy(fit, "T_tech")
        r = dict(처치=T, 모형=lab, 학술b=a["b"], T_tech_b=b["b"], T_tech_se=b["se"], N=b["N"],
                 특허b=a["b"] + b["b"])
        rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv("results_asym_check/asym_stacked_full.csv", index=False)
print("saved results_asym_check/asym_stacked_full.csv")
