# export_figure_data.py  (작업 폴더에서 실행)
import os, glob, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
OUT, R = "fig_data", "results_v3"; os.makedirs(OUT, exist_ok=True)
rd = lambda p: pd.read_csv(p) if os.path.exists(p) else None
def save(n, df):
    df.to_csv(f"{OUT}/{n}.csv", index=False); print(f"\n[{n}]"); print(df.round(4).to_string(index=False))

# ---------- A. Fig 2: 표본 흐름 ----------
try:
    P  = pd.read_parquet("panel_with_ids.parquet", columns=["patent_keys"])
    d  = pd.read_parquet("d_selfcite.parquet"); pa = pd.read_parquet("pa_selfcite.parquet")
    LP = pd.read_parquet("lens_patents_all.parquet")
    pk = P.patent_keys.explode().dropna().astype(str).str.strip()
    flow = {"sampled_papers(panel)": len(pd.read_parquet("panel_with_ids.parquet", columns=["oaid"])),
            "analysis_papers": len(d), "industry": int(d.has_company.sum()),
            "other": int((d.has_company == 0).sum()), "n_subfields": int(d.sid.nunique()),
            "citation_pairs": len(pa), "pairs_industry": int((pa.has_company == 1).sum()),
            "lens_requested": int(pk[pk.str.fullmatch(r"\d+")].nunique()),
            "lens_retrieved": int(LP.doc_number.nunique())}
    L = rd("audit_v3_labels.csv")
    if L is not None:
        flow["audit_pairs"] = len(L)
        flow["audit_both_raters"] = int(L.rater1.notna().mul(L.rater2.notna()).sum())
    save("fig2_flow", pd.DataFrame([flow]).T.reset_index().rename(columns={"index": "item", 0: "value"}))
except Exception as e: print("A 실패:", e)

# ---------- B. Fig 3: Beta 사후분포 (감사 층별) ----------
try:
    S = rd(f"{R}/s8_audit_strata.csv")
    if S is not None: cnt = {r["층"]: (int(r["같은기업"]), int(r["라벨수"])) for _, r in S.iterrows()}
    else:   # 감사 결과 파일이 없으면 본문 수치로 대체 (출처를 명시할 것)
        cnt = {"strict": (49, 50), "medium_only": (141, 150), "unmatched_near": (1, 150), "unmatched_far": (1, 150)}
    rows, curves = [], []
    for s, (k, n) in cnt.items():
        a, b = 1 + k, 1 + n - k
        rows.append(dict(stratum=s, k=k, n=n, mean=a/(a+b), lo=stats.beta.ppf(.025, a, b), hi=stats.beta.ppf(.975, a, b)))
        x = np.linspace(stats.beta.ppf(1e-4, a, b), stats.beta.ppf(1-1e-4, a, b), 400)
        curves.append(pd.DataFrame(dict(stratum=s, x=x, density=stats.beta.pdf(x, a, b))))
    save("fig3_beta_summary", pd.DataFrame(rows)); pd.concat(curves).to_csv(f"{OUT}/fig3_beta_curves.csv", index=False)
except Exception as e: print("B 실패:", e)

# ---------- C. Fig 6a, Fig 5 첫 행: 도메인별 배수와 기술−과학 차이 ----------
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf
    d = pd.read_parquet("d_selfcite.parquet").reset_index(drop=True)
    d["year"] = d.year.astype(int); d["sid"] = d.sid.astype(int); d["is_oa"] = d.is_oa.astype(float)
    CT = "n_countries + log_auth + log_refs + is_oa + C(year) + C(sid)"
    fit = lambda y, rhs, g: smf.glm(f"{y} ~ {rhs}", data=g, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": g.sid.values})
    rows = []
    for y, lab in [("n_ext_medium", "patent_excl_same_firm"), ("cited_by", "scientific")]:
        m = fit(y, f"has_company:C(domain) + {CT}", d)                    # 합동 모형(도메인 상호작용)
        for p in [p for p in m.params.index if "has_company" in p]:
            rows.append(dict(spec="pooled", outcome=lab, domain=p.split("[")[-1].rstrip("]"), b=m.params[p], se=m.bse[p]))
        for dom, g in d.groupby("domain"):                                # 도메인별 개별 모형
            mm = fit(y, f"has_company + {CT}", g)
            rows.append(dict(spec="separate", outcome=lab, domain=dom, b=mm.params["has_company"], se=mm.bse["has_company"]))
    T = pd.DataFrame(rows); T["multiple"] = np.exp(T.b); T["lo"] = np.exp(T.b - 1.96*T.se); T["hi"] = np.exp(T.b + 1.96*T.se)
    save("fig6a_domain", T)
    # Fig 5 첫 행: 쌓은 PPML에서 기술−과학 차이 (논문 단위 군집)
    d["pid"] = d.index
    stk = pd.concat([d.assign(y=d.cited_by, tech=0), d.assign(y=d.n_pairs, tech=1)], ignore_index=True)
    ms = smf.glm("y ~ tech*(has_company + n_countries + log_auth + log_refs + is_oa + C(year) + C(sid))",
                 data=stk, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": stk.pid.values})
    b, se = ms.params["tech:has_company"], ms.bse["tech:has_company"]
    save("fig5_row1", pd.DataFrame([dict(row="full paper sample", est=b, se=se, lo=b-1.96*se, hi=b+1.96*se)]))
except Exception as e: print("C 실패:", e)

# ---------- D. Fig 6b, 6c ----------
for n, f in [("fig6b_cumulative_windows", "s9_same_sample_windows"), ("fig6b_lag_buckets", "s9_lag_buckets"),
             ("fig6c_dose_all", "s4_dose_response"), ("fig6c_dose_by_edu", "s4b_dose_by_edu")]:
    df = rd(f"{R}/{f}.csv")
    if df is None: print(f"{f}.csv 없음"); continue
    if f == "s9_same_sample_windows": df = df[df.고정표본 == "cw(15)"]
    if f == "s9_lag_buckets": df = df[(df.고정표본 == "cw(15)") & (df.구분 == "전체")]
    save(n, df)

# ---------- E. Fig 7, 8 ----------
F = rd(f"{R}/s3_field_coefs.csv"); M = rd(f"{R}/s3_meta_overall.csv")
if F is not None:
    F = F[["sid", "domain", "b_ext", "se_ext"]].rename(columns={"b_ext": "b", "se_ext": "se"})
    F["lo"] = F.b - 1.96*F.se; F["hi"] = F.b + 1.96*F.se; F = F.sort_values("b").reset_index(drop=True)
    save("fig7_8_subfield_coefs", F)
if M is not None:
    save("fig7_8_reml_summary", M[(M.결과 == "특허 인용(자기인용 제외)") & (M.구분 == "전체")])

# ---------- F. Fig 10 ----------
Mt = rd("matching_sensitivity.csv")
if Mt is not None:
    Mt = Mt.rename(columns={"특허b": "pat_b", "특허b_se": "pat_se", "과학b": "sci_b", "과학b_se": "sci_se"})
    for k in ["pat", "sci"]: Mt[f"{k}_lo"] = Mt[f"{k}_b"] - 1.96*Mt[f"{k}_se"]; Mt[f"{k}_hi"] = Mt[f"{k}_b"] + 1.96*Mt[f"{k}_se"]
    save("fig10_cem", Mt[["설정", "매칭 기업 논문", "pat_b", "pat_lo", "pat_hi", "sci_b", "sci_lo", "sci_hi"]])