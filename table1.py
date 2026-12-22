import numpy as np, pandas as pd
d = pd.read_parquet("d_selfcite.parquet").reset_index(drop=True)
pa = pd.read_parquet("pa_selfcite.parquet")
LP = pd.read_parquet("lens_patents_all.parquet").drop_duplicates("doc_number").set_index("doc_number")
DATA_END = 2025
d["year"] = d.year.astype(int)
d["grp"] = np.where(d.has_company == 1, "firm", "non-firm")
print("전체 표본:", len(d), d.grp.value_counts().to_dict())

# 15년 완전창 표본 (논문연도 + 15 <= DATA_END)
d15 = d[d.year + 15 <= DATA_END].copy()
print("15년 완전창:", len(d15), d15.grp.value_counts().to_dict(), "| 논문연도", d15.year.min(), "~", d15.year.max())

# 시차 0~15년 특허 인용 수
LPy = pd.to_numeric(LP["year"], errors="coerce")
pw = pa[["oaid", "pk"]].merge(d[["oaid", "year"]].rename(columns={"year": "py"}), on="oaid")
pw["lag"] = pw.pk.map(LPy) - pw.py
c15 = pw[pw.lag.between(0, 15)].groupby("oaid").size().rename("pat15")
d15 = d15.merge(c15, left_on="oaid", right_index=True, how="left"); d15["pat15"] = d15.pat15.fillna(0)

def summ(df, cols):
    g = df.groupby("grp")[cols].agg(["mean", "std"]).round(3)
    return g.T
print("\n[전체 표본] 누적 인용·통제변수 평균/표준편차")
print(summ(d, ["n_pairs", "cited_by", "n_auth", "n_refs", "is_oa", "n_countries"]).to_string())
print("\n[15년 완전창 표본] 15년 창 특허 인용·학술 인용 평균/표준편차")
print(summ(d15, ["pat15", "cited_by"]).to_string())
print("\n[15년 완전창] 특허 인용 ≥1 비율:", (d15.pat15 > 0).groupby(d15.grp).mean().round(3).to_dict())
print("[전체 표본] 누적 특허 인용 ≥1 비율:", (d.n_pairs > 0).groupby(d.grp).mean().round(3).to_dict())

# 협업 유형별 (비기업 / 산학 공저 / 기업 단독), 15년 창
d15["type3"] = np.select([(d15.has_company == 1) & (d15.has_edu == 1), (d15.has_company == 1) & (d15.has_edu == 0)],
                         ["industry_academic", "industry_only"], "non-firm")
print("\n[15년 창 협업 유형] N, 특허≥1 비율, 평균 특허 인용")
print(d15.groupby("type3").agg(N=("oaid", "size"), pat_any=("pat15", lambda s: (s > 0).mean()), pat_mean=("pat15", "mean")).round(3).to_string())

# 자기 인용 비중 (기업 논문 인용 쌍)
cp = pa[pa.oaid.isin(d.loc[d.has_company == 1, "oaid"])]
print("\n기업 논문 인용 쌍:", len(cp), "| 자기 인용(medium) 비중:", round(cp.self_medium.mean(), 3))
