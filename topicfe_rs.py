import numpy as np, pandas as pd, pyfixest as pf, warnings
warnings.filterwarnings("ignore")
OUT = "results_author_selfcite"
RHS = "has_company + n_countries + log_auth + log_refs + is_oa"

def fit(y, fe, d):
    m = pf.fepois(f"{y} ~ {RHS} | {fe}", data=d, vcov={"CRV1": "author"})
    b, se = float(m.coef()["has_company"]), float(m.se()["has_company"])
    return b, se

def keep(d, key, ys):  # 2편 이상이고 결과 합이 양수인 집단
    g = d.groupby(key)
    ok = g[ys[0]].transform("size") > 1
    for y in ys: ok &= g[y].transform("sum") > 0
    return d[ok]

def report(tag, d, ys):
    d = d.assign(au_sid=d.author.astype(str) + "_" + d.sid.astype(int).astype(str))
    s = keep(d, "au_sid", ys)
    v = s.groupby("au_sid").has_company.nunique()
    print(f"\n[{tag}] 저자 {s.author.nunique():,} | 행 {len(s):,} | 처치 변동 집단 {(v>1).sum():,}")
    for y in ys:
        for lab, fe in [("author FE, 같은 표본", "author + year"), ("author×subfield FE", "au_sid + year")]:
            b, se = fit(y, fe, s)
            rows.append((tag, y, lab, b, se, b-1.96*se, b+1.96*se, np.exp(b)))
            print(f"  {y:6s} {lab:22s} b={b:.3f} se={se:.3f} [{b-1.96*se:.3f}, {b+1.96*se:.3f}]")

rows = []
X = pd.read_parquet(f"{OUT}/X_rs.parquet")
t = X.groupby("author")[["n_pat","n_ext"]].transform("sum")
C = X[(t.n_pat > 0) & (t.n_ext > 0)]
report("705", C, ["n_pat","n_ext"])

P = pd.read_parquet("results_author_fe_v2/panel_author_paper.parquet")
P = P[(P.authors_capped == 0) & P.year.notna() & P.sid.notna() & (P.n_auth >= 1)].copy()
n = P.groupby("author").oaid.transform("size"); P = P[(n >= 3) & (n <= n.quantile(.995))].copy()
P["year"] = P.year.astype(int); P["log_auth"] = np.log1p(P.n_auth); P["log_refs"] = np.log1p(P.n_refs)
report("full_panel", P, ["n_pat"])
report("full_panel_science", P, ["cited_by"])

print("\n[분야 하나씩 제외: 705명, 저자 FE, 동일기업 제외]")
for f in C.field.value_counts().head(8).index:
    b, se = fit("n_ext", "author + year", keep(C[C.field != f], "author", ["n_ext"]))
    print(f"  -{f:40s} b={b:.3f} se={se:.3f}")

pd.DataFrame(rows, columns=["sample","outcome","model","b","se","lo","hi","multiple"]
             ).to_csv(f"{OUT}/topic_fe.csv", index=False)
