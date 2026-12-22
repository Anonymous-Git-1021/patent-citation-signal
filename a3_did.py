from common_review import *
from scipy.stats import chi2
MIN_AUTHORS = 20   # 코호트 최소 저자 수
MAXK = 5           # k>=5 는 코호트별로 합침
d = loadfull()
first = d.groupby("author").year.min()
g = d[d.auth_company == 1].groupby("author").year.min()
d["g"] = d.author.map(g)
d = d[~d.author.isin(g.index[g <= first.loc[g.index]])]   # 처치 전 논문 없는 저자 제외
size = d.dropna(subset=["g"]).groupby("g").author.nunique()
d = d[d.g.isna() | d.g.isin(size.index[size >= MIN_AUTHORS])]
d = d[d.groupby("author").n_pat.transform("sum") > 0].reset_index(drop=True)
k = d.year - d.g
print(f"처치 저자 {d[d.g.notna()].author.nunique():,} | 비처치 저자 {d[d.g.isna()].author.nunique():,} | 행 {len(d):,}", flush=True)
post = k >= 0
cell = "c" + d.g[post].astype(int).astype(str) + "_" + np.minimum(k[post], MAXK).astype(int).astype(str)
D = pd.get_dummies(cell).reindex(d.index, fill_value=0).astype("int8")
L = pd.DataFrame({n: v.astype("int8") for n, v in
                  {"lead_5plus": k <= -5, "lead_4": k == -4, "lead_3": k == -3, "lead_2": k == -2}.items()})
d = pd.concat([d, L, D], axis=1)
print(f"처치 셀 {D.shape[1]}개, 추정 중...", flush=True)
m = fit("n_pat", " + ".join(list(L) + list(D)), "author + year", d)
names = list(m.coef().index); b = m.coef().to_numpy(); V = np.asarray(m._vcov)
rows = []
for n in L:
    if n in names:
        r = row(m, n); rows.append({x: r[x] for x in ["term", "b", "se", "lo", "hi"]})
def add(label, cells):   # 처치 관측치 수 가중 평균
    cells = [c for c in cells if c in names]
    if not cells: return
    idx = [names.index(c) for c in cells]
    w = np.array([D[c].sum() for c in cells], float); w /= w.sum()
    est = float(w @ b[idx]); se = float(np.sqrt(w @ V[np.ix_(idx, idx)] @ w))
    rows.append(dict(term=label, b=est, se=se, lo=est-1.96*se, hi=est+1.96*se))
for j in range(MAXK + 1):
    add(f"ATT_k{j}{'plus' if j == MAXK else ''}", [c for c in D if c.endswith(f"_{j}")])
add("ATT_overall", list(D))
R = pd.DataFrame(rows); R.to_csv("results_review/a3_did.csv", index=False)
print(R.round(3).to_string(index=False))
idx = [names.index(n) for n in L if n in names]
W = float(b[idx] @ np.linalg.solve(V[np.ix_(idx, idx)], b[idx]))
print(f"사전 계수 결합검정: chi2({len(idx)})={W:.3f}, p={chi2.sf(W, len(idx)):.4f}")
