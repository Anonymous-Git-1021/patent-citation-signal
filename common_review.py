import warnings, numpy as np, pandas as pd, pyfixest as pf
warnings.filterwarnings("ignore")
CTRL = "n_countries + log_auth + log_refs + is_oa"
def load705():
    X = pd.read_parquet("results_author_selfcite/X_rs.parquet")
    s = X.groupby("author")[["n_pat", "n_ext"]].transform("sum")
    d = X[(s.n_pat > 0) & (s.n_ext > 0)].copy()
    d["year"] = d.year.astype(int); d["sid"] = d.sid.astype(int)
    return d
def loadfull():
    P = pd.read_parquet("results_author_fe_v2/panel_author_paper.parquet")
    P = P[(P.authors_capped == 0) & P.year.notna() & P.sid.notna() & (P.n_auth >= 1)].copy()
    n = P.groupby("author").oaid.transform("size"); P = P[(n >= 3) & (n <= n.quantile(.995))].copy()
    P["year"] = P.year.astype(int); P["sid"] = P.sid.astype(int)
    P["log_auth"] = np.log1p(P.n_auth); P["log_refs"] = np.log1p(P.n_refs)
    return P
def fit(y, rhs, fe, d):
    d = d[d.groupby("author")[y].transform("sum") > 0]
    return pf.fepois(f"{y} ~ {rhs} + {CTRL} | {fe}", data=d, vcov={"CRV1": "author"})
def row(m, v, **info):
    b, se = float(m.coef()[v]), float(m.se()[v])
    return dict(**info, term=v, b=b, se=se, lo=b-1.96*se, hi=b+1.96*se,
                multiple=np.exp(b), p=float(m.pvalue()[v]), N=int(m._N))
