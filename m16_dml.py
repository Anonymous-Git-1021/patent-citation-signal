from common_review import *
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.model_selection import GroupKFold
d = loadfull().reset_index(drop=True)
num = ["n_countries", "log_auth", "log_refs", "is_oa"]
d["y"] = (d.n_pat > 0).astype(float); d["t"] = d.has_company.astype(float)
W = d[["y", "t"] + num] - d.groupby("author")[["y", "t"] + num].transform("mean")
X = W[num].assign(year=d.year, sid=d.sid)
u = np.zeros(len(d)); v = np.zeros(len(d))
for tr, te in GroupKFold(5).split(X, groups=d.author):
    for target, out in [(W.y, u), (W.t, v)]:
        m = H(max_iter=200, learning_rate=0.05, random_state=42).fit(X.iloc[tr], target.iloc[tr])
        out[te] = target.iloc[te] - m.predict(X.iloc[te])
th = (v @ u) / (v @ v)
s = pd.Series(v*(u - th*v)).groupby(d.author).sum()
se = np.sqrt((s**2).sum()) / (v @ v)
print(f"DML any patent citation: {th:.4f} se={se:.4f} [{th-1.96*se:.4f}, {th+1.96*se:.4f}]")
pd.DataFrame([dict(est=th, se=se)]).to_csv("results_review/m16_dml.csv", index=False)
