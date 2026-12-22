# =====================================================================
# analysis_v3.py (동일표본 창 비교 추가판)
# 필요: d_selfcite.parquet, pa_selfcite.parquet, lens_patents_all.parquet
# 환경변수: STAGES="1,...,9"(기본 전체), N_PERM=300, NJOBS=4, DATA_END=(자동)
# =====================================================================
import os, re, time, warnings, traceback
import numpy as np, pandas as pd, patsy
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats, optimize
warnings.filterwarnings("ignore")

# ---------------- 설정 ----------------
OUT = "results_v3"; os.makedirs(OUT, exist_ok=True)
D_FILE, PA_FILE, LENS = "d_selfcite.parquet", "pa_selfcite.parquet", "lens_patents_all.parquet"
WINDOWS = [2, 3, 5, 8, 12, 15]
MAXFUS = [8, 12]                         # Cox 최대 관찰기간(년)
FIXED_K = [8, 15]                        # [추가] 동일표본 비교의 고정표본: cw(K) 표본에서 창 ≤ K를 모두 비교
BUCKETS = [(0, 2), (3, 5), (6, 8), (9, 12), (13, 15)]   # [추가] 비누적 시차 구간
STAGES = {int(x) for x in os.environ.get("STAGES", "1,2,3,4,5,6,7,8,9").split(",")}
N_PERM = int(os.environ.get("N_PERM", 300)); NJOBS = int(os.environ.get("NJOBS", 4)); SEED = 42
AUDIT_LABELS, AUDIT_KEY = "audit_v3_labels.csv", "audit_v3_key.csv"
AUDIT_N = {"strict": 50, "medium_only": 150, "unmatched_near": 150, "unmatched_far": 150}
SIM_NEAR = 60
ALLOW_SINGLE = True
CTRL = "n_countries + log_auth + log_refs + is_oa + C(year) + C(sid)"
RHS0 = "n_countries + log_auth + log_refs + is_oa + C(year)"

def stage(num, name):
    def deco(fn):
        if num not in STAGES:
            print(f"[{name}] 건너뜀", flush=True); return fn
        t = time.time(); print(f"\n{'='*72}\n[{name}] 시작\n{'='*72}", flush=True)
        try: fn(); print(f"[{name}] 완료 ({time.time()-t:.0f}초)", flush=True)
        except Exception: print(f"[{name}] 실패\n" + traceback.format_exc(), flush=True)
        return fn
    return deco

def save(name, df, show=True):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    if show: print(df.round(3).to_string(index=False), flush=True)

def ppml(y, data, rhs=None):
    rhs = rhs or f"has_company + {CTRL}"
    return smf.glm(f"{y} ~ {rhs}", data=data, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": data["sid"].values})

# ---------------- 데이터 ----------------
d = pd.read_parquet(D_FILE).reset_index(drop=True)
pa = pd.read_parquet(PA_FILE)
LP = pd.read_parquet(LENS).drop_duplicates("doc_number").set_index("doc_number")
d["year"] = d.year.astype(int); d["sid"] = d.sid.astype(int); d["is_oa"] = d.is_oa.astype(float)
for c in ["log_auth", "log_refs"]:
    if c not in d: d[c] = np.log1p(d["n_auth" if c == "log_auth" else "n_refs"])
print("d:", d.shape, "| 기업 논문:", int(d.has_company.sum()), "| 인용 쌍:", len(pa), "| Lens 특허:", len(LP), flush=True)

LPy = pd.to_numeric(LP["year"], errors="coerce")
pw = pa[["oaid", "pk", "self_medium"]].merge(d[["oaid", "year"]].rename(columns={"year": "py"}), on="oaid", how="inner")
pw["pyr"] = pw.pk.map(LPy); pw["lag"] = pw.pyr - pw.py
valid = pw.lag.notna() & (pw.lag >= 0)
print(f"시차 진단: 전체 쌍 {len(pw)} | 특허연도 없음 {int(pw.lag.isna().sum())} | 음수 시차 {int((pw.lag < 0).sum())} | 유효 {int(valid.sum())}")
print("시차 분포(유효):", pw.loc[valid, "lag"].describe().round(2).to_dict(), flush=True)

yc = pw.pyr.dropna().astype(int).value_counts().sort_index()
def detect_end(yc):
    for y in sorted(yc.index, reverse=True):
        prev = yc.loc[(yc.index < y) & (yc.index >= y - 5)]
        if len(prev) >= 3 and yc[y] >= 0.5 * prev.median(): return int(y)
    return int(yc.index.max())
DATA_END = int(os.environ.get("DATA_END", 0)) or detect_end(yc)
print("특허연도별 쌍 수(끝 8개):", yc.tail(8).to_dict(), "\n→ 데이터 종료연도 DATA_END =", DATA_END,
      "(틀리면 DATA_END=2023 식으로 환경변수 지정)", flush=True)
cw = lambda k: (d.year.values + k <= DATA_END)
for k in sorted(set(WINDOWS + FIXED_K)): print(f"  창 {k}년 완전창 표본: {int(cw(k).sum())}편 (기업 {int(d.has_company.values[cw(k)].sum())})")

def build_range(a, b, ext=False):        # [추가] 시차가 a~b년(포함)인 인용 수
    m = valid & pw.lag.between(a, b)
    if ext: m &= pw.self_medium.eq(0)
    c = pw.loc[m].groupby("oaid").size().rename("y")
    return d[["oaid"]].merge(c, left_on="oaid", right_index=True, how="left").y.fillna(0).values
def build_window(k, ext=False): return build_range(0, k, ext)

d["y8e"] = build_window(8, True)
d8 = d[cw(8)].reset_index(drop=True)

# =====================================================================
@stage(1, "1. 고정 인용 창")
def s1():
    rows = []
    for k in WINDOWS:
        for sample in ("완전창", "전체표본"):
            mask = cw(k) if sample == "완전창" else np.ones(len(d), bool)
            dd = d[mask].copy()
            if dd.has_company.sum() < 500 or dd.sid.nunique() < 20:
                print(f"창 {k} {sample}: 표본 부족, 건너뜀"); continue
            co = dd.has_company.values == 1
            for ext in (False, True):
                lab = "자기인용제외" if ext else "전체"
                y = build_window(k, ext)[mask]; tot = build_window(99, ext)[mask]
                dd["y"] = y; dd["ya"] = (y > 0).astype(int)
                m = ppml("y", dd)
                rows.append(dict(표본=sample, 창=k, 정의=lab, 구분="전체", n=len(dd), n_기업=int(co.sum()),
                                 b=m.params["has_company"], se=m.bse["has_company"], 배수=np.exp(m.params["has_company"]),
                                 비율_기업=dd.loc[co, "ya"].mean(), 비율_비기업=dd.loc[~co, "ya"].mean(),
                                 포착률_기업=y[co].sum() / max(tot[co].sum(), 1), 포착률_비기업=y[~co].sum() / max(tot[~co].sum(), 1)))
                try:
                    m2 = ppml("y", dd, f"has_company:C(domain) + {CTRL}")
                    for p in [p for p in m2.params.index if "has_company" in p]:
                        rows.append(dict(표본=sample, 창=k, 정의=lab, 구분=p.split("[")[-1].rstrip("]"),
                                         b=m2.params[p], se=m2.bse[p], 배수=np.exp(m2.params[p])))
                except Exception as e: print("도메인 모형 실패", k, lab, str(e)[:60])
                kp = dd.groupby("sid").ya.transform("sum").values > 0
                db = dd[kp]
                try:
                    ml = smf.logit(f"ya ~ has_company + {CTRL}", data=db).fit(disp=0, cov_type="cluster", cov_kwds={"groups": db.sid.values})
                    rows.append(dict(표본=sample, 창=k, 정의=lab, 구분="logit(1건 이상)", b=ml.params["has_company"], se=ml.bse["has_company"], 배수=np.exp(ml.params["has_company"])))
                except Exception as e: print("logit 실패", k, sample, lab, str(e)[:60])
                try:
                    lp = smf.ols(f"ya ~ has_company + {CTRL}", data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.sid.values})
                    rows.append(dict(표본=sample, 창=k, 정의=lab, 구분="LPM(확률 차이)", b=lp.params["has_company"], se=lp.bse["has_company"]))
                except Exception as e: print("LPM 실패", k, sample, lab, str(e)[:60])
    save("s1_fixed_window", pd.DataFrame(rows))
    print("해석: 완전창에서 창이 길어져도 계수가 유지되는지, 짧은 창에서 더 큰지(속도 효과), 포착률 격차를 보세요.")

# =====================================================================
@stage(2, "2. Cox 생존분석")
def s2():
    try:
        from lifelines import CoxPHFitter
        from lifelines.statistics import proportional_hazard_test
    except ImportError:
        print("lifelines 미설치"); return
    v = pw[valid]
    fe = {"전체": v.groupby("oaid").lag.min(), "자기인용제외": v[v.self_medium == 0].groupby("oaid").lag.min()}
    base = ["oaid", "sid", "year", "domain", "has_company", "n_countries", "log_auth", "log_refs", "is_oa"]
    cols = ["T", "E", "sid", "year", "has_company", "n_countries", "log_auth", "log_refs", "is_oa"]
    def cox_df(f, T):
        x = d[base].copy(); lagv = x.oaid.map(f)
        cmax = np.minimum(T, DATA_END - x.year.values)
        E = (lagv.notna() & (lagv <= cmax)).astype(int)
        x["E"] = E; x["T"] = np.where(E == 1, lagv.fillna(0) + 0.5, cmax + 1.0)
        return x
    def fit(x):
        c = CoxPHFitter(); c.fit(x[cols], "T", "E", strata=["sid"], robust=True); return c
    def row(lab, T, kind, c):
        s = c.summary.loc["has_company"]
        return dict(정의=lab, 관찰기간=T, 구분=kind, HR=s["exp(coef)"], coef=s["coef"], se=s["se(coef)"], p=s["p"])
    rows = []
    for lab, f in fe.items():
        for T in MAXFUS:
            x = cox_df(f, T)
            print(f"[{lab}, 관찰 {T}년] 사건 {int(x.E.sum())}/{len(x)} (기업 {int(x[x.has_company==1].E.sum())})", flush=True)
            c = fit(x); rows.append(row(lab, T, "전체", c))
            try:
                ph = proportional_hazard_test(c, x[cols], time_transform="rank")
                print("  비례위험 검정(has_company):", ph.summary.loc["has_company"].round(4).to_dict(), flush=True)
            except Exception as e: print("  PH 검정 생략:", str(e)[:70])
            edges = sorted({0, 2, 5, 8, T + 1}); edges = [e for e in edges if e <= T + 1]
            for a, b in zip(edges[:-1], edges[1:]):
                r = x[x["T"] > a].copy(); r["E"] = ((r.E == 1) & (r["T"] <= b)).astype(int); r["T"] = np.minimum(r["T"], b) - a
                try: rows.append(row(lab, T, f"구간 {a}~{b}년", fit(r)))
                except Exception as e: print("  구간 실패", a, b, str(e)[:60])
            for dom in sorted(x.domain.unique()):
                try: rows.append(row(lab, T, f"도메인 {dom}", fit(x[x.domain == dom])))
                except Exception as e: print("  도메인 실패", dom, str(e)[:60])
    save("s2_cox", pd.DataFrame(rows))
    fl = fe["전체"].reindex(d.oaid).values
    for g, nm in [(1, "기업"), (0, "비기업")]:
        s = pd.Series(fl[(d.has_company.values == g) & ~np.isnan(fl)])
        print(f"첫 특허 인용까지 시차(인용된 논문만) {nm}: 중앙값 {s.median():.1f}년, 평균 {s.mean():.2f}년, n={len(s)}")

# =====================================================================
def reml(y, v, X=None):
    y = np.asarray(y, float); v = np.asarray(v, float); k = len(y)
    X = np.ones((k, 1)) if X is None else np.asarray(X, float); p = X.shape[1]
    def parts(t2):
        w = 1 / (v + t2); A = X.T @ (X * w[:, None]); beta = np.linalg.solve(A, X.T @ (w * y)); return w, A, beta, y - X @ beta
    def nll(t2):
        w, A, beta, r = parts(t2); return 0.5 * (np.log(v + t2).sum() + np.linalg.slogdet(A)[1] + (w * r * r).sum())
    t2 = optimize.minimize_scalar(nll, bounds=(0, max(10 * np.var(y), 1.0)), method="bounded").x
    if nll(0.0) <= nll(t2) + 1e-9: t2 = 0.0
    w, A, beta, r = parts(t2); q = (w * r * r).sum() / max(k - p, 1)
    cov = np.linalg.inv(A) * max(1.0, q); se = np.sqrt(np.diag(cov)); tc = stats.t.ppf(.975, max(k - p, 1))
    w0 = 1 / v; s2 = (k - 1) * w0.sum() / (w0.sum() ** 2 - (w0 ** 2).sum())
    return dict(k=k, p=p, beta=beta, se=se, lo=beta - tc * se, hi=beta + tc * se, cov=cov, tau=np.sqrt(t2), t2=t2, I2=t2 / (t2 + s2), tc=tc)

def meta_line(lab, y, v):
    r = reml(y, v); t = stats.t.ppf(.975, max(r["k"] - 2, 1)); sp = np.sqrt(r["t2"] + r["se"][0] ** 2)
    return dict(구분=lab, k=r["k"], 평균=r["beta"][0], se=r["se"][0], lo=r["lo"][0], hi=r["hi"][0],
                예측lo=r["beta"][0] - t * sp, 예측hi=r["beta"][0] + t * sp, tau=r["tau"], I2=r["I2"], 배수=np.exp(r["beta"][0]))

@stage(3, "3. 분야 REML 메타분석")
def s3():
    non = d[d.has_company == 0]
    base = non.groupby("sid").n_pairs.apply(lambda s: (s > 0).mean()).rename("base_pat")
    edu = d[d.has_company == 1].groupby("sid").has_edu.mean().rename("edu_share") if "has_edu" in d else None
    rows = []
    for sid, g in d.groupby("sid"):
        nco = int(g.has_company.sum()); nnon = len(g) - nco; kcp = int(((g.has_company == 1) & (g.n_pairs > 0)).sum())
        if nco < 20 or nnon < 20 or kcp < 3: continue
        r = dict(sid=sid, domain=g.domain.iloc[0], n_co=nco, n_non=nnon, k_cp=kcp)
        try:
            for y, k in [("cited_by", "sci"), ("n_pairs", "pat"), ("n_ext_medium", "ext")]:
                m = smf.glm(f"{y} ~ has_company + {RHS0}", data=g, family=sm.families.Poisson()).fit(cov_type="HC1")
                r[f"b_{k}"], r[f"se_{k}"] = m.params["has_company"], m.bse["has_company"]
            gi = g.reset_index(drop=True); gi["pid"] = gi.index
            stk = pd.concat([gi.assign(y=gi.cited_by, tech=0), gi.assign(y=gi.n_ext_medium, tech=1)], ignore_index=True)
            ms = smf.glm("y ~ tech*(has_company + n_countries + log_auth + log_refs + is_oa) + C(year)*tech", data=stk,
                         family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": stk.pid.values})
            r["b_dif"], r["se_dif"] = ms.params["tech:has_company"], ms.bse["tech:has_company"]
            if all(np.isfinite([r[k] for k in r if k.startswith(("b_", "se_"))])) and all(abs(r[k]) < 15 for k in r if k.startswith("b_")):
                rows.append(r)
        except Exception as e: print("분야 실패", sid, str(e)[:60])
    F = pd.DataFrame(rows).merge(base, left_on="sid", right_index=True, how="left")
    if edu is not None: F = F.merge(edu, left_on="sid", right_index=True, how="left")
    F["log_base_pat"] = np.log(F.base_pat.clip(lower=F.base_pat[F.base_pat > 0].min()))
    save("s3_field_coefs", F, show=False); print("추정 분야 수:", len(F))
    out, mod = [], []
    for k, lab in [("sci", "학술 인용"), ("pat", "특허 인용(전체)"), ("ext", "특허 인용(자기인용 제외)"), ("dif", "기술−과학 차이")]:
        y, v = F[f"b_{k}"], F[f"se_{k}"] ** 2
        out.append({"결과": lab, **meta_line("전체", y, v)})
        for dom, g in F.groupby("domain"):
            if len(g) >= 5: out.append({"결과": lab, **meta_line(dom, g[f"b_{k}"], g[f"se_{k}"] ** 2)})
        for nm, form in [("도메인", "C(domain)"), ("도메인+기저율", "C(domain) + log_base_pat")]:
            X = patsy.dmatrix(form, F, return_type="dataframe"); r = reml(y, v, X.values); m_ = r["p"] - 1
            bm_, cm = r["beta"][1:], r["cov"][1:, 1:]; Fs = float(bm_ @ np.linalg.solve(cm, bm_) / m_)
            mod.append(dict(결과=lab, 모형=nm, tau=r["tau"], I2=r["I2"], F_moderators=Fs, p=1 - stats.f.cdf(Fs, m_, max(r["k"] - r["p"], 1)),
                            **{c: f"{b:.3f}({s:.3f})" for c, b, s in zip(X.columns[1:], bm_, r["se"][1:])}))
        loo = [reml(np.delete(y.values, i), np.delete(v.values, i))["beta"][0] for i in range(len(F))]
        r0 = reml(y, v); z = (y.values - r0["beta"][0]) / np.sqrt(v.values + r0["t2"])
        eg = sm.OLS(y.values / np.sqrt(v.values), sm.add_constant(1 / np.sqrt(v.values))).fit()
        print(f"[{lab}] LOO 평균 범위 {min(loo):.3f}~{max(loo):.3f} | |z|>3 분야: {F.loc[np.abs(z) > 3, 'sid'].tolist()} | Egger 절편 p={eg.pvalues[0]:.3f}")
    save("s3_meta_overall", pd.DataFrame(out)); save("s3_meta_regression", pd.DataFrame(mod))

# =====================================================================
@stage(4, "4. 용량-반응")
def s4():
    if "n_company_authors" not in d: print("n_company_authors 열 없음: 생략"); return
    d["co_share"] = np.where(d.has_company == 1, d.n_company_authors.fillna(0) / d.n_auth.clip(lower=1), 0.0)
    cut = pd.cut(d.co_share, [0, .25, .5, .75, 1.0001], labels=["1_le25", "2_25_50", "3_50_75", "4_gt75"], right=True)
    d["dose"] = np.where(d.has_company == 0, "0_none", cut.astype(str))
    d2 = d[d.dose != "nan"].copy(); print("구간 분포:", d2.dose.value_counts().sort_index().to_dict())
    d2["ninst"] = np.where(d2.has_company == 0, "0_none", "n" + np.minimum(d2.n_company_inst.fillna(1), 3).astype(int).astype(str))
    rows = []
    for y in ["n_ext_medium", "cited_by"]:
        for var in ["dose", "ninst"]:
            m = ppml(y, d2, f"C({var}, Treatment('0_none')) + {CTRL}")
            names = [p for p in m.params.index if var in p and "T." in p]
            for p in names: rows.append(dict(결과=y, 변수=var, 구간=p.split("T.")[-1].rstrip("]"), b=m.params[p], se=m.bse[p], 배수=np.exp(m.params[p])))
            if len(names) >= 2:
                R = np.zeros(len(m.params)); R[list(m.params.index).index(names[-1])] = 1; R[list(m.params.index).index(names[0])] = -1
                t = m.t_test(R); rows.append(dict(결과=y, 변수=var, 구간="최고−최저 구간 차이", b=float(t.effect[0]), se=float(t.sd[0][0]), 배수=np.exp(float(t.effect[0]))))
    g = d[d.has_company == 1]
    for y in ["n_ext_medium", "cited_by"]:
        m = ppml(y, g, f"co_share + {CTRL}")
        rows.append(dict(결과=y, 변수="기업논문 내 연속 co_share", 구간="+1.0(0→100%)", b=m.params["co_share"], se=m.bse["co_share"], 배수=np.exp(m.params["co_share"])))
    save("s4_dose_response", pd.DataFrame(rows))
    print("해석: 구간이 올라갈수록 배수가 단조 증가하면 용량-반응 증거(탐색적).")

# =====================================================================
@stage(5, "5. RIR·ITCV")
def s5():
    G = d["sid"].nunique(); rows = []
    for y in ["n_pairs", "n_ext_medium", "cited_by"]:
        d["ly"] = np.log1p(d[y])
        m = smf.ols(f"ly ~ has_company + {CTRL}", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.sid.values})
        b, se = m.params["has_company"], m.bse["has_company"]; df = m.df_resid; tc = stats.t.ppf(.975, df); t = b / se
        thr = tc * se; rir = 100 * (1 - thr / abs(b)) if abs(b) > thr else 0.0
        r = np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + df)); rs = tc / np.sqrt(tc ** 2 + df); itcv = (abs(r) - rs) / (1 - rs) if abs(r) > rs else 0.0
        rows.append(dict(결과=y, b_log1p=b, se=se, t=t, RIR_pct=rir, ITCV=itcv, 군집수=G))
    save("s5_rir_itcv", pd.DataFrame(rows))
    d["ly"] = np.log1p(d.n_ext_medium); itcv = rows[1]["ITCV"]; covs = ["log_auth", "log_refs", "n_countries", "is_oa"]
    def resid(dep, rhs):
        Y, X = patsy.dmatrices(f"{dep} ~ {rhs}", d, return_type="dataframe")
        return (Y.iloc[:, 0] - X @ np.linalg.lstsq(X.values, Y.iloc[:, 0].values, rcond=None)[0]).values
    imp = []
    for z in covs:
        others = " + ".join([c for c in covs if c != z]) + " + C(year) + C(sid)"
        rx, rz, ry = resid("has_company", others), resid(z, others), resid("ly", others)
        imp.append(dict(통제변수=z, r_xz=np.corrcoef(rx, rz)[0, 1], r_yz=np.corrcoef(ry, rz)[0, 1], impact=np.corrcoef(rx, rz)[0, 1] * np.corrcoef(ry, rz)[0, 1]))
    I = pd.DataFrame(imp); I["ITCV_자기인용제외"] = itcv; I["ITCV/|impact|"] = itcv / I.impact.abs()
    save("s5_impact_compare", I)
    print("해석: ITCV/|impact|가 클수록 미관측 교란이 관측 통제변수보다 훨씬 강해야 결과가 뒤집힘(근사).")

# =====================================================================
@stage(6, "6. 시기별 이질성 (8년 완전창 표본)")
def s6():
    rows = []
    sets = [("2000-2005", 2000, 2005), ("2006-2010", 2006, 2010), ("2011-2016", 2011, 2016)] + \
           [(f"롤링 {a}-{a+4}", a, a + 4) for a in range(2000, 2013)]
    for lab, a, b in sets:
        g = d8[d8.year.between(a, b)]
        if g.has_company.sum() < 200: continue
        try:
            m = ppml("y8e", g)
            rows.append(dict(구간=lab, 도메인="전체", n=len(g), b=m.params["has_company"], se=m.bse["has_company"], 배수=np.exp(m.params["has_company"])))
            m2 = ppml("y8e", g, f"has_company:C(domain) + {CTRL}")
            for p in [p for p in m2.params.index if "has_company" in p]:
                rows.append(dict(구간=lab, 도메인=p.split("[")[-1].rstrip("]"), n=len(g), b=m2.params[p], se=m2.bse[p], 배수=np.exp(m2.params[p])))
        except Exception as e: print("구간 실패", lab, str(e)[:60])
    R = pd.DataFrame(rows); save("s6_period", R, show=False)
    print(R[(R.도메인 == "전체")].round(3).to_string(index=False))
    for cut in [2006, 2011]:
        d8["late"] = (d8.year >= cut).astype(int)
        m = ppml("y8e", d8, f"has_company + has_company:late + {CTRL}")
        print(f"초기 대 후기(>= {cut}) 상호작용: b={m.params['has_company:late']:.3f} (se {m.bse['has_company:late']:.3f}, p={m.pvalues['has_company:late']:.3f})")
    print("해석: 사후 패턴은 탐색적 명제로만 표기.")

# =====================================================================
@stage(7, "7. 층화 순열검정 (8년 완전창 표본)")
def s7():
    from joblib import Parallel, delayed
    dm = patsy.dmatrix(f"has_company + {RHS0} + C(sid)", d8, return_type="dataframe")
    X = dm.values; ci = list(dm.columns).index("has_company"); y = d8.y8e.values; t0 = d8.has_company.values.astype(float)
    groups = [ix for ix in d8.groupby(["sid", "year"]).indices.values() if len(ix) > 1]
    obs = sm.GLM(y, X, family=sm.families.Poisson()).fit().params[ci]
    def one(seed):
        rng = np.random.default_rng(seed); t = t0.copy()
        for ix in groups: t[ix] = rng.permutation(t[ix])
        Xp = X.copy(); Xp[:, ci] = t
        try: return sm.GLM(y, Xp, family=sm.families.Poisson()).fit().params[ci]
        except Exception: return np.nan
    null = np.array(Parallel(n_jobs=NJOBS, backend="threading")(delayed(one)(SEED + i) for i in range(N_PERM)))
    null = null[np.isfinite(null)]
    p = (1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null))
    save("s7_permutation", pd.DataFrame([dict(관측계수=obs, 순열평균=null.mean(), 순열SD=null.std(), 순열최대=np.abs(null).max(), 반복=len(null), p값=p)]))

# =====================================================================
# [추가] 9단계: 동일표본 창 비교 + 비누적 시차 구간 분해
# =====================================================================
@stage(9, "9. 동일표본 창 비교")
def s9():
    def diff_test(dd, ya, yb):
        """같은 논문 표본에서 결과 a, b를 쌓아 has_company 계수 차이(b−a)를 검정. 창별 연도·분야 수준 차이를 허용."""
        st = pd.concat([dd.assign(y=ya, win=0), dd.assign(y=yb, win=1)], ignore_index=True)
        f = (f"has_company*win + n_countries + log_auth + log_refs + is_oa + C(year) + C(sid)"
             f" + win:C(year) + win:C(sid)")
        m = ppml("y", st, f)
        b0, di = m.params["has_company"], m.params["has_company:win"]
        return b0, b0 + di, di, m.bse["has_company:win"], m.pvalues["has_company:win"]

    rowsA, rowsT, rowsB, rowsBT = [], [], [], []
    for K in FIXED_K:
        mask = cw(K); dd = d[mask].copy()
        if dd.has_company.sum() < 500 or dd.sid.nunique() < 20:
            print(f"고정표본 cw({K}): 표본 부족, 건너뜀"); continue
        co = dd.has_company.values == 1; wins = [k for k in WINDOWS if k <= K]
        yrs = f"{int(dd.year.min())}~{int(dd.year.max())}"
        print(f"\n[고정표본 cw({K})] 논문 {len(dd)}편, 기업 {int(co.sum())}편, 논문연도 {yrs}, 비교 창 {wins}", flush=True)
        for ext in (False, True):
            lab = "자기인용제외" if ext else "전체"
            Y = {k: build_window(k, ext)[mask] for k in wins}
            # (a) 창별 계수 (표본 동일)
            for k in wins:
                try:
                    dd["y"] = Y[k]; m = ppml("y", dd)
                    rowsA.append(dict(고정표본=f"cw({K})", 정의=lab, 창=k, n=len(dd), n_기업=int(co.sum()),
                                      b=m.params["has_company"], se=m.bse["has_company"], 배수=np.exp(m.params["has_company"]),
                                      비율_기업=(Y[k][co] > 0).mean(), 비율_비기업=(Y[k][~co] > 0).mean(),
                                      포착률_기업=Y[k][co].sum() / max(Y[K][co].sum(), 1), 포착률_비기업=Y[k][~co].sum() / max(Y[K][~co].sum(), 1)))
                except Exception as e: print("창별 모형 실패", K, lab, k, str(e)[:60])
            # (b) 창 k 대비 최장 창(K) 계수 차이 검정
            for k in wins[:-1]:
                try:
                    bk, bK, di, se, p = diff_test(dd, Y[k], Y[wins[-1]])
                    rowsT.append(dict(고정표본=f"cw({K})", 정의=lab, 비교=f"{k}년 → {wins[-1]}년", b_짧은창=bk, b_긴창=bK, 차이=di, se=se, p=p))
                except Exception as e: print("차이 검정 실패", K, lab, k, str(e)[:60])
            # (c) 비누적 시차 구간별 프리미엄
            bks = [(a, b) for a, b in BUCKETS if b <= K]
            YB = {(a, b): build_range(a, b, ext)[mask] for a, b in bks}
            for (a, b) in bks:
                try:
                    dd["y"] = YB[(a, b)]; m = ppml("y", dd)
                    r = dict(고정표본=f"cw({K})", 정의=lab, 구간=f"{a}~{b}년", 구분="전체",
                             평균인용_기업=YB[(a, b)][co].mean(), 평균인용_비기업=YB[(a, b)][~co].mean(),
                             b=m.params["has_company"], se=m.bse["has_company"], 배수=np.exp(m.params["has_company"]))
                    r["절대차이"] = r["평균인용_기업"] - r["평균인용_비기업"]; rowsB.append(r)
                    try:
                        m2 = ppml("y", dd, f"has_company:C(domain) + {CTRL}")
                        for p_ in [p_ for p_ in m2.params.index if "has_company" in p_]:
                            rowsB.append(dict(고정표본=f"cw({K})", 정의=lab, 구간=f"{a}~{b}년", 구분=p_.split("[")[-1].rstrip("]"),
                                              b=m2.params[p_], se=m2.bse[p_], 배수=np.exp(m2.params[p_])))
                    except Exception as e: print("구간 도메인 실패", K, lab, a, b, str(e)[:60])
                except Exception as e: print("구간 모형 실패", K, lab, a, b, str(e)[:60])
            # (d) 첫 구간 대비 나중 구간 계수 차이
            for (a, b) in bks[1:]:
                try:
                    b0, b1, di, se, p = diff_test(dd, YB[bks[0]], YB[(a, b)])
                    rowsBT.append(dict(고정표본=f"cw({K})", 정의=lab, 비교=f"{bks[0][0]}~{bks[0][1]}년 → {a}~{b}년", b_첫구간=b0, b_나중구간=b1, 차이=di, se=se, p=p))
                except Exception as e: print("구간 차이 검정 실패", K, lab, a, b, str(e)[:60])
    A, T, B, BT = pd.DataFrame(rowsA), pd.DataFrame(rowsT), pd.DataFrame(rowsB), pd.DataFrame(rowsBT)
    for nm, df in [("s9_same_sample_windows", A), ("s9_window_diff_tests", T), ("s9_lag_buckets", B), ("s9_bucket_diff_tests", BT)]:
        if len(df): save(nm, df)
    print("해석: (1) 같은 표본에서 창이 길어질수록 계수가 유지/증가/감소하는가, (2) 구간별 배수가 시차에 따라 어떻게 변하는가")
    print("      (짧은 시차 구간이 크면 기업 논문이 더 빨리 인용, 긴 시차 구간에서도 양이면 지속), (3) 차이 검정이 유의한가.")
    print("주의: 고정표본은 오래된 논문(cw(15)는 대략 2008년 이전)에 한정되므로 일반화에는 한계가 있음.")

# =====================================================================
@stage(8, "8. 이름 매칭 감사")
def s8():
    try:
        from rapidfuzz import fuzz; sim = lambda a, b: fuzz.token_sort_ratio(a, b)
    except ImportError:
        import difflib; sim = lambda a, b: 100 * difflib.SequenceMatcher(None, a, b).ratio()
    LEGAL = {"INC","INCORPORATED","LLC","LTD","LIMITED","CO","COMPANY","CORP","CORPORATION","PLC","GMBH","AG","SA","SAS",
             "SPA","BV","NV","AB","AS","OY","KK","LP","LLP","PTE","PTY","SRL","SARL","KG","THE","AND","KABUSHIKI","KAISHA"}
    nrm = lambda s: " ".join(t for t in re.sub(r"[^A-Z0-9 ]", " ", str(s).upper().replace("&", " AND ")).split() if t not in LEGAL)
    def kappa(a, b):
        a, b = np.asarray(a), np.asarray(b); po = (a == b).mean()
        pe = sum((a == c).mean() * (b == c).mean() for c in (0, 1)); return (po - pe) / (1 - pe) if pe < 1 else np.nan

    if not os.path.exists(AUDIT_LABELS):
        cp = pa[pa.has_company == 1].copy(); cp = cp[cp.pk.isin(LP.index)].reset_index(drop=True)
        fn = {o: [str(x) for x in list(v)] for o, v in zip(d.oaid, d.company_names)}
        ap, ow = LP.applicants.to_dict(), LP.owners.to_dict()
        pnames = lambda k: list(dict.fromkeys([str(x) for x in list(ap.get(k, []))] + [str(x) for x in list(ow.get(k, []))]))
        cp["strat"] = np.select([cp.m == 3, cp.m == 2], ["strict", "medium_only"], "unmatched")
        un = cp.strat == "unmatched"; sims = np.zeros(len(cp))
        for i in np.where(un)[0]:
            fs = [nrm(x) for x in fn.get(cp.oaid.iat[i], [])]; ps = [nrm(x) for x in pnames(cp.pk.iat[i])]
            sims[i] = max((sim(a, b) for a in fs for b in ps if a and b), default=0)
        cp["sim"] = sims
        cp.loc[un, "strat"] = np.where(cp.loc[un, "sim"] >= SIM_NEAR, "unmatched_near", "unmatched_far")
        print("층 크기:", cp.strat.value_counts().to_dict())
        A = pd.concat([cp[cp.strat == s].sample(min(n, (cp.strat == s).sum()), random_state=SEED) for s, n in AUDIT_N.items()])
        A = A.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
        A["audit_id"] = np.arange(1, len(A) + 1)
        A["N_stratum"] = A.strat.map(cp.strat.value_counts())
        A["firm_names"] = A.oaid.map(lambda o: " | ".join(fn.get(o, [])))
        A["pat_names"] = A.pk.map(lambda k: " | ".join(pnames(k)))
        A[["audit_id", "strat", "N_stratum", "oaid", "pk", "sim"]].to_csv(AUDIT_KEY, index=False)
        A[["audit_id", "firm_names", "pat_names"]].assign(rater1="", rater2="", final="", note="").to_csv(AUDIT_LABELS, index=False, encoding="utf-8-sig")
        print(f"""저장: {AUDIT_LABELS} ({len(A)}행), {AUDIT_KEY}(층 정보, 라벨링 중에는 열지 마세요)
라벨링 규칙: firm_names(논문 저자의 기업)와 pat_names(특허 출원인·소유자)가
  같은 기업이거나 모회사·자회사·인수 후 계열이면 1, 다른 기업이면 0, 판단 불가는 비워 두세요.
  rater1, rater2를 서로 보지 않고 독립 입력하고, 불일치 행은 합의 후 final에 0/1을 적으세요.
  끝나면: STAGES=8 nohup python -u analysis_v3.py > audit.log 2>&1 &""")
        return

    L = pd.read_csv(AUDIT_LABELS); K = pd.read_csv(AUDIT_KEY)
    for c in ["rater1", "rater2", "final"]: L[c] = pd.to_numeric(L[c], errors="coerce")
    print(f"라벨 진행: rater1 {int(L.rater1.notna().sum())}/{len(L)}, rater2 {int(L.rater2.notna().sum())}/{len(L)}, final {int(L.final.notna().sum())}")
    both = L.dropna(subset=["rater1", "rater2"])
    if len(both) >= 20:
        print(f"Cohen κ = {kappa(both.rater1, both.rater2):.3f} | 일치율 {(both.rater1 == both.rater2).mean():.3f} | n={len(both)}")
    lab = np.where(L.final.isin([0, 1]), L.final, np.where(L.rater1 == L.rater2, L.rater1, np.nan))
    if ALLOW_SINGLE:
        lab = np.where(np.isnan(lab) & L.rater1.isin([0, 1]) & L.rater2.isna(), L.rater1, lab)
        if (L.rater2.isna() & L.rater1.notna()).any(): print("[주의] rater2 없는 행은 rater1로 잠정 분석(독립 확인 전)")
    L["label"] = lab; M = L.merge(K, on="audit_id")
    n_dis = int((M.rater1.notna() & M.rater2.notna() & (M.rater1 != M.rater2) & ~M.final.isin([0, 1])).sum())
    print(f"불일치이고 final 미입력으로 제외된 행: {n_dis}")
    M = M.dropna(subset=["label"])
    if len(M) == 0: print("유효 라벨이 없어 종료"); return

    rng = np.random.default_rng(SEED); rows, draws, N = [], {}, {}
    for s, g in M.groupby("strat"):
        n, k_ = len(g), int(g.label.sum()); Ns = int(g.N_stratum.iloc[0]); N[s] = Ns
        draws[s] = rng.beta(1 + k_, 1 + n - k_, 20000)
        rows.append(dict(층=s, N_층=Ns, 라벨수=n, 같은기업=k_, 비율=k_ / n, lo=np.percentile(draws[s], 2.5), hi=np.percentile(draws[s], 97.5)))
    save("s8_audit_strata", pd.DataFrame(rows))
    print("해석: strict·medium_only의 비율 = 정밀도, unmatched_near·far의 비율 = 누락률(은닉 자기 인용).")

    need = {"strict", "medium_only", "unmatched_near", "unmatched_far"}
    if not need <= set(draws): print("일부 층 라벨 부족: 보정 추정 생략"); return
    Ntot = sum(N.values()); R = N["strict"] + N["medium_only"]
    T = sum(N[s] * draws[s] for s in need)
    s_true = T / Ntot; s_now = R / Ntot
    c = (Ntot - T) / (Ntot - R)
    bm = ppml("n_ext_medium", d).params["has_company"]
    bcor = bm + np.log(c)
    q = lambda v: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    out = pd.DataFrame([dict(지표="현재 분류의 자기 인용 비중(strict+medium)", 평균=s_now, lo=np.nan, hi=np.nan),
                        dict(지표="감사 보정 자기 인용 비중", 평균=q(s_true)[0], lo=q(s_true)[1], hi=q(s_true)[2]),
                        dict(지표="보정 프리미엄 계수 b", 평균=q(bcor)[0], lo=q(bcor)[1], hi=q(bcor)[2]),
                        dict(지표="보정 프리미엄 배수", 평균=q(np.exp(bcor))[0], lo=q(np.exp(bcor))[1], hi=q(np.exp(bcor))[2])])
    save("s8_audit_corrected", out)
    print(f"기준: 현재 자기 인용 제외 프리미엄 b={bm:.3f} (x{np.exp(bm):.2f})")
    print("주의: 외부 인용이 기업 논문 전체에서 같은 배율로 줄어든다고 가정한 근사이며, 구간은 라벨 표집오차만 반영합니다.")

print("\n전체 완료. 결과 폴더:", OUT, flush=True)