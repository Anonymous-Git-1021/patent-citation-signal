# analysis_author_rs.py : 무작위 저자 표본에서 자기 인용 제외 저자 FE
import os, re, glob, unicodedata, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyfixest as pf
try:
    from rapidfuzz import fuzz; sim = lambda a, b: fuzz.token_sort_ratio(a, b)
except ImportError:
    import difflib; sim = lambda a, b: 100 * difflib.SequenceMatcher(None, a, b).ratio()

ROLES = os.environ.get("ROLES", "all,first").split(",")
PANEL = "results_author_fe_v2/panel_author_paper.parquet"
WDIR, OUT = "author_selfcite", "results_author_selfcite"; os.makedirs(OUT, exist_ok=True)
FUZZ_T = 90
uniq = lambda L: list(dict.fromkeys(L))

# ---------- Lens 합치기 ----------
SEP = ";;"
split = lambda s: [] if pd.isna(s) else [x.strip() for x in str(s).split(SEP) if x.strip()]
def docnum(k):
    s = str(k).replace("/", "").replace("_", " "); m = re.search(r"US\s*0*(\d+)", s); d = m.group(1) if m else None
    if d and len(d) == 11 and d[:3] in ("200", "201", "202") and d[4] == "0": return d[:4] + d[5:]
    return d
LP_old = pd.read_parquet("lens_patents_all.parquet")[["doc_number", "applicants", "owners"]]
parts = []
for f in sorted(glob.glob("JPIM_Collection_author*.csv")):
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            h = pd.read_csv(f, nrows=0, encoding=enc).columns.tolist()
            df = pd.read_csv(f, dtype=str, usecols=[c for c in ["Display Key", "Applicants", "Owners"] if c in h], encoding=enc); break
        except UnicodeDecodeError: continue
    print(f"  {f}: {len(df):,}행, 열 {list(df.columns)}")
    g = lambda c: df[c] if c in df.columns else pd.Series([np.nan] * len(df), index=df.index)
    parts.append(pd.DataFrame({"doc_number": g("Display Key").map(docnum), "applicants": g("Applicants").map(lambda s: uniq(split(s))),
                               "owners": g("Owners").map(lambda s: uniq(split(s)))}))
LP = pd.concat([LP_old] + parts, ignore_index=True).dropna(subset=["doc_number"]).drop_duplicates("doc_number").set_index("doc_number")
print(f"Lens 특허 {len(LP):,}건")

# ---------- 이름 매칭 (감사를 거친 규칙과 동일) ----------
CONFIRMED = {"INTERNATIONAL BUSINESS MACHINES": ["IBM"],
             "MICROSOFT": ["MICROSOFT RESEARCH", "MICROSOFT RESEARCH ASIA", "MICROSOFT TECHNOLOGY LICENSING"],
             "MERCK SHARP DOHME": ["MERCK RAHWAY NJ USA", "MERCK CO", "MERCK SHARP DOHME CORP"]}
PREFIX = {"MICROSOFT": "MICROSOFT", "MEDTRONIC": "MEDTRONIC"}; EXCLUDE = {"MERCK KGAA DARMSTADT"}
ALIAS = {v: k for k, vs in CONFIRMED.items() for v in vs}
LEGAL = {"INC","INCORPORATED","LLC","LTD","LIMITED","CO","COMPANY","CORP","CORPORATION","PLC","GMBH","AG","SA","SAS","SPA","BV","NV","AB","AS","OY","KK","LP","LLP","PTE","PTY","SRL","SARL","KG","THE","AND","KABUSHIKI","KAISHA"}
ABBR = {"TECH":"TECHNOLOGY","TECHNOLOGIES":"TECHNOLOGY","RES":"RESEARCH","INST":"INSTITUTE","UNIV":"UNIVERSITY","INT":"INTERNATIONAL","INTL":"INTERNATIONAL","DEV":"DEVELOPMENT","MFG":"MANUFACTURING","LABS":"LABORATORY","LAB":"LABORATORY","LABORATORIES":"LABORATORY","PHARMACEUTICALS":"PHARMA","PHARMACEUTICAL":"PHARMA","ELECTRONICS":"ELECTRONIC"}
GENERIC = {"GENERAL","NATIONAL","AMERICAN","INTERNATIONAL","GLOBAL","ADVANCED","UNITED","FIRST","NEW","TECHNOLOGY","SYSTEM","SYSTEMS","INDUSTRIES","GROUP","HOLDINGS","HOLDING","SERVICES","PHARMA","MEDICAL","ENERGY","SCIENCE","SCIENCES","RESEARCH","DEVELOPMENT"}
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"\([^)]*\)", " ", s).replace("&", " AND ")
    s = " ".join(ABBR.get(t, t) for t in re.sub(r"[^A-Z0-9 ]", " ", s).split() if t not in LEGAL)
    if s in ALIAS: return ALIAS[s]
    if s not in EXCLUDE:
        for p, rep in PREFIX.items():
            if s == p or s.startswith(p + " "): return rep
    return s
def match(a, b):
    if not a or not b: return 0
    if a == b: return 3
    ta, tb = set(a.split()), set(b.split()); s, l = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if s <= l and (s - GENERIC) and len(" ".join(s)) >= 4: return 2
    return 1 if sim(a, b) >= FUZZ_T else 0

# ---------- 패널: 전체 패널 기준 필터 후 표본 저자만 ----------
X = pd.read_parquet(PANEL)
X = X[(X.authors_capped == 0) & X.year.notna() & X.sid.notna() & (X.n_auth >= 1)].copy()
npap = X.groupby("author").oaid.transform("size"); cap = npap.quantile(0.995)
X = X[(npap >= 3) & (npap <= cap)].copy(); X["oaid"] = X.oaid.astype("int64")
authors = set(pd.read_parquet(f"{WDIR}/sub_authors.parquet").author)
X = X[X.author.isin(authors)].copy()
print(f"표본 저자 {X.author.nunique():,}명, 행 {len(X):,}")

pairs = pd.read_parquet(f"{WDIR}/pairs.parquet"); pairs["oaid"] = pairs.oaid.astype("int64"); pairs["pk"] = pairs.pk.astype(str)
pairs = pairs[pairs.oaid.isin(set(X.oaid))].copy()
PN = {k: [x for x in (norm(n) for n in uniq(list(LP.at[k, "applicants"]) + list(LP.at[k, "owners"]))) if x]
      for k in set(pairs.pk) & set(LP.index)}
cn = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{WDIR}/co_*.parquet"))], ignore_index=True).drop_duplicates("oaid")
cn["oaid"] = cn.oaid.astype("int64"); cn = cn[cn.oaid.isin(set(pairs.oaid))]
FN = {o: [x for x in (norm(n) for n in list(v)) if x] for o, v in zip(cn.oaid, cn.company_names)}
pairs["in_lens"] = pairs.pk.isin(PN.keys())
def best(o, k):
    b = 0
    for a in FN.get(o, []):
        for p in PN.get(k, []):
            b = max(b, match(a, p))
            if b == 3: return 3
    return b
pairs["m"] = [best(o, k) if il else 0 for o, k, il in zip(pairs.oaid, pairs.pk, pairs.in_lens)]
pairs["self_med"] = (pairs.m >= 2).astype(int)
print(f"인용 쌍 {len(pairs):,} | Lens 확보율 {pairs.in_lens.mean():.3f} | 자기 인용(medium) 비중 {pairs.self_med.mean():.3f}")
if pairs.in_lens.mean() < 0.99:
    print("[경고] 확보율 99% 미만. 미확보 예시:", pairs.loc[~pairs.in_lens, "pk"].drop_duplicates().head(8).tolist())

sc = pairs.groupby("oaid").self_med.sum().rename("n_self")
X = X.merge(sc, left_on="oaid", right_index=True, how="left"); X["n_self"] = X.n_self.fillna(0)
X["n_ext"] = (X.n_pat - X.n_self).clip(lower=0)
X["year"] = X.year.astype(int); X["sid"] = X.sid.astype(int)
X["log_auth"] = np.log1p(X.n_auth); X["log_refs"] = np.log1p(X.n_refs)
print(f"n_pat 합 {int(X.n_pat.sum()):,} | n_ext 합 {int(X.n_ext.sum()):,}")
for T in ["auth_company", "has_company"]:
    gg = X.groupby("author")[T].agg(["min", "max"]); print(f"switcher({T}): {int(((gg['min']==0)&(gg['max']==1)).sum()):,}명")
CTRL = "n_countries + log_auth + log_refs + is_oa"

def fit(y, rhs, fe, d):
    dd = d[d.groupby("author")[y].transform("sum") > 0] if "author" in fe else d
    last = None
    for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
        try: return pf.fepois(f"{y} ~ {rhs} | {fe}", data=dd, vcov={"CRV1": "author"}, **kw)
        except Exception as e: last = e
    raise last
rows = []
for role in ROLES:
    sub0 = X if role == "all" else X[X.pos == role]
    for T, tl in [("auth_company", "저자 본인 소속이 기업"), ("has_company", "논문에 기업 저자 존재")]:
        s_ = sub0.copy(); s_["share_T"] = s_.groupby("author")[T].transform("mean")
        for y, yl in [("n_pat", "전체 인용"), ("n_ext", "자기 인용 제외")]:
            for sl, rhs, fe in [("① 합동", f"{T} + {CTRL}", "year + sid"),
                                ("③ Mundlak(within)", f"{T} + share_T + {CTRL}", "year + sid"),
                                ("④ 저자 FE(within)", f"{T} + {CTRL}", "author + year")]:
                try:
                    m = fit(y, rhs, fe, s_)
                    rows.append(dict(역할=role, 처치=tl, 결과=yl, 모형=sl, b=float(m.coef()[T]), se=float(m.se()[T]),
                                     배수=float(np.exp(m.coef()[T])), p=float(m.pvalue()[T])))
                except Exception as e: print("실패:", role, T, y, sl, str(e)[:70])
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/selfcite_author_fe_rs.csv", index=False)
print("\n[무작위 저자 표본: 전체 인용 대 자기 인용 제외]"); print(R.round(3).to_string(index=False))
print("핵심: ④에서 전체→제외로 계수가 얼마나 줄고, 제외 후에도 유의한가. 같은 표본 내 비교만 해석.")
X.to_parquet(f"{OUT}/X_rs.parquet")

pairs.to_parquet(f"{OUT}/pairs_rs.parquet")
cn.to_parquet(f"{OUT}/co_rs.parquet")
