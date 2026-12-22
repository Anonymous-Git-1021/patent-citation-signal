# =====================================================================
# analysis_author_selfcite.py : 저자 FE 패널에서 자기 인용 제외 후 재추정 (표본 설계판)
# 필요: results_author_fe_v2/panel_author_paper.parquet, lens_patents_all.parquet,
#       ros/ros.duckdb, author_selfcite/{pairs,sub_oaid}.parquet, co_*.parquet,
#       JPIM_Collection_author*.csv (단계 3)
# 사용: STAGES=3 python -u analysis_author_selfcite.py 2>&1 | tee asc3.log
# =====================================================================
import os, re, glob, time, unicodedata, warnings
import numpy as np, pandas as pd, requests, duckdb
warnings.filterwarnings("ignore")
try:
    from rapidfuzz import fuzz; sim = lambda a, b: fuzz.token_sort_ratio(a, b)
except ImportError:
    import difflib; sim = lambda a, b: 100 * difflib.SequenceMatcher(None, a, b).ratio()

STAGES = {int(x) for x in os.environ.get("STAGES", "3").split(",")}
OA_KEY = os.environ.get("OA_KEY", ""); MAILTO = os.environ.get("OA_MAILTO", "")
MIN_BUDGET = float(os.environ.get("MIN_BUDGET", 0.05))
ROLES = os.environ.get("ROLES", "all,first").split(",")
BASE = "https://api.openalex.org"
PANEL = "results_author_fe_v2/panel_author_paper.parquet"
LENS_OLD, ROS_DB = "lens_patents_all.parquet", "ros/ros.duckdb"
WDIR, OUT = "author_selfcite", "results_author_selfcite"
os.makedirs(WDIR, exist_ok=True); os.makedirs(OUT, exist_ok=True)
FUZZ_T = 90

def oa_get(path, **params):
    params.update(api_key=OA_KEY)
    if MAILTO: params["mailto"] = MAILTO
    for k in range(8):
        r = requests.get(f"{BASE}/{path}", params=params, timeout=90)
        if r.status_code in (429, 500, 502, 503, 504): time.sleep(2 ** min(k, 5)); continue
        if r.status_code == 400: raise RuntimeError(f"400: {r.text}")
        r.raise_for_status(); return r.json()
    raise RuntimeError("재시도 초과")
def budget():
    try: return float(requests.get(f"{BASE}/rate-limit", params={"api_key": OA_KEY}, timeout=30).json()["rate_limit"]["daily_remaining_usd"])
    except Exception: return None

X0 = pd.read_parquet(PANEL)
cand = X0.loc[(X0.has_company == 1) & (X0.n_pat > 0), "oaid"].drop_duplicates().astype("int64").values
print(f"자기 인용 가능 논문(기업 저자 있음 & 특허 인용≥1): {len(cand):,}편")

# ---------------- 단계 1: 기업 기관명 ----------------
if 1 in STAGES:
    assert OA_KEY, "OA_KEY 환경변수를 설정하세요"
    ids = ["W" + str(x) for x in cand]; chunks = [ids[i:i + 100] for i in range(0, len(ids), 100)]
    for n, ch in enumerate(chunks):
        f = f"{WDIR}/co_{n:05d}.parquet"
        if os.path.exists(f): continue
        if n % 20 == 0:
            b = budget()
            if b is not None and b < MIN_BUDGET: print(f"[중단] 잔액 ${b:.3f}"); break
        j = oa_get("works", filter="openalex:" + "|".join(ch), per_page=100, select="id,authorships")
        rows = []
        for w in j.get("results", []):
            names = sorted({i.get("display_name") for a in (w.get("authorships") or []) for i in (a.get("institutions") or [])
                            if i.get("type") == "company" and i.get("display_name")})
            rows.append(dict(oaid=int(w["id"].rsplit("/", 1)[-1][1:]), company_names=names))
        pd.DataFrame(rows, columns=["oaid", "company_names"]).to_parquet(f)

LP_old = pd.read_parquet(LENS_OLD).drop_duplicates("doc_number").set_index("doc_number")

# ---------------- 단계 2: pairs 생성 (이미 완료했다면 건너뛰어도 됨) ----------------
if 2 in STAGES:
    con = duckdb.connect(ROS_DB, read_only=True); con.register("ids", pd.DataFrame({"oaid": cand}))
    pairs = con.sql("""SELECT DISTINCT p.oaid, p.patent_key AS pk FROM pcs p JOIN ids USING (oaid)
                       WHERE p.confscore >= 10 AND p.wherefound IN ('frontonly','both') AND p.patent_key <> ''""").df()
    con.close(); pairs["pk"] = pairs.pk.astype(str); pairs.to_parquet(f"{WDIR}/pairs.parquet")
    print(f"[2] 인용 쌍 {len(pairs):,}")

# ---------------- 단계 3: 매칭과 재추정 (sub 표본 한정) ----------------
if 3 in STAGES:
    import pyfixest as pf
    # (a) Lens 합치기
    files = sorted(glob.glob("JPIM_Collection_author*.csv"))
    assert files, "JPIM_Collection_author*.csv가 현재 폴더에 없습니다"
    SEP = ";;"; WANT = ["Display Key", "Kind", "Applicants", "Owners"]
    split = lambda s: [] if pd.isna(s) else [x.strip() for x in str(s).split(SEP) if x.strip()]
    uniq = lambda L: list(dict.fromkeys(L))
    def docnum(k):
        s = str(k).replace("/", "").replace("_", " "); m_ = re.search(r"US\s*0*(\d+)", s); d = m_.group(1) if m_ else None
        if d and len(d) == 11 and d[:3] in ("200", "201", "202") and d[4] == "0": return d[:4] + d[5:]
        return d
    parts = []
    for f in files:
        df = None
        for enc in ("utf-8-sig", "utf-8", "cp949"):
            try:
                h = pd.read_csv(f, nrows=0, encoding=enc).columns.tolist()
                df = pd.read_csv(f, dtype=str, usecols=[c for c in WANT if c in h], encoding=enc); break
            except UnicodeDecodeError: continue
        miss = [c for c in WANT if c not in df.columns]
        print(f"  {f}: 행 {len(df):,} | 없는 열 {miss}")
        assert "Display Key" in df.columns and "Applicants" in df.columns, "Display Key/Applicants 열 필요"
        g = lambda c: df[c] if c in df.columns else pd.Series([np.nan] * len(df), index=df.index)
        parts.append(pd.DataFrame({"doc_number": g("Display Key").map(docnum), "kind": g("Kind"),
                                   "applicants": g("Applicants").map(lambda s: uniq(split(s))),
                                   "owners": g("Owners").map(lambda s: uniq(split(s)))}))
    LPn = pd.concat(parts, ignore_index=True).dropna(subset=["doc_number"]).drop_duplicates("doc_number")
    LP = pd.concat([LP_old.reset_index()[["doc_number", "applicants", "owners"]],
                    LPn[["doc_number", "applicants", "owners"]]], ignore_index=True).drop_duplicates("doc_number").set_index("doc_number")
    print(f"[3] Lens 특허 {len(LP):,}건 (신규 {len(LPn):,}행)")

    # (b) 이름 정규화·매칭 (이전 감사를 거친 규칙과 동일)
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

    # (c) sub 표본 한정: 필터는 pairs와 패널 모두에 적용
    sub = set(pd.read_parquet(f"{WDIR}/sub_oaid.parquet").oaid.astype("int64"))
    pairs = pd.read_parquet(f"{WDIR}/pairs.parquet")
    pairs["oaid"] = pairs.oaid.astype("int64"); pairs = pairs[pairs.oaid.isin(sub)].copy()
    need_pk = set(pairs.pk)
    PN = {}
    for k in need_pk & set(LP.index):
        r = LP.loc[k]
        PN[k] = [x for x in (norm(n) for n in uniq(list(r.applicants) + list(r.owners))) if x]
    cn = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{WDIR}/co_*.parquet"))], ignore_index=True).drop_duplicates("oaid")
    cn = cn[cn.oaid.isin(sub)]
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
    print(f"    표본 논문 {len(sub):,} | 인용 쌍 {len(pairs):,} | Lens 확보율 {pairs.in_lens.mean():.3f} | 자기 인용(medium) 비중 {pairs.self_med.mean():.3f}")
    if pairs.in_lens.mean() < 0.99:
        print("    [경고] 확보율이 99% 미만입니다. CSV 누락 또는 문서번호 변환을 확인하세요.")
        print("    미확보 예시:", pairs.loc[~pairs.in_lens, "pk"].drop_duplicates().head(8).tolist())
    sc = pairs.groupby("oaid").self_med.sum().rename("n_self")

    # (d) 패널 결합: sub 논문만, n_ext = n_pat − n_self
    X = X0[X0.oaid.astype("int64").isin(sub)].merge(sc, left_on="oaid", right_index=True, how="left")
    X["n_self"] = X.n_self.fillna(0); X["n_ext"] = (X.n_pat - X.n_self).clip(lower=0)
    X = X[(X.authors_capped == 0) & X.year.notna() & X.sid.notna() & (X.n_auth >= 1)].copy()
    X["year"] = X.year.astype(int); X["sid"] = X.sid.astype(int)
    X["log_auth"] = np.log1p(X.n_auth); X["log_refs"] = np.log1p(X.n_refs)
    # 저자 필터는 전체 패널 기준으로 이미 만들어진 분포를 쓰지 않고, 표본 내 최소 논문 수만 적용
    npap = X.groupby("author").oaid.transform("size")
    X = X[npap >= 2].copy()
    print(f"    추정 표본: 저자 {X.author.nunique():,}명, 행 {len(X):,} | n_pat 합 {int(X.n_pat.sum()):,}, n_ext 합 {int(X.n_ext.sum()):,}")
    for T in ["auth_company", "has_company"]:
        g = X.groupby("author")[T].agg(["min", "max"]); print(f"    switcher({T}): {int(((g['min']==0)&(g['max']==1)).sum()):,}명")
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
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/selfcite_author_fe_sub.csv", index=False)
    print("\n[저자 FE: 전체 인용 대 자기 인용 제외 (sub 표본, 같은 표본 내 비교)]")
    print(R.round(3).to_string(index=False))
    print("읽는 법: 같은 모형에서 '전체 인용'→'자기 인용 제외'로 계수가 얼마나 줄었는지가 핵심. 앞선 전체 패널 1.5배와 직접 비교하지 마세요.")
print("\n완료")