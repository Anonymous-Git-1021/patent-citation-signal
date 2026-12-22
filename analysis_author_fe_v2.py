# =====================================================================
# analysis_author_fe_v2.py : 저자 고정효과 + 비교집단(기업 경험 없는 저자) 포함 풀 분석
#
# 시드 저자 두 부류
#   T: 표본 기업 논문에서 '본인 소속이 기업'인 저자 (기업 경험 저자)
#   C: 표본 비기업 논문의 저자 중 T가 아닌 저자 (대조 저자; 실제 기업 이력은 수집 후 판정)
# 분해(같은 틀, 같은 표본)
#   ① 합동: 기존 방식(저자 간 + 저자 내 효과가 섞임)
#   ② 합동 + ever_T: 기업 경험 저자 더미 → 저자 간(between) 차이 분리
#   ③ Mundlak: 저자 평균 처치(share_T) 통제 → 처치 계수 = 저자 내(within), share_T = 저자 간
#   ④ 저자 FE: within 효과 (switcher만 식별)
#
# 필요: pip install requests pandas numpy duckdb pyarrow pyfixest
# 필요 파일: d_selfcite.parquet, ros/ros.duckdb
# 환경변수: OA_KEY(필수) OA_MAILTO N_SEED(T 저자 수) N_CTRL(C 저자 수) STAGES CHUNK
#          YEAR_MIN YEAR_MAX MIN_BUDGET MIN_PAPERS TRIM_Q EVENT_CLIP ROLES INCLUDE_SID
# =====================================================================
import os, time, glob, warnings, traceback
import numpy as np, pandas as pd, requests, duckdb
warnings.filterwarnings("ignore")

OA_KEY = os.environ.get("OA_KEY", ""); assert OA_KEY, "환경변수 OA_KEY를 설정하세요"
MAILTO = os.environ.get("OA_MAILTO", "")
BASE = "https://api.openalex.org"
STAGES = {int(x) for x in os.environ.get("STAGES", "1,2,3,4").split(",")}
YEAR_MIN, YEAR_MAX = int(os.environ.get("YEAR_MIN", 2000)), int(os.environ.get("YEAR_MAX", 2016))
N_SEED, N_CTRL = int(os.environ.get("N_SEED", 8000)), int(os.environ.get("N_CTRL", 8000))
CHUNK = int(os.environ.get("CHUNK", 20))
MIN_BUDGET = float(os.environ.get("MIN_BUDGET", 0.05))
MIN_PAPERS = int(os.environ.get("MIN_PAPERS", 3))
TRIM_Q = float(os.environ.get("TRIM_Q", 0.995))
EVENT_CLIP = int(os.environ.get("EVENT_CLIP", 5))
ROLES = os.environ.get("ROLES", "all,first,last").split(",")
SEED = 42
ROS_DB, D_FILE = "ros/ros.duckdb", "d_selfcite.parquet"
OUT, WDIR = "results_author_fe_v2", "author_works_v2"
os.makedirs(OUT, exist_ok=True); os.makedirs(WDIR, exist_ok=True)
SELECT = ("id,publication_year,cited_by_count,referenced_works_count,open_access,primary_topic,"
          "authorships,countries_distinct_count")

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
    try:
        return float(requests.get(f"{BASE}/rate-limit", params={"api_key": OA_KEY}, timeout=30
                                  ).json()["rate_limit"]["daily_remaining_usd"])
    except Exception: return None

short = lambda s: str(s).rsplit("/", 1)[-1]

def parse_work(w, seedset=None):
    auths = w.get("authorships") or []
    ctry, any_co, rows = set(), False, []
    for a in auths:
        insts = a.get("institutions") or []
        co = any(i.get("type") == "company" for i in insts); any_co |= co
        ctry |= {i["country_code"] for i in insts if i.get("country_code")}
        aid = short((a.get("author") or {}).get("id") or "")
        if aid and (seedset is None or aid in seedset):
            rows.append(dict(author=aid, oaid=int(short(w["id"])[1:]), pos=a.get("author_position"), auth_company=int(co)))
    t = w.get("primary_topic") or {}; sub = (t.get("subfield") or {}).get("id")
    paper = dict(oaid=int(short(w["id"])[1:]), year=w.get("publication_year"), cited_by=w.get("cited_by_count") or 0,
                 n_refs=w.get("referenced_works_count") or 0, is_oa=int(bool((w.get("open_access") or {}).get("is_oa"))),
                 n_auth=len(auths), authors_capped=int(len(auths) >= 100), n_countries=len(ctry), has_company=int(any_co),
                 sid=int(short(sub)) if sub else np.nan, field=(t.get("field") or {}).get("display_name"))
    return paper, rows

# =====================================================================
# 단계 1: 시드 저자 (T: 기업 경험 / C: 대조)
# =====================================================================
SEEDS = f"{WDIR}/_seeds.parquet"
if 1 in STAGES and not os.path.exists(SEEDS):
    print("[1] 시드 저자 선정 (T, C)", flush=True)
    d = pd.read_parquet(D_FILE, columns=["oaid", "has_company"])
    def scan(flag, company_only):
        ids = ["W" + str(x) for x in d.loc[d.has_company == flag, "oaid"]]; cnt = {}
        for i in range(0, len(ids), 100):
            j = oa_get("works", filter="openalex:" + "|".join(ids[i:i + 100]), per_page=100, select="id,authorships")
            for w in j.get("results", []):
                for a in w.get("authorships") or []:
                    aid = short((a.get("author") or {}).get("id") or "")
                    if not aid: continue
                    if company_only and not any(x.get("type") == "company" for x in (a.get("institutions") or [])): continue
                    cnt[aid] = cnt.get(aid, 0) + 1
            if (i // 100) % 50 == 0: print(f"  스캔 flag={flag} {i}/{len(ids)}", flush=True)
        return cnt
    cT = scan(1, True); cC = scan(0, False)
    cC = {k: v for k, v in cC.items() if k not in cT}
    mk = lambda c, g, n: (pd.DataFrame({"author": list(c), "n_sample": list(c.values()), "group": g})
                          .sample(min(n, len(c)), random_state=SEED))
    S = pd.concat([mk(cT, "T", N_SEED), mk(cC, "C", N_CTRL)], ignore_index=True)
    S.to_parquet(SEEDS)
    print(f"  후보 T {len(cT):,}명 / C {len(cC):,}명 → 선정 {S.group.value_counts().to_dict()}")

# =====================================================================
# 단계 2: 시드 저자의 전체 논문 수집 (이어받기, 예산 가드)
# =====================================================================
if 2 in STAGES:
    S = pd.read_parquet(SEEDS); seedset = set(S.author)
    chunks = [list(S.author.iloc[i:i + CHUNK]) for i in range(0, len(S), CHUNK)]
    b0, calls, done, stopped = budget(), 0, 0, False
    print(f"[2] 시드 저자 {len(S):,}명 → 덩어리 {len(chunks)}개 | 시작 잔액 {b0}", flush=True)
    for n, ch in enumerate(chunks):
        fp, fa = f"{WDIR}/w_{n:05d}.parquet", f"{WDIR}/a_{n:05d}.parquet"
        if os.path.exists(fp) and os.path.exists(fa): continue
        if n % 10 == 0:
            bal = budget()
            if bal is not None and bal < MIN_BUDGET:
                print(f"[중단] 잔액 ${bal:.3f}. 같은 명령을 다시 실행하면 이어받습니다."); stopped = True; break
        flt = f"authorships.author.id:{'|'.join(ch)},type:article,publication_year:{YEAR_MIN}-{YEAR_MAX}"
        P_, A_, cur = [], [], "*"
        while cur:
            j = oa_get("works", filter=flt, per_page=100, cursor=cur, select=SELECT); calls += 1
            for w in j.get("results", []):
                p, r = parse_work(w, seedset); P_.append(p); A_ += r
            cur = (j.get("meta") or {}).get("next_cursor") if j.get("results") else None
        pc = ["oaid", "year", "cited_by", "n_refs", "is_oa", "n_auth", "authors_capped", "n_countries", "has_company", "sid", "field"]
        pd.DataFrame(P_, columns=pc).to_parquet(fp)
        pd.DataFrame(A_, columns=["author", "oaid", "pos", "auth_company"]).to_parquet(fa)
        done += 1
        if done == 5 and b0 is not None:
            b1 = budget()
            if b1 is not None:
                per = (b0 - b1) / done; rest = len(chunks) - n - 1
                print(f"  덩어리당 약 ${per:.4f} → 남은 {rest}개 약 ${per * rest:.2f}", flush=True)
        if done % 25 == 0: print(f"  진행 {n + 1}/{len(chunks)} (호출 {calls})", flush=True)
    print(f"[2] 이번 실행 신규 덩어리 {done}, 호출 {calls}", flush=True)
    if stopped: raise SystemExit("수집 미완료: 3·4단계는 건너뜁니다. 같은 명령으로 재실행하세요.")

# =====================================================================
# 단계 3: 병합 + RoS 결합
# =====================================================================
PANEL = f"{OUT}/panel_author_paper.parquet"
if 3 in STAGES:
    S = pd.read_parquet(SEEDS)
    fw, fa = sorted(glob.glob(f"{WDIR}/w_*.parquet")), sorted(glob.glob(f"{WDIR}/a_*.parquet"))
    assert fw, "수집된 논문 없음"
    W = pd.concat([pd.read_parquet(f) for f in fw], ignore_index=True).drop_duplicates("oaid")
    A = pd.concat([pd.read_parquet(f) for f in fa], ignore_index=True).drop_duplicates(["author", "oaid"])
    A = A.merge(S[["author", "group"]], on="author", how="left")
    con = duckdb.connect(ROS_DB, read_only=True); con.register("ids", W[["oaid"]])
    pat = con.sql("""SELECT p.oaid, count(*) AS n_pat FROM pcs p JOIN ids USING (oaid)
                     WHERE p.confscore >= 10 AND p.wherefound IN ('frontonly','both') GROUP BY 1""").df()
    con.close()
    W = W.merge(pat, on="oaid", how="left"); W["n_pat"] = W.n_pat.fillna(0).astype(int)
    X = A.merge(W, on="oaid", how="inner"); X.to_parquet(PANEL)
    print(f"[3] 논문 {len(W):,}편, 저자-논문 {len(X):,}행, 저자 {X.author.nunique():,}명 {X.groupby('group').author.nunique().to_dict()}")

# =====================================================================
# 단계 4: 추정
# =====================================================================
if 4 in STAGES:
    import pyfixest as pf
    X = pd.read_parquet(PANEL)
    X = X[(X.authors_capped == 0) & X.year.notna() & X.sid.notna() & (X.n_auth >= 1)].copy()
    X["year"] = X.year.astype(int); X["sid"] = X.sid.astype(int)
    X["log_auth"] = np.log1p(X.n_auth); X["log_refs"] = np.log1p(X.n_refs); X["any_pat"] = (X.n_pat > 0).astype(int)
    npap = X.groupby("author").oaid.transform("size"); cap = npap.quantile(TRIM_Q)
    X = X[(npap >= MIN_PAPERS) & (npap <= cap)].copy()
    ever = X.groupby("author").auth_company.max()
    print(f"[4] 표본: 저자 {X.author.nunique():,}명 {X.groupby('group').author.nunique().to_dict()}, 저자-논문 {len(X):,}행")
    print(f"    C 시드 중 수집 후 기업 소속 이력이 확인된 저자 비율: "
          f"{ever.reindex(X[X.group=='C'].author.unique()).mean():.3f} (높으면 C가 '순수 비기업'이 아님)")
    CTRL = "n_countries + log_auth + log_refs + is_oa"
    FE_AUTH = "author + year" + (" + sid" if os.environ.get("INCLUDE_SID", "0") == "1" else "")

    def fit_model(y, rhs, fe, data, kind):
        f = f"{y} ~ {rhs} | {fe}"; d_ = data
        if kind == "pois" and "author" in fe:
            d_ = data[data.groupby("author")[y].transform("sum") > 0]
        if kind == "ols": return pf.feols(f, data=d_, vcov={"CRV1": "author"})
        last = None
        for kw in [{}, {"fixef_tol": 1e-5}, {"fixef_tol": 1e-4, "iwls_tol": 1e-6}]:
            try: return pf.fepois(f, data=d_, vcov={"CRV1": "author"}, **kw)
            except Exception as e: last = e
        raise last

    def tidy(fit, var):
        try: n = int(fit._N)
        except Exception: n = np.nan
        return dict(b=float(fit.coef()[var]), se=float(fit.se()[var]), p=float(fit.pvalue()[var]), N=n)

    def switchers(df, T):
        g = df.groupby("author")[T].agg(["min", "max"]); return int(((g["min"] == 0) & (g["max"] == 1)).sum()), len(g)

    rows = []
    for role in ROLES:
        sub0 = X if role == "all" else X[X.pos == role]
        for T, tlab in [("auth_company", "저자 본인 소속이 기업"), ("has_company", "논문에 기업 저자 존재")]:
            sub = sub0.copy()
            sub["share_T"] = sub.groupby("author")[T].transform("mean"); sub["ever_T"] = (sub.share_T > 0).astype(int)
            sw, na = switchers(sub, T)
            print(f"  [{role}/{tlab}] 저자 {na:,}명, switcher {sw:,}명 ({sw / max(na, 1):.1%}) | 그룹별 {sub.groupby('group').author.nunique().to_dict()}", flush=True)
            specs = [("① 합동", f"{T} + {CTRL}", "year + sid", None),
                     ("② 합동+기업경험 저자 더미", f"{T} + ever_T + {CTRL}", "year + sid", "ever_T"),
                     ("③ Mundlak(저자 평균 통제)", f"{T} + share_T + {CTRL}", "year + sid", "share_T"),
                     ("④ 저자 FE(within)", f"{T} + {CTRL}", FE_AUTH, None)]
            for y, ylab, kind in [("n_pat", "특허 인용(건수)", "pois"), ("cited_by", "학술 인용(건수)", "pois"),
                                  ("any_pat", "특허 인용≥1 (LPM)", "ols")]:
                for slab, rhs, fe, extra in specs:
                    if "FE" in slab and sw < 30: continue
                    try:
                        fit = fit_model(y, rhs, fe, sub, kind); r = tidy(fit, T)
                        r.update(역할=role, 처치=tlab, 결과=ylab, 모형=slab, 배수=float(np.exp(r["b"])) if kind == "pois" else np.nan)
                        if extra:
                            e = tidy(fit, extra); r.update(between_b=e["b"], between_se=e["se"], between_p=e["p"])
                        rows.append(r)
                    except Exception as e_:
                        print("   실패:", role, T, y, slab, str(e_)[:80])
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/main_decomposition.csv", index=False)
    if len(R):
        print("\n[주 결과] 처치 계수 b (저자 단위 군집 SE). ②③의 between_b는 저자 간 차이")
        cols = ["역할", "처치", "결과", "모형", "b", "se", "p", "배수", "between_b", "between_p", "N"]
        print(R[[c for c in cols if c in R.columns]].round(3).to_string(index=False))

    # 비대칭 검정: 특허 효과 − 학술 효과 (합동 Mundlak / 저자 FE)
    for lab, kind in [("Mundlak(저자 평균 통제)", "mund"), ("저자 FE", "fe")]:
        try:
            T = "auth_company"; s = X.copy(); s["share_T"] = s.groupby("author")[T].transform("mean")
            st = pd.concat([s.assign(y=s.cited_by, tech=0), s.assign(y=s.n_pat, tech=1)], ignore_index=True)
            if kind == "fe": st = st[st.groupby(["author", "tech"]).y.transform("sum") > 0]
            st["T_tech"] = st[T] * st.tech; st["sh_tech"] = st.share_T * st.tech
            st["year_t"] = st.year.astype(str) + "_" + st.tech.astype(str); st["sid_t"] = st.sid.astype(str) + "_" + st.tech.astype(str)
            st["author_t"] = st.author + "_" + st.tech.astype(str)
            if kind == "mund":
                fit = pf.fepois(f"y ~ {T} + T_tech + share_T + sh_tech + {CTRL} | year_t + sid_t", data=st, vcov={"CRV1": "author"})
            else:
                fit = pf.fepois(f"y ~ {T} + T_tech + {CTRL} | author_t + year_t", data=st, vcov={"CRV1": "author"})
            print(f"\n[비대칭/{lab}] 학술 효과 {tidy(fit, T)['b']:.3f} | 특허−학술 차이(T_tech):",
                  {k: round(v, 3) for k, v in tidy(fit, 'T_tech').items()})
        except Exception as e:
            print(f"비대칭 검정({lab}) 실패:", str(e)[:100])

    # 이벤트 스터디: (a) 기업 경험 저자만, (b) 대조 저자(전 기간 비기업) 포함
    try:
        t0 = X[X.auth_company == 1].groupby("author").year.min().rename("t0")
        E = X.merge(t0, on="author", how="left")
        E["k"] = np.where(E.t0.notna(), (E.year - E.t0).clip(-EVENT_CLIP, EVENT_CLIP), -1.0).astype(float)
        has_pre = set(E[E.k < 0].loc[E.t0.notna()].author)
        for lab, EE in [("기업 경험 저자만(처치 전 관측 보유)", E[E.t0.notna() & E.author.isin(has_pre)]),
                        ("대조 저자 포함(never-treated는 k=-1)", E[(E.t0.isna()) | E.author.isin(has_pre)])]:
            EE = EE[EE.groupby("author").n_pat.transform("sum") > 0]
            fit = pf.fepois(f"n_pat ~ i(k, ref=-1.0) + {CTRL} | {FE_AUTH}", data=EE, vcov={"CRV1": "author"})
            tt = fit.tidy().reset_index(); tt.to_csv(f"{OUT}/event_{'ever' if '만' in lab else 'withctrl'}.csv", index=False)
            print(f"\n[이벤트 스터디] {lab}: 저자 {EE.author.nunique():,}명"); print(tt.round(3).to_string(index=False))
        print("해석: k<0 계수가 0 근처면 평행추세 점검 통과, k≥0 양이면 소속 이동 후 증가. 시차 처치 TWFE라 탐색적.")
    except Exception as e:
        print("이벤트 스터디 실패:", str(e)[:100])

    # 분야별 이질성 (switcher 충분한 field만; 임계값은 switcher 분포의 중앙값과 100 중 큰 값)
    try:
        sws = {f: switchers(g, "auth_company")[0] for f, g in X.groupby("field")}
        thr = max(100, int(np.median(list(sws.values()))))
        rows = []
        for fld, g in X.groupby("field"):
            if sws[fld] < thr: continue
            try:
                r = tidy(fit_model("n_pat", f"auth_company + {CTRL}", FE_AUTH, g, "pois"), "auth_company")
                r.update(field=fld, switchers=sws[fld]); rows.append(r)
            except Exception as e: print("  분야 실패:", fld, str(e)[:60])
        if rows:
            H = pd.DataFrame(rows).sort_values("b", ascending=False); H.to_csv(f"{OUT}/by_field.csv", index=False)
            print(f"\n[분야별 저자 FE] switcher≥{thr}인 field (방향만 해석)"); print(H.round(3).to_string(index=False))
    except Exception as e:
        print("분야별 분석 실패:", str(e)[:100])
print("\n완료. 결과 폴더:", OUT)
