# select_authors.py : 무작위 저자 표본 + Lens 가져오기 ID 생성
import os, re, glob
import numpy as np, pandas as pd

SEED = 42
K = int(os.environ.get("K", 10000))            # 새로 받을 고유 특허 수 상한
N = int(os.environ.get("N", 5000))             # Lens 가져오기 파일당 ID 수
ONLY_SWITCH = os.environ.get("ONLY_SWITCH", "1") == "1"
PLAN = os.environ.get("PLAN", "0") == "1"      # 1이면 곡선만 출력하고 파일은 만들지 않음
PANEL = "results_author_fe_v2/panel_author_paper.parquet"
OUTDIR = "lens_import_author_rs"

# ---------- 패널: 저자 FE 추정과 같은 필터 ----------
X = pd.read_parquet(PANEL)
X = X[(X.authors_capped == 0) & X.year.notna() & X.sid.notna() & (X.n_auth >= 1)].copy()
npap = X.groupby("author").oaid.transform("size"); cap = npap.quantile(0.995)
X = X[(npap >= 3) & (npap <= cap)].copy()
X["oaid"] = X.oaid.astype("int64")
g = X.groupby("author").auth_company.agg(["min", "max"])
sw = g.index[(g["min"] == 0) & (g["max"] == 1)]
pop = sw if ONLY_SWITCH else g.index
print(f"저자 {len(g):,}명 | switcher {len(sw):,}명 | 표본 모집단 {len(pop):,}명")

# ---------- 이미 확보한 특허 번호 ----------
def docnum(k):
    s = str(k).replace("/", "").replace("_", " "); m = re.search(r"US\s*0*(\d+)", s); d = m.group(1) if m else None
    if d and len(d) == 11 and d[:3] in ("200", "201", "202") and d[4] == "0": return d[:4] + d[5:]
    return d
have = set(pd.read_parquet("lens_patents_all.parquet").doc_number.astype(str))
for f in glob.glob("JPIM_Collection_author*.csv"):
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try: have |= set(pd.read_csv(f, dtype=str, usecols=["Display Key"], encoding=enc)["Display Key"].map(docnum).dropna()); break
        except UnicodeDecodeError: continue
print("확보한 특허 번호:", f"{len(have):,}")

# ---------- 저자별 새로 필요한 특허 ----------
pairs = pd.read_parquet("author_selfcite/pairs.parquet"); pairs["oaid"] = pairs.oaid.astype("int64"); pairs["pk"] = pairs.pk.astype(str)
cand = X.loc[(X.has_company == 1) & (X.n_pat > 0) & X.author.isin(pop), ["author", "oaid"]].drop_duplicates()
ap = cand.merge(pairs, on="oaid")
need_by = ap[~ap.pk.isin(have)].groupby("author").pk.agg(set)
print(f"모집단 중 자기 인용 가능 논문이 있는 저자 {ap.author.nunique():,}명 | 새로 필요한 특허가 있는 저자 {len(need_by):,}명")

# ---------- 무작위 순서의 누적 곡선 ----------
rng = np.random.default_rng(SEED)
order = np.array(sorted(pop)); rng.shuffle(order)
cum, curve = set(), []
for a in order:
    cum |= need_by.get(a, set()); curve.append(len(cum))
curve = np.array(curve)
print("\n[저자 수 → 새로 받을 고유 특허 수]")
for m in [500, 1000, 2000, 3000, 4000, 5000, 6000, len(order)]:
    if m <= len(order): print(f"  {m:>6,}명 → {curve[m-1]:>7,}건")
if PLAN: raise SystemExit("PLAN=1: 곡선만 출력했습니다. K를 정해 다시 실행하세요.")

# ---------- K 이내의 가장 큰 앞부분(접두) 선택 : 건너뛰기 없음 ----------
m = int((curve <= K).sum())
sel = list(order[:m]); chosen = set().union(*[need_by.get(a, set()) for a in sel]) if sel else set()
print(f"\n선택 저자 {m:,}명 | 새로 받을 특허 {len(chosen):,}건")

def lens_id(s):
    if len(s) == 10 and s[:3] in ("200", "201", "202"): return [f"US_{s[:4]}{s[4:].zfill(7)}_A1"]
    return [f"US_{s}_B1", f"US_{s}_B2"]
ids = [i for s in sorted(chosen) for i in lens_id(s)]
os.makedirs(OUTDIR, exist_ok=True)
for f in glob.glob(f"{OUTDIR}/import_*.txt"): os.remove(f)
for i in range(0, len(ids), N):
    open(f"{OUTDIR}/import_{i // N:02d}.txt", "w").write(", ".join(ids[i:i + N]))
pd.Series(sel, name="author").to_frame().to_parquet("author_selfcite/sub_authors.parquet")
print(f"가져오기 ID {len(ids):,}개 → {OUTDIR}/ | 파일 {-(-len(ids)//N)}개: {[len(ids[i:i+N]) for i in range(0, len(ids), N)]}")