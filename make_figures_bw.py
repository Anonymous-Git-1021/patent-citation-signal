# make_figures_bw.py  (작업 폴더: Reliance on Science)
import os, warnings, traceback
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
warnings.filterwarnings("ignore")

OUT = "figures_bw"; os.makedirs(OUT, exist_ok=True)
FULL = 6.85        # 본문 전체 폭(인치) = 174 mm
MID = 4.68         # 중간 폭 = 119 mm
PNG_DPI = 1200     # 선화(line art) 기준
FS, FSS = 8.5, 8.0 # 기본 글자, 최소 글자 (pt)
K, G1, G2, G3, W = "#111111", "#5E5E5E", "#8A8A8A", "#DADADA", "white"
_have = {f.name for f in font_manager.fontManager.ttflist}
FONTS = [f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if f in _have]
plt.rcParams.update({"font.family": FONTS, "font.size": FS,
                     "axes.labelsize": FS, "xtick.labelsize": FSS, "ytick.labelsize": FSS,
                     "legend.fontsize": FSS, "axes.linewidth": .8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42,
                     "figure.subplot.left": .09, "figure.subplot.right": .99, "hatch.linewidth": .6})
DONE = []
DASH = (0, (4, 2))
rd = lambda p: pd.read_csv(p) if os.path.exists(p) else None

def save(fig, name):
    fig.canvas.draw()
    w_mm = fig.get_tightbbox(fig.canvas.get_renderer()).width * 25.4
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(f"{OUT}/{name}.png", dpi=PNG_DPI, bbox_inches="tight", pad_inches=.02)
    DONE.append((name, fig)); print(f"saved {name} (폭 {w_mm:.0f} mm)")

def ptitle(ax, t):
    ax.set_title(t, fontsize=FS, fontweight="bold", loc="left", pad=8)

def mk(marker, mfc, label, ls="", color=K, ms=5.5, lw=1.2):
    """오차막대 없는 깔끔한 범례 핸들"""
    return Line2D([0], [0], marker=marker, mfc=mfc, mec=color, color=color, ls=ls, ms=ms, lw=lw, label=label)

# ============================ Figure 1: 개념틀 ============================
def fig1():
    fig, ax = plt.subplots(figsize=(FULL, 4.0)); ax.set_xlim(-1, 177); ax.set_ylim(-20, 75); ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    def box(x, y, w, h, t, s=None, fc=W, ls="-"):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=K, lw=1.0, ls=ls))
        if s is None:
            ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=FSS, fontweight="bold")
        else:
            ax.text(x+w/2, y+h*.73, t, ha="center", va="center", fontsize=FS, fontweight="bold")
            ax.text(x+w/2, y+h*.32, s, ha="center", va="center", fontsize=FSS)
    def line(xs, ys, ls="-"):
        ax.plot(xs, ys, color=K, lw=1.0, ls=ls)
    def head(p0, p1):
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=K, lw=1.0, shrinkA=0, shrinkB=0))

    box(0, 22, 27, 14, "Industry\nco-authorship", fc=G3)
    ax.add_patch(Rectangle((35, 2), 62, 58, fc=W, ec=K, lw=1.0))
    ax.text(66, 66, "H2: Components of the\npatent-citation premium", ha="center", va="center", fontsize=FS, fontweight="bold")
    box(37.5, 42, 57, 15.5, "(i) Researcher composition", "Stable researcher characteristics\n(author fixed effects)")
    box(37.5, 23.3, 57, 15.5, "(ii) Same-firm citations", "Within-firm use\n(audited name matching)")
    box(37.5, 4.6, 57, 15.5, "(iii) Residual association", "Consistent with open diffusion\n(remainder after (i) and (ii))")
    box(108, 40, 40, 15, "Technological impact", "Patent citations")
    box(108, 10, 40, 15, "Scientific impact", "Scientific citations")
    box(101, 61, 54, 11, "Exploratory: field (P1),\nindustry-author share", ls=DASH)
    box(101, -19, 54, 11, "Additional analysis:\npatent\u2013science asymmetry", ls=DASH)

    head((27, 29), (35, 29))                       # 산업 공저 → H2
    head((97, 47.5), (108, 47.5))                  # H2 → 특허
    line([128, 128], [61, 57.5], ls=DASH); head((128, 57.5), (128, 55))
    line([31, 31, 102, 102], [29, -3, -3, 17.5]); head((102, 17.5), (108, 17.5))   # → 과학
    line([148, 153, 153, 148], [47.5, 47.5, 17.5, 17.5])                           # H1 괄호
    ax.text(155, 32.5, "H1: both\npositive;\npatent\nmultiple\nlarger", fontsize=FSS, va="center", ha="left")
    line([153, 153], [17.5, -8], ls=DASH)          # H1 비교 → 추가 분석
    save(fig, "Figure_1")

# ============================ Figure 2: 표본 흐름 ============================
def fig2():   # 대체값: 본문·분석 로그의 확정 수치
    items = [("OpenAlex", "field-stratified\nsample", "83,898", "papers;\nindustry-affiliated\npapers\noversampled"),
             ("Affiliation\ndata", "usable\ninformation", "58,620", "papers;\n28,456 industry;\n30,164 other;\n\u224895 fields"),
             ("Reliance on\nScience", "patent\u2013paper\nlinks", "37,208", "citation pairs\n(confidence 10);\n27,767 industry"),
             ("Lens", "assignee\nnames", "31,906", "records retrieved\nof 31,956\nrequested"),
             ("Audit\nsample", "two raters", "500", "citation pairs;\n494 labeled by\nboth raters")]
    fig, ax = plt.subplots(figsize=(FULL, 2.3)); ax.set_xlim(-.5, 100.5); ax.set_ylim(-.8, 50.8); ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    w = 18.0; gap = (100 - 5*w)/4
    for i, (t, s, n, dsc) in enumerate(items):
        x = i*(w+gap)
        ax.add_patch(Rectangle((x, 0), w, 50, fc=W, ec=K, lw=1.0, clip_on=False))
        ax.plot([x, x+w], [28, 28], color=K, lw=.8)
        ax.text(x+w/2, 43, t, ha="center", va="center", fontsize=FS, fontweight="bold", linespacing=1.1)
        ax.text(x+w/2, 33.5, s, ha="center", va="center", fontsize=FSS, style="italic", linespacing=1.35)
        ax.text(x+w/2, 23, n, ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(x+w/2, 10, dsc, ha="center", va="center", fontsize=FSS)
        if i < 4:
            ax.annotate("", xy=(x+w+gap, 25), xytext=(x+w, 25),
                        arrowprops=dict(arrowstyle="-|>", color=K, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7))
    save(fig, "Figure_2")

# ============================ Figure 3: 감사 사후분포 ============================
def fig3():
    a = rd("results_v3/audit_final_strata.csv")
    if a is None:   # 대체값
        a = pd.DataFrame({"층": ["strict", "medium_only", "unmatched_near", "unmatched_far"],
                          "라벨수": [50, 150, 150, 150], "같은기업": [49, 141, 1, 1]})
    ttl = {"strict": "Strict", "medium_only": "Medium only", "unmatched_near": "Unmatched, near", "unmatched_far": "Unmatched, far"}
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0))
    for i, (ax, (_, r)) in enumerate(zip(axs, a.iterrows())):
        k, n = int(r["같은기업"]), int(r["라벨수"]); d = stats.beta(1+k, 1+n-k)
        lo, hi = (.8, 1.0) if k/n > .5 else (0, .08)
        x = np.linspace(lo, hi, 600); p = d.pdf(x)
        ci = d.ppf([.025, .975]); m = (x >= ci[0]) & (x <= ci[1])
        ax.fill_between(x[m], p[m], color=G3, lw=0); ax.plot(x, p, color=K, lw=1.2)
        ax.set_title(f"({'abcd'[i]}) {ttl[r['층']]}\n{k}/{n}", fontsize=FSS, pad=4)
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(bottom=0)
        ax.set_xticks([.8, .9, 1.0] if hi == 1.0 else [0, .04, .08]); ax.set_xlabel("Share same-firm")
    fig.subplots_adjust(left=.02, right=.98, top=.80, bottom=.24, wspace=.22)
    save(fig, "Figure_3")

# ============================ Figure 4: 분해 ============================
def fig4():
    dc = rd("results_author_selfcite/decomp_common.csv"); bt = rd("results_author_selfcite/decomp_boot.csv")
    ap = rd("results_author_selfcite/ame_point.csv"); ab = rd("results_author_selfcite/ame_boot.csv")
    b = dc["계수"].values[:4]; mult = np.exp(b); tot = b[0]-b[3]
    lo4, hi4 = np.percentile(bt["B4"], [2.5, 97.5])
    print(f"[Fig4] B1..B4={np.round(b,3)}, 총변화={tot:.3f}, B4 부트스트랩 구간=({lo4:.3f},{hi4:.3f}) → 배수 ({np.exp(lo4):.2f},{np.exp(hi4):.2f})")
    fig = plt.figure(figsize=(FULL, 5.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=.55, wspace=.22)
    def bars(ax, idx, xl, fcs, hs, title, ylab):
        for i, j in enumerate(idx):
            m = mult[j]
            ax.bar(i, m-1, bottom=1, width=.6, fc=fcs[i], ec=K, lw=1.0, hatch=hs[i])
            ax.text(i, m+.02, f"{m:.2f}\u00d7", ha="center", va="bottom", fontweight="bold", fontsize=FS)
            if i > 0:
                dlt = b[idx[i-1]]-b[j]
                ax.text(i, m+.15, f"\u2212{dlt:.3f}\n({dlt/tot*100:.0f}%)", ha="center", va="bottom", fontsize=FSS)
        ax.errorbar(2.55, mult[3], yerr=[[mult[3]-np.exp(lo4)], [np.exp(hi4)-mult[3]]], fmt="o", mfc=W, mec=K, ecolor=K, capsize=3, ms=4.5, lw=1.0)
        ax.set_xlim(-.5, 2.8); ax.set_ylim(1.0, 2.35); ax.set_xticks(range(3)); ax.set_xticklabels(xl)
        ptitle(ax, title)
        if ylab: ax.set_ylabel("Patent-citation multiple, exp(\u03b2)")
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[1, :])
    bars(axa, [0, 1, 3], ["Pooled", "+ Excl.\nsame-firm", "+ Author\nFE"], [G3, W, K], ["", "////", ""], "(a) Order A: same-firm first", True)
    bars(axb, [0, 2, 3], ["Pooled", "+ Author\nFE", "+ Excl.\nsame-firm"], [G3, G2, K], ["", "", ""], "(b) Order B: author FE first", False)
    ame = ap["AME"].values[:4]; sty = [("o", W), ("s", W), ("o", K), ("s", K)]
    for i in range(4):
        lo, hi = np.percentile(ab.iloc[:, i], [2.5, 97.5])
        axc.errorbar(i, ame[i], yerr=[[ame[i]-lo], [hi-ame[i]]], fmt=sty[i][0], mfc=sty[i][1], mec=K, ecolor=K, capsize=3, ms=6.5, lw=1.0)
        axc.annotate(f"{ame[i]:.2f}", (i, ame[i]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=FS)
    axc.set_xlim(-.5, 3.5); axc.set_ylim(0, 1.7); axc.set_xticks(range(4))
    axc.set_xticklabels(["Pooled,\nall citations", "Pooled,\nexcl. same-firm", "Author FE,\nall citations", "Author FE,\nexcl. same-firm"])
    axc.set_ylabel("Citations per paper"); ptitle(axc, "(c) Average marginal effect")
    save(fig, "Figure_4")

# ============================ Figure 5: 비대칭 ============================
def fig5():
    st = rd("results_asym_check/asym_stacked.csv"); g = rd("results_author_selfcite/asym2_groups.csv"); bt = rd("results_author_selfcite/asym2_boot.csv")
    rows = []
    r1 = rd("fig_data/fig5_row1.csv").iloc[0]; e1, s1 = r1["est"], r1["se"]
    rows.append(("Full paper sample (58,620)\nPooled stacked PPML", e1, e1-1.96*s1, e1+1.96*s1, "o", W, ""))
    r = st[(st["처치"] == "has_company") & (st["모형"] == "저자 FE")].iloc[0]; e, s = r["T_tech_b"], r["T_tech_se"]
    rows.append(("Full author panel (14,120)\nAuthor FE; same-firm included", e, e-1.96*s, e+1.96*s, "o", W, ""))
    gg = g[g["집단"] == "전체"].reset_index(drop=True)
    e, s = gg.loc[0, "차이"], gg.loc[0, "se"]
    rows.append(("Author sample (1,019)\nAuthor FE; all citations", e, e-1.96*s, e+1.96*s, "s", W, ""))
    e = gg.loc[1, "차이"]; lo, hi = np.percentile(bt["asym_ext"], [2.5, 97.5])
    rows.append(("Author sample (1,019)\nAuthor FE; same-firm excluded", e, lo, hi, "s", K, "\u2020"))
    num = lambda v: f"{v:.3f}".replace("-", "\u2212")
    fig, ax = plt.subplots(figsize=(FULL, 2.7)); fig.subplots_adjust(left=.24, right=.76, bottom=.19, top=.9)
    tr = ax.get_yaxis_transform()
    for i, (lab, e, lo, hi, m, fc, note) in enumerate(rows):
        y = 3-i
        ax.errorbar(e, y, xerr=[[e-lo], [hi-e]], fmt=m, mfc=fc, mec=K, ecolor=K, capsize=3, ms=6, lw=1.0)
        ax.text(1.04, y, f"{num(e)}  [{num(lo)}, {num(hi)}]{note}", transform=tr, va="center", fontsize=FSS, clip_on=False)
    ax.text(1.04, 3.65, "Estimate [95% interval]", transform=tr, fontsize=FSS, fontweight="bold", clip_on=False)
    ax.axvline(0, color=K, lw=1.0); ax.axhline(1.5, color=G2, ls=":", lw=.9)
    ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([r_[0] for r_ in rows]); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False); ax.set_ylim(-.5, 3.9); ax.set_xlim(-.2, 1.0)
    ax.set_xlabel("Patent \u2212 scientific citation asymmetry (log points)")
    print("[Fig5]", [(r_[0].split("\n")[1], round(float(r_[1]), 3), round(float(r_[2]), 3), round(float(r_[3]), 3)) for r_ in rows])
    save(fig, "Figure_5")

# ============================ Figure 6: 경계조건 ============================
def fig6():
    fig = plt.figure(figsize=(FULL, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=.42, wspace=.24)
    axa = fig.add_subplot(gs[0, 0]); axc = fig.add_subplot(gs[0, 1])
    axb1 = fig.add_subplot(gs[1, 0]); axb2 = fig.add_subplot(gs[1, 1])
    # (a) 특허·과학 모두 도메인별 개별 모형
    T = rd("fig_data/fig6a_domain.csv"); T = T[T.spec == "separate"].set_index(["outcome", "domain"])
    dom = ["Health", "Life", "Physical"]; pat = T.loc["patent_excl_same_firm"].loc[dom]; sci = T.loc["scientific"].loc[dom]
    pm = pat.multiple.tolist(); pse = pat.se.tolist()
    sb = sci.b.tolist(); sse = sci.se.tolist()
    axa.set_yscale("log")
    for i in range(3):
        for off, bv, se, fc, hatch in [(-.2, sb[i], sse[i], W, "////"), (.2, np.log(pm[i]), pse[i], K, "")]:
            m, lo, hi = np.exp(bv), np.exp(bv-1.96*se), np.exp(bv+1.96*se)
            axa.bar(i+off, m-1, bottom=1, width=.38, fc=fc, ec=K, hatch=hatch, lw=.9)
            axa.errorbar(i+off, m, yerr=[[m-lo], [hi-m]], fmt="none", ecolor=K if fc == W else G2, capsize=2.5, lw=1.0)
            axa.text(i+off, hi*1.04, f"{m:.2f}\u00d7", ha="center", va="bottom", fontsize=FSS,
                     fontweight="bold" if fc == K else "normal")
    axa.axhline(1, color=K, lw=.8); axa.set_ylim(.8, 8.5); axa.set_yticks([1, 2, 4]); axa.set_yticklabels(["1", "2", "4"])
    axa.yaxis.set_minor_locator(NullLocator())
    axa.set_xticks(range(3)); axa.set_xticklabels(dom); axa.set_ylabel("Multiple, exp(\u03b2) (log scale)")
    axa.legend(handles=[Patch(fc=W, ec=K, hatch="////", label="Scientific"), Patch(fc=K, ec=K, label="Patent (excl. same-firm)")],
               frameon=False, loc="upper right")
    ptitle(axa, "(a) Field domain")          # 패널: (a) 분야, (b) 저자 비중, (c) 누적 창, (d) 구간 차이
    # (c), (d) 대체값은 Table 6 Panel B, C
    WIN = [2, 3, 5, 8, 12, 15]
    allm = [3.36, 3.47, 3.14, 2.79, 2.56, 2.44]; exm = [2.41, 2.48, 2.35, 2.21, 2.14, 2.08]
    absd = [0.005, 0.063, 0.139, 0.240, 0.164]
    try:
        s9 = rd("results_v3/s9_same_sample_windows.csv"); lb = rd("results_v3/s9_lag_buckets.csv")
        t = s9[s9["고정표본"] == "cw(15)"]
        allm = [float(t[(t["정의"] == "전체") & (t["창"] == k)]["배수"].iloc[0]) for k in WIN]
        exm = [float(t[(t["정의"] == "자기인용제외") & (t["창"] == k)]["배수"].iloc[0]) for k in WIN]
        tb = lb[(lb["고정표본"] == "cw(15)") & (lb["정의"] == "전체") & (lb["구분"] == "전체")]
        absd = tb["절대차이"].astype(float).tolist()
    except Exception as e: print("[Fig6cd] CSV 읽기 실패, 대체값 사용:", str(e)[:60])
    axb1.plot(WIN, allm, "-o", color=K, ms=4.5, lw=1.2, label="All citations")
    axb1.plot(WIN, exm, "--s", color=K, mfc=W, ms=4.5, lw=1.2, label="Excl. same-firm")
    axb1.set_xticks(WIN); axb1.set_ylim(1, 4.4); axb1.set_xlabel("Cumulative window (years)"); axb1.set_ylabel("Multiple, exp(\u03b2)")
    axb1.legend(frameon=False, loc="lower left"); ptitle(axb1, "(c) Cumulative windows")
    cats = ["0\u20132", "3\u20135", "6\u20138", "9\u201312", "13\u201315"]
    axb2.bar(range(5), absd, width=.7, fc=G3, ec=K, lw=1.0)
    for i, v in enumerate(absd): axb2.text(i, v+.005, f"{v:.3f}", ha="center", va="bottom", fontsize=FSS)
    axb2.set_xticks(range(5)); axb2.set_xticklabels(cats); axb2.set_ylim(0, max(absd)*1.2)
    axb2.set_xlabel("Years since publication (interval)"); axb2.set_ylabel("Difference (citations per paper)")
    ptitle(axb2, "(d) Absolute difference by interval")
    # (b) 산업 저자 비중 (전체 논문만; 대학 참여별 값은 Table 6 Panel D)
    KEYS = ["1_le25", "2_25_50", "3_50_75", "4_gt75"]
    a_ = [1.55, 1.85, 2.15, 3.13]
    try:
        s4 = rd("results_v3/s4_dose_response.csv")
        m_ = (s4["결과"] == "n_ext_medium") & (s4["변수"] == "dose")
        a_ = [float(s4[m_ & (s4["구간"] == k)]["배수"].iloc[0]) for k in KEYS]
    except Exception as e: print("[Fig6b] CSV 읽기 실패, 대체값 사용:", str(e)[:60])
    x = np.arange(4)
    axc.plot(x, a_, "-o", color=K, lw=1.8, ms=5.5)
    for xi, v in zip(x, a_):
        axc.annotate(f"{v:.2f}\u00d7", (xi, v), xytext=(-8, 8), textcoords="offset points", ha="center", fontsize=FSS)
    axc.set_xticks(x); axc.set_xticklabels(["\u226425", "25\u201350", "50\u201375", ">75"])
    axc.set_xlim(-.55, 3.3); axc.set_ylim(1, max(a_)*1.15)
    axc.set_xlabel("Industry-author share (%)"); axc.set_ylabel("Multiple (excl. same-firm)")
    ptitle(axc, "(b) Industry-author share")
    save(fig, "Figure_6")

# ============================ Figure 7, 8: 분야 계수 ============================
MK = {"Health": ("o", K), "Life": ("s", W), "Physical": ("^", G2)}
def reml_info():
    mu, plo, phi = 0.907, -0.469, 2.282   # 대체값
    M = rd("results_v3/s3_meta_overall.csv")
    try:
        r = M[(M["결과"] == "특허 인용(자기인용 제외)") & (M["구분"] == "전체")].iloc[0]; mu, plo, phi = r["평균"], r["예측lo"], r["예측hi"]
    except Exception: pass
    return mu, plo, phi

def fig7():
    f = pd.read_csv("results_v3/s3_field_coefs.csv").sort_values("b_ext").reset_index(drop=True); mu, plo, phi = reml_info()
    fig, ax = plt.subplots(figsize=(FULL, 8.2))
    ax.axvspan(plo, phi, color=G3, alpha=.5, lw=0, zorder=0); ax.axvline(0, color=K, lw=.9, zorder=1); ax.axvline(mu, color=K, lw=1.0, ls="--", zorder=1)
    for d_, (m, fc) in MK.items():
        s = f[f.domain == d_]
        ax.errorbar(s.b_ext, s.index, xerr=1.96*s.se_ext, fmt=m, mfc=fc, mec=K, ecolor=G1, ms=4, elinewidth=.7, capsize=0, zorder=3)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(-1, len(f))
    ax.set_ylabel(f"{len(f)} subfields, ordered by coefficient"); ax.set_xlabel("Patent coefficient, same-firm excluded (log points)")
    h = [mk(m, fc, d_) for d_, (m, fc) in MK.items()]
    h += [Line2D([0], [0], color=K, ls="--", lw=1.0, label=f"REML mean ({mu:.3f})"), Patch(fc=G3, ec="none", alpha=.5, label="95% prediction interval")]
    ax.legend(handles=h, frameon=False, loc="lower right"); save(fig, "Figure_7")

def fig8():
    f = pd.read_csv("results_v3/s3_field_coefs.csv"); mu, _, _ = reml_info()
    fig, ax = plt.subplots(figsize=(MID, 3.9)); se = np.linspace(0, f.se_ext.max()*1.05, 50)
    ax.fill_betweenx(se, mu-1.96*se, mu+1.96*se, color=G3, alpha=.6, lw=0); ax.plot([mu, mu], [0, se.max()], color=K, ls="--", lw=1.0)
    for d_, (m, fc) in MK.items():
        s = f[f.domain == d_]; ax.plot(s.b_ext, s.se_ext, m, mfc=fc, mec=K, ms=4.5, ls="", label=d_)
    ax.set_ylim(se.max(), 0); ax.set_xlabel("Patent coefficient (log points)"); ax.set_ylabel("Standard error")
    ax.legend(frameon=False, loc="upper right"); save(fig, "Figure_8")

# ============================ Figure 9: 이벤트 스터디 ============================
def fig9():
    def load(p):
        d = pd.read_csv(p); d["k"] = d["Coefficient"].str.extract(r"k::(-?\d+)").astype(float); return d.dropna(subset=["k"]).sort_values("k")
    e1, e2 = load("results_author_fe_v2/event_ever.csv"), load("results_author_fe_v2/event_withctrl.csv")
    fig, ax = plt.subplots(figsize=(FULL, 3.1))
    for d_, off, fm, fc in [(e1, -.12, "o", K), (e2, .12, "s", W)]:
        ax.errorbar(d_.k+off, d_["Estimate"], yerr=[d_["Estimate"]-d_["2.5%"], d_["97.5%"]-d_["Estimate"]], fmt=fm, mfc=fc, mec=K, ecolor=K, capsize=2.5, ms=5, lw=1.0)
    ax.axhline(0, color=K, lw=.9); ax.axvline(-.5, color=G2, ls=":", lw=1.0)
    ax.plot([-1], [0], "D", mfc=W, mec=K, ms=5.5, zorder=5)
    ax.annotate("reference\n(k = \u22121)", (-1, 0), xytext=(0, -9), textcoords="offset points", ha="center", va="top", fontsize=FSS)
    ax.set_xticks(range(-5, 6)); ax.set_xticklabels(["\u2264\u22125"]+[str(k).replace("-", "\u2212") for k in range(-4, 5)]+["\u22655"])
    ax.set_xlabel("Years relative to the researcher\u2019s first firm-affiliated paper"); ax.set_ylabel("Coefficient (95% interval)")
    ax.legend(handles=[mk("o", K, "Ever-treated authors (N = 3,399)"), mk("s", W, "Incl. never-treated authors (N = 7,004)")],
              frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    save(fig, "Figure_9")

# ============================ Figure 10: CEM ============================
def fig10():
    m = pd.read_csv("matching_sensitivity.csv"); lab = [f"{s.strip()[0]}  (n = {int(n):,})" for s, n in zip(m["설정"], m["매칭 기업 논문"])]
    fig, ax = plt.subplots(figsize=(MID, 0.9+0.48*len(m))); y = np.arange(len(m))[::-1]
    ax.errorbar(m["특허b"], y+.14, xerr=1.96*m["특허b_se"], fmt="o", mfc=K, mec=K, ecolor=K, capsize=2.5, ms=5, lw=1.0)
    ax.errorbar(m["과학b"], y-.14, xerr=1.96*m["과학b_se"], fmt="s", mfc=W, mec=K, ecolor=K, capsize=2.5, ms=5, lw=1.0)
    ax.axvline(0, color=K, lw=.9); ax.set_yticks(y); ax.set_yticklabels(lab); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Coefficient of industry co-authorship (95% interval)")
    ax.legend(handles=[mk("o", K, "Patent citations"), mk("s", W, "Scientific citations")],
              frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2)
    save(fig, "Figure_10")

# ============================ Figure 11: 기업 제외 ============================
def fig11():
    # 대체값: 이전 실행 출력(소수 셋째 자리). fig_data/fig11_firm_exclusion.csv가 있으면 그 값을 사용
    top = [.870, .963, .988, .972]; rm = [.893, .895, .895, .891]; rs = [.004, .009, .017, .029]
    nn = [20403, 13993, 10811, 6248]; kk = [69, 349, 698, 1746]; base = .892; pct = [1, 5, 10, 25]
    d = rd("fig_data/fig11_firm_exclusion.csv")
    if d is not None:
        mp = d[d.rule == "most_papers"].sort_values("share"); rn = d[d.rule == "random"].sort_values("share")
        top = mp.b.tolist(); nn = mp.n_co.astype(int).tolist(); kk = mp.k.astype(int).tolist()
        rm = rn.b.tolist(); rs = rn.sd.tolist(); base = float(d[d.rule == "baseline"].b.iloc[0])
    print(f"[Fig11] 출처={'CSV' if d is not None else '대체값'}, 상위기업 제외 계수={[round(float(v), 4) for v in top]} (원고 Table 8의 25%: 0.973)")
    fig, ax = plt.subplots(figsize=(MID, 3.5)); xs = np.arange(4)
    ax.axhline(base, color=K, ls="--", lw=1.0)
    ax.errorbar(xs-.1, rm, yerr=rs, fmt="o", mfc=W, mec=K, ecolor=K, capsize=3, ms=6, lw=1.1)
    ax.plot(xs+.1, top, "s", color=K, ms=6, ls="")
    ax.set_xticks(xs); ax.set_xticklabels([f"{p}%\n(k = {k:,})\nn = {n:,}" for p, k, n in zip(pct, kk, nn)])
    ax.set_ylim(.84, 1.05); ax.set_xlim(-.5, 3.5); ax.set_xlabel("Share of firms excluded"); ax.set_ylabel("Patent-citation coefficient")
    ax.legend(handles=[Line2D([0], [0], color=K, ls="--", lw=1.0, label=f"All firms retained ({base:.3f})"),
                       mk("s", K, "Firms with most papers excluded"),
                       mk("o", W, "Random exclusion (mean \u00b1 1 SD, 20 draws)")],
              frameon=False, loc="upper left")
    save(fig, "Figure_11")

for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11]:
    try: fn()
    except Exception: print("실패:", fn.__name__); traceback.print_exc()
with PdfPages(f"{OUT}/All_Figures.pdf") as pp:
    for n, f in DONE: pp.savefig(f, bbox_inches="tight", pad_inches=.02)
for n, f in DONE: plt.close(f)
print("완료:", [n for n, _ in DONE])