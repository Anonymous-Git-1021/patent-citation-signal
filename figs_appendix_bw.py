import re, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
K,G1,G2,G3,W="#111111","#5E5E5E","#8A8A8A","#DADADA","white"
plt.rcParams.update({"font.family":"Liberation Sans","font.size":8,"axes.linewidth":.8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
def save(fig,n): fig.savefig(n+".pdf",bbox_inches="tight",pad_inches=.02); fig.savefig(n+".png",dpi=600,bbox_inches="tight",pad_inches=.02); plt.close(fig); print("saved",n)

# ---------- A2: 분야별 forest (94개) + A7: funnel ----------
f=pd.read_csv("results_v3/s3_field_coefs.csv").sort_values("b_ext").reset_index(drop=True)
mk={"Health":("o",K),"Life":("s",W),"Physical":("^",G2)}
fig,ax=plt.subplots(figsize=(6.5,8.2)); y=np.arange(len(f))
ax.axvspan(-0.469,2.282,color=G3,alpha=.5,lw=0)
ax.axvline(0,color=K,lw=.9); ax.axvline(0.907,color=K,lw=.9,ls="--")
for dom,(m,fc) in mk.items():
    s=f[f.domain==dom]
    ax.errorbar(s.b_ext,s.index,xerr=1.96*s.se_ext,fmt=m,mfc=fc,mec=K,ecolor=G1,ms=3.2,elinewidth=.6,capsize=0,label=dom)
ax.set_yticks(y); ax.set_yticklabels(f.sid.astype(str),fontsize=5); ax.tick_params(axis="y",length=2); ax.set_ylim(-1,len(f))
ax.set_xlabel("Patent coefficient, same-firm citations excluded (log points)")
h,l=ax.get_legend_handles_labels(); h+=[Line2D([0],[0],color=K,ls="--",lw=.9),Patch(fc=G3,ec="none",alpha=.5)]; l+=["REML mean 0.907","Prediction interval"]
ax.legend(h,l,frameon=False,fontsize=6.5,loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=5,borderaxespad=.2,handlelength=1.5,columnspacing=1.0)
save(fig,"figA2_field_forest")

fig,ax=plt.subplots(figsize=(3.4,3.2)); mu=0.907; se=np.linspace(0,f.se_ext.max()*1.05,50)
ax.fill_betweenx(se,mu-1.96*se,mu+1.96*se,color=G3,alpha=.6,lw=0); ax.plot([mu,mu],[0,se.max()],color=K,ls="--",lw=.9)
for dom,(m,fc) in mk.items():
    s=f[f.domain==dom]; ax.plot(s.b_ext,s.se_ext,m,mfc=fc,mec=K,ms=3.5,ls="",label=dom)
ax.set_ylim(se.max(),0); ax.set_xlabel("Patent coefficient (log points)"); ax.set_ylabel("Standard error"); ax.legend(frameon=False,fontsize=6.5)
save(fig,"figA7_funnel")

# ---------- A3: 매칭·균형화 민감도 ----------
m=pd.read_csv("matching_sensitivity.csv"); lab=[f"{s.strip()[0]}  (n = {int(n):,})" for s,n in zip(m["설정"],m["매칭 기업 논문"])]
fig,ax=plt.subplots(figsize=(4.8,0.9+0.42*len(m))); y=np.arange(len(m))[::-1]
ax.errorbar(m["특허b"],y+.12,xerr=1.96*m["특허b_se"],fmt="o",mfc=K,mec=K,ecolor=K,capsize=2.5,ms=4.5,lw=1,label="Patent citations")
ax.errorbar(m["과학b"],y-.12,xerr=1.96*m["과학b_se"],fmt="s",mfc=W,mec=K,ecolor=G1,capsize=2.5,ms=4.5,lw=1,label="Scientific citations")
ax.axvline(0,color=K,lw=.9); ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlabel("Coefficient of industry co-authorship (95% interval)"); ax.legend(frameon=False,fontsize=7,loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,borderaxespad=.2)
save(fig,"figA3_matching")

# ---------- A5: 감사 층별 베타 사후분포 ----------
a=pd.read_csv("results_v3/audit_final_strata.csv")
fig,axs=plt.subplots(1,4,figsize=(6.5,1.9)); ttl={"strict":"Strict","medium_only":"Medium only","unmatched_near":"Unmatched, near","unmatched_far":"Unmatched, far"}
for ax,(_,r) in zip(axs,a.iterrows()):
    k,n=int(r["같은기업"]),int(r["라벨수"]); d=stats.beta(1+k,1+n-k); hi=.08 if r["비율"]<.5 else 1.0; lo=0 if r["비율"]<.5 else .8
    x=np.linspace(lo,hi,500); p=d.pdf(x); ax.fill_between(x,p,color=G3,lw=0); ax.plot(x,p,color=K,lw=1)
    ci=d.ppf([.025,.975]); xs=x[(x>=ci[0])&(x<=ci[1])]; ax.fill_between(xs,d.pdf(xs),color=G1,lw=0,alpha=.7)
    ax.set_title(f"{ttl[r['층']]}\n{k}/{n}",fontsize=7,pad=2); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share same-firm",fontsize=7); ax.tick_params(labelsize=7)
fig.subplots_adjust(left=.01,right=.99,top=.78,bottom=.26,wspace=.12); save(fig,"figA5_audit_posterior")

# ---------- A6: 이벤트 스터디 ----------
def load(p):
    d=pd.read_csv(p); d["k"]=d["Coefficient"].str.extract(r"k::(-?\d+)").astype(float); return d.dropna(subset=["k"]).sort_values("k")
e1,e2=load("results_author_fe_v2/event_ever.csv"),load("results_author_fe_v2/event_withctrl.csv")
fig,ax=plt.subplots(figsize=(6.5,2.6))
for d,off,fm,fc,ec,lb in [(e1,-.1,"o",K,K,"Ever-treated authors (N = 3,399)"),(e2,.1,"s",W,G1,"Incl. never-treated authors (N = 7,004)")]:
    ax.errorbar(d.k+off,d["Estimate"],yerr=[d["Estimate"]-d["2.5%"],d["97.5%"]-d["Estimate"]],fmt=fm,mfc=fc,mec=K,ecolor=ec,capsize=2,ms=4.5,lw=1,label=lb)
ax.axhline(0,color=K,lw=.9); ax.axvline(-.5,color=G2,ls=":",lw=.9)
ax.set_xlabel("Years relative to first company-affiliated paper"); ax.set_ylabel("Coefficient (95% interval)"); ax.legend(frameon=False,fontsize=7,loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,borderaxespad=.2)
ax.plot([-1],[0],"D",mfc=W,mec=K,ms=4.5,zorder=5); ax.annotate("reference\n(k = \u22121)",(-1,0),xytext=(-1,-0.36),ha="center",fontsize=6.5,arrowprops=dict(arrowstyle="-",lw=.6))
ax.set_xticks(range(-5,6)); ax.set_xticklabels(["\u2264\u22125","\u22124","\u22123","\u22122","\u22121","0","1","2","3","4","\u22655"])
save(fig,"figA6_event_study"); print("event k range",e1.k.min(),e1.k.max(),"| 기준 k",sorted(set(range(int(e1.k.min()),int(e1.k.max())+1))-set(e1.k.astype(int))))
