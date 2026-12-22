import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"hatch.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False})
B=dict(B1=0.741,B2=0.571,B3=0.361,B4=0.210); lo,hi=np.exp(0.021),np.exp(0.415)
LG,HT,BK="#d9d9d9","#6e6e6e","#111111"
orders={"a":("Order A: same-firm citations first",["B1","B2","B4"],["Pooled","− same-firm\ncitations","− author\nfixed effects"],[LG,HT,BK],[("-0.170","32%"),("-0.361","68%")]),
        "b":("Order B: author fixed effects first",["B1","B3","B4"],["Pooled","− author\nfixed effects","− same-firm\ncitations"],[LG,BK,HT],[("-0.380","72%"),("-0.151","28%")])}
fig,axs=plt.subplots(1,3,figsize=(9.6,3.3),gridspec_kw={"width_ratios":[1,1,1.05]})
for ax,(k,(t,ks,lab,col,ann)) in zip(axs[:2],orders.items()):
    y=np.exp([B[x] for x in ks])
    for i in range(3):
        ax.bar(i,y[i]-1,bottom=1,color=col[i],edgecolor="black",lw=1.4,width=.6,hatch="//" if col[i]==HT else None)
        ax.text(i,y[i]+0.04,f"{y[i]:.2f}×",ha="center",fontweight="bold")
    xe=2.42
    ax.errorbar(xe,y[2],yerr=[[y[2]-lo],[hi-y[2]]],fmt="o",ms=3,mfc="white",mec="black",ecolor="black",capsize=4,lw=1.5,zorder=5,clip_on=False)
    ax.text(xe+0.06,hi,"95% CI",fontsize=6.5,va="bottom")
    for i,(d,s) in enumerate(ann): ax.text(i+.5,max(y[i],y[i+1])-0.02,f"{d}\n({s})",ha="center",va="top",fontsize=7)
    ax.set_ylim(1,2.5); ax.set_xlim(-.5,2.9); ax.set_xticks(range(3)); ax.set_xticklabels(lab,fontsize=7.5)
    ax.set_title(t,fontsize=8,loc="left"); ax.axhline(1,color="k",lw=1.2)
axs[0].set_ylabel("Patent-citation multiple, exp(β)"); axs[1].tick_params(labelleft=False)
for ax,l in zip(axs,"abc"): ax.text(-0.05,1.08,l,transform=ax.transAxes,fontsize=12,fontweight="bold")
ax=axs[2]; am=[1.17,0.82,0.67,0.35]; l=[0.84,0.53,0.31,0.02]; h=[1.57,1.11,0.99,0.65]
mk=["o","s","o","s"]; fc=["white","white",BK,BK]
for i in range(4):
    ax.errorbar(i,am[i],yerr=[[am[i]-l[i]],[h[i]-am[i]]],fmt=mk[i],mfc=fc[i],mec="black",ecolor="black",color="black",capsize=4,lw=1.5,ms=8,mew=1.6)
    ax.text(i+.12,am[i],f"{am[i]:.2f}",va="center",fontweight="bold")
ax.axhline(0,color="k",lw=1.2); ax.set_ylim(-0.05,1.75); ax.set_xlim(-.5,3.6)
ax.set_xticks(range(4)); ax.set_xticklabels(["(1)\nPooled,\nall","(2)\nPooled,\nexcl. same-firm","(3)\nAuthor FE,\nall","(4)\nAuthor FE,\nexcl. same-firm"],fontsize=6.8)
ax.set_ylabel("Patent citations per paper (AME)"); ax.set_title("Average marginal effect",fontsize=8,loc="left")
plt.tight_layout(); plt.savefig("fig2_decomposition.png",dpi=300); plt.savefig("fig2_decomposition.pdf")
print("fig2 저장 완료")
