import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
O="/home/claude/study/figs/"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
C3,C4="#2b6cb0","#dd8452"
# Fig1 resharing with CIs (Study 1, n=1595)
cond=["Original","WhatsApp-like\n(1600px, q75)","Reshared 3x"]
d3=[71.7,58.9,49.3]; d3l=[68.5,55.5,45.7]; d3h=[74.9,62.4,52.9]
d4=[77.5,78.5,77.1]; d4l=[74.7,75.7,74.4]; d4h=[80.3,81.3,79.8]
x=np.arange(3); fig,ax=plt.subplots(figsize=(6.4,3.8))
for v,l,h,c,lab,off in [(d3,d3l,d3h,C3,"D3 (SwinV2)",-0.18),(d4,d4l,d4h,C4,"D4 (SigLIP)",0.18)]:
    ax.bar(x+off,v,0.36,color=c,label=lab,yerr=[np.array(v)-l,np.array(h)-v],capsize=4)
    for xi,vi in zip(x+off,v): ax.text(xi,vi+4.5,f"{vi:.0f}%",ha="center",fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(cond); ax.set_ylim(0,112); ax.set_ylabel("Fake images caught (%)")
ax.set_title("Fig. 1  Effect of social-media recompression (1,595 images, 95% CI)",fontsize=10); ax.legend(frameon=False,ncol=2,loc="upper center")
fig.tight_layout(); fig.savefig(O+"fig1_resharing.png",dpi=200); plt.close()
# Fig2 release year
yrs=["before 2024\n(n=15)","2024\n(n=128)","2025\n(n=300)","2026\n(n=324)"]
a=[93,80,74,65]; b=[87,45,52,48]; c4o=[87,73,83,73]
fig,ax=plt.subplots(figsize=(6.4,3.8)); x=np.arange(4)
ax.plot(x,a,"-o",color=C3,label="D3 original"); ax.plot(x,b,"--o",color=C3,alpha=.6,label="D3 reshared 3x")
ax.plot(x,c4o,"-s",color=C4,label="D4 original")
ax.set_xticks(x); ax.set_xticklabels(yrs); ax.set_ylim(30,100); ax.set_ylabel("Fake images caught (%)")
ax.set_title("Fig. 2  Detection rate by generator release year",fontsize=10); ax.legend(frameon=False,fontsize=9)
fig.tight_layout(); fig.savefig(O+"fig2_release_year.png",dpi=200); plt.close()
# Fig3 detector comparison (balanced acc, Study 2)
names=["D3 haywoodsloan","D4 Ateeqq","Smogy","Organika","dima806","umm-maybe","prithivMLmods"]
orig=[87.2,79.6,77.5,68.2,60.5,56.7,54.2]; resh=[78.1,83.2,70.0,64.4,63.8,59.4,53.0]
fig,ax=plt.subplots(figsize=(6.4,4)); y=np.arange(len(names))
ax.barh(y-0.2,orig,0.4,color="#4a5568",label="Original"); ax.barh(y+0.2,resh,0.4,color="#a0aec0",label="Reshared 3x")
ax.axvline(50,color="k",lw=.8,ls=":"); ax.text(50.5,len(names)-0.4,"chance",fontsize=8)
ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(40,95); ax.set_xlabel("Balanced accuracy (%)")
ax.set_title("Fig. 3  Seven public detectors, same 500 images",fontsize=10); ax.legend(frameon=False,loc="lower right")
fig.tight_layout(); fig.savefig(O+"fig3_detectors.png",dpi=200); plt.close()
# Fig4 fixes on reshared (Study 5)
m=["Baseline","A: calibrated\nthreshold","B: test-time\nrecompress","A+B","C: head on\nfrozen features"]
f3=[56.7,64.3,57.0,63.7,62.7]; r3=[99.5,98.5,99.0,98.0,85.0]
fig,ax=plt.subplots(figsize=(6.4,3.8)); x=np.arange(5)
ax.bar(x-0.18,f3,0.36,color=C3,label="Fake caught"); ax.bar(x+0.18,r3,0.36,color="#9ae6b4",label="Real correctly passed")
for xi,vi in zip(x-0.18,f3): ax.text(xi,vi+1.5,f"{vi:.0f}",ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(m,fontsize=8.5); ax.set_ylim(0,110); ax.set_ylabel("%")
ax.set_title("Fig. 4  Simple fixes for D3 on 3x-reshared images (500 images)",fontsize=10); ax.legend(frameon=False,fontsize=9,loc="lower left")
fig.tight_layout(); fig.savefig(O+"fig4_fixes.png",dpi=200); plt.close()
print("ok")
