# Study 7 extra analysis: AUC check and fakes caught when a fixed share of real images pass (95/98/99%),
# with a stratified paired bootstrap (1,000 resamples). Run from the repository root.
import csv, numpy as np, json, sys
rng=np.random.default_rng(42)
def load(fn):
    rows=list(csv.DictReader(open(fn)))
    y=np.array([1 if r['label']=='fake' else 0 for r in rows])
    cols=[c for c in rows[0] if '|' in c]
    S={c:np.array([float(r[c]) for r in rows]) for c in cols}
    return rows,y,S
def auc(y,s):
    from numpy import argsort
    o=np.argsort(s,kind='mergesort'); r=np.empty(len(s)); 
    # average ranks for ties
    ss=s[o]; i=0; ranks=np.empty(len(s))
    while i<len(s):
        j=i
        while j+1<len(s) and ss[j+1]==ss[i]: j+=1
        ranks[o[i:j+1]]=(i+j)/2+1; i=j+1
    n1=y.sum(); n0=len(y)-n1
    return (ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def tpr_at(y,s,real_pass):
    thr=np.quantile(s[y==0], real_pass, method='higher')
    return (s[y==1]>thr).mean(), (s[y==0]<=thr).mean()
out={}
for fn,conds in [('predictions/study7_pred_test500.csv',None),('predictions/study7_pred_reddit.csv',None),('predictions/study7_pred_xray.csv',None)]:
    rows,y,S=load(fn)
    cs=sorted(set(c.split('|')[0] for c in S), key=list(c.split('|')[0] for c in S).index)
    print('=====',fn,'real',int((y==0).sum()),'fake',int(y.sum()))
    for c in cs:
        line=[]
        for m in ['base','late_cons','full_cons','full_plain']:
            s=S[c+'|'+m]; line.append('%s AUC %.3f'%(m,auc(y,s)))
        print(c,' | '.join(line))
        for rp in [0.95,0.98,0.99]:
            b=S[c+'|base']; f=S[c+'|full_cons']
            tb,_=tpr_at(y,b,rp); tf,_=tpr_at(y,f,rp)
            # stratified paired bootstrap of difference
            i0=np.where(y==0)[0]; i1=np.where(y==1)[0]; d=[]
            for _ in range(1000):
                ii=np.concatenate([rng.choice(i0,len(i0)),rng.choice(i1,len(i1))])
                yy=y[ii]; d.append(tpr_at(yy,f[ii],rp)[0]-tpr_at(yy,b[ii],rp)[0])
            lo,hi=np.percentile(d,[2.5,97.5])
            print('   real-pass %.0f%%: fakes caught base %.1f%% -> full_cons %.1f%% (diff %+.1f [%+.1f, %+.1f])'%(rp*100,tb*100,tf*100,(tf-tb)*100,lo*100,hi*100))
            out[(fn,c,rp)]=(tb,tf,lo,hi)
json.dump({'|'.join(map(str,k)):v for k,v in out.items()}, open('results/study7_fixed_false_alarm.json','w'), indent=1)
