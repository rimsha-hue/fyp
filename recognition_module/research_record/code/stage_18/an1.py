import pickle,sys,collections
import numpy as np, pandas as pd
S=sys.argv[1]
d=pickle.load(open(S+"/stream.pkl","rb")); C=d["classes"]; ev=d["ev"]
m=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_8_dev_baseline/manifest_v5.csv").set_index("name")
def votes(e,thr=.7,size=5,need=3):
    """replica of StreamRecognizer._vote -> list (t,label,conf,stable)"""
    v=collections.deque(maxlen=size); run=(None,0); out=[]
    for t,s,p,sp in e:
        if s!="ok":
            if s!="warming": v.clear(); run=(None,0)
            out.append((t,s,None,0,False)); continue
        v.append((int(p.argmax()),p)); L=[x[0] for x in v]; c=collections.Counter(L); b=max(c.values()); tie={k for k,n in c.items() if n==b}
        k=next(l for l in reversed(L) if l in tie); conf=float(np.mean([x[1][k] for x in v])); sure=conf>=thr
        run=(k,run[1]+1) if run[0]==k and sure else (k,1 if sure else 0)
        out.append((t,"ok",C[k],conf,sure and run[1]>=need))
    return out
if __name__=="__main__":
    W=collections.Counter(); ST=collections.Counter(); first=collections.Counter(); nset=0; tot=collections.Counter(); dev=0
    for n in m.index:
        if m.loc[n,"set"]=="old_IG": continue
        y=m.loc[n,"class"]; vs=votes(ev[n]); dev+=1
        for (t,s,p,sp) in ev[n]:
            if s=="ok": W[(y,C[int(p.argmax())])]+=1
        o=next((v for v in vs if v[4]),None); tot[y]+=1
        first[(y,o[2] if o else "never")]+=1
        for v in vs:
            if v[4]: ST[(y,v[2])]+=1
    for nm,X in (("raw windows",W),("stable predictions",ST),("label the set opens on",first)):
        n=sum(X.values()); ok=sum(v for (a,b),v in X.items() if a==b); print(f"\n{nm}: n={n} right={ok/n:.4f}")
        print("  ",[(a+"->"+b,v) for (a,b),v in X.most_common() if a!=b][:24])
    print("\nOUT-OF-CLASS")
    by=collections.defaultdict(collections.Counter); nev=collections.Counter()
    for n,e in ev.items():
        if n in m.index: continue
        c=n.split("/")[0]; o=next((v for v in votes(e) if v[4]),None); by[c][o[2] if o else "never opens"]+=1
    for c in by: print(c,dict(by[c].most_common()))
