"""effect of motion_check: python mc.py S tune|check"""
import sys,pickle,collections,numpy as np,pandas as pd
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.inference.motion_check import check
from an1 import votes
S=sys.argv[1]; part=sys.argv[2]=="tune"; d=pickle.load(open(S+"/stream.pkl","rb")); C=d["classes"]; R=pd.read_pickle(S+"/win.pkl"); R=R[(R.tune==part)&~R.ig]
F=[c for c in R.columns if c not in("name","i","t","top","p","cls","dev","ig","tune")]
new={}; ch=collections.Counter()
for r in R.to_dict("records"):
    l,why=check(r["top"],r); new[(r["name"],r["i"])]=l
    if l!=r["top"] and r["dev"]: ch[(r["cls"],r["top"],l)]+=1
print("changed dev windows (truth, model, after):",dict(ch))
def ev2(n):
    """contradicted window -> flat probabilities (no class can win); swap -> the two classes change places"""
    o=[]
    for i,(t,s,p,sp) in enumerate(d["ev"][n]):
        if (n,i) in new and s=="ok":
            l=new[(n,i)]; k=int(p.argmax())
            if l is None: p=np.full(10,.1); s="contra"
            elif l!=C[k]: p=p.copy(); j=C.index(l); p[[k,j]]=p[[j,k]]
        o.append((t,s,p,sp))
    return o
def v2(e,thr=.7,size=5,need=3):
    v=collections.deque(maxlen=size); run=(None,0); out=[]
    for t,s,p,sp in e:
        if s not in("ok","contra"):
            if s!="warming": v.clear(); run=(None,0)
            out.append((t,s,None,0,False)); continue
        v.append((int(p.argmax()) if s=="ok" else -1,p)); L=[x[0] for x in v]; c=collections.Counter(L); b=max(c.values()); tie={k for k,n in c.items() if n==b}; k=next(l for l in reversed(L) if l in tie)
        if k==-1: run=(None,0); out.append((t,"ok",None,0,False)); continue
        conf=float(np.mean([x[1][k] for x in v])); sure=conf>=thr; run=(k,run[1]+1) if run[0]==k and sure else (k,1 if sure else 0); out.append((t,"ok",C[k],conf,sure and run[1]>=need))
    return out
res={}
for nm,f in(("model only",lambda n:votes(d["ev"][n])),("with check",lambda n:v2(ev2(n)))):
    op=collections.Counter(); st=collections.Counter(); ooc=collections.Counter(); per=collections.Counter()
    for n,g in R.groupby("name"):
        y=n.split("/")[0]; vs=f(n); o=next((x[2] for x in vs if x[4]),None)
        if g.dev.iloc[0]:
            op[(y,o)]+=1; per[y]+=o==y
            for x in vs:
                if x[4]: st[(y,x[2])]+=1
        else: ooc[(y,o)]+=1
    res[nm]=per; N=sum(op.values()); n=sum(st.values())
    print(f"\n{nm}: opens right {sum(v for (a,b),v in op.items() if a==b)}/{N}, wrong {sum(v for (a,b),v in op.items() if b and a!=b)}, never {sum(v for (a,b),v in op.items() if b is None)}; stable predictions {n} wrong {sum(v for (a,b),v in st.items() if a!=b)}")
    print("  squat/deadlift stable mix-ups",st[("squat","deadlift")]+st[("deadlift","squat")],"opens",op[("squat","deadlift")]+op[("deadlift","squat")]); print("  out of class opening as pull_up:",{a:v for (a,b),v in ooc.items() if b=="pull_up"},"| press opens as:",{b:v for (a,b),v in ooc.items() if a=="shoulder_press"})
print("\nper class opens right:",{c:(res["model only"][c],res["with check"][c]) for c in C})
