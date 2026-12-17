import sys,numpy as np,pandas as pd
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.form_rules.engine import _load_rules
S=sys.argv[1]; part=sys.argv[2]; D=pd.read_pickle(S+"/form.pkl"); D=D[D.fold.isin([0,1,2] if part=="tune" else [3,4])]; R=_load_rules()["exercise"]
def wq(v,w,q):
    o=np.argsort(v); c=np.cumsum(w[o])/w.sum(); return float(v[o][min(np.searchsorted(c,q),len(v)-1)])
print(f"{'':4} {'from':4} {'limit':>7} {'reps':>5} {'people':>6} {'assess%':>7} {'flag%':>6} {'flag%/person':>12} | 5 / 50 / 95 % per person-weight | suggested")
for e,cs in R.items():
    print(e)
    for k,c in cs.items():
        A=D[(D.cls==e)&(D["check"]==k)]; vs=c["views"]; inv=A[A.view.isin(vs)|((A.view=="front_oblique")&("front" in vs or "diagonal" in vs))]; X=inv[inv.status!="not_assessable"]
        if not len(X): print(f"{k:4} no assessable reps of {len(A)}"); continue
        w=1/X.groupby("unit").unit.transform("size").values; v=X.value.values.astype(float); fl=(X.status=="fail").values; q=[wq(v,w,p) for p in(.05,.5,.95)]; b=c.get("fails")
        sug=f"low {wq(v,w,.025):.2f} high {wq(v,w,.975):.2f}" if "low" in c else f"{q[2] if b=='above' else q[0]:.2f}"
        print(f"{k:4} {c['from']:4} {c.get('limit',0):7.2f} {len(X):5} {X.unit.nunique():6} {100*len(X)/max(len(inv),1):7.0f} {100*fl.mean():6.1f} {100*np.average(fl,weights=w):12.1f} | {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} | {sug}  {c.get('status','')}")
