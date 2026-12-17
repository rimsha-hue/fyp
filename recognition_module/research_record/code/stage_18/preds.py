"""held-out model predictions after motion_check, per clip -> {name: [(t, probs dict)]}"""
import sys,pickle,pandas as pd
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.inference.motion_check import check
S=sys.argv[1]; d=pickle.load(open(S+"/stream.pkl","rb")); C=d["classes"]; R=pd.read_pickle(S+"/win.pkl"); o={n:[] for n in d["ev"]}
for r in R.to_dict("records"):
    t,s,p,_=d["ev"][r["name"]][r["i"]]; q=dict(zip(C,map(float,p))); l,_=check(r["top"],r)
    if l is None: q={}
    elif l!=r["top"]: q[l],q[r["top"]]=q[r["top"]],q[l]
    o[r["name"]].append((t,q))
m=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_8_dev_baseline/manifest_v5.csv"); c=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_11_reps/r3/dev_counts_r3.csv")
n={str(a):b for a,b in zip(m.segment_id,m.name) if isinstance(a,str)}; n|={x:x for x in m.name}; full=set(c[c.skeletons.str.contains("full source")].set_id)
pickle.dump((o,{s:o[n[s]] for s in c.set_id if s in n and s not in full}),open(S+"/preds.pkl","wb")); print(len(o),"clips;",len(full),"sets on another time base: no predictions")
