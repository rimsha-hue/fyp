import sys,pickle,numpy as np,pandas as pd
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module"); sys.argv=[sys.argv[0],sys.argv[1]]
S=sys.argv[1]
from demo_app.backend.recognizer import Recognizer, StreamRecognizer
from src.inference.motion_check import check
from src.live.rep_shape import shape
R=r"D:/FYP/Project_code/fyp-model/"; m=pd.read_csv(R+"results/stage_8_dev_baseline/manifest_v5.csv"); c=pd.read_csv(R+"results/stage_11_reps/r3/dev_counts_r3.csv"); f=dict(zip(m.name,m.fold)); full=[s for s in c[c.skeletons.str.contains("full source")].set_id if s in f]
A,B=pickle.load(open(S+"/preds.pkl","rb"))
for k in range(5):
    L=[s for s in full if f[s]==k]
    if not L: continue
    ds=[f"s8_B1_s{s}_f{k}" for s in(0,1)]; rec=Recognizer(run_dir=R+"workdir/research",checkpoint=[d+"/last.pt" for d in ds],run_configs=[d+"/run_config.json" for d in ds],mirror_tta=True,mode="single"); C=rec.classes
    for s in L:
        b=s.replace("/","__"); z=dict(np.load(S+f"/sets/{b}.npz")); rows=np.load(S+f"/setrows/{b}.npy"); sr=StreamRecognizer(rec); o=[]
        for i,t in enumerate(z["t"]):
            P=bool(z["present"][i]); sr.add(float(t),P,z["world"][i] if P else None,z["vis"][i] if P else None)
            if sr.due(float(t)):
                q=sr.snapshot(float(t)); r=None if q is None else sr.compute(q)
                if r and r["status"]=="ok":
                    p=r["p"]; d=dict(zip(C,map(float,p))); top=C[int(p.argmax())]; l,_=check(top,shape(rows[(rows[:,0]>t-3)&(rows[:,0]<=t+1e-3)]))
                    if l is None: d={}
                    elif l!=top: d[l],d[top]=d[top],d[l]
                    o.append((float(t),d))
        B[s]=o
pickle.dump((A,B),open(S+"/preds.pkl","wb")); print(len(full),"filled")
