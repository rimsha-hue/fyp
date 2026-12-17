"""Live-path replay. dev clips: their own fold's held-out B1 models (2 seeds + mirror). Others: shipped final_b1."""
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from demo_app.backend.recognizer import Recognizer, StreamRecognizer
R=Path(r"D:/FYP/Project_code/fyp-model"); C=Path(sys.argv[1]); out=sys.argv[2]
W=R/"workdir/research"
m=pd.read_csv(R/"results/stage_8_dev_baseline/manifest_v5.csv")
def rec_fold(f):
    ds=[f"s8_B1_s{s}_f{f}" for s in (0,1)]
    return Recognizer(run_dir=str(W),checkpoint=[d+"/last.pt" for d in ds],run_configs=[d+"/run_config.json" for d in ds],mirror_tta=True,mode="single")
def rec_final():
    return Recognizer(run_dir=str(W),checkpoint=["final_b1_s0/last.pt","final_b1_s1/last.pt"],run_configs=["final_b1_s0/run_config.json","final_b1_s1/run_config.json"],mirror_tta=True,mode="single")
def run(rec,name):
    z=np.load(C/(name.replace("/","__")+".npz")); fps=float(z["fps"]); P,Wd,V=z["present"],z["world"],z["vis"]
    sr=StreamRecognizer(rec); ev=[]
    for i in range(len(P)):
        t=i/fps
        sr.add(t,bool(P[i]),Wd[i] if P[i] else None,V[i] if P[i] else None)
        if sr.due(t):
            s=sr.snapshot(t)
            if s is None: ev.append((t,"warming",None,None)); continue
            r=sr.compute(s); ev.append((t,r["status"],r.get("p"),r.get("speed")))
    return ev
res={}
for f in range(5):
    rec=rec_fold(f); names=list(m[m.fold==f].name)
    split=rec.run.get("args",{}).get("fold"); assert split==f,split
    for n in names: res[n]=run(rec,n)
    print("fold",f,len(names),flush=True)
rec=rec_final()
for p in sorted(C.glob("*.npz")):
    n=p.stem.replace("__","/",1)
    if n not in res: res[n]=run(rec,n)
pickle.dump({"classes":rec.classes,"ev":res},open(out,"wb")); print(len(res))
