"""dev clips (549) + out-of-class clips -> one npz each. Read-only on the project; locked test v2 and Stage 9 test never touched."""
import json, sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
R=Path(r"D:/FYP/Project_code/fyp-model"); OUT=Path(sys.argv[1])
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.research.skeleton_layout import MP
IDX=sorted(MP.items(), key=lambda kv: kv[1])
OOD=["shoulder_press","lat_pulldown","romanian_deadlift","t_bar_row","hammer_curl","plank","bench_press","incline_bench_press","decline_bench_press","leg_extension","hip_thrust","russian_twist"]
def one(a):
    name,d,fps=a
    o=OUT/(name.replace("/","__")+".npz")
    if o.exists(): return name,-1
    fs=sorted(Path(d).glob("frame_*.json"))[:2700]
    T=len(fs)
    if not T: return name,0
    W=np.full((T,33,3),np.nan,np.float32); I=np.full((T,33,2),np.nan,np.float32); V=np.zeros((T,33),np.float32); P=np.zeros(T,bool); wh=(0,0)
    for i,f in enumerate(fs):
        j=json.loads(f.read_text(encoding="utf-8"))
        if j.get("width"): wh=(j["width"],j["height"])
        if not j.get("has_pose"): continue
        wj,ij=j["world_joints"],j["joints"]
        if not wj: continue
        P[i]=True
        for n,k in IDX:
            p=wj.get(n); q=ij.get(n)
            if p: W[i,k]=(p["x"],p["y"],p["z"]); V[i,k]=p.get("visibility",0)
            if q: I[i,k]=(q["x"],q["y"])
    np.savez_compressed(o,world=W,img=I,vis=V,present=P,fps=fps,wh=wh)
    return name,T
if __name__=="__main__":
    m=pd.read_csv(R/"results/stage_8_dev_baseline/manifest_v5.csv")
    jobs=[(r.name_,str(R/"data/processed/skeletons_v2_dev_v5"/r.name_),float(r.effective_fps)) for r in m.rename(columns={"name":"name_"}).itertuples()]
    v=pd.read_csv(R/"data/metadata/video_metadata.csv"); fps={f"{a}/{b}":c for a,b,c in zip(v.exercise,v.video_name,v.effective_fps)}
    for c in OOD:
        for d in sorted((R/"data/processed/skeletons_v2"/c).iterdir()):
            if d.is_dir(): jobs.append((f"{c}/{d.name}",str(d),float(fps.get(f"{c}/{d.name}",30.0))))
    with Pool(14) as p: res=p.map(one,jobs,chunksize=2)
    print(len(res),"clips; empty:",[n for n,t in res if t==0][:10],"frames",sum(t for _,t in res if t>0))
