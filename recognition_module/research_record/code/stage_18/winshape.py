import sys,pickle,os,numpy as np,pandas as pd; from multiprocessing import Pool
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.live.rep_shape import shape,FEATURES
S=sys.argv[1]
def run(a):
    n,ev=a; r=np.load(S+"/rows/"+n.replace("/","__")+".npy").astype(float); o=[]
    for i,(t,s,p,sp) in enumerate(ev):
        if s!="ok": continue
        w=r[(r[:,0]>t-3.0)&(r[:,0]<=t+1e-3)]; o.append(dict(name=n,i=i,t=t,**shape(w)))
    return o
if __name__=="__main__":
    d=pickle.load(open(S+"/stream.pkl","rb")); C=d["classes"]
    with Pool(8) as p: R=pd.DataFrame([y for x in p.map(run,list(d["ev"].items()),chunksize=4) for y in x])
    P=np.stack([d["ev"][n][i][2] for n,i in zip(R.name,R.i)]); R["top"]=[C[k] for k in P.argmax(1)]; R["p"]=P.max(1); R["cls"]=R.name.str.split("/").str[0]
    m=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_8_dev_baseline/manifest_v5.csv"); f=dict(zip(m.name,m.fold)); g=dict(zip(m.name,m.set)); fo=R.name.map(f); num=pd.to_numeric(R.name.str.extract(r"(\d+)\D*$")[0],errors="coerce").fillna(0)
    R["dev"]=fo.notna(); R["ig"]=R.name.map(g)=="old_IG"; R["tune"]=np.where(R.dev,fo.isin([0,1,2]),num%2==1); R.to_pickle(S+"/win.pkl")
    T=R[R.tune&~R.ig]; pd.set_option("display.width",260); pd.set_option("display.max_columns",40)
    F=["lean","lean_max","lean_rom","hand_h","hand_hi","elbow_min","elbow_rom","knee_min","knee_rom","hip_rom","sh_move","hip_move","hand_move","hand_share"]
    for c in ("pull_up","deadlift","squat"):
        Q=T[T.top==c]; print("\nTOP LABEL",c); 
        for k,x in Q.groupby("cls"):
            if len(x)>=8: print(f"{k:22} n={len(x):4}", {v:tuple(np.nanpercentile(x[v],[3,50,97]).round(2)) if x[v].notna().any() else None for v in F if v in (["hand_share","hand_move","sh_move","hand_hi"] if c=="pull_up" else ["lean_max","hand_h","hand_hi","knee_rom","hip_rom","hand_share","knee_min","elbow_min","sh_move"])})
