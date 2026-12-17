"""Prototype: exercise-specific full-cycle counter. Tune part only unless told otherwise."""
import sys,glob,os,itertools,warnings,numpy as np,pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.research.skeleton_layout import MP
T=dict(elbow=("shoulder","elbow","wrist"),shoulder=("hip","shoulder","elbow"),hip=("shoulder","hip","knee"),knee=("hip","knee","ankle"))
# joint, direction: -1 = the working phase makes the angle smaller
SIG={"barbell_biceps_curl":("elbow",-1),"tricep_pushdown":("elbow",1),"push_up":("elbow",-1),"tricep_dips":("elbow",-1),"pull_up":("elbow",-1),
 "lateral_raise":("shoulder",1),"chest_fly_machine":("arms",-1),"squat":("knee",-1),"deadlift":("hip",-1),"leg_raises":("hip",-1)}
def angs(W,V,joint):
    out=[]
    if joint=="arms":
        a,b,c,d=(MP[k] for k in("left_shoulder","left_elbow","right_shoulder","right_elbow")); u,v=W[:,b]-W[:,a],W[:,d]-W[:,c]; idx=[[a,b,c,d]]; pairs=[(u,v)]
    else:
        idx=[[MP[f"{s}_{n}"] for n in T[joint]] for s in("left","right")]; pairs=[(W[:,i[0]]-W[:,i[1]],W[:,i[2]]-W[:,i[1]]) for i in idx]
    for i,(u,v) in zip(idx,pairs):
        A=np.degrees(np.arccos(np.clip((u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)+1e-9),-1,1))); A[(V[:,i]<.5).any(1)]=np.nan; out.append(A)
    return np.stack(out)
def signal(t,W,V,joint,mode="mean",smooth=.2):
    A=angs(W,V,joint)
    if len(A)==2:
        vis=np.isfinite(A).mean(1)
        if mode=="best": a=A[int(np.argmax([vis[k]*1000+np.nan_to_num(np.nanpercentile(A[k],95)-np.nanpercentile(A[k],5)) if vis[k]>.3 else -1 for k in(0,1)]))]
        else: a=np.nanmean(A,0)
    else: a=A[0]
    ok=np.isfinite(a)
    if ok.sum()<5: return None,None
    g=np.arange(t[0],t[-1]+1e-9,1/30); y=np.interp(g,t[ok],a[ok])
    k=5; y=np.median(np.stack([np.pad(y,(2,2),mode="edge")[i:i+len(y)] for i in range(k)]),0)
    w=max(1,int(round(smooth*30))); y=np.convolve(np.pad(y,(w//2,w-1-w//2),mode="edge"),np.ones(w)/w,mode="valid"); return g,y
def cycles(g,y,d,min_rom,frac,min_s=.35,edge=.6):
    """zig-zag: turning points at least thr apart; thr = max(min_rom, frac * typical size so far). rep = rest->work->rest.
    edge: a last/first half cycle counts when it covers this share of the typical rep."""
    s=y*d; hi=lo=s[0]; ih=il=0; dirn=0; piv=[]; amps=[]
    for i,v in enumerate(s):
        thr=max(min_rom,frac*np.median(amps[-5:])) if amps else min_rom
        if v>hi: hi,ih=v,i
        if v<lo: lo,il=v,i
        if dirn>=0 and hi-v>=thr and (dirn==1 or ih>il or True) and hi-v>=thr:
            if dirn==0 or dirn==1:
                piv.append((ih,"W",hi)); amps.append(hi-(piv[-2][2] if len(piv)>1 else lo if il<ih else hi-thr)); dirn=-1; lo,il=v,i; continue
        if dirn<=0 and v-lo>=thr:
            piv.append((il,"R",lo)); dirn=1; hi,ih=v,i
    return s,piv,(dirn,hi,ih,lo,il),amps
def count(g,y,d,min_rom,frac,edge):
    s,piv,(dirn,hi,ih,lo,il),amps=cycles(g,y,d,min_rom,frac)
    # peaks W confirmed by a fall of thr; add a final unconfirmed peak when the rise was as big as usual
    W=[p for p in piv if p[1]=="W"]; n=len(W)
    if dirn==1 and len(W) and edge is not None:
        typ=np.median(amps); r=[p for p in piv if p[1]=="R"][-1][2]
        if hi-r>=edge*typ and hi-s[-1]>=0.25*typ: n+=1
    return n
def load(S):
    d=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_11_reps/r3b/per_set.csv"); m=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_8_dev_baseline/manifest_v5.csv")
    f=dict(zip(m.name,m.fold)); f.update({str(a):b for a,b in zip(m.segment_id,m.fold) if isinstance(a,str)})
    d["fold"]=d.set_id.map(f); d=d[d.primary]; return d
if __name__=="__main__":
    S=sys.argv[1]; d=load(S); print("fold missing",d.fold.isna().sum(), d[d.fold.isna()].set_id.tolist()[:20]); print(d.groupby("fold").size().to_dict())
    d=d[d.fold.isin([0,1,2])]; print("tune sets",len(d),"R3b MAE",abs(d.err).mean().round(3)); data={}
    for r in d.itertuples():
        z=np.load(S+"/sets/"+r.set_id.replace("/","__")+".npz"); j,dr=SIG[r.cls]; data[r.set_id]={m:signal(z["t"],z["world"],z["vis"],j,m) for m in("mean","best")}
    res=[]
    for m,rom,fr,ed in itertools.product(("mean","best"),(12,16,20,25,30),(0,.3,.4,.5),(None,.6,.8)):
        p=[0 if data[r.set_id][m][0] is None else count(*data[r.set_id][m],SIG[r.cls][1],rom,fr,ed) for r in d.itertuples()]
        e=abs(np.array(p)-d.true.values); res.append((m,rom,fr,ed,e.mean(),(e<=1).mean(),e)); 
    R=pd.DataFrame([x[:6] for x in res],columns="mode rom frac edge mae w1".split()).sort_values("mae"); print(R.head(12).to_string())
    b=res[R.index[0]]; d["e2"]=b[6]; d["ae"]=abs(d.err); print(d.groupby("cls")[["ae","e2"]].mean().round(2).assign(n=d.groupby("cls").size()))
