import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.research.skeleton_layout import MP
ix=lambda n:[MP["left_"+n],MP["right_"+n]]
def ang(a,b,c):
    u,v=a-b,c-b; return np.degrees(np.arccos(np.clip((u*v).sum(-1)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)+1e-9),-1,1)))
def rng(x,lo=5,hi=95):
    x=x[np.isfinite(x)]; return np.nan if len(x)<8 else float(np.percentile(x,hi)-np.percentile(x,lo))
def med3(x,k=5):
    n=len(x); p=np.pad(x,(k//2,k//2),mode="edge"); return np.nanmedian(np.stack([p[i:i+n] for i in range(k)]),0)
def signals(W,I,V,wh):
    a=wh[0]/max(wh[1],1); P=I*np.array([a,1.0]); ok=V>=.5
    def both(X,n,minok=1):
        i=ix(n); Y=np.where(ok[:,i][...,None],X[:,i],np.nan); return np.nanmean(Y,1)
    def jang(s,n):
        i=[MP[f"{s}_{k}"] for k in n]; A=ang(W[:,i[0]],W[:,i[1]],W[:,i[2]]); A[~ok[:,i].all(1)]=np.nan; return A
    out={}
    for nm,n in dict(knee=("hip","knee","ankle"),hip=("shoulder","hip","knee"),elbow=("shoulder","elbow","wrist"),sho=("hip","shoulder","elbow")).items():
        L,R=jang("left",n),jang("right",n); out[nm]=med3(np.nanmean(np.stack([L,R]),0))
    sh,hp,wr=both(P,"shoulder"),both(P,"hip"),both(P,"wrist")
    Ws,Wh,Ww=W[:,ix("shoulder")].mean(1),W[:,ix("hip")].mean(1),both(W,"wrist")
    tr=Ws-Wh; out["lean"]=med3(np.degrees(np.arccos(np.clip(-tr[:,1]/(np.linalg.norm(tr,axis=1)+1e-9),-1,1))))
    torso=np.nanmedian(np.linalg.norm(sh-hp,axis=1)); wid=np.nanmedian(np.linalg.norm(P[:,MP["left_shoulder"]]-P[:,MP["right_shoulder"]],axis=1))
    sc=np.nanmax([torso,wid,1e-6])
    out["sy"],out["hy"],out["wy"]=[med3(q[:,1])/sc for q in (sh,hp,wr)]
    tl=np.nanmedian(np.linalg.norm(tr,axis=1)); out["wr_sh"]=med3((Ws[:,1]-Ww[:,1]))/tl   # >0: hands above shoulders (world, torso lengths)
    return out
def desc(s):
    d={k+"_rom":rng(s[k]) for k in ("knee","hip","elbow","sho","lean")}
    d|={k+"_min":np.nanpercentile(s[k],5) if np.isfinite(s[k]).sum()>8 else np.nan for k in ("knee","hip","elbow")}
    d["lean_max"]=np.nanpercentile(s["lean"],95) if np.isfinite(s["lean"]).sum()>8 else np.nan
    b,h,w=rng(s["sy"]),rng(s["hy"]),rng(s["wy"]); d|=dict(body=b,hipmv=h,hand=w,hshare=w/(w+b+1e-6),wr_sh=np.nanmedian(s["wr_sh"]),up=float(np.nanmean(s["wr_sh"]>0)))
    d["hipknee"]=d["hip_rom"]/(d["knee_rom"]+1e-6)
    return d
