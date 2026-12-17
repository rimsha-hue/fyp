import sys,glob,os,cv2,collections,numpy as np
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module"); S=sys.argv[1]
from src.live.cycle_counter import CycleCounter,config
EX=list(config()["exercises"]); tot=0; own=0; raw=0; A=collections.Counter(); sh=[]
for p in sorted(glob.glob(S+"/idle/*.npz")):
    z=np.load(p); r=z["rows"]; c=str(z["cls"]); d=r[-1,0]; tot+=d
    k=CycleCounter(c)
    for x in r: k.add(x)
    own+=k.count; raw+=len(k.all_reps)
    if k.count:
        n=os.path.basename(p)[:-4]; print(n,c,round(d,1),"s counted",k.count,[(round(q.start,1),round(q.end,1),round(q.rise)) for q in k.reps]); im=cv2.imread(p[:-4]+".jpg"); cv2.putText(im,f"{n} {c} {k.count} in {d:.0f}s",(4,16),0,.5,(0,0,255),2); sh.append(im)
    for e in EX:
        if e==c: continue
        k=CycleCounter(e)
        for x in r: k.add(x)
        A[e]+=k.count
print("total",round(tot),"s; own exercise selected:",own,"counted (",raw,"before the checks ) ->",round(own/tot*30,2),"per 30 s; other exercises selected, per 30 s:",{e:round(v/tot*30,2) for e,v in A.items()})
if sh: cv2.imwrite(S+"/idle.png",np.vstack(sh[:12]))
# frozen pose + real MediaPipe jitter
from src.form_rules.measures import measure
rng=np.random.default_rng(0); J=collections.Counter(); T=0
for p in sorted(glob.glob(S+"/cache/*.npz"))[::23]:
    z=dict(np.load(p)); ok=np.where(z["present"])[0]
    if len(ok)<60: continue
    W,I,V=z["world"][ok],z["img"][ok],z["vis"][ok]; med=lambda X:np.median(np.stack([np.roll(X,s,0) for s in range(-4,5)]),0); rw,ri=(W-med(W))[5:-5],(I-med(I))[5:-5]; m=len(ok)//2; n=900; q=rng.integers(0,len(rw),n); a=z["wh"][0]/z["wh"][1]
    R=[measure(i/30,True,W[m]+rw[j],V[m],I[m]+ri[j],a) for i,j in enumerate(q)]; T+=30
    for e in EX:
        k=CycleCounter(e)
        for x in R: k.add(x)
        J[e]+=k.count
print("still + jitter:",T,"s x 10 exercises, counted",dict(J))
