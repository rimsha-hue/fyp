"""Footage of DEV source videos outside the trimmed set (walking in, setting up, resting). Test segments are never opened. MediaPipe on the CPU."""
import sys,os,cv2,numpy as np,pandas as pd; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module"); S=sys.argv[1]; R="D:/FYP/Project_code/fyp-model/"
from src.form_rules.measures import measure
dev=set(pd.read_csv(R+"results/stage_16_new_data/dev_s6.csv").segment_id); x=pd.read_csv(R+"workdir/research/s16_new_data/private/extract_s7_private.csv"); x=x[x.segment_id.isin(dev)]
from demo_app.backend.pose import PosePool
pool=PosePool(10); n=0; tot=0
for f,g in x.groupby("file"):
    cap=cv2.VideoCapture(f); fps=cap.get(5) or 30; N=int(cap.get(7)); taken=[(int(a),int(b)) for a,b in zip(g.first_frame,g.end_frame)]; a0,b0=min(a for a,b in taken),max(b for a,b in taken); parts=[]
    if a0>1.9*fps: parts.append(("pre",max(0,a0-int(20*fps)),a0))
    if N-b0>1.9*fps: parts.append(("post",b0,min(N,b0+int(12*fps))))
    for nm,a,b in parts:
        st=max(1,int(round(fps/15))); fr=[]; cap.set(1,a)
        for i in range(a,b):
            ok,im=cap.read()
            if not ok: break
            if (i-a)%st==0:
                h,w=im.shape[:2]; k=640/max(h,w); fr.append(((i-a)/fps,cv2.resize(im,None,fx=k,fy=k) if k<1 else im))
        if len(fr)<20: continue
        with ThreadPoolExecutor(10) as e: P=list(e.map(lambda q:pool.detect_bgr(q[1]),fr))
        rows=np.array([measure(t,p.present,p.world,p.vis,p.img,p.width/p.height) for (t,_),p in zip(fr,P)]); s=g.segment_id.iloc[0]; c=g.segment_id.map(dict(zip(m.segment_id,m["class"]))).iloc[0] if (m:=pd.read_csv(R+"results/stage_16_new_data/dev_s6.csv")) is not None else ""
        np.savez(f"{S}/idle/{s}_{nm}.npz",rows=rows,cls=c); cv2.imwrite(f"{S}/idle/{s}_{nm}.jpg",np.hstack([cv2.resize(fr[k][1],(150,200)) for k in np.linspace(0,len(fr)-1,8).astype(int)])); n+=1; tot+=fr[-1][0]
print(n,"parts",round(tot),"s")
