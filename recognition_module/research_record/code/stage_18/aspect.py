import sys,glob,json,os,numpy as np,pandas as pd
S=sys.argv[1]; R="D:/FYP/Project_code/fyp-model/"; d=pd.read_csv(R+"results/stage_11_reps/r3/dev_counts_r3.csv")
m=pd.read_csv(R+"results/stage_8_dev_baseline/manifest_v5.csv"); n={str(a):b for a,b in zip(m.segment_id,m.name) if isinstance(a,str)}; n|={x:x for x in m.name}
A={}
for s in d.set_id:
    p=S+"/cache/"+n.get(s,s).replace("/","__")+".npz"
    if os.path.exists(p): w,h=np.load(p)["wh"]; A[s]=float(w)/float(h)
print(len(A),"of",len(d),"portrait",sum(v<1 for v in A.values()),[s for s in d.set_id if s not in A][:5]); json.dump(A,open(S+"/aspect.json","w"))
