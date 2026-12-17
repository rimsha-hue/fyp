"""Clips of OTHER exercises scored as the selected one: counted reps per minute, + why movements were refused."""
import sys,glob,os,collections,numpy as np,pandas as pd; from multiprocessing import Pool
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.live.cycle_counter import CycleCounter,config
import pickle; S=sys.argv[1]; PR=pickle.load(open(S+'/preds.pkl','rb'))[0]; F={int(x) for x in sys.argv[2]}; PAR={1} if F&{0,1,2} else {0}
EX=list(config()["exercises"])
m=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_8_dev_baseline/manifest_v5.csv"); fold=dict(zip(m.name,m.fold))
def run(p):
    n=os.path.basename(p)[:-4].replace("__","/",1); c=n.split("/")[0]; rows=np.load(p).astype(float)[:1800]; o={}
    for e in EX:
        k=CycleCounter(e)
        for x in rows: k.add(x)
        for t,q in PR[n]: k.add_prediction(t,q)
        o[e]=(k.count,len(k.all_reps))
    return n,c,rows[-1,0]-rows[0,0],o
if __name__=="__main__":
    ps=[]
    for p in glob.glob(S+"/rows/*.npy"):
        n=os.path.basename(p)[:-4].replace("__","/",1)
        if n in fold:
            if fold[n] in F: ps.append(p)
        else:
            k=int("".join(ch for ch in n.split("_")[-1] if ch.isdigit()) or 0)
            if k%2 in PAR: ps.append(p)
    with Pool(8) as p: R=p.map(run,ps,chunksize=2)
    T=collections.defaultdict(lambda:[0,0,0.])
    for n,c,s,o in R:
        for e in EX: T[(c,e)][0]+=o[e][0]; T[(c,e)][1]+=o[e][1]; T[(c,e)][2]+=s/60
    cs=sorted({k[0] for k in T}); D=pd.DataFrame({e[:10]:{c:round(T[(c,e)][0]/T[(c,e)][2],1) for c in cs} for e in EX}); pd.set_option("display.width",250); print("counted reps per minute; rows = what the person does, columns = selected exercise"); print(D.to_string())
    off=[(T[k][0],T[k][1],T[k][2]) for k in T if k[0]!=k[1]]; a=np.sum(off,0); print("other exercise: counted/min",round(a[0]/a[2],2),"without posture check",round(a[1]/a[2],2))
