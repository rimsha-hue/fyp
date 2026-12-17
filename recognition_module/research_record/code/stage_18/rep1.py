"""counter on sets: python rep1.py S folds trimmed gate"""
import sys,numpy as np,pandas as pd; from multiprocessing import Pool
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from cyc import load
from src.live.cycle_counter import CycleCounter
from src.form_rules.measures import COL,NAMES
import pickle; S=sys.argv[1]; PR=pickle.load(open(S+'/preds.pkl','rb'))[1]; F=[int(x) for x in sys.argv[2]]
def run(r):
    rows=np.load(S+"/setrows/"+r["set_id"].replace("/","__")+".npy"); o=[]
    for tr,ga in ((False,False),(True,False),(False,True),(True,True)):
        k=CycleCounter(r["cls"],gate=ga,trimmed=tr)
        for x in rows: k.add(x)
        for t,q in PR.get(r['set_id'],[]): k.add_prediction(t,q)
        k.finish(); o.append(k.count)
        if ga and tr: rej=[(round(q.start,1),q.why) for q in k.all_reps if not q.ok]
    return o,rej
if __name__=="__main__":
    d=load(S); d=d[d.fold.isin(F)].reset_index(drop=True)
    with Pool(8) as p: R=p.map(run,d.to_dict("records"),chunksize=1)
    A=np.array([r[0] for r in R]); nm=["live,nogate","trim,nogate","live,gate","trim,gate"]
    for i,n in enumerate(nm): d[n]=abs(A[:,i]-d.true)
    d["R3b"]=abs(d.err); print(d.groupby("cls")[["R3b"]+nm].mean().round(2).assign(n=d.groupby("cls").size())); print(d[["R3b"]+nm].mean().round(3).to_dict(),"within1",{n:round((d[n]<=1).mean(),3) for n in ["R3b"]+nm},"bias",(A-d.true.values[:,None]).mean(0).round(2))
    for s,(o,j) in zip(d.set_id,R):
        if j and len(sys.argv)>3: print(s,o,j)
