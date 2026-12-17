import sys,pickle,numpy as np; from multiprocessing import Pool
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module"); from cyc import load; from src.live.cycle_counter import CycleCounter
S=sys.argv[1]; PR=pickle.load(open(S+"/preds.pkl","rb"))[1]
def run(r):
    rows=np.load(S+"/setrows/"+r["set_id"].replace("/","__")+".npy"); o=[]
    for f in (4,8,14,99):
        k=CycleCounter(r["cls"],trimmed=True); last=-9
        for x in rows:
            if x[0]-last>=1/f-1e-3: k.add(x); last=x[0]
        for t,q in PR.get(r["set_id"],[]): k.add_prediction(t,q)
        k.finish(); o.append(k.count)
    return o
if __name__=="__main__":
    d=load(S)
    with Pool(8) as p: A=np.array(p.map(run,d.to_dict("records"),chunksize=1))
    for nm,m in(("tune",d.fold.isin([0,1,2]).values),("check",d.fold.isin([3,4]).values)):
        e=np.abs(A-d.true.values[:,None])[m]; print(nm,m.sum(),"sets: error at 4 / 8 / 14 fps / full:",e.mean(0).round(2),"| R3b at full rate",round(abs(d.err)[m].mean(),2))
