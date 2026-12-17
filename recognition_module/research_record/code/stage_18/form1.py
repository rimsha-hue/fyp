"""value of every check for every counted rep of the dev clips -> form.pkl"""
import sys,pickle,numpy as np,pandas as pd; from multiprocessing import Pool
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.form_rules.curl import CurlSet,COL; from src.form_rules.engine import _load_rules
from src.live.cycle_counter import CycleCounter
S=sys.argv[1]; m=pd.read_csv(r"D:/FYP/Project_code/fyp-model/results/stage_8_dev_baseline/manifest_v5.csv"); m=m[(m.set!="old_IG")&(m.main_class!="no")] if "set" in m else m
def run(r):
    n=r["name"]; z=dict(np.load(S+"/cache/"+n.replace("/","__")+".npz")); P=pickle.load(open(S+"/preds.pkl","rb"))[0][n]; f=float(z["fps"]); a=float(z["wh"][0]/z["wh"][1]); cs=CurlSet(); cs.exercise=r["class"]; k=CycleCounter(r["class"])
    for i in range(len(z["present"])): k.add(cs.add_frame(i/f,bool(z["present"][i]),z["world"][i],z["vis"][i],z["img"][i],a))
    for t,q in P: k.add_prediction(t,q)
    k.finish(); cs.exercise=r["class"]; cs.set_reps([(q.start,q.peak,q.end) for q in k.reps if not q.cut]); o=[]
    import numpy as np_; A=cs._arr(); vv=COL['view']
    for rec in cs.records:
        w=A[(A[:,0]>=rec['start'])&(A[:,0]<=rec['end']),vv]; w=w[np.isfinite(w)]; from src.form_rules.measures import view_name; rv=view_name(float(np.median(w))) if len(w) else 'na'
        for c,v in rec["checks"].items(): o.append(dict(name=n,unit=r["unit"],fold=r["fold"],cls=r["class"],rep=rec["idx"],view=rv,check=c,value=v["value"],status=v["status"],type=rec["type"]))
    return o
if __name__=="__main__":
    with Pool(8) as p: D=pd.DataFrame([y for x in p.imap_unordered(run,m.to_dict("records"),chunksize=2) for y in x])
    D.to_pickle(S+"/form.pkl"); print(len(D),D.groupby("cls").apply(lambda g:(g[["name","rep"]].drop_duplicates().shape[0],g.unit.nunique())).to_dict())
