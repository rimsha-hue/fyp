import sys,glob,os,numpy as np; from multiprocessing import Pool
sys.path.insert(0,r"D:/FYP/github/fyp/recognition_module")
from src.form_rules.measures import measure
S=sys.argv[1]
import json; A=json.load(open(S+'/aspect.json'))
def c(p):
    z=dict(np.load(p)); n=len(z["present"]); wh=z["wh"]; a=wh[0]/max(wh[1],1); f=float(z["fps"])
    np.save(S+"/rows/"+os.path.basename(p)[:-4],np.array([measure(i/f,z["present"][i],z["world"][i],z["vis"][i],z["img"][i],a) for i in range(n)],np.float32))
def s(p):
    z=dict(np.load(p)); b=os.path.basename(p)[:-4]
    W,V,P,I=z["world"],z["vis"],z["present"],z["img"]
    np.save(S+"/setrows/"+b,np.array([measure(t,P[i],W[i],V[i],I[i],A.get(b.replace('__','/',1),16/9)) for i,t in enumerate(z["t"])],float))
if __name__=="__main__":
    with Pool(8) as p: p.map(c,glob.glob(S+"/cache/*.npz"),chunksize=4); p.map(s,glob.glob(S+"/sets/*.npz"),chunksize=4)
    print(len(glob.glob(S+"/rows/*")),len(glob.glob(S+"/setrows/*")))
