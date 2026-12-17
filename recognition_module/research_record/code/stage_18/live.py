"""Real server, real videos, real time through /ws/demo like the page. args: url then video|mode|target|note ..."""
import asyncio,json,struct,sys,time,cv2,websockets
H=struct.Struct("<dI")
async def one(url,video,mode,target,note,freeze=0,source="webcam",sid=[0]):
    sid[0]+=1; cap=cv2.VideoCapture(video); fps=cap.get(5) or 30; fr=[]
    while len(fr)<40*fps:
        ok,b=cap.read()
        if not ok: break
        h,w=b.shape[:2]; k=min(1,640/w); fr.append(cv2.imencode(".jpg",cv2.resize(b,None,fx=k,fy=k),[1,85])[1].tobytes())
    if freeze: fr=[fr[len(fr)//2]]*int(freeze*fps)
    ev={"cues":[],"open":None,"pred":[],"err":[]}; pend=set(); done=asyncio.Event(); lat=[]
    async with websockets.connect(url,max_size=2**24) as ws:
        async def rd():
            async for raw in ws:
                m=json.loads(raw); T=m["type"]
                if T=="frame":
                    pend.discard(round(m["t"],4)); lat.append(m["server_ms"])
                    if m.get("cue"): ev["cues"].append(m["cue"]["text"])
                elif T=="set_open": ev["open"]=(m["label"],m["reps"])
                elif T=="pred": ev["pred"].append((m["pred"].get("label") if m["pred"].get("stable") else None,m["pred"].get("why"),m["pred"].get("mismatch")))
                elif T=="error": ev["err"].append(m["message"])
                elif T=="summary": ev["s"]=m; done.set(); return
        task=asyncio.create_task(rd()); await ws.send(json.dumps({"type":"start","mode":mode,"target":target,"source":source,"threshold":.7,"set_id":sid[0],"log":True})); await ws.send(json.dumps({"type":"go"}))
        t0=time.monotonic(); sent=0
        for i,j in enumerate(fr):
            t=i/fps; d=t-(time.monotonic()-t0)
            if d>0: await asyncio.sleep(d)
            if len(pend)>=2: continue
            pend.add(round(t,4)); await ws.send(H.pack(t,sid[0])+j); sent+=1
        await asyncio.sleep(.6); await ws.send(json.dumps({"type":"stop"})); await asyncio.wait_for(done.wait(),60); task.cancel()
    s=ev["s"]; c=s.get("curl") or {}; n=s.get("reps_new") or {}; why={p[1] for p in ev["pred"] if p[1]}; st=[p[0] for p in ev["pred"] if p[0]]
    print(f"{note:34} {mode[:4]} {len(fr)/fps:4.0f}s {sent/(len(fr)/fps):4.1f}fps | exercise {s['exercise']} open {ev['open']} | COUNT {s['reps']} (shown {n.get('count')}, R3b {n.get('count_r3b')}) | {c.get('counts')} refused {len(c.get('refused',[]))} | cues {ev['cues'][:4]} | why {list(why)[:1]} mism {sum(bool(p[2]) for p in ev['pred'])}/{len(ev['pred'])} | err {ev['err'][:2]}",flush=True)
    return s
async def main():
    for a in sys.argv[2:]:
        v,mode,tg,note,*x=a.split("|"); await one(sys.argv[1],v,mode,tg or None,note,float(x[0]) if x and x[0] else 0,x[1] if len(x)>1 else "webcam")
asyncio.run(main())
