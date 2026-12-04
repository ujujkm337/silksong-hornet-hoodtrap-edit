import subprocess, numpy as np, json, glob, os, sys
from PIL import Image, ImageDraw
FF=os.path.expanduser('~/.local/bin/ffmpeg')
W,H,FPS=192,108,12
shots=[]
for path in sorted(glob.glob('dataset/raw/*.mp4')):
    vid=os.path.basename(path)[:-4]
    p=subprocess.run([FF,'-v','error','-i',path,'-vf',f'fps={FPS},scale={W}:{H}','-pix_fmt','rgb24','-f','rawvideo','-'],capture_output=True)
    fr=np.frombuffer(p.stdout,np.uint8).reshape(-1,H,W,3)
    g=fr.mean(3).astype(np.float32)
    d=np.abs(np.diff(g,axis=0)).mean((1,2))
    # cut = diff much larger than local median
    cuts=[0]
    for i,v in enumerate(d):
        lo=max(0,i-6);hi=min(len(d),i+7)
        med=np.median(d[lo:hi])
        if v>max(14,med*4) and i+1-cuts[-1]>=5: cuts.append(i+1)
    cuts.append(len(g))
    for a,b in zip(cuts[:-1],cuts[1:]):
        if b-a<int(0.7*FPS): continue
        # trim 2 frames at edges to avoid transition frames
        a2,b2=a+2,b-1
        seg=g[a2:b2]
        mot=float(np.abs(np.diff(seg,axis=0)).mean()) if len(seg)>2 else 0
        br=float(seg.mean()); ct=float(seg.std())
        # dark/blank frames and text cards: low contrast
        gx=np.abs(np.diff(seg[len(seg)//2],axis=1)).mean()
        mid=fr[(a2+b2)//2]
        shots.append(dict(vid=vid,start=a2/FPS,end=b2/FPS,dur=(b2-a2)/FPS,motion=mot,bright=br,contrast=ct,edge=float(gx)))
    print(vid,len(fr)/FPS,'s ->',sum(1 for s in shots if s['vid']==vid),'shots',flush=True)
for i,s in enumerate(shots): s['id']=i
json.dump(shots,open('dataset/shots.json','w'),indent=1)
print(len(shots),'shots total')
