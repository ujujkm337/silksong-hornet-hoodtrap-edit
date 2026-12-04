import subprocess, numpy as np, json, glob, os
from PIL import Image, ImageDraw
FF=os.path.expanduser('~/.local/bin/ffmpeg')
W,H,FPS=192,108,12
# ranges (sec) with title cards / menus / logos / ratings -> excluded (found by reviewing contact sheets)
BLACK={
 '65IQ1JuyYfY':[(0,8),(12,17),(28,34),(48,60),(62,64),(66,71),(78,84),(90,200)],
 'pFAknD_9U7c':[(0,17),(18,20),(28,30),(36,38),(46,48),(56,57),(70,72),(80,82),(84,86),(92,94),(106,125)],
 '7hj4g173FhM':[(0,8),(28,32),(44,46),(51,100)],
 'JSfuFlhsxZY':[(0,6),(6,8),(46,48),(50,54),(78,100)],
}
def bad(vid,a,b): return any(a<e and b>s for s,e in BLACK[vid])
pool=[]
for path in sorted(glob.glob('dataset/raw/*.mp4')):
    vid=os.path.basename(path)[:-4]
    p=subprocess.run([FF,'-v','error','-i',path,'-vf',f'fps={FPS},scale={W}:{H}','-pix_fmt','rgb24','-f','rawvideo','-'],capture_output=True)
    fr=np.frombuffer(p.stdout,np.uint8).reshape(-1,H,W,3).astype(np.int16)
    g=fr.mean(3)
    d=np.abs(np.diff(g,axis=0)).mean((1,2))
    R,G,B=fr[...,0],fr[...,1],fr[...,2]
    red=((R>130)&(R-G>80)&(R-B>70)).sum((1,2))
    n=int(1.0*FPS)
    for s in np.arange(0,len(fr)/FPS-1.1,0.5):
        a=int(s*FPS); b=a+n
        if bad(vid,s,s+1.0): continue
        seg=g[a:b]; br=seg.mean(); ct=seg.std(axis=(1,2)).mean()
        if br<35 or br>170 or ct<32: continue
        if d[a:b-1].max()>28: continue       # scene cut inside
        mot=d[a:b-1].mean(); hf=float((red[a:b]>12).mean())
        pool.append(dict(vid=vid,start=float(s),dur=1.0,motion=float(mot),bright=float(br),contrast=float(ct),hornet=hf))
    print(vid,len(pool),flush=True)
mo=np.array([p['motion'] for p in pool]); z=(mo-mo.mean())/mo.std()
for p,zz in zip(pool,z): p['score']=float(min(zz,2.5)+2.0*p['hornet']+0.015*p['contrast'])
json.dump(pool,open('dataset/pool.json','w'),indent=0)
picked=[]
for p in sorted(pool,key=lambda p:-p['score']):
    if p['hornet']<0.3: continue
    if any(q['vid']==p['vid'] and abs(q['start']-p['start'])<1.5 for q in picked): continue
    picked.append(p)
    if len(picked)>=48: break
for i,p in enumerate(picked): p['id']=i
json.dump(picked,open('dataset/clips.json','w'),indent=1)
print(len(pool),'candidates ->',len(picked),'picked')
# contact sheet of picks
TW,TH=320,180;COLS=6
rows=(len(picked)+COLS-1)//COLS
sheet=Image.new('RGB',(COLS*TW,rows*TH));dr=ImageDraw.Draw(sheet)
for i,p in enumerate(picked):
    t=p['start']+0.5
    pr=subprocess.run([FF,'-v','error','-ss',str(t),'-i',f"dataset/raw/{p['vid']}.mp4",'-frames:v','1','-vf',f'scale={TW}:{TH}','-f','image2pipe','-vcodec','png','-'],capture_output=True)
    import io
    im=Image.open(io.BytesIO(pr.stdout)).convert('RGB');x,y=(i%COLS)*TW,(i//COLS)*TH
    sheet.paste(im,(x,y));dr.rectangle([x,y,x+110,y+14],fill=(0,0,0));dr.text((x+2,y+1),f"#{i} {p['vid'][:4]} {p['start']:.1f}",fill=(255,255,0))
sheet.save('dataset/picked.jpg',quality=82)
