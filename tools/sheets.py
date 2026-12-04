import subprocess, glob, os, numpy as np
from PIL import Image, ImageDraw
FF=os.path.expanduser('~/.local/bin/ffmpeg')
TW,TH=320,180; COLS=5; ROWS=6; STEP=2
for path in sorted(glob.glob('dataset/raw/*.mp4')):
    vid=os.path.basename(path)[:-4]
    p=subprocess.run([FF,'-v','error','-i',path,'-vf',f'fps=1/{STEP},scale={TW}:{TH}','-pix_fmt','rgb24','-f','rawvideo','-'],capture_output=True)
    fr=np.frombuffer(p.stdout,np.uint8).reshape(-1,TH,TW,3)
    per=COLS*ROWS
    for s in range(0,len(fr),per):
        sheet=Image.new('RGB',(COLS*TW,ROWS*TH))
        d=ImageDraw.Draw(sheet)
        for k,f in enumerate(fr[s:s+per]):
            x,y=(k%COLS)*TW,(k//COLS)*TH
            sheet.paste(Image.fromarray(f),(x,y))
            d.rectangle([x,y,x+60,y+16],fill=(0,0,0)); d.text((x+3,y+2),f'{(s+k)*STEP}s',fill=(255,255,0))
        sheet.save(f'dataset/thumbs/{vid}_{s//per}.jpg',quality=80)
    print(vid,len(fr))
