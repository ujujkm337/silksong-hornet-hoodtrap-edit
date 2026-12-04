import numpy as np, wave
from scipy.signal import butter, lfilter, fftconvolve
SR=44100; BPM=144; BEAT=60/BPM; BAR=BEAT*4; S16=BEAT/4
BARS=16; TOTAL=BARS*BAR+1.2
N=int(TOTAL*SR)
rng=np.random.default_rng(7)
L=np.zeros(N,np.float32); R=np.zeros(N,np.float32)
def bus(): return np.zeros(N,np.float32)
def put(buf,t,w,g=1.0):
    i=int(t*SR)
    if i>=N: return
    w=w[:N-i]; buf[i:i+len(w)]+=w*g
def tt(d): return np.arange(int(d*SR))/SR
def lp(x,f,o=2): b,a=butter(o,f/(SR/2),'low'); return lfilter(b,a,x)
def hp(x,f,o=2): b,a=butter(o,f/(SR/2),'high'); return lfilter(b,a,x)
def bp(x,f1,f2,o=2): b,a=butter(o,[f1/(SR/2),f2/(SR/2)],'band'); return lfilter(b,a,x)
mid=lambda n:440*2**((n-69)/12)
# ---- instruments
def kick():
    t=tt(.38); f=45+130*np.exp(-t*38); ph=2*np.pi*np.cumsum(f)/SR
    x=np.sin(ph)*np.exp(-t*9)+0.5*np.sin(ph*2)*np.exp(-t*30)
    x+=hp(rng.standard_normal(len(t)),2500)*np.exp(-t*400)*.25
    return np.tanh(x*1.6).astype(np.float32)
def e808(n,d,glide_from=None):
    t=tt(d); f0=mid(n); f=np.full(len(t),f0)
    if glide_from is not None: f=f0*2**(((glide_from-n)/12)*np.exp(-t*18))
    ph=2*np.pi*np.cumsum(f)/SR
    env=np.minimum(1,t*300)*np.exp(-t*(2.2 if d>.5 else 3.2))*np.minimum(1,(d-t)*40)
    x=np.sin(ph)+.25*np.sin(2*ph)
    return (np.tanh(x*2.4)*env*.8).astype(np.float32)
def clap():
    t=tt(.3); n=rng.standard_normal(len(t)); n=bp(n,900,6500)
    env=sum(np.exp(-np.maximum(t-o,0)*(150 if o<.03 else 22))*(t>=o) for o in (0,.011,.022,.034))
    return (n*env*.55).astype(np.float32)
def snare():
    t=tt(.25); n=hp(rng.standard_normal(len(t)),1500)*np.exp(-t*24)
    b=np.sin(2*np.pi*190*t)*np.exp(-t*30)
    return ((n*.5+b*.5)).astype(np.float32)
def hat(open_=False,v=1):
    d=.22 if open_ else .05; t=tt(d)
    n=hp(rng.standard_normal(len(t)),7500)*np.exp(-t*(16 if open_ else 95))
    return (n*.32*v).astype(np.float32)
def cowbell(semi=0,d=.35):
    t=tt(d); f1=545*2**(semi/12); f2=815*2**(semi/12)
    sq=lambda f:np.sign(np.sin(2*np.pi*f*t))
    x=bp(sq(f1)+sq(f2),450,3200)*np.exp(-t*14)
    return (np.tanh(x*1.2)*.5).astype(np.float32)
def bell(n,d=1.6):
    t=tt(d); f=mid(n); mi=3.2*np.exp(-t*4)
    x=np.sin(2*np.pi*f*t+mi*np.sin(2*np.pi*f*3.5*t))*np.exp(-t*2.6)
    x+=.3*np.sin(2*np.pi*f*2*t)*np.exp(-t*5)
    x*=np.minimum(1,t*200)
    return (x*.35).astype(np.float32)
def pad(n,d):
    t=tt(d); x=0
    for dt in (-0.12,0,0.12):
        f=mid(n)*2**(dt/12); x=x+2*((f*t)%1)-1
    x=lp(x,900,2)*np.minimum(1,t*3)*np.minimum(1,(d-t)*3)
    return (x*.12).astype(np.float32)
def riser(d):
    t=tt(d); n=rng.standard_normal(len(t))
    # sweep via time-varying gain on several bands
    x=hp(n,1500)*(t/d)**2.2
    f=300*2**(t/d*3.2); x2=np.sin(2*np.pi*np.cumsum(f)/SR)*(t/d)**1.8
    return (x*.45+x2*.22).astype(np.float32)
def boom(d=1.8):
    t=tt(d); f=60*np.exp(-t*1.2)+30; x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*2.2)
    n=lp(rng.standard_normal(len(t)),4000)*np.exp(-t*3)*.5
    return (np.tanh((x+n)*1.5)*.9).astype(np.float32)
def rev_cymbal(d):
    t=tt(d); n=hp(rng.standard_normal(len(t)),4000)*np.exp(-(d-t)*3.5)*(t/d)
    return (n*.4).astype(np.float32)
# ---- buses
kb,sb,hb,bb,mb,cb,pb,fx=[bus() for _ in range(8)]
K=kick();C=clap();SN=snare();H=hat();HO=hat(True)
# 808 root per bar (F minor: F | F | Db | Eb)
ROOT=[29,29,37,39]
prog=[(65,68,72),(65,68,72),(61,65,68),(63,67,70)]   # chord tones for bells
def drop_bar(b,intensity=1,fill=False):
    t0=b*BAR; r=ROOT[b%4]
    for st in (0,7,10) if intensity<2 else (0,3,7,10,14):
        put(kb,t0+st*S16,K,1.0)
    # 808 pattern with slides
    pats={0:[(0,6,r,None),(6,4,r,None),(10,6,r+(0 if b%2 else 12),r)],
          1:[(0,3,r,None),(3,4,r+12,r),(7,3,r,None),(10,6,r+(7 if b%2 else 0),r)]}[b%2]
    for st,ln,n,gf in pats:
        put(bb,t0+st*S16,e808(n,ln*S16*1.05,gf),1.0)
    put(sb,t0+8*S16,C,.85); put(sb,t0+8*S16,SN,.35)
    if intensity>=2: put(sb,t0+14*S16,SN,.25)
    # hats
    for s in range(16):
        v=1.0 if s%4==0 else (.55 if s%2==0 else .7)
        if intensity>=2 and s in (13,15): continue
        put(hb,t0+s*S16,H,v*.8)
    put(hb,t0+4*S16*3.5,HO,.6) if intensity>=1 else None
    # rolls
    roll=[(12,3),(14,4)] if intensity>=2 else [(14,3)]
    for s0,mult in roll:
        for k in range(mult*2 if s0==14 else mult):
            tt_=t0+s0*S16+k*(S16*2/(mult*2 if s0==14 else mult))
            put(hb,tt_,H,.4+.5*k/(mult*2))
    # cowbell melody
    cm=[(0,0),(3,0),(6,3),(8,0),(10,-2),(12,0),(14,-4)] if b%2==0 else [(0,0),(3,3),(6,0),(8,-2),(10,0),(12,3),(14,5)]
    if intensity>=1:
        for st,sm in cm: put(cb,t0+st*S16,cowbell(sm+(-5 if b%4>=2 else 0)),.9)
def bell_bar(b,sparse=False):
    t0=b*BAR; ch=prog[b%4]
    arp=[0,1,2,1,0,1,2,1] if not sparse else [0,None,2,None,1,None,2,None]
    for k,a in enumerate(arp):
        if a is None: continue
        n=ch[a]+ (12 if k%4==3 else 0)
        put(mb,t0+k*2*S16,bell(n),.9)
    put(pb,t0,pad(ch[0]-12,BAR),1.0)
# ---- arrange
bell_bar(0,True); bell_bar(1)
put(pb,0,pad(53,2*BAR),1.0)
put(fx,1*BAR+BAR-2*BEAT,riser(2*BEAT),1.0)       # riser into drop1
put(kb,1*BAR+3*BEAT+BEAT*.5,K,.7); put(kb,2*BAR-S16*2,K,.8)
put(fx,2*BAR,boom(),.9)
for b in range(2,6): drop_bar(b,1)
for b in range(2,6): bell_bar(b,True)
for b in (6,7):                     # breakdown
    bell_bar(b); t0=b*BAR
    put(bb,t0,e808(ROOT[b%4],BAR*.98),.9)
    put(sb,t0+8*S16,C,.7)
    for s in range(0,16,2): put(hb,t0+s*S16,H,.5)
put(fx,7*BAR+BAR-BEAT*3,riser(BEAT*3),1.0); put(fx,8*BAR-BEAT*2,rev_cymbal(BEAT*2),.9)
put(fx,8*BAR,boom(),1.0)
for b in range(8,12): drop_bar(b,2); bell_bar(b,True)
for b in range(12,15): drop_bar(b,2); bell_bar(b)
# snare build bar 14 end
t0=14*BAR
for k in range(16):
    put(sb,t0+2*BEAT+k*(BEAT*2/16)+0*S16,SN,.2+.5*k/16)
# last bar: hit + ring
t0=15*BAR
put(kb,t0,K,1.0); put(fx,t0,boom(2.4),1.0); put(bb,t0,e808(29,BAR*.9),1.0)
put(sb,t0,C,.8)
put(mb,t0,bell(77,3),1.0); put(mb,t0+2*BEAT,bell(72,3),.8); put(mb,t0+3*BEAT,bell(68,3),.7)
put(pb,t0,pad(53,BAR+1),1.0)
# ---- mix w/ sidechain + reverb
env=np.ones(N,np.float32)
kick_times=np.nonzero(np.abs(kb)>0.5)[0]
duck=np.ones(N,np.float32)
idx=[]
prev=-10**9
for i in kick_times:
    if i-prev>SR*.08: idx.append(i)
    prev=i
for i in idx:
    ln=int(.18*SR); c=1-.55*np.exp(-np.arange(min(ln,N-i))/ (SR*.05)); duck[i:i+len(c)]*=c
def verb(x,rt=1.8,wet=.35):
    t=tt(rt); ir=rng.standard_normal(len(t))*np.exp(-t*3.2); ir=lp(ir,6000)
    y=fftconvolve(x,ir*.02,mode='full')[:N]
    return x*(1-wet*.3)+y*wet
music=verb(mb,2.2,.9)*duck*.9+pb*duck*.9+verb(cb,.8,.35)*.55*duck
drums=kb*1.0+sb*1.0+hb*.7
lowend=bb*(0.9)
mix=music+drums+lowend+fx*.8
# stereo: hats and bells wide, delay
dl=int(S16*3*SR)
Lx=mix.copy(); Rx=mix.copy()
wide=verb(mb,2.2,.9)*duck*.3
Lx+=np.roll(wide,int(.011*SR)); Rx+=np.roll(wide,int(-0.0)); Rx+=np.roll(hb,int(.012*SR))*.2
for ch in (Lx,Rx):
    ch[:]=np.tanh(ch*1.15)
pk=max(np.abs(Lx).max(),np.abs(Rx).max()); Lx*=.89/pk; Rx*=.89/pk
fade=np.minimum(1,(TOTAL-np.arange(N)/SR)/1.0); Lx*=fade;Rx*=fade
st=np.stack([Lx,Rx],1)
pcm=(st*32767).astype(np.int16)
with wave.open('assets_music.wav','wb') as w:
    w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes(pcm.tobytes())
print('done',TOTAL,'s; bar',BAR,'beat',BEAT)
