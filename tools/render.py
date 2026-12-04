"""
Hollow Knight: Silksong - vertical hoodtrap edit renderer (1080x1920 @ 30fps)
Pipeline: curated dataset (dataset/clips.json) -> beat-synced cut list -> per-frame
Hornet tracking (red cloak) -> zoom punch / shake / RGB split / glitch / flash / grade / kinetic text
-> raw frames piped into ffmpeg together with the generated beat.
"""
import json, os, sys, subprocess, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FF = os.path.expanduser('~/.local/bin/ffmpeg')
W, H, FPS = 1080, 1920, 30
BPM = 144; BEAT = 60 / BPM
TOTAL = 27.866666
NFR = int(round(TOTAL * FPS))
SRC_W, SRC_H = 1920, 1080
FG_H, FG_Y = 1600, 160                 # foreground block inside the vertical canvas
CROP_AR = W / FG_H                     # 0.675
rng = np.random.default_rng(11)
random.seed(5)

# ------------------------------------------------------------------ dataset
clips = json.load(open('dataset/clips.json'))
EXCLUDE = {27, 34, 35, 38, 10, 5, 20}          # logos / title cards / duplicates found on review
clips = [c for c in clips if c['id'] not in EXCLUDE]
order = clips[:]
random.shuffle(order)
for i in range(1, len(order)):          # avoid same trailer back-to-back
    if order[i]['vid'] == order[i-1]['vid']:
        for j in range(i+1, len(order)):
            if order[j]['vid'] != order[i-1]['vid']:
                order[i], order[j] = order[j], order[i]; break
RAW = lambda v: f'dataset/raw/{v}.mp4'
use_counter = [0]

def next_clip(dur_src):
    i = use_counter[0]; use_counter[0] += 1
    c = order[i % len(order)]; r = i // len(order)
    off = [0.0, 0.5, 0.25, 0.0][r % 4]
    off = min(off, max(0.0, 1.0 - dur_src))
    return dict(vid=c['vid'], t0=c['start'] + off, flip=(r % 2 == 1) ^ (i % 5 == 0))

# ------------------------------------------------------------------ cut list (in beats)
cuts = []
def add(b0, b1, speed=1.0, clip=None, kind='drop'):
    dur = (b1 - b0) * BEAT
    c = clip or next_clip(dur * speed)
    cuts.append(dict(b0=b0, b1=b1, vid=c['vid'], t0=c['t0'], speed=speed, flip=c.get('flip', False), kind=kind))

add(0, 6, speed=0.55, clip=dict(vid='pFAknD_9U7c', t0=12.0, flip=False), kind='intro')   # Hornet's face
for k in range(4): add(6 + k*0.5, 6.5 + k*0.5, kind='riser')                               # riser cuts
for b in range(8, 20): add(b, b+1)                                                         # drop 1
for k in range(8): add(20 + k*0.5, 20.5 + k*0.5)
for b in range(24, 32, 2): add(b, b+2, speed=0.5, kind='break')                           # breakdown slow-mo
for k in range(52): add(32 + k*0.5, 32.5 + k*0.5, kind='drop2')                            # drop 2
for k in range(8): add(58 + k*0.25, 58.25 + k*0.25, kind='fill')                           # snare-roll fill
add(60, 64, speed=0.35, kind='end')
add(64, 68, speed=0.35, clip=dict(vid=cuts[-1]['vid'], t0=cuts[-1]['t0'], flip=cuts[-1]['flip']), kind='end')
cuts.sort(key=lambda c: c['b0'])

def cut_at(t):
    b = t / BEAT
    for c in cuts:
        if c['b0'] <= b + 1e-6 < c['b1']: return c
    return cuts[-1]

# ------------------------------------------------------------------ text sprites
FONT = 'assets/Cinzel.ttf'
def font(sz, w='Bold'):
    f = ImageFont.truetype(FONT, sz); f.set_variation_by_name(w); return f

def sprite(text, size, color=(255, 255, 255), shadow=(255, 40, 40)):
    f = font(size)
    tmp = Image.new('RGBA', (10, 10)); d = ImageDraw.Draw(tmp)
    lines = text.split('\n')
    ws = [d.textbbox((0, 0), l, font=f)[2] for l in lines]
    lh = int(size * 1.15)
    img = Image.new('RGBA', (max(ws) + 80, lh * len(lines) + 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        x = (img.width - ws[i]) // 2; y = 20 + i * lh
        for dx, dy in ((8, 8), (-5, 3)):
            d.text((x + dx, y + dy), l, font=f, fill=shadow + (150,))
        d.text((x, y), l, font=f, fill=color + (255,), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return img

SPR = {}
def spr(key, *a, **k):
    if key not in SPR: SPR[key] = sprite(*a, **k)
    return SPR[key]

# (beat_start, beat_end, text, size, y_center)
WORDS = [
    (4, 8, 'SILKSONG', 190, 960),
    (8, 12, 'HORNET', 210, 1500),
    (12, 16, 'PRINCESS', 170, 1500),
    (16, 18, 'SILK', 330, 960),
    (18, 20, 'SONG', 330, 960),
    (20, 24, 'RISE', 230, 1500),
    (24, 28, 'PROTECTOR\nOF HALLOWNEST', 120, 1500),
    (28, 32, 'WAKE\nUP', 230, 1500),
    (32, 36, 'SILKSONG', 200, 960),
    (36, 40, 'HORNET', 260, 960),
    (40, 44, 'SILK', 360, 960),
    (44, 48, 'SONG', 360, 960),
    (48, 52, 'HOLLOW', 250, 960),
    (52, 56, 'KNIGHT', 250, 960),
    (56, 58, 'SILK', 380, 960),
    (58, 60, 'SONG', 380, 960),
]
END_B = 60

# ------------------------------------------------------------------ helpers
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
vign = (1 - 0.55 * (((xx - W/2) / (W/2))**2 * .6 + ((yy - H/2) / (H/2))**2 * .9)).clip(.2, 1)[..., None].astype(np.float32)
fg_mask = np.ones((FG_H, 1, 1), np.float32)
ramp = np.linspace(0, 1, 90, dtype=np.float32)**1.5
fg_mask[:90, 0, 0] = ramp; fg_mask[-90:, 0, 0] = ramp[::-1]
grain = [rng.standard_normal((H//4, W//4)).astype(np.float32) for _ in range(6)]
grain = [np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR))[..., None] for g in grain]

def decode(vid, t0, dur_src):
    p = subprocess.run([FF, '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{dur_src + 0.1:.3f}', '-i', RAW(vid),
                        '-vf', f'fps=60,scale={SRC_W}:{SRC_H}', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'],
                       capture_output=True)
    fr = np.frombuffer(p.stdout, np.uint8)
    n = len(fr) // (SRC_W * SRC_H * 3)
    if n == 0: raise RuntimeError(f'decode fail {vid} {t0}')
    return fr[:n * SRC_W * SRC_H * 3].reshape(n, SRC_H, SRC_W, 3)

def track(frames):
    """Hornet (red cloak) centroid per frame, smoothed. Falls back to frame centre."""
    n = len(frames); cx = np.zeros(n); cy = np.zeros(n); ok = np.zeros(n, bool)
    for i in range(n):
        s = frames[i][::6, ::6].astype(np.int16)
        m = (s[..., 0] > 130) & (s[..., 0] - s[..., 1] > 85) & (s[..., 0] - s[..., 2] > 70)
        if m.sum() > 6:
            ys, xs = np.nonzero(m); cx[i] = np.median(xs) * 6; cy[i] = np.median(ys) * 6; ok[i] = True
    if ok.any():
        first = np.argmax(ok); sx, sy = cx[first], cy[first]
    else:
        sx, sy = SRC_W / 2, SRC_H / 2
    out = np.zeros((n, 2))
    for i in range(n):
        if ok[i]: sx = sx * .6 + cx[i] * .4; sy = sy * .6 + cy[i] * .4
        out[i] = (sx, sy)
    return out

def paste(base, sprite_img, cx, cy, scale=1.0, alpha=1.0):
    """base: PIL RGBA canvas (modified in place)"""
    if alpha <= 0.01: return
    w = max(2, int(sprite_img.width * scale)); h = max(2, int(sprite_img.height * scale))
    s = sprite_img.resize((w, h), Image.BILINEAR)
    if alpha < 1:
        s.putalpha(s.getchannel('A').point(lambda v: int(v * alpha)))
    base.paste(s, (int(cx - w / 2), int(cy - h / 2)), s)

def hud_layer():
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    f = font(34, 'Bold'); f2 = font(28, 'Regular')
    d.text((54, 70), 'HOLLOW KNIGHT : SILKSONG', font=f, fill=(255, 255, 255, 235))
    d.line((54, 122, 420, 122), fill=(255, 60, 60, 255), width=4)
    tw = d.textbbox((0, 0), 'HOODTRAP EDIT', font=f2)[2]
    d.text((W - 54 - tw, 76), 'HOODTRAP EDIT', font=f2, fill=(255, 255, 255, 190))
    d.text((54, H - 120), 'HORNET', font=f, fill=(255, 255, 255, 235))
    return img
HUD = hud_layer()

def grade(x, kind):
    gray = x.mean(2, keepdims=True)
    if kind == 'break':
        x = gray + (x - gray) * .55
        x = x * np.array([.82, .95, 1.18], np.float32); x = (x - .5) * 1.12 + .5
    elif kind in ('intro', 'end'):
        x = gray + (x - gray) * .8; x = (x - .5) * 1.1 + .5
    elif kind in ('drop2', 'fill'):
        x = gray + (x - gray) * 1.35; x = (x - .5) * 1.28 + .5; x = x * np.array([1.08, .96, .98], np.float32)
    else:
        x = gray + (x - gray) * 1.2; x = (x - .5) * 1.18 + .5; x = x * np.array([1.04, 1.0, .97], np.float32)
    return np.clip(x - .02, 0, 1)

# ------------------------------------------------------------------ render
PREVIEW = os.environ.get('PREVIEW')
preview_frames = set(int(v) for v in PREVIEW.split(',')) if PREVIEW else None
seg_cache = {'key': None}

def get_segment(ci):
    if seg_cache['key'] == ci: return seg_cache
    c = cuts[ci]
    dur_out = (c['b1'] - c['b0']) * BEAT
    frames = decode(c['vid'], c['t0'], min(dur_out * c['speed'] + 0.05, 3.0))
    seg_cache.update(key=ci, frames=frames, tr=track(frames))
    return seg_cache

def render_frame(fi):
    t = fi / FPS; b = t / BEAT
    c = cut_at(t); ci = cuts.index(c)
    seg = get_segment(ci)
    tin = t - c['b0'] * BEAT
    k = min(int(round(tin * c['speed'] * 60)), len(seg['frames']) - 1)
    frame = seg['frames'][k]; cx, cy = seg['tr'][k]
    kind = c['kind']
    be = math.exp(-((t % BEAT) / BEAT) * 5.0)
    cutpunch = math.exp(-tin * 14)
    # ---- zoom / shake
    base_z = {'intro': 1.0 + 0.10 * (t / (6 * BEAT)), 'break': 1.08 + .05 * be, 'end': 1.05}.get(kind, 1.10)
    z = base_z + (0.22 * cutpunch if kind in ('drop', 'drop2', 'riser', 'fill') else 0) + (0.05 * be if kind in ('drop', 'drop2') else 0)
    if kind == 'intro': z += 0.06 * be
    shake = (24 if kind in ('drop2', 'fill') else 14 if kind == 'drop' else 4) * cutpunch
    sx, sy = rng.uniform(-1, 1, 2) * shake
    cw, ch = (SRC_H * CROP_AR) / z, SRC_H / z
    if kind in ('intro', 'end'): tx, ty = SRC_W / 2, SRC_H / 2
    else: tx, ty = cx, cy * .55 + SRC_H / 2 * .45
    x0 = float(np.clip(tx - cw / 2 + sx, 0, SRC_W - cw)); y0 = float(np.clip(ty - ch / 2 + sy, 0, SRC_H - ch))
    im = Image.fromarray(frame)
    fg = np.asarray(im.resize((W, FG_H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)), dtype=np.float32) / 255
    if c['flip']: fg = fg[:, ::-1]
    bgs = im.resize((27, 48), Image.BILINEAR, box=(SRC_W/2 - 304, 0, SRC_W/2 + 304, SRC_H))
    canvas = np.asarray(bgs.resize((W, H), Image.BICUBIC), dtype=np.float32) / 255 * .38
    canvas[FG_Y:FG_Y + FG_H] = canvas[FG_Y:FG_Y + FG_H] * (1 - fg_mask) + fg * fg_mask
    x = grade(canvas, kind)
    # ---- RGB split
    amt = int(round(26 * cutpunch + (10 * be if kind in ('drop2', 'fill') else 0)))
    if amt > 1 and kind != 'intro':
        x[..., 0] = np.roll(x[..., 0], amt, axis=1); x[..., 2] = np.roll(x[..., 2], -amt, axis=1)
    # ---- glitch slices
    gl = (kind in ('drop2', 'fill') and rng.random() < .18) or kind == 'riser' or (kind == 'intro' and b > 4 and rng.random() < .2)
    if gl:
        for _ in range(int(rng.integers(2, 6))):
            y1 = int(rng.integers(0, H - 120)); hh = int(rng.integers(12, 120)); sh = int(rng.integers(-90, 90))
            x[y1:y1 + hh] = np.roll(x[y1:y1 + hh], sh, axis=1)
    x = x * vign + grain[fi % 6] * 0.035
    # ---- flashes / invert
    flash = 0.0
    for fb, a_ in ((8, 1.0), (32, 1.0), (60, .9), (16, .5), (20, .4), (24, .35), (28, .5), (40, .5), (48, .4)):
        dt = t - fb * BEAT
        if 0 <= dt < .35: flash = max(flash, a_ * math.exp(-dt * 16))
    if kind == 'riser' and int(b * 2) % 2 == 0: flash = max(flash, .25)
    inv = abs(t - 32 * BEAT) < 1.0 / FPS or abs(t - 8 * BEAT) < 1.0 / FPS or (kind == 'fill' and fi % 4 == 0)
    if inv: x = 1 - x
    x = x + flash * (1 - x * .3)
    out = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).convert('RGBA')
    # ---- kinetic text
    if b >= 4:
        for (b0, b1, txt, sz, yc) in WORDS:
            if b0 <= b < b1:
                s_ = spr(('w', txt, sz), txt, sz)
                tl = t - b0 * BEAT
                sc = (1 + 0.35 * math.exp(-tl * 14) + 0.015 * tl) * min(1.0, 900 / s_.width)
                al = min(1, tl * 40) * (1 if b1 - b > .15 else max(0, (b1 - b) / .15))
                if b >= 32 and (int(b * 4) % 4 == 3): al *= .85
                paste(out, s_, W / 2 + (rng.uniform(-6, 6) if b >= 32 else 0), yc, sc, al)
    if b >= END_B:
        tl = t - END_B * BEAT
        a1 = spr(('e1',), 'HOLLOW KNIGHT', 118); a2 = spr(('e2',), 'SILKSONG', 210)
        sc = (1 + .25 * math.exp(-tl * 10)) * 0.9; al = min(1, tl * 6)
        paste(out, a1, W / 2, 880, sc, al); paste(out, a2, W / 2, 1030, sc, al)
        paste(out, spr(('e3',), 'EDIT  /  ORIGINAL HOODTRAP BEAT', 40), W / 2, 1230, 1, min(1, max(0, (tl - .5) * 3)))
    out.alpha_composite(HUD)
    arr = np.asarray(out.convert('RGB')).copy()
    pw = int((W - 108) * min(1, t / (64 * BEAT)))
    arr[H - 70:H - 64, 54:W - 54] = (arr[H - 70:H - 64, 54:W - 54] * .4).astype(np.uint8)
    arr[H - 70:H - 64, 54:54 + pw] = (255, 60, 60)
    if t < .25: arr = (arr * (t / .25)).astype(np.uint8)
    if t > TOTAL - .9: arr = (arr * max(0, (TOTAL - t) / .9)).astype(np.uint8)
    return arr

if preview_frames:
    os.makedirs('dataset/preview', exist_ok=True)
    for fi in sorted(preview_frames):
        Image.fromarray(render_frame(fi)).save(f'dataset/preview/f{fi:04d}.jpg', quality=85)
    print('preview done'); sys.exit()

os.makedirs('out', exist_ok=True)
cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
       '-i', 'assets_music.wav', '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'medium', '-crf', '19',
       '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-c:a', 'aac', '-b:a', '224k', '-movflags', '+faststart',
       '-t', f'{TOTAL:.3f}', 'out/silksong_edit.mp4']
pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for fi in range(NFR):
    pr.stdin.write(render_frame(fi).tobytes())
    if fi % 60 == 0: print(f'frame {fi}/{NFR}', flush=True)
pr.stdin.close(); pr.wait(); print('rendered')
