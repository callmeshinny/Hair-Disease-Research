# usage: sheets.py root outdir [labels.csv]   -> one or more grid sheets per review class
import os, sys, csv, glob
from PIL import Image, ImageDraw, ImageFont
root, outdir = sys.argv[1], sys.argv[2]; os.makedirs(outdir, exist_ok=True)
labels = {}
if len(sys.argv) > 3:
    for r in csv.DictReader(open(sys.argv[3])): labels[r['md5hash']] = r
try: font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 13)
except Exception: font = ImageFont.load_default()
T, COLS, PER = 260, 4, 16
COL = {'scalp': (0,140,0), 'face': (200,100,0), 'body': (200,0,0), 'unclear': (90,90,90)}
for cdir in sorted(glob.glob(f'{root}/hair_scalp/review/*/')):
    cls = os.path.basename(cdir.rstrip('/'))
    files = sorted(f for f in os.listdir(cdir) if not f.startswith('.'))
    for p in range(0, len(files), PER):
        chunk = files[p:p+PER]; rows = (len(chunk)+COLS-1)//COLS
        cellh = T + (52 if labels else 22)
        sheet = Image.new('RGB', (COLS*(T+8), rows*cellh), 'white'); dr = ImageDraw.Draw(sheet)
        for k, f in enumerate(chunk):
            im = Image.open(cdir+f).convert('RGB'); im.thumbnail((T, T))
            x, y = (k % COLS)*(T+8), (k//COLS)*cellh
            sheet.paste(im, (x, y+20)); md5 = f.split('.')[0]
            dr.text((x+2, y+2), f'#{p+k+1}  {f[:12]}', fill='black', font=font)
            if md5 in labels:
                L = labels[md5]; dr.rectangle([x, y+20+T+2, x+T, y+20+T+30], fill=COL.get(L['visual_label'], (0,0,0)))
                dr.text((x+3, y+20+T+3), L['visual_label'].upper(), fill='white', font=font)
                dr.text((x+3, y+20+T+17), L['visual_reason'][:38], fill='white', font=font)
        name = f"{outdir}/{cls.replace(' ','_')}_{p//PER+1:02d}.jpg"
        sheet.save(name, quality=88); print(name, len(chunk))
