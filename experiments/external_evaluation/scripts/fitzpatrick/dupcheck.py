import json, csv, os, sys, numpy as np, imagehash
from PIL import Image, ImageOps, ImageDraw
root, train_dir = sys.argv[1], sys.argv[2]
z = np.load(f'{root}/train_hashes.npz'); tf, TH = z['files'], z['H']
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
def phash_int(im):
    bits = imagehash.phash(im).hash.flatten(); return np.uint64(int(''.join('1' if b else '0' for b in bits), 2))
def letterbox(im, s=224):
    im = im.copy(); im.thumbnail((s, s), Image.LANCZOS)
    c = Image.new('RGB', (s, s)); c.paste(im, ((s-im.width)//2, (s-im.height)//2)); return c
log = [r for r in csv.DictReader(open(f'{root}/download_log.csv'))]
ok = {}
for r in log:
    if r['status']=='ok':
        import glob as _g; ok[r['md5hash']] = os.path.relpath(_g.glob(f"{root}/hair_scalp/*/*/{r['md5hash']}.*")[0], root)
res = []
for md5, f in ok.items():
    with Image.open(f'{root}/{f}') as im:
        im = im.convert('RGB'); variants = {'raw': im, 'letterbox': letterbox(im)}
    best = (99, None, None)
    for vn, v in variants.items():
        for flip in (False, True):
            h = phash_int(ImageOps.mirror(v) if flip else v)
            x = np.array([h], dtype=np.uint64) ^ TH
            d = POP[x.view(np.uint8).reshape(-1, 8)].sum(1)
            j = int(d.argmin())
            if d[j] < best[0]: best = (int(d[j]), str(tf[j]), vn + ('+mirror' if flip else ''))
    res.append(dict(md5hash=md5, file=f, min_dist=best[0], train_match=best[1], variant=best[2]))
res.sort(key=lambda r: r['min_dist'])
with open(f'{root}/duplicate_check.csv','w',newline='') as fo:
    w = csv.DictWriter(fo, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
import collections
print('distance histogram (min per image):', sorted(collections.Counter(r['min_dist'] for r in res).items())[:15])
pairs = [r for r in res if r['min_dist'] <= 8]
print('likely (<=4):', sum(r['min_dist']<=4 for r in pairs), ' possible (5-8):', sum(5<=r['min_dist']<=8 for r in pairs))
for r in pairs: print(r)
# contact sheet
if pairs:
    T = 200; W = 2*T + 30; Hh = T + 40
    sheet = Image.new('RGB', (W, Hh*len(pairs)), 'white'); dr = ImageDraw.Draw(sheet)
    for k, r in enumerate(pairs):
        a = Image.open(f"{root}/{r['file']}").convert('RGB'); a.thumbnail((T, T))
        b = Image.open(f"{train_dir}/{r['train_match']}").convert('RGB'); b.thumbnail((T, T))
        y = k*Hh; sheet.paste(a, (0, y+36)); sheet.paste(b, (T+30, y+36))
        tag = 'LIKELY DUP' if r['min_dist']<=4 else 'possible'
        dr.text((2, y+2), f"{tag} d={r['min_dist']} ({r['variant']})  FITZ: {os.path.basename(r['file'])[:20]}", fill='red' if r['min_dist']<=4 else 'black')
        dr.text((2, y+18), f"TRAIN: {r['train_match']}", fill='black')
    sheet.save(f'{root}/hair_scalp/duplicate_pairs_contact_sheet.jpg', quality=90)
