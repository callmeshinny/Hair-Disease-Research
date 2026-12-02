# Crop-robust pass: hash many crops of each Fitzpatrick image (watermark strip removal, centre/edge crops), x mirror, raw & letterbox.
import csv, os, sys, numpy as np, imagehash
from PIL import Image, ImageOps, ImageDraw
root, train_dir = sys.argv[1], sys.argv[2]
z = np.load(f'{root}/train_hashes.npz'); tf, TH = z['files'], z['H']
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
def ph(im):
    b = imagehash.phash(im).hash.flatten(); return np.uint64(int(''.join('1' if x else '0' for x in b), 2))
def lb(im, s=224):
    im = im.copy(); im.thumbnail((s, s), Image.LANCZOS); c = Image.new('RGB', (s, s)); c.paste(im, ((s-im.width)//2, (s-im.height)//2)); return c
def crops(im):
    W, H = im.size; out = {'full': im}
    for t in (0, .05, .1, .15):
        for b in (0, .05, .1, .15, .2):
            for l in (0, .05, .1, .15):
                for r in (0, .05, .1, .15):
                    if t == b == l == r == 0: continue
                    out[f't{t}b{b}l{l}r{r}'] = im.crop((int(l*W), int(t*H), int(W-r*W), int(H-b*H)))
    return out
rows = list(csv.DictReader(open(f'{root}/duplicate_check.csv'))); res = []
for k, r in enumerate(rows):
    im = Image.open(f"{root}/{r['file']}").convert('RGB'); best = (99, None, None)
    for cn, c in crops(im).items():
        for vn, v in (('raw', c), ('lb', lb(c))):
            for fl in (0, 1):
                x = np.array([ph(ImageOps.mirror(v) if fl else v)], dtype=np.uint64) ^ TH
                d = POP[x.view(np.uint8).reshape(-1, 8)].sum(1); j = int(d.argmin())
                if d[j] < best[0]: best = (int(d[j]), str(tf[j]), f"{cn}/{vn}{'+mirror' if fl else ''}")
    res.append(dict(md5hash=r['md5hash'], file=r['file'], min_dist=min(best[0], int(r['min_dist'])),
                    train_match=best[1] if best[0] <= int(r['min_dist']) else r['train_match'],
                    variant=best[2] if best[0] <= int(r['min_dist']) else r['variant'], full_image_dist=r['min_dist']))
res.sort(key=lambda r: r['min_dist'])
with open(f'{root}/duplicate_check_crops.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
import collections
print('histogram:', sorted(collections.Counter(r['min_dist'] for r in res).items()))
pairs = [r for r in res if r['min_dist'] <= 8]
for r in pairs: print(r['min_dist'], r['full_image_dist'], r['variant'], r['file'].split('/')[-2], r['md5hash'][:10], '->', r['train_match'])
T = 220; Hh = T + 40; sheet = Image.new('RGB', (2*T+30, Hh*len(pairs)), 'white'); dr = ImageDraw.Draw(sheet)
for k, r in enumerate(pairs):
    a = Image.open(f"{root}/{r['file']}").convert('RGB'); a.thumbnail((T, T)); b = Image.open(f"{train_dir}/{r['train_match']}").convert('RGB'); b.thumbnail((T, T))
    y = k*Hh; sheet.paste(a, (0, y+36)); sheet.paste(b, (T+30, y+36))
    dr.text((2, y+2), f"#{k+1} d={r['min_dist']} (full-image d={r['full_image_dist']}) {r['variant']}  FITZ {r['md5hash'][:12]}", fill='black')
    dr.text((2, y+18), f"TRAIN: {r['train_match']}", fill='black')
sheet.save(f'{root}/duplicate_candidates_crops.jpg', quality=88); print(len(pairs), 'pairs on sheet')
