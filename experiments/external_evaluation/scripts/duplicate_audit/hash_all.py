# Content-aware, crop-robust pHash of every image in dataset_224_v3 (read-only).
# pHash = imagehash.phash algorithm (32x32 LANCZOS grey, 2D DCT, 8x8 low freq > median), batched.
import os, sys, time, itertools, numpy as np
from PIL import Image
from scipy.fftpack import dct
data, out = sys.argv[1], sys.argv[2]; LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
G = (0, .1, .2)
CROPS = [c for c in itertools.product(G, G, G, G)]          # (top,bottom,left,right); CROPS[0] = full content
def strip_pad(a):
    g = a.mean(2); rows = np.where(g.max(1) > 12)[0]; cols = np.where(g.max(0) > 12)[0]
    if len(rows) < 8 or len(cols) < 8: return a
    return a[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
def grey32(im): return np.asarray(im.convert('L').resize((32, 32), Image.LANCZOS), dtype=np.float64)
def bits(stack):
    d = dct(dct(stack, axis=1), axis=2)[:, :8, :8].reshape(len(stack), 64)
    b = d > np.median(d, axis=1, keepdims=True)
    return np.packbits(b, axis=1).view('>u8').ravel().astype(np.uint64)
files = []
for s in ('train', 'val', 'test'):
    for c in sorted(os.listdir(f'{data}/{s}')):
        if os.path.isdir(f'{data}/{s}/{c}') and not c.startswith('.'):
            files += [f'{s}/{c}/{f}' for f in sorted(os.listdir(f'{data}/{s}/{c}')) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
if LIMIT: files = files[:LIMIT]
H = np.zeros((len(files), len(CROPS), 2), dtype=np.uint64); t0 = time.time()
for i, f in enumerate(files):
    a = strip_pad(np.asarray(Image.open(f'{data}/{f}').convert('RGB')))
    im = Image.fromarray(a); W, Hh = im.size; st = []
    for (t, b, l, r) in CROPS:
        c = im.crop((int(l*W), int(t*Hh), W-int(r*W), Hh-int(b*Hh))); g = grey32(c)
        st += [g, g[:, ::-1]]
    H[i] = bits(np.stack(st)).reshape(len(CROPS), 2)
    if i % 1000 == 0: print(i, f'{time.time()-t0:.0f}s', flush=True)
np.savez(out, files=np.array(files), H=H, crops=np.array(CROPS))
print('done', len(files), f'{time.time()-t0:.0f}s')
