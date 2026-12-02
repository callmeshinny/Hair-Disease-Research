import os, sys, numpy as np, imagehash
from PIL import Image
data_dir, out = sys.argv[1], sys.argv[2]
def phash_int(im):
    bits = imagehash.phash(im).hash.flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))
files=[]
for s in ('train','val','test'):
    for c in sorted(os.listdir(f'{data_dir}/{s}')):
        p=f'{data_dir}/{s}/{c}'
        if not os.path.isdir(p) or c.startswith('.'): continue
        files += [f'{s}/{c}/{f}' for f in sorted(os.listdir(p)) if f.lower().endswith(('.jpg','.jpeg','.png'))]
H=np.zeros(len(files),dtype=np.uint64)
for i,f in enumerate(files):
    with Image.open(f'{data_dir}/{f}') as im: H[i]=phash_int(im.convert('RGB'))
np.savez(out, files=np.array(files), H=H)
print(len(files))
