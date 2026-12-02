import json, sys, os, time, hashlib, urllib.request, csv, ssl, certifi
CTX = ssl.create_default_context(cafile=certifi.where())
from PIL import Image
sel_path, root = sys.argv[1], sys.argv[2]
sel = json.load(open(sel_path))
log_path = os.path.join(root, 'download_log.csv')
done = {}
if os.path.exists(log_path):
    for r in csv.DictReader(open(log_path)): done[r['md5hash']] = r
logf = open(log_path, 'a', newline='')
w = csv.DictWriter(logf, fieldnames=['md5hash','status','file','bytes','md5_match','http_info','attempts'])
if not done: w.writeheader()
UA = {'User-Agent': 'Mozilla/5.0 (research dataset check)'}
for i, s in enumerate(sel):
    if s['md5hash'] in done and done[s['md5hash']]['status']=='ok': continue
    d = os.path.join(root, 'hair_scalp', s['group'], s['mapped_class']); os.makedirs(d, exist_ok=True)
    info, data, att = '', None, 0
    for att in range(1, 4):
        try:
            with urllib.request.urlopen(urllib.request.Request(s['url'], headers=UA), timeout=30, context=CTX) as resp:
                ct = resp.headers.get('Content-Type',''); data = resp.read()
            info = f'200 {ct}'
            if not ct.startswith('image'): info += ' NOT_IMAGE'; data=None; raise ValueError(info)
            break
        except Exception as e:
            info = f'{type(e).__name__}: {e}'[:200]; data=None
            if '404' in info: break
            time.sleep(3)
    rec = dict(md5hash=s['md5hash'], status='failed', file='', bytes=0, md5_match='', http_info=info, attempts=att)
    if data:
        try:
            im = Image.open(__import__('io').BytesIO(data)); im.verify()
            ext = {'JPEG':'jpg','PNG':'png','GIF':'gif','WEBP':'webp'}.get(im.format, im.format.lower())
            fp = os.path.join(d, f"{s['md5hash']}.{ext}")
            open(fp,'wb').write(data)
            rec.update(status='ok', file=os.path.relpath(fp, root), bytes=len(data), md5_match=hashlib.md5(data).hexdigest()==s['md5hash'])
        except Exception as e:
            rec['http_info'] = info + f' | not a valid image: {e}'[:200]
    w.writerow(rec); logf.flush()
    print(i+1, len(sel), rec['status'], s['mapped_class'], rec['http_info'][:60], flush=True)
    time.sleep(1.5)
print('DONE')
