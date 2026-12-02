import csv, json, os, sys, time, re, hashlib, ssl, certifi, urllib.request, urllib.parse, io
from PIL import Image
root = sys.argv[1]; T0 = time.time(); LIMIT = 15*60 - 120   # stay inside the 15-min budget (2 min already used probing)
CTX = ssl.create_default_context(cafile=certifi.where()); UA = {'User-Agent': 'Mozilla/5.0 (research dataset check)'}
def get(url, tries=3):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30, context=CTX) as r: return r.status, r.headers.get('Content-Type',''), r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return 404, '', b''
            err = e
        except Exception as e: err = e
        time.sleep(3)
    return None, str(err), b''
man = list(csv.DictReader(open(f'{root}/hair_scalp/manifest.csv')))
miss = [r for r in man if r['download_status'] != 'ok' and 'dermaamin' in r['source_site']]
# 1) collect media index per sub-folder via WP REST search
index = {}   # basename(lower) -> list of source_urls
for sub in sorted({r['url_subfolder'] for r in miss}):
    q = sub.replace('_', ' ').replace('-', ' ')
    for page in range(1, 6):
        st, ct, body = get(f'https://dermaamin.com/wp-json/wp/v2/media?search={urllib.parse.quote(q)}&per_page=100&page={page}&_fields=source_url')
        time.sleep(2)
        if st != 200: break
        items = json.loads(body)
        for m in items:
            u = m['source_url']; index.setdefault(os.path.basename(u).lower(), []).append(u)
        print(sub, 'page', page, len(items), flush=True)
        if len(items) < 100: break
json.dump(index, open(f'{root}/dermaamin_probe/media_index.json', 'w'), indent=0)
# 2) for each missing image, try candidates with the same basename (also WP '-1','-2' duplicates), accept only on md5 match
log = open(f'{root}/recovery_log.csv', 'a', newline=''); w = csv.writer(log)
res = {}
for r in miss:
    if time.time() - T0 > LIMIT: w.writerow([r['md5hash'], r['mapped_class'], 'dermaamin.com new path', 'not_tried_time_limit', '']); continue
    base = os.path.basename(r['original_url']).lower(); stem, ext = os.path.splitext(base)
    cands = []
    for k, us in index.items():
        if k == base or re.fullmatch(re.escape(stem) + r'-\d+' + re.escape(ext), k): cands += us
    if not cands:
        w.writerow([r['md5hash'], r['mapped_class'], 'dermaamin.com new path', 'not_found', f'no media named {base}']); res[r['md5hash']] = 'not_found'; continue
    outcome, detail = 'hash_mismatch', []
    for u in cands:
        st, ct, data = get(u); time.sleep(1.5)
        if st != 200 or not data: detail.append(f'{u} -> {st}'); continue
        h = hashlib.md5(data).hexdigest()
        if h == r['md5hash']:
            im = Image.open(io.BytesIO(data)); fmt = {'JPEG':'jpg','PNG':'png'}.get(im.format, im.format.lower())
            d = f"{root}/hair_scalp/{r['group']}/{r['mapped_class']}"; os.makedirs(d, exist_ok=True)
            open(f"{d}/{r['md5hash']}.{fmt}", 'wb').write(data)
            outcome, detail = 'matched', [u]; break
        detail.append(f'{u} md5={h}')
    w.writerow([r['md5hash'], r['mapped_class'], 'dermaamin.com new path', outcome, ' | '.join(detail)[:500]]); log.flush()
    res[r['md5hash']] = outcome; print(r['mapped_class'], outcome, flush=True)
import collections; print(collections.Counter(res.values()), f'{(time.time()-T0)/60:.1f} min')
