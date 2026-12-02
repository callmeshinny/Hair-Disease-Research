import csv, sys, re, collections
rows = list(csv.DictReader(open(sys.argv[1], newline='', encoding='utf-8')))
print("rows", len(rows))
c = collections.Counter(r['label'] for r in rows)
print("n_labels", len(c))
for l, n in sorted(c.items(), key=lambda x: (-x[1], x[0])): print(f"{n:5d}  {l}")
print("\n--- label keyword hits ---")
for l in sorted(c):
    if re.search(r'alopec|dermatitis|eczema|follic|lice|pedic|lichen|psoria|seborr|tinea|effluv|hair|scalp|kerion|fung|baldn', l): print(f"{c[l]:5d}  {l}")
kws = ["scalp","capitis","alopecia","effluvium","androgenetic","baldness","pediculosis","lice","hair"]
print("\n--- URL keyword counts (case-insensitive, any label) ---")
hits = collections.defaultdict(list)
for r in rows:
    u = r['url'].lower()
    for k in kws:
        if k in u: hits[k].append(r)
anyhit = {r['md5hash'] for k in kws for r in hits[k]}
for k in kws: print(f"{k:14s} {len(hits[k])}")
print("unique rows with any keyword:", len(anyhit))
print("\n--- keyword-hit rows by label ---")
lc = collections.Counter(r['label'] for r in rows if r['md5hash'] in anyhit)
for l, n in lc.most_common(): print(f"{n:5d}  {l}")
print("\n--- keyword x label ---")
for k in kws:
    print(k, dict(collections.Counter(r['label'] for r in hits[k]).most_common()))
print("\n--- all keyword-hit URLs ---")
seen=set()
for r in rows:
    if r['md5hash'] in anyhit and r['md5hash'] not in seen:
        seen.add(r['md5hash']); print(r['label'], '|', r['url'])
print("\n--- empty url count", sum(1 for r in rows if not r['url'].strip()))
print("--- qc values", collections.Counter(r['qc'] for r in rows))
print("--- domains", collections.Counter(re.sub(r'https?://([^/]+)/.*', r'\1', r['url']) for r in rows).most_common(5))
