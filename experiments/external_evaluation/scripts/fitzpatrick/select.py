import csv, sys, re, json, collections
src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, newline='', encoding='utf-8')))
def folder(u):
    m = re.search(r'clinical-pic/./([^/]+)/', u); return m.group(1) if m else ''
def site(u): return re.sub(r'https?://([^/]+)/.*', r'\1', u)
rules = [  # (predicate, group, class)
 (lambda r,f: r['label']=='psoriasis' and f=='psoriasis-scalp', 'confirmed','Psoriasis'),
 (lambda r,f: r['label']=='pediculosis lids' and f=='pediculosis-capitis', 'confirmed','Head Lice'),
 (lambda r,f: r['label']=='folliculitis' and f in('scalp_folliculitis','tufted_hair_folliculitis'), 'confirmed','Folliculitis'),
 (lambda r,f: r['label']=='seborrheic dermatitis', 'review','Seborrheic Dermatitis'),
 (lambda r,f: r['label']=='pediculosis lids' and 'atlasdermatologico' in site(r['url']), 'review','Head Lice'),
 (lambda r,f: r['label']=='lichen planus' and f=='lichen_planus_follicularis', 'review','Lichen Planus'),
 (lambda r,f: f=='vitiligo_alopecia_areata', 'review','Alopecia Areata'),
 (lambda r,f: f=='drug_alopecia', 'review','Telogen Effluvium'),
 (lambda r,f: r['label']=='psoriasis' and f=='sebopsoriasis', 'review','Psoriasis'),
]
sel=[]; seen=set()
for r in rows:
    f=folder(r['url'])
    if f in ('pediculosis-palpebrarum','pediculosis-pubis'): continue
    for p,g,c in rules:
        if p(r,f):
            key=r['md5hash']
            if key in seen: print('dup md5 in csv', key, file=sys.stderr); break
            seen.add(key)
            sel.append(dict(md5hash=key,url=r['url'],source_site=site(r['url']),fitz_label=r['label'],url_subfolder=f,mapped_class=c,group=g,fitzpatrick_scale=r['fitzpatrick_scale']))
            break
json.dump(sel, open(out,'w'), indent=1)
print(len(sel)); print(collections.Counter((s['group'],s['mapped_class']) for s in sel))
print(collections.Counter(s['source_site'] for s in sel))
print('no url:', sum(1 for s in sel if not s['url'].strip()))
