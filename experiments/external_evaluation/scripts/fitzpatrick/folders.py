import csv, sys, re, collections
rows = list(csv.DictReader(open(sys.argv[1], newline='', encoding='utf-8')))
labs = ["psoriasis","pustular psoriasis","lichen planus","allergic contact dermatitis","folliculitis","seborrheic dermatitis","pediculosis lids","vitiligo","drug eruption","aplasia cutis","pilar cyst","nevus sebaceous of jadassohn","eczema"]
def folder(u):
    m = re.search(r'clinical-pic/./([^/]+)/', u)
    if m: return m.group(1)
    return re.sub(r'https?://([^/]+)/.*', r'[\1]', u)
for l in labs:
    print("==", l, collections.Counter(folder(r['url']) for r in rows if r['label']==l).most_common())
print("\n'tinea' anywhere in URL:", sum('tinea' in r['url'].lower() for r in rows))
for k in ["planopilaris","frontal","kerion","dandruff","decalvans","keloidalis","nuchae","dissecting","head"]:
    print(k, [ (r['label'], folder(r['url'])) for r in rows if k in r['url'].lower()][:5], sum(k in r['url'].lower() for r in rows))
