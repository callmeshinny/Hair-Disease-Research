# ---- paths (edit here or set the environment variables) -------------------------------------------
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
PROJECT_DIR = _os.environ.get("HAIR_PROJECT_DIR", _os.path.abspath(_os.path.join(_HERE, "../../../..")))  # repo root
EXTERNAL_RAW = _os.environ.get("EXTERNAL_RAW", _os.path.expanduser("~/Downloads/external_raw"))  # external images (not in repo)
FITZ_DIR = _os.environ.get("FITZ_DIR", _os.path.expanduser("~/Downloads/fitzpatrick17k_check"))  # audit work folder (not in repo)
EXT_SCRIPTS = _os.path.abspath(_os.path.join(_HERE, "../external_test"))  # folder with sift_verify.py
# ---------------------------------------------------------------------------------------------------
import numpy as np, csv, collections, json
R = f"{PROJECT_DIR}/results/"
OUT = f"{FITZ_DIR}/duplicate_audit/"
z = np.load(OUT + 'distances.npz'); D, T, V = z['D'], z['test'], z['trainval']
tc = np.array([f.split('/')[1] for f in T]); vc = np.array([f.split('/')[1] for f in V]); vs = np.array([f.split('/')[0] for f in V])
same = tc[:, None] == vc[None, :]
Ds = np.where(same, D, 99); ms = Ds.min(1); bs = Ds.argmin(1)
cross_ok = {l.split('\t')[2] for l in open(OUT + 'cross_class_candidates.txt') if l.split('\t')[0] in {'X1','X2','X3','X4','X11','X12','X17'}}
Dx = np.where(~same, D, 99); mx = Dx.min(1); bx = Dx.argmin(1)
# per-test-image table
rows = []
for i, f in enumerate(T):
    near_tr = int(np.where(same[i] & (vs == 'train'), D[i], 99).min()); near_va = int(np.where(same[i] & (vs == 'val'), D[i], 99).min())
    n_le8 = int(((Ds[i] <= 8)).sum())
    tier = ('likely' if ms[i] <= 8 or f in cross_ok else 'probable_d10' if ms[i] == 10 else 'possible_d12' if ms[i] == 12 else 'none')
    rows.append(dict(test_file=f, cls=tc[i], min_same_class_dist=int(ms[i]), best_same_class_match=V[bs[i]], nearest_train_dist=near_tr, nearest_val_dist=near_va,
                     n_trainval_matches_le8=n_le8, min_cross_class_dist=int(mx[i]), best_cross_class_match=V[bx[i]],
                     cross_class_confirmed=f in cross_ok, tier=tier))
with open(OUT + 'test_duplicate_audit.csv', 'w', newline='') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
tier = np.array([r['tier'] for r in rows])
classes = sorted(set(tc))
print('PER CLASS: test n | likely | +probable(d10) | +possible(d12) | likely w/ TRAIN match d<=8 | cross-class confirmed')
for c in classes + ['ALL']:
    m = (tc == c) if c != 'ALL' else np.ones(len(tc), bool)
    l = (tier == 'likely') & m; p = (tier == 'probable_d10') & m; q = (tier == 'possible_d12') & m
    trn = sum(1 for i in np.where(m)[0] if rows[i]['nearest_train_dist'] <= 8 or rows[i]['cross_class_confirmed'])
    print(f"{c:24s} {m.sum():5d} | {l.sum():4d} ({100*l.sum()/m.sum():4.1f}%) | {l.sum()+p.sum():4d} | {l.sum()+p.sum()+q.sum():4d} | {trn:4d} | {sum(rows[i]['cross_class_confirmed'] for i in np.where(m)[0])}")
def metrics(y, p, labels):
    acc = np.mean(y == p); f1s = []
    for c in labels:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f1s.append(2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) else 0.0)
    return acc, float(np.mean(f1s))
runs = {'VGG16': 'vgg16_seed42_20261107_211549', 'InceptionV3': 'inceptionv3_seed42_20261023_161640',
        'DenseNet169': 'densenet169_seed42_20261023_165946', 'MobileNetV2': 'mobilenetv2_seed42_20261021_042340'}
tierd = {r['test_file']: r['tier'] for r in rows}
subsets = {'full test': lambda t: True, 'clean (drop likely)': lambda t: t == 'none' or t in ('probable_d10', 'possible_d12'),
           'clean strict (drop <=d10)': lambda t: t in ('none', 'possible_d12'), 'clean v.strict (drop <=d12)': lambda t: t == 'none',
           'duplicates only (likely)': lambda t: t == 'likely'}
res = {}
print('\nRUN | subset | n | accuracy | macro-F1 | errors')
for name, d in runs.items():
    P = list(csv.DictReader(open(R + d + '/test_predictions.csv')))
    for sname, keep in subsets.items():
        sel = [r for r in P if keep(tierd[r['file']])]
        y = np.array([r['true'] for r in sel]); p = np.array([r['pred'] for r in sel])
        a, f = metrics(y, p, sorted(set(y) | set(p)))   # sklearn default: labels present in y_true or y_pred
        res[(name, sname)] = (len(sel), a, f, int((y != p).sum()))
        print(f"{name} | {sname} | {len(sel)} | {100*a:.2f}% | {100*f:.2f}% | {(y!=p).sum()}")
json.dump({f'{k[0]} | {k[1]}': dict(n=v[0], accuracy=v[1], macro_f1=v[2], errors=v[3]) for k, v in res.items()}, open(OUT + 'clean_test_metrics.json', 'w'), indent=1)

print('\nclean-subset size per class:')
for sname, keep in list(subsets.items())[1:4]:
    print(sname, dict(collections.Counter(r['cls'] for r in rows if keep(r['tier']))))
