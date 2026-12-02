# Builds hair_scalp/manifest.csv from selection + download log + dup check + visual labels; moves likely dups to excluded/
import json, csv, os, sys, shutil
root = sys.argv[1]
sel = json.load(open(f'{root}/selection.json'))
dl = {r['md5hash']: r for r in csv.DictReader(open(f'{root}/download_log.csv'))}
dup = {r['md5hash']: r for r in csv.DictReader(open(f'{root}/duplicate_decisions.csv'))} if os.path.exists(f'{root}/duplicate_decisions.csv') else {}
vis = {r['md5hash']: r for r in csv.DictReader(open(f'{root}/visual_labels.csv'))} if os.path.exists(f'{root}/visual_labels.csv') else {}
out = []
for s in sel:
    m = s['md5hash']; d = dl.get(m, {}); notes = []
    row = dict(md5hash=m, file_path='', original_url=s['url'], source_site=s['source_site'], fitzpatrick_label=s['fitz_label'],
               url_subfolder=s['url_subfolder'], mapped_class=s['mapped_class'], group=s['group'], fitzpatrick_scale=s['fitzpatrick_scale'],
               download_status=d.get('status', 'not_attempted'), md5_match=d.get('md5_match', ''),
               phash_min_dist='', phash_match_train_file='', phash_variant='', visual_label='', visual_reason='', borderline='', notes='')
    if row['download_status'] != 'ok':
        notes.append('download failed: ' + d.get('http_info', ''))
    else:
        fp = d['file']
        if d.get('md5_match') == 'False': notes.append('md5 of downloaded file != CSV md5hash (file kept)')
        if m in dup:
            u = dup[m]
            row.update(phash_min_dist=f"full={u['phash_full_dist']}; crop-search={u['phash_crop_dist']}", phash_match_train_file=u['train_match'], phash_variant=u['decision'])
            if u['decision'] == 'likely_duplicate':
                new = f'hair_scalp/excluded/{s["mapped_class"]}/{os.path.basename(fp)}'
                os.makedirs(os.path.dirname(f'{root}/{new}'), exist_ok=True)
                if os.path.exists(f'{root}/{fp}'): shutil.move(f'{root}/{fp}', f'{root}/{new}')
                fp = new; row['group'] = 'excluded'
                notes.append(f'EXCLUDED: duplicate of training data ({u["reason"]}) -> {u["train_match"]}; originally {s["group"]}')
            elif u['decision'].startswith('possible'):
                notes.append(f'possible near-duplicate ({u["reason"]}) vs {u["train_match"]}; kept')
        if not os.path.exists(f'{root}/{fp}'):  # already moved in a previous run
            alt = f'hair_scalp/excluded/{s["mapped_class"]}/{os.path.basename(fp)}'
            if os.path.exists(f'{root}/{alt}'): fp = alt; row['group'] = 'excluded'
        row['file_path'] = fp
        if m in vis:
            row.update(visual_label=vis[m]['visual_label'], visual_reason=vis[m]['visual_reason'])
            if row['visual_label'] == 'scalp':
                import re as _re
                row['borderline'] = 'yes' if _re.search(r'hairline|retroauricular|borderline|face|temple', row['visual_reason']) else 'no'
            if row['group'] == 'confirmed' and row['visual_label'] in ('face', 'body', 'unclear'):
                notes.append(f"URL says scalp but image shows {row['visual_label']} ({row['visual_reason']}) - pending your decision")
    row['notes'] = '; '.join(notes); out.append(row)
with open(f'{root}/hair_scalp/manifest.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print('manifest rows', len(out))
