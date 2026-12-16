"""Check archived outcomes. Exclude all questions of every screening image."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from transformers import AutoProcessor
from last31.cache import binary, load_calibration
from paired import paths
from paired.audit import object_ids
from . import CFG, OLD, digest, require, load, save, stamp


def prepare(root, previous, out):
    out.mkdir(parents=True, exist_ok=False)
    sig = stamp()
    source, model = paths(root)
    require(digest(previous/'aggregate.json') == CFG['old_aggregate'] and
            digest(previous/'selection.json') == CFG['selection'], 'Wrong prior run')
    pilot = load(previous/'selection.json')
    old = [load(previous/f'trial-{i:02d}.json') for i in range(32)]
    biased = sum(t['actions']['focus+']['margin'] > t['actions']['focus-']['margin'] for t in old)
    require(biased == 31 and all(a['token'] == p['token'] for t,p in zip(old,pilot)
            for a in t['actions'].values()), 'Prior response audit')
    require(digest(source/'calibration-scores.jsonl') == OLD['scores'], 'Scores')
    d, h, margin, tokens, head, log = load_calibration(source, model)
    require(np.array_equal(binary(tokens), d.pred) and log['model']['revision'] == OLD['revision'],
            'Base responses')
    rows = [json.loads(line) for line in (source/'calibration-scores.jsonl').read_text().splitlines()]
    inv = load(source/'images.json')
    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    seen = set()
    data = []
    for i,row in enumerate(rows):
        sha = inv[row['image']]['sha256']
        if sha not in seen:
            require(sha == digest(source/'images'/row['image']), 'Image hash')
            seen.add(sha)
        data.append(dict(index=i, sha=sha, image=row['image'], prompt=row['prompt'], text=row['text'],
                         ids=object_ids(proc, row['text'], row['prompt']), length=row['input_tokens'],
                         cohort=row['cohort'], truth=row['label'], token=int(tokens[i]), margin=float(margin[i])))
    require([data[p['index']] for p in pilot] == pilot, 'Pilot differs')
    blocked = {p['sha'] for p in pilot}
    rest = [p for p in data if p['sha'] not in blocked]
    require(len(seen)==300 and len(blocked)==32 and len(rest)==536 and
            set(Counter(p['sha'] for p in rest).values()) == {2}, 'Unexpected split')
    save(out/'split.json', dict(A=pilot,B=rest))
    save(out/'prior.json', old)
    audit = dict(signature=sig, split=digest(out/'split.json'), prior=digest(out/'prior.json'),
                 selection=CFG['selection'], prior_bias=biased, verified_shards=log['verified_shards'],
                 A=len(pilot), B=len(rest), A_images=32, B_images=268, image_overlap=0,
                 B_counts=dict(Counter(r['cohort'] for r in rest)))
    save(out/'audit.json', audit)
    print(audit)


if __name__ == '__main__':
    prepare(*map(Path,sys.argv[1:]))
