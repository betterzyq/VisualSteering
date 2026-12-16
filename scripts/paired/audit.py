"""CPU inventory, prompt token alignment and deterministic image-disjoint sampling."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from transformers import AutoProcessor

from clk.data import require, digest
from last31.cache import load_calibration, binary
from llava_runtime import user_prompt
from . import C, paths, read, save, signature


def object_ids(processor, text, prompt):
    phrase = re.fullmatch(r'Is there a (.+) in the image\?', text)
    require(phrase and prompt == user_prompt(processor, text+' Please answer yes or no.', True),
            'Prompt template')
    start = prompt.index(text) + phrase.start(1)
    end = start + len(phrase[1])
    tokens = processor.tokenizer(prompt, return_offsets_mapping=True)
    ids = [v for v, (lo, hi) in zip(tokens.input_ids, tokens.offset_mapping)
           if hi > start and lo < end]
    require(ids and processor.tokenizer.decode(ids).strip() == phrase[1], 'Object offsets')
    return ids


def sample(d, margins):
    rng = np.random.default_rng(C['seed'])
    selected = {name: [] for name in ('FP', 'FN', 'TP', 'TN')}
    errors = {g: iter(rng.permutation(np.flatnonzero(d.group(g) & (margins != 0))).tolist())
              for g in ('FP', 'FN')}
    used = set()
    for _ in range(C['per_group']):
        for g, pool in errors.items():
            i = next((k for k in pool if d.ids[k] not in used), None)
            require(i is not None, 'No disjoint error')
            selected[g].append(i)
            used.add(d.ids[i])
    pairs = []
    for n in range(C['per_group']):
        for g in ('TP', 'TN'):
            i = selected['F'+g[1]][n]
            pool = [int(k) for k in np.flatnonzero(d.group(g) & (margins != 0))
                    if d.ids[k] not in used]
            require(pool, 'No disjoint control')

            def key(k):
                return (d.q[k] != d.q[i], abs(abs(margins[k])-abs(margins[i])), k)

            j = min(pool, key=key)
            selected[g].append(j)
            used.add(d.ids[j])
            pairs.append((bool(d.q[i] == d.q[j]), float(key(j)[1])))
    return [i for row in zip(*selected.values()) for i in row], pairs


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    source, model = paths(root)
    sig = signature()
    scores = source/'calibration-scores.jsonl'
    require(digest(scores) == C['scores'] and
            digest(source/'manifests/calibration.jsonl') == C['manifest'], 'Calibration files')
    d, states, margins, tokens, head, log = load_calibration(source, model)
    require(log['model']['revision'] == C['revision'], 'Revision')
    require(np.array_equal(binary(tokens), d.pred), 'Cached first answer')
    chosen, pairs = sample(d, margins)
    require(len(set(d.ids[chosen])) == C['limit']['base'], 'Repeated image')
    logits = head.vocab(states[chosen])
    require(np.array_equal(logits.argmax(1), tokens[chosen]), 'CPU full head')
    rows = [json.loads(line) for line in read(scores).splitlines()]
    inventory = json.loads(read(source/'images.json'))
    processor = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    vocab = {r['text']: object_ids(processor, r['text'], r['prompt']) for r in rows}
    samples = []
    for i in chosen:
        row = rows[i]
        sha = inventory[row['image']]['sha256']
        require(sha == digest(source/'images'/row['image']), 'Image contents')
        samples.append(dict(index=i, sha=sha, image=row['image'], prompt=row['prompt'],
                            text=row['text'], ids=vocab[row['text']], length=row['input_tokens'],
                            cohort=row['cohort'], truth=row['label'], token=int(tokens[i]),
                            margin=float(margins[i])))
    require(len({r['sha'] for r in samples}) == len(samples), 'Duplicate hash')
    save(out/'selection.json', samples)
    summary = dict(signature=sig, manifest=C['manifest'], scores=C['scores'],
                   selection=digest(out/'selection.json'), revision=C['revision'],
                   images=len(set(d.ids)), questions=len(rows), phrasings=len(vocab),
                   same_question_pairs=sum(v[0] for v in pairs),
                   median_margin_gap=float(np.median([v[1] for v in pairs])),
                   prompt_token_counts=dict(Counter(len(r['ids']) for r in samples)),
                   selected=dict(Counter(r['cohort'] for r in samples)), unique_hashes=len(samples),
                   ties=int(sum(margins == 0)), counts=dict(Counter(r['cohort'] for r in rows)),
                   cpu_full_head_agreement=len(chosen), verified_shards=log['verified_shards'])
    save(out/'audit.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
