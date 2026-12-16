"""One prefill per question. Replay a pristine full-sequence suffix for each action."""
import argparse
from contextlib import ExitStack
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import transformers

from clk.data import require, digest
from last31 import YES, NO
from last31.metrics import disturbance
from llava_runtime import load_llava
from . import C, paths, read, save, signature
from .audit import object_ids
from .geometry import axes, checks, rotate, ENDPOINTS, ANGLE


class Budget:
    def __init__(self, out):
        self.start = time.monotonic()
        self.used = Counter()
        self.out = out

    def elapsed(self):
        return time.monotonic() - self.start

    def reserve(self, kind):
        require(self.elapsed() < C['seconds'] and self.used[kind] < C['limit'][kind], 'Budget')
        self.used[kind] += 1
        with (self.out/'calls.jsonl').open('a') as f:
            print(json.dumps(dict(kind=kind, number=self.used[kind], at=self.elapsed())), file=f)


def capture(model, batch, visual):
    language = model.model.language_model
    block = language.layers[C['layer']]
    data = {}

    def values(module, args, output):
        data['v'] = output[0, visual].clone()

    def attention(module, args, output):
        data['a'] = output[1][0, :, -1, :].index_select(1, visual).clone()

    def hidden(module, args, kwargs, output):
        data['states'] = output[0].clone()
        data['kwargs'] = {k: kwargs[k] for k in (
            'attention_mask', 'position_ids', 'cache_position', 'position_embeddings')}

    with ExitStack() as stack:
        stack.callback(block.self_attn.v_proj.register_forward_hook(values).remove)
        stack.callback(block.self_attn.register_forward_hook(attention).remove)
        stack.callback(block.register_forward_hook(hidden, with_kwargs=True).remove)
        z = model(**batch, use_cache=True, logits_to_keep=1).logits[0, -1]
    return data, z.float().cpu().numpy()


def suffix(model, data, last):
    language = model.model.language_model
    x = data['states'].clone()
    x[0, -1] = last
    for block in language.layers[C['layer']+1:]:
        x = block(x, **data['kwargs'], use_cache=False, past_key_value=None)[0]
    return model.lm_head(language.norm(x)[:, -1:])[0, -1].float().cpu().numpy()


def readout(z):
    require(z.shape == (32064,) and np.isfinite(z).all(), 'Vocabulary')
    return dict(token=int(z.argmax()), tie=bool((z == z.max()).sum() > 1),
                margin=float(z[YES]-z[NO]))


def trial(source, row, index, processor, model, budget):
    path = source/'images'/row['image']
    require(digest(path) == row['sha'], 'Image changed')
    require(object_ids(processor, row['text'], row['prompt']) == row['ids'], 'Tokens changed')
    with Image.open(path) as image:
        batch = processor(text=row['prompt'], images=image.convert('RGB'), padding=True,
                          return_tensors='pt').to(model.device)
    ids = batch.input_ids[0]
    visual = (ids == model.config.image_token_index).nonzero().flatten()
    require(len(ids) == row['length'] and len(visual) == 576 and ids[-1].item() == 29901,
            'Image alignment')
    budget.reserve('base')
    data, z = capture(model, batch, visual)
    base = readout(z)
    require(base['token'] == row['token'], 'Historical first-token mismatch')
    h = data['states'][0, -1]
    language = model.model.language_model
    a = data['a']
    require(a.shape == (32, 576) and data['v'].shape == (576, 4096), 'Head sizes')
    v = data['v'].view(len(visual), a.size(0), -1).transpose(0, 1)
    normed = language.norm(data['states'][0, visual])
    scores = (normed.float() @ model.lm_head.weight[row['ids']].float().T).mean(1)
    projection = language.layers[C['layer']].self_attn.o_proj.weight
    basis, stats = axes(h, a, v, scores, projection)
    result = dict(slot=index, base=base, features=stats, actions={})
    check_name, coords, angle = checks()[index//4]
    if check_name == 'zero':
        budget.reserve('check')
        zero = suffix(model, data, h)
        require(np.array_equal(zero, z), 'Zero replay changed logits')
        result['check'] = dict(name=check_name, exact=True)
    actions = [(k, c, ANGLE) for k, c in ENDPOINTS.items()]
    if coords is not None:
        actions.append((check_name, coords, angle))
    for name, w, target in actions:
        last, meta = rotate(h, basis, w, target)
        is_check = name == check_name
        if meta['status'] == 'ok':
            budget.reserve('check' if is_check else 'endpoint')
            modified = suffix(model, data, last)
        else:
            modified = z
        item = dict(name=name, **meta, **readout(modified), **disturbance(z, modified))
        if is_check:
            result['check'] = item
        else:
            result['actions'][name] = item
    return result


@torch.inference_mode()
def run(root, out):
    source, model_path = paths(root)
    audit = json.loads(read(out/'audit.json'))
    sig = signature()
    require(audit['signature']['config'] == sig['config'] and
            audit['selection'] == digest(out/'selection.json'), 'Audit provenance')
    rows = json.loads(read(out/'selection.json'))
    require(len(rows) == len(set(r['sha'] for r in rows)) == C['limit']['base'], 'Image count')
    save(out/'started.json', sig)
    budget = Budget(out)
    try:
        torch.manual_seed(C['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model, processor = load_llava(model_path, C['model'])
        require(len(model.model.language_model.layers) == 32 and
                model.config.text_config._attn_implementation == 'eager' and
                model.dtype == torch.float16, 'Unexpected model runtime')
        print('Loaded', torch.cuda.get_device_name(), flush=True)
        for i, row in enumerate(rows):
            info = trial(source, row, i, processor, model, budget)
            save(out/f'trial-{i:02d}.json', info)
            print(i+1, dict(budget.used), round(budget.elapsed(), 2), flush=True)
        torch.cuda.synchronize()
        require(budget.elapsed() < C['seconds'], 'Wall limit')
        save(out/'finished.json', dict(signature=sig, used=budget.used, seconds=budget.elapsed(),
             gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated(),
             torch=torch.__version__, transformers=transformers.__version__))
    except Exception as e:
        save(out/'failure.json', dict(used=budget.used, seconds=budget.elapsed(), error=str(e)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
