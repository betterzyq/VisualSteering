"""Aggregate saved endpoints without image data, weights, case IDs or per-row outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from clk.data import digest, require
from last31.cache import binary
from last31.metrics import count, bootstrap
from last31 import F, YES, NO
from . import C, read, save, signature
from .geometry import checks, ENDPOINTS


def stats(array):
    a = np.asarray(array, dtype=float)
    if not len(a):
        return None
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                min=float(a.min()), max=float(a.max()))


def signs(values):
    x = np.asarray(values)
    return dict(positive=int((x > 0).sum()), negative=int((x < 0).sum()),
                zero=int((x == 0).sum()), summary=stats(x))


def opportunity(right, truth, proposed):
    """Union over actions separately for initially correct and incorrect rows."""
    after = proposed == truth[:, None]
    return dict(fixable=int((~right & after.any(1)).sum()),
                at_risk=int((right & (~after).any(1)).sum()))


def aggregate(out):
    def get(name):
        return json.loads(read(out/(name+'.json')))

    audit, run, rows = get('audit'), get('finished'), get('selection')
    require(audit['selection'] == digest(out/'selection.json'), 'Selection digest')
    require(get('started') == run['signature'] and run['signature']['config'] ==
            audit['signature']['config'] == signature()['config'], 'Config')
    calls = [json.loads(s) for s in read(out/'calls.jsonl').splitlines()]
    require(Counter(x['kind'] for x in calls) == run['used'], 'Budget ledger')
    require(all(run['used'].get(k, 0) <= v for k, v in C['limit'].items()) and
            run['seconds'] < C['seconds'], 'Budget exceeded')
    n = len(rows)
    require(len(set(x['sha'] for x in rows)) == n == run['used']['base'] == 32, 'Rows')
    trials = [get(f'trial-{i:02d}') for i in range(n)]
    truth = np.array([1 if r['truth'] == 'yes' else -1 for r in rows])
    base = binary(np.array([r['token'] for r in rows]))
    correct = base == truth
    groups = np.array([r['cohort'] for r in rows])
    signed = np.array([t['base']['margin'] for t in trials])
    for i, t in enumerate(trials):
        require(i == t['slot'] and t['base']['token'] == rows[i]['token'], 'Baseline')
        require(t['check']['name'] == checks()[i//4][0], 'Check allocation')
        require(set(t['actions']) == set(ENDPOINTS), 'Directions')
    require(F['seed'] == C['seed'] and F['bootstrap'] == C['bootstrap'], 'Bootstrap config')
    interval = bootstrap(np.arange(n))
    arms, preds, changes = {}, {}, {}
    for k in ['base', *ENDPOINTS]:
        items = [t['base'] if k == 'base' else t['actions'][k] for t in trials]
        tokens = np.array([v['token'] for v in items])
        p = binary(tokens)
        changed = np.array([v.get('status') == 'ok' for v in items])
        ties = np.array([v['tie'] for v in items])
        arm = count(truth, base, p, np.full(n, k != 'base'), changed, ties)
        arm['eos'] = int((tokens == 2).sum())
        arm['net_ci95'] = interval((truth == p).astype(int)-correct)['ci95']
        arms[k] = arm
        if k == 'base':
            continue
        preds[k] = p
        delta = np.array([v['margin'] for v in items])-signed
        changes[k] = delta
        arm.update(statuses=dict(Counter(v['status'] for v in items)), yes_delta=signs(delta),
                   true_delta=signs(delta*truth), errors=signs((delta*truth)[~correct]),
                   groups={g:signs(delta[groups == g]) for g in sorted(set(groups))})
        for key in ('drift', 'angle', 'chord', 'kl', 'tv', 'abs_mass_change'):
            arm[key] = stats([v[key] for v in items if v['status'] == 'ok'])
    require(sum(v['written'] for v in arms.values()) == run['used']['endpoint'], 'Replay ledger')
    proposed = np.column_stack(list(preds.values()))
    oracle = opportunity(correct, truth, proposed)
    signals = {}
    for axis in ['semantic', 'focus']:
        keys = [axis+'+', axis+'-']
        answers = np.column_stack([preds[k] for k in keys])
        success = answers == truth[:, None]
        reward = success.astype(float) - (correct[:, None] & ~success)
        pair = np.column_stack([changes[k] for k in keys])
        odd = (pair[:, 0]-pair[:, 1])/2
        signals[axis] = dict(**opportunity(correct, truth, answers),
            margin_odd=signs(odd), margin_even=signs(pair.mean(1)),
            odd_on_yes=signs(odd[truth == 1]), odd_on_no=signs(odd[truth == -1]),
            g_nonzero=int(np.count_nonzero(reward[:, 0]-reward[:, 1])),
            q_nonzero=int(np.count_nonzero(reward.mean(1)-correct)))
    deltas = np.column_stack(list(changes.values()))
    gain = (deltas*truth[:, None])[~correct].max(1)
    deficit = np.abs(signed[~correct])
    checks_by_kind = {}
    for name, _, _ in checks():
        idx = [i for i, t in enumerate(trials) if t['check']['name'] == name]
        items = [trials[i]['check'] for i in idx]
        if name == 'zero':
            require(all(v['exact'] for v in items), 'Zero parity')
            checks_by_kind[name] = dict(exact=len(items))
        else:
            p = binary(np.array([v['token'] for v in items]))
            checks_by_kind[name] = dict(n=len(idx), written=sum(v['status']=='ok' for v in items),
                changed=int((p != base[idx]).sum()), ties=sum(v['tie'] for v in items),
                nonbinary=int((p == 0).sum()), fixed=int(((p == truth[idx]) & ~correct[idx]).sum()),
                hurt=int(((p != truth[idx]) & correct[idx]).sum()),
                yes_delta=signs([v['margin']-signed[j] for j,v in zip(idx,items)]))
    require(sum(v.get('written',v.get('exact',0)) for v in checks_by_kind.values()) ==
            run['used']['check'], 'Check ledger')
    return dict(audit=audit, run=run, arms=arms, axes=signals, checks=checks_by_kind,
                max_base_margin_error=float(max(abs(signed[i]-rows[i]['margin']) for i in range(n))),
                ranks=dict(Counter(t['features']['rank'] for t in trials)),
                endpoints=dict(**oracle, yes_margin=signs(deltas.ravel()), error_count=int((~correct).sum()),
                    correct_count=int(correct.sum()), initial_deficit=stats(deficit),
                    best_true_margin_gain=signs(gain), remaining_deficit=stats(deficit-gain),
                    fraction_closed=stats(gain/deficit),
                    max_angle_error=max(abs(v['angle']-v['target']) for t in trials
                                        for v in t['actions'].values() if 'angle' in v)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    result = aggregate(args.out)
    save(args.dest, result)
    print(json.dumps(result['endpoints'], indent=2))
