"""Separate freeze and development scoring commands. No tuning uses development outcomes."""
from pathlib import Path
import sys
import numpy as np
from . import C,load,save,stamp,require,digest
from .policy import Pool, KINDS, LOCAL, evaluate, choose, apply


def useful(m):
    return m['net']>0 and m['risk']<=C['risk']


def calibrate(root):
    sig = stamp()
    cal = Pool(root,'calibration')
    fixed = cal.fixed()
    eligible = [fixed['local_'+k] for k in LOCAL]
    screen = max(a['fixed'] for a in eligible)>=C['min_fixed']
    report = dict(signature=sig,fixed=fixed,baseline=cal.metric(~cal.all),screen=screen)
    plans = {}
    advance = False
    if screen:
        report.update(evaluate(cal))
        plans = {kind:choose(cal,cal.all,kind) for kind in KINDS}
        advance = bool(plans['main'] and (useful(report['policies']['main']) or any(map(useful,eligible))))
        report['full_fit_in_sample'] = {k:cal.metric(apply(cal,cal.all,cal,plan)) for k,plan in plans.items()}
    save(root/'calibration-report.json',report)
    lock = dict(signature=sig,config=sig['config9'],plans=plans,advance=advance,
                calibration=digest(root/'calibration-report.json'))
    save(root/'lock.json',lock)
    print(lock)


def score(root):
    lock = load(root/'lock.json')
    sig = stamp()
    require(lock['advance'] and lock['config']==sig['config9'] and
            lock['calibration']==digest(root/'calibration-report.json'),'Lock')
    cal = Pool(root,'calibration')
    dev = Pool(root,'development')
    require(dev.receipt['signature']['lock']==digest(root/'lock.json') and
            not set(cal.ids)&set(dev.ids),'Changed lock or shared images')
    report = evaluate(cal,dev,lock['plans'])
    report['signature'] = sig
    report['lock'] = digest(root/'lock.json')
    save(root/'development-report.json',report)
    print(report['policies']['main'])


if __name__=='__main__':
    {'calibrate':calibrate,'score':score}[sys.argv[2]](Path(sys.argv[1]))
