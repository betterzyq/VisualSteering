"""Freeze calibration choices before review. Never fit on the two review groups."""
from pathlib import Path
import sys
from . import C,load,save,stamp,require,digest
from .policy import Pool,evaluate,select,apply,KINDS


def positive(m):
    return m['net']>0 and m['risk']<=C['risk']


def calibrate(folder):
    sig = stamp()
    cal = Pool(folder,'calibration')
    report = evaluate(cal)
    report['signature'] = sig
    plans = {k:select(cal,cal.all,k) for k in KINDS}
    report['full_fit'] = {k:cal.metric(apply(cal,cal.all,cal,p)) for k,p in plans.items()}
    opportunity = max(report['fixed'][k]['fixed'] for k in ('top22','top44'))
    passed = positive(report['metrics']['risk']) or any(positive(m) for k,m in
            report['fixed'].items() if k.startswith(('top22','top44')))
    save(folder/'calibration-report.json',report)
    lock = dict(signature=sig,measurement=digest(folder/'calibration/finished.json'),
                report=digest(folder/'calibration-report.json'),plans=plans,opportunity=opportunity,
                advance=bool(passed and opportunity>=C['min_fix']))
    save(folder/'lock.json',lock)
    print(lock)


def review(folder):
    sig = stamp()
    lock = load(folder/'lock.json')
    require(lock['advance'] and digest(folder/'calibration-report.json')==lock['report'] and
            digest(folder/'calibration/finished.json')==lock['measurement'],'Lock')
    cal = Pool(folder,'calibration')
    for group in ('development','extension'):
        test = Pool(folder,group)
        require(not set(test.ids)&set(cal.ids) and
                test.receipt['signature']['lock']==digest(folder/'lock.json'),'Provenance')
        report = evaluate(cal,test,lock['plans'])
        report['signature'] = sig
        save(folder/(group+'-report.json'),report)
        print(group,report['metrics']['risk'])


if __name__=='__main__':
    {'calibration':calibrate,'review':review}[sys.argv[2]](Path(sys.argv[1]))
