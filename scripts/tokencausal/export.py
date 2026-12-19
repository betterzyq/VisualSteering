"""Export de-identified arm totals, paired intervals and receipts."""
from pathlib import Path
import csv
import sys
from . import require,load,save,digest,groups


KEYS = ('prepare','vision','screen','fit-report','review-report','fit-extra','review-extra',
        'boundaries','online','ambiguity')


def run(out,public):
    obj = {k:load(out/(k+'.json')) for k in KEYS}
    require(obj['review-report']['receipt']['signature']['lock']==digest(out/'fit-report.json'),'Frozen')
    require(obj['prepare']['rows']==digest(out/'rows.json') and
            obj['vision']['scores']==obj['screen']['scores']==digest(out/'scores.npy'),'Inputs')
    rows = load(out/'rows.json')
    dataset = {}
    for g in ('fit','review'):
        ref = obj[g+'-report']
        ab = obj[g+'-extra']
        subset = groups(rows,g)
        dataset[g] = dict(images=len(subset),components=len({r['component'] for r in subset}))
        require(ref['receipt']['counts']['ok']==obj['boundaries']['groups'][g]['n'] and
            ab['counts']['same_solver']==ab['receipt']['n'],'Replay status')
        require(ab['receipt']['signature']['original']==digest(out/g/'finished.json'),'Prior replay receipt')
        for arm,data in ref['scores'].items():
            require(data['images']==len(subset) and data['chair_i']==data['h']/data['mentions']
                    and data['recall']==data['true']/data['instances'],'Headline totals')
    obj['dataset'] = dataset
    require(obj['ambiguity']['review']['scores']['one']==obj['review-report']['scores']['activation']
            and obj['ambiguity']['live']['scores']['one']==obj['online']['scores']['one'],'Diagnostic base')
    public.mkdir(exist_ok=True)
    save(public/'aggregate.json',obj)
    data = {k:obj[k] for k in ['fit-report','review-report','fit-extra','review-extra','online']}
    data.update({'diagnostic-'+k:obj['ambiguity'][k] for k in ['review','live']})
    with (public/'arms.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,lineterminator='\n',fieldnames=['cohort','arm',*obj['online']['scores']['one']])
        writer.writeheader()
        for g,a in data.items():
            for k,m in a['scores'].items():
                writer.writerow(dict(cohort=g,arm=k,**m))
    with (public/'paired.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['cohort','contrast','metric','delta','lo95','hi95'])
        for g,a in data.items():
            for k,q in a['intervals'].items():
                for m,v in q.items():
                    w.writerow([g,k,m,v['delta'],*v['ci95']])
    print(dataset)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
