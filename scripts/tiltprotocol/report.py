"""Check the shared native CHAIR protocol and pair every method on identical images."""
import csv
import json
from pathlib import Path
import sys
import yaml
from tokennative.analyze import analyze, passes
from tokennative.control import verify_panel
from tokennative.prepare import check, digest, dump, load, verify
from tokenselection.report import verify_runs
from .native import Revis, REFERENCE, SETUP

ARMS = ('base','fixed','hullu','revis','tilt')
PAIRS = [('tilt',ref) for ref in ARMS[:-1]] + [(a,'base') for a in ('fixed','hullu','revis')]
PANELS = ('combined','pilot','remaining')
PROMPT = '26e5ff6b643cc0d8db72264074a7b7a010031e1873090ca17eadd1c2305e436e'


def shared_config(val, selected):
    setup = load(val/'setup.json')
    ref = load(selected/'val/setup.json')
    check(digest(selected/'val/setup.json')==SETUP and dict(setup,paths=ref['paths'])==ref,
          'Frozen settings')
    check(setup['paths']==digest(val/'paths.yaml'),'Config digest')
    cfg = yaml.safe_load((val/'paths.yaml').read_text())
    prior = yaml.safe_load((selected/'val/paths.yaml').read_text())
    prior.update(coco_root=str(val/'DATA'),output_dir=str(val))
    check(cfg==prior,'Settings mismatch')
    for name,sha in setup['weights'].items():
        check(digest(Path(cfg['model_name'])/name)==sha,'Model or tokenizer digest')
    return {k:cfg[k] for k in ['split','sampling','num_samples','seed','precision','num_beams',
                               'max_new_tokens','temperature']}


def verify_trace(steps, n=500):
    check([s['index'] for s in steps]==list(range(n)),'Native order')
    check(all(s['prompt']==PROMPT and s['prefill']==625 and
              1<=s['tokens']<=s['hook_calls']<=64 for s in steps),'REVIS traces')
    return sum(s['hook_calls'] for s in steps)


def attest(val, revis):
    lock = load(val/'revis.lock.json')
    check(lock['method']==Revis(revis).settings and lock['setup']==digest(val/'setup.json'),
          'Adapter or generation settings')
    traces = []
    for stem,n in [('smoke_revis',2),('revis',500)]:
        done = load(val/(stem+'.done.json'))
        captions = val/(stem+'.jsonl')
        log = val/(stem+'.steps.jsonl')
        check(done['images']==n and done['arm']=='revis' and done['captions']==digest(captions)
              and done['steps']==digest(log) and done['signatures']==dict(revis=lock['method']),
              'Generation receipt')
        steps = [json.loads(line) for line in log.read_text().splitlines()]
        calls = verify_trace(steps,n)
        traces.append([captions.read_text().splitlines()[:2],
                       [dict(s,seconds=None) for s in steps[:2]]])
    check(traces[0]==traces[1],'Smoke and main decode differ')
    return dict(lock,hook_calls=calls,images=500,smoke_matches=True)


def evaluate(root, repo, prior, old, selected, out):
    verify(repo)
    check(digest(selected/'report.json')==REFERENCE,'Archived selection')
    verify_runs(selected,old)
    val = out/'val'
    config = shared_config(val,selected)
    for name,(_,row) in verify_panel(prior,val).items():
        check(digest(val/'DATA'/name)==row['sha'],'Image bytes')
    author = attest(val,root/'visualsteering-upstream/Revis')
    report = analyze(prior,val,arms=ARMS,pairs=PAIRS)
    reference = load(selected/'report.json')
    check(report['scorer']==reference['scorer'],'Scoring code and cache')
    for arm,receipt in reference['runs'].items():
        check(report['runs'][arm]==receipt,'Prior generation and evaluation')
    for name in PANELS:
        panel = report[name]
        for arm,score in reference[name]['arms'].items():
            check(panel['arms'][arm]==score,'Prior metrics changed')
        panel['wins_all_three_vs'] = {a:passes(panel['arms']['tilt'],panel['arms'][a])
                                       for a in ('hullu','revis')}
        del panel['passes']
    report.update(revis=author,config=config,prompt_sha256=PROMPT,tilt=reference['lock'],
                  protocol='Tilt v1',bootstrap=dict(unit='image',seed=1219,draws=10000))
    return report


def table(report,stream):
    writer = csv.writer(stream,lineterminator='\n')
    writer.writerow(['panel','arm','n','CHAIRi_pct','CHAIRs_pct','DeCo_union_recall_pct',
                     'instance_recall_pct','mean_words','false_mentions','mentions','bad_images',
                     'fixed_vs_base','introduced_vs_base','changed_vs_base'])
    for name in PANELS:
        panel = report[name]
        for arm in ARMS:
            score = panel['arms'][arm]
            diff = panel['turnover'].get(arm+'_minus_base',{})
            writer.writerow([name,arm,panel['n'],*[round(100*score[k],6) for k in
                             ('CHAIRi','CHAIRs','Recall','instance_recall')],round(score['mean_words'],3),
                             score['false_mentions'],score['mentions'],score['bad'],
                             *[diff.get(k,0) for k in ('fixed','introduced','changed')]])


if __name__=='__main__':
    import io
    root,repo,prior,old,selected,out = map(Path,sys.argv[1:7])
    result = evaluate(root,repo,prior,old,selected,out)
    text = io.StringIO()
    table(result,text)
    if sys.argv[7]=='score':
        dump(out/'report.json',result)
        with (out/'metrics.csv').open('x') as f:
            f.write(text.getvalue())
    elif sys.argv[7]=='check':
        check(result==load(out/'report.json') and text.getvalue()==(out/'metrics.csv').read_text(),'Recompute')
    else:
        raise ValueError('Expected score or check')
    print(text.getvalue())
