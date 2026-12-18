"""One interpolated state write per bracketed proposal, evaluated against paired controls."""
import sys
import time
import numpy as np
from PIL import Image
import torch
from llava_runtime import load_llava
from paired.run import capture,readout,suffix
from last31.metrics import disturbance
from response.measure import edit,passes
from response.space import unit,direction
from . import C,MODEL,GROUPS,ROOT,Path,paths,save,require,load,digest,stamp
from .measure import views,branch
from .policy import Pool

RULE = '82652a7c07c046be0ff965bfc51295e80febed91dc1b0672512e186f9a716c56'
LOCK = '440abc290730f43a0eaa9ae8828b9d780442b1fb706d833251bba8eeac9648ca'


def verify_lock(out):
    """Pin choices across runs, even though run metadata (timestamps, SHA) changes."""
    original = ROOT/'docs/local-contrast/lock.json'
    require(digest(original)==LOCK, 'Changed archived lock')
    actual,expected = load(out/'lock.json'),load(original)
    require(all(actual[k]==expected[k] for k in ('advance','config','plans')) and
            actual['calibration']==digest(out/'calibration-report.json'), 'Policy drift')
    return digest(out/'lock.json')


def estimate(m,m8,m16):
    if not m:
        return None
    left,fa = 0.,abs(m)
    for right,q in [(.08,m8),(.16,m16)]:
        fb = q if m>0 else -q
        if fb<0:
            return min(right,left+(right-left)*(fa+.0625)/(fa-fb))
        left,fa = right,fb
    return None


def screen(t,region):
    m = t['base']['margin']
    v = t['views'][region]
    z,e = v['zoom']['margin'],v['erase']['margin']
    vote = m*(z+m)<0
    agree = vote and m*(z-e)<0
    endpoints = [t['actions'][region+'_zoom_'+pct]['margin'] for pct in ('8','16')]
    return dict(vote=vote,agree=agree,c=estimate(m,*endpoints) if vote else None)


def refine(source,r,t,model,proc,mean,reserve):
    result = {k:screen(t,k) for k in ('local','random')}
    needs = [k for k,a in result.items() if a['c'] and (k=='local' or a['agree'])]
    if not needs:
        return result
    path = source/'images'/r['image']
    require(digest(path)==r['sha'],'Image fingerprint')
    with Image.open(path) as im:
        batch = proc(text=r['prompt'],images=im.convert('RGB'),return_tensors='pt',
                     padding=True).to(model.device)
    visual = (batch.input_ids[0]==model.config.image_token_index).nonzero().flatten()
    reserve('prefill')
    data,z = capture(model,batch,visual)
    require(readout(z)==t['base'],'Baseline drift')
    h = data['states'][0,-1]
    x = unit(h.float())
    g = direction(mean,x)
    for region in needs:
        v = t['views'][region]
        crop,_ = views(batch.pixel_values,v['box'])
        zoom,zc = branch(model,batch,crop,reserve)
        require(readout(zc)==v['zoom'],'Zoom drift')
        d = direction(zoom.float()-h.float(),x)
        c = result[region]['c']
        moves = dict(base=t['base'],actions={})
        edit(model,(data,z,None),moves,reserve,'secant',d,c*100,1,g)
        if region=='local' and result[region]['agree']:
            sign = -1 if t['base']['margin']>0 else 1
            edit(model,(data,z,None),moves,reserve,'shared',g,c*100,sign)
            new = (h.float()+c*h.float().norm()*d).to(h.dtype)
            reserve('tail')
            a = suffix(model,data,new)
            item = dict(status='ok',drift=abs(float(new.double().norm()/h.double().norm())-1),
                        chord=float((new.double()-h.double()).norm()/h.double().norm()),
                        **readout(a),**disturbance(z,a))
            item['safe'] = bool(passes(t['base'],item))
            moves['actions']['add'] = item
        result[region].update(moves['actions'])
    return result


def summarize(pool,trials,outcomes):
    names = ('fixed8','fixed16','first','adaptive','shared','add','no_erase','random',
             'blend','unguarded_vote')
    flips = {n:np.zeros_like(pool.all) for n in names}
    stats = {}
    for key in names:
        radius,drift,kl = [],[],[]
        tried = votes = ties = nonbinary = blocks = 0
        for i,t,o in zip(pool.idx,trials,outcomes):
            reg = 'random' if key=='random' else 'local'
            a = o[reg]
            if not a['vote' if key=='no_erase' else 'agree']:
                continue
            votes+=1
            if key in ('blend','unguarded_vote'):
                options = [t['actions']['local_blend']]
            elif key in ('fixed8','fixed16','first'):
                options = [t['actions']['local_zoom_'+p] for p in ('8','16')
                           if key=='first' or key=='fixed'+p]
            elif a['c'] is not None:
                options = [a[key if key in ('shared','add') else 'secant']]
            else:
                continue
            tried+=1
            for u in options:
                ties += int(u['tie'])
                nonbinary += int(u['token'] not in (3869,1939))
                blocks += int(not u['safe'])
                if (u['safe'] or key=='unguarded_vote') and u['token']!=t['base']['token']:
                    require(not u['tie'] and u['token'] in (3869,1939),'Non-strict move')
                    flips[key][i] = True
                    kl.append(u['kl'])
                    if 'chord' in u:
                        radius.append(u['chord'])
                        drift.append(u['drift'])
                    break
        stats[key] = dict(pool.metric(flips[key]),votes=votes,attempts=tried,
                          proposal_ties=ties,proposal_nonbinary=nonbinary,rejected_checks=blocks,
                          mean_chord=float(np.mean(radius)) if radius else None,
                          max_drift=max(drift,default=None),mean_kl=float(np.mean(kl)) if kl else None)
    reward = np.where(pool.y!=pool.base,1,-1)
    diffs = {}
    for name,v in flips.items():
        d = flips['adaptive'].astype(int)-v.astype(int)
        diffs[name] = dict(different=int((d!=0).sum()),**pool.interval(d*reward))
    return dict(metrics=stats,adaptive_minus=diffs)


@torch.inference_mode()
def run(root,previous,out):
    start = time.monotonic()
    sig = stamp()
    lock = verify_lock(out)
    require(digest(ROOT/'docs/local-contrast-refinement.md')==RULE
            and digest(previous/'A/mean.npy')==C['old_mean'],'Protocol')
    work = out/'refinement'
    work.mkdir()
    save(work/'started.json',sig)
    receipts = [load(out/group/'finished.json') for group in GROUPS]
    prior = sum(r['seconds'] for r in receipts)
    total = dict(receipts[-1]['used'])
    def elapsed():
        return time.monotonic()-start
    def reserve(kind):
        require(elapsed()+prior<C['max_seconds'] and total[kind]<C['max_'+kind],'Total budget')
        total[kind]+=1
    summary = dict(signature=sig,rule=RULE,lock=lock)
    try:
        source,model_path = paths(root)
        torch.manual_seed(C['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        model,proc = load_llava(model_path,MODEL['model'])
        mean = torch.from_numpy(np.load(previous/'A/mean.npy')).to(model.device)
        for group in GROUPS:
            pool = Pool(out,group)
            rows = load(out/(group+'.json'))
            trials = [load(out/group/('item-%04d.json'%i)) for i in pool.idx]
            results = [refine(source,rows[i],t,model,proc,mean,reserve) for i,t in zip(pool.idx,trials)]
            save(work/(group+'.json'),results)
            summary[group] = summarize(pool,trials,results)
            print(group,total,summary[group]['metrics']['adaptive'],flush=True)
        torch.cuda.synchronize()
        summary.update(used=total,seconds=elapsed(),total_seconds=prior+elapsed(),
                       peak_bytes=torch.cuda.max_memory_allocated())
        save(out/'refinement-report.json',summary)
    except Exception as e:
        save(work/'failure.json',dict(used=total,seconds=elapsed(),error=str(e)))
        raise


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
