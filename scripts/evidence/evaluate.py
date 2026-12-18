"""Guarded first-token evaluation with matched image draws and frozen policies."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import numpy as np
from last31.cache import binary,readout as read_array,Head,read_head
from last31.metrics import count,bootstrap
from tokenrisk.policy import Pool
from . import C,GROUPS,YES,NO,paths,load,save,stamp,require,digest
from .barrier import measure


class Data:
    def __init__(self,prior,out,group,head):
        phase = out/('calibration' if group=='calibration' else 'review')
        file = phase/group
        self.receipt = load(phase/'finished.json')
        for name,sha in self.receipt['files'][group].items():
            require(digest(file/name)==sha,'File hash')
        self.old = old = Pool(prior,group)
        self.ids,self.truth = old.ids,old.y
        self.interval = bootstrap(self.ids)
        z = np.load(file/'z.npy',mmap_mode='r')
        h = np.load(file/'h.npy',mmap_mode='r')
        tokens,ties,m = [],[],[]
        for j in (0,1):
            t,gap,margin = read_array(z[:,j].astype(np.float32))
            tokens.append(binary(t))
            ties.append(gap==0)
            m.append(margin.astype(float))
        self.pad,self.warp = tokens
        self.ties,self.warp_ties = ties
        self.p,self.w = m
        self.c = old.m
        self.all = old.all
        self.valid = (self.pad*self.warp==-1)&~self.ties&~self.warp_ties
        self.details = measure(head,h,np.array(z,dtype=np.float32),np.stack(tokens,1),np.stack(ties,1))
        self.allowed = {}
        for k in ('arc','additive','middle'):
            self.allowed[k] = np.array([self.details.get(i,{}).get('actions',{}).get(k,{}).get('ok',False)
                                        for i in range(len(self.pad))])
        self.cases = load(file/'details.json')
        unique,index = np.unique(self.ids,return_inverse=True)
        self.fold = np.random.default_rng(C['seed']).permutation(len(unique))[index]%5

    def metric(self,ans,base=None,tie=None):
        if base is None:
            base = self.pad
        changed = base!=ans
        m = count(self.truth,base,ans,changed,changed,self.ties if tie is None else tie)
        m.pop('written')
        m.pop('triggered')
        groups = [('T' if v==b else 'F')+('P' if b==1 else 'N')
                  for v,b in zip(self.truth[changed],base[changed])]
        delta = (ans==self.truth).astype(int)-(base==self.truth)
        m.update(moves=Counter(groups),interval=self.interval(delta),
                 risk=m['hurt']/int((base==self.truth).sum()))
        return m

    def mask(self,plan):
        if plan is None:
            return ~self.all
        b = self.pad
        diff = -(self.w+plan['weight']*self.c)*b-plan['cost']*abs(self.p)
        ok = self.valid&(diff>plan['threshold'])
        if plan['agree']:
            ok &= (self.c*b<0)
        return ok

    def select(self,train):
        best,rule = (0,0),None
        ceiling = C['risk']*int(((self.pad==self.truth)&train).sum())
        for agree,wt,cost,tau in product([False,True],[0,.5,1],[.5,1,2],[0,.5,1]):
            p = dict(agree=agree,weight=wt,cost=cost,threshold=tau)
            act = self.mask(p)&train&self.allowed['arc']
            hurt = int((act&(self.truth==self.pad)).sum())
            net = int(act.sum())-2*hurt
            if net>0 and hurt<=ceiling and (net,-hurt)>best:
                best,rule = (net,-hurt),p
        return rule

    def old_tiles(self):
        result = {}
        for key in ['top44','random44']:
            orig = self.old.changes[key]
            verified = ~self.all
            for i in np.flatnonzero(orig):
                alt = self.cases[str(i)][key]
                verified[i] = alt['safe'] and alt['token']!=(YES if self.old.base[i]==1 else NO)
            result[key] = dict(first=self.old.metric(orig),both=self.old.metric(verified),
                               paired=self.old.compare(verified,orig))
        return result

    def report(self,plans):
        if len(plans)==1:
            selected = self.mask(plans[0])
        else:
            selected = ~self.all
            for f,p in enumerate(plans):
                selected |= (self.fold==f)&self.mask(p)
        ans = {'pad':self.pad,'warp':self.warp,'center':self.old.base}
        for key,total in [('average',self.p+self.w),('average3',self.p+self.w+self.c),
                          ('vote',self.pad+self.warp+self.old.base)]:
            ans[key] = np.where(self.valid&(total*self.pad<0),self.warp,self.pad)
        for k,m in self.allowed.items():
            ans[k] = np.where(selected&m,self.warp,self.pad)
        ans['direct'] = np.where(selected,self.warp,self.pad)
        ans['all_arc'] = np.where(self.allowed['arc'],self.warp,self.pad)
        stats = {}
        for k in self.allowed:
            a = [v['actions'][k] for i,v in self.details.items() if k in v['actions'] and selected[i]]
            accepted = [p for p in a if p['ok']]
            stats[k] = dict(proposed=len(a),accepted=len(accepted),
                            kl_fail=sum(bool(p['kl']>C['kl']) for p in a),max_drift=max((p['drift'] for p in accepted),default=None),
                            mean_chord=float(np.mean([p['chord'] for p in accepted])) if accepted else None,
                            mean_kl=float(np.mean([p['kl'] for p in accepted])) if accepted else None)
        diag = dict(disagree=int(self.valid.sum()),selected=int(selected.sum()),steps=stats,
            matched=sum(v['parity'] for v in self.details.values()),
            max_gap_error=max((v['gap_error'] for v in self.details.values()),default=None))
        ties = dict(warp=self.warp_ties,center=self.old.ties)
        return dict(visibility_controls={k:self.metric(ans[k],self.old.base,ties.get(k)) for k in ('pad','warp','arc')},
                    primary={k:self.metric(v,tie=ties.get(k)) for k,v in ans.items()},
                    comparisons={k:self.metric(ans['arc'],v) for k,v in ans.items() if k!='arc'},
                    tiling=self.old_tiles(),geometry=diag,plans=plans)


def run(root,prior,out,phase):
    sig = stamp()
    src,path = paths(root)
    model = load(src/'run.json')['signature']['model']
    head = Head(path/'model-00003-of-00003.safetensors',read_head(path,model))
    for group in (GROUPS[:1] if phase=='calibration' else GROUPS[1:]):
        d = Data(prior,out,group,head)
        if phase=='calibration':
            plan = d.select(d.all)
            plans = [d.select(d.fold!=f) for f in range(5)]
            proof = digest(out/'calibration/finished.json')
            if (out/'lock.json').exists():
                locked = load(out/'lock.json')
                require(locked['plan']==plan and locked['calibration']==proof,'Frozen policy mismatch')
            else:
                save(out/'lock.json',dict(plan=plan,signature=sig,calibration=proof))
        else:
            require(phase=='review' and d.receipt['signature']['lock']==digest(out/'lock.json'),'Lock')
            plans = [load(out/'lock.json')['plan']]
        report = d.report(plans)
        if phase=='calibration':
            report['in_sample'] = d.report([plan])['primary']['arc']
        report.update(signature=sig,receipt=d.receipt)
        save(out/(group+'-report.json'),report)
        save(out/(group+'-proposals.json'),d.details)
        print(group,report['primary']['arc'],report['geometry'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
