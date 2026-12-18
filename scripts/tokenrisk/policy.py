"""Image-blocked conditional risk estimation using only actual safe first-token changes."""
from collections import Counter
import numpy as np
from last31.cache import binary
from last31.metrics import bootstrap,count
from localview.policy import kernel_fit
from . import C,YES,NO,active,load,digest,require

KINDS = ('risk','linear','margin','simple','bias')
STEPS = ('22','44')


def partition(ids):
    images,index = np.unique(ids,return_inverse=True)
    return np.random.default_rng(C['seed']).permutation(len(images))[index]%C['folds']


def array(rows,key):
    return np.array([r[key] for r in rows])


class Pool:
    def __init__(self,folder,group):
        f = folder/(group+'.json')
        require(load(folder/'audit.json')['groups'][group]['digest']==digest(f),'Split')
        rows = load(f)
        work = folder/('calibration' if group=='calibration' else 'review')
        self.receipt = load(work/'finished.json')
        require(digest(work/'files.json')==self.receipt['files'],'Manifest')
        files = load(work/'files.json')
        self.ids = array(rows,'sha')
        self.base = binary(array(rows,'token'))
        self.ties = array(rows,'tie')
        self.m = array(rows,'margin')
        self.y = np.where(array(rows,'truth')=='yes',1,-1)
        self.cohort = np.array([('T' if y==b else 'F')+('P' if b==1 else 'N')
                                for y,b in zip(self.y,self.base)])
        self.reward = np.where(self.y==self.base,-1,1)
        self.fold = partition(self.ids)
        self.interval = bootstrap(self.ids)
        self.all = np.ones(len(rows),bool)
        self.active = np.array(list(map(active,rows)))
        i = np.flatnonzero(self.active)
        ts = []
        for j in i:
            r = rows[j]
            key = '%s-%04d.json'%(group,r['index'])
            require(digest(work/key)==files[key],'Trial')
            t = load(work/key)
            require(t['index']==r['index'] and all(t['base'][k]==r[k] for k in t['base']),'Alignment')
            ts.append(t)
        def expand(data):
            v = np.zeros(len(rows))
            v[i] = data
            return v
        self.changes,self.safe,self.stats,self.feat = {},{},{},{}
        movement = {}
        for key in ts[0]['actions']:
            a = [t['actions'][key] for t in ts]
            raw = binary(array(a,'token'))
            mask = array(a,'safe')
            valid = ((array(a,'status')=='ok')&~array(a,'tie')&(raw!=0)&
                     (array(a,'kl')<=C['kl'])&(array(a,'abs_mass_change')<=C['mass']))
            require(np.array_equal(mask,valid),'Safety')
            self.safe[key] = expand(mask).astype(bool)
            self.changes[key] = expand(mask&(self.base[i]!=raw)).astype(bool)
            delta = (self.m[i]-array(a,'margin'))*self.base[i]
            movement[key] = expand(delta)
            self.stats[key] = dict(attempted=len(a),safe=int(mask.sum()),
                 raw_changed=int((raw!=self.base[i]).sum()),
                 raw_fixed=int(((self.base[i]!=self.y[i])&(raw==self.y[i])).sum()),
                 raw_hurt=int(((self.base[i]==self.y[i])&(raw!=self.y[i])).sum()),
                 kl_rejected=int((array(a,'kl')>C['kl']).sum()),
                 mass_rejected=int((array(a,'abs_mass_change')>C['mass']).sum()),
                 rounding=int((array(a,'status')!='ok').sum()),ties=int(array(a,'tie').sum()),
                 nonbinary=int((raw==0).sum()),max_drift=float(array(a,'drift').max()),
                 max_chord_error=float(array(a,'error').max()),median_kl=float(np.median(array(a,'kl'))),
                 median_abs_response=float(np.median(abs(delta))))
        self.geometry = dict(zero_checks=sum(t['zero'] for t in ts),
            active=len(i),overlap_mean=float(array(ts,'overlap').mean()))
        for reg in ('top','random'):
            v = [t['regions'][reg] for t in ts]
            keys = ['score','energy','retained','delta']
            self.geometry[reg] = {k:float(np.median(array(v,k))) for k in keys}
            self.feat[reg] = np.column_stack([self.base,abs(self.m)]+[expand(array(v,k)) for k in keys]+
                [movement[reg+k] for k in ('22','44','_reverse')])
            require(np.isfinite(self.feat[reg]).all(),'Features')

    def metric(self,flip):
        p = np.where(flip,-self.base,self.base)
        m = count(self.y,self.base,p,flip,flip,self.ties)
        m.pop('triggered')
        m.pop('written')
        effect = self.reward*flip
        m.update(moves=Counter(self.cohort[flip].tolist()),
                 risk=m['hurt']/int((self.base==self.y).sum()),interval=self.interval(effect),
                 fold_net=[int(effect[self.fold==j].sum()) for j in range(C['folds'])])
        return m

    def compare(self,a,b):
        return dict(different=int((a!=b).sum()),both=int((a&b).sum()),
                    **self.interval((a.astype(int)-b.astype(int))*self.reward))


def candidates(pool,plan,region='top'):
    if plan['kind']=='bias':
        move = pool.active&(abs(pool.m)<=plan['limit'])
    else:
        move = pool.changes[region+plan['step']]
    if plan.get('sign',0):
        move = move&(pool.base==plan['sign'])
    return move


def predict(train_pool,test_pool,fit,target,plan,region):
    z = np.full(len(test_pool.base),-1.)
    if not target.any():
        return z
    features = slice(2) if plan['kind']=='margin' else slice(None)
    typ = 'linear' if plan['kind']=='linear' else 'quadratic'
    pred = kernel_fit(train_pool.feat['top'][fit,features],train_pool.reward[fit],typ,plan['ridge'])
    z[target] = pred(test_pool.feat[region][target,features])
    return z


def select(pool,train,kind):
    best = (0,0)
    plan = None
    limit = int(C['risk']*int((train&(pool.reward<0)).sum()))
    def consider(mask,desc):
        nonlocal plan,best
        gain = pool.reward[train&mask]
        net,hurt = int(gain.sum()),int((gain<0).sum())
        if 0<net and hurt<=limit and (net,-hurt)>best:
            best,plan = (net,-hurt),desc
    steps = ([.0625,.125,.25,.5,1.,1.5] if kind=='bias' else STEPS)
    for step in steps:
        p = dict(kind=kind,**({'limit':step} if kind=='bias' else {'step':step}))
        if kind in ('simple','bias'):
            for sign in (0,1,-1):
                opt = dict(p,sign=sign)
                consider(candidates(pool,opt),opt)
        else:
            valid = train&candidates(pool,p)
            for ridge in C['ridge']:
                par = dict(p,ridge=ridge)
                scores = np.full(len(train),-1.)
                for fold in np.unique(pool.fold[valid]):
                    hold = valid&(pool.fold==fold)
                    scores[hold] = predict(pool,pool,valid&~hold,hold,par,'top')[hold]
                for tau in C['thresholds']:
                    consider(scores>tau,dict(par,threshold=tau))
    return plan


def apply(cal,train,test,plan,region='top'):
    if plan is None:
        return ~test.all
    target = candidates(test,plan,region)
    if plan['kind'] in ('simple','bias'):
        return target
    fit = train&candidates(cal,plan)
    score = predict(cal,test,fit,target,plan,region)
    return target&(score>plan['threshold'])


def evaluate(cal,other=None,locked=None):
    t = cal if other is None else other
    plans,actions = {},{}
    for kind in KINDS:
        selected = []
        use,random = ~t.all,~t.all
        for f in (range(C['folds']) if other is None else [None]):
            train = cal.fold!=f if other is None else cal.all
            val = ~train if other is None else t.all
            plan = select(cal,train,kind) if other is None else locked[kind]
            selected.append(plan)
            use[val] = apply(cal,train,t,plan)[val]
            if kind in ('risk','simple'):
                random[val] = apply(cal,train,t,plan,'random')[val]
        plans[kind] = selected
        actions[kind] = use
        if kind in ('risk','simple'):
            actions[kind+'_random'] = random
    fixed = dict(t.changes)
    for key in ('top22','top44','random22','random44'):
        for label,sign in [('yes',1),('no',-1)]:
            fixed[key+'_'+label] = fixed[key]&(t.base==sign)
    comparison = {'risk_minus_'+k:t.compare(actions['risk'],a) for k,a in actions.items() if k!='risk'}
    comparison['simple_minus_random'] = t.compare(actions['simple'],actions['simple_random'])
    for k in ('random44','full','shuffle','top_reverse','add','top22'):
        comparison['top44_minus_'+k] = t.compare(fixed['top44'],fixed[k])
    return dict(receipt=t.receipt,baseline=t.metric(~t.all),geometry=t.geometry,observed=t.stats,
                fixed={k:t.metric(a) for k,a in fixed.items()},plans=plans,
                metrics={k:t.metric(v) for k,v in actions.items()},comparisons=comparison)
