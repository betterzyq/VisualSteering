"""One action per policy. Train only on true transitions. Never use validation labels to predict."""
from collections import Counter
import numpy as np
from last31.cache import binary
from last31.metrics import count,bootstrap
from response.policy import partition
from . import load,require,digest,C,active

LOCAL = ['zoom_8','contrast_8','zoom_16','contrast_16']
RESIDUAL = ['residual_8','residual_16']
OUTPUT = ['crop','blend','logit']
KINDS = dict(main=LOCAL,margin=LOCAL,random=LOCAL,residual=RESIDUAL,output=OUTPUT)


class Pool:
    def __init__(self,root,group):
        file = root/(group+'.json')
        require(load(root/'audit.json')['groups'][group]['digest']==digest(file),'Group')
        rows = load(file)
        work = root/group
        self.receipt = load(work/'finished.json')
        require(digest(work/'index.json')==self.receipt['index'],'Receipt')
        files = load(work/'index.json')
        self.ids = np.array([r['sha'] for r in rows])
        self.y = np.array([1 if r['truth']=='yes' else -1 for r in rows])
        self.base = binary(np.array([r['token'] for r in rows]))
        self.m = np.array([r['margin'] for r in rows])
        self.fold = partition(self.ids)
        self.all = np.ones(len(rows),bool)
        self.cohort = np.array([r['cohort'] for r in rows])
        self.idx = np.array([i for i,r in enumerate(rows) if active(r)])
        self.interval = bootstrap(self.ids)
        self.X,self.change,self.act,self.meta = {},{},{},{}
        trials = []
        require(len(self.idx)==len(files),'Coverage')
        for i in self.idx:
            f = 'item-%04d.json'%i
            require(digest(work/f)==files[f],'Changed item')
            t = load(work/f)
            require(t['index']==i and t['base']['margin']==self.m[i] and
                    t['base']['token']==rows[i]['token'],'Base')
            trials.append(t)
        self.views = {}
        for region in ('local','random'):
            v = [t['views'][region] for t in trials]
            def expand(data):
                a = np.zeros(len(rows))
                a[self.idx] = data
                return a
            zoom = expand([u['zoom']['margin'] for u in v])
            erase = expand([u['erase']['margin'] for u in v])
            area = expand([u['box'][2] for u in v])
            self.views[region] = (zoom,erase)
            for typ in LOCAL+RESIDUAL+OUTPUT:
                key = region+'_'+typ
                a = [t['actions'][key] for t in trials]
                safe = expand([b['safe'] for b in a]).astype(bool)
                raw = expand(binary(np.array([b['token'] for b in a])))
                self.change[key] = safe&(raw!=self.base)
                self.act[key] = safe
                after = expand([b['margin'] for b in a])
                self.X[key] = np.column_stack((self.base,abs(self.m),zoom,erase,zoom-erase,
                       -self.base*zoom,-self.base*(zoom-erase),self.base*(self.m-after),area))
                self.meta[key] = dict(nonbinary=sum(b['token'] not in (3869,1939) for b in a),
                            ties=sum(b['tie'] for b in a),rounding=sum(b['status']!='ok' for b in a),
                            max_drift=max(b.get('drift',0.) for b in a),
                            kl_blocks=sum(b['kl']>C['kl'] for b in a),
                            mass_blocks=sum(b['abs_mass_change']>C['mass'] for b in a),
                            raw_changed=int((raw[self.idx]!=self.base[self.idx]).sum()),
                            median_kl=float(np.median([b['kl'] for b in a])))
        self.same_window = sum(t['views']['local']['box'][:2]==t['views']['random']['box'][:2]
                               for t in trials)

    def metric(self,flip,trigger=None):
        p = np.where(flip,-self.base,self.base)
        m = count(self.y,self.base,p,flip if trigger is None else trigger,flip,self.m==0)
        result = (p==self.y).astype(int)-(self.base==self.y).astype(int)
        m.update(moves=Counter(self.cohort[flip].tolist()),risk=m['hurt']/int(sum(self.base==self.y)),
                 net_interval=self.interval(result),fold_net=[int(result[self.fold==j].sum())
                                                             for j in range(C['folds'])])
        return m

    def fixed(self):
        return {k:dict(**self.metric(v,self.act[k]),diagnostics=self.meta[k])
                for k,v in self.change.items()}


def kernel_fit(X,y,typ,ridge):
    if len(y)<3:
        return lambda z:np.full(len(z),-1.)
    center,sd = X.mean(0),X.std(0)
    def norm(z):
        return np.clip((z-center)/np.where(sd<1e-8,1,sd),-3,3)
    A = norm(X)
    def kernel(z):
        B = norm(z)
        gram = B@A.T
        if typ=='linear':
            return gram
        return (1+gram)**2 / (1+(B*B).sum(1))[:,None] / (1+(A*A).sum(1))
    K = kernel(X)
    K.flat[::len(X)+1] += ridge
    u,v = np.linalg.solve(K,np.column_stack((y,np.ones(len(y))))).T
    bias = u.sum()/v.sum()
    return lambda z: bias+kernel(z)@(u-bias*v)


def rules(x):
    b = x[:,0]
    yield 'all', b!=0
    yield 'yes', b==1
    yield 'no', b==-1
    if x.shape[1]>2:
        for cut in [0,1,2,3]:
            yield 'zoom'+str(cut), x[:,5]>cut
            yield 'pair'+str(cut), (x[:,5]>cut)&(x[:,6]>0)


def design(pool,policy,region=None):
    key = (region or policy['region'])+'_'+policy['action']
    x = pool.X[key]
    return (x[:,:2] if policy['kind']=='margin' else x),pool.change[key]


def choose(pool,train,kind):
    region = 'random' if kind=='random' else 'local'
    reward = np.where(pool.y==pool.base,-1,1)
    allowance = int((train&(pool.base==pool.y)).sum()*C['risk'])
    best = (0,0,0,0)
    chosen = None
    for action in KINDS[kind]:
        spec = dict(kind=kind,region=region,action=action)
        X,change = design(pool,spec)
        valid = train&change
        def consider(mask,simple,**extra):
            nonlocal best,chosen
            r = reward[mask&valid]
            hurt = int((r<0).sum())
            ranking = (int(r.sum()),-hurt,simple,-int(action.endswith('16')))
            if hurt<=allowance and ranking[0]>0 and ranking>best:
                best,chosen = ranking,dict(**spec,**extra,train_net=ranking[0],train_hurt=hurt)
        for name,gate in rules(X):
            consider(gate,1,rule=name)
        for typ in ('linear','quadratic'):
            for ridge in C['ridge']:
                score = np.full(len(train),-1.)
                for f in np.unique(pool.fold[valid]):
                    hold = valid&(pool.fold==f)
                    fit = valid&~hold
                    predict = kernel_fit(X[fit],reward[fit],typ,ridge)
                    score[hold] = predict(X[hold])
                for cut in C['threshold']:
                    consider(score>cut,0,rule=typ,ridge=ridge,threshold=cut)
    return chosen


def apply(pool,train,other,policy,region=None):
    if policy is None:
        return np.zeros(len(other.base),bool)
    test,eligible = design(other,policy,region)
    rule = policy['rule']
    if rule not in ('linear','quadratic'):
        return eligible&dict(rules(test))[rule]
    x,change = design(pool,policy)
    ok = train&change
    reward = np.where(pool.y[ok]==pool.base[ok],-1.,1.)
    predict = kernel_fit(x[ok],reward,rule,policy['ridge'])
    return eligible&(predict(test)>policy['threshold'])


def evaluate(pool,other=None,lock=None):
    all_plans,answers = {},{}
    for kind in KINDS:
        test = pool if other is None else other
        flips = np.zeros(len(test.base),bool)
        control = flips.copy()
        plans = []
        for f in (range(C['folds']) if other is None else [None]):
            train = pool.fold!=f if other is None else pool.all
            val = ~train if other is None else other.all
            plan = choose(pool,train,kind) if other is None else lock[kind]
            plans.append(plan)
            flips[val] = apply(pool,train,test,plan)[val]
            if kind=='main':
                control[val] = apply(pool,train,test,plan,'random')[val]
        all_plans[kind] = plans
        answers[kind] = flips
        if kind=='main':
            answers['same_gate_random'] = control
    return summarize(test,answers,all_plans)


def summarize(pool,answers,plans):
    effects = np.where(pool.y==pool.base,-1,1)
    diff = {name:dict(different=int((answers['main']!=a).sum()),
                      **pool.interval(effects*(answers['main'].astype(int)-a.astype(int))))
            for name,a in answers.items() if name!='main'}
    return dict(receipt=pool.receipt,baseline=pool.metric(~pool.all),same_window=pool.same_window,
                fixed=pool.fixed(),policies={k:pool.metric(a) for k,a in answers.items()},
                plans=plans,main_minus=diff)
