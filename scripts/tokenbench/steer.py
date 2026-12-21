"""Current-token risk-set mass transport on the readout sphere."""
import numpy as np
import torch
from . import load, digest, require, SCORES

LEX = '59996a8df526e9844de600bc48680c89975665038ecd27883a7fb5e2110e3d50'


def nearest(h, A, b):
    # A q = b, ||q|| = ||h||. In null(A) keep the original direction.
    q,r = torch.linalg.qr(A.T,mode='reduced')
    y = torch.linalg.solve_triangular(r.T,b[:,None],upper=False).flatten()
    radius2 = h@h-y@y
    u = h-q@(q.T@h)
    if not (radius2>0 and u.norm()>1e-7):
        return None
    return q@y+u*(radius2.sqrt()/u.norm())


def transport(z):
    # One recipient, several donors. Keep relative donor odds and limit loss of the peak logit.
    total = z.logsumexp(0)
    weak = z[1:]
    lower = torch.maximum(z[0],z.max()-.12)
    share = torch.sigmoid(weak.max()-weak.logsumexp(0)+.25)
    new = torch.maximum(total+share.log(),lower)
    new = torch.minimum(new,total-1.e-4)
    rest = total+torch.log(-torch.expm1(new-total))
    return torch.cat((new[None],weak+rest-weak.logsumexp(0)))


def metrics(h,q,z,y,group):
    a,b = z.double().clone(),y.double().clone()
    eos = abs(a.softmax(0)[2]-b.softmax(0)[2])
    a[group],b[group] = -torch.inf,-torch.inf
    kl = (a.softmax(0)*(z.double()-y.double())).sum()-a.logsumexp(0)+b.logsumexp(0)
    radius = h.norm()
    top = y.topk(2)
    return dict(chord=float((h-q).norm()/radius),drift=float(abs(q.norm()/radius-1)),
                kl=float(kl),eos=float(eos),win=bool(y.argmax()==group[0] and top.values[0]>top.values[1]))


def acceptable(m):
    return m['win'] and m['drift']<=.0005 and m['chord']<=.12 and m['kl']<=.025 and m['eos']<=.002


def solve(head,h,z,group):
    x = h.float()
    ids = z.topk(64).indices.tolist()
    protected = [i for i in ids if i not in group and i!=2][:32]+[2]
    A = head.weight[group+protected].float()
    g = len(group)
    b = A@x
    b[:g] = transport(b[:g])
    # An outside rival close to the old winner can exceed the mass-balanced target.
    # Reject when the actual target is not unique after the FP16 cast.
    q = nearest(x,A,b)
    if q is None:
        return dict(status='infeasible')
    d = A[0]-A[1]
    alt = x+d*((z[group[1]]-z[group[0]]+.25)/(d@d))
    alt = alt*(x.norm()/alt.norm())
    vectors = torch.stack([q,alt]).to(h.dtype)
    after = head(vectors).float()
    results = [metrics(x,v.float(),z,y,group) for v,y in zip(vectors,after)]
    return dict(status='ok' if acceptable(results[0]) else 'guard',main=results[0],axis=results[1],
                emitted=int(after[0].argmax()))


def select(top,scores,seen,allow,article,vocab,ev,recovered):
    old = top[0]
    label = vocab.get(old)
    weak = {i for i in top if i in vocab and ev[vocab[i]] < -1}
    rescue = old not in weak
    if rescue and (label is not None or not article or recovered or old not in allow):
        return None
    options = []
    for i,s in zip(top[1:],scores[1:]):
        if i not in allow or i in weak or scores[0]-s>5:
            continue
        c = vocab.get(i)
        if c is not None and c==label:
            continue
        support = ev[c] if c is not None and c not in seen else -np.inf
        if rescue and (support<3 or scores[0]-s>.9):
            continue
        options.append((s+min(1.5,max(0.,support/2)),s,i))
    if not options:
        return None
    target = max(options)[2]
    return [target,old]+[i for i in top[1:] if i in weak],rescue


class Editor:
    def __init__(self,model,proc,old,out,name,sig,*,score_hash=SCORES,restore=True,suppress=True):
        require(name in ('sphere','selective','transfer') and digest(out/'lex.json')==LEX and digest(old/'scores.npy')==score_hash,'Inputs')
        sig.update(lex=LEX,scores=score_hash)
        self.restore = restore
        self.suppress = suppress
        self.reject = set()
        if name!='sphere':
            gate = out/'abstain.json'
            self.reject = set(load(gate)['ids'])
            require(self.reject=={553},'Abstention set')
            sig['abstention'] = digest(gate)
        self.head = model.lm_head
        self.vocab = {int(k):v['idx'] for k,v in load(out/'lex.json').items()}
        self.ev = np.load(old/'scores.npy')
        vocab = proc.tokenizer.get_vocab()
        self.allow = {i for k,i in vocab.items() if k.startswith('▁') and k[1:].isalpha()
                      and i not in proc.tokenizer.all_special_ids}
        self.articles = {i for k,i in vocab.items() if k.lower() in ('▁a','▁an','▁the')}
        self.stats = {}

    def start(self,rows,ids):
        self.values = self.ev[[r['idx'] for r in rows]]

    def step(self,h,z,choices,records,t):
        values,indices = z.float().topk(16)
        for j,(r,top,scores) in enumerate(zip(records,indices.tolist(),values.tolist())):
            tokens,events = r['ids'],r['events']
            if (tokens and tokens[-1]==2) or len(events)>=6 or top[0]!=choices[j] or scores[0]==scores[1]:
                continue
            if top[0] in self.reject:
                continue
            seen = {self.vocab[k] for k in tokens if k in self.vocab}
            proposal = select(top,scores,seen,self.allow,bool(tokens and tokens[-1] in self.articles),
                              self.vocab,self.values[j],not self.restore or any(e['rescue'] for e in events))
            if proposal is None:
                continue
            group,rescue = proposal
            if not self.suppress and not rescue:
                continue
            result = solve(self.head,h[j],z[j].float(),group)
            events.append(dict(result,t=t,rescue=rescue,group=group))
            if result['status']=='ok':
                choices[j] = result['emitted']
