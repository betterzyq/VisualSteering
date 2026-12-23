"""Compare targeting on exactly the same frozen word-start opportunities."""
from tokenbeam import require
from .risk import lexical,events,Predictor,penalty


def summarize(cases):
    def count(rows):
        return dict(n=len(rows),unsupported=sum(r[2] for r in rows),instances=sum(r[3] for r in rows),
                    images=len({r[4] for r in rows if r[2]}),
                    confirmed_pairs=len({(r[4],r[5]) for r in rows if r[2] and r[6]}))
    old = [r for r in cases if r[0]<-1]
    new = [r for r in cases if r[0]<3 and penalty(r[1])]
    same = sorted(cases,key=lambda r:-r[1])[:len(old)]
    return dict(all=count(cases),old=count(old),matched=count(same),risk=count(new),
                added=count([r for r in new if r[0]>=-1]),
                removed=count([r for r in old if not penalty(r[1])]))


def opportunities(prior,model,ev,ids,ref,parsed):
    vocab,context = lexical(prior)
    predict = Predictor(model['model'])
    cases = []
    require(len(ev)==len(ids)==len(ref)==len(parsed),'Diagnostic alignment')
    for i,(seq,v,r) in enumerate(zip(ids,ev,ref)):
        for t,c,pos,repeat in events(seq,vocab,context):
            label = model['labels'][str(c)]
            e = v[c]
            cases.append((e,predict.odds(t,c,e,pos,repeat),label not in r['union'],label in r['instances'],i,label,label in parsed[i]))
    return cases


def audit(prior,model,ev,ids,ref,parsed):
    return summarize(opportunities(prior,model,ev,ids,ref,parsed))
