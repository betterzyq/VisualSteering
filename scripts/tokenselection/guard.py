"""Reject a newly penalized object's local replacement without stronger support."""
from tokencoverage.risk import RiskPolicy


def allowed(old,new,vocab,ev):
    target = vocab.get(new)
    return target is not None and target!=vocab[old] and ev[target]>max(0.,ev[vocab[old]])


class Protected(RiskPolicy):
    def permit(self,old,vocab,ev,weights,output):
        if weights[0]>=0 or old not in vocab or ev[vocab[old]] < -1:
            return True
        new = int(output.argmax())
        if new==old:
            return True
        self.stats['checked_replacements']+=1
        if allowed(old,new,vocab,ev):
            return True
        self.stats['unknown_target' if new not in vocab else 'weak_target']+=1
        return False
