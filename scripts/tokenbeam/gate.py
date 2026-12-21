"""Calculate the frozen two-arm pilot decision before extending the panel."""
from pathlib import Path
import sys
from . import save,load,require
from .score import evaluate,expand


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[1:4])
    arms = evaluate(root,stage,out,'pilot',names=('base','tilt'))['arms']
    decision = dict(arms=arms,expand=expand(arms))
    dest = out/'pilot/gate.json'
    if dest.exists():
        require(decision==load(dest),'Gate mismatch')
    else:
        save(dest,decision)
    print(decision['expand'])
    if not decision['expand']:
        raise SystemExit(2)
