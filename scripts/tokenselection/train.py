from pathlib import Path
import sys
from tokenbeam import digest,require
from tokencoverage.run import run
from .guard import Protected
from .panel import SIZE,RISK


if __name__=='__main__':
    root,prior,out = map(Path,sys.argv[1:])
    require(digest(out/'risk.json')==RISK,'Frozen calibration')
    run(root,prior,out/'train','train',['base','risk','protected'],size=SIZE,resume=True,custom={'protected':Protected})
