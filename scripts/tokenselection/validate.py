"""Run only the train-selected Tilt through the native control path."""
from functools import partial
from pathlib import Path
import sys
import yaml
from tokennative.prepare import check,digest,dump,load,setup,verify
from tokennative.control import run,verify_panel

REPORT = '8df244a0fea31a128e4bb51aa40fec198fac07639a44c88c8a7f8d59fffe7a8d'
SETUP = '8d6c8a22c4c79e5b358aa70bd208398713d7b1f7cc21c8a236ef948ff75a96b7'


def prepare(root,repo,prior,old,work):
    new = work/'val'
    check(digest(old/'setup.json')==SETUP and digest(old/'report.json')==REPORT,'Native records')
    verify_panel(prior,old)
    setup(root,prior,new,repo)
    check(dict(load(new/'setup.json'),paths=load(old/'setup.json')['paths'])==load(old/'setup.json'),
          'Native code, model, config or panel differs')
    cfg = yaml.safe_load((old/'paths.yaml').read_text())
    cfg.update(coco_root=str(new/'DATA'),output_dir=str(new))
    check(cfg==yaml.safe_load((new/'paths.yaml').read_text()),'Different decoding')
    (new/'scoring').mkdir()
    for name in ['annotations','chair.pkl','receipt.json']:
        (new/'scoring'/name).symlink_to(old/'scoring'/name)
    for arm,alias in [('base','base'),('hullu','hullu'),('tilt','fixed')]:
        for suffix in ['.jsonl']+([] if arm=='hullu' else ['.steps.jsonl','.done.json']):
            (new/(alias+suffix)).symlink_to(old/(arm+suffix))
        for suffix in ['.json','.repeat.json','.done.json']:
            (new/'scoring'/(alias+suffix)).symlink_to(old/'scoring'/(arm+suffix))
    print('Matched all 500 images, model signatures and settings.')


def validate(repo,prior,work):
    from tokenbeam import stamp
    from .guard import Protected,RiskPolicy
    from .panel import RISK
    verify(repo)
    check(digest(work/'risk.json')==RISK,'Frozen risk')
    choice = load(work/'choice.json')
    kind = choice['selected']
    cls = {'protected':Protected,'risk':RiskPolicy}[kind]
    new = work/'val'
    lock = dict(method=kind,choice=digest(work/'choice.json'),risk=RISK,
                config=digest(new/'paths.yaml'),signature=stamp())
    record = new/'locked.json'
    if record.exists():
        check(load(record)==lock,'Lock mismatch')
    else:
        dump(record,lock)
    print('Frozen',kind,flush=True)
    run(repo,prior,new,'tilt',500,policy_factory=partial(cls,risk_file=work/'risk.json'))
    for sig in load(new/'tilt.done.json')['signatures'].values():
        check(sig['risk']==RISK,'Applied risk file')


if __name__=='__main__':
    root,repo,prior,old,work = map(Path,sys.argv[1:6])
    if sys.argv[6]=='prepare':
        prepare(root,repo,prior,old,work)
    else:
        validate(repo,prior,work)
