"""Paired visual action screening on archived calibration questions only."""
import json
from pathlib import Path
import subprocess

from clk.fit import ROOT
from clk.data import digest, require

CONFIG = ROOT / 'configs/paired-visual.json'
C = json.loads(CONFIG.read_text())
PROTOCOL = 'ec1882aa3e413cc3b6847771389ca4a7dd47920b'


def read(file):
    return file.read_text(encoding='utf8')


def save(file, value):
    with file.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def signature():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()

    require(not git('status', '--porcelain'), 'Dirty tree')
    git('diff', '--exit-code', PROTOCOL, 'HEAD', '--', str(CONFIG), 'docs/paired-visual-protocol.md')
    return dict(config=digest(CONFIG), protocol=PROTOCOL, commit=git('rev-parse', 'HEAD'))


def paths(root):
    return root/'outputs/visualsteering/stage2-coco-llava', root/'models/llava-1.5-7b-hf'
