"""Output-sensitive visual edits. Only the historical calibration partition is used."""
import json
from pathlib import Path
from paired import CONFIG as PRIOR, C as OLD, ROOT, digest, require, save, read, signature

SPEC = ROOT/'configs/visual-response.json'
CFG = json.loads(read(SPEC))
FROZEN = 'a9ee2c36ba7457da7f0f588159200059edb67d5a2aac1f211f321222e8846f9c'
require(digest(SPEC) == FROZEN and digest(PRIOR) == CFG['old_config'], 'Changed protocol')


def load(file):
    return json.loads(read(file))


def stamp():
    return dict(signature(), protocol8='fea10adbe8d565e5ac982d67000b105a1ffbb694', config8=FROZEN)
