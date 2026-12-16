"""Local counterfactual states from one image and the current question."""
from pathlib import Path
from paired import ROOT, C as MODEL, save, require, digest, signature, paths
from response import load

CONFIG = ROOT/'configs/local-contrast.json'
C = load(CONFIG)
require(digest(CONFIG)=='ffd42e2e4ec3b9b1dd1eb6dee8b1d0f2057ee158a0615c8970c3c19f395adbaa','Configuration')
GROUPS = ('calibration','development')


def stamp():
    return dict(signature(),protocol9='842e506d599e35bd793b9d87537715608f3aaf26',config9=digest(CONFIG))


def active(row):
    return 0 < abs(row['margin']) <= C['gap']
