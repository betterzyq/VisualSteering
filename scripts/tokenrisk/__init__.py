"""Full-context visual interventions before the first language block."""
from paired import ROOT,save,paths,require,digest,signature,C as MODEL
from response import load
from last31 import YES,NO

SPEC = ROOT/'configs/token-risk.json'
require(digest(SPEC)=='4cf0b53199bd48509dc1056b02ac08e03e1b11edda05fa992eb3c27d1900d6b0','Changed protocol')
C = load(SPEC)
GROUPS = ('calibration','development','extension')


def stamp():
    return dict(signature(),protocol10='1b23a05b33dfd6eade37da2ddeee9ec1ff9ab451',config10=digest(SPEC))


def active(r):
    return r['token'] in (YES,NO) and not r['tie'] and 0<abs(r['margin'])<=C['gap']
