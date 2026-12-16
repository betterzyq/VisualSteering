"""Frozen CPU-only last-block calibration experiment."""
import json
from clk.fit import ROOT, C

CONFIG31 = ROOT/'configs/conditional-last-block.json'
F = json.loads(CONFIG31.read_text())
YES,NO = C['answer_ids']['yes'],C['answer_ids']['no']
