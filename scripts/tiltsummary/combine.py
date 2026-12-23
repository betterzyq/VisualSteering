"""Align two protocols by names and units without treating them as one ranking."""
from pathlib import Path
import csv
import sys
from tokennative.prepare import check,load,digest
from .revis import validate,OLD,FINAL,RISK,SCORES


def summarize(a,b,prior):
    for key in ('base','revis'):
        check(b['arms'][key]==prior['arms'][key] and b['runs'][key]==prior['runs'][key],
              'Archive drift')
    rows = []
    for protocol,arms in [('HulluEdit',('base','fixed','hullu','tilt')),
                          ('REVIS',('base','fixed','revis','tilt'))]:
        for key in arms:
            if protocol=='HulluEdit':
                v = a['combined']['arms'][key]
                rows.append([protocol,500,key,v['false_mentions'],v['mentions'],v['bad'],
                             100*v['CHAIRi'],100*v['CHAIRs'],100*v['Recall'],100*v['instance_recall'],
                             v['mean_words'],'DeCo words'])
            else:
                v = prior['arms']['tilt'] if key=='fixed' else b['arms'][key]
                rows.append([protocol,100,key,v['h'],v['mentions'],v['bad_images'],
                             100*v['chair_i'],100*v['chair_s'],None,100*v['recall'],v['tokens'],'HF tokens'])
    return rows


def run(old,final,out):
    a = validate(old,final)
    b = load(out/'revis/summary.json')
    prior = load(old/'revis/summary.json')
    lock = load(out/'lock.json')
    check((lock['risk'],lock['old'],lock['native'],lock['scores'])==(RISK,OLD,FINAL,SCORES),'Run lock')
    check(load(out/'applied.json')['risk']==RISK,'Selected risk')
    check(b['n']==100 and b['panel']==prior['panel'] and b['source']==prior['source'],'Same protocol')
    check(load(out/'revis/length.json')['revis_minus_base']==load(old/'revis/length.json')['revis_minus_base'],
          'Prefix verification')
    with (out/'comparison.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['protocol','images','arm','false_mentions','mentions','bad_images','CHAIRi_pct','CHAIRs_pct',
                    'DeCo_union_recall_pct','instance_recall_pct','mean_length','length_unit'])
        for row in summarize(a,b,prior):
            w.writerow([round(x,6) if isinstance(x,float) else x for x in row])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
