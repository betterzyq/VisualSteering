"""Create aggregate tables and a two-panel comparison without local model access."""
import csv
import json
from pathlib import Path
import sys

LABELS = {'base':'Original','hullu':'HulluEdit','revis':'REVIS defaults',
          'revis31':'REVIS L31','sphere':'Sphere','selective':'Selective',
          'transfer':'REVIS + selective'}


def tables(data,folder):
    with (folder/'arms.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        keys = sorted(data['arms']['full']['base'])
        writer.writerow(['horizon','method']+keys)
        for horizon,arms in data['arms'].items():
            for arm,m in arms.items():
                writer.writerow([horizon,arm]+[m[k] for k in keys])
    with (folder/'paired.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['horizon','comparison','metric','delta','ci025','ci975'])
        for horizon,pairs in data['paired'].items():
            for pair,metrics in pairs.items():
                for k,item in metrics.items():
                    writer.writerow([horizon,pair,k,item['delta'],*item['ci95']])


def draw(data,folder):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    import numpy as np
    colors = ['#566577','#B36426','#684A97','#967BBE','#007568','#128274','#098278']
    n = len(LABELS)
    plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig,ax = plt.subplots(1,4,figsize=(13.8,5.4))
    fig.subplots_adjust(left=.18,right=.975,top=.72,bottom=.17,wspace=.30)
    fig.text(.028,.91,'Object hallucination, recall and output length',weight='bold',fontsize=20,color='#172D46')
    fig.text(.028,.838,'LLaVA-1.5-7B    /    325 COCO train2014 development images    /    Greedy decoding, up to 128 tokens',
             color='#465366',fontsize=11)
    y = np.arange(n,dtype=float)
    y[5:] += .46
    for j,(key,title,limit) in enumerate([('chair_i','CHAIRi (%) ↓',18),('chair_s','CHAIRs (%) ↓',63),
                                           ('recall','Instance recall (%) ↑',103),('tokens','Mean tokens',143)]):
        a = ax[j]
        vals = [data['arms']['full'][name][key]*(1 if j==3 else 100) for name in LABELS]
        a.barh(y,vals,.49,color=colors)
        a.set_xlim(0,limit)
        a.set_ylim(y[-1]+.6,-.6)
        a.set_title(title,loc='left',pad=12,fontsize=11,fontweight='bold',color='#233A52')
        a.set_yticks(y,list(LABELS.values()) if j==0 else [])
        a.tick_params(axis='both',length=0,pad=7,labelcolor='#344861')
        a.set_xticks([])
        a.axhline(4.73,color='#D4DDE6',linewidth=1)
        for pos,val in zip(y,vals):
            a.text(val+limit*.026,pos,f'{val:.1f}' if j==3 else f'{val:.2f}',va='center',fontsize=10,color='#142C48')
        for s in a.spines.values():
            s.set_visible(False)
    fig.text(.028,.047,'Rows below the line are supplementary. REVIS L31 uses the paper layer and strength with the repository threshold.',
             fontsize=10,color='#465366')
    fig.savefig(folder/'comparison.png',dpi=170)
    fig.savefig(folder/'comparison.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    path,folder = map(Path,sys.argv[1:])
    data = json.loads(path.read_text())
    tables(data,folder)
    draw(data,folder)
