"""Two operating characteristics of the 500-image, three-beam experiment."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(folder):
    data = json.loads((folder/'diagnostic.json').read_text())['combined']
    navy = '#102e43'
    green = '#007667'
    muted = '#7a91aa'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'font.size':11})
    fig,axes = plt.subplots(1,2,figsize=(10.8,4.7))
    fig.subplots_adjust(left=.127,right=.953,top=.64,bottom=.24,wspace=.60)
    fig.text(.04,.89,'What changed after steering?',fontsize=19,fontweight='bold')
    fig.text(.04,.81,'LLaVA-1.5-7B   /   COCO val2014   /   500 images   /   HulluEdit native generation   /   DeCo CHAIR',
             color='#455e71',fontsize=10.5)
    for i,(key,title) in enumerate([('fixed','Hallucinations eliminated'),('introduced','New hallucinations')]):
        ax = axes[i]
        m = data[key]
        n = m['total']
        x = [m['tilt_only']+m['both'],m['other_only']+m['both']]
        ax.set_title(title,loc='left',fontweight='bold',pad=26,fontsize=13)
        ax.text(0,1.05,f'Of {n} initially '+('flagged' if not i else 'unflagged')+' captions',
                transform=ax.transAxes,color='#455e71',fontsize=10)
        ax.barh([1,0],x,height=.47,color=[green,muted])
        for y,val in zip([1,0],x):
            ax.text(val+1,y,f'{val}   ({100*val/n:.1f}%)',va='center',fontsize=10.5,fontweight='bold')
        ax.set_yticks([1,0],['Tilt','HulluEdit'])
        ax.set_xlim(0,56)
        ax.set_xticks([0,10,20,30,40])
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.7,color='#e2eaed')
        ax.tick_params(axis='both',length=0,pad=7,colors=navy)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(.04,.055,'Counts are images. A caption is flagged when it contains at least one unsupported object mention.',
             fontsize=10,color='#455e71')
    fig.savefig(folder/'corrections.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
