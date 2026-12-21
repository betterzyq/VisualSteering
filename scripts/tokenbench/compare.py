"""Compare two sets of paired bootstrap intervals without pooling development data."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw(previous,current,out):
    names = ['base','hullu','revis31','revis']
    labels = ['Original','HulluEdit','REVIS L31','REVIS defaults']
    colors = ['#737D91','#007669']
    fig,axes = plt.subplots(2,3,figsize=(14,8.1))
    fig.subplots_adjust(left=.15,right=.973,top=.757,bottom=.134,hspace=.64,wspace=.23)
    fig.text(.027,.923,'Single-token steering on a fresh image panel',size=21,weight='bold',color='#19344C')
    fig.text(.027,.869,'Sphere minus each comparator, percentage points    /    95% paired bootstrap intervals    /    LLaVA-1.5-7B',
             size=12,color='#425C71')
    for row,horizon in enumerate(['full','equal']):
        fig.text(.026,[.79,.40][row],['Full captions','Matched prefixes'][row],
                 fontsize=12,weight='bold',color='#18374A')
        for j,(key,title) in enumerate([('chair_i','CHAIRi   ·   lower is better'),('chair_s','CHAIRs   ·   lower is better'),
                                          ('recall','Instance recall   ·   higher is better')]):
            ax = axes[row,j]
            ax.axvline(0,c='#3A4855',lw=1.1)
            for i,arm in enumerate(names):
                for rep,data in enumerate([previous,current]):
                    entry = data['paired'][horizon]['sphere_minus_'+arm][key]
                    lo,hi = [v*100 for v in entry['ci95']]
                    val = entry['delta']*100
                    y = i+[-.14,.14][rep]
                    ax.plot([lo,hi],[y,y],color=colors[rep],lw=1.9,solid_capstyle='round')
                    ax.plot(val,y,'o' if rep==0 else 'D',ms=6.5,color=colors[rep],mec='white',mew=.7,
                            label=['Development   (325)','Fresh training images   (120)'][rep] if i==0 else None)
            ax.set_ylim(3.57,-.57)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.set_title(title,size=11,weight='bold',pad=10,color='#19344C')
            ax.set_yticks(range(len(labels)),labels if j==0 else [])
            ax.tick_params(length=0,labelcolor='#415A72',labelsize=10,pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='x',color='#E4E9EF',lw=.8)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.974,.987),
               ncol=2,frameon=False,fontsize=10)
    fig.text(.027,.04,'Matched prefixes end at the shortest of five outputs per image. This diagnostic depends on the generated captions. Axis scales vary by panel.',
             color='#425C71',fontsize=10.5)
    fig.savefig(out/'replication.png',dpi=145)
    fig.savefig(out/'replication.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    a,b,out = map(Path,sys.argv[1:])
    draw(json.loads(a.read_text()),json.loads(b.read_text()),out)
