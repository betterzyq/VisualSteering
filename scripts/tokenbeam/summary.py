"""Publish only aggregate results and a paired uncertainty plot."""
from pathlib import Path
import csv
import sys
from . import load,ARMS,AUX

LABELS = dict(base='LLaVA-1.5',revis='REVIS default',revis31='REVIS L31',hullu='HulluEdit',
              sphere='Sphere',tilt='Evidence tilt',direct='Score control',no_context='No context',
              no_boost='No boost',no_penalty='No penalty',shift_image='Shift image')
METRICS = ('chair_i','chair_s','recall')


def plot(remaining,combined,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    names = ['base','hullu','revis','revis31','sphere','direct']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#12314a',
                        'axes.titleweight':'bold','xtick.color':'#445568','ytick.color':'#12314a'})
    fig,axes = plt.subplots(1,3,figsize=(12,5.05),sharey=True)
    fig.subplots_adjust(top=.72,bottom=.19,left=.16,right=.975,wspace=.16)
    titles = ['CHAIRi   /   lower better','CHAIRs   /   lower better','Instance recall   /   higher better']
    for ax,key,title in zip(axes,METRICS,titles):
        ax.set_title(title,fontsize=12,pad=14)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e1e8ed',lw=.7)
        ax.axvline(0,color='#738597',lw=1.2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for i,name in enumerate(names):
            for source,offset,color,legend in ((remaining,.12,'#00776e','Remaining 400'),
                                               (combined,-.12,'#a34b1c','All 500')):
                obj = source['paired']['tilt_minus_'+name][key]
                lo,hi = [v*100 for v in obj['ci95']]
                x = obj['delta']*100
                ax.plot([lo,hi],[-i+offset]*2,'-',lw=2,color=color)
                ax.plot(x,-i+offset,'o',color=color,ms=5,label=legend if i==0 else None)
        ax.set_yticks([-i for i in range(len(names))], [LABELS[k] for k in names])
        ax.set_ylim(-len(names)+.45,.55)
        ax.tick_params(length=0,pad=7)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(.032,.92,'Evidence tilt minus each comparator',fontsize=17,fontweight='bold')
    fig.text(.032,.85,'COCO val2014   /   LLaVA-1.5-7B   /   3 beams   /   64 tokens',color='#445568')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='upper right',
               bbox_to_anchor=(.98,.975),frameon=False)
    fig.text(.032,.045,'Percentage points with 95% paired bootstrap intervals. All 500 include the 100-image pilot. The two panels overlap.',
             color='#445568',fontsize=10)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def export(out,dest):
    dest.mkdir(exist_ok=True,parents=True)
    reports = {phase:load(out/phase/'results.json') for phase in ['pilot','remaining','combined']}
    checks = load(out/'combined/deco.json')
    components = load(out/'pilot/components.json')
    with (dest/'metrics.csv').open('w',newline='') as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(['panel','n','arm','CHAIRi_pct','CHAIRs_pct','instance_recall_pct','tokens',
                    'BLEU4_pct','DeCo_CHAIRi_pct','DeCo_CHAIRs_pct','DeCo_union_recall_pct'])
        for phase,rep in [*reports.items(),('components',components)]:
            for arm in ARMS if phase!='components' else ('base','tilt')+AUX:
                a = rep['arms'][arm]
                extra = ['']*3
                if phase!='components':
                    rows = load(out/'pilot/deco.json') if phase=='pilot' else checks
                    b = rows[phase]['arms'][arm]
                    extra = [round(b[m]*100,5) for m in ('CHAIRi','CHAIRs','Recall')]
                w.writerow([phase,rep['n'],arm,*[round(a[k]*100,5) for k in METRICS],round(a['tokens'],5),
                            round(a['bleu4']*100,5),*extra])
    with (dest/'paired.csv').open('w',newline='') as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(['panel','comparison','metric','delta_pp','low_pp','high_pp'])
        for phase,rep in [*reports.items(),('components',components)]:
            for name,d in rep['paired'].items():
                for key in METRICS:
                    row = d[key]
                    w.writerow([phase,name,key,*[round(x*100,5) for x in [row['delta'],*row['ci95']]]])
    plot(reports['remaining'],reports['combined'],dest/'paired.png')


if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
