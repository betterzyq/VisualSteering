"""Public figures, generated from group-level statistics only."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

INK = '#153142'
TEAL = '#007C77'
BLUE = '#4769A7'
OCHRE = '#BA5527'
GREY = '#657789'
LIGHT = '#DDE5EA'


def panel(title,sub,n):
    f = plt.figure(figsize=(12.0,7.3),facecolor='white')
    f.text(.07,.93,'VISUAL STEERING     /     LLaVA 1.5 7B     /     COCO TRAIN 2014',color=TEAL,size=10,weight='bold')
    f.text(.93,.93,'0%d   /   02'%n,ha='right',color=GREY,size=10)
    f.text(.07,.85,title,size=21,weight='bold',color=INK)
    f.text(.07,.8,sub,size=11,color=GREY)
    return f


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=7,labelsize=10,colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=LIGHT,lw=.85)


def export(obj,pdf):
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    with PdfPages(pdf) as doc:
        f = panel('Which corrections hold up on reserved images?',
            'First-token accuracy gain over the padded baseline. Intervals resample whole images, retaining both questions.',1)
        a = f.add_axes([.22,.25,.38,.435])
        b = f.add_axes([.69,.25,.235,.435])
        a.set_title('Net accuracy change (pp)',loc='left',size=12,pad=17,color=INK,weight='bold')
        b.set_title('Fixes and harms (counts)',loc='left',size=12,pad=17,color=INK,weight='bold')
        scores = obj['prospective']['scores']
        names = [('shield','Protected update'),('region','Region threshold'),('fusion','Simple fusion'),
                 ('blend','Mean evidence'),('region_only','Vision only'),('center','Center crop')]
        y = np.arange(len(names))[::-1]
        for j,(k,name) in zip(y,names):
            s = scores[k]
            gain = s['net']*100/s['n']
            lo,hi = np.array(s['net_interval']['ci95'])*100/s['n']
            color = TEAL if k=='shield' else BLUE
            a.plot([lo,hi],[j,j],lw=2,color=color)
            a.scatter(gain,j,s=50,c=color,zorder=3)
            a.text(hi+.13,j,'%+.2f'%gain,va='center',fontsize=9,color=INK)
            for sign,key,c in [(1,'fixed',TEAL),(-1,'hurt',OCHRE)]:
                v = s[key]*sign
                b.barh(j,v,height=.43,color=c)
                b.text(v+sign*1.5,j,str(abs(v)),ha='left' if sign==1 else 'right',va='center',size=9,color=c)
        for ax in (a,b):
            style(ax)
            ax.axvline(0,color=INK,lw=.85)
            ax.set_ylim(-.55,len(names)-.45)
        a.set_yticks(y,[name for k,name in names])
        a.set_xlim(right=a.get_xlim()[1]+.9)
        b.margins(x=.2)
        b.set_yticks([])
        b.text(.03,-.17,'Harmed',transform=b.transAxes,color=OCHRE,weight='bold',size=10)
        b.text(.77,-.17,'Fixed',transform=b.transAxes,color=TEAL,weight='bold',size=10)
        s = scores['shield']
        f.text(.07,.105,'800 reserved training images   /   1,600 questions   /   10,000 paired draws   /   supervised evidence for 80 categories',
               color=INK,size=10)
        f.text(.07,.055,'Baseline %.2f%%     Protected %.2f%%     Harm among originally correct answers %.2f%%     Same-source development data only.'%
            (scores['pad']['accuracy']*100,s['accuracy']*100,s['risk']*100),color=GREY,size=10)
        doc.savefig(f)
        f.savefig(pdf.with_suffix('.png'),dpi=105)
        plt.close(f)
        summary = obj['review']['costs']
        f = panel('What changes when the answer is held fixed?',
            'Matched edits across both historical groups and the reserved images. Shorter bars indicate less disturbance.',2)
        names = [('axis','Answer axis'),('random64','64 random words'),('top8','Top 8 words'),('shield','Top 64 words'),
                 ('pair','Pair constraint'),('pair64','Pair + top 64')]
        for j,(k,scale,title) in enumerate([('kl',1e3,'Conditional KL × 10³'),('mass',1e6,'Mass drift × 10⁶'),('chord',100,'Relative step (%)')]):
            ax = f.add_axes([.21+j*.25,.255,.2,.43])
            vals = [summary['controls'][key][k]*scale for key,name in names]
            style(ax)
            ax.set_title(title,loc='left',color=INK,size=11,weight='bold',pad=17)
            ax.barh(y,vals,height=.48,color=[TEAL if t in ('shield','pair64') else BLUE for t,n in names])
            ax.set_xlim(0,max(vals)*1.39)
            for v,h in zip(vals,y):
                ax.text(v+.035*max(vals),h,'%.3g'%v,color=INK,size=9,va='center')
            ax.set_yticks(y,([name for t,name in names] if not j else ['']*len(names)))
        f.text(.07,.135,'Matched edits %d     |     Mean original non-answer probability %.4f%%     |     Top 64 reduced KL on %d edits vs the answer axis.'%
            (summary['n'],100*summary['other_mass'],summary['lower_kl']),color=INK,size=10)
        f.text(.07,.085,'KL is computed after removing Yes and No and renormalizing. Mass drift measures the absolute change in their complement.',size=10,color=GREY)
        f.text(.07,.045,'These measures test numerical preservation. They do not establish better generation quality or a benefit over direct logit editing.',size=10,color=GREY)
        doc.savefig(f)
        f.savefig(pdf.with_name(pdf.stem+'-cost.png'),dpi=105)
        plt.close(f)


if __name__=='__main__':
    export(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
