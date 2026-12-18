"""Paired net changes and outcome counts from deidentified JSON files."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def page(root,extension):
    ref = json.loads((root/'refinement-report.json').read_text())
    dev = json.loads((root/'development-report.json').read_text())
    r = ref['development']['metrics']
    if extension:
        r = json.loads((root/'extension-report.json').read_text())['metrics']
    rows = [('Locked policy',r['main'] if extension else dev['policies']['main']),
            ('Same gate, random area',r['random_main'] if extension else dev['policies']['same_gate_random']),
            ('Adaptive step',r['adaptive']),('Random area',r['random']),
            ('Fixed 8%',r['fixed8']),('Fixed 16%',r['fixed16']),
            ('No erasure check',r['no_erase']),('Shared answer axis',r['shared']),
            ('Additive edit',r['add']),('Logit mixture',r['blend'])]
    plt.rcParams.update({'font.size':10,'text.color':'#172941','axes.labelcolor':'#233652',
                         'xtick.color':'#506076','pdf.fonttype':42})
    fig,(a,b) = plt.subplots(1,2,figsize=(10.8,5.9),gridspec_kw={'width_ratios':[1,1.14]})
    fig.subplots_adjust(top=.79,bottom=.16,left=.22,right=.96,wspace=.14)
    fig.text(.048,.927,'Local visual re-checks on remaining calibration images' if extension else 'Local visual re-checks on historical development images',
             fontsize=17,weight='bold')
    fig.text(.048,.872,'LLaVA 1.5 7B    /    200 images    /    400 questions    /    First-token accuracy',
             color='#4c657b',fontsize=11)
    for ax in (a,b):
        ax.set_yticks([])
        ax.set_ylim(len(rows)-.5,-.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.axvline(0,c='#9baab7',lw=1)
        ax.axhline(1.5,c='#d5dde4',lw=1)
        ax.axhspan(1.55,2.45,color='#eff6fc',zorder=-2)
    a.set_title('Harmed                  Corrected',fontsize=11,weight='bold',pad=11)
    b.set_title('Net change and 95% interval',fontsize=11,weight='bold',pad=11)
    scale=14
    b.set_xlim(-12,16)
    b.set_xticks([-10,-5,0,5,10,15])
    a.set_xlim(-scale,scale)
    a.set_xticks([])
    for i,(name,m) in enumerate(rows):
        a.text(-scale-0.6,i,name,va='center',ha='right',weight='bold' if i in (0,2) else 'normal')
        for w,c in [(-m['hurt'],'#bf5a3c'),(m['fixed'],'#007a6e')]:
            a.barh(i,w,color=c,height=.42)
            if w:
                a.text(w+(.4 if w>0 else -.4),i,str(abs(w)),va='center',ha='left' if w>0 else 'right',color=c)
        low,high=m['net_interval']['ci95']
        b.plot([low,high],[i,i],lw=1.8,color='#597690',marker='|',ms=6)
        b.scatter(m['net'],i,s=38,color='#203d60',zorder=3)
        b.text(1.015,i,f"{m['net']:+d}",va='center',transform=b.get_yaxis_transform(),weight='bold')
    b.set_xlabel('Questions',labelpad=7)
    fig.text(.048,.045,'Paired bootstrap over images with 10,000 draws. The lower eight rows are supplemental comparisons.',
             fontsize=9,color='#53667c')
    return fig


def plot(root,out):
    with PdfPages(out) as doc:
        for extension in (False,True):
            fig = page(root,extension)
            doc.savefig(fig)
            plt.close(fig)

if __name__=='__main__':
    plot(Path(sys.argv[1]),sys.argv[2])
