"""Two pages of paired effects from the published aggregate files."""
from pathlib import Path
import sys
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def figure(title,subtitle,rows):
    fig,axes = plt.subplots(1,3,figsize=(13,6.1))
    fig.subplots_adjust(top=.77,bottom=.19,left=.215,right=.955,wspace=.28)
    fig.text(.036,.917,title,color='#132d45',weight='bold',size=18)
    fig.text(.036,.853,subtitle,color='#445974',size=11)
    span = max(abs(v) for _,data in rows for m in data for v in m['interval']['ci95'])
    lim = max(5,int((span+4)//5)*5)
    for j,(ax,name) in enumerate(zip(axes,['Calibration   /   600','Development   /   400','Previous extension   /   400'])):
        ax.spines[:].set_visible(False)
        ax.set_xlim(-lim-1,lim+1)
        ax.set_ylim(len(rows)-.5,-.5)
        ax.axvline(0,color='#acbace',lw=1)
        ax.set_xticks([-lim,-lim/2,0,lim/2,lim])
        ax.set_yticks([])
        ax.tick_params(length=0,colors='#60707c',labelsize=9)
        ax.set_title(name,weight='bold',color='#153453',fontsize=11,pad=13)
        for i,(label,items) in enumerate(rows):
            if i%2==0:
                ax.axhspan(i-.48,i+.48,facecolor='#f1f5fa',zorder=-2)
            if j==0:
                ax.text(-.04,i,label,transform=ax.get_yaxis_transform(),ha='right',va='center',size=10,color='#162e44')
            m = items[j]
            color = '#007b76' if m['net']>0 else '#ae412e' if m['net']<0 else '#596d82'
            ax.plot(m['interval']['ci95'],[i]*2,color=color,lw=1.6,marker='|',ms=6)
            ax.scatter([m['net']],[i],s=35,c=color,zorder=3)
            ax.text(1.03,i,f"{m['net']:+d}" if m['net'] else '0',transform=ax.get_yaxis_transform(),
                    ha='left',va='center',size=10,weight='bold',color=color)
    fig.text(.036,.083,'Net correct answers vs. unmodified LLaVA 1.5 7B. Intervals use 10,000 paired image-level bootstrap draws.',
             color='#405878',size=10)
    fig.text(.036,.039,'All images were used in earlier work. A zero with no visible interval may reflect complete abstention.',
             color='#405878',size=10)
    return fig


def plot(root,filename,preview=None):
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    groups = ['calibration','development','extension']
    reports = [read(g+'-report') for g in groups]
    dense = [read('supplement-lock')['oof']]+[read('supplement-review')[g] for g in groups[1:]]
    audit = [read('attribution')[g] for g in groups]
    rows = [(name,[r['metrics'][k] for r in source]) for source,k,name in [
        (reports,'risk','Conditional quadratic kernel'),(reports,'linear','Conditional linear fit'),
        (reports,'margin','Conditional margin kernel'),(reports,'simple','Simple sign rule'),
        (dense,'difference','Dense contrast kernel'),(dense,'margin','Dense margin kernel'),
        (audit,'random','Same gate, random tokens'),(audit,'direct','Same gate, direct flip')]]
    ablate = [(name,[r['fixed'][k] for r in reports]) for k,name in [
        ('top22','Rank 16, 22%'),('top44','Rank 16, 44%'),('full','Unprojected, 44%'),
        ('shuffle','Misaligned, 44%'),('random44','Random tokens, 44%'),
        ('add','Additive, 44%'),('top_reverse','Reverse, 44%')]]
    with PdfPages(filename) as pdf:
        for title,sub,table in [('When should a visual edit be accepted?',
                 'Calibration uses out-of-fold predictions. Both review groups use the locked rules.',rows),
                ('What changes the model decision?',
                 'Fixed visual edits after numerical and distribution checks, before learned risk selection.',ablate)]:
            fig = figure(title,sub,table)
            pdf.savefig(fig)
            if preview is not None:
                fig.savefig(preview/("gate.png" if table is rows else "fixed.png"),dpi=75)
            plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]),sys.argv[2])
