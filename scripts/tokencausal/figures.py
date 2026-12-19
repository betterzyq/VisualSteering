"""Produce the public report figures from de-identified totals."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

INK = '#133447'
BLUE = '#4168AA'
TEAL = '#007C71'
BROWN = '#B25B32'
MUTED = '#5B7281'


def page(title,sub,number):
    f = plt.figure(figsize=(12.2,7.6),facecolor='white')
    f.text(.063,.93,'VISUAL STEERING    /    SINGLE-TOKEN ACTIVATION CONTROL',color=TEAL,size=11,weight='bold')
    f.text(.936,.93,'0%d  /  02'%number,ha='right',size=11,color=MUTED)
    f.text(.063,.845,title,size=22,weight='bold',color=INK)
    f.text(.063,.79,sub,color=MUTED,size=11)
    return f


def style(ax):
    ax.tick_params(length=0,pad=6,labelsize=10,colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.8,color='#DFE6EA')
    ax.spines[:].set_visible(False)


def export(obj,path):
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    with PdfPages(path) as book:
        f = page('How much did hallucination rates change?',
                 'Paired differences in percentage points. The same 325 development images were used for all comparisons below.',1)
        rows = [('review-report','activation_minus_clean','One edit vs baseline'),
                ('review-report','activation_minus_token','One edit vs same token'),
                ('review-extra','protected_minus_free','Protected vs unprotected'),
                ('review-extra','protected_minus_direct','Protected vs direct'),
                ('online','one_minus_base','Online, one vs baseline'),
                ('online','three_minus_base','Online, three vs baseline')]
        y = np.arange(len(rows))[::-1]
        for i,(key,name) in enumerate([('chair_i','CHAIRi   /   lower is better'),('recall','Class recall   /   higher is better')]):
            ax = f.add_axes([.26+.365*i,.255,.30,.425])
            style(ax)
            ax.axvline(0,color=INK,lw=1)
            ax.set_title(name,loc='left',color=INK,size=12,weight='bold',pad=17)
            points = []
            for yp,(g,k,_) in zip(y,rows):
                r = obj[g]['intervals'][k][key]
                val = r['delta']*100
                l,h = np.array(r['ci95'])*100
                points.extend([l,h])
                col = TEAL if g=='review-report' else (BLUE if g=='review-extra' else BROWN)
                ax.plot([l,h],[yp,yp],lw=2,color=col,solid_capstyle='round')
                ax.scatter(val,yp,color=col,s=38,zorder=3)
                ax.text(val,yp+.255,'%+.2f'%val,ha='center',va='center',size=9,color=col)
            ax.set_yticks(y,[r[2] for r in rows] if not i else ['']*len(rows))
            ax.set_ylim(-.58,len(rows)-.25)
            pad = max(.14,np.ptp(points)*.09)
            ax.set_xlim(min(points)-pad,max(points)+pad)
        f.text(.063,.155,'Intervals use 10,000 paired resamples of image clusters. A bar crossing zero leaves the direction uncertain.',color=INK,size=10.5)
        f.text(.063,.105,'The first two rows share a replayed prefix. The next two use a four-way replay. Online runs start from the image and prompt.',size=10,color=MUTED)
        f.text(.063,.06,'Only the current position in decoder block 18 is editable. The online extension allows up to three separate checks.',size=10,color=MUTED)
        book.savefig(f)
        f.savefig(path.with_suffix('.png'),dpi=105)
        plt.close(f)
        f = page('What did the protection constraint buy?',
                 'Four-way replay on the same 325 images. All branches share the prefix preceding the first flagged prediction.',2)
        a = obj['review-extra']
        colors = [MUTED,BROWN,BLUE,TEAL]
        arms = ['clean','direct','free','protected']
        labels = ['Unedited','Direct token','Unprotected','Protected']
        yy = np.arange(4)[::-1]
        for i,(title,values) in enumerate([
            ('Tokens changed',[0]+[a['changes'][k]['actual_changes'] for k in arms[1:]]),
            ('Unsupported mentions',[a['scores'][k]['h'] for k in arms]),
            ('True class hits*',[a['scores'][k]['true'] for k in arms])]):
            ax = f.add_axes([.19+i*.261,.36,.215,.31])
            style(ax)
            ax.set_title(title,loc='left',color=INK,size=11,weight='bold',pad=16)
            ax.barh(yy,values,color=colors,height=.45)
            ax.set_yticks(yy,labels if not i else ['']*4)
            ax.set_xlim(0,max(values)*1.24)
            for j,v in zip(yy,values):
                ax.text(v+max(values)*.035,j,str(v),va='center',size=10,color=INK)
        g = obj['review-report']['geometry']
        f.text(.063,.235,'Conditional KL on %d common accepted edits'%g['matched'],weight='bold',size=12,color=INK)
        f.text(.063,.175,'Unprotected %.5f      Protected %.5f      Mean relative step %.2f%% vs %.2f%%'%
            (g['free']['kl'],g['protected']['kl'],100*g['free']['chord'],100*g['protected']['chord']),size=11,color=TEAL)
        f.text(.063,.11,'*Distinct image–class hits against 977 annotated image–class pairs. The KL comparison excludes the two competing tokens.',size=10,color=MUTED)
        f.text(.063,.06,'A changed output can still introduce a new hallucination. No official evaluation data were used.',size=10,color=MUTED)
        book.savefig(f)
        f.savefig(path.with_name(path.stem+'-controls.png'),dpi=105)
        plt.close(f)


if __name__=='__main__':
    export(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
