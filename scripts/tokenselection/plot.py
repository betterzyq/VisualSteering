"""Generate paired interval plots from aggregate data alone."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tokennative.prepare import load


def draw(folder):
    data = load(folder/'report.json')['combined']
    fig,axs = plt.subplots(1,3,figsize=(12,4.3))
    fig.subplots_adjust(left=.157,right=.979,top=.69,bottom=.24,wspace=.27)
    dark = '#183449'
    fig.text(.029,.897,'Tilt on MS COCO val2014',color=dark,size=18,weight='bold')
    fig.text(.029,.807,'LLaVA-1.5-7B    /    500 paired images    /    3 beams, 64 tokens    /    DeCo evaluation',size=11,color='#4b6173')
    comparisons = ['base','fixed','hullu']
    for j,(ax,key,title) in enumerate(zip(axs,('chair_i','chair_s','recall'),
                                         ('CHAIRi decrease','CHAIRs decrease','Recall increase'))):
        ax.set_title(title,weight='bold',color=dark,size=11,pad=9)
        ax.axvline(0,color='#5d6e7d',lw=.85,ls='--')
        mx = 0.
        for i,name in enumerate(comparisons):
            v = data['paired']['tilt_minus_'+name][key]
            scale = 100 if j==2 else -100
            x = scale*v['delta']
            lo,hi = sorted(scale*z for z in v['ci95'])
            mx = max(mx,abs(lo),abs(hi))
            color = '#00796a' if x>0 else '#a54835' if x<0 else '#68737e'
            ax.errorbar(x,2-i,xerr=[[x-lo],[hi-x]],fmt='o',lw=2,capsize=4,color=color,ms=6)
            ax.annotate(f'{x:+.2f}',(x,2-i),xytext=(0,9),textcoords='offset points',
                        ha='center',fontsize=10,color=color,weight='bold')
        ax.set_xlim(-1.16*mx,1.16*mx)
        ax.set_ylim(-.45,2.64)
        ax.set_yticks([2,1,0],['vs. unedited','vs. previous Tilt','vs. HulluEdit'] if not j else [])
        ax.tick_params(length=0,labelcolor=dark,pad=6)
        ax.grid(axis='x',color='#d9e0e5',lw=.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.029,.074,'Percentage points with paired 95% bootstrap intervals. Positive values favor Tilt. Axes use different scales.',size=10,color='#4b6173')
    fig.savefig(folder/'paired.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
