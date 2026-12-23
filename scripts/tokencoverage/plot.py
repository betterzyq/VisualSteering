import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(sys.argv[1])
r=json.loads((p/'results.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11,3.6))
fig.subplots_adjust(left=.10,right=.966,bottom=.23,top=.66,wspace=.59)
fig.text(.02,.91,'Token targeting and caption outcomes',weight='bold',size=15,color='#172d3d')
fig.text(.02,.81,'MS COCO train2014   /   LLaVA-1.5-7B   /   3 beams, 64 tokens   /   paired images',size=10,color='#446372')
a=r['audit']['base']
v=r['arms']['base']
for ax,title,x,n in zip(axes, ['Errors flagged','Captions fixed','New errors'],
 [[a[k]['confirmed_pairs'] for k in ['old','matched']]]+
 [[r['changes'][k+'_minus_base'][i] for k in ['tilt','risk']] for i in ('fixed','introduced')],
 [v['unsupported_pairs'],v['bad_images'],v['images']-v['bad_images']]):
 ax.set_title(title,loc='left',weight='bold',size=11,color='#172d3d')
 ax.barh([1,0],np.array(x)/n*100,color=['#71839a','#007970'],height=.52)
 ax.set_yticks([1,0],['Tilt','Risk'])
 ax.set_xticks([])
 ax.tick_params(length=0,labelsize=10)
 ax.spines[:].set_visible(False)
 ax.set_xlim(0,max(x+[1])*100/n*1.55)
 for i,z in enumerate(x):
  ax.annotate(f'{z}/{n}',(z/n*100,1-i),xytext=(5,0),textcoords='offset points',va='center',fontsize=10)
fig.text(.02,.115,f"Left: {a['old']['n']} word-start events per method, counted as unique image-category errors. Center and right: full captions.",size=9,color='#446372')
fig.text(.02,.045,'Each panel uses its own scale. No validation or test images.',size=9,color='#446372')
fig.savefig(p/'coverage.png',dpi=155)
