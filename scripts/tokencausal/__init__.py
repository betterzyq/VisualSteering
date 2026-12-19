"""One-position activation steering and exact token-matched controls."""
from evidence import load,save,stamp,require,digest,paths,MODEL

PROMPT = 'Describe this image in detail.'
POOL = '7e948b19addab8a2c980183548cd3ed1a4ade12113d2019813b877fdd4b42454'
FIT = '336473fe6090d9f74436faae50482a4c72e392701b7036e962a309a3a5ac17ce'
REVISION = 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'


def source(stage,row):
    return stage/str(row['block'])/'images'/row['image']


def groups(rows,phase):
    require(phase in ['fit','review'],'Split')
    return [r for r in rows if (r['split']=='fit')==(phase=='fit')]
