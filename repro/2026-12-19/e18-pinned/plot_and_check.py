#!/usr/bin/env python3
"""Check and optionally plot released aggregate E18 curve counts; no model."""
import argparse,csv,math
from pathlib import Path
H=(12,24,64); C=(8,16,24,32,48,64,96,128)
M={'strm':('STRM','#0072B2'),'attention':('EBR attention','#C54F10'),'pairs':('EBR pairs','#008364')}
POL=('frozen','tuned')
def load(p):
 with p.open(encoding='utf-8-sig', newline='') as f: r=list(csv.DictReader(f))
 idx={}
 for x in r:
  h,m,p,k=int(x['H']),x['method'],x['policy'],int(x['K'])
  n,b,t=map(int,(x['paired_n'],x['both_full_n'],x['both_far_n']))
  assert (h,m,p,k) not in idx and 0<=b<=t<=n
  assert abs(float(x['both_full_pct'])-100*b/n)<1e-5 and abs(float(x['both_far_pct'])-100*t/n)<1e-5
  idx[h,m,p,k]=(n,b,t)
 assert set(idx)=={(h,m,p,k)for h in H for m in M for p in POL for k in C}
 return idx
def plot(x,p):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 f,ax=plt.subplots(2,3,figsize=(11.8,6.6),sharex=True,sharey=True)
 f.patch.set_facecolor('#f7fafc'); f.subplots_adjust(top=.77,bottom=.115,left=.09,right=.98,hspace=.38,wspace=.20)
 f.text(.09,.95,'E18 • held pinned chains',fontsize=22,weight='bold',color='#203247')
 f.text(.09,.898,'Solid: tuned  ·  dashed: frozen  ·  marks: observed caps', fontsize=10,color='#536477')
 f.legend([Line2D([0],[0],color=c,lw=2)for n,c in M.values()],[n for n,c in M.values()],
          loc='upper left',bbox_to_anchor=(.08,.88),ncol=3,frameon=False)
 for idx,h in enumerate(H):
  for row in (0,1):
   a=ax[row,idx]
   for model,(_,color) in M.items():
    for pol in POL:
     a.plot(C,[100*x[h,model,pol,k][1+row]/x[h,model,pol,k][0]for k in C],
            ls='-'if pol=='tuned'else '--',marker='o',ms=2.7,lw=1.65,color=color,alpha=1 if pol=='tuned'else .72)
   a.set_title(f'H={h}',loc='left',size=11,weight='bold',color='#203247')
   a.grid(axis='y',color='#e3eaf1');a.set_axisbelow(True);a.set_yticks([0,25,50,75,100]);a.set_ylim(-3,104)
   a.set_xticks([8,24,48,64,96,128]);a.spines['top'].set_visible(False);a.spines['right'].set_visible(False)
   if idx==0:a.set_ylabel(('Both whole, %','Both far, %')[row])
   if row:a.set_xlabel('Observed update cap K')
 f.text(.09,.04,'Pooled over three frozen fit identities, not independent samples. Equal K is not equal FLOPs.',size=9,color='#536477')
 f.savefig(p,dpi=130);plt.close(f)
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--csv',type=Path,default=Path(__file__).with_name('held-pooled.csv')); a.add_argument('--png',type=Path);b=a.parse_args();rows=load(b.csv)
 if b.png:plot(rows,b.png)
 print(f'PASS: {len(rows)} aggregate cells, integer counts and percentages; no model loaded.')
