"""Read-only figures for the completed R25 fixed two-fit anchor, not tuning."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

K=(1,2,4,8,12,16,24,32,48,64,96,128,160)
# The short-to-long cold-reading order was chosen before the hold.
C={6:'#17365c',12:'#1f5991',18:'#377dba',24:'#548fc0',30:'#76add0',36:'#9bc1dc',48:'#7656a0',64:'#a089bc'}
A={'strm':('Graph STRM','#1764a3'),'attention':('Attention EBR','#933d22'),'pairs':('Pair EBR','#518135')}
G=(29,53)
def need(x,m):
    if not x:raise RuntimeError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def draw_grid(x):
    x.set_ylim(-2.0,101.5);x.set_xscale('log',base=2)
    show=(1,4,8,16,32,64,96,128,160)
    x.set_xticks(show,[str(k)for k in show],rotation=38,fontsize=8)
    x.set_yticks(range(0,101,20));x.grid(axis='y',color='#d8dfe8',lw=.8);x.spines[['right','top']].set_visible(False)
def fits(rows):
    vv={(q['family'],int(q['fit_seed']),q['fit_id']) for q in rows}
    need(len(vv)==6 and {(a,s)for a,s,_ in vv}=={(a,s)for a in A for s in G},'different fits/seed block, not exact fixed anchor')
    need(all(r['role']=='held' and 0<=int(r['numerator'])<=int(r['denominator']) for r in rows),'nonheld or invalid metrics')
def pull(rows,kind,metric,W,a,s,n=None,obs=None,h=None):
    sub=[r for r in rows if r['kind']==kind and r['metric']==metric and int(r['ambient'])==W and
       r['family']==a and int(r['fit_seed'])==s and (n is None or int(r['n_active'])==n) and
       (obs is None or int(r['observed_active'])==obs) and (h is None or int(r['H'])==h)]
    want=3 if kind=='random'else 1
    need(len(sub)==want*len(K),'missing full named panel')
    out=[]
    for k in K:
      crop=[r for r in sub if int(r['K'])==k]
      need(len(crop)==want and len({r['panel_id']for r in crop})==want and all(int(r['denominator'])==192 for r in crop),'not three equal measured m / unique geometric rows')
      out.append(100*sum(int(r['numerator'])for r in crop)/(192*want))
    return np.array(out)
def end(fig,out,name):
    f=out/name;need(not f.exists(),'one artifact per exact input')
    fig.savefig(f,dpi=155,facecolor='white');plt.close(fig);return f
def rand(rows,out):
    fig,ax=plt.subplots(2,3,figsize=(12,7.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.15,wspace=.13,hspace=.22)
    for i,n in enumerate((12,24)):
      for j,z in enumerate((0,n//3,2*n//3)):
        p=ax[i,j];draw_grid(p);p.set_title(f'{n} переменных · {z} задано',fontsize=11)
        for a,(nice,c) in A.items():
          for s in G:
            y=pull(rows,'random','witness',81,a,s,n=n,obs=z)
            p.plot(K,y,lw=2.1,color=c,ls='-' if s==29 else '--',marker='o',ms=2.8)
        if j==0:p.set_ylabel('Все уравнения верны, %')
        if i==1:p.set_xlabel('Реальные шаги K')
    leg=[Line2D([0],[0],color=c,lw=2.2,label=nice)for nice,c in A.values()]
    leg += [Line2D([0],[0],color='#282b30',lw=1.5,ls=ls,label=f'seed {s}')for s,ls in ((29,'-'),(53,'--'))]
    fig.legend(handles=leg,loc='upper center',bbox_to_anchor=(.5,.9),frameon=False,ncol=5)
    fig.text(.085,.965,'Новые случайные формулы: доля точных решений',fontsize=18,fontweight='bold',ha='left')
    fig.text(.085,.062,'Один фиксированный checkpoint на seed/модель. В каждом окне 3 числа уравнений × 192 геометрии, равные веса; по каждому m есть таблица.',fontsize=9.0)
    return end(fig,out,'01-random-whole-by-size-and-pins.png')
def chain(rows,out,W,HH):
    fig,ax=plt.subplots(2,3,figsize=(12,7.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.81,bottom=.15,wspace=.13,hspace=.22)
    for i,metric in enumerate(('both_whole','both_far')):
      for j,(a,(nice,_))in enumerate(A.items()):
        p=ax[i,j];draw_grid(p);p.set_title(nice+(' · всё решение'if i==0 else ' · дальний бит'),fontsize=10.4)
        for h in reversed(HH):
          for s in G:
            y=pull(rows,'chain',metric,W,a,s,h=h)
            p.plot(K,y,lw=1.8,color=C[h],ls='-'if s==29 else'--',marker=('s'if W==129 else'o'),ms=2.3)
        if j==0:p.set_ylabel('Верно в обеих версиях, %')
        if i==1:p.set_xlabel('Реальные шаги K')
        if all(not pull(rows,'chain',metric,W,a,t,h=h).any() for h in HH for t in G):
          p.text(.52,.46,'0 на всех замерах',transform=p.transAxes,ha='center',color='#536275',fontsize=9)
    leg=[Line2D([0],[0],color=C[h],lw=2.1,label=f'H={h}')for h in HH]
    leg += [Line2D([0],[0],color='#282b30',lw=1.5,ls=ls,label=f'seed {s}')for s,ls in ((29,'-'),(53,'--'))]
    fig.legend(handles=leg,loc='upper center',bbox_to_anchor=(.5,.9),frameon=False,ncol=len(leg))
    fig.text(.085,.965,f'Новые парные цепочки · ширина входа {W}',fontsize=18,fontweight='bold',ha='left')
    fig.text(.085,.062,'192 именованные пары на каждую длину. Меняется только первое уравнение; показаны фиксированные срезы одной траектории, без выбора максимума.',fontsize=9.0)
    return end(fig,out,f'0{2 if W==81 else 3}-chain-W{W}-whole-and-far.png')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metrics',required=True,type=Path);p.add_argument('--metrics-sha',required=True)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    need(sha(a.metrics)==a.metrics_sha,'need explicitly verified fresh anchor metrics')
    with a.metrics.open(newline='')as f:rows=list(csv.DictReader(f))
    fits(rows);a.out.mkdir(parents=True,exist_ok=False)
    files=(rand(rows,a.out),chain(rows,a.out,81,(6,12,18,24,30,36)),chain(rows,a.out,129,(12,24,36,48,64)))
    (a.out/'receipt.json').write_text(json.dumps(dict(metrics_sha=a.metrics_sha,macro_unit='equal m, seed traces separate',plots={p.name:sha(p) for p in files}),sort_keys=True,indent=2)+'\n')
    print([(p.name,p.stat().st_size)for p in files],flush=True)
if __name__=='__main__':main()

