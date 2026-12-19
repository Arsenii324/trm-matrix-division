#!/usr/bin/env python3
"""Draw existing R25 V3 TRAIN/DEV metrics. No model or data generation."""
from pathlib import Path
import argparse, csv, hashlib, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

CAPS=(8,16,32,64,96,128)
ROLE_CAPS={"dev":CAPS,"train":CAPS[:4]}
N=288
LABELS={'strm':'Graph STRM','attention':'Attention EBR','pairs':'Pair EBR'}
COLORS={'strm':'#1963a1','attention':'#a14327','pairs':'#4b7f33'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def make(src,out):
    all_rows=list(csv.DictReader(src.open(newline='')))
    cells={}
    for r in all_rows:
        k=(r['role'],r['actor'],int(r['seed']),int(r['pins']),int(r['K']))
        n,good=int(r['n']),int(r['full'])
        assert k not in cells and n==N and 0<=good<=n
        cells[k]=good
    cross={(r,a,s,p,k) for r in ('dev','train') for a in LABELS for s in (11,29) for p in (0,8,16) for k in ROLE_CAPS[r]}
    assert set(cells)==cross
    assert [sum(cells[('dev',a,s,p,128)] for s in (11,29)) for a in LABELS for p in (0,8,16)]==[0,483,542,0,0,10,3,428,573]
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':12})
    fig,ax=plt.subplots(2,3,figsize=(12.4,8.06),dpi=150,sharey=True,sharex=True)
    fig.patch.set_facecolor('#fefefe')
    fig.subplots_adjust(left=.085,right=.970,top=.790,bottom=.175,wspace=.12,hspace=.25)
    fig.text(.085,.963,'Две T4: точные решения после 1 280 обновлений',size=23,weight='bold',va='top')
    fig.text(.085,.910,'Случайные формулы · 24 переменные · фиксированные TRAIN и DEV',size=13,color='#38485b',va='top')
    labels=[Line2D([0],[0],color=c,lw=2.8,label=LABELS[a]) for a,c in COLORS.items()]
    labels += [Line2D([0],[0],color='#2a323a',lw=2.2,ls=ls,label=f'seed {s}') for ls,s in (('-',11),('--',29))]
    fig.legend(handles=labels,loc='upper center',bbox_to_anchor=(.54,.881),ncol=5,frameon=False,fontsize=12,handlelength=2.2,columnspacing=1.5)
    for i,role in enumerate(('dev','train')):
        for j,given in enumerate((0,8,16)):
            a=ax[i,j]; a.set_title(f'{role.upper()} · {given} задано',fontsize=14,pad=7)
            a.set_xscale('log',base=2); a.xaxis.set_major_locator(FixedLocator(CAPS)); a.xaxis.set_minor_locator(NullLocator()); a.set_xticklabels(list(map(str,CAPS)),fontsize=11)
            a.set_xlim(7.5,138); active_caps=ROLE_CAPS[role]; a.set_ylim(-2,102); a.set_yticks(range(0,101,20));
            if role=='train': a.axvspan(67,138,color='#eff3f7',alpha=.8,zorder=0)
            a.grid(axis='y',color='#d4dde7',lw=.8)
            for model,color in COLORS.items():
                for seed,ls,marker in ((11,'-','o'),(29,'--','s')):
                    p=[100*cells[(role,model,seed,given,k)]/N for k in active_caps]
                    a.plot(active_caps,p,marker=marker,ms=3.0,lw=2.05,color=color,ls=ls,markeredgewidth=.3)
            if i==1: a.set_xlabel('Реальные шаги K')
            if j==0:
                a.set_ylabel('Решены целиком, %'); end=active_caps[-1]; a.text(.04,.92,f'K{end} · STRM / ATT / Pair\n' + '\n'.join('seed %d: '%s+' / '.join(str(cells[(role,m,s,0,end)]) for m in LABELS)+'*' for s in (11,29)),transform=a.transAxes,va='top',size=9.6,color='#36485c',bbox=dict(facecolor='#fefefe',edgecolor='#d4dde7',boxstyle='round,pad=.4'))
    fig.text(.085,.073,'* В строке каждый из трёх счётчиков имеет знаменатель 288: 96 формул на каждое m = 36, 42, 48.',size=11,color='#25374a')
    fig.text(.085,.044,'Отдельное обучение R25 V3. TRAIN измерен до K64, DEV до K128. Это не новый held и не тест на цепях.',size=11,color='#25374a')
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=150,metadata={'Title':'SAPFIR: R25 Kaggle V3 independent TRAIN and DEV charts'})
    print(json.dumps({'png':out.name,'png_sha256':sha(out),'counts_sha256':sha(src),'measured_K_by_role':ROLE_CAPS,'checkpoint_updates':1280,'points':len(cells),'bank':'V3 T4; TRAIN + DEV'},ensure_ascii=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('csv',type=Path); ap.add_argument('output',type=Path); v=ap.parse_args(); make(v.csv,v.output)
