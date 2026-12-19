#!/usr/bin/env python3
"""Overlay independently graded length ratios. No fits, tests or estimated points."""
import argparse, hashlib,json,os
from pathlib import Path
from statistics import mean
from matplotlib.lines import Line2D
import plot_l19 as src

MSTYLE={'strm':'Graph STRM','attention':'Attention EBR','pairs':'Pair EBR'}
TSTYLE={6:('#0072b2','o'),12:('#be4c16','s'),24:('#007e61','^')}
TICKS=(.25,.5,1,2,3,4,6,8,12)

def paint(summ,dest):
    rows,seeds,denoms,sha=src.load_main(summ,True)
    p=dest/'full-ratio-overlay-v2.png'; q=dest/'full-ratio-overlay-v2-receipt.json'
    if any(x.exists() for x in (p,q)):
        assert p.is_file() and q.is_file(), 'partial prior overlay needs independent replacement'
        old=json.loads(q.read_text())
        assert (old['input_sha256']==sha and old['file_sha256']==hashlib.sha256(p.read_bytes()).hexdigest() and
                old['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), 'old overlay hash differs'
        return p
    fig,ax=src.plt.subplots(3,1,figsize=(8.4,10.4),dpi=185,sharex=True)
    fig.patch.set_facecolor('#f6f9fc')
    fig.subplots_adjust(left=.116,right=.958,top=.775,bottom=.115,hspace=.34)
    fig.text(.082,.967,'L19  /  FRESH PAIRED SINGLE PATHS',color=src.C_MUTED,fontsize=10,weight='bold',va='top')
    fig.text(.082,.927,'Do the length curves line up?',color=src.C_DARK,fontsize=23,weight='bold',va='top')
    fig.text(.082,.875,'Complete witnesses in both views · 128 actual updates · one trajectory',
             color=src.C_MUTED,fontsize=10.6,va='top')
    legends=[Line2D([0],[0],color=c,marker=mk,markersize=7,linewidth=1.6,label=f'Train H={t}')for t,(c,mk)in TSTYLE.items()]
    fig.legend(handles=legends,loc='upper left',bbox_to_anchor=(.075,.855),frameon=False,ncol=3,fontsize=10.4)
    for a,m in zip(ax,MSTYLE):
        a.set_facecolor('#fff');a.set_ylim(-3,103);a.set_xlim(.226,13.2);a.set_xscale('log',base=2)
        a.axvspan(1,3,color='#e8f0fa',alpha=.76,zorder=0)
        a.grid(True,axis='y',color=src.C_GRID,linewidth=.7)
        a.set_yticks((0,25,50,75,100));a.yaxis.set_major_formatter(src.FuncFormatter(lambda x,pos:f'{int(x)}%'))
        a.xaxis.set_major_locator(src.FixedLocator(TICKS))
        a.xaxis.set_major_formatter(src.FuncFormatter(lambda x,pos:f'{x:g}×'))
        a.tick_params(axis='both',labelsize=9.6,colors=src.C_MUTED)
        for sp in ('top','right'): a.spines[sp].set_visible(False)
        for sp in ('left','bottom'):a.spines[sp].set_color('#c4ced7')
        a.set_title(MSTYLE[m],loc='left',fontsize=12,weight='bold',color=src.C_DARK,pad=8)
        for t,(c,mk) in TSTYLE.items():
            xs=[h/t for h in src.TESTS]; v=[src.point(rows,seeds,m,t,h,128,'full')for h in src.TESTS]
            a.vlines(xs,[min(z)for z in v],[max(z)for z in v],color=c,linewidth=.8,alpha=.32,zorder=2)
            a.plot(xs,[mean(z)for z in v],color=c,linewidth=1.45,marker=mk,markersize=5,
                   markeredgecolor='white',markeredgewidth=.7,alpha=.89,zorder=3)
    ax[-1].set_xlabel('Test chain length / additional training length',fontsize=10.6,color=src.C_DARK,labelpad=9)
    fig.text(.082,.045,'Markers: observed rates averaged over three fits. Lines guide the eye; whiskers show the fit range.',
             color=src.C_DARK,fontsize=9.1)
    fig.text(.082,.025,'Shaded: overlapping ratio ranges, not identical measured points. 48 independent pairs at each test length.',
             color=src.C_MUTED,fontsize=8.7)
    tmp=p.with_name('.'+p.name+'.writing')
    fig.savefig(tmp,format='png');src.plt.close(fig);os.replace(tmp,p)
    receipt={'input_sha256':sha,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'file_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'K':128,'metric':'both_full',
             'seed':[11,29,53],'main_only':True,'Htrain':[6,12,24]}
    with q.open('x') as out: json.dump(receipt,out,sort_keys=True,indent=2);out.write('\n')
    print(p,receipt['file_sha256'])
    return p

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('csv',type=Path);a.add_argument('out',type=Path)
    opt=a.parse_args();paint(opt.csv,opt.out)
