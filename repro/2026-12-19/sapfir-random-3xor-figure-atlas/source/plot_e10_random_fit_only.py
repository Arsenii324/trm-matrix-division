#!/usr/bin/env python3
"""Presentation figure: only the verified original-recipe GraphSTRM fit on random inputs."""
from pathlib import Path
import argparse,csv,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,NullLocator

def main(src,out):
    with src.open(newline='') as f: r=list(csv.DictReader(f))
    K=tuple(int(x['K']) for x in r); N=1536
    assert K==tuple(range(1,17))+(24,32,48,64,96,128)
    assert all(int(x['N'])==N for x in r)
    Y={k:tuple(int(x[k]) for x in r) for k in ('random_test','chain_test')}
    assert all(0<=v<=N for values in Y.values() for v in values)
    marks=(8,16,64,128)
    assert [Y['random_test'][K.index(j)] for j in marks]==[1522,1526,1409,1273]
    assert [Y['chain_test'][K.index(j)] for j in marks]==[1489,1536,1455,1328]
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':12})
    fig,ax=plt.subplots(figsize=(12.4,8.06),dpi=150); fig.patch.set_facecolor('#fefefe')
    fig.subplots_adjust(left=.095,right=.96,top=.765,bottom=.30)
    fig.text(.095,.96,'Graph STRM: обучение с нуля на случайных формулах',size=22,weight='bold',va='top')
    fig.text(.095,.91,'Исходный рецепт E10 · 16 переменных, 6 уравнений, 10 битов даны · один seed',size=12.4,color='#38485b',va='top')
    pal={'random_test':('#1963a1','Случайные тестовые формулы'),'chain_test':('#a14327','Тестовые цепочки H1/3/6')}
    for key,(color,label) in pal.items():
        ax.plot(K,[100*v/N for v in Y[key]],marker='o',ms=4.2,lw=2.4,color=color,label=label)
    ax.set_xscale('log',base=2); ticks=[1,2,4,8,16,32,64,128]; ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.set_xticklabels(ticks); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(.95,136);ax.set_ylim(-1.5,102); ax.set_yticks(range(0,101,20)); ax.grid(axis='y',color='#d4dde7',lw=.8)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.016),frameon=False,ncol=2,fontsize=12,handlelength=2.4,columnspacing=2.8)
    ax.set_xlabel('Реальные шаги K'); ax.set_ylabel('Решены целиком, %')
    foot=fig.add_axes((.095,.108,.865,.12)); foot.axis('off');
    tbl=foot.table(cellText=[[pal[k][1]]+[f'{Y[k][K.index(j)]:,}'.replace(',',' ')+'/1 536' for j in marks] for k in Y],colLabels=['Проверка',*['K'+str(j) for j in marks]],colWidths=[.40,.15,.15,.15,.15],cellLoc='center',loc='center'); tbl.auto_set_font_size(False);tbl.set_fontsize(11);tbl.scale(1,1.42)
    for (i,j),c in tbl.get_celld().items():
        c.set_edgecolor('#d3dee8'); c.set_linewidth(.5); c.set_facecolor('#edf3f7' if i==0 else '#fefefe')
        if j==0: c.get_text().set_horizontalalignment('left'); c.PAD=.04
        if i==0: c.get_text().set_weight('bold')
    fig.text(.095,.067,'Одни и те же веса для обоих тестов; 12 800 обновлений. Каждая точка — фактический срез одной траектории.',fontsize=10,color='#38485b')
    fig.text(.095,.038,'Это проверка при 10 известных битах, а не исправление задачи без подсказок.',fontsize=10,color='#38485b')
    fig.savefig(out,dpi=150,metadata={'Title':'SAPFIR Graph STRM trained on random, fixed 16 sites, 10 givens'});
    print(json.dumps({'points_per_test':len(K),'K':K,'csv_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'png_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'train_only':'fresh original GraphSTRM random fit','observed_bits':10},ensure_ascii=False))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('csv',type=Path);a.add_argument('output',type=Path);q=a.parse_args();main(q.csv,q.output)
