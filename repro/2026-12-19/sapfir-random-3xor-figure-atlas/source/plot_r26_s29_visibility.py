"""Reproduce two static figures from the sealed R26 seed29 aggregate CSV; no raw or model."""
import argparse,csv,hashlib,html,itertools
from decimal import Decimal
from pathlib import Path
G=(8,16,24,32,48,64,96,128,160)
H=(6,12,18,24)
A=('strm','attention','paper-one-axis')
DEN=192
PINS=('0','4','8')
SNAP='original_given_copy_only'
COHORT='held-s29-i2560-v1'
C={'strm':'#184C95','attention':'#A74720','paper-one-axis':'#107257'}
N={'strm':'Graph STRM','attention':'Graph Attention EBR','paper-one-axis':'One-state InfiLoop-style adaptation'}
REPORT_KEYS=('cohort','fit_seed','fit_age','arm','role','snapshot','view_or_paired','K','metric','geometries','success','denominator','percent')
F1='R26-s29-held-random-exact-to-K160'
F2='R26-s29-held-chain-pairs-to-K160'
def need(x,msg):
 if not x:raise ValueError(msg)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def keys():
 return {(a,'random',j,k,'whole')for a,j,k in itertools.product(A,PINS,G)}|{(a,f'chain-H{h}','paired',k,m)for a,h,k,m in itertools.product(A,H,G,('both_whole','both_far'))}
def extract(f):
 q=csv.DictReader(f);need(set(REPORT_KEYS)<=set(q.fieldnames or()),'missing exact cold CSV contract fields')
 points={};seen=set();extra=[]
 want=keys()
 for row in q:
  if row['cohort']!=COHORT or row['fit_seed']!='29' or row['fit_age']!='2560' or row['snapshot']!=SNAP:continue
  role=row['role'];view=row['view_or_paired'];met=row['metric'];arm=row['arm'];k=int(row['K'])
  if not (role=='random'and view in PINS and met=='whole' or role in {f'chain-H{h}'for h in H} and view=='paired' and met in ('both_whole','both_far')):
   continue
  it=(arm,role,view,k,met)
  if it not in want:extra.append(it);continue
  need(it not in points,'duplicate arm/case display/K/metric')
  v=int(row['success']);d=int(row['denominator'])
  need(d==DEN and int(row['geometries'])==DEN and 0<=v<=d,'wrong frozen matched-case denominator')
  exact=100*Decimal(v)/Decimal(d)
  need(abs(exact-Decimal(row['percent']))<=Decimal('.0051'),'rounded percent inconsistent with literal numerator')
  points[it]=v
 need(not extra,f'extra unspecified source cells, surface before handling: {extra[:3]}')
 need(set(points)==want and len(points)==297,f'missing closed plotted cells: {sorted(want-set(points))[:5]}')
 return points
def f(x):return f'{float(x):.2f}'.rstrip('0').rstrip('.')
def text(x,y,s,size=13,color='#243246',anchor=None,bold=False):
 p=f' text-anchor="{anchor}"'if anchor else''
 v=' font-weight="700"'if bold else''
 return f'<text x="{f(x)}" y="{f(y)}" fill="{color}" font-size="{size}"{p}{v}>{html.escape(str(s))}</text>'
def line(x,y,u,v,color,w=1,dash=None):
 dx=f' stroke-dasharray="{dash}"'if dash else''
 return f'<line x1="{f(x)}" y1="{f(y)}" x2="{f(u)}" y2="{f(v)}" stroke="{color}" stroke-width="{w}"{dx}/>'
def marker(a,x,y,title=None,dr=0):
 c=C[a]
 ttl=f'<title>{html.escape(title)}</title>'if title else''
 s=f'stroke="{c}" stroke-width="1.8" fill="none"'
 if a=='strm':
  r=7.6+dr
  return f'<rect x="{f(x-r)}" y="{f(y-r)}" width="{f(2*r)}" height="{f(2*r)}" rx="1.5" {s}>{ttl}</rect>'
 if a=='attention':
  r=6.9+dr
  return f'<path d="M {f(x)} {f(y-r)} L {f(x+r)} {f(y)} L {f(x)} {f(y+r)} L {f(x-r)} {f(y)} Z" {s}>{ttl}</path>'
 return f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(3.0+dr)}" {s}>{ttl}</circle>'
def base(w,h,title,desc,fixture=False):
 shown=f'SYNTHETIC FIXTURE, NOT MEASURED · {title}'if fixture else title
 a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
    f'<title>{html.escape(shown)}</title><desc>{html.escape(desc)}</desc>',
    f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    '<g font-family="DejaVu Sans, sans-serif">',text(44,42,shown,25,'#142234',bold=True),
    text(44,70,desc,13,'#32445B')]
 for x,m in zip((55,250,522),A,strict=True):
  a.extend([marker(m,x,102,dr=-.2),text(x+15,107,N[m],13,C[m],bold=True)])
 a.extend([line(w-256,101,w-220,101,'#634586',1.8,'4 4'),
     text(w-211,106,'K128 primary (prelocked)',13,'#533675')])
 a.append(line(42,123,w-42,123,'#D6DEE9',1))
 return a
def inner(a,p,x,y,w,h,role,view,metric,title,axes=True):
 xl=x+33;xr=x+w-18;top=y+18;btm=y+h
 xx=lambda k:xl+((k-8)/152.0)*(xr-xl)
 yy=lambda v:btm-(v/DEN)*(btm-top)
 a.extend([text(x+1,y-6,title,16,bold=True),
    f'<rect x="{f(xl-6)}" y="{f(top)}" width="{f(xr-xl+12)}" height="{f(btm-top)}" fill="#fafbfd"/>'])
 for r in (0,25,50,75,100):
  q=btm-(r/100)*(btm-top)
  a.append(line(xl-6,q,xr+6,q,'#8797ad'if r==0 else'#e1e7ee',1.3 if r==0 else 1))
  if axes:a.append(text(xl-10,q+4,f'{r}%',10,color='#53647c',anchor='end'))
 for k in G:
  if k==128:
   a.append(line(xx(k),top-7,xx(k),btm+5,'#634586',1.65,'4 4'))
  elif k in (8,32,64,96,160):
   a.append(line(xx(k),top,xx(k),btm,'#edf1f7',1))
  if k in (8,24,48,64,96,128,160):
   a.append(text(xx(k),btm+23,str(k),11,'#533675'if k==128 else'#53647c','middle',k==128))
 for k in G:
  for m in A:
   v=p[m,role,view,k,metric]
   a.append(marker(m,xx(k),yy(v),f'{N[m]} · {role} · {view} · {metric} · K{k}: {v}/{DEN}'))
 v=[p[m,role,view,128,metric]for m in A]
 a.append(f'<rect x="{f(xl-6)}" y="{f(btm+36)}" width="{f(xr-xl+12)}" height="63" rx="5" fill="#f3f5f9"/>')
 a.append(text(xl+5,btm+54,'K128, exact counts',11,bold=True))
 for b,m,n in zip((6,78,156),A,v,strict=True):
  a.extend([marker(m,xl+b+5,btm+75,dr=-2),text(xl+b+15,btm+79,f'{n}/{DEN}',11,C[m],bold=True)])
 same=all(p[m,role,view,k,metric]==0 for m,k in itertools.product(A,G))
 if same:a.append(text((xl+xr)/2,top+26,'Zero at every measured K',12,'#40556e','middle',True))
 elif max(p[m,role,view,k,metric]for m,k in itertools.product(A,G))<=8:
  from textwrap import wrap
  yy0=top+22
  a.append(text(xl+5,yy0,'All nonzero observations',11,'#40556e',bold=True))
  short={'strm':'STRM','attention':'Attention EBR','paper-one-axis':'One-state'}
  for m in A:
   vals={n:[k for k in G if p[m,role,view,k,metric]==n]for n in range(1,9)}
   notes=[f"{n}/{DEN} at K{','.join(map(str,ks))}" for n,ks in vals.items() if ks]
   if notes:
    for label in wrap(short[m]+': '+'; '.join(notes),width=49):
     yy0+=14
     a.append(text(xl+5,yy0,label,10,C[m]))
def random_chart(out,p,fixture):
 w,h=1340,530
 a=base(w,h,'R26: exact solutions on fresh random problems',
        'One fit seed (29), i2560. All three fitted from scratch on n12/m18 random formulas with 0 active givens.',fixture)
 for i,j in enumerate(PINS):
  inner(a,p,49+i*425,165,383,179,'random',j,'whole',f'{j} active givens at test',axes=True)
 a.append(text(w/2,479,'Actual recurrence count K · all 9 measured caps shown as points',12,anchor='middle'))
 a.append(text(44,508,'192 matched formulas per view; repeated across arms. Coincident symbols are equal counts. Copying restores only original givens.',11,'#465970'))
 a.append('</g></svg>')
 out.write_text('\n'.join(a)+'\n',encoding='utf-8')
 return w,h
def chain_chart(out,p,fixture):
 w,h=1450,788
 a=base(w,h,'R26: exact chain pairs and the distant-bit diagnostic',
        'One fit seed (29), i2560, random-only training. Test pairs differ only in the first RHS; the same cases are used across arms.',fixture)
 for ri,m in enumerate(('both_whole','both_far')):
  y=(184,476)[ri]
  cap='Both complete assignments correct'if ri==0 else'Both distant bits correct (diagnostic, not full solutions)'
  a.append(text(45,y-34,cap,17,'#243246',bold=True))
  for j,hh in enumerate(H):
   inner(a,p,48+j*348,y,316,145,f'chain-H{hh}','paired',m,f'H = {hh}',axes=True)
 a.append(text(w/2,749,'Actual recurrence count K · points only at the 9 measured caps',12,anchor='middle'))
 a.append(text(44,774,'192 matched pairs per depth. Both original and flipped versions must be right. Panel rates never combine depths or cases.',11,'#465970'))
 a.append('</g></svg>')
 out.write_text('\n'.join(a)+'\n',encoding='utf-8')
 return w,h
# This publication adapter changes only input authentication and removes private
# rendering/receipt management. The row selection, table arithmetic and SVG
# drawing above are unchanged from the original formatting-only source.
SCALAR_TABLE_SHA256='3f52b9be3b61573483d5ab84e6e88575a7b65721379a9d5c01966366e6bd0844'
EXPECTED={
 F1:'2b5c2c8aca7bb369bb03a7eb13d0313d26682b39b7f72a1a41756aaef7ba52d5',
 F2:'8202b14e39e355b3e2d2146a33bbde65124d9bd18a3266edaf34ef471d20a5c2',
}
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('csv',type=Path);parser.add_argument('output_dir',type=Path)
 opts=parser.parse_args()
 need(sha(opts.csv)==SCALAR_TABLE_SHA256,'not the sealed public scalar table')
 with opts.csv.open(newline='',encoding='utf-8-sig')as handle:points=extract(handle)
 opts.output_dir.mkdir(exist_ok=False,parents=True)
 for name,plot in ((F1,random_chart),(F2,chain_chart)):
  target=opts.output_dir/(name+'.svg')
  plot(target,points,False)
  need(sha(target)==EXPECTED[name],'rendered SVG differs from the original')
  print(target.name,sha(target))
