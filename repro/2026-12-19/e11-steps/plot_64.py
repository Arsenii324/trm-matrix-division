import re,sys,pathlib,subprocess
from xml.sax.saxutils import escape
src,out=map(pathlib.Path,sys.argv[1:])
assert __import__('hashlib').sha256(src.read_bytes()).hexdigest()=='6f351c975ae5f3dda35466bab9bc2b66f26b8672a6eb829709a2ba13feedca4a'
data={}
for line in src.read_text().splitlines():
 if m:=re.match(r'## (12|24|64) уравнений',line):
  H=int(m[1]); data[H]=[]
 if m:=re.match(r'\| (\d+) \|',line):
  counts=list(map(int,re.findall(r'\((\d+)/192\)',line)))
  assert int(m[1])==len(data[H])+1 and len(counts)==3
  p=[float(x.replace(',','.')) for x in re.findall(r'(\d+,\d+)%',line)]
  assert all(abs(n*100/192-v)<.00501 for n,v in zip(counts,p))
  data[H].append(counts)
assert list(data)==[12,24,64] and all(len(a)==64 for a in data.values())
names=['STRM','EBR с вниманием','Парный EBR']
colors=['#184B8C','#A23F14','#14806D']
dashes=['','9 5','2 5']
for h,rows in data.items():
 W,H=920,575; x0,x1,y0,y1=90,874,152,449
 X=lambda k:x0+(k-1)*(x1-x0)/63
 Y=lambda p:y1-(p/100)*(y1-y0)
 s=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="575" viewBox="0 0 920 575">','<rect width="920" height="575" rx="0" fill="#ffffff"/>','<g font-family="DejaVu Sans, sans-serif">']
 def t(x,y,v,size=17,fill='#19283c',align='start',weight='400'):
  s.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{fill}" font-weight="{weight}">{escape(str(v))}</text>')
 def line(a,b,c,d,stroke='#DBE3EC',width=1,dash=''):
  s.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
 t(48,44,f'3-XORSAT: цепочка из {h} уравнений',30,weight='700')
 t(48,75,'Доля пар, где оба полных ответа удовлетворяют своим уравнениям',17,'#485a6f')
 for i,x in enumerate([ fifty:=51,227,471]):
  line(x,111,x+31,111,colors[i],3.7,dashes[i]); t(x+39,117,names[i],16)
 for j in [0,20,40,60,80,100]:
  y=Y(j); line(x0,y,x1,y); t(x0-10,y+5,f'{j}%',14,'#566779','end')
 line(x0,y0,x0,y1,'#93A3B5'); line(x0,y1,x1,y1,'#93A3B5')
 for k in [1,8,16,24,32,40,48,56,64]:
  x=X(k); line(x,y1,x,y1+4,'#93A3B5'); t(x,y1+23,k,14,'#566779','middle')
 if all(not sum(r) for r in rows):
  line(x0,y1,x1,y1,'#485a6f',3); t((x0+x1)/2,Y(18),'Все три кривые совпадают: 0% на каждом шаге',16,'#485a6f','middle','700')
 else:
  for i in [0,1,2]:
   points=' '.join(f'{X(k):.2f},{Y(100*a[i]/192):.2f}' for k,a in enumerate(rows,1))
   s.append(f'<polyline points="{points}" fill="none" stroke="{colors[i]}" stroke-width="3.1" stroke-dasharray="{dashes[i]}" stroke-linejoin="round" stroke-linecap="round"/>')
  for i in range(3):
   for k in [16,32,48,64]:
    v=rows[k-1][i]
    if v: s.append(f'<circle cx="{X(k):.2f}" cy="{Y(100*v/192):.2f}" r="3" fill="{colors[i]}"/>')
 t((x0+x1)/2,504,'Внутренний шаг модели',17,align='middle',weight='700')
 t(48,548,'64 пары × 3 набора весов на метод · одна траектория, без перезапусков',15,'#566779')
 s.append('</g></svg>')
 f=out/f'xor-chain-{h}.svg'; f.write_text('\n'.join(s))
 subprocess.run(['rsvg-convert','-w','1440','-o',str(f.with_suffix('.png')),str(f)],check=True)
 print(h,rows[-1], [max(r[i] for r in rows) for i in range(3)])
