#!/usr/bin/env python3
"""Translate presentation text only: all measured points and SVG geometry stay exact."""
from pathlib import Path
import hashlib, json, sys, xml.etree.ElementTree as T
T.register_namespace('', 'http://www.w3.org/2000/svg')
ROOT, OUT = map(Path, sys.argv[1:]); sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
D={
 'R26: exact chain pairs and the distant-bit diagnostic':'R26: полные пары цепочек и правильный дальний бит',
 'One fit seed (29), i2560, random-only training. Test pairs differ only in the first RHS; the same cases are used across arms.':'Один seed 29, i2560, обучение только на случайных формулах. В парах меняется только первая правая часть.',
 'One-state InfiLoop-style adaptation':'Односостоянийная адаптация InfiLoop',
 'K128 primary (prelocked)':'K128 задан заранее',
 'Both complete assignments correct':'Обе версии решены целиком',
 'K128, exact counts':'K128, точные числа',
 'Zero at every measured K':'Ноль на всех измеренных K',
 'Both distant bits correct (diagnostic, not full solutions)':'Оба дальних бита верны (не полные решения)',
 'Actual recurrence count K · points only at the 9 measured caps':'Реальные шаги K · только 9 измеренных точек',
 '192 matched pairs per depth. Both original and flipped versions must be right. Panel rates never combine depths or cases.':'192 пары на длину: обе версии должны быть верны. Результаты разных длин не объединяем.',
 'R26: exact solutions on fresh random problems':'R26: полные решения на новых случайных формулах',
 'One fit seed (29), i2560. All three fitted from scratch on n12/m18 random formulas with 0 active givens.':'Один seed 29, i2560. Все три модели обучены с нуля на случайных n12/m18 без данных активных битов.',
 '0 active givens at test':'0 битов дано на тесте',
 '4 active givens at test':'4 бита дано на тесте',
 '8 active givens at test':'8 битов дано на тесте',
 'All nonzero observations':'Все ненулевые точки',
 'STRM: 1/192 at K16':'STRM: 1/192 при K16',
 'Attention EBR: 1/192 at K16':'Attention EBR: 1/192 при K16',
 'STRM: 1/192 at K8,160; 2/192 at K16,128':'STRM: 1/192 при K8,160; 2/192 при K16,128',
 'Attention EBR: 1/192 at K8,16,24,32,48,128,160':'Attention EBR: 1/192 при K8,16,24,32,48,128,160',
 'One-state: 1/192 at K8':'Адаптация InfiLoop: 1/192 при K8',
 'Actual recurrence count K · all 9 measured caps shown as points':'Реальные шаги K · показаны все 9 измеренных точек',
 '192 matched formulas per view; repeated across arms. Coincident symbols are equal counts. Copying restores only original givens.':'192 формулы на режим видимости, те же у всех моделей. Совпадающие отметки — равные числа. Восстановлены только данные биты.',
}
PAIRS=(('R26-s29-held-random-exact-to-K160.svg','05-r26-held-random.ru.svg'),('R26-s29-held-chain-pairs-to-K160.svg','06-r26-held-chains.ru.svg'))
proof=[]
for src,dst in PAIRS:
 p=ROOT/src; a=T.parse(p); changed=0
 for el in a.iter():
  if el.tag.rsplit('}',1)[-1]=='text' and el.text in D:
   el.text=D[el.text]; changed+=1
 q=OUT/dst; a.write(q,encoding='utf-8',xml_declaration=True)
 old=list(T.parse(p).iter()); new=list(T.parse(q).iter()); assert len(old)==len(new) and changed>=14
 assert all(x.tag==y.tag and x.attrib==y.attrib and x.tail==y.tail and y.text==(D.get(x.text,x.text) if x.tag.rsplit('}',1)[-1]=='text' else x.text) for x,y in zip(old,new,strict=True))
 proof.append({'input':src,'input_sha256':sha(p),'svg':dst,'svg_sha256':sha(q),'changed_text_nodes_only':changed})
print(json.dumps(proof,indent=2,ensure_ascii=False))
