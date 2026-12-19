#!/usr/bin/env python3
"""Render existing localized vector charts; no regenerated data or revised geometry."""
from pathlib import Path
import hashlib,sys
import fitz
root=Path(sys.argv[1])
for stem,w in (('05-r26-held-random',2680),('06-r26-held-chains',2900)):
 p=root/f'{stem}.ru.svg'; q=p.with_suffix('.png')
 with fitz.open('svg',p.read_bytes()) as d:
  page=d[0]; assert page.rect.width*2==w
  h=page.get_text(); assert '192' in h and 'K128' in h and 'Реальные шаги K' in h
  for word in page.get_text('words'): assert word[0]>=-1 and word[2]<=page.rect.width+1 and word[1]>=-1 and word[3]<=page.rect.height+1,(p,word)
  page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(q)
 print(q.name,hashlib.sha256(q.read_bytes()).hexdigest())
