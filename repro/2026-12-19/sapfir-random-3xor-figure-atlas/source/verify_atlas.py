#!/usr/bin/env python3
"""Check archived figure pixels, public links and aggregated counts without a model."""
import csv
from decimal import Decimal
import hashlib
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import fitz
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'source'
PDF=ROOT/'SAPFIR-random-3XOR-figure-atlas.pdf'
PUBLIC_PREFIX='https://github.com/Arsenii324/trm-matrix-division/'
R26_CAPS={8,16,24,32,48,64,96,128,160}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reader(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def rgb(p):
    with Image.open(p) as bitmap:
        return bitmap.size,bitmap.convert('RGB').tobytes()

def verify_counts():
    e10=reader(SRC/'E10-RANDOM-FIT-ONLY-CURVES.csv')
    parent=reader(ROOT.parent/'e10-data-only-fixed16'/'results'/'exact_by_K.csv')
    assert len(e10)==len(parent)==22
    assert e10==[{'K':r['K'],'N':r['N_per_cell'],'random_test':r['random_fit_random_test'],
                  'chain_test':r['random_fit_chain_test']} for r in parent]
    rec=json.loads((SRC/'E10-RANDOM-FIT-PLOT-RECEIPT.json').read_text())
    assert sha(SRC/'E10-RANDOM-FIT-ONLY-CURVES.csv')==rec['csv_sha256']
    assert sha(ROOT/'figures'/'STRM-random-only-fixed16.png')==rec['png_sha256']
    t4rec=json.loads((SRC/'T4-PLOT-RECEIPT.json').read_text())
    t4=(SRC/t4rec['published_counts']).resolve()
    assert sha(t4)==t4rec['published_counts_sha256']
    assert sha(ROOT/'figures'/t4rec['png'])==t4rec['png_sha256']
    t4rows=reader(t4)
    t4keys={(r['role'],r['actor'],int(r['seed']),int(r['pins']),int(r['K'])) for r in t4rows}
    assert t4keys=={(role,actor,seed,pin,k) for role,ks in t4rec['measured_K_by_role'].items()
                   for actor in ('strm','attention','pairs') for seed in (11,29)
                   for pin in (0,8,16) for k in ks}
    assert len(t4rows)==len(t4keys)==180 and all(int(r['n'])==288 and
        0<=int(r['full'])<=288 for r in t4rows)
    all_k=reader(SRC/'R26-HELD-ALL-K.csv')
    assert len(all_k)==3024
    assert set(all_k[0])=={'cohort','fit_seed','fit_age','arm','role','snapshot',
                           'view_or_paired','K','metric','geometries','success','denominator','percent'}
    keyed={}
    for r in all_k:
        assert r['cohort']=='held-s29-i2560-v1'
        assert (r['fit_seed'],r['fit_age'],r['geometries'])==('29','2560','192')
        assert r['arm'] in {'strm','attention','paper-one-axis'}
        assert r['role'] in {'random','chain-H6','chain-H12','chain-H18','chain-H24'}
        assert r['snapshot'] in {'raw_argmax','original_given_copy_only'}
        assert int(r['K']) in R26_CAPS
        n,d=int(r['success']),int(r['denominator'])
        assert d>=192 and 0<=n<=d
        assert abs(Decimal(r['percent'])-100*Decimal(n)/d)<Decimal('1e-10')
        key=tuple(r[k] for k in ('snapshot','arm','role','view_or_paired','K','metric'))
        assert key not in keyed
        keyed[key]=n,d
    plotted=reader(SRC/'R26-PLOTTED-POINTS.csv')
    assert len(plotted)==297
    # Match the chart subset to both the sealed aggregate and each plotted SVG marker.
    pmap={}
    models={'strm':'Graph STRM','attention':'Graph Attention EBR',
            'paper-one-axis':'One-state InfiLoop-style adaptation'}
    for r in plotted:
        k=('original_given_copy_only',r['arm'],r['role'],r['view'],r['K'],r['metric'])
        n,d=int(r['success']),int(r['denominator'])
        assert keyed[k]==(n,d) and d==192
        assert abs(Decimal(r['percent'])-100*Decimal(n)/d)<Decimal('1e-20')
        marker=f"{models[r['arm']]} · {r['role']} · {r['view']} · {r['metric']} · K{r['K']}: {n}/{d}"
        assert marker not in pmap
        pmap[marker]=r['role']
    for name in ('05-r26-held-random.ru.svg','06-r26-held-chains.ru.svg'):
        plain=(ROOT/'figures'/name).read_text()
        assert 'href=' not in plain and '<script' not in plain and '<!DOCTYPE' not in plain
        nodes=list(ET.fromstring(plain).iter('{http://www.w3.org/2000/svg}title'))
        want={s for s,role in pmap.items() if (role=='random')==('random' in name)}
        assert len(nodes)==1+len(want) and {e.text for e in nodes[1:]}==want
    return {'standalone_points':2*len(e10),'t4_train_dev_rows':len(t4rows),
            'r26_s29_aggregate_rows':len(all_k),'r26_s29_plotted_points':len(plotted)}

def verify_pdf():
    manifest=SRC/'atlas-pages.json'
    pages=json.loads(manifest.read_text())['pages']
    proof=[]
    with fitz.open(PDF) as doc:
        assert len(doc)==len(pages)==6
        assert not doc.is_encrypted and doc.embfile_count()==0 and not doc.is_form_pdf
        assert doc.metadata['author']=='SAPFIR'
        assert doc.get_toc()==[[1,row['bookmark'],i] for i,row in enumerate(pages,1)]
        for i,(page,row) in enumerate(zip(doc,pages,strict=True),1):
            p=(SRC/row['image']).resolve()
            assert sha(p)==row['sha256']
            image=page.get_images(full=True)
            assert len(image)==1 and page.first_annot is None and page.first_widget is None
            expected=rgb(p)
            embedded=doc.extract_image(image[0][0])['image']
            assert rgb(BytesIO(embedded))==expected
            links=page.get_links()
            assert len(links)==int(bool(row['link']))
            if links:
                assert row['link'].startswith(PUBLIC_PREFIX)
                assert links[0]['kind']==fitz.LINK_URI and links[0]['uri']==row['link']
            proof.append({'page':i,'pixels_unchanged':True,'figure_sha256':sha(p),
                          'pixel_size':list(expected[0]),'public_uri':row['link']})
    return {'pdf_sha256':sha(PDF),'pdf_bytes':PDF.stat().st_size,
            'atlas_manifest_sha256':sha(manifest),'pages':proof}

if __name__=='__main__':
    print(json.dumps({'counts':verify_counts(),'atlas':verify_pdf()},indent=2,ensure_ascii=False))
