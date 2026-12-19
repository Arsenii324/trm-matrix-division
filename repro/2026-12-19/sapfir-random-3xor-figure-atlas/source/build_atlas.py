#!/usr/bin/env python3
"""Assemble observed plot PNGs byte-checked into a bookmarkable, page-per-plot PDF."""
from pathlib import Path
import argparse, hashlib, io, json
import fitz
from PIL import Image
from matplotlib import font_manager

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rgb(p):
    with Image.open(p) as im:
        return im.size, im.convert('RGB').tobytes()

def compose(source, output):
    m=json.loads(source.read_text()); pages=m['pages']; assert len(pages)==6
    pick=[(source.parent/p['image']).resolve(strict=True) for p in pages]
    assert len(set(pick))==6 and all(sha(img)==p['sha256'] for img,p in zip(pick,pages,strict=True))
    pdf=fitz.open(); bookmarks=[]
    font=Path(font_manager.findfont('DejaVu Sans',fallback_to_default=False)).read_bytes()
    W=952; inset=16; top=29; lower=26
    for n,(item,path) in enumerate(zip(pages,pick,strict=True),start=1):
        dim,_=rgb(path); chartw=W-2*inset; charth=chartw*dim[1]/dim[0]; h=top+charth+lower
        page=pdf.new_page(width=W,height=h)
        page.insert_font(fontname='Atlas',fontbuffer=font)
        page.draw_line((inset,23),(W-inset,23),width=.45,color=(.79,.83,.88))
        page.insert_text((inset,17),'SAPFIR  /  '+item['heading'],fontname='Atlas',fontsize=10,color=(.18,.27,.39))
        page.insert_text((W-54,17),f'{n} / {len(pages)}',fontname='Atlas',fontsize=10,color=(.18,.27,.39))
        page.insert_image(fitz.Rect(inset,top,W-inset,top+charth),filename=str(path),keep_proportion=True)
        foot=top+charth+16
        page.insert_text((inset,foot),item['caption'],fontname='Atlas',fontsize=9.6,color=(.19,.28,.39))
        if item.get('link'):
            page.insert_text((W-152,foot),item['link_label'],fontname='Atlas',fontsize=9.6,color=(.08,.35,.60))
            page.insert_link({'kind':fitz.LINK_URI,'from':fitz.Rect(W-153,foot-11,W-inset,foot+1),'uri':item['link']})
        bookmarks.append([1,item['bookmark'],n])
    pdf.set_toc(bookmarks)
    pdf.set_metadata(dict(title='SAPFIR: графики результатов с дополнениями',subject='R25 CPU held, R25 T4 V3, R26 held',author='SAPFIR'))
    pdf.save(output,garbage=4,deflate=True); pdf.close()
    proof=[]
    with fitz.open(output) as reopened:
        assert len(reopened)==6 and reopened.get_toc()==bookmarks
        for i,(page,path) in enumerate(zip(reopened,pick,strict=True)):
            pics=page.get_images(full=True); assert len(pics)==1
            observed=reopened.extract_image(pics[0][0])['image']
            assert rgb(io.BytesIO(observed))==rgb(path), 'chart pixels changed in PDF'
            link=pages[i].get('link'); assert len(page.get_links())==int(bool(link))
            if link: assert page.get_links()[0]['uri']==link and pages[i]['link_label'] in page.get_text()
            assert 'SAPFIR' in page.get_text()
            proof.append({'page':i+1,'unchanged_image_pixels':True,'figure_sha256':sha(path),'pixel_size':list(rgb(path)[0]),'uri_link_verified':None if not link else True})
    return {'pdf_sha256':sha(output),'pdf_bytes':output.stat().st_size,'input_manifest_sha256':sha(source),'pages':proof}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('manifest',type=Path); ap.add_argument('output',type=Path); v=ap.parse_args()
    print(json.dumps(compose(v.manifest,v.output),indent=2,ensure_ascii=False))
