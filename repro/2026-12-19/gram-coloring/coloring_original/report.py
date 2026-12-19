"""Render the local study and append the paired experiment when its full summary exists."""
from pathlib import Path
import json, os, sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

HERE=Path(__file__).resolve().parent
segments=HERE.parent/'coloring_segments'
combined=(segments/'summary.csv').is_file()
total_pages=6 if combined else 4
data=json.loads((HERE/'results.json').read_text())
d8=data['8']
d10=data['10']
fonts=Path(os.environ.get("LOCAL_REPORT_FONTS","/System/Library/Fonts/Supplemental"))
for name,file in (('a','Arial'),('b','Arial Bold'),('s','Georgia')):
    fm.registerFont(TTFont(name,str(fonts/(file+'.ttf'))))
dest=Path(os.environ.get('LOCAL_REPORT_DEST',HERE.parent/'pdf'/'SAPFIR_05A_coloring_local.pdf'))
dest.parent.mkdir(exist_ok=True)
c=Canvas(str(dest),pagesize=A4,pageCompression=1)
c.setTitle('Трёхцветная раскраска графов • Локальные эксперименты с EBR, TRM и STRM')
c.setAuthor('SAPFIR · 05А')
W,H=A4
L,R=39,W-39
ink='#172F43'; teal='#006F67'; mint='#E8F4F1'; red='#BE3A35'; soft='#536777'; rule='#CBD8DC'; white='#FFFFFF'; fog='#F2F6F8'
def box(x,t,w,h,fill):
    c.setFillColor(HexColor(fill)); c.rect(x,H-t-h,w,h,stroke=0,fill=1)
def line(x,y,x2,y2,col=rule,w=.6):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w); c.line(x,H-y,x2,H-y2)
def tx(x,t,s,fs=10,f='a',col=ink,align='l',limit=None):
    width=fm.stringWidth(s,f,fs)
    if limit is not None and width>limit+.1: raise ValueError(f'Overflow {width:.1f} > {limit:.1f}: {s}')
    if align=='c': x-=width/2
    if align=='r': x-=width
    if x<L-2 or x+width>R+2: raise ValueError(f'Outside margins {x} {width} {s}')
    c.setFont(f,fs); c.setFillColor(HexColor(col)); c.drawString(x,H-t,s)
    return width
def para(y,s,x=L,w=R-L,fs=10.6,lead=14.7,col=ink,f='a',end=None):
    lines=[]
    for word in s.split(' '):
        if not lines or fm.stringWidth(lines[-1]+' '+word,f,fs)>w: lines.append(word)
        else: lines[-1]+=' '+word
    for v in lines:
        tx(x,y,v,fs,f,col,limit=w)
        y+=lead
    if end is not None and y-lead>end: raise ValueError(f'Overrun {y-lead} past {end}: {s}')
    return y
def head(n,section,title):
    c.bookmarkPage(f'original-{n}')
    c.addOutlineEntry(title,f'original-{n}')
    tx(L,36,'SAPFIR    /    05А',9.4,'b',teal)
    tx(R,36,section,9.1,'b',soft,'r')
    line(L,46,R,46,teal,1.05)
    tx(L,83,title,25.5,'s',limit=R-L)
    line(L,797,R,797)
    tx(L,816,'GRAM    /    Раскраска графов    /    Локальные эксперименты на CPU',8.5,'a',soft)
    tx(R,816,f'{n}   /   {total_pages}',9,'b',teal,'r')
def sub(t,s):
    tx(L,t,s,15.2,'b',ink)
def pc(v): return f'{v:.1f}'.replace('.',',')
def mean(v,sd): return f'{pc(v)} ± {pc(sd)}'
def source(x,y,title,url):
    w=tx(x,y,title,9.0,'b',teal)
    line(x,y+1.9,x+w,y+1.9,teal,.45)
    c.linkURL(url,(x,H-y-3,x+w,H-y+10),relative=0,thickness=0)
    return x+w+20
head(1,'01    /    ИСХОДНОЕ СРАВНЕНИЕ','Трёхцветная раскраска графов')
para(112,'Когда структуры тестовых графов не встречались при обучении, лучший результат среди компактных моделей показала STRM. Она верно раскрасила в среднем 33,2% графов на 8 вершинах и 36,1% на 10.',fs=12.4,lead=17.4,end=150)
sub(184,'Сколько графов удалось раскрасить')
para(204,'В тесте 255 графов на 8 вершинах и 192 на 10. Во всех сериях мы засчитывали любую раскраску, если все вершины получили цвет из палитры, а концы каждого ребра различались по цвету.',fs=10.5,end=234)
box(L,241,R-L,36,ink)
for x,s1,s2 in [(L+9,'Вершин',''),(L+60,'Модель',''),(L+137,'Обычное','обучение, %'),(L+222,'Случайные','подвыборки, %'),(L+323,'Без общих','структур, %'),(L+425,'Разница,','п. п.')]:
    tx(x,256 if s2 else 262,s1,9.3,'b',white)
    if s2: tx(x,268,s2,9.3,'b',white)
for i,n in enumerate(['8','10']):
    for j,m in enumerate(['EBR','TRM','STRM']):
        r=data[n]['compact'][m]; y=277+(3*i+j)*27
        if m=='STRM': box(L,y,R-L,27,mint)
        if j==0 and i: line(L,y,R,y,teal,1)
        if j==1: line(L,y,R,y)
        tx(L+10,y+17.5,n,10.5,'b',soft)
        tx(L+60,y+17.5,m,10.5,'b',teal if m=='STRM' else ink)
        tx(L+188,y+17.5,pc(r['standard']),10.5,align='r')
        tx(L+294,y+17.5,mean(r['draw'],r['draw_sd']),10.5,align='r')
        tx(L+386,y+17.5,mean(r['strict'],r['strict_sd']),10.5,'b' if j==2 else 'a',teal if j==2 else ink,'r')
        tx(L+454,y+17.5,pc(r['gap']),10.4,'b',ink,'r')
        box(L+464,y+10,43*r['gap']/12.55,7,teal)
line(L,439,R,439)
para(456,'После ± указано стандартное отклонение пяти средних по разбиениям. На каждом разбиении усредняли три запуска. Из результата случайной серии вычли результат серии без общих структур до округления.',fs=9.4,lead=13.2,col=soft,end=485)
sub(511,'Как устроено сравнение')
para(533,'В обычной обучающей выборке было 1 853 графа на 8 вершинах и 1 388 на 10. Из неё мы пять раз случайно выбирали по 98 и 319 графов соответственно. В пяти строгих разбиениях того же размера из обучения и валидации исключили все структуры из теста. Два графа имеют одну структуру, если их можно совместить перенумерацией вершин.',end=587)
para(608,'Все три модели получали одинаковые графы, по одной целевой раскраске и одинаковые последовательности пакетов. Для каждого разбиения использовали три инициализации (11, 29 и 53), 960 обновлений AdamW по 48 примеров и четыре шага вывода. Оценивали финальные веса, по одному ответу на граф. Каждому размеру графа соответствовали отдельные веса.',end=661)
box(L,677,R-L,102,mint)
tx(L+13,698,'Что ограничивает вывод',11.6,'b',teal)
para(717,'Во всех пяти строгих выборках повторяются 83 из 98 графов на 8 вершинах и 279 из 319 на 10. Состав и частоты структур меняются, тест остаётся общим. Поэтому разница средних не измеряет чистый эффект запоминания. У TRM на 10 вершинах разница всего 0,1 п. п. при разбросе между разбиениями 1,6 и 2,0 п. п.',x=L+13,w=R-L-26,fs=10.3,lead=14.4,end=767)
c.showPage()
head(2,'02    /    ОРИГИНАЛЬНЫЙ EBR','Оригинальный EBR на CPU')
para(110,'С TRM и STRM мы сравнивали компактный EBR. На оригинальной модели отдельно проверили перенос состояния при обучении и точность готовых весов.',fs=12,lead=16.5,end=145)
sub(176,'Чем различаются настройки')
box(L,189,R-L,24,ink)
for x,t in [(L+9,'Настройка'),(L+198,'Исходный компактный EBR'),(L+355,'EBR в статье')]:
    tx(x,205,t,10,'b',white)
setting=[
 ('Ширина / параметры','32 / около 30 тыс.','512 / около 7,1 млн'),
 ('Сегменты × шаги при выводе','1 × 4','до 4 × 21'),
 ('Шаги с градиентом за сегмент','2','7'),
 ('Обновления × размер пакета','960 × 48','70 000 × 768'),
 ('Перенос между обновлениями','Нет','Да, до остановки'),
 ('Обратный SXM и зашумлённый старт','Выключены','Включены')]
for j,(key,compact,author) in enumerate(setting):
    y=213+j*21
    if j%2==0: box(L,y,R-L,21,fog)
    for x,s,w in [(L+9,key,185),(L+198,compact,153),(L+355,author,155)]:
        tx(x,y+14,s,9.95,'a',ink,limit=w)
line(L,339,R,339)
sub(366,'Перенос состояния подтверждён в коротком запуске')
p8,p10=d8['pilot'],d10['pilot']
assert all(p['carried_and_verified']==384 and p['segment_histogram']==[128]*4 for p in (p8,p10))
para(386,f'В каждом запуске с нуля мы сделали 32 обновления по 16 примеров на CPU в формате float32. Модель для 8 вершин увидела {p8["train_graphs_used"]} разных графа, модель для 10 вершин — {p10["train_graphs_used"]} граф. В каждом запуске проверили 384 перехода между сегментами. Модель сохраняла состояние для того же графа, а градиент через границу сегментов не проходил.',fs=10.4,lead=14.1,end=435)
para(452,'Мы остановились на этапе разогрева и не оценивали точность этих весов. Для полного обучения авторы указывают 5 и 8 часов на одной NVIDIA H200. Такого ресурса у нас не было. Выделить влияние переноса состояния на точность по этим запускам нельзя.',fs=10.25,lead=14.1,end=485)
sub(511,'Готовые веса на стандартном тесте GRAM')
para(531,'С весами авторов EBR дал 765 верных ответов из 765 на 8 вершинах (100%) и 574 из 576 на 10 (99,65%). Для каждого графа провели три старта с неизменными весами. Брали один ответ на шаге 84 без выбора из 20 попыток. Жадный алгоритм DSATUR за один проход решил все 447 графов.',fs=10.4,lead=14.1,end=565)
def example(x,y,colors,edges,k):
    pos=[(-33,-36),(-67,-19),(1,-40),(-29,34),(-25,-1),(15,-17),(15,18),(75,0),(-67,15),(48,0)]
    coords=[(x+(u-4)*.945,y+v*.93) for u,v in pos]
    err=[]
    for i,j in edges:
        bad=colors[i]==colors[j]
        if bad: err.append((i,j))
        line(*coords[i],*coords[j],red if bad else '#91A3AB',3.9 if bad else 1.25)
    for i,(u,v) in enumerate(coords):
        c.setFillColor(HexColor(('#275D91','#D69320','#177F72')[colors[i]]))
        c.setStrokeColor(HexColor(white)); c.setLineWidth(.9)
        c.circle(u,H-v,7.7,fill=1,stroke=1)
        tx(u,v+2.9,str(i),8.6,'b',ink if colors[i]==1 else white,'c')
    assert err==[[],[(5,6)],[(6,9)]][k]
    label='верно' if not err else 'конфликт %d–%d'%err[0]
    tx(x,y+57,f'Старт {k}  ·  {label}',9.7,'b',teal if not err else red,'c')
g=d10['graph135']
for k,xx in enumerate((L+80,W/2,R-80)):
    example(xx,619,g['colors'][k],g['edges'],k)
para(698,'Обе ошибки пришлись на граф с индексом 135. Красным выделено ребро с одинаковыми цветами на концах. Пример выбран после проверки. Нумерация вершин начинается с нуля.',fs=9.4,lead=12.4,col=soft,end=714)
para(736,'В полном обучающем наборе GRAM есть аналоги 251 из 255 графов на 8 вершинах и 181 из 192 на 10 с точностью до перенумерации. По готовым весам нельзя судить о качестве EBR на строгих разбиениях.',fs=10.35,lead=13.7,end=766)
xx=L
for label,url in [('Статья, табл. A.2–A.3','https://arxiv.org/html/2611.08977v1'),('Код EBR','https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30'),('Веса EBR','https://huggingface.co/wxingxu/ebr/tree/da0172a51409281079094bb5f6d19b5bdc1c44bb/graph-coloring'),('Данные GRAM','https://huggingface.co/datasets/CUN-bjy/graph-coloring/tree/08d5f1f8791a532cfb48fac88660e285fc72d857')]:
    xx=source(xx,783,label,url)
c.showPage()
from line_charts import append
append(c,data,head,tx,para,sub,box,line,H,L,R)
if combined:
    sys.path.insert(0,str(HERE.parents[3]/'scripts'))
    from report_coloring_segments import render
    render(segments,dest,fonts,canvas=c)
c.save()
print(dest)
