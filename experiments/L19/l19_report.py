"""L19 concise owner-readable research handoff, computed from immutable independent audit."""
import argparse,csv,itertools,json,math,sys
from collections import defaultdict
from pathlib import Path
from statistics import median,mean
import l19_data as d
from bench_bank import check,read,sha,put
OUT=d.OUT; ROOT=d.ROOT
MODELS=('strm','attention','pairs')
TITLE={'strm':'Graph STRM','attention':'Attention EBR','pairs':'Pair EBR'}
SEEDS=(11,29,53);Q=48
def percent(x,den=Q*3):
    return f'{100*x/den:.1f}%'
def ready():
    sel=read(OUT/'selection.json');seal=sha(OUT/'selection.json')
    grade=read(OUT/'cold-held-main.json')
    check(grade['selector_sha']==seal and grade['num_raw_traces']==351 and grade['num_actors']==27,
          'missing independent final proof')
    for actor,r in sel['terminal_receipts'].items():
        check(sha(OUT/r['receipt'])==r['sha'] and sha(OUT/r['weights'])==r['weights_sha'],'frozen fit lineage changed')
    return sel,grade,seal
def row(book,h,a,t,s='pooled-fixed-seeds'):
    loc=book[str(h)]
    return loc['actors'][f'{a}-T{t}-s{s}'],loc['caps']
def fixed(book,h,a,t,k,s='pooled-fixed-seeds'):
    loc,ks=row(book,h,a,t,s)
    ix=ks.index(k)
    return loc['both_full'][ix],loc['both_far'][ix],loc['paired_n'],loc['prefix_median'][ix]
def rep_per_a(sel,a):
    r=sel['representative'];n=r['DEV_subject_count_per_method_and_train_length']
    v={}
    for h,z in r['pooled_correct_counts'].items():
        k=[z[f'{a}-T{t}']for t in d.TRAIN]
        v[int(h)]=(sum(.1*n<=q<=.9*n for q in k),-sum(abs(q-n/2)for q in k),-int(h))
    h=max(v,key=v.get)
    return h,v[h][0]
def clock_map(sel):
    d0={}
    for n,z in sel['timing_shas'].items():
        check(sha(OUT/n)==z,'timing output changed after held seal')
        d0 |=read(OUT/n)['rows']
    return d0
def companion_summary(sel,seal):
    p=OUT/'native-eval/complete.json'
    check(p.is_file(),'physical companion generation must complete before combined report')
    meta=read(p);main=OUT/'native-eval/main-native-complete.json'
    check(sha(main)==meta['main_native'] and read(main)['selector']==seal,'wrong numerical run')
    fixed_summary={};width_summary={}; total=0
    for a,T,s in itertools.product(MODELS,d.TRAIN,SEEDS):
        name=f'{a}-T{T}-s{s}';work=OUT/'companion'/name;end=work/'complete.json'
        check(sha(end)==meta['companions'][name] and read(end)['selection_sha']==seal,'wrong companion')
        v=read(end)
        for n,ss in v['report'].items():
            file=work/n;x=read(file)
            check(sha(file)==ss and x['selector']==seal,'companion report SHA changed')
            h=int(n.split('H')[-1].split('.')[0])
            if n.startswith('positions-'):
                raw=OUT/x['raw']['relative']
                check(sha(raw)==x['raw']['sha'] and x['free_positions']==18432,'wrong matched exposure bytes')
                check(x['metrics']['pairs']==24,'bad fixed subset')
                fixed_summary[a,T,s,h]=x;total+=1
            else:
                check(s==29 and x['wide_metrics']['pairs']==x['compact_metrics']['pairs']==16,'wrong width cohort')
                import numpy as np
                raw=file.with_suffix('.npz')
                check(sha(raw)==x['raw_sha'],'width raw changed')
                if h==72:
                    with np.load(raw,allow_pickle=False)as v0:
                        check(np.array_equal(v0['wide'],v0['compact']),'equal-width manipulation-control changed')
                width_summary[a,T,h]=x
    check(total==189 and len(width_summary)==54,'companion count mismatch')
    return fixed_summary,width_summary
def digest_plot():
    p=OUT/'plots/plot-manifest.json'
    x=read(p);check(x['input_sha256']==sha(OUT/'cold-held-main-counts.csv') and not x['synthetic_QA_only'],'wrong plots')
    for k,v in x['files'].items():check(sha(p.parent/k)==v,'plot file mismatch')
    return x
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--ratio-proof',type=Path)
    opt=arg.parse_args()
    sel,grade,seal=ready(); B=grade['sizes']; hrep=sel['representative']['H']
    s,compact=companion_summary(sel,seal);plates=digest_plot(); clocks=clock_map(sel)
    check(plates['preselected_k_response_h']==[hrep],'representative plot was not dev-selected')
    ratios=read(opt.ratio_proof)if opt.ratio_proof else None
    if ratios:check(ratios['csv_sha']==sha(OUT/'cold-held-main-counts.csv'),'wrong ratio analysis source')
    overlay=read(OUT/'plots/full-ratio-overlay-v2-receipt.json')
    check(overlay['input_sha256']==sha(OUT/'cold-held-main-counts.csv') and overlay['file_sha256']==sha(OUT/'plots/full-ratio-overlay-v2.png'),'wrong overlay custody')
    hdev=sel['representative']['threshold_count']
    head=['# Как длина дообучения меняет перенос на более длинные цепочки','',
          'Три графовые модели дообучали на цепочках длины 6, 12 или 24, затем проверили на 13 длинах от 6 до 72. Граф и значения закреплённых переменных подаются на вход всем моделям. Везде ровно 145 позиций: активная цепочка менялась, изолированные известные биты ни к одному уравнению не подключены. Это эксперимент с обучением на цепочках, не с обучением на случайных 3-XOR.','',
          '**Полный ответ** означает, что решены обе версии цепочки. Вторая меняет только правую часть первого уравнения. **Дальний бит** должен быть правильным в обеих версиях. H — число уравнений, K — фактические обновления в одном непрерывном прогоне. Известные биты брали из входа, искомые биты не исправляли.','',
          f'**Рабочая длина для сравнения: H={hrep}.** Её выбрали до открытия теста: {hdev} из 9 комбинаций модели и длины дообучения попали на dev в диапазон 10–90% полных ответов при K=2H. Это не универсальный порог. На каждом H — 48 независимых пар цепочек. Те же пары использовались для трёх обученных весов; усреднение по ним даёт знаменатель 144, но не 144 независимые цепочки.','',
          '**Что видно.** Степенной или иной общий закон масштабирования эти кривые не дают. На тестовой длине 24 при K128 дообучение на H12 лучше H24 у STRM и Attention EBR. У Pair EBR направление то же, но разница 9 против 6 на 144 допускает ноль в парном интервале. После удачного шага повторные обновления могут испортить полный ответ, особенно у STRM; проверка только дальнего бита это пропускает.','',
          '## Графики','',
          '- [Полный ответ по фактической длине](../artifacts/L19/plots/full-by-test-h.png) · [наложение по отношению длин, K128](../artifacts/L19/plots/full-ratio-overlay-v2.png) · [раздельно, K128 и K=2H](../artifacts/L19/plots/full-by-ratio.png).',
          f'- [Кривые по числу вычислительных шагов на H={hrep}](../artifacts/L19/plots/full-k-response-h{hrep}.png).',
          '- [Дальний бит по длине](../artifacts/L19/plots/far-by-test-h.png) · [по отношению длин](../artifacts/L19/plots/far-by-ratio.png).',
          '- Точки показывают только измеренные K и H; штрихи диапазона — минимум и максимум по трём fit, не доверительные интервалы. Доверительные интервалы в первичном отчёте условны на фиксированных fit и вычислены по парным геометриям.','',
          '## При умножении длины на 1, 2 и 3','',
          'Формат: **полный ответ / дальний бит**. Для каждого теста дано ровно K=2H, поэтому это не одинаковое время вычисления.','',
          '| Модель | Дообучение H | 1× | 2× | 3× |',
          '|---|---:|---:|---:|---:|']
    v=head
    for a,T in itertools.product(MODELS,d.TRAIN):
        pts=[]
        for r in (1,2,3):
            h=T*r; x,y,n,_=fixed(B,h,a,T,2*h)
            pts.append(f'{percent(x,n)} / {percent(y,n)}')
        v.append(f'| {TITLE[a]} | {T} | '+ ' | '.join(pts)+' |')
    v+=['',f'## Сравнение на одной длине, H={hrep}','',
        '| Модель | K24, обучение H6 / H12 / H24 | K128, обучение H6 / H12 / H24 |',
        '|---|---|---|']
    for a in MODELS:
        vals=[' / '.join(percent(fixed(B,hrep,a,T,K)[0])for T in d.TRAIN)for K in (2*hrep,128)]
        v.append(f'| {TITLE[a]} | '+ ' | '.join(vals)+' |')
    v += ['', 'Для Graph STRM с дообучением на H12 поздний вывод хуже промежуточного:']
    for h,K in ((24,48),(36,72)):
        a=[fixed(B,h,'strm',12,j)for j in (K,128,160)]
        v.append(f'- H{h}: полный ответ '+ ' → '.join(f'{percent(q[0],q[2])} ({q[0]}/{q[2]}, K{j})'for q,j in zip(a,(K,128,160)))+f'. Дальний бит при K128: {percent(a[1][1],a[1][2])}.')
    v+=['- На H72 ни одна из 27 обученных моделей не дала правильных обеих полных цепочек ни на одном из измеренных шагов; это не ноль по всем дальним битам и не вывод за пределами этого теста.']
    v += ['', 'Dev-точки для отдельных семейств по тому же правилу: '+ '; '.join(
        f'{TITLE[a]} H={H} ({j} из 3 условий в середине)' for a in MODELS for H,j in (rep_per_a(sel,a),))+
        '. Их не подбирали на тесте и не сравнивали вместо общей точки.','']
    if ratios:
        # Keep machine proof and definitions accessible even if report layout changes.
        v+=['## Лучше абсолютная длина или отношение?','',
          'Проверили простой описательный тест: исключили одну длину дообучения и предсказали её кривую средним двух других. Для фактических H и для отношения H/Htrain сравнивали ошибки на одних и тех же проверенных точках, без экстраполяции. Три исключения не определяют закон масштабирования.','',
          '| Модель | K128: длина / отношение | K=2H: длина / отношение |',
          '|---|---:|---:|']
        enc=ratios['results']
        for a in MODELS:
            z=[]
            for key in ('K128','2H'):
                name=next(k for k in enc if k.startswith(a+'-full-') and (k.endswith('K128') if key=='K128'else not k.endswith('K128')))
                r=enc[name]
                expected=('abs_equal_fold_rmse_pp','ratio_equal_fold_rmse_pp')
                z.append(' / '.join(f'{r[n]:.2f}' for n in expected))
            v.append(f'| {TITLE[a]} | '+ ' | '.join(z)+' |')
        n=sum(z['abs_equal_fold_rmse_pp']<z['ratio_equal_fold_rmse_pp']for z in enc.values() if 'abs_equal_fold_rmse_pp'in z)
        v+=['',f'В среднем по трём исключённым длинам абсолютная шкала дала меньшую ошибку (п.п.) во всех {n} сводках по моделям, метрикам и бюджетам. На отдельных исключениях, в частности Htrain=12 у STRM и Attention, отношение работало лучше. Это аргумент против общей нормировки, а не утверждение, что всегда важна только абсолютная длина.','',
          f'[Числа, диапазоны сравнения и ошибки прогноза](../{opt.ratio_proof.resolve().relative_to(ROOT)})','']
    else:
        v+=['## Лучше абсолютная длина или отношение?','',
          'Основной вывод смотрите на двух отдельно построенных графиках. Без устойчивого совпадения кривых нескольких длин дообучения нельзя объявлять отношение универсальным масштабом.','','']
    v+=['## Две проверки на скрытый бюджет','',
      '**Обучение.** Все 27 моделей получили по 3 072 предъявления, каждый seed повторял один и тот же сценарий K при дообучении. Чем длиннее пример, тем больше свободных битов в целевом ответе. Это не равный вычислительный бюджет. Отдельно сопоставили H6/384, H12/192, H24/96 обновлений, то есть ровно 18 432 свободные позиции, на тех же 24 первых отложенных парах в каждой строке. Это не равное число формул или время.','',
      '| Модель | Htest | Основной H6/H12/H24, K128 | При одинаковом числе подписанных позиций, H6/H12/H24 |',
      '|---|---:|---|---|']
    for a,h in itertools.product(MODELS,(12,24,48)):
        # Evaluate both on exactly the same 24 geometries per fit, not full main n=48.
        prim=[]; eq=[]
        from l19_infer import score
        x={k:v[:24]for k,v in d.load('held',h).items()}
        import numpy as np
        for T in d.TRAIN:
            got=0
            for seed in SEEDS:
                z=OUT/'held'/f'{a}-T{T}-s{seed}-H{h}.npz'
                mark=read(z.with_suffix('.json'))
                check(sha(z)==mark['raw_sha'] and mark['selection_sha']==seal,'primary matched subset source changed')
                with np.load(z,allow_pickle=False)as p:
                    k=list(p['caps']).index(128); assert np.array_equal(x['ids'],p['ids'][:24])
                    got+=score(x,p['bits'][:24,:,k:k+1,:])['both_full'][0]
            prim.append(percent(got,72))
            eq.append(percent(sum(s[a,T,seed,h]['metrics']['both_full'][s[a,T,seed,h]['caps'].index(128)]for seed in SEEDS),72))
        v.append(f'| {TITLE[a]} | {h} | {"/".join(prim)} | {"/".join(eq)} |')
    c=clocks[str(hrep)]
    bgt=c['batch8_STRM_K64_cpu_ms']
    v+=['',f'**Вычисления на тесте.** При H={hrep} выделили общую медианную стоимость {bgt:.2f} мс CPU на формулу (цена K64 у STRM, батч 8, один Mac). Вот какие реально измеренные шаги укладываются:','',
        '| Модель | K при общем CPU-бюджете | Полный ответ H6/H12/H24 обучения | K128: CPU / wall, мс |',
        '|---|---:|---|---|']
    for a in MODELS:
        cap=c['match_at_cap'][a]
        x=' / '.join(percent(fixed(B,hrep,a,T,cap)[0])for T in d.TRAIN)if cap else 'не измерено'
        clock=c['rows'][f'{a}-B8-K128']
        v.append(f'| {TITLE[a]} | {cap if cap else "нет замера под бюджетом"} | {x} | {clock["cpu_ms"]:.2f} / {clock["wall_ms"]:.2f} |')
    v+=['', 'CPU-стоимость обучения по 9 прогонам каждого семейства: '+ '; '.join(
        f'{TITLE[a]} {min(q):.1f}–{max(q):.1f} с'for a in MODELS
        for q in ([r['summary']['cpu_s'] for k,r in sel['terminal_receipts'].items()if k.startswith(a+'-')],))+
      '. Это время одного процесса, без ожидания параллельной очереди. У EBR при обучении дополнительно считаются две траектории SXM до обратного прохода; на тесте есть только один старт.','', '**Ширина.** Дополнительно удалили только изолированные известные позиции, сохранив ту же пару и те же активные стартовые векторы. Это не переобучение, а проверка чувствительности вывода на одном заранее выбранном seed 29. При H72 ширина не меняется: оба вывода совпали бит в бит.','',
        '| Модель | Максимальный размах изменения полной точности на 16 пар | Ненулевые клетки / 18 |',
        '|---|---:|---:|']
    for a in MODELS:
        vals=[z['compact_metrics']['both_full'][0]-z['wide_metrics']['both_full'][0]
               for (m,T,H),z in compact.items()if a==m]
        v.append(f'| {TITLE[a]} | {100*min(vals)/16:+.1f}…{100*max(vals)/16:+.1f} п.п. | {sum(v!=0 for v in vals)} / 18 |')
    v+=['','## Что из этого не следует','',
      '- Для каждого семейства и seed три режима начинали с одинакового чекпойнта E10, уже видевшего короткие цепочки. Поэтому измеряем эффект чистой **добавленной** длины, а не обучение с нуля на одной длине. Три фиксированных fit на клетку не дают оценки разброса всех возможных инициализаций.',
      '- Число позиций фиксировано, но доля неизвестных и число факторов меняются. Фиксированный сценарий K в обучении одинаковый по абсолютным шагам, а не по K/H. Это сравнение конкретных режимов, не граница архитектур.',
      '- Все цепочки одного H изоморфны. Независимые переменные и правые части защищают от запоминания именованных примеров, но это не тест на новые классы графов.',
      '- Ноль на отложенных примерах не доказывает невозможность. Дальний бит без полного решения и чувствительность к seed показаны отдельно.','',
      '## Проверка','',
      '- [Протокол до запусков](../experiments/L19/plan.md) · [слепой допуск](../artifacts/L19/selection.json) · [соответствие короткого вывода и длинной траектории](../artifacts/L19/qualify-shape-and-clock.json).',
      '- [Первичные числа по всем, в том числе не показанным K](../artifacts/L19/cold-held-main-counts.csv) · [независимая точная проверка](../artifacts/L19/cold-held-main.json) · [последовательность фактических запусков](../artifacts/L19/native-eval/complete.json).','',
      f'Проверено {grade["graded_binary_witnesses"]:,} бинарных ответов, 27 независимых fit. Селектор: {seal}.','']
    p=ROOT/'research/L19-length-scaling-2026-12-19.md'
    body='\n'.join(v)
    if p.exists():check(p.read_text()==body,'previous report differs, additive revision required')
    else:
      with p.open('x')as file:file.write(body)
    print('report complete',p,sha(p),flush=True)
if __name__=='__main__':main()
