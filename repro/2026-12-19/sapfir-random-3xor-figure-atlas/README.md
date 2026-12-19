# SAPFIR: графики обучения на случайных 3-XOR

[Атлас, 6 страниц](SAPFIR-random-3XOR-figure-atlas.pdf) · [Отдельный график Graph STRM](figures/STRM-random-only-fixed16.png).

| Страницы | Что показано | Данные |
|---|---|---|
| 1–3 | R25 CPU: случайный тест и парные цепочки W81/W129. Три уже опубликованных PNG встроены без изменения пикселей. | [R25: изображения, счётчики и протокол](../r25-two-seed-anchor/) |
| 4 | R25 V3, две T4, 1 280 обновлений: фиксированный TRAIN до K64, DEV до K128. Другие обучения и входы. | [График](figures/04-t4-v3-random-train-dev.png), [счётчики](../r25-v3-t4-i1280/results/pooled.csv), [исходник](source/plot_t4.py) |
| 5–6 | R26: один seed 29, обучение с нуля на случайных формулах n=12, m=18 без известных активных битов. Отдельно случайный тест с 0/4/8 данными битами и пары цепочек H=6/12/18/24. | [Random](figures/05-r26-held-random.ru.png) ([SVG](figures/05-r26-held-random.ru.svg)), [цепочки](figures/06-r26-held-chains.ru.png) ([SVG](figures/06-r26-held-chains.ru.svg)), [числа графиков](source/R26-PLOTTED-POINTS.csv), [сводная таблица](source/R26-HELD-ALL-K.csv) |
| Отдельно | Graph STRM (E10): один seed, обучение только на случайных формулах n=16, m=6, с десятью данными битами. На одних весах проверены случайные формулы и цепочки H=1/3/6. | [Две кривые, CSV](source/E10-RANDOM-FIT-ONLY-CURVES.csv), [исходник](source/plot_e10_random_fit_only.py), [исходная проверка E10](../e10-data-only-fixed16/) |

K — фактические шаги модели, не равный вычислительный бюджет между моделями. H — длина цепочки, W — ширина входа. На парном тесте полный ответ и правильный дальний бит считаются отдельно: обе версии пары должны быть правильными. R26: 192 геометрии на длину/режим, те же задачи в каждом методе; одна обученная модель на метод. Односостоянийная версия InfiLoop здесь адаптация, а не оригинальная архитектура из статьи. Не объединяйте эти три опыта в один ряд с одинаковыми данными и обучением.

## Воспроизведение иллюстраций

Код читает только сохранённые числа и картинки. Здесь нет обучения, повторного инференса, входов R26, индивидуальных предсказаний или чекпойнтов. Для SVG достаточно Python 3; для PNG/PDF нужны Matplotlib, Pillow, PyMuPDF и DejaVu Sans. Ниже выходные пути начинаются с новой пустой папки. Хеши релиза и проверка шести встроенных изображений: [манифест](SHA256-MANIFEST.json), [атлас](source/atlas-pages.json), [проверка пикселей](source/PDF-PIXEL-RECEIPT.json).

    OUT="$(mktemp -d)"
    mkdir "$OUT/localized"
    python source/verify_atlas.py
    python source/plot_e10_random_fit_only.py source/E10-RANDOM-FIT-ONLY-CURVES.csv "$OUT/strm.png"
    python source/plot_t4.py ../r25-v3-t4-i1280/results/pooled.csv "$OUT/t4.png"
    python source/plot_r26_s29_visibility.py source/R26-HELD-ALL-K.csv "$OUT/english-svg"
    python source/localize_r26_svgs.py "$OUT/english-svg" "$OUT/localized"
    python source/render_localized_r26.py "$OUT/localized"
    python source/build_atlas.py source/atlas-pages.json "$OUT/atlas.pdf"

Сборщик PDF использует шесть проверенных PNG из манифеста. Повторный рендер может отличаться байтами из-за версии библиотеки/шрифта; в опубликованном PDF все шесть встроенных изображений совпадают с исходными по пикселям.
