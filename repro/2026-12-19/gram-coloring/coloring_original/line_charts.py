"""Line charts for the original compact models, and the separate author-checkpoint test."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics

HERE = Path(__file__).resolve().parent
LEFT = 39
INK = "#183044"
MUTED = "#4A6376"
AQUA = "#006E66"
BLUE = "#3C629D"
AMBER = "#AF5411"
GRID = "#D3DEE5"
WHITE = "#FFFFFF"
MODEL = {"EBR": BLUE, "TRM": AMBER, "STRM": AQUA}
GROUPS = {
    "standard": ["standard"],
    "draw": [f"draw{i}" for i in range(1, 6)],
    "strict": [f"strict{i}" for i in range(1, 6)],
}
SIZES = (8, 10)


def curves(archive):
    with (HERE.parent / "graph_coloring" / "coloring.csv").open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["method"] == "EBR"]
    official = {}
    dev = {}
    out = []
    for n in SIZES:
        totals = 255 if n == 8 else 192
        avg = []
        for i in range(1, 85):
            got = [r for r in rows if int(r["vertices"]) == n and int(r["step"]) == i]
            assert sorted(int(r["inference_seed"]) for r in got) == [0, 1, 2]
            assert all(int(r["graphs"]) == totals for r in got)
            avg.append(100 * sum(int(r["solved"]) for r in got) / (3 * totals))
            out.append(["pretrained_test", n, "standard", "EBR", i, round(avg[-1], 6), totals, 3])
        official[n] = avg
        for group, regimes in GROUPS.items():
            for model in MODEL:
                values = []
                for regime in regimes:
                    for seed in (11, 29, 53):
                        p = (
                            archive
                            / "coloring_disjoint"
                            / "runs"
                            / f"{regime}_{n}"
                            / f"{model.lower()}_{seed}"
                            / "train.json"
                        )
                        meta = json.loads(p.read_text())
                        steps = [r["step"] for r in meta["history"]]
                        assert steps == list(range(120, 961, 120))
                        size = meta["dev_graphs"]
                        assert size == (
                            (5 if n == 8 else 14) if group == "strict" else (206 if n == 8 else 154)
                        )
                        values.append([r["solved"] * 100 / size for r in meta["history"]])
                dev[n, group, model] = np.mean(values, axis=0)
                for step, v in zip(steps, dev[n, group, model]):
                    out.append(["compact_validation", n, group, model, step, round(v, 6), size, len(values)])
    return official, dev, out


def append(c, data, head, tx, para, sub, box, line, H, L, R):
    with zipfile.ZipFile(HERE.parent / "evidence.zip") as archive:
        official, dev, out = curves(zipfile.Path(archive))

    def dot(x, y, col, rad=2.8):
        c.setFillColor(HexColor(col))
        c.setStrokeColor(HexColor(WHITE))
        c.setLineWidth(0.7)
        c.circle(x, H - y, rad, fill=1, stroke=1)

    def series(xs, ys, col, width=1.9, rad=2.75):
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(width)
        path = c.beginPath()
        path.moveTo(xs[0], H - ys[0])
        for x, y in list(zip(xs, ys))[1:]:
            path.lineTo(x, H - y)
        c.drawPath(path, stroke=1, fill=0)
        if rad:
            for x, y in zip(xs, ys):
                dot(x, y, col, rad)

    def legend(y, items):
        for x, label, col in items:
            line(x, y, x + 22, y, col, 1.8)
            dot(x + 11, y, col, 3)
            tx(x + 28, y + 3.3, label, 10, "b", col)

    def axes(left, right, top, bottom, lo, hi, ticks, digits=0):
        y = lambda val: bottom - (bottom - top) * (val - lo) / (hi - lo)
        for value in ticks:
            v = y(value)
            line(left, v, right, v, GRID, 0.6)
            tx(left - 6, v + 2.9, f"{value:.{digits}f}".replace(".", ","), 8.7, "a", MUTED, "r")
        return y

    def number(x, y, t, col):
        w = pdfmetrics.stringWidth(t, "b", 9.4)
        box(x - w / 2 - 1.6, y - 8, w + 3.2, 10.4, WHITE)
        tx(x, y, t, 9.4, "b", col, "c")

    head(3, "03    /    РЕЗУЛЬТАТЫ НА ТЕСТЕ", "Как меняется доля решённых графов")
    para(
        109,
        "Верхние графики сравнивают три режима обучения компактных моделей. В каждой точке показана средняя доля правильных раскрасок на тесте, в процентах. Под осью указано число обучающих графов.",
        fs=10.4,
        lead=14.2,
        end=139,
    )
    legend(155, [(L + 94 + 124 * i, m, col) for i, (m, col) in enumerate(MODEL.items())])
    for n, off in zip(SIZES, [L, L + 268]):
        tx(off, 184, f"{n} вершин", 12.1, "b")
        a, b = off + 22, off + 245
        y = axes(a, b, 203, 366, 0, 90, [0, 20, 40, 60, 80])
        xs = [a + 25, (a + b) / 2, b - 27]
        for x, t, k in zip(
            xs,
            ["Обычная", "Случайная", "Без общих"],
            [("1 853" if n == 8 else "1 388"), ("98" if n == 8 else "319"), ("98" if n == 8 else "319")],
        ):
            tx(x, 381, t, 9.25, "b", INK, "c")
            if t == "Без общих":
                tx(x, 392, "структур", 9.25, "b", INK, "c")
            tx(x, 406, k, 9.4, "a", MUTED, "c")
        for m, col in MODEL.items():
            r = data[str(n)]["compact"][m]
            vals = [r["standard"], r["draw"], r["strict"]]
            series(xs, [y(v) for v in vals], col, 2, 3.55)
            for i, (v, x) in enumerate(zip(vals, xs)):
                out.append(
                    [
                        "compact_test",
                        n,
                        list(GROUPS)[i],
                        m,
                        4,
                        round(v, 6),
                        255 if n == 8 else 192,
                        3 if i == 0 else 15,
                    ]
                )
        for m, col in MODEL.items():
            r = data[str(n)]["compact"][m]
            offsets = {
                "EBR": [13, 13, 13],
                "TRM": [13 if n == 8 else -7, -6, -6],
                "STRM": [-7 if n == 8 else 13, -7, -7],
            }[m]
            for x, v, dy in zip(xs, [r["standard"], r["draw"], r["strict"]], offsets):
                number(x, y(v) + dy, f"{v:.1f}".replace(".", ","), col)
    line(L, 421, R, 421, GRID, 0.8)
    sub(449, "Готовые веса EBR на каждом шаге вывода")
    para(
        469,
        "Каждая точка объединяет три старта с весами авторов. После десятого шага масштаб по вертикали увеличен, чтобы показать небольшие изменения вблизи 100%.",
        fs=10.3,
        lead=14.3,
        end=488,
    )
    legend(504, [(L + 111, "8 вершин", BLUE), (L + 290, "10 вершин", AMBER)])
    for first, last, start, end, ticks in [
        (1, 10, L + 24, L + 232, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        (11, 84, L + 300, R - 6, [11, 21, 42, 63, 84]),
    ]:
        if first == 1:
            y = axes(start, end, 531, 653, 0, 100, [0, 25, 50, 75, 100])
        else:
            y = axes(start, end, 531, 653, 98.8, 100, [98.8, 99.1, 99.4, 99.7, 100], 1)

        def x(t, a=start, b=end, low=first, high=last):
            return a + (b - a) * (t - low) / (high - low)

        for value in ticks:
            tx(x(value), 669, str(value), 8.7, "a", MUTED, "c")
        for n, col in zip(SIZES, [BLUE, AMBER]):
            series(
                [x(i) for i in range(first, last + 1)],
                [y(v) for v in official[n][first - 1 : last]],
                col,
                1.85,
                2.4 if first == 1 else 0,
            )
            if first == 11:
                dot(end, y(official[n][-1]), col, 2.8)
        tx((start + end) / 2, 686, f"Шаги {first}–{last}", 9.7, "b", INK, "c")
    box(L, 706, R - L, 73, "#E8F4F1")
    tx(L + 13, 726, "Когда появляется правильная раскраска", 11.4, "b", AQUA)
    para(
        746,
        "На шестом шаге EBR уже решает 97,9% графов на 8 вершинах и 95,0% на 10. На последнем шаге доли составляют 100% и 99,65%. Каждую попытку оценивали отдельно.",
        x=L + 13,
        w=R - L - 26,
        fs=10.25,
        lead=14.2,
        end=766,
    )
    c.showPage()
    head(4, "04    /    ХОД ОБУЧЕНИЯ", "Как учились компактные модели")
    para(
        109,
        "По горизонтали — число обновлений весов, по вертикали — доля решённых графов на валидации в процентах. Для всех моделей использованы четыре шага вывода. Первая оценка сделана после 120 обновлений.",
        fs=10.4,
        lead=14.2,
        end=139,
    )
    legend(153, [(L + 94 + 124 * i, m, col) for i, (m, col) in enumerate(MODEL.items())])
    for n, off in zip(SIZES, [L, L + 268]):
        tx(off + 131, 183, f"{n} вершин", 13.5, "b", INK, "c")
    for j, (g, title) in enumerate(
        zip(GROUPS, ["Обычная выборка", "Случайные подвыборки", "Без общих структур"])
    ):
        top = 207 + j * 158
        tx(L, top, title, 11.3, "b", AQUA)
        label = "3 запуска" if j == 0 else "5 разбиений по 3 запуска"
        tx(R, top, label, 9.1, "a", MUTED, "r")
        for n, off in zip(SIZES, [L, L + 268]):
            a, b = off + 22, off + 238
            y = axes(a, b, top + 14, top + 116, 0, 90, [0, 20, 40, 60, 80])
            xs = np.linspace(a, b, 8)
            for x, t in zip(xs, range(120, 961, 120)):
                tx(x, top + 130, str(t), 8.35, "a", MUTED, "c")
            for m, col in MODEL.items():
                series(xs, [y(v) for v in dev[n, g, m]], col, 1.65, 2.4)
    line(L, 673, R, 673, GRID, 0.8)
    tx(L, 698, "Как читать нижний ряд", 12.4, "b", INK)
    para(
        719,
        "В строгой серии на валидацию осталось всего 5 графов на 8 вершинах и 14 на 10. Изменение ответа на одном графе с 8 вершинами сдвигает результат одного запуска сразу на 20 п. п. В двух верхних сериях на валидации 206 и 154 графа соответственно. Для основного сравнения на тесте мы взяли финальные веса после 960 обновлений.",
        fs=10.45,
        lead=14.7,
        end=773,
    )
    c.showPage()
    with (HERE / "line_charts.csv").open("w", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["metric", "vertices", "series", "model", "step", "solved_pct", "graphs_per_run", "runs"])
        w.writerows(out)
