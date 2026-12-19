"""Rebuild the compact EBR carry report from the independently graded CSVs."""

import argparse
import csv
import os
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK = "#183044"
MUTED = "#4A6376"
AQUA = "#006E66"
BLUE = "#4E6F98"
GOLD = "#B56013"
RED = "#A83B31"
RULE = "#CBD8E0"
MINT = "#E5F4F1"
FOG = "#F3F6F9"
WHITE = "#FFFFFF"
W, H = A4
L, R = 39, W - 39
LABELS = {"standard": "Обычная", "random": "Случайная", "strict": "Без общих структур"}
GROUPS = list(LABELS)
COLORS = {"base": BLUE, "reset": GOLD, "carry": AQUA}
METHODS = list(COLORS)
DEPTH = (4, 8, 12, 16)
SIZES = (8, 10)
KEYS = [(n, g) for n in SIZES for g in GROUPS]


def read(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def dec(x, signed=False, digits=1):
    val = float(x)
    text = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return text.replace(".", ",").replace("-", "−")


def many(v):
    return f"{int(v):,}".replace(",", " ")


def trains(n, g):
    return {8: 1853, 10: 1388}[n] if g == "standard" else {8: 98, 10: 319}[n]


def assemble(folder):
    table = read(folder / "summary.csv")
    audit = read(folder / "transfer_audit.csv")
    data = {(int(r["vertices"]), r["series"], int(r["steps"]), r["checkpoint"]): r for r in table}
    if len(data) != 80 or len(audit) != 78:
        raise ValueError("This report requires all 78 triplets.")
    return data, audit


class PDF:
    def __init__(self, path, fonts, canvas=None):
        self.offset = 4 if canvas is not None else 0
        if canvas is not None:
            self.c = canvas
            return
        for short, file in [("a", "Arial"), ("b", "Arial Bold"), ("s", "Georgia")]:
            pdfmetrics.registerFont(TTFont(short, str(fonts / (file + ".ttf"))))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = Canvas(str(path), pagesize=A4, pageCompression=1)
        self.c.setAuthor("SAPFIR · 05А")
        self.c.setTitle("Компактный EBR и перенос состояния при трёхцветной раскраске графов")

    def box(self, x, y, w, h, fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, x, y, u, v, col=RULE, width=0.6, dash=None):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.setDash(dash or [])
        self.c.line(x, H - y, u, H - v)
        self.c.setDash([])

    def dot(self, x, y, color, r=2.8):
        self.c.setFillColor(HexColor(color))
        self.c.setStrokeColor(HexColor(WHITE))
        self.c.setLineWidth(0.6)
        self.c.circle(x, H - y, r, stroke=1, fill=1)

    def text(self, x, y, value, fs=10.4, font="a", col=INK, align="l", limit=None):
        s = str(value)
        w = pdfmetrics.stringWidth(s, font, fs)
        x -= w * {"l": 0, "r": 1, "c": 0.5}[align]
        if x < L - 1 or x + w > R + 1 or (limit and w > limit + 0.1) or y >= H:
            raise ValueError(f"Text outside bounds at {x},{y}, w={w}, limit={limit}, {s}")
        self.c.setFillColor(HexColor(col))
        self.c.setFont(font, fs)
        self.c.drawString(x, H - y, s)

    def par(self, y, msg, end, *, x=L, w=R - L, fs=10.5, lead=14.5, col=INK):
        lines = []
        for word in msg.split(" "):
            if not lines or pdfmetrics.stringWidth(lines[-1] + " " + word, "a", fs) > w:
                lines.append(word)
            else:
                lines[-1] += " " + word
        for line in lines:
            if y > end:
                raise ValueError(f"Paragraph crosses {end} at {y}: {line}")
            self.text(x, y, line, fs, "a", col, limit=w)
            y += lead

    def head(self, i, label, title):
        page = i + self.offset
        self.c.bookmarkPage(f"segment-{i}")
        self.c.addOutlineEntry(title, f"segment-{i}")
        self.text(L, 35, "SAPFIR    /    05А", 9.4, "b", AQUA)
        self.text(R, 35, f"{page:02d}    /    {label}", 9, "b", MUTED, "r")
        self.line(L, 45, R, 45, AQUA, 1)
        self.text(L, 82, title, 24.5, "s", limit=R - L)
        self.line(L, 797, R, 797)
        self.text(
            L, 816, "GRAM    /    Раскраска графов    /    Локальные эксперименты на CPU", 8.5, "a", MUTED
        )
        self.text(R, 816, f"{page}   /   {2 + self.offset}", 9, "b", AQUA, "r")

    def sub(self, y, msg):
        self.text(L, y, msg, 14.4, "b", limit=R - L)

    def rowlabels(self, y, heads):
        self.box(L, y, R - L, 34, INK)
        for x, s, t, align in heads:
            self.text(L + x, y + (14 if t else 21), s, 9.3, "b", WHITE, align)
            if t:
                self.text(L + x, y + 26, t, 9.3, "b", WHITE, align)

    def callout(self, y, h, heading, msg):
        self.box(L, y, R - L, h, MINT)
        self.text(L + 13, y + 20, heading, 11.4, "b", AQUA)
        self.par(y + 39, msg, y + h - 10, x=L + 13, w=R - L - 26, fs=10.25, lead=14.2)


def main_table(pdf, data, top):
    pdf.rowlabels(
        top,
        [
            (8, "Вершин", "", "l"),
            (56, "Выборка", "", "l"),
            (200, "Графов", "в выборке", "r"),
            (267, "Исходный", "EBR, %", "r"),
            (347, "Повтор", "со сбросом, %", "r"),
            (425, "С переносом", "состояния, %", "r"),
            (508, "Разница,", "п. п.", "r"),
        ],
    )
    for j, (n, g) in enumerate(KEYS):
        row = data[n, g, 4, "final"]
        y = top + 34 + 26 * j
        if g == "strict":
            pdf.box(L, y, R - L, 26, MINT)
        if g == "standard" and j:
            pdf.line(L, y, R, y, AQUA, 1.05)
        if g == "random":
            pdf.line(L, y, R, y)
        pdf.text(L + 9, y + 17, n, 10.4, "b", MUTED)
        pdf.text(L + 56, y + 17, LABELS[g], 9.8, "a", limit=100)
        pdf.text(L + 200, y + 17, many(trains(n, g)), 10.2, "a", INK, "r")
        for x, m in zip((267, 347, 425), METHODS):
            pdf.text(L + x, y + 17, dec(row[m + "_pct"]), 10.6, "b" if m == "carry" else "a", COLORS[m], "r")
        delta = float(row["carry_minus_reset_pp"])
        pdf.text(L + 508, y + 17, dec(delta, True), 10.5, "b", RED if delta < 0 else AQUA, "r")
    pdf.line(L, top + 190, R, top + 190)


def panel(pdf, data, x, y, n, g, high):
    title = LABELS[g] + "  ·  " + many(trains(n, g)) + (" графа" if trains(n, g) == 1853 else " графов")
    pdf.text(x, y, title, 9.1, "b", limit=158)
    left, right = x + 18, x + 149
    yt, yb = y + 15, y + 103
    for v in range(0, high + 1, 10):
        ypos = yb - (yb - yt) * v / high
        pdf.line(left, ypos, right, ypos, RULE, 0.55)
        pdf.text(left - 5, ypos + 2.7, v, 8, "a", MUTED, "r")
    xx = [left + (right - left) * i / 3 for i in range(4)]
    for pos, d in zip(xx, DEPTH):
        pdf.text(pos, yb + 14, d, 8.5, "a", MUTED, "c")
    for m in METHODS:
        v = [float(data[n, g, d, "final"][m + "_pct"]) for d in DEPTH]
        yy = [yb - (yb - yt) * u / high for u in v]
        col = COLORS[m]
        for j in range(3):
            pdf.line(
                xx[j],
                yy[j],
                xx[j + 1],
                yy[j + 1],
                col,
                2.1 if m == "carry" else 1.45,
                [4, 2] if m == "base" else None,
            )
        for a, b in zip(xx, yy):
            pdf.dot(a, b, col, 3 if m == "carry" else 2.45)


def charts(pdf, data):
    import math

    high = 10 * math.ceil(
        max(float(data[n, g, d, "final"][m + "_pct"]) for n, g in KEYS for d in DEPTH for m in METHODS) / 10
    )
    for x, m, s in [
        (L, "base", "Исходный EBR"),
        (L + 166, "reset", "Повтор со сбросом"),
        (L + 359, "carry", "С переносом"),
    ]:
        pdf.line(x, 149, x + 26, 149, COLORS[m], 1.7, [4, 2] if m == "base" else None)
        pdf.dot(x + 13, 149, COLORS[m])
        pdf.text(x + 32, 152, s, 10, "b", COLORS[m])
    for n, top in [(8, 182), (10, 346)]:
        pdf.text(L, top, f"{n} вершин", 11.7, "b")
        pdf.line(L + 77, top - 4, R, top - 4)
        for i, g in enumerate(GROUPS):
            panel(pdf, data, L + i * 178, top + 20, n, g, high)


def render(folder, dest, fonts, *, canvas=None):
    data, audit = assemble(folder)
    pdf = PDF(dest, fonts, canvas)
    pdf.head(1, "ПАРНОЕ СРАВНЕНИЕ", "Перенос состояния в компактном EBR")

    def paired_count(depth, key):
        return sum(int(data[n, g, depth, "final"][key]) for n, g in KEYS)

    n_down = paired_count(4, "carry_minus_reset_negative_pairs")
    n_up = paired_count(16, "carry_minus_reset_positive_pairs")
    compared = paired_count(4, "trainings_per_method")
    pdf.par(
        111,
        f"На четырёх шагах вывода модель с переносом уступила контролю в {n_down} из {compared} пар. На 16 шагах она выиграла в {n_up} из {compared} пар. В каждой паре модели видели одинаковые графы в одном порядке.",
        150,
        fs=12.1,
        lead=16.8,
    )
    pdf.sub(181, "Как отделили перенос состояния от повторения графа")
    for y, m, head, body in [
        (204, "base", "Исходный EBR", "На каждом обновлении получает новый пакет и новое состояние."),
        (227, "carry", "С переносом", "Продолжает тот же граф с сохранённого состояния до остановки."),
        (
            250,
            "reset",
            "Повтор со сбросом",
            "В точности повторяет графы из второй серии со свежим состоянием.",
        ),
    ]:
        pdf.text(L, y, head, 10.45, "b", COLORS[m])
        pdf.text(L + 122, y, body, 10.3, limit=R - L - 122)
    pdf.sub(288, "Доля правильных раскрасок после четырёх шагов")
    main_table(pdf, data, 303)
    pdf.par(
        510,
        "В последнем столбце из результата с переносом вычтен результат со сбросом при том же порядке графов. Разницу считали до округления. В тесте 255 графов на 8 вершинах и 192 на 10. У каждого графа проверяли один ответ. Все вершины должны получить допустимый цвет, а концы каждого ребра — разные цвета.",
        545,
        fs=9.6,
        lead=13.1,
        col=MUTED,
    )
    pdf.sub(572, "Какие данные сравнивали")
    pdf.par(
        595,
        "Для каждого размера графов в основной анализ вошли 3 пары на обычной выборке, 15 на случайных подвыборках и 15 без общих структур. В малых сериях сначала усреднили три инициализации внутри каждого разбиения, затем пять разбиений. Ещё 12 пар на двух исходных пробных разбиениях проверены отдельно и не включены в эти средние.",
        650,
    )
    details = []
    for n in SIZES:
        r = data[n, "strict", 4, "final"]
        details.append(
            f"{n} вершин  ·  {dec(r['carry_minus_reset_pp'], True)} ± {dec(r['carry_minus_reset_pp_sd_splits'])} п. п."
        )
    pdf.callout(
        677,
        101,
        "Разница на пяти разбиениях без общих структур",
        details[0]
        + "       "
        + details[1]
        + ". После ± указано стандартное отклонение пяти парных разниц. Тест один и тот же, а в обучении всех пяти разбиений повторяются 83 из 98 и 279 из 319 графов. Это описательная оценка для этих выборок.",
    )
    pdf.c.showPage()
    pdf.head(2, "БЮДЖЕТ ВЫВОДА", "Что меняется при более длинном выводе")
    pdf.par(
        108,
        "По горизонтали — число шагов вывода, по вертикали — доля решённых графов в процентах. Для всех точек использованы одни и те же финальные веса каждой модели и одинаковые случайные старты.",
        128,
        fs=10.4,
        lead=14.1,
    )
    charts(pdf, data)
    extra = [float(data[n, g, 16, "final"]["carry_minus_reset_pp"]) for n, g in KEYS]
    cross = [
        (n, g)
        for n, g in KEYS
        if float(data[n, g, 16, "final"]["carry_pct"]) > float(data[n, g, 4, "final"]["base_pct"])
    ]
    long_strict = dec(data[8, "strict", 16, "final"]["carry_pct"])
    short_strict = dec(data[8, "strict", 4, "final"]["base_pct"])
    comparison = (
        f"Исходный EBR на четырёх шагах она опередила только на строгих разбиениях с 8 вершинами ({long_strict}% против {short_strict}%)."
        if cross == [(8, "strict")]
        else f"Исходный EBR на четырёх шагах она опередила в {len(cross)} из 6 сравнений."
    )
    pdf.callout(
        503,
        92,
        "Как читать преимущество на 16 шагах",
        f"При 16 шагах модель с переносом опередила повтор со сбросом в {sum(d > 0 for d in extra)} из 6 сравнений. {comparison} В этом сравнении ей потребовалось вчетверо больше шагов.",
    )
    pdf.sub(622, "Как проверили обучение")
    total = sum(int(r["total_rows"]) for r in audit)
    transfers = sum(int(r["transfers"]) for r in audit)
    pdf.par(
        644,
        "К 78 исходным запускам добавили 78 обучений с переносом и 78 со сбросом. Начальные веса в каждой тройке совпали. В каждом запуске — 960 обновлений AdamW по 48 примеров. В сегменте четыре шага, два последних с градиентом. Состояние переходит в следующий сегмент без градиента. При сходимости или после четвёртого сегмента модель начинает новый пример.",
        691,
        fs=10.25,
        lead=14,
    )
    pdf.par(
        714,
        f"Во всех {many(total)} позициях графы и метки в парных запусках совпали. В {many(transfers)} позициях ({dec(100 * transfers / total)}%) модель продолжала прежний граф. В двух парах она увидела 1 852 из 1 853 графов, в остальных — всю выборку. Порядок повторов задавала модель с переносом. При сбросе меняется и последовательность случайных состояний. Эти результаты относятся к компактному EBR на GRAM.",
        774,
        fs=10.25,
        lead=14,
    )
    pdf.c.showPage()
    if canvas is None:
        pdf.c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument(
        "--fonts",
        type=Path,
        default=Path(os.environ.get("LOCAL_REPORT_FONTS", "/System/Library/Fonts/Supplemental")),
    )
    args = parser.parse_args()
    render(args.out, args.pdf, args.fonts)
