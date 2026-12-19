"""Compare five random and five structure-disjoint training splits at equal sizes."""
import argparse
import csv
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


def plot(root, output):
    def scores(file):
        with (root / file).open(newline="") as stream:
            return {(int(row["vertices"]), row["model"]): row for row in csv.DictReader(stream)
                    if row["checkpoint"] == "final"}

    random = scores("repeat_summary.csv")
    strict = scores("disjoint_summary.csv")
    with (root / "disjoint_splits.csv").open(newline="") as stream:
        panels = {int(row["vertices"]): row for row in csv.DictReader(stream)}
    ceiling = max(60, 10 * math.ceil(max(float(r["max_draw_pct"]) for group in (random, strict)
                                         for r in group.values()) / 10))
    ink, sub, grid = "#13253a", "#4d6073", "#dce3eb"
    teal, violet = "#12867f", "#6851a4"
    output.parent.mkdir(parents=True, exist_ok=True)
    c = Canvas(str(output), pagesize=(824, 364))
    c.setTitle("Three-coloring on GRAM | Five splits per condition")

    def label(x, y, value, size=9, color=ink, bold=False, align="left"):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(HexColor(color))
        func = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align]
        func(x, y, str(value))

    def line(x, y, x1, y1):
        c.setStrokeColor(HexColor(grid))
        c.setLineWidth(.6)
        c.line(x, y, x1, y1)

    label(18, 339, "Three-coloring on GRAM", 15.5, bold=True)
    label(18, 321, "Test graphs solved (%) after 960 training updates", 10, sub)
    for x, name, color in [(463, "Random subsets", teal), (590, "Disjoint structures", violet)]:
        c.setFillColor(HexColor(color))
        c.rect(x, 338, 10, 10, fill=1, stroke=0)
        label(x + 15, 339, name, 10, bold=True)
    label(463, 321, "Each dot averages three training seeds on one split.", 9.5, sub)
    line(18, 310, 806, 310)
    line(413, 56, 413, 301)
    y0, height = 97, 163
    for n, x0 in ((8, 37), (10, 443)):
        panel = panels[n]
        label(x0, 291, f"{n} vertices", 12, bold=True)
        label(x0 + 363, 291, f"{panel['train']} training graphs    /    {panel['test']} test graphs",
              9.5, sub, align="right")
        for tick in range(0, ceiling + 1, 10):
            y = y0 + height * tick / ceiling
            line(x0, y, x0 + 363, y)
            label(x0 - 6, y - 3, tick, 8.5, sub, align="right")
        for col, model in enumerate(("ebr", "trm", "strm")):
            center = x0 + 60.5 + 121 * col
            for dx, color, row, prefix in ((-26.5, teal, random[n, model], "draw"),
                                           (26.5, violet, strict[n, model], "strict")):
                x = center + dx
                mean, sd = float(row["mean_pct"]), float(row["draw_sd_pp"])
                values = [float(row[f"{prefix}{i}_pct"]) for i in range(1, 6)]
                c.setFillColor(HexColor(color))
                c.rect(x - 22, y0, 44, height * mean / ceiling, fill=1, stroke=0)
                c.setFillColor(HexColor("#ffffff"))
                c.setStrokeColor(HexColor(ink))
                c.setLineWidth(.75)
                for j, v in enumerate(values):
                    c.circle(x + (j - 2) * 8, y0 + height * v / ceiling, 2.35, fill=1, stroke=1)
                top = y0 + height * max(values) / ceiling + 7
                c.rect(x - 21.5, top - 1.8, 43, 10.1, fill=1, stroke=0)
                label(x, top, f"{mean:.1f} ± {sd:.1f}", 8.6, ink, True, "center")
            gap = float(strict[n, model]["random_minus_disjoint_pp"])
            label(center, 79, model.upper(), 10.6, ink, True, "center")
            label(center, 64, f"Gap {gap:+.1f} pp", 9.3, sub, align="center")
    line(18, 52, 806, 52)
    label(18, 35, "Bars show the mean across five splits. Labels give the mean ± sample SD. The gap is random minus disjoint in percentage points (pp).", 9.3, sub)
    label(18, 19, "Within each disjoint split, train, validation and test share no isomorphic graphs. Separate splits can reuse training graphs. Both pilots are excluded.", 9.3, sub)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    plot(args.out, args.pdf)
