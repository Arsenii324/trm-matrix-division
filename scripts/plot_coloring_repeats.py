"""Plot the five new GRAM draws with the size-matched disjoint reference."""
import argparse
import csv
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


def plot(root, output):
    with (root / "repeat_summary.csv").open(newline="") as stream:
        rows = {(int(r["vertices"]), r["model"]): r
                for r in csv.DictReader(stream) if r["checkpoint"] == "final"}
    with (root / "subsets.csv").open(newline="") as stream:
        sizes = {int(r["vertices"]): int(r["train"]) for r in csv.DictReader(stream)}
    models = [("ebr", "#e36c29"), ("trm", "#7056aa"), ("strm", "#2475cf")]
    ink, sub, grid = "#13253a", "#526074", "#dce2e9"
    baseline = all("disjoint_pct" in r for r in rows.values())
    ceiling = max(60, 10 * math.ceil(max(max(float(r["max_draw_pct"]),
                                               float(r.get("disjoint_pct", 0))) for r in rows.values()) / 10))
    output.parent.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(output), pagesize=(792, 492))
    c.setTitle("Three-coloring on GRAM | Five random training subsets")

    def label(x, y, value, size=9, color=ink, bold=False, align="left"):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(HexColor(color))
        func = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align]
        func(x, y, str(value))

    def line(x, y, x1, color=grid, dashed=False):
        c.setLineWidth(1.25 if dashed else .55)
        c.setStrokeColor(HexColor(color))
        c.setDash([3.5, 2.2] if dashed else [])
        c.line(x, y, x1, y)

    label(18, 467, "Three-coloring on GRAM", 16, bold=True)
    label(18, 449, "Test graphs solved (%) after 960 training updates", 10, sub)
    label(774, 467, "Five random training subsets per graph size", 11, bold=True, align="right")
    if baseline:
        line(541, 452, 564, ink, True)
        label(571, 449, "Same size, no structures shared with the test", 9.8, sub)
    line(18, 438, 774)
    for n, y0 in ((8, 285), (10, 87)):
        label(18, y0 + 133, f"{n} vertices", 12, bold=True)
        label(101, y0 + 133, f"{sizes[n]} training graphs per subset    /    "
              f"{rows[n, 'ebr']['test_graphs']} test graphs", 10, sub)
        for col, (name, color) in enumerate(models):
            x0 = 38 + 250 * col
            row = rows[n, name]
            avg, sd = float(row["mean_pct"]), float(row["draw_sd_pp"])
            label(x0, y0 + 111, name.upper(), 11, color, True)
            label(x0 + 222, y0 + 111, f"Mean {avg:.1f}%    SD {sd:.1f} pp", 10, ink, True, "right")
            for tick in range(0, ceiling + 1, 20):
                y = y0 + 88 * tick / ceiling
                line(x0, y, x0 + 222)
                if col == 0:
                    label(x0 - 6, y - 3, tick, 8.5, sub, align="right")
            for i in range(1, 6):
                x = x0 + 23 + (i - 1) * 44
                pct = float(row[f"draw{i}_pct"])
                h = 88 * pct / ceiling
                c.setFillColor(HexColor(color))
                c.rect(x - 14, y0, 28, h, fill=1, stroke=0)
                label(x, y0 - 13, f"Draw {i}", 8.6, sub, align="center")
                label(x, y0 - 26, f"{pct:.1f}%", 9.4, bold=True, align="center")
            if baseline:
                ref = float(row["disjoint_pct"])
                line(x0, y0 + 88 * ref / ceiling, x0 + 222, ink, True)
                label(x0, y0 - 41, f"Disjoint {ref:.1f}%", 9.1, sub)
                label(x0 + 222, y0 - 41, f"Mean gap {float(row['minus_disjoint_pp']):+.1f} pp",
                      9.1, ink, True, "right")
        line(18, y0 - 51, 774)
    label(18, 21, "Each bar averages three training seeds on one subset. All three models use the same five draws at a given size.", 9.3, sub)
    label(18, 8, "SD measures variation across the five subset means in percentage points (pp). The earlier pilot draw is excluded.", 9.3, sub)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    plot(args.out, args.pdf)
