"""Draw the fixed-budget GRAM results for the paper using ReportLab."""
import argparse
import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


def plot(root, output):
    with (root / "summary.csv").open(newline="") as stream:
        rows = {(int(r["vertices"]), r["regime"], r["model"]): r
                for r in csv.DictReader(stream) if r["checkpoint"] == "final"}
    panels = {n: json.loads((root / "data" / f"split_{n}.json").read_text()) for n in (8, 10)}
    ink, sub, grid = "#13253a", "#526074", "#dce2e9"
    models = [("ebr", "#ed702d"), ("trm", "#6850a4"), ("strm", "#257de0")]
    output.parent.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(output), pagesize=(810, 330))
    c.setTitle("Three-coloring on GRAM | Compact models trained from scratch")

    def label(x, y, value, size=9, color=ink, bold=False, align="left"):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(HexColor(color))
        func = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align]
        func(x, y, str(value))

    def rule(x, y, x1, y1, color=grid):
        c.setLineWidth(.6)
        c.setStrokeColor(HexColor(color))
        c.line(x, y, x1, y1)

    regimes = [("standard", "Standard train"), ("matched", "Random subset"),
               ("disjoint", "Disjoint structures")]
    regimes = [(k, v) for k, v in regimes if (8, k, "ebr") in rows]
    label(17, 305, "Three-coloring on GRAM", 15, bold=True)
    label(17, 288, "Test graphs solved (%) after 960 training updates", 10, sub)
    for (model, color), x in zip(models, [577, 643, 709]):
        c.setFillColor(HexColor(color))
        c.rect(x, 305, 10, 9, fill=1, stroke=0)
        label(x + 15, 305, model.upper(), 10)
    label(577, 288, "Bars show the mean. Dots show individual runs.", 9.5, sub)
    rule(17, 278, 793, 278)
    rule(406, 51, 406, 268)
    for n, x0 in ((8, 38), (10, 439)):
        panel = panels[n]
        label(x0, 259, f"{n} vertices", 11.5, bold=True)
        label(x0 + 354, 259, f"{panel['test']} test graphs", 9.5, sub, align="right")
        for tick in (0, 25, 50, 75, 100):
            y = 98 + 1.36*tick
            rule(x0, y, x0 + 354, y)
            label(x0 - 6, y - 3, tick, 8.3, sub, align="right")
        for i, (regime, name) in enumerate(regimes):
            center = x0 + (i + .5)*354/len(regimes)
            label(center, 82, name, 9.6, bold=True, align="center")
            label(center, 69, f"{panel[regime]['train']:,} training graphs", 9, sub, align="center")
            label(center, 56, f"{panel[regime]['test_seen']}/{panel['test']} have a match", 8.5, sub, align="center")
            for offset, (model, color) in zip((-34, 0, 34), models):
                row = rows[n, regime, model]
                rate = float(row["mean_pct"])
                trials = [100 * int(k) / panel["test"] for k in row["solved"].split()]
                x = center + offset
                c.setFillColor(HexColor(color))
                c.rect(x - 14, 98, 28, 1.36*rate, fill=1, stroke=0)
                c.setLineWidth(.75)
                c.setStrokeColor(HexColor(ink))
                c.setFillColor(HexColor("#ffffff"))
                for dx, trial in zip((-5, 0, 5), trials, strict=True):
                    c.circle(x+dx, 98 + 1.36*trial, 2, stroke=1, fill=1)
                label(x, 104 + 1.36*max(trials), f"{rate:.1f}", 9, bold=True, align="center")
    rule(17, 44, 793, 44)
    label(17, 29, "A test graph has a match if a training graph has the same structure up to vertex relabeling. Each model gives one coloring per graph.", 9.3, sub)
    note = ("One random subset per size is shared across all three models and training seeds. "
            if (8, "matched", "ebr") in rows else "Each model is trained from scratch with three seeds. ")
    label(17, 14, note + "DSATUR solves all 447 test graphs.", 9.3, sub)
    for n in panels:
        if any(float(rows[n, regime, "dsatur"]["mean_pct"]) != 100 for regime, _ in regimes):
            raise ValueError("Check the baseline annotation")
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    args = parser.parse_args()
    plot(args.out, args.pdf)
