#!/usr/bin/env python3
"""L19: descriptive plots of a fully sealed audit CSV. Never fit a model."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import statistics
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import offset_copy

TRAINS = (6, 12, 24)
TESTS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 64, 66, 72)
FIXED_K = (8, 16, 24, 32, 48, 64, 96, 128, 160)
MODELS = ("strm", "attention", "pairs")
STYLES = {
    "strm": ("STRM", "#0072B2", "o", -6.5),
    "attention": ("EBR attention", "#C54F10", "s", 0.0),
    "pairs": ("EBR pairs", "#008364", "^", 6.5),
}
METRICS = {"full": "Complete witnesses on both paired boards",
           "far": "Far-target success on both paired boards"}
COLUMNS = {"panel", "model", "train_h", "test_h", "seed", "K", "pairs", "full", "far"}
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "artifacts" / "L19" / "plots"
C_DARK = "#203247"
C_MUTED = "#536477"
C_GRID = "#e3eaf1"
C_REF = "#788b9f"

@dataclass(frozen=True)
class Row:
    pairs: int
    full: int
    far: int | None

def caps(h):
    return tuple(sorted(set(FIXED_K) | {2 * h}))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def load_main(path, include_far):
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns),
            "Input changed while being read; use the sealed CSV.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    names = reader.fieldnames or []
    require(len(names) == len(set(names)) and COLUMNS <= set(names),
            "CSV needs one unique header for " + ", ".join(sorted(COLUMNS)))
    rows, seeds, denoms = {}, defaultdict(set), defaultdict(set)
    for i, x in enumerate(reader, 2):
        if x.get("panel", "").strip() != "main":
            continue
        try:
            model = (x["model"] or "").strip()
            train, test, seed, cap, n, full = (
                int(x[k]) for k in ("train_h", "test_h", "seed", "K", "pairs", "full"))
            far = int(x["far"]) if (x["far"] or "").strip() else None
        except (ValueError, TypeError) as e:
            raise ValueError(f"line {i}: expected integer coordinates and counts") from e
        require(model in MODELS and train in TRAINS and test in TESTS and cap in caps(test),
                f"line {i}: coordinate outside the declared main grid: {(model, train, test, seed, cap)}")
        require(n > 0 and 0 <= full <= n and (far is None or 0 <= far <= n),
                f"line {i}: require 0 <= count <= pairs and pairs > 0")
        require(not include_far or far is not None, f"line {i}: --far requires all far counts")
        key = (model, train, test, seed, cap)
        require(key not in rows, f"line {i}: duplicate main row {key}")
        rows[key] = Row(n, full, far)
        seeds[(model, train)].add(seed)
        denoms[test].add(n)
    for model in MODELS:
        for train in TRAINS:
            require(len(seeds[(model, train)]) == 3,
                    f"{model}, train H={train}: expected 3 fitted seeds, got {sorted(seeds[(model, train)])}")
    for h in TESTS:
        require(len(denoms[h]) == 1, f"test H={h}: need one common pair denominator, got {sorted(denoms[h])}")
    expected = {(m, t, h, s, k) for m in MODELS for t in TRAINS
                for h in TESTS for s in seeds[m, t] for k in caps(h)}
    missing = sorted(expected - rows.keys())
    require(not missing, f"Incomplete main grid: {len(missing)} missing. First: {missing[:5]}")
    return rows, seeds, denoms, hashlib.sha256(raw).hexdigest()

def point(rows, seeds, model, train, test, cap, metric):
    return [100.0 * getattr(rows[model, train, test, s, cap], metric) /
            rows[model, train, test, s, cap].pairs for s in sorted(seeds[model, train])]

def marks(ax, x, points, model, gap):
    _, color, shape, shift = STYLES[model]
    # Keep every displaced marker centre inside the measured x coordinate's
    # cell even when two observed lengths/caps are unusually close.
    start, stop = ax.get_xlim()
    span_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    scale = min(1., 0.47 * gap * span_pt / ((stop - start) * 8.4))
    shift *= scale
    ax.plot([x, x], [min(points), max(points)],
            transform=offset_copy(ax.transData, fig=ax.figure, x=shift, units="points"),
            color=color, alpha=0.65, linewidth=1.2, zorder=3)
    for q, bump in zip(points, (-1.9, 0.0, 1.9)):
        ax.plot(x, q, marker=".", linestyle="None", markersize=4.2,
                transform=offset_copy(ax.transData, fig=ax.figure, x=shift + bump * scale, units="points"),
                color=color, alpha=0.43, zorder=4)
    ax.plot(x, statistics.mean(points), marker=shape, linestyle="None",
            transform=offset_copy(ax.transData, fig=ax.figure, x=shift, units="points"),
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.8,
            markersize=6.9, color=color, zorder=5)

def axes_style(ax, xlo, xhi, *, show_y=True):
    ax.set_facecolor("#ffffff")
    ax.set_ylim(-4, 104)
    pad = max(0.03 * (xhi - xlo), 0.03)
    ax.set_xlim(xlo - pad, xhi + pad)
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.75)
    ax.axhline(0, color="#a6b3be", linewidth=0.7)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color("#c4ced7")
    ax.tick_params(axis="both", colors=C_MUTED, labelsize=9, length=3)
    if not show_y:
        ax.tick_params(axis="y", labelleft=False)

def header(fig, metric, extra, synthetic, compact=False):
    fig.patch.set_facecolor("#f6f9fc")
    flag = "SYNTHETIC QA ONLY  /  FABRICATED COUNTS" if synthetic else "L19  /  SEALED MAIN PANEL"
    fig.text(0.066, 0.974, flag, color="#962b27" if synthetic else C_MUTED,
             fontsize=10, fontweight="bold", va="top")
    fig.text(0.066, 0.930 if compact else 0.936, METRICS[metric], color=C_DARK, fontsize=20 if compact else 22,
             fontweight="bold", va="top")
    fig.text(0.066, 0.847 if compact else 0.884, extra, color=C_MUTED, fontsize=10.4, va="top")
    handles = [Line2D([0], [0], color=c, marker=mk, linestyle="None",
                      markersize=7, label=n) for n, c, mk, _ in STYLES.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.057, 0.810 if compact else 0.851),
               frameon=False, ncol=3, labelcolor=C_DARK, fontsize=10.4,
               columnspacing=2.4, handletextpad=0.5)

def foot(fig, extra):
    fig.text(0.066, 0.053,
             "Symbol: mean of 3 seed rates · faint dots: individual fits · whisker: min–max (not a CI).",
             color=C_DARK, fontsize=9.6)
    fig.text(0.066, 0.030,
             "Each mark uses an observed cap/length; small horizontal offsets separate models. " + extra,
             color=C_MUTED, fontsize=9.0)

def gap_at(xs, i):
    return min(abs(xs[j] - xs[i]) for j in (i - 1, i + 1) if 0 <= j < len(xs))

def ratio_label(v):
    return f"{v:g}×"

def length_figure(rows, seeds, denoms, metric, ratio, synthetic, dpi):
    fig, grid = plt.subplots(3, 2, figsize=(13.0, 10.1), dpi=dpi)
    fig.subplots_adjust(left=0.073, right=0.979, top=0.790, bottom=0.113,
                        wspace=0.185, hspace=0.54)
    header(fig, metric,
           "Left: fixed K=128 · right: K=2 × test length · one row per training length", synthetic)
    ratio_ticks = {6: (1, 2, 3, 4, 6, 8, 10, 12),
                   12: (0.5, 1, 1.5, 2, 3, 4, 5, 6),
                   24: (0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3)}
    for ri, train in enumerate(TRAINS):
        xs = [h / train if ratio else h for h in TESTS]
        for ci, policy in enumerate(("K = 128", "K = 2H_test")):
            ax = grid[ri, ci]
            axes_style(ax, min(xs), max(xs), show_y=ci == 0)
            ax.set_title(f"Train H = {train}", loc="left", color=C_DARK,
                         fontsize=11, fontweight="bold", pad=6)
            ax.text(1, 1.042, policy, transform=ax.transAxes, ha="right",
                    color=C_MUTED, fontsize=9.4)
            ax.xaxis.set_major_locator(FixedLocator(ratio_ticks[train] if ratio else [h for h in TESTS if h != 66]))
            if ratio:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ratio_label(v)))
                for multiple in (1, 2, 3):
                    ax.axvline(multiple, color=C_REF, alpha=0.56,
                               linewidth=0.8, linestyle=(0, (3, 3)), zorder=2)
            if not ratio:
                ax.xaxis.set_minor_locator(FixedLocator([66]))
            for i, (x, h) in enumerate(zip(xs, TESTS)):
                cap = 128 if ci == 0 else 2 * h
                for model in MODELS:
                    marks(ax, x, point(rows, seeds, model, train, h, cap, metric), model, gap_at(xs, i))
            ax.set_xlabel("Test / train length" if ratio else "Test length H",
                          color=C_MUTED, fontsize=9.6, labelpad=5)
    ns = sorted({next(iter(v)) for v in denoms.values()})
    pair_note = f"{ns[0]} pairs per test length." if len(ns) == 1 else f"{ns[0]}–{ns[-1]} pairs per test length."
    foot(fig, pair_note + (" Dashed: 1×, 2×, 3×." if ratio else " Minor tick: H66. Same K is not same FLOPs."))
    return fig

def response_figure(rows, seeds, denoms, metric, h, synthetic, dpi):
    fig, line = plt.subplots(1, 3, figsize=(13.0, 5.0), dpi=dpi)
    fig.subplots_adjust(left=0.073, right=0.979, top=0.704, bottom=0.222, wspace=0.23)
    nk = next(iter(denoms[h]))
    header(fig, metric,
           f"K response at preselected test H={h} · {nk} pairs per fit · training lengths 6/12/24", synthetic, compact=True)
    xs = caps(h)
    for ix, (train, ax) in enumerate(zip(TRAINS, line)):
        axes_style(ax, min(xs), max(xs), show_y=ix == 0)
        ax.set_title(f"Train H = {train}", loc="left", color=C_DARK,
                     fontsize=11, fontweight="bold", pad=6)
        ticks = sorted({8, 24, 48, 64, 96, 128, 160, 2*h})
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.tick_params(axis="x", labelrotation=42)
        for k in {128, 2*h}:
            ax.axvline(k, color=C_REF, linewidth=0.9,
                       linestyle=(0, (3, 3)) if k == 128 else (0, (1.5, 2.5)), zorder=2)
        for i, k in enumerate(xs):
            for model in MODELS:
                marks(ax, k, point(rows, seeds, model, train, h, k, metric), model, gap_at(xs, i))
        ax.set_xlabel("Observed cap K", color=C_MUTED, fontsize=9.6, labelpad=5)
    extra = f"Dashed = K128 = 2H." if 2*h == 128 else f"Dashed K128; dotted K=2H={2*h}."
    foot(fig, extra)
    return fig

def main():
    parser = argparse.ArgumentParser(
        description="Plot only sealed L19 main counts from one row per panel/model/train_h/test_h/seed/K.",
        epilog=("Axes show measured absolute H_test or exact H_test/H_train; K is the recorded cap, "
                "not cross-model FLOPs. Each seed rate is 100 × (full or far)/pairs. "
                "Symbols are unweighted means over exactly three fits; whiskers show the observed "
                "range, not a confidence interval. There are no interpolated points or smoothed fits. "
                "Missing, duplicate or wrong-denominator main rows abort."))
    parser.add_argument("csv", type=Path, help="cold-sealed audit CSV; integer pairs/full/far, far may be blank unless --far")
    parser.add_argument("--out", type=Path, help=f"fresh output destination (default {DEFAULT_OUT})")
    parser.add_argument("--k-response-h", action="append", type=int, choices=TESTS, default=[],
                        metavar="H", help="preselected absolute test H for one K-response figure; repeat to select more")
    parser.add_argument("--far", action="store_true", help="also export distinct far-pair figures")
    parser.add_argument("--synthetic", action="store_true", help="watermark every figure and manifest as fabricated QA")
    parser.add_argument("--dpi", type=int, default=128, help="PNG DPI, 96–200 (default: 128)")
    args = parser.parse_args()
    require(96 <= args.dpi <= 200, "--dpi must be between 96 and 200")
    require(len(set(args.k_response_h)) == len(args.k_response_h), "duplicate --k-response-h")
    rows, seeds, denoms, digest = load_main(args.csv, args.far)
    out = args.out or (Path(__file__).resolve().parent / "plot-qa-synthetic" if args.synthetic else DEFAULT_OUT)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tag = "synthetic-" if args.synthetic else ""
    manifest = f"{tag}plot-manifest.json"
    metrics = ["full"] + (["far"] if args.far else [])
    files = [f"{tag}{m}-{name}.png" for m in metrics
             for name in ("by-test-h", "by-ratio", *(f"k-response-h{x}" for x in args.k_response_h))]
    require(not any((out / n).exists() for n in files + [manifest]),
            "Output already exists; choose a fresh --out instead of overwriting.")
    style = {"font.family": "DejaVu Sans", "axes.labelcolor": C_MUTED}
    with tempfile.TemporaryDirectory(prefix=".l19-render-", dir=out) as tmp, plt.rc_context(style):
        tmp = Path(tmp)
        i = 0
        for metric in metrics:
            make = [lambda: length_figure(rows, seeds, denoms, metric, False, args.synthetic, args.dpi),
                    lambda: length_figure(rows, seeds, denoms, metric, True, args.synthetic, args.dpi)]
            make += [lambda h=h: response_figure(rows, seeds, denoms, metric, h, args.synthetic, args.dpi)
                     for h in args.k_response_h]
            for f in make:
                fig = f()
                try:
                    fig.savefig(tmp / files[i], dpi=args.dpi, facecolor=fig.get_facecolor())
                finally:
                    plt.close(fig)
                i += 1
        assert i == len(files)
        meta = {"synthetic_QA_only": args.synthetic, "input_sha256": digest, "panel": "main",
                "main_rows": len(rows), "models": list(MODELS), "train_h": list(TRAINS),
                "test_h": list(TESTS), "caps": {"equal": 128, "scaled": "2*test_h"},
                "preselected_k_response_h": args.k_response_h, "metrics": metrics,
                "pairs_by_test_h": {str(h): next(iter(denoms[h])) for h in TESTS},
                "seeds_by_model_train_h": {f"{m}:{t}": sorted(seeds[m,t]) for m in MODELS for t in TRAINS},
                "files": {n: hashlib.sha256((tmp / n).read_bytes()).hexdigest() for n in files}}
        (tmp / manifest).write_text(json.dumps(meta, indent=2) + "\n")
        for name in files + [manifest]:
            # Exclusive output creation keeps earlier plots intact.
            with (out / name).open("xb") as f:
                f.write((tmp / name).read_bytes())
    print(f"{len(files)} PNG files from {len(rows)} main rows; manifest: {out / manifest}")

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"L19 plot: {exc}")

