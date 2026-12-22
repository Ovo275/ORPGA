"""Render Figure 4 from the 14 rows of Table A.5.

Usage: python -B -m experiments.plot_sensitivity tables/table_a5.csv figures
Input: parameter,value,F1,WOR,Coverage,empty (F1, WOR and Cov are fractions).
The input table has already been aggregated over the four datasets.
"""
import argparse
import csv
import math
from pathlib import Path

LABELS = {
    "eta_w": ("0", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30"),
    "kappa": ("0.25", "0.375", "0.50", "0.625", "0.75", "0.875", "1.00"),
}
GRID = {param: tuple(map(float, ticks)) for param, ticks in LABELS.items()}
DEFAULT = {"eta_w": 0.15, "kappa": 0.50}
PANELS = (
    ("eta_w", r"$\eta_w$", "(a) Structural compatibility"),
    ("kappa", r"$\kappa$", "(b) Opportunity and activity costs"),
)
WIDTH_IN = 468 / 72.27
PNG_DPI = 600
NAME = "Figure_4"


def read_sweeps(source):
    data = {key: {} for key in GRID}
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            axis = record["parameter"].strip()
            value = float(record["value"])
            if axis not in GRID:
                raise ValueError(f"Unknown axis {axis!r}")
            tick = next((x for x in GRID[axis] if abs(value - x) <= 1e-12), None)
            if tick is None or tick in data[axis]:
                raise ValueError(f"Unexpected or repeated value {axis}={value}")
            metrics = tuple(float(record[k]) for k in ("F1", "WOR", "Coverage"))
            empty = float(record["empty"])
            if not all(0 <= score <= 1 for score in metrics):
                raise ValueError(f"Expected finite fractions at {axis}={value}")
            if not empty.is_integer() or not 0 <= empty <= 800:
                raise ValueError(f"Invalid empty-window count at {axis}={value}")
            data[axis][tick] = (*metrics, int(empty))
    missing = [(axis, x) for axis, xs in GRID.items() for x in xs if x not in data[axis]]
    if missing:
        raise ValueError(f"Missing measured data {missing}")
    if not all(math.isclose(x, y, abs_tol=1e-12, rel_tol=0)
               for x, y in zip(data["eta_w"][0.15], data["kappa"][0.5])):
        raise ValueError("The two default points must describe the same run")
    return data


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.60))
    fig.subplots_adjust(left=0.082, right=0.982, bottom=0.300, top=0.878, wspace=0.245)
    for ax, (axis, xlabel, title) in zip(axes, PANELS):
        ticks = GRID[axis]
        xs = sorted(data[axis])
        ax.set_xticks(ticks, labels=LABELS[axis])
        pad = 0.055 * (ticks[-1] - ticks[0])
        ax.set_xlim(ticks[0] - pad, ticks[-1] + pad)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylim(0, 100)
        ax.set_xlabel(xlabel, labelpad=2.8)
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        ax.grid(axis="y", color="#e1e1e1", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=3.0, pad=3.0, width=0.65)
        for i, (label, color, style, marker) in enumerate((
                ("F1 (higher is better)", "#2166ac", "-", "o"),
                ("WOR (lower is better)", "#c46b32", "--", "s"))):
            ys = [100 * data[axis][x][i] for x in xs]
            ax.plot(xs, ys, color=color, ls=style, marker=marker,
                    lw=1.35, ms=3.4, mew=0.65, clip_on=False, label=label, zorder=3)
        ax.axvline(DEFAULT[axis], color="#666666", ls=(0, (3.0, 2.5)),
                   lw=0.9, zorder=1, label="Default")
    axes[0].set_ylabel("Score (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False,
               handlelength=2.45, columnspacing=2.3, handletextpad=0.75)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read_sweeps(args.csv)
    args.output.mkdir(parents=True, exist_ok=True)
    fig = plot(data)
    try:
        fig.savefig(args.output / f"{NAME}.pdf", metadata={"Title": "ORPGA parameter sensitivity"})
        fig.savefig(args.output / f"{NAME}.png", dpi=PNG_DPI)
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)
    print(f"Saved {NAME}.pdf and {NAME}.png in {args.output.resolve()}")


if __name__ == "__main__":
    main()
