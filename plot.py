"""Rebuild the report figure from the raw aggregate CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

INK, MUTED, RULE = "#132A42", "#506176", "#DDE4EA"
COLORS = {"fp32": "#006E78", "fp16": "#C34D25", "bf16": "#6758A9"}


def render(folder, scope):
    with (folder / "results.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["scope"] == scope]
    if not rows:
        raise ValueError("No matching results")
    devices = sorted({r["device"] for r in rows})
    precisions = [p for p in COLORS if any(r["precision"] == p for r in rows)]
    batches = sorted({int(r["batch"]) for r in rows})
    mpl.rcParams.update({"font.size": 10, "text.color": INK, "svg.hashsalt": "digits"})
    fig, axes = plt.subplots(
        len(devices), 2, squeeze=False, figsize=(12, 4 * len(devices) + 2.25)
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.975,
        top=1 - 1.36 / fig.get_figheight(),
        bottom=0.96 / fig.get_figheight(),
        wspace=0.25,
        hspace=0.48,
    )
    fig.text(
        0.04,
        1 - 0.36 / fig.get_figheight(),
        "Inference by batch size",
        fontsize=18,
        weight="bold",
    )
    context = (
        "Host input to host logits"
        if scope == "roundtrip"
        else "Device-resident forward pass"
    )
    fig.text(
        0.04,
        1 - 0.64 / fig.get_figheight(),
        f"PyTorch   /   8×8 Digits   /   {context}",
        color=MUTED,
    )
    for i, device in enumerate(devices):
        speed, latency = axes[i]
        group = {
            (int(r["batch"]), r["precision"]): r for r in rows if r["device"] == device
        }
        for j, precision in enumerate(precisions):
            data = [group[b, precision] for b in batches]
            w = 0.74 / len(precisions)
            xs = [k + w * (j - (len(precisions) - 1) / 2) for k in range(len(batches))]
            color = COLORS[precision]
            speed.bar(
                xs,
                [float(r["images_per_s"]) for r in data],
                width=w * 0.85,
                color=color,
                label=precision.upper(),
            )
            mid = [float(r["p50_ms"]) for r in data]
            tail = [float(r["p95_ms"]) for r in data]
            latency.vlines(xs, mid, tail, color=color, linewidth=2.2)
            latency.scatter(xs, mid, s=46, color=color, zorder=3)
            latency.scatter(xs, tail, s=42, color=color, marker="_", linewidth=2)
        for ax, title in [
            (speed, "Throughput (images/s)"),
            (latency, "Batch latency (ms, log scale)"),
        ]:
            ax.set_title(
                f"{device.upper()}   /   {title}",
                fontweight="bold",
                fontsize=12,
                loc="left",
                pad=15,
            )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=RULE, linewidth=0.8)
            ax.set_xticks(range(len(batches)), [str(b) for b in batches])
            ax.set_xlim(-0.55, len(batches) - 0.45)
            ax.set_xlabel("Images per batch", color=MUTED, labelpad=7)
            ax.tick_params(which="both", colors=MUTED, length=0, pad=6)
            ax.spines[:].set_visible(False)
        speed.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        speed.set_ylim(bottom=0)
        latency.set_yscale("log")
        latency.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=len(precisions),
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.985),
        fontsize=11,
    )
    fig.text(
        0.04,
        0.18 / fig.get_figheight(),
        "Dots show median batch latency. The upper ticks mark the 95th percentile.",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(folder / f"{scope}.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    parser.add_argument(
        "--scope", choices=["roundtrip", "resident"], default="roundtrip"
    )
    args = parser.parse_args()
    render(args.directory, args.scope)
