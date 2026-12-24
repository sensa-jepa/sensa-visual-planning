"""Regenerate the README figure from the published binary simulator events."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def chart(source, target):
    with source.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    panels = [
        ("ant", "Visual AntMaze"),
        ("pusht", "Push-T"),
        ("fourroom", "FourRoom Distractors"),
        ("cube", "OGBench Cube"),
    ]
    ink = "#14283C"
    accent = "#09685F"
    quiet = "#455E70"
    bg = "#FFFFFF"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "lines.solid_capstyle": "butt",
        }
    )
    fig = plt.figure(figsize=(12, 5.25), facecolor=bg)
    fig.text(0.064, 0.906, "Time to first success", weight="bold", size=19)
    fig.text(
        0.064,
        0.848,
        "Share of episodes reaching the goal as the action budget is used",
        size=12,
        color=quiet,
    )
    fig.text(
        0.969, 0.906, "150 episodes per environment", ha="right", size=12, color=quiet
    )
    fig.add_artist(
        plt.Line2D([0.064, 0.969], [0.81, 0.81], linewidth=0.8, color="#CBD9DF")
    )
    for i, (key, title) in enumerate(panels):
        top = [x for x in rows if x["test"] == key]
        assert len(top) == 150 and len({(x["seed"], x["task"]) for x in top}) == 150
        steps = Counter(x["termination"].index("1") + 1 for x in top)
        (horizon,) = {len(x["termination"]) for x in top}
        x, y = [0], [0]
        for t in sorted(steps):
            x.append(t / horizon)
            y.append(y[-1] + steps[t])
        x.append(1)
        y.append(y[-1])
        y = [v / len(top) for v in y]
        col = i % 2
        left = 0.064 + 0.482 * col
        bottom = 0.519 - 0.357 * (i // 2)
        ax = fig.add_axes((left, bottom, 0.421, 0.18))
        ax.text(0, 1.22, title, transform=ax.transAxes, weight="bold", size=12.4)
        mid = int(median(steps.elements()))
        ax.text(
            1,
            1.22,
            f"Median {mid} of {horizon} steps",
            ha="right",
            transform=ax.transAxes,
            size=10.4,
            color=quiet,
        )
        ax.fill_between(x, y, 0, step="post", color="#DCEFEB")
        ax.axvline(0.5, linestyle=(0, (3, 3)), color="#8EA9AD", linewidth=1)
        ax.axhline(0.5, linestyle=(0, (3, 3)), color="#A7BFC4", linewidth=0.75)
        ax.plot(x, y, drawstyle="steps-post", color=accent, lw=2.1, clip_on=False)
        ax.set(
            xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1]
        )
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", labelsize=9.6, length=0, pad=6, colors=quiet)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["bottom", "left"]:
            ax.spines[side].set_color("#A7BFC4")
            ax.spines[side].set_linewidth(0.8)
    fig.text(0.515, 0.041, "Action budget used", ha="center", color=quiet, size=11.4)
    fig.savefig(target, dpi=180, metadata={"Title": "SenSa · Time to first success"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=Path("episodes.csv"), type=Path)
    p.add_argument("--out", default=Path("verification/first-success.png"), type=Path)
    args = p.parse_args()
    chart(args.csv, args.out)
