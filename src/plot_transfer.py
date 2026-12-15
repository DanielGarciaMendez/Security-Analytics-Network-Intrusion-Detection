"""Render the verified comparison table without changing historical plots."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from prepare_round_robin import DATASETS, OUT
from run_round_robin import FACTORIES

FIGURES = OUT.parent / "figures"
BLUE, ORANGE = "#126483", "#b54b15"


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "text.color": "#152f43", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    data = pd.read_csv(OUT / "model_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, (name, _) in zip(axes, FACTORIES.values(), strict=True):
        matrix = data[data.classifier == name].pivot(index="source", columns="target", values="auroc")
        values = matrix.loc[list(DATASETS), list(DATASETS)].to_numpy()
        im = ax.imshow(values, cmap="RdBu", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3), DATASETS)
        ax.set_yticks(range(3), DATASETS)
        ax.set_title(name, pad=12)
        ax.set_xlabel("Test dataset")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.4f}", ha="center", va="center", weight="bold" if i == j else "normal",
                    color="white" if abs(value - .5) > .24 else "#10283b")
    axes[0].set_ylabel("Training dataset")
    fig.colorbar(im, ax=axes, label="AUROC", ticks=[0, .25, .5, .75, 1])
    save(fig, "ranking")

    pairs = [(s, t) for s in DATASETS for t in DATASETS if s != t]
    labels = [f"{s} → {t}" for s, t in pairs]
    y = np.arange(len(pairs))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True, layout="constrained")
    for ax, (name, _) in zip(axes, FACTORIES.values(), strict=True):
        table = data[data.classifier == name].set_index(["source", "target"])
        home = [table.loc[(s, s), "auroc"] for s, _ in pairs]
        away = [table.loc[pair, "auroc"] for pair in pairs]
        ax.hlines(y, away, home, color="#afc0c8", lw=3)
        ax.scatter(home, y, color=BLUE, label="In-domain", s=65)
        ax.scatter(away, y, color=ORANGE, label="External", s=65)
        for i, (a, b) in enumerate(zip(home, away)):
            ax.text((a+b)/2, i-.14, f"−{a-b:.3f}", ha="center", fontsize=9)
        ax.set(xlim=(0, 1.02), xlabel="AUROC", title=name)
        ax.set_yticks(y, labels)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, frameon=False)
    axes[0].set_ylim(5.5, -.55)
    save(fig, "decline")

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
    pairs = [(s, t) for s in DATASETS for t in DATASETS]
    y = np.arange(len(pairs))
    for ax, field, title in zip(axes, ["fpr", "fnr"], ["Benign flows flagged", "Attack flows missed"]):
        for offset, color, (name, _) in zip([-.18, .18], [BLUE, ORANGE], FACTORIES.values()):
            table = data[data.classifier == name].set_index(["source", "target"])
            table["fnr"] = 1 - table.recall
            ax.barh(y + offset, [table.loc[p, field] for p in pairs], .33, color=color, label=name)
        ax.set(xlim=(0, 1), title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks(y, [f"{s} → {t}" for s, t in pairs])
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2, frameon=False)
    axes[0].invert_yaxis()
    save(fig, "errors")


if __name__ == "__main__":
    main()
