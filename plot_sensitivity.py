"""Regenerate the figure from independently verified portable predictions."""

import argparse
from pathlib import Path

from adult_source import SOURCE
from runtime import ROOT, read
from verify_evidence import verify_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures/context-sensitivity.png",
                        help="Output path whose stem is used for both PNG and SVG")
    args = parser.parse_args()
    pairs = verify_evidence(args.dataset)
    cohort_size = len(read(ROOT / "inputs/study.json")["evaluation_ids"])
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    names = [f"{key[-1]}–{key[0]}" for key in pairs]
    values = [pair["material_fraction"] for pair in pairs.values()]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12, "text.color": "#183043",
                         "axes.labelcolor": "#183043", "xtick.color": "#334b5d", "ytick.color": "#334b5d",
                         "svg.fonttype": "path", "svg.hashsalt": "context-sensitivity"}):
        fig = plt.figure(figsize=(8, 4.65), facecolor="white")
        ax = fig.add_axes((0.15, 0.24, 0.79, 0.46))
        fig.text(0.042, 0.92, "How much does changing the context affect predictions?",
                 fontsize=16, fontweight="bold")
        fig.text(0.042, 0.84, f"TabICLv2 · Adult Income · {cohort_size} evaluation observations",
                 fontsize=12, color="#334b5d")
        fig.text(0.042, 0.065, "Same checkpoint, evaluation cohort and inference settings.",
                 fontsize=10, color="#334b5d")
        bars = ax.barh(names, values, height=0.52, color="#286778", zorder=3)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xticks=[0, .2, .4, .6, .8, 1],
               xlabel="Share of predictions changing by at least 5 percentage points",
               ylabel="Context pair")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.grid(color="#dce5ea", zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        for bar, (key, pair) in zip(bars, pairs.items(), strict=True):
            count = pair["material_count"]
            fraction = pair["material_fraction"]
            ax.text(fraction + .02, bar.get_y() + bar.get_height() / 2,
                    f"{fraction:.2%}  ({count}/{cohort_size})", va="center", fontweight="bold")
            print(f"{key[-1]}–{key[0]} {count}/{cohort_size} ({fraction:.2%})")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output.with_suffix(".png"), dpi=300)
        fig.savefig(args.output.with_suffix(".svg"), metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
